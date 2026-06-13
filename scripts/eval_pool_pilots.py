#!/usr/bin/env python3
# scripts/eval_pool_pilots.py
"""
Backlog 2.2 — SMP label denoising (±1-month percentile pooling), seed-42 pilots.
ROBUSTNESS CHECK, not a delta-vs-bar gate.

Why this is not a normal pilot eval:
  Pooling redefines the target — the pooled NPZ has a rarer SEV class
  (test SEV 3.4% -> 1.8%), so pool1 metrics live in a DIFFERENT label world
  than abl_bar. There is no apples-to-apples Δ. The question is instead:
  does the model's skill CEILING and its L1>L2>L3 degradation SHAPE survive a
  defensibly-denoised label? If HSS/AUC hold at similar levels, the ceiling is
  signal/data-limited, NOT label-noise-limited (confirms the paper's thesis);
  if they jump, label quantization was capping skill.

Metric handling:
  * HSS, AUC(P(SEV))  -- climatology-free; the clean cross-world comparison.
  * CRPSS             -- skill vs climatology. training.metrics.CLIMO_PROBS is
                         hardcoded to the ORIGINAL train rates [0.069,0.206,0.725].
                         For abl_bar (original labels) that is correct. For pool1
                         (pooled labels) it is WRONG, so we monkeypatch CLIMO_PROBS
                         to the POOLED train rates while scoring pool1, giving an
                         internally-consistent pooled-world CRPSS.

abl_bar_lead{L}  : seed-42 mamba_dual, ORIGINAL NPZ (cfg.npz_path resolves there).
pool1_lead{L}    : seed-42 mamba_dual, identical recipe, POOLED NPZ.
eval_ckpt rebuilds each model from its own saved cfg and loads that cfg's NPZ,
so each run is automatically scored on its own label world.

Usage:  python scripts/eval_pool_pilots.py
Output: experiments/eval_pool_pilots.json
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import training.metrics as M               # noqa: E402  (for CLIMO_PROBS monkeypatch)
from scripts.eval_ablations_test import eval_ckpt, LEADS  # noqa: E402

METRICS = ["hss", "crpss", "auc", "f1sev"]
POOL_NPZ = "data/processed/preprocessed_data_seq_len_6_pool1.npz"


def pooled_climo(npz_path):
    d = np.load(npz_path)
    y = d["y"][d["train_idx"]]
    v = y[y >= 0]
    r = np.bincount(v, minlength=3) / v.size   # [SEV, MOD, ND]
    return torch.tensor(r, dtype=torch.float32)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n", flush=True)
    t0 = time.time()

    orig_climo = M.CLIMO_PROBS.clone()
    pool_climo = pooled_climo(POOL_NPZ)
    print(f"orig train climo [SEV,MOD,ND] = {[round(float(x),4) for x in orig_climo]}")
    print(f"pool train climo [SEV,MOD,ND] = {[round(float(x),4) for x in pool_climo]}\n", flush=True)

    out = {"orig_climo": [float(x) for x in orig_climo],
           "pool_climo": [float(x) for x in pool_climo],
           "abl_bar_origlabels": {}, "pool1_poollabels": {}}

    # ---- abl_bar (ORIGINAL labels, ORIGINAL climo) ----
    print("=== abl_bar (seed 42, original labels) ===", flush=True)
    M.CLIMO_PROBS = orig_climo
    bar = {}
    for L in LEADS:
        r = eval_ckpt(f"abl_bar_lead{L}", device)
        bar[L] = r
        out["abl_bar_origlabels"][L] = r
        print(f"  L{L}: {r}", flush=True)

    # ---- pool1 (POOLED labels, POOLED climo for CRPSS) ----
    print("\n=== pool1 (seed 42, pooled labels; CRPSS vs pooled climo) ===", flush=True)
    M.CLIMO_PROBS = pool_climo
    pool = {}
    for L in LEADS:
        r = eval_ckpt(f"pool1_lead{L}", device)
        pool[L] = r
        out["pool1_poollabels"][L] = r
        if r is None:
            print(f"  L{L}: missing — skipped", flush=True)
            continue
        # "Δ" here = skill-level difference across label worlds, NOT a gate delta.
        # HSS/AUC are climo-free → directly comparable. CRPSS uses each world's own climo.
        if bar[L]:
            d = {k: round(r[k] - bar[L][k], 4) for k in METRICS}
            print(f"  L{L}: " + "  ".join(
                f"{k}={r[k]:.4f}(vs_bar{d[k]:+.4f})" for k in METRICS), flush=True)
    M.CLIMO_PROBS = orig_climo  # restore

    # ---- robustness read ----
    print("\n" + "=" * 84)
    print("ROBUSTNESS READ (NOT a gate — pooled target is rarer; cross-world levels)")
    print("  ceiling holds  -> HSS/AUC similar level + same L1>L2>L3 shape (label noise NOT the cap)")
    print("  noise-limited  -> pooled HSS/AUC jump materially above original")
    print("=" * 84)
    if all(pool.get(L) for L in LEADS):
        print("  clean (climo-free) metrics, original-labels vs pooled-labels:")
        for met in ("hss", "auc"):
            line = "  ".join(f"L{L} {bar[L][met]:.3f}->{pool[L][met]:.3f}" for L in LEADS)
            print(f"    {met.upper():4s}: {line}")
        print("  CRPSS (each world's own climo):")
        print("    " + "  ".join(f"L{L} {bar[L]['crpss']:.3f}->{pool[L]['crpss']:.3f}" for L in LEADS))
    else:
        print("  INCOMPLETE — missing pool1 checkpoints")
        out["verdict"] = "INCOMPLETE"

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/eval_pool_pilots.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nelapsed={round((time.time()-t0)/60,1)}min  saved -> experiments/eval_pool_pilots.json",
          flush=True)


if __name__ == "__main__":
    main()
