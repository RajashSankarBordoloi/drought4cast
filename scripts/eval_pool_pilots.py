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
  * CRPSS             -- reported under BOTH reference climatologies (--crpss_climo):
      train-climo : each world's TRAIN class rates. The published/operational a-priori
                    reference (orig world uses the hardcoded CLIMO_PROBS, reproducing
                    BAR5/ENS-cal exactly; pooled world uses pooled-train rates).
      test-climo  : each world's TEST class rates (empirical_class_probs of the test
                    targets). An ORACLE/sensitivity bound — quantifies how much the
                    train/test SEV covariate shift flatters the published CRPSS.
    The two columns come from a single forward pass via eval_ckpt(return_arrays=True).

abl_bar_lead{L}  : seed-42 mamba_dual, ORIGINAL NPZ (cfg.npz_path resolves there).
pool1_lead{L}    : seed-42 mamba_dual, identical recipe, POOLED NPZ.

Usage:  python scripts/eval_pool_pilots.py [--crpss_climo {train,test,both}]
Output: experiments/eval_pool_pilots.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.metrics import crpss, empirical_class_probs, CLIMO_PROBS  # noqa: E402
from scripts.eval_ablations_test import eval_ckpt, LEADS                 # noqa: E402

POOL_NPZ = "data/processed/preprocessed_data_seq_len_6_pool1.npz"


def npz_train_climo(npz_path):
    d = np.load(npz_path)
    y = torch.from_numpy(d["y"][d["train_idx"]].astype(np.int64))
    return empirical_class_probs(y)


def crpss_cols(res, train_climo):
    """CRPSS vs train-climo and vs test-climo (test = empirical rates of this world's
    test targets) from the calibrated logits already collected by eval_ckpt."""
    tlog, ttgt = res["_tlog_cal"], res["_ttgt"]
    test_climo = empirical_class_probs(ttgt)
    return {
        "crpss_trainclimo": round(crpss(tlog, ttgt, climo=train_climo), 4),
        "crpss_testclimo":  round(crpss(tlog, ttgt, climo=test_climo), 4),
        "test_climo": [round(float(x), 4) for x in test_climo],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crpss_climo", choices=["train", "test", "both"], default="both")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n", flush=True)
    t0 = time.time()

    orig_train_climo = CLIMO_PROBS.clone()                # hardcoded = orig train rates
    pool_train_climo = npz_train_climo(POOL_NPZ)          # pooled train rates
    print(f"orig train climo [SEV,MOD,ND] = {[round(float(x),4) for x in orig_train_climo]}")
    print(f"pool train climo [SEV,MOD,ND] = {[round(float(x),4) for x in pool_train_climo]}\n", flush=True)

    out = {"crpss_climo_mode": args.crpss_climo,
           "orig_train_climo": [float(x) for x in orig_train_climo],
           "pool_train_climo": [float(x) for x in pool_train_climo],
           "abl_bar_origlabels": {}, "pool1_poollabels": {}}

    worlds = [
        ("abl_bar", "abl_bar_origlabels", orig_train_climo, "original labels"),
        ("pool1",   "pool1_poollabels",   pool_train_climo, "pooled labels"),
    ]
    store = {}
    for prefix, key, train_climo, desc in worlds:
        print(f"=== {prefix} (seed 42, {desc}) ===", flush=True)
        store[prefix] = {}
        for L in LEADS:
            r = eval_ckpt(f"{prefix}_lead{L}", device, return_arrays=True)
            if r is None:
                print(f"  L{L}: missing — skipped", flush=True)
                store[prefix][L] = None
                continue
            c = crpss_cols(r, train_climo)
            rec = {"T": r["T"], "hss": r["hss"], "auc": r["auc"], "f1sev": r["f1sev"], **c}
            store[prefix][L] = rec
            out[key][L] = rec
            print(f"  L{L}: hss={rec['hss']:.4f}  auc={rec['auc']:.4f}  "
                  f"CRPSS[train={rec['crpss_trainclimo']:+.4f}  test={rec['crpss_testclimo']:+.4f}]  "
                  f"(test rates {c['test_climo']})", flush=True)
        print(flush=True)

    bar, pool = store["abl_bar"], store["pool1"]

    # ---- robustness read ----
    print("=" * 92)
    print("ROBUSTNESS READ (NOT a gate — pooled target is rarer; cross-world skill levels)")
    print("  ceiling holds  -> HSS/AUC similar level + same L1>L2>L3 shape (label noise NOT the cap)")
    print("  noise-limited  -> pooled HSS/AUC jump materially above original")
    print("=" * 92)
    if all(bar.get(L) and pool.get(L) for L in LEADS):
        print("  climo-free (HSS/AUC) — original-labels -> pooled-labels:")
        for met in ("hss", "auc"):
            print(f"    {met.upper():4s}: " +
                  "   ".join(f"L{L} {bar[L][met]:.3f}->{pool[L][met]:.3f}" for L in LEADS))
        print("\n  CRPSS both references (col = world's own train-climo / test-climo):")
        hdr = "    {:6s} {:>22s} {:>22s} {:>22s}".format("world", "L1", "L2", "L3")
        print(hdr)
        for prefix, st in (("orig", bar), ("pool", pool)):
            cells = []
            for L in LEADS:
                if args.crpss_climo == "train":
                    cells.append(f"{st[L]['crpss_trainclimo']:+.3f}")
                elif args.crpss_climo == "test":
                    cells.append(f"{st[L]['crpss_testclimo']:+.3f}")
                else:
                    cells.append(f"tr{st[L]['crpss_trainclimo']:+.3f}/te{st[L]['crpss_testclimo']:+.3f}")
            print("    {:6s} {:>22s} {:>22s} {:>22s}".format(prefix, *cells))
    else:
        print("  INCOMPLETE — missing checkpoints")
        out["verdict"] = "INCOMPLETE"

    os.makedirs("experiments", exist_ok=True)
    # arrays are not JSON-serialisable; they were only needed transiently
    with open("experiments/eval_pool_pilots.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nelapsed={round((time.time()-t0)/60,1)}min  saved -> experiments/eval_pool_pilots.json",
          flush=True)


if __name__ == "__main__":
    main()
