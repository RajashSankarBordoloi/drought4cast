#!/usr/bin/env python3
# scripts/eval_trend_pilots.py
"""
Backlog 2.1(b) — SMP linear-trend forecast channel, single-seed (42) pilots.

Pilot checkpoints trend_lead{L} (branch exp/trend-channel): seed-42 mamba_dual
trained with --smp_trend_file (per-pixel causal linear-trend extrapolation of
SMP to the target month, IceNet-style; scripts/precompute_smp_trend.py).
Training protocol otherwise unchanged (val_HSS selection, val-fit T), so the
standard eval_ckpt path applies to both arms.

Reference: abl_bar_lead{L} (seed 42, same train.py recipe).

Pre-registered gate (docs/improvement_backlog.md rules 2+5, as in 1.1/1.2/1.3):
go 5-seed only if ΔCRPSS > +0.04 calibrated test CRPSS at some lead WITHOUT
regressing any primary metric (< -0.005) at any lead.

Usage:  python scripts/eval_trend_pilots.py
Output: experiments/eval_trend_pilots.json
"""
from __future__ import annotations
import json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.eval_ablations_test import eval_ckpt, LEADS  # noqa: E402

METRICS = ["hss", "crpss", "auc", "f1sev"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n", flush=True)
    t0 = time.time()
    out = {"bar_seed42": {}, "trend": {}}

    print("=== abl_bar (seed 42) ===", flush=True)
    bar = {}
    for L in LEADS:
        r = eval_ckpt(f"abl_bar_lead{L}", device)
        bar[L] = r
        out["bar_seed42"][L] = r
        print(f"  L{L}: {r}", flush=True)

    print("\n=== trend_lead{L} (seed 42, +smp_trend channel) ===", flush=True)
    for L in LEADS:
        r = eval_ckpt(f"trend_lead{L}", device)
        if r is None:
            print(f"  L{L}: missing — skipped", flush=True)
            continue
        out["trend"][L] = r
        d = {k: round(r[k] - bar[L][k], 4) for k in METRICS}
        print(f"  L{L}: " + "  ".join(
            f"{k}={r[k]:.4f}(Δ{d[k]:+.4f})" for k in METRICS), flush=True)

    # ---- gate verdict ----
    print("\n" + "=" * 80)
    print("GATE: needs ΔCRPSS > +0.04 at some lead AND no metric regression at any lead")
    print("=" * 80)
    if any(out["trend"].get(L) is None for L in LEADS):
        print("\nINCOMPLETE (missing checkpoints)")
        out["verdict"] = "INCOMPLETE"
    else:
        deltas = {L: {k: out["trend"][L][k] - bar[L][k] for k in METRICS}
                  for L in LEADS}
        clears = any(d["crpss"] > 0.04 for d in deltas.values())
        regress = [(L, k, round(d[k], 4)) for L, d in deltas.items()
                   for k in METRICS if d[k] < -0.005]
        verdict = "PASS -> 5-seed" if (clears and not regress) else "FAIL"
        print(f"\n{verdict}")
        print("  ΔCRPSS by lead: " + "  ".join(
            f"L{L}{d['crpss']:+.4f}" for L, d in deltas.items()))
        if regress:
            print(f"  regressions (<-0.005): {regress}")
        out["verdict"] = verdict

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/eval_trend_pilots.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nelapsed={round((time.time()-t0)/60,1)}min  "
          f"saved -> experiments/eval_trend_pilots.json", flush=True)


if __name__ == "__main__":
    main()
