#!/usr/bin/env python3
# scripts/eval_multiscale_pilots.py
"""
Backlog 2.3 — multi-timescale SPI/SPEI channels, single-seed (42) pilots.

Pilot checkpoints multiscale_lead{L} (branch exp/multiscale-channels): seed-42
mamba_dual trained with --multiscale_file (6 channels: 3/6/12-month z-scored
precip + water-balance accumulations; scripts/precompute_multiscale.py).
Training protocol otherwise unchanged (val_HSS selection, val-fit T), so the
standard eval_ckpt path applies.

Reference: abl_bar_lead{L} (seed 42). Pre-registered gate (docs/improvement_
backlog.md rules 2+5, as in all prior pilots): go 5-seed only if ΔCRPSS > +0.04
calibrated test CRPSS at some lead WITHOUT regressing any primary metric
(< -0.005) at any lead.

Usage:  python scripts/eval_multiscale_pilots.py
Output: experiments/eval_multiscale_pilots.json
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
    out = {"bar_seed42": {}, "multiscale": {}}

    print("=== abl_bar (seed 42) ===", flush=True)
    bar = {}
    for L in LEADS:
        r = eval_ckpt(f"abl_bar_lead{L}", device)
        bar[L] = r
        out["bar_seed42"][L] = r
        print(f"  L{L}: {r}", flush=True)

    print("\n=== multiscale_lead{L} (seed 42, +6 SPI/SPEI channels) ===", flush=True)
    for L in LEADS:
        r = eval_ckpt(f"multiscale_lead{L}", device)
        if r is None:
            print(f"  L{L}: missing — skipped", flush=True)
            continue
        out["multiscale"][L] = r
        d = {k: round(r[k] - bar[L][k], 4) for k in METRICS}
        print(f"  L{L}: " + "  ".join(
            f"{k}={r[k]:.4f}(Δ{d[k]:+.4f})" for k in METRICS), flush=True)

    # ---- gate verdict ----
    print("\n" + "=" * 80)
    print("GATE: needs ΔCRPSS > +0.04 at some lead AND no metric regression at any lead")
    print("=" * 80)
    if any(out["multiscale"].get(L) is None for L in LEADS):
        print("\nINCOMPLETE (missing checkpoints)")
        out["verdict"] = "INCOMPLETE"
    else:
        deltas = {L: {k: out["multiscale"][L][k] - bar[L][k] for k in METRICS}
                  for L in LEADS}
        clears = any(d["crpss"] > 0.04 for d in deltas.values())
        regress = [(L, k, round(d[k], 4)) for L, d in deltas.items()
                   for k in METRICS if d[k] < -0.005]
        verdict = "PASS -> 5-seed" if (clears and not regress) else "FAIL"
        print(f"\n{verdict}")
        print("  ΔCRPSS by lead: " + "  ".join(
            f"L{L}{d['crpss']:+.4f}" for L, d in deltas.items()))
        print("  ΔHSS by lead:   " + "  ".join(
            f"L{L}{d['hss']:+.4f}" for L, d in deltas.items()))
        if regress:
            print(f"  regressions (<-0.005): {regress}")
        out["verdict"] = verdict

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/eval_multiscale_pilots.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nelapsed={round((time.time()-t0)/60,1)}min  "
          f"saved -> experiments/eval_multiscale_pilots.json", flush=True)


if __name__ == "__main__":
    main()
