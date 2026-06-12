#!/usr/bin/env python3
# scripts/eval_ordlam_pilots.py
"""
Backlog 1.2 — ordinal_lambda sweep, single-seed pilot scoring.

Pilots: lambda in {0.75, 3.0} x leads {1,2,3}, seed 42 (jobs 50413-50418,
branch exp/ordinal-lambda-sweep). Reference: abl_bar_lead{L} (seed 42, same
train.py recipe, lambda=1.5).

Pre-registered gate (docs/improvement_backlog.md 1.2): go 5-seed only if a
pilot clears +0.04 calibrated CRPSS at some lead WITHOUT regressing any
primary metric at any lead.

Usage:  python scripts/eval_ordlam_pilots.py
Output: experiments/eval_ordlam_pilots.json
"""
from __future__ import annotations
import json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.eval_ablations_test import eval_ckpt, LEADS  # noqa: E402

VARIANTS = [
    ("lambda=0.75", "ordlam075"),
    ("lambda=3.0",  "ordlam30"),
]
METRICS = ["hss", "crpss", "auc", "f1sev"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n", flush=True)
    t0 = time.time()
    out = {"bar_seed42": {}, "pilots": {}}

    print("=== abl_bar (seed 42, lambda=1.5) ===", flush=True)
    bar = {}
    for L in LEADS:
        r = eval_ckpt(f"abl_bar_lead{L}", device)
        bar[L] = r
        out["bar_seed42"][L] = r
        print(f"  L{L}: {r}", flush=True)

    for label, prefix in VARIANTS:
        out["pilots"][label] = {}
        print(f"\n=== {label} ({prefix}) ===", flush=True)
        for L in LEADS:
            r = eval_ckpt(f"{prefix}_lead{L}", device)
            out["pilots"][label][L] = r
            if r and bar[L]:
                d = {k: round(r[k] - bar[L][k], 4) for k in METRICS}
                print(f"  L{L}: " + "  ".join(
                    f"{k}={r[k]:.4f}(Δ{d[k]:+.4f})" for k in METRICS), flush=True)

    # ---- gate verdict ----
    print("\n" + "=" * 80)
    print("GATE: needs ΔCRPSS > +0.04 at some lead AND no metric regression at any lead")
    print("=" * 80)
    for label, _ in VARIANTS:
        deltas = {L: {k: out["pilots"][label][L][k] - bar[L][k] for k in METRICS}
                  for L in LEADS if out["pilots"][label][L] and bar[L]}
        clears = any(d["crpss"] > 0.04 for d in deltas.values())
        regress = [(L, k, round(d[k], 4)) for L, d in deltas.items()
                   for k in METRICS if d[k] < -0.005]
        verdict = "PASS -> 5-seed" if (clears and not regress) else "FAIL"
        print(f"\n{label}: {verdict}")
        print(f"  ΔCRPSS by lead: " + "  ".join(
            f"L{L}{d['crpss']:+.4f}" for L, d in deltas.items()))
        if regress:
            print(f"  regressions (<-0.005): {regress}")
        out["pilots"][label]["verdict"] = verdict

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/eval_ordlam_pilots.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nelapsed={round((time.time()-t0)/60,1)}min  "
          f"saved -> experiments/eval_ordlam_pilots.json", flush=True)


if __name__ == "__main__":
    main()
