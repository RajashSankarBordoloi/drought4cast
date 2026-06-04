#!/usr/bin/env python3
"""
Evaluate 5-seed IB-1+IB-3 combined run vs 5-seed bar.

Bar checkpoints: checkpoints/mamba_dual_seed_{42..46}/        (lead=1)
                 checkpoints/mamba_dual_lead2_seed_{42..46}/  (lead=2)
                 checkpoints/mamba_dual_lead3_seed_{42..46}/  (lead=3)
IB13 checkpoints: checkpoints/ib13_seed{s}_lead{l}/

Run from project root: python scripts/eval_ib13.py
"""
from __future__ import annotations

import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SEEDS = [42, 43, 44, 45, 46]
LEADS = [1, 2, 3]

BAR_CKPT = {
    1: "checkpoints/mamba_dual_seed_{s}",
    2: "checkpoints/mamba_dual_lead2_seed_{s}",
    3: "checkpoints/mamba_dual_lead3_seed_{s}",
}
IB13_CKPT = "checkpoints/ib13_seed{s}_lead{l}"


def load_hss(pattern: str, s: int, l: int) -> float | None:
    p = os.path.join(pattern.format(s=s, l=l), "best_model.pt")
    if not os.path.exists(p):
        return None
    c = torch.load(p, map_location="cpu", weights_only=False)
    return float(c["best_score"])


def collect(pattern: str, lead: int) -> list:
    return [load_hss(pattern, s, lead) for s in SEEDS]


def fmt_cell(vals, ref_vals=None):
    ok = [v for v in vals if v is not None]
    if not ok:
        return f"{'—':>24}"
    m, s = np.mean(ok), np.std(ok)
    base = f"{m:.4f}±{s:.4f}"
    if ref_vals is not None:
        rok = [v for v in ref_vals if v is not None]
        if rok and len(ok) == len(rok):
            d = np.mean(ok) - np.mean(rok)
            arrow = "↑" if d > 0.005 else ("↓" if d < -0.005 else "→")
            base += f" {arrow}{d:+.3f}"
    n_done = len(ok)
    if n_done < len(vals):
        base += f" ({n_done}/{len(vals)})"
    return f"{base:>24}"


def main():
    bar  = {l: collect(BAR_CKPT[l], l)  for l in LEADS}
    ib13 = {l: collect(IB13_CKPT, l)    for l in LEADS}

    print(f"\n{'':22} {'L1':>24} {'L2':>24} {'L3':>24}")
    print("─" * 94)
    print(f"{'bar (5-seed)':<22}", end="")
    for l in LEADS:
        print(fmt_cell(bar[l]), end="")
    print()
    print(f"{'IB-1+IB-3 (5-seed)':<22}", end="")
    for l in LEADS:
        print(fmt_cell(ib13[l], bar[l]), end="")
    print()
    print()

    print("Per-seed:")
    print(f"  {'seed':<5}", end="")
    for l in LEADS:
        print(f"  {'bar_L'+str(l):>8} {'ib13_L'+str(l):>9}", end="")
    print()
    for i, s in enumerate(SEEDS):
        print(f"  {s:<5}", end="")
        for l in LEADS:
            bv = bar[l][i];  iv = ib13[l][i]
            print(f"  {bv:.4f}" if bv else f"  {'—':>6}", end="")
            print(f"  {iv:.4f}" if iv else f"  {'—':>7}", end="")
        print()

    print()
    print("Merge verdict (must not regress any lead):")
    for l in LEADS:
        b = [v for v in bar[l] if v is not None]
        c = [v for v in ib13[l] if v is not None]
        if not b or not c or len(c) < len(SEEDS):
            print(f"  L{l}: PENDING ({len(c)}/{len(SEEDS)} seeds done)")
            continue
        d = np.mean(c) - np.mean(b)
        v = "PASS (improvement)" if d > 0.005 else ("PASS (neutral)" if d > -0.005 else "FAIL")
        print(f"  L{l}: Δ={d:+.4f}  →  {v}")
    print()


if __name__ == "__main__":
    main()
