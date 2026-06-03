#!/usr/bin/env python3
"""
Print ablation results table (val HSS, all three leads).
Reads best_score from each checkpoint written by Trainer.
Run from project root: python scripts/compare_ablations.py
"""
from __future__ import annotations

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LEADS = [1, 2, 3]

ABLATIONS = [
    ("bar  mamba_dual",     "abl_bar"),
    ("A1   mamba_single",   "abl_A1_single"),
    ("A2   no_tc",          "abl_A2_no_tc"),
    ("A3   no_month_enc",   "abl_A3_no_month"),
    ("A4   no_ordinal",     "abl_A4_no_ordinal"),
    ("A5   seq_len=3",      "abl_A5_seq3"),
    ("A5   seq_len=9",      "abl_A5_seq9"),
    ("A5   seq_len=12",     "abl_A5_seq12"),
]


def load_best_hss(tag: str, lead: int) -> float | None:
    path = os.path.join("checkpoints", f"{tag}_lead{lead}", "best_model.pt")
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return float(ckpt["best_score"])


def fmt(val: float | None, ref: float | None = None) -> str:
    if val is None:
        return f"{'—':>8}"
    s = f"{val:8.4f}"
    if ref is not None and val is not None:
        d = val - ref
        arrow = "↑" if d > 0.005 else ("↓" if d < -0.005 else "→")
        s += f"({arrow}{d:+.3f})"
    return s


def main():
    # Load bar values first so we can compute deltas
    bar_hss = {lead: load_best_hss("abl_bar", lead) for lead in LEADS}

    lead_header = "".join(f"  L{l:d}{'':12}" for l in LEADS)
    print(f"\n{'Ablation':<22}{lead_header}")
    print("─" * (22 + 22 * len(LEADS)))

    for name, tag in ABLATIONS:
        row = f"{name:<22}"
        for lead in LEADS:
            hss = load_best_hss(tag, lead)
            ref = bar_hss[lead] if tag != "abl_bar" else None
            row += f"  {fmt(hss, ref)}"
        print(row)

    print()
    print("Legend: ↑/→/↓ = >+0.005 / ±0.005 / <-0.005 vs bar")
    print("        — = checkpoint not yet available")
    print()


if __name__ == "__main__":
    main()
