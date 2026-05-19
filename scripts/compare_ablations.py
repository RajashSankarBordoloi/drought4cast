#!/usr/bin/env python3
"""
Print ablation results table.
Reads best_score (val HSS) from each checkpoint saved by Trainer.
Run from project root: python scripts/compare_ablations.py
"""
from __future__ import annotations

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BAR = 0.4524
PROMOTE_THR = 0.46

ABLATIONS = [
    ("mamba_dual (bar)",       None),
    ("A1  mamba_single",       "checkpoints/abl_A1_single_stream"),
    ("A2  no TC channels",     "checkpoints/abl_A2_no_tc"),
    ("A3  no month encoding",  "checkpoints/abl_A3_no_month_enc"),
    ("A4  no ordinal loss",    "checkpoints/abl_A4_no_ordinal"),
    ("A5  seq_len=3",          "checkpoints/abl_A5_seq3"),
    ("A5  seq_len=9",          "checkpoints/abl_A5_seq9"),
    ("A5  seq_len=12",         "checkpoints/abl_A5_seq12"),
]


def load_best_hss(ckpt_dir: str) -> float | None:
    path = os.path.join(ckpt_dir, "best_model.pt")
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return float(ckpt["best_score"])


def main():
    print(f"\n{'Ablation':<28} {'val_HSS':>9} {'Δ vs bar':>10} {'Status':>12}")
    print("─" * 62)

    for name, ckpt_dir in ABLATIONS:
        if ckpt_dir is None:
            print(f"{'mamba_dual (bar)':<28} {BAR:>9.4f} {'—':>10} {'baseline':>12}")
            continue
        hss = load_best_hss(ckpt_dir)
        if hss is None:
            print(f"{name:<28} {'—':>9} {'—':>10} {'pending':>12}")
            continue
        delta  = hss - BAR
        status = ("↑ better" if delta > 0.01
                  else "→ neutral" if delta > -0.01
                  else "↓ hurt")
        print(f"{name:<28} {hss:>9.4f} {delta:>+10.4f} {status:>12}")
    print()


if __name__ == "__main__":
    main()
