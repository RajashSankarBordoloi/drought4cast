#!/usr/bin/env python3
# run_v3_viz.py
"""
Generate all 6 v3 prediction npz files (if missing) then create and
send lead-comparison figures via Telegram.

Usage:
    ./gpu_run.sh python run_v3_viz.py
    ./gpu_run.sh python run_v3_viz.py --n_dates 6 --dpi 150
    ./gpu_run.sh python run_v3_viz.py --no_telegram  # skip Telegram
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


CONFIGS = [
    ("v3_temporal", 1),
    ("v3_temporal", 2),
    ("v3_temporal", 3),
    ("v3_full",     1),
    ("v3_full",     2),
    ("v3_full",     3),
]

BASE = os.path.dirname(os.path.abspath(__file__))


def npz_path(backbone: str, lead: int) -> str:
    tag = backbone.replace("v3_", "")
    return os.path.join(BASE, f"predictions_v3_{tag}_lead{lead}.npz")


def run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=BASE)
    if result.returncode != 0:
        sys.exit(f"Command failed: {' '.join(cmd)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_dates",    type=int, default=4)
    p.add_argument("--dpi",        type=int, default=150)
    p.add_argument("--no_telegram", action="store_true")
    p.add_argument("--force_regen", action="store_true",
                   help="Re-generate npz even if it already exists")
    args = p.parse_args()

    # Step 1: generate prediction npz files (skip if already exist)
    for backbone, lead in CONFIGS:
        out = npz_path(backbone, lead)
        if os.path.exists(out) and not args.force_regen:
            print(f"  [skip] {os.path.basename(out)} already exists")
            continue
        run([
            sys.executable, "generate_predictions_v3.py",
            "--backbone", backbone,
            "--lead",     str(lead),
            "--output",   out,
        ])

    # Step 2: plot and send
    plot_cmd = [
        sys.executable, "visualization/plot_v3_lead_comparison.py",
        "--n_dates", str(args.n_dates),
        "--dpi",     str(args.dpi),
    ]
    if args.no_telegram:
        plot_cmd.append("--no_telegram")
    run(plot_cmd)


if __name__ == "__main__":
    main()
