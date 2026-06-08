#!/usr/bin/env python3
"""
Compare mamba_layers=1 (bar) vs mamba_layers=2 vs mamba_layers=3
at all 3 leads, single-seed (seed 42), val set.

Reads best_model.pt from each checkpoint dir and reports val_HSS and val_CRPSS.

Run: python scripts/compare_mamba_depth.py
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LEADS  = [1, 2, 3]

# (label, lead → ckpt_path)
def bar_path(lead):
    if lead == 1:
        return "checkpoints/mamba_dual_seed_42/best_model.pt"
    return f"checkpoints/mamba_dual_lead{lead}_seed_42/best_model.pt"

def exp_path(layers, lead):
    if lead == 1:
        return f"checkpoints/mamba_dual_depth{layers}_lead{lead}_seed_42/best_model.pt"
    return f"checkpoints/mamba_dual_lead{lead}_depth{layers}_lead{lead}_seed_42/best_model.pt"


def load_scores(path):
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "epoch":      ck.get("epoch", "?"),
        "val_HSS":    ck.get("best_score", float("nan")),
        "val_CRPSS":  ck.get("val_crpss", float("nan")),
        "val_CRPS":   ck.get("val_crps",  float("nan")),
        "temperature": ck.get("temperature", None),
    }


def main():
    print(f"\n{'='*70}")
    print(f"{'mamba_layers depth comparison — seed 42, val set':^70}")
    print(f"{'='*70}")
    print(f"\n{'Lead':>5}  {'Config':>16}  {'val_HSS':>9}  {'Δ vs bar':>9}  {'val_CRPSS':>10}  {'epoch':>6}")
    print("-" * 70)

    for lead in LEADS:
        bar = load_scores(bar_path(lead))
        if bar is None:
            print(f"  L{lead}  BAR not found: {bar_path(lead)}")
            continue
        bar_hss = bar["val_HSS"]
        bar_crpss = bar["val_CRPSS"]
        print(f"  L{lead}  {'layers=1 (bar)':>16}  {bar_hss:>9.4f}  {'—':>9}  {bar_crpss:>10.4f}  {bar['epoch']:>6}")

        for layers in [2, 3]:
            path = exp_path(layers, lead)
            sc = load_scores(path)
            if sc is None:
                print(f"  L{lead}  {'layers='+str(layers):>16}  {'MISSING':>9}  {'':>9}  {'':>10}  {'':>6}  ({path})")
                continue
            d_hss = sc["val_HSS"] - bar_hss
            sign = "+" if d_hss >= 0 else ""
            print(f"  L{lead}  {'layers='+str(layers):>16}  {sc['val_HSS']:>9.4f}  {sign}{d_hss:>+8.4f}  {sc['val_CRPSS']:>10.4f}  {sc['epoch']:>6}")
        print()

    print("=" * 70)
    print("\nVerdict guide:")
    print("  ΔHSS > +0.010 at L2 or L3 → worth 5-seed run")
    print("  ΔHSS within ±0.006        → within noise, data ceiling confirmed")
    print("  ΔHSS negative             → depth hurts (overfitting or optimization issue)")


if __name__ == "__main__":
    main()
