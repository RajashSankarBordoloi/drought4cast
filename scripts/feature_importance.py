#!/usr/bin/env python3
"""
Permutation feature importance for mamba_dual (5 seeds × 3 leads).

Two panels:
  1. Group-level ΔHSS: 8 semantic channel groups.
  2. Individual TC ΔHSS: 6 TC channels (ONI, IOD, PDO, MJO1/2/3) — answers H7.

Outputs:
  experiments/feature_importance/permutation_importance.json
  experiments/feature_importance/permutation_importance.png

Usage:
  python scripts/feature_importance.py [--n_repeats 3] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from config import CRISPConfig
from models.drought_mamba import DroughtMamba
from data.dataset import DroughtDataset
from data.calibration import fit_temperature, apply_temperature
from training.metrics import hss

# ── Constants ─────────────────────────────────────────────────────────────────

SEEDS = [42, 43, 44, 45, 46]
LEADS = [1, 2, 3]
NPZ   = "data/processed/preprocessed_data_seq_len_6.npz"

GROUPS: dict[str, list[int]] = {
    "spatial_weather":  list(range(0, 9)),
    "wind_direction":   list(range(9, 13)),
    "drought_history":  list(range(13, 16)),
    "smp_persistence":  [16],
    "tc_all":           list(range(17, 23)),
    "forecast_month":   list(range(23, 25)),
    "input_month":      list(range(25, 27)),
    "coordinates":      list(range(27, 31)),
}

TC_CHANNELS: dict[str, list[int]] = {
    "oni":  [17],
    "iod":  [18],
    "pdo":  [19],
    "mjo1": [20],
    "mjo2": [21],
    "mjo3": [22],
}

GROUP_LABELS = {
    "spatial_weather": "Spatial weather\n(ch 0–8)",
    "wind_direction":  "Wind direction\n(ch 9–12)",
    "drought_history": "Drought class\nhistory (ch 13–15)",
    "smp_persistence": "SMP persistence\n(ch 16)",
    "tc_all":          "TC indices (all)\n(ch 17–22)",
    "forecast_month":  "Forecast month\n(ch 23–24)",
    "input_month":     "Input month\n(ch 25–26)",
    "coordinates":     "Coordinates\n(ch 27–30)",
}

TC_LABELS = {
    "oni": "ONI\n(El Niño)", "iod": "IOD", "pdo": "PDO",
    "mjo1": "MJO RMM1", "mjo2": "MJO RMM2", "mjo3": "MJO RMM3",
}


def ckpt_path(seed: int, lead: int) -> str:
    if lead == 1:
        return f"checkpoints/v3_temporal_seed_{seed}/best_model.pt"
    return f"checkpoints/v3_temporal_lead{lead}_seed_{seed}/best_model.pt"


def build_cfg(lead: int) -> CRISPConfig:
    cfg = CRISPConfig()
    cfg.lead          = lead
    cfg.dual_stream   = True
    cfg.patch_spatial = False
    cfg.spatial_mamba = False
    return cfg


# ── Core helpers ──────────────────────────────────────────────────────────────

def preload_dataset(dataset) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Load all (x, y) pairs into memory. Returns (xs, ys) lists."""
    xs, ys = [], []
    for i in range(len(dataset)):
        x, y = dataset[i]
        xs.append(x)
        ys.append(y)
    return xs, ys


def _apply_permutation(
    xs: list[torch.Tensor],
    perm: list[int],
    channels: list[int],
) -> list[torch.Tensor]:
    """
    Return new list where xs_perm[i][channels] = xs[perm[i]][channels].
    All other channels are unchanged. Does not modify xs in place.
    """
    result = []
    for i, x in enumerate(xs):
        x_perm = x.clone()
        x_perm[channels] = xs[perm[i]][channels]
        result.append(x_perm)
    return result


@torch.no_grad()
def eval_hss(model, xs: list[torch.Tensor], ys: list[torch.Tensor],
             T, device: str) -> float:
    """Run inference on pre-loaded (xs, ys), return calibrated HSS."""
    all_logits, all_targets = [], []
    for x, y in zip(xs, ys):
        logits = model(x.unsqueeze(0).to(device))["logits"]   # (1, 3, H, W)
        all_logits.append(apply_temperature(logits, T).cpu())
        all_targets.append(y.unsqueeze(0))
    return hss(torch.cat(all_logits), torch.cat(all_targets))


@torch.no_grad()
def permuted_hss(model, xs: list[torch.Tensor], ys: list[torch.Tensor],
                 T, device: str, channels: list[int],
                 n_repeats: int = 3) -> float:
    """
    Mean HSS over n_repeats random channel permutations.
    Each repeat: xs_perm[i][channels] = xs[perm[i]][channels]
    where perm is a random permutation of sample indices.
    """
    n = len(xs)
    scores = []
    for _ in range(n_repeats):
        perm = torch.randperm(n).tolist()
        xs_perm = _apply_permutation(xs, perm, channels)
        scores.append(eval_hss(model, xs_perm, ys, T, device))
    return float(np.mean(scores))
