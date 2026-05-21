#!/usr/bin/env python3
"""
2018 drought case study figure (paper quality, 300 dpi).

4 rows × 3 columns:
  Rows: lead=3 / lead=2 / lead=1 / observed Oct 2018
  Cols: last observed state / forecast P(SEV) / detection at p≥0.20

Output: experiments/case_study_2018_paper.png
"""
from __future__ import annotations
import json
import sys
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────
BASE       = Path(__file__).resolve().parent.parent   # /home/rajashb/drought4cast
RAW_NPZ    = BASE / "data/processed/preprocessed_data_seq_len_6.npz"
PRED_DIR   = BASE
ONSET_JSON = BASE / "onset_eval_pairs.json"
OUT        = BASE / "experiments/case_study_2018_paper.png"

# ── Constants ──────────────────────────────────────────────────────────────
THR = 0.20
TARGET_MONTH = 201810   # October 2018

# class colormap: ocean=-1(white), SEV=0(red), MOD=1(orange), ND=2(green)
GT_CMAP = ListedColormap(["#ffffff", "#d73027", "#fdae61", "#1a9850"])
GT_NORM = BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5], GT_CMAP.N)

PSEV_CMAP = "YlOrRd"
PSEV_VMIN, PSEV_VMAX = 0.0, 0.5

ROW_COLORS = ["#2166ac", "#d6604d", "#1a9850", "#333333"]
ROW_LABELS = [
    "Lead 3\nFeb–Jul 2018 → Oct 2018",
    "Lead 2\nMar–Aug 2018 → Oct 2018",
    "Lead 1\nApr–Sep 2018 → Oct 2018",
    "Observed\nOct 2018",
]
COL_HEADERS = ["Last observed state", "Forecast P(SEV)", "Detection (p ≥ 0.20)"]
LEADS = [3, 2, 1]   # row 0=lead3, row 1=lead2, row 2=lead1


# ── Pure functions ──────────────────────────────────────────────────────────

def compute_metrics(
    probs_sev: np.ndarray,
    true_class: np.ndarray,
    mask: np.ndarray,
    thr: float = THR,
) -> dict:
    """Pixel-level detection metrics at a given probability threshold.

    Parameters
    ----------
    probs_sev  : (H, W) float — model P(SEV)
    true_class : (H, W) int8 — 0=SEV, 1=MOD, 2=ND, -1=ocean
    mask       : (H, W) bool — True for valid land pixels
    thr        : detection threshold

    Returns
    -------
    dict with keys: recall, precision, tp, fp, fn
    """
    land     = mask & (true_class >= 0)
    sev      = (true_class == 0) & land
    non_sev  = (true_class != 0) & land
    detected = (probs_sev >= thr) & land

    tp = int((detected & sev).sum())
    fp = int((detected & non_sev).sum())
    fn = int((~detected & sev).sum())

    recall    = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    return {"recall": float(recall), "precision": float(precision),
            "tp": tp, "fp": fp, "fn": fn}


def make_class_grid(
    y_land: np.ndarray,
    mask: np.ndarray,
    fill: int = -1,
) -> np.ndarray:
    """Map 1D land-pixel array to 2D spatial grid (H, W).

    Parameters
    ----------
    y_land : (n_land,) int8 — drought class per land pixel
    mask   : (H, W) bool   — True for land pixels (same order as y_land)
    fill   : value for ocean/invalid pixels
    """
    H, W = mask.shape
    grid = np.full((H, W), fill, dtype=np.int8)
    vr, vc = np.where(mask)
    grid[vr, vc] = y_land
    return grid
