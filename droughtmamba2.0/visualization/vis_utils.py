# visualization/vis_utils.py

"""
Shared visualization utilities.
Handles mask application, India shape rendering, and common map styling.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from typing import Optional, Tuple


# -- Drought category thresholds (Svoboda et al. 2002) -----------------
# Target y is Gaussian CDF of standardized soil moisture -> [0, 1]
# These are soil moisture PERCENTILE thresholds (already in [0,1] space)
DROUGHT_CATEGORIES = {
    "ND": {"range": (0.30, 1.01), "label": "No Drought",       "color": "#FFFFFF"},
    "D0": {"range": (0.20, 0.30), "label": "Abnormally Dry",   "color": "#FFFF00"},
    "D1": {"range": (0.10, 0.20), "label": "Moderate Drought",  "color": "#FCD37F"},
    "D2": {"range": (0.05, 0.10), "label": "Severe Drought",    "color": "#FFAA00"},
    "D3": {"range": (0.03, 0.05), "label": "Extreme Drought",   "color": "#E60000"},
    "D4": {"range": (0.00, 0.03), "label": "Exceptional Drought","color": "#730000"},
}

# Thresholds in ascending order for np.digitize
CAT_THRESHOLDS = [0.03, 0.05, 0.10, 0.20, 0.30]  # boundaries
CAT_LABELS = ["D4", "D3", "D2", "D1", "D0", "ND"]  # bin 0=D4, ..., 5=ND
CAT_COLORS = ["#730000", "#E60000", "#FFAA00", "#FCD37F", "#FFFF00", "#FFFFFF"]


def apply_mask(data_2d: np.ndarray, mask: np.ndarray) -> np.ma.MaskedArray:
    """Apply land mask: ocean pixels become masked (transparent in imshow)."""
    return np.ma.masked_where(~mask, data_2d)


def classify_drought(smp: np.ndarray) -> np.ndarray:
    """
    Classify SMP (soil moisture percentile in [0,1]) into drought categories.
    Returns integer array: 0=D4, 1=D3, 2=D2, 3=D1, 4=D0, 5=ND.
    """
    return np.digitize(smp, CAT_THRESHOLDS, right=True)


def get_drought_cmap() -> Tuple[mcolors.ListedColormap, mcolors.BoundaryNorm]:
    """Custom discrete colormap for drought categories (D4->ND)."""
    cmap = mcolors.ListedColormap(CAT_COLORS)
    bounds = [0, 1, 2, 3, 4, 5, 6]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    return cmap, norm


def get_continuous_cmap():
    """Brown->White->Teal diverging colormap for SPI/SMP [0, 1]."""
    colors_list = [
        "#730000",  # 0.00 -- exceptional drought
        "#E60000",  # 0.10
        "#FFAA00",  # 0.20
        "#FCD37F",  # 0.30
        "#FFFFCC",  # 0.40
        "#FFFFFF",  # 0.50 -- normal
        "#D5EFCF",  # 0.60
        "#87CEAB",  # 0.70
        "#45A576",  # 0.80
        "#1B7837",  # 0.90
        "#00441B",  # 1.00 -- very wet
    ]
    cmap = mcolors.LinearSegmentedColormap.from_list("drought_smp", colors_list, N=256)
    return cmap


def get_drought_legend_patches():
    """Legend patches for drought category maps."""
    patches = []
    for cat in ["ND", "D0", "D1", "D2", "D3", "D4"]:
        info = DROUGHT_CATEGORIES[cat]
        lo, hi = info["range"]
        patches.append(Patch(
            facecolor=info["color"], edgecolor="black", linewidth=0.5,
            label=f'{cat}: {info["label"]}'
        ))
    return patches


def style_map_axis(ax, title: str = "", fontsize: int = 11):
    """Remove axis ticks, add thin border, set title."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color("#888888")
    if title:
        ax.set_title(title, fontsize=fontsize, fontweight="bold", pad=6)


def add_metrics_text(ax, metrics: dict, x: float = 0.02, y: float = 0.02,
                     fontsize: int = 7):
    """Add compact metrics annotation at bottom-left of axis."""
    parts = []
    if "rmse" in metrics:
        parts.append(f"RMSE={metrics['rmse']:.4f}")
    if "anomaly_corr" in metrics:
        parts.append(f"ACC={metrics['anomaly_corr']:.4f}")
    if "extreme_recall" in metrics:
        parts.append(f"Recall={metrics['extreme_recall']:.3f}")
    text = "  |  ".join(parts)
    ax.text(x, y, text, transform=ax.transAxes, fontsize=fontsize,
            verticalalignment="bottom", fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="#cccccc", alpha=0.85))
