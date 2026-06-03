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

ROW_COLORS = ["#2166ac", "#d6604d", "#1a9850"]
ROW_LABELS = [
    "Lead 3\nFeb–Jul 2018 → Oct 2018",
    "Lead 2\nMar–Aug 2018 → Oct 2018",
    "Lead 1\nApr–Sep 2018 → Oct 2018",
]
COL_HEADERS = ["Ground truth (Oct 2018)", "Forecast P(SEV)", "P(SEV) distribution"]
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


# ── Drawing helpers ─────────────────────────────────────────────────────────

def draw_class_panel(ax, class_grid: np.ndarray, mask: np.ndarray) -> None:
    """Render a 3-class drought map (SEV/MOD/ND/ocean)."""
    disp = np.where(mask, class_grid.astype(float), -1.0)
    ax.imshow(disp, cmap=GT_CMAP, norm=GT_NORM, origin="lower")
    ax.axis("off")


def draw_psev_panel(ax, probs_sev: np.ndarray, mask: np.ndarray):
    """Render P(SEV) heatmap. Returns AxesImage (used for shared colorbar)."""
    disp = np.where(mask, probs_sev, np.nan)
    im = ax.imshow(disp, cmap=PSEV_CMAP, vmin=PSEV_VMIN, vmax=PSEV_VMAX, origin="lower")
    ax.axis("off")
    return im


def draw_detection_panel(
    ax,
    probs_sev: np.ndarray,
    true_class: np.ndarray,
    mask: np.ndarray,
    thr: float = THR,
) -> dict:
    """Render TP/FP/FN detection overlay. Returns metrics dict."""
    H, W = mask.shape
    land     = mask & (true_class >= 0)
    sev      = (true_class == 0) & land
    detected = (probs_sev >= thr) & land

    rgb = np.ones((H, W, 3))
    rgb[land]              = [0.85, 0.85, 0.85]   # undetected land (grey)
    rgb[detected & ~sev]   = [1.00, 0.55, 0.00]   # FP (orange)
    rgb[sev & detected]    = [0.85, 0.10, 0.10]   # TP (red)
    rgb[sev & ~detected]   = [0.40, 0.00, 0.80]   # FN (purple)

    ax.imshow(rgb, origin="lower")
    ax.axis("off")
    return compute_metrics(probs_sev, true_class, mask, thr)


def draw_argmax_panel(
    ax,
    pred_class: np.ndarray,
    mask: np.ndarray,
    true_class: np.ndarray,
) -> None:
    """Render argmax prediction class map with argmax recall annotation."""
    disp = np.where(mask, pred_class.astype(float), -1.0)
    ax.imshow(disp, cmap=GT_CMAP, norm=GT_NORM, origin="lower")
    ax.axis("off")

    land = mask & (true_class >= 0)
    sev_true = (true_class == 0) & land
    sev_pred = (pred_class == 0) & land
    tp = int((sev_true & sev_pred).sum())
    fn = int((sev_true & ~sev_pred).sum())
    recall_argmax = tp / max(tp + fn, 1)

    ax.text(0.97, 0.04, f"Argmax recall = {recall_argmax:.2f}",
            transform=ax.transAxes, fontsize=7, fontfamily="monospace",
            ha="right", color="darkred",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.75, ec="none"),
            va="bottom")


def annotate_metrics(ax, recall: float, precision: float) -> None:
    """Overlay recall / precision text box on a detection panel."""
    ax.text(0.03, 0.04, f"recall = {recall:.2f}  prec = {precision:.2f}",
            transform=ax.transAxes, fontsize=7, fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.75, ec="none"),
            va="bottom")


def draw_histogram_panel(
    ax,
    probs_sev: np.ndarray,
    true_class: np.ndarray,
    mask: np.ndarray,
    thr: float = THR,
) -> None:
    """P(SEV) distribution for SEV vs non-SEV pixels with threshold line."""
    land = mask & (true_class >= 0)
    sev = (true_class == 0) & land
    non_sev = (true_class != 0) & land

    p_sev_pixels = probs_sev[sev]
    p_non_sev_pixels = probs_sev[non_sev]

    bins = np.linspace(0, 0.6, 25)
    ax.hist(p_non_sev_pixels, bins=bins, density=True, alpha=0.55,
            color="steelblue", label=f"Non-SEV (n={len(p_non_sev_pixels)})")
    ax.hist(p_sev_pixels, bins=bins, density=True, alpha=0.75,
            color="firebrick", label=f"SEV (n={len(p_sev_pixels)})")
    ax.axvline(thr, color="black", linestyle="--", linewidth=1.2,
               label=f"p = {thr}")

    ax.set_xlabel("P(SEV)", fontsize=7)
    ax.set_ylabel("Density", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, framealpha=0.7, loc="upper right")
    ax.set_xlim(0, 0.6)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)


# ── Data loading ─────────────────────────────────────────────────────────────

def load_data() -> dict:
    """Load all arrays needed for the case study figure.

    Returns
    -------
    dict with keys:
      "mask"       : (H, W) bool
      "gt_class"   : (H, W) int8  — observed Oct 2018 drought class
      1, 2, 3      : dicts each with:
                       probs_sev   (H, W) float32
                       pred_class  (H, W) int8
                       true_class  (H, W) int8
                       input_range str  (e.g. "Apr 2018 – Sep 2018")
                       last_state  (H, W) int8  — class at last input month
    """
    raw  = np.load(RAW_NPZ, allow_pickle=False)
    mask = raw["mask_refined"].astype(bool)
    y_raw = raw["y"].astype(np.int8)   # (492, 4949)

    with open(ONSET_JSON) as f:
        all_pairs = json.load(f)
    oct18_pairs = {p["lead"]: p for p in all_pairs if p["target_month"] == TARGET_MONTH}
    assert set(oct18_pairs.keys()) == {1, 2, 3}, \
        f"Expected Oct 2018 pairs for leads 1,2,3 — got {set(oct18_pairs.keys())}"

    data: dict = {"mask": mask}

    for lead in [1, 2, 3]:
        npz   = np.load(PRED_DIR / f"predictions_mamba_dual_lead{lead}.npz",
                        allow_pickle=True)
        dates = npz["target_dates"]
        matches = np.where(dates == "Oct 2018")[0]
        assert len(matches) == 1, f"Oct 2018 not found in lead={lead} predictions"
        idx  = int(matches[0])
        pair = oct18_pairs[lead]

        data[lead] = {
            "probs_sev":   npz["probs_sev"][idx],        # (H, W) float32
            "pred_class":  npz["pred_class"][idx],        # (H, W) int8
            "true_class":  npz["true_class"][idx],        # (H, W) int8
            "input_range": str(npz["input_ranges"][idx]),
            "last_state":  make_class_grid(y_raw[pair["t_idx"]], mask),  # (H, W)
        }

    data["gt_class"] = data[1]["true_class"]   # same target for all leads
    return data


# ── Figure assembly ──────────────────────────────────────────────────────────

def build_figure(data: dict) -> plt.Figure:
    """Assemble the 3×3 case study figure (4-column GridSpec: map | map | cb | hist)."""
    import matplotlib.gridspec as gridspec

    mask = data["mask"]

    fig = plt.figure(figsize=(13, 11))
    # 5 logical columns: GT map | P(SEV) map | colorbar strip | spacer | histogram
    # The spacer column (col 3) gives a clean gap between colorbar ticks and histogram.
    gs = gridspec.GridSpec(
        3, 5,
        figure=fig,
        width_ratios=[1, 1, 0.05, 0.12, 1.25],
        left=0.13, right=0.97, top=0.94, bottom=0.04,
        hspace=0.06, wspace=0.05,
    )

    map_axes  = [[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(3)]
    hist_axes = [fig.add_subplot(gs[r, 4]) for r in range(3)]
    cax       = fig.add_subplot(gs[:, 2])   # colorbar spans all 3 rows

    im_ref = None

    for row_i, lead in enumerate(LEADS):
        d = data[lead]

        draw_class_panel(map_axes[row_i][0], data["gt_class"], mask)

        im = draw_psev_panel(map_axes[row_i][1], d["probs_sev"], mask)
        if im_ref is None:
            im_ref = im

        draw_histogram_panel(hist_axes[row_i], d["probs_sev"], d["true_class"], mask)

    # ── Shared colorbar in its own column ──────────────────────────────────
    cb = fig.colorbar(im_ref, cax=cax)
    cb.ax.yaxis.set_ticks_position("left")
    cb.ax.yaxis.set_label_position("left")
    cb.set_label("P(SEV)", fontsize=9)
    cb.ax.tick_params(labelsize=8)

    # ── Column headers ─────────────────────────────────────────────────────
    map_axes[0][0].set_title(COL_HEADERS[0], fontsize=10, fontweight="bold", pad=6)
    map_axes[0][1].set_title(COL_HEADERS[1], fontsize=10, fontweight="bold", pad=6)
    hist_axes[0].set_title(COL_HEADERS[2], fontsize=10, fontweight="bold", pad=6)

    # ── Row spine colour bars + rotated labels ─────────────────────────────
    for row_i, (color, label) in enumerate(zip(ROW_COLORS, ROW_LABELS)):
        ax0 = map_axes[row_i][0]
        ax0.add_patch(plt.Rectangle(
            (-0.055, -0.02), 0.035, 1.04,
            transform=ax0.transAxes, color=color, clip_on=False, zorder=10,
        ))
        ax0.text(
            -0.10, 0.5, label,
            transform=ax0.transAxes, ha="center", va="center",
            rotation=90, fontsize=8, color=color, fontweight="bold",
        )

    fig.suptitle(
        "October 2018 drought — forecasts at increasing lead times",
        fontsize=12, y=0.97,
    )

    return fig


# ── Entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    print("Loading data…")
    data = load_data()
    print("Building figure…")
    fig = build_figure(data)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
