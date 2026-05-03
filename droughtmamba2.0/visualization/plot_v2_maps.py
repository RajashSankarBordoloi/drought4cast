#!/usr/bin/env python3
# visualization/plot_v2_maps.py
"""
Visualize DroughtNetV2 predictions vs ground truth.

Creates a 3-panel figure for each requested date:
  Panel 1: Ground truth 3-class (SEV / MOD / ND)
  Panel 2: Predicted 3-class (argmax of calibrated ensemble probs)
  Panel 3: Ensemble P(SEV) probability [0, 1]

The predictions_v2.npz file must be generated first:
    ./gpu_run.sh python generate_predictions_v2.py

Usage:
    # Single month
    python visualization/plot_v2_maps.py --date "Jul 2018"

    # All 71 test months
    python visualization/plot_v2_maps.py --all

    # 8 evenly-spaced samples (default)
    python visualization/plot_v2_maps.py

    # Specific sample indices
    python visualization/plot_v2_maps.py --samples 0 10 20 50 70
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from visualization.vis_utils import style_map_axis


# ── Colormaps ────────────────────────────────────────────────────────────────

# 3-class: SEV (deep red) | MOD (amber) | ND (white)
CLASS_COLORS = ["#C0392B", "#F39C12", "#ECF0F1"]
CLASS_LABELS = ["SEV  (<10th pct)", "MOD  (10–30th pct)", "ND   (≥30th pct)"]

# P(SEV): white → yellow → orange → red → dark red
PSEV_COLORS  = ["#FFFFFF", "#FEF0D9", "#FDCC8A", "#FC8D59", "#E34A33", "#B30000"]
PSEV_CMAP    = mcolors.LinearSegmentedColormap.from_list(
    "psev", PSEV_COLORS, N=256
)


def _class_cmap_norm():
    cmap = mcolors.ListedColormap(CLASS_COLORS)
    norm = mcolors.BoundaryNorm([0, 1, 2, 3], cmap.N)
    return cmap, norm


# ── Per-sample metrics ───────────────────────────────────────────────────────

def _sample_metrics(pred_cls: np.ndarray, true_cls: np.ndarray,
                    mask: np.ndarray) -> dict:
    """Compute per-map metrics over valid land pixels."""
    p = pred_cls[mask].astype(int)
    t = true_cls[mask].astype(int)
    valid = t != -1
    p, t = p[valid], t[valid]

    acc        = (p == t).mean()
    sev_true   = (t == 0)
    sev_recall = ((p == 0) & sev_true).sum() / max(sev_true.sum(), 1)
    mod_true   = (t == 1)
    mod_recall = ((p == 1) & mod_true).sum() / max(mod_true.sum(), 1)
    n_sev      = sev_true.sum()
    n_land     = len(t)
    return {
        "acc":        acc,
        "sev_recall": sev_recall,
        "mod_recall": mod_recall,
        "n_sev":      n_sev,
        "n_land":     n_land,
    }


# ── Main plotting function ────────────────────────────────────────────────────

def plot_v2_sample(pred_cls_2d: np.ndarray, true_cls_2d: np.ndarray,
                   psev_2d: np.ndarray, mask: np.ndarray,
                   input_range: str, target_date: str,
                   save_path: str, dpi: int = 200) -> None:
    """
    3-panel figure: ground truth class | predicted class | P(SEV).

    pred_cls_2d / true_cls_2d : (H, W) int8  — 0=SEV, 1=MOD, 2=ND, -1=ocean
    psev_2d                    : (H, W) float32 — ensemble P(SEV) in [0, 1]
    mask                       : (H, W) bool    — True = valid land pixel
    """
    cmap_cls, norm_cls = _class_cmap_norm()
    metrics = _sample_metrics(pred_cls_2d, true_cls_2d, mask)

    def _prep_class(arr: np.ndarray) -> np.ma.MaskedArray:
        out = arr.astype(float)
        out[~mask] = np.nan
        return np.ma.masked_invalid(out)

    obs_disp  = _prep_class(true_cls_2d)
    pred_disp = _prep_class(pred_cls_2d)
    psev_disp = np.ma.masked_where(~mask, psev_2d)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8),
                             gridspec_kw={"wspace": 0.05})

    imshow_kw = dict(interpolation="nearest", aspect="equal", origin="lower")

    # Panel 1: Ground truth
    axes[0].imshow(obs_disp, cmap=cmap_cls, norm=norm_cls, **imshow_kw)
    axes[0].set_facecolor("#B0B0B0")
    style_map_axis(axes[0], "Ground Truth", fontsize=12)

    # Panel 2: Predicted class
    axes[1].imshow(pred_disp, cmap=cmap_cls, norm=norm_cls, **imshow_kw)
    axes[1].set_facecolor("#B0B0B0")
    style_map_axis(axes[1], "Predicted (ensemble argmax)", fontsize=12)

    metrics_txt = (
        f"Accuracy:    {metrics['acc']:.1%}\n"
        f"SEV recall:  {metrics['sev_recall']:.1%}  "
        f"(n={metrics['n_sev']})\n"
        f"MOD recall:  {metrics['mod_recall']:.1%}"
    )
    axes[1].text(
        0.02, 0.02, metrics_txt,
        transform=axes[1].transAxes, fontsize=7.5,
        fontfamily="monospace", verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor="#cccccc", alpha=0.92),
    )

    # Panel 3: P(SEV) probability
    im = axes[2].imshow(psev_disp, cmap=PSEV_CMAP, vmin=0, vmax=1, **imshow_kw)
    axes[2].set_facecolor("#B0B0B0")
    style_map_axis(axes[2], "P(SEV) — calibrated ensemble", fontsize=12)

    # Colorbar for P(SEV) panel
    cbar_ax = fig.add_axes([0.927, 0.15, 0.012, 0.65])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("P(SEV)", fontsize=9)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.ax.tick_params(labelsize=8)

    # Class legend (shared for panels 1+2), positioned top-left of figure
    patches = [
        mpatches.Patch(facecolor=c, edgecolor="#555555", linewidth=0.6, label=l)
        for c, l in zip(CLASS_COLORS, CLASS_LABELS)
    ]
    fig.legend(
        handles=patches,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.97),
        fontsize=8,
        frameon=True,
        fancybox=False,
        edgecolor="#aaaaaa",
        title="Class",
        title_fontsize=8.5,
    )

    fig.suptitle(
        f"DroughtNetV2  |  Target: {target_date}  |  Input: {input_range}",
        fontsize=12, fontweight="bold", y=1.01,
    )

    fig.savefig(save_path, dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  Saved {save_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="predictions_v2.npz")
    parser.add_argument("--output_dir",  default="figures/v2")
    parser.add_argument("--date",    type=str, default=None,
                        help='Single target month, e.g. "Jul 2018"')
    parser.add_argument("--all",     action="store_true",
                        help="Generate all test-set months (71 maps)")
    parser.add_argument("--samples", nargs="*", type=int, default=None,
                        help="Specific sample indices (0-based)")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.predictions):
        raise FileNotFoundError(
            f"{args.predictions} not found.\n"
            "Run first:  ./gpu_run.sh python generate_predictions_v2.py"
        )

    data = np.load(args.predictions, allow_pickle=True)

    pred_class   = data["pred_class"]               # (N, H, W) int8
    true_class   = data["true_class"]               # (N, H, W) int8
    probs_sev    = data["probs_sev"]                # (N, H, W) float32
    mask         = data["mask"].astype(bool)        # (H, W)
    target_dates = list(data["target_dates"])
    input_ranges = list(data["input_ranges"])

    N = pred_class.shape[0]
    print(f"Loaded {N} test samples.")
    print(f"Date range: {target_dates[0]} … {target_dates[-1]}")

    # Determine which samples to plot
    if args.date is not None:
        if args.date not in target_dates:
            print("\nAvailable dates:")
            for d in target_dates:
                print(f"  {d}")
            raise ValueError(f"Date '{args.date}' not found in {args.predictions}")
        indices = [target_dates.index(args.date)]
    elif args.all:
        indices = list(range(N))
    elif args.samples is not None:
        indices = args.samples
    else:
        # Default: 8 evenly spaced
        indices = list(np.linspace(0, N - 1, min(8, N), dtype=int))

    print(f"Plotting {len(indices)} map(s) → {args.output_dir}/")

    for idx in indices:
        fname = f"v2_{target_dates[idx].replace(' ', '_')}.png"
        save_path = os.path.join(args.output_dir, fname)
        plot_v2_sample(
            pred_class[idx],
            true_class[idx],
            probs_sev[idx],
            mask,
            input_ranges[idx],
            target_dates[idx],
            save_path,
            args.dpi,
        )

    print(f"\nDone. {len(indices)} figure(s) in {args.output_dir}/")


if __name__ == "__main__":
    main()
