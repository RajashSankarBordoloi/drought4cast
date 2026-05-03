#!/usr/bin/env python3
"""
Continuous SMP drought map comparison: Observed vs Predicted.

NEW FEATURE:
    --date "Aug 2018"

Allows plotting a specific timestep by its target month/year without
breaking the existing --samples workflow.

Usage examples:

# Original behaviour (unchanged)
python visualization/plot_continuous.py \
    --predictions predictions.npz \
    --output_dir figures \
    --samples 0 5 10

# Plot a specific month
python visualization/plot_continuous.py \
    --predictions predictions.npz \
    --output_dir figures \
    --date "Aug 2018"
"""

from __future__ import annotations

import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from visualization.vis_utils import (
    apply_mask,
    get_continuous_cmap,
    style_map_axis,
    add_metrics_text,
)


def compute_sample_metrics(pred, target, mask, threshold=0.2):
    p = pred[mask]
    t = target[mask]

    rmse = np.sqrt(np.mean((p - t) ** 2))

    t_mean = t.mean()
    pa, ta = p - t_mean, t - t_mean
    pa -= pa.mean()
    ta -= ta.mean()

    acc = np.sum(pa * ta) / (np.sqrt(np.sum(pa**2) * np.sum(ta**2)) + 1e-8)

    extreme = t < threshold
    n_ext = extreme.sum()

    if n_ext > 0:
        recall = ((p < threshold) & extreme).sum() / n_ext
    else:
        recall = float("nan")

    return {"rmse": rmse, "anomaly_corr": acc, "extreme_recall": recall}


def plot_sample(pred_2d, target_2d, mask, input_range, target_date,
                metrics, save_path, dpi=200):

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5),
                             gridspec_kw={"wspace": 0.08})

    cmap = get_continuous_cmap()

    obs_masked = apply_mask(target_2d, mask)
    pred_masked = apply_mask(pred_2d, mask)

    for ax, data, title in [
        (axes[0], obs_masked, "Observed"),
        (axes[1], pred_masked, "Predicted"),
    ]:
        im = ax.imshow(
            data,
            cmap=cmap,
            vmin=0,
            vmax=1,
            interpolation="nearest",
            aspect="equal",
            origin="lower",
        )
        style_map_axis(ax, title, fontsize=13)
        ax.set_facecolor("#E8E8E8")

    add_metrics_text(axes[1], metrics, fontsize=8)

    cbar_ax = fig.add_axes([0.92, 0.18, 0.015, 0.60])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation="vertical")

    cbar.set_label("Soil Moisture Percentile (SMP)", fontsize=10)
    cbar.set_ticks([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        f"Drought Forecast -- Target: {target_date}\nInput: {input_range}",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    fig.savefig(save_path, dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none")

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output_dir", default="figures")

    parser.add_argument("--samples", nargs="*", type=int, default=None)

    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help='Target month to plot (example: "Aug 2018")'
    )

    parser.add_argument("--dpi", type=int, default=200)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    data = np.load(args.predictions, allow_pickle=True)

    preds = data["predictions"]
    targets = data["targets"]
    mask = data["mask"]

    input_ranges = list(data["input_ranges"])
    target_dates = list(data["target_dates"])

    N = preds.shape[0]

    print(f"Loaded {N} samples")

    # --- Date lookup mode -------------------------------------------------

    if args.date is not None:

        if args.date not in target_dates:
            print("\nAvailable dates:\n")
            for d in target_dates[:20]:
                print(d)
            raise ValueError(f"\nDate '{args.date}' not found.")

        idx = target_dates.index(args.date)

        print(f"Found date {args.date} at sample index {idx}")

        m = compute_sample_metrics(preds[idx, 0], targets[idx, 0], mask)

        path = os.path.join(
            args.output_dir,
            f"continuous_{args.date.replace(' ', '_')}.png"
        )

        plot_sample(
            preds[idx, 0],
            targets[idx, 0],
            mask,
            input_ranges[idx],
            target_dates[idx],
            m,
            path,
            args.dpi,
        )

        print(f"Saved {path}")
        return

    # --- Original behaviour (unchanged) ----------------------------------

    if args.samples is None:
        args.samples = list(np.linspace(0, N - 1, min(8, N), dtype=int))

    for idx in args.samples:

        m = compute_sample_metrics(preds[idx, 0], targets[idx, 0], mask)

        path = os.path.join(
            args.output_dir,
            f"continuous_sample_{idx:03d}.png"
        )

        plot_sample(
            preds[idx, 0],
            targets[idx, 0],
            mask,
            input_ranges[idx],
            target_dates[idx],
            m,
            path,
            args.dpi,
        )

        print(f"Saved {path}")


if __name__ == "__main__":
    main()