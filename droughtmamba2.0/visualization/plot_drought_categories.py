#!/usr/bin/env python3
"""
Drought category thresholded maps: ND / D0 / D1 / D2 / D3 / D4.

NEW FEATURE
-----------
--date "Aug 2018"

Allows plotting a specific timestep using its target date.

Examples
--------

# Original behaviour (unchanged)
python visualization/plot_drought_categories.py \
    --predictions predictions.npz \
    --samples 0 5 10

# Plot a specific month
python visualization/plot_drought_categories.py \
    --predictions predictions.npz \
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
    classify_drought,
    get_drought_cmap,
    get_drought_legend_patches,
    style_map_axis,
    CAT_LABELS,
    DROUGHT_CATEGORIES,
)


def compute_categorical_metrics(pred_cat, obs_cat, mask):

    p = pred_cat[mask]
    o = obs_cat[mask]

    exact_match = (p == o).mean()

    within_1 = (np.abs(p.astype(int) - o.astype(int)) <= 1).mean()

    obs_drought = o < 5
    pred_drought = p < 5

    tp = (pred_drought & obs_drought).sum()
    fn = (~pred_drought & obs_drought).sum()
    fp = (pred_drought & ~obs_drought).sum()

    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)

    obs_severe = o <= 2
    pred_severe = p <= 2

    severe_tp = (pred_severe & obs_severe).sum()

    severe_recall = severe_tp / max(obs_severe.sum(), 1)

    return {
        "cat_accuracy": exact_match,
        "within_1_cat": within_1,
        "drought_recall": recall,
        "drought_precision": precision,
        "severe_recall": severe_recall,
    }


def plot_category_sample(pred_2d, target_2d, mask,
                         input_range, target_date,
                         save_path, dpi=200):

    obs_cat = classify_drought(target_2d)
    pred_cat = classify_drought(pred_2d)

    obs_masked = apply_mask(obs_cat.astype(float), mask)
    pred_masked = apply_mask(pred_cat.astype(float), mask)

    cmap, norm = get_drought_cmap()

    cat_metrics = compute_categorical_metrics(pred_cat, obs_cat, mask)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.5),
                             gridspec_kw={"wspace": 0.06})

    for ax, data, title in [
        (axes[0], obs_masked, "Observed"),
        (axes[1], pred_masked, "Predicted"),
    ]:
        ax.imshow(data, cmap=cmap, norm=norm,
                  interpolation="nearest",
                  aspect="equal",
                  origin="lower")

        style_map_axis(ax, title, fontsize=13)

        ax.set_facecolor("#E8E8E8")

    text_lines = [
        f"Cat Acc: {cat_metrics['cat_accuracy']:.1%}",
        f"+/-1 Cat: {cat_metrics['within_1_cat']:.1%}",
        f"D Recall: {cat_metrics['drought_recall']:.1%}",
        f"Sev Recall: {cat_metrics['severe_recall']:.1%}",
    ]

    axes[1].text(
        0.02,
        0.02,
        "\n".join(text_lines),
        transform=axes[1].transAxes,
        fontsize=7.5,
        fontfamily="monospace",
        verticalalignment="bottom",
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="white",
            edgecolor="#cccccc",
            alpha=0.9,
        ),
    )

    legend_patches = get_drought_legend_patches()

    fig.legend(
        handles=legend_patches,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.5),
        fontsize=9,
        frameon=True,
        fancybox=True,
        edgecolor="#aaaaaa",
        title="Category",
        title_fontsize=10,
    )

    fig.suptitle(
        f"Drought Category Map -- Target: {target_date}\nInput: {input_range}",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    fig.savefig(save_path, dpi=dpi,
                bbox_inches="tight",
                facecolor="white",
                edgecolor="none")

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

    parser.add_argument("--individual", action="store_true")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    data = np.load(args.predictions, allow_pickle=True)

    preds = data["predictions"]
    targets = data["targets"]
    mask = data["mask"].astype(bool)

    input_ranges = list(data["input_ranges"])
    target_dates = list(data["target_dates"])

    N = preds.shape[0]

    print(f"Loaded {N} samples")

    # --- Date lookup mode ---------------------------------------------

    if args.date is not None:

        if args.date not in target_dates:

            print("\nAvailable dates (first 20):\n")

            for d in target_dates[:20]:
                print(d)

            raise ValueError(f"\nDate '{args.date}' not found")

        idx = target_dates.index(args.date)

        print(f"Found date {args.date} at sample index {idx}")

        path = os.path.join(
            args.output_dir,
            f"category_{args.date.replace(' ', '_')}.png"
        )

        plot_category_sample(
            preds[idx, 0],
            targets[idx, 0],
            mask,
            input_ranges[idx],
            target_dates[idx],
            path,
            args.dpi,
        )

        print(f"Saved {path}")

        return

    # --- Original behaviour ------------------------------------------

    if args.samples is None:
        args.samples = list(np.linspace(0, N - 1, min(8, N), dtype=int))

    if args.individual:

        for idx in args.samples:

            path = os.path.join(
                args.output_dir,
                f"category_sample_{idx:03d}.png"
            )

            plot_category_sample(
                preds[idx, 0],
                targets[idx, 0],
                mask,
                input_ranges[idx],
                target_dates[idx],
                path,
                args.dpi,
            )

            print(f"Saved {path}")


if __name__ == "__main__":
    main()