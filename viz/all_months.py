#!/usr/bin/env python3
"""
Plot mamba_dual predictions across ALL common test months at lead=1/2/3.

For each month: one PNG with layout
  3 rows (lead=1, lead=2, lead=3) × 3 cols (Ground Truth | Pred Class | P(SEV))

Also writes a combined multi-page PDF atlas.

Usage:
    python visualization/plot_mamba_dual_all_months.py
    python visualization/plot_mamba_dual_all_months.py --dpi 120 --no_pdf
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
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from viz.utils import style_map_axis

# ── Colormaps ──────────────────────────────────────────────────────────────────
CLASS_COLORS = ["#C0392B", "#F39C12", "#ECF0F1"]   # SEV, MOD, ND
CLASS_LABELS  = ["SEV (<10%)", "MOD (10–30%)", "ND (≥30%)"]

PSEV_COLORS = ["#FFFFFF", "#FEF0D9", "#FDCC8A", "#FC8D59", "#E34A33", "#B30000"]
PSEV_CMAP   = mcolors.LinearSegmentedColormap.from_list("psev", PSEV_COLORS, N=256)

LEAD_COLORS = ["#1565C0", "#E65100", "#6A1B9A"]    # dark blue / orange / purple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NPZ = {
    1: os.path.join(BASE_DIR, "predictions_mamba_dual_lead1.npz"),
    2: os.path.join(BASE_DIR, "predictions_mamba_dual_lead2.npz"),
    3: os.path.join(BASE_DIR, "predictions_mamba_dual_lead3.npz"),
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _class_cmap_norm():
    cmap = mcolors.ListedColormap(CLASS_COLORS)
    norm = mcolors.BoundaryNorm([0, 1, 2, 3], cmap.N)
    return cmap, norm


def _masked(arr, mask):
    out = arr.astype(float)
    out[~mask] = np.nan
    return np.ma.masked_invalid(out)


def _metrics_text(pred, gt, mask):
    p = pred[mask].astype(int)
    t = gt[mask].astype(int)
    valid = t != -1
    p, t = p[valid], t[valid]
    acc    = (p == t).mean()
    n_sev  = (t == 0).sum()
    r_sev  = ((p == 0) & (t == 0)).sum() / max(n_sev, 1)
    n_mod  = (t == 1).sum()
    r_mod  = ((p == 1) & (t == 1)).sum() / max(n_mod, 1)
    return (f"Acc {acc:.0%}  SEV-rec {r_sev:.0%} (n={n_sev})\n"
            f"MOD-rec {r_mod:.0%} (n={n_mod})")


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return {
        "probs_sev":    d["probs_sev"],
        "pred_class":   d["pred_class"],
        "true_class":   d["true_class"],
        "mask":         d["mask"].astype(bool),
        "valid_t":      d["valid_t"].astype(np.int64),
        "target_dates": list(d["target_dates"]),
        "input_ranges": list(d["input_ranges"]),
    }


def common_t_vals(data):
    sets = [set(data[l]["valid_t"].tolist()) for l in [1, 2, 3]]
    return sorted(set.intersection(*sets))


def pos(data_l, t_val):
    idx = np.where(data_l["valid_t"] == t_val)[0]
    if not len(idx):
        raise KeyError(f"t_val={t_val} not found")
    return int(idx[0])


# ── Per-month figure ───────────────────────────────────────────────────────────

def make_figure(data, t_val, dpi, ax_list=None):
    """
    Draw a 3×3 grid (leads × [GT, pred, P(SEV)]).
    If ax_list is provided (9 axes), draw into them (PDF atlas use).
    Otherwise create a standalone figure and return (fig, path).
    """
    imshow_kw = dict(interpolation="nearest", aspect="equal", origin="lower")
    cmap_cls, norm_cls = _class_cmap_norm()

    standalone = ax_list is None
    if standalone:
        fig, axes = plt.subplots(
            3, 3,
            figsize=(12, 13),
            gridspec_kw={"wspace": 0.03, "hspace": 0.25},
        )
    else:
        axes = np.array(ax_list).reshape(3, 3)
        fig = axes[0, 0].get_figure()

    ref_input_range = None
    im_psev = None

    for row, lead in enumerate([1, 2, 3]):
        d = data[lead]
        p  = pos(d, t_val)
        mask = d["mask"]

        gt      = d["true_class"][p]
        pred    = d["pred_class"][p]
        p_sev   = d["probs_sev"][p]
        tgt_dt  = d["target_dates"][p]
        inp_rng = d["input_ranges"][p]

        if row == 0:
            ref_input_range = inp_rng

        lc = LEAD_COLORS[row]

        # Col 0: Ground Truth
        ax = axes[row, 0]
        ax.imshow(_masked(gt, mask), cmap=cmap_cls, norm=norm_cls, **imshow_kw)
        ax.set_facecolor("#B0B0B0")
        style_map_axis(ax, f"Ground Truth  →  {tgt_dt}", fontsize=8)
        ax.spines["left"].set_linewidth(3)
        ax.spines["left"].set_color(lc)
        ax.set_ylabel(f"Lead={lead}", color=lc, fontsize=9, fontweight="bold", labelpad=4)

        # Col 1: Predicted class
        ax = axes[row, 1]
        ax.imshow(_masked(pred, mask), cmap=cmap_cls, norm=norm_cls, **imshow_kw)
        ax.set_facecolor("#B0B0B0")
        style_map_axis(ax, "Predicted class", fontsize=8)
        ax.text(
            0.02, 0.02, _metrics_text(pred, gt, mask),
            transform=ax.transAxes, fontsize=6.5,
            fontfamily="monospace", verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                      edgecolor="#ccc", alpha=0.92),
        )

        # Col 2: P(SEV)
        ax = axes[row, 2]
        im_psev = ax.imshow(
            np.ma.masked_where(~mask, p_sev),
            cmap=PSEV_CMAP, vmin=0, vmax=1, **imshow_kw
        )
        ax.set_facecolor("#B0B0B0")
        style_map_axis(ax, "P(SEV)", fontsize=8)

    # Colorbar (only for standalone — atlas adds one per page)
    if standalone:
        cbar_ax = fig.add_axes([0.93, 0.12, 0.010, 0.72])
        cbar = fig.colorbar(im_psev, cax=cbar_ax)
        cbar.set_label("P(SEV)", fontsize=8)
        cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
        cbar.ax.tick_params(labelsize=7)

        patches = [
            mpatches.Patch(facecolor=c, edgecolor="#555", linewidth=0.5, label=l)
            for c, l in zip(CLASS_COLORS, CLASS_LABELS)
        ]
        fig.legend(
            handles=patches, loc="upper left",
            bbox_to_anchor=(0.01, 0.99), fontsize=7.5,
            frameon=True, fancybox=False, edgecolor="#aaa",
            title="Class", title_fontsize=8,
        )
        fig.suptitle(
            f"mamba_dual  |  Input: {ref_input_range}",
            fontsize=11, fontweight="bold", y=1.003,
        )

    return fig, ref_input_range, im_psev


# ── Atlas: N months per PDF page ───────────────────────────────────────────────

MONTHS_PER_PAGE = 3   # 3 months side-by-side on one landscape page


def make_atlas_page(data, t_vals_page, dpi):
    n = len(t_vals_page)
    fig, big_axes = plt.subplots(
        3, n * 3,
        figsize=(n * 12 + 1, 13),
        gridspec_kw={"wspace": 0.03, "hspace": 0.25},
    )
    if n == 1:
        big_axes = big_axes.reshape(3, 3)

    im_psev = None
    titles = []

    for col_block, t_val in enumerate(t_vals_page):
        ax_list = [big_axes[r, col_block * 3 + c] for r in range(3) for c in range(3)]
        _, inp_rng, last_im = make_figure(data, t_val, dpi, ax_list=ax_list)
        titles.append(inp_rng)
        im_psev = last_im

        # Vertical separator between month blocks
        if col_block < n - 1:
            for r in range(3):
                ax = big_axes[r, col_block * 3 + 2]
                ax.spines["right"].set_linewidth(2)
                ax.spines["right"].set_color("#aaaaaa")

    # Shared colorbar
    cbar_ax = fig.add_axes([0.97, 0.12, 0.008, 0.72])
    cbar = fig.colorbar(im_psev, cax=cbar_ax)
    cbar.set_label("P(SEV)", fontsize=8)
    cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    cbar.ax.tick_params(labelsize=7)

    patches = [
        mpatches.Patch(facecolor=c, edgecolor="#555", linewidth=0.5, label=l)
        for c, l in zip(CLASS_COLORS, CLASS_LABELS)
    ]
    fig.legend(
        handles=patches, loc="upper left",
        bbox_to_anchor=(0.005, 0.99), fontsize=7.5,
        frameon=True, fancybox=False, edgecolor="#aaa",
        title="Class", title_fontsize=8,
    )

    # Row labels (Lead=1/2/3) on left edge
    for row, (lead, lc) in enumerate(zip([1, 2, 3], LEAD_COLORS)):
        big_axes[row, 0].set_ylabel(
            f"Lead={lead}", color=lc, fontsize=10, fontweight="bold", labelpad=4
        )

    fig.suptitle(
        "mamba_dual  |  " + "    ·    ".join(f"Input: {t}" for t in titles),
        fontsize=10, fontweight="bold", y=1.002,
    )

    return fig


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="figures/mamba_dual_all_months")
    parser.add_argument("--dpi",        type=int, default=120)
    parser.add_argument("--no_pdf",     action="store_true")
    parser.add_argument("--months_per_page", type=int, default=MONTHS_PER_PAGE)
    parser.add_argument("--npz_lead1",  type=str, default=None,
                        help="Override NPZ for lead=1 (default: predictions_mamba_dual_lead1.npz)")
    parser.add_argument("--npz_lead2",  type=str, default=None,
                        help="Override NPZ for lead=2")
    parser.add_argument("--npz_lead3",  type=str, default=None,
                        help="Override NPZ for lead=3")
    args = parser.parse_args()

    npz_override = {1: args.npz_lead1, 2: args.npz_lead2, 3: args.npz_lead3}

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading prediction files...")
    data = {}
    for lead in [1, 2, 3]:
        p = npz_override[lead] if npz_override[lead] is not None else NPZ[lead]
        if not os.path.exists(p):
            print(f"  ERROR: missing {p}")
            sys.exit(1)
        data[lead] = load_npz(p)
        print(f"  lead={lead}: {len(data[lead]['valid_t'])} samples  ({p})")

    t_vals = common_t_vals(data)
    print(f"\nCommon test months: {len(t_vals)}")

    ref = data[1]
    t_to_pos = {int(t): i for i, t in enumerate(ref["valid_t"])}

    # ── Per-month PNGs ────────────────────────────────────────────────────────
    print(f"\nWriting {len(t_vals)} per-month figures to {args.output_dir}/")
    saved = []

    for i, t_val in enumerate(t_vals):
        p = t_to_pos[t_val]
        tgt_date = ref["target_dates"][p]
        inp_rng  = ref["input_ranges"][p]
        safe_tag = inp_rng.replace(" ", "_").replace("–", "to").replace("/", "-")
        fname    = f"{i+1:03d}_{safe_tag}.png"
        out_path = os.path.join(args.output_dir, fname)

        fig, _, _ = make_figure(data, t_val, args.dpi)
        fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        plt.close(fig)

        print(f"  [{i+1:3d}/{len(t_vals)}] {inp_rng}  →  lead=1 target: {tgt_date}")
        saved.append(out_path)

    print(f"\nAll {len(saved)} PNGs saved.")

    # ── PDF atlas ─────────────────────────────────────────────────────────────
    if not args.no_pdf:
        pdf_path = os.path.join(args.output_dir, "mamba_dual_all_months_atlas.pdf")
        print(f"\nBuilding PDF atlas ({args.months_per_page} months/page): {pdf_path}")
        mpp = args.months_per_page
        chunks = [t_vals[i:i+mpp] for i in range(0, len(t_vals), mpp)]

        with PdfPages(pdf_path) as pdf:
            for j, chunk in enumerate(chunks):
                print(f"  Page {j+1}/{len(chunks)} ...")
                pfig = make_atlas_page(data, chunk, args.dpi)
                pdf.savefig(pfig, bbox_inches="tight", facecolor="white", dpi=args.dpi)
                plt.close(pfig)

        print(f"PDF atlas saved: {pdf_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
