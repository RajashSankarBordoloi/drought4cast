#!/usr/bin/env python3
# visualization/plot_v3_lead_comparison.py
"""
Compare v3_temporal vs v3_full across lead=1/2/3 for selected test months.

Loads 6 prediction npz files (generate_predictions_v3.py must have been run first).
Aligns samples by valid_t (same input window across leads).
Auto-selects the N most SEV-heavy test months at lead=1.

Layout per figure (one figure per selected input window):
  3 rows (lead=1, lead=2, lead=3)
  5 cols: Ground Truth | v3_temporal pred | v3_full pred |
          v3_temporal P(SEV) | v3_full P(SEV)

Usage:
    python visualization/plot_v3_lead_comparison.py
    python visualization/plot_v3_lead_comparison.py --n_dates 6 --dpi 150
    python visualization/plot_v3_lead_comparison.py --date_idx 5 12 20 40

Sends each figure to Telegram via jobs/tg.sh.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from visualization.vis_utils import style_map_axis


# ── Colormaps ─────────────────────────────────────────────────────────────────
CLASS_COLORS = ["#C0392B", "#F39C12", "#ECF0F1"]   # SEV, MOD, ND
CLASS_LABELS = ["SEV (<10%)", "MOD (10–30%)", "ND (≥30%)"]

PSEV_COLORS = ["#FFFFFF", "#FEF0D9", "#FDCC8A", "#FC8D59", "#E34A33", "#B30000"]
PSEV_CMAP   = mcolors.LinearSegmentedColormap.from_list("psev", PSEV_COLORS, N=256)

LEAD_COLORS = ["#2196F3", "#FF9800", "#9C27B0"]    # blue, orange, purple for rows


def _class_cmap_norm():
    cmap = mcolors.ListedColormap(CLASS_COLORS)
    norm = mcolors.BoundaryNorm([0, 1, 2, 3], cmap.N)
    return cmap, norm


def _prep_class(arr: np.ndarray, mask: np.ndarray) -> np.ma.MaskedArray:
    out = arr.astype(float)
    out[~mask] = np.nan
    return np.ma.masked_invalid(out)


def _metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> str:
    p, t = pred[mask].astype(int), gt[mask].astype(int)
    valid = t != -1
    p, t  = p[valid], t[valid]
    acc   = (p == t).mean()
    nsev  = (t == 0).sum()
    sev_r = ((p == 0) & (t == 0)).sum() / max(nsev, 1)
    return f"Acc {acc:.0%}  SEV-rec {sev_r:.0%} (n={nsev})"


# ── NPZ loading ───────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NPZ_PATHS = {
    ("temporal", 1): os.path.join(BASE_DIR, "predictions_v3_temporal_lead1.npz"),
    ("temporal", 2): os.path.join(BASE_DIR, "predictions_v3_temporal_lead2.npz"),
    ("temporal", 3): os.path.join(BASE_DIR, "predictions_v3_temporal_lead3.npz"),
    ("full",     1): os.path.join(BASE_DIR, "predictions_v3_full_lead1.npz"),
    ("full",     2): os.path.join(BASE_DIR, "predictions_v3_full_lead2.npz"),
    ("full",     3): os.path.join(BASE_DIR, "predictions_v3_full_lead3.npz"),
}


def load_npz(path: str) -> dict:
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


def load_all() -> dict[tuple, dict]:
    data = {}
    for key, path in NPZ_PATHS.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing: {path}\n"
                f"Run first: ./gpu_run.sh python generate_predictions_v3.py "
                f"--backbone v3_{key[0]} --lead {key[1]}"
            )
        data[key] = load_npz(path)
        print(f"  Loaded ({key[0]}, lead={key[1]}): {len(data[key]['valid_t'])} samples")
    return data


# ── Select interesting dates ──────────────────────────────────────────────────

def select_dates(data: dict, n: int = 4, user_indices: list | None = None) -> list[int]:
    """
    Return indices into valid_t (intersection across all 6 npzs, aligned by valid_t).
    Ranked by SEV pixel count at lead=1 temporal ground truth.
    user_indices: if provided, use these positional indices instead of auto-selecting.
    """
    # Build a lookup: valid_t value → position in each npz
    t_sets = [set(data[k]["valid_t"].tolist()) for k in NPZ_PATHS]
    common_t = sorted(set.intersection(*t_sets))
    print(f"  Common valid_t across all 6 npzs: {len(common_t)} samples")

    # Map common_t back to indices in the temporal lead=1 npz
    ref = data[("temporal", 1)]
    t_to_pos = {int(t): i for i, t in enumerate(ref["valid_t"])}
    common_pos = [t_to_pos[t] for t in common_t]   # position in ref npz

    if user_indices is not None:
        # user_indices are positions into common_pos
        out = []
        for ui in user_indices:
            if ui < 0 or ui >= len(common_pos):
                raise ValueError(f"--date_idx {ui} out of range [0, {len(common_pos)-1}]")
            out.append(common_pos[ui])
        return out, common_t, common_pos

    # Rank by SEV pixel count
    mask = ref["mask"]
    def sev_count(pos):
        gt = ref["true_class"][pos]
        return int((gt[mask] == 0).sum())

    ranked = sorted(common_pos, key=sev_count, reverse=True)
    return ranked[:n], common_t, common_pos


def pos_in_npz(data_k: dict, t_val: int) -> int:
    """Return the position of t_val in data_k's valid_t array."""
    idx = np.where(data_k["valid_t"] == t_val)[0]
    if len(idx) == 0:
        raise KeyError(f"t_val={t_val} not found in npz")
    return int(idx[0])


# ── Plotting ──────────────────────────────────────────────────────────────────

def make_figure(data: dict, t_val: int, dpi: int, out_path: str) -> None:
    """
    One figure: 3 rows (lead 1/2/3) × 5 cols
    (Ground Truth | temporal pred | full pred | temporal P(SEV) | full P(SEV))
    """
    n_rows, n_cols = 3, 5
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(22, 13),
        gridspec_kw={"wspace": 0.04, "hspace": 0.22},
    )

    cmap_cls, norm_cls = _class_cmap_norm()
    imshow_kw = dict(interpolation="nearest", aspect="equal", origin="lower")

    ref_input_range = None

    for row, lead in enumerate([1, 2, 3]):
        t_key  = ("temporal", lead)
        f_key  = ("full", lead)
        tp     = pos_in_npz(data[t_key], t_val)
        fp     = pos_in_npz(data[f_key], t_val)
        mask   = data[t_key]["mask"]

        gt_raw  = data[t_key]["true_class"][tp]
        t_pred  = data[t_key]["pred_class"][tp]
        f_pred  = data[f_key]["pred_class"][fp]
        t_psev  = data[t_key]["probs_sev"][tp]
        f_psev  = data[f_key]["probs_sev"][fp]
        tgt_date = data[t_key]["target_dates"][tp]
        inp_range = data[t_key]["input_ranges"][tp]

        if row == 0:
            ref_input_range = inp_range

        gt_disp  = _prep_class(gt_raw, mask)
        tp_disp  = _prep_class(t_pred, mask)
        fp_disp  = _prep_class(f_pred, mask)
        tpsev_disp = np.ma.masked_where(~mask, t_psev)
        fpsev_disp = np.ma.masked_where(~mask, f_psev)

        row_label = f"Lead={lead}  →  {tgt_date}"
        lead_color = LEAD_COLORS[row]

        # Col 0: Ground Truth
        axes[row, 0].imshow(gt_disp, cmap=cmap_cls, norm=norm_cls, **imshow_kw)
        axes[row, 0].set_facecolor("#B0B0B0")
        style_map_axis(axes[row, 0],
                       f"Ground Truth\n{row_label}", fontsize=9)
        axes[row, 0].spines["left"].set_linewidth(3)
        axes[row, 0].spines["left"].set_color(lead_color)

        # Col 1: v3_temporal predicted class
        axes[row, 1].imshow(tp_disp, cmap=cmap_cls, norm=norm_cls, **imshow_kw)
        axes[row, 1].set_facecolor("#B0B0B0")
        style_map_axis(axes[row, 1], "v3_temporal\nPred class", fontsize=9)
        axes[row, 1].text(
            0.02, 0.02, _metrics(t_pred, gt_raw, mask),
            transform=axes[row, 1].transAxes, fontsize=7,
            fontfamily="monospace", verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="#cccccc", alpha=0.92),
        )

        # Col 2: v3_full predicted class
        axes[row, 2].imshow(fp_disp, cmap=cmap_cls, norm=norm_cls, **imshow_kw)
        axes[row, 2].set_facecolor("#B0B0B0")
        style_map_axis(axes[row, 2], "v3_full\nPred class", fontsize=9)
        axes[row, 2].text(
            0.02, 0.02, _metrics(f_pred, gt_raw, mask),
            transform=axes[row, 2].transAxes, fontsize=7,
            fontfamily="monospace", verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="#cccccc", alpha=0.92),
        )

        # Col 3: v3_temporal P(SEV)
        im = axes[row, 3].imshow(tpsev_disp, cmap=PSEV_CMAP, vmin=0, vmax=1, **imshow_kw)
        axes[row, 3].set_facecolor("#B0B0B0")
        style_map_axis(axes[row, 3], "v3_temporal\nP(SEV)", fontsize=9)

        # Col 4: v3_full P(SEV)
        axes[row, 4].imshow(fpsev_disp, cmap=PSEV_CMAP, vmin=0, vmax=1, **imshow_kw)
        axes[row, 4].set_facecolor("#B0B0B0")
        style_map_axis(axes[row, 4], "v3_full\nP(SEV)", fontsize=9)

    # Shared colorbar for P(SEV)
    cbar_ax = fig.add_axes([0.92, 0.12, 0.010, 0.72])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("P(SEV)", fontsize=9)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.ax.tick_params(labelsize=8)

    # Class legend
    patches = [
        mpatches.Patch(facecolor=c, edgecolor="#555", linewidth=0.6, label=l)
        for c, l in zip(CLASS_COLORS, CLASS_LABELS)
    ]
    fig.legend(
        handles=patches, loc="upper left",
        bbox_to_anchor=(0.01, 0.98), fontsize=8,
        frameon=True, fancybox=False, edgecolor="#aaa",
        title="Class", title_fontsize=8.5,
    )

    fig.suptitle(
        f"v3 Lead Comparison  |  Input: {ref_input_range}",
        fontsize=13, fontweight="bold", y=1.005,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  Saved {out_path}")


# ── Telegram ──────────────────────────────────────────────────────────────────

def send_telegram(img_path: str, caption: str) -> None:
    tg = os.path.join(BASE_DIR, "jobs", "tg.sh")
    if not os.path.exists(tg):
        print(f"  [Telegram] tg.sh not found at {tg} — skipping")
        return
    result = subprocess.run(
        ["bash", tg, "image", img_path, caption],
        capture_output=True, text=True,
    )
    if result.returncode == 0:
        print(f"  [Telegram] sent {os.path.basename(img_path)}")
    else:
        print(f"  [Telegram] ERROR: {result.stderr.strip()}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_dates",   type=int, default=4,
                        help="Number of auto-selected dates (ranked by SEV count)")
    parser.add_argument("--date_idx",  nargs="*", type=int, default=None,
                        help="Override: specific indices into common_t list")
    parser.add_argument("--output_dir", default="figures/v3_lead_comparison")
    parser.add_argument("--dpi",       type=int, default=150)
    parser.add_argument("--no_telegram", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading prediction npz files...")
    data = load_all()

    print("Selecting dates...")
    selected_pos, common_t, common_pos = select_dates(
        data, n=args.n_dates, user_indices=args.date_idx
    )

    # Retrieve the t_val for each selected position
    ref = data[("temporal", 1)]
    selected_t_vals = [int(ref["valid_t"][p]) for p in selected_pos]

    print(f"\nGenerating {len(selected_t_vals)} figure(s)...")
    saved_paths = []

    for t_val in selected_t_vals:
        pos_ref  = pos_in_npz(ref, t_val)
        tgt_date = ref["target_dates"][pos_ref]
        inp_rng  = ref["input_ranges"][pos_ref]
        fname    = f"v3_lead_comparison_{inp_rng.replace(' ', '_').replace('–', 'to')}.png"
        fname    = fname.replace("/", "-")
        out_path = os.path.join(args.output_dir, fname)

        print(f"\n  Input: {inp_rng}  (lead=1 target: {tgt_date})")
        make_figure(data, t_val, args.dpi, out_path)
        saved_paths.append((out_path, inp_rng, tgt_date))

    if not args.no_telegram:
        print("\nSending to Telegram...")
        for out_path, inp_rng, tgt_date in saved_paths:
            caption = f"v3 Lead Comparison | Input: {inp_rng} | Lead=1 target: {tgt_date}"
            send_telegram(out_path, caption)

    print(f"\nDone. {len(saved_paths)} figure(s) in {args.output_dir}/")


if __name__ == "__main__":
    main()
