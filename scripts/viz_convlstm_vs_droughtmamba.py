#!/usr/bin/env python3
# scripts/viz_convlstm_vs_droughtmamba.py
"""Map-level head-to-head: ConvLSTM vs DroughtMamba, all leads, one target month.

Two companion views (select with --mode):
  psev  -- elevated-risk P(SEV) probability maps (the calibrated product the paper leads on)
  class -- argmax predicted-class maps (SEV/MOD/ND), the discrete decision-rule output

For a fixed TARGET month, show what each model produces when forecasting that month
1 / 2 / 3 months ahead, against the ground-truth class map. This makes the quantitative
story visible: ConvLSTM's onset-AUC collapses with lead (0.907->0.711->0.591) while
DroughtMamba holds (0.899->0.870->0.843) -- so ConvLSTM grows diffuse / mislocated at
L2/L3 while DroughtMamba stays sharp.

Reads predictions_{convlstm,mamba_dual}_lead{1,2,3}.npz (same schema; ConvLSTM grids are
produced by scripts/generate_convlstm_predictions.py). Layout 3 rows x 3 cols:
  row 0 = Ground Truth class (SEV/MOD/ND)   col = Lead 1 | Lead 2 | Lead 3
  row 1 = ConvLSTM    (P(SEV) | predicted class)
  row 2 = DroughtMamba(P(SEV) | predicted class)
psev panels annotate the per-map spatial AUC (threshold-free discrimination of true-SEV vs
non-SEV pixels; over-prediction does not inflate it); class panels annotate SEV recall
(fraction of true-SEV pixels assigned SEV by argmax) -- the class analog, which exposes the
known argmax under-detection of the rare SEV class.

NOTE: ConvLSTM is single-seed (seed 42); DroughtMamba is the calibrated 5-seed
ensemble -- same single-run-vs-ensemble caveat as the metrics table.

Usage: python scripts/viz_convlstm_vs_droughtmamba.py [--target "Feb 2019"] [--mode class]
"""
from __future__ import annotations
import argparse, os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE, "experiments")
LEADS = (1, 2, 3)

CLS_CMAP = ListedColormap(["#a50f15", "#fd8d3c", "#fee8c8"])   # SEV, MOD, ND
CLS_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], CLS_CMAP.N)
PSEV_CMAP = "Reds"


def masked(arr, m, fill=np.nan):
    out = np.full(arr.shape, fill, dtype=float)
    out[m] = arr[m]
    return out


def spatial_auc(score, label):
    """Rank-sum AUC: P(score on a true-SEV pixel > score on a non-SEV pixel).

    Threshold-free and calibration-invariant, so it is immune to the over-prediction that
    inflates a mean-on-true-SEV annotation (uniformly high P(SEV) -> AUC 0.5, not a high score).
    """
    pos = score[label]; neg = score[~label]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    s = np.concatenate([pos, neg])
    uniq, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg_rank = (csum - cnt + csum + 1) / 2.0   # tie-averaged ranks
    ranks = avg_rank[inv]
    r_pos = ranks[:pos.size].sum()
    return (r_pos - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size)


def load(model: str, lead: int) -> dict:
    d = np.load(os.path.join(BASE, f"predictions_{model}_lead{lead}.npz"),
                allow_pickle=True)
    return {"psev": d["probs_sev"], "pc": d["pred_class"], "tc": d["true_class"],
            "mask": d["mask"].astype(bool),
            "dates": [str(x) for x in d["target_dates"]],
            "inputs": [str(x) for x in d["input_ranges"]]}


def build_figure(conv: dict, mamb: dict, tgt: str, mode: str):
    """mode in {'psev','class'}; returns the matplotlib Figure."""
    mask = mamb[1]["mask"]
    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    psev_im = None
    for col, L in enumerate(LEADS):
        ic = conv[L]["dates"].index(tgt)
        im = mamb[L]["dates"].index(tgt)
        gt = mamb[L]["tc"][im].astype(int)
        valid = mask & (gt >= 0)
        sev_px = valid & (gt == 0)
        sev_frac = 100.0 * (gt[valid] == 0).mean()

        # row 0: ground truth class
        ax = axes[0, col]
        ax.imshow(masked(gt, valid), cmap=CLS_CMAP, norm=CLS_NORM,
                  origin="lower", interpolation="nearest")
        ax.set_title(f"Lead {L} ({L}-mo ahead)\nInput: {mamb[L]['inputs'][im]}\n"
                     f"Ground Truth (SEV={sev_frac:.1f}%)", fontsize=8)

        # rows 1-2: ConvLSTM, DroughtMamba
        for row, (name, store, idx) in enumerate(
                [("ConvLSTM", conv[L], ic), ("DroughtMamba", mamb[L], im)], start=1):
            ax = axes[row, col]
            if mode == "psev":
                psev = store["psev"][idx]
                auc = spatial_auc(psev[valid], gt[valid] == 0)
                psev_im = ax.imshow(masked(psev, valid), cmap=PSEV_CMAP, vmin=0, vmax=0.5,
                                    origin="lower", interpolation="nearest")
                ax.set_title(f"{name}  P(SEV)\nspatial AUC = {auc:.3f}",
                             fontsize=8)
            else:  # class
                pc = store["pc"][idx].astype(int)
                recall = float((pc[sev_px] == 0).mean()) if sev_px.any() else float("nan")
                ax.imshow(masked(pc, valid), cmap=CLS_CMAP, norm=CLS_NORM,
                          origin="lower", interpolation="nearest")
                ax.set_title(f"{name}  predicted class\nSEV recall = {recall:.2f}",
                             fontsize=8)

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    # row labels
    second = "P(SEV)" if mode == "psev" else "predicted\nclass"
    for row, lbl in enumerate(["Ground\nTruth", f"ConvLSTM\n{second}",
                               f"DroughtMamba\n{second}"]):
        axes[row, 0].set_ylabel(lbl, fontsize=10, rotation=90, labelpad=12)
        axes[row, 0].yaxis.set_visible(True); axes[row, 0].set_yticks([])

    fig.legend(handles=[Patch(fc="#a50f15", label="SEV"), Patch(fc="#fd8d3c", label="MOD"),
                        Patch(fc="#fee8c8", label="ND")],
               loc="upper right", ncol=3, fontsize=8, frameon=False)

    if mode == "psev":
        fig.suptitle(
            f"ConvLSTM vs DroughtMamba -- elevated-risk P(SEV), target {tgt}\n"
            "columns = forecast lead; deeper/wider red where drought risk is flagged "
            "(annotation = spatial AUC, threshold-free discrimination of true-SEV vs non-SEV pixels).\n"
            "Onset-vs-control AUC degrades far faster for ConvLSTM (0.90 -> 0.71 -> 0.59) than "
            "DroughtMamba (0.90 -> 0.87 -> 0.84).  ConvLSTM single-seed; DroughtMamba calibrated five-seed ensemble.",
            fontsize=10, y=0.985)
        # Lay out the 3x3 grid first, reserving a right margin, then place the
        # colorbar in its own axis inside that margin so it cannot overlap the maps.
        fig.tight_layout(rect=[0.03, 0, 0.90, 0.93])
        p_top = axes[1, 2].get_position()
        p_bot = axes[2, 2].get_position()
        cax = fig.add_axes([p_top.x1 + 0.015, p_bot.y0, 0.018, p_top.y1 - p_bot.y0])
        cbar = fig.colorbar(psev_im, cax=cax)
        cbar.set_label("P(SEV)")
    else:
        fig.suptitle(
            f"ConvLSTM vs DroughtMamba -- argmax predicted class, target {tgt}\n"
            "columns = forecast lead; each panel is the discrete SEV/MOD/ND decision "
            "(annotation = SEV recall, fraction of true-SEV pixels argmax-assigned SEV).\n"
            "Argmax under-detects the rare SEV class (motivating the calibrated P(SEV) "
            "product); DroughtMamba localises SEV better and holds it with lead.\n"
            "ConvLSTM single-seed; DroughtMamba calibrated five-seed ensemble.",
            fontsize=10, y=0.985)
        fig.tight_layout(rect=[0.03, 0, 0.97, 0.92])
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Feb 2019", help="target month, e.g. 'Feb 2019'")
    ap.add_argument("--mode", default="psev", choices=["psev", "class"],
                    help="psev = P(SEV) maps; class = argmax predicted-class maps")
    args = ap.parse_args()
    tgt = args.target

    conv = {L: load("convlstm", L) for L in LEADS}
    mamb = {L: load("mamba_dual", L) for L in LEADS}

    fig = build_figure(conv, mamb, tgt, args.mode)

    safe = tgt.replace(" ", "_")
    suffix = "_class" if args.mode == "class" else ""
    out = os.path.join(OUT_DIR, f"convlstm_vs_droughtmamba_{safe}{suffix}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
