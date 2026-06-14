#!/usr/bin/env python3
# scripts/viz_convlstm_vs_droughtmamba.py
"""Map-level head-to-head: ConvLSTM vs DroughtMamba P(SEV), all leads, one target month.

For a fixed TARGET month, show the elevated-risk P(SEV) map each model produces when
forecasting that month 1 / 2 / 3 months ahead, against the ground-truth class map. This
makes the quantitative story visible: ConvLSTM's onset-AUC collapses with lead
(0.907->0.711->0.591) while DroughtMamba holds (0.899->0.870->0.843) -- so ConvLSTM's
P(SEV) should grow diffuse / mislocated at L2/L3 while DroughtMamba stays sharp.

Reads predictions_{convlstm,mamba_dual}_lead{1,2,3}.npz (same schema; ConvLSTM grids are
produced by scripts/generate_convlstm_predictions.py). Layout 3 rows x 3 cols:
  row 0 = Ground Truth class (SEV/MOD/ND)   col = Lead 1 | Lead 2 | Lead 3
  row 1 = ConvLSTM P(SEV)
  row 2 = DroughtMamba P(SEV)
Each P(SEV) panel is annotated with mean P(SEV) on the true-SEV pixels (detection strength).

NOTE: ConvLSTM is single-seed (seed 42); DroughtMamba is the deployed calibrated 5-seed
ensemble -- same single-run-vs-ensemble caveat as the metrics table.

Usage: python scripts/viz_convlstm_vs_droughtmamba.py [--target "Nov 2016"]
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


def load(model: str, lead: int) -> dict:
    d = np.load(os.path.join(BASE, f"predictions_{model}_lead{lead}.npz"),
                allow_pickle=True)
    return {"psev": d["probs_sev"], "tc": d["true_class"], "mask": d["mask"].astype(bool),
            "dates": [str(x) for x in d["target_dates"]],
            "inputs": [str(x) for x in d["input_ranges"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Nov 2016", help="target month, e.g. 'Nov 2016'")
    args = ap.parse_args()
    tgt = args.target

    conv = {L: load("convlstm", L) for L in LEADS}
    mamb = {L: load("mamba_dual", L) for L in LEADS}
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

        # rows 1-2: P(SEV) for ConvLSTM, DroughtMamba
        for row, (name, store, idx) in enumerate(
                [("ConvLSTM", conv[L], ic), ("DroughtMamba", mamb[L], im)], start=1):
            psev = store["psev"][idx]
            on_sev = float(psev[sev_px].mean()) if sev_px.any() else float("nan")
            ax = axes[row, col]
            psev_im = ax.imshow(masked(psev, valid), cmap=PSEV_CMAP, vmin=0, vmax=0.5,
                                origin="lower", interpolation="nearest")
            ax.set_title(f"{name}  P(SEV)\nmean on true-SEV px = {on_sev:.3f}", fontsize=8)

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    # row labels
    for row, lbl in enumerate(["Ground\nTruth", "ConvLSTM\nP(SEV)", "DroughtMamba\nP(SEV)"]):
        axes[row, 0].set_ylabel(lbl, fontsize=10, rotation=90, labelpad=12)
        axes[row, 0].yaxis.set_visible(True); axes[row, 0].set_yticks([])

    cbar = fig.colorbar(psev_im, ax=axes[1:, :], fraction=0.025, pad=0.02)
    cbar.set_label("P(SEV)")
    fig.legend(handles=[Patch(fc="#a50f15", label="SEV"), Patch(fc="#fd8d3c", label="MOD"),
                        Patch(fc="#fee8c8", label="ND")],
               loc="upper right", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(
        f"ConvLSTM vs DroughtMamba -- elevated-risk P(SEV), target {tgt}\n"
        "columns = forecast lead; deeper/wider red where drought risk is flagged "
        "(annotation = mean P(SEV) on true-SEV pixels, higher = better detection).\n"
        "Full-test onset-AUC degrades far faster for ConvLSTM (0.90 -> 0.71 -> 0.59) than "
        "DroughtMamba (0.90 -> 0.87 -> 0.84).  ConvLSTM single-seed; DroughtMamba deployed 5-seed ensemble.",
        fontsize=10, y=0.985)
    fig.tight_layout(rect=[0.03, 0, 0.92, 0.93])

    safe = tgt.replace(" ", "_")
    out = os.path.join(OUT_DIR, f"convlstm_vs_droughtmamba_{safe}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
