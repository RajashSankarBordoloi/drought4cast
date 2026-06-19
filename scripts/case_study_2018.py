#!/usr/bin/env python3
# scripts/case_study_2018.py
"""Hero case study: the Oct 2018 -> Mar 2019 drought, full-arc forecast view.

A single figure spanning the whole 2018-19 agricultural-drought episode, read two ways:
  - DOWN a column: how far ahead the model could call that month (lead axis).
  - ACROSS a row: the drought's life cycle (onset -> spread -> peak -> decay).

Layout: 4 rows x 6 columns.
  row 0 = Observed drought class (SEV/MOD/ND) for the target month
  row 1 = Lead-1 forecast P(SEV)  (1 month ahead)
  row 2 = Lead-2 forecast P(SEV)  (2 months ahead)
  row 3 = Lead-3 forecast P(SEV)  (3 months ahead)
  cols  = Oct 2018 | Nov 2018 | Dec 2018 | Jan 2019 | Feb 2019 | Mar 2019

Each forecast cell is annotated with recall@0.20 on the true-SEV pixels. The figure is
honest by construction: the Lead-3 row is visibly weak for the onset months (the model
cannot anticipate onset 3 months out) and then locks on once the drought is established.

Reads predictions_mamba_dual_lead{1,2,3}.npz directly, so it reflects the deployed
calibrated 5-seed ensemble (calibrated ensemble), offline/CPU -- no GPU.

Two figures are emitted with identical layout: the forecast P(SEV) arc and the discrete
argmax predicted-class arc (clearer to read; argmax under-detects SEV, motivating the
elevated-risk P(SEV) product).

Output: experiments/case_study_2018_paper.png        (forecast P(SEV))
        experiments/case_study_2018_paper_class.png  (argmax predicted class)
Usage:  python scripts/case_study_2018.py
"""
from __future__ import annotations
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PSEV = os.path.join(BASE, "experiments", "case_study_2018_paper.png")
OUT_CLASS = os.path.join(BASE, "experiments", "case_study_2018_paper_class.png")

MONTHS = ["Oct 2018", "Nov 2018", "Dec 2018", "Jan 2019", "Feb 2019", "Mar 2019"]
LEADS = (1, 2, 3)
THR = 0.20

CLS_CMAP = ListedColormap(["#a50f15", "#fd8d3c", "#fee8c8"])   # SEV, MOD, ND
CLS_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], CLS_CMAP.N)
PSEV_CMAP = "Reds"
PSEV_VMIN, PSEV_VMAX = 0.0, 0.5


def masked(arr, m, fill=np.nan):
    out = np.full(arr.shape, fill, dtype=float)
    out[m] = arr[m]
    return out


def load_lead(L: int) -> dict:
    d = np.load(os.path.join(BASE, f"predictions_mamba_dual_lead{L}.npz"),
                allow_pickle=True)
    return {
        "probs_sev": d["probs_sev"], "pred_class": d["pred_class"],
        "true_class": d["true_class"], "mask": d["mask"].astype(bool),
        "dates": [str(x) for x in d["target_dates"]],
        "inputs": [str(x) for x in d["input_ranges"]],
    }


def recall_at_thr(psev, gt, valid, thr=THR) -> float:
    sev = valid & (gt == 0)
    if not sev.any():
        return float("nan")
    det = psev >= thr
    tp = int((sev & det).sum()); fn = int((sev & ~det).sum())
    return tp / max(tp + fn, 1)


def argmax_sev_recall(pred, gt, valid) -> float:
    sev = valid & (gt == 0)
    if not sev.any():
        return float("nan")
    tp = int((sev & (pred == 0)).sum()); fn = int((sev & (pred != 0)).sum())
    return tp / max(tp + fn, 1)


ROW_LABELS = ["Observed", "Lead 1\n(1-mo ahead)", "Lead 2\n(2-mo ahead)",
              "Lead 3\n(3-mo ahead)"]
CLASS_LEGEND = [Patch(fc="#a50f15", label="SEV (<10th pct)"),
                Patch(fc="#fd8d3c", label="MOD (10-30th pct)"),
                Patch(fc="#fee8c8", label="ND (>30th pct)")]


def build_arc(data: dict, mode: str) -> plt.Figure:
    """Build the 4x6 full-arc figure. mode='psev' or 'class'."""
    mask = data[1]["mask"]
    nrow, ncol = 1 + len(LEADS), len(MONTHS)
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 10.5))
    psev_im = None

    for col, month in enumerate(MONTHS):
        # row 0: observed class for the target month
        i1 = data[1]["dates"].index(month)
        gt = data[1]["true_class"][i1].astype(int)
        valid = mask & (gt >= 0)
        sev_frac = 100.0 * (gt[valid] == 0).mean()
        axes[0, col].imshow(masked(gt, valid), cmap=CLS_CMAP, norm=CLS_NORM,
                            origin="lower", interpolation="nearest")
        axes[0, col].set_title(f"{month}\nObserved  (SEV={sev_frac:.1f}%)", fontsize=9)

        # rows 1-3: lead-1/2/3 forecast for the same target month
        for row, L in enumerate(LEADS, start=1):
            dl = data[L]; i = dl["dates"].index(month)
            gtl = dl["true_class"][i].astype(int)
            validl = mask & (gtl >= 0)
            ax = axes[row, col]
            if mode == "psev":
                psev = dl["probs_sev"][i]
                psev_im = ax.imshow(masked(psev, validl), cmap=PSEV_CMAP,
                                    vmin=PSEV_VMIN, vmax=PSEV_VMAX,
                                    origin="lower", interpolation="nearest")
                note = f"recall@{THR:g} = {recall_at_thr(psev, gtl, validl):.2f}"
            else:  # class
                pred = dl["pred_class"][i].astype(int)
                ax.imshow(masked(pred, validl), cmap=CLS_CMAP, norm=CLS_NORM,
                          origin="lower", interpolation="nearest")
                note = f"SEV recall = {argmax_sev_recall(pred, gtl, validl):.2f}"
            # Annotation goes BELOW the map (as an axis label), not overlaid on it,
            # so it never obscures the southern part of India.
            ax.set_xlabel(note, fontsize=7.5, fontfamily="monospace", labelpad=3)

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    for row, lbl in enumerate(ROW_LABELS):
        axes[row, 0].set_ylabel(lbl, fontsize=10, rotation=90, labelpad=14,
                                fontweight="bold")
        axes[row, 0].yaxis.set_visible(True); axes[row, 0].set_yticks([])

    if mode == "psev":
        suptitle = (
            "October 2018 - March 2019 drought: full-arc forecast P(SEV) (deployed calibrated ensemble)\n"
            "Down a column = how far ahead the month could be called; across a row = the drought's "
            "life cycle.  The model misses the Oct 2018 onset at long lead but locks onto the "
            "established drought from Dec 2018 (recall@0.20 annotated on true-SEV pixels).")
        rect = [0.02, 0, 0.92, 0.93]
    else:
        suptitle = (
            "October 2018 - March 2019 drought: full-arc forecast CLASS (argmax, deployed calibrated ensemble)\n"
            "Discrete SEV/MOD/ND prediction for each target month and lead.  Argmax under-detects SEV "
            "under the 3-class imbalance (hence the elevated-risk P(SEV) product); SEV recall is the "
            "argmax detection rate on true-SEV pixels.")
        # Match the P(SEV) panel's map sizing (same reserved right margin) so the maps
        # are not full-width/taller and the below-map recall labels keep clear spacing;
        # the empty right strip is cropped by bbox_inches="tight" (no colorbar here).
        rect = [0.02, 0, 0.92, 0.93]

    fig.legend(handles=CLASS_LEGEND, loc="upper right", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(suptitle, fontsize=11, y=0.985)
    fig.tight_layout(rect=rect)
    if mode == "psev":
        # Colorbar in its own axis (created after layout), in the reserved right
        # margin spanning the three forecast rows, so it cannot overlap the maps.
        last = ncol - 1
        p_top = axes[1, last].get_position()
        p_bot = axes[len(LEADS), last].get_position()
        cax = fig.add_axes([p_top.x1 + 0.012, p_bot.y0, 0.012, p_top.y1 - p_bot.y0])
        cbar = fig.colorbar(psev_im, cax=cax)
        cbar.set_label("Forecast P(SEV)")
    return fig


def main() -> None:
    data = {L: load_lead(L) for L in LEADS}
    os.makedirs(os.path.dirname(OUT_PSEV), exist_ok=True)
    for mode, out in (("psev", OUT_PSEV), ("class", OUT_CLASS)):
        fig = build_arc(data, mode)
        fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
