#!/usr/bin/env python3
# scripts/regen_lead_degradation.py
"""Regenerate the 6 paper lead-degradation figures from the (now ensemble) prediction npz.

Layout matches the original experiments/lead_degradation_{Mon}_{YYYY}.png:
3 rows (lead 1/2/3) x 4 cols (Ground Truth | Predicted Class | P(SEV) heatmap |
Detection @0.2 with TP/FP/FN/TN). The original producer lived in the archived old
codebase; this version reads predictions_mamba_dual_lead{1,2,3}.npz directly, so it
reflects whatever the deployed forecast is (calibrated 5-seed ensemble since v1.1).

Usage: python scripts/regen_lead_degradation.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE, "experiments")
DATES = ["Nov 2016", "Dec 2016", "Jan 2017", "Oct 2018", "Nov 2018",
         "Dec 2018", "Jan 2019", "Feb 2019", "Mar 2019", "Jun 2019"]
THR = 0.2

CLS_CMAP = ListedColormap(["#a50f15", "#fd8d3c", "#fee8c8"])   # SEV, MOD, ND
CLS_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], CLS_CMAP.N)
DET_CMAP = ListedColormap(["#f0f0f0", "#a50f15", "#fd8d3c", "#67000d"])  # TN,TP,FP,FN
DET_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], DET_CMAP.N)
PSEV_CMAP = "Reds"


def masked(arr, mask, fill=np.nan):
    out = np.full(arr.shape, fill, dtype=float)
    out[mask] = arr[mask]
    return out


def main():
    data = {}
    for L in (1, 2, 3):
        d = np.load(os.path.join(BASE, f"predictions_mamba_dual_lead{L}.npz"),
                    allow_pickle=True)
        data[L] = {
            "probs_sev": d["probs_sev"], "pred_class": d["pred_class"],
            "true_class": d["true_class"], "mask": d["mask"].astype(bool),
            "dates": [str(x) for x in d["target_dates"]],
            "inputs": [str(x) for x in d["input_ranges"]],
        }
    mask = data[1]["mask"]

    for date in DATES:
        fig, axes = plt.subplots(3, 4, figsize=(13.5, 9.5))
        sev_frac = None
        for r, L in enumerate((1, 2, 3)):
            dl = data[L]
            try:
                i = dl["dates"].index(date)
            except ValueError:
                for ax in axes[r]:
                    ax.axis("off")
                axes[r, 0].set_title(f"Lead {L}: {date} not in test range", fontsize=8)
                continue
            gt = dl["true_class"][i].astype(int)
            pred = dl["pred_class"][i].astype(int)
            psev = dl["probs_sev"][i]
            valid = mask & (gt >= 0)
            if sev_frac is None:
                sev_frac = 100.0 * (gt[valid] == 0).mean()

            ax = axes[r, 0]
            ax.imshow(masked(gt, valid), cmap=CLS_CMAP, norm=CLS_NORM,
                      origin="lower", interpolation="nearest")
            ax.set_title(f"Lead {L} ({L}-month ahead)\nInput: {dl['inputs'][i]}\n"
                         f"Ground Truth", fontsize=7.5)

            ax = axes[r, 1]
            ax.imshow(masked(pred, valid), cmap=CLS_CMAP, norm=CLS_NORM,
                      origin="lower", interpolation="nearest")
            ax.set_title(f"Predicted Class\nmean P(SEV)={psev[valid].mean():.3f}",
                         fontsize=7.5)

            ax = axes[r, 2]
            im = ax.imshow(masked(psev, valid), cmap=PSEV_CMAP, vmin=0, vmax=0.5,
                           origin="lower", interpolation="nearest")
            ax.set_title("P(SEV) heatmap", fontsize=7.5)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

            det = np.zeros_like(gt)                    # 0 TN
            y_sev, p_pos = (gt == 0), (psev > THR)
            det[y_sev & p_pos] = 1                     # TP
            det[~y_sev & p_pos] = 2                    # FP
            det[y_sev & ~p_pos] = 3                    # FN
            tp = int((y_sev & p_pos & valid).sum()); fn = int((y_sev & ~p_pos & valid).sum())
            fp = int((~y_sev & p_pos & valid).sum())
            rec = tp / max(tp + fn, 1); prec = tp / max(tp + fp, 1)
            ax = axes[r, 3]
            ax.imshow(masked(det, valid), cmap=DET_CMAP, norm=DET_NORM,
                      origin="lower", interpolation="nearest")
            ax.set_title(f"Detection @{THR}\nrecall={rec:.2f}  prec={prec:.2f}",
                         fontsize=7.5)

        for ax in axes.ravel():
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)

        fig.suptitle(f"Target month: {date}  (SEV={sev_frac:.1f}% land)\n"
                     f"Rows show how far in advance the prediction was made",
                     fontsize=11, y=0.995)
        fig.legend(handles=[
            Patch(fc="#a50f15", label="SEV (<10th pct)"),
            Patch(fc="#fd8d3c", label="MOD (10–30th pct)"),
            Patch(fc="#fee8c8", label="ND (>30th pct)"),
            Patch(fc="#a50f15", label="TP (SEV predicted)"),
            Patch(fc="#fd8d3c", label="FP (false alarm)"),
            Patch(fc="#67000d", label="FN (missed SEV)"),
            Patch(fc="#f0f0f0", label="TN (correct)"),
        ], loc="lower center", ncol=7, fontsize=7, frameon=False)
        fig.tight_layout(rect=[0, 0.03, 1, 0.96])

        out = os.path.join(OUT_DIR, f"lead_degradation_{date.replace(' ', '_')}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
