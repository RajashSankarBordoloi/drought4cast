#!/usr/bin/env python3
"""
Lead-degradation visualization: fixed target month, predictions at lead=1/2/3.

For each selected target month:
  Row 1: Lead=1  — input ends 1 month before target
  Row 2: Lead=2  — input ends 2 months before target
  Row 3: Lead=3  — input ends 3 months before target

All rows share the same ground truth (same target month).
Columns: Ground Truth | Predicted Class | P(SEV) heatmap | Detection @thr=0.20

Outputs:
  experiments/lead_degradation_{target_date}.png   (one per selected month)

Run: python scripts/viz_lead_degradation.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig

OUTDIR  = Path("experiments")
N_TOP   = 6      # number of most SEV-heavy target months to plot
THR     = 0.20

CLASS_COLORS = ["#C0392B", "#E67E22", "#ECF0F1"]
PSEV_COLORS  = ["#FFFFFF", "#FEF0D9", "#FDCC8A", "#FC8D59", "#E34A33", "#B30000"]
PSEV_CMAP    = mcolors.LinearSegmentedColormap.from_list("psev", PSEV_COLORS, N=256)
DETECT_COLORS = {"TP": "#C0392B", "FP": "#E67E22", "FN": "#7F0000", "TN": "#D5D8DC"}


def class_cmap_norm():
    cmap = mcolors.ListedColormap(CLASS_COLORS)
    norm = mcolors.BoundaryNorm([0, 1, 2, 3], cmap.N)
    return cmap, norm


def draw_detection(ax, p_sev, true_cls, mask, thr):
    det = np.full(mask.shape, np.nan)
    det[mask & (true_cls == 0) & (p_sev >  thr)] = 0  # TP
    det[mask & (true_cls != 0) & (p_sev >  thr)] = 1  # FP
    det[mask & (true_cls == 0) & (p_sev <= thr)] = 2  # FN
    det[mask & (true_cls >  0) & (p_sev <= thr)] = 3  # TN
    cmap = mcolors.ListedColormap([DETECT_COLORS[k] for k in ["TP","FP","FN","TN"]])
    norm = mcolors.BoundaryNorm([0,1,2,3,4], cmap.N)
    ax.imshow(np.ma.masked_invalid(det), origin="lower", cmap=cmap, norm=norm,
              interpolation="nearest")
    tp = int((det[mask] == 0).sum())
    fp = int((det[mask] == 1).sum())
    fn = int((det[mask] == 2).sum())
    recall = tp / max(tp + fn, 1)
    prec   = tp / max(tp + fp, 1)
    ax.set_title(f"Detection @{thr}\nrecall={recall:.2f}  prec={prec:.2f}",
                 fontsize=8, pad=3)
    ax.axis("off")


def main():
    OUTDIR.mkdir(exist_ok=True)

    # Load all 3 prediction npzs
    preds = {}
    for lead in [1, 2, 3]:
        path = f"predictions_mamba_dual_lead{lead}.npz"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing: {path}")
        preds[lead] = np.load(path, allow_pickle=True)

    mask  = preds[1]["mask"].astype(bool)
    H, W  = mask.shape
    cfg0  = CRISPConfig()
    raw   = np.load(cfg0.npz_path, allow_pickle=False)
    times_int = raw["times_int"].astype(int)   # (492,) yyyymm

    # Build: target_tidx → (sample_idx, input_range_str) for each lead
    # valid_t[i] + lead = target timestep index
    tgt_to_sample = {}   # lead → {target_tidx: (sample_idx, input_range_str)}
    for lead in [1, 2, 3]:
        tgt_to_sample[lead] = {}
        for i, vt in enumerate(preds[lead]["valid_t"]):
            tgt_tidx = int(vt) + lead
            tgt_to_sample[lead][tgt_tidx] = (i, str(preds[lead]["input_ranges"][i]))

    # Common target timesteps across all 3 leads
    common_tgt = sorted(
        set(tgt_to_sample[1]) & set(tgt_to_sample[2]) & set(tgt_to_sample[3])
    )
    print(f"Common target timesteps across all 3 leads: {len(common_tgt)}")

    # Rank by SEV fraction at the target month (from lead=1 ground truth)
    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    def yyyymm_str(yyyymm):
        yr, mo = yyyymm // 100, yyyymm % 100
        return f"{month_names[mo-1]} {yr}"

    sev_fracs = []
    for tgt_tidx in common_tgt:
        i, _ = tgt_to_sample[1][tgt_tidx]
        tc = preds[1]["true_class"][i]
        valid = mask & (tc >= 0)
        frac = float((tc[valid] == 0).sum()) / valid.sum() if valid.sum() > 0 else 0.0
        sev_fracs.append(frac)

    order  = np.argsort(sev_fracs)[::-1]
    top_targets = [common_tgt[i] for i in order[:N_TOP]]

    print(f"\nTop {N_TOP} target months:")
    for tgt_tidx in top_targets:
        tdate = yyyymm_str(int(times_int[tgt_tidx]))
        frac  = sev_fracs[common_tgt.index(tgt_tidx)]
        print(f"  {tdate}  SEV%={100*frac:.1f}%")

    cmap_cls, norm_cls = class_cmap_norm()
    legend_cls = [
        mpatches.Patch(color=CLASS_COLORS[0], label="SEV  (<10th pct)"),
        mpatches.Patch(color=CLASS_COLORS[1], label="MOD  (10–30th pct)"),
        mpatches.Patch(color=CLASS_COLORS[2], label="ND   (≥30th pct)"),
    ]
    legend_det = [
        mpatches.Patch(color=DETECT_COLORS["TP"], label="TP (SEV predicted)"),
        mpatches.Patch(color=DETECT_COLORS["FP"], label="FP (false alarm)"),
        mpatches.Patch(color=DETECT_COLORS["FN"], label="FN (missed SEV)"),
        mpatches.Patch(color=DETECT_COLORS["TN"], label="TN (correct)"),
    ]

    saved = []
    for tgt_tidx in top_targets:
        tdate = yyyymm_str(int(times_int[tgt_tidx]))

        # Ground truth from lead=1 sample (same target month for all leads)
        i1, _ = tgt_to_sample[1][tgt_tidx]
        tc_gt  = preds[1]["true_class"][i1].astype(np.int8)
        sev_pct = 100*(tc_gt[mask & (tc_gt >= 0)] == 0).mean()
        tc_plot = np.where(mask & (tc_gt >= 0), tc_gt, np.nan)

        fig, axes = plt.subplots(3, 4, figsize=(14, 10))
        fig.suptitle(
            f"Target month: {tdate}  (SEV={sev_pct:.1f}% of land)\n"
            f"Rows show how far in advance the prediction was made",
            fontsize=11, y=1.01
        )

        for ri, lead in enumerate([1, 2, 3]):
            idx, inp_range = tgt_to_sample[lead][tgt_tidx]
            pc = preds[lead]["pred_class"][idx].astype(np.int8)
            ps = preds[lead]["probs_sev"][idx].astype(np.float32)
            pc_plot = np.where(mask, pc, np.nan)
            ps_plot = np.where(mask, ps, np.nan)

            row_label = f"Lead {lead}  ({lead}-month ahead)\nInput: {inp_range}"

            # Col 0: Ground truth (same for all rows, labelled with row lead)
            ax = axes[ri, 0]
            ax.imshow(np.ma.masked_invalid(tc_plot), origin="lower",
                      cmap=cmap_cls, norm=norm_cls, interpolation="nearest")
            ax.set_title(f"{row_label}\nGround Truth", fontsize=8, pad=3)
            ax.axis("off")

            # Col 1: Predicted class
            ax = axes[ri, 1]
            ax.imshow(np.ma.masked_invalid(pc_plot), origin="lower",
                      cmap=cmap_cls, norm=norm_cls, interpolation="nearest")
            ax.set_title(f"Predicted Class\nmean P(SEV)={ps[mask].mean():.3f}", fontsize=8, pad=3)
            ax.axis("off")

            # Col 2: P(SEV) heatmap
            ax = axes[ri, 2]
            im = ax.imshow(np.ma.masked_invalid(ps_plot), origin="lower",
                           cmap=PSEV_CMAP, vmin=0, vmax=0.5, interpolation="nearest")
            ax.set_title("P(SEV) heatmap", fontsize=8, pad=3)
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            # Col 3: Detection
            draw_detection(axes[ri, 3], ps, tc_gt, mask, THR)

        fig.legend(handles=legend_cls, loc="lower left",
                   bbox_to_anchor=(0.01, -0.05), ncol=3, fontsize=8, frameon=True)
        fig.legend(handles=legend_det, loc="lower right",
                   bbox_to_anchor=(0.99, -0.05), ncol=4, fontsize=8, frameon=True)

        plt.tight_layout(rect=[0, 0.05, 1, 1])
        tag = tdate.replace(" ", "_")
        out = OUTDIR / f"lead_degradation_{tag}.png"
        fig.savefig(out, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {out}")
        saved.append(str(out))

    print(f"\nDone. {len(saved)} figures saved.")


if __name__ == "__main__":
    main()
