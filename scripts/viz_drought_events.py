#!/usr/bin/env python3
"""
Visualization: key drought events in the test period across all 3 leads.

Selects the N_TOP most SEV-heavy test months (by land-pixel SEV fraction)
and for each shows a 3-row (lead=1/2/3) × 4-col figure:
  Col 1: Ground truth (SEV / MOD / ND)
  Col 2: Predicted class
  Col 3: P(SEV) heatmap
  Col 4: Detection at thr=0.20 (TP=red / FP=orange / FN=darkred / TN=lightgrey)

Outputs:
  experiments/drought_event_{target_date}.png  (one per selected month)
  experiments/drought_events_summary.png       (all events in one figure)

Run: python scripts/viz_drought_events.py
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

OUTDIR  = Path("experiments")
N_TOP   = 8      # number of most-SEV months to show
THR     = 0.20   # P(SEV) threshold for detection panel

CLASS_COLORS  = ["#C0392B", "#E67E22", "#ECF0F1"]   # SEV=red, MOD=orange, ND=lightgrey
PSEV_COLORS   = ["#FFFFFF", "#FEF0D9", "#FDCC8A", "#FC8D59", "#E34A33", "#B30000"]
PSEV_CMAP     = mcolors.LinearSegmentedColormap.from_list("psev", PSEV_COLORS, N=256)
DETECT_COLORS = {
    "TP": "#C0392B",   # true SEV, predicted SEV → red
    "FP": "#E67E22",   # not SEV, predicted SEV → orange
    "FN": "#7F0000",   # true SEV, not predicted → dark red
    "TN": "#D5D8DC",   # not SEV, not predicted → light grey
}

LEAD_LABELS = ["Lead 1", "Lead 2", "Lead 3"]


def class_cmap_norm():
    cmap = mcolors.ListedColormap(CLASS_COLORS)
    norm = mcolors.BoundaryNorm([0, 1, 2, 3], cmap.N)
    return cmap, norm


def style_ax(ax, title="", fontsize=9):
    ax.set_title(title, fontsize=fontsize, pad=3)
    ax.axis("off")


def draw_detection(ax, p_sev, true_cls, mask, thr, title=""):
    det = np.full(mask.shape, np.nan)
    det[mask & (true_cls == 0)  & (p_sev > thr)]  = 0   # TP
    det[mask & (true_cls != 0)  & (p_sev > thr)]  = 1   # FP
    det[mask & (true_cls == 0)  & (p_sev <= thr)] = 2   # FN
    det[mask & (true_cls > 0)   & (p_sev <= thr)] = 3   # TN
    det[~mask] = np.nan

    cmap = mcolors.ListedColormap([DETECT_COLORS[k] for k in ["TP","FP","FN","TN"]])
    norm = mcolors.BoundaryNorm([0,1,2,3,4], cmap.N)
    ax.imshow(np.ma.masked_invalid(det), origin="lower", cmap=cmap, norm=norm,
              interpolation="nearest")

    tp = int((det[mask] == 0).sum())
    fp = int((det[mask] == 1).sum())
    fn = int((det[mask] == 2).sum())
    denom_rec = tp + fn
    recall = tp / denom_rec if denom_rec > 0 else 0.0
    denom_prec = tp + fp
    prec   = tp / denom_prec if denom_prec > 0 else 0.0
    ax.set_title(f"{title}\nrecall={recall:.2f}  prec={prec:.2f}", fontsize=8, pad=3)
    ax.axis("off")


def main():
    OUTDIR.mkdir(exist_ok=True)

    # Load predictions for all 3 leads
    preds = {}
    for lead in [1, 2, 3]:
        path = f"predictions_mamba_dual_lead{lead}.npz"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing: {path}. Run generate_predictions.py first.")
        preds[lead] = np.load(path, allow_pickle=True)

    mask = preds[1]["mask"].astype(bool)   # (H, W)
    H, W = mask.shape

    # Find common test months across all leads (by valid_t)
    sets = [set(preds[l]["valid_t"].tolist()) for l in [1, 2, 3]]
    common_t = sorted(sets[0] & sets[1] & sets[2])
    print(f"Common test timesteps: {len(common_t)}")

    # Build index maps: valid_t → position in each lead's npz
    t2idx = {l: {int(t): i for i, t in enumerate(preds[l]["valid_t"])} for l in [1,2,3]}

    # Rank by SEV fraction (lead=1 target, land pixels only)
    sev_fracs = []
    for t in common_t:
        i = t2idx[1][t]
        tc = preds[1]["true_class"][i]   # (H, W), -1 = ocean
        valid = mask & (tc >= 0)
        frac = float((tc[valid] == 0).sum()) / valid.sum() if valid.sum() > 0 else 0.0
        sev_fracs.append(frac)

    order = np.argsort(sev_fracs)[::-1]
    top_t = [common_t[i] for i in order[:N_TOP]]
    print(f"\nTop {N_TOP} most SEV-heavy months (by lead=1 target SEV fraction):")
    for t in top_t:
        i = t2idx[1][t]
        tdate = preds[1]["target_dates"][i]
        irange = preds[1]["input_ranges"][i]
        frac = sev_fracs[common_t.index(t)]
        print(f"  {irange} → {tdate}  SEV%={100*frac:.1f}%")

    cmap_cls, norm_cls = class_cmap_norm()
    legend_patches = [
        mpatches.Patch(color=CLASS_COLORS[0], label="SEV (<10th pct)"),
        mpatches.Patch(color=CLASS_COLORS[1], label="MOD (10–30th pct)"),
        mpatches.Patch(color=CLASS_COLORS[2], label="ND (≥30th pct)"),
    ]
    det_patches = [
        mpatches.Patch(color=DETECT_COLORS["TP"], label="TP (SEV predicted)"),
        mpatches.Patch(color=DETECT_COLORS["FP"], label="FP (false alarm)"),
        mpatches.Patch(color=DETECT_COLORS["FN"], label="FN (missed SEV)"),
        mpatches.Patch(color=DETECT_COLORS["TN"], label="TN (correct ND/MOD)"),
    ]

    # ── Per-event figures ─────────────────────────────────────────────────────
    saved = []
    for t in top_t:
        fig, axes = plt.subplots(3, 4, figsize=(14, 10))
        i1 = t2idx[1][t]
        tdate  = preds[1]["target_dates"][i1]
        irange = preds[1]["input_ranges"][i1]
        fig.suptitle(f"Input: {irange}   →   Target: {tdate}", fontsize=12, y=1.01)

        for ri, lead in enumerate([1, 2, 3]):
            idx = t2idx[lead][t]
            tc  = preds[lead]["true_class"][idx].astype(np.int8)
            pc  = preds[lead]["pred_class"][idx].astype(np.int8)
            ps  = preds[lead]["probs_sev"][idx].astype(np.float32)

            tc_plot = np.where(mask & (tc >= 0), tc, np.nan)
            pc_plot = np.where(mask,              pc, np.nan)

            # Col 0: Ground truth
            ax = axes[ri, 0]
            ax.imshow(np.ma.masked_invalid(tc_plot), origin="lower",
                      cmap=cmap_cls, norm=norm_cls, interpolation="nearest")
            sev_pct = 100*(tc[mask & (tc >= 0)] == 0).mean()
            style_ax(ax, f"{LEAD_LABELS[ri]}\nGround Truth  SEV={sev_pct:.1f}%")

            # Col 1: Predicted class
            ax = axes[ri, 1]
            ax.imshow(np.ma.masked_invalid(pc_plot), origin="lower",
                      cmap=cmap_cls, norm=norm_cls, interpolation="nearest")
            psev_land = ps[mask].mean()
            style_ax(ax, f"Predicted Class\nmean P(SEV)={psev_land:.3f}")

            # Col 2: P(SEV) heatmap
            ax = axes[ri, 2]
            ps_plot = np.where(mask, ps, np.nan)
            im = ax.imshow(np.ma.masked_invalid(ps_plot), origin="lower",
                           cmap=PSEV_CMAP, vmin=0, vmax=0.5, interpolation="nearest")
            style_ax(ax, f"P(SEV) heatmap\nthr={THR}")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            # Col 3: Detection at thr=0.20
            draw_detection(axes[ri, 3], ps, tc, mask, THR,
                           title=f"Detection thr={THR}")

        # Add legends outside
        fig.legend(handles=legend_patches, loc="lower left",
                   bbox_to_anchor=(0.01, -0.04), ncol=3, fontsize=8, frameon=True)
        fig.legend(handles=det_patches, loc="lower right",
                   bbox_to_anchor=(0.99, -0.04), ncol=4, fontsize=8, frameon=True)

        plt.tight_layout(rect=[0, 0.04, 1, 1])
        tag = tdate.replace(" ", "_")
        out = OUTDIR / f"drought_event_{tag}.png"
        fig.savefig(out, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {out}")
        saved.append(str(out))

    # ── Summary: 2×4 grid of event thumbnails (P(SEV) at lead=1) ─────────────
    fig2, axes2 = plt.subplots(2, 4, figsize=(16, 7))
    axes2 = axes2.flatten()
    fig2.suptitle("Top drought events — P(SEV) at Lead=1 (calibrated, mamba_dual 5-seed mean)",
                  fontsize=12)

    for ai, t in enumerate(top_t[:8]):
        ax = axes2[ai]
        idx = t2idx[1][t]
        ps  = preds[1]["probs_sev"][idx].astype(np.float32)
        tdate = preds[1]["target_dates"][idx]
        irange = preds[1]["input_ranges"][idx]
        ps_plot = np.where(mask, ps, np.nan)
        im = ax.imshow(np.ma.masked_invalid(ps_plot), origin="lower",
                       cmap=PSEV_CMAP, vmin=0, vmax=0.5, interpolation="nearest")
        sev_pct = 100*(preds[1]["true_class"][idx][mask & (preds[1]["true_class"][idx] >= 0)] == 0).mean()
        ax.set_title(f"{tdate}  SEV={sev_pct:.0f}%\nInput: {irange}", fontsize=8)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="P(SEV)")

    plt.tight_layout()
    summary_out = OUTDIR / "drought_events_summary.png"
    fig2.savefig(summary_out, dpi=130, bbox_inches="tight")
    plt.close(fig2)
    print(f"\nSaved summary: {summary_out}")
    saved.append(str(summary_out))

    return saved


if __name__ == "__main__":
    main()
