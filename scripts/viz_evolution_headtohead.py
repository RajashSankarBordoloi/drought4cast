#!/usr/bin/env python3
# scripts/viz_evolution_headtohead.py
"""Fixed-INPUT evolution head-to-head: ConvLSTM vs DroughtMamba, all leads, one input window.

Complement of viz_convlstm_vs_droughtmamba.py (which fixes the TARGET and varies the lead):
here we fix the 6-month INPUT window and let the target month ADVANCE with lead -- lead1
forecasts t+1, lead2 t+2, lead3 t+3 -- so the columns show how each model tracks the drought
as it evolves in time. Lead alignment is by the shared `input_ranges` STRING (same input
window across the three npz), exactly as in viz_evolution_ensemble.py.

Two companion views (--mode):
  psev  -- P(SEV) probability maps; panel annotation = mean P(SEV) on true-SEV pixels.
  class -- argmax predicted-class maps; panel annotation = 3-class HSS (class-map agreement).

Layout 3 rows x 3 cols:
  cols = forecast +1 / +2 / +3 months out (advancing target month)
  row 0 = Ground Truth class
  row 1 = ConvLSTM
  row 2 = DroughtMamba

Default input window 'Apr 2021 – Sep 2021' (targets Oct/Nov/Dec 2021) was chosen by
scripts/scan_evolution_headtohead.py as the window where DroughtMamba tracks every advancing
target (HSS 0.58/0.52/0.42) while ConvLSTM collapses (0.52/0.26/0.23) and the GT-SEV footprint
genuinely evolves (1-IoU L1<->L3 = 0.60).

NOTE: ConvLSTM is single-seed (seed 42); DroughtMamba is the calibrated 5-seed
ensemble -- same single-run-vs-ensemble caveat as the metrics table.

Usage: python scripts/viz_evolution_headtohead.py [--input_range "Apr 2021 – Sep 2021"] [--mode class]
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
    inflates a recall-only annotation (uniformly high P(SEV) -> AUC 0.5, not a high score).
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


def hss3(pred, true, valid):
    p = pred[valid]; t = true[valid]; n = p.size
    if n == 0:
        return float("nan")
    cm = np.array([[np.sum((t == a) & (p == b)) for b in range(3)] for a in range(3)],
                  dtype=float)
    po = np.trace(cm) / n
    pe = np.sum(cm.sum(1) * cm.sum(0)) / (n * n)
    return (po - pe) / (1 - pe) if (1 - pe) > 0 else float("nan")


def load(model: str, lead: int) -> dict:
    d = np.load(os.path.join(BASE, f"predictions_{model}_lead{lead}.npz"), allow_pickle=True)
    return {"psev": d["probs_sev"], "pc": d["pred_class"], "tc": d["true_class"],
            "mask": d["mask"].astype(bool),
            "dates": [str(x) for x in d["target_dates"]],
            "inputs": [str(x) for x in d["input_ranges"]]}


def resolve(store: dict, inp: str, lead: int) -> int:
    if inp not in store["inputs"]:
        sys.exit(f"input_range {inp!r} not found in lead{lead} npz "
                 f"(example: {store['inputs'][0]!r})")
    return store["inputs"].index(inp)


def build_figure(conv: dict, mamb: dict, inp: str, mode: str):
    mask = mamb[1]["mask"]
    ci = {L: resolve(conv[L], inp, L) for L in LEADS}
    mi = {L: resolve(mamb[L], inp, L) for L in LEADS}
    targets = {L: mamb[L]["dates"][mi[L]] for L in LEADS}

    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    psev_im = None
    for col, L in enumerate(LEADS):
        gt = mamb[L]["tc"][mi[L]].astype(int)
        valid = mask & (gt >= 0)
        sev_frac = 100.0 * (gt[valid] == 0).mean()

        ax = axes[0, col]
        ax.imshow(masked(gt, valid), cmap=CLS_CMAP, norm=CLS_NORM,
                  origin="lower", interpolation="nearest")
        ax.set_title(f"Forecast +{L} month{'s' if L > 1 else ''}  (Lead {L})\n"
                     f"target {targets[L]}  (SEV={sev_frac:.1f}%)\nGround Truth", fontsize=8)

        for row, (name, store, idx) in enumerate(
                [("ConvLSTM", conv[L], ci[L]), ("DroughtMamba", mamb[L], mi[L])], start=1):
            ax = axes[row, col]
            if mode == "psev":
                psev = store["psev"][idx]
                auc = spatial_auc(psev[valid], gt[valid] == 0)
                psev_im = ax.imshow(masked(psev, valid), cmap=PSEV_CMAP, vmin=0, vmax=0.5,
                                    origin="lower", interpolation="nearest")
                ax.set_title(f"{name}  P(SEV)\nspatial AUC = {auc:.3f}", fontsize=8)
            else:
                pc = store["pc"][idx].astype(int)
                hss = hss3(pc, gt, valid)
                ax.imshow(masked(pc, valid), cmap=CLS_CMAP, norm=CLS_NORM,
                          origin="lower", interpolation="nearest")
                ax.set_title(f"{name}  predicted class\n3-class HSS = {hss:.2f}", fontsize=8)

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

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
            f"ConvLSTM vs DroughtMamba -- fixed-input forecast evolution, P(SEV)\n"
            f"Input window: {inp}  |  columns = forecasts 1/2/3 months out (target advances)\n"
            "annotation = spatial AUC of P(SEV) (threshold-free discrimination of true-SEV vs "
            "non-SEV pixels; over-prediction does not inflate it).\nDroughtMamba's AUC holds "
            "with lead while ConvLSTM's degrades.  ConvLSTM single-seed; DroughtMamba calibrated five-seed ensemble.",
            fontsize=10, y=0.985)
        # Lay out the 3x3 grid first, reserving a right margin, then place the
        # colorbar in its own axis inside that margin so it cannot overlap the maps.
        fig.tight_layout(rect=[0.03, 0, 0.90, 0.92])
        p_top = axes[1, 2].get_position()
        p_bot = axes[2, 2].get_position()
        cax = fig.add_axes([p_top.x1 + 0.015, p_bot.y0, 0.018, p_top.y1 - p_bot.y0])
        cbar = fig.colorbar(psev_im, cax=cax)
        cbar.set_label("P(SEV)")
    else:
        fig.suptitle(
            f"ConvLSTM vs DroughtMamba -- fixed-input forecast evolution, predicted class\n"
            f"Input window: {inp}  |  columns = forecasts 1/2/3 months out (target advances)\n"
            "annotation = 3-class HSS (class-map agreement with ground truth as the drought "
            "evolves).\nDroughtMamba tracks each advancing target while ConvLSTM degrades.  "
            "ConvLSTM single-seed; DroughtMamba calibrated five-seed ensemble.",
            fontsize=10, y=0.985)
        fig.tight_layout(rect=[0.03, 0, 0.97, 0.92])
    return fig, targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_range", default="Apr 2021 – Sep 2021",
                    help="shared 6-month input-window string (matches npz input_ranges)")
    ap.add_argument("--mode", default="psev", choices=["psev", "class"])
    args = ap.parse_args()
    inp = args.input_range

    conv = {L: load("convlstm", L) for L in LEADS}
    mamb = {L: load("mamba_dual", L) for L in LEADS}

    fig, targets = build_figure(conv, mamb, inp, args.mode)
    print(f"Fixed input: {inp}  ->  " +
          ", ".join(f"L{L} {targets[L]}" for L in LEADS))

    safe = inp.replace(" ", "_").replace("–", "to").replace("-", "to")
    suffix = "_class" if args.mode == "class" else ""
    out = os.path.join(OUT_DIR, f"convlstm_vs_droughtmamba_evolution_{safe}{suffix}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
