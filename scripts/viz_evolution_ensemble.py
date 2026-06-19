#!/usr/bin/env python3
# scripts/viz_evolution_ensemble.py
"""View-1 fixed-INPUT forecast evolution from the deployed calibrated ensemble prediction npz.

For ONE fixed input window, show how the forecast evolves as the target month moves
further out: lead1 predicts t+1, lead2 predicts t+2, lead3 predicts t+3 — all from the
SAME 6-month input window. This is the complement of regen_lead_degradation.py (which
fixes the TARGET and varies the lead): here we fix the INPUT and vary the target.

The existing scripts/viz_evolution.py does this concept but forward-passes single-seed
(seed_42) checkpoints. This version reads predictions_mamba_dual_lead{1,2,3}.npz directly,
so it reflects the DEPLOYED calibrated 5-seed ensemble (calibrated ensemble), offline/CPU — no GPU.

Lead alignment is by the `input_ranges` STRING (same input-window string across the three
npz ⇒ same fixed 6-month input), NOT by raw index. For input 'Feb 2018 – Jul 2018':
  lead1.npz @ target Aug 2018 | lead2.npz @ target Sep 2018 | lead3.npz @ target Oct 2018.

Layout (mirrors regen_lead_degradation styling), 3 rows x 3 cols:
  cols = forecast 1 / 2 / 3 months out (L1 t+1 | L2 t+2 | L3 t+3)
  row 0 = Ground Truth (the differing target month of each column)
  row 1 = Predicted Class (+ mean P(SEV))
  row 2 = P(SEV) heatmap

Usage:
  python scripts/viz_evolution_ensemble.py                     # default onset case
  python scripts/viz_evolution_ensemble.py --input_range "Feb 2018 – Jul 2018"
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
THR = 0.2

CLS_CMAP = ListedColormap(["#a50f15", "#fd8d3c", "#fee8c8"])   # SEV, MOD, ND
CLS_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], CLS_CMAP.N)
PSEV_CMAP = "Reds"


def masked(arr, mask, fill=np.nan):
    out = np.full(arr.shape, fill, dtype=float)
    out[mask] = arr[mask]
    return out


def load_lead(L):
    d = np.load(os.path.join(BASE, f"predictions_mamba_dual_lead{L}.npz"),
                allow_pickle=True)
    return {
        "probs_sev": d["probs_sev"], "pred_class": d["pred_class"],
        "true_class": d["true_class"], "mask": d["mask"].astype(bool),
        "dates": [str(x) for x in d["target_dates"]],
        "inputs": [str(x) for x in d["input_ranges"]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_range", default="Feb 2018 – Jul 2018",
                    help="shared 6-month input-window string (matches npz input_ranges)")
    args = ap.parse_args()

    data = {L: load_lead(L) for L in (1, 2, 3)}
    mask = data[1]["mask"]
    inp = args.input_range

    # Resolve the column timestep for each lead via the shared input string.
    idx = {}
    for L in (1, 2, 3):
        if inp not in data[L]["inputs"]:
            sys.exit(f"input_range {inp!r} not found in lead{L} npz "
                     f"(example: {data[L]['inputs'][0]!r})")
        idx[L] = data[L]["inputs"].index(inp)
    targets = {L: data[L]["dates"][idx[L]] for L in (1, 2, 3)}
    print(f"Fixed input window: {inp}")
    for L in (1, 2, 3):
        print(f"  Lead {L}  ->  target {targets[L]}")

    fig, axes = plt.subplots(3, 3, figsize=(11, 9.5))
    for col, L in enumerate((1, 2, 3)):
        dl = data[L]; i = idx[L]
        gt = dl["true_class"][i].astype(int)
        pred = dl["pred_class"][i].astype(int)
        psev = dl["probs_sev"][i]
        valid = mask & (gt >= 0)
        sev_frac = 100.0 * (gt[valid] == 0).mean()

        ax = axes[0, col]
        ax.imshow(masked(gt, valid), cmap=CLS_CMAP, norm=CLS_NORM,
                  origin="lower", interpolation="nearest")
        ax.set_title(f"Forecast +{L} month{'s' if L > 1 else ''}\n"
                     f"target {targets[L]}  (SEV={sev_frac:.1f}%)\nGround Truth",
                     fontsize=8)

        ax = axes[1, col]
        ax.imshow(masked(pred, valid), cmap=CLS_CMAP, norm=CLS_NORM,
                  origin="lower", interpolation="nearest")
        ax.set_title(f"Predicted Class\nmean P(SEV)={psev[valid].mean():.3f}", fontsize=8)

        ax = axes[2, col]
        im = ax.imshow(masked(psev, valid), cmap=PSEV_CMAP, vmin=0, vmax=0.5,
                       origin="lower", interpolation="nearest")
        ax.set_title("P(SEV) heatmap", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    fig.suptitle(f"Fixed-input forecast evolution  (calibrated ensemble)\n"
                 f"Input window: {inp}  |  columns = forecasts 1/2/3 months out",
                 fontsize=11, y=0.995)
    fig.legend(handles=[
        Patch(fc="#a50f15", label="SEV (<10th pct)"),
        Patch(fc="#fd8d3c", label="MOD (10-30th pct)"),
        Patch(fc="#fee8c8", label="ND (>30th pct)"),
    ], loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])

    safe = inp.replace(" ", "_").replace("–", "to").replace("-", "to")
    out = os.path.join(OUT_DIR, f"viz_evolution_ens_{safe}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
