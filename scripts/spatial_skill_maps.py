#!/usr/bin/env python3
"""
Per-pixel discrimination (P(SEV) AUC) and categorical skill (HSS) maps for the final
5-seed calibrated ensemble, leads 1-3, over the test period (2016-2022).

Reads the prediction npz (predictions_mamba_dual_lead{L}.npz) offline/CPU -- NOT
checkpoint forward passes -- so the maps match the headline ensemble.

Row 1 -- per-pixel P(SEV) AUC: at each pixel, how well the calibrated severe-drought
probability ranks the months that were truly severe above the rest (Mann-Whitney AUC).
Computed ONLY at pixels with at least MIN_SEV true-severe test months; the rest are
greyed as "insufficient severe sample". This is the key fix over the old recall map:
a coloured pixel always experienced real severe drought, so the map never conflates
"no event to detect" with "event missed". Discrimination is also the on-message
quantity, since the operational output is the calibrated P(SEV) elevated-risk map
rather than the argmax hard label.

Row 2 -- per-pixel HSS: three-class categorical skill against chance from the per-pixel
confusion matrix; pixels that never left the no-drought class (degenerate HSS, denom<=0)
are greyed.

NOTE: both are PER-PIXEL means over the test period and are therefore lower than the
pooled headline metrics (Tables tab:headline / tab:elevrisk), which aggregate all
pixel-months into a single statistic. The two are different aggregations of the same
forecast, not a discrepancy.

Outputs:
  experiments/spatial_skill_maps.npz
  experiments/spatial_skill_maps.png

Usage:
  python scripts/spatial_skill_maps.py
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


NPZ     = "predictions_mamba_dual_lead{}.npz"
OUT_DIR = "experiments"
LEADS   = [1, 2, 3]
MIN_SEV = 3   # minimum true-severe months to compute a per-pixel AUC


def per_pixel_auc(probs_sev: np.ndarray, severe: np.ndarray, valid: np.ndarray,
                  min_sev: int = MIN_SEV) -> tuple[np.ndarray, np.ndarray]:
    """Mann-Whitney AUC of P(SEV) separating true-severe from non-severe months, per
    pixel. Returns (auc(H,W) with NaN where not computable, n_sev(H,W))."""
    T, H, W = probs_sev.shape
    n_sev = (severe & valid).sum(0)
    auc = np.full((H, W), np.nan, np.float32)
    ys, xs = np.where(n_sev >= min_sev)
    for h, w in zip(ys, xs):
        v = valid[:, h, w]
        p = probs_sev[v, h, w]
        y = severe[v, h, w]
        pos = p[y]
        neg = p[~y]
        if pos.size < 1 or neg.size < 1:
            continue
        order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
        ranks = np.empty(order.size)
        ranks[order] = np.arange(1, order.size + 1)
        rpos = ranks[:pos.size].sum()
        auc[h, w] = (rpos - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size)
    return auc, n_sev


def hss_from_conf(conf: np.ndarray) -> np.ndarray:
    """conf: (H, W, 3, 3) int. Returns HSS (H, W), NaN where degenerate (denom<=0)."""
    n        = conf.sum((-1, -2)).astype(float)
    correct  = conf[:, :, 0, 0] + conf[:, :, 1, 1] + conf[:, :, 2, 2]
    row      = conf.sum(-1).astype(float)
    col      = conf.sum(-2).astype(float)
    expected = (row * col).sum(-1) / np.maximum(n, 1)
    denom    = n - expected
    with np.errstate(invalid="ignore", divide="ignore"):
        hss = (correct - expected) / denom
    return np.where(denom > 0, hss, np.nan)


def load_lead(lead: int):
    d = np.load(NPZ.format(lead), allow_pickle=True)
    mask      = d["mask"].astype(bool)
    probs_sev = d["probs_sev"].astype(np.float32)
    pred      = d["pred_class"].astype(np.int64)
    truth     = d["true_class"].astype(np.int64)
    return mask, probs_sev, pred, truth


def main():
    auc_maps = hss_maps = sev_maps = None
    sample_mask = None

    for li, lead in enumerate(LEADS):
        mask, probs_sev, pred, truth = load_lead(lead)
        if auc_maps is None:
            H, W = mask.shape
            auc_maps = np.full((3, H, W), np.nan, np.float32)
            hss_maps = np.full((3, H, W), np.nan, np.float32)
            sev_maps = np.zeros((3, H, W), np.int32)
            sample_mask = mask
        valid  = (truth >= 0) & mask[None]
        severe = (truth == 0)

        auc, n_sev = per_pixel_auc(probs_sev, severe, valid)

        conf = np.zeros((H, W, 3, 3), np.int32)
        for tc in range(3):
            for pc in range(3):
                conf[:, :, tc, pc] = (valid & (truth == tc) & (pred == pc)).sum(0)
        hss = hss_from_conf(conf)

        auc_maps[li] = np.where(mask, auc, np.nan)
        hss_maps[li] = np.where(mask, hss, np.nan)
        sev_maps[li] = n_sev
        print(f"Lead {lead}: AUC px={np.isfinite(auc_maps[li]).sum()} "
              f"meanAUC={np.nanmean(auc_maps[li]):.3f}  "
              f"HSS px={np.isfinite(hss_maps[li]).sum()} "
              f"meanHSS={np.nanmean(hss_maps[li]):.3f}")

    mask = sample_mask
    out_npz = os.path.join(OUT_DIR, "spatial_skill_maps.npz")
    np.savez(out_npz, auc_sev=auc_maps, hss=hss_maps, n_sev=sev_maps, mask=mask)
    print(f"Saved arrays -> {out_npz}")

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.suptitle("DroughtMamba -- per-pixel discrimination and skill "
                 "(calibrated five-seed ensemble, test set 2016-2022)",
                 fontsize=12, y=1.01)

    grey = mcolors.ListedColormap(["0.85"])
    cmap = plt.get_cmap("RdYlGn")
    rows = [
        ("P(SEV) AUC", auc_maps, mcolors.TwoSlopeNorm(vmin=0.2, vcenter=0.5, vmax=1.0)),
        ("HSS",        hss_maps, mcolors.TwoSlopeNorm(vmin=-0.2, vcenter=0.0, vmax=1.0)),
    ]

    for ri, (row_title, maps, norm) in enumerate(rows):
        for li, lead in enumerate(LEADS):
            ax = axes[ri, li]
            land_bg = np.ma.masked_where(~mask, np.ones(mask.shape))
            ax.imshow(land_bg, cmap=grey, vmin=0, vmax=1, origin="lower",
                      aspect="equal", interpolation="nearest")
            arr = np.ma.masked_invalid(maps[li])
            im  = ax.imshow(arr, cmap=cmap, norm=norm, origin="lower",
                            aspect="equal", interpolation="nearest")
            mean_val = np.nanmean(maps[li])
            ncomp    = int(np.isfinite(maps[li]).sum())
            ax.set_title(f"Lead {lead}  (mean={mean_val:.3f}, n={ncomp} px)", fontsize=9)
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        # row label (axis is off, so place explicit text on the first column)
        axes[ri, 0].text(-0.06, 0.5, row_title, transform=axes[ri, 0].transAxes,
                         rotation=90, va="center", ha="center", fontsize=11)

    plt.tight_layout()
    out_png = os.path.join(OUT_DIR, "spatial_skill_maps.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {out_png}")


if __name__ == "__main__":
    main()
