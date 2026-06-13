#!/usr/bin/env python3
"""
Per-pixel HSS and recall_sev maps for the DEPLOYED 5-seed ENS-cal ensemble, leads 1-3.

Reads the deployed prediction npz (predictions_mamba_dual_lead{L}.npz) — NOT
checkpoint forward passes — so the maps match the v1.1 headline and run offline/CPU.
The pre-2026-06-10 version summed PER-SEED confusion matrices (each seed's own
argmax); this uses the deployed ENS-cal `pred_class` (argmax of the calibrated
ensemble-mean probs), i.e. the actual operational forecast, vs `true_class`.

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


NPZ      = "predictions_mamba_dual_lead{}.npz"
OUT_DIR  = "experiments"
LEADS    = [1, 2, 3]


def recall_sev_from_conf(conf: np.ndarray) -> np.ndarray:
    """conf: (H, W, 3, 3) int. Returns recall_sev (H, W)."""
    tp_sev = conf[:, :, 0, 0]
    n_sev  = conf[:, :, 0, :].sum(axis=-1)
    return tp_sev / np.maximum(n_sev, 1).astype(float)


def hss_from_conf(conf: np.ndarray) -> np.ndarray:
    """conf: (H, W, 3, 3) int. Returns HSS (H, W)."""
    n        = conf.sum(axis=(-1, -2)).astype(float)
    correct  = conf[:, :, 0, 0] + conf[:, :, 1, 1] + conf[:, :, 2, 2]
    row      = conf.sum(axis=-1).astype(float)
    col      = conf.sum(axis=-2).astype(float)
    expected = (row * col).sum(axis=-1) / np.maximum(n, 1)
    denom    = n - expected
    with np.errstate(invalid="ignore", divide="ignore"):
        hss = (correct - expected) / denom
    return np.where(denom > 0, hss, 0.0)


def conf_from_npz(lead: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel (H,W,3,3) confusion from the deployed ENS-cal pred_class vs
    true_class over land pixels; also returns the land mask."""
    d = np.load(NPZ.format(lead), allow_pickle=True)
    mask  = d["mask"].astype(bool)            # (H, W)
    preds = d["pred_class"].astype(np.int64)  # (T, H, W)
    truth = d["true_class"].astype(np.int64)  # (T, H, W)
    H, W = mask.shape
    valid = (truth >= 0) & mask[None]         # land + labelled
    conf = np.zeros((H, W, 3, 3), dtype=np.int32)
    for tc in range(3):
        for pc in range(3):
            conf[:, :, tc, pc] = (valid & (truth == tc) & (preds == pc)).sum(axis=0)
    return conf, mask


def main():
    sample_mask = None
    recall_maps = None
    hss_maps    = None

    for li, lead in enumerate(LEADS):
        conf, mask = conf_from_npz(lead)
        if recall_maps is None:
            H, W = mask.shape
            recall_maps = np.zeros((3, H, W), dtype=np.float32)
            hss_maps    = np.zeros((3, H, W), dtype=np.float32)
            sample_mask = mask
        recall_maps[li] = recall_sev_from_conf(conf)
        hss_maps[li]    = hss_from_conf(conf)
        print(f"Lead {lead}: mean recall_sev={recall_maps[li][mask].mean():.3f}  "
              f"mean_hss={hss_maps[li][mask].mean():.3f}")

    mask = sample_mask
    out_npz = os.path.join(OUT_DIR, "spatial_skill_maps.npz")
    np.savez(out_npz, recall_sev=recall_maps, hss=hss_maps, mask=mask)
    print(f"Saved arrays -> {out_npz}")

    recall_cmap = mcolors.LinearSegmentedColormap.from_list(
        "recall", ["#FFFFFF", "#FEF0D9", "#FDCC8A", "#FC8D59", "#E34A33", "#B30000"], N=256
    )
    hss_cmap = plt.get_cmap("RdYlGn")

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.suptitle("mamba_dual -- Per-pixel skill (deployed 5-seed ENS-cal, test set 2016-2022)",
                 fontsize=12, y=1.01)

    row_titles = ["recall_SEV", "HSS"]
    cmaps      = [recall_cmap, hss_cmap]
    vmins      = [0.0, -0.2]
    vmaxs      = [1.0,  1.0]
    maps_list  = [recall_maps, hss_maps]

    for ri, (row_title, cmap, vmin, vmax, maps) in enumerate(
            zip(row_titles, cmaps, vmins, vmaxs, maps_list)):
        for li, lead in enumerate(LEADS):
            ax  = axes[ri, li]
            arr = np.ma.masked_where(~mask, maps[li])
            im  = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax,
                            interpolation="nearest", aspect="equal", origin="lower")
            mean_val = maps[li][mask].mean()
            ax.set_title(f"Lead {lead}  (mean={mean_val:.3f})", fontsize=9)
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        axes[ri, 0].set_ylabel(row_title, fontsize=10)

    plt.tight_layout()
    out_png = os.path.join(OUT_DIR, "spatial_skill_maps.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {out_png}")


if __name__ == "__main__":
    main()
