#!/usr/bin/env python3
"""
Per-pixel HSS and recall_sev maps from 5-seed x 3-lead mamba_dual ensemble.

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
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from config import CRISPConfig
from models.drought_mamba import DroughtMamba
from data.dataset import DroughtDataset
from data.calibration import fit_temperature, apply_temperature


NPZ      = "data/processed/preprocessed_data_seq_len_6.npz"
OUT_DIR  = "experiments"
SEEDS    = [42, 43, 44, 45, 46]
LEADS    = [1, 2, 3]
H, W     = 129, 135

CKPT_DIRS = {
    (seed, 1): f"checkpoints/v3_temporal_seed_{seed}"
    for seed in SEEDS
} | {
    (seed, lead): f"checkpoints/v3_temporal_lead{lead}_seed_{seed}"
    for seed in SEEDS for lead in [2, 3]
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def recall_sev_from_conf(conf: np.ndarray) -> np.ndarray:
    """conf: (H, W, 3, 3) int32. Returns recall_sev (H, W)."""
    tp_sev = conf[:, :, 0, 0]
    n_sev  = conf[:, :, 0, :].sum(axis=-1)
    return tp_sev / np.maximum(n_sev, 1).astype(float)


def hss_from_conf(conf: np.ndarray) -> np.ndarray:
    """conf: (H, W, 3, 3) int32. Returns HSS (H, W)."""
    n        = conf.sum(axis=(-1, -2)).astype(float)
    correct  = conf[:, :, 0, 0] + conf[:, :, 1, 1] + conf[:, :, 2, 2]
    row      = conf.sum(axis=-1).astype(float)
    col      = conf.sum(axis=-2).astype(float)
    expected = (row * col).sum(axis=-1) / np.maximum(n, 1)
    denom    = n - expected
    return np.where(denom > 0, (correct - expected) / denom, 0.0)


def accumulate_conf(model, test_loader, T, device) -> np.ndarray:
    conf = np.zeros((H, W, 3, 3), dtype=np.int32)
    model.eval()
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            logits = model(x_batch.to(device))["logits"]
            logits = apply_temperature(logits, T)
            preds  = logits.argmax(dim=1).cpu().numpy()
            y      = y_batch.numpy()
            valid  = (y >= 0)
            for tc in range(3):
                for pc in range(3):
                    conf[:, :, tc, pc] += (
                        valid & (y == tc) & (preds == pc)
                    ).sum(axis=0).astype(np.int32)
    return conf


def load_model(seed: int, lead: int, device: str):
    cfg = CRISPConfig()
    cfg.lead          = lead
    cfg.seed          = seed
    cfg.dual_stream   = True
    cfg.patch_spatial = False

    model = DroughtMamba(cfg).to(device)
    ckpt  = torch.load(
        os.path.join(CKPT_DIRS[(seed, lead)], "best_model.pt"),
        map_location=device, weights_only=False
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    val_ds     = DroughtDataset(NPZ, cfg, "val")
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)
    T = fit_temperature(model, val_loader, device)
    return model, T


def make_test_loader(lead: int) -> DataLoader:
    cfg = CRISPConfig()
    cfg.lead = lead
    test_ds = DroughtDataset(NPZ, cfg, "test")
    return DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=0)


def main():
    device = DEVICE
    print(f"Device: {device}")

    raw  = np.load(NPZ, allow_pickle=True)
    mask = raw["mask_refined"].astype(bool)

    recall_maps = np.zeros((3, H, W), dtype=np.float32)
    hss_maps    = np.zeros((3, H, W), dtype=np.float32)

    for li, lead in enumerate(LEADS):
        test_loader = make_test_loader(lead)
        conf_sum = np.zeros((H, W, 3, 3), dtype=np.int32)

        for seed in SEEDS:
            print(f"  lead={lead} seed={seed} ...", flush=True)
            model, T = load_model(seed, lead, device)
            conf_sum += accumulate_conf(model, test_loader, T, device)
            del model

        recall_maps[li] = recall_sev_from_conf(conf_sum)
        hss_maps[li]    = hss_from_conf(conf_sum)
        print(f"Lead {lead}: mean recall_sev={recall_maps[li][mask].mean():.3f}  "
              f"mean_hss={hss_maps[li][mask].mean():.3f}")

    out_npz = os.path.join(OUT_DIR, "spatial_skill_maps.npz")
    np.savez(out_npz, recall_sev=recall_maps, hss=hss_maps, mask=mask)
    print(f"Saved arrays -> {out_npz}")

    recall_cmap = mcolors.LinearSegmentedColormap.from_list(
        "recall", ["#FFFFFF", "#FEF0D9", "#FDCC8A", "#FC8D59", "#E34A33", "#B30000"], N=256
    )
    hss_cmap = plt.get_cmap("RdYlGn")

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.suptitle("mamba_dual -- Per-pixel skill (5-seed ensemble, test set 2016-2022)",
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
