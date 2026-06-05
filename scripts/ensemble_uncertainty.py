#!/usr/bin/env python3
"""
Ensemble uncertainty maps: std of P(SEV) across 5 seeds per pixel per lead.

For each of the 3 leads:
  - Runs calibrated inference from all 5 seed checkpoints
  - Computes per-pixel mean and std of P(SEV) over the test period
  - Saves maps and summary figure

Output:
  experiments/ensemble_uncertainty_lead{1,2,3}.npz
    keys: mean_psev (H,W), std_psev (H,W), mask (H,W)
  experiments/ensemble_uncertainty.png  (3-panel figure)

Run: python scripts/ensemble_uncertainty.py
"""
from __future__ import annotations

import os, sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from models.drought_mamba import DroughtMamba
from data.dataset import DroughtDataset
from data.calibration import apply_temperature

SEEDS  = [42, 43, 44, 45, 46]
LEADS  = [1, 2, 3]
OUTDIR = "experiments"

def ckpt_path(lead: int, seed: int) -> str:
    if lead == 1:
        return f"checkpoints/mamba_dual_seed_{seed}/best_model.pt"
    return f"checkpoints/mamba_dual_lead{lead}_seed_{seed}/best_model.pt"


def build_cfg(lead: int) -> CRISPConfig:
    cfg = CRISPConfig()
    cfg.lead = lead
    cfg.dual_stream   = True
    cfg.patch_spatial = False
    cfg.spatial_mamba = False
    return cfg


@torch.no_grad()
def infer_psev(model, dataset, device, T: float = 1.0) -> np.ndarray:
    """Returns (N, H, W) P(SEV) float32 for the full dataset."""
    H, W = dataset.H, dataset.W
    out = []
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=8, shuffle=False,
        num_workers=2, pin_memory=(device.type == "cuda"), drop_last=False,
    )
    for x, _ in loader:
        x = x.to(device)
        logits = model(x)["logits"]
        if T != 1.0:
            logits = apply_temperature(logits, T)
        psev = F.softmax(logits, dim=1)[:, 0].cpu().numpy()  # (B, H, W)
        out.append(psev)
    return np.concatenate(out, axis=0)   # (N, H, W)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    cfg0    = build_cfg(1)
    npz     = cfg0.npz_path
    mask    = np.load(npz, allow_pickle=False)["mask_refined"].astype(bool)
    H, W    = mask.shape

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("Ensemble P(SEV): mean and uncertainty (5-seed std)", fontsize=13)

    for li, lead in enumerate(LEADS):
        print(f"\n=== Lead {lead} ===")
        cfg     = build_cfg(lead)
        test_ds = DroughtDataset(npz, cfg, "test")
        N       = len(test_ds)

        seed_psev = []   # list of (N, H, W) arrays, one per seed

        for seed in SEEDS:
            path = ckpt_path(lead, seed)
            if not os.path.exists(path):
                print(f"  Missing: {path} — skipping seed {seed}")
                continue
            model = DroughtMamba(cfg).to(device)
            ck    = torch.load(path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model_state"], strict=False)
            model.eval()
            T = float(ck.get("temperature", 1.0))
            print(f"  seed={seed}  T={T:.4f}")
            psev = infer_psev(model, test_ds, device, T=T)  # (N, H, W)
            seed_psev.append(psev)
            del model
            torch.cuda.empty_cache() if device.type == "cuda" else None

        stack     = np.stack(seed_psev, axis=0)   # (S, N, H, W)
        mean_psev = stack.mean(axis=0)             # (N, H, W)
        std_psev  = stack.std(axis=0)              # (N, H, W)

        # Time-average over test period → spatial maps
        mean_map  = np.where(mask, mean_psev.mean(axis=0), np.nan)   # (H, W)
        std_map   = np.where(mask, std_psev.mean(axis=0),  np.nan)   # (H, W)

        # Save per-lead npz
        out_npz = os.path.join(OUTDIR, f"ensemble_uncertainty_lead{lead}.npz")
        np.savez_compressed(out_npz,
                            mean_psev=mean_psev.astype(np.float32),
                            std_psev=std_psev.astype(np.float32),
                            mask=mask)
        print(f"  Saved {out_npz}")
        print(f"  mean P(SEV) land: {mean_map[mask].mean():.4f}")
        print(f"  mean std  land:   {std_map[mask].mean():.4f}")

        # Plot mean
        ax = axes[0, li]
        im = ax.imshow(mean_map, origin="upper", cmap="YlOrRd", vmin=0, vmax=0.3)
        ax.set_title(f"L{lead} mean P(SEV)")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Plot std
        ax = axes[1, li]
        im = ax.imshow(std_map, origin="upper", cmap="Blues", vmin=0, vmax=0.08)
        ax.set_title(f"L{lead} std P(SEV)  (seed variance)")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    out_png = os.path.join(OUTDIR, "ensemble_uncertainty.png")
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"\nFigure saved: {out_png}")


if __name__ == "__main__":
    main()
