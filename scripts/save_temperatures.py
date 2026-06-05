#!/usr/bin/env python3
"""
Fit temperature scaling on val set for all mamba_dual checkpoints and save T
back into each checkpoint. Skips checkpoints that already have T saved.

Run: python scripts/save_temperatures.py
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from models.drought_mamba import DroughtMamba
from data.dataset import DroughtDataset
from data.calibration import fit_temperature

SEEDS = [42, 43, 44, 45, 46]
LEADS = [1, 2, 3]


def ckpt_path(lead: int, seed: int) -> str:
    if lead == 1:
        return f"checkpoints/mamba_dual_seed_{seed}/best_model.pt"
    return f"checkpoints/mamba_dual_lead{lead}_seed_{seed}/best_model.pt"


def build_cfg(lead: int) -> CRISPConfig:
    cfg = CRISPConfig()
    cfg.dual_stream = True
    cfg.patch_spatial = False
    cfg.spatial_mamba = False
    cfg.lead = lead
    return cfg


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    for lead in LEADS:
        cfg    = build_cfg(lead)
        npz    = cfg.npz_path
        val_ds = DroughtDataset(npz, cfg, "val")
        val_loader = torch.utils.data.DataLoader(
            val_ds, batch_size=8, shuffle=False,
            num_workers=2, pin_memory=(device.type == "cuda"), drop_last=False,
        )
        print(f"\n=== Lead {lead} ===")

        for seed in SEEDS:
            path = ckpt_path(lead, seed)
            if not os.path.exists(path):
                print(f"  Missing: {path} — skip")
                continue

            ck = torch.load(path, map_location="cpu", weights_only=False)
            if "temperature" in ck:
                print(f"  seed={seed}  T={ck['temperature']:.4f}  (already saved, skip)")
                continue

            model = DroughtMamba(cfg).to(device)
            model.load_state_dict(ck["model_state"], strict=False)
            model.eval()

            T = fit_temperature(model, val_loader, device)
            print(f"  seed={seed}  T={T:.4f}  (fitted, saving)")

            ck["temperature"] = round(float(T), 6)
            torch.save(ck, path)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print("\nDone — all temperatures saved.")


if __name__ == "__main__":
    main()
