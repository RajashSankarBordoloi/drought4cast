#!/usr/bin/env python3
# scripts/precompute_cascade.py
"""
Pre-compute raw softmax predictions from a trained DroughtMamba checkpoint.

Runs inference on train, val, and test splits (shuffle=False, no augmentation)
and saves the results as a cascade predictions file consumed by DroughtDataset.

Output npz keys:
  train_probs : (N_train, 3, H, W) float32   — P(SEV), P(MOD), P(ND)
  val_probs   : (N_val,   3, H, W) float32
  test_probs  : (N_test,  3, H, W) float32

Index alignment: row i in {split}_probs corresponds to dataset.valid_t[i]
for that split (shuffle=False enforced).

Usage:
    python scripts/precompute_cascade.py \\
        --ckpt checkpoints/mamba_dual_seed_42/best_model.pt \\
        --lead 1 --seed 42 \\
        --output experiments/cascade_preds_lead1_seed42.npz
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from models.drought_mamba import DroughtMamba
from data.dataset import DroughtDataset


def build_cfg(lead: int) -> CRISPConfig:
    cfg = CRISPConfig()
    cfg.lead = lead
    cfg.patch_spatial = False
    cfg.dual_stream = True
    cfg.spatial_mamba = False
    return cfg


def resolve_npz(cfg: CRISPConfig) -> str:
    path = cfg.npz_path
    if not os.path.isabs(path):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.normpath(os.path.join(base, path))
    if not os.path.exists(path):
        raise FileNotFoundError(f"NPZ not found: {path}")
    return path


@torch.no_grad()
def run_split(model: DroughtMamba, ds: DroughtDataset,
              batch_size: int, device: torch.device) -> np.ndarray:
    """Run inference on a dataset split. Returns (N, 3, H, W) raw softmax."""
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,       # MUST be False for index alignment
        num_workers=4,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    all_probs = []
    for batch in loader:
        x = batch[0].to(device, non_blocking=True)   # works for 2- or 3-tuples
        logits = model(x)["logits"]                   # (B, 3, H, W)
        probs  = F.softmax(logits, dim=1)             # (B, 3, H, W)
        all_probs.append(probs.cpu().float().numpy())
    return np.concatenate(all_probs, axis=0)          # (N, 3, H, W)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",   required=True,
                        help="Path to checkpoint (best_model.pt)")
    parser.add_argument("--lead",   type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--seed",   type=int, required=True)
    parser.add_argument("--output", required=True,
                        help="Output path, e.g. experiments/cascade_preds_lead1_seed42.npz")
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    cfg    = build_cfg(args.lead)
    device = torch.device(cfg.device)
    print(f"Lead   : {args.lead}")
    print(f"Seed   : {args.seed}")
    print(f"Ckpt   : {args.ckpt}")
    print(f"Device : {device}")

    model = DroughtMamba(cfg).to(device)
    ckpt  = torch.load(args.ckpt, map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    cascade_missing = [k for k in missing if "cascade_head" in k]
    other_missing   = [k for k in missing if "cascade_head" not in k]
    if other_missing:
        raise RuntimeError(f"Unexpected missing keys in checkpoint: {other_missing}")
    if cascade_missing:
        print(f"  cascade_head not in checkpoint (expected for lead=1) — OK")
    model.eval()
    ep    = ckpt.get("epoch", "?")
    score = ckpt.get("best_score", float("nan"))
    print(f"Loaded epoch {ep}  val_HSS={score:.4f}")

    npz_path = resolve_npz(cfg)
    results = {}
    for split in ("train", "val", "test"):
        ds = DroughtDataset(npz_path, cfg, split)   # no cascade_file — plain 2-tuple
        print(f"\nRunning {split} split ({len(ds)} samples)...")
        probs = run_split(model, ds, cfg.batch_size, device)
        assert probs.shape == (len(ds), 3, cfg.spatial_h, cfg.spatial_w), \
            f"Shape error for {split}: {probs.shape}"
        results[f"{split}_probs"] = probs
        print(f"  {split}_probs: {probs.shape}  P(SEV) mean={probs[:, 0].mean():.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(args.output, **results)
    print(f"\nSaved: {args.output}")
    sizes = {k: v.shape for k, v in results.items()}
    print(f"  Keys: {sizes}")


if __name__ == "__main__":
    main()
