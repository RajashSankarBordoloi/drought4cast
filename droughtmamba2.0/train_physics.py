#!/usr/bin/env python3
"""
train_physics.py — v3_temporal backbone + physics-engineered features.

Adds 18 scalar channels to the standard 31-channel input (total = 49):
  - El-Niño and IOD at t-6 to t-11 (12 channels, outside standard 6-month window)
  - PDO at t-9, t-10, t-11 (3 channels)
  - Derived: IOD trend, ONI 3-month mean, ONI accumulated positive (3 channels)

Otherwise identical to v3_temporal training (same loss, optimiser, scheduler).
Primary evaluation: val_HSS (saved checkpoint metric) + elevated-risk AUC@0.20.

Usage:
    python train_physics.py [--seed N] [--lead L] [--device cuda]
    python train_physics.py --lead 1 --seed 42
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CRISPConfig
from models.v2_drought_net import DroughtNetV2PhysicsFusion
from training.trainer import Trainer
from utils.dataset import load_physics_data
from utils.reproducibility import seed_everything

PHYSICS_CHANNELS = 18
BASE_CHANNELS    = 31
TOTAL_CHANNELS   = BASE_CHANNELS + PHYSICS_CHANNELS   # 49


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed",           type=int,   default=42)
    p.add_argument("--lead",           type=int,   default=1)
    p.add_argument("--device",         type=str,   default="cuda")
    p.add_argument("--no_amp",         action="store_true")
    p.add_argument("--no_oversample",  action="store_true")
    p.add_argument("--npz_path",       type=str,   default=None)
    p.add_argument("--lr",             type=float, default=None)
    p.add_argument("--batch_size",     type=int,   default=None)
    p.add_argument("--max_epochs",     type=int,   default=None)
    p.add_argument("--patience",       type=int,   default=None)
    return p.parse_args()


def main():
    args = parse_args()

    cfg = CRISPConfig()

    # v3_temporal backbone settings
    cfg.use_two_stream        = True
    cfg.use_patch_transformer = False
    cfg.use_hilbert_spatial   = False

    # Physics: expand input channels
    cfg.in_channels       = BASE_CHANNELS - 4   # dynamic non-coord channels (not used by v2 directly)
    cfg.total_in_channels = TOTAL_CHANNELS

    # CLI overrides
    cfg.seed   = args.seed
    cfg.lead   = args.lead
    cfg.device = args.device
    if args.no_amp:
        cfg.use_amp = False
    if args.no_oversample:
        cfg.oversample_drought = False
    if args.npz_path:
        cfg.npz_path = args.npz_path
    if args.lr is not None:
        cfg.lr = args.lr
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.max_epochs is not None:
        cfg.max_epochs = args.max_epochs
    if args.patience is not None:
        cfg.patience = args.patience

    tag = f"v3_physics_fusion_lead{cfg.lead}_seed_{cfg.seed}"
    cfg.checkpoint_dir = os.path.join("checkpoints", tag)
    cfg.log_dir        = os.path.join("logs",        tag)

    seed_everything(cfg.seed)

    print(f"\n[Config] seed={cfg.seed}  lead={cfg.lead}  device={cfg.device}")
    print(f"         total_in_channels={cfg.total_in_channels}  lr={cfg.lr}")
    print(f"         checkpoint_dir={cfg.checkpoint_dir}")

    data  = load_physics_data(cfg)
    model = DroughtNetV2PhysicsFusion(cfg)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] DroughtNetV2PhysicsFusion  params={n_params:,}")

    # CUDA smoke test
    import torch
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        model.to(dev)
        x_dummy = torch.randn(
            2, TOTAL_CHANNELS, cfg.seq_len, cfg.spatial_h, cfg.spatial_w, device=dev)
        out = model(x_dummy)
        loss = out["logits"].mean()
        loss.backward()
        print(f"[Smoke] forward+grad OK  logits={tuple(out['logits'].shape)}")
        model.zero_grad()
        model.cpu()
        del x_dummy, out, loss
        torch.cuda.empty_cache()

    trainer = Trainer(model, cfg, data["train_loader"], data["val_loader"])
    trainer.train()

    trainer.load_best()
    print("\n[Test evaluation]")
    test_m = trainer.evaluate(data["test_loader"])
    print(f"  HSS={test_m['hss']:.4f}  CRPSS={test_m['crpss']:.4f}  "
          f"f1_sev={test_m['f1_sev']:.4f}  recall_sev={test_m.get('recall_sev', float('nan')):.4f}")


if __name__ == "__main__":
    main()
