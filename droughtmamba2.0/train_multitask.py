#!/usr/bin/env python
# train_multitask.py
"""
Multi-task training entry point for V4MultiTaskNet.

Trains simultaneously on leads 1/2/3 with Kendall uncertainty weighting.
Checkpoint metric: mean val_HSS across leads.

Usage:
    python train_multitask.py [--seed N] [--device cuda] [--no_amp] [--no_oversample]
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CRISPConfig
from models.v4_multitask import build_v4_multitask
from training.multitask_trainer import MultiTaskTrainer
from utils.dataset import load_multitask_data
from utils.reproducibility import seed_everything


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--device",        type=str,   default="cuda")
    p.add_argument("--no_amp",        action="store_true")
    p.add_argument("--no_oversample", action="store_true")
    p.add_argument("--npz_path",      type=str,   default=None)
    p.add_argument("--checkpoint_dir",type=str,   default=None)
    p.add_argument("--log_dir",       type=str,   default=None)
    p.add_argument("--lr",            type=float, default=None)
    p.add_argument("--batch_size",    type=int,   default=None)
    p.add_argument("--max_epochs",    type=int,   default=None)
    return p.parse_args()


def main():
    args = parse_args()

    cfg = CRISPConfig()

    # v3_temporal backbone settings
    cfg.use_two_stream        = True
    cfg.use_patch_transformer = False
    cfg.use_hilbert_spatial   = False

    # CLI overrides
    cfg.seed   = args.seed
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

    # Checkpoint / log dirs default to seed-tagged subdirs
    tag = f"v4_multitask_seed_{cfg.seed}"
    cfg.checkpoint_dir = args.checkpoint_dir or os.path.join("checkpoints", tag)
    cfg.log_dir        = args.log_dir        or os.path.join("logs",        tag)

    seed_everything(cfg.seed)

    print(f"\n[Config] seed={cfg.seed}  device={cfg.device}  lr={cfg.lr}")
    print(f"         checkpoint_dir={cfg.checkpoint_dir}")

    # Data
    data = load_multitask_data(cfg)

    # Model
    model = build_v4_multitask(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] V4MultiTaskNet  params={n_params:,}")

    # Smoke test (requires CUDA — mamba_ssm has no CPU kernel)
    import torch
    if torch.cuda.is_available():
        _dev = torch.device("cuda")
        model.to(_dev)
        x_dummy = torch.randn(
            2, cfg.total_in_channels, cfg.seq_len, cfg.spatial_h, cfg.spatial_w,
            device=_dev,
        )
        out = model(x_dummy)
        assert set(out.keys()) == {"logits_1", "logits_2", "logits_3"}
        print(f"[Smoke] forward OK  logits_1={tuple(out['logits_1'].shape)}")
        model.cpu()     # trainer will move to cfg.device
        del x_dummy, out
        torch.cuda.empty_cache()

    # Train
    trainer = MultiTaskTrainer(
        model,
        cfg,
        data["train_loader"],
        data["val_loader"],
    )
    trainer.train()

    # Evaluate on test set
    trainer.load_best()
    print("\n[Test evaluation]")
    test_m = trainer.evaluate(data["test_loader"])
    for lead in [1, 2, 3]:
        print(
            f"  Lead {lead}: hss={test_m[f'lead{lead}_hss']:.4f}  "
            f"crpss={test_m[f'lead{lead}_crpss']:.4f}  "
            f"f1_sev={test_m[f'lead{lead}_f1_sev']:.4f}  "
            f"recall_sev={test_m[f'lead{lead}_recall_sev']:.4f}"
        )
    print(f"  Mean HSS: {test_m['hss']:.4f}  Mean CRPSS: {test_m['crpss']:.4f}")


if __name__ == "__main__":
    main()
