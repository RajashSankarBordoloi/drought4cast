# train.py

#!/usr/bin/env python3
"""
drought4cast training entry point.

Usage:
    python train.py [--lead {1,2,3}] [--seed N] [--batch_size N] [--device cuda|cpu]

Backbone names:
    mamba_dual     — two-stream Kalman Mamba (final model)
    mamba_single   — single-stream Mamba, no spatial
    mamba_patch    — single-stream + patch spatial transformer
    mamba_spatial  — single-stream + Hilbert spatial Mamba
    mamba_full     — two-stream + Hilbert spatial Mamba
"""
from __future__ import annotations

import argparse
import sys
import os

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CRISPConfig
from training.utils import seed_everything
from data.dataset import load_data
from models.drought_mamba import DroughtMamba
from training.trainer import Trainer


def build_model(backbone: str, cfg: CRISPConfig) -> nn.Module:
    if backbone == "mamba_patch":
        return DroughtMamba(cfg)
    if backbone == "mamba_single":
        cfg.patch_spatial = False
        return DroughtMamba(cfg)
    if backbone == "mamba_dual":
        cfg.patch_spatial = False
        cfg.dual_stream = True
        cfg.spatial_mamba = False
        return DroughtMamba(cfg)
    if backbone == "mamba_spatial":
        cfg.patch_spatial = False
        cfg.dual_stream = False
        cfg.spatial_mamba = True
        return DroughtMamba(cfg)
    if backbone == "mamba_full":
        cfg.patch_spatial = False
        cfg.dual_stream = True
        cfg.spatial_mamba = True
        return DroughtMamba(cfg)
    raise ValueError(f"Unknown backbone: {backbone}")


def parse_args():
    p = argparse.ArgumentParser(description="Train drought4cast")
    p.add_argument("--backbone",    type=str,   default="mamba_dual",
                   choices=["mamba_dual", "mamba_single", "mamba_patch",
                            "mamba_spatial", "mamba_full"],
                   help="Temporal backbone (default: mamba_dual)")
    p.add_argument("--lead",        type=int,   default=1, choices=[1, 2, 3],
                   help="Forecast lead time in months (default: 1)")
    p.add_argument("--batch_size",  type=int,   default=None)
    p.add_argument("--max_epochs",  type=int,   default=None)
    p.add_argument("--lr",          type=float, default=None)
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--device",      type=str,   default=None)
    p.add_argument("--no_amp",        action="store_true")
    p.add_argument("--no_oversample", action="store_true")
    p.add_argument("--npz_path",      type=str,   default=None,
                   help="Override cfg.npz_path")
    p.add_argument("--exp_tag",       type=str,   default=None,
                   help="Experiment tag — sets checkpoint_dir=checkpoints/<tag> "
                        "and log_dir=logs/<tag>. Keeps exp outputs isolated.")
    # Ablation flags (EXP-01 through EXP-06)
    p.add_argument("--no_persist_proj",  action="store_true",
                   help="EXP-01: zero persist_proj branch (tests encoder signal)")
    p.add_argument("--no_drought_hist",  action="store_true",
                   help="EXP-02: zero drought-history channels 13-16")
    p.add_argument("--feat_proj_kernel", type=int, default=None,
                   help="EXP-04: override feat_proj dw_kernel (default=3; try 1)")
    p.add_argument("--hflip_aug",        action="store_true",
                   help="EXP-05: enable horizontal flip augmentation (train only)")
    p.add_argument("--composite_ckpt",   action="store_true",
                   help="EXP-06: checkpoint on 0.5*hss + 0.5*f1_sev instead of hss")
    p.add_argument("--no_tc_channels", action="store_true",
                   help="A2: zero teleconnection channels 17-22 (TC indices ablation)")
    p.add_argument("--no_month_enc",   action="store_true",
                   help="A3: zero cyclic month encoding channels 23-26")
    p.add_argument("--no_ordinal",     action="store_true",
                   help="A4: set ordinal_lambda=0.0 (focal-only loss)")
    p.add_argument("--seq_len",        type=int, default=None,
                   help="A5: override sequence length (default=6; try 3, 9, 12)")
    p.add_argument("--ckpt_metric",    type=str, default=None,
                   choices=["hss", "crpss", "cal_crpss"],
                   help="Backlog 1.1: checkpoint/early-stop selection metric "
                        "(default hss; cal_crpss = T-calibrated val CRPSS)")
    p.add_argument("--train_plus_val", action="store_true",
                   help="Backlog 1.3: train on train+val (targets may fall in "
                        "val); pair with --fixed_epochs since val is in-sample")
    p.add_argument("--fixed_epochs",   type=int, default=None,
                   help="Backlog 1.3: train exactly N epochs and checkpoint the "
                        "final one (disables val selection and early stopping)")
    p.add_argument("--smp_trend_file", type=str, default=None,
                   help="Backlog 2.1(b): path to SMP linear-trend forecast npz "
                        "(data/processed/smp_trend.npz). Adds 1 broadcast "
                        "channel for the target month; in_channels += 1.")
    p.add_argument("--multiscale_file", type=str, default=None,
                   help="Backlog 2.3: path to multi-timescale SPI/SPEI npz "
                        "(data/processed/multiscale.npz). Adds 6 time-varying "
                        "channels (3/6/12-mo precip + water balance); "
                        "in_channels += 6.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = CRISPConfig()

    # CLI overrides
    cfg.lead = args.lead
    if args.batch_size:  cfg.batch_size  = args.batch_size
    if args.max_epochs:  cfg.max_epochs  = args.max_epochs
    if args.lr:          cfg.lr          = args.lr
    if args.device:      cfg.device      = args.device
    if args.no_amp:      cfg.use_amp     = False
    if args.no_oversample: cfg.oversample_drought = False
    if args.npz_path:         cfg.npz_path          = args.npz_path
    if args.exp_tag:
        cfg.checkpoint_dir = os.path.join("checkpoints", args.exp_tag)
        cfg.log_dir        = os.path.join("logs",        args.exp_tag)
    if args.no_persist_proj:  cfg.persist_branch  = False
    if args.no_drought_hist:  cfg.drought_history  = False
    if args.feat_proj_kernel: cfg.feat_dw_kernel = args.feat_proj_kernel
    if args.hflip_aug:        cfg.hflip_aug         = True
    if args.composite_ckpt:   cfg.composite_ckpt    = True
    if args.no_tc_channels: cfg.tc_channels    = False
    if args.no_month_enc:   cfg.month_encoding = False
    if args.no_ordinal:     cfg.ordinal_lambda = 0.0
    if args.seq_len is not None: cfg.seq_len = args.seq_len
    if args.ckpt_metric:    cfg.ckpt_metric = args.ckpt_metric
    if args.train_plus_val: cfg.train_plus_val = True
    if args.fixed_epochs:   cfg.fixed_epochs   = args.fixed_epochs
    if cfg.train_plus_val and not cfg.fixed_epochs:
        raise SystemExit("--train_plus_val requires --fixed_epochs: val is "
                         "in-sample, so val-based selection would be leakage")
    if args.smp_trend_file is not None:
        cfg.smp_trend_file = args.smp_trend_file
        cfg.in_channels += 1
    if args.multiscale_file is not None:
        cfg.multiscale_file = args.multiscale_file
        cfg.in_channels += 6

    cfg.seed = args.seed
    seed_everything(cfg.seed)

    backbone = args.backbone
    print(f"\n[Config] backbone={backbone}  lead={cfg.lead}  seq_len={cfg.seq_len}  "
          f"batch_size={cfg.batch_size}  device={cfg.device}")

    # -- Load data ----------------------------------------------------------
    data = load_data(cfg)

    # -- Build model --------------------------------------------------------
    model    = build_model(backbone, cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] DroughtMamba ({backbone}) — {n_params:,} trainable params")

    # -- Quick forward-pass smoke test --------------------------------------
    # mamba_ssm requires CUDA; skip smoke test on CPU
    if cfg.device == "cpu":
        print("[Check] Skipped (mamba_ssm requires CUDA; will verify on GPU at training start)")
    else:
        print("[Check] Forward pass...")
        _model = build_model(backbone, cfg).to(cfg.device)
        dummy  = torch.randn(2, cfg.in_channels, cfg.seq_len,
                             cfg.spatial_h, cfg.spatial_w, device=cfg.device)
        with torch.no_grad():
            out = _model(dummy)
        assert out["logits"].shape == (2, 3, cfg.spatial_h, cfg.spatial_w), \
            f"Unexpected output shape: {out['logits'].shape}"
        print(f"[Check] OK — logits {tuple(out['logits'].shape)}")
        del _model, dummy, out

    # -- Train --------------------------------------------------------------
    trainer = Trainer(model, cfg, data["train_loader"], data["val_loader"])
    trainer.train()

    # -- Test evaluation ----------------------------------------------------
    print("\n" + "=" * 70)
    print(f"TEST SET EVALUATION  (lead={cfg.lead})")
    print("=" * 70)
    trainer.load_best()
    test_m = trainer.evaluate(data["test_loader"])
    for k, v in sorted(test_m.items()):
        print(f"  {k}: {v:.6f}")


if __name__ == "__main__":
    main()
