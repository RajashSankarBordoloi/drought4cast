# train.py

#!/usr/bin/env python3
"""
droughtmamba2.0 training entry point.

Usage:
    python train.py [--lead {1,2,3}] [--seed N] [--batch_size N] [--device cuda|cpu]
"""
from __future__ import annotations

import argparse
import sys
import os

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CRISPConfig
from utils.reproducibility import seed_everything
from utils.dataset import load_data
from models.crisp_st_model import CRISPSTDroughtNet
from models.mamba_drought_net import MambaDroughtNet
from models.v2_drought_net import DroughtNetV2
from training.trainer import Trainer


def build_model(backbone: str, cfg: CRISPConfig) -> nn.Module:
    if backbone == "mamba":
        return MambaDroughtNet(cfg)
    if backbone == "v2":
        return DroughtNetV2(cfg)
    if backbone == "v2_no_patch":
        cfg.use_patch_transformer = False
        return DroughtNetV2(cfg)
    if backbone == "v3_temporal":
        cfg.use_patch_transformer = False
        cfg.use_two_stream = True
        cfg.use_hilbert_spatial = False
        return DroughtNetV2(cfg)
    if backbone == "v3_spatial":
        cfg.use_patch_transformer = False
        cfg.use_two_stream = False
        cfg.use_hilbert_spatial = True
        return DroughtNetV2(cfg)
    if backbone == "v3_full":
        cfg.use_patch_transformer = False
        cfg.use_two_stream = True
        cfg.use_hilbert_spatial = True
        return DroughtNetV2(cfg)
    if backbone == "v3_tc_stream":
        from models.v3_tc_stream import DroughtNetV3TCStream
        return DroughtNetV3TCStream(cfg)
    return CRISPSTDroughtNet(cfg)


def parse_args():
    p = argparse.ArgumentParser(description="Train droughtmamba2.0")
    p.add_argument("--backbone",    type=str,   default="convgru",
                   choices=["convgru", "mamba", "v2", "v2_no_patch",
                            "v3_temporal", "v3_spatial", "v3_full",
                            "v3_tc_stream"],
                   help="Temporal backbone")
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
    if args.no_persist_proj:  cfg.use_persist_proj  = False
    if args.no_drought_hist:  cfg.use_drought_hist  = False
    if args.feat_proj_kernel: cfg.enc_block1_dw_kernel = args.feat_proj_kernel
    if args.hflip_aug:        cfg.hflip_aug         = True
    if args.composite_ckpt:   cfg.composite_ckpt    = True

    cfg.seed = args.seed
    seed_everything(cfg.seed)

    backbone = args.backbone
    print(f"\n[Config] backbone={backbone}  lead={cfg.lead}  seq_len={cfg.seq_len}  "
          f"batch_size={cfg.batch_size}  device={cfg.device}")

    # -- Load data ----------------------------------------------------------
    if backbone == "v3_tc_stream":
        from utils.dataset import load_tc_stream_data
        data = load_tc_stream_data(cfg)
    else:
        data = load_data(cfg)

    # -- Build model --------------------------------------------------------
    model    = build_model(backbone, cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_name = {"mamba": "MambaDroughtNet", "v2": "DroughtNetV2"}.get(backbone, "CRISPSTDroughtNet")
    print(f"[Model] {model_name} — {n_params:,} trainable params")

    # -- Quick forward-pass smoke test --------------------------------------
    # mamba_ssm requires CUDA; skip smoke test on CPU for mamba/v2/v3 backbones
    if backbone in ("mamba", "v2", "v3_temporal", "v3_spatial", "v3_full",
                    "v3_tc_stream") and cfg.device == "cpu":
        print("[Check] Skipped (mamba_ssm requires CUDA; will verify on GPU at training start)")
    else:
        print("[Check] Forward pass...")
        _model = build_model(backbone, cfg).to(cfg.device)
        dummy  = torch.randn(2, cfg.total_in_channels, cfg.seq_len,
                             cfg.spatial_h, cfg.spatial_w, device=cfg.device)
        with torch.no_grad():
            if backbone == "v3_tc_stream":
                dummy_tc12 = torch.randn(2, 6, cfg.tc_stream_len, device=cfg.device)
                out = _model(dummy, dummy_tc12)
            else:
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
