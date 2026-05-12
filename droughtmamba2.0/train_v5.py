#!/usr/bin/env python
# train_v5.py
"""
Training entry point for V5LeadConditioned.

Multi-task across leads 1/2/3 with lead-folding encoder, climate memory stream,
persistence decay, per-lead Kalman eps, and Kendall uncertainty weighting.

Usage:
    python train_v5.py [--seed N] [--device cuda] [--no_amp] [--no_oversample]
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CRISPConfig
from models.v5_lead_conditioned import build_v5
from training.multitask_trainer import MultiTaskTrainer
from utils.dataset import load_multitask_data
from utils.reproducibility import seed_everything


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed",           type=int,   default=42)
    p.add_argument("--device",         type=str,   default="cuda")
    p.add_argument("--no_amp",         action="store_true")
    p.add_argument("--no_oversample",  action="store_true")
    p.add_argument("--npz_path",       type=str,   default=None)
    p.add_argument("--checkpoint_dir", type=str,   default=None)
    p.add_argument("--log_dir",        type=str,   default=None)
    p.add_argument("--lr",             type=float, default=None)
    p.add_argument("--batch_size",     type=int,   default=None)
    p.add_argument("--max_epochs",     type=int,   default=None)
    p.add_argument("--patience",       type=int,   default=None)
    p.add_argument("--no_climate",     action="store_true",
                   help="Disable climate memory stream (ablation)")
    p.add_argument("--tc_gate_init",   type=float, default=0.0,
                   help="Initial value for tc_gate parameter (pre-sigmoid). "
                        "Default 0.0 -> sigmoid=0.5. Use -3.0 for sigmoid~0.05.")
    return p.parse_args()


def main():
    args = parse_args()

    cfg = CRISPConfig()

    # v3_temporal backbone settings (required by V5)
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
    # Default patience=50 for multi-task: covers two full cosine restarts
    # (warmup=5, T_0=15 → restart at ep20; T_mult=2 → restart at ep50).
    # With patience=20 (cfg default), early stopping triggered at ep29
    # before the second restart where tc_gate and log_vars converge.
    cfg.patience = args.patience if args.patience is not None else 50

    use_climate = not args.no_climate
    suffix = "" if use_climate else "_noclim"
    tag = f"v5_lead_conditioned{suffix}_seed_{cfg.seed}"
    cfg.checkpoint_dir = args.checkpoint_dir or os.path.join("checkpoints", tag)
    cfg.log_dir        = args.log_dir        or os.path.join("logs",        tag)

    seed_everything(cfg.seed)

    print(f"\n[Config] seed={cfg.seed}  device={cfg.device}  lr={cfg.lr}")
    print(f"         checkpoint_dir={cfg.checkpoint_dir}")

    # Data — returns (x, x_tc12, y1, y2, y3) batches
    data = load_multitask_data(cfg)

    # Model
    model = build_v5(cfg, use_climate_stream=use_climate,
                     tc_gate_init=args.tc_gate_init)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] V5LeadConditioned  params={n_params:,}  "
          f"climate_stream={use_climate}")

    # CUDA smoke test: forward + gradient check before committing to full training
    import torch
    if torch.cuda.is_available():
        _dev = torch.device("cuda")
        model.to(_dev)
        x_dummy      = torch.randn(
            2, cfg.total_in_channels, cfg.seq_len, cfg.spatial_h, cfg.spatial_w,
            device=_dev,
        )
        x_tc12_dummy = torch.randn(2, 6, 12, device=_dev)
        out = model(x_dummy, x_tc12_dummy)
        assert set(out.keys()) == {"logits_1", "logits_2", "logits_3"}
        loss = sum(v.mean() for v in out.values())
        loss.backward()
        assert model.lead_emb.grad is not None, "lead_emb grad missing"
        if use_climate:
            assert model.tc_gate.grad is not None, "tc_gate grad missing"
        assert model.log_eps.grad  is not None, "log_eps grad missing"
        # log_vars is Kendall-loss-only (trainer-side) — no grad in bare forward
        print(f"[Smoke] forward+grad OK  logits_1={tuple(out['logits_1'].shape)}")
        model.zero_grad()
        model.cpu()
        del x_dummy, x_tc12_dummy, out, loss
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
