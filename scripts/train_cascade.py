#!/usr/bin/env python3
# scripts/train_cascade.py
"""
Train a cascade-conditioned DroughtMamba for lead=2 or lead=3.

Each lead conditions on the previous lead's frozen softmax predictions,
loaded from a pre-computed cascade predictions file (see precompute_cascade.py).
Backbone is warm-started from the previous lead's checkpoint; cascade_head
is randomly initialised and trained jointly with the backbone.

Usage (lead=2, seed=42):
    python scripts/train_cascade.py \\
        --lead 2 --seed 42 \\
        --cascade_file experiments/cascade_preds_lead1_seed42.npz \\
        --init_ckpt checkpoints/mamba_dual_seed_42/best_model.pt \\
        --exp_tag cascade_lead2_seed42

Usage (lead=3, seed=42 — after lead=2 completes):
    python scripts/train_cascade.py \\
        --lead 3 --seed 42 \\
        --cascade_file experiments/cascade_preds_lead2_seed42.npz \\
        --init_ckpt checkpoints/cascade_lead2_seed42/best_model.pt \\
        --exp_tag cascade_lead3_seed42
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingWarmRestarts, SequentialLR
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from data.dataset import DroughtDataset, compute_sample_weights
from models.drought_mamba import DroughtMamba
from training.losses import DroughtLoss
from training.metrics import compute_all_metrics
from training.utils import seed_everything


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lead",         type=int, required=True, choices=[2, 3])
    p.add_argument("--seed",         type=int, required=True)
    p.add_argument("--cascade_file", type=str, required=True,
                   help="Path to cascade predictions npz from previous lead")
    p.add_argument("--init_ckpt",    type=str, required=True,
                   help="Checkpoint to warm-start backbone from (previous lead's best_model.pt)")
    p.add_argument("--exp_tag",      type=str, default=None,
                   help="Tag for checkpoint/log dirs (default: cascade_lead{N}_seed{S})")
    p.add_argument("--batch_size",   type=int, default=None)
    p.add_argument("--max_epochs",   type=int, default=None)
    p.add_argument("--lr",           type=float, default=None)
    p.add_argument("--device",       type=str, default=None)
    p.add_argument("--no_amp",       action="store_true")
    return p.parse_args()


def build_cfg(args) -> CRISPConfig:
    cfg = CRISPConfig()
    cfg.lead         = args.lead
    cfg.patch_spatial  = False
    cfg.dual_stream    = True
    cfg.spatial_mamba  = False
    cfg.seed           = args.seed
    if args.batch_size: cfg.batch_size = args.batch_size
    if args.max_epochs: cfg.max_epochs = args.max_epochs
    if args.lr:         cfg.lr         = args.lr
    if args.device:     cfg.device     = args.device
    if args.no_amp:     cfg.use_amp    = False

    tag = args.exp_tag or f"cascade_lead{args.lead}_seed{args.seed}"
    cfg.checkpoint_dir = os.path.join("checkpoints", tag)
    cfg.log_dir        = os.path.join("logs",        tag)
    return cfg


def resolve_npz(cfg: CRISPConfig) -> str:
    path = cfg.npz_path
    if not os.path.isabs(path):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.normpath(os.path.join(base, path))
    if not os.path.exists(path):
        raise FileNotFoundError(f"NPZ not found: {path}")
    return path


def load_cascade_loaders(npz_path: str, cfg: CRISPConfig,
                         cascade_file: str) -> tuple[DataLoader, DataLoader]:
    """Build train and val DataLoaders with cascade predictions."""
    from torch.utils.data import WeightedRandomSampler

    train_ds = DroughtDataset(npz_path, cfg, "train", cascade_file=cascade_file)
    val_ds   = DroughtDataset(npz_path, cfg, "val",   cascade_file=cascade_file)

    print(f"[Data] train={len(train_ds)}  val={len(val_ds)}")

    if cfg.oversample_drought:
        raw = np.load(npz_path, allow_pickle=False)
        smp_all = raw["SMP"].astype(np.float32)
        smp_train = np.array([
            smp_all[int(t) + cfg.lead][raw["mask_refined"].astype(bool)]
            for t in train_ds.valid_t
        ])
        weights = compute_sample_weights(smp_train)
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(weights).float(),
            num_samples=len(train_ds),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, sampler=sampler,
            num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=True,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True,
            num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=True,
        )

    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=False,
    )
    return train_loader, val_loader


def warm_start(model: DroughtMamba, ckpt_path: str, device: str) -> None:
    """Load backbone weights from checkpoint, leaving cascade_head randomly initialised."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    cascade_missing = [k for k in missing if "cascade_head" in k]
    other_missing   = [k for k in missing if "cascade_head" not in k]
    if other_missing:
        raise RuntimeError(f"Unexpected missing keys in init_ckpt: {other_missing}")
    ep    = ckpt.get("epoch", "?")
    score = ckpt.get("best_score", float("nan"))
    print(f"[Warm-start] Loaded from {ckpt_path}  epoch={ep}  val_HSS={score:.4f}")
    print(f"  cascade_head randomly initialised: {cascade_missing}")


def run_epoch(model, loader, criterion, optimizer, scaler, device,
              use_amp: bool, train: bool) -> dict:
    model.train(train)
    sum_loss  = {"total": 0.0, "focal": 0.0, "ordinal": 0.0}
    n_batches = 0
    all_logits, all_targets = [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            # DroughtDataset with cascade_file returns (x, y, cascade_pred)
            x, y, cascade_pred = batch
            x            = x.to(device, non_blocking=True)
            y            = y.to(device, non_blocking=True)
            cascade_pred = cascade_pred.to(device, non_blocking=True)

            with autocast(enabled=use_amp):
                out    = model(x, cascade_input=cascade_pred)
                logits = out["logits"]                    # (B, 3, H, W)
                losses = criterion(logits, y)

            if train:
                optimizer.zero_grad()
                scaler.scale(losses["total"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

            for k in sum_loss:
                sum_loss[k] += losses[k].item()
            n_batches += 1
            all_logits.append(logits.detach().cpu())
            all_targets.append(y.detach().cpu())

    avg_loss = {k: v / max(n_batches, 1) for k, v in sum_loss.items()}
    all_logits  = torch.cat(all_logits,  dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    metrics = compute_all_metrics(all_logits, all_targets)
    metrics.update({f"loss_{k}": v for k, v in avg_loss.items()})
    return metrics


def main():
    args = parse_args()
    cfg  = build_cfg(args)
    seed_everything(cfg.seed)

    device = torch.device(cfg.device)
    use_amp = cfg.use_amp and cfg.device == "cuda"

    print(f"\n[Config] lead={cfg.lead}  seed={cfg.seed}  device={device}")
    print(f"  cascade_file : {args.cascade_file}")
    print(f"  init_ckpt    : {args.init_ckpt}")
    print(f"  checkpoint_dir: {cfg.checkpoint_dir}")

    if not os.path.exists(args.cascade_file):
        raise FileNotFoundError(f"cascade_file not found: {args.cascade_file}")
    if not os.path.exists(args.init_ckpt):
        raise FileNotFoundError(f"init_ckpt not found: {args.init_ckpt}")

    npz_path = resolve_npz(cfg)
    train_loader, val_loader = load_cascade_loaders(npz_path, cfg, args.cascade_file)

    model = DroughtMamba(cfg).to(device)
    warm_start(model, args.init_ckpt, cfg.device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] {n_params:,} trainable params")

    criterion = DroughtLoss(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    warmup_sched = LinearLR(
        optimizer,
        start_factor=1.0 / max(cfg.warmup_epochs, 1),
        end_factor=1.0,
        total_iters=cfg.warmup_epochs,
    )
    cosine_sched = CosineAnnealingWarmRestarts(
        optimizer, T_0=cfg.cosine_T0, T_mult=cfg.cosine_T_mult,
        eta_min=cfg.cosine_eta_min,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_sched, cosine_sched],
        milestones=[cfg.warmup_epochs],
    )
    scaler = GradScaler(enabled=use_amp)

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.log_dir, exist_ok=True)
    log_path  = os.path.join(cfg.log_dir, "train_log.jsonl")
    ckpt_path = os.path.join(cfg.checkpoint_dir, "best_model.pt")

    best_score   = -1.0
    patience_ctr = 0
    max_epochs   = cfg.max_epochs
    patience     = cfg.patience

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, optimizer, scaler,
                       device, use_amp, train=True)
        vl = run_epoch(model, val_loader,   criterion, optimizer, scaler,
                       device, use_amp, train=False)
        scheduler.step()

        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]

        # Exact format match to training/trainer.py — watch_job.sh parses these patterns
        print(
            f"Ep {epoch:03d} ({elapsed:.1f}s) lr={lr_now:.2e}  "
            f"trn_loss={tr['loss_total']:.4f}  "
            f"val_loss={vl['loss_total']:.4f}  "
            f"val_hss={vl['hss']:.4f}  "
            f"val_crpss={vl['crpss']:.4f}  "
            f"val_f1_sev={vl['f1_sev']:.4f}  "
            f"val_recall_sev={vl['recall_sev']:.4f}"
        )

        log_row = {"epoch": epoch, "lr": lr_now,
                   **{f"train_{k}": v for k, v in tr.items()},
                   **{f"val_{k}": v for k, v in vl.items()}}
        with open(log_path, "a") as f:
            f.write(json.dumps(log_row) + "\n")

        if vl["hss"] > best_score:
            best_score   = vl["hss"]
            patience_ctr = 0
            torch.save(
                {"model_state": model.state_dict(), "epoch": epoch,
                 "best_score": best_score, "cfg": vars(cfg)},
                ckpt_path,
            )
            # Exact format match to training/trainer.py — watch_job.sh counts "Best saved"
            print(f"  -> Best saved  hss={best_score:.4f}  "
                  f"crpss={vl['crpss']:.4f}  f1_sev={vl['f1_sev']:.4f}")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"\nEarly stopping at epoch {epoch} "
                      f"(no improvement for {patience} epochs)")
                break

    print(f"\nTraining complete. Best val_HSS: {best_score:.4f}")


if __name__ == "__main__":
    main()
