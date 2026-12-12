#!/usr/bin/env python3
"""
scripts/delta_probe.py

Delta-SMP probe: replaces the 3-class classification head with a regression
head predicting ΔSMP = SMP[t+lead] - SMP[t].  Forces the model to learn
genuine change signal instead of echoing the current drought state.

Lead=1, seed=42.  Comparison bar: val_HSS = 0.4524 (mamba_dual seed-42).

Usage (from drought4cast/):
    conda activate mamba && python scripts/delta_probe.py
    ./submit.sh python scripts/delta_probe.py
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import (CosineAnnealingWarmRestarts, LinearLR,
                                       SequentialLR)
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from data.dataset import DroughtDataset, compute_sample_weights
from models.drought_mamba import DroughtMamba
from training.utils import seed_everything

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ── Dataset ──────────────────────────────────────────────────────────────────

class DeltaSMPDataset(DroughtDataset):
    """
    DroughtDataset variant that returns the ΔSMP regression target alongside
    the class target (needed for HSS evaluation without a second pass).

    Returns (x, delta_grid, y_cls_grid):
      x          : (31, T, H, W) float32 — standard input tensor
      delta_grid : (H, W) float32 — ΔSMP at land pixels, 0 at ocean
      y_cls_grid : (H, W) int64  — drought class {0,1,2}, -1 at ocean
    """

    def __getitem__(self, i):
        x, y_cls = super().__getitem__(i)
        t    = int(self.valid_t[i])
        lead = self.lead

        smp_now = self.SMP[t]            # (N_pix,) — last input step
        smp_fut = self.SMP[t + lead]     # (N_pix,) — target step
        delta   = (smp_fut - smp_now).astype(np.float32)

        delta_grid = np.zeros((self.H, self.W), dtype=np.float32)
        delta_grid[self.valid_r, self.valid_c] = delta

        return x, torch.from_numpy(delta_grid), y_cls


# ── Threshold fitting ─────────────────────────────────────────────────────────

def fit_thresholds(npz_path: str) -> tuple[float, float]:
    """
    Fit SMP → 3-class thresholds from the training split only.
      θ_SEV = max SMP over all (t, pixel) where y_class == 0 (SEV)
      θ_MOD = max SMP over all (t, pixel) where y_class == 1 (MOD)
    At inference: SEV if SMP_pred < θ_SEV, MOD if < θ_MOD, else ND.
    """
    data     = np.load(npz_path, allow_pickle=False)
    train_idx = data["train_idx"]
    y_all    = data["y"].astype(np.int8)        # (T, N_pix) — ocean = -1
    smp_all  = data["SMP"].astype(np.float32)   # (T, N_pix)

    y_train   = y_all[train_idx]
    smp_train = smp_all[train_idx]

    theta_sev = float(smp_train[y_train == 0].max())
    theta_mod = float(smp_train[y_train == 1].max())
    assert theta_sev < theta_mod, \
        f"θ_SEV ({theta_sev:.4f}) >= θ_MOD ({theta_mod:.4f}) — unexpected ordering"
    return theta_sev, theta_mod


# ── Inference helpers ─────────────────────────────────────────────────────────

def smp_to_class(smp: torch.Tensor, theta_sev: float, theta_mod: float) -> torch.Tensor:
    """(B, H, W) SMP float → (B, H, W) int64 class {0=SEV, 1=MOD, 2=ND}."""
    cls = torch.full_like(smp, 2, dtype=torch.long)
    cls[smp < theta_mod] = 1
    cls[smp < theta_sev] = 0
    return cls


# ── Metrics ───────────────────────────────────────────────────────────────────

def _hss_f1sev(preds: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    """HSS and f1_sev from flat int preds/targets; ocean=-1 excluded."""
    valid = targets != -1
    p, t  = preds[valid], targets[valid]
    n = t.numel()
    if n == 0:
        return float("nan"), float("nan")

    cm = torch.zeros(3, 3, dtype=torch.long)
    for ti in range(3):
        for pi in range(3):
            cm[ti, pi] = ((t == ti) & (p == pi)).sum()

    correct     = cm.diagonal().sum().item()
    row_sums    = cm.sum(dim=1).float()
    col_sums    = cm.sum(dim=0).float()
    exp_correct = (row_sums * col_sums).sum().item() / n
    denom       = n - exp_correct
    hss_val     = (correct - exp_correct) / denom if denom > 0 else float("nan")

    tp    = cm[0, 0].item()
    fp    = cm[:, 0].sum().item() - tp
    fn    = cm[0, :].sum().item() - tp
    denom2 = 2 * tp + fp + fn
    f1_val = 2 * tp / denom2 if denom2 > 0 else 0.0

    return hss_val, f1_val


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, land_mask: torch.Tensor,
             theta_sev: float, theta_mod: float, device: torch.device):
    """Returns (mse, hss, f1_sev) over all batches."""
    model.eval()
    mse_sum = 0.0
    n_mse   = 0
    all_preds   = []
    all_targets = []

    for x, delta, y_cls in loader:
        x     = x.to(device, non_blocking=True)
        delta = delta.to(device, non_blocking=True)
        y_cls = y_cls.to(device, non_blocking=True)

        with autocast(enabled=(device.type == "cuda")):
            delta_pred = model(x)["logits"].squeeze(1)  # (B, H, W)

        mask_b  = land_mask.unsqueeze(0).expand(x.shape[0], -1, -1)
        n_valid = int(mask_b.sum().item())
        mse_sum += F.mse_loss(delta_pred[mask_b], delta[mask_b],
                               reduction="sum").item()
        n_mse   += n_valid

        smp_t    = x[:, 16, -1, :, :]
        smp_pred = (smp_t + delta_pred).clamp(0.0, 1.0)
        cls_pred = smp_to_class(smp_pred, theta_sev, theta_mod)

        all_preds.append(cls_pred.reshape(-1).cpu())
        all_targets.append(y_cls.reshape(-1).cpu())

    mse     = mse_sum / n_mse if n_mse > 0 else float("nan")
    preds   = torch.cat(all_preds)
    targets = torch.cat(all_targets)
    hss_val, f1_val = _hss_f1sev(preds, targets)
    return mse, hss_val, f1_val


# ── Data loading ──────────────────────────────────────────────────────────────

def build_loaders(cfg: CRISPConfig, npz_path: str):
    train_ds = DeltaSMPDataset(npz_path, cfg, "train")
    val_ds   = DeltaSMPDataset(npz_path, cfg, "val")
    test_ds  = DeltaSMPDataset(npz_path, cfg, "test")
    print(f"[Data] train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    data      = np.load(npz_path, allow_pickle=False)
    land_mask = torch.from_numpy(data["mask_refined"].astype(bool))  # (H, W)

    kw = dict(num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=False)

    smp_at_target = np.stack(
        [train_ds.SMP[int(t) + cfg.lead] for t in train_ds.valid_t], axis=0
    )
    weights = compute_sample_weights(smp_at_target, factor=cfg.drought_oversample_factor)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(weights).double(),
        num_samples=len(train_ds),
        replacement=True,
    )
    wmin, wmax = weights.min(), weights.max()
    print(f"[Data] WeightedRandomSampler  weight range: {wmin:.2f}–{wmax:.2f}")

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler, **kw)
    val_loader   = DataLoader(val_ds,  batch_size=cfg.batch_size, shuffle=False,  **kw)
    test_loader  = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,  **kw)
    return train_loader, val_loader, test_loader, land_mask


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Delta-SMP regression probe")
    parser.add_argument("--seed",   type=int, default=42)
    parser.add_argument("--lead",   type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no_amp", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Setup] lead={args.lead}  seed={args.seed}  device={device}")

    # ── Config ────────────────────────────────────────────────────────────────
    cfg = CRISPConfig()
    cfg.lead         = args.lead
    cfg.seed         = args.seed
    cfg.use_amp      = not args.no_amp
    cfg.patience     = 50
    cfg.max_epochs   = 200
    cfg.patch_spatial = False
    cfg.dual_stream   = True
    cfg.spatial_mamba = False

    # ── Paths ─────────────────────────────────────────────────────────────────
    npz_path = os.path.join(ROOT, "data", "processed",
                            "preprocessed_data_seq_len_6.npz")
    tag      = f"lead{args.lead}_seed{args.seed}"
    out_json = os.path.join(ROOT, "experiments", f"delta_probe_{tag}.json")
    out_png  = os.path.join(ROOT, "experiments", f"delta_probe_{tag}.png")
    ckpt_path = os.path.join(ROOT, "checkpoints", f"delta_probe_{tag}.pt")
    os.makedirs(os.path.join(ROOT, "experiments"), exist_ok=True)
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    # ── Thresholds ────────────────────────────────────────────────────────────
    theta_sev, theta_mod = fit_thresholds(npz_path)
    print(f"[Thresholds] θ_SEV={theta_sev:.4f}  θ_MOD={theta_mod:.4f}")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader, land_mask = build_loaders(cfg, npz_path)
    land_mask = land_mask.to(device)

    # ── Model: mamba_dual encoder + regression head ───────────────────────────
    model = DroughtMamba(cfg).to(device)
    model.head = nn.Conv2d(cfg.feat_channels, 1, kernel_size=1).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] Parameters: {n_params:,}  (head swapped: 3-class → regression)")

    # ── Optimizer + LR schedule ───────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    warmup = LinearLR(
        optimizer,
        start_factor=1.0 / max(cfg.warmup_epochs, 1),
        end_factor=1.0,
        total_iters=cfg.warmup_epochs,
    )
    cosine = CosineAnnealingWarmRestarts(
        optimizer, T_0=cfg.cosine_T0, T_mult=cfg.cosine_T_mult,
        eta_min=cfg.cosine_eta_min,
    )
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine],
                              milestones=[cfg.warmup_epochs])
    scaler = GradScaler(enabled=cfg.use_amp and device.type == "cuda")

    # ── Training loop ─────────────────────────────────────────────────────────
    history      = {"train_mse": [], "val_mse": [], "val_hss": [], "val_f1sev": []}
    best_val_mse = float("inf")
    patience_ctr = 0
    best_epoch   = 0

    print(f"\n[Train] patience={cfg.patience}  max_epochs={cfg.max_epochs}")
    print(f"        Bars: val_HSS > 0.4524 (mamba_dual seed-42)\n")

    t_start = time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        train_mse_sum = 0.0
        n_train       = 0

        for x, delta, _ in train_loader:
            x     = x.to(device, non_blocking=True)
            delta = delta.to(device, non_blocking=True)

            optimizer.zero_grad()
            with autocast(enabled=cfg.use_amp and device.type == "cuda"):
                delta_pred = model(x)["logits"].squeeze(1)   # (B, H, W)
                mask_b     = land_mask.unsqueeze(0).expand(x.shape[0], -1, -1)
                n_valid    = int(mask_b.sum().item())
                loss       = F.mse_loss(delta_pred[mask_b], delta[mask_b])

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            train_mse_sum += loss.detach().item() * n_valid
            n_train       += n_valid

        scheduler.step()

        train_mse             = train_mse_sum / n_train if n_train > 0 else float("nan")
        val_mse, val_hss, val_f1sev = evaluate(
            model, val_loader, land_mask, theta_sev, theta_mod, device
        )

        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        history["val_hss"].append(val_hss)
        history["val_f1sev"].append(val_f1sev)

        elapsed = (time.time() - t_start) / 60
        print(f"  Ep {epoch:3d}/{cfg.max_epochs}"
              f"  train_mse={train_mse:.5f}"
              f"  val_mse={val_mse:.5f}"
              f"  val_hss={val_hss:.4f}"
              f"  val_f1sev={val_f1sev:.4f}"
              f"  [{elapsed:.1f}min]")

        if val_mse < best_val_mse:
            best_val_mse  = val_mse
            best_epoch    = epoch
            patience_ctr  = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_ctr += 1
            if patience_ctr >= cfg.patience:
                print(f"[Train] Early stop at epoch {epoch} "
                      f"(no val_mse improvement for {cfg.patience} epochs)")
                break

    # ── Final evaluation on best checkpoint ───────────────────────────────────
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    val_mse_f,  val_hss_f,  val_f1_f  = evaluate(
        model, val_loader,  land_mask, theta_sev, theta_mod, device
    )
    test_mse_f, test_hss_f, test_f1_f = evaluate(
        model, test_loader, land_mask, theta_sev, theta_mod, device
    )

    print(f"\n{'='*60}")
    print(f"[Results]  Best epoch: {best_epoch}")
    print(f"  val_mse ={val_mse_f:.5f}   val_hss ={val_hss_f:.4f}   val_f1sev ={val_f1_f:.4f}")
    print(f"  test_mse={test_mse_f:.5f}   test_hss={test_hss_f:.4f}  test_f1sev={test_f1_f:.4f}")
    print(f"  Δ_hss vs persistence  (0.4442): {test_hss_f - 0.4442:+.4f}")
    print(f"  Δ_hss vs mamba_dual  (0.4488): {test_hss_f - 0.4488:+.4f}")
    print(f"  Δ_hss vs v3 seed-42   (0.4468): {test_hss_f - 0.4468:+.4f}")
    print(f"{'='*60}\n")

    results = {
        "lead"         : args.lead,
        "seed"         : args.seed,
        "best_epoch"   : best_epoch,
        "theta_sev"    : theta_sev,
        "theta_mod"    : theta_mod,
        "val_mse"      : val_mse_f,
        "val_hss"      : val_hss_f,
        "val_f1sev"    : val_f1_f,
        "test_mse"     : test_mse_f,
        "test_hss"     : test_hss_f,
        "test_f1sev"   : test_f1_f,
        "delta_hss_vs_persistence" : test_hss_f - 0.4442,
        "delta_hss_vs_v3temporal"  : test_hss_f - 0.4488,
        "delta_hss_vs_v3_seed42"   : test_hss_f - 0.4468,
        "history"      : history,
        "timestamp"    : datetime.now().isoformat(),
    }
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Saved] {out_json}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs = list(range(1, len(history["val_mse"]) + 1))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(epochs, history["train_mse"], label="train_mse", alpha=0.7)
        ax1.plot(epochs, history["val_mse"],   label="val_mse")
        ax1.axvline(best_epoch, color="red", linestyle="--", alpha=0.5,
                    label=f"best ep={best_epoch}")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("MSE (ΔSMP)")
        ax1.set_title("Delta-SMP Regression Loss")
        ax1.legend()
        ax1.grid(alpha=0.3)

        ax2.plot(epochs, history["val_hss"], label="val_hss", color="steelblue")
        ax2.axhline(0.4524, color="orange", linestyle="--",
                    label="mamba_dual bar (0.4524)")
        ax2.axhline(0.4488, color="gray",   linestyle=":",
                    label="mamba_dual 5-seed mean (0.4488)")
        ax2.axvline(best_epoch, color="red", linestyle="--", alpha=0.5)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("HSS")
        ax2.set_title("Val HSS (threshold-converted from ΔSMP)")
        ax2.legend()
        ax2.grid(alpha=0.3)

        fig.suptitle(
            f"Delta probe  lead={args.lead}  seed={args.seed}  "
            f"best_ep={best_epoch}  "
            f"val_hss={val_hss_f:.4f}  test_hss={test_hss_f:.4f}"
        )
        fig.tight_layout()
        fig.savefig(out_png, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"[Saved] {out_png}")

        tg_script = os.path.join(ROOT, "jobs", "tg.sh")
        if os.path.exists(tg_script):
            subprocess.run([tg_script, "document", out_png], check=False)

    except Exception as e:
        print(f"[Plot] skipped: {e}")


if __name__ == "__main__":
    main()
