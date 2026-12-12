#!/usr/bin/env python3
"""
scripts/delta_probe_v2.py

Delta-SMP probe v2 — fixes three root causes identified from v1 failure:

  1. Checkpoint on val_HSS (not val_MSE; r=0.18 between the two in v1)
  2. SEV-weighted MSE: 3x weight on pixels where target SMP < θ_SEV — the
     model was trained to ignore SEV (7% of pixels → 7% of gradient in plain MSE)
  3. Soft SEV-focal loss: P(SEV) = sigmoid((θ_SEV − SMP_pred) / τ) → binary
     focal loss added on top of MSE. Back-props directly through the threshold
     decision. y_cls from DeltaSMPDataset was already available but unused in v1.

Combined loss: L = alpha * weighted_MSE + (1-alpha) * focal_sev

v1 finding: f1_sev started at 0.315 (ep 1) and collapsed to 0.069 (ep 57) as
plain MSE drove training. The model HAS the capacity — the loss was erasing it.

Usage (from drought4cast/):
    conda activate mamba && python scripts/delta_probe_v2.py
    ./submit.sh python scripts/delta_probe_v2.py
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


# ── Dataset ───────────────────────────────────────────────────────────────────

class DeltaSMPDataset(DroughtDataset):
    """
    Returns (x, delta_grid, y_cls_grid):
      x          : (31, T, H, W) float32
      delta_grid : (H, W) float32  ΔSMP = SMP[t+lead] − SMP[t] at land pixels
      y_cls_grid : (H, W) int64    target class {0=SEV,1=MOD,2=ND}, -1 at ocean
    """

    def __getitem__(self, i):
        x, y_cls = super().__getitem__(i)
        t    = int(self.valid_t[i])
        lead = self.lead

        smp_now = self.SMP[t]
        smp_fut = self.SMP[t + lead]
        delta   = (smp_fut - smp_now).astype(np.float32)

        delta_grid = np.zeros((self.H, self.W), dtype=np.float32)
        delta_grid[self.valid_r, self.valid_c] = delta

        return x, torch.from_numpy(delta_grid), y_cls


# ── Threshold fitting ─────────────────────────────────────────────────────────

def fit_thresholds(npz_path: str) -> tuple[float, float]:
    """θ_SEV / θ_MOD from training-split (target timestep, pixel) pairs."""
    data      = np.load(npz_path, allow_pickle=False)
    train_idx = data["train_idx"]
    y_all     = data["y"].astype(np.int8)
    smp_all   = data["SMP"].astype(np.float32)

    y_tr   = y_all[train_idx]
    smp_tr = smp_all[train_idx]

    theta_sev = float(smp_tr[y_tr == 0].max())
    theta_mod = float(smp_tr[y_tr == 1].max())
    assert theta_sev < theta_mod
    return theta_sev, theta_mod


# ── Inference helpers ─────────────────────────────────────────────────────────

def smp_to_class(smp: torch.Tensor, theta_sev: float,
                 theta_mod: float) -> torch.Tensor:
    cls = torch.full_like(smp, 2, dtype=torch.long)
    cls[smp < theta_mod] = 1
    cls[smp < theta_sev] = 0
    return cls


# ── Loss ──────────────────────────────────────────────────────────────────────

def delta_loss(
    delta_pred: torch.Tensor,   # (B, H, W)
    delta_true: torch.Tensor,   # (B, H, W)
    smp_t:      torch.Tensor,   # (B, H, W)  SMP at last input step
    y_cls:      torch.Tensor,   # (B, H, W) int64  target class, -1=ocean
    land_mask:  torch.Tensor,   # (H, W) bool
    theta_sev:  float,
    alpha:      float,          # weight on MSE term (1-alpha on focal)
    sev_weight: float,          # MSE weight for SEV target pixels
    sev_tau:    float,          # sigmoid temperature for P(SEV) soft threshold
    focal_gamma: float,
    focal_alpha_sev: float,     # class-balance weight for SEV in focal loss
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (total_loss, mse_term, focal_term).

    Weighted MSE
    ────────────
    weight[pixel] = sev_weight if target_SMP < θ_SEV (true SEV), else 1.0
    Computed only over land pixels.

    Soft SEV-recall focal
    ─────────────────────
    P_SEV = sigmoid((θ_SEV − SMP_pred) / τ)
    y_sev  = (y_cls == 0).float()
    FL(p, y) = −[α·y·(1−p)^γ·log(p+ε) + (1−α)·(1−y)·p^γ·log(1−p+ε)]
    Computed only over land pixels.
    """
    B, H, W = delta_pred.shape
    mask_b  = land_mask.unsqueeze(0).expand(B, -1, -1)   # (B, H, W)

    # ── Weighted MSE ─────────────────────────────────────────────────────────
    sev_pix  = (y_cls == 0) & mask_b                     # true SEV land pixels
    weights  = torch.ones(B, H, W, device=delta_pred.device)
    weights[sev_pix] = sev_weight

    sq_err  = (delta_pred - delta_true) ** 2             # (B, H, W)
    w_land  = weights[mask_b]
    e_land  = sq_err[mask_b]
    mse_term = (e_land * w_land).sum() / w_land.sum()

    # ── Soft SEV-focal ────────────────────────────────────────────────────────
    smp_pred = (smp_t + delta_pred).clamp(0.0, 1.0)
    p_sev    = torch.sigmoid((theta_sev - smp_pred[mask_b]) / sev_tau)
    y_sev    = (y_cls[mask_b] == 0).float()
    eps      = 1e-6

    focal = -(
        focal_alpha_sev     * y_sev       * (1 - p_sev).pow(focal_gamma) * torch.log(p_sev + eps)
        + (1 - focal_alpha_sev) * (1 - y_sev) * p_sev.pow(focal_gamma)       * torch.log(1 - p_sev + eps)
    )
    focal_term = focal.mean()

    total = alpha * mse_term + (1.0 - alpha) * focal_term
    return total, mse_term.detach(), focal_term.detach()


# ── Metrics ───────────────────────────────────────────────────────────────────

def _hss_f1sev(preds: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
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

    tp     = cm[0, 0].item()
    fp     = cm[:, 0].sum().item() - tp
    fn     = cm[0, :].sum().item() - tp
    denom2 = 2 * tp + fp + fn
    f1_val = 2 * tp / denom2 if denom2 > 0 else 0.0

    return hss_val, f1_val


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, land_mask: torch.Tensor,
             theta_sev: float, theta_mod: float, device: torch.device):
    model.eval()
    mse_sum = 0.0; n_mse = 0
    all_preds = []; all_targets = []

    for x, delta, y_cls in loader:
        x     = x.to(device, non_blocking=True)
        delta = delta.to(device, non_blocking=True)
        y_cls = y_cls.to(device, non_blocking=True)

        with autocast(enabled=(device.type == "cuda")):
            delta_pred = model(x)["logits"].squeeze(1)

        mask_b  = land_mask.unsqueeze(0).expand(x.shape[0], -1, -1)
        mse_sum += F.mse_loss(delta_pred[mask_b], delta[mask_b],
                               reduction="sum").item()
        n_mse   += int(mask_b.sum().item())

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
    land_mask = torch.from_numpy(data["mask_refined"].astype(bool))

    kw = dict(num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=False)

    smp_at_target = np.stack(
        [train_ds.SMP[int(t) + cfg.lead] for t in train_ds.valid_t], axis=0
    )
    weights = compute_sample_weights(smp_at_target, factor=cfg.drought_oversample_factor)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(weights).double(),
        num_samples=len(train_ds), replacement=True,
    )
    wmin, wmax = weights.min(), weights.max()
    print(f"[Data] WeightedRandomSampler  weight range: {wmin:.2f}–{wmax:.2f}")

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler, **kw)
    val_loader   = DataLoader(val_ds,  batch_size=cfg.batch_size, shuffle=False,  **kw)
    test_loader  = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,  **kw)
    return train_loader, val_loader, test_loader, land_mask


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Delta-SMP regression probe v2")
    parser.add_argument("--seed",            type=int,   default=42)
    parser.add_argument("--lead",            type=int,   default=1)
    parser.add_argument("--device",                      default="cuda")
    parser.add_argument("--no_amp",          action="store_true")
    # Loss hyperparameters
    parser.add_argument("--loss_alpha",      type=float, default=0.5,
                        help="Weight on MSE term; (1-alpha) on soft focal SEV")
    parser.add_argument("--sev_weight",      type=float, default=3.0,
                        help="MSE pixel weight for true-SEV target pixels")
    parser.add_argument("--sev_tau",         type=float, default=0.025,
                        help="Sigmoid temperature for P(SEV) = sigmoid((θ_SEV-SMP_pred)/τ)")
    parser.add_argument("--focal_gamma",     type=float, default=2.0)
    parser.add_argument("--focal_alpha_sev", type=float, default=0.75,
                        help="Class-balance weight for SEV in binary focal loss")
    parser.add_argument("--lr",              type=float, default=3e-4,
                        help="Peak learning rate (default 3e-4; try 1e-4 for stability)")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Setup] lead={args.lead}  seed={args.seed}  device={device}")
    print(f"[Loss]  alpha={args.loss_alpha}  sev_weight={args.sev_weight}  "
          f"sev_tau={args.sev_tau}  focal_gamma={args.focal_gamma}  "
          f"focal_alpha_sev={args.focal_alpha_sev}")

    # ── Config ────────────────────────────────────────────────────────────────
    cfg = CRISPConfig()
    cfg.lead          = args.lead
    cfg.seed          = args.seed
    cfg.use_amp       = not args.no_amp
    cfg.patience      = 50
    cfg.max_epochs    = 200
    cfg.patch_spatial  = False
    cfg.dual_stream    = True
    cfg.spatial_mamba  = False
    cfg.lr             = args.lr

    # ── Paths ─────────────────────────────────────────────────────────────────
    npz_path  = os.path.join(ROOT, "data", "processed",
                             "preprocessed_data_seq_len_6.npz")
    lr_tag = f"_lr{args.lr:.0e}" if args.lr != 3e-4 else ""
    tag    = f"lead{args.lead}_seed{args.seed}{lr_tag}"
    out_json  = os.path.join(ROOT, "experiments", f"delta_probe_v2_{tag}.json")
    out_png   = os.path.join(ROOT, "experiments", f"delta_probe_v2_{tag}.png")
    ckpt_path = os.path.join(ROOT, "checkpoints", f"delta_probe_v2_{tag}.pt")
    os.makedirs(os.path.join(ROOT, "experiments"), exist_ok=True)
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    # ── Thresholds ────────────────────────────────────────────────────────────
    theta_sev, theta_mod = fit_thresholds(npz_path)
    print(f"[Thresholds] θ_SEV={theta_sev:.4f}  θ_MOD={theta_mod:.4f}")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader, land_mask = build_loaders(cfg, npz_path)
    land_mask = land_mask.to(device)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = DroughtMamba(cfg).to(device)
    model.head = nn.Conv2d(cfg.feat_channels, 1, kernel_size=1).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] Parameters: {n_params:,}")

    # ── Optimiser + schedule ──────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    warmup = LinearLR(optimizer,
                      start_factor=1.0 / max(cfg.warmup_epochs, 1),
                      end_factor=1.0, total_iters=cfg.warmup_epochs)
    cosine = CosineAnnealingWarmRestarts(optimizer, T_0=cfg.cosine_T0,
                                         T_mult=cfg.cosine_T_mult,
                                         eta_min=cfg.cosine_eta_min)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine],
                              milestones=[cfg.warmup_epochs])
    scaler = GradScaler(enabled=cfg.use_amp and device.type == "cuda")

    # ── Training loop ─────────────────────────────────────────────────────────
    history = {
        "train_loss": [], "train_mse": [], "train_focal": [],
        "val_mse": [], "val_hss": [], "val_f1sev": [],
    }
    best_val_hss = -1.0
    patience_ctr = 0
    best_epoch   = 0

    print(f"\n[Train] Checkpoint metric: val_HSS (higher = better)")
    print(f"        Bars: val_HSS > 0.4524 (mamba_dual seed-42)  "
          f"val_HSS > 0.3841 (v1 ceiling)\n")

    t_start = time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        loss_sum = 0.0; mse_sum = 0.0; focal_sum = 0.0; n_batches = 0

        for x, delta, y_cls in train_loader:
            x     = x.to(device, non_blocking=True)
            delta = delta.to(device, non_blocking=True)
            y_cls = y_cls.to(device, non_blocking=True)

            smp_t = x[:, 16, -1, :, :]   # (B, H, W) — used in focal term

            optimizer.zero_grad()
            with autocast(enabled=cfg.use_amp and device.type == "cuda"):
                delta_pred = model(x)["logits"].squeeze(1)
                loss, mse_t, focal_t = delta_loss(
                    delta_pred, delta, smp_t, y_cls, land_mask,
                    theta_sev      = theta_sev,
                    alpha          = args.loss_alpha,
                    sev_weight     = args.sev_weight,
                    sev_tau        = args.sev_tau,
                    focal_gamma    = args.focal_gamma,
                    focal_alpha_sev= args.focal_alpha_sev,
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            loss_sum  += loss.detach().item()
            mse_sum   += mse_t.item()
            focal_sum += focal_t.item()
            n_batches += 1

        scheduler.step()

        train_loss  = loss_sum  / n_batches
        train_mse   = mse_sum   / n_batches
        train_focal = focal_sum / n_batches
        val_mse, val_hss, val_f1sev = evaluate(
            model, val_loader, land_mask, theta_sev, theta_mod, device
        )

        history["train_loss"].append(train_loss)
        history["train_mse"].append(train_mse)
        history["train_focal"].append(train_focal)
        history["val_mse"].append(val_mse)
        history["val_hss"].append(val_hss)
        history["val_f1sev"].append(val_f1sev)

        elapsed = (time.time() - t_start) / 60
        print(f"  Ep {epoch:3d}/{cfg.max_epochs}"
              f"  loss={train_loss:.4f}"
              f"  mse={train_mse:.5f}"
              f"  focal={train_focal:.4f}"
              f"  val_mse={val_mse:.5f}"
              f"  val_hss={val_hss:.4f}"
              f"  val_f1sev={val_f1sev:.4f}"
              f"  [{elapsed:.1f}min]")

        # ── Checkpoint on val_HSS (fix 1) ─────────────────────────────────────
        if val_hss > best_val_hss:
            best_val_hss  = val_hss
            best_epoch    = epoch
            patience_ctr  = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_ctr += 1
            if patience_ctr >= cfg.patience:
                print(f"[Train] Early stop at epoch {epoch} "
                      f"(no val_HSS improvement for {cfg.patience} epochs)")
                break

    # ── Final evaluation on best checkpoint ───────────────────────────────────
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    val_mse_f,  val_hss_f,  val_f1_f  = evaluate(
        model, val_loader,  land_mask, theta_sev, theta_mod, device
    )
    test_mse_f, test_hss_f, test_f1_f = evaluate(
        model, test_loader, land_mask, theta_sev, theta_mod, device
    )

    print(f"\n{'='*65}")
    print(f"[Results v2]  Best epoch: {best_epoch}")
    print(f"  val_mse ={val_mse_f:.5f}   val_hss ={val_hss_f:.4f}  val_f1sev ={val_f1_f:.4f}")
    print(f"  test_mse={test_mse_f:.5f}  test_hss={test_hss_f:.4f}  test_f1sev={test_f1_f:.4f}")
    print(f"  Δ_hss vs v1 ceiling      (0.3841): {test_hss_f - 0.3841:+.4f}")
    print(f"  Δ_hss vs persistence     (0.4442): {test_hss_f - 0.4442:+.4f}")
    print(f"  Δ_hss vs mamba_dual     (0.4488): {test_hss_f - 0.4488:+.4f}")
    print(f"{'='*65}\n")

    results = {
        "version"        : "v2",
        "lead"           : args.lead,
        "seed"           : args.seed,
        "best_epoch"     : best_epoch,
        "theta_sev"      : theta_sev,
        "theta_mod"      : theta_mod,
        "loss_alpha"     : args.loss_alpha,
        "sev_weight"     : args.sev_weight,
        "sev_tau"        : args.sev_tau,
        "focal_gamma"    : args.focal_gamma,
        "focal_alpha_sev": args.focal_alpha_sev,
        "val_mse"        : val_mse_f,
        "val_hss"        : val_hss_f,
        "val_f1sev"      : val_f1_f,
        "test_mse"       : test_mse_f,
        "test_hss"       : test_hss_f,
        "test_f1sev"     : test_f1_f,
        "delta_hss_vs_v1_ceiling"    : test_hss_f - 0.3841,
        "delta_hss_vs_persistence"   : test_hss_f - 0.4442,
        "delta_hss_vs_v3temporal"    : test_hss_f - 0.4488,
        "history"        : history,
        "timestamp"      : datetime.now().isoformat(),
    }
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Saved] {out_json}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs = list(range(1, len(history["val_hss"]) + 1))
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))

        ax = axes[0]
        ax.plot(epochs, history["train_mse"],   label="train_mse",   alpha=0.7)
        ax.plot(epochs, history["val_mse"],     label="val_mse")
        ax.axvline(best_epoch, color="red", linestyle="--", alpha=0.5,
                   label=f"best ep={best_epoch}")
        ax.set_xlabel("Epoch"); ax.set_ylabel("MSE"); ax.set_title("MSE (unweighted val)")
        ax.legend(); ax.grid(alpha=0.3)

        ax = axes[1]
        ax.plot(epochs, history["train_focal"], label="train_focal", color="purple", alpha=0.7)
        ax.axvline(best_epoch, color="red", linestyle="--", alpha=0.5)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Focal loss"); ax.set_title("SEV Focal Term (train)")
        ax.legend(); ax.grid(alpha=0.3)

        ax = axes[2]
        ax.plot(epochs, history["val_hss"],    label="val_hss",   color="steelblue")
        ax.plot(epochs, history["val_f1sev"],  label="val_f1sev", color="green", alpha=0.7)
        ax.axhline(0.4524, color="orange", linestyle="--", label="mamba_dual bar (0.4524)")
        ax.axhline(0.3841, color="gray",   linestyle=":",  label="v1 ceiling (0.3841)")
        ax.axvline(best_epoch, color="red", linestyle="--", alpha=0.5)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Score")
        ax.set_title("Val HSS + f1_sev  (checkpoint metric: HSS)")
        ax.legend(); ax.grid(alpha=0.3)

        fig.suptitle(
            f"Delta probe v2  lead={args.lead}  seed={args.seed}  "
            f"best_ep={best_epoch}  val_hss={val_hss_f:.4f}  test_hss={test_hss_f:.4f}\n"
            f"α={args.loss_alpha}  sev_w={args.sev_weight}  τ={args.sev_tau}"
        )
        fig.tight_layout()
        fig.savefig(out_png, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"[Saved] {out_png}")

        tg_script = os.path.join(ROOT, "jobs", "tg.sh")
        if os.path.exists(tg_script):
            subprocess.run(["bash", tg_script, "document", out_png], check=False)

    except Exception as e:
        print(f"[Plot] skipped: {e}")


if __name__ == "__main__":
    main()
