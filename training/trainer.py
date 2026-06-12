# training/trainer.py

"""
Training loop for droughtmamba2.0.

Design:
  - LR schedule: linear warmup (warmup_epochs) then CosineAnnealingWarmRestarts
  - Loss: DroughtLoss.forward(logits, targets) -> {"total", "focal", "ordinal"}
  - Metrics: compute_all_metrics(logits, targets) -> {hss, macro_f1, f1_sev, recall_sev, crpss}
  - Checkpoint metric: val_HSS (higher = better)
  - Early stopping: patience counter on val_HSS
"""
from __future__ import annotations

import os
import time
import json
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingWarmRestarts, SequentialLR
from torch.utils.data import DataLoader
from typing import Dict

from config import CRISPConfig
from training.losses import DroughtLoss
from training.metrics import compute_all_metrics


class Trainer:

    def __init__(self, model: nn.Module, cfg: CRISPConfig,
                 train_loader: DataLoader, val_loader: DataLoader):
        self.cfg    = cfg
        self.device = torch.device(cfg.device)
        self.model  = model.to(self.device)
        self.criterion = DroughtLoss(cfg).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        # Linear warmup for warmup_epochs, then cosine annealing
        warmup = LinearLR(
            self.optimizer,
            start_factor=1.0 / max(cfg.warmup_epochs, 1),
            end_factor=1.0,
            total_iters=cfg.warmup_epochs,
        )
        cosine = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=cfg.cosine_T0,
            T_mult=cfg.cosine_T_mult,
            eta_min=cfg.cosine_eta_min,
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup, cosine],
            milestones=[cfg.warmup_epochs],
        )

        self.scaler = GradScaler(enabled=cfg.use_amp and cfg.device == "cuda")

        self.train_loader = train_loader
        self.val_loader   = val_loader

        self.best_score      = float("-inf")
        self.patience_counter = 0

        os.makedirs(cfg.checkpoint_dir, exist_ok=True)
        os.makedirs(cfg.log_dir,        exist_ok=True)
        self.log_path = os.path.join(cfg.log_dir, "train_log.jsonl")

    def _checkpoint_score(self, metrics: Dict[str, float]) -> float:
        """Primary checkpoint metric.
        Default: HSS only.
        EXP-06 (--composite_ckpt): 0.5*hss + 0.5*f1_sev — better proxy for AUC@0.20.
        Backlog 1.1 (cfg.ckpt_metric): "crpss" or "cal_crpss" instead of HSS.
        NaN → -inf so the first valid epoch always saves.
        """
        metric = getattr(self.cfg, "ckpt_metric", "hss")
        if metric in ("crpss", "cal_crpss"):
            s = metrics.get(metric, float("nan"))
            return s if s == s else float("-inf")
        hss = metrics.get("hss", float("nan"))
        if self.cfg.composite_ckpt:
            f1s = metrics.get("f1_sev", float("nan"))
            if hss != hss or f1s != f1s:
                return float("-inf")
            return 0.5 * hss + 0.5 * f1s
        return hss if hss == hss else float("-inf")

    @staticmethod
    def _fit_temperature(logits: torch.Tensor, targets: torch.Tensor,
                         T_min: float = 0.05, T_max: float = 5.0,
                         n: int = 200) -> float:
        """NLL grid-search temperature on (B,3,H,W) logits, ignore=-1 masked.
        Same procedure as the post-hoc per-seed calibration in eval scripts."""
        B, C, H, W = logits.shape
        # float32: AMP val logits arrive fp16, and fp16 CE over ~1M pixels
        # overflows the loss sum to NaN — every grid NLL fails `< best` and
        # the fit silently returns T=1.0 (jobs 50425-27).
        lf = logits.permute(0, 2, 3, 1).reshape(-1, C).float()
        tf = targets.reshape(-1)
        valid = tf != -1
        lf, tf = lf[valid], tf[valid]
        best_T, best = 1.0, float("inf")
        for T in torch.linspace(T_min, T_max, n).tolist():
            nll = nn.functional.cross_entropy(lf / T, tf).item()
            if nll < best:
                best, best_T = nll, T
        return best_T

    # -- One epoch ----------------------------------------------------------

    def _run_epoch(self, loader: DataLoader, train: bool = True,
                   return_logits: bool = False):
        self.model.train(train)
        sum_loss   = {"total": 0.0, "focal": 0.0, "ordinal": 0.0, "onset": 0.0, "tversky": 0.0}
        n_batches  = 0
        all_logits, all_targets = [], []

        use_onset = getattr(self.cfg, "onset_boost_weight", 0.0) > 0.0

        for batch in loader:
            if len(batch) == 3:
                x, x_tc12, y = batch
                x_tc12 = x_tc12.to(self.device, non_blocking=True)
            else:
                x, y   = batch
                x_tc12 = None
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            # Onset mask: current state is not-SEV (ch13 < 0.5) AND target is SEV.
            # Only computed when onset_boost_weight > 0 to avoid overhead.
            onset_mask = None
            if use_onset:
                cur_sev  = x[:, 13, -1, :, :]  # (B, H, W) SEV one-hot at last step
                onset_mask = (cur_sev < 0.5) & (y == 0)

            with autocast(enabled=self.cfg.use_amp and self.device.type == "cuda"):
                out = (
                    self.model(x, x_tc12) if x_tc12 is not None
                    else self.model(x)
                )
                losses = self.criterion(out["logits"], y, onset_mask)

            if train:
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(losses["total"]).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()

            for k in sum_loss:
                v = losses.get(k, 0.0)
                sum_loss[k] += v.item() if torch.is_tensor(v) else float(v)
            n_batches += 1

            all_logits.append(out["logits"].detach().cpu())
            all_targets.append(y.detach().cpu())

        avg = {f"loss_{k}": v / max(n_batches, 1) for k, v in sum_loss.items()}

        logits_cat  = torch.cat(all_logits,  dim=0)   # (N, 3, H, W)
        targets_cat = torch.cat(all_targets, dim=0)   # (N, H, W) int64
        avg.update(compute_all_metrics(logits_cat, targets_cat))
        if return_logits:
            return avg, logits_cat, targets_cat
        return avg

    # -- Full training ------------------------------------------------------

    def train(self) -> Dict:
        print(f"\n{'='*70}")
        print(f"Training CRISP-ST-DroughtNet  |  device={self.device}")
        print(f"Loss: AsymFocal(γ=[{self.cfg.focal_gamma_sev},{self.cfg.focal_gamma_mod},"
              f"{self.cfg.focal_gamma_nd}] w=[{self.cfg.focal_weight_sev},"
              f"{self.cfg.focal_weight_mod},{self.cfg.focal_weight_nd}]) "
              f"+ {self.cfg.ordinal_lambda}×Ordinal")
        print(f"LR schedule: linear warmup ({self.cfg.warmup_epochs} ep) → "
              f"CosineWarmRestarts(T0={self.cfg.cosine_T0})")
        fixed = getattr(self.cfg, "fixed_epochs", 0) > 0
        if fixed:
            print(f"Fixed budget: {self.cfg.fixed_epochs} epochs — final epoch is "
                  f"the checkpoint (no val selection / early stop)")
        else:
            print(f"Checkpoint metric: val_{getattr(self.cfg, 'ckpt_metric', 'hss')} "
                  f"| patience={self.cfg.patience}")
        print(f"{'='*70}\n")

        history = {"train": [], "val": []}
        n_epochs = self.cfg.fixed_epochs if fixed else self.cfg.max_epochs

        for epoch in range(1, n_epochs + 1):
            t0       = time.time()
            train_m  = self._run_epoch(self.train_loader, train=True)
            self.scheduler.step()

            with torch.no_grad():
                val_m, vlogits, vtargets = self._run_epoch(
                    self.val_loader, train=False, return_logits=True)
            if getattr(self.cfg, "ckpt_metric", "hss") == "cal_crpss":
                T = self._fit_temperature(vlogits, vtargets)
                val_m["cal_crpss"] = compute_all_metrics(
                    vlogits / T, vtargets)["crpss"]
                val_m["val_T"] = T

            elapsed   = time.time() - t0
            lr_now    = self.optimizer.param_groups[0]["lr"]
            val_score = self._checkpoint_score(val_m)

            print(f"Ep {epoch:03d} ({elapsed:.1f}s) lr={lr_now:.2e}  "
                  f"trn_loss={train_m['loss_total']:.4f}  "
                  f"val_loss={val_m['loss_total']:.4f}  "
                  f"val_hss={val_m['hss']:.4f}  "
                  f"val_crpss={val_m['crpss']:.4f}  "
                  f"val_f1_sev={val_m['f1_sev']:.4f}  "
                  f"val_recall_sev={val_m['recall_sev']:.4f}"
                  + (f"  val_cal_crpss={val_m['cal_crpss']:.4f} (T={val_m['val_T']:.2f})"
                     if "cal_crpss" in val_m else ""))

            history["train"].append(train_m)
            history["val"].append(val_m)

            with open(self.log_path, "a") as f:
                f.write(json.dumps(
                    {"epoch": epoch, "lr": lr_now, "score": val_score,
                     "train": train_m, "val": val_m},
                    default=str) + "\n")

            # Fixed budget: every epoch overwrites the checkpoint, so the file
            # left on disk is the final epoch — no val-based selection.
            if fixed or val_score > self.best_score:
                self.best_score       = val_score
                self.patience_counter = 0
                torch.save({
                    "epoch":           epoch,
                    "model_state":     self.model.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "scheduler_state": self.scheduler.state_dict(),
                    "best_score":      self.best_score,
                    "val_metrics":     val_m,
                    "cfg":             self.cfg,
                }, os.path.join(self.cfg.checkpoint_dir, "best_model.pt"))
                print(f"  -> Best saved  hss={val_m['hss']:.4f}  "
                      f"crpss={val_m['crpss']:.4f}  "
                      f"f1_sev={val_m['f1_sev']:.4f}")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.cfg.patience:
                    print(f"\nEarly stopping at epoch {epoch} "
                          f"(no improvement for {self.cfg.patience} epochs)")
                    break

        print(f"\nTraining complete. Best val_{getattr(self.cfg, 'ckpt_metric', 'hss')}: "
              f"{self.best_score:.4f}")
        return history

    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        with torch.no_grad():
            return self._run_epoch(loader, train=False)

    def load_best(self) -> None:
        path = os.path.join(self.cfg.checkpoint_dir, "best_model.pt")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        print(f"Loaded best model from epoch {ckpt['epoch']} "
              f"(best_score={ckpt['best_score']:.4f})")
