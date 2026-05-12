# training/multitask_trainer.py

"""
MultiTaskTrainer — training loop for V4MultiTaskNet.

Key differences from Trainer:
  - Batches are (x, y1, y2, y3) — one target per lead
  - Per-lead losses combined via Kendall uncertainty weighting:
      L_total = Σ_l [ exp(-2·log_var_l)/2 · L_l  +  log_var_l ]
    log_vars live in the model (V4MultiTaskNet.log_vars) and are optimized
    jointly with all other parameters.
  - Checkpoint metric: mean HSS across leads 1/2/3
  - Per-lead metrics (HSS, CRPSS, f1_sev) reported each epoch
"""
from __future__ import annotations

import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingWarmRestarts, SequentialLR
from torch.utils.data import DataLoader
from typing import Dict

from config import CRISPConfig
from losses.drought_losses import DroughtLoss
from training.metrics import compute_all_metrics

LEADS = [1, 2, 3]


class MultiTaskTrainer:

    def __init__(self, model: nn.Module, cfg: CRISPConfig,
                 train_loader: DataLoader, val_loader: DataLoader):
        self.cfg    = cfg
        self.device = torch.device(cfg.device)
        self.model  = model.to(self.device)

        # Single DroughtLoss instance — applied independently per lead
        self.criterion = DroughtLoss(cfg).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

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

        self.best_score       = -1.0
        self.patience_counter = 0
        # Per-lead best tracking (saved separately from composite best)
        self.best_lead_score  = {l: -1.0 for l in LEADS}

        os.makedirs(cfg.checkpoint_dir, exist_ok=True)
        os.makedirs(cfg.log_dir,        exist_ok=True)
        self.log_path = os.path.join(cfg.log_dir, "train_log.jsonl")

    # ── One epoch ──────────────────────────────────────────────────────────

    def _run_epoch(self, loader: DataLoader, train: bool = True) -> Dict[str, float]:
        self.model.train(train)

        sum_loss_total = 0.0
        sum_focal  = {l: 0.0 for l in LEADS}
        sum_ordinal = {l: 0.0 for l in LEADS}
        n_batches  = 0

        all_logits  = {l: [] for l in LEADS}
        all_targets = {l: [] for l in LEADS}

        for x, x_tc12, y1, y2, y3 in loader:
            x      = x.to(self.device, non_blocking=True)
            x_tc12 = x_tc12.to(self.device, non_blocking=True)
            ys = {
                1: y1.to(self.device, non_blocking=True),
                2: y2.to(self.device, non_blocking=True),
                3: y3.to(self.device, non_blocking=True),
            }

            with autocast(enabled=self.cfg.use_amp and self.device.type == "cuda"):
                out = self.model(x, x_tc12)  # {"logits_1", "logits_2", "logits_3"}

                # Per-lead losses
                task_losses = {
                    l: self.criterion(out[f"logits_{l}"], ys[l])
                    for l in LEADS
                }

                # Kendall uncertainty weighting
                # L_total = Σ_l [ exp(-2·lv_l)/2 · L_l + lv_l ]
                log_vars = self.model.log_vars          # (3,) learnable on device
                total = torch.zeros(1, device=self.device)
                for l_idx, lead in enumerate(LEADS):
                    L  = task_losses[lead]["total"]
                    lv = log_vars[l_idx]
                    total = total + torch.exp(-2.0 * lv) / 2.0 * L + lv
                total = total.squeeze()

            if train:
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(total).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()

            sum_loss_total += total.item()
            for lead in LEADS:
                sum_focal[lead]   += task_losses[lead]["focal"].item()
                sum_ordinal[lead] += task_losses[lead]["ordinal"].item()
            n_batches += 1

            for lead in LEADS:
                all_logits[lead].append(out[f"logits_{lead}"].detach().cpu())
                all_targets[lead].append(ys[lead].detach().cpu())

        # ── Metrics ────────────────────────────────────────────────────────
        nb = max(n_batches, 1)
        metrics: Dict[str, float] = {"loss_total": sum_loss_total / nb}

        hss_vals, crpss_vals = [], []
        for lead in LEADS:
            logits_cat  = torch.cat(all_logits[lead])
            targets_cat = torch.cat(all_targets[lead])
            m = compute_all_metrics(logits_cat, targets_cat)
            for k, v in m.items():
                metrics[f"lead{lead}_{k}"] = v
            hss_vals.append(m.get("hss", -1.0))
            crpss_vals.append(m.get("crpss", -1.0))
            metrics[f"loss_focal_{lead}"]   = sum_focal[lead]   / nb
            metrics[f"loss_ordinal_{lead}"] = sum_ordinal[lead] / nb

        metrics["hss"]   = float(np.mean(hss_vals))    # checkpoint metric
        metrics["crpss"] = float(np.mean(crpss_vals))

        # Log Kendall parameters and climate gate (monitor convergence)
        with torch.no_grad():
            lvs = self.model.log_vars.cpu().float().numpy()
        for l_idx, lead in enumerate(LEADS):
            metrics[f"log_var_{lead}"] = float(lvs[l_idx])
        if hasattr(self.model, "tc_gate"):
            with torch.no_grad():
                gate_val = float(torch.sigmoid(self.model.tc_gate).cpu())
            metrics["tc_gate"] = gate_val

        return metrics

    # ── Full training ───────────────────────────────────────────────────────

    def train(self) -> Dict:
        print(f"\n{'='*70}")
        print(f"MultiTask Training  |  leads={LEADS}  device={self.device}")
        print(f"Loss: Kendall-weighted Focal+Ordinal across leads 1/2/3")
        print(f"Checkpoint metric: mean val_HSS across leads | patience={self.cfg.patience}")
        print(f"{'='*70}\n")

        history = {"train": [], "val": []}

        for epoch in range(1, self.cfg.max_epochs + 1):
            t0      = time.time()
            train_m = self._run_epoch(self.train_loader, train=True)
            self.scheduler.step()

            with torch.no_grad():
                val_m = self._run_epoch(self.val_loader, train=False)

            elapsed   = time.time() - t0
            lr_now    = self.optimizer.param_groups[0]["lr"]
            val_score = val_m["hss"]
            if val_score != val_score:      # NaN guard
                val_score = -1.0

            gate_str = (f"  gate={val_m['tc_gate']:.3f}"
                        if "tc_gate" in val_m else "")
            print(
                f"Ep {epoch:03d} ({elapsed:.1f}s) lr={lr_now:.2e}  "
                f"trn_loss={train_m['loss_total']:.4f}  "
                f"mean_val_hss={val_m['hss']:.4f}  "
                f"log_vars=[{val_m['log_var_1']:.2f}, "
                f"{val_m['log_var_2']:.2f}, {val_m['log_var_3']:.2f}]"
                f"{gate_str}"
            )
            for lead in LEADS:
                print(
                    f"  L{lead}: hss={val_m[f'lead{lead}_hss']:.4f}  "
                    f"crpss={val_m[f'lead{lead}_crpss']:.4f}  "
                    f"f1_sev={val_m[f'lead{lead}_f1_sev']:.4f}"
                )

            history["train"].append(train_m)
            history["val"].append(val_m)

            with open(self.log_path, "a") as f:
                f.write(json.dumps(
                    {"epoch": epoch, "lr": lr_now, "score": val_score,
                     "train": train_m, "val": val_m},
                    default=str) + "\n")

            if val_score > self.best_score:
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
                print(f"  -> Best saved  mean_hss={val_m['hss']:.4f}")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.cfg.patience:
                    print(f"\nEarly stopping at epoch {epoch} "
                          f"(no improvement for {self.cfg.patience} epochs)")
                    break

            # Per-lead best checkpoints (independent of composite score)
            for l_idx, lead in enumerate(LEADS):
                lead_hss = val_m[f"lead{lead}_hss"]
                if lead_hss > self.best_lead_score[lead]:
                    self.best_lead_score[lead] = lead_hss
                    torch.save({
                        "epoch":       epoch,
                        "model_state": self.model.state_dict(),
                        "best_hss":    lead_hss,
                        "val_metrics": val_m,
                        "cfg":         self.cfg,
                    }, os.path.join(self.cfg.checkpoint_dir,
                                    f"best_model_lead{lead}.pt"))
                    print(f"  -> Lead {lead} best  hss={lead_hss:.4f}")

        print(f"\nTraining complete. Best mean val_HSS: {self.best_score:.4f}")
        return history

    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        with torch.no_grad():
            return self._run_epoch(loader, train=False)

    def load_best(self, lead: int | None = None) -> None:
        """Load best checkpoint. lead=None loads composite best; lead=1/2/3 loads per-lead best."""
        if lead is None:
            path = os.path.join(self.cfg.checkpoint_dir, "best_model.pt")
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state"])
            print(f"Loaded composite best from epoch {ckpt['epoch']} "
                  f"(mean_val_HSS={ckpt['best_score']:.4f})")
        else:
            path = os.path.join(self.cfg.checkpoint_dir, f"best_model_lead{lead}.pt")
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state"])
            print(f"Loaded lead={lead} best from epoch {ckpt['epoch']} "
                  f"(val_HSS={ckpt['best_hss']:.4f})")
