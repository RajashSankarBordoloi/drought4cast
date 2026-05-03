"""
trainer.py
Training loop for drought4cast.

Usage
-----
    trainer = Trainer(
        model       = model,
        train_loader= train_loader,
        val_loader  = val_loader,
        config      = cfg,           # merged YAML dict (base + experiment)
        class_weights = cw,          # (3,) tensor from compute_class_weights()
        output_dir  = run_dir,       # Path to timestamped experiment run directory
        device      = "cuda",
    )
    best_val_metrics = trainer.train()

Outputs written to output_dir/
    best_model.pt   -- checkpoint at best val_macro_f1
    last_model.pt   -- checkpoint at final epoch
    train_log.csv   -- one row per logged epoch

Notes
-----
- Masked pixels (y == -1) are excluded from loss and metrics automatically.
- Month-wise loss weighting (IceNet-style, D5) is optional.
  Enable with config["training"]["use_month_weights"] = true.
  Month index is recovered from the sin/cos encoding in x_tele channels 6-7;
  the inversion is exact because the encoding uses integer months 1-12.
- config_snapshot.yaml and git_hash.txt are written by scripts/train.py, not here.
"""

import math
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.losses  import focal_loss, combined_loss
from src.training.metrics import compute_metrics


# ── HELPERS ──────────────────────────────────────────────────────────────────

def _month_idx_from_xtele(x_tele: torch.Tensor) -> torch.Tensor:
    """
    Recover the 0-indexed forecast month (0=Jan, 11=Dec) from x_tele.

    x_tele : (B, seq_len, 8) — channels 6-7 are sin/cos of forecast month,
              broadcast identically across seq_len (same value every step).

    Returns
    -------
    torch.Tensor of shape (B,), dtype int64, values in [0, 11].
    """
    sin_m   = x_tele[:, 0, 6]                              # (B,)
    cos_m   = x_tele[:, 0, 7]                              # (B,)
    angle   = torch.atan2(sin_m, cos_m)                    # (-pi, pi]
    angle   = angle % (2.0 * math.pi)                      # [0, 2*pi)
    # month (1-12) = angle * 12 / (2*pi); 0-indexed = month - 1
    month_float = angle * 12.0 / (2.0 * math.pi)
    month_idx   = (torch.round(month_float).long() - 1) % 12   # [0, 11]
    return month_idx


# ── TRAINER ───────────────────────────────────────────────────────────────────

class Trainer:
    """
    Manages the full train / validate / checkpoint loop.

    Parameters
    ----------
    model         : nn.Module with signature model(x_spatial, x_telecon) -> logits (B,N,3)
    train_loader  : DataLoader yielding (x_spat, x_tele, y_target)
    val_loader    : DataLoader yielding (x_spat, x_tele, y_target)
    config        : merged config dict (base.yaml + experiment override)
    class_weights : (3,) inverse-frequency weights from compute_class_weights()
    output_dir    : directory where checkpoints and train_log.csv are saved
    device        : "cpu" | "cuda" | "cuda:N"
    """

    def __init__(
        self,
        model:         nn.Module,
        train_loader:  DataLoader,
        val_loader:    DataLoader,
        config:        dict,
        class_weights: torch.Tensor,
        output_dir:    str | Path,
        device:        str = "cpu",
    ):
        self.model        = model.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.config       = config
        self.device       = device
        self.output_dir   = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # ── Training hyper-parameters ────────────────────────────────────────
        tr = config["training"]
        self.max_epochs        = tr["epochs"]
        self.patience          = tr["patience"]
        self.grad_clip         = tr["grad_clip"]
        self.focal_gamma       = tr["focal_gamma"]
        self.use_class_weights = tr["use_class_weights"]
        self.loss_type         = tr.get("loss_type", "focal")       # "focal" | "combined"
        self.ordinal_lambda    = tr.get("ordinal_lambda", 0.5)
        self.use_month_weights = tr.get("use_month_weights", False)

        self.class_weights = (
            class_weights.to(device) if self.use_class_weights else None
        )

        # ── Optimizer ────────────────────────────────────────────────────────
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr           = tr["lr"],
            weight_decay = tr["weight_decay"],
        )

        # ── LR scheduler: linear warm-up then cosine annealing ──────────��────
        warmup_epochs = tr.get("warmup_epochs", 5)
        sched_warmup = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor = 0.1,
            end_factor   = 1.0,
            total_iters  = warmup_epochs,
        )
        sched_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max   = max(self.max_epochs - warmup_epochs, 1),
            eta_min = 1e-6,
        )
        self.scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers = [sched_warmup, sched_cosine],
            milestones = [warmup_epochs],
        )

        # ── Month-wise loss weights (IceNet D5) ──────────────────────────────
        # w_m = max_active / active_m   (active = SEV+MOD pixels in month m)
        # Applied as a per-batch scalar multiplier during training.
        if self.use_month_weights:
            print("  Computing month-wise loss weights from training set...")
            self.month_weights = self._compute_month_weights().to(device)
            print(f"  month_weights: {self.month_weights.cpu().numpy().round(3)}")
        else:
            self.month_weights = None

        # ── Logging ──────────────────────────────────────────────────────────
        self.log_every   = config["experiment"].get("log_every", 5)
        self.save_metric = config["experiment"]["save_best_metric"]
        # Strip "val_" prefix to match compute_metrics() key names
        self._metric_key = self.save_metric.replace("val_", "")

        self.log_path = self.output_dir / "train_log.csv"
        with open(self.log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "lr", "train_loss", "val_loss",
                "val_macro_f1", "val_f1_sev", "val_f1_mod", "val_f1_nd",
                "val_recall_sev", "val_hss", "val_ets_sev",
            ])

        # ── Early-stopping state ─────────────────────────────────────────────
        self.best_metric   = -float("inf")
        self.best_epoch    = 0
        self._patience_cnt = 0

    # ── Public entry point ────────────────────────────────────────────────────

    def train(self) -> dict:
        """
        Run the full training loop.

        Returns
        -------
        dict of best validation metrics (same keys as compute_metrics()),
        plus "epoch" (the epoch where best was achieved).
        """
        best_metrics: dict = {}
        print(f"\n  Training for up to {self.max_epochs} epochs "
              f"(patience={self.patience} on {self.save_metric})")
        print(f"  Outputs -> {self.output_dir}\n")

        for epoch in range(1, self.max_epochs + 1):
            train_loss           = self._train_epoch()
            val_loss, val_metrics = self._val_epoch()
            self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]["lr"]
            monitor    = val_metrics[self._metric_key]

            is_new_best = monitor > self.best_metric

            # ── CSV + console log ─────────────────────────────────────────
            if epoch % self.log_every == 0 or epoch == 1 or is_new_best:
                with open(self.log_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        epoch,
                        f"{current_lr:.3e}",
                        f"{train_loss:.4f}",
                        f"{val_loss:.4f}",
                        f"{val_metrics['macro_f1']:.4f}",
                        f"{val_metrics['f1_sev']:.4f}",
                        f"{val_metrics['f1_mod']:.4f}",
                        f"{val_metrics['f1_nd']:.4f}",
                        f"{val_metrics['recall_sev']:.4f}",
                        f"{val_metrics['hss']:.4f}",
                        f"{val_metrics['ets_sev']:.4f}",
                    ])
                print(
                    f"  Ep {epoch:3d} | lr {current_lr:.2e} | "
                    f"train {train_loss:.4f} | val {val_loss:.4f} | "
                    f"macro_f1 {val_metrics['macro_f1']:.4f} | "
                    f"f1_sev {val_metrics['f1_sev']:.4f} | "
                    f"hss {val_metrics['hss']:.4f}"
                )

            # ── Save last checkpoint ──────────────────────────────────────
            self._save_checkpoint(
                self.output_dir / "last_model.pt", epoch, val_metrics
            )

            # ── Best checkpoint + early stopping ──────────────────────────
            if is_new_best:
                self.best_metric   = monitor
                self.best_epoch    = epoch
                best_metrics       = {**val_metrics, "epoch": epoch}
                self._patience_cnt = 0
                self._save_checkpoint(
                    self.output_dir / "best_model.pt", epoch, val_metrics
                )
            else:
                self._patience_cnt += 1
                if self._patience_cnt >= self.patience:
                    print(
                        f"\n  Early stopping at epoch {epoch}. "
                        f"Best epoch: {self.best_epoch} "
                        f"({self.save_metric}={self.best_metric:.4f})"
                    )
                    break

        print(
            f"\n  Training done. Best epoch={self.best_epoch} "
            f"{self.save_metric}={self.best_metric:.4f}"
        )
        return best_metrics

    # ── Private methods ───────────────────────────────────────────────────────

    def _train_epoch(self) -> float:
        """One pass over the training set. Returns mean loss."""
        self.model.train()
        total_loss = 0.0
        n_batches  = 0

        for x_spat, x_tele, y_target in self.train_loader:
            x_spat   = x_spat.to(self.device)
            x_tele   = x_tele.to(self.device)
            y_target = y_target.to(self.device)

            self.optimizer.zero_grad()

            logits = self.model(x_spat, x_tele)   # (B, N, 3)

            loss = self._compute_loss(logits, y_target)

            # Month-wise weighting: scale batch loss by mean month weight.
            # x_tele is still on device; month inversion done on CPU copy.
            if self.month_weights is not None:
                m_idx      = _month_idx_from_xtele(x_tele.cpu())   # (B,)
                batch_mw   = self.month_weights[m_idx].mean()
                loss       = loss * batch_mw

            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def _val_epoch(self) -> tuple[float, dict]:
        """One pass over the validation set. Returns (val_loss, metrics_dict)."""
        self.model.eval()
        total_loss = 0.0
        n_batches  = 0
        all_preds   = []
        all_targets = []

        for x_spat, x_tele, y_target in self.val_loader:
            x_spat      = x_spat.to(self.device)
            x_tele      = x_tele.to(self.device)
            y_target_d  = y_target.to(self.device)

            logits = self.model(x_spat, x_tele)   # (B, N, 3)

            loss = self._compute_loss(logits, y_target_d)
            total_loss += loss.item()
            n_batches  += 1

            preds = logits.argmax(dim=-1).cpu()   # (B, N)
            all_preds.append(preds)
            all_targets.append(y_target)          # already on CPU

        all_preds   = torch.cat(all_preds,   dim=0)   # (n_val, N)
        all_targets = torch.cat(all_targets, dim=0)   # (n_val, N)

        metrics  = compute_metrics(all_preds, all_targets)
        val_loss = total_loss / max(n_batches, 1)

        return val_loss, metrics

    def _compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Dispatch to focal or combined (focal + ordinal) loss."""
        if self.loss_type == "combined":
            return combined_loss(
                logits, targets,
                gamma          = self.focal_gamma,
                class_weights  = self.class_weights,
                ordinal_lambda = self.ordinal_lambda,
            )
        return focal_loss(
            logits, targets,
            gamma         = self.focal_gamma,
            class_weights = self.class_weights,
        )

    def _save_checkpoint(
        self,
        path:    Path,
        epoch:   int,
        metrics: dict,
    ) -> None:
        torch.save(
            {
                "epoch":                epoch,
                "model_state_dict":     self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "metrics":              metrics,
                "config":               self.config,
            },
            path,
        )

    def _compute_month_weights(self) -> torch.Tensor:
        """
        IceNet-style month-wise loss weights from the training set.
        w_m = max_active / active_m  where active = count of SEV+MOD pixels.
        Normalised so that the maximum weight = 1.0.
        """
        active_per_month = torch.zeros(12)

        for x_spat, x_tele, y_target in self.train_loader:
            # Recover forecast month index (0-11) from sin/cos encoding
            m_idx = _month_idx_from_xtele(x_tele)   # (B,)

            # y_target: (B, N_pix); count SEV+MOD per month
            for b in range(y_target.shape[0]):
                y_b = y_target[b]                    # (N_pix,)
                m   = m_idx[b].item()
                active = ((y_b == 0) | (y_b == 1)).sum().item()
                active_per_month[m] += active

        active_per_month = active_per_month.clamp(min=1.0)
        max_active       = active_per_month.max()
        weights          = max_active / active_per_month   # busiest month -> 1.0
        return weights


# ── SELF-TEST ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Smoke test with a tiny synthetic model to verify the training loop runs
    without errors. Does NOT test convergence.
    """
    import tempfile, os
    torch.manual_seed(0)

    B, T, C_s, C_tc, N = 2, 6, 13, 8, 50

    # Minimal stub model
    class _StubModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(C_s + C_tc, 3)
        def forward(self, x_spat, x_tele):
            # x_spat: (B,T,C_s,N), x_tele: (B,T,C_tc)
            x_s = x_spat[:, -1, :, :].permute(0, 2, 1)  # (B, N, C_s)
            x_t = x_tele[:, -1, :]                        # (B, C_tc)
            x_t = x_t.unsqueeze(1).expand(-1, N, -1)      # (B, N, C_tc)
            return self.fc(torch.cat([x_s, x_t], dim=-1)) # (B, N, 3)

    # Synthetic dataset
    class _SyntheticDS(torch.utils.data.Dataset):
        def __len__(self): return 20
        def __getitem__(self, i):
            import math
            x_spat = torch.randn(T, C_s, N)
            x_tele = torch.randn(T, C_tc)
            # Inject valid sin/cos in channels 6-7 for month-weight recovery
            m = (i % 12) + 1
            x_tele[:, 6] = math.sin(2 * math.pi * m / 12)
            x_tele[:, 7] = math.cos(2 * math.pi * m / 12)
            y = torch.randint(0, 3, (N,))
            return x_spat, x_tele, y

    ds          = _SyntheticDS()
    train_loader = torch.utils.data.DataLoader(ds, batch_size=B, shuffle=True,  drop_last=True)
    val_loader   = torch.utils.data.DataLoader(ds, batch_size=B, shuffle=False)

    cfg = {
        "training": {
            "epochs": 4, "lr": 1e-3, "weight_decay": 1e-4,
            "focal_gamma": 2.0, "use_class_weights": True,
            "patience": 10, "grad_clip": 1.0,
            "use_month_weights": True,
        },
        "experiment": {
            "log_every": 2, "save_best_metric": "val_macro_f1",
        },
    }
    cw = torch.tensor([0.60, 0.25, 0.15])

    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = Trainer(
            model        = _StubModel(),
            train_loader = train_loader,
            val_loader   = val_loader,
            config       = cfg,
            class_weights= cw,
            output_dir   = tmpdir,
            device       = "cpu",
        )
        best = trainer.train()

        # Check outputs
        assert (Path(tmpdir) / "best_model.pt").exists(),  "best_model.pt missing"
        assert (Path(tmpdir) / "last_model.pt").exists(),  "last_model.pt missing"
        assert (Path(tmpdir) / "train_log.csv").exists(),  "train_log.csv missing"
        assert "macro_f1" in best,                         "macro_f1 missing from best metrics"
        assert "epoch"    in best,                         "epoch missing from best metrics"

        # Verify CSV has header + at least 1 data row
        with open(Path(tmpdir) / "train_log.csv") as f:
            rows = list(csv.reader(f))
        assert len(rows) >= 2, "train_log.csv has no data rows"
        assert rows[0][0] == "epoch", "train_log.csv header wrong"

        # Verify checkpoint can be loaded back
        ckpt = torch.load(Path(tmpdir) / "best_model.pt", map_location="cpu",
                          weights_only=False)
        assert "model_state_dict"  in ckpt
        assert "optimizer_state_dict" in ckpt
        assert "epoch"             in ckpt

        # Verify month inversion is correct
        import math as _math
        for m_true in range(1, 13):
            x_t = torch.zeros(1, T, C_tc)
            x_t[0, :, 6] = _math.sin(2 * _math.pi * m_true / 12)
            x_t[0, :, 7] = _math.cos(2 * _math.pi * m_true / 12)
            m_rec = _month_idx_from_xtele(x_t).item()   # 0-indexed
            assert m_rec == (m_true - 1) % 12, \
                f"Month inversion failed: true={m_true}, recovered_idx={m_rec}"
        print("  Month inversion (1->12): all correct")

    print("  All trainer.py checks passed.")
