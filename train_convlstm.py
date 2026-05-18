#!/usr/bin/env python3
"""
ConvLSTM baseline training entry point for drought4cast.

Uses the same Trainer, loss, calibration, and metrics as mamba_dual.
True apples-to-apples architectural comparison.

Usage:
    python train_convlstm.py --lead 1 --seed 42 --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CRISPConfig
from training.utils import seed_everything
from data.dataset import load_data, DroughtDataset
from models.convlstm import ConvLSTMBaseline
from training.trainer import Trainer
from training.metrics import compute_all_metrics
from data.calibration import fit_temperature, apply_temperature
from data.threshold import fit_sev_threshold


def compute_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Wilcoxon-Mann-Whitney AUC: P(pos > neg). Requires sklearn."""
    from sklearn.metrics import roc_auc_score
    y_true  = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    y_score = np.concatenate([pos_scores, neg_scores])
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def eval_auc(model: torch.nn.Module, cfg: CRISPConfig,
             onset_path: str, control_path: str) -> float:
    """
    Compute AUC on onset pairs vs non-onset controls for cfg.lead.
    Filters pairs to only those matching cfg.lead.
    Returns AUC or nan if no matching pairs found.
    """
    if not os.path.exists(onset_path) or not os.path.exists(control_path):
        print(f"[AUC] Skipped — onset/control files not found at {onset_path}")
        return float("nan")

    with open(onset_path)   as f: onset_pairs   = json.load(f)
    with open(control_path) as f: control_pairs = json.load(f)

    # Filter to current lead
    onset_pairs   = [p for p in onset_pairs   if p["lead"] == cfg.lead]
    control_pairs = [p for p in control_pairs if p.get("lead", cfg.lead) == cfg.lead]

    if not onset_pairs:
        print(f"[AUC] No onset pairs for lead={cfg.lead}")
        return float("nan")

    # Build test dataset for this lead (already done in main, but need it here)
    test_ds = DroughtDataset(cfg.npz_path, cfg, "test")
    device  = torch.device(cfg.device)
    model.eval()

    def get_psev(t_month: int) -> tuple[np.ndarray, np.ndarray]:
        """Get P(SEV) grid and y_grid for a given input t_month."""
        t_matches = np.where(test_ds.times_int == t_month)[0]
        if len(t_matches) == 0:
            return None, None
        t_idx = int(t_matches[0])
        indices = np.where(test_ds.valid_t == t_idx)[0]
        if len(indices) == 0:
            return None, None
        sample_idx = int(indices[0])
        x, y = test_ds[sample_idx]
        with torch.no_grad():
            out    = model(x.unsqueeze(0).to(device))
            logits = out["logits"]                         # (1, 3, H, W)
            probs  = torch.softmax(logits, dim=1)
            psev   = probs[0, 0].cpu().numpy()             # (H, W)
        return psev, y.numpy()

    onset_psev_sev  = []   # P(SEV) on true-SEV pixels across all onset pairs
    control_psev_land = [] # P(SEV) on all land pixels across all control pairs

    vr, vc = test_ds.valid_r, test_ds.valid_c

    for pair in onset_pairs:
        psev, y_grid = get_psev(pair["t_month"])
        if psev is None:
            continue
        sev_mask = (y_grid[vr, vc] == 0)
        onset_psev_sev.extend(psev[vr, vc][sev_mask].tolist())

    for pair in control_pairs:
        psev, _ = get_psev(pair["t_month"])
        if psev is None:
            continue
        control_psev_land.extend(psev[vr, vc].tolist())

    if not onset_psev_sev or not control_psev_land:
        return float("nan")

    auc = compute_auc(np.array(onset_psev_sev), np.array(control_psev_land))
    print(f"[AUC] lead={cfg.lead}  n_onset_pixels={len(onset_psev_sev)}"
          f"  n_control_pixels={len(control_psev_land)}  AUC={auc:.4f}")
    return auc


def parse_args():
    p = argparse.ArgumentParser(description="Train ConvLSTM baseline for drought4cast")
    p.add_argument("--lead",       type=int,   default=1, choices=[1, 2, 3])
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--device",     type=str,   default=None)
    p.add_argument("--no_amp",     action="store_true")
    p.add_argument("--npz_path",   type=str,   default=None)
    p.add_argument("--exp_tag",    type=str,   default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = CRISPConfig()

    cfg.lead = args.lead
    cfg.seed = args.seed
    if args.device:  cfg.device  = args.device
    if args.no_amp:  cfg.use_amp = False
    if args.npz_path: cfg.npz_path = args.npz_path
    if args.exp_tag:
        cfg.checkpoint_dir = os.path.join("checkpoints", args.exp_tag)
        cfg.log_dir        = os.path.join("logs",        args.exp_tag)

    seed_everything(cfg.seed)
    print(f"\n[Config] ConvLSTM baseline  lead={cfg.lead}  seed={cfg.seed}"
          f"  device={cfg.device}")

    # -- Data ---------------------------------------------------------------
    data  = load_data(cfg)

    # -- Model --------------------------------------------------------------
    model   = ConvLSTMBaseline(cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] ConvLSTMBaseline — {n_params:,} trainable params")

    # -- Train --------------------------------------------------------------
    trainer = Trainer(model, cfg, data["train_loader"], data["val_loader"])
    trainer.train()

    # -- Load best checkpoint -----------------------------------------------
    trainer.load_best()
    model.eval()

    # -- Temperature scaling ------------------------------------------------
    T = fit_temperature(model, data["val_loader"], torch.device(cfg.device))
    print(f"[Calibration] T={T:.4f}")

    # -- SEV threshold ------------------------------------------------------
    val_logits_list, val_targets_list = [], []
    with torch.no_grad():
        for x, y in data["val_loader"]:
            x = x.to(cfg.device)
            out = model(x)
            cal = apply_temperature(out["logits"], T)
            val_logits_list.append(cal.cpu())
            val_targets_list.append(y)
    val_logits  = torch.cat(val_logits_list,  dim=0)
    val_targets = torch.cat(val_targets_list, dim=0)
    sev_thr = fit_sev_threshold(val_logits, val_targets)
    print(f"[Threshold] sev_thr={sev_thr:.4f}")

    # -- Test set evaluation ------------------------------------------------
    test_logits_list, test_targets_list = [], []
    with torch.no_grad():
        for x, y in data["test_loader"]:
            x = x.to(cfg.device)
            out = model(x)
            cal = apply_temperature(out["logits"], T)
            test_logits_list.append(cal.cpu())
            test_targets_list.append(y)
    test_logits  = torch.cat(test_logits_list,  dim=0)  # (N_test, 3, H, W)
    test_targets = torch.cat(test_targets_list, dim=0)  # (N_test, H, W)

    raw_metrics = compute_all_metrics(test_logits, test_targets)
    cal_metrics = compute_all_metrics(test_logits, test_targets, sev_threshold=sev_thr)

    print("\n" + "=" * 60)
    print(f"TEST SET — ConvLSTM  lead={cfg.lead}  seed={cfg.seed}")
    print("=" * 60)
    for k in ["hss", "crpss", "f1_sev", "recall_sev"]:
        print(f"  {k}: raw={raw_metrics[k]:.4f}  cal={cal_metrics[k]:.4f}")

    # -- AUC evaluation -----------------------------------------------------
    onset_path   = os.path.join("experiments", "onset_eval_pairs.json")
    control_path = os.path.join("experiments", "non_onset_eval_pairs.json")
    auc = eval_auc(model, cfg, onset_path, control_path)

    # -- Save results -------------------------------------------------------
    os.makedirs(os.path.join("experiments", "baselines"), exist_ok=True)
    out_path = os.path.join(
        "experiments", "baselines",
        f"convlstm_lead{cfg.lead}_seed{cfg.seed}.json"
    )
    results = {
        "lead": cfg.lead,
        "seed": cfg.seed,
        "T": T,
        "sev_thr": sev_thr,
        "raw": raw_metrics,
        "calibrated": cal_metrics,
        "auc": auc,
    }
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Saved] {out_path}")


if __name__ == "__main__":
    main()
