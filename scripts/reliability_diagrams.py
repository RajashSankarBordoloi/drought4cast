#!/usr/bin/env python3
"""
P(SEV) reliability diagrams before and after temperature scaling.
Seed=42, lead=1. Plots 2-panel figure: raw vs calibrated.

Output: experiments/reliability_diagrams.png

Usage:
  python scripts/reliability_diagrams.py
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from config import CRISPConfig
from models.drought_mamba import DroughtMamba
from data.dataset import DroughtDataset
from data.calibration import fit_temperature, apply_temperature


NPZ     = "data/processed/preprocessed_data_seq_len_6.npz"
OUT_DIR = "experiments"
SEED    = 42
LEAD    = 1
CKPT    = f"checkpoints/v3_temporal_seed_{SEED}/best_model.pt"
DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
BINS    = np.linspace(0, 1, 11)


def reliability_curve(
    probs: np.ndarray, labels: np.ndarray, bins: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (bin_mean_prob, bin_observed_frac, bin_count) for non-empty bins."""
    means, fracs, counts = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (probs >= lo) & (probs < hi)
        if not m.any():
            continue
        means.append(float(probs[m].mean()))
        fracs.append(float(labels[m].mean()))
        counts.append(int(m.sum()))
    return np.array(means), np.array(fracs), np.array(counts)


def ece(probs: np.ndarray, labels: np.ndarray, bins: np.ndarray) -> float:
    """Expected Calibration Error."""
    total = len(probs)
    val   = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (probs >= lo) & (probs < hi)
        if not m.any():
            continue
        val += m.sum() / total * abs(labels[m].mean() - probs[m].mean())
    return float(val)


def collect_probs(model, loader, T, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (probs_raw, probs_cal, labels) flat arrays over all valid land pixels."""
    probs_raw_all, probs_cal_all, labels_all = [], [], []
    model.eval()
    with torch.no_grad():
        for x_batch, y_batch in loader:
            logits     = model(x_batch.to(device))["logits"]
            logits_cal = apply_temperature(logits, T)

            p_raw = F.softmax(logits,     dim=1)[:, 0].cpu().numpy()
            p_cal = F.softmax(logits_cal, dim=1)[:, 0].cpu().numpy()
            y     = y_batch.numpy()
            valid = (y >= 0)

            probs_raw_all.extend(p_raw[valid].tolist())
            probs_cal_all.extend(p_cal[valid].tolist())
            labels_all.extend((y[valid] == 0).astype(int).tolist())

    return (np.array(probs_raw_all, dtype=np.float32),
            np.array(probs_cal_all, dtype=np.float32),
            np.array(labels_all,    dtype=np.int32))


def main():
    device = DEVICE
    print(f"Device: {device}  seed={SEED}  lead={LEAD}")

    cfg               = CRISPConfig()
    cfg.lead          = LEAD
    cfg.seed          = SEED
    cfg.dual_stream   = True
    cfg.patch_spatial = False

    model = DroughtMamba(cfg).to(device)
    ckpt  = torch.load(CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    val_ds     = DroughtDataset(NPZ, cfg, "val")
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)
    T = fit_temperature(model, val_loader, device)
    print(f"Temperature T = {T:.4f}")

    test_ds     = DroughtDataset(NPZ, cfg, "test")
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=0)
    p_raw, p_cal, labels = collect_probs(model, test_loader, T, device)

    ece_raw = ece(p_raw, labels, BINS)
    ece_cal = ece(p_cal, labels, BINS)
    print(f"ECE  raw={ece_raw:.4f}  calibrated={ece_cal:.4f}")

    m_raw, f_raw, c_raw = reliability_curve(p_raw, labels, BINS)
    m_cal, f_cal, c_cal = reliability_curve(p_cal, labels, BINS)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    fig.suptitle(f"P(SEV) Reliability -- mamba_dual seed={SEED} lead={LEAD} (test 2016-2022)",
                 fontsize=11)

    for ax, m, f, c, ece_v, title in [
        (axes[0], m_raw, f_raw, c_raw, ece_raw, "Raw (uncalibrated)"),
        (axes[1], m_cal, f_cal, c_cal, ece_cal, f"Calibrated (T={T:.3f})"),
    ]:
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Perfect")
        sizes = np.log1p(c) * 20
        ax.scatter(m, f, s=sizes, zorder=5, color="#E34A33", edgecolors="k", lw=0.5)
        ax.plot(m, f, "-o", color="#E34A33", lw=1.5, ms=4, label="Model")
        ax.set_xlabel("Mean predicted P(SEV)")
        ax.set_ylabel("Observed SEV fraction")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(title, fontsize=10)
        ax.text(0.05, 0.93, f"ECE = {ece_v:.4f}", transform=ax.transAxes,
                fontsize=9, va="top",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
        ax.legend(fontsize=8)

    plt.tight_layout()
    out_png = os.path.join(OUT_DIR, "reliability_diagrams.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_png}")


if __name__ == "__main__":
    main()
