#!/usr/bin/env python3
"""
P(SEV) reliability diagrams for the DEPLOYED 5-seed calibrated ensemble, leads 1-3.

Reads the deployed prediction npz (predictions_mamba_dual_lead{L}.npz, calibrated
5-seed prob-mean ensemble) — NOT a checkpoint forward pass — so the figure matches
the v1.1 headline and runs offline/CPU. The pre-2026-06-10 version plotted a
single-seed raw-vs-calibrated panel (seed 42) from checkpoints; the deployed npz
stores only the calibrated ensemble probs, so this shows calibrated reliability
across all three leads (the T-scaling improvement lives in the methods text/ECE).

Output: experiments/reliability_diagrams.png

Usage:
  python scripts/reliability_diagrams.py
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt


NPZ     = "predictions_mamba_dual_lead{}.npz"
OUT_DIR = "experiments"
LEADS   = [1, 2, 3]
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


def load_psev_labels(lead: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (P(SEV), SEV-label) flat over land pixels from the deployed npz."""
    d = np.load(NPZ.format(lead), allow_pickle=True)
    mask = d["mask"]
    probs = d["probs_sev"][:, mask].ravel().astype(np.float32)
    labels = (d["true_class"][:, mask] == 0).ravel().astype(np.int32)
    return probs, labels


def main():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    fig.suptitle("P(SEV) Reliability -- deployed 5-seed calibrated ensemble (test 2016-2022)",
                 fontsize=11)

    for ax, lead in zip(axes, LEADS):
        probs, labels = load_psev_labels(lead)
        ece_v = ece(probs, labels, BINS)
        m, f, c = reliability_curve(probs, labels, BINS)
        print(f"Lead {lead}: ECE={ece_v:.4f}  n={probs.size}  SEV_rate={labels.mean():.4f}")

        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Perfect")
        sizes = np.log1p(c) * 20
        ax.scatter(m, f, s=sizes, zorder=5, color="#E34A33", edgecolors="k", lw=0.5)
        ax.plot(m, f, "-o", color="#E34A33", lw=1.5, ms=4, label="calibrated ensemble")
        ax.set_xlabel("Mean predicted P(SEV)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"Lead {lead}", fontsize=10)
        ax.text(0.05, 0.93, f"ECE = {ece_v:.4f}", transform=ax.transAxes,
                fontsize=9, va="top",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Observed SEV fraction")

    plt.tight_layout()
    out_png = os.path.join(OUT_DIR, "reliability_diagrams.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_png}")


if __name__ == "__main__":
    main()
