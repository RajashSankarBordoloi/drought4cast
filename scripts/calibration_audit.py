#!/usr/bin/env python3
"""
Calibration audit for mamba_dual at leads 1/2/3 (seed 42).

For each lead:
  1. Collect raw logits on val set (no temperature).
  2. Sweep scalar T ∈ [0.05, 2.0] → NLL, AUC, recall@0.20, FAR@0.20.
  3. Fit vector scaling (per-class T) via coordinate descent.
  4. Compare: NLL-optimal T vs AUC-optimal T vs vector scaling.
  5. Reliability diagram: raw | scalar-T (NLL) | scalar-T (AUC) | vector-T.

Outputs:
  experiments/calibration_audit.png
  experiments/calibration_audit.json

Run: python scripts/calibration_audit.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from models.drought_mamba import DroughtMamba
from data.dataset import DroughtDataset
from data.calibration import (
    _collect_logits, _flatten_valid, _nll,
    fit_temperature_vector, apply_temperature,
)

OUTDIR   = Path("experiments")
THR      = 0.20
N_SWEEP  = 200
T_MIN    = 0.05
T_MAX    = 2.0
N_REL    = 15        # reliability diagram bins

CKPT = {
    1: "checkpoints/mamba_dual_seed_42/best_model.pt",
    2: "checkpoints/mamba_dual_lead2_seed_42/best_model.pt",
    3: "checkpoints/mamba_dual_lead3_seed_42/best_model.pt",
}


def build_cfg(lead: int) -> CRISPConfig:
    cfg = CRISPConfig()
    cfg.lead = lead
    cfg.dual_stream = True
    cfg.patch_spatial = False
    cfg.spatial_mamba = False
    return cfg


def auc_recall_far(lf: torch.Tensor, tf: torch.Tensor, T) -> dict:
    """Compute AUC, recall@THR, FAR@THR for given T (scalar or list-of-3)."""
    scale = torch.as_tensor(T, dtype=lf.dtype).unsqueeze(0) if isinstance(T, list) \
            else torch.tensor(T, dtype=lf.dtype)
    if isinstance(T, list):
        scaled = lf / scale
    else:
        scaled = lf / float(T)
    probs  = F.softmax(scaled, dim=-1)
    p_sev  = probs[:, 0].numpy()
    t_bin  = (tf.numpy() == 0).astype(int)   # SEV=1, else=0

    if t_bin.sum() == 0 or t_bin.sum() == len(t_bin):
        auc = float("nan")
    else:
        auc = roc_auc_score(t_bin, p_sev)

    pred_pos = p_sev > THR
    tp = int(( pred_pos & (t_bin == 1)).sum())
    fp = int(( pred_pos & (t_bin == 0)).sum())
    fn = int((~pred_pos & (t_bin == 1)).sum())
    tn = int((~pred_pos & (t_bin == 0)).sum())
    recall = tp / max(tp + fn, 1)
    far    = fp / max(fp + tn, 1)
    nll    = _nll(lf / (torch.tensor(T, dtype=lf.dtype).unsqueeze(0)
                        if isinstance(T, list) else float(T)), tf)
    return {"auc": auc, "recall": recall, "far": far, "nll": nll,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def reliability_curve(p_sev: np.ndarray, t_bin: np.ndarray, n_bins: int = N_REL):
    """Returns (bin_centres, observed_fracs, bin_counts)."""
    edges   = np.linspace(0, 1, n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    obs     = np.full(n_bins, np.nan)
    cnts    = np.zeros(n_bins, int)
    for i in range(n_bins):
        mask = (p_sev >= edges[i]) & (p_sev < edges[i + 1])
        if i == n_bins - 1:
            mask = (p_sev >= edges[i]) & (p_sev <= edges[i + 1])
        if mask.sum() > 0:
            obs[i]  = t_bin[mask].mean()
            cnts[i] = mask.sum()
    return centres, obs, cnts


def main():
    OUTDIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    T_sweep = np.linspace(T_MIN, T_MAX, N_SWEEP)
    results = {}

    fig, axes = plt.subplots(4, 3, figsize=(15, 18))
    fig.suptitle("Calibration audit — mamba_dual seed=42, val set", fontsize=13)

    for li, lead in enumerate([1, 2, 3]):
        print(f"\n=== Lead {lead} ===")
        cfg     = build_cfg(lead)
        val_ds  = DroughtDataset(cfg.npz_path, cfg, "val")
        val_loader = torch.utils.data.DataLoader(
            val_ds, batch_size=8, shuffle=False,
            num_workers=2, pin_memory=(device.type == "cuda"), drop_last=False,
        )

        ck = torch.load(CKPT[lead], map_location="cpu", weights_only=False)
        T_saved = ck.get("temperature", 1.0)
        print(f"  T_saved (NLL-optimal): {T_saved:.4f}")

        model = DroughtMamba(cfg).to(device)
        model.load_state_dict(ck["model_state"], strict=False)
        model.eval()

        # Collect raw logits (T=1)
        logits, targets = _collect_logits(model, val_loader, device)
        lf, tf = _flatten_valid(logits, targets)
        print(f"  Valid val pixels: {len(lf):,}")

        # T sweep
        nll_vals    = []
        auc_vals    = []
        recall_vals = []
        far_vals    = []

        for T in T_sweep:
            m = auc_recall_far(lf, tf, T)
            nll_vals.append(m["nll"])
            auc_vals.append(m["auc"])
            recall_vals.append(m["recall"])
            far_vals.append(m["far"])

        T_nll    = float(T_sweep[np.argmin(nll_vals)])
        T_auc    = float(T_sweep[np.argmax(auc_vals)])
        T_rec20  = float(T_sweep[np.argmax(recall_vals)])

        print(f"  T_nll={T_nll:.3f}  T_auc={T_auc:.3f}  T_rec@0.20={T_rec20:.3f}")

        # Vector scaling (NLL-based coordinate descent)
        T_vec = fit_temperature_vector(model, val_loader, device)
        print(f"  T_vec (SEV/MOD/ND): {T_vec[0]:.3f} / {T_vec[1]:.3f} / {T_vec[2]:.3f}")

        # Evaluate all variants
        m_raw  = auc_recall_far(lf, tf, 1.0)
        m_nll  = auc_recall_far(lf, tf, T_nll)
        m_auc  = auc_recall_far(lf, tf, T_auc)
        m_vec  = auc_recall_far(lf, tf, T_vec)

        print(f"\n  {'Method':20s}  {'T':>7}  {'NLL':>7}  {'AUC':>7}  {'recall@.20':>10}  {'FAR@.20':>8}")
        print(f"  {'-'*70}")
        for label, m, T_val in [
            ("Raw (T=1.0)",    m_raw, [1.0,1.0,1.0]),
            ("Scalar NLL",     m_nll, T_nll),
            ("Scalar AUC",     m_auc, T_auc),
            ("Vector (NLL)",   m_vec, T_vec),
        ]:
            T_disp = f"{T_val:.3f}" if isinstance(T_val, float) else \
                     f"[{T_val[0]:.2f},{T_val[1]:.2f},{T_val[2]:.2f}]"
            print(f"  {label:20s}  {T_disp:>7}  {m['nll']:>7.4f}  {m['auc']:>7.4f}  "
                  f"{m['recall']:>10.4f}  {m['far']:>8.4f}")

        results[lead] = {
            "T_saved": T_saved, "T_nll": T_nll, "T_auc": T_auc, "T_rec20": T_rec20,
            "T_vec": T_vec,
            "raw":    m_raw,
            "scalar_nll": m_nll,
            "scalar_auc": m_auc,
            "vector_nll": m_vec,
        }

        # ── Row 0: T-sweep curves ─────────────────────────────────────────────
        ax = axes[0, li]
        ax2 = ax.twinx()
        ax.plot(T_sweep, nll_vals, "C3-",  lw=1.5, label="NLL")
        ax2.plot(T_sweep, auc_vals, "C0-", lw=1.5, label="AUC")
        ax.axvline(T_nll,   color="C3", ls="--", lw=1, label=f"T_nll={T_nll:.3f}")
        ax.axvline(T_auc,   color="C0", ls="--", lw=1, label=f"T_auc={T_auc:.3f}")
        ax.axvline(T_saved, color="k",  ls=":",  lw=1.5, label=f"T_saved={T_saved:.3f}")
        ax.set_title(f"Lead {lead} — NLL & AUC vs T", fontsize=10)
        ax.set_xlabel("T"); ax.set_ylabel("NLL", color="C3")
        ax2.set_ylabel("AUC", color="C0")
        lines1, labs1 = ax.get_legend_handles_labels()
        lines2, labs2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labs1 + labs2, fontsize=7, loc="upper right")

        # ── Row 1: recall & FAR vs T ──────────────────────────────────────────
        ax = axes[1, li]
        ax.plot(T_sweep, recall_vals, "C2-", lw=1.5, label="recall@0.20")
        ax.plot(T_sweep, far_vals,    "C1-", lw=1.5, label="FAR@0.20")
        ax.axvline(T_nll,   color="C3", ls="--", lw=1,  label=f"T_nll={T_nll:.3f}")
        ax.axvline(T_auc,   color="C0", ls="--", lw=1,  label=f"T_auc={T_auc:.3f}")
        ax.axvline(T_saved, color="k",  ls=":",  lw=1.5, label=f"T_saved={T_saved:.3f}")
        ax.set_title(f"Lead {lead} — Recall & FAR vs T", fontsize=10)
        ax.set_xlabel("T"); ax.set_ylabel("Rate")
        ax.legend(fontsize=7)

        # ── Row 2: reliability diagrams ───────────────────────────────────────
        ax = axes[2, li]
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
        t_bin = (tf.numpy() == 0).astype(int)

        for label, T_val, color, ls in [
            ("Raw (T=1)",       1.0,   "C3",  "-"),
            (f"Scalar NLL ({T_nll:.2f})", T_nll, "C0", "-"),
            (f"Scalar AUC ({T_auc:.2f})", T_auc, "C1", "-"),
            ("Vector NLL",      T_vec,  "C2",  "-"),
        ]:
            scaled = lf / (torch.tensor(T_val, dtype=lf.dtype).unsqueeze(0)
                           if isinstance(T_val, list) else float(T_val))
            ps = F.softmax(scaled, dim=-1)[:, 0].numpy()
            cx, obs, _ = reliability_curve(ps, t_bin)
            ax.plot(cx[~np.isnan(obs)], obs[~np.isnan(obs)],
                    f"{color}{ls}", marker="o", ms=4, lw=1.5, label=label)

        ax.set_title(f"Lead {lead} — P(SEV) reliability diagram", fontsize=10)
        ax.set_xlabel("Mean predicted P(SEV)")
        ax.set_ylabel("Observed SEV fraction")
        ax.legend(fontsize=7)
        ax.set_xlim(0, 0.6); ax.set_ylim(0, 0.6)

        # ── Row 3: bar chart comparing all methods ────────────────────────────
        ax = axes[3, li]
        methods = ["Raw\nT=1", f"Scalar\nNLL\nT={T_nll:.2f}",
                   f"Scalar\nAUC\nT={T_auc:.2f}", "Vector\nNLL"]
        aucs    = [m_raw["auc"], m_nll["auc"], m_auc["auc"], m_vec["auc"]]
        recalls = [m_raw["recall"], m_nll["recall"], m_auc["recall"], m_vec["recall"]]
        x = np.arange(4)
        w = 0.35
        ax.bar(x - w/2, aucs,    w, label="AUC",         color="C0", alpha=0.85)
        ax.bar(x + w/2, recalls, w, label="recall@0.20", color="C2", alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=8)
        ax.set_title(f"Lead {lead} — AUC & recall by method", fontsize=10)
        ax.set_ylabel("Value"); ax.set_ylim(0, 1.0)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        for i, (a, r) in enumerate(zip(aucs, recalls)):
            ax.text(i - w/2, a + 0.01, f"{a:.3f}", ha="center", va="bottom", fontsize=7)
            ax.text(i + w/2, r + 0.01, f"{r:.3f}", ha="center", va="bottom", fontsize=7)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    plt.tight_layout()
    out_png = OUTDIR / "calibration_audit.png"
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_png}")

    out_json = OUTDIR / "calibration_audit.json"
    with open(out_json, "w") as f:
        # Convert lists to serializable
        def cvt(v):
            if isinstance(v, np.floating): return float(v)
            if isinstance(v, np.integer):  return int(v)
            if isinstance(v, list):        return [cvt(x) for x in v]
            if isinstance(v, dict):        return {k2: cvt(v2) for k2, v2 in v.items()}
            return v
        json.dump({str(k): cvt(v) for k, v in results.items()}, f, indent=2)
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
