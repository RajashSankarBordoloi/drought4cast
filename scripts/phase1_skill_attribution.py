#!/usr/bin/env python3
"""
Phase 1 skill attribution: how much of mamba_dual skill exceeds persistence
and climatology baselines?

For each lead (1/2/3) this script:
  - Loads existing HSS/CRPSS/f1_sev from experiments/baselines/*.json  (already correct)
  - Computes FULL test-set AUC for: persistence (hard + soft), climatology, mamba_dual
  - Reports the Δ(mamba_dual − persistence) to isolate genuine model skill

Outputs:
    experiments/phase1_skill_attribution.json
    experiments/phase1_skill_attribution.md

Usage:
    conda activate mamba && cd /home/rajashb/drought4cast
    python scripts/phase1_skill_attribution.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from data.dataset import DroughtDataset
from scripts.run_statistical_baselines import build_climo_table

# ─────────────────────────────────────────────────────────────────────────────
# mamba_dual 5-seed calibrated results (test set)
# Source: jobs 47353/47371 (L1), 47382 (L2), 47383 (L3) + eval_elevated_risk (AUC)
# ─────────────────────────────────────────────────────────────────────────────
MAMBA_5SEED: dict[int, dict] = {
    1: {
        "hss": 0.4488, "hss_std": 0.0031,
        "crpss": 0.3697, "crpss_std": 0.0131,
        "f1_sev": 0.4875, "f1_sev_std": 0.0061,
        "recall_sev": None, "recall_sev_std": None,   # not in 5-seed L1 table
        "auc": 0.893, "auc_std": 0.026,
    },
    2: {
        "hss": 0.2721, "hss_std": 0.006,
        "crpss": 0.1807, "crpss_std": 0.044,
        "f1_sev": 0.3010, "f1_sev_std": 0.008,
        "recall_sev": 0.3192, "recall_sev_std": 0.014,
        "auc": 0.851, "auc_std": 0.017,
    },
    3: {
        "hss": 0.1780, "hss_std": 0.008,
        "crpss": 0.1093, "crpss_std": 0.037,
        "f1_sev": 0.1999, "f1_sev_std": 0.009,
        "recall_sev": 0.2098, "recall_sev_std": 0.027,
        "auc": 0.804, "auc_std": 0.079,
    },
}

NPZ_TEMPLATE  = "predictions_mamba_dual_lead{lead}.npz"
BASELINES_DIR = os.path.join("experiments", "baselines")
OUT_DIR       = "experiments"


# ─────────────────────────────────────────────────────────────────────────────
# AUC helpers
# ─────────────────────────────────────────────────────────────────────────────

def full_testset_auc(
    psev:       np.ndarray,   # (N, H, W) float32  — P(SEV) score
    true_class: np.ndarray,   # (N, H, W) int8     — 0=SEV 1=MOD 2=ND -1=ocean
    mask:       np.ndarray,   # (H, W) bool         — True = land pixel
) -> float:
    """ROC-AUC discriminating SEV (class=0) from everything else on all test pixels."""
    r, c = np.where(mask)
    scores = psev[:, r, c].ravel().astype(np.float64)            # (N * N_land,)
    labels = true_class[:, r, c].ravel()                         # (N * N_land,) int8
    valid  = labels >= 0                                          # exclude ocean fill
    scores, labels = scores[valid], labels[valid]
    y_bin  = (labels == 0).astype(np.int32)                      # SEV=1, else=0
    if y_bin.sum() == 0 or (1 - y_bin).sum() == 0:
        return float("nan")
    return float(roc_auc_score(y_bin, scores))


# ─────────────────────────────────────────────────────────────────────────────
# Build P(SEV) grids for statistical baselines
# ─────────────────────────────────────────────────────────────────────────────

def collect_persist_and_climo(
    test_ds: DroughtDataset,
    climo:   np.ndarray,      # (N_pix, 12, 3) from build_climo_table
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Iterate test set once.  Returns:
        hard_psev   (N, H, W) — one-hot SEV at last input step (binary 0/1)
        soft_psev   (N, H, W) — negative SMP percentile (higher = drier = more SEV)
        climo_psev  (N, H, W) — per-pixel per-calendar-month P(SEV) from train
        true_class  (N, H, W) — ground-truth classes (int8, -1 = ocean)
    """
    N, H, W = len(test_ds), test_ds.H, test_ds.W
    vr, vc  = test_ds.valid_r, test_ds.valid_c

    hard_psev  = np.zeros((N, H, W), dtype=np.float32)
    soft_psev  = np.zeros((N, H, W), dtype=np.float32)
    climo_psev = np.zeros((N, H, W), dtype=np.float32)
    true_class = np.full((N, H, W), -1, dtype=np.int8)

    for i in range(N):
        x, y = test_ds[i]    # x: (31, 6, H, W) tensor;  y: (H, W) int64 tensor

        # Persistence — hard: ch 13 = one-hot SEV at last timestep
        hard_psev[i] = x[13, -1, :, :].numpy()

        # Persistence — soft: ch 16 = SMP percentile (low = dry = SEV)
        # negate so that higher score → more likely SEV for AUC
        soft_psev[i] = -x[16, -1, :, :].numpy()

        # Climatology — per-pixel per-calendar-month SEV frequency
        t         = int(test_ds.valid_t[i])
        target_t  = t + test_ds.lead
        month_idx = int(test_ds.times_int[target_t] % 100) - 1   # 0-indexed
        climo_psev[i, vr, vc] = climo[:, month_idx, 0]           # P(SEV)

        true_class[i] = y.numpy().astype(np.int8)

    return hard_psev, soft_psev, climo_psev, true_class


# ─────────────────────────────────────────────────────────────────────────────
# Load helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_baseline(method: str, lead: int) -> dict:
    path = os.path.join(BASELINES_DIR, f"{method}_lead{lead}.json")
    with open(path) as f:
        return json.load(f)


def load_mamba_npz(lead: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (probs_sev, true_class, mask) from seed-42 NPZ."""
    d = np.load(NPZ_TEMPLATE.format(lead=lead), allow_pickle=True)
    return (
        d["probs_sev"].astype(np.float32),
        d["true_class"].astype(np.int8),
        d["mask"].astype(bool),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    all_results: dict[int, dict] = {}

    for lead in [1, 2, 3]:
        print(f"\n{'='*64}")
        print(f"  LEAD {lead}")
        print(f"{'='*64}")

        cfg       = CRISPConfig()
        cfg.lead  = lead
        train_ds  = DroughtDataset(cfg.npz_path, cfg, "train")
        test_ds   = DroughtDataset(cfg.npz_path, cfg, "test")

        # build land mask from valid pixel coordinates
        mask = np.zeros((test_ds.H, test_ds.W), dtype=bool)
        mask[test_ds.valid_r, test_ds.valid_c] = True

        # ── Build P(SEV) grids ──────────────────────────────────────────────
        print("  Building climatology table ...")
        climo = build_climo_table(train_ds)

        print(f"  Iterating {len(test_ds)} test samples ...")
        hard_psev, soft_psev, climo_psev, true_class = collect_persist_and_climo(
            test_ds, climo
        )

        # ── Full test-set AUC ───────────────────────────────────────────────
        print("  Computing AUCs ...")
        persist_hard_auc = full_testset_auc(hard_psev,  true_class, mask)
        persist_soft_auc = full_testset_auc(soft_psev,  true_class, mask)
        climo_auc        = full_testset_auc(climo_psev, true_class, mask)

        mamba_psev, mamba_tc, mamba_mask = load_mamba_npz(lead)
        mamba_s42_auc = full_testset_auc(mamba_psev, mamba_tc, mamba_mask)

        # ── Load existing metrics (already correct — don't recompute) ───────
        persist_m = load_baseline("persistence", lead)["metrics"]
        climo_m   = load_baseline("climatology",  lead)["metrics"]
        xgb_rec   = load_baseline("xgboost",      lead)
        xgb_m     = xgb_rec["metrics"]
        mamba_5s  = MAMBA_5SEED[lead]

        # ── Print table ─────────────────────────────────────────────────────
        w = 24
        print(f"\n  {'Method':<{w}} {'HSS':>8} {'CRPSS':>8} {'f1_sev':>8} {'full AUC':>10}")
        print(f"  {'-'*(w+38)}")

        def row(name, hss, crpss, f1s, auc, hss_std=None, crpss_std=None, f1s_std=None, auc_std=None):
            def fmt(v, s=None):
                if v is None:
                    return "   —  "
                base = f"{v:.4f}"
                return base if s is None else f"{base}±{s:.4f}"
            print(f"  {name:<{w}} {fmt(hss, hss_std):>12} {fmt(crpss, crpss_std):>12} "
                  f"{fmt(f1s, f1s_std):>12} {fmt(auc):>10}")

        row("Climatology",          climo_m["hss"],   climo_m["crpss"],   climo_m["f1_sev"],   climo_auc)
        row("Persistence (hard)",   persist_m["hss"], persist_m["crpss"], persist_m["f1_sev"], persist_hard_auc)
        row("Persistence (soft∗)",  None,             None,               None,                persist_soft_auc)
        row("XGBoost",              xgb_m["hss"],     xgb_m["crpss"],     xgb_m["f1_sev"],     None)
        row("mamba_dual (s42)",     None,             None,               None,                mamba_s42_auc)
        row("mamba_dual (5-seed)",  mamba_5s["hss"],  mamba_5s["crpss"],  mamba_5s["f1_sev"],  mamba_5s["auc"],
            mamba_5s["hss_std"], mamba_5s["crpss_std"], mamba_5s["f1_sev_std"], mamba_5s["auc_std"])

        delta_hss   = mamba_5s["hss"]   - persist_m["hss"]
        delta_crpss = mamba_5s["crpss"] - persist_m["crpss"]
        delta_auc   = mamba_5s["auc"]   - persist_hard_auc

        print(f"\n  ∗ soft persistence: −SMP_percentile at t (continuous; higher = drier)")
        print(f"\n  Δ mamba_dual − persistence  |  HSS {delta_hss:+.4f}  "
              f"CRPSS {delta_crpss:+.4f}  AUC {delta_auc:+.4f}")

        all_results[lead] = {
            "climatology": {
                **climo_m,
                "auc_full": climo_auc,
            },
            "persistence": {
                **persist_m,
                "auc_full_hard": persist_hard_auc,
                "auc_full_soft": persist_soft_auc,
            },
            "xgboost": {
                **xgb_m,
                "auc_onset_only": xgb_rec.get("auc", None),
            },
            "mamba_dual": {
                "auc_full_seed42": mamba_s42_auc,
                **{k: v for k, v in mamba_5s.items()},
            },
            "deltas_mamba_vs_persistence": {
                "hss":   delta_hss,
                "crpss": delta_crpss,
                "auc":   delta_auc,
                "f1_sev": mamba_5s["f1_sev"] - persist_m["f1_sev"],
            },
        }

    # ── Serialisable output (None → null) ───────────────────────────────────
    def json_safe(obj):
        if isinstance(obj, dict):
            return {k: json_safe(v) for k, v in obj.items()}
        if isinstance(obj, float) and np.isnan(obj):
            return None
        return obj

    out_json = os.path.join(OUT_DIR, "phase1_skill_attribution.json")
    with open(out_json, "w") as f:
        json.dump({str(k): json_safe(v) for k, v in all_results.items()}, f, indent=2)
    print(f"\nSaved: {out_json}")

    # ── Markdown summary ─────────────────────────────────────────────────────
    lines = ["# Phase 1 — Skill Attribution\n\n",
             "How much skill does mamba_dual add over pure persistence and climatology?\n\n"]
    for lead in [1, 2, 3]:
        r  = all_results[lead]
        md = r["mamba_dual"]
        pm = r["persistence"]
        cm = r["climatology"]
        xm = r["xgboost"]
        dl = r["deltas_mamba_vs_persistence"]

        lines.append(f"## Lead {lead}\n\n")
        lines.append("| Method | HSS | CRPSS | f1_sev | AUC (full test set) |\n")
        lines.append("|--------|-----|-------|--------|---------------------|\n")
        lines.append(f"| Climatology       | {cm['hss']:.4f} | {cm['crpss']:.4f} | {cm['f1_sev']:.4f} | {cm['auc_full']:.4f} |\n")
        lines.append(f"| Persistence (hard)| {pm['hss']:.4f} | {pm['crpss']:.4f} | {pm['f1_sev']:.4f} | {pm['auc_full_hard']:.4f} |\n")
        lines.append(f"| Persistence (soft)| — | — | — | {pm['auc_full_soft']:.4f} |\n")
        lines.append(f"| XGBoost           | {xm['hss']:.4f} | {xm['crpss']:.4f} | {xm['f1_sev']:.4f} | (onset AUC only) |\n")
        hss_s  = f"**{md['hss']:.4f}±{md['hss_std']:.4f}**"
        cps_s  = f"**{md['crpss']:.4f}±{md['crpss_std']:.4f}**"
        f1s_s  = f"**{md['f1_sev']:.4f}±{md['f1_sev_std']:.4f}**"
        auc_s  = f"**{md['auc']:.4f}±{md['auc_std']:.4f}**"
        lines.append(f"| mamba_dual (5-seed)| {hss_s} | {cps_s} | {f1s_s} | {auc_s} |\n")
        lines.append(f"\nΔ mamba_dual − persistence: "
                     f"HSS={dl['hss']:+.4f}  "
                     f"CRPSS={dl['crpss']:+.4f}  "
                     f"f1_sev={dl['f1_sev']:+.4f}  "
                     f"AUC={dl['auc']:+.4f}\n\n")

    out_md = os.path.join(OUT_DIR, "phase1_skill_attribution.md")
    with open(out_md, "w") as f:
        f.writelines(lines)
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
