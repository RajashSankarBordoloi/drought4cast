#!/usr/bin/env python3
"""
compute_physics_prior.py — Fit per-pixel logistic regression for ENSO/IOD/PDO → P(SEV).

For each lead (1, 2, 3) and each of 4,949 India land pixels:
  Features : [ENSO(t), IOD(t), PDO(t), sin(2π*m_target/12), cos(2π*m_target/12)]
  Target   : y_class[t+lead, pixel] == 0  (SEV binary)
  Model    : ridge logistic regression (C=0.1, class_weight='balanced')
  Fit on   : train_idx months only — no leakage into val/test

Outputs
-------
data/processed/physics_prior.npz
  prior_lead{1,2,3} : (492, 129, 135) float32 — P(SEV) for each month at each lead
  coef_lead{1,2,3}  : (4949, 5)       float32 — regression coefficients per pixel
                        [coef_ENSO, coef_IOD, coef_PDO, coef_sin_month, coef_cos_month]

experiments/physics_prior_validation.png
  3-panel spatial map of the prior for Jul 2018 (lead=1/2/3 → Oct/Nov/Dec 2018 drought)

Usage
-----
  conda activate mamba && python scripts/compute_physics_prior.py
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

N_FEATURES = 5   # ENSO, IOD, PDO, sin(target_month), cos(target_month)


def _build_features(
    tc: np.ndarray,
    times_int: np.ndarray,
    t_indices: np.ndarray,
    lead: int,
) -> np.ndarray:
    """
    Build (N, 5) feature matrix for given timestep indices.

    tc        : (T, 6) z-scored teleconnection indices from NPZ
    times_int : (T,)   YYYYMM per month
    t_indices : (N,)   int64 — index of last input timestep per sample
    lead      : int    forecast lead in months

    Returns   : (N, 5) float32
    """
    N = len(t_indices)
    feats = np.zeros((N, N_FEATURES), dtype=np.float32)
    for i, t in enumerate(t_indices):
        feats[i, 0] = tc[t, 0]   # ENSO (El-Niño, z-scored)
        feats[i, 1] = tc[t, 1]   # IOD (z-scored)
        feats[i, 2] = tc[t, 2]   # PDO (z-scored)
        target_month = float(times_int[t + lead] % 100)   # 1..12
        feats[i, 3] = math.sin(2.0 * math.pi * target_month / 12.0)
        feats[i, 4] = math.cos(2.0 * math.pi * target_month / 12.0)
    return feats


def fit_physics_prior(npz_path: str) -> dict:
    """
    Fit logistic regression priors for leads 1, 2, 3.

    Returns dict with keys:
      prior_lead{1,2,3} : np.ndarray (T, H, W) float32
      coef_lead{1,2,3}  : np.ndarray (N_pix, 5) float32
    """
    data       = np.load(npz_path, allow_pickle=False)
    tc         = data["X_telecon"].astype(np.float32)   # (492, 6)
    y_class    = data["y"].astype(np.int8)              # (492, 4949)
    times_int  = data["times_int"]                      # (492,) YYYYMM
    mask       = data["mask_refined"].astype(bool)      # (129, 135)
    train_idx  = data["train_idx"]                      # (348,)
    val_idx    = data["val_idx"]                        # (72,)

    H, W               = mask.shape                    # 129, 135
    valid_r, valid_c   = np.where(mask)                # (4949,)
    N_pix              = int(mask.sum())               # 4949
    T                  = tc.shape[0]                   # 492
    val_start          = int(val_idx[0])               # 348

    results = {}

    for lead in [1, 2, 3]:
        print(f"\n=== Lead {lead} ===")

        train_t = np.array(
            [int(t) for t in train_idx if t + lead < val_start],
            dtype=np.int64,
        )
        val_t = np.array(
            [int(t) for t in val_idx if t + lead < T],
            dtype=np.int64,
        )
        print(f"  Train samples: {len(train_t)}   Val samples: {len(val_t)}")

        X_train = _build_features(tc, times_int, train_t, lead)
        X_val   = _build_features(tc, times_int, val_t,   lead)

        all_t   = np.arange(T - lead, dtype=np.int64)
        X_all   = _build_features(tc, times_int, all_t, lead)

        prior_all = np.zeros((T, H, W), dtype=np.float32)
        coefs     = np.zeros((N_pix, N_FEATURES), dtype=np.float32)

        train_probs_agg, train_labels_agg = [], []
        val_probs_agg,   val_labels_agg   = [], []
        n_sig_enso = n_sig_iod = 0

        for p in range(N_pix):
            y_train_p = (y_class[train_t, p] == 0).astype(int)
            y_val_p   = (y_class[val_t,   p] == 0).astype(int)

            if y_train_p.sum() == 0:
                continue

            clf = LogisticRegression(
                C=0.1,
                max_iter=1000,
                solver="lbfgs",
                class_weight="balanced",
            )
            clf.fit(X_train, y_train_p)

            coefs[p] = clf.coef_[0]

            if abs(clf.coef_[0, 0]) > 0.1:
                n_sig_enso += 1
            if abs(clf.coef_[0, 1]) > 0.1:
                n_sig_iod += 1

            probs_all = clf.predict_proba(X_all)[:, 1].astype(np.float32)
            prior_all[:T - lead, valid_r[p], valid_c[p]] = probs_all

            train_probs_agg.append(clf.predict_proba(X_train)[:, 1])
            train_labels_agg.append(y_train_p)
            val_probs_agg.append(clf.predict_proba(X_val)[:, 1])
            val_labels_agg.append(y_val_p)

        train_probs_flat  = np.concatenate(train_probs_agg)
        train_labels_flat = np.concatenate(train_labels_agg)
        val_probs_flat    = np.concatenate(val_probs_agg)
        val_labels_flat   = np.concatenate(val_labels_agg)

        if train_labels_flat.sum() > 0:
            train_auc = roc_auc_score(train_labels_flat, train_probs_flat)
            print(f"  Train AUC   : {train_auc:.4f}")
        if val_labels_flat.sum() > 0:
            val_auc = roc_auc_score(val_labels_flat, val_probs_flat)
            print(f"  Val   AUC   : {val_auc:.4f}")

        print(f"  |ENSO coef|>0.1 : {n_sig_enso}/{N_pix} ({100*n_sig_enso/N_pix:.1f}%)")
        print(f"  |IOD  coef|>0.1 : {n_sig_iod}/{N_pix}  ({100*n_sig_iod/N_pix:.1f}%)")

        results[f"prior_lead{lead}"] = prior_all
        results[f"coef_lead{lead}"]  = coefs

    return results


def _save_validation_figure(npz_path: str, prior_npz_path: str, out_png: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data      = np.load(npz_path,       allow_pickle=False)
    prior_npz = np.load(prior_npz_path, allow_pickle=False)
    mask      = data["mask_refined"].astype(bool)
    times_int = data["times_int"]

    candidates = np.where(times_int == 201807)[0]
    if len(candidates) == 0:
        print("  [fig] Jul 2018 not found in times_int — skipping figure")
        return
    t_jul2018 = int(candidates[0])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i, lead in enumerate([1, 2, 3]):
        target_t = t_jul2018 + lead
        target_yyyymm = int(times_int[target_t]) if target_t < len(times_int) else "?"
        prior = prior_npz[f"prior_lead{lead}"][t_jul2018]
        prior_vis = np.where(mask, prior, np.nan)
        ax = axes[i]
        im = ax.imshow(prior_vis, origin="upper", vmin=0, vmax=0.5, cmap="YlOrRd")
        ax.set_title(f"Lead={lead}  →  target: {target_yyyymm}\nP(SEV | Jul-2018 TC state)")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    fig.suptitle(
        "Physics Prior Validation — Jul 2018 → 2018 Maharashtra drought\n"
        "Expected: elevated P(SEV) in central/south India (IOD+ El-Niño co-occurrence)",
        fontsize=11,
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit physics prior (ENSO/IOD/PDO → P(SEV)) for all leads."
    )
    parser.add_argument("--npz_path", type=str,
                        default="data/processed/preprocessed_data_seq_len_6.npz")
    parser.add_argument("--out_path", type=str,
                        default="data/processed/physics_prior.npz")
    parser.add_argument("--fig_path", type=str,
                        default="experiments/physics_prior_validation.png")
    args = parser.parse_args()

    def _abs(p: str) -> str:
        if not os.path.isabs(p):
            base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            return os.path.normpath(os.path.join(base, p))
        return p

    npz_path = _abs(args.npz_path)
    out_path = _abs(args.out_path)
    fig_path = _abs(args.fig_path)

    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"NPZ not found: {npz_path}")

    print(f"Fitting physics prior from:\n  {npz_path}")
    results = fit_physics_prior(npz_path)

    np.savez_compressed(out_path, **results)
    print(f"\nSaved prior NPZ to:\n  {out_path}")
    for k, v in results.items():
        print(f"  {k}: {v.shape}  dtype={v.dtype}")

    _save_validation_figure(npz_path, out_path, fig_path)


if __name__ == "__main__":
    main()
