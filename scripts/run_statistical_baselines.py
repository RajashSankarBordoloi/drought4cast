#!/usr/bin/env python3
"""
Statistical baselines for drought4cast: Climatology, Persistence, XGBoost.

Evaluates all three at leads 1/2/3 on the test set.
Outputs experiments/baselines/{climatology,persistence,xgboost}_lead{1,2,3}.json

Usage:
    conda activate mamba
    python scripts/run_statistical_baselines.py [--device cpu] [--leads 1 2 3]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from data.dataset import DroughtDataset
from training.metrics import compute_all_metrics


# ---------------------------------------------------------------------------
# Shared utility
# ---------------------------------------------------------------------------

def compute_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Wilcoxon-Mann-Whitney AUC: P(pos > neg)."""
    from sklearn.metrics import roc_auc_score
    y_true  = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    y_score = np.concatenate([pos_scores, neg_scores])
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


# ---------------------------------------------------------------------------
# Climatology
# ---------------------------------------------------------------------------

def build_climo_table_from_arrays(
    y_class: np.ndarray,   # (T, N_pix) int8  — full time series
    times_int: np.ndarray, # (T,) int YYYYMM
    n_pix: int,
    lead: int,
    n_train: int,          # number of train timesteps (valid_t upper bound)
) -> np.ndarray:
    """
    Build per-pixel per-calendar-month class frequency table from train timesteps.
    Returns: (N_pix, 12, 3) float32 — P(SEV), P(MOD), P(ND).
    Uses target month (t + lead) calendar month, not input month.
    """
    counts = np.zeros((n_pix, 12, 3), dtype=np.float32)
    seq_len = 6  # minimum history needed
    for t in range(seq_len - 1, n_train):
        target_t  = t + lead
        if target_t >= len(times_int):
            continue
        month_idx = int(times_int[target_t] % 100) - 1   # 0-indexed
        y_land    = y_class[target_t]                     # (N_pix,) int8
        for c in range(3):
            counts[:, month_idx, c] += (y_land == c).astype(np.float32)

    totals = counts.sum(axis=2, keepdims=True)
    totals = np.where(totals == 0, 1.0, totals)
    probs  = counts / totals
    zero_mask = (counts.sum(axis=2) == 0)   # (N_pix, 12)
    probs[zero_mask] = 1.0 / 3.0
    return probs


def build_climo_table(train_ds: DroughtDataset) -> np.ndarray:
    """Convenience wrapper that takes a DroughtDataset."""
    return build_climo_table_from_arrays(
        train_ds.y_class,
        train_ds.times_int,
        train_ds.N_pix,
        train_ds.lead,
        n_train=int(train_ds.valid_t[-1]) + 1 if len(train_ds.valid_t) else 0,
    )


def climo_to_logits(
    climo: np.ndarray,       # (N_pix, 12, 3)
    target_month_int: int,   # YYYYMM of the target month
    valid_r: np.ndarray,
    valid_c: np.ndarray,
    H: int,
    W: int,
) -> torch.Tensor:
    """
    Returns (1, 3, H, W) log-prob logit tensor for compute_all_metrics.
    Ocean pixels get uniform log-probs (excluded by -1 target mask anyway).
    """
    month_idx  = int(target_month_int % 100) - 1
    probs_land = climo[:, month_idx, :]                            # (N_pix, 3)
    probs_grid = np.full((H, W, 3), 1.0 / 3.0, dtype=np.float32)
    probs_grid[valid_r, valid_c] = probs_land
    log_probs  = np.log(np.clip(probs_grid, 1e-7, 1.0))           # (H, W, 3)
    logits     = torch.from_numpy(log_probs).permute(2, 0, 1).unsqueeze(0)
    return logits   # (1, 3, H, W)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def persistence_to_logits(x: torch.Tensor) -> torch.Tensor:
    """
    Returns (1, 3, H, W) logits from last observed drought state.
    Channels 13=SEV, 14=MOD, 15=ND (one-hot) at t=5 (last input timestep).
    Maps to hard logits: correct class = +10, others = -10.
    """
    H, W    = x.shape[2], x.shape[3]
    logits  = torch.full((1, 3, H, W), -10.0)
    for c in range(3):
        mask = x[13 + c, -1, :, :] > 0.5   # (H, W) bool
        logits[0, c][mask] = 10.0
    return logits   # (1, 3, H, W)


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------

def extract_xgb_features(
    x_np: np.ndarray,      # (31, 6, H, W) float32
    valid_r: np.ndarray,
    valid_c: np.ndarray,
) -> np.ndarray:
    """
    Flatten all 31 channels × 6 timesteps per land pixel.
    Returns (N_pix, 186) float32.
    """
    # x_np[:, :, valid_r, valid_c] → (31, 6, N_pix) → transpose → (N_pix, 31, 6)
    feats = x_np[:, :, valid_r, valid_c].transpose(2, 0, 1)   # (N_pix, 31, 6)
    return feats.reshape(len(valid_r), -1).astype(np.float32)  # (N_pix, 186)


def train_xgboost_models(train_ds: DroughtDataset, n_jobs: int = -1) -> list:
    """
    Train one XGBClassifier per land pixel (parallel over pixels).
    Pixels with <2 classes in training set return None.
    """
    from xgboost import XGBClassifier
    import joblib

    valid_r, valid_c = train_ds.valid_r, train_ds.valid_c
    N_pix    = train_ds.N_pix
    N_train  = len(train_ds)

    print(f"[XGBoost] Collecting {N_train} training samples × {N_pix} pixels ...")
    X_all = np.zeros((N_train, N_pix, 186), dtype=np.float32)
    y_all = np.full((N_train, N_pix), -1,   dtype=np.int8)

    for i in range(N_train):
        x, y = train_ds[i]
        X_all[i] = extract_xgb_features(x.numpy(), valid_r, valid_c)
        y_all[i] = y.numpy()[valid_r, valid_c]

    def fit_one(p: int):
        X = X_all[:, p, :]   # (N_train, 186)
        y = y_all[:, p]       # (N_train,)
        valid = y >= 0
        if len(np.unique(y[valid])) < 2:
            return None
        model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=3,
            use_label_encoder=False,
            eval_metric="mlogloss",
            verbosity=0,
            n_jobs=1,   # outer parallelism via joblib
        )
        model.fit(X[valid], y[valid])
        return model

    print(f"[XGBoost] Training {N_pix} pixel models (n_jobs={n_jobs}) ...")
    models = joblib.Parallel(n_jobs=n_jobs, verbose=5)(
        joblib.delayed(fit_one)(p) for p in range(N_pix)
    )
    n_valid = sum(1 for m in models if m is not None)
    print(f"[XGBoost] Trained {n_valid}/{N_pix} pixel models.")
    return models


def predict_xgb_all(
    models: list,
    ds: DroughtDataset,
    n_jobs: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Predict for all samples in ds at once.
    Returns:
        logits  : (N, 3, H, W) log-prob tensor
        targets : (N, H, W) int64 tensor
    """
    import joblib

    valid_r, valid_c = ds.valid_r, ds.valid_c
    N_pix = ds.N_pix
    N     = len(ds)
    H, W  = ds.H, ds.W

    print(f"[XGBoost] Collecting {N} samples for prediction ...")
    X_all  = np.zeros((N, N_pix, 186), dtype=np.float32)
    y_grid = np.full((N, H, W), -1, dtype=np.int64)

    for i in range(N):
        x, y = ds[i]
        X_all[i]  = extract_xgb_features(x.numpy(), valid_r, valid_c)
        y_grid[i] = y.numpy()

    def predict_pixel(p: int) -> tuple[int, np.ndarray]:
        if models[p] is None:
            return p, np.full((N, 3), 1.0 / 3.0, dtype=np.float32)
        return p, models[p].predict_proba(X_all[:, p, :]).astype(np.float32)

    print(f"[XGBoost] Predicting {N_pix} pixel models (n_jobs={n_jobs}) ...")
    results = joblib.Parallel(n_jobs=n_jobs, verbose=5)(
        joblib.delayed(predict_pixel)(p) for p in range(N_pix)
    )

    probs_grid = np.full((N, H, W, 3), 1.0 / 3.0, dtype=np.float32)
    for p, proba in results:
        probs_grid[:, valid_r[p], valid_c[p], :] = proba

    log_probs = np.log(np.clip(probs_grid, 1e-7, 1.0))
    logits  = torch.from_numpy(log_probs).permute(0, 3, 1, 2)   # (N, 3, H, W)
    targets = torch.from_numpy(y_grid)                            # (N, H, W)
    return logits, targets


# ---------------------------------------------------------------------------
# Full-testset evaluation for Climatology + Persistence
# ---------------------------------------------------------------------------

def eval_climo_persistence(
    test_ds: DroughtDataset,
    climo: np.ndarray,
) -> tuple[dict, dict]:
    """
    Evaluate Climatology and Persistence on all test samples.
    Returns (climo_metrics, persist_metrics) dicts from compute_all_metrics.
    """
    valid_r, valid_c = test_ds.valid_r, test_ds.valid_c
    H, W = test_ds.H, test_ds.W
    N    = len(test_ds)

    climo_logits_list   = []
    persist_logits_list = []
    targets_list        = []

    for i in range(N):
        x, y = test_ds[i]
        t = int(test_ds.valid_t[i])
        target_t          = t + test_ds.lead
        target_month_int  = int(test_ds.times_int[target_t])

        climo_logits_list.append(
            climo_to_logits(climo, target_month_int, valid_r, valid_c, H, W)
        )
        persist_logits_list.append(persistence_to_logits(x))
        targets_list.append(y.unsqueeze(0))

    climo_logits   = torch.cat(climo_logits_list,   dim=0)  # (N, 3, H, W)
    persist_logits = torch.cat(persist_logits_list, dim=0)
    targets        = torch.cat(targets_list,        dim=0)  # (N, H, W)

    return (
        compute_all_metrics(climo_logits,   targets),
        compute_all_metrics(persist_logits, targets),
    )


# ---------------------------------------------------------------------------
# AUC evaluation for statistical baselines
# ---------------------------------------------------------------------------

def eval_auc_statistical(
    test_ds: DroughtDataset,
    predict_fn,          # callable(x: tensor) -> (H,W) P(SEV) ndarray
    onset_path: str,
    control_path: str,
) -> float:
    """
    Compute AUC for a statistical baseline (no model loading — uses predict_fn).
    predict_fn: takes x (31,6,H,W) tensor, returns (H,W) float32 P(SEV).
    """
    if not os.path.exists(onset_path) or not os.path.exists(control_path):
        return float("nan")

    with open(onset_path)   as f: onset_pairs   = json.load(f)
    with open(control_path) as f: control_pairs = json.load(f)

    lead = test_ds.lead
    onset_pairs   = [p for p in onset_pairs   if p["lead"] == lead]
    control_pairs = [p for p in control_pairs if p.get("lead", lead) == lead]

    if not onset_pairs:
        return float("nan")

    vr, vc = test_ds.valid_r, test_ds.valid_c

    def get_psev(t_month: int):
        idxs = np.where(test_ds.times_int == t_month)[0]
        if len(idxs) == 0:
            return None, None
        t_idx = int(idxs[0])
        sidxs = np.where(test_ds.valid_t == t_idx)[0]
        if len(sidxs) == 0:
            return None, None
        x, y = test_ds[int(sidxs[0])]
        return predict_fn(x), y.numpy()

    onset_psev_sev    = []
    control_psev_land = []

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

    return compute_auc(np.array(onset_psev_sev), np.array(control_psev_land))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--leads",   type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--n_jobs",  type=int, default=-1,
                   help="Joblib n_jobs for XGBoost (default=-1 = all cores)")
    p.add_argument("--skip_xgb", action="store_true",
                   help="Skip XGBoost (run only Climatology + Persistence)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.join("experiments", "baselines"), exist_ok=True)

    onset_path   = os.path.join("experiments", "onset_eval_pairs.json")
    control_path = os.path.join("experiments", "non_onset_eval_pairs.json")

    for lead in args.leads:
        print(f"\n{'='*60}")
        print(f"LEAD = {lead}")
        print(f"{'='*60}")

        cfg      = CRISPConfig()
        cfg.lead = lead

        train_ds = DroughtDataset(cfg.npz_path, cfg, "train")
        test_ds  = DroughtDataset(cfg.npz_path, cfg, "test")

        valid_r, valid_c = test_ds.valid_r, test_ds.valid_c
        H, W = test_ds.H, test_ds.W

        # -- Climatology table (built once from train set) ------------------
        print("[Climatology] Building table ...")
        climo = build_climo_table(train_ds)

        # -- Full testset eval for Climatology + Persistence ----------------
        print("[Eval] Running Climatology + Persistence on test set ...")
        climo_metrics, persist_metrics = eval_climo_persistence(test_ds, climo)

        # -- AUC for Climatology --------------------------------------------
        def climo_predict_fn(x: torch.Tensor) -> np.ndarray:
            # Recover target month from forecast-month encoding channels 23-24
            sin_m = float(x[23, -1, 0, 0].item())
            cos_m = float(x[24, -1, 0, 0].item())
            month = round((np.arctan2(sin_m, cos_m) * 6 / np.pi) % 12) + 1
            month_idx = int(month) - 1
            probs_land = climo[:, month_idx, 0]  # (N_pix,) P(SEV)
            psev = np.zeros((H, W), dtype=np.float32)
            psev[valid_r, valid_c] = probs_land
            return psev

        def persist_predict_fn(x: torch.Tensor) -> np.ndarray:
            sev_ch = x[13, -1, :, :].numpy()   # (H, W) one-hot SEV
            return sev_ch.astype(np.float32)

        climo_auc  = eval_auc_statistical(test_ds, climo_predict_fn,
                                           onset_path, control_path)
        persist_auc = eval_auc_statistical(test_ds, persist_predict_fn,
                                            onset_path, control_path)

        print(f"[Climatology] lead={lead}  "
              f"HSS={climo_metrics['hss']:.4f}  "
              f"CRPSS={climo_metrics['crpss']:.4f}  "
              f"f1_sev={climo_metrics['f1_sev']:.4f}  "
              f"AUC={climo_auc:.4f}")
        print(f"[Persistence] lead={lead}  "
              f"HSS={persist_metrics['hss']:.4f}  "
              f"CRPSS={persist_metrics['crpss']:.4f}  "
              f"f1_sev={persist_metrics['f1_sev']:.4f}  "
              f"AUC={persist_auc:.4f}")

        # Save climatology
        with open(os.path.join("experiments", "baselines",
                               f"climatology_lead{lead}.json"), "w") as f:
            json.dump({"lead": lead, "metrics": climo_metrics,
                       "auc": climo_auc}, f, indent=2)

        # Save persistence
        with open(os.path.join("experiments", "baselines",
                               f"persistence_lead{lead}.json"), "w") as f:
            json.dump({"lead": lead, "metrics": persist_metrics,
                       "auc": persist_auc}, f, indent=2)

        # -- XGBoost --------------------------------------------------------
        if not args.skip_xgb:
            print("[XGBoost] Training ...")
            xgb_models = train_xgboost_models(train_ds, n_jobs=args.n_jobs)

            print("[XGBoost] Evaluating on test set ...")
            xgb_logits, xgb_targets = predict_xgb_all(xgb_models, test_ds,
                                                        n_jobs=args.n_jobs)
            xgb_metrics = compute_all_metrics(xgb_logits, xgb_targets)

            def xgb_predict_fn(x: torch.Tensor) -> np.ndarray:
                feats = extract_xgb_features(x.numpy(), valid_r, valid_c)
                probs = np.full((H, W), 1.0 / 3.0, dtype=np.float32)
                for p_idx, model in enumerate(xgb_models):
                    if model is not None:
                        probs[valid_r[p_idx], valid_c[p_idx]] = \
                            float(model.predict_proba(feats[p_idx:p_idx+1])[0, 0])
                return probs

            xgb_auc = eval_auc_statistical(test_ds, xgb_predict_fn,
                                            onset_path, control_path)

            print(f"[XGBoost]    lead={lead}  "
                  f"HSS={xgb_metrics['hss']:.4f}  "
                  f"CRPSS={xgb_metrics['crpss']:.4f}  "
                  f"f1_sev={xgb_metrics['f1_sev']:.4f}  "
                  f"AUC={xgb_auc:.4f}")

            with open(os.path.join("experiments", "baselines",
                                   f"xgboost_lead{lead}.json"), "w") as f:
                json.dump({"lead": lead, "metrics": xgb_metrics,
                           "auc": xgb_auc}, f, indent=2)


if __name__ == "__main__":
    main()
