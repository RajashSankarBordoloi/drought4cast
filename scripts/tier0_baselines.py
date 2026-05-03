"""
tier0_baselines.py
Non-DL baselines for drought4cast (Tier 0).

Implements and evaluates:
    1. Persistence    — y(t+lead) = y(t)
    2. Climatology    — most frequent class per pixel per calendar month (train CDF)
    3. Logistic Regression (LR) — per-pixel, flattened seq_len features + telecon
    4. Random Forest (RF)       — same features
    5. XGBoost                  — same features

All baselines are evaluated on the same val/test splits as the DL models.
Results saved as JSON in experiments/tier0/.

Usage
-----
    python scripts/tier0_baselines.py                      # lead=1, eval on test
    python scripts/tier0_baselines.py --lead 3             # lead=3
    python scripts/tier0_baselines.py --split val          # eval on val
    python scripts/tier0_baselines.py --lead 1 --skip_ml   # persistence + climatology only
"""

import argparse
import itertools
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

_SCRIPT_DIR   = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
from src.training.metrics import compute_metrics, compute_probabilistic_metrics


# ── DATA LOADING ──────────────────────────────────────────────────────────────

def load_data(npz_path: Path, seq_len: int, lead: int):
    """
    Load preprocessed data and build aligned arrays for each split.

    Returns
    -------
    dict with keys "train", "val", "test", each containing:
        X_spat  : (n_samples, seq_len, 13, N_pix)  spatial features
        X_tele  : (n_samples, seq_len, 6)           teleconnection features
        y       : (n_samples, N_pix)                target labels
        months  : (n_samples,)                      forecast month (1-12)
    Also returns N_pix and clim_probs.
    """
    data    = np.load(npz_path, allow_pickle=False)
    X_spat  = data["X_spatial"].astype(np.float32)   # (T, 13, N_pix)
    X_tele  = data["X_telecon"].astype(np.float32)   # (T, 6)
    y_all   = data["y"].astype(np.int64)             # (T, N_pix)
    times   = data["times_int"]                      # (T,) YYYYMM

    T       = X_spat.shape[0]
    N_pix   = X_spat.shape[2]

    val_start  = int(data["val_idx"][0])
    test_start = int(data["test_idx"][0])

    splits = {}
    for split_name, split_idx_key in [("train", "train_idx"), ("val", "val_idx"), ("test", "test_idx")]:
        split_idx = data[split_idx_key]
        split_end = {"train": val_start, "val": test_start, "test": T}[split_name]

        valid_t = np.array([
            int(t) for t in split_idx
            if t >= seq_len - 1 and t + lead <= T - 1
            and t + lead < split_end
        ], dtype=np.int64)

        n = len(valid_t)
        xs = np.zeros((n, seq_len, 13, N_pix), dtype=np.float32)
        xt = np.zeros((n, seq_len, 6), dtype=np.float32)
        ys = np.zeros((n, N_pix), dtype=np.int64)
        months = np.zeros(n, dtype=np.int64)

        for i, t in enumerate(valid_t):
            xs[i] = X_spat[t - seq_len + 1: t + 1]
            xt[i] = X_tele[t - seq_len + 1: t + 1]
            ys[i] = y_all[t + lead]
            months[i] = times[t + lead] % 100  # forecast month 1-12

        splits[split_name] = {
            "X_spat": xs, "X_tele": xt, "y": ys,
            "months": months, "valid_t": valid_t,
        }

    # Training class prevalences for CRPSS
    y_train_flat = splits["train"]["y"].flatten()
    y_train_valid = y_train_flat[y_train_flat >= 0]
    counts = np.bincount(y_train_valid, minlength=3).astype(np.float64)
    clim_probs = torch.tensor(counts / counts.sum(), dtype=torch.float32)

    return splits, N_pix, clim_probs, y_all


# ── BASELINE 1: PERSISTENCE ──────────────────────────────────────────────────

def persistence_baseline(y_all: np.ndarray, splits: dict, split: str, lead: int):
    """
    Persistence: y_pred(t+lead) = y(t).
    For probabilistic metrics: one-hot encode the persisted class.
    """
    valid_t = splits[split]["valid_t"]
    y_true  = splits[split]["y"]                    # (n, N_pix)
    n, N_pix = y_true.shape

    y_pred = np.zeros_like(y_true)
    for i, t in enumerate(valid_t):
        y_pred[i] = y_all[t]                        # class at time t (not t+lead)

    # Handle masked pixels: where y_all[t] == -1, set prediction to 2 (ND, majority)
    y_pred[y_pred < 0] = 2

    # One-hot probabilities for probabilistic metrics
    probs = np.zeros((n, N_pix, 3), dtype=np.float32)
    for c in range(3):
        probs[:, :, c] = (y_pred == c).astype(np.float32)

    return y_pred, probs


# ── BASELINE 2: CLIMATOLOGY ──────────────────────────────────────────────────

def climatology_baseline(splits: dict, split: str):
    """
    Climatology: predict the most frequent class per pixel per calendar month
    from the training set. Probabilistic output = training-period class
    frequencies per pixel per month.
    """
    train_y = splits["train"]["y"]          # (n_train, N_pix)
    train_m = splits["train"]["months"]     # (n_train,)
    N_pix   = train_y.shape[1]

    # Build per-pixel per-month class frequency table
    # clim_freq[month, pixel, class] = count
    clim_freq = np.zeros((13, N_pix, 3), dtype=np.float64)  # month 1-12 (index 0 unused)
    for i in range(len(train_y)):
        m = train_m[i]
        for c in range(3):
            clim_freq[m, :, c] += (train_y[i] == c)

    # Normalize to probabilities; handle zero-count months with uniform
    clim_probs_table = np.zeros_like(clim_freq)
    for m in range(1, 13):
        totals = clim_freq[m].sum(axis=-1, keepdims=True)  # (N_pix, 1)
        totals = np.maximum(totals, 1.0)
        clim_probs_table[m] = clim_freq[m] / totals

    # Predict
    eval_y = splits[split]["y"]
    eval_m = splits[split]["months"]
    n      = len(eval_y)

    y_pred = np.zeros_like(eval_y)
    probs  = np.zeros((n, N_pix, 3), dtype=np.float32)
    for i in range(n):
        m = eval_m[i]
        probs[i]  = clim_probs_table[m]
        y_pred[i] = probs[i].argmax(axis=-1)

    return y_pred, probs


# ── ML FEATURE EXTRACTION ────────────────────────────────────────────────────

def _build_ml_features(splits: dict, split: str) -> np.ndarray:
    """
    Flatten (seq_len, 13) spatial + (seq_len, 6) telecon into a single
    feature vector per pixel per sample.

    For each pixel p and sample i:
        features = [X_spat[i, :, :, p].flatten(), X_tele[i].flatten(), month_sin, month_cos]
        dims: seq_len*13 + seq_len*6 + 2 = 6*13 + 6*6 + 2 = 78 + 36 + 2 = 116

    Returns: (n_samples * N_pix, n_features) and (n_samples * N_pix,) targets
    """
    import math
    xs = splits[split]["X_spat"]   # (n, seq_len, 13, N_pix)
    xt = splits[split]["X_tele"]   # (n, seq_len, 6)
    y  = splits[split]["y"]        # (n, N_pix)
    ms = splits[split]["months"]   # (n,)

    n, seq_len, C_s, N_pix = xs.shape
    C_tc = xt.shape[2]

    n_feat = seq_len * C_s + seq_len * C_tc + 2  # spatial + telecon + month sin/cos

    X_all = np.zeros((n, N_pix, n_feat), dtype=np.float32)
    for i in range(n):
        # Spatial: (seq_len, 13, N_pix) -> (N_pix, seq_len*13)
        spat_i = xs[i].transpose(2, 0, 1).reshape(N_pix, seq_len * C_s)
        # Telecon: (seq_len, 6) -> broadcast to all pixels
        tele_i = xt[i].reshape(seq_len * C_tc)
        tele_i = np.tile(tele_i, (N_pix, 1))
        # Month encoding
        m = ms[i]
        sin_m = math.sin(2 * math.pi * m / 12)
        cos_m = math.cos(2 * math.pi * m / 12)
        month_enc = np.full((N_pix, 2), [sin_m, cos_m], dtype=np.float32)

        X_all[i] = np.concatenate([spat_i, tele_i, month_enc], axis=-1)

    # Flatten to (n * N_pix, n_feat)
    X_flat = X_all.reshape(-1, n_feat)
    y_flat = y.reshape(-1)

    return X_flat, y_flat


# ── CV-BASED HP TUNING FOR ML BASELINES ─────────────────────────────────────
# Per Zeng et al. 2023: equal tuning budget for all models (fair comparison).
# Uses temporal-blocked 3-fold CV on training set — no random shuffle (Roberts et al. 2017).

ML_HP_GRIDS = {
    "LR": {
        "C": [0.01, 0.1, 1.0, 10.0],
    },
    "RF": {
        "n_estimators": [100, 200],
        "max_depth":    [10, 20, None],
    },
    "XGBoost": {
        "n_estimators": [100, 200],
        "max_depth":    [4, 6, 8],
        "learning_rate": [0.05, 0.1],
    },
}


def _temporal_cv_tune(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    n_train_samples: int,
    N_pix: int,
    model_cls,
    base_kwargs: dict,
    hp_grid: dict,
    name: str,
    n_folds: int = 3,
) -> dict:
    """
    Temporal-blocked CV over training pixels.
    Splits by time (sample index), not randomly, to avoid temporal leakage.
    Returns best model_kwargs (base_kwargs updated with best HP combo).
    """
    from sklearn.metrics import f1_score

    # Build fold assignments: split the n_train_samples into n_folds temporal blocks
    # Each sample has N_pix pixels, so pixel indices for sample i are [i*N_pix : (i+1)*N_pix]
    fold_sizes = np.array_split(np.arange(n_train_samples), n_folds)

    # Build all HP combos
    keys = sorted(hp_grid.keys())
    values = [hp_grid[k] for k in keys]
    combos = list(itertools.product(*values))

    print(f"    CV tuning {name}: {len(combos)} configs x {n_folds} folds")

    best_score = -1.0
    best_combo = combos[0]

    for combo in combos:
        hp = dict(zip(keys, combo))
        fold_scores = []

        for fold_idx in range(n_folds):
            # Val fold = fold_idx; train folds = rest
            val_sample_indices = fold_sizes[fold_idx]
            train_sample_indices = np.concatenate(
                [fold_sizes[j] for j in range(n_folds) if j != fold_idx]
            )

            # Map sample indices to pixel-level indices
            val_pix_idx = np.concatenate([
                np.arange(s * N_pix, (s + 1) * N_pix) for s in val_sample_indices
            ])
            train_pix_idx = np.concatenate([
                np.arange(s * N_pix, (s + 1) * N_pix) for s in train_sample_indices
            ])

            # Filter to valid pixels (y >= 0) within each fold
            train_mask = y_tr[train_pix_idx] >= 0
            val_mask = y_tr[val_pix_idx] >= 0
            X_t, y_t = X_tr[train_pix_idx[train_mask]], y_tr[train_pix_idx[train_mask]]
            X_v, y_v = X_tr[val_pix_idx[val_mask]], y_tr[val_pix_idx[val_mask]]

            if len(X_t) == 0 or len(X_v) == 0:
                continue

            kwargs = {**base_kwargs, **hp}
            clf = model_cls(**kwargs)

            fit_kw = {}
            if name == "XGBoost":
                from sklearn.utils.class_weight import compute_sample_weight
                fit_kw["sample_weight"] = compute_sample_weight("balanced", y_t)

            clf.fit(X_t, y_t, **fit_kw)
            y_pred_v = clf.predict(X_v)
            score = f1_score(y_v, y_pred_v, average="macro", zero_division=0)
            fold_scores.append(score)

        mean_score = np.mean(fold_scores) if fold_scores else 0.0
        if mean_score > best_score:
            best_score = mean_score
            best_combo = combo

    best_hp = dict(zip(keys, best_combo))
    print(f"    Best HP: {best_hp}  (cv_macro_f1={best_score:.4f})")
    return {**base_kwargs, **best_hp}


def _train_predict_ml(splits: dict, split: str, model_cls, model_kwargs: dict, name: str):
    """
    Train an sklearn-style classifier on the training set, predict on eval split.
    Handles masked pixels by filtering during training and predicting ND for masked.
    """
    print(f"    Building features for {name}...")
    X_train, y_train = _build_ml_features(splits, "train")
    X_eval,  y_eval  = _build_ml_features(splits, split)

    # Filter out masked pixels from training
    valid_train = y_train >= 0
    X_tr = X_train[valid_train]
    y_tr = y_train[valid_train]
    print(f"    Training {name} on {len(y_tr):,} pixels...")

    t0 = time.time()
    clf = model_cls(**model_kwargs)

    # Compute sample_weight for models that don't support class_weight (e.g. XGBoost)
    fit_kwargs = {}
    if name == "XGBoost":
        from sklearn.utils.class_weight import compute_sample_weight
        fit_kwargs["sample_weight"] = compute_sample_weight("balanced", y_tr)

    clf.fit(X_tr, y_tr, **fit_kwargs)
    train_time = time.time() - t0
    print(f"    Trained in {train_time:.1f}s")

    # Predict on eval set
    print(f"    Predicting on {split} set...")
    y_pred_flat = clf.predict(X_eval)

    # Probabilistic output
    if hasattr(clf, "predict_proba"):
        probs_flat = clf.predict_proba(X_eval).astype(np.float32)
        # Ensure all 3 classes are present in output
        if probs_flat.shape[1] < 3:
            probs_full = np.zeros((len(X_eval), 3), dtype=np.float32)
            for i, c in enumerate(clf.classes_):
                probs_full[:, int(c)] = probs_flat[:, i]
            probs_flat = probs_full
    else:
        probs_flat = np.zeros((len(X_eval), 3), dtype=np.float32)
        for c in range(3):
            probs_flat[:, c] = (y_pred_flat == c).astype(np.float32)

    # Reshape back to (n_samples, N_pix)
    n_eval = splits[split]["y"].shape[0]
    N_pix  = splits[split]["y"].shape[1]
    y_pred = y_pred_flat.reshape(n_eval, N_pix)
    probs  = probs_flat.reshape(n_eval, N_pix, 3)

    return y_pred, probs, train_time


# ── EVALUATION ────────────────────────────────────────────────────────────────

def evaluate_baseline(
    name:       str,
    y_pred:     np.ndarray,
    probs:      np.ndarray,
    y_true:     np.ndarray,
    clim_probs: torch.Tensor,
    train_time: float = 0.0,
) -> dict:
    """Evaluate a baseline and return results dict."""
    preds_t   = torch.from_numpy(y_pred.astype(np.int64))
    targets_t = torch.from_numpy(y_true.astype(np.int64))
    probs_t   = torch.from_numpy(probs)

    det  = compute_metrics(preds_t, targets_t)
    prob = compute_probabilistic_metrics(probs_t, targets_t, clim_probs=clim_probs)

    return {
        "model": name,
        "train_time_sec": round(train_time, 2),
        "deterministic": {k: round(v, 4) if not np.isnan(v) else None for k, v in det.items()},
        "probabilistic": {k: round(v, 4) if not np.isnan(v) else None for k, v in prob.items()},
    }


def print_results(results: list[dict]):
    """Print a comparison table."""
    print("\n" + "=" * 90)
    print(f"  {'Model':<16} {'macro_f1':>9} {'f1_sev':>8} {'f1_mod':>8} {'f1_nd':>8}"
          f" {'hss':>8} {'ets_sev':>9} {'crpss':>8} {'time':>7}")
    print("  " + "-" * 84)
    for r in results:
        d = r["deterministic"]
        p = r["probabilistic"]
        t = r["train_time_sec"]
        def fmt(v): return f"{v:.4f}" if v is not None else "   N/A"
        print(f"  {r['model']:<16} {fmt(d['macro_f1']):>9} {fmt(d['f1_sev']):>8} "
              f"{fmt(d['f1_mod']):>8} {fmt(d['f1_nd']):>8} {fmt(d['hss']):>8} "
              f"{fmt(d['ets_sev']):>9} {fmt(p['crpss']):>8} {t:>6.1f}s")
    print("=" * 90)


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Tier-0 baselines for drought4cast")
    parser.add_argument("--lead",    type=int, default=1, help="Forecast lead (default 1)")
    parser.add_argument("--seq_len", type=int, default=6, help="Input sequence length")
    parser.add_argument("--split",   type=str, default="test", choices=["val", "test"])
    parser.add_argument("--skip_ml", action="store_true",
                        help="Skip LR/RF/XGBoost (persistence + climatology only)")
    args = parser.parse_args()

    data_dir = Path(os.environ.get("DROUGHT4CAST_DATA", _PROJECT_ROOT / "data"))
    npz_path = data_dir / "processed" / "preprocessed_data_seq_len_6.npz"
    if not npz_path.exists():
        print(f"  ERROR: {npz_path} not found"); sys.exit(1)

    print("=" * 60)
    print(f"  Tier-0 Baselines  (lead={args.lead}, split={args.split})")
    print("=" * 60)

    print("\n  Loading data...")
    splits, N_pix, clim_probs, y_all = load_data(npz_path, args.seq_len, args.lead)
    y_true = splits[args.split]["y"]
    n_samples = len(y_true)
    print(f"  N_pix={N_pix}, {args.split} samples={n_samples}")

    results = []

    # ── 1. Persistence ────────────────────────────────────────────────────
    print("\n  [1/5] Persistence")
    y_pred, probs = persistence_baseline(y_all, splits, args.split, args.lead)
    r = evaluate_baseline("Persistence", y_pred, probs, y_true, clim_probs)
    results.append(r)
    print(f"    macro_f1={r['deterministic']['macro_f1']}, "
          f"f1_sev={r['deterministic']['f1_sev']}, "
          f"hss={r['deterministic']['hss']}")

    # ── 2. Climatology ────────────────────────────────────────────────────
    print("\n  [2/5] Climatology")
    y_pred, probs = climatology_baseline(splits, args.split)
    r = evaluate_baseline("Climatology", y_pred, probs, y_true, clim_probs)
    results.append(r)
    print(f"    macro_f1={r['deterministic']['macro_f1']}, "
          f"f1_sev={r['deterministic']['f1_sev']}, "
          f"hss={r['deterministic']['hss']}")

    if not args.skip_ml:
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier

        n_train_samples = splits["train"]["y"].shape[0]
        print("\n  Building training features for ML baselines...")
        X_train_all, y_train_all = _build_ml_features(splits, "train")

        # ── 3. Logistic Regression ────────────────────────────────────────
        print("\n  [3/5] Logistic Regression")
        lr_base = {"max_iter": 1000, "solver": "lbfgs",
                   "class_weight": "balanced", "n_jobs": -1}
        lr_best = _temporal_cv_tune(
            X_train_all, y_train_all, n_train_samples, N_pix,
            LogisticRegression, lr_base, ML_HP_GRIDS["LR"], "LR",
        )
        y_pred, probs, t = _train_predict_ml(
            splits, args.split, LogisticRegression, lr_best, "LR",
        )
        r = evaluate_baseline("LogisticReg", y_pred, probs, y_true, clim_probs, t)
        results.append(r)
        print(f"    macro_f1={r['deterministic']['macro_f1']}, "
              f"f1_sev={r['deterministic']['f1_sev']}, "
              f"hss={r['deterministic']['hss']}")

        # ── 4. Random Forest ──────────────────────────────────────────────
        print("\n  [4/5] Random Forest")
        rf_base = {"min_samples_leaf": 50, "class_weight": "balanced",
                   "n_jobs": -1, "random_state": 42}
        rf_best = _temporal_cv_tune(
            X_train_all, y_train_all, n_train_samples, N_pix,
            RandomForestClassifier, rf_base, ML_HP_GRIDS["RF"], "RF",
        )
        y_pred, probs, t = _train_predict_ml(
            splits, args.split, RandomForestClassifier, rf_best, "RF",
        )
        r = evaluate_baseline("RandomForest", y_pred, probs, y_true, clim_probs, t)
        results.append(r)
        print(f"    macro_f1={r['deterministic']['macro_f1']}, "
              f"f1_sev={r['deterministic']['f1_sev']}, "
              f"hss={r['deterministic']['hss']}")

        # ── 5. XGBoost ────────────────────────────────────────────────────
        print("\n  [5/5] XGBoost")
        try:
            from xgboost import XGBClassifier
            xgb_base = {"subsample": 0.8, "colsample_bytree": 0.8,
                        "tree_method": "hist", "n_jobs": -1, "random_state": 42,
                        "eval_metric": "mlogloss", "verbosity": 0}
            xgb_best = _temporal_cv_tune(
                X_train_all, y_train_all, n_train_samples, N_pix,
                XGBClassifier, xgb_base, ML_HP_GRIDS["XGBoost"], "XGBoost",
            )
            y_pred, probs, t = _train_predict_ml(
                splits, args.split, XGBClassifier, xgb_best, "XGBoost",
            )
            r = evaluate_baseline("XGBoost", y_pred, probs, y_true, clim_probs, t)
            results.append(r)
            print(f"    macro_f1={r['deterministic']['macro_f1']}, "
                  f"f1_sev={r['deterministic']['f1_sev']}, "
                  f"hss={r['deterministic']['hss']}")
        except ImportError:
            print("    xgboost not installed, skipping")

    # ── Save results ──────────────────────────────────────────────────────
    out_dir = _PROJECT_ROOT / "experiments" / "tier0"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"tier0_lead{args.lead}_{args.split}.json"
    with open(out_path, "w") as f:
        json.dump({"lead": args.lead, "split": args.split, "results": results}, f, indent=2)
    print(f"\n  Results saved: {out_path}")

    # ── Print comparison table ────────────────────────────────────────────
    print_results(results)


if __name__ == "__main__":
    main()
