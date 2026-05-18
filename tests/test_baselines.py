"""Tests for statistical baseline prediction functions."""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import pytest

# Minimal stubs — functions must exist and return correct shapes.
# Tests run without NPZ data (pure numpy/torch logic).

H, W, N_PIX = 8, 8, 10
VALID_R = np.array([0, 0, 1, 1, 2, 3, 4, 5, 6, 7])
VALID_C = np.array([0, 1, 0, 1, 2, 3, 4, 5, 6, 7])


def _dummy_x():
    """(31, 6, H, W) tensor with one-hot drought history in channels 13-15."""
    x = torch.zeros(31, 6, H, W)
    # Set last timestep: all land pixels are ND (channel 15 = 1)
    x[15, -1, :, :] = 1.0
    return x


def _make_times(n: int, start_yyyymm: int = 200001) -> np.ndarray:
    """Generate n consecutive valid YYYYMM values starting from start_yyyymm."""
    result = []
    year  = start_yyyymm // 100
    month = start_yyyymm % 100
    for _ in range(n):
        result.append(year * 100 + month)
        month += 1
        if month > 12:
            month = 1
            year += 1
    return np.array(result)


def test_build_climo_table_shape():
    from scripts.run_statistical_baselines import build_climo_table_from_arrays
    y_class  = np.zeros((20, N_PIX), dtype=np.int8)  # all ND
    times    = _make_times(20)
    lead     = 1
    table = build_climo_table_from_arrays(y_class, times, N_PIX, lead, n_train=15)
    assert table.shape == (N_PIX, 12, 3), f"Expected (N_PIX,12,3), got {table.shape}"
    assert np.allclose(table.sum(axis=2), 1.0), "Probabilities must sum to 1"


def test_climo_to_logits_shape():
    from scripts.run_statistical_baselines import climo_to_logits
    climo = np.full((N_PIX, 12, 3), 1.0 / 3.0, dtype=np.float32)
    logits = climo_to_logits(climo, 202006, VALID_R, VALID_C, H, W)
    assert logits.shape == (1, 3, H, W), f"Expected (1,3,H,W), got {logits.shape}"


def test_persistence_to_logits_shape():
    from scripts.run_statistical_baselines import persistence_to_logits
    x = _dummy_x()
    logits = persistence_to_logits(x)
    assert logits.shape == (1, 3, H, W), f"Expected (1,3,H,W), got {logits.shape}"
    # ND pixels should have channel-2 logit = 10
    assert logits[0, 2, 0, 0].item() == pytest.approx(10.0)


def test_extract_xgb_features_shape():
    from scripts.run_statistical_baselines import extract_xgb_features
    x_np = np.random.randn(31, 6, H, W).astype(np.float32)
    feats = extract_xgb_features(x_np, VALID_R, VALID_C)
    assert feats.shape == (N_PIX, 186), f"Expected (N_PIX, 186), got {feats.shape}"


def test_compute_auc_perfect():
    from scripts.run_statistical_baselines import compute_auc
    pos = np.array([0.9, 0.8, 0.7])
    neg = np.array([0.1, 0.2, 0.3])
    assert compute_auc(pos, neg) == pytest.approx(1.0)


def test_compute_auc_random():
    from scripts.run_statistical_baselines import compute_auc
    rng = np.random.default_rng(0)
    pos = rng.uniform(0, 1, 100)
    neg = rng.uniform(0, 1, 100)
    auc = compute_auc(pos, neg)
    assert 0.0 <= auc <= 1.0
