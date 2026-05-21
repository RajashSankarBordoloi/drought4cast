# tests/test_case_study_2018.py
"""Tests for case_study_2018 pure functions."""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.case_study_2018 import compute_metrics, make_class_grid


# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────

@pytest.fixture
def small_mask():
    """5×5 mask: all True (simplifies arithmetic)."""
    return np.ones((5, 5), dtype=bool)


@pytest.fixture
def all_sev_true_class(small_mask):
    """All land pixels are SEV (class=0)."""
    tc = np.zeros((5, 5), dtype=np.int8)
    return tc


@pytest.fixture
def all_nd_true_class(small_mask):
    """All land pixels are ND (class=2)."""
    return np.full((5, 5), 2, dtype=np.int8)


# ──────────────────────────────────────────────
# compute_metrics tests
# ──────────────────────────────────────────────

def test_compute_metrics_perfect_recall(small_mask, all_sev_true_class):
    """All SEV pixels detected → recall = 1.0."""
    probs_sev = np.full((5, 5), 0.5)   # all above thr=0.20
    m = compute_metrics(probs_sev, all_sev_true_class, small_mask, thr=0.20)
    assert m["recall"] == pytest.approx(1.0), f"Expected recall=1.0, got {m['recall']}"


def test_compute_metrics_zero_recall(small_mask, all_sev_true_class):
    """No SEV pixels detected → recall = 0.0."""
    probs_sev = np.full((5, 5), 0.05)  # all below thr=0.20
    m = compute_metrics(probs_sev, all_sev_true_class, small_mask, thr=0.20)
    assert m["recall"] == pytest.approx(0.0), f"Expected recall=0.0, got {m['recall']}"


def test_compute_metrics_ignores_ocean(small_mask):
    """Ocean pixels (true_class=-1) must not affect metrics."""
    tc = np.full((5, 5), -1, dtype=np.int8)   # all ocean
    probs_sev = np.full((5, 5), 0.9)
    m = compute_metrics(probs_sev, tc, small_mask, thr=0.20)
    # No valid land SEV pixels → recall undefined, should not crash and tp+fn=0
    assert m["tp"] == 0
    assert m["fn"] == 0
    assert m["recall"] == pytest.approx(0.0), "recall should be 0.0 when no SEV pixels"


def test_compute_metrics_partial(small_mask):
    """3 SEV + 2 non-SEV pixels; detect 2 SEV + 1 non-SEV → recall=2/3, precision=2/3."""
    tc = np.array([
        [0, 0, 0, 2, 2],
        [2, 2, 2, 2, 2],
        [2, 2, 2, 2, 2],
        [2, 2, 2, 2, 2],
        [2, 2, 2, 2, 2],
    ], dtype=np.int8)
    # Detect pixels (0,0), (0,1) [TP×2] and (0,3) [FP×1]; miss (0,2) [FN×1]
    probs = np.zeros((5, 5))
    probs[0, 0] = 0.5; probs[0, 1] = 0.5; probs[0, 3] = 0.5
    m = compute_metrics(probs, tc, small_mask, thr=0.20)
    assert m["tp"] == 2
    assert m["fp"] == 1
    assert m["fn"] == 1
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["precision"] == pytest.approx(2 / 3)


def test_compute_metrics_returns_required_keys(small_mask, all_nd_true_class):
    """Return dict must have all required keys."""
    probs_sev = np.zeros((5, 5))
    m = compute_metrics(probs_sev, all_nd_true_class, small_mask, thr=0.20)
    for key in ("recall", "precision", "tp", "fp", "fn"):
        assert key in m, f"Missing key: {key}"


# ──────────────────────────────────────────────
# make_class_grid tests
# ──────────────────────────────────────────────

def test_make_class_grid_round_trip():
    """Land pixels map to correct 2D positions."""
    mask = np.array([
        [True,  False],
        [False, True ],
    ])
    # np.where(mask) returns [(0,0),(1,1)] in row-major order, so y_land[0]→grid[0,0], y_land[1]→grid[1,1]
    y_land = np.array([0, 2], dtype=np.int8)   # 2 land pixels
    grid = make_class_grid(y_land, mask)
    assert grid[0, 0] == 0, "Top-left land pixel should be SEV (0)"
    assert grid[1, 1] == 2, "Bottom-right land pixel should be ND (2)"
    assert grid[0, 1] == -1, "Ocean pixel should be fill=-1"
    assert grid[1, 0] == -1, "Ocean pixel should be fill=-1"


def test_make_class_grid_shape():
    """Output shape matches mask shape."""
    mask = np.ones((10, 12), dtype=bool)
    y_land = np.zeros(120, dtype=np.int8)
    grid = make_class_grid(y_land, mask)
    assert grid.shape == (10, 12)


def test_make_class_grid_custom_fill():
    """Custom fill value used for ocean pixels."""
    mask = np.array([[True, False]], dtype=bool)
    y_land = np.array([1], dtype=np.int8)
    grid = make_class_grid(y_land, mask, fill=99)
    assert grid[0, 1] == 99
