"""Tests for reliability diagram helper functions."""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import numpy as np
import pytest
from reliability_diagrams import reliability_curve, ece


def test_perfect_calibration():
    probs  = np.array([0.05]*100 + [0.15]*100 + [0.95]*100)
    labels = np.array([0]*95 + [1]*5 +
                      [0]*85 + [1]*15 +
                      [0]*5  + [1]*95)
    e = ece(probs, labels, np.linspace(0, 1, 11))
    assert e < 0.02, f"Perfect calibration ECE should be near 0, got {e:.4f}"


def test_overconfident():
    probs  = np.ones(100) * 0.9
    labels = np.array([1]*30 + [0]*70)
    e = ece(probs, labels, np.linspace(0, 1, 11))
    assert abs(e - 0.6) < 0.05, f"Expected ECE~0.6, got {e:.4f}"


def test_reliability_curve_counts():
    probs  = np.array([0.05]*50 + [0.15]*50)
    labels = np.array([0]*40 + [1]*10 + [0]*25 + [1]*25)
    means, fracs, counts = reliability_curve(probs, labels, np.linspace(0, 1, 11))
    assert counts[0] == 50
    assert counts[1] == 50
    assert fracs[0] == pytest.approx(0.2)
    assert fracs[1] == pytest.approx(0.5)
