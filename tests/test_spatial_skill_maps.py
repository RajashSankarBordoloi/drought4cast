"""Tests for spatial_skill_maps helper functions."""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import numpy as np
import pytest
from spatial_skill_maps import recall_sev_from_conf, hss_from_conf


def test_recall_sev_perfect():
    conf = np.zeros((2, 2, 3, 3), dtype=np.int32)
    conf[0, 0, 0, 0] = 5
    conf[0, 0, 1, 1] = 3
    conf[0, 0, 2, 2] = 10
    r = recall_sev_from_conf(conf)
    assert r[0, 0] == pytest.approx(1.0)
    assert r[1, 1] == pytest.approx(0.0)


def test_recall_sev_partial():
    conf = np.zeros((1, 1, 3, 3), dtype=np.int32)
    conf[0, 0, 0, 0] = 2
    conf[0, 0, 0, 2] = 3
    r = recall_sev_from_conf(conf)
    assert r[0, 0] == pytest.approx(0.4)


def test_hss_perfect():
    conf = np.zeros((1, 1, 3, 3), dtype=np.int32)
    conf[0, 0, 0, 0] = 10
    conf[0, 0, 1, 1] = 20
    conf[0, 0, 2, 2] = 50
    h = hss_from_conf(conf)
    assert h[0, 0] == pytest.approx(1.0)


def test_hss_random():
    conf = np.ones((1, 1, 3, 3), dtype=np.int32) * 10
    h = hss_from_conf(conf)
    assert abs(h[0, 0]) < 0.05
