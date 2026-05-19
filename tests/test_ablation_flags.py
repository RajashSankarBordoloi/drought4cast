"""Tests for ablation flags: tc_channels, month_encoding, seq_len, ordinal_lambda."""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import torch
from config import CRISPConfig
from data.dataset import DroughtDataset
from training.losses import DroughtLoss


NPZ = "data/processed/preprocessed_data_seq_len_6.npz"


@pytest.fixture
def base_cfg():
    c = CRISPConfig()
    c.lead = 1
    c.seq_len = 6
    return c


def _get_sample(cfg):
    ds = DroughtDataset(NPZ, cfg, "test")
    x, _ = ds[0]
    return x   # tensor (31, seq_len, H, W)


def test_tc_channels_on_by_default(base_cfg):
    x = _get_sample(base_cfg)
    assert x[17:23].abs().sum() > 0, "TC channels should be non-zero by default"


def test_tc_channels_zeroed(base_cfg):
    base_cfg.tc_channels = False
    x = _get_sample(base_cfg)
    assert x[17:23].abs().sum() == 0, "TC channels 17-22 must be zero when tc_channels=False"
    assert x[0:17].abs().sum() > 0, "Spatial channels must not be affected"


def test_month_enc_on_by_default(base_cfg):
    x = _get_sample(base_cfg)
    assert x[23:27].abs().sum() > 0, "Month encoding channels should be non-zero by default"


def test_month_enc_zeroed(base_cfg):
    base_cfg.month_encoding = False
    x = _get_sample(base_cfg)
    assert x[23:27].abs().sum() == 0, "Channels 23-26 must be zero when month_encoding=False"
    assert x[27:31].abs().sum() > 0, "Coord channels 27-30 must not be affected"


def test_seq_len_3(base_cfg):
    base_cfg.seq_len = 3
    ds = DroughtDataset(NPZ, base_cfg, "test")
    x, y = ds[0]
    assert x.shape == (base_cfg.in_channels, 3, base_cfg.spatial_h, base_cfg.spatial_w), \
        f"Expected ({base_cfg.in_channels},3,{base_cfg.spatial_h},{base_cfg.spatial_w}), got {x.shape}"
    assert y.shape == (base_cfg.spatial_h, base_cfg.spatial_w), \
        f"Expected ({base_cfg.spatial_h},{base_cfg.spatial_w}), got {y.shape}"


def test_seq_len_12(base_cfg):
    base_cfg.seq_len = 12
    ds = DroughtDataset(NPZ, base_cfg, "test")
    x, y = ds[0]
    assert x.shape == (base_cfg.in_channels, 12, base_cfg.spatial_h, base_cfg.spatial_w), \
        f"Expected ({base_cfg.in_channels},12,{base_cfg.spatial_h},{base_cfg.spatial_w}), got {x.shape}"


def test_zeroing_does_not_affect_tc_when_month_disabled(base_cfg):
    """Zeroing month_encoding must not zero TC channels."""
    base_cfg.month_encoding = False
    x = _get_sample(base_cfg)
    assert x[17:23].abs().sum() > 0, "TC channels must be intact when only month_encoding=False"


def test_ordinal_lambda_zero_via_config(base_cfg):
    """Setting ordinal_lambda=0 must make total loss equal to focal loss only."""
    base_cfg.ordinal_lambda = 0.0
    loss_fn = DroughtLoss(base_cfg)
    logits  = torch.randn(2, 3, 8, 8)
    targets = torch.randint(0, 3, (2, 8, 8))
    out = loss_fn(logits, targets)
    assert out["ordinal"].item() > 0, "Ordinal term is still computed but not added"
    assert abs(out["total"].item() - out["focal"].item()) < 1e-6, \
        "total must equal focal when ordinal_lambda=0"
