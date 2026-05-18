"""Tests for ConvLSTMBaseline — forward pass shape and return dict structure."""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest
from config import CRISPConfig


@pytest.fixture
def cfg():
    c = CRISPConfig()
    c.in_channels = 31
    c.seq_len = 6
    c.spatial_h = 8   # small for CPU test
    c.spatial_w = 8
    return c


def test_convlstm_output_shape(cfg):
    from models.convlstm import ConvLSTMBaseline
    model = ConvLSTMBaseline(cfg)
    x = torch.randn(2, cfg.in_channels, cfg.seq_len, cfg.spatial_h, cfg.spatial_w)
    out = model(x)
    assert "logits" in out, "forward must return dict with 'logits' key"
    assert out["logits"].shape == (2, 3, cfg.spatial_h, cfg.spatial_w), \
        f"Expected (2,3,8,8), got {out['logits'].shape}"


def test_convlstm_no_nan(cfg):
    from models.convlstm import ConvLSTMBaseline
    model = ConvLSTMBaseline(cfg)
    x = torch.randn(1, cfg.in_channels, cfg.seq_len, cfg.spatial_h, cfg.spatial_w)
    out = model(x)
    assert not out["logits"].isnan().any(), "logits contain NaN"


def test_convlstmcell_hidden_shape(cfg):
    from models.convlstm import ConvLSTMCell
    cell = ConvLSTMCell(in_channels=31, hidden_channels=64, kernel_size=3)
    x = torch.randn(2, 31, 8, 8)
    h = torch.zeros(2, 64, 8, 8)
    c = torch.zeros(2, 64, 8, 8)
    h_new, c_new = cell(x, h, c)
    assert h_new.shape == (2, 64, 8, 8)
    assert c_new.shape == (2, 64, 8, 8)
