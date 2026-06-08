"""Tests for the per-feature depthwise temporal stem (dw_temporal lever)."""
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models.dw_temporal import DepthwiseTemporalStem


def test_shape_preserved():
    stem = DepthwiseTemporalStem(channels=31, kt=3)
    x = torch.randn(2, 31, 6, 8, 8)
    out = stem(x)
    assert out.shape == x.shape, f"expected {x.shape}, got {out.shape}"


def test_residual_identity_when_conv_zeroed():
    """With conv weights zeroed, the residual path returns the input unchanged
    (GroupNorm bias inits to 0, GELU(0)=0; GroupNorm of all-zeros outputs 0, not NaN — PyTorch clamps the denominator)."""
    stem = DepthwiseTemporalStem(channels=31, kt=3)
    with torch.no_grad():
        stem.conv.weight.zero_()
    x = torch.randn(2, 31, 6, 8, 8)
    out = stem(x)
    assert torch.allclose(out, x, atol=1e-5), "zeroed conv must yield identity via residual"


def test_depthwise_no_cross_channel_mixing():
    """Perturbing only input channel 0 must change only output channel 0
    (groups=channels => no cross-channel leakage)."""
    stem = DepthwiseTemporalStem(channels=31, kt=3).eval()
    x = torch.randn(1, 31, 6, 8, 8)
    out_a = stem(x)
    x2 = x.clone()
    x2[:, 0] += 5.0
    out_b = stem(x2)
    diff = (out_b - out_a).abs().sum(dim=(0, 2, 3, 4))   # per-channel total change
    assert diff[0] > 0, "channel 0 should change"
    assert diff[1:].sum() < 1e-5, "no other channel may change (depthwise)"


def test_param_count_small():
    """Conv3d(31,31,(3,1,1),groups=31,bias=False)=93 + GroupNorm affine(62) = 155."""
    stem = DepthwiseTemporalStem(channels=31, kt=3)
    n = sum(p.numel() for p in stem.parameters())
    assert n == 155, f"expected 155 params, got {n}"
