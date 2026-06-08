"""Tests for the per-feature depthwise temporal stem (dw_temporal lever)."""
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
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


from config import CRISPConfig
from models.drought_mamba import DroughtMamba


def _mamba_dual_cfg():
    c = CRISPConfig()
    c.dual_stream = True
    c.patch_spatial = False
    c.spatial_mamba = False
    return c


def test_stem_absent_when_flag_off():
    c = _mamba_dual_cfg()
    c.dw_temporal = False
    m = DroughtMamba(c)
    assert m.dw_temporal is None, "stem must be None when cfg.dw_temporal is False"


def test_stem_present_when_flag_on():
    c = _mamba_dual_cfg()
    c.dw_temporal = True
    m = DroughtMamba(c)
    assert m.dw_temporal is not None, "stem must be constructed when cfg.dw_temporal is True"
    assert m.dw_temporal.conv.groups == c.in_channels, "stem must be depthwise over in_channels"


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="mamba_ssm selective_scan is CUDA-only; full forward needs a GPU node")
def test_forward_shape_and_grad_flow_with_stem():
    c = _mamba_dual_cfg()
    c.dw_temporal = True
    m = DroughtMamba(c)
    x = torch.randn(2, c.in_channels, c.seq_len, c.spatial_h, c.spatial_w)
    x[:, 13:17] = torch.rand_like(x[:, 13:17])   # persist channels in [0,1]
    out = m(x)
    assert out["logits"].shape == (2, c.n_classes, c.spatial_h, c.spatial_w)
    out["logits"].mean().backward()
    assert m.dw_temporal.conv.weight.grad is not None, "gradient must reach the stem"


def test_bar_param_count_unchanged_when_off():
    """Flag off => exactly the bar param count (no new params)."""
    c_off = _mamba_dual_cfg(); c_off.dw_temporal = False
    c_on = _mamba_dual_cfg(); c_on.dw_temporal = True
    n_off = sum(p.numel() for p in DroughtMamba(c_off).parameters())
    n_on = sum(p.numel() for p in DroughtMamba(c_on).parameters())
    assert n_on - n_off == 155, f"stem must add exactly 155 params, got {n_on - n_off}"


def test_train_multiseed_exposes_dw_temporal_flag():
    """The --dw_temporal flag must be parseable by the training entrypoint."""
    import importlib
    tm = importlib.import_module("train_multiseed")
    # build_parser is the module-level parser factory (see Step 3a)
    parser = tm.build_parser()
    args = parser.parse_args(["--lead", "1", "--dw_temporal"])
    assert args.dw_temporal is True
    args2 = parser.parse_args(["--lead", "1"])
    assert args2.dw_temporal is False
