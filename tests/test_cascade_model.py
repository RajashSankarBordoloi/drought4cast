import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch
from config import CRISPConfig
from models.drought_mamba import DroughtMamba

# mamba_ssm kernels require CUDA — skip entire module on CPU-only nodes
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="mamba_ssm requires CUDA; skipped on CPU-only node",
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def cfg():
    c = CRISPConfig()
    c.patch_spatial = False
    c.dual_stream = True
    c.spatial_mamba = False
    return c


def test_forward_no_cascade_unchanged(cfg):
    """Lead=1 path: forward without cascade_input returns same shape as before."""
    model = DroughtMamba(cfg).to(DEVICE)
    x = torch.randn(2, cfg.in_channels, cfg.seq_len, cfg.spatial_h, cfg.spatial_w, device=DEVICE)
    out = model(x)
    assert out["logits"].shape == (2, cfg.n_classes, cfg.spatial_h, cfg.spatial_w)


def test_forward_with_cascade(cfg):
    """Lead=2/3 path: forward with cascade_input (B,3,H,W) returns same shape."""
    model = DroughtMamba(cfg).to(DEVICE)
    x = torch.randn(2, cfg.in_channels, cfg.seq_len, cfg.spatial_h, cfg.spatial_w, device=DEVICE)
    cascade = torch.randn(2, cfg.n_classes, cfg.spatial_h, cfg.spatial_w, device=DEVICE)
    out = model(x, cascade_input=cascade)
    assert out["logits"].shape == (2, cfg.n_classes, cfg.spatial_h, cfg.spatial_w)


def test_cascade_uses_different_head(cfg):
    """With vs without cascade_input must produce different logits (different heads)."""
    torch.manual_seed(0)
    model = DroughtMamba(cfg).to(DEVICE)
    model.eval()
    x = torch.randn(1, cfg.in_channels, cfg.seq_len, cfg.spatial_h, cfg.spatial_w, device=DEVICE)
    cascade = torch.randn(1, cfg.n_classes, cfg.spatial_h, cfg.spatial_w, device=DEVICE)
    with torch.no_grad():
        out_no_casc = model(x)["logits"]
        out_casc    = model(x, cascade_input=cascade)["logits"]
    assert not torch.allclose(out_no_casc, out_casc), \
        "cascade_input should change the output (different head)"


def test_gradients_flow_through_cascade_head(cfg):
    """Gradients reach cascade_head but NOT regular head when cascade path is taken."""
    model = DroughtMamba(cfg).to(DEVICE)
    x = torch.randn(2, cfg.in_channels, cfg.seq_len, cfg.spatial_h, cfg.spatial_w, device=DEVICE)
    cascade = torch.randn(2, cfg.n_classes, cfg.spatial_h, cfg.spatial_w, device=DEVICE)

    # Non-cascade pass first — proves head.weight.grad CAN be populated
    model(x)["logits"].mean().backward()
    assert model.head.weight.grad is not None, "Sanity: head gets grad on non-cascade path"

    # Cascade pass — head must NOT receive any new gradient
    model.zero_grad()
    model(x, cascade_input=cascade)["logits"].mean().backward()
    assert model.cascade_head.weight.grad is not None, "cascade_head must get grad"
    assert model.head.weight.grad is None, \
        "Regular head must NOT receive gradients when cascade_input is given"
