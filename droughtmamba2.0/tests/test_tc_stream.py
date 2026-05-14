# tests/test_tc_stream.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
from config import CRISPConfig
from utils.dataset import TCStreamDroughtDataset

NPZ = "../data/processed/preprocessed_data_seq_len_6.npz"


def test_tc_stream_dataset_shapes():
    cfg = CRISPConfig()
    ds = TCStreamDroughtDataset(NPZ, cfg, "train")
    x_no_tc, x_tc12, y = ds[0]

    assert x_no_tc.shape == (25, cfg.seq_len, 129, 135), \
        f"x_no_tc shape: {x_no_tc.shape}"
    assert x_tc12.shape == (6, 12), \
        f"x_tc12 shape: {x_tc12.shape}"
    assert y.shape == (129, 135), \
        f"y shape: {y.shape}"
    assert x_tc12.dtype == torch.float32
    print("PASS: test_tc_stream_dataset_shapes")


def test_valid_t_lower_bound():
    cfg = CRISPConfig()
    ds = TCStreamDroughtDataset(NPZ, cfg, "train")
    assert (ds.valid_t >= 11).all(), "Some valid_t < 11 — 12-month window would underflow"
    print("PASS: test_valid_t_lower_bound")


def test_tc_channels_absent_from_x():
    """TC channels (old 17-22) must not appear in x_no_tc; channel 17 of x_no_tc == channel 23 of x_full."""
    cfg = CRISPConfig()
    ds_tc   = TCStreamDroughtDataset(NPZ, cfg, "train")
    from utils.dataset import DroughtDataset
    ds_base = DroughtDataset(NPZ, cfg, "train")

    # Find the same sample index (first t that exists in both)
    t0 = int(ds_tc.valid_t[0])
    idx_base = np.where(ds_base.valid_t == t0)[0]
    if len(idx_base) == 0:
        print("SKIP: test_tc_channels_absent (t0 not in base valid_t)")
        return

    x_full, _ = ds_base[int(idx_base[0])]   # (31, T, H, W)
    x_no_tc, _, _ = ds_tc[0]                # (25, T, H, W)

    # Channel 17 of x_no_tc should equal channel 23 of x_full (first month-enc channel)
    assert torch.allclose(x_no_tc[17], x_full[23], atol=1e-6), \
        "Channel mapping wrong: x_no_tc[17] != x_full[23]"
    print("PASS: test_tc_channels_absent_from_x")


def test_v3_tc_stream_forward():
    """Forward pass shape and gradient check — skipped without CUDA."""
    if not torch.cuda.is_available():
        print("SKIP: test_v3_tc_stream_forward (no CUDA)")
        return

    from config import CRISPConfig
    from models.v3_tc_stream import DroughtNetV3TCStream
    cfg = CRISPConfig()
    device = torch.device("cuda")

    model = DroughtNetV3TCStream(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  DroughtNetV3TCStream params: {n_params:,}")

    B = 2
    x      = torch.randn(B, 25, cfg.seq_len, 129, 135, device=device)
    x_tc12 = torch.randn(B, 6, 12, device=device)

    out = model(x, x_tc12)
    assert out["logits"].shape == (B, 3, 129, 135), \
        f"logits shape: {out['logits'].shape}"

    out["logits"].mean().backward()
    assert model.tc_proj.weight.grad is not None, "No grad in tc_proj"
    assert model.backbone.feat_proj.pw.weight.grad is not None, "No grad in backbone feat_proj"
    print("PASS: test_v3_tc_stream_forward")


if __name__ == "__main__":
    test_tc_stream_dataset_shapes()
    test_valid_t_lower_bound()
    test_tc_channels_absent_from_x()
    test_v3_tc_stream_forward()
