import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tempfile
import numpy as np
import pytest
import torch
from config import CRISPConfig
from data.dataset import DroughtDataset


NPZ_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "processed", "preprocessed_data_seq_len_6.npz"
)


@pytest.fixture
def cfg():
    c = CRISPConfig()
    c.lead = 1
    return c


def _make_fake_cascade_npz(n_train: int, n_val: int, n_test: int,
                            H: int = 129, W: int = 135) -> str:
    """Write a temporary cascade npz with random softmax probs."""
    tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
    np.savez(
        tmp.name,
        train_probs=np.random.rand(n_train, 3, H, W).astype(np.float32),
        val_probs  =np.random.rand(n_val,   3, H, W).astype(np.float32),
        test_probs =np.random.rand(n_test,  3, H, W).astype(np.float32),
    )
    return tmp.name


def test_without_cascade_returns_2tuple(cfg):
    ds = DroughtDataset(NPZ_PATH, cfg, "val")
    item = ds[0]
    assert len(item) == 2
    x, y = item
    assert x.shape == (cfg.in_channels, cfg.seq_len, 129, 135)
    assert y.shape == (129, 135)


def test_with_cascade_returns_3tuple(cfg):
    ds_no_casc = DroughtDataset(NPZ_PATH, cfg, "val")
    n_val = len(ds_no_casc)
    n_train = len(DroughtDataset(NPZ_PATH, cfg, "train"))
    n_test  = len(DroughtDataset(NPZ_PATH, cfg, "test"))

    casc_file = _make_fake_cascade_npz(n_train, n_val, n_test)
    ds = DroughtDataset(NPZ_PATH, cfg, "val", cascade_file=casc_file)
    item = ds[0]
    assert len(item) == 3
    x, y, casc = item
    assert casc.shape == (3, 129, 135)
    assert casc.dtype == torch.float32
    os.unlink(casc_file)


def test_cascade_index_alignment(cfg):
    """cascade_preds[i] must correspond to sample i (not shuffled)."""
    ds_no_casc = DroughtDataset(NPZ_PATH, cfg, "val")
    n_val = len(ds_no_casc)
    n_train = len(DroughtDataset(NPZ_PATH, cfg, "train"))
    n_test  = len(DroughtDataset(NPZ_PATH, cfg, "test"))

    # Build known sentinel values: cascade_preds[i] = i * 0.01
    sentinel = np.arange(n_val, dtype=np.float32)[:, None, None, None] * 0.01
    val_probs = np.broadcast_to(sentinel, (n_val, 3, 129, 135)).copy()
    casc_file = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
    np.savez(
        casc_file.name,
        train_probs=np.zeros((n_train, 3, 129, 135), dtype=np.float32),
        val_probs=val_probs,
        test_probs=np.zeros((n_test, 3, 129, 135), dtype=np.float32),
    )
    ds = DroughtDataset(NPZ_PATH, cfg, "val", cascade_file=casc_file.name)
    for i in [0, 1, n_val - 1]:
        _, _, casc = ds[i]
        expected = i * 0.01
        assert abs(float(casc[0, 0, 0]) - expected) < 1e-5, \
            f"Index {i}: expected {expected}, got {float(casc[0,0,0])}"
    os.unlink(casc_file.name)
