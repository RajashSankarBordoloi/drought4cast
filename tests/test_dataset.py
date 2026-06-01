"""Tests for data.dataset — DroughtDataset shape, split, and channel layout."""
from __future__ import annotations

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CRISPConfig
from data.dataset import DroughtDataset


NPZ_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "processed", "preprocessed_data_seq_len_6.npz",
)


@pytest.fixture(scope="module")
def base_cfg():
    cfg = CRISPConfig()
    cfg.patch_spatial = False
    cfg.dual_stream = True
    cfg.spatial_mamba = False
    return cfg


@pytest.fixture(scope="module")
def train_ds(base_cfg):
    if not os.path.exists(NPZ_PATH):
        pytest.skip("NPZ data file not present")
    return DroughtDataset(NPZ_PATH, base_cfg, "train")


@pytest.fixture(scope="module")
def test_ds(base_cfg):
    if not os.path.exists(NPZ_PATH):
        pytest.skip("NPZ data file not present")
    return DroughtDataset(NPZ_PATH, base_cfg, "test")


def test_item_shape(train_ds, base_cfg):
    x, y = train_ds[0]
    assert x.shape == (base_cfg.in_channels, base_cfg.seq_len,
                       base_cfg.spatial_h, base_cfg.spatial_w), \
        f"Unexpected x shape: {x.shape}"
    assert y.shape == (base_cfg.spatial_h, base_cfg.spatial_w), \
        f"Unexpected y shape: {y.shape}"


def test_label_values(train_ds):
    x, y = train_ds[0]
    y_np = y.numpy()
    valid = y_np[y_np >= 0]
    assert set(valid).issubset({0, 1, 2}), f"Unexpected label values: {set(valid)}"


def test_split_non_overlap(train_ds, test_ds):
    train_t = set(int(t) for t in train_ds.valid_t)
    test_t  = set(int(t) for t in test_ds.valid_t)
    assert train_t.isdisjoint(test_t), "Train and test timesteps overlap!"


def test_no_nan_in_x(train_ds):
    for i in range(min(5, len(train_ds))):
        x, _ = train_ds[i]
        assert not x.isnan().any(), f"NaN in x at index {i}"


def test_physics_prior_channel_appended(tmp_path, base_cfg):
    """Dataset with physics_prior_file adds exactly 1 extra channel."""
    import copy

    if not os.path.exists(NPZ_PATH):
        pytest.skip("NPZ data file not present")

    # Build a minimal fake prior NPZ with correct shapes
    fake_prior = np.random.rand(492, 129, 135).astype(np.float32)
    prior_path = str(tmp_path / "physics_prior.npz")
    np.savez_compressed(
        prior_path,
        prior_lead1=fake_prior,
        prior_lead2=fake_prior,
        prior_lead3=fake_prior,
    )

    cfg = copy.deepcopy(base_cfg)
    cfg.physics_prior_file = prior_path
    cfg.in_channels = 32   # was 31, now 32

    ds = DroughtDataset(NPZ_PATH, cfg, "val")
    x, y = ds[0]

    assert x.shape == (32, cfg.seq_len, cfg.spatial_h, cfg.spatial_w), \
        f"Expected (32, {cfg.seq_len}, {cfg.spatial_h}, {cfg.spatial_w}), got {x.shape}"

    # Prior channel (index 31) must be in [0, 1] — it is P(SEV)
    prior_ch = x[31].numpy()
    assert float(prior_ch.min()) >= 0.0, "Prior channel has negative values"
    assert float(prior_ch.max()) <= 1.0, "Prior channel has values > 1"

    # Prior channel must be constant across T (broadcast, not varying per timestep)
    for t in range(cfg.seq_len - 1):
        assert np.allclose(prior_ch[t], prior_ch[t + 1]), \
            f"Prior channel varies across timesteps — should be broadcast constant"
