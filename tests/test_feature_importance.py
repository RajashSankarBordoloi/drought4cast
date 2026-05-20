"""Unit tests for feature_importance helpers."""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest
from unittest.mock import MagicMock


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def dummy_dataset():
    """8 fake samples: x (31, 6, 8, 8), y (8, 8) with valid/ocean mix."""
    xs, ys = [], []
    for i in range(8):
        x = torch.randn(31, 6, 8, 8)
        y = torch.randint(-1, 3, (8, 8))  # -1=ocean, 0/1/2=classes
        y[0, 0] = -1  # ensure at least one ocean pixel
        y[1, 1] = 0   # ensure at least one SEV pixel
        xs.append(x)
        ys.append(y)
    return xs, ys


@pytest.fixture
def dummy_model():
    """Mock model: returns logits (1, 3, H, W) = zeros."""
    model = MagicMock()
    model.return_value = {"logits": torch.zeros(1, 3, 8, 8)}
    return model


# ── preload_dataset ───────────────────────────────────────────────────────────

def test_preload_returns_lists():
    from scripts.feature_importance import preload_dataset

    class FakeDS:
        def __len__(self): return 4
        def __getitem__(self, i):
            return torch.randn(31, 6, 8, 8), torch.zeros(8, 8, dtype=torch.long)

    xs, ys = preload_dataset(FakeDS())
    assert len(xs) == 4
    assert len(ys) == 4
    assert xs[0].shape == (31, 6, 8, 8)
    assert ys[0].shape == (8, 8)


# ── eval_hss ──────────────────────────────────────────────────────────────────

def test_eval_hss_returns_float(dummy_dataset, dummy_model):
    from scripts.feature_importance import eval_hss
    xs, ys = dummy_dataset
    # dummy model returns zeros → softmax → uniform probs → HSS near 0
    score = eval_hss(dummy_model, xs, ys, T=1.0, device="cpu")
    assert isinstance(score, float)
    assert not (score != score)  # not NaN


# ── permuted_hss ──────────────────────────────────────────────────────────────

def test_permuted_channels_differ(dummy_dataset):
    """Permuted xs must differ from originals on the permuted channels."""
    from scripts.feature_importance import _apply_permutation
    xs, _ = dummy_dataset
    channels = [0, 1, 2]
    perm = list(range(len(xs)))[::-1]  # reverse permutation
    xs_perm = _apply_permutation(xs, perm, channels)

    # channels 0-2 should be from the permuted index
    for i, j in enumerate(perm):
        assert torch.allclose(xs_perm[i][channels], xs[j][channels]), \
            f"Sample {i}: permuted channels should come from sample {j}"
        # un-permuted channels should be unchanged
        other = [c for c in range(31) if c not in channels]
        assert torch.allclose(xs_perm[i][other], xs[i][other]), \
            f"Sample {i}: unpermuted channels should be unchanged"


def test_permuted_hss_returns_float(dummy_dataset, dummy_model):
    from scripts.feature_importance import permuted_hss
    xs, ys = dummy_dataset
    score = permuted_hss(dummy_model, xs, ys, T=1.0, device="cpu",
                         channels=[17, 18, 19, 20, 21, 22], n_repeats=2)
    assert isinstance(score, float)
    assert not (score != score)
