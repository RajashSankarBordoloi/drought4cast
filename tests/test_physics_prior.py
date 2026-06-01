"""Tests for scripts/compute_physics_prior.py — prior shape, value range, AUC."""
from __future__ import annotations
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

NPZ_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "processed", "preprocessed_data_seq_len_6.npz",
)


@pytest.fixture(scope="module")
def prior_results():
    if not os.path.exists(NPZ_PATH):
        pytest.skip("NPZ data file not present")
    from scripts.compute_physics_prior import fit_physics_prior
    return fit_physics_prior(NPZ_PATH)


@pytest.fixture(scope="module")
def npz_data():
    if not os.path.exists(NPZ_PATH):
        pytest.skip("NPZ data file not present")
    return np.load(NPZ_PATH, allow_pickle=False)


def test_prior_keys(prior_results):
    for lead in [1, 2, 3]:
        assert f"prior_lead{lead}" in prior_results
        assert f"coef_lead{lead}" in prior_results


def test_prior_shapes(prior_results, npz_data):
    T    = npz_data["times_int"].shape[0]   # 492
    H, W = npz_data["mask_refined"].shape   # 129, 135
    N_pix = int(npz_data["mask_refined"].sum())  # 4949
    for lead in [1, 2, 3]:
        prior = prior_results[f"prior_lead{lead}"]
        coef  = prior_results[f"coef_lead{lead}"]
        assert prior.shape == (T, H, W), \
            f"prior_lead{lead}: expected ({T},{H},{W}), got {prior.shape}"
        assert coef.shape == (N_pix, 5), \
            f"coef_lead{lead}: expected ({N_pix},5), got {coef.shape}"


def test_prior_value_range(prior_results, npz_data):
    mask = npz_data["mask_refined"].astype(bool)
    for lead in [1, 2, 3]:
        prior = prior_results[f"prior_lead{lead}"]
        land_vals = prior[:, mask]
        assert float(land_vals.min()) >= 0.0, \
            f"prior_lead{lead} has negative values: {land_vals.min()}"
        assert float(land_vals.max()) <= 1.0, \
            f"prior_lead{lead} values exceed 1.0: {land_vals.max()}"


def test_prior_auc_above_chance(prior_results, npz_data):
    """Training-set AUC across all land pixels must exceed 0.55."""
    from sklearn.metrics import roc_auc_score
    mask      = npz_data["mask_refined"].astype(bool)
    y_class   = npz_data["y"]
    train_idx = npz_data["train_idx"]
    val_start = int(npz_data["val_idx"][0])

    for lead in [1, 2, 3]:
        prior    = prior_results[f"prior_lead{lead}"]
        train_t  = [t for t in train_idx if t + lead < val_start]
        probs, labels = [], []
        for t in train_t:
            probs.append(prior[t][mask])
            labels.append((y_class[t + lead] == 0).astype(int))
        probs_flat  = np.concatenate(probs)
        labels_flat = np.concatenate(labels)
        if labels_flat.sum() == 0:
            pytest.skip(f"No SEV in lead={lead} train — unusual")
        auc = roc_auc_score(labels_flat, probs_flat)
        assert auc > 0.55, \
            f"lead={lead} train AUC {auc:.3f} is at or below chance (0.55)"


def test_ocean_pixels_zero(prior_results, npz_data):
    """Ocean pixels (mask=False) must have prior == 0."""
    mask = npz_data["mask_refined"].astype(bool)
    for lead in [1, 2, 3]:
        prior = prior_results[f"prior_lead{lead}"]
        ocean_vals = prior[:, ~mask]
        assert float(ocean_vals.max()) == 0.0, \
            f"prior_lead{lead} has non-zero ocean pixels: max={ocean_vals.max()}"
