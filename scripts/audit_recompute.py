# scripts/audit_recompute.py
"""Recompute H-tier (ENS-cal) metrics from the deployed prediction npz — SSOT.

Reads predictions_mamba_dual_lead{L}.npz (calibrated 5-seed ensemble probs) and
feeds them through scripts.eval_ensemble_5seed.metrics_from_probs — the identical
function that produced the published headline numbers.

NOTE: NPZ paths are relative to the repo root; run from there (or with the repo
root as cwd) so np.load finds predictions_mamba_dual_lead{1,2,3}.npz.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.eval_ensemble_5seed import metrics_from_probs  # noqa: E402

NPZ = "predictions_mamba_dual_lead{}.npz"
UNCERTAINTY_NPZ = "experiments/ensemble_uncertainty_lead{}.npz"

def _load(lead: int) -> tuple[torch.Tensor, torch.Tensor]:
    d = np.load(NPZ.format(lead), allow_pickle=True)
    probs = np.stack([d["probs_sev"], d["probs_mod"], d["probs_nd"]], axis=1)  # (T,3,H,W)
    tc = d["true_class"].astype(np.int64)                                      # (T,H,W)
    tc[:, ~d["mask"]] = -1                                                     # ocean -> ignore
    return torch.from_numpy(probs).float(), torch.from_numpy(tc)

def recompute_h_tier(lead: int) -> dict:
    """Returns {hss, crpss, auc, f1sev} from the deployed npz."""
    probs, targets = _load(lead)
    return metrics_from_probs(probs, targets)

def recompute_psev_std(lead: int) -> float:
    """V-tier: mean ensemble std(P(SEV)) over land pixels, from
    experiments/ensemble_uncertainty_lead{L}.npz (std_psev masked to land)."""
    d = np.load(UNCERTAINTY_NPZ.format(lead), allow_pickle=True)
    return float(d["std_psev"][:, d["mask"]].mean())

if __name__ == "__main__":
    for L in (1, 2, 3):
        print(f"L{L}: {recompute_h_tier(L)}  psev_std={recompute_psev_std(L):.5f}")
