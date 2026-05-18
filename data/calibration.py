# utils/temperature_scaling.py

"""
Post-hoc calibration via temperature scaling.

Scalar (single T):
    loss(T) = CrossEntropy(logits / T, targets)
    T < 1 → sharpens (underconfident model); T > 1 → softens (overconfident)

Vector (per-class T = [T_SEV, T_MOD, T_ND]):
    logits_scaled[:, c] = logits[:, c] / T_c
    Fitted via coordinate-descent grid search (2 passes × 3 classes × n_steps).
    Allows different sharpening per class — critical when asymmetric focal loss
    gives each class a different confidence profile.

Usage:
    # Scalar (backward compat)
    T = fit_temperature(model, val_loader, device)
    calibrated_logits = apply_temperature(logits, T)

    # Per-class (recommended)
    T_vec = fit_temperature_vector(model, val_loader, device)
    calibrated_logits = apply_temperature(logits, T_vec)   # [T_SEV, T_MOD, T_ND]
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

IGNORE_INDEX = -1


def _collect_logits(model: torch.nn.Module,
                    loader: DataLoader,
                    device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Run val set and collect all logits + targets (CPU, no grad)."""
    model.eval()
    all_logits, all_targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            out = model(x)
            all_logits.append(out["logits"].cpu())
            all_targets.append(y.cpu())
    return torch.cat(all_logits, dim=0), torch.cat(all_targets, dim=0)


def _flatten_valid(logits: torch.Tensor,
                   targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(N,3,H,W),(N,H,W) → (V,3),(V,) keeping only valid land pixels."""
    B, C, H, W = logits.shape
    lf = logits.permute(0, 2, 3, 1).reshape(-1, C)
    tf = targets.reshape(-1)
    valid = tf != IGNORE_INDEX
    return lf[valid], tf[valid]


def _nll(logits_flat: torch.Tensor, targets_flat: torch.Tensor) -> float:
    return F.cross_entropy(logits_flat, targets_flat).item()


def fit_temperature(model: torch.nn.Module,
                    val_loader: DataLoader,
                    device: torch.device,
                    T_min: float = 0.05,
                    T_max: float = 5.0,
                    n_steps: int = 200) -> float:
    """
    Scalar temperature: grid search T over [T_min, T_max].
    Returns the T that minimises val NLL.
    """
    logits, targets = _collect_logits(model, val_loader, device)
    lf, tf = _flatten_valid(logits, targets)

    best_T, best_nll = 1.0, float("inf")
    for T in torch.linspace(T_min, T_max, n_steps).tolist():
        nll = _nll(lf / T, tf)
        if nll < best_nll:
            best_nll, best_T = nll, T
    return best_T


def fit_temperature_vector(model: torch.nn.Module,
                           val_loader: DataLoader,
                           device: torch.device,
                           T_min: float = 0.05,
                           T_max: float = 5.0,
                           n_steps: int = 200) -> list[float]:
    """
    Per-class temperature vector [T_SEV, T_MOD, T_ND].

    Coordinate-descent grid search: 2 passes × 3 classes × n_steps = 1200 NLL evaluations.
    Each pass fits T_c while holding the other two fixed at their current best values.
    Minimises overall val NLL (not per-class NLL) to preserve inter-class competition.

    Returns list of 3 floats [T_SEV, T_MOD, T_ND].
    """
    logits, targets = _collect_logits(model, val_loader, device)
    lf, tf = _flatten_valid(logits, targets)   # (V, 3), (V,)

    T_vec = [1.0, 1.0, 1.0]
    Ts    = torch.linspace(T_min, T_max, n_steps).tolist()

    for _ in range(2):                           # 2 coordinate-descent passes
        for c in range(3):
            best_T, best_nll = T_vec[c], float("inf")
            for T in Ts:
                T_vec[c] = T
                scale = torch.tensor(T_vec, dtype=lf.dtype).unsqueeze(0)   # (1, 3)
                nll   = _nll(lf / scale, tf)
                if nll < best_nll:
                    best_nll, best_T = nll, T
            T_vec[c] = best_T

    return T_vec


def apply_temperature(logits: torch.Tensor, T) -> torch.Tensor:
    """
    Apply temperature scaling to logits.
    T: float  → uniform scalar scaling (all classes same).
    T: list/tensor of 3  → per-class [T_SEV, T_MOD, T_ND].
    Handles both (B, 3, H, W) and (V, 3) logit shapes.
    """
    if isinstance(T, (int, float)):
        return logits / T
    T_t = torch.as_tensor(T, dtype=logits.dtype, device=logits.device)   # (3,)
    if logits.dim() == 4:                          # (B, 3, H, W)
        return logits / T_t.view(1, 3, 1, 1)
    return logits / T_t.view(1, 3)                 # (V, 3)
