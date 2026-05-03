# utils/threshold_opt.py

"""
Post-hoc SEV decision threshold optimisation.

After temperature-scaled calibration, the default argmax boundary for SEV
sits at P(SEV) > 0.33 (in a 3-class softmax). For a minority class (3-7%
of pixels), this threshold is often too high — many near-boundary SEV pixels
are predicted as MOD.

This module fits a lower P(SEV) threshold on the validation set to maximise
val F1_SEV (balancing precision and recall), then applies it at test time.

Only argmax-based metrics (HSS, F1_sev, recall_sev, macro_F1) are affected.
CRPSS uses raw probability vectors and is unchanged.

Usage:
    from utils.threshold_opt import fit_sev_threshold

    # calibrated_logits: temperature-scaled val logits (B, 3, H, W)
    thr = fit_sev_threshold(calibrated_logits, val_targets)
    # pass thr to compute_all_metrics(logits, targets, sev_threshold=thr)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE_INDEX = -1


def fit_sev_threshold(logits: torch.Tensor,
                      targets: torch.Tensor,
                      t_min: float = 0.03,
                      t_max: float = 0.50,
                      n_steps: int = 150) -> float:
    """
    Grid search P(SEV) threshold in [t_min, t_max] that maximises F1_SEV
    on the provided (val) logits/targets.

    logits  : (B, 3, H, W) — should be temperature-scaled before calling
    targets : (B, H, W) int64, -1 = ignore
    Returns : float threshold
    """
    # Flatten to valid pixels
    B, C, H, W = logits.shape
    probs = F.softmax(logits.detach(), dim=1)
    probs = probs.permute(0, 2, 3, 1).reshape(-1, C)   # (B*H*W, 3)
    tgt   = targets.reshape(-1)                         # (B*H*W,)
    valid = tgt != IGNORE_INDEX
    probs = probs[valid]   # (V, 3)
    tgt   = tgt[valid]     # (V,)

    sev_mask = tgt == 0
    n_sev    = sev_mask.sum().item()
    if n_sev == 0:
        return 1.0 / 3.0   # degenerate: no SEV pixels, return default

    p_sev  = probs[:, 0]   # (V,) — P(SEV) per pixel
    argmax = probs.argmax(dim=1)

    best_thr  = 1.0 / 3.0
    best_f1   = -1.0

    for t in torch.linspace(t_min, t_max, n_steps).tolist():
        # Apply threshold: predict SEV wherever P(SEV) > t
        preds = argmax.clone()
        preds[p_sev > t] = 0

        tp    = ((preds == 0) & sev_mask).sum().item()
        fp    = ((preds == 0) & ~sev_mask).sum().item()
        fn    = ((preds != 0) & sev_mask).sum().item()
        denom = 2 * tp + fp + fn
        f1    = (2 * tp / denom) if denom > 0 else 0.0

        if f1 > best_f1:
            best_f1  = f1
            best_thr = t

    return best_thr
