# losses/drought_losses.py

"""
Asymmetric class-balanced focal + ordinal loss for 3-class drought classification.

Classes (ordered): 0=SEV (<10% SMP)  <  1=MOD (10-30%)  <  2=ND (>=30%)
Ocean / invalid pixels: target == -1, excluded via ignore_index.

Loss = asymmetric_focal + lambda_ordinal * ordinal

Asymmetric class-balanced focal loss:
    L = w_c * (1 - p_t)^gamma_c * (-log p_t)

    w_c     : per-class weight (inverse-frequency based: SEV=2.0, MOD=1.0, ND=0.3)
    gamma_c : per-class focusing exponent
              SEV: gamma=0.5 — barely down-weight SEV; preserve gradient even when correct
              MOD: gamma=2.0 — standard focal
              ND:  gamma=3.0 — aggressively suppress easy ND (p_ND=0.95 → ~zero gradient)

    Rationale: focal gamma and class weights address orthogonal axes.
    gamma reweights by confidence (hard vs easy within each class).
    w_c reweights by frequency (between classes).
    Combining them is correct — not double-correction.

    Note: symmetric gamma=3.0 was tested and hurt (HSS -0.017, f1_sev -0.073).
    The asymmetric variant avoids that by keeping gamma_SEV=0.5 (strong SEV gradient).

Ordinal loss (cumulative-link):
    For thresholds k in {0, 1}: L_k = (P(y > k) - 1{y_true > k})^2
    SEV->ND penalised on both thresholds; SEV->MOD only on k=0.

Input convention:
    logits  : (B, 3, H, W)  -- raw model output, no softmax/sigmoid
    targets : (B, H, W)     -- int64, values in {0, 1, 2, -1}
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

from config import CRISPConfig

IGNORE_INDEX = -1
N_CLASSES    = 3


def _flatten(logits: torch.Tensor,
             targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Reshape spatial tensors and mask out ignored pixels.

    logits  : (B, 3, H, W) -> (V, 3)
    targets : (B, H, W)    -> (V,)
    where V = number of valid (non-ignored) pixels across the batch.
    """
    B, C, H, W = logits.shape
    # (B, 3, H, W) -> (B, H, W, 3) -> (B*H*W, 3)
    logits  = logits.permute(0, 2, 3, 1).reshape(-1, C)
    targets = targets.reshape(-1)

    valid   = targets != IGNORE_INDEX
    return logits[valid], targets[valid]


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gammas: torch.Tensor,
    class_weights: torch.Tensor,
) -> torch.Tensor:
    """
    Asymmetric class-balanced focal loss over valid (non-ignored) pixels.

    logits        : (B, 3, H, W)
    targets       : (B, H, W) int64, -1 = ignore
    gammas        : (3,) float — per-class focusing exponent [gamma_SEV, gamma_MOD, gamma_ND]
    class_weights : (3,) float — per-class weight            [w_SEV, w_MOD, w_ND]
    """
    logits, targets = _flatten(logits, targets)

    if targets.numel() == 0:
        return logits.sum() * 0.0

    log_p  = F.log_softmax(logits, dim=-1)                        # (V, 3)
    p      = log_p.exp()                                           # (V, 3)

    log_pt = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)     # (V,)
    pt     = p.gather(1,     targets.unsqueeze(1)).squeeze(1)     # (V,)

    gamma_t  = gammas[targets]        # (V,) — per-pixel gamma from target class
    weight_t = class_weights[targets] # (V,) — per-pixel weight from target class

    focal_w = (1.0 - pt) ** gamma_t                               # (V,)
    return (weight_t * focal_w * (-log_pt)).mean()


def ordinal_loss(logits: torch.Tensor,
                 targets: torch.Tensor) -> torch.Tensor:
    """
    Cumulative-link ordinal loss for SEV < MOD < ND ordering.

    For each threshold k in {0, 1}:
        P(y > k) = sum of softmax probs for classes k+1, k+2, ...
        error_k  = (P(y > k) - 1{y_true > k})^2

    SEV->ND is penalised on both thresholds; SEV->MOD only on k=0.

    logits  : (B, 3, H, W)
    targets : (B, H, W) int64, -1 = ignore
    """
    logits, targets = _flatten(logits, targets)

    if targets.numel() == 0:
        return logits.sum() * 0.0

    probs = F.softmax(logits, dim=-1)                  # (V, 3)
    loss  = torch.zeros(targets.shape[0], device=logits.device)

    for k in range(N_CLASSES - 1):                     # k in {0, 1}
        p_above_k = probs[:, k + 1:].sum(dim=-1)       # P(y > k)
        y_above_k = (targets > k).float()              # 1{y_true > k}
        loss = loss + (p_above_k - y_above_k) ** 2

    return loss.mean()


class DroughtLoss(nn.Module):
    """
    Asymmetric class-balanced focal + ordinal loss.

    forward(logits, targets) -> dict:
        "total"   : scalar -- backpropagated
        "focal"   : scalar -- logged separately (detached)
        "ordinal" : scalar -- logged separately (detached)
    """

    def __init__(self, cfg: CRISPConfig):
        super().__init__()
        self.lambda_ordinal = cfg.ordinal_lambda

        # Registered as buffers so they move to GPU with .to(device) / .cuda()
        self.register_buffer(
            "gammas",
            torch.tensor([cfg.focal_gamma_sev, cfg.focal_gamma_mod, cfg.focal_gamma_nd],
                         dtype=torch.float32),
        )
        self.register_buffer(
            "class_weights",
            torch.tensor([cfg.focal_weight_sev, cfg.focal_weight_mod, cfg.focal_weight_nd],
                         dtype=torch.float32),
        )

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        fl = focal_loss(logits, targets, self.gammas, self.class_weights)
        ol = ordinal_loss(logits, targets)
        total = fl + self.lambda_ordinal * ol
        return {
            "total":   total,
            "focal":   fl.detach(),
            "ordinal": ol.detach(),
        }
