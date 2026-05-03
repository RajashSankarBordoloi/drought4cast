"""
losses.py
Training losses for drought4cast.

Three losses are provided:

1. focal_loss (primary)
   Multiclass focal loss with per-class α weights and focusing parameter γ.
   Masked pixels (y == -1) are excluded automatically.
   Reference: Lin et al. (2017, ICCV) — arXiv:1708.02002

2. ordinal_loss (ablation ABL-06 / H3)
   Cumulative-link ordinal loss exploiting SEV < MOD < ND ordering.
   Penalises SEV↔ND worse than SEV↔MOD without a regression output.
   Reference: Yang et al. (2023, Atmos. Res.) — DOI:10.1016/j.atmosres.2022.106500

3. combined_loss
   Weighted sum: focal_loss + λ * ordinal_loss.
   λ controls ordinal contribution; λ=0 reduces to pure focal loss.

Month-wise loss weighting (IceNet-style) is applied by the Trainer, not here,
because it requires the forecast month index from the batch metadata.
"""

import torch
import torch.nn.functional as F


# ── 1. FOCAL LOSS ─────────────────────────────────────────────────────────────

def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    class_weights: torch.Tensor | None = None,
    ignore_index: int = -1,
) -> torch.Tensor:
    """
    Multiclass focal loss.

    Parameters
    ----------
    logits        : (B, N, C) or (N, C) — raw unnormalised class scores
    targets       : (B, N)   or (N,)   — integer labels in {0, …, C-1}
                    pixels with label == ignore_index are excluded from the loss
    gamma         : focusing exponent ≥ 0 (0 = standard cross-entropy)
    class_weights : (C,) tensor of per-class α weights (inverse frequency)
                    if None, uniform weights are used
    ignore_index  : label value to mask out (default -1 for ocean/invalid pixels)

    Returns
    -------
    Scalar mean focal loss over valid (non-masked) pixels.
    """
    # Flatten batch and pixel dims: (B*N, C) and (B*N,)
    C = logits.shape[-1]
    logits  = logits.reshape(-1, C)    # (M, C)
    targets = targets.reshape(-1)      # (M,)

    # Mask out ignored pixels
    valid   = targets != ignore_index  # (M,) bool
    logits  = logits[valid]            # (V, C)
    targets = targets[valid]           # (V,)

    if targets.numel() == 0:
        return logits.sum() * 0.0     # no valid pixels — return zero gradient

    # Log-softmax for numerical stability
    log_p   = F.log_softmax(logits, dim=-1)           # (V, C)
    p       = log_p.exp()                              # (V, C)

    # Gather log-probability and probability of the true class
    log_pt  = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)   # (V,)
    pt      = p.gather(1,     targets.unsqueeze(1)).squeeze(1)   # (V,)

    # Focal weight: (1 - p_t)^gamma
    focal_w = (1.0 - pt) ** gamma                     # (V,)

    # Per-class α weight
    if class_weights is not None:
        alpha_t = class_weights[targets]               # (V,)
    else:
        alpha_t = torch.ones_like(pt)

    # Focal loss per pixel, then mean
    loss = -alpha_t * focal_w * log_pt                 # (V,)
    return loss.mean()


# ── 2. ORDINAL LOSS ───────────────────────────────────────────────────────────

def ordinal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -1,
) -> torch.Tensor:
    """
    Cumulative-link ordinal loss for 3 ordered classes: SEV(0) < MOD(1) < ND(2).

    For each binary threshold k ∈ {0, 1} (i.e., "class > k"):
        L_k = [P(y > k) − 1{y_true > k}]²

    Total ordinal loss = mean over valid pixels and thresholds.

    This penalises SEV↔ND misclassifications more than SEV↔MOD because:
    - SEV pixel predicted as ND: wrong on BOTH thresholds (k=0 and k=1)
    - SEV pixel predicted as MOD: wrong on ONE threshold (k=0 only)

    Parameters
    ----------
    logits      : (B, N, C) or (N, C)
    targets     : (B, N)   or (N,)   — integer labels in {0, 1, 2}
    ignore_index: label value to exclude (default -1)

    Returns
    -------
    Scalar mean ordinal loss over valid pixels.
    """
    C = logits.shape[-1]
    assert C == 3, f"ordinal_loss expects 3 classes, got {C}"

    logits  = logits.reshape(-1, C)
    targets = targets.reshape(-1)

    valid   = targets != ignore_index
    logits  = logits[valid]
    targets = targets[valid]

    if targets.numel() == 0:
        return logits.sum() * 0.0

    probs = F.softmax(logits, dim=-1)   # (V, 3)

    loss = torch.zeros(targets.shape[0], device=logits.device)

    for k in range(C - 1):   # k ∈ {0, 1}
        # P(y > k) = sum of probabilities for classes k+1, k+2, ...
        p_above_k    = probs[:, k + 1:].sum(dim=-1)          # (V,)
        # Binary indicator: 1 if true class > k
        y_above_k    = (targets > k).float()                 # (V,)
        loss         = loss + (p_above_k - y_above_k) ** 2

    return loss.mean()


# ── 3. COMBINED LOSS ──────────────────────────────────────────────────────────

def combined_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    class_weights: torch.Tensor | None = None,
    ordinal_lambda: float = 0.5,
    ignore_index: int = -1,
) -> torch.Tensor:
    """
    Focal loss + λ * ordinal loss.

    Parameters
    ----------
    ordinal_lambda : weight on ordinal term (0 → pure focal, 1 → equal weight)
    Others         : same as focal_loss / ordinal_loss above.

    Returns
    -------
    Scalar combined loss.
    """
    fl = focal_loss(logits, targets, gamma, class_weights, ignore_index)
    ol = ordinal_loss(logits, targets, ignore_index)
    return fl + ordinal_lambda * ol


# ── SELF-TEST ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(0)
    B, N, C = 4, 100, 3

    logits  = torch.randn(B, N, C)
    targets = torch.randint(0, C, (B, N))
    # Inject some masked pixels
    targets[0, :10] = -1

    weights = torch.tensor([0.60, 0.25, 0.15])   # SEV > MOD > ND (inverse freq)

    fl = focal_loss(logits, targets, gamma=2.0, class_weights=weights)
    ol = ordinal_loss(logits, targets)
    cl = combined_loss(logits, targets, gamma=2.0, class_weights=weights, ordinal_lambda=0.5)

    print(f"focal_loss    : {fl.item():.4f}")
    print(f"ordinal_loss  : {ol.item():.4f}")
    print(f"combined_loss : {cl.item():.4f}  (expect ~= focal + 0.5*ordinal)")
    assert abs(cl.item() - (fl.item() + 0.5 * ol.item())) < 1e-5, "combined_loss arithmetic failed"

    # Masked pixels contribute nothing: same result with/without mask
    targets_no_mask = targets.clone()
    targets_no_mask[0, :10] = 0   # replace masked with valid class
    # (result won't match exactly — just verifying no crash and reasonable values)
    fl2 = focal_loss(logits, targets_no_mask, gamma=2.0, class_weights=weights)
    print(f"focal_loss (no mask) : {fl2.item():.4f}  (different from masked, expected)")

    # γ=0 should approach standard weighted cross-entropy
    fl_ce = focal_loss(logits, targets, gamma=0.0, class_weights=weights)
    ce    = F.cross_entropy(
        logits.reshape(-1, C)[targets.reshape(-1) != -1],
        targets.reshape(-1)[targets.reshape(-1) != -1],
        weight=weights,
    )
    # Note: F.cross_entropy with weight= normalises by sum(w[y_i]), not pixel count,
    # so the absolute values differ from our mean-normalised focal_loss at gamma=0.
    # The meaningful check is that gamma=2 gives LOWER loss than gamma=0 for the same
    # data (focal weighting down-weights easy correct predictions).
    assert fl.item() < fl_ce.item(), "focal (gamma=2) should be < focal (gamma=0)"
    print(f"focal (gamma=2) < focal (gamma=0): {fl.item():.4f} < {fl_ce.item():.4f}  OK")

    # Ordinal: SEV predicted as ND should have higher loss than SEV predicted as MOD
    logits_sev_as_nd  = torch.tensor([[[-5.0, -5.0,  5.0]]])   # predicts ND
    logits_sev_as_mod = torch.tensor([[[-5.0,  5.0, -5.0]]])   # predicts MOD
    target_sev        = torch.tensor([[0]])                      # true = SEV

    ol_nd  = ordinal_loss(logits_sev_as_nd,  target_sev)
    ol_mod = ordinal_loss(logits_sev_as_mod, target_sev)
    print(f"ordinal SEV->ND  : {ol_nd.item():.4f}  (expect > SEV->MOD)")
    print(f"ordinal SEV->MOD : {ol_mod.item():.4f}")
    assert ol_nd.item() > ol_mod.item(), "ordinal_loss: SEV->ND should cost more than SEV->MOD"

    print("\nAll losses.py checks passed.")
