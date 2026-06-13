# training/metrics.py

"""
Classification metrics for 3-class drought severity (SEV=0, MOD=1, ND=2).

All functions operate on:
  logits  : (B, 3, H, W)  raw model output
  targets : (B, H, W)     int64, -1 = ocean/invalid (excluded from all metrics)

CRPSS uses training-set climatological class rates as the reference forecast:
  SEV=0.069, MOD=0.206, ND=0.725
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Dict

IGNORE_INDEX = -1
N_CLASSES    = 3

# Training-set climatological rates (SEV, MOD, ND) — fixed reference for CRPSS
CLIMO_PROBS  = torch.tensor([0.069, 0.206, 0.725], dtype=torch.float32)


def _valid_pixels(logits: torch.Tensor,
                  targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Flatten spatial dims and mask out ignored pixels.
    Returns (probs (V,3), targets (V,)) over valid pixels only.
    """
    B, C, H, W = logits.shape
    probs   = F.softmax(logits, dim=1)                              # (B, 3, H, W)
    probs   = probs.permute(0, 2, 3, 1).reshape(-1, C)             # (B*H*W, 3)
    tgt_flat = targets.reshape(-1)                                  # (B*H*W,)
    valid   = tgt_flat != IGNORE_INDEX
    return probs[valid], tgt_flat[valid]


def _get_preds(probs: torch.Tensor,
               sev_threshold: float | None = None) -> torch.Tensor:
    """
    Argmax predictions with optional SEV override.
    If sev_threshold is set, predict SEV whenever P(SEV) > sev_threshold,
    regardless of argmax result. CRPSS is unaffected (uses raw probs).
    """
    preds = probs.argmax(dim=1)
    if sev_threshold is not None and sev_threshold > 0.0:
        preds = preds.clone()
        preds[probs[:, 0] > sev_threshold] = 0
    return preds


def _confusion_matrix(preds_cls: torch.Tensor,
                      targets: torch.Tensor) -> torch.Tensor:
    """3×3 confusion matrix; rows=true, cols=pred."""
    cm = torch.zeros(N_CLASSES, N_CLASSES, dtype=torch.long, device=targets.device)
    for ti in range(N_CLASSES):
        for pi in range(N_CLASSES):
            cm[ti, pi] = ((targets == ti) & (preds_cls == pi)).sum()
    return cm


def hss(logits: torch.Tensor, targets: torch.Tensor,
        sev_threshold: float | None = None) -> float:
    """
    Heidke Skill Score.
    HSS = (correct − expected_correct) / (N − expected_correct)
    Range: (-inf, 1]. 0 = no skill. 1 = perfect.
    """
    with torch.no_grad():
        probs, tgt = _valid_pixels(logits.detach(), targets)
        if tgt.numel() == 0:
            return float("nan")
        preds = _get_preds(probs, sev_threshold)
        cm    = _confusion_matrix(preds, tgt)
        N     = tgt.numel()
        correct    = cm.diagonal().sum().item()
        row_sums   = cm.sum(dim=1).float()
        col_sums   = cm.sum(dim=0).float()
        exp_correct = (row_sums * col_sums).sum().item() / N
        denom       = N - exp_correct
        return (correct - exp_correct) / denom if denom > 0 else float("nan")


def macro_f1(logits: torch.Tensor, targets: torch.Tensor,
             sev_threshold: float | None = None) -> float:
    """Macro-averaged F1 across all 3 classes."""
    with torch.no_grad():
        probs, tgt = _valid_pixels(logits.detach(), targets)
        if tgt.numel() == 0:
            return float("nan")
        preds = _get_preds(probs, sev_threshold)
        cm    = _confusion_matrix(preds, tgt)
        f1s   = []
        for k in range(N_CLASSES):
            tp = cm[k, k].item()
            fp = cm[:, k].sum().item() - tp
            fn = cm[k, :].sum().item() - tp
            denom = 2 * tp + fp + fn
            f1s.append(2 * tp / denom if denom > 0 else 0.0)
        return sum(f1s) / len(f1s)


def f1_sev(logits: torch.Tensor, targets: torch.Tensor,
           sev_threshold: float | None = None) -> float:
    """F1 for SEV (class 0) — most important minority class."""
    with torch.no_grad():
        probs, tgt = _valid_pixels(logits.detach(), targets)
        if tgt.numel() == 0:
            return float("nan")
        preds = _get_preds(probs, sev_threshold)
        cm    = _confusion_matrix(preds, tgt)
        tp    = cm[0, 0].item()
        fp    = cm[:, 0].sum().item() - tp
        fn    = cm[0, :].sum().item() - tp
        denom = 2 * tp + fp + fn
        return 2 * tp / denom if denom > 0 else 0.0


def recall_sev(logits: torch.Tensor, targets: torch.Tensor,
               sev_threshold: float | None = None) -> float:
    """Recall for SEV (class 0). Captures drought-miss rate."""
    with torch.no_grad():
        probs, tgt = _valid_pixels(logits.detach(), targets)
        if tgt.numel() == 0:
            return float("nan")
        preds    = _get_preds(probs, sev_threshold)
        sev_mask = tgt == 0
        n_sev    = sev_mask.sum().item()
        if n_sev == 0:
            return float("nan")
        tp = ((preds == 0) & sev_mask).sum().item()
        return tp / n_sev


def empirical_class_probs(targets: torch.Tensor,
                          num_classes: int = N_CLASSES) -> torch.Tensor:
    """
    Empirical class rates [SEV, MOD, ND] over valid pixels (ignores IGNORE_INDEX).

    Use to build a CRPSS reference climatology from a given split's targets:
      * train climatology  -> a-priori operational reference (the published default)
      * test  climatology   -> oracle / sensitivity reference (covariate-shift bound)
    Returns a (num_classes,) float tensor; NaN if no valid pixels.
    """
    with torch.no_grad():
        t = targets.reshape(-1)
        t = t[t != IGNORE_INDEX]
        if t.numel() == 0:
            return torch.full((num_classes,), float("nan"))
        return torch.bincount(t, minlength=num_classes).float() / t.numel()


def crpss(logits: torch.Tensor, targets: torch.Tensor,
          climo: torch.Tensor | None = None) -> float:
    """
    Ordinal CRPSS (Continuous Ranked Probability Skill Score).

    CRPS for K-class ordinal classification (per pixel):
        CRPS = sum_{k=0}^{K-2} (CDF_pred(k) - CDF_obs(k))^2
        where CDF_pred(k) = P(Y <= k) = sum_{j=0}^{k} p_j
              CDF_obs(k)  = 1 if y_true <= k, else 0

    CRPSS = 1 - mean(CRPS_model) / mean(CRPS_climo)

    Reference forecast (``climo``): a fixed [K] class-probability vector. Defaults to
    CLIMO_PROBS = training climatology [SEV=0.069, MOD=0.206, ND=0.725] — the published
    operational reference (a-priori available). Pass a different vector (e.g. the test-
    period rates from empirical_class_probs(test_targets)) to score against an alternative
    baseline for sensitivity reporting. Higher is better; 0 = reference; 1 = perfect.
    """
    with torch.no_grad():
        probs, tgt = _valid_pixels(logits.detach(), targets)
        if tgt.numel() == 0:
            return float("nan")

        ref = CLIMO_PROBS if climo is None else torch.as_tensor(climo, dtype=torch.float32)

        # Model CRPS
        model_crps = _ordinal_crps(probs, tgt)

        # Climatology CRPS (same reference probs broadcast for every pixel)
        climo_e = ref.to(tgt.device).unsqueeze(0).expand(tgt.numel(), -1)
        climo_crps_val = _ordinal_crps(climo_e, tgt)

        if climo_crps_val == 0.0:
            return float("nan")
        return 1.0 - model_crps / climo_crps_val


def _ordinal_crps(probs: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Mean ordinal CRPS over V valid pixels.
    probs   : (V, K) float32
    targets : (V,)   int64
    """
    V, K = probs.shape
    loss = torch.zeros(V, device=probs.device)
    for k in range(K - 1):                                 # thresholds 0, 1
        cdf_pred = probs[:, : k + 1].sum(dim=1)            # P(Y <= k)
        cdf_obs  = (targets <= k).float()                  # 1 if y_true <= k
        loss    += (cdf_pred - cdf_obs) ** 2
    return loss.mean().item()


def compute_all_metrics(logits: torch.Tensor,
                        targets: torch.Tensor,
                        sev_threshold: float | None = None) -> Dict[str, float]:
    """
    All classification metrics in one call.
    logits        : (B, 3, H, W)
    targets       : (B, H, W) int64, -1 = ignore
    sev_threshold : if set, predict SEV when P(SEV) > threshold (post-hoc decision boundary).
                    CRPSS is always computed on raw probabilities regardless.
    """
    return {
        "hss":        hss(logits, targets, sev_threshold),
        "macro_f1":   macro_f1(logits, targets, sev_threshold),
        "f1_sev":     f1_sev(logits, targets, sev_threshold),
        "recall_sev": recall_sev(logits, targets, sev_threshold),
        "crpss":      crpss(logits, targets),
    }
