"""
metrics.py
Evaluation metrics for drought4cast (3-class SMP classification).

Classes: 0=SEV (<10%), 1=MOD (10-30%), 2=ND (>=30%)
Masked pixels (y == -1) are excluded from all computations.

Two public functions:
    compute_metrics(preds, targets)
        Takes integer class predictions. Returns the full metric dict used
        during training (macro-F1, per-class F1, HSS, etc.).

    compute_probabilistic_metrics(probs, targets, clim_sev_rate)
        Takes softmax probability tensors. Returns ECE, BSS, CRPSS.
        Called after ensemble / temperature scaling, not during training.

All inputs may be CPU or CUDA tensors; outputs are plain Python floats.
"""

import torch
import numpy as np


# ── CONSTANTS ────────────────────────────────────────────────────────────────

N_CLASSES    = 3
SEV, MOD, ND = 0, 1, 2
IGNORE_IDX   = -1


# ── HELPERS ──────────────────────────────────────────────────────────────────

def _flatten_and_mask(preds: torch.Tensor, targets: torch.Tensor):
    """
    Flatten (B, N) or (N,) tensors to 1-D and remove masked pixels.
    Returns (preds_valid, targets_valid) as CPU int64 tensors.
    """
    p = preds.reshape(-1).cpu()
    t = targets.reshape(-1).cpu()
    valid = t != IGNORE_IDX
    return p[valid], t[valid]


def _confusion_matrix(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Return (N_CLASSES, N_CLASSES) confusion matrix (int64, CPU).
    cm[true_class, pred_class]
    Masked pixels already removed before calling.
    """
    cm = torch.zeros(N_CLASSES, N_CLASSES, dtype=torch.int64)
    for true_c in range(N_CLASSES):
        for pred_c in range(N_CLASSES):
            cm[true_c, pred_c] = ((targets == true_c) & (preds == pred_c)).sum()
    return cm


# ── PRIMARY FUNCTION ─────────────────────────────────────────────────────────

def compute_metrics(
    preds:   torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, float]:
    """
    Compute all deterministic evaluation metrics.

    Parameters
    ----------
    preds   : integer class predictions  (B, N) or (N,), values in {0, 1, 2}
    targets : integer true labels        (B, N) or (N,), values in {-1, 0, 1, 2}
              -1 = masked/invalid pixel, excluded from all metrics

    Returns
    -------
    dict with keys:
        macro_f1, f1_sev, f1_mod, f1_nd,
        recall_sev, precision_sev,
        accuracy, kappa,
        hss, ets_sev, csi_sev, pss_sev
    All values are floats in [0, 1] (or [-1, 1] for pss/kappa).
    Returns NaN for a metric if it is undefined (e.g. ETS denominator = 0).
    """
    preds, targets = _flatten_and_mask(preds, targets)
    N = targets.numel()
    if N == 0:
        nan = float("nan")
        return {k: nan for k in [
            "macro_f1", "f1_sev", "f1_mod", "f1_nd",
            "recall_sev", "precision_sev", "accuracy", "kappa",
            "hss", "ets_sev", "csi_sev", "pss_sev",
        ]}

    cm = _confusion_matrix(preds, targets)   # (3, 3), cm[true, pred]

    # ── Per-class F1, Recall, Precision ──────────────────────────────────────
    f1   = []
    rec  = []
    prec = []
    for c in range(N_CLASSES):
        tp = cm[c, c].item()
        fp = cm[:, c].sum().item() - tp   # predicted c, true != c
        fn = cm[c, :].sum().item() - tp   # true c, predicted != c
        # r  = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        # p  = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        # f  = (2 * r * p / (r + p)) if (r + p) > 0 else float("nan")
        r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f  = (2 * r * p / (r + p)) if (r + p) > 0 else 0.0
        rec.append(r);  prec.append(p);  f1.append(f)

    # macro_f1 = float(np.nanmean(f1))
    macro_f1 = float(np.mean(f1))

    # ── Accuracy ─────────────────────────────────────────────────────────────
    correct  = cm.diagonal().sum().item()
    accuracy = correct / N

    # ── Cohen's Kappa ─────────────────────────────────────────────────────────
    # kappa = (P_observed - P_expected) / (1 - P_expected)
    # P_expected = sum_c (row_c * col_c) / N^2
    row_sums = cm.sum(dim=1).float()   # (3,) — true class counts
    col_sums = cm.sum(dim=0).float()   # (3,) — predicted class counts
    p_exp    = (row_sums * col_sums).sum().item() / (N * N)
    p_obs    = accuracy
    kappa    = (p_obs - p_exp) / (1.0 - p_exp) if (1.0 - p_exp) > 0 else float("nan")

    # ── Heidke Skill Score (HSS) — multiclass ────────────────────────────────
    # HSS = (Correct - Expected_correct) / (N - Expected_correct)
    # Expected_correct = sum_c (row_c * col_c) / N
    exp_correct = (row_sums * col_sums).sum().item() / N
    hss_denom   = N - exp_correct
    hss         = (correct - exp_correct) / hss_denom if hss_denom > 0 else float("nan")

    # ── SEV binary metrics (SEV=0 vs rest) ───────────────────────────────────
    # From the confusion matrix: SEV row and column
    tp_sev = cm[SEV, SEV].item()
    fp_sev = cm[:, SEV].sum().item() - tp_sev   # predicted SEV, not true SEV
    fn_sev = cm[SEV, :].sum().item() - tp_sev   # true SEV, predicted non-SEV
    tn_sev = N - tp_sev - fp_sev - fn_sev

    # ETS (Equitable Threat Score)
    # a_r = (TP+FP)*(TP+FN)/N   (expected hits by random forecast)
    # ETS = (TP - a_r) / (TP + FP + FN - a_r)
    a_r      = (tp_sev + fp_sev) * (tp_sev + fn_sev) / N
    ets_denom = tp_sev + fp_sev + fn_sev - a_r
    ets_sev  = (tp_sev - a_r) / ets_denom if ets_denom != 0 else float("nan")

    # CSI (Critical Success Index) = TP / (TP + FP + FN)
    csi_denom = tp_sev + fp_sev + fn_sev
    csi_sev   = tp_sev / csi_denom if csi_denom > 0 else float("nan")

    # PSS (Peirce Skill Score) = Hit Rate - False Alarm Rate
    # = TP/(TP+FN) - FP/(FP+TN)
    hr   = tp_sev / (tp_sev + fn_sev) if (tp_sev + fn_sev) > 0 else float("nan")
    far  = fp_sev / (fp_sev + tn_sev) if (fp_sev + tn_sev) > 0 else float("nan")
    pss_sev = (hr - far) if not (np.isnan(hr) or np.isnan(far)) else float("nan")

    return {
        # Primary
        "macro_f1":      macro_f1,
        # Per-class F1
        "f1_sev":        f1[SEV],
        "f1_mod":        f1[MOD],
        "f1_nd":         f1[ND],
        # SEV binary
        "recall_sev":    rec[SEV],
        "precision_sev": prec[SEV],
        # Overall
        "accuracy":      accuracy,
        "kappa":         kappa,
        # Meteorological skill scores
        "hss":           hss,
        "ets_sev":       ets_sev,
        "csi_sev":       csi_sev,
        "pss_sev":       pss_sev,
    }


# ── PROBABILISTIC METRICS ────────────────────────────────────────────────────

def compute_probabilistic_metrics(
    probs:      torch.Tensor,
    targets:    torch.Tensor,
    clim_probs: torch.Tensor,
    n_bins:     int = 10,
) -> dict[str, float]:
    """
    Probabilistic metrics for the SEV class.
    Call after ensemble averaging / temperature scaling.

    Parameters
    ----------
    probs       : (B, N, 3) or (N, 3) -- softmax probabilities
    targets     : (B, N)   or (N,)   -- integer labels {-1, 0, 1, 2}
    clim_probs  : (3,) tensor of training-period class prevalences [P(SEV), P(MOD), P(ND)].
                  Used as the climatological reference forecast for BSS and CRPSS.
                  Obtain from compute_class_weights() output or preprocess.py counts.
    n_bins      : number of bins for ECE computation (default 10)

    Returns
    -------
    dict with keys: ece_sev, bss_sev, crpss
    """
    # Flatten and mask
    C        = probs.shape[-1]
    probs    = probs.reshape(-1, C).cpu().float()
    targets  = targets.reshape(-1).cpu()
    valid    = targets != IGNORE_IDX
    probs    = probs[valid]
    targets  = targets[valid]
    N        = targets.numel()

    if N == 0:
        return {"ece_sev": float("nan"), "bss_sev": float("nan"), "crpss": float("nan")}

    clim_probs    = clim_probs.cpu().float()
    clim_sev_rate = clim_probs[SEV].item()

    p_sev     = probs[:, SEV]                        # (N,)
    y_sev_bin = (targets == SEV).float()             # binary indicator

    # ── ECE for SEV class ─────────────────────────────────────────────────────
    # Bin P(SEV) into n_bins equal-width bins; measure |mean_conf - mean_acc| per bin
    bin_edges = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi   = bin_edges[i].item(), bin_edges[i + 1].item()
        # Last bin uses <= to include P(SEV)=1.0 exactly
        in_bin   = (p_sev >= lo) & (p_sev <= hi) if i == n_bins - 1 else (p_sev >= lo) & (p_sev < hi)
        if in_bin.sum() == 0:
            continue
        conf     = p_sev[in_bin].mean().item()
        acc      = y_sev_bin[in_bin].mean().item()
        ece     += (in_bin.sum().item() / N) * abs(conf - acc)

    # ── BSS for SEV class ─────────────────────────────────────────────────────
    # BS      = mean((P(SEV) - y_sev_binary)^2)
    # BS_clim = clim_sev_rate * (1 - clim_sev_rate)   [Brier score of climatology]
    # BSS     = 1 - BS / BS_clim
    bs       = ((p_sev - y_sev_bin) ** 2).mean().item()
    bs_clim  = clim_sev_rate * (1.0 - clim_sev_rate)
    bss_sev  = (1.0 - bs / bs_clim) if bs_clim > 0 else float("nan")

    # ── CRPSS (Continuous Ranked Probability Skill Score) ────────────────────
    # For ordinal 3-class output, CRPS is the mean squared error of the
    # cumulative predicted probability vs cumulative empirical distribution.
    # CRPS(f, y) = sum_{k=0}^{K-2} [F_k - 1{y <= k}]^2   (K=3, 2 thresholds)
    # CRPS_clim  = CRPS of the climatological forecast (training-period class probs).
    # CRPSS      = 1 - mean(CRPS) / mean(CRPS_clim)
    # Reference: Gneiting & Raftery (2007); Wilks (2011)
    # Cumulative: F_0 = P(y<=0), F_1 = P(y<=1)
    cum_pred  = probs.cumsum(dim=-1)[:, :2]          # (N, 2) — F_k = P(Y<=k), k in {0,1}
    cum_clim  = clim_probs.cumsum(dim=-1)[:2]        # (2,)
    # Cumulative observed: 1{y <= k} for k in {0, 1}  (Heaviside step at each threshold)
    y_leq     = torch.stack([(targets <= k).float() for k in range(N_CLASSES - 1)], dim=1)
    # (N, 2): y_leq[:, k] = 1 if true class <= k

    crps_pred  = ((cum_pred - y_leq) ** 2).sum(dim=1).mean().item()
    crps_clim  = ((cum_clim.unsqueeze(0) - y_leq) ** 2).sum(dim=1).mean().item()
    crpss      = (1.0 - crps_pred / crps_clim) if crps_clim > 0 else float("nan")

    return {
        "ece_sev": ece,
        "bss_sev": bss_sev,
        "crpss":   crpss,
    }


# ── SELF-TEST ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(42)

    # ── 1. Perfect predictions ────────────────────────────────────────────────
    print("1. Perfect predictions")
    targets = torch.tensor([0, 0, 1, 1, 2, 2, 2, 2])
    preds   = targets.clone()
    m       = compute_metrics(preds, targets)
    assert m["macro_f1"] == 1.0,  f"macro_f1={m['macro_f1']}"
    assert m["accuracy"] == 1.0,  f"accuracy={m['accuracy']}"
    assert m["kappa"]    == 1.0,  f"kappa={m['kappa']}"
    assert m["hss"]      == 1.0,  f"hss={m['hss']}"
    assert m["ets_sev"]  == 1.0,  f"ets_sev={m['ets_sev']}"
    assert m["recall_sev"] == 1.0, f"recall_sev={m['recall_sev']}"
    print("   All perfect: OK")

    # ── 2. Masked pixels ignored ──────────────────────────────────────────────
    print("2. Masked pixels ignored")
    targets_m = torch.tensor([-1, -1, 0, 1, 2, 2])
    preds_m   = torch.tensor([ 0,  1, 0, 1, 2, 2])
    m_masked  = compute_metrics(preds_m, targets_m)
    m_clean   = compute_metrics(
        torch.tensor([0, 1, 2, 2]),
        torch.tensor([0, 1, 2, 2]),
    )
    assert abs(m_masked["accuracy"] - m_clean["accuracy"]) < 1e-6, "mask not applied"
    print("   Masked pixels excluded: OK")

    # ── 3. SEV recall=0 and ETS behaviour ────────────────────────────────────
    print("3. SEV recall checks")
    # 3a. All SEV missed with no SEV predicted (FP=0): ETS=0 (no skill, not negative)
    targets = torch.tensor([0, 0, 0, 1, 2, 2, 2, 2])
    preds   = torch.tensor([2, 2, 2, 1, 2, 2, 2, 2])   # all SEV->ND, FP=0
    m       = compute_metrics(preds, targets)
    assert m["recall_sev"] == 0.0,  f"recall_sev={m['recall_sev']}"
    assert m["ets_sev"]    == 0.0,  f"ets_sev should be 0 when FP=0: {m['ets_sev']}"
    print(f"   recall_sev=0, FP=0 -> ets_sev=0.0: OK")
    # 3b. All SEV wrongly predicted (many FP, TP=0): ETS < 0
    targets2 = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2])   # no true SEV
    preds2   = torch.tensor([0, 0, 0, 0, 2, 2, 2, 2])   # 4 false-alarm SEV
    m2       = compute_metrics(preds2, targets2)
    # ets_sev is nan here (no true SEV, so FN=0, TP=0; a_r=0, denom=FP=4; ets=-a_r/4=0 too)
    # Best case for negative ETS: true SEV exists but model produces many false alarms
    targets3 = torch.tensor([0, 1, 2, 2, 2, 2, 2, 2])   # 1 true SEV
    preds3   = torch.tensor([2, 0, 0, 0, 0, 0, 2, 2])   # 1 miss + 4 false alarms
    m3       = compute_metrics(preds3, targets3)
    assert m3["ets_sev"] < 0.0, f"ets_sev with many FP should be <0: {m3['ets_sev']}"
    print(f"   Many FP, TP=0 -> ets_sev={m3['ets_sev']:.3f} (<0): OK")

    # ── 4. HSS: random predictions should give ~0 ─────────────────────────────
    print("4. Random predictions -> HSS near 0")
    torch.manual_seed(7)
    N       = 10000
    targets = torch.zeros(N, dtype=torch.long)
    # Class frequencies roughly matching train: SEV=7%, MOD=21%, ND=72%
    targets[:700]         = 0
    targets[700:2800]     = 1
    targets[2800:]        = 2
    preds   = torch.randint(0, 3, (N,))
    m       = compute_metrics(preds, targets)
    assert abs(m["hss"]) < 0.05, f"HSS for random predictions={m['hss']:.3f}, expected ~0"
    print(f"   HSS={m['hss']:.4f} (random, expect ~0): OK")

    # ── 5. Ordinal check: PSS is higher for SEV->MOD than SEV->ND ─────────────
    print("5. PSS better when SEV mis-predicted as MOD vs ND")
    tgt = torch.tensor([0] * 20 + [2] * 80)
    # Model A: all SEV predicted as MOD (less severe error)
    pred_a = torch.tensor([1] * 20 + [2] * 80)
    # Model B: all SEV predicted as ND (more severe error — same PSS since
    # PSS is purely hit-rate based, but ETS should be the same too)
    # Actually PSS = HR - FAR. For both A and B: HR=0 (no SEV detected).
    # The discrimination comes from ETS: ETS penalises differently based on
    # total predicted positives. Let's just verify PSS=0 when no SEV detected.
    m_a = compute_metrics(pred_a, tgt)
    assert m_a["recall_sev"] == 0.0
    assert abs(m_a["pss_sev"]) < 1e-9, f"pss_sev should be 0 when no SEV predicted: {m_a['pss_sev']}"
    print(f"   recall_sev=0, pss_sev=0 when no SEV predicted: OK")

    # ── 6. Full metric display ────────────────────────────────────────────────
    print("\n6. Realistic imbalanced example")
    torch.manual_seed(1)
    N       = 5000
    targets = torch.zeros(N, dtype=torch.long)
    targets[:350]          = 0    # 7% SEV
    targets[350:1400]      = 1    # 21% MOD
    targets[1400:]         = 2    # 72% ND
    # Decent model: mostly right but misses some SEV
    preds   = targets.clone()
    preds[:200] = 1               # 200 SEV -> MOD (false negatives)
    preds[200:250] = 2            # 50 SEV -> ND
    preds[350:400] = 0            # 50 MOD -> SEV (false positives)
    m       = compute_metrics(preds, targets)
    print(f"   macro_f1     : {m['macro_f1']:.4f}")
    print(f"   f1_sev       : {m['f1_sev']:.4f}")
    print(f"   recall_sev   : {m['recall_sev']:.4f}")
    print(f"   precision_sev: {m['precision_sev']:.4f}")
    print(f"   accuracy     : {m['accuracy']:.4f}")
    print(f"   kappa        : {m['kappa']:.4f}")
    print(f"   hss          : {m['hss']:.4f}")
    print(f"   ets_sev      : {m['ets_sev']:.4f}")
    print(f"   csi_sev      : {m['csi_sev']:.4f}")
    print(f"   pss_sev      : {m['pss_sev']:.4f}")

    # ── 7. Probabilistic metrics ──────────────────────────────────────────────
    print("\n7. Probabilistic metrics (perfect calibration)")
    N       = 2000
    y_true  = torch.zeros(N, dtype=torch.long)
    y_true[:60]   = 0    # 3% SEV (val-like rate)
    y_true[60:280] = 1
    y_true[280:]  = 2
    # Perfect probabilistic forecast
    probs_perfect       = torch.zeros(N, 3)
    probs_perfect[:60, 0]   = 1.0
    probs_perfect[60:280, 1] = 1.0
    probs_perfect[280:, 2]  = 1.0
    # clim_probs: [SEV, MOD, ND] training-period prevalences
    clim = torch.tensor([0.069, 0.222, 0.709])
    pm = compute_probabilistic_metrics(probs_perfect, y_true, clim_probs=clim)
    print(f"   ECE (perfect) : {pm['ece_sev']:.4f}  (expect 0.000)")
    print(f"   BSS (perfect) : {pm['bss_sev']:.4f}  (expect 1.000)")
    print(f"   CRPSS(perfect): {pm['crpss']:.4f}   (expect 1.000)")
    assert pm["ece_sev"] < 1e-6, f"ECE not 0 for perfect forecast: {pm['ece_sev']}"
    assert abs(pm["bss_sev"] - 1.0) < 1e-4, f"BSS not 1 for perfect: {pm['bss_sev']}"
    assert abs(pm["crpss"]   - 1.0) < 1e-4, f"CRPSS not 1 for perfect: {pm['crpss']}"
    print("   All probabilistic checks: OK")

    print("\nAll metrics.py checks passed.")
