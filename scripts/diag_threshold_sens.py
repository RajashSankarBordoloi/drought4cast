#!/usr/bin/env python3
"""
Diagnostic 3: SEV label threshold sensitivity.

Sweeps the SEV threshold from SMP < 0.03 to SMP < 0.17 in 0.01 steps.
For each threshold, relabels the test targets and recomputes HSS + F1-SEV
against the FIXED existing model predictions (no retraining).

Baseline (SMP < 0.10) is highlighted. The 1/29 ≈ 0.034 and 2/29 ≈ 0.069
training-natural boundaries are annotated.

Outputs:
  experiments/diag_threshold_sens.json
  experiments/diag_threshold_sens.png
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_TMPL = os.path.join(ROOT, "predictions_v3_temporal_lead{lead}.npz")
DATA_PATH = os.path.join(ROOT, "data/processed/preprocessed_data_seq_len_6.npz")
OUT_JSON  = os.path.join(ROOT, "experiments/diag_threshold_sens.json")
OUT_PNG   = os.path.join(ROOT, "experiments/diag_threshold_sens.png")

THRESHOLDS = np.arange(0.03, 0.18, 0.01).round(3)   # [0.03, 0.04, ..., 0.17]
CURRENT_THR = 0.10                                    # the threshold used to create the NPZ


def _hss_numpy(pred_cls, true_cls, mask):
    valid = mask & (true_cls >= 0) & (pred_cls >= 0)
    p = pred_cls[valid].astype(int)
    t = true_cls[valid].astype(int)
    if len(p) == 0:
        return float("nan")
    N = len(p)
    correct = (p == t).sum()
    row = np.bincount(t, minlength=3).astype(float)
    col = np.bincount(p, minlength=3).astype(float)
    expected = (row @ col) / N
    denom = N - expected
    return float("nan") if denom == 0 else float((correct - expected) / denom)


def _f1_sev_numpy(pred_cls, true_cls, mask):
    """F1 for the SEV class (class 0 = SEV)."""
    valid = mask & (true_cls >= 0) & (pred_cls >= 0)
    p = pred_cls[valid].astype(int)
    t = true_cls[valid].astype(int)
    if len(p) == 0:
        return float("nan")
    tp = int(((p == 0) & (t == 0)).sum())
    fp = int(((p == 0) & (t != 0)).sum())
    fn = int(((p != 0) & (t == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def relabel_with_threshold(smp_target, mask, thr):
    """
    Re-derive y_class from SMP values using a new SEV threshold.
    Returns (H, W) int array: 0=SEV if SMP<thr, 1=MOD if thr<=SMP<0.30, 2=ND else, -1=ocean.
    MOD upper bound stays at 0.30 (only the lower boundary changes).
    Ocean (mask==False) stays -1.
    """
    y = np.full(smp_target.shape, -1, dtype=np.int8)
    valid = mask & (smp_target >= 0)
    s = smp_target[valid]
    yv = np.full(s.shape, 2, dtype=np.int8)     # default ND
    yv[s < 0.30] = 1                            # MOD
    yv[s < thr]  = 0                            # SEV (overrides MOD for low SMP)
    y[valid] = yv
    return y


def run_lead(lead, data):
    pred = np.load(PRED_TMPL.format(lead=lead), allow_pickle=True)
    mask = pred["mask"]                          # (H, W) bool
    pred_cls  = pred["pred_class"]               # (71, H, W) int8 — FIXED argmax preds
    smp_target = pred["smp_target"]              # (71, H, W) float32

    results_by_thr = {}
    for thr in THRESHOLDS:
        hss_vals = []
        f1_vals  = []
        sev_fracs = []
        for i in range(len(pred["valid_t"])):
            y_new = relabel_with_threshold(smp_target[i], mask, float(thr))
            hss_vals.append(_hss_numpy(pred_cls[i], y_new, mask))
            f1_vals.append(_f1_sev_numpy(pred_cls[i], y_new, mask))
            valid_px = y_new[mask & (y_new >= 0)]
            sev_fracs.append(float((valid_px == 0).mean()) if len(valid_px) > 0 else 0.0)

        results_by_thr[round(float(thr), 3)] = {
            "mean_hss": float(np.nanmean(hss_vals)),
            "mean_f1_sev": float(np.nanmean(f1_vals)),
            "mean_sev_frac": float(np.mean(sev_fracs)),
        }

    # Print table
    print(f"\n  lead={lead}:")
    print(f"  {'thr':>6s}  {'SEV%':>6s}  {'HSS':>8s}  {'F1_sev':>8s}")
    for thr, v in results_by_thr.items():
        marker = " <-- current" if abs(thr - CURRENT_THR) < 0.001 else ""
        print(f"  {thr:6.3f}  {v['mean_sev_frac']:6.4f}  "
              f"{v['mean_hss']:8.4f}  {v['mean_f1_sev']:8.4f}{marker}")

    return results_by_thr


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    data = np.load(DATA_PATH, allow_pickle=False)

    all_results = {}
    for lead in [1, 2, 3]:
        all_results[f"lead{lead}"] = run_lead(lead, data)

    with open(OUT_JSON, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {OUT_JSON}")

    # --- Figure ---
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for col, lead in enumerate([1, 2, 3]):
        res = all_results[f"lead{lead}"]
        thrs   = sorted(res.keys())
        hss    = [res[t]["mean_hss"]     for t in thrs]
        f1     = [res[t]["mean_f1_sev"]  for t in thrs]
        sevf   = [res[t]["mean_sev_frac"] for t in thrs]

        ax_hss = axes[0, col]
        ax_f1  = axes[1, col]

        ax_hss.plot(thrs, hss, "o-", color="#2196F3", label="HSS")
        ax_hss.axvline(CURRENT_THR, color="red",   linestyle="--", label="current 0.10")
        ax_hss.axvline(0.069,        color="orange", linestyle=":",  label="2/29 = 0.069")
        ax_hss.axvline(0.034,        color="green",  linestyle=":",  label="1/29 = 0.034")
        ax_hss.set_title(f"Lead={lead}  HSS vs SEV threshold")
        ax_hss.set_xlabel("SEV threshold (SMP < x)")
        ax_hss.set_ylabel("Mean HSS")
        ax_hss.legend(fontsize=7)

        ax_f1.plot(thrs, f1, "s-", color="#E91E63", label="F1-SEV")
        ax_f1.plot(thrs, sevf, "^--", color="#9C27B0", alpha=0.6, label="SEV base rate")
        ax_f1.axvline(CURRENT_THR, color="red",   linestyle="--")
        ax_f1.axvline(0.069,        color="orange", linestyle=":")
        ax_f1.set_title(f"Lead={lead}  F1-SEV & base rate vs threshold")
        ax_f1.set_xlabel("SEV threshold (SMP < x)")
        ax_f1.set_ylabel("F1-SEV / SEV base rate")
        ax_f1.legend(fontsize=7)

    fig.suptitle("SEV threshold sensitivity (fixed model predictions, relabelled targets)\n"
                 "red=current 0.10, orange=2/29=0.069 (train natural), green=1/29=0.034 (test rate)")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
