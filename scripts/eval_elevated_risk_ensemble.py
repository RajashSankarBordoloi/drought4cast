#!/usr/bin/env python3
"""
Elevated-risk evaluation for the DEPLOYED 5-seed calibrated ensemble, leads 1-3.

Recomputes the primary elevated-risk table (onset-vs-control AUC, full-test
recall/FAR/precision, onset_recall, ctrl_FAR, lift) from the deployed prediction
npz (predictions_mamba_dual_lead{L}.npz, calibrated 5-seed prob-mean ensemble) +
the onset/control diagnostic pairs — NOT per-seed checkpoint forward passes. The
prior eval/eval_elevated_risk.py ran 15 checkpoints and reported the 5-seed PER-SEED
mean; this is the deployed operational forecast (calibrated ensemble), offline/CPU.

Onset/control pairs are matched to npz timesteps by TARGET MONTH (YYYYMM), not raw
index — the JSON index space is offset by one from the npz valid_t (JSON t_idx=421 ==
npz 'Jul 2016' == valid_t 420), so index-keying would silently misalign.

Known-answer: full-test recall/FAR@0.20 reproduces the cal_ensemble row in
experiments/eval_thr_calibrated.json.

Outputs:
  experiments/eval_elevated_risk_ensemble.json
  experiments/eval_elevated_risk_ensemble.png
"""
from __future__ import annotations
import json, os, sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LEADS  = [1, 2, 3]
THRS   = [0.15, 0.20, 0.25]
NPZ    = "predictions_mamba_dual_lead{}.npz"
ONSET_JSON     = "onset_eval_pairs.json"
NON_ONSET_JSON = "non_onset_eval_pairs.json"
OUT_DIR  = Path("experiments")
OUT_JSON = OUT_DIR / "eval_elevated_risk_ensemble.json"
OUT_PNG  = OUT_DIR / "eval_elevated_risk_ensemble.png"


def compute_auc(pos_scores, neg_scores) -> float:
    """AUC between positive and negative score arrays (Wilcoxon-Mann-Whitney)."""
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return float("nan")
    y_score = np.concatenate([pos_scores, neg_scores])
    y_true  = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    order   = np.argsort(-y_score)
    y_s     = y_true[order]
    tpr     = np.cumsum(y_s)     / max(y_s.sum(), 1)
    fpr     = np.cumsum(1 - y_s) / max((len(y_s) - y_s.sum()), 1)
    trapezoid = getattr(np, "trapezoid", np.trapz)  # np>=2.0 renamed trapz
    return float(trapezoid(tpr, fpr))


def _load(lead: int):
    """Returns (probs_sev (T,H,W), true_class (T,H,W), mask (H,W), month->t map)."""
    d = np.load(NPZ.format(lead), allow_pickle=True)
    months = [int(datetime.strptime(s, "%b %Y").strftime("%Y%m")) for s in d["target_dates"]]
    month_to_t = {mo: i for i, mo in enumerate(months)}
    return d["probs_sev"], d["true_class"], d["mask"].astype(bool), month_to_t


def full_test_threshold_metrics(lead: int) -> dict:
    """{thr: {recall, far, prec}} over all valid land pixels (full test set)."""
    psev, tc, mask, _ = _load(lead)
    valid = (tc >= 0) & mask[None]
    p = psev[valid]
    y_sev = (tc[valid] == 0)
    out = {}
    for thr in THRS:
        pp = p > thr
        tp = int((pp & y_sev).sum()); fp = int((pp & ~y_sev).sum())
        out[thr] = {
            "recall": tp / max(int(y_sev.sum()), 1),
            "far":    fp / max(int((~y_sev).sum()), 1),
            "prec":   tp / max(int(pp.sum()), 1),
        }
    return out


def _gather(pairs, lead, psev, tc, mask, month_to_t):
    """For pairs of this lead: P(SEV) on true-SEV onset pixels, and on all land."""
    on_sev, all_land = [], []
    for p in pairs:
        if int(p["lead"]) != lead:
            continue
        t = month_to_t.get(int(p["target_month"]))
        if t is None:                      # target month outside the test npz
            continue
        valid = mask & (tc[t] >= 0)
        pv = psev[t][valid]
        y_sev = (tc[t][valid] == 0)
        all_land.append(pv)
        if y_sev.any():
            on_sev.append(pv[y_sev])
    cat = lambda L: np.concatenate(L) if L else np.array([])
    return cat(on_sev), cat(all_land)


def evaluate(lead: int, onset_pairs, control_pairs) -> dict:
    psev, tc, mask, month_to_t = _load(lead)
    onset_on_sev, _      = _gather(onset_pairs,   lead, psev, tc, mask, month_to_t)
    _, ctrl_land         = _gather(control_pairs, lead, psev, tc, mask, month_to_t)
    auc = compute_auc(onset_on_sev, ctrl_land)
    full = full_test_threshold_metrics(lead)
    thr_rows = {}
    for thr in THRS:
        onset_recall = float((onset_on_sev > thr).mean()) if onset_on_sev.size else float("nan")
        ctrl_far     = float((ctrl_land  > thr).mean())   if ctrl_land.size   else float("nan")
        thr_rows[str(thr)] = {
            "test_recall":  full[thr]["recall"],
            "test_far":     full[thr]["far"],
            "onset_recall": onset_recall,
            "ctrl_far":     ctrl_far,
            "lift":         onset_recall / max(ctrl_far, 1e-6),
        }
    return {"auc": auc, "n_onset_sev": int(onset_on_sev.size),
            "n_ctrl_land": int(ctrl_land.size), "thresholds": thr_rows}


def main():
    OUT_DIR.mkdir(exist_ok=True)
    onset_pairs   = json.load(open(ONSET_JSON))
    control_pairs = json.load(open(NON_ONSET_JSON))

    summary = {}
    print(f"{'lead':>4} {'AUC':>7} | thr  test_rec  test_FAR  onset_rec  ctrl_FAR   lift")
    for lead in LEADS:
        res = evaluate(lead, onset_pairs, control_pairs)
        summary[str(lead)] = res
        for thr in THRS:
            r = res["thresholds"][str(thr)]
            head = f"{lead:>4} {res['auc']:>7.3f} |" if thr == THRS[0] else f"{'':>4} {'':>7} |"
            print(f"{head} {thr:.2f}  {r['test_recall']:>7.3f}  {r['test_far']:>7.3f}  "
                  f"{r['onset_recall']:>8.3f}  {r['ctrl_far']:>7.3f}  {r['lift']:>6.2f}x")

    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved JSON: {OUT_JSON}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, lead in zip(axes, LEADS):
        res = summary[str(lead)]
        for key, label, fmt, color in [
            ("onset_recall", "onset_recall_SEV", "-o", "C3"),
            ("test_recall",  "test_recall_SEV",  "-s", "C1"),
            ("ctrl_far",     "ctrl_FAR",         "--x", "C0"),
        ]:
            ys = [res["thresholds"][str(t)][key] for t in THRS]
            ax.plot(THRS, ys, fmt, label=label, color=color, markersize=6)
        ax.set_title(f"Lead {lead}  (AUC={res['auc']:.3f})", fontsize=10)
        ax.set_xlabel("P(SEV) threshold"); ax.set_ylabel("rate")
        ax.set_xticks(THRS); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Elevated-risk metrics -- deployed 5-seed calibrated ensemble (test 2016-2022)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110, bbox_inches="tight")
    print(f"Saved PNG:  {OUT_PNG}")


if __name__ == "__main__":
    main()
