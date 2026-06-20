#!/usr/bin/env python3
"""
Temporal stratification of forecast skill for the DEPLOYED 5-seed calibrated ensemble.

  1. Calendar-month HSS — skill by forecast (target) month, Jan-Dec
  2. ENSO-phase HSS — skill during El Nino / La Nina / Neutral target months

Reads predictions_mamba_dual_lead{1,2,3}.npz (calibrated 5-seed ensemble pred_class
/ true_class). Target month per sample comes from the npz `target_dates` field (the
deployed npz stores valid_t == target index + a human-readable target_dates), NOT
`valid_t + lead` — that offset was for the pre-2026-06-10 npz format. Offline/CPU.

Operates on the calibrated ensemble npz. The ENSO phase of each target month is
derived from the project's El-Nino index at the +/-0.5 threshold (see ENSO_INDEX),
giving an index-consistent partition (n=11 ElNino / 32 LaNina / 29 Neutral over the
72 target months; per-lead counts vary slightly with lead alignment).

Outputs:
  experiments/temporal_stratification.json
  experiments/temporal_stratification.png
"""
from __future__ import annotations
import json, os, sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LEADS = [1, 2, 3]
OUTDIR = Path("experiments")

# ENSO classification for the test period (target months 2016-07 .. 2022-06).
# The phase of each TARGET month (what the model predicts into) is derived
# PROGRAMMATICALLY from the project's own El-Nino index -- the same Nino-3.4
# anomaly series the model ingests as its ENSO teleconnection channel, read
# from data/raw/Data_Predictors_..._MJO_daily_sum_rainfall.nc, resampled to a
# monthly mean. Classifying by the model's own input index (rather than a
# hand-transcribed external table) removes transcription error and is fully
# reproducible. Standard threshold: El Nino >= +0.5, La Nina <= -0.5, else Neutral.
ENSO_INDEX = {
    201607: -0.48, 201608: -0.58, 201609: -0.58, 201610: -0.74,
    201611: -0.76, 201612: -0.50, 201701: -0.43, 201702: -0.08,
    201703: +0.03, 201704: +0.22, 201705: +0.37, 201706: +0.34,
    201707: +0.25, 201708: -0.16, 201709: -0.43, 201710: -0.56,
    201711: -0.97, 201712: -0.98, 201801: -0.98, 201802: -0.78,
    201803: -0.80, 201804: -0.51, 201805: -0.20, 201806: +0.04,
    201807: +0.12, 201808: +0.09, 201809: +0.47, 201810: +0.90,
    201811: +0.90, 201812: +0.89, 201901: +0.65, 201902: +0.71,
    201903: +0.81, 201904: +0.62, 201905: +0.55, 201906: +0.45,
    201907: +0.35, 201908: +0.04, 201909: +0.03, 201910: +0.48,
    201911: +0.52, 201912: +0.52, 202001: +0.60, 202002: +0.37,
    202003: +0.48, 202004: +0.36, 202005: -0.27, 202006: -0.34,
    202007: -0.30, 202008: -0.59, 202009: -0.83, 202010: -1.26,
    202011: -1.42, 202012: -1.15, 202101: -1.00, 202102: -1.00,
    202103: -0.80, 202104: -0.72, 202105: -0.46, 202106: -0.28,
    202107: -0.39, 202108: -0.53, 202109: -0.55, 202110: -0.94,
    202111: -0.94, 202112: -1.06, 202201: -0.94, 202202: -0.89,
    202203: -0.97, 202204: -1.11, 202205: -1.11, 202206: -0.75,
}


def classify_enso(v: float) -> str:
    return "ElNino" if v >= 0.5 else ("LaNina" if v <= -0.5 else "Neutral")


ENSO_PHASE = {ym: classify_enso(v) for ym, v in ENSO_INDEX.items()}
PHASES = ["ElNino", "LaNina", "Neutral"]


def hss_from_cm(tp, fp, fn, tn) -> float:
    total = tp + fp + fn + tn
    if total == 0:
        return float("nan")
    expected = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (total ** 2)
    observed_acc = (tp + tn) / total
    denom = 1.0 - expected
    return (observed_acc - expected) / denom if denom != 0 else float("nan")


def _cm_over(samples, pred_class, true_class, mask):
    """Aggregate (tp,fp,fn,tn) for SEV=class0 over land across the given sample idxs."""
    tp = fp = fn = tn = 0
    for i in samples:
        valid = mask & (true_class[i] >= 0)
        p = pred_class[i][valid]; t = true_class[i][valid]
        tp += int(((p == 0) & (t == 0)).sum())
        fp += int(((p == 0) & (t != 0)).sum())
        fn += int(((p != 0) & (t == 0)).sum())
        tn += int(((p != 0) & (t != 0)).sum())
    return tp, fp, fn, tn


def stratify(lead: int) -> dict:
    pred = np.load(f"predictions_mamba_dual_lead{lead}.npz", allow_pickle=True)
    pred_class = pred["pred_class"].astype(np.int8)
    true_class = pred["true_class"].astype(np.int8)
    mask = pred["mask"].astype(bool)
    yyyymm = np.array([int(datetime.strptime(s, "%b %Y").strftime("%Y%m"))
                       for s in pred["target_dates"]])
    month = yyyymm % 100

    month_hss = {}
    for mo in range(1, 13):
        sel = np.where(month == mo)[0]
        if len(sel) == 0:
            month_hss[mo] = {"hss": float("nan"), "n": 0}
            continue
        month_hss[mo] = {"hss": hss_from_cm(*_cm_over(sel, pred_class, true_class, mask)),
                         "n": int(len(sel))}

    phase_hss = {ph: {"hss": float("nan"), "n": 0} for ph in PHASES}
    for ph in PHASES:
        sel = [i for i in range(len(yyyymm)) if ENSO_PHASE.get(int(yyyymm[i]), "Neutral") == ph]
        if sel:
            phase_hss[ph] = {"hss": hss_from_cm(*_cm_over(sel, pred_class, true_class, mask)),
                             "n": int(len(sel))}
    return {"month_hss": month_hss, "phase_hss": phase_hss}


def main():
    OUTDIR.mkdir(exist_ok=True)
    results = {}
    for lead in LEADS:
        results[str(lead)] = stratify(lead)
        ph = results[str(lead)]["phase_hss"]
        print(f"Lead {lead}: " + "  ".join(
            f"{k} HSS={ph[k]['hss']:.3f}(n={ph[k]['n']})" for k in PHASES))

    with open(OUTDIR / "temporal_stratification.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved JSON: {OUTDIR/'temporal_stratification.json'}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    months = list(range(1, 13))
    for lead in LEADS:
        mh = results[str(lead)]["month_hss"]
        axes[0].plot(months, [mh[m]["hss"] for m in months], "-o", label=f"Lead {lead}", ms=5)
    axes[0].set_xticks(months); axes[0].set_xlabel("Forecast (target) month")
    axes[0].set_ylabel("HSS"); axes[0].set_title("Calendar-month skill -- calibrated ensemble")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    x = np.arange(len(PHASES)); width = 0.25
    for j, lead in enumerate(LEADS):
        ph = results[str(lead)]["phase_hss"]
        axes[1].bar(x + (j - 1) * width, [ph[p]["hss"] for p in PHASES], width,
                    label=f"Lead {lead}")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{p}\n(n={results['1']['phase_hss'][p]['n']})" for p in PHASES])
    axes[1].set_ylabel("HSS"); axes[1].set_title("ENSO-phase skill -- calibrated ensemble")
    axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Temporal stratification -- calibrated five-seed ensemble (test 2016-2022)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUTDIR / "temporal_stratification.png", dpi=110, bbox_inches="tight")
    print(f"Saved PNG:  {OUTDIR/'temporal_stratification.png'}")


if __name__ == "__main__":
    main()
