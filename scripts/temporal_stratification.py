#!/usr/bin/env python3
"""
Temporal stratification of forecast skill for the DEPLOYED 5-seed calibrated ensemble.

  1. Calendar-month HSS — skill by forecast (target) month, Jan-Dec
  2. ENSO-phase HSS — skill during El Nino / La Nina / Neutral target months

Reads predictions_mamba_dual_lead{1,2,3}.npz (calibrated 5-seed ensemble pred_class
/ true_class). Target month per sample comes from the npz `target_dates` field (the
deployed npz stores valid_t == target index + a human-readable target_dates), NOT
`valid_t + lead` — that offset was for the pre-2026-06-10 npz format. Offline/CPU.

This recreates the (since-deleted) per-seed scripts/temporal_stratification.py against
the deployed calibrated ensemble npz; the ENSO partition (n=27 LaNina / 7 ElNino / 37 Neutral at
lead 1) is unchanged, only the HSS values reflect the deployed ensemble.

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

# ONI-based ENSO classification for test period (2016-07 through 2022-06)
# Source: NOAA ONI (3-month running mean of ERSSTv5 Nino-3.4 anomaly).
# These are the TARGET months (what the model is predicting into).
ENSO_PHASE = {
    201607: "Neutral", 201608: "Neutral", 201609: "LaNina",
    201610: "LaNina",  201611: "LaNina",  201612: "LaNina",
    201701: "LaNina",  201702: "LaNina",  201703: "Neutral",
    201704: "Neutral", 201705: "Neutral", 201706: "Neutral",
    201707: "Neutral", 201708: "Neutral", 201709: "Neutral",
    201710: "Neutral", 201711: "LaNina",  201712: "LaNina",
    201801: "LaNina",  201802: "LaNina",  201803: "Neutral",
    201804: "Neutral", 201805: "Neutral", 201806: "Neutral",
    201807: "Neutral", 201808: "Neutral", 201809: "Neutral",
    201810: "ElNino",  201811: "ElNino",  201812: "ElNino",
    201901: "ElNino",  201902: "ElNino",  201903: "ElNino",
    201904: "ElNino",  201905: "Neutral", 201906: "Neutral",
    201907: "Neutral", 201908: "Neutral", 201909: "Neutral",
    201910: "Neutral", 201911: "Neutral", 201912: "Neutral",
    202001: "Neutral", 202002: "Neutral", 202003: "Neutral",
    202004: "Neutral", 202005: "Neutral", 202006: "Neutral",
    202007: "Neutral", 202008: "LaNina",  202009: "LaNina",
    202010: "LaNina",  202011: "LaNina",  202012: "LaNina",
    202101: "LaNina",  202102: "LaNina",  202103: "LaNina",
    202104: "Neutral", 202105: "Neutral", 202106: "Neutral",
    202107: "Neutral", 202108: "Neutral", 202109: "LaNina",
    202110: "LaNina",  202111: "LaNina",  202112: "LaNina",
    202201: "LaNina",  202202: "LaNina",  202203: "LaNina",
    202204: "LaNina",  202205: "LaNina",  202206: "LaNina",
}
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

    fig.suptitle("Temporal stratification -- deployed 5-seed calibrated ensemble (test 2016-2022)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUTDIR / "temporal_stratification.png", dpi=110, bbox_inches="tight")
    print(f"Saved PNG:  {OUTDIR/'temporal_stratification.png'}")


if __name__ == "__main__":
    main()
