#!/usr/bin/env python3
"""
Print comparison table: all baselines vs mamba_dual.

Reads experiments/baselines/{climatology,persistence,xgboost,convlstm}_lead{N}.json
and experiments/eval_elevated_risk.json.

Usage:
    python scripts/compare_baselines.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


MAMBA_DUAL = {
    1: {"hss": 0.4488, "hss_std": 0.003, "crpss": 0.3697, "crpss_std": 0.013,
        "f1_sev": 0.4875, "f1_sev_std": 0.006, "auc": 0.893, "auc_std": 0.026},
    2: {"hss": 0.2721, "hss_std": 0.006, "crpss": 0.1807, "crpss_std": 0.044,
        "f1_sev": 0.3010, "f1_sev_std": 0.008, "auc": 0.851, "auc_std": 0.017},
    3: {"hss": 0.1780, "hss_std": 0.008, "crpss": 0.1093, "crpss_std": 0.037,
        "f1_sev": 0.1999, "f1_sev_std": 0.009, "auc": 0.804, "auc_std": 0.079},
}

BASELINE_DIR = os.path.join("experiments", "baselines")


def load_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fmt(val, std=None) -> str:
    if val is None or (isinstance(val, float) and (val != val)):
        return "  —  "
    s = f"{val:.3f}"
    if std is not None:
        s += f"±{std:.3f}"
    return s


def print_table(lead: int):
    print(f"\nLead = {lead}")
    header = f"{'Model':<26} {'HSS':>10} {'CRPSS':>10} {'f1_sev':>10} {'AUC':>10}"
    print(header)
    print("─" * len(header))

    # Climatology
    d = load_json(os.path.join(BASELINE_DIR, f"climatology_lead{lead}.json"))
    m = d["metrics"] if d else {}
    print(f"{'Climatology':<26} "
          f"{fmt(m.get('hss')):>10} "
          f"{'0.000':>10} "
          f"{'—':>10} "
          f"{fmt(d.get('auc') if d else None):>10}")

    # Persistence
    d = load_json(os.path.join(BASELINE_DIR, f"persistence_lead{lead}.json"))
    m = d["metrics"] if d else {}
    print(f"{'Persistence':<26} "
          f"{fmt(m.get('hss')):>10} "
          f"{fmt(m.get('crpss')):>10} "
          f"{fmt(m.get('f1_sev')):>10} "
          f"{fmt(d.get('auc') if d else None):>10}")

    # XGBoost
    d = load_json(os.path.join(BASELINE_DIR, f"xgboost_lead{lead}.json"))
    m = d["metrics"] if d else {}
    print(f"{'XGBoost (per-pixel)':<26} "
          f"{fmt(m.get('hss')):>10} "
          f"{fmt(m.get('crpss')):>10} "
          f"{fmt(m.get('f1_sev')):>10} "
          f"{fmt(d.get('auc') if d else None):>10}")

    # ConvLSTM (seed 42)
    d = load_json(os.path.join(BASELINE_DIR, f"convlstm_lead{lead}_seed42.json"))
    cal = d.get("calibrated", {}) if d else {}
    print(f"{'ConvLSTM (1-seed)':<26} "
          f"{fmt(cal.get('hss')):>10} "
          f"{fmt(cal.get('crpss')):>10} "
          f"{fmt(cal.get('f1_sev')):>10} "
          f"{fmt(d.get('auc') if d else None):>10}")

    # mamba_dual (5-seed, from the results notes / hardcoded)
    md = MAMBA_DUAL[lead]
    print(f"{'mamba_dual (5-seed)':<26} "
          f"{fmt(md['hss'], md['hss_std']):>14} "
          f"{fmt(md['crpss'], md['crpss_std']):>14} "
          f"{fmt(md['f1_sev'], md['f1_sev_std']):>14} "
          f"{fmt(md['auc'], md['auc_std']):>14}")


def main():
    for lead in [1, 2, 3]:
        print_table(lead)
    print()


if __name__ == "__main__":
    main()
