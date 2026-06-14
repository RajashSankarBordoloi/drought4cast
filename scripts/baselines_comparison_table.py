#!/usr/bin/env python3
# scripts/baselines_comparison_table.py
"""Baselines-vs-final-model comparison table (paper figure).

Reads the authoritative single-run baseline result JSONs in experiments/baselines/
(climatology / persistence / xgboost / convlstm-seed42) and renders a clean table of
HSS (deterministic, argmax) and onset-vs-control AUC at leads 1/2/3, against our model.

IMPORTANT methodology (from the 2026-06-13 alignment audit):
  * The AUC column is the ONSET-VS-CONTROL AUC for EVERY method (same onset/non-onset
    pair construction) — NOT the full-test P(SEV) AUC. Don't mix the two quantities.
  * Every baseline is a SINGLE RUN (Climatology/Persistence deterministic; XGBoost one
    model; ConvLSTM seed42 only). The FAIR comparison is therefore the PER-SEED mamba_dual
    mean (single-run-vs-single-run); the deployed 5-seed ENS-cal ensemble is shown as a
    clearly-labelled reference row only — its extra lift partly reflects variance reduction
    the baselines never received.

Model-row values are the audited registry constants (docs/alignment_audit/cited_values.yaml;
BAR5 per-seed HSS + per-seed onset AUC cannot be rebuilt from cfg — the BAR5 gotcha):
  per-seed mamba_dual : HSS 0.449/0.272/0.178   onset-AUC 0.893/0.851/0.804
  deployed ENS-cal    : HSS 0.455/0.279/0.181   onset-AUC 0.899/0.870/0.843

Output: experiments/baselines_comparison_table.png
Offline/CPU.
"""
from __future__ import annotations
import json, os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BL = BASE / "experiments" / "baselines"
OUT = BASE / "experiments" / "baselines_comparison_table.png"


def _read(name_fmt: str, hss_key=("metrics", "hss")) -> dict:
    """Return {'hss':[L1,L2,L3], 'auc':[L1,L2,L3]} from per-lead JSONs."""
    hss, auc = [], []
    for L in (1, 2, 3):
        d = json.load(open(BL / name_fmt.format(L=L)))
        node = d
        for k in hss_key:
            node = node[k]
        hss.append(float(node))
        auc.append(float(d["auc"]))
    return {"hss": hss, "auc": auc}


def main():
    # --- single-run baselines (read from authoritative JSONs) ---
    climo = _read("climatology_lead{L}.json")
    pers  = _read("persistence_lead{L}.json")
    xgb   = _read("xgboost_lead{L}.json")
    # ConvLSTM: HSS from the raw (argmax) block, matching the audited baselines table.
    conv  = _read("convlstm_lead{L}_seed42.json", hss_key=("raw", "hss"))

    # --- our model: audited registry constants (BAR5 cannot be rebuilt) ---
    mamba_perseed = {"hss": [0.449, 0.272, 0.178], "auc": [0.893, 0.851, 0.804]}
    mamba_enscal  = {"hss": [0.455, 0.279, 0.181], "auc": [0.899, 0.870, 0.843]}

    rows = [
        ("Climatology",                  climo,         False),
        ("Persistence (hard)",           pers,          False),
        ("XGBoost",                      xgb,           False),
        ("ConvLSTM (seed 42)",           conv,          False),
        ("mamba_dual (per-seed mean) *", mamba_perseed, True),   # fair comparison
        ("mamba_dual ENS-cal (5-seed) †", mamba_enscal, True),  # deployed reference
    ]

    cols = ["L1 HSS", "L2 HSS", "L3 HSS", "L1 AUC", "L2 AUC", "L3 AUC"]
    cell_text, cell_vals = [], []
    for _, m, _hl in rows:
        vals = [f"{m['hss'][i]:.3f}" for i in range(3)] + [f"{m['auc'][i]:.3f}" for i in range(3)]
        cell_text.append(vals)
        cell_vals.append(m["hss"] + m["auc"])

    # Best value per column AMONG SINGLE-RUN ROWS + the fair per-seed row (exclude the
    # ensemble reference from the "winner" bolding to keep the comparison honest).
    fair_idx = [i for i, (_, _, _) in enumerate(rows)
                if rows[i][0] != "mamba_dual ENS-cal (5-seed) †"]
    best_per_col = []
    for c in range(6):
        col = [(i, cell_vals[i][c]) for i in fair_idx]
        best_per_col.append(max(col, key=lambda t: t[1])[0])

    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.axis("off")
    row_labels = [r[0] for r in rows]
    tbl = ax.table(cellText=cell_text, rowLabels=row_labels, colLabels=cols,
                   cellLoc="center", rowLoc="left", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9.5); tbl.scale(1, 1.55)

    # header style
    for c in range(len(cols)):
        tbl[0, c].set_facecolor("#2c3e50"); tbl[0, c].set_text_props(color="w", weight="bold")
    # model rows shaded; best-in-column (fair set) bolded
    for r, (_, _, is_model) in enumerate(rows, start=1):
        if is_model:
            for c in range(len(cols)):
                tbl[r, c].set_facecolor("#eaf2f8")
    for c in range(6):
        tbl[best_per_col[c] + 1, c].set_text_props(weight="bold")

    cap = ("Baselines vs final model -- 3-class drought severity, test 2016-2022 "
           "(HSS = deterministic argmax; AUC = onset-vs-control P(SEV)).\n"
           "* fair single-run-vs-single-run comparison (all baselines are single runs); "
           "bold = best per column among these rows.\n"
           "† deployed 5-seed calibrated ensemble (reference only -- its lift partly "
           "reflects variance reduction the single-run baselines did not receive).")
    ax.set_title("Baseline comparison", fontsize=12, weight="bold", pad=14)
    fig.text(0.5, -0.02, cap, ha="center", va="top", fontsize=7.6)
    fig.savefig(OUT, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"saved {OUT}")

    # echo table to stdout for verification
    print(f"\n{'method':<32}" + "".join(f"{c:>9}" for c in cols))
    for (name, _, _), txt in zip(rows, cell_text):
        print(f"{name:<32}" + "".join(f"{v:>9}" for v in txt))


if __name__ == "__main__":
    main()
