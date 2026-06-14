#!/usr/bin/env python3
# scripts/rmse_expected_smp.py
"""RMSE of a constructed expected-SMP-percentile forecast vs observed, per lead.

PHYSICAL soil-moisture-anomaly RMSE is IMPOSSIBLE here: the model never outputs a
physical SM value, and the npz holds only the SMP *percentile* target (smp_target in
[0,1]). So this is an explicit PROXY: we collapse the 3-class calibrated forecast into
a single expected percentile and score its RMSE against the observed percentile.

CONSTRUCTION ASSUMPTION (state in the caption):
  E[SMP] = sum_k P(class_k) * c_k
  where c_k is a representative percentile for each class bin. The drought classes are
  percentile bins (SEV <10th, MOD 10-30th, ND >30th), so the a-priori bin MIDPOINTS are
      c_SEV = 0.05  (mid of [0.00, 0.10])
      c_MOD = 0.20  (mid of [0.10, 0.30])
      c_ND  = 0.65  (mid of [0.30, 1.00])
  This is a coarse proxy — the model predicts a class distribution, not a continuous
  percentile, so E[SMP] cannot resolve within-bin structure (esp. the wide ND bin).

  SENSITIVITY: we also report RMSE using DATA-DRIVEN centers = the observed conditional
  means E[smp_target | true class] over the test land pixels (SEV~0.036, MOD~0.195,
  ND~0.773). These are an oracle (use the test labels) so they are a lower-bound proxy,
  reported only to bracket the midpoint result.

Outputs:
  experiments/rmse_expected_smp.json
  experiments/rmse_expected_smp.png   (per-lead hexbin E[SMP] vs observed + RMSE)
Offline/CPU — reads predictions_mamba_dual_lead{L}.npz only.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEADS = [1, 2, 3]
NPZ = os.path.join(BASE, "predictions_mamba_dual_lead{}.npz")
OUT_DIR = Path(BASE) / "experiments"
OUT_JSON = OUT_DIR / "rmse_expected_smp.json"
OUT_PNG = OUT_DIR / "rmse_expected_smp.png"

# A-priori bin midpoints (primary, no test-data leakage).
MIDPOINTS = np.array([0.05, 0.20, 0.65])     # SEV, MOD, ND


def _load(lead: int):
    d = np.load(NPZ.format(lead), allow_pickle=True)
    probs = np.stack([d["probs_sev"], d["probs_mod"], d["probs_nd"]], axis=-1)  # (T,H,W,3)
    tc = d["true_class"]
    mask = d["mask"].astype(bool)
    smp = d["smp_target"]
    valid = (tc >= 0) & mask[None]
    return probs[valid], tc[valid], smp[valid]      # (V,3), (V,), (V,)


def rmse(pred, obs):
    return float(np.sqrt(np.mean((pred - obs) ** 2)))


def evaluate(lead: int) -> dict:
    p, tc, smp = _load(lead)
    e_mid = p @ MIDPOINTS                            # (V,) expected percentile, a-priori
    # data-driven conditional means (oracle sensitivity)
    centers_dd = np.array([smp[tc == k].mean() for k in (0, 1, 2)])
    e_dd = p @ centers_dd
    return {
        "n_valid": int(smp.size),
        "rmse_midpoint": rmse(e_mid, smp),
        "rmse_datadriven": rmse(e_dd, smp),
        "centers_datadriven": centers_dd.tolist(),
        "bias_midpoint": float(np.mean(e_mid - smp)),
        "_e_mid": e_mid, "_smp": smp,               # for plotting (popped before json)
    }


def main():
    OUT_DIR.mkdir(exist_ok=True)
    results = {}
    print(f"{'lead':>4} {'RMSE(mid)':>10} {'RMSE(data)':>11} {'bias(mid)':>10}  centers_dd")
    for lead in LEADS:
        r = evaluate(lead)
        results[str(lead)] = r
        cdd = ", ".join(f"{c:.3f}" for c in r["centers_datadriven"])
        print(f"{lead:>4} {r['rmse_midpoint']:>10.4f} {r['rmse_datadriven']:>11.4f} "
              f"{r['bias_midpoint']:>10.4f}  [{cdd}]")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, lead in zip(axes, LEADS):
        r = results[str(lead)]
        hb = ax.hexbin(r["_smp"], r["_e_mid"], gridsize=45, bins="log",
                       cmap="viridis", mincnt=1)
        ax.plot([0, 1], [0, 1], "r--", lw=1, label="1:1")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("observed SMP percentile")
        ax.set_ylabel("E[SMP] (constructed)")
        ax.set_title(f"Lead {lead}  RMSE={r['rmse_midpoint']:.3f}\n"
                     f"(data-driven centers: {r['rmse_datadriven']:.3f})", fontsize=9)
        ax.legend(fontsize=8, loc="upper left")
        fig.colorbar(hb, ax=ax, fraction=0.045, pad=0.02, label="log10(count)")
    fig.suptitle("Constructed E[SMP] vs observed percentile -- ENS-cal (test 2016-2022)\n"
                 "PROXY: E[SMP]=sum_k P(class_k)*c_k, c=[0.05,0.20,0.65] bin midpoints "
                 "(physical SM RMSE is impossible -- model outputs classes, not a percentile)",
                 fontsize=9, y=1.04)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=130, bbox_inches="tight", facecolor="white")
    print(f"Saved PNG:  {OUT_PNG}")

    for r in results.values():
        r.pop("_e_mid"); r.pop("_smp")
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved JSON: {OUT_JSON}")


if __name__ == "__main__":
    main()
