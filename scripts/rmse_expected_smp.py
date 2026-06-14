#!/usr/bin/env python3
# scripts/rmse_expected_smp.py
"""RMSE of a constructed expected-SMP-percentile forecast vs observed, per lead.

PHYSICAL soil-moisture-anomaly RMSE is IMPOSSIBLE here: the model never outputs a
physical SM value, and the npz holds only the SMP *percentile* target (smp_target in
[0,1]). So this is an explicit PROXY: we collapse the 3-class calibrated forecast into
a single expected percentile and score its RMSE against the observed percentile.

CONSTRUCTION ASSUMPTION (state in captions):
  E[SMP] = sum_k P(class_k) * c_k ,  c = a-priori bin midpoints
      c_SEV=0.05 (mid [0.00,0.10]), c_MOD=0.20 (mid [0.10,0.30]), c_ND=0.65 (mid [0.30,1.00])
  The model predicts a class distribution, not a continuous percentile, so E[SMP] is a
  coarse proxy (cannot resolve within-bin structure, esp. the wide ND bin).

Three standard, paper-conventional representations of the RMSE (replaces the old hexbin
calibration scatter, which is not how RMSE is reported):
  (1) SPATIAL RMSE MAP  — per-pixel RMSE over the test time series, one India panel per
      lead, shared colorbar. Shows WHERE the percentile forecast is good/bad.
  (2) RMSE-vs-LEAD LINE — domain-mean RMSE vs lead for the model and two baselines on the
      SAME E[SMP] construction: persistence (last observed percentile, obs at month M-L)
      and climatology (constant E[SMP]_climo = sum_k climo_k * c_k = 0.516, train climo).
  (3) BAR CHART        — simple per-lead model RMSE headline.

Outputs:
  experiments/rmse_expected_smp_map.png
  experiments/rmse_expected_smp_leadline.png
  experiments/rmse_expected_smp_bar.png
  experiments/rmse_expected_smp.json
Offline/CPU — reads predictions_mamba_dual_lead{L}.npz only.
"""
from __future__ import annotations
import json, os, sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEADS = [1, 2, 3]
NPZ = os.path.join(BASE, "predictions_mamba_dual_lead{}.npz")
OUT_DIR = Path(BASE) / "experiments"

MIDPOINTS = np.array([0.05, 0.20, 0.65])            # SEV, MOD, ND  (a-priori bin midpoints)
TRAIN_CLIMO = np.array([0.069, 0.206, 0.725])       # published train class climatology
E_CLIMO = float(TRAIN_CLIMO @ MIDPOINTS)            # constant climatology E[SMP] ~ 0.516


def _month(s: str) -> int:
    return int(datetime.strptime(s, "%b %Y").strftime("%Y%m"))


def _month_minus(m: int, k: int) -> int:
    """Calendar month m (YYYYMM) shifted back k months."""
    idx = (m // 100) * 12 + (m % 100 - 1) - k
    return (idx // 12) * 100 + (idx % 12) + 1


def load_lead(lead: int) -> dict:
    d = np.load(NPZ.format(lead), allow_pickle=True)
    probs = np.stack([d["probs_sev"], d["probs_mod"], d["probs_nd"]], axis=-1)  # (T,H,W,3)
    return {
        "E": probs @ MIDPOINTS,                      # (T,H,W) constructed E[SMP]
        "tc": d["true_class"], "smp": d["smp_target"],
        "mask": d["mask"].astype(bool),
        "months": [_month(str(x)) for x in d["target_dates"]],
    }


def observed_by_month(leads: dict) -> dict:
    """month(YYYYMM) -> observed SMP grid (H,W). smp_target is lead-invariant."""
    obs = {}
    for dl in leads.values():
        for i, m in enumerate(dl["months"]):
            obs.setdefault(m, dl["smp"][i])
    return obs


def main():
    OUT_DIR.mkdir(exist_ok=True)
    leads = {L: load_lead(L) for L in LEADS}
    mask = leads[1]["mask"]
    obs = observed_by_month(leads)

    results = {}
    rmse_maps = {}
    for L in LEADS:
        dl = leads[L]
        E, tc, smp = dl["E"], dl["tc"], dl["smp"]
        valid = (tc >= 0) & mask[None]                       # (T,H,W)

        # --- overall model RMSE (midpoint) ---
        err2 = (E - smp) ** 2
        model_rmse = float(np.sqrt(err2[valid].mean()))

        # --- climatology baseline (constant E_CLIMO) ---
        climo_rmse = float(np.sqrt(((E_CLIMO - smp) ** 2)[valid].mean()))

        # --- persistence baseline (obs at month M-L) ---
        sq, n = 0.0, 0
        for i, M in enumerate(dl["months"]):
            prev = obs.get(_month_minus(M, L))
            if prev is None:
                continue
            v = valid[i]
            sq += float(((prev - smp[i]) ** 2)[v].sum()); n += int(v.sum())
        pers_rmse = float(np.sqrt(sq / n)) if n else float("nan")

        # --- per-pixel RMSE map (model, over time) ---
        e2 = np.where(valid, err2, np.nan)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)  # ocean = all-nan cols
            rmse_map = np.sqrt(np.nanmean(e2, axis=0))       # (H,W)
        rmse_maps[L] = np.where(mask, rmse_map, np.nan)

        results[str(L)] = {
            "model_rmse": model_rmse, "persistence_rmse": pers_rmse,
            "climatology_rmse": climo_rmse,
            "n_persist_months": sum(_month_minus(M, L) in obs for M in dl["months"]),
        }
        print(f"L{L}: model={model_rmse:.4f}  persistence={pers_rmse:.4f}  "
              f"climatology={climo_rmse:.4f}")

    with open(OUT_DIR / "rmse_expected_smp.json", "w") as f:
        json.dump({"E_climo": E_CLIMO, "midpoints": MIDPOINTS.tolist(),
                   "per_lead": results}, f, indent=2)
    print(f"Saved JSON: {OUT_DIR/'rmse_expected_smp.json'}")

    # ---------------------------------------------------------------- (1) MAP
    # Percentile-based shared scale reveals spatial structure (RMSE is fairly uniform,
    # ~0.20-0.32, so a 0-based scale washes the pattern out). Standard for error maps.
    allpx = np.concatenate([m.ravel() for m in rmse_maps.values()])
    vmin = float(np.nanpercentile(allpx, 2)); vmax = float(np.nanpercentile(allpx, 98))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    for ax, L in zip(axes, LEADS):
        im = ax.imshow(rmse_maps[L], origin="lower", cmap="YlOrRd", vmin=vmin, vmax=vmax,
                       interpolation="nearest")
        ax.set_title(f"Lead {L}  (mean RMSE={results[str(L)]['model_rmse']:.3f})", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("per-pixel RMSE of E[SMP]")
    fig.suptitle("Spatial RMSE of constructed E[SMP] vs observed percentile -- ENS-cal (test 2016-2022)\n"
                 "per-pixel RMSE over time; E[SMP]=sum_k P(class_k)*c_k, c=[0.05,0.20,0.65] "
                 "(PROXY -- model outputs classes, not a continuous percentile)", fontsize=9)
    fig.savefig(OUT_DIR / "rmse_expected_smp_map.png", dpi=140, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"Saved PNG:  {OUT_DIR/'rmse_expected_smp_map.png'}")

    # ----------------------------------------------------- (2) RMSE-vs-LEAD LINE
    fig, ax = plt.subplots(figsize=(6, 4.4))
    series = [("model_rmse", "mamba_dual (E[SMP])", "-o", "C3"),
              ("persistence_rmse", "persistence", "-s", "C0"),
              ("climatology_rmse", "climatology", "--^", "C7")]
    for key, label, fmt, color in series:
        ys = [results[str(L)][key] for L in LEADS]
        ax.plot(LEADS, ys, fmt, label=label, color=color, ms=7)
    ax.set_xticks(LEADS); ax.set_xlabel("lead time (months)")
    ax.set_ylabel("domain-mean RMSE of E[SMP]")
    ax.set_title("RMSE vs lead time -- ENS-cal vs baselines (test 2016-2022)\n"
                 "all on the same E[SMP] proxy construction", fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "rmse_expected_smp_leadline.png", dpi=140, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"Saved PNG:  {OUT_DIR/'rmse_expected_smp_leadline.png'}")

    # -------------------------------------------------------------- (3) BAR
    fig, ax = plt.subplots(figsize=(5, 4))
    ys = [results[str(L)]["model_rmse"] for L in LEADS]
    bars = ax.bar([f"Lead {L}" for L in LEADS], ys, color=["#4575b4", "#fc8d59", "#d73027"],
                  width=0.6)
    for b, y in zip(bars, ys):
        ax.text(b.get_x() + b.get_width() / 2, y + 0.005, f"{y:.3f}", ha="center", fontsize=10)
    ax.set_ylabel("RMSE of E[SMP]"); ax.set_ylim(0, max(ys) * 1.18)
    ax.set_title("Forecast RMSE by lead -- ENS-cal E[SMP] proxy (test 2016-2022)", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "rmse_expected_smp_bar.png", dpi=140, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"Saved PNG:  {OUT_DIR/'rmse_expected_smp_bar.png'}")


if __name__ == "__main__":
    main()
