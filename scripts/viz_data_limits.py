#!/usr/bin/env python
"""Report figure: the predictability ceiling imposed by the data.

A clean 2x2 honest-ceiling panel that consolidates the four limits the rest of
the report leans on:
  (a) SMP temporal autocorrelation  -> ~68 effective independent months;
  (b) SMP spatial decorrelation     -> ~650 km length, ~3 independent regions;
  (c) drought persistence vs onset  -> the transition matrix, persistence ~13x
                                       more likely than onset;
  (d) train/val/test covariate shift -> the test years are a less drought-prone
                                       slice than training.

Provenance: every number is read from the cached learnability analysis in
``experiments/data_analysis.json`` (produced from the preprocessed .npz by
``analyse_data.py``). No .npz reload, no GPU. Numbers cross-checked against
the report.

Output: report/figures/data_limits.png
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

SRC = Path("experiments/data_analysis.json")
OUT = Path("report/figures/data_limits.png")

TRAIN_C, VAL_C, TEST_C = "steelblue", "darkorange", "firebrick"


def main():
    d = json.load(open(SRC))

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # ── (a) temporal autocorrelation -> N_eff ────────────────────────────────
    ax = axes[0, 0]
    ac = d["temporal_autocorr_SMP"]
    lags = [int(k) for k in ac.keys()]
    vals = [ac[str(l)] for l in lags]
    n_eff = d["N_eff_temporal"]
    n_tr = d["n_months"]["train"]
    ax.bar(range(len(lags)), vals, color="steelblue", width=0.62)
    ax.axhline(1 / np.e, color="firebrick", ls="--", lw=1.2, label="1/e ≈ 0.37")
    ax.set_xticks(range(len(lags)))
    ax.set_xticklabels(lags)
    ax.set_xlabel("Lag (months)")
    ax.set_ylabel("Mean autocorrelation of SMP")
    ax.set_title("(a) Temporal memory", fontsize=11, fontweight="bold")
    ax.annotate(
        f"lag-1 r = {vals[0]:.2f}\n" rf"$N_{{\mathrm{{eff}}}}\approx${n_eff}"
        f"\nof {n_tr} training months",
        xy=(0.97, 0.95), xycoords="axes fraction", ha="right", va="top",
        fontsize=10, bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    ax.legend(loc="center right", fontsize=8)

    # ── (b) spatial decorrelation -> independent regions ─────────────────────
    ax = axes[0, 1]
    sa = d["spatial_autocorr"]
    bins = np.array(sa["bin_centers_km"])
    corr = np.array([np.nan if v is None else v for v in sa["mean_corr"]])
    dec = sa["decorr_length_km"]
    keep = np.isfinite(corr) & (bins <= 2600)
    ax.plot(bins[keep], corr[keep], "o-", color="teal", ms=4, lw=1.5)
    ax.axhline(1 / np.e, color="firebrick", ls="--", lw=1.2, label="1/e ≈ 0.37")
    ax.axvline(dec, color="darkorange", ls="--", lw=1.2,
               label=f"decorr ≈ {dec:.0f} km")
    # ~3 independent regions: India land area / decorrelation patch area
    cell_km = 0.25 * 111.0
    area = d["n_pixels"] * cell_km ** 2
    n_reg = area / (np.pi * dec ** 2)
    ax.set_xlabel("Separation (km)")
    ax.set_ylabel("Mean correlation of SMP")
    ax.set_title("(b) Spatial extent", fontsize=11, fontweight="bold")
    ax.annotate(
        f"decorrelation ≈ {dec:.0f} km\n≈ {round(n_reg)} independent regions\nover India",
        xy=(0.97, 0.95), xycoords="axes fraction", ha="right", va="top",
        fontsize=10, bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    ax.legend(loc="center right", fontsize=8)

    # ── (c) persistence vs onset: transition matrix ──────────────────────────
    ax = axes[1, 0]
    tm = np.array(d["transition_matrix"]["values"])
    labels = ["SEV", "MOD", "ND"]
    im = ax.imshow(tm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(labels)
    ax.set_xlabel("Class next month")
    ax.set_ylabel("Class this month")
    ax.set_title("(c) Persistence vs onset", fontsize=11, fontweight="bold")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{tm[i, j]:.2f}", ha="center", va="center",
                    fontsize=12, color="white" if tm[i, j] > 0.5 else "black")
    persist = d["persist_rate"]
    onset = d["onset_rate"]
    ax.annotate(
        f"persistence  P(SEV|SEV) = {persist:.2f}\n"
        f"onset  P(SEV|not-SEV) = {onset:.3f}\n"
        f"{persist / onset:.1f}× more likely to persist than to onset",
        xy=(0.5, -0.34), xycoords="axes fraction", ha="center", va="top",
        fontsize=9.5, bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Transition probability", fontsize=9)

    # ── (d) covariate shift across the splits ────────────────────────────────
    ax = axes[1, 1]
    sy = d["train_vs_test"]["sev_by_year"]
    years = sorted(int(y) for y in sy.keys())
    ext = [sy[str(y)] for y in years]

    def split_of(yr):
        if yr <= 2010:
            return TRAIN_C
        if yr <= 2016:
            return VAL_C
        return TEST_C

    ax.bar(years, ext, color=[split_of(y) for y in years], width=0.85)
    ax.axvline(2010.5, color="0.3", ls="--", lw=1)
    ax.axvline(2016.5, color="0.3", ls="--", lw=1)
    ax.set_xlabel("Year")
    ax.set_ylabel("Severe-drought extent (fraction of land)")
    ax.set_title("(d) Train/test covariate shift", fontsize=11, fontweight="bold")
    sf = d["sev_freq"]
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=TRAIN_C,
                      label=f"train  ({sf['train'] * 100:.1f}% SEV)"),
        plt.Rectangle((0, 0), 1, 1, color=VAL_C,
                      label=f"val  ({sf['val'] * 100:.1f}% SEV)"),
        plt.Rectangle((0, 0), 1, 1, color=TEST_C,
                      label=f"test  ({sf['test'] * 100:.1f}% SEV)"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="upper right")

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
