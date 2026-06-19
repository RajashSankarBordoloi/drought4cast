#!/usr/bin/env python3
"""
Zone-level elevated-risk AUC for the DEPLOYED 5-seed calibrated ensemble, leads 1-3.

Recomputes the agroclimatic-zone AUC breakdown (NW/NE/IGP/Central/South) from the
deployed prediction npz (predictions_mamba_dual_lead{L}.npz) + onset/control pairs,
instead of per-seed checkpoint forward passes (eval/eval_zone_risk.py). Zone-mean
P(SEV) per onset/control TARGET MONTH; AUC over {onset zone-months} vs {control
zone-months}. Offline/CPU.

CAVEAT: only 1-3 onset months and 4-9 control months exist per lead, so zone AUCs
are over very few points and are noisy/degenerate (some 0 or 1 exactly) — read as
indicative, not precise. Zone definitions/priority match eval/eval_zone_risk.py.

Outputs:
  experiments/eval_zone_risk_ensemble.json
  experiments/eval_zone_risk_ensemble.png
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.eval_elevated_risk_ensemble import _load, compute_auc  # noqa: E402

LEADS = [1, 2, 3]
ZONE_NAMES = ["NW", "NE", "IGP", "Central", "South"]
PREPROC = "data/processed/preprocessed_data_seq_len_6.npz"
ONSET_JSON, NON_ONSET_JSON = "onset_eval_pairs.json", "non_onset_eval_pairs.json"
OUT_DIR  = Path("experiments")
OUT_JSON = OUT_DIR / "eval_zone_risk_ensemble.json"
OUT_PNG  = OUT_DIR / "eval_zone_risk_ensemble.png"


def assign_zones(lats_pix: np.ndarray, lons_pix: np.ndarray) -> np.ndarray:
    """Zone index (0-4) per land pixel; priority matches eval/eval_zone_risk.py."""
    z = np.full(len(lats_pix), -1, dtype=np.int8)
    ne      = (lats_pix > 22) & (lons_pix > 88)
    nw      = (lats_pix > 27) & ~ne
    igp     = (lats_pix > 22) & (lats_pix <= 27) & (lons_pix > 76) & (lons_pix <= 88) & ~ne
    central = (lats_pix > 18) & (lats_pix <= 27) & (lons_pix <= 76)
    south   = (lats_pix <= 22) & ~ne
    z[nw] = 0; z[ne] = 1; z[igp] = 2; z[central] = 3; z[south] = 4
    return z


def build_zone_grid():
    raw = np.load(PREPROC, allow_pickle=False)
    mask = raw["mask_refined"].astype(bool)
    lats, lons = raw["lats"], raw["lons"]
    vr, vc = np.where(mask)
    zone_pix = assign_zones(lats[vr], lons[vc])
    zone_grid = np.full(mask.shape, -1, dtype=np.int8)
    zone_grid[vr, vc] = zone_pix
    return zone_grid, mask


def _zone_means(pairs, lead, psev, mask, month_to_t, zone_grid):
    """For pairs of this lead: per-zone list of zone-mean P(SEV) over target months."""
    out = {zi: [] for zi in range(5)}
    for p in pairs:
        if int(p["lead"]) != lead:
            continue
        t = month_to_t.get(int(p["target_month"]))
        if t is None:
            continue
        for zi in range(5):
            sel = mask & (zone_grid == zi)
            if sel.any():
                out[zi].append(float(psev[t][sel].mean()))
    return out


def evaluate(lead, onset_pairs, control_pairs, zone_grid):
    psev, _tc, mask, month_to_t = _load(lead)
    on = _zone_means(onset_pairs,   lead, psev, mask, month_to_t, zone_grid)
    ct = _zone_means(control_pairs, lead, psev, mask, month_to_t, zone_grid)
    zones = {}
    for zi, zn in enumerate(ZONE_NAMES):
        pos, neg = np.array(on[zi]), np.array(ct[zi])
        zones[zn] = {
            "auc":  compute_auc(pos, neg),
            "onset_mean": float(pos.mean()) if pos.size else float("nan"),
            "ctrl_mean":  float(neg.mean()) if neg.size else float("nan"),
            "lift": (float(pos.mean()) / max(float(neg.mean()), 1e-6)) if pos.size and neg.size else float("nan"),
            "n_onset": int(pos.size), "n_ctrl": int(neg.size),
        }
    all_pos = np.concatenate([np.array(on[zi]) for zi in range(5)]) if any(on.values()) else np.array([])
    all_neg = np.concatenate([np.array(ct[zi]) for zi in range(5)]) if any(ct.values()) else np.array([])
    return {"pooled_auc": compute_auc(all_pos, all_neg), "zones": zones}


def main():
    OUT_DIR.mkdir(exist_ok=True)
    zone_grid, mask = build_zone_grid()
    for zi, zn in enumerate(ZONE_NAMES):
        n = int((zone_grid == zi).sum())
        print(f"  Zone {zn:8s}: {n} px ({100*n/int(mask.sum()):.1f}%)")
    onset_pairs   = json.load(open(ONSET_JSON))
    control_pairs = json.load(open(NON_ONSET_JSON))

    summary = {}
    for lead in LEADS:
        res = evaluate(lead, onset_pairs, control_pairs, zone_grid)
        summary[str(lead)] = res
        print(f"\nLead {lead}  pooled AUC={res['pooled_auc']:.3f}")
        for zn in ZONE_NAMES:
            z = res["zones"][zn]
            print(f"  {zn:8s} AUC={z['auc']:.3f}  onset={z['onset_mean']:.3f}  "
                  f"ctrl={z['ctrl_mean']:.3f}  lift={z['lift']:.2f}x  (n={z['n_onset']}/{z['n_ctrl']})")

    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved JSON: {OUT_JSON}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    colors = ["C0", "C1", "C2", "C3", "C4"]
    for ax, lead in zip(axes, LEADS):
        res = summary[str(lead)]
        aucs = [res["zones"][zn]["auc"] for zn in ZONE_NAMES]
        ax.bar(np.arange(5), aucs, color=colors, alpha=0.8, edgecolor="black")
        ax.axhline(res["pooled_auc"], color="grey", ls="--", lw=1.5,
                   label=f"pooled AUC={res['pooled_auc']:.3f}")
        ax.set_xticks(np.arange(5)); ax.set_xticklabels(ZONE_NAMES, fontsize=9)
        ax.set_ylim(0.0, 1.05); ax.set_ylabel("AUC")
        ax.set_title(f"Lead {lead}", fontsize=11); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Zone-level elevated-risk AUC -- deployed 5-seed calibrated ensemble (test 2016-2022; small-sample)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110, bbox_inches="tight")
    print(f"Saved PNG:  {OUT_PNG}")


if __name__ == "__main__":
    main()
