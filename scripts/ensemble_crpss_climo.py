#!/usr/bin/env python3
# scripts/ensemble_crpss_climo.py
"""
Deployed ENS-cal headline CRPSS under BOTH reference climatologies (sensitivity row).

OFFLINE — reads the deployed calibrated 5-seed ensemble probabilities from
predictions_mamba_dual_lead{L}.npz (the v1.1-ensemble artifact regenerated
2026-06-10). No GPU, no checkpoint reload; verified to reproduce the published
ENS-cal CRPSS (0.382/0.203/0.139) under train climatology.

Two references (training/metrics.crpss climo= toggle):
  train-climo : hardcoded CLIMO_PROBS = train rates [0.069,0.206,0.725].
                The published / operational a-priori reference.
  test-climo  : empirical class rates of each lead's TEST targets. An ORACLE /
                sensitivity reference — quantifies how much the train->test SEV
                covariate shift (SEV 6.9% train vs ~3.4% test) flatters CRPSS.

Result (2026-06-13): the headline CRPSS is inflated ~0.10/0.13/0.14 by the
generous train-climo reference; against test climatology L3 ~ 0 (no skill over
the test-period base rate). This is a methods-section sensitivity, NOT a bug:
train climatology is the standard a-priori forecast; test climatology leaks the
verification marginal. See memory crpss_climatology_reference.

Usage:  python scripts/ensemble_crpss_climo.py
Output: experiments/ensemble_crpss_climo.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.metrics import (  # noqa: E402
    _ordinal_crps, _valid_pixels, empirical_class_probs, CLIMO_PROBS)

LEADS = [1, 2, 3]
PUBLISHED = {1: 0.382, 2: 0.203, 3: 0.139}   # ENS-cal CRPSS (train-climo), the results notes


def load_logits_targets(lead):
    d = np.load(f"predictions_mamba_dual_lead{lead}.npz", allow_pickle=True)
    p = np.stack([d["probs_sev"], d["probs_mod"], d["probs_nd"]], axis=1)  # (T,3,H,W)
    tc = d["true_class"].astype(np.int64)                                  # (T,H,W)
    tc[:, ~d["mask"]] = -1                                                 # ocean -> ignore
    logits = torch.log(torch.from_numpy(p).clamp_min(1e-12))
    return logits, torch.from_numpy(tc)


def main():
    out = {"train_climo": [float(x) for x in CLIMO_PROBS],
           "crps_note": "mean ordinal CRPS over valid test pixels; K=3 ordinal, range [0,2], lower=better",
           "leads": {}}
    print("ENS-cal (deployed 5-seed calibrated ensemble) — raw CRPS + CRPSS sensitivity to reference climatology")
    print("=" * 104)
    print(f"{'Lead':>4s} | {'CRPS_model':>10s} {'CRPS_clim_tr':>12s} {'CRPS_clim_te':>12s} | "
          f"{'CRPSS_tr':>9s} {'(pub)':>7s} {'CRPSS_te':>9s} {'Δ':>8s}")
    for L in LEADS:
        logits, tgt = load_logits_targets(L)
        probs_v, t = _valid_pixels(logits, tgt)
        V = t.numel()
        te_climo = empirical_class_probs(tgt)
        crps_model = _ordinal_crps(probs_v, t)
        crps_clim_tr = _ordinal_crps(CLIMO_PROBS.unsqueeze(0).expand(V, -1), t)
        crps_clim_te = _ordinal_crps(te_climo.unsqueeze(0).expand(V, -1), t)
        cr_tr = 1.0 - crps_model / crps_clim_tr
        cr_te = 1.0 - crps_model / crps_clim_te
        out["leads"][L] = {
            "crps_model": round(crps_model, 5),
            "crps_climo_train": round(crps_clim_tr, 5),
            "crps_climo_test": round(crps_clim_te, 5),
            "crpss_trainclimo": round(cr_tr, 4),
            "crpss_testclimo": round(cr_te, 4),
            "delta": round(cr_te - cr_tr, 4),
            "published_trainclimo": PUBLISHED[L],
            "test_climo": [round(float(x), 4) for x in te_climo],
            "n_valid_px": int(V),
        }
        print(f"{L:>4d} | {crps_model:>10.5f} {crps_clim_tr:>12.5f} {crps_clim_te:>12.5f} | "
              f"{cr_tr:>+9.4f} {PUBLISHED[L]:>7.3f} {cr_te:>+9.4f} {cr_te-cr_tr:>+8.4f}")
    print("=" * 104)
    print("CRPS = raw score (numerator); CRPSS = 1 - CRPS_model/CRPS_climo.")
    print("train-climo = published/operational reference; test-climo = oracle sensitivity bound.")

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/ensemble_crpss_climo.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved -> experiments/ensemble_crpss_climo.json")


if __name__ == "__main__":
    main()
