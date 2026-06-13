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
from training.metrics import crpss, empirical_class_probs, CLIMO_PROBS  # noqa: E402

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
    out = {"train_climo": [float(x) for x in CLIMO_PROBS], "leads": {}}
    print("ENS-cal (deployed 5-seed calibrated ensemble) — CRPSS sensitivity to reference climatology")
    print("=" * 90)
    print(f"{'Lead':>4s} {'train-climo':>12s} {'(published)':>12s} {'test-climo':>12s} "
          f"{'Δ':>8s}  {'test rates [SEV,MOD,ND]':>28s}")
    for L in LEADS:
        logits, tgt = load_logits_targets(L)
        cr_tr = crpss(logits, tgt)                      # default = train CLIMO_PROBS
        te_climo = empirical_class_probs(tgt)
        cr_te = crpss(logits, tgt, climo=te_climo)
        out["leads"][L] = {
            "crpss_trainclimo": round(cr_tr, 4),
            "crpss_testclimo": round(cr_te, 4),
            "delta": round(cr_te - cr_tr, 4),
            "published_trainclimo": PUBLISHED[L],
            "test_climo": [round(float(x), 4) for x in te_climo],
        }
        print(f"{L:>4d} {cr_tr:>12.4f} {PUBLISHED[L]:>12.3f} {cr_te:>12.4f} "
              f"{cr_te-cr_tr:>+8.4f}  {str([round(float(x),3) for x in te_climo]):>28s}")
    print("=" * 90)
    print("train-climo = published/operational reference; test-climo = oracle sensitivity bound.")

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/ensemble_crpss_climo.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved -> experiments/ensemble_crpss_climo.json")


if __name__ == "__main__":
    main()
