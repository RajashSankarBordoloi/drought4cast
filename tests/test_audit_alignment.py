# tests/test_audit_alignment.py
from __future__ import annotations
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import yaml

CITED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "alignment_audit", "cited_values.yaml")
REQUIRED_KEYS = {"artifact", "tier", "source_script", "input", "source_ref", "metrics"}
VALID_TIERS = {"H", "A", "V", "X"}
EXPECTED_ARTIFACTS = {
    "experiments/eval_ensemble_5seed.json",
    "baselines_comparison_row_mamba_dual",
    "elevated_risk_onset_auc",
    "bar5_per_seed",
    "ensemble_uncertainty_std",
}

def test_cited_values_schema():
    with open(CITED) as f:
        rows = yaml.safe_load(f)
    assert isinstance(rows, list)
    present = {r["artifact"] for r in rows}
    assert EXPECTED_ARTIFACTS <= present, f"missing artifacts: {EXPECTED_ARTIFACTS - present}"
    for r in rows:
        assert REQUIRED_KEYS <= set(r), f"missing keys in {r.get('artifact')}"
        assert r["tier"] in VALID_TIERS
        assert isinstance(r["metrics"], dict) and r["metrics"]
        for k, v in r["metrics"].items():
            assert isinstance(v, (int, float)), f"{r['artifact']}:{k} not numeric"
            assert re.match(r"^[a-z0-9_]+_l[123]$", k), f"{r['artifact']}:{k} not <name>_l<lead>"


@pytest.mark.parametrize("lead,crpss_cited", [(1, 0.382), (2, 0.203), (3, 0.139)])
def test_npz_recompute_matches_published_crpss(lead, crpss_cited):
    from scripts.audit_recompute import recompute_h_tier
    m = recompute_h_tier(lead)
    assert abs(m["crpss"] - crpss_cited) <= 1e-3, f"L{lead} crpss {m['crpss']} vs {crpss_cited}"


def test_verdict_logic():
    from scripts.audit_alignment import verdict
    assert verdict(0.3820, 0.382, tier="H") == "ALIGNED"     # within 1e-3
    assert verdict(0.300, 0.382, tier="H") == "STALE"        # outside tol
    assert verdict(None, 0.382, tier="A") == "UNVERIFIABLE"  # no recomputed value


def test_recompute_a_tier_from_bar5_constants():
    # A-tier per-seed numbers verify against the in-repo BAR5 dict (provenance check).
    from scripts.audit_alignment import _recompute_for
    row = {"artifact": "bar5_per_seed",
           "metrics": {"hss_l1": 0.4488, "crpss_l3": 0.109}}
    out = _recompute_for(row)
    assert out["hss_l1"] is not None and abs(out["hss_l1"] - 0.4488) <= 1e-3
    assert out["crpss_l3"] is not None and abs(out["crpss_l3"] - 0.109) <= 1e-3


def test_recompute_onset_auc_pinned_to_bar5():
    # onset-vs-control AUC == BAR5[lead]["auc"] (same published quantity).
    from scripts.audit_alignment import _recompute_for
    row = {"artifact": "elevated_risk_onset_auc",
           "metrics": {"onset_auc_l1": 0.892, "onset_auc_l3": 0.805}}
    out = _recompute_for(row)
    assert out["onset_auc_l1"] is not None and abs(out["onset_auc_l1"] - 0.892) <= 1e-3
    assert out["onset_auc_l3"] is not None and abs(out["onset_auc_l3"] - 0.805) <= 1e-3


def test_recompute_baselines_row_from_bar5():
    # The relabelled (A-tier) baselines mamba_dual row verifies against BAR5 hss.
    from scripts.audit_alignment import _recompute_for
    row = {"artifact": "baselines_comparison_row_mamba_dual",
           "metrics": {"hss_l1": 0.449, "hss_l2": 0.272, "hss_l3": 0.178}}
    out = _recompute_for(row)
    for k, c in row["metrics"].items():
        assert out[k] is not None and abs(out[k] - c) <= 1e-3, f"{k}: {out[k]} vs {c}"


def test_recompute_v_tier_psev_std_from_npz():
    # V-tier seed-spread recomputed from experiments/ensemble_uncertainty_lead{L}.npz.
    from scripts.audit_alignment import _recompute_for
    row = {"artifact": "ensemble_uncertainty_std",
           "metrics": {"psev_std_l1": 0.010, "psev_std_l2": 0.014, "psev_std_l3": 0.017}}
    out = _recompute_for(row)
    for k, c in row["metrics"].items():
        assert out[k] is not None and abs(out[k] - c) <= 1e-3, f"{k}: {out[k]} vs {c}"


import numpy as np


@pytest.mark.parametrize("lead", [1, 2, 3])
def test_npz_exposes_reliability_fields(lead):
    # Figure regen (Task 6) reads the deployed npz, not a checkpoint forward pass:
    # probs_sev (calibrated ENS) vs (true_class==0) over land must be well-formed.
    d = np.load(f"predictions_mamba_dual_lead{lead}.npz", allow_pickle=True)
    p = d["probs_sev"][:, d["mask"]].ravel()
    assert p.size > 0 and p.min() >= 0.0 and p.max() <= 1.0
    lbl = (d["true_class"][:, d["mask"]] == 0)
    assert lbl.shape == d["probs_sev"][:, d["mask"]].shape  # aligned land pixels


@pytest.mark.parametrize("lead", [1, 2, 3])
def test_npz_exposes_spatial_fields(lead):
    # spatial_skill_maps needs deployed pred_class + true_class for per-pixel HSS.
    d = np.load(f"predictions_mamba_dual_lead{lead}.npz", allow_pickle=True)
    assert set(np.unique(d["pred_class"][:, d["mask"]])) <= {0, 1, 2}
    assert set(np.unique(d["true_class"][:, d["mask"]])) <= {0, 1, 2}


def test_ensemble_elevated_risk_matches_cal_ensemble_anchor():
    # Known-answer: the ENS-cal elevated-risk recompute's full-test recall/FAR@0.20
    # from the npz must reproduce the cal_ensemble row already in
    # experiments/eval_thr_calibrated.json (proves npz P(SEV) == deployed ENS-cal).
    from scripts.eval_elevated_risk_ensemble import full_test_threshold_metrics
    m = full_test_threshold_metrics(1)[0.20]
    assert abs(m["recall"] - 0.6459) <= 1e-3, m
    assert abs(m["far"] - 0.0419) <= 1e-3, m
    assert abs(m["prec"] - 0.3533) <= 1e-3, m


def test_temporal_enso_partition_counts():
    # Structural known-answer: promoting to ENS-cal must NOT change the ENSO partition
    # (only the HSS values). Lead-1 published counts: LaNina 27 / ElNino 7 / Neutral 37.
    from scripts.temporal_stratification import stratify
    ph = stratify(1)["phase_hss"]
    assert ph["LaNina"]["n"] == 27, ph
    assert ph["ElNino"]["n"] == 7, ph
    assert ph["Neutral"]["n"] == 37, ph
