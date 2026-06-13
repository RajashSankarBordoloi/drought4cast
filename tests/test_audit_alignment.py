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
