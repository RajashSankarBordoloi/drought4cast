# tests/test_audit_alignment.py
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml

CITED = "docs/alignment_audit/cited_values.yaml"
REQUIRED_KEYS = {"artifact", "tier", "source_script", "input", "source_ref", "metrics"}
VALID_TIERS = {"H", "A", "V", "X"}

def test_cited_values_schema():
    with open(CITED) as f:
        rows = yaml.safe_load(f)
    assert isinstance(rows, list) and len(rows) >= 5
    for r in rows:
        assert REQUIRED_KEYS <= set(r), f"missing keys in {r.get('artifact')}"
        assert r["tier"] in VALID_TIERS
        assert isinstance(r["metrics"], dict) and r["metrics"]
        for k, v in r["metrics"].items():
            assert isinstance(v, (int, float)), f"{r['artifact']}:{k} not numeric"
