# scripts/audit_alignment.py
"""Read-only paper-artifact alignment audit.

For each claimed value in docs/alignment_audit/cited_values.yaml, recompute it via
the tier's canonical source and diff. Emits docs/alignment_audit/matrix.{md,json}.
NEVER modifies any artifact.

Run from the repo root: `conda activate mamba && python scripts/audit_alignment.py`.
"""
from __future__ import annotations
import os, sys, json
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.audit_recompute import recompute_h_tier  # noqa: E402

TOL = 1e-3
CITED = "docs/alignment_audit/cited_values.yaml"
OUT_MD = "docs/alignment_audit/matrix.md"
OUT_JSON = "docs/alignment_audit/matrix.json"


def verdict(recomputed, cited, tier: str) -> str:
    if recomputed is None:
        return "UNVERIFIABLE"
    return "ALIGNED" if abs(recomputed - cited) <= TOL else "STALE"


def _recompute_for(row: dict) -> dict:
    """Return {metric_key: recomputed_value_or_None} for one artifact row.

    H-tier headline ensemble metrics are recomputed from the npz. Every other
    metric is left None here (filled from committed JSON/constants in a follow-up
    iteration) so the matrix surfaces them as UNVERIFIABLE until a trusted path
    is pinned — this is intentional: it forces an explicit decision per number.
    """
    out = {}
    is_headline_ens = row["artifact"] == "experiments/eval_ensemble_5seed.json"
    cache = {}
    for key, _cited in row["metrics"].items():
        rec = None
        if is_headline_ens and "_l" in key:
            name, lead = key.rsplit("_l", 1)
            lead = int(lead)
            cache.setdefault(lead, recompute_h_tier(lead))
            metric_map = {"crpss": "crpss", "hss": "hss", "auc": "auc", "f1sev": "f1sev"}
            if name in metric_map:
                rec = cache[lead][metric_map[name]]
        out[key] = rec
    return out


def build_rows():
    with open(CITED) as f:
        cited_rows = yaml.safe_load(f)
    matrix = []
    for row in cited_rows:
        recomputed = _recompute_for(row)
        for key, cited_val in row["metrics"].items():
            rec = recomputed.get(key)
            matrix.append({
                "artifact": row["artifact"],
                "tier": row["tier"],
                "source_script": row["source_script"],
                "input": row["input"],
                "metric": key,
                "cited": cited_val,
                "recomputed": None if rec is None else round(rec, 4),
                "delta": None if rec is None else round(abs(rec - cited_val), 4),
                "verdict": verdict(rec, cited_val, row["tier"]),
            })
    return matrix


def write_matrix(matrix):
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(matrix, f, indent=2)
    cols = ["artifact", "tier", "metric", "cited", "recomputed", "delta", "verdict"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in matrix:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    from collections import Counter
    tally = Counter(r["verdict"] for r in matrix)
    lines += ["", "## Tally", ""] + [f"- {k}: {v}" for k, v in sorted(tally.items())]
    with open(OUT_MD, "w") as f:
        f.write("# Alignment audit matrix\n\n" + "\n".join(lines) + "\n")


def main():
    matrix = build_rows()
    write_matrix(matrix)
    from collections import Counter
    tally = Counter(r["verdict"] for r in matrix)
    print(f"wrote {OUT_MD} / {OUT_JSON}  ({len(matrix)} rows)  tally={dict(tally)}")


if __name__ == "__main__":
    main()
