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
from scripts.audit_recompute import recompute_h_tier, recompute_psev_std  # noqa: E402

TOL = 1e-3
CITED = "docs/alignment_audit/cited_values.yaml"
OUT_MD = "docs/alignment_audit/matrix.md"
OUT_JSON = "docs/alignment_audit/matrix.json"


def verdict(recomputed, cited, tier: str) -> str:
    if recomputed is None:
        return "UNVERIFIABLE"
    return "ALIGNED" if abs(recomputed - cited) <= TOL else "STALE"


# A-tier per-seed numbers are anchored to the in-repo BAR5 constants
# (scripts/eval_ablations_test.py) — the canonical source the results tables copied them
# from. This is a provenance/transcription check, not an independent recompute:
# an independent A-tier recompute needs the per-seed checkpoints, which save an
# unfaithful cfg and CANNOT be rebuilt (see the "BAR5-rebuild GOTCHA" note).
# BAR5[lead]["auc"] is the onset-vs-control AUC (== elevated_risk_onset_auc).
_BAR5_NAME = {"hss": "hss", "crpss": "crpss", "onset_auc": "auc", "auc": "auc"}
_BAR5_ARTIFACTS = {"bar5_per_seed", "baselines_comparison_row_mamba_dual",
                   "elevated_risk_onset_auc"}
_H_NAME = {"crpss": "crpss", "hss": "hss", "auc": "auc", "f1sev": "f1sev"}


def _recompute_for(row: dict) -> dict:
    """Return {metric_key: recomputed_value_or_None} for one artifact row.

    Each tier is recomputed via its canonical source:
      H (headline ensemble) -> independent recompute from the deployed npz.
      A (per-seed / onset)   -> the in-repo BAR5 constants (provenance check; the
                                checkpoints can't be rebuilt — BAR5-rebuild gotcha).
      V (seed spread)        -> independent recompute from the uncertainty npz.
    A key left None surfaces as UNVERIFIABLE — an explicit "no trusted path" flag.
    """
    artifact = row["artifact"]
    is_headline_ens = artifact == "experiments/eval_ensemble_5seed.json"
    is_bar5 = artifact in _BAR5_ARTIFACTS
    is_psev_std = artifact == "ensemble_uncertainty_std"
    is_onset_ens = artifact == "elevated_risk_onset_auc_ensemble"
    bar5 = None
    out = {}
    htier_cache = {}
    onset_cache = {}
    for key, _cited in row["metrics"].items():
        rec = None
        if "_l" in key:
            name, lead = key.rsplit("_l", 1)
            lead = int(lead)
            if is_headline_ens and name in _H_NAME:
                htier_cache.setdefault(lead, recompute_h_tier(lead))
                rec = htier_cache[lead][_H_NAME[name]]
            elif is_bar5 and name in _BAR5_NAME:
                if bar5 is None:
                    from scripts.eval_ablations_test import BAR5  # lazy: heavy import
                    bar5 = BAR5
                rec = bar5[lead][_BAR5_NAME[name]][0]
            elif is_psev_std and name == "psev_std":
                rec = recompute_psev_std(lead)
            elif is_onset_ens and name == "onset_auc":
                if not onset_cache:
                    import json
                    from scripts.eval_elevated_risk_ensemble import evaluate  # lazy
                    onset_cache["on"] = json.load(open("onset_eval_pairs.json"))
                    onset_cache["ct"] = json.load(open("non_onset_eval_pairs.json"))
                    onset_cache["fn"] = evaluate
                rec = onset_cache["fn"](lead, onset_cache["on"], onset_cache["ct"])["auc"]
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
