#!/bin/bash
# submit_ablations.sh — Submit all A1-A5 ablation jobs + bar re-run.
#
# Single-seed (42), all three leads, val set.
# Bar is re-run with the new preprocessed file (FIX A+B) so comparisons
# are apples-to-apples.
#
# Usage: bash jobs/submit_ablations.sh [dry]
#   dry  = print commands without submitting

set -e
DRY="${1:-}"
SUBMIT="./submit.sh"

run() {
    echo "  >> $*"
    if [ -z "$DRY" ]; then
        $SUBMIT "$@"
    fi
}

echo "======================================================"
echo "  Ablation submission (seed=42, leads 1/2/3)"
echo "  dry=${DRY:-no}"
echo "======================================================"

# ── Bar (mamba_dual baseline, new preprocessing) ──────────────────────────────
echo ""
echo "[BAR] mamba_dual, seed=42"
for lead in 1 2 3; do
    run python train.py --backbone mamba_dual --lead $lead --seed 42 \
        --exp_tag abl_bar_lead${lead}
done

# ── A1: Single-stream vs dual-stream ─────────────────────────────────────────
echo ""
echo "[A1] mamba_single (no dual-stream Kalman fusion)"
for lead in 1 2 3; do
    run python train.py --backbone mamba_single --lead $lead --seed 42 \
        --exp_tag abl_A1_single_lead${lead}
done

# ── A2: No TC channels ────────────────────────────────────────────────────────
echo ""
echo "[A2] no_tc_channels (zero El-Nino/IOD/PDO/MJO inputs)"
for lead in 1 2 3; do
    run python train.py --backbone mamba_dual --no_tc_channels --lead $lead --seed 42 \
        --exp_tag abl_A2_no_tc_lead${lead}
done

# ── A3: No month encoding ─────────────────────────────────────────────────────
echo ""
echo "[A3] no_month_enc (zero cyclic month channels)"
for lead in 1 2 3; do
    run python train.py --backbone mamba_dual --no_month_enc --lead $lead --seed 42 \
        --exp_tag abl_A3_no_month_lead${lead}
done

# ── A4: Focal-only loss (no ordinal/RPS term) ─────────────────────────────────
echo ""
echo "[A4] no_ordinal (focal loss only, lambda=0.0)"
for lead in 1 2 3; do
    run python train.py --backbone mamba_dual --no_ordinal --lead $lead --seed 42 \
        --exp_tag abl_A4_no_ordinal_lead${lead}
done

# ── A5: seq_len sweep ────────────────────────────────────────────────────────
# seq_len=6 is the bar; test 3 (shorter), 9, 12 (IOD 12-month lead motivated)
echo ""
echo "[A5] seq_len=3 (shorter lookback)"
for lead in 1 2 3; do
    run python train.py --backbone mamba_dual --seq_len 3 --lead $lead --seed 42 \
        --exp_tag abl_A5_seq3_lead${lead}
done

echo ""
echo "[A5] seq_len=9"
for lead in 1 2 3; do
    run python train.py --backbone mamba_dual --seq_len 9 --lead $lead --seed 42 \
        --exp_tag abl_A5_seq9_lead${lead}
done

echo ""
echo "[A5] seq_len=12 (IOD 12-month lead motivated)"
for lead in 1 2 3; do
    run python train.py --backbone mamba_dual --seq_len 12 --lead $lead --seed 42 \
        --exp_tag abl_A5_seq12_lead${lead}
done

echo ""
echo "======================================================"
echo "  Total: 24 jobs submitted"
echo "  Monitor: ./jobs/check.sh"
echo "  Results: python scripts/compare_ablations.py"
echo "======================================================"
