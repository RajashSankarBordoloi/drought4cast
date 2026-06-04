#!/bin/bash
# submit_ib13_5seed.sh — 5-seed confirmatory run for IB-1+IB-3 combined.
#
# IB-1 single-seed: +0.013 at L3, +0.004 at L1
# IB-3 single-seed: +0.010 at L3, +0.001 at L1
# Both channels are complementary; this run tests them combined.
#
# 5 seeds × 3 leads = 15 jobs.
#
# Usage: bash jobs/submit_ib13_5seed.sh [dry]

set -e
DRY="${1:-}"
SUBMIT="./submit.sh"
SMOOTH="data/processed/smp_smooth_650km.npz"

run() {
    echo "  >> $*"
    if [ -z "$DRY" ]; then
        $SUBMIT "$@"
    fi
}

echo "======================================================"
echo "  IB-1+IB-3 combined confirmatory (5-seed, leads 1/2/3)"
echo "  dry=${DRY:-no}"
echo "======================================================"

for seed in 42 43 44 45 46; do
    echo ""
    echo "[seed=${seed}]"
    for lead in 1 2 3; do
        run python train.py --backbone mamba_dual \
            --smp_smooth_file $SMOOTH \
            --vpd_smp_interaction \
            --lead $lead --seed $seed \
            --exp_tag ib13_seed${seed}_lead${lead}
    done
done

echo ""
echo "======================================================"
echo "  Total: 15 jobs"
echo "  Results: python scripts/eval_ib13.py"
echo "======================================================"
