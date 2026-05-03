#!/bin/bash
# gpu_run.sh — Run a command on a GPU node via srun (blocks, streams output here).
#
# Usage:
#   ./gpu_run.sh python script.py --args
#   ./gpu_run.sh python -c "import torch; print(torch.cuda.is_available())"
#
# Quick tests and verification only (≤ 10 min).
# For long training jobs use ./submit.sh instead.

set -e

PROJECT_DIR="/home/rajashb/drought4cast/droughtmamba2.0"

# Write everything to a temp script on the shared NFS filesystem
# (/tmp is local to each node — use the project dir which all nodes can see)
TMPSCRIPT="${PROJECT_DIR}/.gpu_run_$$.sh"

# Part 1 — static setup (quoted heredoc: runs at job time)
cat > "${TMPSCRIPT}" << 'SETUP'
#!/bin/bash
source /home/rajashb/miniconda3/etc/profile.d/conda.sh
conda activate mamba
cd /home/rajashb/drought4cast/droughtmamba2.0
export MKL_THREADING_LAYER=GNU
SETUP

# Part 2 — the actual command (properly shell-quoted, appended outside heredoc)
printf '%q ' "$@" >> "${TMPSCRIPT}"
echo ""           >> "${TMPSCRIPT}"

# Run on a GPU node and block until done
srun \
    --partition=production \
    --gres=gpu:1 \
    --cpus-per-task=4 \
    --mem=16G \
    --time=00:10:00 \
    bash "${TMPSCRIPT}"

rm -f "${TMPSCRIPT}"
