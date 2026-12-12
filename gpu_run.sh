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

# Cluster settings: override any of these in the environment.
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-mamba}"
PARTITION="${PARTITION:-production}"

# Write everything to a temp script on the shared NFS filesystem
# (/tmp is local to each node — use the project dir which all nodes can see)
TMPSCRIPT="${PROJECT_DIR}/.gpu_run_$$.sh"

# Part 1 — static setup (quoted heredoc: runs at job time)
cat > "${TMPSCRIPT}" << SETUP
#!/bin/bash
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
cd "${PROJECT_DIR}"
export MKL_THREADING_LAYER=GNU
SETUP

# Part 2 — the actual command (properly shell-quoted, appended outside heredoc)
printf '%q ' "$@" >> "${TMPSCRIPT}"
echo ""           >> "${TMPSCRIPT}"

# Run on a GPU node and block until done
srun \
    --partition="${PARTITION}" \
    --gres=gpu:1 \
    --cpus-per-task=4 \
    --mem=16G \
    --time=00:10:00 \
    bash "${TMPSCRIPT}"

rm -f "${TMPSCRIPT}"
