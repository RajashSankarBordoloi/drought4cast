#!/bin/bash
# submit.sh — Submit a training or evaluation command to a SLURM cluster.
#
# Usage:
#   ./submit.sh python train.py --lead 1 --seed 42
#   ./submit.sh python train_multiseed.py --lead 1
#
# Logs : jobs/logs/<script>_<timestamp>_<jobid>.out / .err
# Check: ./jobs/check.sh

set -e

# Cluster settings: override any of these in the environment.
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-mamba}"
PARTITION="${PARTITION:-production}"
NOTIFY="${NOTIFY:-0}"   # 1 = start jobs/watch_job.sh (Telegram progress updates; needs jobs/tg.sh credentials)

# ── Validate ──────────────────────────────────────────────────────────────────
if [ $# -eq 0 ] || [ "$1" = "--help" ] || [ "$1" = "-h" ]; then
    echo ""
    echo "Usage: ./submit.sh python <script.py> [args...]"
    echo ""
    echo "  Examples:"
    echo "    ./submit.sh python train.py --lead 1 --seed 42"
    echo "    ./submit.sh python train_multiseed.py --lead 1"
    echo "    ./submit.sh python train_multiseed.py --lead 2"
    echo ""
    echo "  Monitor: tail -f jobs/logs/<name>_<jobid>.out"
    echo "  Status:  ./jobs/check.sh"
    echo ""
    exit 0
fi

if [ "$1" != "python" ]; then
    echo "Error: command must start with 'python'. Got: $1"
    exit 1
fi

# ── Job metadata ──────────────────────────────────────────────────────────────
SCRIPT=$(basename -- "${2:-job}" .py)
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_PREFIX="${PROJECT_DIR}/jobs/logs/${SCRIPT}_${TIMESTAMP}"

# ── Build the job script ───────────────────────────────────────────────────────
# Key design: the command ($@) is appended with printf '%q' OUTSIDE any heredoc
# so that shell quoting is never corrupted by heredoc expansion.

JOB_SCRIPT=$(mktemp /tmp/dm2_job_XXXXXX.sh)

# Part 1 — SBATCH directives (unquoted heredoc: $SCRIPT and $LOG_PREFIX expand now)
cat > "${JOB_SCRIPT}" << HEADER
#!/bin/bash
#SBATCH --partition=${PARTITION}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=dm2_${SCRIPT}
#SBATCH --output=${LOG_PREFIX}_%j.out
#SBATCH --error=${LOG_PREFIX}_%j.err
HEADER

# Part 2 — Static setup (quoted heredoc: $(date) and $(hostname) run at job time)
cat >> "${JOB_SCRIPT}" << SETUP

source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
cd "${PROJECT_DIR}"
export MKL_THREADING_LAYER=GNU
SETUP
cat >> "${JOB_SCRIPT}" << 'SETUP'

echo "[Job] Started at $(date)"
echo "[Job] Node:    $(hostname)"
SETUP

# Part 3 — Print the command (appended directly, no heredoc)
echo -n 'echo "[Job] Command: ' >> "${JOB_SCRIPT}"
printf '%q '  "$@"               >> "${JOB_SCRIPT}"
echo '"'                         >> "${JOB_SCRIPT}"
echo 'echo "-----------------------------------------------"' >> "${JOB_SCRIPT}"

# Part 4 — The actual command (properly quoted, appended directly)
printf '%q ' "$@" >> "${JOB_SCRIPT}"
echo ""           >> "${JOB_SCRIPT}"

# Part 5 — Footer (quoted heredoc)
cat >> "${JOB_SCRIPT}" << 'FOOTER'
EXIT_CODE=$?
echo "-----------------------------------------------"
echo "[Job] Finished at $(date) (exit code: ${EXIT_CODE})"
exit ${EXIT_CODE}
FOOTER

# ── Submit ────────────────────────────────────────────────────────────────────
JOB_ID=$(sbatch --parsable "${JOB_SCRIPT}")
rm -f "${JOB_SCRIPT}"

LOG_FILE="${LOG_PREFIX}_${JOB_ID}.out"

# Optional watcher on the login node (progress notifications), off by default
WATCH_PID="off"
if [ "${NOTIFY}" = "1" ]; then
    LABEL="${SCRIPT} $(echo "$@" | grep -oP '\-\-backbone \S+|\-\-lead \S+|\-\-exp_tag \S+|\-\-no_\S+|\-\-seq_len \S+' | tr '\n' ' ')"
    nohup bash "${PROJECT_DIR}/jobs/watch_job.sh" \
        "${JOB_ID}" "${LOG_FILE}" "${LABEL}" \
        > "${PROJECT_DIR}/jobs/logs/watch_${JOB_ID}.log" 2>&1 &
    WATCH_PID=$!
fi

echo ""
echo "  Submitted  job ${JOB_ID}"
echo "  Watcher    ${WATCH_PID}"
echo "  Command  : $*"
echo "  Logs     : ${LOG_FILE}"
echo "             ${LOG_PREFIX}_${JOB_ID}.err"
echo ""
echo "  Monitor  : tail -f ${LOG_FILE}"
echo "  Status   : ./jobs/check.sh"
echo "  Cancel   : scancel ${JOB_ID}"
