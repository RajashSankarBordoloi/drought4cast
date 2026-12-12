#!/bin/bash
#SBATCH --job-name=dm2_notify
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:02:00
#SBATCH --output=jobs/logs/notify_%j.out

# Called via:  sbatch --dependency=afterany:JOBID notify_job.sh LOG_FILE JOBID

LOG_FILE="$1"
JOB_ID="$2"

cd "${SLURM_SUBMIT_DIR:-.}"
bash jobs/notify.sh "$LOG_FILE" "$JOB_ID"
