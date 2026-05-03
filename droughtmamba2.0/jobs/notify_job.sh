#!/bin/bash
#SBATCH --job-name=dm2_notify
#SBATCH --partition=production
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:02:00
#SBATCH --output=/home/rajashb/drought4cast/droughtmamba2.0/jobs/logs/notify_%j.out

# Called via:  sbatch --dependency=afterany:JOBID notify_job.sh LOG_FILE JOBID

LOG_FILE="$1"
JOB_ID="$2"

cd /home/rajashb/drought4cast/droughtmamba2.0
bash jobs/notify.sh "$LOG_FILE" "$JOB_ID"
