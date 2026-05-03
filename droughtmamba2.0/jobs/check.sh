#!/bin/bash
# jobs/check.sh — Show status of all droughtmamba2.0 SLURM jobs.
#
# Usage: ./jobs/check.sh

echo ""
echo "=== Running / Pending droughtmamba2.0 jobs ==="
squeue --user="$(whoami)" --Format="JobID:10,Name:22,State:10,TimeUsed:12,NumNodes:5,Reason:20" \
    | grep -E "JOBID|dm2_" || echo "  (none)"

echo ""
echo "=== Recent completed jobs (last 24h) ==="
sacct --user="$(whoami)" \
      --starttime="$(date -d '24 hours ago' +%Y-%m-%dT%H:%M:%S 2>/dev/null || date -v-24H +%Y-%m-%dT%H:%M:%S)" \
      --format="JobID%-10,JobName%-22,State%-12,Elapsed%-10,End%-20" \
      --noheader \
    | grep "dm2_" || echo "  (none)"

echo ""
echo "=== Log files (most recent first) ==="
ls -lt jobs/logs/*.out 2>/dev/null | head -10 | awk '{print "  " $NF}' || echo "  (none yet)"
echo ""
