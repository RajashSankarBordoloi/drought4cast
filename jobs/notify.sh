#!/bin/bash
# jobs/notify.sh — Parse training log and send final results via Telegram.
#
# Called automatically by watch_job.sh after the job finishes.
# Also callable manually:
#   bash jobs/notify.sh jobs/logs/train_*.out 46934

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
TG="${PROJECT_DIR}/jobs/tg.sh"

LOG_FILE="$1"
JOB_ID="${2:-unknown}"

tg_text() { bash "$TG" text "$1"; }
tg_image() { bash "$TG" image "$1" "$2"; }

if [[ ! -f "$LOG_FILE" ]]; then
    tg_text "⚠️ <b>Job ${JOB_ID}</b> — log file not found: $LOG_FILE"
    exit 1
fi

# Detect mode
if grep -q "MULTI-SEED SUMMARY" "$LOG_FILE"; then
    MODE="multiseed"
elif grep -q "MultiTask Training" "$LOG_FILE"; then
    MODE="multitask"
elif grep -q "TEST SET EVALUATION" "$LOG_FILE"; then
    MODE="single"
elif grep -q "\[Test evaluation\]" "$LOG_FILE"; then
    MODE="single"
elif grep -qiE "error|traceback|exception" "$LOG_FILE"; then
    MODE="failed"
else
    MODE="stopped"
fi

# ── Multi-seed ────────────────────────────────────────────────────────────────
if [[ "$MODE" == "multiseed" ]]; then
    N_SEEDS=$(grep "MULTI-SEED SUMMARY" "$LOG_FILE" | grep -oP '[0-9]+(?= seeds)')
    ELAPSED=$(grep "MULTI-SEED SUMMARY" "$LOG_FILE" | grep -oP '[0-9.]+ min')

    SEED_LINES=$(grep -E "Seed [0-9]+  T=" "$LOG_FILE" | sed 's/^  *//')
    SEED_TABLE=""
    while IFS= read -r line; do
        SEED=$(echo "$line" | grep -oP 'Seed \K[0-9]+')
        T=$(echo    "$line" | grep -oP 'T=\K[0-9.]+')
        HSS=$(echo  "$line" | grep -oP 'raw_hss=\K[0-9.]+')
        CRPSS=$(echo "$line" | grep -oP 'cal_crpss=\K[0-9.]+')
        F1=$(echo   "$line" | grep -oP 'cal_f1_sev=\K[0-9.]+')
        SEED_TABLE+="${SEED}  T=${T}  HSS=${HSS}  CRPSS=${CRPSS}  f1_sev=${F1}"$'\n'
    done <<< "$SEED_LINES"

    CAL_BLOCK=$(awk '/Calibrated \(T-scaled\)/,/^=====/' "$LOG_FILE")
    CAL_HSS=$(echo   "$CAL_BLOCK" | grep -w "hss"     | grep -oP '[0-9.]+\s*±\s*[0-9.]+' | head -1)
    CAL_F1=$(echo    "$CAL_BLOCK" | grep "f1_sev"     | grep -oP '[0-9.]+\s*±\s*[0-9.]+' | head -1)
    CAL_REC=$(echo   "$CAL_BLOCK" | grep "recall_sev" | grep -oP '[0-9.]+\s*±\s*[0-9.]+' | head -1)
    CAL_CRPSS=$(echo "$CAL_BLOCK" | grep -w "crpss"   | grep -oP '[0-9.]+\s*±\s*[0-9.]+' | head -1)

    MSG="✅ <b>drought4cast — ${N_SEEDS:-?}-seed COMPLETE</b>  (${ELAPSED:-?})
Job: ${JOB_ID}

<b>Test results (mean ± std, T-calibrated)</b>
HSS:        <code>${CAL_HSS:-n/a}</code>
f1_sev:     <code>${CAL_F1:-n/a}</code>
recall_sev: <code>${CAL_REC:-n/a}</code>
CRPSS:      <code>${CAL_CRPSS:-n/a}</code>

<b>Per-seed</b>
<pre>${SEED_TABLE}</pre>
<b>Baselines</b>
DroughtMamba 31ch:  HSS=0.415±0.005  CRPSS=0.391
PixelGRU (d4cast):  HSS=0.420±0.018  CRPSS=0.416"

# ── Multi-task single run ─────────────────────────────────────────────────────
elif [[ "$MODE" == "multitask" ]]; then
    BEST_MEAN_HSS=$(grep "Best saved" "$LOG_FILE" | grep -oP '(?:mean_)?hss=\K[0-9.]+' | sort -n | tail -1)
    BEST_EP=$(grep "Best saved" "$LOG_FILE" | tail -1 | grep -oP 'Ep \K[0-9]+' 2>/dev/null || echo "?")

    # Parse test evaluation block
    TEST_BLOCK=$(sed -n '/\[Test evaluation\]/,$ p' "$LOG_FILE")
    L1_HSS=$(echo   "$TEST_BLOCK" | grep "Lead 1:" | grep -oP 'hss=\K[-0-9.]+')
    L1_CRPSS=$(echo "$TEST_BLOCK" | grep "Lead 1:" | grep -oP 'crpss=\K[-0-9.]+')
    L1_F1=$(echo    "$TEST_BLOCK" | grep "Lead 1:" | grep -oP 'f1_sev=\K[-0-9.]+')
    L1_REC=$(echo   "$TEST_BLOCK" | grep "Lead 1:" | grep -oP 'recall_sev=\K[-0-9.]+')
    L2_HSS=$(echo   "$TEST_BLOCK" | grep "Lead 2:" | grep -oP 'hss=\K[-0-9.]+')
    L2_CRPSS=$(echo "$TEST_BLOCK" | grep "Lead 2:" | grep -oP 'crpss=\K[-0-9.]+')
    L2_F1=$(echo    "$TEST_BLOCK" | grep "Lead 2:" | grep -oP 'f1_sev=\K[-0-9.]+')
    L3_HSS=$(echo   "$TEST_BLOCK" | grep "Lead 3:" | grep -oP 'hss=\K[-0-9.]+')
    L3_CRPSS=$(echo "$TEST_BLOCK" | grep "Lead 3:" | grep -oP 'crpss=\K[-0-9.]+')
    L3_F1=$(echo    "$TEST_BLOCK" | grep "Lead 3:" | grep -oP 'f1_sev=\K[-0-9.]+')
    MEAN_HSS=$(echo  "$TEST_BLOCK" | grep "Mean HSS:"  | grep -oP 'Mean HSS:\s*\K[-0-9.]+')
    MEAN_CRPSS=$(echo "$TEST_BLOCK" | grep "Mean CRPSS:" | grep -oP 'Mean CRPSS:\s*\K[-0-9.]+')

    # Final Kendall log_vars (shows how weights settled)
    FINAL_LOGVARS=$(grep "^Ep " "$LOG_FILE" | tail -1 | grep -oP 'log_vars=\K\[.*?\]')

    MODEL_NAME=$(grep "\[Model\]" "$LOG_FILE" | head -1 | grep -oP '\[Model\] \K\S+' || echo "MultiTask")
    MSG="✅ <b>${MODEL_NAME} — COMPLETE</b>
Job: ${JOB_ID}

<b>Test set (raw, best ckpt ep ${BEST_EP:-?})</b>
<pre>Lead  HSS     CRPSS    f1_sev
 1    ${L1_HSS:-n/a}   ${L1_CRPSS:-n/a}   ${L1_F1:-n/a}
 2    ${L2_HSS:-n/a}   ${L2_CRPSS:-n/a}   ${L2_F1:-n/a}
 3    ${L3_HSS:-n/a}   ${L3_CRPSS:-n/a}   ${L3_F1:-n/a}</pre>
Mean HSS: <code>${MEAN_HSS:-n/a}</code>   Mean CRPSS: <code>${MEAN_CRPSS:-n/a}</code>
Kendall log_vars: <code>${FINAL_LOGVARS:-n/a}</code>

<b>Baselines (mamba_dual, lead=1)</b>
HSS=0.4488±0.003  CRPSS=0.3697±0.013  (5-seed cal)"

# ── Single seed ───────────────────────────────────────────────────────────────
elif [[ "$MODE" == "single" ]]; then
    BEST_VAL_HSS=$(grep "Best saved" "$LOG_FILE" | grep -oP 'hss=\K[0-9.]+' | sort -n | tail -1)
    BEST_VAL_F1=$( grep "Best saved" "$LOG_FILE" | grep -oP 'f1_sev=\K[0-9.]+' | sort -n | tail -1)
    BEST_EP=$(grep "Best saved" "$LOG_FILE" | tail -1 | grep -oP 'Ep \K[0-9]+' 2>/dev/null || \
              grep "^Ep " "$LOG_FILE" | grep -A1 "Best saved" | grep -oP 'Ep \K[0-9]+' | tail -1)

    TEST_BLOCK=$(grep -A10 "TEST SET EVALUATION" "$LOG_FILE")
    TEST_HSS=$(echo   "$TEST_BLOCK" | grep -oP 'hss.*?:\s*\K[0-9.]+' | head -1)
    TEST_CRPSS=$(echo "$TEST_BLOCK" | grep -oP 'crpss.*?:\s*\K[-0-9.]+' | head -1)
    TEST_F1=$(echo    "$TEST_BLOCK" | grep -oP 'f1_sev.*?:\s*\K[0-9.]+' | head -1)
    TEST_REC=$(echo   "$TEST_BLOCK" | grep -oP 'recall_sev.*?:\s*\K[0-9.]+' | head -1)
    TEMP_T=$(grep "Temperature" "$LOG_FILE" | grep -oP 'T=\K[0-9.]+' | tail -1)

    MSG="✅ <b>drought4cast — single seed COMPLETE</b>
Job: ${JOB_ID}

<b>Val (best ckpt)</b>
HSS: <code>${BEST_VAL_HSS:-n/a}</code>   f1_sev: <code>${BEST_VAL_F1:-n/a}</code>

<b>Test (raw, T=${TEMP_T:-?})</b>
HSS:        <code>${TEST_HSS:-n/a}</code>
f1_sev:     <code>${TEST_F1:-n/a}</code>
recall_sev: <code>${TEST_REC:-n/a}</code>
CRPSS:      <code>${TEST_CRPSS:-n/a}</code>

<b>Baselines</b>
DroughtMamba 31ch:  HSS=0.416  f1_sev=0.375
PixelGRU (d4cast):  HSS=0.420  CRPSS=0.416"

# ── Failed / stopped ──────────────────────────────────────────────────────────
else
    LAST_EP=$(grep "^Ep " "$LOG_FILE" | tail -1)
    LAST_ERR=$(grep -iE "error|traceback" "$LOG_FILE" | tail -2)
    STATUS=$([ "$MODE" = "failed" ] && echo "FAILED ❌" || echo "STOPPED ⚠️")
    MSG="<b>drought4cast — ${STATUS}</b>
Job: ${JOB_ID}

Last epoch: <code>${LAST_EP:-none}</code>
${LAST_ERR}
Log: jobs/logs/$(basename "$LOG_FILE")"
fi

tg_text "$MSG"

# Send log file as document for easy download
bash "$TG" document "$LOG_FILE" "Full log — Job ${JOB_ID}" 2>/dev/null

echo "[notify] Sent to Telegram (mode=${MODE}, job=${JOB_ID})"
