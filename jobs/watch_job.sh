#!/bin/bash
# jobs/watch_job.sh — Live training watcher. Sends Telegram updates throughout training.
#
# Runs on login node via nohup. Auto-started by submit.sh. Exits when job finishes.
#
# Sends on:
#   - Job starts
#   - New best checkpoint (per-seed)
#   - Every 5 epochs (progress pulse)
#   - Job complete (calls notify.sh for full results + log file)

PROJECT_DIR="/home/rajashb/drought4cast"
TG="${PROJECT_DIR}/jobs/tg.sh"
POLL_INTERVAL=60

JOB_ID="$1"
LOG_FILE="$2"
LABEL="${3:-Job ${JOB_ID}}"

tg() { bash "$TG" text "$1"; }

job_running() {
    for _i in $(seq 1 10); do
        squeue -j "$JOB_ID" -h 2>/dev/null | grep -q . && return 0
        sleep 15
    done
    return 1
}

# Wait for job to start and log to appear
for i in $(seq 1 30); do
    job_running && [[ -f "$LOG_FILE" ]] && break
    sleep 10
done

tg "🚀 <b>drought4cast started</b>
<b>${LABEL}</b>
Job: ${JOB_ID}
Log: $(basename "$LOG_FILE")"

LAST_EPOCH=0
LAST_TOTAL_BEST=0
SEED_BEST_OFFSET=0
LAST_SEED_ORD=0
LAST_PULSE_EPOCH=0

while job_running; do
    sleep "$POLL_INTERVAL"
    [[ ! -f "$LOG_FILE" ]] && continue

    # Detect multi-task mode (V4MultiTaskNet logs "MultiTask Training")
    IS_MULTITASK=$(grep -c "MultiTask Training" "$LOG_FILE" 2>/dev/null | tr -d '[:space:]'); IS_MULTITASK=${IS_MULTITASK:-0}

    # Current seed
    SEED_ORD=$(grep -oP '\(\K[0-9]+(?=/[0-9]+\))' "$LOG_FILE" | tail -1)
    SEED_TOT=$(grep -oP '\([0-9]+/\K[0-9]+(?=\))' "$LOG_FILE" | tail -1)
    SEED_ORD=${SEED_ORD:-1}
    SEED_TOT=${SEED_TOT:-1}

    # Reset per-seed tracking on new seed
    if [[ "$SEED_ORD" -gt "$LAST_SEED_ORD" ]]; then
        SEED_BEST_OFFSET=$LAST_TOTAL_BEST
        LAST_SEED_ORD=$SEED_ORD
        LAST_PULSE_EPOCH=0
    fi

    # Latest epoch
    CURR_LINE=$(grep "^Ep " "$LOG_FILE" | tail -1)
    CURR_EPOCH=$(echo "$CURR_LINE" | grep -oP 'Ep \K[0-9]+')
    [[ -z "$CURR_EPOCH" ]] && continue
    CURR_EPOCH=$((10#$CURR_EPOCH))

    # Best counts
    TOTAL_BEST=$(grep -c "Best saved" "$LOG_FILE" 2>/dev/null | tr -d '[:space:]'); TOTAL_BEST=${TOTAL_BEST:-0}
    SEED_BEST_COUNT=$((TOTAL_BEST - SEED_BEST_OFFSET))

    # Best metric (handles both single-task hss= and multi-task mean_hss=)
    if [[ "$SEED_BEST_COUNT" -gt 0 ]]; then
        SEED_BEST_LINES=$(grep "Best saved" "$LOG_FILE" | tail -"$SEED_BEST_COUNT")
        BEST_HSS=$(echo "$SEED_BEST_LINES" | grep -oP '(?:mean_)?hss=\K[0-9.]+' | sort -n | tail -1)
        BEST_F1=$(echo  "$SEED_BEST_LINES" | grep -oP 'f1_sev=\K[0-9.]+' | sort -n | tail -1)
    else
        BEST_HSS="--"; BEST_F1="--"
    fi

    # Patience counter
    SEED_START_LINE=$(grep -n "(${SEED_ORD}/${SEED_TOT})" "$LOG_FILE" | tail -1 | cut -d: -f1)
    SEED_START_LINE=${SEED_START_LINE:-1}
    BEST_EPOCH=$(tail -n +"$SEED_START_LINE" "$LOG_FILE" | awk '
        /^Ep /       { ep = $2 + 0 }
        /Best saved/ { last = ep   }
        END          { print (last > 0) ? last : 0 }')
    PATIENCE_USED=$((CURR_EPOCH - BEST_EPOCH))

    # Completed seeds summary (multiseed runs)
    DONE_LINES=$(grep -E "Seed [0-9]+  T=" "$LOG_FILE" | sed 's/^  *//')
    DONE_COUNT=$(echo "$DONE_LINES" | grep -c . 2>/dev/null | tr -d '[:space:]'); DONE_COUNT=${DONE_COUNT:-0}
    [[ -z "$DONE_LINES" ]] && DONE_COUNT=0

    # Per-lead metrics (latest L1/L2/L3 lines — multi-task only)
    L1_LINE=$(grep "^  L1:" "$LOG_FILE" | tail -1)
    L2_LINE=$(grep "^  L2:" "$LOG_FILE" | tail -1)
    L3_LINE=$(grep "^  L3:" "$LOG_FILE" | tail -1)

    # ── New best ─────────────────────────────────────────────────────────────
    if [[ "$TOTAL_BEST" -gt "$LAST_TOTAL_BEST" ]]; then
        LAST_TOTAL_BEST=$TOTAL_BEST

        DONE_BLOCK=""
        if [[ "$DONE_COUNT" -gt 0 ]]; then
            DONE_BLOCK=$'\n'"<b>Completed seeds:</b>"$'\n'"<pre>${DONE_LINES}</pre>"
        fi

        if [[ "$IS_MULTITASK" -gt 0 ]]; then
            # Multi-task: show mean HSS + per-lead block
            CUR_MEAN_HSS=$(echo "$CURR_LINE" | grep -oP 'mean_val_hss=\K[0-9.]+')
            CUR_LOGVARS=$(echo  "$CURR_LINE" | grep -oP 'log_vars=\K\[.*?\]')
            L1_HSS=$(echo  "$L1_LINE" | grep -oP 'hss=\K[-0-9.]+')
            L1_CRPSS=$(echo "$L1_LINE" | grep -oP 'crpss=\K[-0-9.]+')
            L1_F1=$(echo   "$L1_LINE" | grep -oP 'f1_sev=\K[-0-9.]+')
            L2_HSS=$(echo  "$L2_LINE" | grep -oP 'hss=\K[-0-9.]+')
            L2_CRPSS=$(echo "$L2_LINE" | grep -oP 'crpss=\K[-0-9.]+')
            L2_F1=$(echo   "$L2_LINE" | grep -oP 'f1_sev=\K[-0-9.]+')
            L3_HSS=$(echo  "$L3_LINE" | grep -oP 'hss=\K[-0-9.]+')
            L3_CRPSS=$(echo "$L3_LINE" | grep -oP 'crpss=\K[-0-9.]+')
            L3_F1=$(echo   "$L3_LINE" | grep -oP 'f1_sev=\K[-0-9.]+')
            tg "🏆 <b>New best — Ep ${CURR_EPOCH}</b>
<b>${LABEL}</b>

Mean val HSS: <code>${CUR_MEAN_HSS}</code>
<pre>Lead  HSS     CRPSS   f1_sev
L1    ${L1_HSS}  ${L1_CRPSS}  ${L1_F1}
L2    ${L2_HSS}  ${L2_CRPSS}  ${L2_F1}
L3    ${L3_HSS}  ${L3_CRPSS}  ${L3_F1}</pre>
log_vars: <code>${CUR_LOGVARS}</code>
Patience: ${PATIENCE_USED}/20${DONE_BLOCK}"
        else
            # Single-task: original format
            CUR_HSS=$(echo   "$CURR_LINE" | grep -oP 'val_hss=\K[0-9.]+')
            CUR_F1=$(echo    "$CURR_LINE" | grep -oP 'val_f1_sev=\K[0-9.]+')
            CUR_CRPSS=$(echo "$CURR_LINE" | grep -oP 'val_crpss=\K[-0-9.]+')
            tg "🏆 <b>New best — Seed ${SEED_ORD}/${SEED_TOT}, Ep ${CURR_EPOCH}</b>
<b>${LABEL}</b>

This epoch (val):
  HSS:    <code>${CUR_HSS}</code>
  f1_sev: <code>${CUR_F1}</code>
  CRPSS:  <code>${CUR_CRPSS}</code>

Best this seed:
  HSS:    <code>${BEST_HSS}</code>   f1_sev: <code>${BEST_F1}</code>

Patience: ${PATIENCE_USED}/20${DONE_BLOCK}"
        fi
    fi

    # ── Every-5-epoch pulse ───────────────────────────────────────────────────
    if [[ "$CURR_EPOCH" -ge $((LAST_PULSE_EPOCH + 5)) ]] && \
       [[ "$CURR_EPOCH" -gt "$LAST_EPOCH" ]]; then
        LAST_PULSE_EPOCH=$CURR_EPOCH

        if [[ "$IS_MULTITASK" -gt 0 ]]; then
            CUR_MEAN_HSS=$(echo "$CURR_LINE" | grep -oP 'mean_val_hss=\K[0-9.]+')
            CUR_LOGVARS=$(echo  "$CURR_LINE" | grep -oP 'log_vars=\K\[.*?\]')
            L1_HSS=$(echo  "$L1_LINE" | grep -oP 'hss=\K[-0-9.]+')
            L2_HSS=$(echo  "$L2_LINE" | grep -oP 'hss=\K[-0-9.]+')
            L3_HSS=$(echo  "$L3_LINE" | grep -oP 'hss=\K[-0-9.]+')
            L1_CRPSS=$(echo "$L1_LINE" | grep -oP 'crpss=\K[-0-9.]+')
            L2_CRPSS=$(echo "$L2_LINE" | grep -oP 'crpss=\K[-0-9.]+')
            L3_CRPSS=$(echo "$L3_LINE" | grep -oP 'crpss=\K[-0-9.]+')
            tg "📊 <b>Ep ${CURR_EPOCH} — multi-task pulse</b>
<b>${LABEL}</b>

Mean HSS: <code>${CUR_MEAN_HSS}</code>  (best: <code>${BEST_HSS}</code>)
<pre>Lead  HSS     CRPSS
L1    ${L1_HSS}  ${L1_CRPSS}
L2    ${L2_HSS}  ${L2_CRPSS}
L3    ${L3_HSS}  ${L3_CRPSS}</pre>
log_vars: <code>${CUR_LOGVARS}</code>
Patience: ${PATIENCE_USED}/20"
        else
            CUR_HSS=$(echo   "$CURR_LINE" | grep -oP 'val_hss=\K[0-9.]+')
            CUR_CRPSS=$(echo "$CURR_LINE" | grep -oP 'val_crpss=\K[-0-9.]+')
            CUR_F1=$(echo    "$CURR_LINE" | grep -oP 'val_f1_sev=\K[0-9.]+')
            tg "📊 <b>Ep ${CURR_EPOCH} — Seed ${SEED_ORD}/${SEED_TOT}</b>
<b>${LABEL}</b>

Current:   HSS <code>${CUR_HSS}</code>  CRPSS <code>${CUR_CRPSS}</code>  f1_sev <code>${CUR_F1}</code>
Best:      HSS <code>${BEST_HSS}</code>  f1_sev <code>${BEST_F1}</code>
Patience:  ${PATIENCE_USED}/20 ep since last best
Seeds done: ${DONE_COUNT}/${SEED_TOT}"
        fi
    fi

    LAST_EPOCH=$CURR_EPOCH
done

# Job finished
sleep 10
bash "${PROJECT_DIR}/jobs/notify.sh" "$LOG_FILE" "$JOB_ID"
