#!/bin/bash
# jobs/bot.sh — Telegram bot listener. Receives commands and responds.
#
# Start: nohup bash jobs/bot.sh > jobs/logs/bot.log 2>&1 &
# Stop:  pkill -f "bot.sh"
#
# Commands:
#   /status          — running + recent SLURM jobs
#   /log [JOBID]     — last 25 lines of job log (defaults to most recent)
#   /cancel JOBID    — cancel a SLURM job
#   /submit ARGS     — submit: e.g. /submit train.py --backbone mamba --lead 1
#   /results         — current best results table
#   /disk            — disk + quota usage
#   /gpu             — GPU availability on cluster

BOT_TOKEN="${TELEGRAM_BOT_TOKEN}"
CHAT_ID="${TELEGRAM_CHAT_ID}"
API="https://api.telegram.org/bot${BOT_TOKEN}"
PROJECT_DIR="/home/rajashb/drought4cast"
OFFSET_FILE="/tmp/tg_bot_offset_$$"

echo 0 > "$OFFSET_FILE"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

send() {
    curl -s "${API}/sendMessage" \
        -d chat_id="${CHAT_ID}" \
        --data-urlencode text="$1" \
        -d parse_mode="HTML" > /dev/null
}

send_file() {
    curl -s "${API}/sendDocument" \
        -F chat_id="${CHAT_ID}" \
        -F document="@$1" \
        -F caption="$2" \
        -F parse_mode="HTML" > /dev/null
}

handle() {
    local cmd="$1"
    local args="$2"
    log "CMD: $cmd $args"

    case "$cmd" in

    /start|/help)
        send "🤖 <b>drought4cast bot</b>

/status          — running jobs
/log [JOBID]     — last 25 lines of log
/cancel JOBID    — cancel a job
/submit ARGS     — submit new job
/results         — best results so far
/disk            — disk usage
/gpu             — GPU availability"
        ;;

    /status)
        RUNNING=$(squeue -u "$USER" -o "%-8i %-20j %-8T %-12M %-8R" 2>/dev/null | head -20)
        RECENT=$(sacct -u "$USER" --starttime=$(date -d '24 hours ago' +%Y-%m-%dT%H:%M) \
                 -o "JobID%-8,JobName%-20,State%-12,Elapsed%-10,End%-20" \
                 --noheader 2>/dev/null | grep -v "\.batch\|\.extern" | head -10)
        MSG="📋 <b>SLURM Status</b>

<b>Running / Pending:</b>
<pre>${RUNNING:-none}</pre>
<b>Completed (last 24h):</b>
<pre>${RECENT:-none}</pre>"
        send "$MSG"
        ;;

    /log)
        if [[ -n "$args" ]]; then
            # Find log by job ID
            LOG_FILE=$(ls -t "${PROJECT_DIR}/jobs/logs/"*"_${args}.out" 2>/dev/null | head -1)
        else
            # Most recent log
            LOG_FILE=$(ls -t "${PROJECT_DIR}/jobs/logs/"*.out 2>/dev/null | head -1)
        fi

        if [[ -z "$LOG_FILE" ]]; then
            send "⚠️ No log found${args:+ for job $args}"
        else
            TAIL=$(tail -25 "$LOG_FILE")
            FNAME=$(basename "$LOG_FILE")
            send "📄 <b>${FNAME}</b>
<pre>${TAIL}</pre>"
        fi
        ;;

    /cancel)
        if [[ -z "$args" ]]; then
            send "⚠️ Usage: /cancel JOBID"
        else
            RESULT=$(scancel "$args" 2>&1)
            if [[ $? -eq 0 ]]; then
                send "✅ Cancelled job <code>$args</code>"
            else
                send "❌ Failed to cancel $args: $RESULT"
            fi
        fi
        ;;

    /submit)
        if [[ -z "$args" ]]; then
            send "⚠️ Usage: /submit train.py --backbone mamba --lead 1"
        else
            cd "$PROJECT_DIR"
            OUTPUT=$(bash submit.sh python $args 2>&1)
            JOBID=$(echo "$OUTPUT" | grep -oP 'Submitted  job \K[0-9]+')
            if [[ -n "$JOBID" ]]; then
                send "✅ <b>Submitted job ${JOBID}</b>
<code>python $args</code>"
            else
                send "❌ Submit failed:
<pre>${OUTPUT}</pre>"
            fi
        fi
        ;;

    /results)
        # Pull best results from most recent train_multiseed log
        MS_LOG=$(ls -t "${PROJECT_DIR}/jobs/logs/train_multiseed"*.out 2>/dev/null | head -1)
        # fallback for old naming
        [[ -z "$MS_LOG" ]] && MS_LOG=$(ls -t "${PROJECT_DIR}/jobs/logs/multiseed"*.out 2>/dev/null | head -1)
        TR_LOG=$(ls -t "${PROJECT_DIR}/jobs/logs/train"*.out 2>/dev/null | head -1)

        MSG="📊 <b>Current Best Results</b>"

        if [[ -n "$MS_LOG" ]]; then
            CAL_BLOCK=$(awk '/Calibrated \(T-scaled\)/,/^=====/' "$MS_LOG")
            CAL_HSS=$(echo "$CAL_BLOCK" | grep -w "hss"   | grep -oP '[0-9.]+\s*±\s*[0-9.]+' | head -1)
            CAL_F1=$(echo  "$CAL_BLOCK" | grep "f1_sev"   | grep -oP '[0-9.]+\s*±\s*[0-9.]+' | head -1)
            CAL_CRPSS=$(echo "$CAL_BLOCK" | grep -w "crpss" | grep -oP '[0-9.]+\s*±\s*[0-9.]+' | head -1)
            MSG+="

<b>5-seed calibrated ($(basename $MS_LOG))</b>
HSS:    <code>${CAL_HSS:-n/a}</code>
f1_sev: <code>${CAL_F1:-n/a}</code>
CRPSS:  <code>${CAL_CRPSS:-n/a}</code>"
        fi

        MSG+="

<b>Baselines</b>
DroughtMamba 31ch: HSS=0.415±0.005  CRPSS=0.391
PixelGRU (d4cast): HSS=0.420±0.018  CRPSS=0.416"

        send "$MSG"
        ;;

    /disk)
        USED=$(lfs quota -u "$USER" /home 2>/dev/null | \
               awk 'NR==3{printf "%.1f GB used / %.1f GB soft limit (%.0f%%)", $2/1024/1024, $3/1024/1024, $2/$3*100}')
        [[ -z "$USED" ]] && USED=$(du -sh "$HOME" 2>/dev/null | awk '{print $1 " used"}')
        PROJ=$(du -sh "${PROJECT_DIR}/experiments" 2>/dev/null | awk '{print $1}')
        send "💾 <b>Disk Usage</b>
Home: <code>${USED:-unknown}</code>
experiments/: <code>${PROJ:-unknown}</code>"
        ;;

    /gpu)
        GPU_INFO=$(sinfo -o "%n %G %t %C" 2>/dev/null | grep -i gpu | head -10)
        QUEUE=$(squeue -o "%-8i %-12u %-8T %-6D %R" 2>/dev/null | grep -i gpu | head -5)
        send "🖥 <b>GPU Nodes</b>
<pre>${GPU_INFO:-unavailable}</pre>
<b>GPU Queue (top 5):</b>
<pre>${QUEUE:-empty}</pre>"
        ;;

    *)
        send "❓ Unknown command: <code>$cmd</code>
Type /help for available commands."
        ;;
    esac
}

log "=== Bot started (PID $$) ==="
send "🤖 <b>drought4cast bot online</b> — type /help"

while true; do
    OFFSET=$(cat "$OFFSET_FILE")
    RESPONSE=$(curl -s "${API}/getUpdates?offset=${OFFSET}&timeout=30&allowed_updates=message")
    RESULTS=$(echo "$RESPONSE" | python3 -c "
import sys, json
data = json.load(sys.stdin)
if not data.get('ok') or not data.get('result'):
    sys.exit(0)
for u in data['result']:
    uid = u['update_id']
    msg = u.get('message', {})
    text = msg.get('text', '')
    chat = str(msg.get('chat', {}).get('id', ''))
    if text.startswith('/') and chat == '${CHAT_ID}':
        parts = text.split(None, 1)
        cmd = parts[0].split('@')[0]  # strip @botname if present
        args = parts[1] if len(parts) > 1 else ''
        print(f'{uid}\t{cmd}\t{args}')
    else:
        print(f'{uid}\t\t')
" 2>/dev/null)

    LAST_OFFSET=$OFFSET
    while IFS=$'\t' read -r uid cmd args; do
        [[ -z "$uid" ]] && continue
        LAST_OFFSET=$((uid + 1))
        [[ -n "$cmd" ]] && handle "$cmd" "$args"
    done <<< "$RESULTS"

    echo "$LAST_OFFSET" > "$OFFSET_FILE"
done
