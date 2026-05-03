#!/bin/bash
# jobs/tg.sh — Telegram notification helper.
# Usage:
#   bash jobs/tg.sh text "your message"
#   bash jobs/tg.sh image /path/to/plot.png "caption"

BOT_TOKEN="${TELEGRAM_BOT_TOKEN}"
CHAT_ID="${TELEGRAM_CHAT_ID}"
API="https://api.telegram.org/bot${BOT_TOKEN}"

MODE="${1:-text}"
shift

case "$MODE" in
  text)
    MSG="$1"
    curl -s "${API}/sendMessage" \
      -d chat_id="${CHAT_ID}" \
      -d text="${MSG}" \
      -d parse_mode="HTML" \
      > /dev/null
    ;;
  image)
    FILE="$1"
    CAPTION="${2:-}"
    curl -s "${API}/sendPhoto" \
      -F chat_id="${CHAT_ID}" \
      -F photo="@${FILE}" \
      -F caption="${CAPTION}" \
      -F parse_mode="HTML" \
      > /dev/null
    ;;
  document)
    FILE="$1"
    CAPTION="${2:-}"
    curl -s "${API}/sendDocument" \
      -F chat_id="${CHAT_ID}" \
      -F document="@${FILE}" \
      -F caption="${CAPTION}" \
      -F parse_mode="HTML" \
      > /dev/null
    ;;
esac
