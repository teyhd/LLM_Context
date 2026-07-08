#!/usr/bin/env bash
set -euo pipefail

cd /opt/ai-workspace/LLM_Context

STAMP="$(date +%Y%m%d_%H%M%S)"
REPORT_DIR="reports"
mkdir -p "$REPORT_DIR"

LAUNCH_REPORT="$REPORT_DIR/train_launch_saiga_yandexgpt_${STAMP}.txt"
SERVICE_STATE="$REPORT_DIR/train_launch_saiga_yandexgpt_${STAMP}.services.txt"
GPU_MON="$REPORT_DIR/train_launch_saiga_yandexgpt_${STAMP}.nvidia-smi.csv"

SERVICES=(
  llm-context-api.service
  ollama.service
  chatterbox-tts.service
  balalaika-agent-worker.service
  tts-v3-space-api.service
)
MON_PID=""
RESTORE_ALL_SERVICES="${RESTORE_ALL_SERVICES:-0}"

exec > >(tee -a "$LAUNCH_REPORT") 2>&1

cleanup_monitor() {
  if [[ -n "${MON_PID:-}" ]]; then
    kill "$MON_PID" 2>/dev/null || true
    wait "$MON_PID" 2>/dev/null || true
  fi
}

restore_services() {
  local exit_code="${1:-$?}"
  echo "=== restore services $(date -Is) exit_code=${exit_code} ==="
  if [[ "$RESTORE_ALL_SERVICES" == "1" ]]; then
    for svc in "${SERVICES[@]}"; do
      systemctl start "$svc" || true
    done
  elif [[ "$RESTORE_ALL_SERVICES" == "active" && -f "$SERVICE_STATE" ]]; then
    while read -r svc state; do
      [[ -z "${svc:-}" ]] && continue
      if [[ "$state" == "active" ]]; then
        systemctl start "$svc" || true
      fi
    done < "$SERVICE_STATE"
  fi
  systemctl is-active "${SERVICES[@]}" || true
  curl -fsS --max-time 10 http://127.0.0.1:8090/health || true
  echo
  curl -fsS --max-time 10 http://127.0.0.1:8091/health || true
  echo
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits || true
}

on_exit() {
  local exit_code=$?
  cleanup_monitor
  restore_services "$exit_code"
  exit "$exit_code"
}

echo "=== launch $(date -Is) ==="
echo "host=$(hostname)"
echo "pwd=$(pwd)"
echo "run_dir=$(jq -r .run_dir config/train_config_saiga_quality.json)"
echo "epochs=$(jq -r .num_epochs config/train_config_saiga_quality.json)"
echo "save_steps=$(jq -r .save_steps config/train_config_saiga_quality.json)"
echo "eval_steps=$(jq -r .eval_steps config/train_config_saiga_quality.json)"
echo "notify_sample_interval=$(jq -r .notify_sample_interval config/train_config_saiga_quality.json)"
echo "notify_dialog_interval=$(jq -r .notify_dialog_interval config/train_config_saiga_quality.json)"
echo "restore_all_services=${RESTORE_ALL_SERVICES}"

for svc in "${SERVICES[@]}"; do
  echo "$svc $(systemctl is-active "$svc" || true)" >> "$SERVICE_STATE"
done
trap on_exit EXIT INT TERM

echo "=== initial gpu ==="
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits
df -h / /opt/ai-workspace
du -sh ~/.cache/huggingface/hub/models--IlyaGusev--saiga_yandexgpt_8b 2>/dev/null || true

echo "=== stop gpu services ==="
for svc in "${SERVICES[@]}"; do
  systemctl stop "$svc" || true
done
sleep 5
systemctl is-active "${SERVICES[@]}" || true
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NOTIFY_URL="${NOTIFY_URL:-https://msg.platoniks.ru/notify}"
export NOTIFY_KEY_FILE="${NOTIFY_KEY_FILE:-/opt/ai-workspace/LLM_Context/secrets/notify-key.txt}"
export NOTIFY_TITLE="${NOTIFY_TITLE:-LLM Context Train}"
export NOTIFY_TYPE="${NOTIFY_TYPE:-1}"
export NOTIFY_WHO="${NOTIFY_WHO:-100}"

( while true; do
    printf "%s," "$(date -Is)" >> "$GPU_MON"
    nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits >> "$GPU_MON" || true
    sleep 30
  done ) &
MON_PID=$!

echo "=== train start $(date -Is) ==="
/opt/mistral-lora/bin/python "2. Train_model.py" --config config/train_config_saiga_quality.json
echo "=== train finished $(date -Is) ==="

cleanup_monitor
