#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/opt/ai-workspace/LLM_Context"
CONFIG_PATH="$PROJECT_DIR/config/train_config_saiga_quality.json"
SESSION_NAME="llm_context_saiga_train"
PAUSE_FILE="$PROJECT_DIR/.train_watchdog_pause"
NOTIFY_KEY_FILE="$PROJECT_DIR/secrets/notify-key.txt"
NOTIFY_URL="${NOTIFY_URL:-https://msg.platoniks.ru/notify}"
TITLE="${NOTIFY_TITLE:-LLM Context Watchdog}"
WHO="${NOTIFY_WHO:-100}"
TYPE="${NOTIFY_TYPE:-1}"

cd "$PROJECT_DIR"

notify() {
  local text="$1"
  if [[ ! -r "$NOTIFY_KEY_FILE" ]]; then
    echo "notify key file is not readable: $NOTIFY_KEY_FILE" >&2
    return 0
  fi
  local key
  key="$(tr -d '\r\n' < "$NOTIFY_KEY_FILE")"
  curl -fsS -X POST "$NOTIFY_URL" \
    -H "X-Notify-Key: $key" \
    -F "title=$TITLE" \
    -F "txt=$text" \
    -F "type=$TYPE" \
    -F "who=$WHO" >/dev/null || true
}

run_dir() {
  python3 - "$CONFIG_PATH" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    print(json.load(f)["run_dir"])
PY
}

latest_status() {
  python3 - "$PROJECT_DIR" "$CONFIG_PATH" <<'PY'
import json, os, re, sys
from pathlib import Path

project = Path(sys.argv[1])
config = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
run_dir = project / config["run_dir"]
events = run_dir / "notify_events.jsonl"
failures = run_dir / "notify_failures.jsonl"

last_step = None
max_step = None
last_loss = None
last_eval = None
last_msg = None
sent_events = 0

if events.exists():
    for line in events.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        sent_events += 1
        msg = str(obj.get("message", ""))
        if msg:
            last_msg = msg
        m = re.search(r"step=(\d+)/(?:\?|(\d+))", msg)
        if m:
            last_step = int(m.group(1))
            if m.group(2):
                max_step = int(m.group(2))
        m = re.search(r"loss=([0-9.]+)", msg)
        if m:
            last_loss = float(m.group(1))
        m = re.search(r"eval_loss=([0-9.]+)", msg)
        if m:
            last_eval = float(m.group(1))

fail_count = 0
if failures.exists():
    fail_count = sum(1 for _ in failures.open(encoding="utf-8", errors="replace"))

parts = []
if last_step is not None:
    if max_step:
        parts.append(f"step={last_step}/{max_step}")
    else:
        parts.append(f"step={last_step}")
if last_loss is not None:
    parts.append(f"loss={last_loss:.4f}")
if last_eval is not None:
    parts.append(f"eval_loss={last_eval:.4f}")
parts.append(f"events={sent_events}")
parts.append(f"notify_failures={fail_count}")
if last_msg:
    clean = re.sub(r"\s+", " ", last_msg)[:400]
    parts.append(f"last='{clean}'")
print(" | ".join(parts))
PY
}

RUN_DIR="$(run_dir)"
RUNNING_PROCESS="$(pgrep -af '2[.] Train_model.py' | grep 'train_config_saiga_quality.json' | head -1 || true)"
GPU_STATUS="$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits 2>/dev/null || echo 'nvidia-smi failed')"
STATUS_TEXT="$(latest_status || true)"
FINAL_ADAPTER=""
for f in "$PROJECT_DIR/$RUN_DIR/final_adapter/adapter_model.safetensors" "$PROJECT_DIR/$RUN_DIR/final_adapter/adapter_model.bin"; do
  if [[ -f "$f" ]]; then
    FINAL_ADAPTER="$f"
    break
  fi
done

if [[ -f "$PAUSE_FILE" ]]; then
  notify "Training watchdog paused: $(cat "$PAUSE_FILE" 2>/dev/null | head -c 300). GPU: $GPU_STATUS. $STATUS_TEXT"
  exit 0
fi

if [[ -n "$RUNNING_PROCESS" ]]; then
  notify "Training OK: process is running. GPU: $GPU_STATUS. $STATUS_TEXT"
  exit 0
fi

if [[ -n "$FINAL_ADAPTER" ]]; then
  notify "Training appears finished: final adapter exists at $FINAL_ADAPTER. GPU: $GPU_STATUS. $STATUS_TEXT"
  exit 0
fi

LATEST_LOG="$(
  python3 - "$PROJECT_DIR" "$RUN_DIR" <<'PY'
import sys
from pathlib import Path
project = Path(sys.argv[1])
run_dir = sys.argv[2]
for path in sorted((project / "reports").glob("train_launch_saiga_yandexgpt_*.txt"), key=lambda p: p.stat().st_mtime, reverse=True):
    text = path.read_text(encoding="utf-8", errors="replace")
    if f"run_dir={run_dir}" in text:
        print(path)
        break
PY
)"
LOG_TAIL=""
if [[ -n "$LATEST_LOG" ]]; then
  LOG_TAIL="$(tail -40 "$LATEST_LOG" | tr '\n' ' ' | sed 's/[[:space:]]\\+/ /g' | cut -c1-1000)"
fi

notify "ALERT: training is not running and final adapter is absent. Restarting in tmux. GPU: $GPU_STATUS. $STATUS_TEXT. log_tail=$LOG_TAIL"

tmux has-session -t "$SESSION_NAME" 2>/dev/null && tmux kill-session -t "$SESSION_NAME" || true
tmux new-session -d -s "$SESSION_NAME" "cd '$PROJECT_DIR' && ./run_train_saiga_quality_prod.sh"
sleep 30

RUNNING_AFTER="$(pgrep -af '2[.] Train_model.py' | grep 'train_config_saiga_quality.json' | head -1 || true)"
GPU_AFTER="$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits 2>/dev/null || echo 'nvidia-smi failed')"
if [[ -n "$RUNNING_AFTER" ]]; then
  notify "Training restart launched: process is running. GPU: $GPU_AFTER. $(latest_status || true)"
else
  LATEST_LOG="$(
    python3 - "$PROJECT_DIR" "$RUN_DIR" <<'PY'
import sys
from pathlib import Path
project = Path(sys.argv[1])
run_dir = sys.argv[2]
for path in sorted((project / "reports").glob("train_launch_saiga_yandexgpt_*.txt"), key=lambda p: p.stat().st_mtime, reverse=True):
    text = path.read_text(encoding="utf-8", errors="replace")
    if f"run_dir={run_dir}" in text:
        print(path)
        break
PY
  )"
  LOG_TAIL=""
  if [[ -n "$LATEST_LOG" ]]; then
    LOG_TAIL="$(tail -80 "$LATEST_LOG" | tr '\n' ' ' | sed 's/[[:space:]]\\+/ /g' | cut -c1-1200)"
  fi
  notify "CRITICAL: restart attempted but training is still not running. GPU: $GPU_AFTER. log_tail=$LOG_TAIL"
  exit 1
fi
