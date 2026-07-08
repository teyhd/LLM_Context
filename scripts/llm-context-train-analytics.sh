#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/opt/ai-workspace/LLM_Context"
CONFIG_PATH="$PROJECT_DIR/config/train_config_saiga_quality.json"
NOTIFY_KEY_FILE="$PROJECT_DIR/secrets/notify-key.txt"
NOTIFY_URL="${NOTIFY_URL:-https://msg.platoniks.ru/notify}"
TITLE="${NOTIFY_TITLE:-LLM Context Analytics}"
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

analysis_text="$(
python3 - "$PROJECT_DIR" "$CONFIG_PATH" <<'PY'
import json, math, os, re, statistics, sys, time
from pathlib import Path

project = Path(sys.argv[1])
config = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
run_dir = project / config["run_dir"]
events = run_dir / "notify_events.jsonl"
metrics = run_dir / "metrics.csv"
failures = run_dir / "notify_failures.jsonl"

train_points = []
eval_points = []
samples = 0
dialogs = 0
last_speed = None
last_eta = None
last_step = None
max_step = None
last_msg = None
progress_source = None

if events.exists():
    for line in events.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        msg = str(obj.get("message", ""))
        if msg:
            last_msg = msg
        if "[SAMPLE #" in msg or "[SAMPLE step" in msg:
            samples += 1
        if "[DIALOG step" in msg:
            dialogs += 1
        step_match = re.search(r"step=(\d+)/(?:\?|(\d+))", msg)
        step = int(step_match.group(1)) if step_match else None
        if step_match:
            last_step = step
            progress_source = "notify"
            if step_match.group(2):
                max_step = int(step_match.group(2))
        loss_match = re.search(r"loss=([0-9.]+)", msg)
        if loss_match and step is not None:
            train_points.append((step, float(loss_match.group(1))))
        speed_match = re.search(r"speed=([0-9.]+) step/s", msg)
        if speed_match:
            last_speed = float(speed_match.group(1))
        eta_match = re.search(r"ETA:([^|]+)", msg)
        if eta_match:
            last_eta = eta_match.group(1).strip()
        eval_step = re.search(r"\[EVAL step (\d+)\]", msg)
        eval_loss = re.search(r"eval_loss=([0-9.]+)", msg)
        if eval_step and eval_loss:
            eval_points.append((int(eval_step.group(1)), float(eval_loss.group(1))))

if not train_points and metrics.exists():
    header = None
    for raw in metrics.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw.strip():
            continue
        cols = raw.split(",")
        if header is None:
            header = cols
            continue
        row = dict(zip(header, cols))
        try:
            step = int(float(row.get("step", "")))
            loss = float(row.get("loss", ""))
        except Exception:
            continue
        train_points.append((step, loss))
        last_step = step
        progress_source = progress_source or "metrics"

if last_step is None:
    report_dir = project / "reports"
    launch_logs = sorted(
        report_dir.glob("train_launch_saiga_yandexgpt_*.txt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if launch_logs:
        raw = ""
        for launch_log in launch_logs:
            candidate = launch_log.read_text(encoding="utf-8", errors="replace")
            if f"run_dir={config['run_dir']}" in candidate:
                raw = candidate
                break
        raw = raw.replace("\r", "\n")
        progress_matches = list(re.finditer(r"\|\s*(\d+)/(\d+)\s+\[([^\]]+)\]", raw))
        if progress_matches:
            m = progress_matches[-1]
            last_step = int(m.group(1))
            max_step = int(m.group(2))
            progress_source = "launch_log"
            inside = m.group(3)
            eta_match = re.search(r"<([^,]+),\s*([0-9.]+)s/it", inside)
            if eta_match:
                last_eta = eta_match.group(1)
                seconds_per_step = float(eta_match.group(2))
                if seconds_per_step > 0:
                    last_speed = 1.0 / seconds_per_step

fail_count = 0
if failures.exists():
    fail_count = sum(1 for _ in failures.open(encoding="utf-8", errors="replace"))

def avg(vals):
    return sum(vals) / len(vals) if vals else None

trend = "train loss: waiting for logging_steps"
if len(train_points) >= 20:
    first = avg([x[1] for x in train_points[:10]])
    last = avg([x[1] for x in train_points[-10:]])
    delta = last - first
    if delta < -0.05:
        trend = f"train loss decreasing ({first:.4f}->{last:.4f}, delta={delta:+.4f})"
    elif delta > 0.05:
        trend = f"train loss rising ({first:.4f}->{last:.4f}, delta={delta:+.4f})"
    else:
        trend = f"train loss mostly flat ({first:.4f}->{last:.4f}, delta={delta:+.4f})"
elif train_points:
    trend = f"train loss latest={train_points[-1][1]:.4f}; waiting for >=20 points before trend"

eval_text = "eval: waiting for first eval step"
if len(eval_points) >= 2:
    best_step, best_loss = min(eval_points, key=lambda x: x[1])
    first_step, first_loss = eval_points[0]
    last_step_eval, last_loss_eval = eval_points[-1]
    delta = last_loss_eval - first_loss
    direction = "improving" if delta < 0 else "worse/flat"
    eval_text = (
        f"eval {direction}: first={first_loss:.4f}@{first_step}, "
        f"last={last_loss_eval:.4f}@{last_step_eval}, best={best_loss:.4f}@{best_step}, delta={delta:+.4f}"
    )
elif len(eval_points) == 1:
    eval_text = f"one eval: eval_loss={eval_points[-1][1]:.4f}@{eval_points[-1][0]}"

if last_step is not None:
    progress = f"step={last_step}/{max_step}" if max_step else f"step={last_step}"
    if progress_source:
        progress += f" source={progress_source}"
else:
    progress = "step=waiting_for_first_optimizer_step"

speed = f"speed={last_speed:.3f} step/s" if last_speed is not None else "speed=waiting_for_notify_speed"
eta = f"ETA={last_eta}" if last_eta else "ETA=waiting_for_progress_estimate"
last_loss = f"last_loss={train_points[-1][1]:.4f}" if train_points else "last_loss=waiting_for_logging_step"

text = (
    f"Training analytics: {progress}; {speed}; {eta}; {last_loss}. "
    f"{trend}. {eval_text}. samples={samples}, dialogs={dialogs}, notify_failures={fail_count}."
)
if last_msg and len(text) < 1300:
    text += " Last event: " + re.sub(r"\s+", " ", last_msg)[:300]
print(text[:1700])
PY
)"

if [[ "${PRINT_ONLY:-0}" == "1" ]]; then
  printf '%s\n' "$analysis_text"
else
  notify "$analysis_text"
fi
