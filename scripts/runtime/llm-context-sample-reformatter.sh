#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/opt/ai-workspace/LLM_Context"
CONFIG_PATH="$PROJECT_DIR/config/train_config_saiga_quality.json"
NOTIFY_KEY_FILE="$PROJECT_DIR/secrets/notify-key.txt"
NOTIFY_URL="${NOTIFY_URL:-https://msg.platoniks.ru/notify}"
TITLE="${NOTIFY_TITLE:-LLM Context Sample}"
WHO="${NOTIFY_WHO:-100}"
TYPE="${NOTIFY_TYPE:-1}"

cd "$PROJECT_DIR"

notify() {
  local text="$1"
  if [[ ! -r "$NOTIFY_KEY_FILE" ]]; then
    echo "notify key file is not readable: $NOTIFY_KEY_FILE" >&2
    return 1
  fi
  local key
  key="$(tr -d '\r\n' < "$NOTIFY_KEY_FILE")"
  curl -fsS -X POST "$NOTIFY_URL" \
    -H "X-Notify-Key: $key" \
    -F "title=$TITLE" \
    -F "txt=$text" \
    -F "type=$TYPE" \
    -F "who=$WHO" >/dev/null
}

mark_sent() {
  local event_id="$1"
  local run_dir="$2"
  local reformatted_path="$run_dir/sample_reformatted_ids.txt"
  local main_sent_path="$run_dir/notify_sent_ids.txt"
  touch "$reformatted_path" "$main_sent_path"
  grep -qxF "$event_id" "$reformatted_path" || printf '%s\n' "$event_id" >> "$reformatted_path"
  grep -qxF "$event_id" "$main_sent_path" || printf '%s\n' "$event_id" >> "$main_sent_path"
}

mapfile -t messages < <(
  /opt/mistral-lora/bin/python - "$PROJECT_DIR" "$CONFIG_PATH" <<'PY'
import json, re, sys
from pathlib import Path

project = Path(sys.argv[1])
config = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
run_dir = project / config["run_dir"]
events_path = run_dir / "notify_events.jsonl"
sent_path = run_dir / "sample_reformatted_ids.txt"
main_sent_path = run_dir / "notify_sent_ids.txt"

sent = set()
if sent_path.exists():
    sent = {x.strip() for x in sent_path.read_text(encoding="utf-8").splitlines() if x.strip()}
if main_sent_path.exists():
    sent.update(x.strip() for x in main_sent_path.read_text(encoding="utf-8").splitlines() if x.strip())

def clean_prompt(prompt: str) -> str:
    prompt = prompt.replace("<s>", "")
    prompt = prompt.replace("<|start_header_id|>", "\n")
    prompt = prompt.replace("<|end_header_id|>", ": ")
    prompt = prompt.replace("<|eot_id|>", "\n")
    prompt = re.sub(r"\n+", "\n", prompt)
    prompt = re.sub(r"[ \t]+", " ", prompt).strip()
    return prompt[:5000]

def compact(text: str, limit: int) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:limit]

out = []
if events_path.exists():
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        event_id = str(obj.get("id") or "")
        msg = str(obj.get("message") or "")
        if not event_id or event_id in sent:
            continue
        msg = msg.replace("\\n", "\n")
        text = ""

        m = re.match(r"\[SAMPLE #(\d+) step (\d+)\]\nPROMPT:\n(.*?)\n\nGOLD:\n(.*?)\n\nMODEL:\n(.*)", msg, re.S)
        if m:
            num, step, prompt, gold, model = m.groups()
            text = (
                f"[SAMPLE #{num} step {step}]\n"
                f"PROMPT:\n{clean_prompt(prompt)}\n\n"
                f"GOLD:\n{compact(gold, 1600)}\n\n"
                f"MODEL:\n{compact(model, 1600)}"
            )
        else:
            m = re.match(r"\[SAMPLE #(\d+) step (\d+)\]\nGOLD: (.*?)\nGEN: (.*?)\nPROMPT: (.*)", msg, re.S)
            if m:
                num, step, gold, gen, prompt = m.groups()
                text = (
                    f"[SAMPLE #{num} step {step}]\n"
                    f"PROMPT:\n{clean_prompt(prompt)}\n\n"
                    f"GOLD:\n{compact(gold, 1600)}\n\n"
                    f"MODEL:\n{compact(gen, 1600)}"
                )
        if not text:
            m = re.match(r"\[DIALOG step (\d+)\]\n(.*)", msg, re.S)
            if m:
                step, body = m.groups()
                lines = []
                for raw in body.splitlines():
                    raw = raw.strip()
                    if not raw:
                        continue
                    if raw.startswith("S:"):
                        continue
                    raw = raw.replace("A*:", "MODEL:").replace("U:", "PROMPT:")
                    lines.append(compact(raw, 400))
                    if len(lines) >= 8:
                        break
                text = f"[DIALOG TEST step {step}]\n" + "\n".join(lines)
            else:
                m = re.match(r"\[GEN step (\d+)\]\nPROMPT:\n(.*?)\n\nMODEL:\n(.*)", msg, re.S)
                if not m:
                    m = re.match(r"\[GEN step (\d+)\]\nPROMPT: (.*?)\nGEN: (.*)", msg, re.S)
                if m:
                    step, prompt, gen = m.groups()
                    text = (
                        f"[GEN TEST step {step}]\n"
                        f"PROMPT:\n{compact(prompt, 1600)}\n\n"
                        f"MODEL:\n{compact(gen, 1600)}"
                    )

        if text:
            out.append({"id": event_id, "text": text.replace("\0", "")})

for item in out:
    print(json.dumps(item, ensure_ascii=False))
PY
)

for item in "${messages[@]:-}"; do
  [[ -z "$item" ]] && continue
  event_id="$(/opt/mistral-lora/bin/python -c 'import json,sys; print(json.loads(sys.stdin.read())["id"])' <<<"$item")"
  text="$(/opt/mistral-lora/bin/python -c 'import json,sys; print(json.loads(sys.stdin.read())["text"])' <<<"$item")"
  if notify "$text"; then
    run_dir="$(/opt/mistral-lora/bin/python - "$CONFIG_PATH" <<'PY'
import json, sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["run_dir"])
PY
)"
    mark_sent "$event_id" "$PROJECT_DIR/$run_dir"
  fi
done
