import argparse
import json
import logging
import os
import random
import re
import hashlib
from collections import Counter, defaultdict, deque
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# ========================
# Sliding window defaults
# ========================

MAX_CONTEXT_TOKENS = 2048
MAX_TURN_MESSAGES = 40
STRIDE_TOKENS = 0
STRIDE_MESSAGES = 4

# ========================
# Default config (override via --config)
# ========================

DEFAULT_CONFIG: Dict[str, Any] = {
    "source_mode": "per_chat_files",  # per_chat_files | telegram_full_export
    "input_dir": "data/input",
    "input_glob": "*.json",
    "input_file": "",
    "output_dir": "data/output",
    "train_file": "train.jsonl",
    "val_file": "val.jsonl",
    "report_file": "report.json",
    "samples_file": "samples_preview.jsonl",
    "excluded_file": "excluded.jsonl",
    "log_file": "build_dataset.log",
    "prompt_config": "config/prompt_config.json",
    "system_prompt": "Ты Влад. Ты дружелюбный и лаконичный парень.\nГлавный фокус — переписка: отвечай по делу, без лишней воды.",
    "assistant_names": ["Vs"],
    "assistant_ids": ["user304622290"],
    "include_chat_types": [],
    "exclude_chat_names": [],
    "exclude_chat_ids": [],
    "max_dialogs": 0,
    "max_records": 0,
    "sample_preview_size": 0,
    "time_gap_hours": 2.0,
    "merge_same_role_minutes": 10,
    "reply_max_hours": 24.0,
    "reply_max_messages": 200,
    "min_messages_in_block": 2,
    "max_messages_in_block": 80,
    "max_message_chars": 2000,
    "max_block_chars": 12000,
    "min_assistant_chars": 5,
    "keep_short_assistants": True,
    "short_assistant_keep_prob": 0.35,
    "short_phrases": [
        "ок",
        "ok",
        "да",
        "угу",
        "ага",
        "понял",
        "принял",
        "нет",
        "спасибо",
        "хорошо",
        "ясно",
    ],
    "keep_forwarded": True,
    "keep_media_as_tokens": False,
    "media_token": "<MEDIA>",
    "drop_emoji_only": True,
    "drop_command_messages": True,
    "max_urls_per_message": 2,
    "drop_text_regexes": [
        r"^Forwarded from Telegram export",
        r"^User:\s*.*Assistant:",
        r"^Напиши от лица AI assistant",
    ],
    "use_user_name_template": True,
    "user_instruction_template": "Собеседник: {who}\nСообщение: {text}\nОтветь как Влад:",
    "pii_policy": "keep",  # keep | drop
    "cleaning": {
        "strip_urls": False,
        "strip_emails": False,
        "strip_phones": False,
        "strip_long_tokens": False,
        "strip_extra_whitespace": True,
    },
    "dedup": {
        "enabled": True,
        "simhash_bits": 64,
        "simhash_distance": 2,
        "bucket_bits": 12,
        "min_tokens": 8,
    },
    "max_context_tokens": MAX_CONTEXT_TOKENS,
    "max_turn_messages": MAX_TURN_MESSAGES,
    "stride_tokens": STRIDE_TOKENS,
    "stride_messages": STRIDE_MESSAGES,
    "split": {
        "val_ratio": 0.02,
        "seed": 42,
        "by_dialog": True,
    },
    "dry_run": 0,
}

# ========================
# Regex helpers
# ========================

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s\-\(\)]{7,}\d)")
LONG_TOKEN_RE = re.compile(r"\b[A-Za-z0-9_-]{32,}\b")
TOKEN_SPLIT_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: Optional[str]) -> Dict[str, Any]:
    cfg = deepcopy(DEFAULT_CONFIG)
    if not path:
        return apply_prompt_config(cfg)
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with p.open(encoding="utf-8") as f:
        user_cfg = json.load(f)
    cfg = deep_update(cfg, user_cfg)
    return apply_prompt_config(cfg)


def apply_prompt_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    path = cfg.get("prompt_config") or os.getenv("PROMPT_CONFIG_PATH")
    if not path:
        return cfg
    p = Path(path)
    if not p.exists():
        return cfg
    try:
        with p.open(encoding="utf-8") as f:
            pdata = json.load(f)
    except Exception:
        return cfg

    for key in ("system_prompt", "user_instruction_template", "use_user_name_template"):
        if key in pdata and pdata[key] not in (None, ""):
            cfg[key] = pdata[key]
    return cfg


def setup_logging(output_dir: Path, log_file: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / log_file
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_path, "w", "utf-8"), logging.StreamHandler()],
    )


def read_json(path: Path) -> Dict[str, Any]:
    for enc in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            continue
    raise ValueError(f"Failed to decode JSON: {path}")


def iter_dialogs(cfg: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    source_mode = cfg.get("source_mode", "per_chat_files")
    if source_mode == "telegram_full_export":
        input_file = cfg.get("input_file")
        if not input_file:
            raise ValueError("input_file is required for source_mode=telegram_full_export")
        path = Path(input_file)
        data = read_json(path)
        chats = (data.get("chats") or {}).get("list") or []
        for chat in chats:
            chat_id = chat.get("id")
            name = chat.get("name") or str(chat_id or "unknown")
            yield {
                "dialog_id": f"telegram:{chat_id or name}",
                "source_file": path.name,
                "source_path": str(path),
                "name": name,
                "chat_id": chat_id,
                "chat_type": chat.get("type") or "",
                "messages": chat.get("messages") or [],
            }
        return

    if source_mode != "per_chat_files":
        raise ValueError(f"Unsupported source_mode: {source_mode}")

    input_dir = Path(cfg["input_dir"])
    pattern = cfg["input_glob"]
    for path in sorted(input_dir.glob(pattern)):
        data = read_json(path)
        name = data.get("name") or path.stem
        yield {
            "dialog_id": f"file:{path.stem}",
            "source_file": path.name,
            "source_path": str(path),
            "name": name,
            "chat_id": data.get("id"),
            "chat_type": data.get("type") or "per_chat_file",
            "messages": data.get("messages") or [],
        }


def dialog_skip_reason(dialog: Dict[str, Any], cfg: Dict[str, Any]) -> Optional[str]:
    include_types = set(cfg.get("include_chat_types") or [])
    if include_types and dialog.get("chat_type") not in include_types:
        return "excluded_chat_type"

    exclude_names = set(cfg.get("exclude_chat_names") or [])
    if dialog.get("name") in exclude_names:
        return "excluded_chat_name"

    exclude_ids = {str(x) for x in (cfg.get("exclude_chat_ids") or [])}
    chat_id = dialog.get("chat_id")
    if chat_id is not None and str(chat_id) in exclude_ids:
        return "excluded_chat_id"

    if not dialog.get("messages"):
        return "empty_dialog"

    return None


def parse_datetime(msg: Dict[str, Any]) -> Optional[datetime]:
    if msg.get("date_unixtime"):
        try:
            return datetime.utcfromtimestamp(int(msg["date_unixtime"]))
        except Exception:
            pass
    if msg.get("date"):
        try:
            return datetime.fromisoformat(msg["date"].replace("Z", "+00:00"))
        except Exception:
            pass
    return None


def flatten_text(text: Any) -> str:
    if isinstance(text, str):
        return text
    if isinstance(text, list):
        parts: List[str] = []
        for item in text:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return ""


def normalize_whitespace(text: str) -> str:
    text = text.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def clean_text(text: str, cfg: Dict[str, Any]) -> Tuple[str, List[str]]:
    flags: List[str] = []
    t = text
    if cfg["cleaning"].get("strip_urls"):
        t2 = URL_RE.sub("<URL>", t)
        if t2 != t:
            flags.append("url")
        t = t2
    if cfg["cleaning"].get("strip_emails"):
        t2 = EMAIL_RE.sub("<EMAIL>", t)
        if t2 != t:
            flags.append("email")
        t = t2
    if cfg["cleaning"].get("strip_phones"):
        t2 = PHONE_RE.sub("<PHONE>", t)
        if t2 != t:
            flags.append("phone")
        t = t2
    if cfg["cleaning"].get("strip_long_tokens"):
        t2 = LONG_TOKEN_RE.sub("<TOKEN>", t)
        if t2 != t:
            flags.append("token")
        t = t2
    if cfg["cleaning"].get("strip_extra_whitespace"):
        t = re.sub(r"[ \t]+", " ", t)
        t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip(), flags


def reject_text_reason(text: str, cfg: Dict[str, Any]) -> Optional[str]:
    t = text.strip()
    if not t:
        return "empty_text"

    if cfg.get("drop_emoji_only", True) and not re.search(r"[A-Za-zА-Яа-я0-9]", t):
        return "emoji_or_symbol_only"

    if cfg.get("drop_command_messages", True) and re.match(r"^/[A-Za-z0-9_]+(?:@\w+)?(?:\s|$)", t):
        return "bot_command"

    max_urls = cfg.get("max_urls_per_message")
    if max_urls is not None and len(URL_RE.findall(t)) > int(max_urls):
        return "too_many_urls"

    for pattern in cfg.get("drop_text_regexes") or []:
        try:
            if re.search(pattern, t, flags=re.IGNORECASE):
                return "drop_text_regex"
        except re.error:
            continue

    return None


def estimate_tokens(text: str) -> int:
    return len(TOKEN_SPLIT_RE.findall(text))


def is_assistant(msg: Dict[str, Any], cfg: Dict[str, Any]) -> bool:
    return msg.get("from") in cfg["assistant_names"] or msg.get("from_id") in cfg["assistant_ids"]


def summarize_distribution(values: List[int]) -> Dict[str, Optional[float]]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "p50": None, "p90": None, "p95": None, "p99": None}
    vals = sorted(values)
    n = len(vals)
    mean = sum(vals) / n
    def pct(p: float) -> int:
        return vals[min(n - 1, max(0, int(p * n) - 1))]
    return {
        "count": n,
        "min": vals[0],
        "max": vals[-1],
        "mean": round(mean, 2),
        "p50": pct(0.50),
        "p90": pct(0.90),
        "p95": pct(0.95),
        "p99": pct(0.99),
    }


def ratio(a: int, b: int) -> Optional[float]:
    if b == 0:
        return None
    return round(a / b, 4)


def is_noise_duplicate_text(text: str) -> bool:
    if not text or len(text) < 3:
        return True
    if text in {"<url>", "<email>", "<phone>", "<token>"}:
        return True
    if not re.search(r"[A-Za-zА-Яа-я0-9]", text):
        return True
    return False


def compute_final_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    assistant_len_tokens: List[int] = []
    assistant_len_chars: List[int] = []
    block_len_tokens: List[int] = []
    block_len_chars: List[int] = []
    block_len_messages: List[int] = []
    duplicate_counter: Counter = Counter()

    stats = {
        "assistant_messages": 0,
        "assistant_targets": 0,
        "user_messages": 0,
        "assistant_tokens": 0,
        "user_tokens": 0,
        "assistant_chars": 0,
        "user_chars": 0,
    }

    for rec in records:
        msgs = rec.get("messages", [])
        block_tokens = 0
        block_chars = 0
        block_msgs = 0
        last_ass = None
        for m in msgs:
            if m.get("role") == "system":
                continue
            content = m.get("content", "")
            if not content:
                continue
            block_msgs += 1
            t = estimate_tokens(content)
            c = len(content)
            block_tokens += t
            block_chars += c
            if m["role"] == "assistant":
                stats["assistant_messages"] += 1
                stats["assistant_tokens"] += t
                stats["assistant_chars"] += c
                assistant_len_tokens.append(t)
                assistant_len_chars.append(c)
                last_ass = content
            elif m["role"] == "user":
                stats["user_messages"] += 1
                stats["user_tokens"] += t
                stats["user_chars"] += c

        block_len_tokens.append(block_tokens)
        block_len_chars.append(block_chars)
        block_len_messages.append(block_msgs)

        if last_ass:
            stats["assistant_targets"] += 1
            norm_last = normalize_for_dedup(
                [{"role": "user", "content": ""}, {"role": "assistant", "content": last_ass}]
            )
            if norm_last and not is_noise_duplicate_text(norm_last):
                duplicate_counter[norm_last] += 1

    return {
        "stats": stats,
        "length_stats": {
            "assistant_tokens": summarize_distribution(assistant_len_tokens),
            "assistant_chars": summarize_distribution(assistant_len_chars),
            "block_tokens": summarize_distribution(block_len_tokens),
            "block_chars": summarize_distribution(block_len_chars),
            "block_messages": summarize_distribution(block_len_messages),
        },
        "ratios": {
            "assistant_vs_user_messages": ratio(stats["assistant_messages"], stats["user_messages"]),
            "assistant_targets_vs_user_messages": ratio(stats["assistant_targets"], stats["user_messages"]),
            "assistant_vs_user_tokens": ratio(stats["assistant_tokens"], stats["user_tokens"]),
            "short_assistant_ratio": None,
        },
        "top_duplicates": [
            {"count": c, "text": t[:200]}
            for t, c in duplicate_counter.most_common(20)
            if c > 1
        ],
    }


def should_drop_pii(flags: List[str], cfg: Dict[str, Any]) -> bool:
    if cfg.get("pii_policy") != "drop":
        return False
    return bool(flags)


def parse_message(
    msg: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], Optional[str], List[str]]:
    if msg.get("type") != "message":
        return None, "non_message_type", []
    if msg.get("action"):
        return None, "service_action", []
    if (not cfg.get("keep_forwarded")) and (
        msg.get("forwarded_from") or msg.get("forwarded_from_chat")
    ):
        return None, "forwarded", []

    dt = parse_datetime(msg)
    if not dt:
        return None, "bad_datetime", []

    raw_text = flatten_text(msg.get("text"))
    raw_text = normalize_whitespace(raw_text)

    if not raw_text.strip():
        if cfg.get("keep_media_as_tokens") and (
            msg.get("media_type") or msg.get("photo") or msg.get("file") or msg.get("sticker_emoji")
        ):
            raw_text = cfg.get("media_token", "<MEDIA>")
        else:
            return None, "empty_text", []

    cleaned, flags = clean_text(raw_text, cfg)
    if not cleaned:
        return None, "empty_after_clean", flags
    reject_reason = reject_text_reason(cleaned, cfg)
    if reject_reason:
        return None, reject_reason, flags
    if should_drop_pii(flags, cfg):
        return None, "pii_drop", flags

    if cfg.get("max_message_chars") and len(cleaned) > cfg["max_message_chars"]:
        return None, "too_long_message", flags

    role = "assistant" if is_assistant(msg, cfg) else "user"
    parsed = {
        "role": role,
        "content": cleaned,
        "time": dt,
        "id": msg.get("id"),
        "from": msg.get("from"),
        "from_id": msg.get("from_id"),
        "reply_to": msg.get("reply_to_message_id"),
    }
    return parsed, None, flags


def split_into_blocks(messages: List[Dict[str, Any]], cfg: Dict[str, Any]) -> List[List[Dict[str, Any]]]:
    if not messages:
        return []

    messages.sort(key=lambda m: m["time"])
    blocks: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    last_time: Optional[datetime] = None
    recent_ids: deque = deque(maxlen=int(cfg.get("reply_max_messages") or 0) or 0)

    gap_limit = timedelta(hours=cfg.get("time_gap_hours", 2.0))
    reply_limit = timedelta(hours=cfg.get("reply_max_hours", 24.0))

    for m in messages:
        if not current:
            current = [m]
            last_time = m["time"]
            recent_ids.clear()
            if m.get("id") is not None:
                recent_ids.append(m["id"])
            continue

        gap = m["time"] - (last_time or m["time"])
        reply_bridge = False
        if m.get("reply_to") and recent_ids:
            if m["reply_to"] in recent_ids and gap <= reply_limit:
                reply_bridge = True

        if gap > gap_limit and not reply_bridge:
            blocks.append(current)
            current = [m]
            recent_ids.clear()
        else:
            current.append(m)

        last_time = m["time"]
        if m.get("id") is not None and recent_ids.maxlen:
            recent_ids.append(m["id"])

    if current:
        blocks.append(current)
    return blocks


def compact_block(block: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str], Dict[str, Any]]:
    meta = {"tail_trimmed": False, "assistant_merges": 0}
    if not block:
        return None, "empty_block", meta

    merge_window = timedelta(minutes=cfg.get("merge_same_role_minutes", 10))
    merged: List[Dict[str, Any]] = []
    for m in block:
        if not merged:
            merged.append(m.copy())
            continue

        prev = merged[-1]
        same_role = prev["role"] == m["role"]
        same_speaker = prev.get("from") == m.get("from") if m["role"] == "user" else True
        if same_role and same_speaker and (m["time"] - prev["time"] <= merge_window):
            prev["content"] += "\n" + m["content"]
            prev["time"] = m["time"]
            if prev["role"] == "assistant":
                meta["assistant_merges"] += 1
        else:
            merged.append(m.copy())

    if not any(m["role"] == "assistant" for m in merged):
        return None, "no_assistant", meta
    if not any(m["role"] == "user" for m in merged):
        return None, "no_user", meta

    # Trim to last assistant
    last_ass_idx = max(i for i, m in enumerate(merged) if m["role"] == "assistant")
    if last_ass_idx < len(merged) - 1:
        meta["tail_trimmed"] = True
    merged = merged[: last_ass_idx + 1]

    # Remove leading assistant (must start with user)
    while merged and merged[0]["role"] == "assistant":
        merged.pop(0)

    if len(merged) < cfg.get("min_messages_in_block", 2):
        return None, "too_few_messages", meta

    # Enforce max sizes by trimming oldest messages
    max_msgs = cfg.get("max_messages_in_block")
    if max_msgs and len(merged) > max_msgs:
        merged = merged[-max_msgs:]
        while merged and merged[0]["role"] == "assistant":
            merged.pop(0)

    max_chars = cfg.get("max_block_chars")
    if max_chars:
        while merged and sum(len(m["content"]) for m in merged) > max_chars:
            merged.pop(0)
        while merged and merged[0]["role"] == "assistant":
            merged.pop(0)

    if not merged:
        return None, "empty_after_trim", meta
    if not any(m["role"] == "assistant" for m in merged):
        return None, "no_assistant_after_trim", meta
    if not any(m["role"] == "user" for m in merged):
        return None, "no_user_after_trim", meta

    return merged, None, meta


def add_speaker_prefix(messages: List[Dict[str, Any]]) -> None:
    user_names = {m.get("from") for m in messages if m["role"] == "user" and m.get("from")}
    if len(user_names) <= 1:
        return
    for m in messages:
        if m["role"] == "user" and m.get("from"):
            m["content"] = f"[{m['from']}] {m['content']}"


def apply_user_name_template(
    messages: List[Dict[str, Any]],
    default_name: str,
    cfg: Dict[str, Any],
) -> None:
    if not cfg.get("use_user_name_template"):
        return
    template = cfg.get("user_instruction_template")
    if not template:
        return

    user_names = {m.get("from") for m in messages if m["role"] == "user" and m.get("from")}
    if len(user_names) > 1:
        # multi-user context already handled by add_speaker_prefix
        return

    for m in messages:
        if m["role"] != "user":
            continue
        who = m.get("from") or default_name
        content = m["content"]
        if "Имя собеседника:" in content or "Собеседник:" in content:
            continue
        m["content"] = template.format(who=who, text=content)


def is_short_assistant(text: str, cfg: Dict[str, Any]) -> bool:
    if len(text.strip()) < cfg.get("min_assistant_chars", 5):
        return True
    norm = text.strip().lower()
    return norm in cfg.get("short_phrases", [])


def trim_context(
    context: List[Dict[str, Any]],
    max_messages: int,
    max_tokens: int,
) -> List[Dict[str, Any]]:
    if not context:
        return []

    start = 0
    if max_messages and len(context) > max_messages:
        start = len(context) - max_messages

    tokens = [estimate_tokens(m["content"]) for m in context]
    total = sum(tokens[start:])
    while max_tokens and total > max_tokens and start < len(context):
        total -= tokens[start]
        start += 1

    trimmed = context[start:]
    # ensure context starts with user
    while trimmed and trimmed[0]["role"] == "assistant":
        trimmed = trimmed[1:]

    # ensure context ends with user
    while trimmed and trimmed[-1]["role"] != "user":
        trimmed = trimmed[:-1]

    return trimmed


def build_sample_messages(
    context: List[Dict[str, Any]],
    target: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Optional[List[Dict[str, str]]]:
    if not context:
        return None
    if not any(m["role"] == "user" for m in context):
        return None
    if target.get("role") != "assistant":
        return None

    msgs = [{"role": "system", "content": cfg["system_prompt"]}]
    msgs.extend({"role": m["role"], "content": m["content"]} for m in context)
    msgs.append({"role": "assistant", "content": target["content"]})
    return msgs


def fingerprint_messages(messages: List[Dict[str, str]]) -> str:
    payload = "||".join(f"{m['role']}:{m['content']}" for m in messages)
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def generate_samples_from_block(
    block: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Tuple[List[Tuple[List[Dict[str, str]], str]], Counter]:
    samples: List[Tuple[List[Dict[str, str]], str]] = []
    reasons = Counter()
    seen = set()

    max_messages = int(cfg.get("max_turn_messages", MAX_TURN_MESSAGES))
    max_tokens = int(cfg.get("max_context_tokens", MAX_CONTEXT_TOKENS))
    stride_msgs = int(cfg.get("stride_messages", STRIDE_MESSAGES))
    stride_tokens = int(cfg.get("stride_tokens", STRIDE_TOKENS))

    # baseline sample for each assistant reply
    for idx, msg in enumerate(block):
        if msg["role"] != "assistant":
            continue
        context = trim_context(block[:idx], max_messages, max_tokens)
        sample = build_sample_messages(context, msg, cfg)
        if not sample:
            reasons["no_context"] += 1
            continue
        fp = fingerprint_messages(sample)
        if fp not in seen:
            seen.add(fp)
            samples.append((sample, "baseline"))

    # sliding windows for long dialogs (additional context slices)
    if stride_msgs > 0 or stride_tokens > 0:
        start = 0
        while start < len(block):
            end = min(start + max_messages, len(block)) if max_messages else len(block)
            window = block[start:end]
            # find last assistant in window
            last_ass_idx = None
            for i in range(len(window) - 1, -1, -1):
                if window[i]["role"] == "assistant":
                    last_ass_idx = i
                    break
            if last_ass_idx is not None and last_ass_idx > 0:
                context = trim_context(window[:last_ass_idx], max_messages, max_tokens)
                sample = build_sample_messages(context, window[last_ass_idx], cfg)
                if sample:
                    fp = fingerprint_messages(sample)
                    if fp not in seen:
                        seen.add(fp)
                        samples.append((sample, "window"))

            if stride_msgs > 0:
                start += stride_msgs
            else:
                token_sum = 0
                new_start = start
                while new_start < len(block) and token_sum < stride_tokens:
                    token_sum += estimate_tokens(block[new_start]["content"])
                    new_start += 1
                start = new_start if new_start > start else start + 1

    return samples, reasons


def normalize_for_dedup(messages: List[Dict[str, Any]]) -> str:
    # Focus dedup on the final turn (last user + last assistant) to avoid
    # over-pruning long dialogs with shared templates.
    last_ass = None
    last_user = None
    for m in reversed(messages):
        if m["role"] == "assistant" and not last_ass:
            last_ass = m["content"]
        elif m["role"] == "user" and not last_user:
            last_user = m["content"]
        if last_ass and last_user:
            break

    parts = [p for p in [last_user, last_ass] if p]
    text = "\n".join(parts)
    text = text.lower()
    text = URL_RE.sub("<URL>", text)
    text = EMAIL_RE.sub("<EMAIL>", text)
    text = PHONE_RE.sub("<PHONE>", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def simhash(text: str, bits: int = 64) -> int:
    tokens = TOKEN_SPLIT_RE.findall(text.lower())
    if not tokens:
        return 0
    v = [0] * bits
    for t in tokens:
        h = int(hashlib.md5(t.encode("utf-8")).hexdigest(), 16)
        for i in range(bits):
            v[i] += 1 if (h >> i) & 1 else -1
    out = 0
    for i in range(bits):
        if v[i] >= 0:
            out |= (1 << i)
    return out


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def deduplicate(
    records: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    stats: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if not cfg.get("dedup", {}).get("enabled"):
        return records

    dedup_cfg = cfg["dedup"]
    bits = int(dedup_cfg.get("simhash_bits", 64))
    distance = int(dedup_cfg.get("simhash_distance", 2))
    bucket_bits = int(dedup_cfg.get("bucket_bits", 12))
    min_tokens = int(dedup_cfg.get("min_tokens", 20))
    bucket_shift = max(bits - bucket_bits, 0)

    exact_seen: Dict[str, int] = {}
    buckets: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    kept: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records):
        norm = normalize_for_dedup(rec["messages"])
        if not norm:
            stats["dedup_exact_removed"] += 1
            continue
        if norm in exact_seen:
            stats["dedup_exact_removed"] += 1
            stats["duplicates"].append(
                {"type": "exact", "first_index": exact_seen[norm], "dup_index": idx}
            )
            continue

        tokens = TOKEN_SPLIT_RE.findall(norm)
        if len(tokens) >= min_tokens:
            sh = simhash(norm, bits=bits)
            bucket = sh >> bucket_shift if bucket_shift else 0
            is_near = False
            for existing_idx, existing_hash in buckets.get(bucket, []):
                if hamming_distance(sh, existing_hash) <= distance:
                    is_near = True
                    stats["dedup_near_removed"] += 1
                    stats["duplicates"].append(
                        {"type": "near", "first_index": existing_idx, "dup_index": idx}
                    )
                    break
            if is_near:
                continue
            buckets[bucket].append((idx, sh))

        exact_seen[norm] = idx
        kept.append(rec)

    return kept


def split_train_val(
    records: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    split_cfg = cfg["split"]
    ratio = float(split_cfg.get("val_ratio", 0.02))
    seed = int(split_cfg.get("seed", 42))
    by_dialog = split_cfg.get("by_dialog", True)
    rng = random.Random(seed)

    train: List[Dict[str, Any]] = []
    val: List[Dict[str, Any]] = []

    if not by_dialog:
        for rec in records:
            (val if rng.random() < ratio else train).append(rec)
        return train, val

    for rec in records:
        dialog_id = rec.get("meta", {}).get("dialog_id") or ""
        h = hashlib.md5(dialog_id.encode("utf-8")).hexdigest()
        bucket = int(h[:8], 16) / 0xFFFFFFFF
        (val if bucket < ratio else train).append(rec)
    return train, val


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_records(records: List[Dict[str, Any]]) -> List[str]:
    errors: List[str] = []
    for i, rec in enumerate(records):
        msgs = rec.get("messages")
        if not isinstance(msgs, list) or not msgs:
            errors.append(f"record {i}: empty messages")
            continue
        for m in msgs:
            if m.get("role") not in {"system", "user", "assistant"}:
                errors.append(f"record {i}: bad role {m.get('role')}")
            if not isinstance(m.get("content"), str) or not m["content"].strip():
                errors.append(f"record {i}: empty content")
        if msgs and msgs[-1].get("role") != "assistant":
            errors.append(f"record {i}: last role not assistant")
    return errors


def build_dataset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "source_mode": cfg.get("source_mode", "per_chat_files"),
        "dialogs_total": 0,
        "dialogs_included": 0,
        "dialogs_skipped": 0,
        "chat_types_seen": Counter(),
        "chat_types_included": Counter(),
        "dialog_skip_reasons": Counter(),
        "messages_total": 0,
        "messages_kept": 0,
        "messages_dropped": 0,
        "blocks_total": 0,
        "blocks_kept": 0,
        "blocks_dropped": 0,
        "samples_total": 0,
        "samples_kept": 0,
        "samples_dropped": 0,
        "tail_trimmed_blocks": 0,
        "assistant_merges": 0,
        "short_assistant_total": 0,
        "short_assistant_kept": 0,
        "dedup_exact_removed": 0,
        "dedup_near_removed": 0,
        "short_assistant_downsampled": 0,
        "short_assistant_dropped": 0,
        "sample_reasons": Counter(),
        "reasons": Counter(),
        "per_person": {},
        "duplicates": [],
        "examples_excluded": [],
    }

    records: List[Dict[str, Any]] = []
    excluded_rows: List[Dict[str, Any]] = []

    max_dialogs = int(cfg.get("max_dialogs") or 0)
    max_records = int(cfg.get("max_records") or 0)
    stop_build = False

    logging.info("Source mode: %s", cfg.get("source_mode", "per_chat_files"))

    for dialog in iter_dialogs(cfg):
        stats["dialogs_total"] += 1
        chat_type = dialog.get("chat_type") or ""
        stats["chat_types_seen"][chat_type] += 1

        skip = dialog_skip_reason(dialog, cfg)
        if skip:
            stats["dialogs_skipped"] += 1
            stats["dialog_skip_reasons"][skip] += 1
            continue

        if max_dialogs and stats["dialogs_included"] >= max_dialogs:
            stats["dialog_skip_reasons"]["max_dialogs_reached"] += 1
            break

        stats["dialogs_included"] += 1
        stats["chat_types_included"][chat_type] += 1

        name = dialog["name"]
        source_file = dialog["source_file"]
        pstats = stats["per_person"].setdefault(
            name,
            {
                "messages_total": 0,
                "messages_kept": 0,
                "messages_dropped": 0,
                "blocks_total": 0,
                "blocks_kept": 0,
                "blocks_dropped": 0,
                "samples_total": 0,
                "samples_kept": 0,
                "samples_dropped": 0,
            },
        )

        prepared: List[Dict[str, Any]] = []
        for msg in dialog.get("messages", []):
            stats["messages_total"] += 1
            pstats["messages_total"] += 1
            parsed, reason, flags = parse_message(msg, cfg)
            if not parsed:
                stats["messages_dropped"] += 1
                pstats["messages_dropped"] += 1
                stats["reasons"][reason] += 1
                if len(stats["examples_excluded"]) < 50:
                    stats["examples_excluded"].append(
                        {
                            "file": source_file,
                            "chat_id": dialog.get("chat_id"),
                            "chat_type": chat_type,
                            "participant": name,
                            "id": msg.get("id"),
                            "from": msg.get("from"),
                            "reason": reason,
                            "flags": flags,
                            "text": flatten_text(msg.get("text"))[:200],
                        }
                    )
                excluded_rows.append(
                    {
                        "file": source_file,
                        "chat_id": dialog.get("chat_id"),
                        "chat_type": chat_type,
                        "participant": name,
                        "id": msg.get("id"),
                        "from": msg.get("from"),
                        "reason": reason,
                        "flags": flags,
                        "text": flatten_text(msg.get("text")),
                    }
                )
                continue

            stats["messages_kept"] += 1
            pstats["messages_kept"] += 1
            prepared.append(parsed)

        blocks = split_into_blocks(prepared, cfg)
        logging.info(
            "Processed %s (%s, %s): %d messages -> %d blocks",
            source_file,
            name,
            chat_type,
            len(prepared),
            len(blocks),
        )

        for block in blocks:
            stats["blocks_total"] += 1
            pstats["blocks_total"] += 1

            compact, reason, meta = compact_block(block, cfg)
            stats["assistant_merges"] += meta["assistant_merges"]
            if meta["tail_trimmed"]:
                stats["tail_trimmed_blocks"] += 1

            if compact is None:
                stats["blocks_dropped"] += 1
                pstats["blocks_dropped"] += 1
                stats["reasons"][reason] += 1
                excluded_rows.append(
                    {
                        "file": source_file,
                        "chat_id": dialog.get("chat_id"),
                        "chat_type": chat_type,
                        "participant": name,
                        "reason": reason,
                        "block_preview": [
                            {"role": m["role"], "content": m["content"][:200]}
                            for m in block[:5]
                        ],
                    }
                )
                continue

            add_speaker_prefix(compact)
            apply_user_name_template(compact, name, cfg)
            stats["blocks_kept"] += 1
            pstats["blocks_kept"] += 1

            samples, sample_reasons = generate_samples_from_block(compact, cfg)
            stats["sample_reasons"].update(sample_reasons)

            for s_idx, (sample_msgs, sample_type) in enumerate(samples):
                stats["samples_total"] += 1
                pstats["samples_total"] += 1

                target_text = sample_msgs[-1]["content"]
                if is_short_assistant(target_text, cfg):
                    stats["short_assistant_total"] += 1
                    keep = cfg.get("keep_short_assistants", True)
                    if keep and random.random() <= cfg.get("short_assistant_keep_prob", 0.35):
                        stats["short_assistant_kept"] += 1
                    elif keep:
                        stats["samples_dropped"] += 1
                        pstats["samples_dropped"] += 1
                        stats["short_assistant_downsampled"] += 1
                        continue
                    else:
                        stats["samples_dropped"] += 1
                        pstats["samples_dropped"] += 1
                        stats["short_assistant_dropped"] += 1
                        continue

                record = {
                    "messages": sample_msgs,
                    "meta": {
                        "dialog_id": dialog["dialog_id"],
                        "block_id": f"{dialog['dialog_id']}:{compact[0].get('id')}",
                        "source_file": source_file,
                        "source_path": dialog.get("source_path"),
                        "chat_id": dialog.get("chat_id"),
                        "chat_type": chat_type,
                        "participant": name,
                        "sample_type": sample_type,
                        "sample_index": s_idx,
                        "time_start": compact[0]["time"].isoformat(),
                        "time_end": compact[-1]["time"].isoformat(),
                    },
                }
                records.append(record)
                stats["samples_kept"] += 1
                pstats["samples_kept"] += 1

                if max_records and len(records) >= max_records:
                    stop_build = True
                    break

            if stop_build:
                break

        if stop_build:
            stats["dialog_skip_reasons"]["max_records_reached"] += 1
            break

    logging.info("Collected %d samples before dedup", len(records))
    records = deduplicate(records, cfg, stats)
    logging.info(
        "After dedup: %d kept (exact removed=%d, near removed=%d)",
        len(records),
        stats["dedup_exact_removed"],
        stats["dedup_near_removed"],
    )

    final_metrics = compute_final_metrics(records)
    final_metrics["ratios"]["short_assistant_ratio"] = ratio(
        stats["short_assistant_total"], final_metrics["stats"]["assistant_targets"]
    )

    train, val = split_train_val(records, cfg)
    errors = validate_records(train) + validate_records(val)
    if errors:
        logging.warning("Validation errors: %d (first=%s)", len(errors), errors[0])

    output_dir = Path(cfg["output_dir"])
    write_jsonl(output_dir / cfg["train_file"], train)
    write_jsonl(output_dir / cfg["val_file"], val)
    write_jsonl(output_dir / cfg["excluded_file"], excluded_rows)

    sample_n = int(cfg.get("sample_preview_size") or 0)
    if int(cfg.get("dry_run") or 0) > 0:
        sample_n = max(sample_n, int(cfg.get("dry_run") or 0))
    if sample_n > 0:
        sample_n = min(sample_n, len(records))
        sample = random.sample(records, sample_n) if sample_n else []
        write_jsonl(output_dir / cfg["samples_file"], sample)

    report = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "config": cfg,
        "stats": stats,
        "final_stats": final_metrics["stats"],
        "length_stats": final_metrics["length_stats"],
        "ratios": final_metrics["ratios"],
        "top_duplicates": final_metrics["top_duplicates"],
        "counts": {
            "records_total": len(records),
            "train_records": len(train),
            "val_records": len(val),
        },
        "validation_errors": errors[:50],
        "examples_excluded": stats["examples_excluded"][:20],
        "top_duplicate_pairs": stats["duplicates"][:20],
    }
    with (output_dir / cfg["report_file"]).open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Telegram SFT dataset builder")
    parser.add_argument("--config", help="Path to JSON config", default=None)
    parser.add_argument("--dry_run", type=int, help="Write N samples to samples_preview.jsonl", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dry_run is not None:
        cfg["dry_run"] = args.dry_run
    if int(cfg.get("dry_run") or 0) > 0 and not int(cfg.get("max_records") or 0):
        cfg["max_records"] = int(cfg["dry_run"])

    random.seed(int(cfg["split"].get("seed", 42)))
    setup_logging(Path(cfg["output_dir"]), cfg["log_file"])

    report = build_dataset(cfg)
    logging.info(
        "Done: train=%s val=%s report=%s",
        Path(cfg["output_dir"]) / cfg["train_file"],
        Path(cfg["output_dir"]) / cfg["val_file"],
        Path(cfg["output_dir"]) / cfg["report_file"],
    )
    logging.info("Stats: %s", report["counts"])


if __name__ == "__main__":
    main()
