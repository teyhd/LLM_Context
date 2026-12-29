import argparse
import json
import math
import random
import re
import hashlib
import unicodedata
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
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
    "prompt_config": None,
    "system_prompt": "Отвечай кратко и по существу.",
    "assistant_names": [],
    "assistant_ids": [],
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
    "reply_across_gaps": False,
    "min_messages_in_block": 2,
    "max_messages_in_block": 80,
    "max_message_chars": 2000,
    "max_block_chars": 12000,
    "min_assistant_chars": 5,
    "keep_short_assistants": True,
    "short_assistant_keep_prob": 1.0,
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
    "keep_forwarded": False,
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
    "user_instruction_template": "Собеседник: {who}\nСообщение: {text}\nОтветь:",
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
    return apply_prompt_config(cfg, required=bool(user_cfg.get("prompt_config")))


def apply_prompt_config(cfg: Dict[str, Any], required: bool = False) -> Dict[str, Any]:
    path = cfg.get("prompt_config")
    if not path:
        return cfg
    p = Path(path)
    if not required and not p.exists():
        return cfg
    with p.open(encoding="utf-8") as f:
        pdata = json.load(f)
    if not pdata.get("system_prompt") or not pdata.get("user_instruction_template"):
        raise ValueError("Incomplete prompt config")

    for key in ("system_prompt", "user_instruction_template", "use_user_name_template"):
        if key in pdata and pdata[key] not in (None, ""):
            cfg[key] = pdata[key]
    return cfg


def check_output(cfg: Dict[str, Any]) -> Path:
    directory = Path(cfg["output_dir"])
    if directory.exists() or directory.is_symlink():
        raise FileExistsError("Output directory must be new")
    names = set()
    for key in ("train_file", "val_file", "samples_file", "excluded_file", "report_file", "log_file"):
        name = cfg[key]
        if (not name or name in (".", "..") or Path(name).name != name
                or "\\" in name or "\x00" in name or unicodedata.normalize("NFC", name.casefold()) in names):
            raise ValueError("Expected distinct plain output filenames")
        names.add(unicodedata.normalize("NFC", name.casefold()))
    return directory


def read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except UnicodeDecodeError:
        return json.loads(path.read_text(encoding="cp1251"))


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
            chat_id = canonical_id(chat.get("id"))
            name = chat.get("name") or str(chat_id or "unknown")
            yield {
                "dialog_id": f"telegram:{id_key(chat_id)}",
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
        chat_id = canonical_id(data.get("id"))
        yield {
            "dialog_id": f"telegram:{id_key(chat_id)}",
            "source_file": path.relative_to(input_dir).as_posix(),
            "source_path": str(path),
            "name": name,
            "chat_id": chat_id,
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

    exclude_ids = {id_key(x) for x in (cfg.get("exclude_chat_ids") or [])}
    chat_id = dialog.get("chat_id")
    if id_key(chat_id) in exclude_ids:
        return "excluded_chat_id"

    if not dialog.get("messages"):
        return "empty_dialog"

    return None


def source_time(msg, key):
    """Return a timestamp and its clock. Never compare wall time to UTC."""
    unix = key + "_unixtime"
    try:
        if unix in msg:
            value = msg[unix]
            if type(value) not in (int, str) or not re.fullmatch(r"-?[0-9]+", str(value)):
                return None, None
            dt = datetime.fromtimestamp(int(value), timezone.utc)
            # Telegram can also supply a naive local display date. Epoch wins.
            if key in msg:
                display = datetime.fromisoformat(msg[key].replace("Z", "+00:00"))
                if display.tzinfo and display != dt:
                    return None, None
            return dt.replace(tzinfo=None), "utc"
        value = msg.get(key)
        if isinstance(value, str) and len(value) > 10:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if dt.tzinfo:
                return dt.astimezone(timezone.utc).replace(tzinfo=None), "utc"
            return dt, "local"
    except (ValueError, TypeError, AttributeError, OSError, OverflowError):
        pass
    return None, None


def parse_datetime(msg: Dict[str, Any]) -> Optional[datetime]:
    return source_time(msg, "date")[0]


def flatten_text(text: Any) -> str:
    if isinstance(text, str):
        return text
    if isinstance(text, list):
        parts: List[str] = []
        for item in text:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            else:
                return ""
        return "".join(parts)
    return ""


SPECIAL = re.compile(
    r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]|<\|.*?\|>|</?s>|<media>",
    re.IGNORECASE | re.DOTALL,
)
ARTIFACT = re.compile(
    SPECIAL.pattern
    + r"|(?:^|\n)\s*(?:Имя собеседника:|Собеседник:|Ответь:|(?:User|Assistant|System):)"
    r"|^\s*\(File (?:not included|exceeds maximum size)[^)]*\)",
    re.IGNORECASE | re.DOTALL,
)


def clean_text(text: str, cfg: Dict[str, Any]) -> Tuple[str, List[str]]:
    if cfg["pii_policy"] == "keep":
        return text, []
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
    if ARTIFACT.search(t) or (cfg.get("media_token") and cfg["media_token"].casefold() in t.casefold()):
        return "artifact"

    if cfg.get("drop_emoji_only", True) and not any(c.isalnum() for c in t):
        return "emoji_or_symbol_only"

    if cfg.get("drop_command_messages", True) and re.match(r"^/[A-Za-z0-9_]+(?:@\w+)?(?:\s|$)", t):
        return "bot_command"

    max_urls = cfg.get("max_urls_per_message")
    if max_urls is not None and len(URL_RE.findall(t)) > int(max_urls):
        return "too_many_urls"

    for pattern in cfg.get("drop_text_regexes") or []:
        if re.search(pattern, t, flags=re.IGNORECASE):
            return "drop_text_regex"

    return None


def estimate_tokens(text: str) -> int:
    return len(TOKEN_SPLIT_RE.findall(text))


def id_key(value: Any) -> str:
    if type(value) not in (int, str):
        return ""
    value = str(value).strip()
    if re.fullmatch(r"[+-]?[0-9]+", value):
        return str(int(value))
    return value if value.isprintable() and not re.search(r"\s", value) else ""


def canonical_id(value):
    key = id_key(value)
    return int(key) if re.fullmatch(r"-?[0-9]+", key) else key


def is_assistant(msg: Dict[str, Any], cfg: Dict[str, Any]) -> bool:
    sender = id_key(msg.get("from_id"))
    if sender:
        return sender in {id_key(x) for x in cfg["assistant_ids"]}
    return not cfg["assistant_ids"] and msg.get("from") in cfg["assistant_names"]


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


def valid_signature(name: Any) -> bool:
    return (isinstance(name, str) and bool(name.strip()) and len(name.splitlines()) == 1
            and "\n" not in name and "\r" not in name and not ARTIFACT.search(name))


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
            duplicate_counter[last_ass] += 1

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
            {"count": c}
            for _, c in duplicate_counter.most_common(20)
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
    if any(key in msg for key in ("via_bot", "via_bot_id", "via_bot_name")):
        return None, "via_bot", []
    if not cfg.get("keep_forwarded") and any(k.startswith("forwarded_from") for k in msg):
        return None, "forwarded", []

    dt, clock = source_time(msg, "date")
    if not dt:
        return None, "bad_datetime", []
    edited = None
    if "edited_unixtime" in msg or "edited" in msg:
        edited, edit_clock = source_time(msg, "edited")
        if not edited or edit_clock != clock or edited < dt:
            return None, "invalid_edit_time", []

    raw_text = flatten_text(msg.get("text"))
    if not raw_text.strip() and msg.get("caption"):
        raw_text = flatten_text(msg["caption"])
    if not raw_text.strip():
        media = any(k in msg for k in ("media_type", "photo", "file", "sticker_emoji", "poll", "contact_information"))
        return None, "media_only" if media else "empty_text", []

    cleaned, flags = clean_text(raw_text, cfg)
    if not cleaned:
        return None, "empty_after_clean", flags
    reject_reason = reject_text_reason(cleaned, cfg)
    if reject_reason:
        return None, reject_reason, flags
    if should_drop_pii(flags, cfg):
        return None, "pii_drop", flags

    sender = id_key(msg.get("from_id"))
    name = msg.get("from")
    if not sender and (not name or cfg["assistant_ids"]):
        return None, "ambiguous_sender", flags
    if sender and not cfg["assistant_ids"] and name in cfg["assistant_names"]:
        return None, "ambiguous_sender", flags
    role = "assistant" if is_assistant(msg, cfg) else "user"
    if role == "user" and not valid_signature(name):
        return None, "invalid_signature", flags
    reply = msg.get("reply_to_message_id", msg.get("reply_to"))
    if ((reply is not None and not id_key(reply))
            or ("reply_to_message_id" in msg and "reply_to" in msg
         and id_key(reply) != id_key(msg["reply_to"]))
            or (reply is None and (msg.get("reply_to_peer_id") is not None
                                   or msg.get("reply_to_chat_id") is not None))):
        return None, "ambiguous_reply", flags
    parsed = {
        "role": role,
        "content": cleaned,
        "time": dt,
        "edited": edited,
        "id": canonical_id(msg.get("id")),
        "from": msg.get("from"),
        "from_id": sender,
        "reply_to": canonical_id(reply) if reply is not None else None,
        "reply_peer": msg.get("reply_to_peer_id"),
        "reply_chat": msg.get("reply_to_chat_id"),
    }
    return parsed, None, flags


def prepare_chat(dialogs, cfg, stats, pstats, excluded):
    # Compare source versions before filtering, including conflicts across export fragments.
    rows = []
    first = {}
    conflicts = set()
    clocks = set()
    for dialog in dialogs:
        for msg in dialog["messages"]:
            sent, clock = source_time(msg, "date")
            if clock:
                clocks.add(clock)
            if len(clocks) > 1:
                raise ValueError("Mixed local and UTC clocks in one chat")
            msg = dict(msg)
            for key in ("id", "from_id", "reply_to", "reply_to_message_id", "reply_to_chat_id", "reply_to_peer_id"):
                if id_key(msg.get(key)):
                    msg[key] = canonical_id(msg[key])
            mid = id_key(msg.get("id"))
            if mid and mid in first and msg != first[mid]:
                conflicts.add(mid)
            if mid:
                first.setdefault(mid, msg)
            rows.append({"time": sent, "row": (msg, dialog)})
    stats["raw_conflict_ids"] += len(conflicts)

    aliases = defaultdict(set)

    def drop(reason):
        for counters in (stats, pstats):
            counters["messages_dropped"] += 1
        stats["reasons"][reason] += 1
        excluded.append({"reason": reason})

    events = []
    seen = set()
    for event in chronological(rows):
        msg, dialog = event["row"]
        if event["time"] is None:
            aliases.clear()
        for counters in (stats, pstats):
            counters["messages_total"] += 1
        mid = id_key(msg.get("id"))
        if not mid:
            reason = "missing_message_id"
        elif mid in conflicts:
            reason = "raw_id_conflict"
        elif mid in seen:
            stats["raw_duplicates_removed"] += 1
            drop("raw_duplicate")
            continue  # An exact export copy is not a new conversation event.
        else:
            seen.add(mid)
            sender = id_key(msg.get("from_id"))
            names = aliases.get(sender, set())
            if not msg.get("from") and len(names) == 1 and event["time"] is not None:
                msg = {**msg, "from": next(iter(names))}
                stats["signature_recovered"] += 1
            parsed, reason, _ = parse_message(msg, cfg)
            if parsed:
                if parsed["role"] == "user":
                    if sender:
                        names = aliases[sender]
                        if len(names) == 1 and parsed["from"] not in names:
                            stats["senders_with_aliases"] += 1
                        names.add(parsed["from"])
                    if parsed["from"] in cfg["assistant_names"]:
                        stats["peer_name_matches_assistant"] += 1
                    if parsed["from"] != dialog["name"]:
                        stats["signature_differs_from_title"] += 1
                for counters in (stats, pstats):
                    counters["messages_kept"] += 1
                if parsed["role"] == "assistant":
                    stats["eligible_assistant_ids"] += 1
                parsed["source"] = dialog
                events.append(parsed)
                continue
        drop(reason)
        stats["filtered_boundaries"] += 1
        events.append({"boundary": True, "time": event["time"], "reason": reason})
    return events


def chronological(events):
    # Never sort a message across an event whose timestamp is unknown.
    pending = []
    for event in events:
        if event["time"] is None:
            yield from sorted(pending, key=lambda x: x["time"])
            pending.clear()
            yield event
        else:
            pending.append(event)
    yield from sorted(pending, key=lambda x: x["time"])


def reply_rejection(m, source, distance, across, cfg, reply_limit):
    peer = id_key(m.get("reply_peer"))
    chat = id_key(m.get("source", {}).get("chat_id"))
    if m.get("reply_peer") is not None and (not chat or peer not in {chat, "user" + chat}):
        return "foreign_peer"
    if m.get("reply_chat") is not None and (not chat or id_key(m["reply_chat"]) != chat):
        return "foreign_peer"
    if source is None:
        return "outside_block"
    if distance > cfg["reply_max_messages"]:
        return "message_limit"
    if m["time"] - source["time"] > reply_limit:
        return "time_limit"
    if m["role"] == "assistant" and source["role"] != "user":
        return "not_user"
    if across:
        if not chat or id_key(source["source"].get("chat_id")) != chat:
            return "unverified_chat"
        if not m.get("from_id") or not source.get("from_id"):
            return "unverified_sender"
        if m["role"] != "assistant":
            return "not_assistant"
        if m["time"] <= source["time"]:
            return "ambiguous_order"
    return None


def split_into_blocks(messages, cfg, reasons=None):
    if reasons is None:
        reasons = Counter()
    blocks = []
    current = []
    positions = {}
    gap = timedelta(hours=cfg["time_gap_hours"])
    reply_limit = timedelta(hours=cfg["reply_max_hours"])
    recover = cfg["reply_across_gaps"]

    # Count every chronological event, including media, before compaction.
    # Only exact copies of an export have already been removed.
    for index, m in enumerate(chronological(messages)):
        boundary = m.get("boundary")
        long_pause = bool(not boundary and current and m["time"] - current[-1]["time"] > gap)
        linked = False
        if not boundary and m.get("reply_to") is not None:
            pos, source = positions.get(id_key(m["reply_to"]), (index, None))
            distance = index - pos
            reopened = long_pause and distance <= len(current) and m["role"] == "assistant"
            across = recover and (distance > len(current) or reopened)
            reason = reply_rejection(m, source, distance, across, cfg, reply_limit)
            if reason is None and across:
                # Isolate both ends. Never append a late answer to the old
                # block, or let adjacent text continue it in the new one.
                if current:
                    blocks.append(current)
                    current = []
                source["gap_source"] = True
                blocks.append([{**source, "gap_anchor": True},
                               {**m, "gap_reply": True, "reopened": reopened}])
                reasons["gap_reply_resolved"] += 1
                positions[id_key(m["id"])] = (index, m)
                continue
            if reason is None:
                linked = True
            else:
                reasons["unresolved_reply"] += 1
                reasons["unresolved_reply_" + reason] += 1
                boundary = True
        if boundary or (long_pause and not linked):
            if current:
                blocks.append(current)
            current = []
            if not recover or (boundary and (m.get("reason") != "media_only" or m["time"] is None)):
                positions.clear()
        if not boundary:
            if linked and long_pause:
                m = {**m, "reopened": True}
            positions[id_key(m["id"])] = (index, m)
            current.append(m)
    if current:
        blocks.append(current)
    return blocks


def compact_block(block, cfg):
    meta = {"tail_trimmed": False, "assistant_merges": 0}
    merge_window = timedelta(minutes=cfg["merge_same_role_minutes"])
    merged = []
    # A later self-quote must not retroactively split a completed user turn.
    referenced = {id_key(m["reply_to"]) for m in block
                  if m["role"] == "assistant" and m.get("reply_to") is not None}
    referenced.update(id_key(m["id"]) for m in block if m.get("gap_source"))
    for m in block:
        prev = merged[-1] if merged else None
        # A quoted question must remain addressable even when followed by
        # another message from the same user within the merge interval.
        same_turn = (prev and prev["role"] == m["role"]
                     and prev.get("from_id") == m.get("from_id")
                     and m["time"] - prev["time"] <= merge_window)
        if same_turn:
            same_link = id_key(prev.get("reply_to")) == id_key(m.get("reply_to"))
            if m["role"] == "user":
                same_turn = (same_link and prev.get("from") == m.get("from")
                             and id_key(prev["ids"][-1]) not in referenced
                             and id_key(m["id"]) not in referenced)
            else:
                # An unquoted continuation inherits the first reply's link;
                # a new explicit destination must never inherit it.
                confirms_anchor = (prev.get("reply_to") is None and len(merged) >= 2
                                   and merged[-2]["role"] == "user"
                                   and id_key(m.get("reply_to")) == id_key(merged[-2]["id"]))
                same_turn = same_link or m.get("reply_to") is None or confirms_anchor
                if confirms_anchor:
                    prev["reply_to"] = m["reply_to"]
                    meta["explicit_continuations"] = meta.get("explicit_continuations", 0) + 1
        if same_turn:
            prev["content"] += "\n" + m["content"]
            prev["ids"].append(m["id"])
            prev["part_lengths"].append(len(m["content"]))
            if m.get("edited") and (not prev.get("edited") or m["edited"] > prev["edited"]):
                prev["edited"] = m["edited"]
            prev["time"] = m["time"]
            if m["role"] == "assistant":
                meta["assistant_merges"] += 1
        else:
            merged.append({**m, "ids": [m["id"]], "start": m["time"],
                           "part_lengths": [len(m["content"])]})

    if not any(m["role"] == "assistant" for m in merged):
        return None, "no_assistant", meta
    if not any(m["role"] == "user" for m in merged):
        return None, "no_user", meta
    # Pending questions can supply snapshots, but never count towards the
    # minimum length of the completed block.
    end = len(merged)
    while merged[end - 1]["role"] == "user":
        end -= 1
    if end < cfg["min_messages_in_block"]:
        return None, "too_few_messages", meta
    while len(merged) > end and not merged[-1].get("gap_source"):
        meta["tail_trimmed"] = True
        merged.pop()
    return merged, None, meta


def apply_user_name_template(messages, default_name, cfg):
    # A chat title is not a speaker. Render each observed signature independently.
    for m in messages:
        if m["role"] == "user" and cfg["use_user_name_template"]:
            m["content"] = cfg["user_instruction_template"].format(who=m["from"], text=m["content"])


def is_short_assistant(text: str, cfg: Dict[str, Any]) -> bool:
    if len(text.strip()) < cfg.get("min_assistant_chars", 5):
        return True
    norm = text.strip().lower()
    return norm in cfg.get("short_phrases", [])


def exchange_context(block, costs, pairs, parent, anchor, cfg, reasons):
    limits = [n for n in (cfg["max_turn_messages"], cfg["max_messages_in_block"]) if n]
    max_messages = min(limits, default=0)
    max_tokens = cfg["max_context_tokens"]
    max_chars = cfg["max_block_chars"]
    max_single = cfg["max_message_chars"]

    # Walk the question's snapshot, never the events that arrived while it
    # was waiting for a reply. All limits apply to whole prior exchanges.
    reverse = [block[anchor]]
    chars = len(block[anchor]["content"])
    tokens = costs[anchor]
    if ((max_tokens and tokens > max_tokens) or (max_chars and chars > max_chars)
            or (max_single and chars > max_single)):
        reasons["oversize_question_kept"] += 1
        return reverse
    while parent is not None:
        question, previous = pairs[parent]
        sizes = (len(block[question]["content"]), len(block[parent]["content"]))
        chars += sum(sizes)
        tokens += costs[question] + costs[parent]
        if ((max_messages and len(reverse) + 2 > max_messages)
                or (max_tokens and tokens > max_tokens) or (max_chars and chars > max_chars)
                or (max_single and max(sizes) > max_single)):
            break
        reverse.extend((block[parent], block[question]))
        parent = previous
    return reverse[::-1]


def target_windows(block, cfg, reasons, snapshots=None):
    # Indices into this block only. Each completed exchange has one parent,
    # even if it is later quoted on a side branch.
    costs = [estimate_tokens(m["content"]) for m in block]
    users, parents, pairs, heads, branches = {}, {}, {}, {}, {}

    def speaker(user):
        return ("id", user["from_id"]) if user.get("from_id") else ("name", user.get("from"))

    for idx, target in enumerate(block):
        reply = target.get("reply_to")
        if target["role"] == "user":
            for mid in target.get("ids", [target.get("id")]):
                users[id_key(mid)] = idx
            who = speaker(target)
            parent = heads.get(who) if reply is None else branches.get(id_key(reply))
            if reply is not None and id_key(reply) in branches and parent is None:
                reasons["ambiguous_self_quote"] += 1
            if parent is not None and speaker(block[pairs[parent][0]]) != who:
                parent = None
            if reply is not None and parent is not None and parent != heads.get(who):
                reasons["explicit_history_branch"] += 1
            parents[idx] = parent
            if snapshots is not None and target.get("gap_source") and not target.get("gap_anchor"):
                snapshots[id_key(target["id"])] = exchange_context(
                    block, costs, pairs, parent, idx, cfg, reasons
                )
            continue

        anchor = users.get(id_key(reply)) if reply is not None else idx - 1
        if anchor is None or anchor < 0 or block[anchor]["role"] != "user":
            reasons["unresolved_reply" if reply is not None else "independent_assistant"] += 1
            heads.clear()
            branches.clear()
            continue

        who = speaker(block[anchor])
        parent = parents[anchor]
        pairs[idx] = (anchor, parent)
        # A previous main answer can also be explicitly addressed after a
        # different exchange has become the speaker's head.
        for mid in target.get("ids", [target.get("id")]):
            branches[id_key(mid)] = idx
        # A self-quote addresses a completed question too. Never guess which
        # answer was meant when several branches answered the same question.
        for mid in block[anchor].get("ids", [block[anchor].get("id")]):
            key = id_key(mid)
            branches[key] = idx if key not in branches else None
        head = heads.get(who)
        if head is None or anchor > pairs[head][0]:
            heads[who] = idx
        else:
            # A late reply cannot evict newer exchanges. Keep it addressable
            # when a later user explicitly quotes this particular answer.
            reasons["side_reply"] += 1
        context = snapshots.get(id_key(reply)) if snapshots is not None and target.get("gap_reply") else None
        if context is None:
            context = exchange_context(block, costs, pairs, parent, anchor, cfg, reasons)
        elif len(context) > 1:
            reasons["gap_reply_with_history"] += 1
        yield context, target


def sample_messages(context, target, cfg):
    return [{"role": "system", "content": cfg["system_prompt"]}] + [
        {"role": m["role"], "content": m["content"]} for m in [*context, target]
    ]


def repeated_source(context, target, seen, reasons):
    # A recovered question may already have a target in its original block.
    key = tuple(id_key(mid) for m in context for mid in m.get("ids", [m.get("id")]))
    if not key or "" in key:
        return False
    if key in seen:
        if target.get("reopened") and target.get("reply_to") is not None:
            # A resolved quote after the session timeout starts a new exchange.
            reasons["reopened_source_after_gap"] += 1
        else:
            kind = "same_text" if seen[key] == target["content"] else "different_text"
            reasons["repeat_source_context_only_" + kind] += 1
            return True
    seen[key] = target["content"]
    return False


def unavailable_context(context, target):
    return any(m.get("edited") and m["edited"] >= target["start"] for m in context)


def generate_samples_from_block(block, cfg):
    reasons = Counter()
    seen = {}
    samples = []
    for context, target in target_windows(block, cfg, reasons):
        if unavailable_context(context, target):
            reasons["context_version_unavailable"] += 1
        elif not repeated_source(context, target, seen, reasons):
            samples.append((sample_messages(context, target, cfg), "baseline"))
    return samples, reasons


def fingerprint_messages(messages):
    # Encode boundaries, roles, case, punctuation, URLs and numbers exactly.
    payload = [(m["role"], m["content"]) for m in messages]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).digest()


def deduplicate(records, cfg, stats):
    if not cfg["dedup"]["enabled"]:
        return records  # Mandatory repeat/leak checks still run before writing.
    seen = {}
    kept = []
    for idx, rec in enumerate(records):
        key = fingerprint_messages(rec["messages"])
        if key in seen:
            stats["dedup_exact_removed"] += 1
            if len(stats["duplicates"]) < 50:
                stats["duplicates"].append({"type": "exact", "first_index": seen[key], "dup_index": idx})
            continue
        seen[key] = idx
        kept.append(rec)
    return kept


def chat_key(meta):
    chat_id = id_key(meta.get("chat_id"))
    if not chat_id:
        raise ValueError("Missing or ambiguous chat ID")
    return "telegram:" + chat_id


def split_train_val(records, cfg):
    split = cfg["split"]
    if split["by_dialog"] is not True:
        raise ValueError("This builder requires split.by_dialog=true")
    ratio = float(split["val_ratio"])
    train, val = [], []
    for rec in records:
        # Keep the original Telegram assignment, including its exact denominator.
        digest = hashlib.md5(chat_key(rec["meta"]).encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) / 0xFFFFFFFF
        (val if bucket < ratio else train).append(rec)
    return train, val


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def user_pattern(cfg):
    template = cfg["user_instruction_template"]
    prefix, who, rest = template.partition("{who}")
    middle, text, suffix = rest.partition("{text}")
    if not (cfg["use_user_name_template"] and who and middle and text) or any(
        c in prefix + middle + suffix for c in "{}"
    ):
        raise ValueError("Expected a speaker and message template")
    return re.compile(re.escape(prefix) + r"(?P<who>[^\r\n]+?)" + re.escape(middle)
                      + r"(?P<text>.+)" + re.escape(suffix), re.DOTALL)


def validate_records(records, cfg=None):
    cfg = cfg or DEFAULT_CONFIG
    pattern = user_pattern(cfg)
    errors = []
    for i, rec in enumerate(records):
        msgs = rec.get("messages")
        meta = rec.get("meta") or {}
        if not isinstance(meta.get("dialog_id"), str) or not meta["dialog_id"].strip():
            errors.append(f"record {i}: missing dialog_id")
        if not isinstance(msgs, list) or len(msgs) < 3 or len(msgs) % 2 == 0:
            errors.append(f"record {i}: incomplete turn")
            continue
        for j, m in enumerate(msgs):
            role = "system" if j == 0 else ("user" if j % 2 else "assistant")
            content = m.get("content")
            if m.get("role") != role or not isinstance(content, str) or not content.strip():
                errors.append(f"record {i}: invalid role or content")
                break
            if SPECIAL.search(content):
                errors.append(f"record {i}: special token")
                break
            if role == "system" and content != cfg["system_prompt"]:
                errors.append(f"record {i}: system mismatch")
                break
            if role == "user":
                match = pattern.fullmatch(content)
                if (not match or not valid_signature(match["who"]) or not match["text"].strip()
                        or ARTIFACT.search(match["text"])
                        or (j == len(msgs) - 2 and match["who"] != meta.get("participant"))):
                    errors.append(f"record {i}: invalid user template")
                    break
            elif role == "assistant" and ARTIFACT.search(content):
                errors.append(f"record {i}: assistant artifact")
                break
    return errors


def verify_split(train, val, cfg, stats):
    if not train and not val:
        raise ValueError("No eligible examples")
    errors = validate_records(train, cfg) + validate_records(val, cfg)
    if errors:
        raise ValueError(f"Dataset validation failed: {len(errors)} errors")
    chats = set()
    targets = set()
    samples = set()
    prompts = set()
    train_prompts = set()
    val_prompts = set()
    pattern = user_pattern(cfg)
    train_anonymous = set()
    val_anonymous = set()
    train_pairs = set()
    val_pairs = set()
    for part, rows in (("train", train), ("val", val)):
        for row in rows:
            meta = row["meta"]
            chat = chat_key(meta)
            clocks = [datetime.fromisoformat(meta[k]) for k in (
                "time_start", "context_available_at", "target_time_start", "time_end", "target_available_at"
            )]
            if clocks != sorted(clocks):
                raise ValueError("Invalid as-of lineage")
            if part == "train":
                chats.add(chat)
            elif chat in chats:
                raise ValueError("Chat leakage across splits")
            ctx = list(map(id_key, meta["context_message_ids"]))
            ids = list(map(id_key, meta["target_message_ids"]))
            if not ctx or not ids or "" in ctx + ids or len(set(ctx + ids)) != len(ctx + ids):
                raise ValueError("Invalid source lineage")
            for mid in ids:
                if (chat, mid) in targets:
                    raise ValueError("Repeated source target")
                targets.add((chat, mid))
            sample = fingerprint_messages(row["messages"])
            if sample in samples:
                raise ValueError("Duplicate full example")
            samples.add(sample)
            prompt = fingerprint_messages(row["messages"][:-1])
            (train_prompts if part == "train" else val_prompts).add(prompt)
            anon = []
            for m in row["messages"][1:]:
                text = pattern.fullmatch(m["content"])["text"] if m["role"] == "user" else m["content"]
                anon.append({"role": m["role"], "content": " ".join(unicodedata.normalize("NFC", text).split())})
            (train_anonymous if part == "train" else val_anonymous).add(fingerprint_messages(anon[:-1]))
            (train_pairs if part == "train" else val_pairs).add(fingerprint_messages(anon[-2:]))
            key = (chat, meta["block_id"], prompt)
            if key in prompts:
                stats["same_block_repeated_prompt_rows"] += 1
            prompts.add(key)
    stats["shared_prompt_groups"] = len(train_prompts & val_prompts)
    stats["shared_anonymous_prompt_groups"] = len(train_anonymous & val_anonymous)
    stats["shared_anonymous_last_pairs"] = len(train_pairs & val_pairs)
    if stats["shared_anonymous_last_pairs"]:
        raise ValueError("Anonymous last pair leakage across chats")
    stats["verified_target_ids"] = len(targets)
    stats["split_chat_overlap"] = 0
    stats["split_example_overlap"] = 0


def context_stats(rows):
    lengths = []
    sources = Counter()
    texts = Counter()
    for row in rows:
        meta = row["meta"]
        chat = chat_key(meta)
        lengths.append(len(row["messages"]) - 2)  # exclude system and target
        sources[(chat, tuple(map(id_key, meta["context_message_ids"])))] += 1
        texts[(chat, fingerprint_messages(row["messages"][:-1]))] += 1
    summary = summarize_distribution(lengths)
    summary["p50"] = median(lengths) if lengths else None
    return {
        "context_messages": summary,
        "single_message_rows": lengths.count(1),
        "source_repeat_groups": sum(n > 1 for n in sources.values()),
        "source_repeat_rows": len(rows) - len(sources),
        "text_repeat_groups": sum(n > 1 for n in texts.values()),
        "text_repeat_rows": len(rows) - len(texts),
        "same_text_distinct_source_rows": len(sources) - len(texts),
    }


def check_config(cfg):
    if cfg["split"]["by_dialog"] is not True:
        raise ValueError("Expected split.by_dialog=true")
    if not isinstance(cfg["reply_across_gaps"], bool):
        raise ValueError("Expected boolean reply_across_gaps")
    if not isinstance(cfg["keep_short_assistants"], bool):
        raise ValueError("Expected boolean keep_short_assistants")
    if (type(cfg["reply_max_messages"]) is not int
            or type(cfg["reply_max_hours"]) not in (int, float)
            or not math.isfinite(cfg["reply_max_hours"])):
        raise ValueError("Invalid reply limit")
    if cfg["keep_media_as_tokens"] or cfg["pii_policy"] not in ("keep", "drop"):
        raise ValueError("Unsupported text policy")
    if not isinstance(cfg["assistant_ids"], list) or not isinstance(cfg["assistant_names"], list):
        raise ValueError("Invalid assistant configuration")
    if not all(map(id_key, cfg["assistant_ids"])) or not (cfg["assistant_ids"] or any(cfg["assistant_names"])):
        raise ValueError("Missing assistant identity")
    if not cfg["system_prompt"].strip() or SPECIAL.search(cfg["system_prompt"]):
        raise ValueError("Invalid system prompt")
    user_pattern(cfg)
    for pattern in cfg["drop_text_regexes"]:
        re.compile(pattern, re.IGNORECASE)
    for value in (cfg["short_assistant_keep_prob"], cfg["split"]["val_ratio"]):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("Invalid probability")
    for key in ("dry_run", "max_records", "max_dialogs", "sample_preview_size", "max_turn_messages",
                "max_context_tokens", "max_messages_in_block", "max_message_chars", "max_block_chars",
                "reply_max_messages", "reply_max_hours", "time_gap_hours", "merge_same_role_minutes"):
        if cfg[key] < 0:
            raise ValueError("Negative limit")


def grouped_dialogs(cfg, stats):
    groups = defaultdict(list)
    for dialog in iter_dialogs(cfg):
        stats["dialogs_total"] += 1
        kind = dialog["chat_type"]
        stats["chat_types_seen"][kind] += 1
        skip = dialog_skip_reason(dialog, cfg)
        if skip:
            stats["dialogs_skipped"] += 1
            stats["dialog_skip_reasons"][skip] += 1
            continue
        chat = chat_key(dialog)
        if chat in groups and groups[chat][0]["chat_type"] != kind:
            raise ValueError("Ambiguous chat type across fragments")
        if cfg["max_dialogs"] and len(groups) >= cfg["max_dialogs"] and chat not in groups:
            stats["dialogs_skipped"] += 1
            stats["dialog_skip_reasons"]["max_dialogs_reached"] += 1
            continue
        stats["dialogs_included"] += 1
        stats["chat_types_included"][kind] += 1
        groups[chat].append(dialog)
    return groups


def collect_chat(dialogs, cfg, stats, pstats, excluded, rng):
    events = prepare_chat(dialogs, cfg, stats, pstats, excluded)
    blocks = split_into_blocks(events, cfg, stats["sample_reasons"])
    snapshots = {}
    seen = {}
    for block in blocks:
        compact, reason, info = compact_block(block, cfg)
        stats["assistant_merges"] += info["assistant_merges"]
        stats["sample_reasons"]["explicit_continuations"] += info.get("explicit_continuations", 0)
        stats["tail_trimmed_blocks"] += int(info["tail_trimmed"])
        for counts in (stats, pstats):
            counts["blocks_total"] += 1
            counts["blocks_dropped" if compact is None else "blocks_kept"] += 1
        if compact is None:
            stats["reasons"][reason] += 1
            excluded.append({"reason": reason})
            continue

        apply_user_name_template(compact, dialogs[0]["name"], cfg)
        windows = target_windows(compact, cfg, stats["sample_reasons"], snapshots)
        for index, (context, target) in enumerate(windows):
            stats["samples_total"] += 1
            pstats["samples_total"] += 1
            stats["candidate_target_ids"] += len(target["ids"])
            if unavailable_context(context, target):
                stats["sample_reasons"]["context_version_unavailable"] += 1
                stats["quarantined_target_ids"] += len(target["ids"])
                excluded.append({"reason": "context_version_unavailable"})
                continue
            if repeated_source(context, target, seen, stats["sample_reasons"]):
                excluded.append({"reason": "repeat_source_context_only"})
                continue
            short = is_short_assistant(target["content"], cfg)
            if short:
                stats["short_assistant_total"] += 1
                if not cfg["keep_short_assistants"]:
                    stats["short_assistant_dropped"] += 1
                    continue
                if rng.random() >= cfg["short_assistant_keep_prob"]:
                    stats["short_assistant_downsampled"] += 1
                    continue
            if target.get("gap_reply"):
                stats["sample_reasons"]["gap_reply_emitted"] += 1
            dialog = target["source"]
            yield {
                "messages": sample_messages(context, target, cfg),
                "meta": {
                    "dialog_id": dialog["dialog_id"],
                    "block_id": f"{dialogs[0]['dialog_id']}:{compact[0]['id']}",
                    "source_file": dialog["source_file"],
                    "source_path": dialog["source_path"],
                    "chat_id": dialog["chat_id"],
                    "chat_type": dialog["chat_type"],
                    "participant": context[-1]["from"],
                    "sample_type": "baseline",
                    "sample_index": index,
                    "time_start": context[0]["start"].isoformat(),
                    "context_available_at": max(max(m["time"], m.get("edited") or m["time"])
                                                for m in context).isoformat(),
                    "target_time_start": target["start"].isoformat(),
                    "time_end": target["time"].isoformat(),
                    "target_available_at": max(target["time"], target.get("edited") or target["time"]).isoformat(),
                    "context_part_lengths": [m["part_lengths"] for m in context],
                    "target_part_lengths": target["part_lengths"],
                    "short_target": short,
                    "all_short_enabled": cfg["keep_short_assistants"] and cfg["short_assistant_keep_prob"] == 1,
                    "context_message_ids": [mid for m in context for mid in m["ids"]],
                    "target_message_ids": target["ids"],
                    "reply_to_message_id": target.get("reply_to"),
                },
            }


def build_dataset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = deep_update(deepcopy(DEFAULT_CONFIG), cfg)
    output = check_output(cfg)
    check_config(cfg)
    rng = random.Random(int(cfg["split"]["seed"]))
    dry_run = int(cfg["dry_run"])
    limits = [n for n in (dry_run, cfg["max_records"]) if n]
    limit = min(limits, default=0)

    counts = {f"{kind}_{stage}": 0 for kind in ("messages", "blocks", "samples")
              for stage in ("total", "kept", "dropped")}
    stats = {
        **counts,
        "source_mode": cfg["source_mode"],
        "dialogs_total": 0, "dialogs_included": 0, "dialogs_skipped": 0,
        "chat_types_seen": Counter(), "chat_types_included": Counter(),
        "dialog_skip_reasons": Counter(), "sample_reasons": Counter(), "reasons": Counter(),
        "tail_trimmed_blocks": 0, "assistant_merges": 0,
        "short_assistant_total": 0, "short_assistant_kept": 0,
        "short_assistant_downsampled": 0, "short_assistant_dropped": 0,
        "eligible_assistant_ids": 0, "candidate_target_ids": 0, "quarantined_target_ids": 0,
        "dedup_exact_removed": 0, "dedup_near_removed": 0,
        "raw_duplicates_removed": 0, "raw_conflict_ids": 0, "filtered_boundaries": 0,
        "senders_with_aliases": 0, "signature_recovered": 0,
        "peer_name_matches_assistant": 0, "signature_differs_from_title": 0,
        "same_block_repeated_prompt_rows": 0,
        "per_person": {}, "duplicates": [],
    }
    records = []
    excluded = []
    per_chat = {}
    groups = grouped_dialogs(cfg, stats)
    for index, (chat, dialogs) in enumerate(groups.items()):
        pstats = counts.copy()
        stats["per_person"][str(index)] = per_chat[chat] = pstats
        for record in collect_chat(dialogs, cfg, stats, pstats, excluded, rng):
            records.append(record)
            if limit and len(records) >= limit:
                break
        if limit and len(records) >= limit:
            stats["dialog_skip_reasons"]["max_records_reached"] += 1
            break
    del groups
    stats["examples_excluded"] = excluded[:50]
    records = deduplicate(records, cfg, stats)
    train, val = split_train_val(records, cfg)
    verify_split(train, val, cfg, stats)
    for record in records:
        per_chat[chat_key(record["meta"])]["samples_kept"] += 1
    stats["samples_kept"] = len(records)
    stats["short_assistant_kept"] = sum(row["meta"]["short_target"] for row in records)
    stats["short_assistant_deduplicated"] = (stats["short_assistant_total"] - stats["short_assistant_kept"]
                                            - stats["short_assistant_downsampled"] - stats["short_assistant_dropped"])
    stats["all_short_enabled"] = cfg["keep_short_assistants"] and cfg["short_assistant_keep_prob"] == 1
    stats["target_id_coverage"] = ratio(stats["verified_target_ids"], stats["eligible_assistant_ids"])
    stats["uncovered_assistant_ids"] = stats["eligible_assistant_ids"] - stats["verified_target_ids"]
    stats["coverage_limited"] = bool(cfg["max_dialogs"] or limit)
    for counters in [stats, *per_chat.values()]:
        counters["samples_dropped"] = counters["samples_total"] - counters["samples_kept"]

    metrics = compute_final_metrics(records)
    metrics["ratios"]["short_assistant_ratio"] = ratio(
        stats["short_assistant_kept"], len(records)
    )
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {k: cfg[k] for k in DEFAULT_CONFIG if isinstance(cfg[k], (int, float))
                   or k in ("source_mode", "pii_policy")},
        "stats": stats,
        "final_stats": metrics["stats"],
        "length_stats": metrics["length_stats"],
        "context_stats": {"train": context_stats(train), "val": context_stats(val)},
        "ratios": metrics["ratios"],
        "top_duplicates": metrics["top_duplicates"],
        "counts": {"records_total": len(records), "train_records": len(train), "val_records": len(val)},
        "validation_errors": [],
        "examples_excluded": excluded[:20],
        "top_duplicate_pairs": stats["duplicates"][:20],
        "preview_only": bool(dry_run),
    }

    report["config"]["split"] = {k: cfg["split"][k] for k in DEFAULT_CONFIG["split"]}
    # Reserve once, only after validation. Exclusive opens also protect the
    # preview and log. The report is written last as the completion marker.
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    if not dry_run:
        write_jsonl(output / cfg["train_file"], train)
        write_jsonl(output / cfg["val_file"], val)
        write_jsonl(output / cfg["excluded_file"], excluded)
    preview_size = dry_run or cfg["sample_preview_size"]
    if preview_size:
        write_jsonl(output / cfg["samples_file"], rng.sample(records, min(len(records), preview_size)))
    with (output / cfg["log_file"]).open("x", encoding="utf-8") as log:
        print("preview_only:", bool(dry_run), "counts:", json.dumps(report["counts"]), file=log)
    with (output / cfg["report_file"]).open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description="Telegram SFT dataset builder")
    parser.add_argument("--config", help="Path to JSON config")
    parser.add_argument("--output-dir", help="New, non-existing output directory")
    parser.add_argument("--dry_run", "--dry-run", type=int, help="Write only N preview rows and diagnostics")
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
        if args.output_dir is not None:
            cfg["output_dir"] = args.output_dir
        if args.dry_run is not None:
            cfg["dry_run"] = args.dry_run
        report = build_dataset(cfg)
    except FileExistsError:
        parser.error("Output already exists; choose a fresh --output-dir")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, re.error) as exc:
        # Never echo messages, participant names, paths or config values.
        parser.error(f"Build rejected ({type(exc).__name__})")
    print(json.dumps({"preview_only": report["preview_only"], "counts": report["counts"]}))


if __name__ == "__main__":
    main()
