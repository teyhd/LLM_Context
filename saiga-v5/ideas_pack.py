"""Compile an explicitly reviewed channel into private, non-production QA artifacts."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re

from builder import DEFAULT_CONFIG
from sft_quality import validate_row

SYSTEM = DEFAULT_CONFIG["system_prompt"]
TEMPLATE = DEFAULT_CONFIG["user_instruction_template"]

DECISIONS = {"format_only", "dated_only", "uncertain", "description", "service"}
TAGS = {"indoor", "outdoor", "mixed", "animals", "heat", "jump",
        "museum", "transport", "quiet", "tech", "art", "walk",
        "puzzles", "freeplan", "games", "photo", "active", "science", "relax"}
# Additional lint only. The hand review, not a date regex, decides eligibility.
VOLATILE = re.compile(
    r"\d|₽|https?://|@\w|<[^>]+>|\b(?:руб\w*|январ\w*|феврал\w*|март\w*|апрел\w*|ма[яйе]|"
    r"ию[нл]\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*|сегодня|завтра|"
    r"сейчас открыт\w*|забронировал\w*|записал\w*|места есть|есть места|бесплатно|"
    r"сеанс\w*|расписани\w*|акци[яию]|фестивал\w*|ярмарк\w*|выставк\w*|"
    r"понедельник\w*|вторник\w*|сред[уыае]|четверг\w*|пятниц\w*|суббот\w*|воскресень\w*|"
    r"успе[йе]\w*|послезавтра|до конца (?:недели|месяца|года)|последн\w+ (?:день|шанс)|"
    r"(?:показ|продажа|регистрация|запись) (?:ещ[её] )?(?:ид[её]т|открыт\w*)|"
    r"ещ[её] (?:ид[её]т|работает)|(?:остались|осталось|есть) билет\w*)\b", re.I)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def key(text):
    return " ".join(re.findall(r"\w+", text.lower().replace("ё", "е")))


def example(source, kind):
    turns, who = source["turns"], source["who"]
    require(isinstance(turns, list) and len(turns) in (2, 4, 6), "incomplete dialogue")
    require(re.fullmatch(r"[А-ЯЁ][а-яё]{1,24}", who), "invalid synthetic name")
    require(re.fullmatch(r"[a-z_]{2,30}", source["key"]), "invalid case key")
    messages = [dict(role="system", content=SYSTEM)]
    for i, body in enumerate(turns):
        require(isinstance(body, str) and body.strip() == body and 0 < len(body) <= 500
                and "\n" not in body and not re.search(r"https?://|@|<|>|Собеседник:|Ответь(?: как [^:]+)?:", body),
                "unsafe dialogue")
        if i % 2:
            require(not VOLATILE.search(body), "time-sensitive answer")
            messages.append(dict(role="assistant", content=body))
        else:
            messages.append(dict(role="user", content=TEMPLATE.format(who=who, text=body)))
    validate_row(messages, SYSTEM, TEMPLATE)
    return dict(messages=messages, meta=dict(origin="synthetic_ideas_review", case=source["key"],
                                             purpose=kind, owner_authored=False, train_allowed=False))


def prepare(review, challenge):
    c, entries = review["coverage"], review["entries"]
    require(review["schema"] == 1 and c["complete"] is True and c["coverage_complete"] is True
            and not c["continuation"] and c["unavailable"] == c["unavailable_chats"] == 0
            and c["scope_chat_count"] == 1 and c["media"] == 0
            and len(entries) == c["scanned"] > 0, "incomplete or unsupported source")
    require(type(review["chat_id"]) is int and review["chat_id"] < 0, "expected a channel")
    require(all(type(e["message_id"]) is int and e["message_id"] > 0 for e in entries)
            and len({e["message_id"] for e in entries}) == len(entries), "duplicate source")
    counts = Counter(e["decision"] for e in entries)
    require(set(counts) <= DECISIONS and counts["format_only"], "unreviewed or empty snapshot")
    records, formats = [], []
    for entry in entries:
        if entry["decision"] != "format_only":
            require("review" not in entry, "blocked source contains a positive example")
            continue
        r = entry["review"]
        require(set(r) == {"activity", "hint", "key", "tags", "turns", "who"}, "unexpected review fields")
        tags = set(r["tags"])
        require(tags <= TAGS and len(tags & {"indoor", "outdoor", "mixed"}) == 1, "invalid format")
        require(r["activity"].strip() and not VOLATILE.search(r["activity"]), "unsafe format")
        # Never pass the source title, proposed date, URL, venue hint or sender to the model.
        formats.append(dict(key=r["key"], tags=sorted(tags), activity=r["activity"]))
        records.append(example(r, "advice"))
    for guard in review["guards"]:
        require(set(guard) == {"key", "who", "turns"}, "invalid guard")
        records.append(example(guard, "guard"))
    require(len({x["meta"]["case"] for x in records}) == len(records), "duplicate case")
    require(challenge and len({x["id"] for x in challenge}) == len(challenge), "missing or duplicate challenges")
    holdout = set()
    for item in challenge:
        require(set(item) == {"id", "user_turns", "criterion"} and item["criterion"].strip()
                and item["user_turns"] and all(key(t) for t in item["user_turns"]), "bad challenge")
        holdout.update(key(t) for t in item["user_turns"])
    reviewed = [e["review"] for e in entries if "review" in e] + review["guards"]
    for offset in (0, 1):
        texts = [key(t) for r in reviewed for t in r["turns"][offset::2]]
        require(len(set(texts)) == len(texts) and not holdout.intersection(texts), "duplicate or challenge leakage")
    summary = dict(source_decisions=dict(counts), formats=len(formats), candidate_rows=len(records),
                   multi_turn=sum(len(x["messages"]) > 3 for x in records), challenges=len(challenge),
                   training_allowed=False, event_schedule_included=False, status="review_only")
    return formats, records, summary


def shortlist(formats, *, require_tags=(), avoid=(), seen=()):
    """Strict structured filters. Does not infer availability, travel time or price."""
    need, skip = set(require_tags), set(avoid)
    require((need | skip) <= TAGS and not need & skip, "unsupported or incompatible constraints")
    if skip & {"indoor", "outdoor"}:
        skip.add("mixed")
    require(not need & skip, "incompatible setting")
    return [card["activity"] for card in formats
            if set(card) == {"activity", "key", "tags"} and not VOLATILE.search(card["activity"])
            and card["key"] not in seen and need <= set(card["tags"]) and not skip.intersection(card["tags"])]


def read_private(path):
    require(path.absolute() == path.resolve(strict=True) and path.is_file()
            and path.stat().st_nlink == 1 and path.stat().st_uid == os.getuid()
            and not path.stat().st_mode & 0o077, "unsafe input")
    return path.read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--review-sha256", required=True)
    parser.add_argument("--challenge-sha256", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    root = args.directory.absolute()
    require(root.resolve(strict=True) == root and root.stat().st_uid == os.getuid()
            and not root.stat().st_mode & 0o077, "use a private directory")
    require(re.fullmatch(r"[A-Za-z0-9_-]{1,40}", args.version), "unsafe version")
    raw, panel = read_private(root / "review.json"), read_private(root / "challenge.jsonl")
    require((digest(raw), digest(panel)) == (args.review_sha256, args.challenge_sha256),
            "inputs changed: review again")
    formats, records, summary = prepare(json.loads(raw), [json.loads(x) for x in panel.splitlines()])
    out = root / args.version
    os.umask(0o077)
    out.mkdir(mode=0o700)
    summary.update(review_sha256=digest(raw), challenge_sha256=digest(panel), outputs={})
    for name, items in (("formats.jsonl", formats), ("candidate.jsonl", records)):
        content = "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in items).encode()
        with (out / name).open("xb") as f:
            f.write(content)
        summary["outputs"][name] = digest(content)
    with (out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("sha256")}))


if __name__ == "__main__":
    main()
