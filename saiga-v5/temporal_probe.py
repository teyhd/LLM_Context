"""Forward-only splits. Only split_partitions produces train/val/test artifacts."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re

from compare_splits import anonymous, canonical_id, digest, source_ids


def instant(meta, key):
    value = meta.get(key)
    if not isinstance(value, str) or len(value) <= 10:
        raise ValueError("missing timestamp")
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (ValueError, OverflowError):
        raise ValueError("invalid timestamp") from None


def stamp(row, key):
    return int(instant(row["meta"], key).timestamp())


def ids(row):
    context, targets = source_ids(row["meta"])
    return context | targets


def signatures(row):
    turns = anonymous(row["messages"])
    return digest(turns[1:-1]), digest(turns[-2:])


def _partition(rows, minimum, exam, gap):
    if type(minimum) is not int or minimum < 2 or gap < timedelta(0):
        raise ValueError("invalid temporal limits")
    groups = defaultdict(list)
    targets = set()
    stats = Counter()
    clocks = {}
    version_keys = ("context_available_at", "target_time_start", "target_available_at")
    for i, row in enumerate(rows):
        meta = row["meta"]
        chat = canonical_id(meta.get("chat_id"))
        if exam:
            if meta.get("all_short_enabled") is not True:
                raise ValueError("temporal inputs must attest full short target retention")
            if not isinstance(meta.get("dialog_id"), str) or not meta["dialog_id"].strip():
                raise ValueError("missing source dialog")
        _, target = source_ids(meta)
        if targets & target:
            raise ValueError("repeated source target")
        targets.update(target)
        start, end = instant(meta, "time_start"), instant(meta, "time_end")
        keys = ["time_start", "time_end"]
        if exam or any(k in meta for k in version_keys):
            context, answer, available = (instant(meta, k) for k in version_keys)
            keys.extend(version_keys)
        else:
            # Backward-compatible in-memory probe only; never written by main.
            stats["unverified_versions"] += 1
            context, answer, available = start, end, end
        for key in keys:
            aware = datetime.fromisoformat(meta[key].replace("Z", "+00:00")).tzinfo is not None
            if clocks.setdefault(chat, aware) != aware:
                raise ValueError("mixed local and UTC timestamps")
        if not start <= context <= answer <= end <= available:
            raise ValueError("inverted chronology or future context")
        block = canonical_id(meta.get("block_id")) if exam else i
        groups[chat].append((end, start, available, block, row))

    parts = [[], [], []] if exam else [[], []]
    for group in groups.values():
        group.sort(key=lambda item: (item[0], item[1]))
        n = len(group)
        late = max(1, n // 10)
        if n < minimum or (exam and late < 2):
            parts[0].extend(item[-1] for item in group)
            continue

        def boundary(count):
            end, start = group[-count][:2]
            return start if group[-count - 1][0] < start else end

        cutoff = boundary(late)
        final = boundary(late // 2) if exam else None
        # A block spanning a boundary is quarantined in full. An edit that
        # crosses the boundary only invalidates the affected target version.
        spans = defaultdict(set)
        slots = [[] for _ in parts]
        for end, start, available, block, row in group:
            slot = 0 if end < cutoff else 2 if exam and end >= final else 1
            spans[block].add(slot)
            slots[slot].append((end, start, available, block, row))
        prior_ids = set()
        for slot, part in enumerate(parts):
            lower = (None, cutoff, final)[slot]
            upper = (cutoff, final - gap if exam else None, None)[slot]
            current_ids = set()
            for end, start, available, block, row in slots[slot]:
                if len(spans[block]) > 1:
                    stats["block_boundary_drop"] += 1
                    continue
                if upper is not None and available >= upper:
                    stats["edit_boundary_drop" if end < upper else "gap_drop"] += 1
                    continue
                lineage = ids(row)
                if slot and (not prior_ids or start < lower or prior_ids & lineage):
                    stats["boundary_drop"] += 1
                    continue
                part.append(row)
                current_ids.update(lineage)
            prior_ids.update(current_ids)

    prompts, pairs = set(), set()
    result = []
    for part in parts:
        kept = []
        new_prompts, new_pairs = set(), set()
        for row in part:
            prompt, pair = signatures(row)
            if prompt in prompts or pair in pairs:
                stats["duplicate_drop"] += 1
                continue
            kept.append(row)
            new_prompts.add(prompt)
            new_pairs.add(pair)
        # Natural repetitions within a partition are not train/eval leakage.
        prompts.update(new_prompts)
        pairs.update(new_pairs)
        if not kept:
            raise ValueError("empty temporal split")
        result.append(kept)
    for name, part in zip(("train", "val", "test"), result):
        stats[name] = len(part)
        stats[name + "_target_ids"] = sum(len(r["meta"]["target_message_ids"]) for r in part)
        stats[name + "_short"] = sum(r["meta"].get("short_target") is True for r in part)
    stats["source_target_ids"] = len(targets)
    stats["source_rows"] = sum(map(len, groups.values()))
    stats["excluded_target_ids"] = len(targets) - sum(
        len(r["meta"]["target_message_ids"]) for part in result for r in part
    )
    return (*result, stats)


def split(rows, minimum=100):
    """Two-way diagnostic only, including legacy rows without version times."""
    train, temporal, stats = _partition(rows, minimum, False, timedelta(0))
    stats.update(temporal=len(temporal),
                 seen_chats=len({canonical_id(r["meta"]["chat_id"]) for r in temporal}),
                 long_context=sum(len(r["messages"]) >= 9 for r in temporal),
                 single_turn=sum(len(r["messages"]) == 3 for r in temporal))
    return train, temporal, stats


def split_partitions(rows, minimum=100, gap_seconds=7200):
    """Known chats, disjoint message IDs, strict as-of versions, whole blocks."""
    if type(gap_seconds) is not int or gap_seconds < 0:
        raise ValueError("invalid temporal gap")
    train, val, test, stats = _partition(rows, minimum, True, timedelta(seconds=gap_seconds))
    stats["split_mode"] = "temporal"
    stats.update(gap_seconds=gap_seconds, minimum=minimum)
    return train, val, test, stats


def query(row):
    text = row["messages"][-2]["content"]
    match = re.fullmatch(r"Собеседник: [^\n]+\nСообщение: (.*)\nОтветь:", text, re.S)
    if not match:
        raise ValueError("unexpected template")
    return canonical_id(row["meta"]["chat_id"]), match[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="candidate train.jsonl only")
    parser.add_argument("dest", type=Path, help="new directory for temporal train/val/test")
    parser.add_argument("--minimum", type=int, default=100)
    parser.add_argument("--gap-seconds", type=int, default=7200, help="embargo between validation and test")
    args = parser.parse_args()
    if args.source.name != "train.jsonl":
        parser.error("use only the train partition")
    os.umask(0o077)
    with args.source.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    train, val, test, stats = split_partitions(rows, args.minimum, args.gap_seconds)
    args.dest.mkdir(mode=0o700, exist_ok=False)
    for name, records in (("train", train), ("val", val), ("test", test)):
        with (args.dest / (name + ".jsonl")).open("x", encoding="utf-8") as out:
            for row in records:
                print(json.dumps(row, ensure_ascii=False), file=out)
    with (args.dest / "counts.json").open("x") as out:
        json.dump(stats, out)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
