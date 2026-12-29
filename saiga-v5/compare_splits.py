"""Aggregate-only comparison, never print identifiers, source hashes or example text."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import re
import unicodedata
from pathlib import Path
from statistics import median


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).digest()


def canonical_id(value):
    if type(value) not in (int, str):
        raise ValueError("invalid source identifier")
    key = str(value).strip()
    if not key or not key.isprintable() or re.search(r"\s", key):
        raise ValueError("invalid source identifier")
    return str(int(key)) if re.fullmatch(r"[+-]?[0-9]+", key) else key


def source_ids(meta):
    chat = canonical_id(meta.get("chat_id"))
    groups = []
    for key in ("context_message_ids", "target_message_ids"):
        raw = meta.get(key)
        if not isinstance(raw, list) or not raw:
            raise ValueError("missing source lineage")
        groups.append({(chat, canonical_id(x)) for x in raw})
        if len(groups[-1]) != len(raw):
            raise ValueError("repeated message in one turn")
    if groups[0] & groups[1]:
        raise ValueError("target in context")
    return groups


def anonymous(turns):
    # Strip only the speaker header, never names or facts in the actual body.
    result = []
    for turn in turns:
        text = turn["content"]
        if turn["role"] == "user":
            text = re.sub(r"^(?:Имя собеседника|Собеседник):[^\r\n]*\r?\n", "", text)
        result.append((turn["role"], " ".join(unicodedata.normalize("NFC", text).split())))
    return result


def measure(file, *, tok=None, cfg=None):
    counts = Counter()
    chats = Counter()
    keys = {key: set() for key in ("examples", "prompts", "last_pairs", "anonymous_examples",
                                   "anonymous_prompts", "anonymous_last_pairs", "messages", "targets")}
    if tok is not None:
        from sft_quality import encode_sample, encoded_key
        if not cfg or "max_seq_len" not in cfg:
            raise ValueError("token comparison requires sequence limits")
        keys.update(token_examples=set(), token_prompts=set(), token_answers=set(), accepted_targets=set())
    blocks = defaultdict(set)
    lengths = []
    with file.open(encoding="utf-8") as stream:
        for record in stream:
            row = json.loads(record)
            meta, turns = row["meta"], row["messages"]
            key = canonical_id(meta.get("chat_id"))
            context, targets = source_ids(meta)
            counts["repeated_target_ids"] += len(keys["targets"] & targets)
            keys["messages"].update(context | targets)
            keys["targets"].update(targets)
            chats[key] += 1
            prompt = digest(turns[:-1])
            keys["prompts"].add(prompt)
            keys["examples"].add(digest(turns))
            keys["last_pairs"].add(digest(turns[-2:]))
            anon = anonymous(turns)
            keys["anonymous_examples"].add(digest(anon))
            anonymous_prompt = digest(anon[1:-1])
            keys["anonymous_prompts"].add(anonymous_prompt)
            keys["anonymous_last_pairs"].add(digest(anon[-2:]))
            blocks[(key, canonical_id(meta["block_id"]), anonymous_prompt)].add(digest(anon[-1]))
            counts["one_word_targets"] += len(turns[-1]["content"].split()) == 1
            counts["short_targets"] += meta.get("short_target") is True
            counts["unknown_short_status"] += type(meta.get("short_target")) is not bool
            if tok is not None:
                encoded = encode_sample(tok, turns[:-1], turns[-1]["content"], cfg, counts)
                if encoded is not None:
                    labels = encoded["labels"]
                    boundary = next(i for i, label in enumerate(labels) if label != -100)
                    keys["accepted_targets"].update(targets)
                    keys["token_examples"].add(encoded_key(encoded))
                    keys["token_prompts"].add(digest(encoded["input_ids"][:boundary]))
                    keys["token_answers"].add(digest(labels[boundary:]))
            n = len(turns) - 2
            lengths.append(n)
            counts["single_turn"] += n == 1
            counts["at_least_seven"] += n >= 7
            counts["invalid_order"] += (
                len(turns) < 3
                or len(turns) % 2 == 0
                or any(
                    m["role"] != ("system" if i == 0 else "user" if i % 2 else "assistant")
                    for i, m in enumerate(turns)
                )
            )
            lines = turns[-1]["content"].splitlines()
            counts["adjacent_equal_lines"] += any(a == b for a, b in zip(lines, lines[1:]))
            counts["media"] += any("<media>" in m["content"].lower() for m in turns)
    counts["multiple_answers_same_block_prompt"] = sum(len(v) > 1 for v in blocks.values())
    if tok is not None:
        counts["accepted_target_ids"] = len(keys["accepted_targets"])
        counts["excluded_target_ids"] = len(keys["targets"] - keys["accepted_targets"])
    counts["median_context_messages"] = median(lengths) if lengths else None
    counts.update(
        rows=len(lengths),
        chats=len(chats),
        unique_message_ids=len(keys["messages"]),
        unique_target_ids=len(keys["targets"]),
        token_comparison=tok is not None,
        top1=max(chats.values(), default=0),
        top3=sum(v for _, v in chats.most_common(3)),
    )
    return counts, dict(chats=set(chats), **keys)


def compare(prior, new, *, tok=None, cfg=None):
    results, known = {}, {}
    for key, path in [("prior", prior), ("new", new)]:
        for split in ("train", "val"):
            name = key + "_" + split
            results[name], known[name] = measure(path / (split + ".jsonl"), tok=tok, cfg=cfg)
    coverage = {"targets": "target_coverage"}
    if tok is not None:
        coverage["accepted_targets"] = "accepted_target_coverage"
    for split in ("train", "val"):
        for field, metric in coverage.items():
            old, current = (known[key + "_" + split][field] for key in ("prior", "new"))
            results[split + "_" + metric] = dict(
                retained=len(old & current), lost=len(old - current), gained=len(current - old)
            )
    for source, target in [("prior_train", "prior_val"), ("new_train", "new_val"),
                           ("prior_train", "new_val"), ("new_train", "prior_val")]:
        results[source + "_overlap_" + target] = {
            k: len(values & known[target][k]) for k, values in known[source].items()
        }
        for a, b in ((source, target), (target, source)):
            results[source + "_overlap_" + target][a + "_targets_in_" + b] = len(
                known[a]["targets"] & known[b]["messages"]
            )
    return results


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("prior", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.prior, args.new), sort_keys=True, indent=2))
