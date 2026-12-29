"""Offline data audit. Training requires a second, explicit invocation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import builder
from compare_splits import canonical_id
from recipe import RATES, profile
import sft_quality as q
from temporal_probe import split_partitions


class FixtureTokenizer:
    """Character IDs for exercising the label contract, never a Saiga estimate."""
    bos_token_id, eos_token_id = 1, 2

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        return "\x01" + "".join(m["role"] + ":" + m["content"] + "\x02" for m in messages) + (
            "assistant:" if add_generation_prompt else ""
        )

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=list(map(ord, text)))


def prompt_settings(path=None):
    fields = ("system_prompt", "user_instruction_template", "use_user_name_template")
    cfg = builder.apply_prompt_config(dict(builder.DEFAULT_CONFIG, prompt_config=path), required=True)
    if not cfg["system_prompt"].strip() or builder.SPECIAL.search(cfg["system_prompt"]):
        raise ValueError("invalid system prompt")
    builder.user_pattern(cfg)
    return {key: cfg[key] for key in fields}


def audit(parts, tok, cfg, gap, prompt):
    train, val, test = parts
    q.check_records(train, val, prompt, "temporal")
    q.check_records(train, test, prompt, "temporal")
    q.check_records(val, test, prompt, "temporal", require_known=False, gap_seconds=gap)
    contract = {"recipe": cfg, "gap_seconds": gap, "prompt": prompt,
                "tokenizer": type(tok).__name__}
    summary = dict(mode="audit", inputs=contract, legacy_eval_only=False, exact_schedule=True)
    samples, eval_info, seen = {}, [], set()
    for name, rows in zip(("train", "val", "test"), parts):
        counts, keys = Counter(), set()
        digest = hashlib.sha256()
        if name != "test":
            samples[name] = []
        for row in rows:
            digest.update(json.dumps(row, sort_keys=True, allow_nan=False).encode() + b"\n")
            turns = row["messages"]
            sample = q.encode_sample(tok, turns[:-1], turns[-1]["content"], cfg, counts)
            if sample is None:
                continue
            key = q.encoded_key(sample)
            if key in seen:
                raise ValueError("cross-split overlap after context fitting")
            keys.add(key)
            if name != "test":
                samples[name].append(sample)
            if name == "val":
                eval_info.append((sum(x != -100 for x in sample["labels"]), canonical_id(row["meta"]["chat_id"])))
        seen.update(keys)
        contract[name + ".jsonl"] = digest.hexdigest()
        summary[name + "_rows"] = len(rows)
        if not counts["accepted"]:
            raise ValueError(f"no accepted rows in {name}")
        summary[name] = dict(counts)
    q.verify_audit(summary, contract, len(train), len(val))
    summary["schedule_steps"], summary["warmup_steps"] = q.warmup(cfg, len(samples["train"]))
    return summary, samples, eval_info


def synthetic_parts(prompt):
    messages = []
    for i in range(100):
        for role, text in enumerate((f"Задача {i}: готово?", "Да")):
            messages.append(dict(type="message", id=len(messages) + 1, from_id=f"user{role+1}",
                                 text=text, date_unixtime=str(1700000000 + 12000*i + 60*role),
                                 **{"from": ("Peer", "Owner")[role]}))
    with tempfile.TemporaryDirectory() as tmp:
        source, out = Path(tmp) / "fixture.json", Path(tmp) / "output"
        chat = dict(id=2, name="Fixture", type="personal_chat", messages=messages)
        source.write_text(json.dumps({"chats": {"list": [chat]}}), encoding="utf-8")
        builder.build_dataset(dict(source_mode="telegram_full_export", input_file=str(source),
                                   assistant_ids=["user2"], output_dir=str(out), reply_across_gaps=True,
                                   split={"val_ratio": 0.0}, **prompt))
        rows = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    return split_partitions(rows)


def demo(prompt=None):
    prompt = prompt or prompt_settings()
    train, val, test, stats = synthetic_parts(prompt)
    summary, samples, _ = audit((train, val, test), FixtureTokenizer(), profile(RATES[0]),
                                stats["gap_seconds"], prompt)
    for part in samples.values():
        for sample in part:
            target = [ord("Д"), ord("а"), 2]
            if sample["labels"] != [-100] * (sample["length"] - len(target)) + target:
                raise ValueError("inconsistent synthetic supervision")
    return dict(mode="synthetic", accepted=[summary[k]["accepted"] for k in ("train", "val", "test")],
                planned_updates=summary["schedule_steps"], optimizer_steps=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="directory produced by temporal_probe.py")
    parser.add_argument("--prompt-config", type=Path, help="same prompt JSON as builder.prompt_config")
    parser.add_argument("--lr", type=float, choices=RATES, default=RATES[0])
    parser.add_argument("--train", type=Path, metavar="NEW_RUN_DIR")
    parser.add_argument("--approved-audit", type=Path)
    args = parser.parse_args()
    if bool(args.train) != bool(args.approved_audit) or (args.train and not args.data):
        parser.error("training requires --data, --approved-audit and --train together")
    prompt = prompt_settings(args.prompt_config)
    if not args.data:
        print(json.dumps(demo(prompt)))
        return

    if args.train:
        approved = q.read(args.approved_audit)
        if approved["inputs"]["prompt"] != prompt:
            raise ValueError("approved prompt differs; review the new inputs first")

    from transformers import AutoTokenizer

    cfg = profile(args.lr)
    counts = q.read(args.data / "counts.json")
    if counts["split_mode"] != "temporal" or counts["gap_seconds"] < 7200:
        raise ValueError("expected temporal split with at least two hours of embargo")
    parts = []
    for name in ("train", "val", "test"):
        with (args.data / (name + ".jsonl")).open(encoding="utf-8") as f:
            rows = [json.loads(line, object_pairs_hook=q.unique) for line in f]
        if len(rows) != counts[name]:
            raise ValueError("partition size changed")
        parts.append(rows)
    tok = AutoTokenizer.from_pretrained(q.SAIGA, revision=q.REVISION, local_files_only=True, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    summary, samples, info = audit(parts, tok, cfg, counts["gap_seconds"], prompt)
    if args.train:
        if approved != summary:
            raise ValueError("audit mismatch; review the new inputs first")
        from backend import train
        summary = train(cfg, args.train, tok, samples, info, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
