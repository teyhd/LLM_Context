"""Saiga SFT invariants shared by training, monitoring and CPU-only acceptance."""

import hashlib
import json
import math
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

SAIGA = "IlyaGusev/saiga_yandexgpt_8b"
REVISION = "de2903f9e28aa90bc8ec3a6e9ec6f8fa01bc0261"
STATE = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "trainer_state.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
)
MARKER = re.compile(
    r"<media>|<\|(?:start_header_id|end_header_id|eot_id|begin_of_text|end_of_text)\|>|</?s>", re.I
)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON field")
    return dict(pairs)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    tmp.replace(path)


def prompt_and_ids(tok, history, limit, answer=None, answer_limit=None, counts=None):
    """Render the target in its actual context: standalone encoding adds a space."""
    if not history or history[-1]["role"] != "user":
        raise ValueError("expected final user turn")
    head = history[:1] if history[0]["role"] == "system" else []
    turns = history[len(head) :]
    if any(m["role"] != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(turns)):
        raise ValueError("non-alternating context")
    while turns:
        ctx = head + turns
        prompt = tok.apply_chat_template(ctx, tokenize=False, add_generation_prompt=True)
        prefix = tok(prompt, truncation=False, add_special_tokens=False).input_ids
        if not prefix or (tok.bos_token_id is not None and prefix[:2] == [tok.bos_token_id] * 2):
            raise ValueError("empty prompt or duplicate BOS")
        suffix = []
        if answer is not None:
            complete = tok.apply_chat_template(
                ctx + [{"role": "assistant", "content": answer}], tokenize=False, add_generation_prompt=False
            )
            full = tok(complete, truncation=False, add_special_tokens=False).input_ids
            if full[: len(prefix)] != prefix or full[-1] != tok.eos_token_id:
                raise ValueError("inconsistent SFT boundary or end token")
            suffix = full[len(prefix) :]
            if len(suffix) < 2 or tok.eos_token_id in suffix[:-1]:
                raise ValueError("empty answer or embedded end token")
            if answer_limit and len(suffix) - 1 > answer_limit:
                return None, "answer_too_long"
        if len(prefix) + len(suffix) <= limit:
            if counts is not None and len(history) > len(ctx):
                counts["trimmed_history"] += 1
                counts["removed_pairs"] += (len(history) - len(ctx)) // 2
            return (prompt, prefix, suffix), None
        turns = turns[2:]
    return None, "last_turn_too_long"


def encode_sample(tok, ctx, answer, cfg, counts):
    result, reason = prompt_and_ids(
        tok, ctx, cfg["max_seq_len"], answer, cfg.get("max_answer_tokens"), counts
    )
    if reason:
        counts[reason] += 1
        return None
    _, prefix, target = result
    ids = prefix + target
    counts["accepted"] += 1
    counts["supervised_tokens"] += len(target)
    counts["tokens"] += len(ids)
    return dict(
        input_ids=ids, attention_mask=[1] * len(ids), labels=[-100] * len(prefix) + target, length=len(ids)
    )


def validate_row(messages, system=None, template=None):
    if not isinstance(messages, list) or len(messages) < 3 or len(messages) % 2 != 1:
        raise ValueError("expected system and complete user/assistant pairs")
    for idx, msg in enumerate(messages):
        role = "system" if idx == 0 else ("user" if idx % 2 else "assistant")
        text = msg.get("content")
        if msg.get("role") != role or not isinstance(text, str) or not text.strip() or MARKER.search(text):
            raise ValueError("bad SFT turn or control marker")
        if role == "system" and system and text != system:
            raise ValueError("system prompt differs")
        if role == "user" and template:
            start, rest = template.split("{who}")
            middle, end = rest.split("{text}")
            who, sep, body = text[len(start) :].partition(middle)
            if not (
                text.startswith(start)
                and who.strip()
                and "\n" not in who
                and sep
                and body.endswith(end)
                and body[: len(body) - len(end)].strip()
            ):
                raise ValueError("invalid user template")


def check_records(train, val, prompt, split_mode="chat", *, require_known=True, gap_seconds=0):
    from compare_splits import canonical_id, source_ids
    from temporal_probe import instant, signatures

    if not train or not val:
        raise ValueError("both train and validation must be nonempty")
    if split_mode not in ("chat", "temporal"):
        raise ValueError("invalid split mode")
    sets = []
    bounds = []
    for part in (train, val):
        dialogs = set()
        records = set()
        chats, messages, targets, prompts, pairs, blocks = (set() for _ in range(6))
        times = {}
        for i, row in enumerate(part, 1):
            try:
                validate_row(row["messages"], prompt["system_prompt"], prompt["user_instruction_template"])
                meta = row["meta"]
                dialog = str(meta.get("dialog_id") or "").strip()
                chat = canonical_id(meta["chat_id"])
                if not dialog or not chat:
                    raise ValueError("missing chat or dialog")
                dialogs.add(dialog)
                chats.add(chat)
                context, target = source_ids(meta)
                if target & targets:
                    raise ValueError("duplicate target ID")
                targets.update(target)
                messages.update(context | target)
                if split_mode == "temporal":
                    start, visible, answer, sent, end = (instant(meta, k) for k in (
                        "time_start", "context_available_at", "target_time_start", "time_end", "target_available_at"))
                    if not start <= visible <= answer <= sent <= end or meta.get("all_short_enabled") is not True:
                        raise ValueError("invalid time range or sampled short turns")
                    blocks.add((chat, canonical_id(meta["block_id"])))
                    prompt_key, pair = signatures(row)
                    prompts.add(prompt_key)
                    pairs.add(pair)
                    first, last = times.get(chat, (start, end))
                    times[chat] = min(first, start), max(last, end)
                records.add(hashlib.sha256(json.dumps(row["messages"], sort_keys=True).encode()).digest())
            except (KeyError, TypeError, AttributeError, ValueError) as err:
                raise ValueError(f"invalid split {len(sets)} row {i}: {type(err).__name__}") from err
        sets.append((messages, records, chats, dialogs) if split_mode == "chat"
                    else (messages, records, blocks, prompts, pairs))
        bounds.append(times)
    if any(a & b for a, b in zip(*sets)):
        raise ValueError("train/validation overlap")
    if split_mode == "temporal":
        earlier, later = bounds
        if ((require_known and not later.keys() <= earlier.keys())
                or any((later[c][0] - earlier[c][1]).total_seconds() <= gap_seconds
                       for c in later.keys() & earlier.keys())):
            raise ValueError("invalid temporal boundary")


def encoded_key(sample):
    # Hash after context fitting, including the target boundary, not the raw window.
    return hashlib.sha256(json.dumps([sample["input_ids"], sample["labels"]]).encode()).digest()


def eval_metrics(items):
    """Batch size one: (answer NLL, supervised token count, chat) in validation order."""
    chats = defaultdict(list)
    total, tokens = 0.0, 0
    for loss, n, chat in items:
        loss = check_loss(loss)
        if n <= 0:
            raise ValueError("empty validation target")
        total += loss * n
        tokens += n
        chats[chat].append(loss)
    if not tokens:
        raise ValueError("empty validation")
    return dict(eval_token_nll=total / tokens, eval_token_ppl=math.exp(min(total / tokens, 700)),
                eval_chat_nll=sum(sum(a) / len(a) for a in chats.values()) / len(chats))


def warmup(cfg, size):
    steps = int(cfg.get("max_steps") or 0)
    if steps <= 0:
        updates = math.ceil(size / (cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]))
        steps = math.ceil(updates * cfg["num_epochs"])
    n = cfg.get("warmup_steps")
    if n is None:
        n = cfg.get("effective_warmup_steps")
    if n is None:
        n = int(steps * cfg["warmup_ratio"])
    if steps <= 0 or int(n) != n or not 0 <= n < steps:
        raise ValueError("invalid warmup or empty schedule")
    return steps, int(n)


def checkpoint_digest(path):
    run = path.parent
    check_loss(read(run / "baseline.json")["eval_loss"])
    if any((p / "adapter_config.json").is_file() for p in path.iterdir() if p.is_dir()):
        raise ValueError("nested PEFT adapters make resume ambiguous")
    if any((path / name).is_symlink() or not (path / name).is_file() or not (path / name).stat().st_size for name in STATE):
        raise ValueError("incomplete checkpoint")
    return {**{name: sha(path / name) for name in STATE},
            "input_contract_sha256": sha(run / "input_contract.json"),
            "baseline_sha256": sha(run / "baseline.json")}


def seal_checkpoint(path):
    """Publish a self-contained inference snapshot before a later full-state rotation."""
    seal = checkpoint_digest(path)
    if path.name != f"checkpoint-{read(path / 'trainer_state.json')['global_step']}":
        raise ValueError("checkpoint step mismatch")
    archive = path.parent / "adapter-archive"
    archive.mkdir(mode=0o700, exist_ok=True)
    dest = archive / path.name
    if archive.is_symlink() or dest.exists() or dest.is_symlink():
        raise FileExistsError("unsafe or existing archive")
    with tempfile.TemporaryDirectory(dir=archive, prefix=".saving-") as tmp:
        stage = Path(tmp)
        for name in STATE[:3]:
            shutil.copyfile(path / name, stage / name)
            if sha(stage / name) != seal[name]:
                raise ValueError("changed during archive copy")
        write_json(stage / "complete.json", {k: v for k, v in seal.items() if k not in STATE[3:]})
        stage.rename(dest)
    write_json(path / "complete.json", seal)


def verify_audit(receipt, contract, train_rows, val_rows):
    if (
        receipt.get("mode") != "audit"
        or receipt.get("legacy_eval_only") is not False
        or receipt.get("inputs") != contract
    ):
        raise ValueError("full audit required for these exact inputs")
    sizes = {"train": train_rows, "val": val_rows}
    if "test.jsonl" in contract:
        if receipt.get("exact_schedule") is not True:
            raise ValueError("unsealed temporal schedule")
        sizes["test"] = receipt.get("test_rows", 0)
    for key, n in sizes.items():
        part = receipt[key]
        if (
            type(n) is not int or n <= 0 or receipt[key + "_rows"] != n
            or part["accepted"] <= 0
            or sum(part.get(k, 0) for k in ("accepted", "answer_too_long", "last_turn_too_long")) != n
        ):
            raise ValueError("incomplete audit")


def verify_resume(path, run_dir, contract):
    if Path(path).is_symlink():
        raise ValueError("redirected checkpoint")
    path = Path(path).resolve()
    if path.parent != run_dir.resolve() or not re.fullmatch("checkpoint-[0-9]+", path.name):
        raise ValueError("resume requires a checkpoint from the same run")
    if read(run_dir / "input_contract.json") != contract:
        raise ValueError("resume inputs changed")
    if not (run_dir / "baseline.json").is_file():
        raise ValueError("missing baseline")
    check_loss(read(run_dir / "baseline.json")["eval_loss"])
    if read(path / "complete.json") != checkpoint_digest(path):
        raise ValueError("checkpoint failed integrity verification")
    state = read(path / "trainer_state.json")
    step = int(path.name.split("-")[-1])
    if step <= 0 or state["global_step"] != step or state["max_steps"] <= step:
        raise ValueError("invalid or finished checkpoint")
    if any(int(p.name[11:]) > step for p in run_dir.glob("checkpoint-*") if p.name[11:].isdigit()):
        raise ValueError("newer checkpoint exists; recover in an isolated copy")
    best = state.get("best_model_checkpoint")
    if best:
        best = Path(best).resolve()
        if best.parent != run_dir.resolve() or read(best / "complete.json") != checkpoint_digest(best):
            raise ValueError("missing or damaged best checkpoint")
    return str(path)


def check_loss(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("missing or invalid validation loss")
    return float(value)


def selection(baseline, loss):
    improved = check_loss(loss) < check_loss(baseline)
    return {
        "baseline": baseline,
        "eval_loss": loss,
        "candidate": improved,
        "status": "pending_blind_review" if improved else "keep_baseline",
    }
