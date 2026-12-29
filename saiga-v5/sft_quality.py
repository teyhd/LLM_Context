"""Saiga SFT invariants shared by training, monitoring and CPU-only acceptance."""

import hashlib
import json
import math
import os
import re
import shutil
import stat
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
CHECKPOINT_EXTRAS = {"README.md", "training_args.bin"}
RESUME_PINS = ("resume_sha256", "resume_best_sha256")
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


def sync_path(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    sync_path(path.parent)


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


def _checkpoint_file(path):
    try:
        info = path.lstat()
    except FileNotFoundError as err:
        raise ValueError(f"missing checkpoint file: {path.name}") from err
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_size
            or info.st_uid != os.geteuid() or info.st_mode & 0o022):
        raise ValueError(f"unsafe or empty checkpoint file: {path.name}")
    return path


def _checkpoint_json(path):
    raw = _checkpoint_file(path).read_bytes()
    value = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError(f"invalid checkpoint metadata: {path.name}")
    return value, hashlib.sha256(raw).hexdigest()


def _checkpoint_path(path, *, canonical=False):
    path = Path(path).absolute()
    resolved = path.resolve()
    if path.is_symlink() or (canonical and resolved != path) or not path.is_dir():
        raise ValueError("missing or redirected checkpoint directory")
    info = path.stat()
    if info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise ValueError("checkpoint directory is not owned and protected")
    return resolved


def checkpoint_digest(path):
    path = _checkpoint_path(path)
    names = {p.name for p in path.iterdir()}
    if not set(STATE) <= names <= set(STATE) | CHECKPOINT_EXTRAS | {"complete.json"}:
        raise ValueError("incomplete checkpoint or unexpected checkpoint files")
    baseline, baseline_sha = _checkpoint_json(path.parent / "baseline.json")
    check_loss(baseline["eval_loss"])
    return {**{name: sha(_checkpoint_file(path / name)) for name in sorted(names - {"complete.json"})},
            "input_contract_sha256": sha(_checkpoint_file(path.parent / "input_contract.json")),
            "baseline_sha256": baseline_sha}


def verify_checkpoint(path, expected=None):
    path = _checkpoint_path(path)
    seal, digest = _checkpoint_json(path / "complete.json")
    if expected is not None and digest != expected:
        raise ValueError("checkpoint seal changed after review")
    if seal != checkpoint_digest(path):
        raise ValueError("checkpoint failed integrity verification")
    state, state_digest = _checkpoint_json(path / "trainer_state.json")
    if state_digest != seal["trainer_state.json"]:
        raise ValueError("checkpoint state changed during verification")
    if (type(state.get("global_step")) is not int or state["global_step"] <= 0
            or path.name != f"checkpoint-{state['global_step']}" or type(state.get("max_steps")) is not int
            or state["max_steps"] < state["global_step"]):
        raise ValueError("checkpoint does not match Trainer state")
    return state, digest


def seal_checkpoint(path):
    """Publish a self-contained inference snapshot before a later full-state rotation."""
    seal = checkpoint_digest(path)
    if os.path.lexists(path / "complete.json"):
        raise FileExistsError("checkpoint is already sealed")
    if path.name != f"checkpoint-{read(path / 'trainer_state.json')['global_step']}":
        raise ValueError("checkpoint step mismatch")
    # A seal is a commit point, not just a successful read from the page cache.
    for member in path.iterdir():
        sync_path(member)
    sync_path(path)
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
            sync_path(stage / name)
        archive_keys = (*STATE[:3], "input_contract_sha256", "baseline_sha256")
        write_json(stage / "complete.json", {key: seal[key] for key in archive_keys})
        stage.rename(dest)
    sync_path(archive)
    sync_path(path.parent)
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


def validate_resume_path(path, run_dir):
    run = str(run_dir)
    if (not re.fullmatch(r"models/saiga_v5_[a-z0-9_]{1,60}", run)
            or not re.fullmatch(re.escape(run) + r"/checkpoint-[1-9][0-9]*", str(path))):
        raise ValueError("resume requires models/<same V5 run>/checkpoint-N")


def _validate_resume_pins(plan):
    if any(not isinstance(plan.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", plan[key])
           for key in RESUME_PINS):
        raise ValueError("resume requires both reviewed checkpoint seal digests")


def _resume_details(path, run_dir, contract, schedule_steps=None, plan=None):
    strict = schedule_steps is not None
    if strict:
        validate_resume_path(path, run_dir)
    path, run = _checkpoint_path(path, canonical=strict), _checkpoint_path(run_dir, canonical=strict)
    if path.parent != run or not re.fullmatch(r"checkpoint-[1-9][0-9]*", path.name):
        raise ValueError("resume requires a checkpoint from the same run")
    if _checkpoint_json(run / "input_contract.json")[0] != contract:
        raise ValueError("resume inputs changed")
    step = int(path.name.split("-")[-1])
    for candidate in run.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-([1-9][0-9]*)", candidate.name)
        if match is None or int(match[1]) > step:
            raise ValueError("newer or ambiguous checkpoint exists; recover in an isolated copy")
    if any(os.path.lexists(run / name) for name in ("selection.json", "candidate_adapter", "candidate_adapter.partial")):
        raise ValueError("run has final selection artifacts; do not resume")
    state, latest_digest = verify_checkpoint(path, plan["resume_sha256"] if plan else None)
    if state["max_steps"] <= step or (schedule_steps is not None and state["max_steps"] != schedule_steps):
        raise ValueError("finished checkpoint or mismatched audited schedule")
    if strict and step != schedule_steps // 2 and step % 250:
        raise ValueError("latest checkpoint is outside the audited save schedule")
    best = state.get("best_model_checkpoint")
    if best is None and schedule_steps is None:
        return path, state, latest_digest, None
    if not isinstance(best, str):
        raise ValueError("missing best checkpoint")
    best = _checkpoint_path(best, canonical=strict)
    if best.parent != run or not re.fullmatch(r"checkpoint-[1-9][0-9]*", best.name):
        raise ValueError("best checkpoint belongs to a different run")
    best_step = int(best.name.split("-")[-1])
    declared_best = state.get("best_global_step")
    if best_step > step or (declared_best is not None and (type(declared_best) is not int or declared_best != best_step)):
        raise ValueError("best checkpoint step disagrees with Trainer state")
    if strict and best_step != schedule_steps // 2 and best_step % 250:
        raise ValueError("best checkpoint is outside the audited save schedule")
    best_pin = plan["resume_best_sha256"] if plan else None
    if best == path:
        if best_pin is not None and best_pin != latest_digest:
            raise ValueError("best checkpoint seal changed after review")
        best_state, best_digest = state, latest_digest
    else:
        best_state, best_digest = verify_checkpoint(best, best_pin)
    if (best_state["max_steps"] != state["max_steps"]
            or check_loss(best_state.get("best_metric")) != check_loss(state.get("best_metric"))):
        raise ValueError("best checkpoint schedule or metric disagrees with Trainer state")
    return path, state, latest_digest, best_digest


def verify_resume(path, run_dir, contract):
    return str(_resume_details(path, run_dir, contract)[0])


def resume_proof(path, run_dir, contract, schedule_steps, plan=None):
    if type(schedule_steps) is not int or schedule_steps < 2 or schedule_steps % 2:
        raise ValueError("resume requires the audited two-epoch schedule")
    if plan is not None:
        if plan.get("resume_from") != str(path):
            raise ValueError("resume path is not pinned in the plan")
        _validate_resume_pins(plan)
    checkpoint, state, latest, best = _resume_details(path, run_dir, contract, schedule_steps, plan)
    return {"path": str(checkpoint), "step": state["global_step"], "resume_sha256": latest,
            "resume_best_sha256": best, "best_path": str(Path(state["best_model_checkpoint"]).resolve()),
            "best_metric": state["best_metric"]}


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
