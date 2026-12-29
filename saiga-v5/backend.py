"""Optional single-GPU Saiga training backend. Not imported by the CPU demo."""
import inspect
import logging
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict
from peft.utils.save_and_load import load_peft_weights
from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments, set_seed

import sft_quality as quality


class QualityTrainer(Trainer):
    _eval_answers = None

    def prediction_step(self, *args, **kwargs):
        result = super().prediction_step(*args, **kwargs)
        if self._eval_answers is not None:
            self._eval_answers.append(result[0].detach())
        return result

    def evaluation_loop(self, *args, **kwargs):
        info = getattr(self, "eval_info", None)
        if not info or kwargs.get("metric_key_prefix", "eval") != "eval":
            return super().evaluation_loop(*args, **kwargs)
        if self.args.eval_batch_size != 1 or self.args.world_size != 1:
            raise ValueError("answer-level metrics require sequential single-device eval batch 1")
        self._eval_answers = []
        try:
            result = super().evaluation_loop(*args, **kwargs)
            if len(self._eval_answers) != len(info):
                raise ValueError("validation coverage mismatch")
            losses = torch.stack(self._eval_answers).float().cpu().tolist()
            result.metrics.update(quality.eval_metrics((loss, n, chat) for loss, (n, chat) in zip(losses, info)))
            return result
        finally:
            self._eval_answers = None

    def _get_eval_sampler(self, eval_dataset):
        # Never reshuffle validation when length grouping is enabled on train.
        return torch.utils.data.SequentialSampler(eval_dataset)


class SaveAdapterCallback(TrainerCallback):
    last_saved_step = None

    def on_epoch_end(self, args, state, control, **kw):
        # A final partial interval must also be compared and exported.
        if state.global_step > 0 and state.global_step != self.last_saved_step and args.load_best_model_at_end:
            control.should_evaluate = True
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kw):
        model = kw.get("model")
        if not model:
            return
        path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        # Trainer already saved the root PEFT adapter. A nested copy is treated
        # as a different named adapter by Transformers on resume.
        quality.seal_checkpoint(path)
        self.last_saved_step = state.global_step
        logging.info("Checkpoint verified: %s", path)


def verify_best(trainer, model, run_dir):
    name = trainer.state.best_model_checkpoint
    if not name or Path(name).resolve().parent != run_dir.resolve():
        raise ValueError("invalid or absent best checkpoint")
    best = Path(name)
    if quality.read(best / "complete.json") != quality.checkpoint_digest(best):
        raise ValueError("incomplete best checkpoint")
    verify_loaded_weights(model, best)
    return best, quality.check_loss(trainer.state.best_metric)


def verify_loaded_weights(model, best):
    weights = load_peft_weights(str(best), device="cpu", local_files_only=True)
    state = get_peft_model_state_dict(model)
    if state.keys() != weights.keys() or not all(
        torch.equal(weights[k], state[k].detach().cpu()) for k in state
    ):
        raise ValueError("in-memory adapter differs from best saved checkpoint")


def fresh_model(cfg):
    model = AutoModelForCausalLM.from_pretrained(
        quality.SAIGA, revision=quality.REVISION, dtype=torch.bfloat16,
        local_files_only=True, use_safetensors=True, device_map={"": 0},
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_cfg = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["lora_target_modules"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    if any(p.device.type != "cuda" for p in model.parameters()):
        raise RuntimeError("single GPU required")
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise RuntimeError("not a trainable LoRA-only model")
    if not all(any("." + proj + "." in name for name in trainable) for proj in cfg["lora_target_modules"]):
        raise RuntimeError("missing trainable LoRA projections")
    return model


def build_trainer(cfg, run_dir, model, tokenizer, samples, eval_info):
    train_ds, val_ds = [Dataset.from_list(samples[k]).with_format("torch") for k in ("train", "val")]
    _, warmup_steps = quality.warmup(cfg, len(train_ds))
    use_bf16, optim = True, cfg["optim"]
    eval_strategy = save_strategy = "steps"
    load_best = True
    params = dict(
        output_dir=str(run_dir),
        run_name=cfg["run_name"],
        seed=int(cfg["seed"]),
        num_train_epochs=cfg["num_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        warmup_steps=warmup_steps,
        lr_scheduler_type=cfg["lr_scheduler_type"],
        adam_beta1=cfg["adam_beta1"],
        adam_beta2=cfg["adam_beta2"],
        adam_epsilon=cfg["adam_epsilon"],
        fp16=cfg.get("use_fp16", True) and not use_bf16,
        bf16=use_bf16,
        max_grad_norm=cfg["max_grad_norm"],
        logging_steps=cfg["logging_steps"],
        eval_steps=cfg["eval_steps"],
        save_strategy=save_strategy,
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        load_best_model_at_end=load_best,
        metric_for_best_model=cfg.get("metric_for_best_model", "eval_loss") if load_best else None,
        greater_is_better=cfg.get("greater_is_better", False) if load_best else None,
        optim=optim,
        report_to=cfg.get("report_to", []),
    )
    training_arg_params = inspect.signature(TrainingArguments.__init__).parameters
    if "train_sampling_strategy" in training_arg_params:
        params["train_sampling_strategy"] = "group_by_length" if cfg["group_by_length"] else "random"
    elif "group_by_length" in training_arg_params:
        params["group_by_length"] = cfg["group_by_length"]
    elif cfg["group_by_length"]:
        raise RuntimeError("Trainer does not support length grouping")
    if "save_safetensors" in training_arg_params:
        params["save_safetensors"] = True
    if cfg.get("max_steps") is not None:
        params["max_steps"] = int(cfg["max_steps"])
    params["eval_strategy" if "eval_strategy" in training_arg_params else "evaluation_strategy"] = (
        eval_strategy
    )
    params["logging_nan_inf_filter"] = False
    params["restore_callback_states_from_checkpoint"] = True
    args = TrainingArguments(**params)

    def collate(batch):
        pad_id = tokenizer.pad_token_id
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [x["input_ids"] for x in batch], batch_first=True, padding_value=pad_id
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            [x["attention_mask"] for x in batch], batch_first=True, padding_value=0
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            [x["labels"] for x in batch], batch_first=True, padding_value=-100
        )
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    trainer = QualityTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds if len(val_ds) > 0 else None,
        data_collator=collate,
        callbacks=[SaveAdapterCallback()],
    )
    trainer.eval_info = eval_info
    return trainer


def train(cfg, run_dir, tokenizer, samples, eval_info, audit):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expose exactly one GPU")
    set_seed(cfg["seed"])
    run_dir.mkdir(mode=0o700, exist_ok=False)
    quality.write_json(run_dir / "input_contract.json", audit["inputs"])
    quality.write_json(run_dir / "audit.json", audit)
    model = fresh_model(cfg)
    trainer = build_trainer(cfg, run_dir, model, tokenizer, samples, eval_info)
    if trainer.args.world_size != 1:
        raise RuntimeError("single process required")
    baseline = quality.check_loss(trainer.evaluate()["eval_loss"])
    quality.write_json(run_dir / "baseline.json", {"eval_loss": baseline, "step": 0})
    trainer.train()
    best, loss = verify_best(trainer, model, run_dir)
    decision = quality.selection(baseline, loss)
    decision["checkpoint"] = best.name
    quality.write_json(run_dir / "selection.json", decision)
    return decision
