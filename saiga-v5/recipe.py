"""Frozen V5 comparison: only the learning rate varies."""
import sft_quality as q

RATES = (5e-5, 1e-4)


def profile(lr):
    if lr not in RATES:
        raise ValueError("unsupported V5 learning rate")
    return dict(
        quality_version=5, model_id=q.SAIGA, revision=q.REVISION, split_mode="temporal",
        run_name="saiga_v5_" + ("lr5e-5" if lr == RATES[0] else "lr1e-4"),
        initial_adapter_dir="", resume=False, resume_optimizer=False, seed=42, max_steps=-1, num_epochs=2,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=16,
        learning_rate=lr, lr_scheduler_type="cosine", warmup_ratio=0.05, weight_decay=0.01,
        adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8, max_grad_norm=1.0,
        max_seq_len=2048, max_answer_tokens=512, max_gen_tokens=48, no_repeat_ngram_size=0,
        repetition_penalty=1.0, lora_r=32, lora_alpha=64, lora_dropout=0.05,
        lora_target_modules="q_proj k_proj v_proj o_proj gate_proj up_proj down_proj".split(),
        use_fp16=False, use_bf16=True, use_4bit=False, auto_qlora=False, use_flash_attn=False,
        single_device_training=True, gradient_checkpointing=True, group_by_length=True,
        assistant_turns="last", pack_samples=False, auto_oom_recovery=False, oom_retries=0,
        save_steps=250, eval_steps=250, save_total_limit=4, logging_steps=1, optim="paged_adamw_8bit",
        metric_for_best_model="eval_loss", load_best_model_at_end=True, greater_is_better=False,
        early_stopping_patience=0, save_merged=False, epoch_adapter_snapshots={}, offline_mode=True,
        report_to=[],
    )
