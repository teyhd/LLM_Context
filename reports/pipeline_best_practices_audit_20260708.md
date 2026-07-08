# llm_context LoRA pipeline best-practices audit
Дата: 2026-07-08 UTC
Сервер: gpu-ai / 172.24.0.235
GPU: Tesla P40 24 GB
Модель: IlyaGusev/saiga_yandexgpt_8b
Текущий run: models/vlad_saiga_yandexgpt_oldsys_who_template_r32_20260708_2ep_rerun_best_practices

## 1. Вердикт
- Текущий запуск после аудита перезапущен корректно и должен продолжаться.
- Старый короткий run остановлен на ранней стадии: успел дойти примерно до step 29, полезных checkpoint не было.
- Критичные риски пайплайна закрыты: resume после будущих checkpoint, выбор sample для notify, long notify.
- Полностью production-ready вывод по качеству адаптера пока невозможен: нет eval/checkpoint/sample нового run. Первый train loss будет на step 25, первый sample на step 250, первый eval/checkpoint/dialog на step 500.

## 2. Что исправлено
- `2. Train_model.py`: long notify теперь отправляет короткий preview и полный TXT attachment, если сообщение длиннее inline limit. Это устраняет старый класс ошибок `414 Request-URI Too Large` для длинных samples.
- `2. Train_model.py`: `DatasetSampleNotify` фильтрует мониторинговые samples: убирает анкеты, PII-похожие записи, URL/телефоны/email, служебные `PROMPT/GOLD/GEN/MODEL`, слишком длинные user/gold.
- `config/train_config_saiga_quality.json`: `resume=true`, `resume_optimizer=true`, новый чистый `run_dir`.
- Новый run стартовал без смешивания старых метрик/events.

## 3. Соответствие best practices
- Chat template: соответствует модели. Локальный tokenizer даёт Llama-3 format с `<|start_header_id|>`, `<|eot_id|>`, `add_generation_prompt=True`.
- Loss mask: корректный SFT. Prompt/user/system labels маскируются `-100`, loss считается только по assistant answer + EOS.
- LoRA: full LoRA по attention+MLP targets `q,k,v,o,gate,up,down`; target modules есть в модели.
- Capacity: `r=32`, `alpha=64`, `dropout=0.05`; trainable params `83,886,080 / 8,120,438,784 = 1.03%`.
- Full LoRA, не QLoRA: `use_4bit=false`; optimizer memory reduced через `paged_adamw_8bit`.
- Context: `max_seq_len=2048`. Token audit: train prompt truncation `35/65602`, answer truncation `19/65602`; val prompt truncation `0/542`, answer truncation `1/542`.
- Offline mode: runner exports `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`; internet loss should not stop model/dataset loading.
- Monitoring: watchdog every 2h, analytics every 4h, sample reformatter every 1m are enabled.

## 4. Dataset audit
- Active dataset: `65602 train`, `542 val`.
- Roles valid: bad roles `0`, last role not assistant `0`.
- Old template in active train/val: `0`.
- `<MEDIA>` in active train/val: `0`.
- Dialog leakage train/val: `0`; last-pair overlap: `0`.
- New template turns: train `341077`, val `1684`.
- Broad service-word scan still finds rare natural/code mentions: train `PROMPT=3`, `GOLD=19`, `GEN=28`, `MODEL=35`; val `GOLD=5`. These are not mass leakage, but should be cleaned in the next dataset rebuild.
- PII-like content intentionally remains in training data by current policy `pii_policy=keep`: train records with phone-like patterns `3923`, email-like `620`, URL `7032`, long digits `2450`. This is a quality/privacy risk, not a runtime blocker.

## 5. Runtime audit
- Old run before fix: VRAM reached about `22372/23040 MiB`, step 25 loss `5.6888`, no checkpoint.
- New run: started at `2026-07-08 05:04 UTC`, PID `100297`.
- New run evidence: model loaded, `Monitor sample filter: 345/542 records kept`, start event written, step 1 completed.
- Current observed GPU after new start: about `21464/23040 MiB`, `100%`, `77 C`.
- ETA from early live step speed: about `6-7 days` for `8202` steps; eval/checkpoint/sample overhead can push it closer to `7 days`.

## 6. Remaining risks
- `TrainingArguments` in installed `transformers 5.11.0` does not accept `group_by_length` and `save_safetensors`; code skips them. This is not a current blocker: PEFT `save_pretrained` default is `safe_serialization=True`, and adapter saving is handled by `SaveAdapterCallback`.
- VRAM margin is tight. Ordinary train step fits; the first real stress point is sample generation at step 250 and eval/checkpoint at step 500.
- First sample has not happened yet after the fix. Expected: step 250, filtered validation record instead of the old long анкета.
- First eval/checkpoint has not happened yet. Expected: step 500.
- GPU services are intentionally inactive during training. Runner trap should restore them on exit/error; this must be verified when training stops.

## 7. Decision
- Do not stop the new run now.
- Continue current full-quality LoRA training.
- At step 250: verify notify sample contains `PROMPT/GOLD/MODEL`, comes as long text or TXT attachment, and is a normal dialogue, not анкета.
- At step 500: verify checkpoint contains adapter files and eval loss is logged; test resume from checkpoint if safe.
- If step 250 sample OOMs or step 500 checkpoint/eval fails, analyze logs, keep checkpoint if present, fix, and resume instead of starting from scratch.

## 8. Sources checked
- Local tokenizer/model config for `IlyaGusev/saiga_yandexgpt_8b`.
- Active train code and dataset builder.
- Active dataset JSONL/report.
- Live training logs, GPU monitor, systemd timers.
- HF model card: https://huggingface.co/IlyaGusev/saiga_yandexgpt_8b
- PEFT LoRA docs: https://huggingface.co/docs/peft/package_reference/lora
- TRL SFT trainer docs: https://huggingface.co/docs/trl/sft_trainer
- TRL chat template docs: https://huggingface.co/docs/trl/chat_templates
