# Full-quality LoRA pipeline audit
Дата: 2026-07-08 UTC
Сервер: gpu-ai / 172.24.0.235
GPU: Tesla P40 24 GB
Цель: чистый full-quality LoRA run для личного русскоязычного чат-бота, без удаления фактов из датасета.

## 1. Короткий вердикт
- Чистый запуск активен и реально обучается: PID `102563 /opt/mistral-lora/bin/python 2. Train_model.py --config config/train_config_saiga_quality.json`.
- Активный run: `models/vlad_saiga_yandexgpt_oldsys_who_template_r32_20260708_2ep_clean_p40_bf16`.
- Первые `6` optimizer steps прошли с конечными `loss` и `grad_norm`; `nan` в clean BF16 run не найден.
- Выбрана BF16, а не FP16: FP16 probe дал `grad_norm=nan` на 3/5 шагов; BF16 probe дал 5/5 конечных `grad_norm`.
- `apt upgrade` и reboot не выполнялись: зависший CUDA context очистился после stop, GPU вернулась к `0 MiB`, драйверных Xid/OOM признаков не найдено.
- GPU-сервисы не запускались и сейчас inactive: `inactive, inactive, inactive, inactive, inactive`.
- Готово к многодневному запуску: да, но первые обязательные ворота ещё впереди: step 50 notify, step 250 sample, step 500 eval/checkpoint.

## 2. Выбранные параметры
| параметр | значение | причина |
|---|---:|---|
| model | `IlyaGusev/saiga_yandexgpt_8b` | выбранная модель ядра |
| dataset | `data/output_saiga_quality_20260708_oldsys_who_template` | свежий датасет со старым system prompt и шаблоном `Собеседник/Сообщение/Ответь как Влад` |
| LoRA | r=32, alpha=64, dropout=0.05 | alpha=2*r, dropout 0.05 как умеренная регуляризация |
| targets | `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` | attention + MLP, не attention-only |
| quant | full LoRA, `use_4bit=false` | максимум качества, не QLoRA |
| precision | `bf16=true`, `fp16=false` | BF16 probe стабильнее FP16 на этом стеке |
| context | 2048 | truncation audit приемлемый: train prompt 35/65602, answer 19/65602 |
| effective batch | 16 | ниже 32, соответствует LoRA best-practice |
| LR | 0.0001 | HF TRL рекомендует около 1e-4 для adapter SFT; 2e-4 агрессивнее для noisy personal dataset |
| warmup | 0.05 | 5%, попадает в common 5-10% диапазон |
| scheduler | cosine | стандартный безопасный режим для SFT |
| save/eval | 500/500 | checkpoint и eval синхронизированы для load_best_model_at_end |
| logging | 1 | раннее обнаружение nan/hang |

## 3. Evidence текущего запуска
GPU сейчас: `Tesla P40, 20472, 23040, 100, 77, 216.54`.

Метрики clean run:

| step | loss | grad_norm | lr |
|---:|---:|---:|---:|
| 1 | 6.4487 | 10.7359 | 0.00e+00 |
| 2 | 5.4422 | 8.1502 | 2.44e-07 |
| 3 | 3.9630 | 8.1535 | 4.88e-07 |
| 4 | 7.5763 | 12.0316 | 7.32e-07 |
| 5 | 6.0752 | 9.2642 | 9.76e-07 |
| 6 | 6.7109 | 9.8593 | 1.22e-06 |

Оценка времени грубая: при ранней скорости 60-90 сек/step оставшиеся `8196` шагов займут примерно `5.7-8.5` дней. Это ранняя оценка; после 50-100 steps analytics даст точнее.

## 4. Что было исправлено
- Остановлен зависший/непрогрессирующий run `...rerun_best_practices`; за 10 минут `train.log` и `notify_events` не изменились при занятой GPU.
- Добавлен явный resolver BF16: auto больше не доверяет одному `torch.cuda.is_bf16_supported()` на pre-Ampere GPU.
- В clean config выключен `flash_attn`, чтобы не выбирать неподходящий ускоритель на P40.
- Добавлена поддержка `max_steps` для коротких smoke/probe запусков.
- `torch_dtype` заменён на `dtype` при загрузке модели, чтобы убрать deprecation warning Transformers.
- Runner больше не восстанавливает GPU-сервисы по умолчанию: `RESTORE_ALL_SERVICES=0`.
- Удалены scratch/probe/stuck dirs; активный run не тронут.

## 5. Dataset audit
- train/val: `65602 / 542`.
- `bad_json=0`, `bad_roles=0`, `last_not_assistant=0`.
- `<MEDIA>=0`.
- старый вредный шаблон `Имя собеседника...Напиши ответ...`: `0`.
- новый шаблон есть во всех train/val records.
- train/val overlap: `0`.
- факты/PII/ссылки не удалялись по требованию: `pii_policy=keep`.
- notify samples фильтруются отдельно: анкеты, URL, телефоны, email, служебные `PROMPT/GOLD/MODEL` не попадают в мониторинговые samples.

## 6. Best-practice сверка
- HF TRL SFT docs: для adapter training обычно используют LR около `1e-4`; текущий LR совпадает.
- HF TRL PEFT guide: LoRA пример использует `r=32`, `dropout=0.05`, LR до `2e-4`; текущий `1e-4` выбран как более безопасный для большого noisy personal dataset.
- LoRA Without Regret / TRL: LoRA лучше применять ко всем weight matrices, а не только attention; текущие targets покрывают attention и MLP (`q,k,v,o,gate,up,down`).
- LoRA Without Regret: effective batch желательно держать ниже 32; текущий batch 16.
- Raschka: alpha часто ставят около 2*r; текущий `alpha=64` при `r=32`.
- Saiga/YandexGPT model card: prompt format Llama-3; локальный tokenizer реально выдаёт Llama-3 chat template.

## 7. Remaining gates
- step 50: должен прийти обычный progress notify, без question marks вместо метрик.
- step 250: должен прийти sample с `PROMPT/GOLD/MODEL`, нормальный диалог, не анкета.
- step 500: должен появиться checkpoint adapter + eval_loss; после этого нужно проверить resume safety.
- Весь run: следить за `grad_norm`; hard alert если `nan`, `inf`, резкий рост выше 10x baseline или OOM.
- По завершении: проверить `final_adapter`, sanity dialogs, затем отдельно решить когда поднимать GPU-сервисы.

## 8. Артефакты
- before evidence: `reports/full_lora_quality_audit_20260708_052032_before.txt`
- stop evidence: `reports/stuck_run_stop_20260708_053240.txt`
- smoke: `reports/smoke_clean_p40_fp16_20260708_053629.txt`
- precision probe: `reports/precision_probe_p40_20260708_053733.txt`
- clean launch: `reports/train_launch_saiga_yandexgpt_20260708_053943.txt`
- cleanup: `reports/cleanup_scratch_runs_20260708_054818.txt`
- this report: `reports/full_lora_quality_audit_20260708.md`

## 9. Sources
- https://huggingface.co/docs/trl/en/sft_trainer
- https://huggingface.co/docs/trl/en/peft_integration
- https://huggingface.co/docs/trl/en/lora_without_regret
- https://thinkingmachines.ai/blog/lora/
- https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms
- https://huggingface.co/docs/peft/en/package_reference/lora
- https://huggingface.co/IlyaGusev/saiga_yandexgpt_8b
- https://developer.nvidia.com/cuda/gpus

## 10. Monitoring hardening after clean start
- Analytics fixed: trend is not reported until at least 20 train-loss points, so early warmup noise does not produce false `loss rising`.
- Watchdog fixed: it reads `metrics.csv` before step 50 notify events and checks progress-file freshness. If metrics/train.log/notify events are stale for more than 5400 seconds while process is running, it sends an alert instead of reporting false OK.
- Watchdog restart path keeps `RESTORE_ALL_SERVICES=0`, so GPU services stay off during training recovery.
- Dry-run verified: `PRINT_ONLY=1 /usr/local/bin/llm-context-train-analytics.sh` and `PRINT_ONLY=1 /usr/local/bin/llm-context-train-watchdog.sh`.
