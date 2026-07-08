#!/usr/bin/env bash
set -euo pipefail
cd /opt/ai-workspace/LLM_Context
exec /opt/mistral-lora/bin/python "2. Train_model.py" --config config/train_config_saiga_quality.json "$@"
