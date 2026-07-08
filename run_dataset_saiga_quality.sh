#!/usr/bin/env bash
set -euo pipefail
cd /opt/ai-workspace/LLM_Context
exec /opt/mistral-lora/bin/python "1. Dataset_Builder.py" --config config/dataset_config_saiga_quality.json "$@"
