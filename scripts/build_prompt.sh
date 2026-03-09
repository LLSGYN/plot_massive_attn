#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_NAME_OR_PATH="Qwen/Qwen2.5-7B-Instruct"
TASK="longbook_qa_eng"
EXAMPLE_INDEX="0"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate plot_massive

mkdir -p "$ROOT_DIR/output/prompts/8k"
python "$ROOT_DIR/src/data_utils.py" \
  --task "$TASK" \
  --model-path "$MODEL_NAME_OR_PATH" \
  --example-index "$EXAMPLE_INDEX" \
  --max-len 8192 \
  --output "$ROOT_DIR/output/prompts/8k/${TASK}.txt"

mkdir -p "$ROOT_DIR/output/prompts/16k"
python "$ROOT_DIR/src/data_utils.py" \
  --task "$TASK" \
  --model-path "$MODEL_NAME_OR_PATH" \
  --example-index "$EXAMPLE_INDEX" \
  --max-len 16384 \
  --output "$ROOT_DIR/output/prompts/16k/${TASK}.txt"

mkdir -p "$ROOT_DIR/output/prompts/32k"
python "$ROOT_DIR/src/data_utils.py" \
  --task "$TASK" \
  --model-path "$MODEL_NAME_OR_PATH" \
  --example-index "$EXAMPLE_INDEX" \
  --max-len 32768 \
  --output "$ROOT_DIR/output/prompts/32k/${TASK}.txt"

mkdir -p "$ROOT_DIR/output/prompts/64k"
python "$ROOT_DIR/src/data_utils.py" \
  --task "$TASK" \
  --model-path "$MODEL_NAME_OR_PATH" \
  --example-index "$EXAMPLE_INDEX" \
  --max-len 65536 \
  --output "$ROOT_DIR/output/prompts/64k/${TASK}.txt"

mkdir -p "$ROOT_DIR/output/prompts/128k"
python "$ROOT_DIR/src/data_utils.py" \
  --task "$TASK" \
  --model-path "$MODEL_NAME_OR_PATH" \
  --example-index "$EXAMPLE_INDEX" \
  --max-len 131072 \
  --output "$ROOT_DIR/output/prompts/128k/${TASK}.txt"
