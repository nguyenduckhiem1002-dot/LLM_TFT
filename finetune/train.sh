#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="$ROOT_DIR/.venv/bin/mlx_lm.lora"
CONFIG="$ROOT_DIR/finetune/lora_config.yaml"
RESUME_FLAG=()

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "Usage: $0 [--resume]"
  echo "  --resume   Continue training from model/lora/adapters.safetensors"
  echo "Env: ITERS=<n> overrides iteration count (default auto from dataset size)."
  "$PYTHON_BIN" --help
  exit 0
fi

if [[ "${1:-}" == "--resume" ]]; then
  ADAPTER_FILE="$ROOT_DIR/model/lora/adapters.safetensors"
  if [[ ! -f "$ADAPTER_FILE" ]]; then ADAPTER_FILE="$ROOT_DIR/lora/adapters.safetensors"; fi
  if [[ ! -f "$ADAPTER_FILE" ]]; then
    echo "Cannot resume: no adapter in model/lora or lora" >&2
    exit 1
  fi
  RESUME_FLAG=(--resume-adapter-file "$ADAPTER_FILE" --learning-rate 1e-5)
fi

# Refresh dataset from built-in exercises and local meta references before training.
PREPARE_ARGS=()
if [[ -f "$ROOT_DIR/data/finetune/reviewed.jsonl" ]]; then
  PREPARE_ARGS+=(--input "$ROOT_DIR/data/finetune/reviewed.jsonl")
fi
"$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/finetune/prepare_data.py" "${PREPARE_ARGS[@]}"

N_TRAIN=$(grep -c . "$ROOT_DIR/data/finetune/train.jsonl" || true)
# Three passes over the balanced training set at effective batch size 4 x 2.
ITERS="${ITERS:-$(( (N_TRAIN * 3 + 7) / 8 ))}"
if (( ITERS < 20 )); then ITERS=20; fi
if (( ITERS > 300 )); then ITERS=300; fi
EVAL_EVERY=$(( ITERS / 3 ))
if (( EVAL_EVERY < 10 )); then EVAL_EVERY=10; fi
if (( EVAL_EVERY > 50 )); then EVAL_EVERY=50; fi

echo "Starting MLX LoRA fine-tuning on Qwen/Qwen3-0.6B ($N_TRAIN train samples, $ITERS iters)..."
exec "$PYTHON_BIN" -c "$CONFIG" --iters "$ITERS" --steps-per-eval "$EVAL_EVERY" --save-every "$EVAL_EVERY" "${RESUME_FLAG[@]}"
