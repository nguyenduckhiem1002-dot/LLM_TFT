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
  echo "Env: EPOCHS=<n> sets passes over the data (default 3); ITERS=<n> overrides the iteration count."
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
# mlx-lm counts one micro-batch as one iteration; gradient accumulation does not change that.
STEPS=$(PYTHONPATH="$ROOT_DIR" "$ROOT_DIR/.venv/bin/python" - "$CONFIG" "$N_TRAIN" "${EPOCHS:-3}" "${ITERS:-0}" <<'PY'
import sys, yaml
from finetune.prepare_data import describe_steps, training_iters
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
rows, epochs, iters = int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
size = cfg["batch_size"], cfg.get("grad_accumulation_steps", 1)
iters = iters or max(20, training_iters(rows, epochs, *size))
print(iters, describe_steps(rows, iters, *size))
PY
)
ITERS="${STEPS%% *}"
EVAL_EVERY=$(( ITERS / 3 ))
if (( EVAL_EVERY < 10 )); then EVAL_EVERY=10; fi
if (( EVAL_EVERY > 50 )); then EVAL_EVERY=50; fi

echo "Starting MLX LoRA fine-tuning on Qwen/Qwen3-0.6B (${STEPS#* })..."
exec "$PYTHON_BIN" -c "$CONFIG" --iters "$ITERS" --steps-per-eval "$EVAL_EVERY" --save-every "$EVAL_EVERY" "${RESUME_FLAG[@]}"
