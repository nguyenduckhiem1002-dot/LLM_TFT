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
  RESUME_FLAG=(--resume-adapter-file "$ROOT_DIR/model/lora/adapters.safetensors")
fi

# Refresh dataset from built-in exercises and local meta references before training.
"$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/finetune/prepare_data.py"

N_TRAIN=$(grep -c . "$ROOT_DIR/data/finetune/train.jsonl" || true)
ITERS="${ITERS:-$(( N_TRAIN * 30 ))}"
if (( ITERS < 150 )); then ITERS=150; fi
if (( ITERS > 900 )); then ITERS=900; fi

echo "Starting MLX LoRA fine-tuning on Qwen/Qwen3-0.6B ($N_TRAIN train samples, $ITERS iters)..."
exec "$PYTHON_BIN" -c "$CONFIG" --iters "$ITERS" "${RESUME_FLAG[@]}"
