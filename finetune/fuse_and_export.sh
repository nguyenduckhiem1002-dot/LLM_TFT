#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ADAPTER_PATH="${1:-$ROOT_DIR/finetune/output_adapters}"
FUSED_DIR="${2:-$ROOT_DIR/finetune/fused_hf}"

echo "Fusing LoRA adapter ($ADAPTER_PATH) into $FUSED_DIR..."
"$ROOT_DIR/.venv/bin/mlx_lm.fuse" \
  --model "Qwen/Qwen3-0.6B" \
  --adapter-path "$ADAPTER_PATH" \
  --save-path "$FUSED_DIR" \
  --de-quantize

echo ""
echo "Fused Hugging Face model saved to: $FUSED_DIR"
echo "To convert to Q8_0 GGUF for llama-server (requires llama.cpp convert_hf_to_gguf.py):"
echo "  python convert_hf_to_gguf.py \"$FUSED_DIR\" --outfile \"$ROOT_DIR/finetune/tft-qwen3-0.6b-ft-q8_0.gguf\" --outtype q8_0"
