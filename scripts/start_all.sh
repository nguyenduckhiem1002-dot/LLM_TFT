#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

USE_MLX=0
unset TFT_LAZY_MLX
WATCH_TRAINING=0
NO_HUD=0
NO_OVERLAY=0
for arg in "$@"; do
  case "$arg" in
    --mlx) USE_MLX=1 ;;
    --train) WATCH_TRAINING=1 ;;
    --no-hud) NO_HUD=1 ;;
    --no-overlay) NO_OVERLAY=1 ;;
  esac
done

GGUF_PATH="${GGUF_PATH:-$ROOT_DIR/model/gguf/tft-qwen3-0.6b-q8_0.gguf}"
LLAMA_PORT="${LLAMA_PORT:-8080}"
COACH_PORT="${COACH_PORT:-8765}"

if [[ "$USE_MLX" -eq 0 && ! -f "$GGUF_PATH" ]]; then
  echo "Error: GGUF model not found at $GGUF_PATH"
  exit 1
fi

mkdir -p .runtime
export LLAMA_SERVER_URL="http://127.0.0.1:${LLAMA_PORT}"
TRAIN_PID=""
REVIEW_PID=""
LLAMA_PID=""
COACH_PID=""
OVERLAY_PID=""

cleanup() {
  echo ""
  echo "Stopping TFT Coach services..."
  if [[ -n "${LIVE_REVIEW_PID:-}" ]]; then
    kill "$LIVE_REVIEW_PID" 2>/dev/null || true
  fi
  if [[ -n "$REVIEW_PID" ]]; then
    kill "$REVIEW_PID" 2>/dev/null || true
  fi
  if [[ -n "$TRAIN_PID" ]]; then
    kill "$TRAIN_PID" 2>/dev/null || true
  fi
  if [[ -n "$OVERLAY_PID" ]] && kill -0 "$OVERLAY_PID" 2>/dev/null; then
    kill "$OVERLAY_PID" 2>/dev/null || true
  fi
  if [[ -n "$COACH_PID" ]] && kill -0 "$COACH_PID" 2>/dev/null; then
    kill "$COACH_PID" 2>/dev/null || true
  fi
  if [[ -n "$LLAMA_PID" ]] && kill -0 "$LLAMA_PID" 2>/dev/null; then
    kill "$LLAMA_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "$USE_MLX" -eq 1 ]]; then
  adapter="${TFT_ADAPTER:-$(.venv/bin/python -c 'import json;print(json.load(open(".runtime/training/latest.json"))["adapter"])')}"
  [[ -s "$adapter/adapters.safetensors" ]] || { echo "Missing MLX adapter"; exit 1; }
  export TFT_SERVING_ADAPTER="$adapter"
  if [[ "$NO_HUD" == 1 && "${TFT_SINGLE_GAME:-0}" == 1 && "${TFT_KEEP_MLX:-0}" != 1 ]]; then
    export TFT_LAZY_MLX=1
    echo "1/3 MLX on demand with $adapter"
  else
    echo "1/3 Starting MLX with $adapter"
    HF_HUB_OFFLINE=1 .venv/bin/mlx_lm.server --model Qwen/Qwen3-0.6B --adapter-path "$adapter" \
      --host 127.0.0.1 --port "$LLAMA_PORT" > .runtime/mlx-server.log 2>&1 &
  fi
else
  echo "1/3 Starting llama-server on port $LLAMA_PORT..."
  llama-server -m "$GGUF_PATH" -c 2048 -ngl 99 --jinja --port "$LLAMA_PORT" \
    > "$ROOT_DIR/.runtime/llama-server.log" 2>&1 &
fi
if [[ "${TFT_LAZY_MLX:-0}" != 1 ]]; then
  LLAMA_PID=$!

  for _ in $(seq 1 40); do
    if curl -sf "http://127.0.0.1:${LLAMA_PORT}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done
fi

if [[ "${TFT_REVIEW:-1}" == 1 ]]; then
  .venv/bin/python -u -m coach.round_learning >> .runtime/round-learning.log 2>&1 &
  REVIEW_PID=$!
  .venv/bin/python -u -m coach.live_teacher >> .runtime/live-teacher.log 2>&1 &
  LIVE_REVIEW_PID=$!
fi

if [[ "$WATCH_TRAINING" -eq 1 ]]; then
  .venv/bin/python -u -m finetune.continuous --watch >> .runtime/continuous.log 2>&1 &
  TRAIN_PID=$!
fi

echo "2/3 Starting TFT Coach backend on http://127.0.0.1:${COACH_PORT}..."
"$ROOT_DIR/.venv/bin/uvicorn" coach.server:app --host 127.0.0.1 --port "$COACH_PORT" \
  >> "$ROOT_DIR/.runtime/coach-server.log" 2>&1 &
COACH_PID=$!

for _ in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:${COACH_PORT}/api/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.3
done

if [[ "$NO_OVERLAY" -eq 0 ]]; then
  if [[ ! -x "$ROOT_DIR/bin/tft-overlay" ]] && command -v swiftc >/dev/null 2>&1; then
    echo "Building bin/tft-overlay..."
    swiftc -O "$ROOT_DIR/native/tft_overlay.swift" -o "$ROOT_DIR/bin/tft-overlay"
  fi
  if [[ -x "$ROOT_DIR/bin/tft-overlay" ]]; then
    echo "Launching transparent click-through game overlay..."
    "$ROOT_DIR/bin/tft-overlay" --url "http://127.0.0.1:${COACH_PORT}" \
      > "$ROOT_DIR/.runtime/overlay.log" 2>&1 &
    OVERLAY_PID=$!
  fi
fi

if [[ "$NO_HUD" -eq 1 ]]; then
  echo "3/3 Running headless (--no-hud). Open http://127.0.0.1:${COACH_PORT} in browser."
  wait "$COACH_PID"
else
  echo "3/3 Launching floating TFT Coach HUD window..."
  "$ROOT_DIR/bin/tft-hud" --url "http://127.0.0.1:${COACH_PORT}"
fi
