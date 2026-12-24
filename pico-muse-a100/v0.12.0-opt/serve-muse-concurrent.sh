#!/usr/bin/env bash
set -euo pipefail
# Production Concurrent Launcher for Meta Muse-Glimmer-1.5-30B-NVFP4 on A100 80GB (sm_80)
# Engine: pico-muse v0.12.0-opt (Multi-Slot Continuous Batching + 64-tok PagedKV + 128-tok Radix + EqSpec)

BASE_DIR="${MUSE_BASE_DIR:-$(cd "$(dirname "$0")" && pwd)}"
BIN="${MUSE_BIN:-$BASE_DIR/build/pico-muse}"
MODEL_DIR="${MUSE_MODEL_DIR:-/data/models/Muse-Glimmer-1.5-30B-NVFP4}"
DFLASH_DIR="${MUSE_DFLASH_DIR:-/data/models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
SUBSPACE_PATH="${MUSE_SUBSPACE_PATH:-/data/models/Muse-Glimmer-1.5-30B-abliteration-edit/abliteration_edit.safetensors}"

HOST="${MUSE_HOST:-0.0.0.0}"
PORT="${MUSE_PORT:-8080}"
ALIAS="${MUSE_ALIAS:-muse-glimmer-1.5-30b}"
MAX_CTX="${MUSE_MAX_CONTEXT:-262144}"
MAX_SLOTS="${MUSE_MAX_SLOTS:-4}"          # 4 (default balanced) or 8 (high concurrency)
export MUSE_PRECACHE_MLP="${MUSE_PRECACHE_MLP:--1}"  # -1=auto(mlp_down only if >=16G remains), 0=reclaim +12.9G for ~35G Full-KV pool
export MUSE_DEFAULT_EFFORT="${MUSE_DEFAULT_EFFORT:-low}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

EXTRA_ARGS=()
if [[ -f "$SUBSPACE_PATH" ]]; then
  EXTRA_ARGS+=(--subspace "$SUBSPACE_PATH" --subspace-alpha "${MUSE_SUBSPACE_ALPHA:-1.0}")
fi
if [[ -n "${PICO_API_KEY:-}" ]]; then
  EXTRA_ARGS+=(--api-key "$PICO_API_KEY")
fi

exec "$BIN" \
  --model "$MODEL_DIR" \
  --dflash2 "$DFLASH_DIR" \
  --max-context "$MAX_CTX" \
  --max-slots "$MAX_SLOTS" \
  --host "$HOST" \
  --port "$PORT" \
  --alias "$ALIAS" \
  --serve-http \
  "${EXTRA_ARGS[@]}"
