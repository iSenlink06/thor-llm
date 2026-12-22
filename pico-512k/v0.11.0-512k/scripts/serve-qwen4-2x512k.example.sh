#!/usr/bin/env bash
set -euo pipefail

# Example launch script for pico-qwen4 v0.11.0-512k (2x512K on 64GB Thor sm_110a)
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

# CRITICAL on DRIVE OS (6.1.119-rt45-prod-rt-tegra): keep PICO_HC4_L2_PIN=0
# Default pin=5 in hc4.cu causes ~58% cold prefill regression.
export PICO_HC4_L2_PIN="${PICO_HC4_L2_PIN:-0}"

# Default sampling / reasoning env vars read by pico-qwen4 HTTP server
export PICO_DEFAULT_TEMPERATURE="${PICO_DEFAULT_TEMPERATURE:-0.3}"
export PICO_DEFAULT_EFFORT="${PICO_DEFAULT_EFFORT:-high}"
export PICO_DEFAULT_PRESENCE_PENALTY="${PICO_DEFAULT_PRESENCE_PENALTY:-0.0}"

MODEL_DIR="${PICO_MODEL_DIR:-/path/to/models/Qwen4-35B-A3B-NVFP4}"
DFLASH2_DIR="${PICO_DFLASH2_DIR:-/path/to/models/Qwen4-35B-A3B-DFlash2-Agent}"
LORA_DIR="${PICO_LORA_DIR:-}"
HOST="${PICO_HOST:-0.0.0.0}"
PORT="${PICO_PORT:-8080}"
ALIAS="${PICO_ALIAS:-qwen4-35b}"
WEB_DIR="${PICO_WEB_DIR:-$ROOT_DIR/source/web}"

OPT_ARGS=()
[[ -n "$DFLASH2_DIR" ]] && OPT_ARGS+=(--dflash2 "$DFLASH2_DIR")
[[ -n "$LORA_DIR" ]]    && OPT_ARGS+=(--lora "$LORA_DIR")
[[ -d "$WEB_DIR" ]]     && OPT_ARGS+=(--web-dir "$WEB_DIR")

exec "$ROOT_DIR/bin/pico-qwen4" \
    --model "$MODEL_DIR" \
    ${OPT_ARGS[@]+"${OPT_ARGS[@]}"} \
    --dense-dtype "${PICO_DENSE_DTYPE:-fp8}" \
    --kv-dtype "${PICO_KV_DTYPE:-fp8}" \
    --max-slots "${PICO_MAX_SLOTS:-2}" \
    --max-context "${PICO_MAX_CONTEXT:-524288}" \
    --kv-ram-cache-gb "${PICO_KV_RAM_CACHE_GB:-6}" \
    --serve-http \
    --host "$HOST" \
    --port "$PORT" \
    --alias "$ALIAS" \
    ${PICO_EXTRA_ARGS:-}
