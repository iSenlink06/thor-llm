#!/usr/bin/env bash
set -euo pipefail

# Example launch script for pico-muse (Thor sm_110a or Ampere sm_80 A100)
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

MODEL_DIR="${PICO_MUSE_MODEL_DIR:-/path/to/models/Muse-Glimmer-1.5-30B-NVFP4}"
DFLASH2_DIR="${PICO_MUSE_DFLASH2_DIR:-/path/to/models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
SUBSPACE_PATH="${PICO_MUSE_SUBSPACE:-/path/to/models/abliteration_edit.safetensors}"

# Set BIN_PATH to your target binary (or build/pico-muse)
BIN_PATH="${PICO_MUSE_BIN:-$ROOT_DIR/build/pico-muse}"

OPT_ARGS=()
[[ -n "$DFLASH2_DIR" && "$DFLASH2_DIR" != "off" ]] && OPT_ARGS+=(--dflash2 "$DFLASH2_DIR")
[[ -n "$SUBSPACE_PATH" && "$SUBSPACE_PATH" != "off" ]] && OPT_ARGS+=(--subspace "$SUBSPACE_PATH")

exec "$BIN_PATH" \
    --model "$MODEL_DIR" \
    ${OPT_ARGS[@]+"${OPT_ARGS[@]}"} \
    --effort "${PICO_EFFORT:-low}" \
    --max-context "${PICO_MAX_CONTEXT:-1048576}" \
    --max-tokens "${PICO_MAX_TOKENS:-32768}" \
    --serve-http \
    --host "${PICO_HOST:-0.0.0.0}" \
    --port "${PICO_PORT:-8080}" \
    --alias "${PICO_ALIAS:-muse-glimmer-1.5-30b}" \
    ${PICO_EXTRA_ARGS:-}
