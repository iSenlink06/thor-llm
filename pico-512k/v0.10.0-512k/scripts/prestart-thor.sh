#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PICO_HUGEPAGES="${PICO_HUGEPAGES:-23552}" "$ROOT/ensure_hugepages.sh" 2>&1 | sed "s/pico-qwen4-guard/pool-guard/g" || true
HP_NOW=$(cat /proc/sys/vm/nr_hugepages 2>/dev/null || echo 0)
if [ "$HP_NOW" -gt 0 ] && [ "$HP_NOW" -lt 19000 ]; then
  echo "[prestart-thor] nr_hugepages=$HP_NOW < 19000 (fragmented), falling back to 0 to avoid OOM"
  echo 0 > /proc/sys/vm/nr_hugepages
fi
