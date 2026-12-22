#!/usr/bin/env bash
set -euo pipefail

# Idempotent dual-engine systemd installer for pico-thor on NVIDIA DRIVE Thor:
#   - PICO_ENGINE=qwen4 (default, or --engine qwen4): installs & starts qwen4.service -> serve-qwen4.sh (build/pico-qwen4)
#   - PICO_ENGINE=muse  (or --engine muse / --muse):  installs & starts muse.service  -> serve-muse.sh  (build/pico-muse, 1M BF16 KV)
#   1) Caps volatile journald RAM to 64 MiB
#   2) Masks embedded-OS storage quota auto-cleaners (*partition*manager*.service) so model weights are never wiped
#   3) Stops the opposite engine unit if active so two 40+ GiB unified-VRAM instances never collide on port 8000
#   4) Configures vm.nr_hugepages guard via ExecStartPre (+ensure_hugepages.sh) and verifies /health

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
ENGINE="${PICO_ENGINE:-qwen4}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --engine) ENGINE="$2"; shift 2 ;;
        --qwen4)  ENGINE="qwen4"; shift ;;
        --muse)   ENGINE="muse"; shift ;;
        -h|--help)
            cat <<EOF
Usage: $(basename "$0") [--engine qwen4|muse] [--qwen4] [--muse]

Environment overrides (shared):
  PICO_ENGINE          qwen4 (default) or muse
  PICO_HOST / PICO_PORT  Bind host/port (default: 0.0.0.0 / 8000)
  PICO_HUGEPAGES       2 MiB HugePages count (default: 21760 for Qwen4 4x262K; 24870 for Muse 1x1M BF16 KV)

Qwen4-35B-A3B overrides (qwen4.service):
  PICO_MODEL_DIR, PICO_DFLASH2_DIR, PICO_LORA_DIR, PICO_MAX_SLOTS (default 4),
  PICO_MAX_CONTEXT (default 262144), PICO_KV_RAM_CACHE_GB, PICO_PLE_CACHE_MB

Muse-Glimmer-1.5-30B overrides (muse.service):
  PICO_MUSE_ROOT, PICO_MUSE_MODEL_DIR, PICO_MUSE_DFLASH2_DIR, PICO_MUSE_SUBSPACE,
  PICO_MUSE_SUBSPACE_ALPHA, PICO_EFFORT (default low), PICO_MAX_CONTEXT (default 1048576)
EOF
            exit 0
            ;;
        *) echo "[install_service] Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ "$ENGINE" != "qwen4" && "$ENGINE" != "muse" ]]; then
    echo "[install_service] ERROR: PICO_ENGINE must be 'qwen4' or 'muse' (got '$ENGINE')." >&2
    exit 2
fi

RUN_USER="${PICO_USER:-$(id -un)}"
RUN_GROUP="${PICO_GROUP:-$(id -gn)}"
HOST="${PICO_HOST:-0.0.0.0}"
PORT="${PICO_PORT:-8000}"

chmod +x "$ROOT_DIR/serve-qwen4.sh" "$ROOT_DIR/serve-muse.sh" "$ROOT_DIR/ensure_hugepages.sh"

if [[ "$ENGINE" == "qwen4" ]]; then
    UNIT_NAME="qwen4.service"
    OTHER_UNIT="muse.service"
    BIN_PATH="$ROOT_DIR/build/pico-qwen4"
    EXEC_SCRIPT="$ROOT_DIR/serve-qwen4.sh"
    UNIT_DESC="pico-thor Qwen4 (Single-binary C++20 Qwen4-35B-A3B-NVFP4 + DFlash2-Agent + HTTP/Web UI on Thor sm_110a)"
    MODEL_DIR="${PICO_MODEL_DIR:-$ROOT_DIR/models/Qwen4-35B-A3B-NVFP4}"
    if [[ -n "${PICO_DFLASH2_DIR:-}" ]]; then
        DFLASH2_DIR="$PICO_DFLASH2_DIR"
    elif [[ -d "$ROOT_DIR/models/Qwen4-35B-A3B-DFlash2-Agent" ]]; then
        DFLASH2_DIR="$ROOT_DIR/models/Qwen4-35B-A3B-DFlash2-Agent"
    elif [[ -d "$ROOT_DIR/models/Qwen4-35B-A3B-Dflash2" ]]; then
        DFLASH2_DIR="$ROOT_DIR/models/Qwen4-35B-A3B-Dflash2"
    else
        DFLASH2_DIR="$ROOT_DIR/models/Qwen4-35B-A3B-DFlash2-Agent"
    fi
    LORA_DIR="${PICO_LORA_DIR:-}"
    DENSE_DTYPE="${PICO_DENSE_DTYPE:-fp8}"
    KV_DTYPE="${PICO_KV_DTYPE:-fp8}"
    MAX_SLOTS="${PICO_MAX_SLOTS:-4}"
    MAX_CONTEXT="${PICO_MAX_CONTEXT:-262144}"
    ALIAS="${PICO_ALIAS:-qwen4-35b-a3b}"
    WEB_DIR="${PICO_WEB_DIR:-$ROOT_DIR/web}"
    HUGEPAGES="${PICO_HUGEPAGES:-21760}"
else
    UNIT_NAME="muse.service"
    OTHER_UNIT="qwen4.service"
    BIN_PATH="$ROOT_DIR/build/pico-muse"
    EXEC_SCRIPT="$ROOT_DIR/serve-muse.sh"
    UNIT_DESC="pico-thor Muse (Single-binary C++20 Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 + 1M BF16 KV on Thor sm_110a)"
    MUSE_ROOT="${PICO_MUSE_ROOT:-$ROOT_DIR/models/muse-glimmer-1.5}"
    MODEL_DIR="${PICO_MUSE_MODEL_DIR:-${PICO_MODEL_DIR:-$MUSE_ROOT/Muse-Glimmer-1.5-30B-NVFP4}}"
    DFLASH2_DIR="${PICO_MUSE_DFLASH2_DIR:-${PICO_DFLASH2_DIR:-$MUSE_ROOT/Muse-Glimmer-1.5-30B-NVFP4-assistant}}"
    SUBSPACE_PATH="${PICO_MUSE_SUBSPACE:-$MUSE_ROOT/abliteration_edit.safetensors}"
    EFFORT="${PICO_EFFORT:-low}"
    MAX_CONTEXT="${PICO_MAX_CONTEXT:-1048576}"
    ALIAS="${PICO_ALIAS:-muse-glimmer-1.5-30b}"
    HUGEPAGES="${PICO_HUGEPAGES:-24870}"
fi

if [[ ! -x "$BIN_PATH" ]]; then
    echo "[install_service] ERROR: ${BIN_PATH} not found." >&2
    echo "[install_service] Run './scripts/setup_cuda13_thor.sh --with-toolkit && make -j1 ${ENGINE}' (or 'make -j\$(nproc)') first." >&2
    exit 1
fi

# Guard against embedded-OS partition-quota auto-cleaners before starting the service
if [[ "${PICO_SKIP_PARTITION_GUARD:-0}" != "1" ]] && command -v systemctl >/dev/null 2>&1; then
    while IFS= read -r _unit; do
        [[ -z "$_unit" ]] && continue
        echo "[install_service] Stopping & masking storage quota auto-cleaner '$_unit' to protect model weights..."
        sudo systemctl stop "$_unit" 2>/dev/null || true
        sudo systemctl mask "$_unit" 2>/dev/null || true
    done < <(systemctl list-unit-files --no-legend --no-pager '*partition*manager*.service' 2>/dev/null | awk '{print $1}')
fi

# Cleanly stop the opposite full-VRAM engine if running on port 8000 so nvmap reclaims unified memory first
if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet "$OTHER_UNIT" 2>/dev/null; then
    echo "[install_service] Stopping active ${OTHER_UNIT} and waiting for unified GPU memory release..."
    sudo systemctl disable --now "$OTHER_UNIT" 2>/dev/null || sudo systemctl stop "$OTHER_UNIT" || true
    sleep 2
fi

sudo mkdir -p /etc/systemd/journald.conf.d
sudo tee /etc/systemd/journald.conf.d/99-ram-cap.conf >/dev/null <<'EOF'
[Journal]
Storage=volatile
RuntimeMaxUse=64M
RuntimeKeepFree=2G
EOF
sudo systemctl restart systemd-journald

ENV_LINES=(
    "Environment=PICO_MODEL_DIR=${MODEL_DIR}"
    "Environment=PICO_MAX_CONTEXT=${MAX_CONTEXT}"
    "Environment=PICO_ALIAS=${ALIAS}"
    "Environment=PICO_HOST=${HOST}"
    "Environment=PICO_PORT=${PORT}"
    "Environment=PICO_HUGEPAGES=${HUGEPAGES}"
)

if [[ "$ENGINE" == "qwen4" ]]; then
    ENV_LINES+=(
        "Environment=PICO_DENSE_DTYPE=${DENSE_DTYPE}"
        "Environment=PICO_KV_DTYPE=${KV_DTYPE}"
        "Environment=PICO_MAX_SLOTS=${MAX_SLOTS}"
        "Environment=PICO_WEB_DIR=${WEB_DIR}"
    )
    if [[ -n "$DFLASH2_DIR" && -d "$DFLASH2_DIR" ]]; then
        ENV_LINES+=("Environment=PICO_DFLASH2_DIR=${DFLASH2_DIR}")
    fi
    if [[ -n "$LORA_DIR" && -e "$LORA_DIR" ]]; then
        ENV_LINES+=("Environment=PICO_LORA_DIR=${LORA_DIR}")
    fi
    if [[ -n "${PICO_KV_RAM_CACHE_GB:-}" ]]; then
        ENV_LINES+=("Environment=PICO_KV_RAM_CACHE_GB=${PICO_KV_RAM_CACHE_GB}")
    fi
    if [[ -n "${PICO_PLE_CACHE_MB:-}" ]]; then
        ENV_LINES+=("Environment=PICO_PLE_CACHE_MB=${PICO_PLE_CACHE_MB}")
    fi
else
    ENV_LINES+=(
        "Environment=PICO_MUSE_MODEL_DIR=${MODEL_DIR}"
        "Environment=PICO_EFFORT=${EFFORT}"
    )
    if [[ -n "$DFLASH2_DIR" && ( -d "$DFLASH2_DIR" || "$DFLASH2_DIR" == "none" || "$DFLASH2_DIR" == "off" ) ]]; then
        ENV_LINES+=("Environment=PICO_MUSE_DFLASH2_DIR=${DFLASH2_DIR}")
    fi
    if [[ -n "$SUBSPACE_PATH" && ( -f "$SUBSPACE_PATH" || "$SUBSPACE_PATH" == "none" || "$SUBSPACE_PATH" == "off" ) ]]; then
        ENV_LINES+=("Environment=PICO_MUSE_SUBSPACE=${SUBSPACE_PATH}")
    fi
    if [[ -n "${PICO_MUSE_SUBSPACE_ALPHA:-}" ]]; then
        ENV_LINES+=("Environment=PICO_MUSE_SUBSPACE_ALPHA=${PICO_MUSE_SUBSPACE_ALPHA}")
    fi
fi

if [[ -n "${PICO_API_KEY:-}" ]]; then
    ENV_LINES+=("Environment=PICO_API_KEY=${PICO_API_KEY}")
fi
if [[ -n "${PICO_EXTRA_PATH:-}" ]]; then
    ENV_LINES+=("Environment=PICO_EXTRA_PATH=${PICO_EXTRA_PATH}")
fi
if [[ -n "${PICO_EXTRA_LD_LIBRARY_PATH:-}" ]]; then
    ENV_LINES+=("Environment=PICO_EXTRA_LD_LIBRARY_PATH=${PICO_EXTRA_LD_LIBRARY_PATH}")
fi
if [[ -n "${PICO_EXTRA_ARGS:-}" ]]; then
    ENV_LINES+=("Environment=PICO_EXTRA_ARGS=${PICO_EXTRA_ARGS}")
fi

{
    cat <<EOF
[Unit]
Description=${UNIT_DESC}
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
Group=${RUN_GROUP}
WorkingDirectory=${ROOT_DIR}
EOF
    printf '%s\n' "${ENV_LINES[@]}"
    cat <<EOF
ExecStartPre=+${ROOT_DIR}/ensure_hugepages.sh
ExecStart=${EXEC_SCRIPT}
Restart=always
RestartSec=2
TimeoutStopSec=15
LimitNOFILE=65535
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF
} | sudo tee "/etc/systemd/system/${UNIT_NAME}" >/dev/null

sudo systemctl daemon-reload
sudo systemctl enable "${UNIT_NAME}"
sudo systemctl restart "${UNIT_NAME}"

echo "[install_service] ${UNIT_NAME} started; waiting for http://127.0.0.1:${PORT}/health ..."
_probe_health() {
    if command -v curl >/dev/null 2>&1; then
        curl -fsS --noproxy '*' --max-time 2 "http://127.0.0.1:${PORT}/health" 2>/dev/null
    elif command -v python3 >/dev/null 2>&1; then
        python3 -c "import urllib.request; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); print(op.open('http://127.0.0.1:${PORT}/health', timeout=2).read().decode())" 2>/dev/null
    else
        exec 3<>/dev/tcp/127.0.0.1/"${PORT}" 2>/dev/null || return 1
        printf 'GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n' >&3
        cat <&3
        exec 3<&-
    fi
}

for _ in $(seq 1 90); do
    if out=$(_probe_health); then
        echo "$out"
        exit 0
    fi
    sleep 1
done

echo "[install_service] Timed out waiting for /health!" >&2
sudo journalctl -u "${UNIT_NAME}" -n 50 --no-pager >&2
exit 1
