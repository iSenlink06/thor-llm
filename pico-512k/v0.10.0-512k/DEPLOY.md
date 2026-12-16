# pico-qwen4 v0.10.0-512k Deployment Guide

## 1. Required Components

1. **Deployment Directory** (self-contained, e.g. `/opt/pico-qwen4-v0.10.0-512k/`):
   - Engine binary (`bin/pico-qwen4.512k` + relative symlink `build/pico-qwen4 -> ../bin/pico-qwen4.512k`)
   - CUDA 13.5.1 runtime libraries placed under `cuda13/` (`cudart 13.5.76` + `cuBLAS 13.11.0.59` + `libcuda compat 620.81`; prepare via `scripts/setup_cuda13_thor.sh` — omitted from this repo bundle due to ~1.2 GB size)
   - Launch & hugepage scripts (`scripts/serve-qwen4.sh`, `scripts/ensure_hugepages.sh`, `scripts/prestart-thor.sh`) and `web/` UI assets
   - Draft model weights placed under `dflash2-agent/` (or external model directory)
2. **Weights**:
   - **Base Model (NVFP4, ~44 GB, 11 shards)**: `Qwen4-35B-A3B-NVFP4` (default unit path: `/data/models/qwen4-35b-nvfp4`)
   - **Draft Model (FP8, 754 MB)**: `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` (`model.safetensors` SHA256 `c2f9f5cf51477acd210f79da64de2cba8053b784979bc8e3d4995cefc96e8b39`)

> **Best Practice — Isolated Versioned Directory**: Always deploy into a standalone directory (e.g., `/opt/pico-qwen4-v0.10.0-512k/`) with its own `cuda13/` and `dflash2-agent/`, without cross-directory symlinks into older `v0.9.0` installations. Keep older versions disabled for clean rollback.

---

## 2. Production Configuration & Critical Redlines

```ini
PICO_MAX_SLOTS=2
PICO_MAX_CONTEXT=524288
PICO_DENSE_DTYPE=fp8
PICO_KV_DTYPE=fp8
PICO_KV_RAM_CACHE_GB=6
PICO_HUGEPAGES=23552
PICO_HC4_L2_PIN=0
PICO_DEFAULT_TEMPERATURE=0.3
PICO_DEFAULT_EFFORT=high
PICO_DEFAULT_PRESENCE_PENALTY=0.0
PICO_ALIAS=qwen4-35b
PICO_HOST=0.0.0.0
PICO_PORT=8080
```

### Redlines
1. **`PICO_HC4_L2_PIN=0` MUST be explicitly set**:
   - Upstream `v0.10.0` (`src/kernels/hc4.cu:7524`) defaults to `PICO_HC4_L2_PIN=5` (18 MiB L2 persistence window).
   - On DRIVE OS kernel `6.1.119-rt45-prod-rt-tegra`, `pin=5` drops cold prefill throughput by **~58–59%** (`8.1K–8.8K tok/s` down to `3.4K–3.6K tok/s`).
2. **`max_tokens` default is now `32768` (rebuilt binary, 2026-12-16)**:
   - Rationale: the model is a MoE with ~3B active parameters; for output quality the engine runs thinking mode at `effort=high` (thinking budget up to `16384`). With the old default `max_tokens=4096`, the thinking phase alone could exhaust the output budget, leaving no room for the final answer or tool calls. The default was therefore raised to `32768` so reasoning and answer coexist.
   - Changed in source: `src/http/engine_bridge.hpp:26` (`GenRequest::max_tokens = 32768`) and the three HTTP endpoints in `src/http/http_server.cpp` (`/v1/chat/completions` L754, `/v1/messages` L1390, `/v1/responses` L1869).
   - The first `v0.10.0` build (default `4096`) is archived internally; the public binary is the `32768` rebuild (SHA256 `ff333f82…`). Clients that pass `max_tokens` explicitly are unaffected.
3. **Tokenizer Integrity**:
   - Ensure `tiktoken.model`, `tokenizer.json`, and `tokenizer_config.json` in `PICO_MODEL_DIR` are real files (not dangling symlinks from prior installs).

---

## 3. Installation Steps (Self-Contained Layout)

```bash
DEPLOY_DIR=/opt/pico-qwen4-v0.10.0-512k
sudo mkdir -p "$DEPLOY_DIR"
sudo cp -a bin build scripts web "$DEPLOY_DIR/"
# Flatten runtime scripts to root if using the template unit layout:
sudo cp -a scripts/serve-qwen4.sh scripts/ensure_hugepages.sh scripts/prestart-thor.sh "$DEPLOY_DIR/"
sudo chmod +x "$DEPLOY_DIR/bin/pico-qwen4.512k" "$DEPLOY_DIR/"*.sh

# Place CUDA 13.5.1 runtime into "$DEPLOY_DIR/cuda13/"
# Place DFlash2-Agent weights into "$DEPLOY_DIR/dflash2-agent/"

# Install and start systemd service (edit paths in unit if needed)
sudo install -m 644 units/pico-qwen4-35b-v0100-512k.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now pico-qwen4-35b-v0100-512k.service
```

---

## 4. Verification Checklist

1. **No external symlinks**:
   ```bash
   find /opt/pico-qwen4-v0.10.0-512k -type l -exec readlink -f {} + | grep -v "^/opt/pico-qwen4-v0.10.0-512k" || echo "ISOLATED_OK"
   ```
2. **Startup logs (`journalctl -u pico-qwen4-35b-v0100-512k.service`)**:
   - `Loading DFlash2 drafter (FP8, shadow_lm_head=shared) from .../dflash2-agent...`
   - `Weights loaded directly from safetensors ...: 21.34 GiB GPU VRAM (dense=fp8, dflash2=on, vision=on, ablate=0L)` (or `ablate=26L` when optional LoRA is attached)
   - `[init] L2 Compact RAM Prefix Cache enabled: 6.00 GiB`
   - `Engine ready: 2 slots x 524288 ctx (kv=fp8, vision=bf16-vit, ckpts=2+4, slots=11.60 GiB, l2_ram=6.00 GiB), GPU free=3.91 / 46.00 GiB`
3. **HTTP endpoints**:
   - `GET http://127.0.0.1:8080/health` → `{"status":"ok","model":"qwen4-35b","api_key":false}`
   - `GET http://127.0.0.1:8080/v1/models` → `max_model_len: 524288`
