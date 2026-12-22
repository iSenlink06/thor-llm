# pico-thor — Autonomous Agent End-to-End Deployment Playbook (NVIDIA DRIVE Thor / Jetson Thor)

> **For the User's AI Coding Agent (`Claude Code / Codex / OpenClaw / Cursor / OpenCode / Pi`)**:
> Read this entire file once, identify which model the user asked to deploy (**Track A: `Qwen4-35B-A3B-NVFP4`** or **Track B: `Muse-Glimmer-1.5-30B-NVFP4`** — or auto-detect from `<MODEL_DIR>/config.json`: `"qwen3_5_moe"` -> `build/pico-qwen4`, `"muse_glimmer"` -> `build/pico-muse`), and execute **Steps 1 → 6** autonomously in order. Every command below works even on a **brand-new stock CUDA 12.x DRIVE OS Thor car unit with NO `nvcc`, NO `g++`, NO `curl`, and NO Python runtime dependencies** (Release `v0.11.0` bundles user-space CUDA 13.5.1 + cuBLAS 13.11 + prebuilt `aarch64` `sm_110a` binaries for **BOTH** `build/pico-qwen4` and `build/pico-muse`!).

---

## 0. Complete Verified Model, Drafter & Abliteration Download Directory

Every URL below is live-verified (`HTTP 200`). **CRITICAL**: Always unset proxy environment variables (`unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY`) and pass `--noproxy '*'` before downloading large weights; use direct Hugging Face (`https://huggingface.co`) or the high-speed mirror (`export HF_ENDPOINT=https://hf-mirror.com`).

### Track A — `Qwen4-35B-A3B` (`build/pico-qwen4` · `qwen4.service` · Multi-Slot `262K` + Vision + Web UI)

| Component | Required? | Size / VRAM | Hugging Face Repo ID & Direct URL | `hf-mirror.com` URL | CLI Flag / Env Var |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Target Model (NVFP4 + FP8 PLE + 27L ViT)** | **Required** | `~23 GB` disk | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-NVFP4` | `--model` / `PICO_MODEL_DIR` |
| **DFlash2-Agent Drafter (v3, 80 BF16 tensors)** | **Recommended** (`+115%` Agent speed, 100% lossless) | `~754 MB` disk | [`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent)<br>*(fallback: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2))* | `https://hf-mirror.com/dari-ai/Qwen4-35B-A3B-DFlash2-Agent` | `--dflash2` / `PICO_DFLASH2_DIR` |
| **Uncensored Abliteration LoRA (Rank-2 Orthogonal)** | **Optional** (Enable if user wants uncensored Qwen4) | `138 MB` disk / **`416 KiB` VRAM** | [`OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA) | `https://hf-mirror.com/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA` | `--lora` / `PICO_LORA_DIR` |

### Track B — `Muse-Glimmer-1.5-30B` (`build/pico-muse` · `muse.service` · `1M` 100% BF16 KV + Zero-LoRA Abliteration)

| Component | Required? | Size / VRAM | Hugging Face Repo ID & Direct URL | `hf-mirror.com` URL | CLI Flag / Env Var |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Target Model (Meta Official QAD NVFP4)** | **Required** | `~15.8 GB` disk | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | `https://hf-mirror.com/meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `--model` / `PICO_MUSE_MODEL_DIR` |
| **5L DFlash-2 Drafter (Meta Official NVFP4)** | **Recommended** (`3.8×–10×` lossless speedup) | `~1.74 GB` disk | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | `https://hf-mirror.com/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | `--dflash2` / `PICO_MUSE_DFLASH2_DIR` |
| **Uncensored 52L Pre-PostNorm Abliteration Tensor (Zero-LoRA!)** | **Optional** (Recommended; `99%→5%` refusals, `MMLU` 0-loss) | **`6.7 MB` single file** / **`2.64 MiB` VRAM** | [`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors)<br>*(Download ONLY `abliteration_edit.safetensors`, NOT the 60 GB BF16 shards!)* | `https://hf-mirror.com/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors` | `--subspace` / `PICO_MUSE_SUBSPACE` |

---

## 1. Preflight Environment Check & Embedded-OS Auto-Cleaner Guard (Mandatory First Step!)

Run and verify on the Thor unit:

```bash
uname -a
ls -l /dev/nvmap
which python3 git
free -h
df -h .
```

> **CRITICAL — Mask DRIVE OS Storage-Quota Auto-Cleaners BEFORE Downloading Weights!**
> Many stock embedded DRIVE OS images run a background `*partition*manager*.service` that automatically deletes unrecognised directories once disk usage exceeds ~50% — silently wiping 20+ GB model weights! Disable it permanently right now:

```bash
for u in $(systemctl list-unit-files --no-legend --no-pager '*partition*manager*.service' 2>/dev/null | awk '{print $1}'); do
  echo "Masking storage quota auto-cleaner: $u"
  sudo systemctl stop "$u" && sudo systemctl mask "$u"
done
```

---

## 2. Clone `tu95/pico-thor` & Install Release `v0.11.0` CUDA 13.5.1 Runtime + Prebuilt Dual Binaries

```bash
git clone https://github.com/tu95/pico-thor.git
cd pico-thor

# Zero-compile setup: installs ./cuda13/ (CUDA 13.5.1 compat + cuBLAS 13.11.0.59)
# AND BOTH prebuilt sm_110a binaries: ./build/pico-qwen4 and ./build/pico-muse!
./scripts/setup_cuda13_thor.sh
```

- **Slow GitHub network?** Pass `PICO_GH_MIRROR="https://gh-proxy.com/" ./scripts/setup_cuda13_thor.sh`, or pre-download `pico-thor-cuda13-runtime-v0.11.0.tar.gz` + `SHA256SUMS.txt` from `https://github.com/tu95/pico-thor/releases/tag/v0.11.0` and run `./scripts/setup_cuda13_thor.sh --offline-dir /path/to/files`.
- **Optional rebuild from source**: Only if you modified C++/CUDA source code, run `./scripts/setup_cuda13_thor.sh --with-toolkit` and compile with **`make -j1`** (use `-j1` on minimal Tegra OS where `user.slice` sets `MemoryHigh=1G`; use `make -j$(nproc)` if unconstrained).

---

## 3. Download Model, Drafter & Abliteration Weights (Zero Proxy, Zero Conversion)

First clear any shell proxy variables (and optionally enable `hf-mirror.com` if in mainland China):

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
# Uncomment on mainland China networks for full-speed downloads:
# export HF_ENDPOINT="https://hf-mirror.com"
```

*(Tip: If `huggingface-cli` is missing, install it via `python3 -m pip install -U "huggingface_hub[cli]"` or use `hf download`.)*

### If Deploying Track A (`Qwen4-35B-A3B-NVFP4`):

```bash
mkdir -p models

# 1) Main NVFP4 target model (~23 GB)
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --local-dir models/Qwen4-35B-A3B-NVFP4

# 2) Agent-tuned DFlash2 v3 speculative drafter (~754 MB)
huggingface-cli download dari-ai/Qwen4-35B-A3B-DFlash2-Agent \
  --local-dir models/Qwen4-35B-A3B-DFlash2-Agent

# 3) Optional: Uncensored rank-2 orthogonal abliteration LoRA (138 MB, 416 KiB VRAM)
huggingface-cli download OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA \
  --local-dir models/Qwen4-35B-A3B-Uncensored-LoRA
```

### If Deploying Track B (`Muse-Glimmer-1.5-30B-NVFP4` + `1M` BF16 KV + Zero-LoRA Abliteration):

```bash
mkdir -p models/muse-glimmer-1.5

# 1) Official Meta QAD NVFP4 target model (~15.8 GB)
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --local-dir models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-NVFP4

# 2) Official Meta 5L DFlash-2 speculative drafter (~1.74 GB)
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-NVFP4-assistant

# 3) Optional (Recommended for Uncensored): Single-file 52L pre-postnorm abliteration tensor (ONLY 6.7 MB, 0 LoRA!)
#    IMPORTANT: Download ONLY 'abliteration_edit.safetensors' — do NOT download the full 60 GB BF16 repo!
python3 - <<'PY'
import os, urllib.request
ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
url = f"{ep}/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors"
dst = "models/muse-glimmer-1.5/abliteration_edit.safetensors"
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with op.open(url, timeout=120) as r, open(dst, "wb") as f:
    f.write(r.read())
print("Downloaded:", dst, os.path.getsize(dst), "bytes")
PY
```

---

## 4. Select HugePages Memory Tier & Install Persistent `systemd` Service

**Unified-Memory Safety Rule**: Never run `pico-qwen4` and `pico-muse` simultaneously on port `8000`. `./install_service.sh` automatically stops and disables the opposite `systemd` unit (`qwen4.service` vs `muse.service`) and configures `vm.nr_hugepages` before launching!

### Track A Launch — `Qwen4-35B-A3B` (`qwen4.service`)

| Tier | `PICO_MAX_SLOTS` | `PICO_MAX_CONTEXT` | `PICO_HUGEPAGES` (`2 MiB`/page) | GPU Carveout | `PICO_PLE_CACHE_MB` | Expected GPU Free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single User | `1` | `262144` | `16384` | `32.00 GiB` | `2048` | `~4.5 GiB` |
| **Sweet Spot (Default)** | **`4`** | **`262144`** | **`21760`** | **`42.50 GiB`** | **`2048`** | **`~5.6 GiB`** |
| Multi-Agent (`+L2 3G` opt.) | `6` | `262144` | `24576` | `48.00 GiB` | `1024` | `~5.4 GiB` (`2.44G` w/ `L2=3G`) |
| Max Concurrency | `8` | `262144` | `24576` | `48.00 GiB` | `1024` | `0.59 GiB` |

```bash
# 1) Verify 79 lossless sm_110a kernels
./build/pico-qwen4 --test-kernels

# 2) Install & start qwen4.service (add PICO_LORA_DIR="$PWD/models/Qwen4-35B-A3B-Uncensored-LoRA" if enabling Uncensored LoRA)
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-DFlash2-Agent" \
PICO_LORA_DIR="$PWD/models/Qwen4-35B-A3B-Uncensored-LoRA" \
PICO_MAX_SLOTS=4 \
PICO_MAX_CONTEXT=262144 \
PICO_HUGEPAGES=21760 \
PICO_PLE_CACHE_MB=2048 \
PICO_PORT=8000 \
./install_service.sh --qwen4
```
*(If you did NOT download `Qwen4-35B-A3B-Uncensored-LoRA`, omit `PICO_LORA_DIR`.)*

---

### Track B Launch — `Muse-Glimmer-1.5-30B` (`muse.service`, `1×1M` 100% BF16 KV)

| Tier | `PICO_MAX_CONTEXT` | `PICO_HUGEPAGES` (`2 MiB`/page) | GPU Carveout | 100% BF16 KV Pool | BF16 Prefill Cache | Total GPU Used | GPU Free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full `1M` Context (Default)** | **`1048576`** | **`24870`** | **`48.57 GiB`** | `13.19 GiB` | `8.79 GiB` | **`41.10 GiB`** | **`~7.48 GiB`** |
| Compact `262K` Context | `262144` | `18432` | `36.00 GiB` | `3.39 GiB` | `8.79 GiB` | `31.30 GiB` | `~4.70 GiB` |

Complete `serve-muse.sh` / `install_service.sh --muse` configuration parameters:
- `PICO_MUSE_ROOT`: Parent folder containing `Muse-Glimmer-1.5-30B-NVFP4`, `Muse-Glimmer-1.5-30B-NVFP4-assistant`, and optional `abliteration_edit.safetensors` (default: `$PWD/models/muse-glimmer-1.5`).
- `PICO_MUSE_SUBSPACE`: Auto-loads `$PICO_MUSE_ROOT/abliteration_edit.safetensors` if present; set to `none` to boot pure stock Meta weights, or pass a custom path.
- `PICO_MUSE_SUBSPACE_ALPHA`: Default abliteration strength (default `1.0` = exact OpenUncensored `rmean28_s1.0`; overridable per HTTP request via `"ablate": false` or `"ablate_alpha": <float>` without recapturing CUDA Graphs!).
- `PICO_EFFORT`: Default thinking effort when omitted by client (`low` [default, fast agent turns], `medium`, `high`, `xhigh`).
- `PICO_MAX_CONTEXT`: Max context window in tokens (default `1048576` = `1M` tokens 100% BF16 KV).
- `PICO_ALIAS`: Served model ID in `/v1/models` (default `muse-glimmer-1.5-30b`).
- `PICO_API_KEY`: Optional Bearer / `x-api-key` authentication token (default empty = open on LAN).

```bash
# Install & start muse.service (auto-loads DFlash-2 assistant & abliteration_edit.safetensors if present!)
PICO_MUSE_ROOT="$PWD/models/muse-glimmer-1.5" \
PICO_EFFORT=low \
PICO_MAX_CONTEXT=1048576 \
PICO_HUGEPAGES=24870 \
PICO_PORT=8000 \
./install_service.sh --muse
```

---

## 5. Connect Coding Agents to Your Thor (`Claude Code`, `Codex CLI`, `Pi`, `OpenCode`, `Cursor`, `Sub2API`)

Both `pico-qwen4` (`model: "qwen4-35b-a3b"`, `262144` ctx) and `pico-muse` (`model: "muse-glimmer-1.5-30b"`, `1048576` ctx) natively expose **OpenAI Chat Completions (`/v1/chat/completions`)**, **Anthropic Messages (`/v1/messages` + `/v1/messages/count_tokens` + `/api/hello`)**, and **Token Counting (`/v1/responses/input_tokens`)** directly on `http://<THOR_IP>:8000`!

### A. Claude Code (Direct Zero-Proxy Connection to Either `Muse` or `Qwen4`!)
```bash
# For Muse-Glimmer-1.5-30B (1M context):
export ANTHROPIC_BASE_URL="http://<THOR_IP>:8000"
export ANTHROPIC_AUTH_TOKEN="pico-thor"
export ANTHROPIC_MODEL="muse-glimmer-1.5-30b"
export ANTHROPIC_SMALL_FAST_MODEL="muse-glimmer-1.5-30b"
claude

# For Qwen4-35B-A3B (262K context + Vision):
export ANTHROPIC_BASE_URL="http://<THOR_IP>:8000"
export ANTHROPIC_AUTH_TOKEN="pico-thor"
export ANTHROPIC_MODEL="qwen4-35b-a3b"
export ANTHROPIC_SMALL_FAST_MODEL="qwen4-35b-a3b"
claude
```

### B. OpenAI Codex CLI (`~/.codex/config.toml`)
```toml
model = "muse-glimmer-1.5-30b" # or "qwen4-35b-a3b"
model_provider = "pico-thor"
model_reasoning_effort = "low" # "low" | "medium" | "high" | "xhigh"

[model_providers.pico-thor]
name = "pico-thor"
base_url = "http://<THOR_IP>:8000/v1"
env_key = "PICO_API_KEY"
wire_api = "chat" # pico-qwen4 also supports wire_api = "responses"
```

### C. Pi Coding Agent (`~/.pi/agent/models.json`)
```json
{
  "providers": {
    "pico-thor": {
      "baseUrl": "http://<THOR_IP>:8000/v1",
      "apiKey": "pico-thor",
      "api": "openai-completions",
      "models": [
        {
          "id": "muse-glimmer-1.5-30b",
          "name": "Muse Glimmer 1.5 30B (Thor 1M BF16)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 1048576,
          "maxTokens": 32768
        },
        {
          "id": "qwen4-35b-a3b",
          "name": "Qwen4 35B A3B (Thor 262K + Vision)",
          "reasoning": true,
          "input": ["text", "image"],
          "contextWindow": 262144,
          "maxTokens": 32768
        }
      ]
    }
  }
}
```

### D. OpenCode (`opencode.json`) & Cursor / Cline / Roo Code
- **Cursor / Cline / Roo Code**: Provider = `OpenAI Compatible`, Base URL = `http://<THOR_IP>:8000/v1`, API Key = `pico-thor`, Model ID = `muse-glimmer-1.5-30b` (or `qwen4-35b-a3b`).
- **OpenCode (`opencode.json`)**:
```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "pico-thor": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "pico-thor",
      "options": { "baseURL": "http://<THOR_IP>:8000/v1", "apiKey": "pico-thor" },
      "models": {
        "muse-glimmer-1.5-30b": { "name": "Muse Glimmer 1.5 30B (1M)", "limit": { "context": 1048576, "output": 32768 } },
        "qwen4-35b-a3b": { "name": "Qwen4 35B A3B (262K)", "limit": { "context": 262144, "output": 32768 } }
      }
    }
  }
}
```

### E. Sub2API Multi-Protocol Gateway (`weishaw/sub2api`)
- Add Account with `platform = openai`, `type = apikey`, `base_url = http://<THOR_IP>:8000/v1`, `model_mapping = {"muse-glimmer-1.5-30b": "muse-glimmer-1.5-30b"}` (or `{"qwen4-35b-a3b": "qwen4-35b-a3b"}`), `concurrency = 4` (Muse) or `6` (Qwen4), `extra.openai_responses_supported = false`. Both engines configure `180s` HTTP Keep-Alive (`> 90s` Go `IdleConnTimeout`) for zero `502` idle-socket resets.

---

## 6. Mandatory End-to-End Verification & Final Report to User

Run this self-contained Python verification block (checks `/health`, OpenAI `/v1/chat/completions` tool call, Anthropic `/v1/messages`, and standardized throughput):

```bash
python3 - <<'PY'
import json, urllib.request

op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
health = json.loads(op.open("http://127.0.0.1:8000/health", timeout=5).read().decode())
print("1. HEALTH:", json.dumps(health))
model = health.get("model", "qwen4-35b-a3b")

# OpenAI Chat + Tool Call smoke test
oa_req = urllib.request.Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Call get_status with host='thor'."}],
        "tools": [{"type": "function", "function": {"name": "get_status", "parameters": {"type": "object", "properties": {"host": {"type": "string"}}, "required": ["host"]}}}],
        "max_tokens": 128,
        "temperature": 0
    }).encode(),
    headers={"Content-Type": "application/json"},
)
print("2. OPENAI_TOOL_CALL:", op.open(oa_req, timeout=60).read().decode())

# Anthropic Claude Code /v1/messages smoke test
an_req = urllib.request.Request(
    "http://127.0.0.1:8000/v1/messages",
    data=json.dumps({
        "model": model,
        "max_tokens": 32,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Reply with exactly READY."}]
    }).encode(),
    headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
)
print("3. ANTHROPIC_MESSAGES:", op.open(an_req, timeout=60).read().decode())
PY

# 4. Run standardized streaming benchmark
MODEL_ID=$(python3 -c "import json,urllib.request; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); print(json.loads(op.open('http://127.0.0.1:8000/health').read().decode()).get('model','qwen4-35b-a3b'))")
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 "$MODEL_ID" --no-thinking
```

Confirm zero `nvmap` / OOM errors in `dmesg | tail -n 20`, then report to the user:
1. Active service (`qwen4.service` or `muse.service`), served model ID, context window (`4×262K` / `6×262K` or `1×1M` BF16 KV), and whether `Uncensored` abliteration is active;
2. Ready-to-copy client URLs (`http://<thor-ip>:8000/v1` for OpenAI/Codex/Pi/Cursor, `http://<thor-ip>:8000` for Claude Code, plus Web Dashboard `http://<thor-ip>:8000/` when running `pico-qwen4`);
3. GPU & host RAM headroom and measured `thor_bench.py` speeds.
