![pico-thor banner](assets/banner.png)

<p align="center">
  <a href="README.md">简体中文</a> ·
  <b>English</b> ·
  <a href="DEPLOY_AGENT.md">Autonomous Agent Deploy Playbook</a> ·
  <a href="https://github.com/tu95/pico-thor/releases">Releases (`v0.11.0`)</a>
</p>

# pico-thor

A scratch-built pure CUDA C++20 / PTX dual-engine single-binary inference runtime and production HTTP server for **NVIDIA DRIVE Thor / Jetson Thor** (Blackwell `sm_110a`, 64 GiB unified LPDDR5X). **Zero PyTorch, zero Python runtime dependencies, zero OS reflashing** — loads raw Hugging Face Safetensors directly to run two flagship model architectures side-by-side in one repository:

1. **`Qwen4-35B-A3B-NVFP4` (`build/pico-qwen4` · `./serve-qwen4.sh`)**: `256E top-8` MoE (`3B` active) + `QSA` sparse attention + `GDN` linear attention + `HC4` hyper-connections + **native BF16 27L ViT Multimodal Vision** + `DFlash2-Agent + Pairwise-DDTree + Online Suffix Automaton`, supporting `4×`–`8×262K` continuous batching, optional `OpenUncensored` rank-2 orthogonal abliteration LoRA (`416 KiB` VRAM), zero-disk-wear L2 GPU-RAM prefix caching, and a built-in GPU Web Console & Benchmark UI.
2. **`Muse-Glimmer-1.5-30B-NVFP4` (`build/pico-muse` · `./serve-muse.sh`)**: Meta's 52-layer 30B Dense model (`39` SWA-2048 + `13` Full GQA-16 + Sandwich RMSNorm + Gated Attention) + **`1M (1,048,576)` 100% BF16 KV Cache** + `Wave-5b tcgen05` Prefill (`o_proj` reaches **`99.44%`** of silicon BF16 peak) + `5L DFlash-2 + 0-Bit Pairwise-DDTree + Online Suffix Automaton` (`B=16/32/48` dynamic CUDA Graphs) + **LoRA-free fused `OpenUncensored` 52-layer pre-postnorm orthogonal abliteration (`abliteration_edit.safetensors`)** + native `<atem:function_calls>` parallel multi-tool calling.

Both engines strictly enforce **zero precision loss beyond native NVFP4 weights** (`100% BIT-EXACT` greedy parity `0.000000`). Release `v0.11.0` bundles **both prebuilt `sm_110a` binaries (`pico-qwen4` + `pico-muse`) + user-space CUDA 13.5.1 runtime** for zero-compile setup even on stock CUDA 12.x car units without `g++`/`nvcc`, exposing native **OpenAI Chat / Completions** and **Anthropic Claude Code `/v1/messages`** endpoints out of the box.

| Engine Target | Architecture & Native Precision | Single-Thor Context & VRAM | Cold Prefill Speed | Decode / Agent Throughput |
| :--- | :--- | :--- | :--- | :--- |
| **`pico-qwen4`**<br>(`src/`) | **Qwen4-35B-A3B-NVFP4** (MoE 3B act)<br>FP8 Dense/KV · BF16 QSA · 27L BF16 ViT | **`4×262K`** (`36.9G`) / **`6×262K`** (`42.6G`)<br>Opt. `L2` GPU-RAM cache + `27L` Vision | **`8,966 → 8,089 tok/s`**<br>`24K → 256K` (`256K` in `32.16s`) | **`417.9 tok/s`** solo code edit · **`213.9`** tool call<br>**`561.2 tok/s`** 6× Agent · **`675.4`** 6× JSON |
| **`pico-muse`**<br>(`muse/`) | **Muse-Glimmer-1.5-30B-NVFP4** (30B Dense)<br>W4A16 Attn · W4A4 MLP · **100% BF16 KV** | **`1×1M (1,048,576)`** (`41.10 / 48.57G`)<br>`13.19G` BF16 KV + `8.79G` BF16 prefill cache | **`3,668 → 2,207 tok/s`**<br>`1K → 64K` (warm prefix `>50,000+ tok/s`) | **Bare `16.24` (`96.2%` BW) → DDTree `53–111`**<br>Agent / parallel tool streams **`133–165+ tok/s`** (`AL 12.7`) |

---

## One-Click Copy-Paste Prompts for Your Coding Agent (Zero-Compile, End-to-End)

Paste either prompt below into **Claude Code / Codex / OpenClaw / Cursor / OpenCode / Pi** on any NVIDIA DRIVE Thor / Jetson Thor — your Agent will read [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md) and execute the entire setup autonomously:

### Option A: Tell Your Agent to Deploy `Muse-Glimmer-1.5-30B` (`1M` BF16 KV + Zero-LoRA Uncensored Abliteration)

```text
Follow Track B (Muse-Glimmer-1.5-30B) in https://raw.githubusercontent.com/tu95/pico-thor/main/DEPLOY_AGENT.md strictly to deploy and verify pico-muse on this NVIDIA DRIVE Thor: mask any embedded storage-quota auto-cleaner service first, install the zero-compile Release v0.11.0 user-space CUDA 13.5.1 runtime and prebuilt pico-muse binary, download meta-models/Muse-Glimmer-1.5-30B-NVFP4, meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant, and the single 6.7 MB OpenUncensored abliteration_edit.safetensors file (direct or hf-mirror.com, no proxy), configure 24870 HugePages for the 1×1M (1048576) 100% BF16 KV tier, install and start muse.service, verify /health, OpenAI tool calls, Anthropic /v1/messages, and throughput, and report the client connection configs.
```

### Option B: Tell Your Agent to Deploy `Qwen4-35B-A3B` (`4×`–`8×262K` + Native Vision + Web Console)

```text
Follow Track A (Qwen4-35B-A3B) in https://raw.githubusercontent.com/tu95/pico-thor/main/DEPLOY_AGENT.md strictly to deploy and verify pico-qwen4 on this NVIDIA DRIVE Thor: mask any embedded storage-quota auto-cleaner service first, install the zero-compile Release v0.11.0 user-space CUDA 13.5.1 runtime and prebuilt pico-qwen4 binary, download RadixArk/Qwen4-35B-A3B-NVFP4 and dari-ai/Qwen4-35B-A3B-DFlash2-Agent (plus OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA if I ask for uncensored mode), configure the 4×262K sweet-spot tier by default (or 6×262K / 8×262K if specified), install and start qwen4.service, verify http://<host>:8000/ Web UI, /v1/messages, and speeds, and report the endpoints.
```

---

## Verified Model, Drafter & Abliteration Download Directory (`HTTP 200` Verified)

> **Download Rule**: Unset proxy env vars (`unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY` and pass `--noproxy '*'`) before downloading weights; set `export HF_ENDPOINT="https://hf-mirror.com"` if direct Hugging Face routing is throttled.

| Stack | Role | Required? | Size / VRAM | Direct Hugging Face URL | Mirror URL (`hf-mirror.com`) | Flag / Env Var |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **Muse 1.5** | **30B NVFP4 Target** | **Required** | `~15.8 GB` disk | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | `https://hf-mirror.com/meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `--model` / `PICO_MUSE_MODEL_DIR` |
| **Muse 1.5** | **5L DFlash-2 Drafter** | **Recommended** (`3.8×–10×` lossless speedup) | `~1.74 GB` disk | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | `https://hf-mirror.com/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | `--dflash2` / `PICO_MUSE_DFLASH2_DIR` |
| **Muse 1.5** | **52L Zero-LoRA Abliteration Tensor** | **Optional** (`99%→5%` refusals, `MMLU` 0-loss) | **`6.7 MB` single file** / **`2.64 MiB` VRAM** | [`OpenUncensored/.../abliteration_edit.safetensors`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors)<br>*(Download ONLY this 6.7 MB file, NOT the 60 GB BF16 shards!)* | `https://hf-mirror.com/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors` | `--subspace` / `PICO_MUSE_SUBSPACE` |
| **Qwen4** | **35B-A3B NVFP4 Target** | **Required** | `~23 GB` disk | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-NVFP4` | `--model` / `PICO_MODEL_DIR` |
| **Qwen4** | **DFlash2-Agent v3 Drafter** | **Recommended** (`+115%` Agent speedup) | `~754 MB` disk | [`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent) | `https://hf-mirror.com/dari-ai/Qwen4-35B-A3B-DFlash2-Agent` | `--dflash2` / `PICO_DFLASH2_DIR` |
| **Qwen4** | **Rank-2 Uncensored LoRA** | **Optional** (uncensored mode) | `138 MB` disk / **`416 KiB` VRAM** | [`OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA) | `https://hf-mirror.com/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA` | `--lora` / `PICO_LORA_DIR` |

---

## Manual 3-Step Setup (Both Models)

### Step 1: Clone Repository & Install Zero-Compile CUDA 13.5.1 Runtime + Dual Prebuilt Binaries (`v0.11.0`)

```bash
git clone https://github.com/tu95/pico-thor.git && cd pico-thor

# Zero OS flash, zero compile: installs ./cuda13/ runtime + BOTH ./build/pico-qwen4 and ./build/pico-muse!
./scripts/setup_cuda13_thor.sh

# (Optional: pass --with-toolkit && make -j1 only if modifying C++/CUDA source code locally)
```

### Step 2 (Track A): Launch `Muse-Glimmer-1.5-30B` (`1M` 100% BF16 KV + Zero-LoRA Orthogonal Abliteration)

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
# Optional mirror: export HF_ENDPOINT="https://hf-mirror.com"

# 1. Download official Meta QAD NVFP4 target + 5L DFlash-2 assistant + 6.7 MB OpenUncensored abliteration tensor
mkdir -p models/muse-glimmer-1.5
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --local-dir models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-NVFP4
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-NVFP4-assistant
curl --noproxy '*' -fSL \
  "${HF_ENDPOINT:-https://huggingface.co}/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors" \
  -o models/muse-glimmer-1.5/abliteration_edit.safetensors

# 2. Configure 1M-context HugePages (24870 pages = 48.57 GiB) & install/start muse.service (auto-stops qwen4.service if active)
PICO_MUSE_ROOT="$PWD/models/muse-glimmer-1.5" \
PICO_EFFORT=low PICO_MAX_CONTEXT=1048576 PICO_HUGEPAGES=24870 \
./install_service.sh --muse
# (Or run in foreground: sudo PICO_HUGEPAGES=24870 ./ensure_hugepages.sh && ./serve-muse.sh)
```

### Step 2 (Track B): Launch `Qwen4-35B-A3B` (`4×`–`8×262K` + Native Vision + Web Console)

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

# 1. Download NVFP4 target + DFlash2-Agent drafter + optional OpenUncensored rank-2 LoRA
mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
huggingface-cli download dari-ai/Qwen4-35B-A3B-DFlash2-Agent --local-dir models/Qwen4-35B-A3B-DFlash2-Agent
huggingface-cli download OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA --local-dir models/Qwen4-35B-A3B-Uncensored-LoRA

# 2. Self-test lossless sm_110a kernels & install/start qwen4.service (omit PICO_LORA_DIR if stock alignment is preferred)
./build/pico-qwen4 --test-kernels
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-DFlash2-Agent" \
PICO_LORA_DIR="$PWD/models/Qwen4-35B-A3B-Uncensored-LoRA" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 \
./install_service.sh --qwen4
```

---

## Step 3: Ready-to-Use Coding Agent Client Configs (`Muse-Glimmer-1.5` & `Qwen4`)

Both `pico-muse` (`muse-glimmer-1.5-30b`, `1048576` ctx) and `pico-qwen4` (`qwen4-35b-a3b`, `262144` ctx) natively expose **OpenAI `/v1/chat/completions`** AND **Anthropic Claude Code `/v1/messages` + `/v1/messages/count_tokens`** directly on `:8000`:

### 1. Claude Code (Direct Native `/v1/messages` — Zero Proxy Required!)
```bash
# Direct to Muse-Glimmer-1.5-30B (1M context):
export ANTHROPIC_BASE_URL="http://<THOR_IP>:8000"
export ANTHROPIC_AUTH_TOKEN="pico-thor"
export ANTHROPIC_MODEL="muse-glimmer-1.5-30b"
export ANTHROPIC_SMALL_FAST_MODEL="muse-glimmer-1.5-30b"
claude

# Or direct to Qwen4-35B-A3B (262K + Vision): set ANTHROPIC_MODEL="qwen4-35b-a3b"
```

### 2. OpenAI Codex CLI (`~/.codex/config.toml`)
```toml
model = "muse-glimmer-1.5-30b" # or "qwen4-35b-a3b"
model_provider = "pico-thor"
model_reasoning_effort = "low" # "low" | "medium" | "high" | "xhigh"

[model_providers.pico-thor]
name = "pico-thor"
base_url = "http://<THOR_IP>:8000/v1"
env_key = "PICO_API_KEY"
wire_api = "chat"
```

### 3. Pi Coding Agent (`~/.pi/agent/models.json`)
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

### 4. Cursor / Cline / Roo Code / OpenCode & Per-Request Abliteration API
- **Cursor / Cline / Roo Code**: Select `OpenAI Compatible`, Base URL `http://<THOR_IP>:8000/v1`, Model ID `muse-glimmer-1.5-30b` (or `qwen4-35b-a3b`).
- **Dynamic Per-Request Abliteration (`pico-muse`, Zero CUDA Graph Recapture)**: Pass `"ablate": false` on any single JSON request to revert to 100% stock Meta weights, or `"ablate": true` / `"ablate_alpha": 1.0` for `OpenUncensored` 52L pre-postnorm abliteration.

---

## Engine 2: `Muse-Glimmer-1.5-30B-NVFP4` Architecture & Thor `sm_110a` Benchmarks

`pico-muse` (`muse/`) is a custom `sm_110a` PTX engine purpose-built for Meta's 30B Dense `Muse-Glimmer-1.5-30B-NVFP4` (`52L`, `hidden=5120`, `inter=17408`, GQA `32Q/2KV × head_dim=256`, `39` SWA-2048 + `13` Full GQA layers, `o200k` 201K vocab) + `5L DFlash-2` assistant, compiled with **`0 bytes spill stores/loads` across every kernel**:

1. **`1M (1,048,576)` 100% Lossless BF16 KV Pool + `8.79 GiB` Memoized BF16 Prefill Cache**: Fits a true **`1M`-token 100% BF16 KV pool in `13.19 GiB`** alongside an `8.79 GiB` memoized BF16 prefill weight cache (`41.10 / 48.57 GiB` used, `7.5 GiB` free). `Wave-5b` `o_proj` hits **`109.05 TFLOPS` (`99.44%` of silicon BF16 peak)** and `mlp_down` hits **`381.8 TFLOPS` (`87.0%` of NVFP4 peak)** (`+60% ~ +82.5%` cold prefill speedup).
2. **`0-Bit Pairwise-DDTree + Online Suffix Automaton (SAM)` + Dynamic `B=16/32/48` CUDA Graphs**: `11 µs` GPU transition matrix (`df_pw=10.99ms`, `tree16=64.85ms`, **100% bit-exact** greedy parity vs `M=1`). Live `158K`-context multi-turn coding-agent sessions achieve **`91.8%` KV cache hit rate** and **`132–165+ tok/s`** tool-call decode.
3. **LoRA-Free Zero-Weight-Edit `OpenUncensored` 52L Pre-PostNorm Orthogonal Abliteration**: Fuses `abliteration_edit.safetensors` (`rmean28_s1.0`, `2.64 MiB` VRAM, `99/100 → 5/100` refusals, `MMLU 87.7% → 87.7%`, `KL=0.017`) inline in registers before `post_attention_layernorm` & `post_feedforward_layernorm`.

### 1. `Muse-Glimmer-1.5-30B-NVFP4` Cold Prefill (`1K → 64K`, `7/7` Needles `HIT`)

| Context Scale | Prompt Tokens | Wave-4 Baseline | **Wave-5b Cold Prefill** | **w/ 52L Abliteration** | Speedup | Post-Prefill Decode | Needle |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`1K`** | `1,021 tok` | `2,010 tok/s` | **`3,668 tok/s`** (`278.4 ms`) | **`3,626 tok/s`** | **`+82.5%`** | **`165.19 tok/s`** | HIT |
| **`2K`** | `1,922 tok` | — | **`3,281 tok/s`** (`585.8 ms`) | **`3,215 tok/s`** | — | **`131.11 tok/s`** | HIT |
| **`4K`** | `3,642 tok` | `2,014 tok/s` | **`3,224 tok/s`** (`1,129.6 ms`) | **`3,195 tok/s`** | **`+60.1%`** | **`88.85 tok/s`** | HIT |
| **`8K`** | `7,082 tok` | — | **`3,267 tok/s`** (`2,168.0 ms`) | **`3,241 tok/s`** | — | **`96.66 tok/s`** | HIT |
| **`16K`** | `13,982 tok` | `1,858 tok/s` | **`3,060 tok/s`** (`4,569.6 ms`) | **`3,033 tok/s`** | **`+64.7%`** | **`83.88 tok/s`** | HIT |
| **`32K`** | `27,782 tok` | `1,615 tok/s` | **`2,730 tok/s`** (`10,176.4 ms`) | **`2,712 tok/s`** | **`+69.0%`** | **`79.71 tok/s`** | HIT |
| **`64K`** | `55,382 tok` | `1,847 tok/s` | **`2,207 tok/s`** (`25,090.2 ms`) | **`2,195 tok/s`** | **`+19.5%`** (`-4.9s`) | **`~58–77 tok/s`** (`@103K`) | HIT |

### 2. `Muse-Glimmer-1.5-30B-NVFP4` Decode & Agent Tool Streams (`100% BIT-EXACT` Greedy Parity)

| Workload (30B Dense · 14-SM Thor-U) | Bare `M=1` Decode | Linear `DFlash-2` | **`Pairwise-DDTree + SAM`** | Mean `AL` | Speedup vs `M=1` | Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Bare Bandwidth Floor / C++ Dijkstra** | `16.24 tok/s` (`96.2%` BW) | `54.7 tok/s` | **`62.45 tok/s`** | `4.98` | **`3.86×`** | **100% BIT-EXACT** |
| **Code Generation (Greedy `T=0` / `T=1.0`)** | `16.24 tok/s` | `42.5` / `50.0 tok/s` | **`53.33`** / **`63.30 tok/s`** | `4.39` / `5.33` | **`3.28×` / `3.90×`** | **100% BIT-EXACT** |
| **Technical Prose Analysis (Greedy `T=0`)** | `16.24 tok/s` | `32.0 tok/s` | **`38.17 tok/s`** | `3.12` | **`2.35×`** | **100% BIT-EXACT** |
| **Structured JSON Schema (Greedy `T=0`)** | `16.24 tok/s` | `91.2 tok/s` | **`111.45 tok/s`** | `9.38` | **`6.86×`** | **100% BIT-EXACT** |
| **Deep Reasoning (`reasoning_effort="high"`)** | `16.24 tok/s` | `65.8 tok/s` | **`79.63 tok/s`** | `6.64` | **`4.90×`** | **100% BIT-EXACT** |
| **Agent Parallel Tool Streams (Claude / Codex / Pi)** | `16.24 tok/s` | — | **`135.6 – 162.4 tok/s`** | **`11.0 – 12.7`** | **`8.3× – 10.0×`** | **HTTP 200 E2E** |

---

## Engine 1: `Qwen4-35B-A3B-NVFP4` Built-in GPU Console & Thor Benchmarks

When running `pico-qwen4`, open `http://<thor-ip>:8000/` directly in your browser (served on the same port as the API, zero extra processes, EN/ZH switcher, full responsive layout):

![pico-thor Web Dashboard](assets/ui-dashboard-en.png)

<table>
  <tr>
    <td width="50%">
      <img src="assets/ui-benchmark.png" alt="Built-in Benchmark Tab" />
      <p align="center"><b>Built-in Benchmark (shortcut <code>B</code>)</b>: Run Decode concurrency sweeps (<code>×1</code>–<code>×16</code>, 4 thinking effort levels) and cold Prefill sweeps (<code>4K</code>–<code>256K</code>) right in the browser</p>
    </td>
    <td width="50%">
      <img src="assets/ui-monitor.png" alt="Request Monitor (/api-monitor)" />
      <p align="center"><b>Request Inspector (<code>/api-monitor</code>)</b>: Inspect live prompts, reasoning traces, tool calls, answers, and per-request latency</p>
    </td>
  </tr>
</table>

### 1. `Qwen4-35B-A3B` Zero-Loss Drafter Stack (`DFlash2-Agent` + P1–P3)

| Warmed Thor `6×262K` Workload | Legacy `RadixArk` | **`DFlash2-Agent` + P1–P3** | Gain |
| --- | ---: | ---: | ---: |
| **Solo Agent Turn / Tool Call (wall)** | `72.8` / `95.2 tok/s` | **`156.6`** / **`213.9 tok/s`** | **`+115.1%`** / **`+124.7%`** |
| **Solo Code Edit (dec / wall)** | `287.3` / `226.0 tok/s` | **`417.9`** / **`329.3 tok/s`** | **`+45.5%`** |
| **Solo Prose / ZH / ZH-Think / JSON** | `108.8` / `139.9` / `101.0` / `200.1` | **`153.6`** / **`158.8`** / **`149.3`** / **`231.8 tok/s`** | **`+13.5% ~ +47.8%`** |
| **Solo Stochastic `T=1.0` (Agent / Edit / Prose)** | `96.6` / `165.3` / `101.2` | **`111.4`** / **`214.6`** / **`107.9 tok/s`** | **`+6.6% ~ +29.8%`** |
| **6× Batch (Agent wall / Code / Prose / JSON)** | `271.3` / `317.2` / `334.2` / `636.5` | **`561.2`** / **`360.4`** / **`359.3`** / **`675.4 tok/s`** | **`+6.1% ~ +106.9%`** |

### 2. `Qwen4-35B-A3B` High Concurrency, Multimodal Vision & `24K → 256K` Cold Prefill

![pico-thor benchmark overview](assets/benchmarks-en.png)

| Workload (`6×262K` + FP8 DFlash2 + DDTree + 27L BF16 ViT) | No-Think (`t=0`) | Thinking (`t=0`) | Production (`temp=1.0`) |
| --- | ---: | ---: | ---: |
| **Solo Code / Prose / JSON** | **`175.8`** / **`92.6`** / **`199.4`** `tok/s` | **`158.8`** / **`104.2`** / **`237.1`** `tok/s` | **`160.6`** / **`90.6`** / **`229.3`** `tok/s` |
| **2× / 4× / 6× Concurrent Code Aggregate** | **`242.7`** / **`336.7`** / **`414.7`** `tok/s` | — / **`252.9`** / **`315.7`** `tok/s` | 4× **`253.7`** / 6× **`313.0`** `tok/s` |
| **4 / 6 Multi-Turn Pi Agents** (`26K` ctx + 6 tools, `99.76%` hit) | **`397.4`** (`97.7`/slot) / **`489.5`** (`81.3`/slot) | TTFT **`0.15s / 0.17s`** | 6× `T=1.0` **`429.6`** · `100%` tools |
| **`2 × 146K` Concurrent Decode (Code / Essay)** | **`203.3 agg`** (`87.8 + 115.5`) / **`106.1 agg`** | Cold load **`8,505 tok/s` (`17.2s`)** | Over 200+ tok/s at 2×146K |
| **Native Vision (`banner.png` / `benchmarks.png`)** | TTFT **`2.69s`** / **`12.66s`** | Decode **`200.9`** / **`153.5 tok/s`** | BF16 27L ViT (`852 MiB`) |
| **Cold Prefill `24K / 34K / 136K / 205K / 256K` (10/10 Needles)** | **`8,966 / 8,865 / 8,488 / 8,297 / 8,089 tok/s`** | `256K` TTFT **`32.16 s`** | `256K` Decode **`109.3 tok/s`** |

---

## Technical Deep Dives (Expandable)

<details>
<summary><b>⚙️ Thor HugePages Unified-Memory Tiers (Qwen4 1×–8×262K & Muse 1×1M)</b></summary>

| Engine & Tier | Slots × Context | `vm.nr_hugepages` | GPU Carveout | Engine VRAM | GPU Free | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Qwen4 Single User** | `1 × 262K` | `16384` | `32.00 GiB` | `~27.5 GiB` | `~4.5 GiB` | `2 Tip + 4 Anchor` |
| **Qwen4 Sweet Spot (Default)** | **`4 × 262K`** | **`21760`** | **`42.50 GiB`** | `~36.9 GiB` | **`~5.6 GiB`** | Best balance of solo speed & host RAM |
| **Qwen4 Multi-Agent** | **`6 × 262K`** | **`24576`** | **`48.00 GiB`** | **`42.56 GiB`** | **`5.44 GiB`** | Optional `--kv-ram-cache-gb 3.0` L2 RAM cache |
| **Qwen4 Max Concurrency** | `8 × 262K` | `24576` | `48.00 GiB` | `47.41 GiB` | `0.59 GiB` | `2.1M` total KV pool |
| **Muse Full `1M` (Default)** | **`1 × 1M (1,048,576)`** | **`24870`** | **`48.57 GiB`** | **`41.10 GiB`** | **`7.48 GiB`** | **100% BF16 KV (`13.19G`)** + `8.79G` BF16 prefill cache |
| **Muse Compact** | `1 × 262K` | `18432` | `36.00 GiB` | `31.30 GiB` | `4.70 GiB` | 100% BF16 KV (`3.39G`) + `8.79G` BF16 prefill cache |

</details>

<details>
<summary><b>📁 Repository Layout (Dual-Engine Single Repo)</b></summary>

```text
pico-thor/
├── DEPLOY_AGENT.md            # Zero-compile fresh-Thor deployment, hot-switch & client config playbook (Qwen4 & Muse)
├── Makefile                   # sm_110a dual-target build ('make' builds build/pico-qwen4 & build/pico-muse)
├── serve-qwen4.sh             # Turnkey launcher for Qwen4-35B-A3B
├── serve-muse.sh              # Turnkey launcher for Muse-Glimmer-1.5-30B 1M ctx
├── install_service.sh         # Dual-engine systemd installer (--qwen4 / --muse, mutual-exclusion safe)
├── ensure_hugepages.sh        # DRIVE OS HugePages & partition-cleaner guard script
├── src/                       # Engine 1: Qwen4-35B-A3B-NVFP4 + DFlash2-Agent + 27L ViT + HTTP/WebUI
├── muse/                      # Engine 2: Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 + 1M BF16 KV + Dual APIs
├── web/                       # Built-in zero-build GPU dashboard, /api-monitor & benchmark UI
├── scripts/                   # setup_cuda13_thor.sh (v0.11.0 zero-compile dual-binary installer) & thor_bench.py
└── tests/                     # test_antiloop / test_spec_tree / test_muse (22.79M ASan+UBSan checks) / test_sglang_api.py
```

</details>

---

## Acknowledgements & License

- Built on the pure-CUDA, zero-framework philosophy of [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4). Thanks to [`RadixArk`](https://huggingface.co/RadixArk), [`dari-ai`](https://huggingface.co/dari-ai), [`meta-models`](https://huggingface.co/meta-models), and [`OpenUncensored`](https://huggingface.co/OpenUncensored) for open weights.
- Built-in Web UI adapted from MIT-licensed [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and inspired by [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash); see [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES).
- License: [MIT](LICENSE)
