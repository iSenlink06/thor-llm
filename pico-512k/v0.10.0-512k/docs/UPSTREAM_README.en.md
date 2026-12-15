![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <a href="README.md">简体中文</a> ·
  <b>English</b> ·
  <a href="DEPLOY_AGENT.md">Autonomous Agent Deploy Playbook</a> ·
  <a href="https://github.com/tu95/pico-thor-qwen4/releases">Releases</a>
</p>

# pico-thor-qwen4

A scratch-built pure CUDA C++20 / PTX single-binary inference engine and production HTTP server for **NVIDIA DRIVE Thor** (Blackwell `sm_110a`). **Zero PyTorch, zero Python runtime dependencies** — loads raw Hugging Face Safetensors directly to run **`Qwen4-35B-A3B-NVFP4` + `DFlash2 + Pairwise-DDTree` + native BF16 27L Vision Encoder**.

Strictly enforces **zero precision loss beyond NVFP4** (exact BF16 sparse indexer, FP32 accumulation, 100% bit-exact greedy parity), with built-in OpenAI / Anthropic / SGLang APIs, live GPU dashboard, and an in-browser benchmark suite.

| Cold Prefill (`24K → 256K`) | Solo / 6-Slot Decode (`v0.10.0`) | Multi-Agent Concurrency (`v0.10.0`) | Pure C++20 Single Binary |
| :---: | :---: | :---: | :---: |
| **`8,925 → 8,133 tok/s`**<br>256K in `32.16s` · 10/10 needles | **`417.9 tok/s`** solo edit · **`231.8`** JSON<br>**`153.6`** prose · **`675.4 tok/s`** 6× JSON | **`561.2 tok/s`** 6× Agent (`+107%`)<br>**`213.9 tok/s`** solo tool call (`+125%`) | **CUDA 13.5.1 · Zero Python**<br>DFlash2-Agent + Server-Side Bench |

---

## Built-in GPU Console & One-Click Benchmark

Open `http://<thor-ip>:8000/` directly in your browser (served on the same port as the API, zero extra processes, EN/ZH switcher, full responsive layout):

![pico-thor-qwen4 Web Dashboard](assets/ui-dashboard-en.png)

<table>
  <tr>
    <td width="50%">
      <img src="assets/ui-benchmark.png" alt="Built-in Benchmark Tab" />
      <p align="center"><b>Built-in Benchmark (shortcut <code>B</code>)</b>: Run Decode concurrency sweeps (<code>×1</code>–<code>×16</code>) and cold Prefill sweeps (<code>4K</code>–<code>256K</code>) right in the browser</p>
    </td>
    <td width="50%">
      <img src="assets/ui-monitor.png" alt="Request Monitor (/api-monitor)" />
      <p align="center"><b>Request Inspector (<code>/api-monitor</code>)</b>: Inspect live prompts, reasoning traces, tool calls, answers, and per-request latency</p>
    </td>
  </tr>
</table>

- **Live Dashboard (`/`)**: Real-time Decode/Prefill tok/s with 60s sparklines, unified GPU memory breakdown (weights / KV / workspace / free), all-slot KV usage & prefix hit rate, and live logs.
- **One-Click Benchmark (`B`)**: 16 distinct coding tasks to prevent cache cheating, reporting aggregate & per-stream tok/s, TTFT, and DFlash2 acceptance length (AL).
- **Zero-Dependency APIs**: OpenAI (Chat / Completions / Responses), Anthropic (Messages / `count_tokens`), SGLang ops endpoints, and Prometheus `/metrics`.

---

## Quick Start

### One-Sentence Autonomous Agent Deploy

Paste this into **Claude Code / Codex / OpenClaw / Cursor** on any NVIDIA DRIVE Thor (including stock CUDA 12.x units) to automatically follow [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md):

```text
Follow https://raw.githubusercontent.com/tu95/pico-thor-qwen4/main/DEPLOY_AGENT.md strictly to deploy and verify pico-thor-qwen4 on this NVIDIA DRIVE Thor: install the self-contained user-space CUDA 13 + cuBLAS 13.11 runtime (no OS flash, zero Python runtime deps), configure the 4×262K sweet-spot tier by default (or 6×262K / 8×262K if I specify), verify http://<host>:8000/ and /api-monitor, and report the endpoints and measured speeds.
```

### Manual 3-Step Setup

```bash
# 1. Clone + install self-contained CUDA 13.5.1 compat / cuBLAS 13.11 runtime + prebuilt v0.10.0 binary (zero compile)
git clone https://github.com/tu95/pico-thor-qwen4.git && cd pico-thor-qwen4
./scripts/setup_cuda13_thor.sh
# (Optional: pass --with-toolkit && make -j$(nproc) to rebuild from source)

# 2. Download raw HF Safetensors weights (zero conversion)
mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
huggingface-cli download dari-ai/Qwen4-35B-A3B-DFlash2-Agent --local-dir models/Qwen4-35B-A3B-DFlash2-Agent

# 3. Verify lossless kernels + configure HugePages + install systemd service (default 4×262K sweet spot)
./build/pico-qwen4 --test-kernels
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-DFlash2-Agent" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 ./install_service.sh
```

> **Optional L2 GPU-RAM Prefix Cache (OFF by default, zero disk wear, zero host RAM cost)**: Under `6×262K` multi-agent churn, opt in via `--kv-ram-cache-gb 3.0` (`PICO_KV_RAM_CACHE_GB=3.0`) using spare GPU carveout only. Uses a fixed 16 MiB GPU block pool (0% fragmentation, 0 disk writes), boosting 10-session/6-slot Round-2 hit rate from `0% → 96.4%` and cutting TTFT from `2,859ms → 242.9ms` (**`11.8×`**).

```bash
# OpenAI API or Claude Code directly
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a C++20 LRU cache."}],"max_tokens":512,"stream":true}'

export ANTHROPIC_BASE_URL="http://127.0.0.1:8000" ANTHROPIC_API_KEY="local-thor" ANTHROPIC_MODEL="qwen4-35b-a3b"
claude
```

---

## `v0.10.0` Zero-Loss Drafter Stack & Server-Side Pi Agent Benchmark

Strictly maintaining **zero target-model precision loss beyond NVFP4** (`0 B` extra VRAM, 100% full-248K bit-exact target verification), `v0.10.0` integrates 4 drafter-side optimizations, updates the default drafter to **[`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent)** (Apache-2.0, drop-in 80-tensor replacement for `RadixArk/Qwen4-35B-A3B-Dflash2`), and adds a **server-side single-SSE Pi Agent multi-session benchmark** (bypassing browser 6-connection HTTP/1.1 limits for `×1`–`×8` bursts with live prefill & prefix-cache telemetry):

1. **P0 — `DFlash2-Agent` v3 Drafter**: Wins 3-way warmed A/B across every workload (`+101% ~ +112%` solo agent/tool-call speedup with zero code changes).
2. **P1 — Zero-Extra-VRAM 5-Tier Dynamic Draft Vocab + Solo `M=7` Fused Zero-DRAM Top-16** (`PICO_DF2_VOCAB=2` ON by default): Dynamically slices the shared FP8 `lm_head` across `65K / 91K-ZH / 96K / 148K / 248K` tiers based on the last 64 tokens (`-1.02 ms/step`).
3. **P2 — Online Suffix Automaton Fused into `Pairwise-DDTree` (Depth 15 / `N=16`)** (`PICO_SUFFIX_LOOKUP=1` ON by default): 64K-window CPU suffix automaton + Empirical-Bayes prior fused into DDTree with 16-token GDN commit & 4-group QSA tree indexing, breaking past the 7-draft ceiling (`code_edit 417.9 tok/s`).
4. **P3 — Hardware-Calibrated Per-Step Dynamic Tree Width** (`PICO_SPEC_TREE_DYN=1` ON by default): Maximizes `E[tokens(N)] / thor_ddtree_round_cost_ms(B, N)` per step using exact `node_prob` calibrated to live Thor `sm_110a` `M>8` / `M>32` cliffs.

| Warmed Thor `6×262K` Workload | Legacy `RadixArk` | **`DFlash2-Agent` + P1–P3** | Gain |
| --- | ---: | ---: | ---: |
| **Solo Agent Turn / Tool Call (wall)** | `72.8` / `95.2 tok/s` | **`156.6`** / **`213.9 tok/s`** | **`+115.1%`** / **`+124.7%`** |
| **Solo Code Edit (dec / wall)** | `287.3` / `226.0 tok/s` | **`417.9`** / **`329.3 tok/s`** | **`+45.5%`** |
| **Solo Prose / ZH / ZH-Think / JSON** | `108.8` / `139.9` / `101.0` / `200.1` | **`153.6`** / **`158.8`** / **`149.3`** / **`231.8 tok/s`** | **`+13.5% ~ +47.8%`** |
| **Solo Stochastic `T=1.0` (Agent / Edit / Prose)** | `96.6` / `165.3` / `101.2` | **`111.4`** / **`214.6`** / **`107.9 tok/s`** | **`+6.6% ~ +29.8%`** |
| **6× Batch (Agent wall / Code / Prose / JSON)** | `271.3` / `317.2` / `334.2` / `636.5` | **`561.2`** / **`360.4`** / **`359.3`** / **`675.4 tok/s`** | **`+6.1% ~ +106.9%`** |

---

## `v0.9.0` Benchmarks (NVIDIA DRIVE Thor · `6 × 262K` · CUDA 13.5.1 · 100% Lossless)

![pico-thor-qwen4 benchmark overview](assets/benchmarks-en.png)

### 1. `v0.9.0` High-Concurrency Zero-Loss Kernel Overhaul & Full Agent Protocol Coverage (`6×262K`)

Strictly maintaining **zero precision loss beyond NVFP4**, `v0.9.0` upgrades to **user-space CUDA 13.5.1 (`libcuda 620.81` + `cuBLAS 13.11.0.59`)** and rebuilds the 4–6-way speculative verify hot path: **persistent 56-CTA `N_TILE=128` FP8 LM Head (fused Argmax / Top-16 / Top-32)**, **zero-SplitK SMEM-`X_f16` `N_TILE=64` coalesced FP8 kernels (Dense / GDN QKVZAB / HC4 Down+UpMix)**, **zero-shuffle zero-bank-conflict full-FP32 fused WY-8 GDN**, **exact 1.0-wave `SPLITS=7` QSA/DFlash2 attention**, and **recalibrated adaptive Pairwise-DDTree (unlocking 6× `N=8` and lowering fallback cutoff to `1.85`)** — cutting `B=6 VER8+DF8` step latency from `74.33 ms → 50.10 ms` (**`-32.6%` / `+48.4%` faster**) alongside full **Claude Code / Codex CLI / Pi / OpenCode** protocol support:

| Live HTTP High-Concurrency Workload (Thor `6×262K` + L2 3 GiB) | `v0.8.0` Baseline | **`v0.9.0-cpp`** | Gain |
| --- | ---: | ---: | ---: |
| **6-Way Multi-Turn Pi Agents** (`26K` ctx + 6 tools, `99.76%` hit) | `296.3 tok/s` (`49.1`/slot · TTFT `0.42s`) | **`489.5 tok/s` (`81.3`/slot · wall `461.9` · TTFT `0.17s`)** | **`+65.2%`** · TTFT **`2.47×`** |
| **6-Way Multi-Turn Pi Agents (Prod `T=1.0`)** | — | **`429.6 tok/s` (`70.0`/slot · TTFT `0.19s`)** | `429+ tok/s` at `T=1.0` |
| **4-Way Multi-Turn Pi Agents** (`26K` ctx + 6 tools) | `282.3 tok/s` (`69.9`/slot · TTFT `0.33s`) | **`397.4 tok/s` (`97.7`/slot · TTFT `0.15s`)** | **`+40.8%`** · TTFT **`2.20×`** |
| **6-Way Concurrent Code** (No-Think / Think / `T=1.0`) | `286.5` / `238.9` / — `tok/s` | **`414.7`** / **`315.7`** / **`313.0 tok/s`** | **`+44.7%`** / **`+32.1%`** |
| **4-Way Concurrent Code** (No-Think / Think / `T=1.0`) | `280.6` / `217.3` / `212.4 tok/s` | **`336.7`** / **`252.9`** / **`253.7 tok/s`** | **`+20.0%`** / **`+16.4%`** / **`+19.4%`** |
| **4× / 6× Structured JSON** (No-Think · `T=1.0`) | 4× `311.1 tok/s` (`T=1.0`) | **4× `555.1`** / **6× `665.0`** (`T=1.0` **`639.1`**) | **`665 tok/s`** at 6× |
| **6-Way Concurrent Prose** (No-Think / `T=1.0`) | `192–222 tok/s` | **`279.7`** / **`262.4 tok/s`** (`46.6`/slot) | **`+26%–45%`** |
| **Built-in `/api/bench` 4K Code (`x1 / x2 / x4 / x6`)** | `x1=231.9 / x2=345.7 tok/s` | **`261.8` / `344.4` / `447.0` / `551.3 tok/s`** (`AL=6.12`) | **`551.3 tok/s`** at 6× |

### 2. Solo Decode, Mixed Concurrency, `2 × 146K` & Multimodal Vision

| Workload (`6×262K` + FP8 DFlash2 + DDTree + 26L LoRA + 27L BF16 ViT) | No-Think (`t=0`) | Thinking (`t=0`) | Production (`temp=1.0`) |
| --- | ---: | ---: | ---: |
| **Solo Code / Prose / JSON** | **`175.8`** / **`92.6`** / **`199.4`** `tok/s` | **`158.8`** / **`104.2`** / **`237.1`** `tok/s` | **`160.6`** / **`90.6`** / **`229.3`** `tok/s` |
| **2× / 4× / 6× Concurrent Code Aggregate** | **`242.7`** / **`336.7`** / **`414.7`** `tok/s` | — / **`252.9`** / **`315.7`** `tok/s` | 4× **`253.7`** / 6× **`313.0`** `tok/s` |
| **4 / 6 Multi-Turn Pi Agents** (`26K` ctx + 6 tools, `99.76%` hit) | **`397.4`** (`97.7`/slot) / **`489.5`** (`81.3`/slot) | TTFT **`0.15s / 0.17s`** | 6× `T=1.0` **`429.6`** · `100%` tools |
| **`2 × 146K` Concurrent Decode (Code / Essay)** | **`203.3 agg`** (`87.8 + 115.5`) / **`106.1 agg`** | Cold load **`8,505 tok/s` (`17.2s`)** | Over 200+ tok/s at 2×146K |
| **Native Vision (`banner.png` / `benchmarks.png`)** | TTFT **`2.69s`** / **`12.66s`** | Decode **`200.9`** / **`153.5 tok/s`** | BF16 27L ViT (`852 MiB`) |
| **Multi-Agent Mixed Burst & 10-Sess/6-Slot Churn (`L2=3.0G`)** | 4×Tool+2×Dec **`1.684s` (`2.42×`)** | 10-session **`96.4%` hit** | TTFT **`2,859 → 242.9ms` (`11.8×`)** |

### 3. Full-Context Cold Prefill (`24K → 256K`) & Long-Context Decode (10/10 Needles)

| Context | Prompt | Cold Prefill (No-Think / Think) | Cold TTFT | Long-Ctx Decode (No-Think / Think) | Needles |
| --- | ---: | ---: | ---: | ---: | :---: |
| **`24K`** | `23,524 tok` | **`8,966.1`** / **`8,899.8 tok/s`** | **`2.62 s`** | **`87.6`** / **`107.9 tok/s`** | 2/2 PASS |
| **`34K`** | `34,037 tok` | **`8,865.1`** / **`8,760.3 tok/s`** | **`3.84 s`** | **`94.1`** / **`102.5 tok/s`** | 2/2 PASS |
| **`136K`** | `138,865 tok` | **`8,488.1`** / **`8,408.6 tok/s`** | **`16.36 s`** | **`96.7`** / **`99.5 tok/s`** | 2/2 PASS |
| **`205K`** | `208,799 tok` | **`8,297.2`** / **`8,183.5 tok/s`** | **`25.17 s`** | **`104.0`** / **`92.6 tok/s`** | 2/2 PASS |
| **`256K`** | `260,191 tok` | **`8,089.4`** / **`8,003.2 tok/s`** | **`32.16 s`** | **`109.3`** / **`96.0 tok/s`** | 2/2 PASS |

*20.9K multi-turn prefix cache TTFT: **`2.430s → 0.086s` (`28.2×`)**.*

### 4. Quality & Zero-Loss Verification

| Check | Verified Result |
| --- | --- |
| **OpenAI HumanEval (164)** & **GSM8K (100)** | **`93.90% Pass@1`** (`154/164`) · **`97.0% EM`** (`97/100`) |
| **Kernel & Parity Tests** (`--test-kernels` / `parity` / `batch4` / `mixed-agent`) | **79/79 kernels PASS** · 100% bit-exact solo, 4-way & BF16 16/16 varlen packed (`0.000000`) |
| **Prefix & L2 RAM Cache** (`--test-prefix-cache` 32K) | **10/10 PASS** (incl. `2+2` ChatML sticky & L2-RAM `3.0 GiB` round-trip **`max_logit_diff = 0.000000`**) |
| **Anti-Loop Guardrails** (`test_antiloop` + 3,440 live agent turns) | **38/38 ASan/UBSan PASS** · `7/7` paraphrased loop kills · **`0/3,433` false positives** |
| **API & Web UI Regression** (`tests/test_sglang_api.py` + Agent protocols) | **13/13 API PASS** (Claude Code / Codex / Pi / OpenCode + `/api/bench`) + Web UI zero errors |

---

## Technical Deep Dives (Expandable)

<details>
<summary><b>⚙️ Thor HugePages Memory Tiers (1× / 4× / 6× / 8× 262K) & Optional L2 RAM Cache</b></summary>

On DRIVE OS RT kernels (`58.68 GiB` usable unified RAM, `2 MiB` pages), reserve GPU memory via `vm.nr_hugepages` before startup:

| Tier | Slots × Context | `vm.nr_hugepages` | GPU Carveout | Checkpoints / Slot | Engine VRAM (w/ Vision) | GPU Free | `PICO_PLE_CACHE_MB` |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| Single User | `1 × 262K` | `16384` | `32.0 GiB` | `2 Tip + 4 Anchor` | `~27.5 GiB` | `~4.5 GiB` | `2048` |
| **Sweet Spot (Default)** | **`4 × 262K`** | **`21760`** | **`42.5 GiB`** | `2 Tip + 4 Anchor` | `~36.9 GiB` | **`~5.6 GiB`** | `2048` |
| **Multi-Agent** | **`6 × 262K`** | **`24576`** | **`48.0 GiB`** | **`2 Tip + 2 Anchor`** | **`42.56 GiB`** (`+L2 3G`: `45.56`) | **`5.44 GiB`** (`+L2`: `2.44`) | `1024` |
| Max Concurrency | `8 × 262K` | `24576` | `48.0 GiB` | `1 Tip + 1 Anchor` | `47.41 GiB` | `0.59 GiB` | `1024` |

- **Optional L2 Compact GPU-RAM Prefix Cache**: Enable with `--kv-ram-cache-gb <N>` (`PICO_KV_RAM_CACHE_GB=<N>`, default `0`/OFF). Allocates a fixed `16 MiB` GPU block pool for evicted conversations with **zero disk writes, zero fragmentation, and bit-exact (`0.000000`) restore**.

</details>

<details>
<summary><b>📊 Hardware Roofline Efficiency & Kernel Architecture</b></summary>

Measured on **NVIDIA DRIVE Thor-U (`14 SMs @ 1.53 GHz`, `24 MiB L2`, `228 KiB SMEM/SM`, `512 TMEM cols`, `266.0 GB/s` sustained LPDDR5X read, dense TC BF16 `175.5` / FP8 `351.0` / NVFP4 `701.9 TFLOPS`)**:

| Module / Phase | Measured Latency / Speed | Roofline Efficiency | Key Techniques |
| --- | ---: | ---: | --- |
| **LM Head (FP8 `248K×2K`)** | `1.94 ms` (`262.4 GB/s`) | **`98.5%`** | 256-bit `v8` vectorized GEMV + 28-CTA parallel argmax |
| **Pure Decode `B=1 / B=4 / B=8` (CUDA Graph)** | `12.88 / 18.08 / 23.29 ms` | **`90.6% / 97.7% / ~96%`** | 0-ULP GDN `M=4` deferred writeback + single-wave HC4 + S1 MMA 336-CTA MoE |
| **Speculative Tree (`DFlash2 + Pairwise-DDTree`)** | `176.2` solo · `280.6` 4× · `296.3` 6× | Breaks BW wall | 15 µs GPU Best-First Pairwise tree + `wy8`-tree GDN/QSA verify & commit |
| **Long-Ctx Sparse Indexer (`QSA10`, 131K × `B=4`)** | 10L Score `1.78ms` + Top-512 `1.83ms` | **`1.80×`** Top-512 speedup | 256-bit `v8` + SMEM Q cache + 12-bit 2-pass SMEM-compact exact Top-512 (PDL) |
| **Prefill Wave-6 (`20K` chunks, `24K → 256K`)** | Raw engine `9,539 → 8,713 tok/s` | MoE `73%` / HC4 `79%` | Mode 9 Hybrid `cuBLAS 13.11` Grouped NVFP4 + 18 MiB L2 persistence + 20K pool |
| **Native Multimodal Vision (27L BF16 ViT)** | `851.8 MiB` VRAM, `6.6–7.1×` TC attn | 100% lossless BF16 | Pure C++ decode / EXIF / Keys bicubic resize / 3D interleaved M-RoPE |

</details>

<details>
<summary><b>📁 Repository Layout</b></summary>

```text
pico-thor-qwen4/
├── assets/                    # Banner, benchmark overview charts & live Web UI screenshots
├── DEPLOY_AGENT.md            # Autonomous Coding Agent deployment playbook
├── Makefile                   # sm_110a build (auto-detects ./cuda13/ and embeds $ORIGIN RPATH)
├── src/
│   ├── common.cuh             # Model constants, sm_110a PTX & Blackwell PDL helpers
│   ├── safetensors.{hpp,cpp}  # Direct HF safetensors loader + O_DIRECT 2-way PLE cache
│   ├── weights.{cuh,cu}       # Async weight loader, FP8/NVFP4 packing & orthogonal LoRA
│   ├── kv_l2_cache.{cuh,cu}   # Optional zero-disk-wear 16 MiB fixed-block GPU-RAM prefix cache
│   ├── engine.{cuh,cu}        # CUDA Graphs, DDTree, cross-slot prefix cache, batching & tests
│   ├── main.cu                # CLI, --profile, self-tests & --serve-http entry point
│   ├── http/                  # Native C++20 BPE tokenizer, vision prep, HTTP/SSE & /metrics
│   └── kernels/               # dense / hc4 / ple / gdn / qsa / moe_nvfp4 / dflash2 / vision
├── web/                       # Zero-build GPU dashboard, /api-monitor & built-in benchmark UI
├── scripts/                   # setup_cuda13_thor.sh & thor_bench.py
└── tests/                     # test_cpp_tokenizer.cpp & 11-test API suite test_sglang_api.py
```

</details>

---

## Roadmap

- [x] **DFlash2 + Pairwise-DDTree compact tree verification** (Issue `#3`): Enabled by default in `v0.7.0`, lossless speedups across solo and concurrent workloads.
- [x] **Evaluate [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)**: Fully implemented & benchmarked; on Thor's `266 GB/s` LPDDR5X, 2 sequential BF16 draft passes + 2× LM Head overhead (`+4.9 ms/step`, `+2.3 GiB` VRAM) leaves `DFlash2 + Pairwise-DDTree` decisively faster end-to-end.
- [ ] **Evaluate [`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)**: Assess latent-space recurrent reasoning quality vs latency tradeoff.

## Acknowledgements & License

- Built on the pure-CUDA, zero-framework philosophy of [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4). Thanks to [`RadixArk`](https://huggingface.co/RadixArk) and [`OpenUncensored`](https://huggingface.co/OpenUncensored) for open weights.
- Built-in Web UI adapted from MIT-licensed [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and inspired by [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash); see [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES).
- License: [MIT](LICENSE)
