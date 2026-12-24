# thor-pico-qwen4 Production Deployment Line (NVIDIA DRIVE Thor, Pure CUDA C++)

> 📌 **This repo is the pico-qwen production deployment line (active, continuously updated).**
> Current release line = **v0.12.0-opt (8×524K FP8 KV)** on the `pico-512k` branch —
> source code and prebuilt binaries live in
> [iSenlink06/pico-thor](https://github.com/iSenlink06/pico-thor) branch `release/v0.12.0-opt`
> and [Release `v0.12.0-opt`](https://github.com/iSenlink06/pico-thor/releases/tag/v0.12.0-opt);
> this branch retains the complete v0.9.0/v0.10.0/v0.11.0 packages and deployment records (for rollback).
> The early Qwen4-35B-A3B production line (llama.cpp / vLLM / TensorRT evaluations) is concluded,
> recorded in the `main` branch and
> [thor-cu13](https://github.com/iSenlink06/thor-cu13) (TensorRT Edge-LLM evaluation line + cu13 base, separate repo);
> historical data and methodology remain reference-worthy.
>
> **2026-12-24 increment (active)**: `v0.12.0-opt` — unified 64-token `PagedKvPool` + 128-token Radix prefix tree + Morris 8-bit LFU + 2 GiB L2 prefix cache; `Qwen4-35B-A3B-NVFP4` scales from `2×512K` to **`8×524K FP8 KV`**, measured **275–293 tok/s** at `C=8` full-slot concurrency (zero failures); adds `EqSpec` + `GlobalSpecMem` cross-request 4-gram cache, `POST /v1/nll` exact PPL endpoint, zero-writeback Argmax LM Head (saves 276 MiB VRAM), and compile-time `[0-spill]` gate.
> **2026-12-22 increment**: `v0.11.0-512k` — 2×512K + `max_tokens=32768`, upstream tu95/pico-thor v0.11.0 dual-engine stack (pico-qwen4 + pico-muse).
> **2026-12-16 increment**: `max_tokens` default `4096 → 32768` rebuild — the model is MoE (~3B active); under thinking mode `effort=high` (thinking budget 16384) the old default 4096 was exhausted by the thinking phase, capping output; default raised accordingly; only the default changed, no other logic touched. New binary sha256 `ff333f82…`.

---

> **In one sentence**: a **production-grade deployment repo** for **Qwen4-35B-A3B-NVFP4 + FP8 DFlash2 + native vision** on NVIDIA DRIVE Thor (sm_110a).
> Active form = upstream [`tu95/pico-thor`](https://github.com/tu95/pico-thor) **v0.12.0-opt single native C++20 binary**
> (HTTP/SSE + built-in Web UI, zero Python, engine-embedded 27L BF16 ViT, **no TensorRT dependency**) + CUDA 13.5.1 full-stack base, **8×524K context**.
> Historical forms (v0.11.0/v0.10.0/v0.9.0 512K line, v0.6.0 + CU13.5U1 4×262K, v0.2.1 three-process + custom TRT vision-worker multimodal extension) are kept in the historical section below.

---

## ★ Start Here

| What you want | Where to go |
|---|---|
| **Download prebuilt engine (v0.12.0-opt, active)** | **[Release `v0.12.0-opt`](https://github.com/iSenlink06/pico-thor/releases/tag/v0.12.0-opt)** (`pico-qwen4-v0.12.0-opt-sm110a` sha256 `429b530b…` + `pico-muse-v0.12.0-opt-sm110a` sha256 `86d244cd…` + upstream official comparison binaries `*.official` ×2) |
| **v0.12.0-opt full source** | [iSenlink06/pico-thor branch `release/v0.12.0-opt`](https://github.com/iSenlink06/pico-thor/tree/release/v0.12.0-opt) (includes `docs/benchmarks/` with all measured reports) |
| See v0.12.0-opt benchmarks & comparisons | [`docs/benchmarks/`](docs/benchmarks/) (PagedKvPool fusion report + lossless deployment comparison + 8×524K acceptance + Muse vs Qwen4 comprehensive benchmark + A100 170HX dual-concurrency evaluation) |
| Download prebuilt engine (v0.11.0-512k, previous gen) | [Release `v0.11.0-512k-cu1351-thor`](https://github.com/iSenlink06/thor-llm/releases/tag/v0.11.0-512k-cu1351-thor) (`pico-qwen4-v0.11.0-512k-sm110a`) |
| Download v0.10.0-512k full package (rollback baseline) | **[Release `v0.10.0-512k-cu1351-thor`](https://github.com/iSenlink06/thor-llm/releases/tag/v0.10.0-512k-cu1351-thor)** (`pico-v0100-512k-cu1351-engine-web-scripts.tar.gz`, contains `bin/pico-qwen4.512k` sha256 `ff333f82…`) |
| See v0.10.0-512k deployment & benchmarks | [`pico-512k/v0.10.0-512k/`](pico-512k/v0.10.0-512k/) (DEPLOY.md + BENCHMARKS_AND_L2_PIN_ANALYSIS.md + 512K patch diff + full source tar + `max_tokens=32768` rebuild record) |
| See how v0.9.0-512k was deployed (components/env vars/pitfalls) | [`DEPLOY-RECORD-PICO-V090-512K-CU1351-20261215.md`](DEPLOY-RECORD-PICO-V090-512K-CU1351-20261215.md) (includes 512K kernel patch 3-line diff and `PICO_HC4_L2_PIN=0` root cause) |
| Check what is not redistributed and where to get it | [`NOT-REDISTRIBUTED.md`](NOT-REDISTRIBUTED.md) |
| Learn about historical lines (v0.6.0 + CU13.5U1, v0.2.1 three-process multimodal extension) | [Historical lines](#historical-lines) |
| Upstream source & lineage | [Acknowledgements & upstream](#acknowledgements--upstream) |

---

## Active Form (v0.12.0-opt, 2026-12-24)

| Dimension | Active configuration |
|---|---|
| Engine | `pico-qwen4 v0.12.0-opt` single native C++20 binary (HTTP/SSE + built-in Web benchmark UI, zero Python; sha256 `429b530b…`, `[0-spill]` compile gate passed) |
| Vision | Engine-embedded 27L BF16 ViT (`ldd` shows zero nvinfer / TensorRT) |
| Speculation | **DFlash2-Agent** + `EqSpec` dynamic tree width + `GlobalSpecMem` cross-request 4-gram cache + P1–P3 system |
| KV management | **Unified 64-token `PagedKvPool`** (14.80 GiB / 1416K physical KV tokens) + 128-token Radix prefix tree + Morris 8-bit LFU + 2.00 GiB L2 Compact RAM prefix cache |
| CUDA base | CUDA 13.5.1 self-contained bundle: cudart 13.5.76 / cuBLAS(Lt) 13.11 / compat 620.81 |
| Concurrency | **8 slots × 524,288 ctx (8×524K FP8 KV)**, `:8080` |
| Required params | `PICO_MAX_SLOTS=8`, `PICO_MAX_CONTEXT=524288`, `PICO_KV_RAM_CACHE_GB=2`, `PICO_EQSPEC=1`, `PICO_DENSE_DTYPE=fp8`, `PICO_KV_DTYPE=fp8`, `PICO_HUGEPAGES=23552`, **`PICO_HC4_L2_PIN=0`** (default `5`'s 18 MiB Persisting L2 Cache conflicts with compat 620.81, halving Prefill by ~58–59%) |

### v0.12.0-opt Measured Data (2026-12-24, sm_110a · 46 GiB hugepages · GPU locked 1.53 GHz)

**Upgrade comparison (v0.10.0-512k 2×512K → v0.12.0-opt 8×524K)**:

| Tier | v0.10.0-512k (2×512K) | **v0.12.0-opt (active, 8×524K)** | Change |
|---|---|---|---|
| C=8 full-slot heterogeneous concurrency | Not supported (VRAM cap 2×512K) | **275.2–293.4 tok/s** (8/8 success, zero failures) | Capacity breakthrough |
| C=4 heterogeneous concurrency | 397.8–401.2 agg tok/s | **210.0–254.5 tok/s** (mixed heterogeneous scenarios) | EqSpec +2.9% |
| Multi-Agent 9.2K shared prefix 4-way | — | **254.0 tok/s**, TTFT 1149.3→117.9 ms (**9.7×**) | Radix prefix reuse |
| Cold Prefill 2K/24K/128K/256K | 8,144/8,757/8,169/7,832 tok/s | **4,068/3,601/3,491/3,393 tok/s** (`--profile` basis) | See note below |
| `POST /v1/nll` exact PPL | — | ppl=1.1920 (91 tokens Python quicksort, 379.4 ms) | New endpoint |
| VRAM usage | 2×512K full config | PagedKvPool 14.80 GiB + L2 2.00 GiB, GPU free 2.62/46.00 GiB | 8 slots without overflow |

> Basis note: the Prefill row uses different bases across generations (v0.10.0 = HTTP end-to-end cold Prefill, v0.12.0-opt = `--profile` kernel basis) — not directly comparable; concurrency rows are both HTTP end-to-end. Full data in [`docs/benchmarks/`](docs/benchmarks/).

**Correctness self-tests**: `--test-kernels` 40 sm_110a kernels all green; `--test-parity` / `--test-batch4` 100% BIT-EXACT; `--test-mixed-agent` (6 slots × 524K) OVERALL PASS 100%; `[0-spill]` compile gate PASS (`cuobjdump LOCAL:0`).

### Quick Start (v0.12.0-opt active line)

```bash
# 1) Get source and binaries
git clone -b release/v0.12.0-opt https://github.com/iSenlink06/pico-thor.git && cd pico-thor
# Or download the Release prebuilt binary directly (no compilation):
curl -L -o pico-qwen4 https://github.com/iSenlink06/pico-thor/releases/download/v0.12.0-opt/pico-qwen4-v0.12.0-opt-sm110a
sha256sum pico-qwen4   # should be 429b530bb333a91f4a15c4042f8acb08095ad5e0e037b9f69cc85ec97a0f95a2

# 2) CUDA 13 runtime (self-contained; or use upstream setup script with sha256 self-fetch)
bash scripts/setup_cuda13_thor.sh        # supports --offline-dir offline install

# 3) Weights in place (HF open source, Apache-2.0):
#    Main model  https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4
#    Drafter     https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent
#    Set PICO_MODEL_DIR / PICO_DFLASH2_DIR in .service / serve scripts

# 4) Launch (8×524K production params, PICO_HC4_L2_PIN=0 required) and verify
PICO_MAX_SLOTS=8 PICO_MAX_CONTEXT=524288 PICO_KV_RAM_CACHE_GB=2 PICO_EQSPEC=1 \
PICO_DENSE_DTYPE=fp8 PICO_KV_DTYPE=fp8 PICO_HUGEPAGES=23552 PICO_HC4_L2_PIN=0 \
./serve-qwen4.sh
curl -s localhost:8080/health   # {"status":"ok","model":"qwen4-35b"}
```

---

## Historical Active Forms

### v0.11.0-512k (2026-12-22)

Upstream [tu95/pico-thor](https://github.com/tu95/pico-thor) v0.11.0 dual-engine stack unification (pico-qwen4 + pico-muse in one repo). This branch keeps the full package at `pico-512k/v0.11.0-512k/`; Releases [`v0.11.0-512k-cu1351-thor`](https://github.com/iSenlink06/thor-llm/releases/tag/v0.11.0-512k-cu1351-thor) (`pico-qwen4-v0.11.0-512k-sm110a`) and [`v0.11.0-vision-ampere-thor`](https://github.com/iSenlink06/thor-llm/releases/tag/v0.11.0-vision-ampere-thor) (pico-muse Thor sm_110a + Ampere sm_80 dual binaries). 2×512K + `max_tokens=32768`.

### v0.10.0-512k + CUDA 13.5.1 + DFlash2-Agent (2026-12-16 rebuild)

| Dimension | Configuration |
|---|---|
| Engine | `pico-qwen4 v0.10.0-512k` single native C++20 binary (sha256 `ff333f82…`, `max_tokens` default `32768`) |
| Vision | Engine-embedded 27L BF16 ViT (`ldd` shows zero nvinfer / TensorRT) |
| Speculation | **DFlash2-Agent** (`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`, 754 MB, zero extra VRAM) + P1 5-tier dynamic vocab + P2 suffix automaton + P3 dynamic tree width |
| CUDA base | CUDA 13.5.1 self-contained bundle: cudart 13.5.76 / cuBLAS(Lt) 13.11 / compat 620.81 |
| Concurrency | **2 slots × 524,288 ctx**, `:8080` |
| Required params | **`PICO_HC4_L2_PIN=0`**; **`PICO_KV_RAM_CACHE_GB=6`** (keep full 6 GiB L2 RAM prefix cache) |

Measured data (2026-12-15, sm_110a · 46 GiB hugepages) — upgrade comparison (v0.9.0-512k → v0.10.0-512k + DFlash2-Agent + P1–P3):

| Tier | v0.9.0-512k | **v0.10.0-512k** | Change |
|---|---|---|---|
| 4K code 1-slot (T=0, non-think) | 249.9 tok/s (AL 6.92) | **308.2–310.6 tok/s** (AL **8.83**) | **+23.3%~+24.3%** |
| 4K code 2-slot (T=0, non-think) | 374.3 agg / 190.5/slot | **397.8–401.2 agg** / 210.2–212.0/slot (AL **7.21**) | **+6.3%~+7.2%** |
| ~300K 1-slot (code, T=0) | 238.4 (AL 7.11) | **262.9** (AL **8.53**) | **+10.3%** |
| Pi Agent 2-slot (effort=low) | — | **266.7 agg tok/s** (2/2 ok, max TTFT 102ms) | New |
| Cold Prefill 8K/32K/128K/256K | 8,446/8,753/8,145/7,783 | 8,144/8,757/8,169/7,832 tok/s | Parity |
| Near-full-window needle (500,574 tok) | 6,485.0 tok/s PASS | **6,351.4 tok/s** (TTFT=78.8s) PASS | 100% PASS |

Full A/B benchmarks and L2_PIN root-cause analysis: [`pico-512k/v0.10.0-512k/docs/BENCHMARKS_AND_L2_PIN_ANALYSIS.md`](pico-512k/v0.10.0-512k/docs/BENCHMARKS_AND_L2_PIN_ANALYSIS.md).

### v0.9.0-512k + CUDA 13.5.1 (2026-12-15 acceptance)

| Dimension | Configuration |
|---|---|
| Engine | `pico-qwen4 v0.9.0-512k` single native C++20 binary (sha256 `30277a9a…`) |
| Vision | Engine-embedded 27L BF16 ViT (`ldd` shows zero nvinfer / TensorRT) |
| Speculation | FP8 DFlash2 |
| CUDA base | CUDA 13.5.1 self-contained bundle: cudart 13.5.76 / cuBLAS(Lt) 13.11 / compat 620.81 |
| Concurrency | **2 slots × 524,288 ctx**, `:8080` |
| Required params | **`PICO_HC4_L2_PIN=0`**; **`PICO_KV_RAM_CACHE_GB=6`** |

Measured data (2026-12-15 acceptance, sm_110a · 46 GiB hugepages · GPU locked 1.53 GHz) — upgrade comparison (v0.6.0 baseline → v0.9.0-512k + CUDA 13.5.1 + `PICO_HC4_L2_PIN=0`):

| Tier | v0.6.0 baseline | **v0.9.0-512k** | Change |
|---|---|---|---|
| Pure engine Decode single-stream (4K) | 87.2 tok/s | **249.9 tok/s** | +186.6% |
| 4-way concurrent aggregate Decode (4K) | 230.9 agg tok/s | **374.3 agg tok/s** | +62.1% |
| 20K Prefill (T=20480) | 9,307 tok/s | **8,446 tok/s** (8K tier) | -9.3% |
| 128K Prefill | 8,935 tok/s | **8,145 tok/s** | -8.8% |
| 256K Prefill | 8,521 tok/s | **7,783 tok/s** | -8.7% |
| 488K Prefill | — | **6,339 tok/s** | — |
| Near-full-window needle (~498K) | — | **6,485 tok/s** (needle hit) | — |

Offline correctness self-tests (`env -i` zero env vars): `--test-kernels` **63/63 PASS**, `--test-prefix-cache` **7/7 PASS** (bit-exact), `--test-parity` **11/11 PASS** (100% bit-exact), `--test-batch4` **4/4 PASS**.

---

## Historical Lines

### v0.6.0 + CU13.5U1 (2026-12-10)

> Original record of the v0.6.0 + CU13.5U1 form, kept for historical comparison; the active form above takes precedence.

Single native C++20 binary form based on open-source upstream [`tu95/pico-thor`](https://github.com/tu95/pico-thor) (v0.6.0, commit `d652f99`, MIT License): HTTP/SSE + built-in Web UI, zero Python, engine-embedded 27L BF16 ViT, **no TensorRT dependency**. Deployment & acceptance record: [`DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md`](DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md).

### v0.2.1 Three-Process (2026-12-07)

> Original record of the v0.2.1 + custom multimodal extension form, kept for historical comparison; the active form above takes precedence.

**Multimodal extension** based on open-source upstream [`tu95/pico-thor`](https://github.com/tu95/pico-thor) (v0.2.1, commit `d652f99`, MIT License): on top of the upstream pure CUDA C++/PTX text engine, merged M-RoPE 3D positional encoding, image embedding injection, and multimodal binary IPC protocol, paired with a **custom standalone vision encoding daemon `qwen4-vision-worker`** (wrapping TensorRT `Qwen3VLViTRunner`, not an upstream component), delivering **Qwen4-35B-A3B-NVFP4 + FP8 DFlash2 + vision understanding + 4×262K context** on Thor (`sm_110a`). Deployment & acceptance record: [`DEPLOY-RECORD-PICO-MM-V021-20261207.md`](DEPLOY-RECORD-PICO-MM-V021-20261207.md).

---

## Directory Structure

```
├── bin/                      # Prebuilt AArch64 binaries (pico-qwen4-v090-512k + historical)
├── src/                      # Full source: upstream pico-src/ + custom vision worker + server.py
├── patches/                  # pico-v090-512k-qsa.patch (512K kernel patch) + historical patches
├── scripts/                  # thor05-qwen4-35b-v090-cu1351.service + launch/acceptance scripts
├── docs/benchmarks/          # ★ v0.12.0-opt benchmarks & comparison reports (2026-12-24)
├── v0.10.0-512k/             # v0.10.0-512k full package (binary+source tar+deploy docs+benchmarks+Web UI)
│   ├── bin/pico-qwen4.512k   #   Prebuilt sm_110a binary (sha256 ff333f82…, max_tokens=32768 rebuild)
│   ├── source/               #   Full patched source tar.gz (includes 32768 rebuild changes)
│   ├── docs/                 #   BENCHMARKS_AND_L2_PIN_ANALYSIS.md + build logs + upstream docs + upgrade records
│   ├── scripts/              #   serve/ensure_hugepages/prestart/install_service/setup_cuda13/thor_bench
│   ├── units/                #   systemd service templates (desensitized)
│   ├── web/                  #   Built-in Web UI + Pi Agent benchmark panel
│   ├── DEPLOY.md             #   Deployment guide (components/params/red lines/acceptance, incl. max_tokens=32768)
│   ├── PROVENANCE.md         #   Upstream provenance + 512K patch diff + SHA256 ledger
│   └── SHA256SUMS.txt        #   44-file full checksum
├── DEPLOY-RECORD-PICO-V090-512K-CU1351-20261215.md  # v0.9.0-512k deployment record
├── DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md      # Historical deployment record (v0.6.0 + CU13.5U1)
├── DEPLOY-RECORD-PICO-MM-V021-20261207.md           # Historical deployment record (v0.2.1 three-process)
├── PICO-MULTIMODAL-COMPARISON-20261208.md           # Upstream lineage & community PR item-by-item comparison
├── NOT-REDISTRIBUTED.md      # External self-fetch list + provenance chain
└── SHA256SUMS.txt            # Full checksums
```

Weight/engine/runtime acquisition channels and placement paths: see [`NOT-REDISTRIBUTED.md`](NOT-REDISTRIBUTED.md) and section 3 of the deployment records.

---

## License

- Upstream `pico-thor`: MIT License (`src/LICENSE` retains a copy).
- This repo's secondary development (512K kernel patch, multimodal extension, `qwen4-vision-worker`, `server.py` extensions): also licensed MIT downstream; copyright line follows the upstream MIT text, secondary-development authorship see git commit history.

## Acknowledgements & Upstream

- [`tu95/pico-thor`](https://github.com/tu95/pico-thor) — Pure CUDA C++/PTX inference engine on Thor (this repo's baseline, active v0.12.0-opt; this repo's fork branch `release/v0.12.0-opt` is the primary source channel). Its lineage: [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) → [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (pure-CUDA zero-framework paradigm source) → `tu95/pico-thor` (Thor `sm_110a` customization); item-by-item comparison with community native ViT PR [`tu95/pico-thor#2`](https://github.com/tu95/pico-thor/pull/2) in [`PICO-MULTIMODAL-COMPARISON-20261208.md`](PICO-MULTIMODAL-COMPARISON-20261208.md).
- [`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent) — Recommended drafter (754 MB, zero extra VRAM, 80-tensor isomorphic replacement).
- [`NVIDIA TensorRT-Edge-LLM`](https://github.com/NVIDIA/TensorRT-Edge-LLM) — `Qwen3VLViTRunner` vision runtime wrapped by the historical `qwen4-vision-worker`.
- Models: `Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2` drafter (RadixArk release, Apache-2.0).
- Prebuilt engine releases: this repo's [Release `v0.12.0-opt-a100-sm80`](https://github.com/iSenlink06/thor-llm/releases/tag/v0.12.0-opt-a100-sm80) (pico-muse A100 line) and [iSenlink06/pico-thor Release `v0.12.0-opt`](https://github.com/iSenlink06/pico-thor/releases/tag/v0.12.0-opt) (Thor sm_110a dual-engine + official comparison binaries).

> [中文版本 / Chinese](README.md)