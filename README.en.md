# pico-muse A100 Concurrent Edition (NVIDIA Ampere sm_80/sm_86, Pure CUDA C++)

> 📌 **This branch is the pico-muse A100 multi-slot concurrent edition (independent variant line).**
> Parallel to the Thor sm_110a line on the `pico-512k` branch, targeting **NVIDIA A100 80GB (sm_80) / RTX 3090 (sm_86)**,
> model = **Muse-Glimmer-1.5-30B-NVFP4**.
> Current release = **v0.12.0-opt** (4~8-slot Continuous Batching + 64-tok PagedKvPool + 128-Radix + SwaTipPool + L2::evict_first + EqSpec + GlobalSpecMem + /v1/nll + /v1/status + df_stream_ M<=64 race fix).
> The Thor sm_110a line (pico-qwen4 + pico-muse) lives on the [`pico-512k` branch](https://github.com/iSenlink06/thor-llm/tree/pico-512k) and [iSenlink06/pico-thor](https://github.com/iSenlink06/pico-thor).

---

> **In one sentence**: a **multi-slot concurrent production deployment branch** for **Muse-Glimmer-1.5-30B-NVFP4** on NVIDIA A100 80GB / RTX 3090 (Ampere sm_80/sm_86).
> Active form = upstream [`tu95/pico-thor`](https://github.com/tu95/pico-thor) **v0.12.0-opt A100 concurrent edition single native C++20 binary**
> (HTTP/SSE, zero Python, 50L ViT-G/14 vision + 5L DFlash-2 speculation + 52L dynamic orthogonal ablation), **4~8-slot Continuous Batching**.

---

## ★ Start Here

| What you want | Where to go |
|---|---|
| **Download prebuilt engine (A100 concurrent edition)** | **[Release `v0.12.0-opt-a100-sm80`](https://github.com/iSenlink06/thor-llm/releases/tag/v0.12.0-opt-a100-sm80)** (`pico-muse-v0.12.0-opt-a100-sm80` sha256 `06065b10…`) |
| **Full source** | [`pico-muse-a100/v0.12.0-opt/`](pico-muse-a100/v0.12.0-opt/) (muse/ engine source + Makefile + tests/ + serve-muse-concurrent.sh) |
| See benchmarks & comparisons | [`docs/benchmarks/`](docs/benchmarks/) (A100 170HX dual-concurrency evaluation + lossless deployment comparison) |
| Thor sm_110a line (pico-qwen4 + pico-muse) | [`pico-512k` branch](https://github.com/iSenlink06/thor-llm/tree/pico-512k) |
| Upstream source & lineage | [Acknowledgements & upstream](#acknowledgements--upstream) |

---

## Active Form (v0.12.0-opt A100 concurrent edition, 2026-12-24)

| Dimension | Configuration |
|---|---|
| Engine | `pico-muse v0.12.0-opt` A100 concurrent edition single native C++20 binary (HTTP/SSE, zero Python; sha256 `06065b10…`) |
| Model | Muse-Glimmer-1.5-30B-NVFP4 (52L: 39 SWA-2048 + 13 Full GQA-16 + 50L ViT-G/14 vision + 5L DFlash-2 + 52L dynamic orthogonal ablation) |
| Concurrency | **4~8-slot Continuous Batching** (`--max-slots 4..8`), `MusePagedKvPool` (64-token Full-KV pages, 832 KiB/page) + 128-Token Radix Prefix Tree + Morris 8-bit LFU + LRU eviction |
| GPU CoW | 1-Launch GPU Copy-on-Write (`k_muse_paged_kv_cow_page`) keeps per-slot `d_page_table` device pointers invariant, Slot 0 CUDA Graphs zero re-capture |
| SwaTipPool | Single GPU snapshot/restore covering 39 SWA-2048 rings + 5 DFlash-2 rings |
| Speculation | `EqSpec` dynamic draft block width (`T_dec <= 32`) hits sm_80 W4A16 Split-K=8 Tensor Core sweet spot + 8192×2 lock-free 4-gram suffix chain cache |
| L2 policy | Ampere `L2::evict_first` Streaming Policy (PTX `createpolicy.fractional.L2::evict_first.b64` + `ld.global.nc.L2::cache_hint.v4.u32`, sm_80..sm_99), applied only to large Target matrices (>=32M), keeping DFlash-2 and ViT-G/14 L2-hot |
| Endpoints | OpenAI `/v1/chat/completions`, `/v1/completions`; Anthropic `/v1/messages`; `POST /v1/nll` (FP32 exact NLL & PPL); `GET /v1/status` (live slots, PagedKV pages, Radix nodes, VRAM breakdown) |
| Self-tests | Built-in `--self-test` (`--test-prefix-cache`, `--test-batched`), `make test-muse` (ASan+UBSan), `make test-muse-gpu`, `cuobjdump` `[0-spill]` verification |

### A100 80GB (sm_80) Measured Data (2026-12-24)

| Configuration | Metric | Value |
|---|---|---|
| **VRAM capacity** (`--max-slots 4 --max-context 1048576`, `MUSE_PRECACHE_MLP=-1`) | Pages / shared Full-KV tokens / VRAM | 37,695 pages (~2.41M tokens) / 77.36 / 79.28 GiB |
| **C=1 Code / JSON / Vision** | tok/s | 151.75 / 160.19 / 241.62 |
| **Radix Prefix Cache** (1,785-tok shared prompt) | Cold TTFT → Warm TTFT | 997.8 ms → 169.3 ms (**5.89×**) |
| **C=4 Full-Slot Concurrent Streaming** | Aggregate tok/s | **147.67** (2.83× vs bare 52.19 tok/s decode) |

### Build & Verify

```bash
# Build pico-muse (default CUDA 12.8, sm_80 + sm_86)
make -j$(nproc) muse

# Host unit tests (ASan + UBSan)
make test-muse

# Ampere GPU kernel self-tests
make test-muse-gpu

# Check 0 local spills (all kernels)
/usr/local/cuda-12.8/bin/cuobjdump --dump-resource-usage build/pico-muse | grep -B1 -E 'LOCAL:[1-9]' || echo PASS
```

### Quick Start (A100 concurrent edition)

```bash
# 1) Get source
git clone -b pico-muse-a100 https://github.com/iSenlink06/thor-llm.git && cd thor-llm/pico-muse-a100/v0.12.0-opt
# Or download the Release prebuilt binary directly (no compilation):
curl -L -o pico-muse https://github.com/iSenlink06/thor-llm/releases/download/v0.12.0-opt-a100-sm80/pico-muse-v0.12.0-opt-a100-sm80
sha256sum pico-muse   # should be 06065b10cc0cd1be87165645527c7d57b7b62610a436c63ef25e51f852f87d02

# 2) Weights in place (HF open source):
#    Main model   https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4
#    DFlash-2     https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant
#    Ablation     https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors

# 3) Launch (Concurrent 4-Slot HTTP Server)
CUDA_VISIBLE_DEVICES=0 ./serve-muse-concurrent.sh

# Or run built-in prefix-cache & batched self-tests:
./build/pico-muse --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash2 /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --max-slots 4 --max-context 1048576 --self-test
```

---

## Provenance

- **Upstream source**: [tu95/pico-thor](https://github.com/tu95/pico-thor) (MIT License, Copyright (c) 2026 tu95)
- **This branch's binaries**: rebuilt from upstream source on the Ampere stack, sha256 byte-identical to on-board measured binaries
- **Model weights**: [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (download yourself)
- **DFlash-2 draft model**: [meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) (download yourself)
- **Ablation weights**: [OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/abliteration_edit.safetensors](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors) (6.7 MB single file, LoRA-free 52L orthogonal ablation)

## Related Branches

- `pico-512k`: Thor sm_110a line (pico-qwen4 + pico-muse, DRIVE Thor / Jetson Thor) — **repo default branch**
- `main`: historical evaluation line (llama.cpp / vLLM / TensorRT)

---

**Release role**: this branch provides a prebuilt-binary distribution channel for users who cannot compile, with source and authorship clearly pointing to [tu95/pico-thor](https://github.com/tu95/pico-thor).

> [中文版本 / Chinese](README.md)