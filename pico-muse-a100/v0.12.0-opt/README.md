# pico-muse v0.12.0-opt — Ampere sm_80/sm_86 Multi-Slot Concurrent Edition

> **上游**：[tu95/pico-thor](https://github.com/tu95/pico-thor)（MIT License）  
> **本分支定位**：pico-muse 引擎的 Ampere 架构（A100 80GB / RTX 3090）多槽并发版本，与 `pico-512k` 分支的 Thor sm_110a 线并列。

## 版本信息

- **版本号**：`v0.12.0-opt`
- **发布日期**：2026-12-24
- **目标架构**：NVIDIA Ampere `sm_80` (A100) / `sm_86` (RTX 3090)
- **模型**：Meta `Muse-Glimmer-1.5-30B-NVFP4`（52 层全稠密，30B 全激活）

## 核心特性（v0.12.0-opt）

### 1. Multi-Slot Continuous Batching（`--max-slots 4..8`）
- `MusePagedKvPool`（64-token Full-KV pages，832 KiB/page）
- 128-Token Radix Prefix Tree + Morris 8-bit LFU + LRU eviction
- 1-Launch GPU Copy-on-Write（`k_muse_paged_kv_cow_page`）保持 per-slot `d_page_table` device pointers invariant，Slot 0 CUDA Graphs 零重捕获
- `SwaTipPool`：单次 GPU snapshot/restore 覆盖 39 SWA-2048 rings + 5 DFlash-2 rings

### 2. EqSpec + GlobalSpecMem
- 动态调整 draft block width（`T_dec <= 32`）命中 `sm_80` W4A16 `Split-K=8` Tensor Core 甜点
- 8192×2 lock-free 4-gram suffix chain cache

### 3. Ampere L2::evict_first Streaming Policy
- PTX `createpolicy.fractional.L2::evict_first.b64` + `ld.global.nc.L2::cache_hint.v4.u32`（`sm_80..sm_99`）
- 仅应用于大 Target matrices（`qkvg_proj`, `o_proj`, `mlp_gu`, `mlp_down`, `lm_head`），保持 `DFlash-2` 和 `ViT-G/14` L2-hot

### 4. Non-Blocking MuseHttpScheduler + 新端点
- OpenAI `/v1/chat/completions`, `/v1/completions`
- Anthropic `/v1/messages`（streaming & non-streaming）
- `POST /v1/nll`（FP32 exact token negative log-likelihood & PPL）
- `GET /v1/status`（live slots, PagedKV pages, Radix nodes, VRAM breakdown）
- 内置 `--self-test`（`--test-prefix-cache`, `--test-batched`）、`make test-muse`（ASan+UBSan）、`make test-muse-gpu`、`cuobjdump` `[0-spill]` verification

## A100 80GB（sm_80）实测性能

| 配置 | 指标 | 数值 |
|---|---|---|
| **VRAM 容量**（`--max-slots 4 --max-context 1048576`, `MUSE_PRECACHE_MLP=-1`） | Pages / 共享 Full-KV tokens / VRAM | 37,695 pages (~2.41M tokens) / 77.36 / 79.28 GiB |
| **C=1 Code / JSON / Vision** | tok/s | 151.75 / 160.19 / 241.62 |
| **Radix Prefix Cache**（1,785-tok shared prompt） | Cold TTFT → Warm TTFT | 997.8 ms → 169.3 ms（**5.89×**） |
| **C=4 Full-Slot Concurrent Streaming** | Aggregate tok/s | **147.67**（2.83× vs bare 52.19 tok/s decode） |

## 构建与验证

```bash
# 构建 pico-muse（默认 CUDA 12.8, sm_80 + sm_86）
make -j$(nproc) muse

# Host unit tests（ASan + UBSan）
make test-muse

# Ampere GPU kernel self-tests
make test-muse-gpu

# 检查 0 local spills（所有 kernels）
/usr/local/cuda-12.8/bin/cuobjdump --dump-resource-usage build/pico-muse | grep -B1 -E 'LOCAL:[1-9]' || echo PASS
```

## 运行（Concurrent 4-Slot HTTP Server）

```bash
CUDA_VISIBLE_DEVICES=0 ./serve-muse-concurrent.sh

# 或运行内置 prefix-cache & batched self-tests：
./build/pico-muse --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash2 /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --max-slots 4 --max-context 1048576 --self-test
```

## Release 资产

| 文件 | 架构 | SHA256 | 大小 |
|---|---|---|---|
| `pico-muse` | sm_80/sm_86 | `06065b10cc0cd1be87165645527c7d57b7b62610a436c63ef25e51f852f87d02` | 8,572,424 B |

**下载**：[GitHub Release v0.12.0-opt-a100-sm80](https://github.com/iSenlink06/thor-llm/releases/tag/v0.12.0-opt-a100-sm80)

## 溯源

- **上游源码**：[tu95/pico-thor](https://github.com/tu95/pico-thor)（MIT License, Copyright (c) 2026 tu95）
- **本分支二进制**：基于上游源码在 Ampere 栈重编译件，sha256 与板上实测件逐字节一致
- **模型权重**：[meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)（需自行下载）
- **DFlash-2 草稿模型**：[meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)（需自行下载）

## 相关分支

- `pico-512k`：Thor sm_110a 线（pico-qwen4 + pico-muse，DRIVE Thor / Jetson Thor）
- `main`：历史评测线（llama.cpp / vLLM / TensorRT）

---

**发布角色**：本分支为不便编译的网友提供预编译二进制分发渠道，源码与原作者归属明确指向 [tu95/pico-thor](https://github.com/tu95/pico-thor)。