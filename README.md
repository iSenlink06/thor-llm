# pico-muse A100 并发版（NVIDIA Ampere sm_80/sm_86, 纯 CUDA C++）

> 📌 **本分支为 pico-muse A100 多槽并发版（独立变体线）。** 与 `pico-512k` 分支的 Thor sm_110a 线并列，
> 目标硬件 = **NVIDIA A100 80GB (sm_80) / RTX 3090 (sm_86)**，模型 = **Muse-Glimmer-1.5-30B-NVFP4**。
> 当前发布 = **v0.12.0-opt**（4~8 槽 Continuous Batching + 64-tok PagedKvPool + 128-Radix + SwaTipPool + L2::evict_first + EqSpec + GlobalSpecMem + /v1/nll + /v1/status + df_stream_ M<=64 竞态修复）。
> Thor sm_110a 线（pico-qwen4 + pico-muse）见 [`pico-512k` 分支](https://github.com/iSenlink06/thor-llm/tree/pico-512k) 与 [iSenlink06/pico-thor](https://github.com/iSenlink06/pico-thor)。

---

> **一句话**：NVIDIA A100 80GB / RTX 3090（Ampere sm_80/sm_86）上 **Muse-Glimmer-1.5-30B-NVFP4** 的**多槽并发生产级部署分支**。
> 现役形态 = 上游 [`tu95/pico-thor`](https://github.com/tu95/pico-thor) **v0.12.0-opt A100 并发版单原生 C++20 二进制**
> （HTTP/SSE，零 Python，50L ViT-G/14 视觉 + 5L DFlash-2 投机 + 52L 动态正交消融），**4~8 槽 Continuous Batching**。

---

## ★ 从这里开始

| 你想要 | 去哪 |
|---|---|
| **下载预构建引擎（A100 并发版）** | **[Release `v0.12.0-opt-a100-sm80`](https://github.com/iSenlink06/thor-llm/releases/tag/v0.12.0-opt-a100-sm80)**（`pico-muse-v0.12.0-opt-a100-sm80` sha256 `06065b10…`） |
| **完整源码** | [`pico-muse-a100/v0.12.0-opt/`](pico-muse-a100/v0.12.0-opt/)（muse/ 引擎源码 + Makefile + tests/ + serve-muse-concurrent.sh） |
| 看实测数据与对比 | [`docs/benchmarks/`](docs/benchmarks/)（A100 170HX 双并发评估 + 无损部署对比） |
| Thor sm_110a 线（pico-qwen4 + pico-muse） | [`pico-512k` 分支](https://github.com/iSenlink06/thor-llm/tree/pico-512k) |
| 上游源码与渊源 | [致谢与上游](#致谢与上游) |

---

## 现役形态（v0.12.0-opt A100 并发版，2026-12-24）

| 维度 | 配置 |
|---|---|
| 引擎 | `pico-muse v0.12.0-opt` A100 并发版单原生 C++20 二进制（HTTP/SSE，零 Python；sha256 `06065b10…`） |
| 模型 | Muse-Glimmer-1.5-30B-NVFP4（52L：39 SWA-2048 + 13 Full GQA-16 + 50L ViT-G/14 视觉 + 5L DFlash-2 + 52L 动态正交消融） |
| 并发 | **4~8 槽 Continuous Batching**（`--max-slots 4..8`），`MusePagedKvPool`（64-token Full-KV pages，832 KiB/page）+ 128-Token Radix Prefix Tree + Morris 8-bit LFU + LRU eviction |
| GPU CoW | 1-Launch GPU Copy-on-Write（`k_muse_paged_kv_cow_page`）保持 per-slot `d_page_table` device pointers invariant，Slot 0 CUDA Graphs 零重捕获 |
| SwaTipPool | 单次 GPU snapshot/restore 覆盖 39 SWA-2048 rings + 5 DFlash-2 rings |
| 投机 | `EqSpec` 动态 draft block width（`T_dec <= 32`）命中 sm_80 W4A16 Split-K=8 Tensor Core 甜点 + 8192×2 lock-free 4-gram suffix chain cache |
| L2 策略 | Ampere `L2::evict_first` Streaming Policy（PTX `createpolicy.fractional.L2::evict_first.b64` + `ld.global.nc.L2::cache_hint.v4.u32`，sm_80..sm_99），仅应用于大 Target matrices（>=32M），保持 DFlash-2 和 ViT-G/14 L2-hot |
| 端点 | OpenAI `/v1/chat/completions`, `/v1/completions`；Anthropic `/v1/messages`；`POST /v1/nll`（FP32 exact NLL & PPL）；`GET /v1/status`（live slots, PagedKV pages, Radix nodes, VRAM breakdown） |
| 自检 | 内置 `--self-test`（`--test-prefix-cache`, `--test-batched`）、`make test-muse`（ASan+UBSan）、`make test-muse-gpu`、`cuobjdump` `[0-spill]` verification |

### A100 80GB（sm_80）实测数据（2026-12-24）

| 配置 | 指标 | 数值 |
|---|---|---|
| **VRAM 容量**（`--max-slots 4 --max-context 1048576`, `MUSE_PRECACHE_MLP=-1`） | Pages / 共享 Full-KV tokens / VRAM | 37,695 pages (~2.41M tokens) / 77.36 / 79.28 GiB |
| **C=1 Code / JSON / Vision** | tok/s | 151.75 / 160.19 / 241.62 |
| **Radix Prefix Cache**（1,785-tok shared prompt） | Cold TTFT → Warm TTFT | 997.8 ms → 169.3 ms（**5.89×**） |
| **C=4 Full-Slot Concurrent Streaming** | Aggregate tok/s | **147.67**（2.83× vs bare 52.19 tok/s decode） |

### 构建与验证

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

### 快速开始（A100 并发版）

```bash
# 1) 取源码
git clone -b pico-muse-a100 https://github.com/iSenlink06/thor-llm.git && cd thor-llm/pico-muse-a100/v0.12.0-opt
# 或直接下载 Release 预编译二进制（免编译）：
curl -L -o pico-muse https://github.com/iSenlink06/thor-llm/releases/download/v0.12.0-opt-a100-sm80/pico-muse-v0.12.0-opt-a100-sm80
sha256sum pico-muse   # 应为 06065b10cc0cd1be87165645527c7d57b7b62610a436c63ef25e51f852f87d02

# 2) 权重就位（HF 开源）：
#    主模型    https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4
#    DFlash-2  https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant
#    消融权重  https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors

# 3) 启动（Concurrent 4-Slot HTTP Server）
CUDA_VISIBLE_DEVICES=0 ./serve-muse-concurrent.sh

# 或运行内置 prefix-cache & batched self-tests：
./build/pico-muse --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash2 /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --max-slots 4 --max-context 1048576 --self-test
```

---

## 溯源

- **上游源码**：[tu95/pico-thor](https://github.com/tu95/pico-thor)（MIT License, Copyright (c) 2026 tu95）
- **本分支二进制**：基于上游源码在 Ampere 栈重编译件，sha256 与板上实测件逐字节一致
- **模型权重**：[meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)（需自行下载）
- **DFlash-2 草稿模型**：[meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)（需自行下载）
- **消融权重**：[OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/abliteration_edit.safetensors](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors)（6.7 MB 单文件，免 LoRA 52L 正交消融）

## 相关分支

- `pico-512k`：Thor sm_110a 线（pico-qwen4 + pico-muse，DRIVE Thor / Jetson Thor）——**仓默认分支**
- `main`：历史评测线（llama.cpp / vLLM / TensorRT）

---

**发布角色**：本分支为不便编译的网友提供预编译二进制分发渠道，源码与原作者归属明确指向 [tu95/pico-thor](https://github.com/tu95/pico-thor)。

> [中文版本 / Chinese](README.md)