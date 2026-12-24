# 测试数据与对比报告（pico-muse v0.12.0-opt A100）

本目录收录 `pico-muse v0.12.0-opt` A100 版本的核心测试数据与对比报告，供网友快速了解性能表现与架构优势。

## 报告清单

| 文件名 | 内容概要 | 关键数据 |
|---|---|---|
| `2026-12-24_A100_170HX_pico-muse_单卡双路真并发评估与改造方案.md` | A100 80GB 单卡双路真并发可行性评估 + 显存核算 + 源码级改造设计 | 单卡 2×512K 方案 ~56.2 GiB（剩余 23.1 GiB），2×1M 方案 ~69.35 GiB（剩余 9.9 GiB）；预计双路总吞吐 52→85-100 tok/s |
| `2026-12-24_Thor_v0120-opt_无损部署与实测对比报告.md` | pico-muse v0.12.0-opt vs v0.11.0 微秒级核级剖析 + HTTP 端到端对比 | M=1 核心耗时 -1.8%，M=4096 -0.6%；HTTP 端到端 ±0.5% 内持平（Muse 自身已 4-bit NVFP4 LM Head） |

## 核心发现摘要

### 1. A100 单卡双路真并发设计

- **现状**：v0.11.0 仅维护全局锁 `std::timed_mutex eng_mu`，GPU 一次只能跑 1 个请求
- **v0.12.0-opt 改造**：多 Slot KV & DFlash 状态池 + 多 Slot Batched Decode + 无锁调度循环 + Ampere L2::evict_first
- **显存核算**（A100 80GB）：
  - 单卡 2×512K 方案：~56.2 GiB（剩余 23.1 GiB），高性价比首选
  - 单卡 2×1M 方案：~69.35 GiB（剩余 9.9 GiB），极限每路独立 1M 全无损上下文
- **预期性能**：单路 ~52 tok/s → 双路总吞吐 ~85-100 tok/s（权重读取延迟分摊近半）

### 2. v0.12.0-opt vs v0.11.0 实测对比

- **微秒级核级剖析**（同机同权重同 1×1M 上下文配置）：
  - M=1：60.37 ms → 59.27 ms（**-1.8%**）
  - M=16：65.01 ms → 64.06 ms（**-1.5%**）
  - M=32：76.29 ms → 74.82 ms（**-1.9%**）
  - M=2048：644.14 ms → 637.69 ms（**-1.0%**）
  - M=4096：1291.75 ms → 1283.71 ms（**-0.6%**）
- **HTTP 流式端到端实测**（512 tokens × 2 轮均值，C=1）：
  - code (temp=0.0)：57.49 tok/s → 57.70 tok/s（+0.4%）
  - math (temp=0.0)：80.99 tok/s → 80.61 tok/s（-0.5%）
  - json (temp=0.0)：108.10 tok/s → 107.65 tok/s（-0.4%）
  - copy (temp=0.0)：332.56 tok/s → 331.61 tok/s（-0.3%）
  - samp (temp=0.7)：34.15 tok/s → 35.27 tok/s（+3.3%）
- **说明**：最终稳定版已将 `L2::evict_first` 仅限定在 Target >=32M 大权重矩阵上，保持 DFlash-2 小权重 L2 热复用；但由于 Muse 自身已是 4-bit NVFP4 LM Head 且运行 1×1M 单路，单发与 v0.11.0 基本持平（±0.5% 内）。

### 3. A100 80GB（sm_80）实测性能（来自 Release notes）

| 配置 | 指标 | 数值 |
|---|---|---|
| **VRAM 容量**（`--max-slots 4 --max-context 1048576`, `MUSE_PRECACHE_MLP=-1`） | Pages / 共享 Full-KV tokens / VRAM | 37,695 pages (~2.41M tokens) / 77.36 / 79.28 GiB |
| **C=1 Code / JSON / Vision** | tok/s | 151.75 / 160.19 / 241.62 |
| **Radix Prefix Cache**（1,785-tok shared prompt） | Cold TTFT → Warm TTFT | 997.8 ms → 169.3 ms（**5.89×**） |
| **C=4 Full-Slot Concurrent Streaming** | Aggregate tok/s | **147.67**（2.83× vs bare 52.19 tok/s decode） |

## 溯源

- **上游源码**：[tu95/pico-thor](https://github.com/tu95/pico-thor)（MIT License）
- **测试节点**：A100 80GB（sm_80）、Thor（DRIVE Thor 64GB, sm_110a）
- **模型权重**：Muse-Glimmer-1.5-30B-NVFP4（需自行下载）
- **二进制 SHA256**：见 Release [v0.12.0-opt-a100-sm80](https://github.com/iSenlink06/thor-llm/releases/tag/v0.12.0-opt-a100-sm80) 资产表

---

**说明**：报告内 systemd unit 文件名（如 `thor05-muse-30b-v0120-opt.service`）保留板号，属物理实体命名（按仓内既定惯例）；正文内容已脱敏为中性标识（Thor、`<board-ip>`、`<board-data>` 等）。