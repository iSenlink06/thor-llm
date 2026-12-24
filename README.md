# thor-pico-qwen4 生产部署线（NVIDIA DRIVE Thor, 纯 CUDA C++）

> 📌 **本仓为 pico-qwen 生产部署线（现役，持续更新）。** 当前发布线 = `pico-512k` 分支的
> **v0.12.0-opt（8×524K FP8 KV）**——源码与预编译二进制在
> [iSenlink06/pico-thor](https://github.com/iSenlink06/pico-thor) 分支 `release/v0.12.0-opt`
> 与 [Release `v0.12.0-opt`](https://github.com/iSenlink06/pico-thor/releases/tag/v0.12.0-opt)；
> 本分支保留 v0.9.0/v0.10.0/v0.11.0 完整包与部署档案（回滚用）。
> Qwen4-35B-A3B 早期生产部署线（llama.cpp / vLLM / TensorRT 评测）已完结，记录在 `main` 分支与
> [thor-cu13](https://github.com/iSenlink06/thor-cu13)（TensorRT Edge-LLM 评测线 + cu13 底座，独立仓），
> 历史数据与方法论仍有参考价值。
>
> **2026-12-24 增量（现役）**：`v0.12.0-opt`——统一 64-Token `PagedKvPool` + 128-Token Radix 前缀树 + Morris 8-bit LFU + 2 GiB L2 前缀缓存，`Qwen4-35B-A3B-NVFP4` 从 `2×512K` 扩展到 **`8×524K FP8 KV`**，实测 `C=8` 满槽并发 **275–293 tok/s**（零失败）；新增 `EqSpec` + `GlobalSpecMem` 跨请求 4-gram 缓存、`POST /v1/nll` 精确 PPL 端点、零写回 Argmax LM Head（省 276 MiB 显存）、编译期 `[0-spill]` 门禁。
> **2026-12-22 增量**：`v0.11.0-512k`——2×512K + `max_tokens=32768`，上游 tu95/pico-thor v0.11.0 双引擎栈（pico-qwen4 + pico-muse）。
> **2026-12-16 增量**：`max_tokens` 默认值 `4096 → 32768` 重编译——模型为 MoE（激活 ~3B），思考模式 `effort=high`（思考预算 16384）下旧默认 4096 会被思考阶段耗尽、盖掉输出上限，故加大默认值；仅改默认值，其余逻辑不动。新二进制 sha256 `ff333f82…`。
---

> **一句话**：NVIDIA DRIVE Thor（sm_110a）上 **Qwen4-35B-A3B-NVFP4 + FP8 DFlash2 + 原生视觉**的**生产级部署仓**。
> 现役形态 = 上游 [`tu95/pico-thor`](https://github.com/tu95/pico-thor) **v0.12.0-opt 单原生 C++20 二进制**
> （HTTP/SSE + 内置 Web UI，零 Python，引擎内置 27L BF16 ViT，**不依赖 TensorRT**）+ CUDA 13.5.1 全栈底座，**8×524K 上下文**。
> 历史形态（v0.11.0/v0.10.0/v0.9.0 512K 线、v0.6.0 + CU13.5U1 4×262K、v0.2.1 三进程 + 自研 TRT vision-worker 多模态扩展）保留在下方历史线一节。

---

## ★ 从这里开始

| 你想要 | 去哪 |
|---|---|
| **下载 v0.12.0-opt 预构建引擎（现役）** | **[Release `v0.12.0-opt`](https://github.com/iSenlink06/pico-thor/releases/tag/v0.12.0-opt)**（`pico-qwen4-v0.12.0-opt-sm110a` sha256 `429b530b…` + `pico-muse-v0.12.0-opt-sm110a` sha256 `86d244cd…` + 上游官方对照件 `*.official` ×2） |
| **v0.12.0-opt 完整源码** | [iSenlink06/pico-thor 分支 `release/v0.12.0-opt`](https://github.com/iSenlink06/pico-thor/tree/release/v0.12.0-opt)（含 `docs/benchmarks/` 全部实测报告） |
| 看 v0.12.0-opt 实测数据与对比 | [`docs/benchmarks/`](docs/benchmarks/)（PagedKvPool 融合优化总报告 + 无损部署对比 + 8×524K 上线验收 + Muse vs Qwen4 综合基准 + A100 170HX 双并发评估） |
| 下载 v0.11.0-512k 预构建引擎（上一代） | [Release `v0.11.0-512k-cu1351-thor`](https://github.com/iSenlink06/thor-llm/releases/tag/v0.11.0-512k-cu1351-thor)（`pico-qwen4-v0.11.0-512k-sm110a`） |
| 下载 v0.10.0-512k 完整包（回滚基线） | **[Release `v0.10.0-512k-cu1351-thor`](https://github.com/iSenlink06/thor-llm/releases/tag/v0.10.0-512k-cu1351-thor)**（`pico-v0100-512k-cu1351-engine-web-scripts.tar.gz`，内含 `bin/pico-qwen4.512k` sha256 `ff333f82…`） |
| 看 v0.10.0-512k 部署与基准 | [`pico-512k/v0.10.0-512k/`](pico-512k/v0.10.0-512k/)（DEPLOY.md + BENCHMARKS_AND_L2_PIN_ANALYSIS.md + 512K 补丁 diff + 完整源码 tar + `max_tokens=32768` 重编译记录） |
| 看 v0.9.0-512k 部署怎么装的（组件/环境变量/踩坑） | [`DEPLOY-RECORD-PICO-V090-512K-CU1351-20261215.md`](DEPLOY-RECORD-PICO-V090-512K-CU1351-20261215.md)（含 512K 内核补丁 3 行 diff 与 `PICO_HC4_L2_PIN=0` 根因） |
| 查哪些东西不随仓发布、去哪取 | [`NOT-REDISTRIBUTED.md`](NOT-REDISTRIBUTED.md) |
| 了解历史线（v0.6.0 + CU13.5U1、v0.2.1 三进程多模态扩展） | [历史线](#历史线) |
| 上游源码与渊源 | [致谢与上游](#致谢与上游) |

---

## 现役形态（v0.12.0-opt，2026-12-24）

| 维度 | 现役配置 |
|---|---|
| 引擎 | `pico-qwen4 v0.12.0-opt` 单原生 C++20 二进制（HTTP/SSE + 内置 Web 测速/基准 UI，零 Python；sha256 `429b530b…`，`[0-spill]` 编译门禁通过） |
| 视觉 | 引擎内置 27L BF16 ViT（`ldd` 零 nvinfer / TensorRT） |
| 投机 | **DFlash2-Agent** + `EqSpec` 动态树宽 + `GlobalSpecMem` 跨请求 4-gram 缓存 + P1–P3 体系 |
| KV 管理 | **统一 64-Token `PagedKvPool`**（14.80 GiB / 1416K 物理 KV tokens）+ 128-Token Radix 前缀树 + Morris 8-bit LFU + 2.00 GiB L2 Compact RAM 前缀缓存 |
| CUDA 底座 | CUDA 13.5.1 自包含 bundle：cudart 13.5.76 / cuBLAS(Lt) 13.11 / compat 620.81 |
| 并发 | **8 slots × 524,288 ctx（8×524K FP8 KV）**，`:8080` |
| 必设参数 | `PICO_MAX_SLOTS=8`、`PICO_MAX_CONTEXT=524288`、`PICO_KV_RAM_CACHE_GB=2`、`PICO_EQSPEC=1`、`PICO_DENSE_DTYPE=fp8`、`PICO_KV_DTYPE=fp8`、`PICO_HUGEPAGES=23552`、**`PICO_HC4_L2_PIN=0`**（默认 `5` 的 18 MiB Persisting L2 Cache 与 compat 620.81 冲突，会把 Prefill 腰斩 ~58–59%） |

### v0.12.0-opt 实测数据（2026-12-24，sm_110a · 46 GiB 大页 · GPU 锁频 1.53 GHz）

**升级对照（v0.10.0-512k 2×512K → v0.12.0-opt 8×524K）**：

| 档位 | v0.10.0-512k（2×512K） | **v0.12.0-opt（现役，8×524K）** | 变化 |
|---|---|---|---|
| C=8 满槽异构并发 | 不支持（显存上限 2×512K） | **275.2–293.4 tok/s**（8/8 全成功，零失败） | 容量突破 |
| C=4 异构并发 | 397.8–401.2 agg tok/s | **210.0–254.5 tok/s**（异构混合场景） | EqSpec +2.9% |
| Multi-Agent 9.2K 共享前缀 4 路 | — | **254.0 tok/s**，TTFT 1149.3→117.9 ms（**9.7×**） | Radix 前缀复用 |
| Cold Prefill 2K/24K/128K/256K | 8,144/8,757/8,169/7,832 tok/s | **4,068/3,601/3,491/3,393 tok/s**（`--profile` 口径） | 见下注 |
| `POST /v1/nll` 精确 PPL | — | ppl=1.1920（91 tokens Python quicksort，379.4 ms） | 新端点 |
| 显存占用 | 2×512K 满配 | PagedKvPool 14.80 GiB + L2 2.00 GiB，GPU free 2.62/46.00 GiB | 8 槽不溢出 |

> 口径说明：Prefill 行两代口径不同（v0.10.0 为 HTTP 端到端冷 Prefill，v0.12.0-opt 为 `--profile` 内核口径），不可直比；并发行同为 HTTP 端到端。完整数据见 [`docs/benchmarks/`](docs/benchmarks/)。

**正确性自检**：`--test-kernels` 40 项 sm_110a 核全绿；`--test-parity` / `--test-batch4` 100% BIT-EXACT；`--test-mixed-agent`（6 slots × 524K）OVERALL PASS 100%；`[0-spill]` 编译门禁 PASS（`cuobjdump LOCAL:0`）。

### 快速开始（v0.12.0-opt 现役线）

```bash
# 1) 取源码与二进制
git clone -b release/v0.12.0-opt https://github.com/iSenlink06/pico-thor.git && cd pico-thor
# 或直接下载 Release 预编译二进制（免编译）：
curl -L -o pico-qwen4 https://github.com/iSenlink06/pico-thor/releases/download/v0.12.0-opt/pico-qwen4-v0.12.0-opt-sm110a
sha256sum pico-qwen4   # 应为 429b530bb333a91f4a15c4042f8acb08095ad5e0e037b9f69cc85ec97a0f95a2

# 2) CUDA 13 运行库（自包含；或走上游 setup 脚本按 sha256 自取）
bash scripts/setup_cuda13_thor.sh        # 支持 --offline-dir 离线安装

# 3) 权重就位（HF 开源，Apache-2.0）：
#    主模型  https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4
#    草稿器  https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent
#    在 .service / serve 脚本里设 PICO_MODEL_DIR / PICO_DFLASH2_DIR

# 4) 启动（8×524K 生产参数，务必带 PICO_HC4_L2_PIN=0）并验收
PICO_MAX_SLOTS=8 PICO_MAX_CONTEXT=524288 PICO_KV_RAM_CACHE_GB=2 PICO_EQSPEC=1 \
PICO_DENSE_DTYPE=fp8 PICO_KV_DTYPE=fp8 PICO_HUGEPAGES=23552 PICO_HC4_L2_PIN=0 \
./serve-qwen4.sh
curl -s localhost:8080/health   # {"status":"ok","model":"qwen4-35b"}
```

---

## 历史现役形态（v0.11.0-512k，2026-12-22）

上游 [tu95/pico-thor](https://github.com/tu95/pico-thor) v0.11.0 双引擎栈统一（pico-qwen4 + pico-muse 同仓）。本仓 `pico-512k/v0.11.0-512k/` 保留完整包；Release [`v0.11.0-512k-cu1351-thor`](https://github.com/iSenlink06/thor-llm/releases/tag/v0.11.0-512k-cu1351-thor)（`pico-qwen4-v0.11.0-512k-sm110a`）与 [`v0.11.0-vision-ampere-thor`](https://github.com/iSenlink06/thor-llm/releases/tag/v0.11.0-vision-ampere-thor)（pico-muse Thor sm_110a + Ampere sm_80 双件）。2×512K + `max_tokens=32768`。

## 历史现役形态（v0.10.0-512k + CUDA 13.5.1 + DFlash2-Agent，2026-12-16 重编译版）

| 维度 | 配置 |
|---|---|
| 引擎 | `pico-qwen4 v0.10.0-512k` 单原生 C++20 二进制（sha256 `ff333f82…`，`max_tokens` 默认 `32768`） |
| 视觉 | 引擎内置 27L BF16 ViT（`ldd` 零 nvinfer / TensorRT） |
| 投机 | **DFlash2-Agent**（`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`，754 MB，零额外 VRAM）+ P1 5 档动态词表 + P2 后缀自动机 + P3 动态树宽 |
| CUDA 底座 | CUDA 13.5.1 自包含 bundle：cudart 13.5.76 / cuBLAS(Lt) 13.11 / compat 620.81 |
| 并发 | **2 slots × 524,288 ctx**，`:8080` |
| 必设参数 | **`PICO_HC4_L2_PIN=0`**；**`PICO_KV_RAM_CACHE_GB=6`**（保留完整 6 GiB L2 RAM 前缀缓存） |

### v0.10.0-512k 实测数据（2026-12-15，sm_110a · 46 GiB 大页）

**升级对照（v0.9.0-512k → v0.10.0-512k + DFlash2-Agent + P1–P3）**：

| 档位 | v0.9.0-512k | **v0.10.0-512k** | 变化 |
|---|---|---|---|
| 4K code 1-slot（T=0, non-think） | 249.9 tok/s（AL 6.92） | **308.2–310.6 tok/s**（AL **8.83**） | **+23.3%~+24.3%** |
| 4K code 2-slot（T=0, non-think） | 374.3 agg / 190.5/slot | **397.8–401.2 agg** / 210.2–212.0/slot（AL **7.21**） | **+6.3%~+7.2%** |
| ~300K 1-slot（code, T=0） | 238.4（AL 7.11） | **262.9**（AL **8.53**） | **+10.3%** |
| Pi Agent 2-slot（effort=low） | — | **266.7 agg tok/s**（2/2 ok, max TTFT 102ms） | New |
| Cold Prefill 8K/32K/128K/256K | 8,446/8,753/8,145/7,783 | 8,144/8,757/8,169/7,832 tok/s | Parity |
| 近满窗捞针（500,574 tok） | 6,485.0 tok/s PASS | **6,351.4 tok/s**（TTFT=78.8s）PASS | 100% PASS |

**正确性自检**：Host `test_spec_tree` 3/3、`test_antiloop` 38/38；On-device `--test-kernels` 79/79、`--test-parity` 100% BIT-EXACT（含 26 层 rank-2 LoRA）。

> 口径说明：对照基线为 v0.9.0-512k（12-15 上线验收）；误用默认参数（`PICO_HC4_L2_PIN=5`）Prefill 会腰斩 ~58–59%——生产必设 `0`。
> 完整 A/B 基准与 L2_PIN 根因分析见 [`pico-512k/v0.10.0-512k/docs/BENCHMARKS_AND_L2_PIN_ANALYSIS.md`](pico-512k/v0.10.0-512k/docs/BENCHMARKS_AND_L2_PIN_ANALYSIS.md)。

**`max_tokens=32768` 重编译（2026-12-16）**：模型为 MoE（激活 ~3B），为输出质量思考模式设 `effort=high`（思考预算 16384）；旧默认 `max_tokens=4096` 会被思考阶段耗尽、盖掉输出上限（正文/工具调用被截断），故默认值加大到 `32768`。**仅改默认值，其余逻辑不动**。验收：三端点不传 `max_tokens` 时 slot 均为 `32768`；长生成跑满 `comp=32768`（`136.5 tok/s`）；`/api/bench` `329.5 tok/s`（TTFT 100.1 ms）无解码回归；`test_antiloop` 38/38、`test_spec_tree` 3/3 重验通过。详见 [`docs/2026-12-16_pico_v0100_512k_默认max_tokens调整32768重编译记录.md`](pico-512k/v0.10.0-512k/docs/2026-12-16_pico_v0100_512k_默认max_tokens调整32768重编译记录.md)。

### 快速开始（v0.10.0-512k 线）

```bash
# 1) 取包（本仓子目录或 Release 资产）
cd pico-512k/v0.10.0-512k
sha256sum -c SHA256SUMS.txt   # 44 件全过

# 2) CUDA 13 运行库（自包含；或走上游 setup 脚本按 sha256 自取）
bash scripts/setup_cuda13_thor.sh        # 支持 --offline-dir 离线安装

# 3) 权重就位（HF 开源，Apache-2.0）：
#    主模型  https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4
#    草稿器  https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent
#    在 .service / serve 脚本里设 PICO_MODEL_DIR / PICO_DFLASH2_DIR

# 4) 启动（务必带 PICO_HC4_L2_PIN=0 与 PICO_KV_RAM_CACHE_GB=6）并验收
PICO_HC4_L2_PIN=0 PICO_KV_RAM_CACHE_GB=6 ./scripts/serve-qwen4.sh
curl -s localhost:8080/health   # {"status":"ok","model":"qwen4-35b"}
```

### 历史现役形态（v0.9.0-512k + CUDA 13.5.1，2026-12-15 上线验收）

| 维度 | 配置 |
|---|---|
| 引擎 | `pico-qwen4 v0.9.0-512k` 单原生 C++20 二进制（HTTP/SSE + 内置 Web 测速/基准 UI，零 Python；sha256 `30277a9a…`） |
| 视觉 | 引擎内置 27L BF16 ViT（`ldd` 零 nvinfer / TensorRT） |
| 投机 | FP8 DFlash2 |
| CUDA 底座 | CUDA 13.5.1 自包含 bundle：cudart 13.5.76 / cuBLAS(Lt) 13.11 / compat 620.81 |
| 并发 | **2 slots × 524,288 ctx**，`:8080` |
| 必设参数 | **`PICO_HC4_L2_PIN=0`**（默认 `5` 的 18 MiB Persisting L2 Cache 与 compat 620.81 冲突，会把 Prefill 腰斩）；**`PICO_KV_RAM_CACHE_GB=6`**（保留完整 6 GiB L2 RAM 前缀缓存） |

### 实测数据（2026-12-15 上线验收，sm_110a · 46 GiB 大页 · GPU 锁频 1.53 GHz）

**升级对照（v0.6.0 基线 → v0.9.0-512k + CUDA 13.5.1 + `PICO_HC4_L2_PIN=0`）**：

| 档位 | v0.6.0 基线 | **v0.9.0-512k** | 变化 |
|---|---|---|---|
| 纯引擎 Decode 单路（4K） | 87.2 tok/s | **249.9 tok/s** | +186.6% |
| 4 并发聚合 Decode（4K） | 230.9 agg tok/s | **374.3 agg tok/s** | +62.1% |
| 20K Prefill（T=20480） | 9,307 tok/s | **8,446 tok/s**（8K 档） | -9.3% |
| 128K Prefill | 8,935 tok/s | **8,145 tok/s** | -8.8% |
| 256K Prefill | 8,521 tok/s | **7,783 tok/s** | -8.7% |
| 488K Prefill | — | **6,339 tok/s** | — |
| 近满窗捞针（~498K） | — | **6,485 tok/s**（捞针命中） | — |

**离线正确性自检**（`env -i` 零环境变量）：`--test-kernels` **63/63 PASS**、`--test-prefix-cache` **7/7 PASS**（bit-exact）、`--test-parity` **11/11 PASS**（100% bit-exact）、`--test-batch4` **4/4 PASS**。

> 口径说明：对照基线为 v0.6.0（12-10 GA 栈）；误用默认参数（`PICO_HC4_L2_PIN=5`）Prefill 会腰斩——生产必设 `0`。
> 完整算子级 profile 分解（embed/PLE/HC4/GDN30/QSA10/MoE40 逐算子耗时）见部署档案第五节。

### 快速开始（v0.9.0-512k 线）

```bash
# 1) 下载 Release 资产并解压
curl -L -o pico-v090-512k.tar.gz \
  https://github.com/iSenlink06/thor-llm/releases/download/v0.9.0-512k-cu1351-thor/pico-v090-512k-cu1351-engine-web-scripts.tar.gz
sha256sum pico-v090-512k.tar.gz   # 应为 6fefff1858197a0730579557ca3697bbd9ff51a2f432c182901b89c589fba54b
tar xzf pico-v090-512k.tar.gz -C /path/to/deploy && cd /path/to/deploy/pico-v090-cu1351
sha256sum -c RELEASE-SHA256SUMS.txt

# 2) CUDA 13 运行库（自包含；或走上游 setup 脚本按 sha256 自取）
bash scripts/setup_cuda13_thor.sh        # 支持 --offline-dir 离线安装

# 3) 权重就位（HF 开源，Apache-2.0）：
#    主模型  https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4
#    草稿器  https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
#    在 .service / serve 脚本里设 PICO_MODEL_DIR / PICO_DFLASH2_DIR

# 4) 启动（务必带 PICO_HC4_L2_PIN=0 与 PICO_KV_RAM_CACHE_GB=6）并验收
PICO_HC4_L2_PIN=0 PICO_KV_RAM_CACHE_GB=6 ./serve-qwen4.sh
curl -s localhost:8080/health   # {"status":"ok","model":"qwen4-35b"}
```

---

## 历史线

### v0.6.0 + CU13.5U1（2026-12-10）

> 以下为 v0.6.0 + CU13.5U1 形态的原始记录，保留作历史对照；现役形态以上节为准。

基于开源上游 [`tu95/pico-thor`](https://github.com/tu95/pico-thor)（v0.6.0, commit `d652f99`, MIT License）的**单原生 C++20 二进制**形态：HTTP/SSE + 内置 Web UI，零 Python，引擎内置 27L BF16 ViT，**不依赖 TensorRT**。部署与验收档案：[`DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md`](DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md)。

### v0.2.1 三进程（2026-12-07）

> 以下为 v0.2.1 + 自研多模态扩展形态的原始记录，保留作历史对照；现役形态以上节为准。

基于开源上游 [`tu95/pico-thor`](https://github.com/tu95/pico-thor)（v0.2.1, commit `d652f99`, MIT License）的**多模态扩展版本**：在上游纯 CUDA C++/PTX 文本引擎之上，合入 M-RoPE 三维位置编码、图像嵌入注入与多模态二进制 IPC 协议，并搭配**自研独立视觉编码守护进程 `qwen4-vision-worker`**（封装 TensorRT `Qwen3VLViTRunner`，非上游组件），实现 Thor（`sm_110a`）上的 **Qwen4-35B-A3B-NVFP4 + FP8 DFlash2 + 视觉理解 + 4×262K 上下文**完整能力。部署与验收档案：[`DEPLOY-RECORD-PICO-MM-V021-20261207.md`](DEPLOY-RECORD-PICO-MM-V021-20261207.md)。

---

## 目录结构

```
├── bin/                      # 预编译 AArch64 二进制（pico-qwen4-v090-512k + 历史线件）
├── src/                      # 完整源码：上游 pico-src/ + 自研 vision worker + server.py
├── patches/                  # pico-v090-512k-qsa.patch（512K 内核补丁）+ 历史线 patch
├── scripts/                  # thor05-qwen4-35b-v090-cu1351.service + 启动/验收脚本
├── docs/benchmarks/          # ★ v0.12.0-opt 实测数据与对比报告（2026-12-24）
├── v0.10.0-512k/             # v0.10.0-512k 完整包（二进制+源码tar+部署文档+基准+Web UI）
│   ├── bin/pico-qwen4.512k   #   预构建 sm_110a 二进制（sha256 ff333f82…，max_tokens=32768 重编译版）
│   ├── source/               #   完整补丁源码 tar.gz（含 32768 重编译改动）
│   ├── docs/                 #   BENCHMARKS_AND_L2_PIN_ANALYSIS.md + build log（初版+32768重编译）+ 上游文档 + 升级记录
│   ├── scripts/              #   serve/ensure_hugepages/prestart/install_service/setup_cuda13/thor_bench
│   ├── units/                #   systemd service 模板（已脱敏）
│   ├── web/                  #   内置 Web UI + Pi Agent 基准面板
│   ├── DEPLOY.md             #   部署指南（组件/参数/红线/验收，含 max_tokens=32768 说明）
│   ├── PROVENANCE.md         #   上游溯源 + 512K 补丁 diff + SHA256 台账
│   └── SHA256SUMS.txt        #   44 件全量校验
├── DEPLOY-RECORD-PICO-V090-512K-CU1351-20261215.md  # v0.9.0-512k 部署档案
├── DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md      # 历史线部署档案（v0.6.0 + CU13.5U1）
├── DEPLOY-RECORD-PICO-MM-V021-20261207.md           # 历史线部署档案（v0.2.1 三进程）
├── PICO-MULTIMODAL-COMPARISON-20261208.md           # 上游渊源链与社区 PR 逐项对比
├── NOT-REDISTRIBUTED.md      # 外部自备件清单 + 溯源链
└── SHA256SUMS.txt            # 全件校验
```

权重/引擎/运行库的获取渠道与就位路径：见 [`NOT-REDISTRIBUTED.md`](NOT-REDISTRIBUTED.md) 与部署档案第三节。

---

## License

- 上游 `pico-thor`：MIT License（`src/LICENSE` 保留副本）。
- 本仓二次开发部分（512K 内核补丁、多模态扩展、`qwen4-vision-worker`、`server.py` 扩展）：同以 MIT 向下游授权；版权归属行沿用上游 MIT 文本，二次开发作者署名见 git 提交历史。

## 致谢与上游

- [`tu95/pico-thor`](https://github.com/tu95/pico-thor) — Thor 上的纯 CUDA C++/PTX 推理引擎（本仓基线，现役 v0.12.0-opt；本仓 fork 分支 `release/v0.12.0-opt` 为源码主渠道）。其上游渊源：[`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) → [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)（纯 CUDA 零框架范式源头）→ `tu95/pico-thor`（Thor `sm_110a` 定制）；与社区原生 ViT 方案 PR [`tu95/pico-thor#2`](https://github.com/tu95/pico-thor/pull/2) 的逐项对比见 [`PICO-MULTIMODAL-COMPARISON-20261208.md`](PICO-MULTIMODAL-COMPARISON-20261208.md)。
- [`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent) — 推荐草稿器（754 MB，零额外 VRAM，80 张量同构替换）。
- [`NVIDIA TensorRT-Edge-LLM`](https://github.com/NVIDIA/TensorRT-Edge-LLM) — 历史线 `qwen4-vision-worker` 所封装的 `Qwen3VLViTRunner` 视觉运行时。
- 模型：`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2` 草稿器（RadixArk 发布，Apache-2.0）。
- 预构建引擎发布：本仓 [Release `v0.12.0-opt-a100-sm80`](https://github.com/iSenlink06/thor-llm/releases/tag/v0.12.0-opt-a100-sm80)（pico-muse A100 线）与 [iSenlink06/pico-thor Release `v0.12.0-opt`](https://github.com/iSenlink06/pico-thor/releases/tag/v0.12.0-opt)（Thor sm_110a 双引擎 + 官方对照件）。