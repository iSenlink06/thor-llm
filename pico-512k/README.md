# thor-pico-qwen4-mm — pico-qwen4 生产部署线（NVIDIA DRIVE Thor, 纯 CUDA C++）

> ⚠️ **本仓已归档（2026-12-11），只读。** Qwen4-35B-A3B 生产部署线已完结——最终交付 =
> [Release `v0.6.0-cu135u1-thor`](https://github.com/isenlink/thor-pico-qwen4-mm/releases/tag/v0.6.0-cu135u1-thor)
> （预构建引擎二进制 + Web UI + 部署脚本，sha256 `10f638da…`，引擎件与生产现役逐字节一致）。
> 现役生产部署与后续演进见 **[isenlink/thor-edge-llm-cu13-trt](https://github.com/isenlink/thor-edge-llm-cu13-trt)**。
> 本仓内容（部署档案、历史线记录、License）保持原样可供查阅与下载。

---

> **一句话**：NVIDIA DRIVE Thor（sm_110a）上 **Qwen4-35B-A3B-NVFP4 + FP8 DFlash2 + 原生视觉**的**生产级部署仓**。
> 现役形态 = 上游 [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4) **v0.9.0-512k 单原生 C++20 二进制**
> （HTTP/SSE + 内置 Web UI，零 Python，引擎内置 27L BF16 ViT，**不依赖 TensorRT**）+ CUDA 13.5.1 全栈底座，**2×512K 上下文**。
> 历史形态（v0.6.0 + CU13.5U1 4×262K、v0.2.1 三进程 + 自研 TRT vision-worker 多模态扩展）保留在下方历史线一节。

---

## ★ 从这里开始

| 你想要 | 去哪 |
|---|---|
| **下载预构建引擎 + Web UI + 部署脚本** | **[Release `v0.9.0-512k-cu1351-thor`](https://github.com/isenlink/thor-pico-qwen4-mm/releases/tag/v0.9.0-512k-cu1351-thor)**（`pico-v090-512k-cu1351-engine-web-scripts.tar.gz`，34.3 MB，内含 `build/pico-qwen4.512k` sha256 `30277a9a…` 与生产现役件逐字节一致） |
| 看现役部署怎么装的（组件/环境变量/踩坑） | [`DEPLOY-RECORD-PICO-V090-512K-CU1351-20261215.md`](DEPLOY-RECORD-PICO-V090-512K-CU1351-20261215.md)（含 512K 内核补丁 3 行 diff 与 `PICO_HC4_L2_PIN=0` 根因） |
| 看现役实测速度 | [现役实测数据](#现役实测数据2026-12-15-上线验收) |
| 查哪些东西不随仓发布、去哪取 | [`NOT-REDISTRIBUTED.md`](NOT-REDISTRIBUTED.md) |
| 了解历史线（v0.6.0 + CU13.5U1、v0.2.1 三进程多模态扩展） | [历史线](#历史线) |
| 上游源码与渊源 | [致谢与上游](#致谢与上游) |

---

## 现役形态（v0.9.0-512k + CUDA 13.5.1，2026-12-15 上线验收）

| 维度 | 现役配置 |
|---|---|
| 引擎 | `pico-qwen4 v0.9.0-512k` 单原生 C++20 二进制（HTTP/SSE + 内置 Web 测速/基准 UI，零 Python；sha256 `30277a9a…`） |
| 视觉 | 引擎内置 27L BF16 ViT（`ldd` 零 nvinfer / TensorRT） |
| 投机 | FP8 DFlash2 |
| CUDA 底座 | CUDA 13.5.1 自包含 bundle：cudart 13.5.76 / cuBLAS(Lt) 13.11 / compat 620.81 |
| 并发 | **2 slots × 524,288 ctx**，`:8080` |
| 必设参数 | **`PICO_HC4_L2_PIN=0`**（默认 `5` 的 18 MiB Persisting L2 Cache 与 compat 620.81 冲突，会把 Prefill 腰斩）；**`PICO_KV_RAM_CACHE_GB=6`**（保留完整 6 GiB L2 RAM 前缀缓存） |

### 现役实测数据（2026-12-15 上线验收，Thor05 · sm_110a · 46 GiB 大页 · GPU 锁频 1.53 GHz）

**升级对照（v0.6.0 基线 → v0.9.0-512k + CUDA 13.5.1 + `PICO_HC4_L2_PIN=0`）**：

| 档位 | v0.6.0 基线 | **v0.9.0-512k（现役）** | 变化 |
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

### 快速开始（现役线）

```bash
# 1) 下载 Release 资产并解压
curl -L -o pico-v090-512k.tar.gz \
  https://github.com/isenlink/thor-pico-qwen4-mm/releases/download/v0.9.0-512k-cu1351-thor/pico-v090-512k-cu1351-engine-web-scripts.tar.gz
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

基于开源上游 [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4)（v0.6.0, commit `d652f99`, MIT License）的**单原生 C++20 二进制**形态：HTTP/SSE + 内置 Web UI，零 Python，引擎内置 27L BF16 ViT，**不依赖 TensorRT**。部署与验收档案：[`DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md`](DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md)。

### v0.2.1 三进程（2026-12-07）

> 以下为 v0.2.1 + 自研多模态扩展形态的原始记录，保留作历史对照；现役形态以上节为准。

基于开源上游 [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4)（v0.2.1, commit `d652f99`, MIT License）的**多模态扩展版本**：在上游纯 CUDA C++/PTX 文本引擎之上，合入 M-RoPE 三维位置编码、图像嵌入注入与多模态二进制 IPC 协议，并搭配**自研独立视觉编码守护进程 `qwen4-vision-worker`**（封装 TensorRT `Qwen3VLViTRunner`，非上游组件），实现 Thor（`sm_110a`）上的 **Qwen4-35B-A3B-NVFP4 + FP8 DFlash2 + 视觉理解 + 4×262K 上下文**完整能力。部署与验收档案：[`DEPLOY-RECORD-PICO-MM-V021-20261207.md`](DEPLOY-RECORD-PICO-MM-V021-20261207.md)。

---

## 目录结构

```
├── bin/                      # 预编译 AArch64 二进制（pico-qwen4-v090-512k + 历史线件）
├── src/                      # 完整源码：上游 pico-src/ + 自研 vision worker + server.py
├── patches/                  # pico-v090-512k-qsa.patch（512K 内核补丁）+ 历史线 patch
├── scripts/                  # thor05-qwen4-35b-v090-cu1351.service + 启动/验收脚本
├── DEPLOY-RECORD-PICO-V090-512K-CU1351-20261215.md  # ★ 当前最新部署线（v0.9.0-512k + CUDA 13.5.1）
├── DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md      # 历史线部署档案（v0.6.0 + CU13.5U1）
├── DEPLOY-RECORD-PICO-MM-V021-20261207.md           # 历史线部署档案（v0.2.1 三进程）
├── PICO-MULTIMODAL-COMPARISON-20261208.md           # 上游渊源链与社区 PR 逐项对比
├── NOT-REDISTRIBUTED.md      # 外部自备件清单 + 溯源链
└── SHA256SUMS.txt            # 全件校验
```

权重/引擎/运行库的获取渠道与就位路径：见 [`NOT-REDISTRIBUTED.md`](NOT-REDISTRIBUTED.md) 与部署档案第三节。

---

## License

- 上游 `pico-thor-qwen4`：MIT License（`src/LICENSE` 保留副本）。
- 本仓二次开发部分（512K 内核补丁、多模态扩展、`qwen4-vision-worker`、`server.py` 扩展）：同以 MIT 向下游授权；版权归属行沿用上游 MIT 文本，二次开发作者署名见 git 提交历史。

## 致谢与上游

- [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4) — Thor 上的纯 CUDA C++/PTX 推理引擎（本仓基线，现役 v0.9.0-512k）。其上游渊源：[`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) → [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)（纯 CUDA 零框架范式源头）→ `tu95/pico-thor-qwen4`（Thor `sm_110a` 定制）；与社区原生 ViT 方案 PR [`tu95/pico-thor-qwen4#2`](https://github.com/tu95/pico-thor-qwen4/pull/2) 的逐项对比见 [`PICO-MULTIMODAL-COMPARISON-20261208.md`](PICO-MULTIMODAL-COMPARISON-20261208.md)。
- [`NVIDIA TensorRT-Edge-LLM`](https://github.com/NVIDIA/TensorRT-Edge-LLM) — 历史线 `qwen4-vision-worker` 所封装的 `Qwen3VLViTRunner` 视觉运行时。
- 模型：`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2` 草稿器（RadixArk 发布，Apache-2.0）。
- 预构建引擎与 Web UI 发布：本仓 [Release `v0.9.0-512k-cu1351-thor`](https://github.com/isenlink/thor-pico-qwen4-mm/releases/tag/v0.9.0-512k-cu1351-thor)。
