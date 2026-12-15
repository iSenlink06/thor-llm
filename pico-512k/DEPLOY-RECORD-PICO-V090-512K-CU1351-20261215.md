# Thor `pico-qwen4 v0.9.0-512k` 512K 上下文生产部署档案（2026-12-15）

> **现役形态**：Thor05（sm_110a）上 **pico-qwen4 v0.9.0-512k 单原生 C++20 二进制**
> （CUDA 引擎 + HTTP/SSE API + 内置 Web 测速/基准 UI，零 Python）+
> **CUDA 13.5.1 全栈**（cudart 13.5.76 / cuBLAS(Lt) 13.11 / compat 620.81）+
> **FP8 DFlash2 投机** + **27L BF16 ViT**，**2 slots × 524,288 ctx**，`:8080` 对外。
> 本文替代 `DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md`（v0.6.0 + CU13.5U1 形态）成为
> **当前最新部署线**；v0.6.0 档案保留为历史对照。
>
> **上游**：[tu95/pico-thor-qwen4](https://github.com/tu95/pico-thor-qwen4) v0.9.0
> （2026-12-13 发布，CUDA 13.5.1 Upgrade + Wave S1–S3.5 High-Concurrency Kernels + Full Agent Protocol Coverage）。
> 上游渊源链不变：blaesus/dsgx10 → Picom-code/pico-dgx-ds4 → tu95/pico-thor-qwen4。
>
> **★ 512K 内核补丁**：基于上游 v0.9.0 源码，仅改动 `src/kernels/qsa.cu` 共 3 行，
> 解决 `>262,144` 上下文下的槽位缓冲上限与 16-bit group ID 打包溢出问题。
> 补丁文件：[`patches/pico-v090-512k-qsa.patch`](patches/pico-v090-512k-qsa.patch)。
>
> **★ 预构建引擎 Release**：本仓
> [Release `v0.9.0-512k-cu1351-thor`](https://github.com/isenlink/thor-pico-qwen4-mm/releases/tag/v0.9.0-512k-cu1351-thor)
> 挂有引擎二进制 + Web UI + 部署脚本打包件
> `pico-v090-512k-cu1351-engine-web-scripts.tar.gz`（34,325,291 B，sha256
> `6fefff1858197a0730579557ca3697bbd9ff51a2f432c182901b89c589fba54b`；
> 内含 `build/pico-qwen4.512k` sha256 `30277a9a…` 与板上现役件逐字节一致）。
> 按 `NOT-REDISTRIBUTED.md` 口径，CUDA 运行库/compat 不随 Release 分发。

---

## 一、与 v0.6.0 形态的关键差异（读旧档案前必看）

| 维度 | v0.6.0 + CU13.5U1（2026-12-10 档案） | **v0.9.0-512k + CU13.5.1（本文，现役）** |
|---|---|---|
| 上下文 | 4 slots × 262,144 ctx | **2 slots × 524,288 ctx** |
| KV RAM Cache | 6 GiB | 6 GiB（`--kv-ram-cache-gb 6`） |
| 大页池 | 50 GiB（25,600 页） | **46 GiB（23,552 页）** |
| CUDA 底座 | CU13.5U1（cudart 13.5.76 / cuBLAS 13.11.0.59 / compat 620.52） | **CU13.5.1**（cudart 13.5.76 / cuBLAS 13.11 / compat 620.81） |
| 内核补丁 | 无 | **`src/kernels/qsa.cu` 3 行补丁**（见第二节） |
| 二进制 SHA256 | `fb412df9…`（v0.6.0 官方构建） | `30277a9a…`（v0.9.0-512k 重编译） |
| 服务单元 | `thor-qwen4-35b-cu135u1.service` | **`thor05-qwen4-35b-v090-cu1351.service`** |

**v0.9.0-512k 起视觉仍走引擎内置 27L BF16 ViT**（无 TRT 依赖），与 v0.6.0 一致。

---

## 二、512K 内核补丁（`src/kernels/qsa.cu` 3 行）

基于上游 [tu95/pico-thor-qwen4](https://github.com/tu95/pico-thor-qwen4) v0.9.0（commit `5c3858a`），
仅改动 `src/kernels/qsa.cu` 共 3 行：

```diff
--- a/src/kernels/qsa.cu
+++ b/src/kernels/qsa.cu
@@ -6367,7 +6367,7 @@
-    const int idx_mode = (idx_mode_env < 0) ? ((max_groups > 2048) ? 7 : 6) : idx_mode_env;
+    const int idx_mode = (idx_mode_env < 0) ? ((max_groups > 2048 && max_groups <= 65536) ? 7 : 6) : idx_mode_env;

@@ -18845,7 +18845,7 @@
-constexpr size_t kQsaIdxScoreSlotFloats = (size_t)kDfBlock * 65536ull; // 2 MiB/slot (max_ctx=262144 -> 65536 groups)
+constexpr size_t kQsaIdxScoreSlotFloats = (size_t)kDfBlock * 131072ull; // 4 MiB/slot (supports up to max_ctx=524288 -> 131072 groups)

@@ -19651,7 +19651,7 @@
-constexpr size_t kQsaTreeScoreSlotFloats = (size_t)kMaxTreeNodes * 65536ull; // 4 MiB/slot (max_ctx=262144)
+constexpr size_t kQsaTreeScoreSlotFloats = (size_t)kMaxTreeNodes * 131072ull; // 8 MiB/slot (supports up to max_ctx=524288 -> 131072 groups)
```

**补丁说明**：
1. `idx_mode` 在 `max_groups > 65536` 时自动回退至 **Mode 6**（Lazy Survivor Buffering），避免 Mode 7 的 `(key<<16)|g_abs` 在 `>65536` 组（>256K）时发生 16-bit group ID 溢出；
2. `kQsaIdxScoreSlotFloats` 与 `kQsaTreeScoreSlotFloats` 从 `65536` 组扩至 `131072` 组（对应 `max_ctx=524288`），防止多槽位并发及树形投机路径越界。

**补丁文件**：[`patches/pico-v090-512k-qsa.patch`](patches/pico-v090-512k-qsa.patch)（sha256 `f8f5a5bb…`）。

---

## 三、组件与版本清单（板上实测）

| 组件 | 版本 / 内容 | 落点（板内） |
|---|---|---|
| 引擎二进制 | `pico-qwen4 v0.9.0-512k`（SHA `30277a9a…`） | `/zeekr_map/pico-v090-cu1351/build/pico-qwen4.512k` |
| 主模型 | Qwen4-35B-A3B-NVFP4（HF `RadixArk/Qwen4-35B-A3B-NVFP4`） | `/zeekr_data/models/qwen4-edgellm/ckpt` |
| 投机草稿 | FP8 DFlash2（HF `RadixArk/Qwen4-35B-A3B-Dflash2`） | `/zeekr_data/models/qwen4-dflash2` |
| 视觉 | 引擎内置 27L BF16 ViT（无独立组件） | — |
| CUDA 底座 | CU13.5.1：cudart 13.5.76 + cuBLAS 13.11 + compat 620.81（自包含） | `/zeekr_map/pico-v090-cu1351/cuda13/{rt,cublas,compat}/lib` |
| Web UI | 引擎内置（`--web-dir` 指向静态目录） | `/zeekr_map/pico-v090-cu1351/web` |
| 服务单元 | `thor05-qwen4-35b-v090-cu1351.service`（systemd，Restart=always） | `/etc/systemd/system/`（由 restore 链重装） |
| 大页 | `vm.nr_hugepages = 23552`（46 GiB） | `/etc/sysctl.d/99-zz-hugepages.conf` |

现役进程命令行（板上 `ps` 实测）：

```text
/zeekr_map/pico-v090-cu1351/build/pico-qwen4 --model /zeekr_data/models/qwen4-edgellm/ckpt \
  --dflash2 /zeekr_data/models/qwen4-dflash2 --kv-ram-cache-gb 6 --dense-dtype fp8 --kv-dtype fp8 \
  --max-slots 2 --max-context 524288 --serve-http --host 0.0.0.0 --port 8080 \
  --alias qwen4-35b --web-dir /zeekr_map/pico-v090-cu1351/web
```

---

## 四、加载方式（systemd unit 关键环境变量）

```ini
Environment=PICO_MODEL_DIR=/zeekr_data/models/qwen4-edgellm/ckpt
Environment=PICO_DFLASH2_DIR=/zeekr_data/models/qwen4-dflash2
Environment=PICO_DENSE_DTYPE=fp8
Environment=PICO_KV_DTYPE=fp8
Environment=PICO_MAX_SLOTS=2
Environment=PICO_MAX_CONTEXT=524288
Environment=PICO_ALIAS=qwen4-35b
Environment=PICO_HOST=0.0.0.0
Environment=PICO_PORT=8080
Environment=PICO_WEB_DIR=/zeekr_map/pico-v090-cu1351/web
Environment=PICO_DEFAULT_TEMPERATURE=0.3
Environment=PICO_DEFAULT_EFFORT=high
Environment=PICO_DEFAULT_PRESENCE_PENALTY=0.0
Environment=PICO_HUGEPAGES=23552
Environment=PICO_HC4_L2_PIN=0
Environment=PICO_KV_RAM_CACHE_GB=6
```

**必设参数**：
- **`PICO_HC4_L2_PIN=0`**：默认 `5` 的 18 MiB Persisting L2 Cache 与 compat 620.81 冲突，会把 Prefill 腰斩。
- **`PICO_KV_RAM_CACHE_GB=6`**：保留完整 6 GiB L2 RAM 前缀缓存（`2×512K` 档下 slots=11.60 GiB，GPU free=3.91/46.00 GiB）。

---

## 五、显存与系统资源占用对比

> 基础底座开销：`PLE 2-way cache = 2048 MiB`、主模型 40 层加载完毕 `VRAM = 20.01 GiB`、`27L BF16 ViT + Merger = 851.8 MiB` + `FP8 DFlash2`（权重+固定底座合计约 `21.34 GiB`）。

| 部署规格 | `--kv-ram-cache-gb` | KV Slots 显存 | L2 RAM Cache | HugePages 池剩余 | 主机 `MemAvailable` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`4×256K`（原基线）** | `6` | `12.50 GiB` | `6.00 GiB` | `1,528 / 23,552` | `8,362,048 kB` |
| **`2×512K`（推荐/已上线）** | `6` | `11.60 GiB` | `6.00 GiB` | `GPU free = 3.91 / 46.00 GiB`（`2,000 / 23,552` 页） | `8,101,428 kB` |
| **`3×512K`（高并发档）** | `2` | `17.41 GiB` | `2.00 GiB` | `GPU free = 2.09 / 46.00 GiB`（`1,072 / 23,552` 页） | `8,371,840 kB` |

---

## 六、详细性能实测数据

### 1. 热身 Decode 吞吐对比（`/api/bench`，`prompt_type=code`，`max_tokens=256`）

| 上下文档位 & 推理模式 | 并发 | `2×512K` 聚合 / 单路均值 (AL) | `3×512K` 聚合 / 单路均值 (AL) | 备注 |
| :--- | :---: | :--- | :--- | :--- |
| **4K (`~3,968 tok`)，T=0, non-thinking** | 1路 | `249.9` / `249.9` (AL 6.92) | `255.7` / `255.7` (AL 7.11) | TTFT `61 ms` |
| | 2路 | **`374.3`** / `190.5` (AL 6.92) | `360.6` / `187.1` (AL 6.74) | TTFT `69–73 ms` |
| | 3路 | — | **`397.3`** / `139.6` (AL 6.19) | TTFT `83 ms` |
| **4K (`~3,968 tok`)，T=0.3, thinking=True** | 1路 | `147.8` / `147.8` (AL 4.06) | `142.2` / `142.2` (AL 3.82) | TTFT `45 ms` |
| | 2路 | `201.9` / `107.9` (AL 3.76) | `217.2` / `123.8` (AL 4.20) | TTFT `68–72 ms` |
| | 3路 | — | **`257.3`** / `93.6` (AL 4.00) | TTFT `78 ms` |
| **~300K (`291,405 tok`)，T=0, non-thinking** | 1路 | `238.4` / `238.4` (AL 7.11) | `239.4` / `239.4` (AL 7.11) | TTFT `51 ms` |
| | 2路 | `216.0` / `109.6` (AL 4.78)\* | **`352.9`** / `177.7` (AL 7.01) | \*`2×512K` 含提前 EOS（共 344 tok） |
| | 3路 | — | `299.6` / `115.3` (AL 6.01)\* | \*`3×512K` 含提前 EOS（共 517 tok） |
| **~480K (`466,267 tok`)，T=0, non-thinking** | 1路 | `90.6` / `90.6` (AL 2.77)\* | **`227.3`** / `227.3` (AL 7.11) | \*`2×512K` 单路仅生成 83 tok 即 EOS |
| | 2路 | **`302.7`** / `160.5` (AL 6.56) | `297.3` / `159.4` (AL 6.48) | 均跑满 `512 tok`，TTFT `83–87 ms` |
| | 3路 | — | **`290.2`** / `105.4` (AL 5.61) | 跑满 `768 tok`，TTFT `101 ms` |

### 2. 单路冷 Prefill 扫档（`2×512K`，`/api/bench`）

| 目标档位 | 实测 `promptTokens` | `prefillTps` | `TTFT` | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| 8K | `7,931` | `8,446.4 tok/s` | `0.94 s` | — |
| 32K | `31,800` | `8,753.2 tok/s` | `3.64 s` | — |
| 128K | `127,307` | `8,144.6 tok/s` | `15.63 s` | — |
| 256K | `254,637` | `7,783.2 tok/s` | `32.72 s` | — |
| 384K | `381,967` | `6,793.3 tok/s` | `56.23 s` | — |
| 488K | `485,701` | `6,339.0 tok/s` | `76.63 s` | — |
| **近满窗捞针 (`~498K`)** | `509,690` | `6,485.0 tok/s` | `78.60 s` | Decode `157.3 tok/s`，**捞针命中** |

### 3. 多路满槽并发超 256K 冷 Prefill + 捞针（`/v1/chat/completions`，`T=0.3`，`max_tokens=160`）

| 并发规模 | 总输入量 | 各路 TTFT / 服务端分段耗时 | 总壁钟 | 捞针结果 |
| :--- | :--- | :--- | :---: | :---: |
| **`2×305,025 tok`** | ~610K | 第 1 路：`pf=42.08s / dec=5.13s (wall 47.21s)`<br>第 2 路：`pf=84.35s / dec=0.96s (wall 85.31s)` | **`85.31 s`** | 全部命中 |
| **`2×484,575 tok`** | ~969K | 第 1 路：`pf=76.55s / dec=5.88s (wall 82.44s)`<br>第 2 路：`pf=153.47s / dec=1.41s (wall 154.89s)` | **`154.89 s`** | 全部命中 |
| **`3×305,025 tok`** | ~915K | TTFT：`42.54s` / `86.64s` / `128.55s` | **`128.724 s`** | **3/3 精确命中** (`needle_hit: true`) |
| **`3×484,575 tok`** | ~1.45M | TTFT：`76.91s` / `155.72s` / `231.16s`（末路独立 decode `185.7 tok/s`） | **`232.023 s`** | **3/3 精确命中** (`needle_hit: true`) |

> **调度特征说明**：引擎对冷 Prefill 采用顺序调度，满槽同时打入超长文本时各路 TTFT 按单路 Prefill 线性叠加（约 `42 s/路 @ 305K`、`77 s/路 @ 485K`）；进入并发 Decode 阶段后，在 `~466K` 近满窗下仍保持 `290–303 tok/s` 的高聚合吞吐。

---

## 七、生产上线与持久化配置（2026-12-15 最终核验）

1. **当前服务配置（`2×512K` 已生效并常驻）**
   - 服务单元：`/etc/systemd/system/thor05-qwen4-35b-v090-cu1351.service`（已同步备份至 `/zeekr_map/pico-v090-cu1351/thor05-qwen4-35b-v090-cu1351.service`，原 `4×256K` 配置保留在 `thor05-qwen4-35b-v090-cu1351.service.4x256k.bak`）。
   - 核心参数：`PICO_MAX_SLOTS=2`、`PICO_MAX_CONTEXT=524288`、`PICO_KV_RAM_CACHE_GB=6`、`PICO_DENSE_DTYPE=fp8`、`PICO_KV_DTYPE=fp8`、`Restart=always`、`RestartSec=5`。
   - 二进制软链：`/zeekr_map/pico-v090-cu1351/build/pico-qwen4 -> pico-qwen4.512k`。
2. **开机自启与脏断电保护**
   - `systemctl is-active thor05-qwen4-35b-v090-cu1351`：**`active`**（PID `1388170`）。
   - `systemctl is-enabled thor05-qwen4-35b-v090-cu1351`：**`enabled`**（已写盘持久化于 `/mnt/rw_overlay/etc/systemd/system/multi-user.target.wants/`；旧版 `thor05-qwen4-35b-cu135u1.service` 已置为 `disabled`）。
   - `/zeekr_data/restore_overlay.sh` 第 `⑧` 节已更新（原文件备份于 `/zeekr_data/restore_overlay.sh.bak-20261215-v090-2x512k`，已通过 `bash -n` 校验）：当脏断电触发 `do_write_patch.sh` 恢复 overlay 时，将自动部署、启用并拉起 `thor05-qwen4-35b-v090-cu1351.service`（`2×512K`），不会回退旧版。
3. **接口实测核验**
   - `http://127.0.0.1:8080/health`：`{"status":"ok","model":"qwen4-35b","api_key":false}`
   - `http://127.0.0.1:8080/v1/models`：`max_model_len: 524288`
   - `http://127.0.0.1:8080/v1/chat/completions` 冒烟推理：返回 `OK-2X512K`（`finish_reason: stop`）

---

## 八、快速开始（现役线）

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

## 九、目录结构

```
├── bin/                      # 预编译 AArch64 二进制（pico-qwen4-v090-512k + 历史线件）
├── src/                      # 完整源码：上游 pico-src/ + 自研 vision worker + server.py
├── patches/                  # pico-v090-512k-qsa.patch（512K 内核补丁）+ 历史线 patch
├── scripts/                  # thor05-qwen4-35b-v090-cu1351.service + 启动/验收脚本
├── DEPLOY-RECORD-PICO-V090-512K-CU1351-20261215.md  # ★ 当前最新部署线（本文）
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
- 本仓二次开发部分（512K 内核补丁、`qwen4-vision-worker`、`server.py` 扩展）：同以 MIT 向下游授权；版权归属行沿用上游 MIT 文本，二次开发作者署名见 git 提交历史。

## 致谢与上游

- [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4) — Thor 上的纯 CUDA C++/PTX 推理引擎（本仓基线，现役 v0.9.0-512k）。其上游渊源：[`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) → [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)（纯 CUDA 零框架范式源头）→ `tu95/pico-thor-qwen4`（Thor `sm_110a` 定制）；与社区原生 ViT 方案 PR [`tu95/pico-thor-qwen4#2`](https://github.com/tu95/pico-thor-qwen4/pull/2) 的逐项对比见 [`PICO-MULTIMODAL-COMPARISON-20261208.md`](PICO-MULTIMODAL-COMPARISON-20261208.md)。
- [`NVIDIA TensorRT-Edge-LLM`](https://github.com/NVIDIA/TensorRT-Edge-LLM) — 历史线 `qwen4-vision-worker` 所封装的 `Qwen3VLViTRunner` 视觉运行时。
- 模型：`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2` 草稿器（RadixArk 发布，Apache-2.0）。
- 预构建引擎与 Web UI 发布：本仓 [Release `v0.9.0-512k-cu1351-thor`](https://github.com/isenlink/thor-pico-qwen4-mm/releases/tag/v0.9.0-512k-cu1351-thor)。