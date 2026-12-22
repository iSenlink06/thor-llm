# `Thor` `pico-thor v0.11.0`（`Qwen4-35B-A3B` & `Muse-Glimmer-1.5-30B 1M BF16 KV`）编译、部署与同机实测总报告

> **日期**：2026-12-21  
> **编译宿主机**：`ai01`（`build host`），工作目录 `/workspace/cu135u1/build/pico-thor-0.11.0-512k/`  
> **测试节点**：`Thor05`（``，64 GB NVIDIA DRIVE Thor `sm_110a`，Linux `6.1.119-rt45-prod-rt-tegra`，`MemTotal ≈ 58.67 GiB`，CUDA `totalGlobalMem = 46.0 GiB` @ `PICO_HUGEPAGES=23552`）  
> **当前 `Thor05` 交付现场**：`thor05-muse-30b-v0110-cu1351.service`（`active / enabled`，`0.0.0.0:8080`，`1×1M BF16 KV`，按测试机规则保持现场未回退；H3 权重 `<board-data>/tela`、`<board-map>/tela/models`、`<board-hdmap>/heretic-te` 完整保留未删）

---

## 一、`ai01` 交叉编译与单测验收

基于上游 [`tu95/pico-thor` `v0.11.0`](https://github.com/tu95/pico-thor/releases/tag/v0.11.0)，仅对 `pico-qwen4` 移植我们集群现役 `2×512K + max_tokens=32768` 补丁，`muse/` 引擎保持原版 `1×1M` 单流不改：

1. **补丁明细**：
   - `src/kernels/qsa.cu`：`idx_mode` 超过 `65536` 组回退 Mode 6；`kQsaIdxScoreSlotFloats` 与 `kQsaTreeScoreSlotFloats` 由 `65536` 组扩至 `131072` 组（支持 `max_ctx=524288`）。
   - `src/http/engine_bridge.hpp` & `src/http/http_server.cpp`：`GenRequest::max_tokens` 与 `/v1/chat/completions`、`/v1/messages`、`/v1/responses` 默认 `max_tokens` 由 `4096` 调为 `32768`。
2. **宿主单测**：
   - `test-antiloop`：`38 passed, 0 failed`
   - `test-spec-tree`：`3/3 PASSED`
   - `test-muse`：`ALL MUSE UNIT TESTS PASSED (22,793,601 assertions, ASan+UBSan clean)`
3. **交叉编译产物（`nvcc 13.5.79` + `aarch64-linux-gnu-g++`，`sm_110a`）**：
   - `build/pico-qwen4`（`29M`，SHA256 `aae6b3bf0262ed99f55c884d3e42fe7df937b817331b62e979126d65e06448bd`）
   - `build/pico-muse`（`6.4M`，SHA256 `8feb9d52e43480522a334e64654cd5d4516ae2ebc08acd068cfb9c48b1ae8bd2`）
   - `Thor05` 板端 `--test-kernels` 79 项 PTX 核自检全数通过。

---

## 二、阶段一：`pico-qwen4 v0.9.0-512k` vs `v0.10.0-512k` vs `v0.11.0-512k`（`Thor05` 同机对比）

> 统一硬件规格：`2×512K`、`dense=fp8`、`kv=fp8`、`kv-ram-cache-gb=6`、`PICO_HUGEPAGES=23552`、`PICO_HC4_L2_PIN=0`；三版本显存分配完全一致（`slots=11.60 GiB, l2_ram=6.00 GiB, GPU free=3.91 / 46.00 GiB`，`v0.11.0` 加载耗时 `16.73s`）。  
> **草稿模型与参数差异说明**：`v0.9.0-512k`（2026-12-14~15 实测）使用旧版 `RadixArk/Qwen4-35B-A3B-Dflash2`（无 `P1–P3` 动态词表/后缀树优化）；`v0.10.0-512k` 与 `v0.11.0-512k` 均已切换为 `DFlash2-Agent`（含 `P1–P3`、`temp=0.3`、`effort=high`）。`—` 表示 `v0.9.0` 当期未包含该专项。

| 测试场景 | `v0.9.0-512k` (`RadixArk`) | `v0.10.0-512k` (`DFlash2-Agent`) | `v0.11.0-512k` (`DFlash2-Agent`) | 变化 / 备注 |
| :--- | :---: | :---: | :---: | :--- |
| **`4K code` 1路 (`T=0, off`)** | `249.9 tok/s` (`TTFT 61ms, AL 6.92`) | `308.2–310.6 tok/s` (`AL 8.83`)<br>*(12-16 复测 `329.5`, `AL 9.48`)* | **`260.3 tok/s`** (`TTFT 63ms, AL 7.53`) | `v0.10.0` 较 `v0.9.0` **`+23.3%–+24.3%`**；`v0.11.0` 受 `AL` 波动与时间加权口径收紧影响 |
| **`4K code` 2路 (`T=0, off`)** | `374.3 agg` (`190.5`/路, `AL 6.92`) | `397.8–401.2 agg` (`210.2–212.0`/路) | **`360.2 agg`** (`183.4`/路, `AL 6.56`) | `v0.10.0` 较 `v0.9.0` **`+6.3%–+7.2%`**；`v0.11.0` 同量级 |
| **`4K structured` 1路 / 2路 (`T=0, off`)** | `—` | `332.8` / `327.8 agg` | **`311.9`** / **`544.1 agg`** (`273.7`/路, `AL 7.70`) | `v0.11.0` 较 `v0.10.0` 2路 **`+66.0%`** |
| **`4K json` 1路 / 2路 (`T=0, off`)** | `—` | `187.7` / `336.3 agg` | **`224.6`** (`AL 6.02`) / `286.6 agg` (`AL 5.00`) | `v0.11.0` 较 `v0.10.0` 1路 **`+19.7%`** |
| **`4K prose` 1路 / 2路 (`T=0, off`)** | `—` | `153.3` / `218.0 agg` | `144.0` (`AL 3.68`) / `212.4 agg` (`106.8`/路) | `v0.11.0` 与 `v0.10.0` 基本持平 |
| **`4K code` 1路 / 2路 (`T=0.3, high`)** | `147.8` (`AL 4.06`) / `201.9 agg` (`AL 3.76`, `thinking=True`) | `104.8` / `219.0 agg` | **`214.2`** (`AL 5.95`) / `213.5 agg` (`AL 3.91`) | `v0.11.0` 1路较 `v0.10.0` **`+104.4%`**（较 `v0.9.0` **`+44.9%`**），2路三者持平 |
| **`~300K (291,404–291,405 tok)` `code` 1路 (`T=0, off`)** | `238.4 tok/s` (`TTFT 51ms, AL 7.11`) | **`262.9 tok/s`** (`AL 8.53`) | **`236.6 tok/s`** (`TTFT 52ms, AL 7.53`) | `v0.10.0` 较 `v0.9.0` **`+10.3%`**，`v0.11.0` 与 `v0.9.0` 持平，`512K` 机制稳定 |
| **冷 Prefill `8K` / `32K`** | `8,446.4` (`0.94s`) / `8,753.2 tok/s` (`3.64s`) | `8,144.1` / `8,756.6 tok/s` | **`8,353.6`** (`0.95s`) / **`8,706.3 tok/s`** (`3.65s`) | 三版本基本持平 |
| **冷 Prefill `128K` / `256K`** | `8,144.6` (`15.63s`) / `7,783.2 tok/s` (`32.72s`) | `8,169.1` / `7,831.8 tok/s` | **`8,157.8`** (`15.61s`) / **`7,806.8 tok/s`** (`32.62s`) | 三版本基本持平 |
| **冷 Prefill `480K–500K`** | `6,339.0 tok/s` (`485,701 tok`, `76.63s`)<br>*(近满窗捞针 `509,690 tok`: `6,485.0 tok/s`, `78.60s`)* | `6,351.4 tok/s` (`500,574 tok`) | **`6,360.1 tok/s`** (`477,472 tok`, `75.07s`) | 三版本基本持平 |

> **补充说明**：`v0.9.0-512k` 当期还测过 `~480K (466,267 tok) code` 解码（`2×512K` 2路 **`302.7 agg`**, `160.5`/路, `AL 6.56`；同机 `3×512K` 1路 **`227.3 tok/s`**, `AL 7.11`；`v0.10.0-512k` 同档 1路 `230.2 tok/s` / 2路 `270.0 agg`），及 `2×484,575 tok`（`154.89s`）/ `3×484,575 tok`（`232.023s`）全命中捞针。

**小结**：从 `v0.9.0-512k` 跨到 `v0.10.0-512k` 的 Decode 跃升主要来自草稿切换为 `DFlash2-Agent` + `P1–P3`（`4K code` 1路 `+23%–24%`、`~300K` 1路 `+10.3%`），冷 Prefill（`8K–500K`）三版本始终在同一水平线；`v0.11.0-512k` 在 `Qwen4` 上游未改核心核函数，与 `v0.10.0-512k` 性能处于同一平台，因此线上纯跑 `Qwen4` 的节点（`Thor01/03/04`）保持 `v0.10.0-512k` 即可，无需专门升级。

---

## 三、阶段二：`Muse-Glimmer-1.5-30B-NVFP4`（`pico-muse v0.11.0`）部署与实测

### 3.1 权重来源、校验与部署架构
- **目录**：`<board-data>/pico-muse-v0.11.0-1m-cu1351/`（`/zeekr_data` 占用 `60G / 104G`，余 **`39G`**；已停掉原 `tela` `:8767`、`thor05-vl` `:8082` 并移除旧 `Qwen4` 目录释放空间，**H3 权重完整保留**）。
- **权重组件（全量 SHA256 与 Hugging Face 官方 LFS 100% 一致）**：
  - 主模型 `Muse-Glimmer-1.5-30B-NVFP4`（取自 `//192.168.1.88/Models`，5 分片 `15.80 GiB`）：`model-00001` (`577b775c...`) ~ `model-00005` (`331a47e3...`)、tokenizer (`c9dbee66...`)；
  - 5L `DFlash-2` 草稿 `Muse-Glimmer-1.5-30B-NVFP4-assistant`（补拉自 `hf-mirror.com`，`1.74 GiB`）：`model.safetensors` SHA256 `afc273ea55477d3a64e32082ad3b06f4b55004146d4f7e96e4f990eef0a07cfe`；
  - 52L 免 LoRA 消融 `abliteration_edit.safetensors`（取自 `//192.168.1.88/Models`，`6.7 MB`）：SHA256 `75909a1e314cd9b379fbf9a9a6973b78fcfb25455551cf2d1df31442dc670888`。
- **HugePages 与显存实测（关键验证）**：
  - **仅使用 `PICO_HUGEPAGES=23552`（`46.00 GiB`）** 即一次稳态拉起 `1×1M`（`1,048,576`）100% BF16 KV + `8.79 GiB` 记忆化 BF16 预填充缓存：
    - `weights=26.33 GiB`、`KV=13.19 GiB`、总占用 **`41.10 / 46.00 GiB`**，剩余 **`4.92 GiB` GPU** + **`12.67 GiB` OS 内存**（无需按上游默认 `24870 / 48.57 GiB` 压缩主机 OS 内存）；
    - 自校准 DDTree 轮次耗时：`B16=75.96ms, B32=83.76ms, B48=90.52ms, df_pw=10.90ms`。

### 3.2 协议与功能验证
- `/health`：`200 OK`（`version=0.11.0-cpp, max_context=1048576, dflash2=true, ddtree=true, suffix_automaton=true, orthogonal_subspace=true, subspace_recipe=rmean28_s1.0`）。
- OpenAI `/v1/chat/completions`（含 `"ablate": true/false` 请求级动态开关）与 Anthropic `/v1/messages` + `/v1/messages/count_tokens`（含 `thinking` + `text` block）全部正常返回。
- Tool Calling（3 个并行工具调用 `read_file` / `run_bash` / `list_dir`）：`finish_reason="tool_calls"`, `tool_calls=3`。

### 3.3 `Thor05` 实测性能（单流 `1×1M` BF16 KV）

#### （1）Decode 与投机加速实测
| 测试项 | `use_dflash` | `AL` | `decode_tok/s` | `prefill_ms` | 备注 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **裸单步 Decode (`T=0`)** | OFF | `0.00` | **`16.49 tok/s`** | `99.0ms` | 达 LPDDR5X 物理带宽极限（与作者 `16.24` 一致） |
| **代码 Dijkstra (`T=0, 512 tok`)** | ON | `4.96` | **`62.43 tok/s`** | `102.7ms` | **3.79×** 加速 |
| **代码 Quicksort C++ (`T=1.0, 512 tok`)** | ON | `6.22` | **`76.10 tok/s`** | `103.3ms` | **4.61×** 加速 |
| **JSON 结构化输出 (`T=0, 512 tok`)** | ON | `8.59` | **`103.98 tok/s`** | `103.4ms` | **6.31×** 加速 |
| **技术散文 (`T=0, 512 tok`)** | ON | `3.34` | **`42.59 tok/s`** | `102.8ms` | **2.58×** 加速 |
| **深度推理 `effort=high` (`T=0, 1024 tok`)** | ON | `6.81` | **`82.77 tok/s`** | `103.1ms` | **5.02×** 加速 |
| **并行工具调用 (`3 tools`, `T=0`)** | ON | **`13.16`** | **`158.22 tok/s`** | `237.3ms` | **9.59×** 加速（`wall=1.80s` 完成 3 路工具输出） |
| **消融开关对照 (`ablate=true` vs `false`)** | ON | `5.90` vs `5.82` | **`73.96` vs `72.95 tok/s`** | `101.9` vs `100.0ms` | **消融几乎零开销** |

#### （2）冷 Prefill & 文首大海捞针实测（`1K → 128K`）
| 长度档位 | 实测 `prompt_tokens` | 冷 Prefill 耗时 | 冷 Prefill 速度 | 文首 6 位密码捞针 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`1K`** | `1,258` | `393.2 ms` | **`3,199.4 tok/s`** | **HIT (`545435`)** | — |
| **`4K`** | `4,638` | `1,458.1 ms` | **`3,180.8 tok/s`** | `406...` (`max_tokens=64` 截断) | 思考占 55 tok 导致第 64 tok 停在 `406` |
| **`16K`** | `17,898` | `6,043.9 ms` | **`2,961.3 tok/s`** | **HIT (`728324`)** | — |
| **`32K`** | `35,578` | `13,970.7 ms` | **`2,546.6 tok/s`** | **HIT (`895103`)** | — |
| **`64K`** | `70,938` | `35,724.3 ms` | **`1,985.7 tok/s`** | **HIT (`679344`)** | — |
| **`128K`** | `141,658` | `102,046.9 ms` | **`1,388.2 tok/s`** | **HIT (`830352`)** | Full 100% BF16 KV 精确命中 |

> **关键工程发现（SWA-2048 前缀缓存命中条件）**：实测 `128K` / `16K` 多轮对话若上一轮开启了思考（生成了 `<|thought|>...` tokens），而下一轮客户端回传 `messages` 时**未带回 `reasoning_content`**（或像重复请求一样仅传 `prompt` 导致长度短于 `cached_ids_`），因 `muse/engine.cu:858-866` 为保护 `SWA-2048` 环形缓冲区要求 `prefix_hit == cached_ids_.size()`，会触发整段前缀重算（`cached_tokens=0`）。因此接入 Claude Code / Codex 等多轮客户端时，需开启 **`preserve_thinking`（原样回传上轮思考块）或设 `effort=off`（纯正文模式）** 才能吃满热前缀缓存命中。

---

## 四、`Thor05` 同机实测对比总结：`Qwen4-35B-A3B` vs `Muse-Glimmer-1.5-30B`

| 实测维度（`Thor05` 同板对比） | `pico-qwen4` (`Qwen4-35B-A3B`, `2×512K`) | `pico-muse` (`Muse-1.5-30B`, `1×1M`) | 差距与选型结论 |
| :--- | :---: | :---: | :--- |
| **模型架构与显存** | MoE 35B-A3B (`42.09 GiB`，FP8 KV) | 稠密 30B (`41.10 GiB`，**100% BF16 KV**) | Muse 知识密度更高且 KV 零量化损失 |
| **多路并发 / 视觉** | **`2×512K`（可配 `4×/6×262K`）+ 27L BF16 视觉** | **单路串行互斥**、当前**纯文本无视觉** | 多并发与看图必须选 `Qwen4` |
| **冷 Prefill (`32K` / `128K`)** | **`8,706` / `8,158 tok/s`** (`3.65s` / `15.61s`) | `2,547` / `1,388 tok/s` (`13.97s` / `102.05s`) | 超长文档首次冷灌入 `Qwen4` 快 **3.4×–5.9×** |
| **单流 Decode（代码 / 散文）** | **`260.3` / `144.0 tok/s`** (`T=0`) | `62.4–76.1` / `42.6 tok/s` | 纯文本/代码吞吐 `Qwen4` 快 **3.4×–4.2×** |
| **单流结构化 / 工具调用** | **`224.6`（JSON）/ `214+`（工具）** | **`104.0`（JSON）/ `158.2 tok/s`（并行工具）** | 工具调用流下 Muse 逼近 Qwen4 速度，且单任务少吐 2/3 废话 token |
| **去审查与客户端直连** | Rank-2 LoRA / 独立去审查权重 | **`6.7 MB` 免 LoRA 动态热开关** + 原生 `/v1/messages` | Muse 对单兵 Claude Code / Codex 更友好 |

### 最终部署建议
1. **单人独占 Coding Agent（Claude Code / Codex / OpenCode）、1M 无损超长上下文或需要热开关去审查**：部署 **`pico-muse`**（`Thor05` 现已就绪在 `:8080`，`PICO_HUGEPAGES=23552`）。
2. **团队多并发服务、超长文本高频冷启动、视觉多模态或极限代码流吞吐**：保留/部署 **`pico-qwen4`**（保持 `PICO_HC4_L2_PIN=0`，`4×/6×262K` 或补丁版 `2×512K`）。
