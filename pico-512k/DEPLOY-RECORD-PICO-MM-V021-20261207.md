# Thor `pico-thor-qwen4 v0.2.1` + 自研多模态视觉服务（`qwen4-vision-worker`）部署与验收档案（2026-12-07）

- **目标主机**：`Thor`（`<board>:8080`，NVIDIA DRIVE Thor `sm_110a`，64 GiB 统一内存）
- **编译宿主机**：`<build-host>`（`<build-host-lan>` / VPN 内网地址）
- **核心工程与源码目录（`<build-host>`）**：
  - 主工程（v0.2.1 + 多模态）：`<build-host>/Thor-pico-v021-mm-20261207/`（上游基线 `tu95/pico-thor-qwen4` commit `d652f99`）
  - 视觉 Worker 构建工程（v0.1 期保留）：`<build-host>/Thor-pico-mm-20261207/vision/`
  - 二进制与部署资料归档目录（`<build-host>`）：`<build-host>/Thor-pico-v021-mm-20261207/release-archive/`
  - 完整归档压缩包（`<build-host>`）：`<build-host>/Thor-pico-v021-mm-20261207/Thor-pico-v021-mm-release-20261207.tar.gz`
- **板上运行目录（`Thor`）**：`<board-data>/qwen4-pico/`
- **服务端口与对外模型名**：`http://<board>:8080`（`served_model_name = qwen4-35b`）
- **上游技术渊源（按时间脉络）**：
  - 源起 [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) → 核心源头 [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)（`Fork of blaesus/dsgx10`，4× DGX Spark DeepSeek V4.1 Flash 纯 CUDA 零框架引擎，支持 1M 上下文与图像）→ 本项目直接上游 [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4)（`v0.2.1` commit `d652f99`，原作者明确致谢参考 `pico-dgx-ds4` 架构针对 Thor `sm_110a` 深度定制）。
  - 本方案在 `tu95/pico-thor-qwen4 v0.2.1` 上通过外置自研 `qwen4-vision-worker` 实现多模态；社区另有一份原生纯 CUDA ViT 方案 PR [`tu95/pico-thor-qwen4#2`](https://github.com/tu95/pico-thor-qwen4/pull/2)（`9penny`），两者技术对比详见同目录 [`PICO-MULTIMODAL-COMPARISON-20261208.md`](PICO-MULTIMODAL-COMPARISON-20261208.md)。

---

## 一、背景与架构总览

Thor 原先运行 TRT EdgeLLM v0.12.0（`qwen4_http_server_mm_v5_ifb_step1`）。为在不损失 **256K 上下文** 与 **多模态视觉理解能力** 的前提下获得原生 Blackwell `sm_110a` NVFP4 + DFlash2 极速解码与更高并发，将 Thor 切换为 **`pico-thor-qwen4 v0.2.1`（文本引擎）+ `qwen4-vision-worker`（自研 TRT `Qwen3VLViTRunner` 视觉编码守护进程，非 `tu95/pico-thor-qwen4` 原生自带组件）+ `server.py`（合入自研多模态扩展）** 三进程协作架构：

1. **`qwen4-vision-worker`**（Unix Socket: `/tmp/qwen4-vision.sock`，自研独立视觉编码组件）
   - 基于 TensorRT 11.5.0.63 与 EdgeLLM `Qwen3VLViTRunner` 编写（源码 `qwen4_vision_worker.cpp`），复用 `visual.engine`（`<board-map>/qwen4-builder/engines-256k-mm-bs4-kv4096/visual`）与外置视觉权重（`<board-data>/qwen4-edgellm/ckpt`），通过 `ExposedQwen3ViT::encodeImages` 完成图像解码、预处理、`Qwen3VLViTRunner::infer` 推理，并将输出的 FP16 视觉特征转为 BF16（`hidden_size=2048`）及 `grid_thw`（`llmGridT, llmGridH, llmGridW, numTokens`）通过 Unix Socket 返回。
   - 仅占用 **`72.00 MiB`** GPU 上下文显存。
2. **`pico-qwen4`**（Unix Socket: `/tmp/pico-qwen4.sock`，`v0.2.1` + 多模态补丁 + `cu135lib` 直链）
   - 从 `<board-data>/qwen4-edgellm/ckpt` 直接加载 Raw Safetensors（40 层，`20.51 GiB`），并从 `<board-map>/qwen4-dflash2` 加载 FP8 DFlash2 投机解码器（`754M`，`--dense-dtype fp8 --kv-dtype fp8`）。
   - 配置 **`4 slots × 262,144 ctx`**（KV Cache `12.50 GiB`），支持 Continuous Batching、前缀缓存、M-RoPE 位置编码、`inject_image_embeds_bf16` 图像嵌入注入以及 `BREQ`/`MMREQ` 极速二进制 IPC 协议。
   - 实测启动加载耗时 **`16.66s`**，就绪后 GPU 剩余显存 **`16.31 / 52.00 GiB`**。
3. **`server.py`**（HTTP `0.0.0.0:8080`）
   - 轻量级 `asyncio` HTTP 服务，提供 OpenAI `/v1/chat/completions`、`/v1/responses`、Anthropic `/v1/messages`、`/v1/models` 与 `/health` 接口，支持流式 SSE 与并发请求，并通过 `VisionWorkerClient` + `expand_mm_tokens_and_mrope` 完成多模态 token 展开与 M-RoPE 坐标计算。

---

## 二、编译产物与校验清单（已保存归档）

所有编译产物均已收录于本仓 `thor-pico-v021-mm-release-20261207.tar.gz`（`release-archive/`），并与板上 `<board-data>/qwen4-pico/` 逐件同源：

| 文件名 | 大小 | SHA256 | 说明与编译来源 |
| --- | ---: | --- | --- |
| `pico-qwen4` | 23,755,192 B (23M) | `537b6f743938d98b82e4a7f554ec7e1149705a5b709925aa92c5db67d07a6b94` | `v0.2.1` + MRoPE/MMREQ + `cu135lib` 交叉编译产物（`build-cross/pico-qwen4`） |
| `qwen4-vision-worker` | 34,325,984 B (33M) | `062bc1b5edc8e819e81ea5ef861da178ac1138003e50d54f36c872400c16b1e2` | 自研 TRT 11.5 `Qwen3VLViTRunner` 视觉编码守护进程（`Thor-pico-mm-20261207/vision/qwen4-vision-worker`，非上游原生组件） |
| `server.py` | 82,541 B | `75ad67ab88c96c20950f4c87dcdf485bfcd580607a203f72e92a55fade55f331` | `v0.2.1` 多模态 HTTP 服务端（OpenAI + Anthropic + `VisionWorkerClient`） |
| `start-pico.sh` | 1,842 B | `60ba6781ffa8c4803afb81d17e125a22196d59814a3b742943287b6e07076bdd` | Thor 三进程启动脚本 |

---

## 三、核心补丁与交叉编译明细

### 1. `pico-qwen4`（`v0.2.1` 合入多模态与长输入修复）
基于 `tu95/pico-thor-qwen4`（`d652f99`），通过 `patch_v021.py` 修改了 11 个 C++/CUDA 源码与构建文件（完整 diff 已保存为 `release-archive/pico-v021-mm-source.patch`）：
- **CUDA 13.5 链接修复（`Makefile.cross`）**：
  - 优先链接 `<build-host>/Thor-pico-mm-20261207/cu135link`（指向 `<build-host>/trt1150-eval/boardpkg/cu135lib/` 的 `libcublas.so.13.10.0.20`、`libcublasLt.so.13.10.0.20`、`libcudart.so.13.5.37`），解决误链 CUDA 12.8 导致 `T >= 64` 时 NVFP4 `cublasLtMatmulAlgoGetHeuristic` 返回 `code=15` 的问题。
  - 编译工具链：`<build-host>/trt11-eval/cuda131-aarch64/toolkit/bin/nvcc`（CUDA `V13.1.115`）+ `/usr/bin/aarch64-linux-gnu-g++`（`13.3.0`），目标架构 `-gencode arch=compute_110a,code=sm_110a`。
- **Prefill 分块防崩溃修复**：将首块 prefill 上限从 `2048` 调整为 `512`，规避 `M=2048` 处 `cuBLASLt` heuristic 失效问题，使 `>2048` token 长提示词稳定通过 chunked prefill。
- **多模态注入与 M-RoPE 支持**：
  - `src/kernels/dense.cuh/.cu`：新增 `inject_image_embeds_bf16` CUDA kernel，将图像 BF16 嵌入按 `img_idx_map` 精确注入对应 `<|image_pad|>` token 位置。
  - `src/kernels/qsa.cuh/.cu`、`src/kernels/dflash2.cuh/.cu`、`src/kernels/moe_nvfp4.cu`：扩展 M-RoPE 3D 位置编码（`t, h, w`）与 `mrope_delta` 传递。
  - `src/engine.cuh/.cu`、`src/main.cu`：在保留 `v0.2.1` `BREQ` 高速二进制协议的同时，新增 `MMREQ` 多模态二进制请求协议与 `allow_prefix_cache` 控制（避免多模态请求错误命中纯文本前缀缓存）。

### 2. `server.py` 多模态扩展（`patch_v021_srv.py`）
- 增加视觉特殊 Token 映射：`TOK_VISION_START = 248053`、`TOK_VISION_END = 248054`、`TOK_IMAGE_PAD = 248056`。
- 新增 `VisionWorkerClient`（异步调用 `/tmp/qwen4-vision.sock`，支持多图批量编码，单次上限 64 张、单图 64 MiB）与 `expand_mm_tokens_and_mrope`。
- 兼容 OpenAI（`image_url` base64/URL）与 Anthropic（`image` base64）两种多模态消息格式，支持非流式与 SSE 流式（`MMREQ`）。

### 3. `qwen4-vision-worker` 编译命令（`Thor-pico-mm-20261207/vision/build_vision.sh`）
- 源码：`qwen4_vision_worker.cpp`（已同步备份至 `release-archive/qwen4_vision_worker.cpp`）。
- 链接 TRT 11.5.0.63（`<build-host>/trt1150-eval/extracted/TensorRT-11.5.0.63`）、EdgeLLM v0.12.0 静态库（`<build-host>/trt1150-eval/edge-plugin-build-trt1150-v0120/lib/libedgellmCore.a` 等）与 `libcutedsl_aarch64.a`（`sm_110`）。

---

## 四、Thor 板上运行时环境与启动配置

- **大页内存（`/etc/sysctl.d/99-zz-hugepages.conf`）**：
  - 配置 `vm.nr_hugepages = 26624`（`52 GiB`）；运行时 `HugePages_Total: 26624`, `HugePages_Free: 8295`（剩余 `MemAvailable: 2,251,252 kB`）。
- **板上依赖库目录（`<board-data>/deploy/cu13/`）**：
  - `cu135lib/`（`libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`）
  - `compat135/`
  - `trt1150lib/`
  - EdgeLLM 插件：`<board-data>/qwen4-edgellm/v0120bin/lib/libNvInfer_edgellm_plugin.so`
- **视觉引擎与模型权重目录**：
  - 视觉引擎：`<board-map>/qwen4-builder/engines-256k-mm-bs4-kv4096/visual/`（含 `visual.engine` `13M`、`config.json`、`preprocessor_config.json`、`processor_config.json`）
  - 主模型权重（Safetensors）：`<board-data>/qwen4-edgellm/ckpt`
  - DFlash2 草稿模型（FP8）：`<board-map>/qwen4-dflash2/`（`754M`）
  - 分词器与 Python 依赖：`<board-data>/qwen4-pico/tokenizer/`、`pylibs/`
- **启动脚本**：`<board-data>/qwen4-pico/start-pico.sh`（依次拉起 `qwen4-vision-worker` → `pico-qwen4` → `server.py`，日志位于 `<board-data>/qwen4-pico/logs/`：`qwen4-vision.log`、`pico-daemon.log`、`pico-server.log`）。

---

## 五、全量实测验收数据（2026-12-07）

### 1. 纯文本 / 并发 / 长上下文基线（`accept_v021.py`，23:51 执行）
| 测试项 | 实测结果 |
| --- | --- |
| `/health` 状态 | `status="ok"`, `model="qwen4-35b"`, `max_batch_size=4`, `in_flight_batching=true`, `multimodal=true`, `context_cache=true`, `streaming=true`, `max_context=262144` |
| **中文散文（`zh_prose`, 512 tok）** | **`82.1 t/s` dec**（`80.0 t/s` wall，TTFT `0.174s`，`pt=41`） |
| **代码生成（`code_1x`, `think=True`, 320 tok）** | **`120.0 t/s` dec**（`115.9 t/s` wall，TTFT `0.103s`，`pt=56`） |
| **代码生成（`code_1x`, `think=False`, 320 tok）** | **`168.6 t/s` dec**（`162.9 t/s` wall，TTFT `0.072s`，`pt=57`） |
| **结构化 JSON（`struct_1x`, `think=False`, 320 tok）** | **`193.8 t/s` dec**（`183.6 t/s` wall，TTFT `0.097s`，`pt=62`） |
| **4 路并发代码（`code_4x`, `4×256 tok`, `think=False`）** | **`228.9 t/s` 聚合**（`wall=4.47s`，单路 `60.9–64.0 t/s`） |
| **>2048 长输入预填充（`prompt=3930`）** | **`4,834 tok/s`**（`pf=813ms`，`wall=0.85s`，稳定输出 `'OK'`） |
| **权重加载时间** | **`16.66s`** |

### 2. 多模态专项全面检测（`accept_v021.py` + `test_mm_comprehensive.py`）
覆盖基础合成图、复杂真实图表/多面板图、非正方形横图 OCR、竖图+多图混输、OpenAI/Anthropic 流式 SSE 及并发多模态共 8 项实测，**全部通过**，且内核 `dmesg` 无 Xid 报错：

| 检测场景 | 接口与模式 | 输入特征 | 实测耗时 / Token | 识别与输出结论 |
| --- | --- | --- | --- | --- |
| 1. 合成几何图（`accept_v021.py`） | OpenAI `/v1/chat/completions`（非流式） | 448×448 PNG（蓝底红圆白描边+左上黄方块） | `wall=2.62s`（`pf=182ms, dec=2379ms`, `pt=233`） | 准确描述背景色、图形颜色与方位 |
| 2. 合成几何图（`accept_v021.py`） | Anthropic `/v1/messages`（非流式） | 448×448 PNG | `wall=0.73s`（`pf=132ms, dec=578ms`, `pt=231`） | `thinking` 与最终回答 `"红色"` 准确 |
| 3. **真实高密度图表/文字图** | OpenAI `/v1/chat/completions`（非流式） | `benchmarks.png`（原图 `2560×1480` → `1024×592` JPEG） | `wall=2.00s`（`pt=619, ct=200`） | 准确提取标题 `NVIDIA DRIVE Thor (Blackwell sm_110a · 263.2 GB/s) · Qwen4–35B–A3B–NVFP4 + FP8 DFlash2` 及引擎对比项 |
| 4. **真实多面板场景图** | OpenAI `/v1/chat/completions`（非流式） | `cmp_kitchen.jpg`（原图 `1840×850` → `1024×473` JPEG） | `wall=2.20s`（`pt=518, ct=160`） | 准确识别 4 栏标签（`REF 2.5D` / `2.5D kitchen` / `REF webtoon` / `webtoon kitchen`）及办公/厨房/画风差异 |
| 5. **非正方形横图 OCR + SSE** | OpenAI `/v1/chat/completions`（`stream=True`） | `720×360` PNG（蓝框黑字 `THOR-PICO-MM-2026`） | `wall=0.24s`, `TTFT=0.161s`（`pt=284, ct=13`） | 精确输出 `'THOR-PICO-MM-2026'` |
| 6. **单轮多图混输（竖图+方图）** | OpenAI `/v1/chat/completions`（非流式） | 2 张图同传（`360×720` 绿底黄三角 + `384×384` 洋红底白圆） | `wall=0.94s`（`pt=428, ct=84`） | 分别准确区分两张图的背景色与几何形状（验证多图 M-RoPE `grid_thw` H≠W 正常） |
| 7. **Anthropic 流式 SSE 识图** | Anthropic `/v1/messages`（`stream=True`） | `360×720` 竖图（绿底黄三角） | `wall=1.01s`, `TTFT=0.161s`（`in=277, out=61`） | 流式准确输出 `'三角形，黄色。'` |
| 8. **2 路并发多模态** | OpenAI `/v1/chat/completions`（2 线程并发） | 并发请求 1（真实图表 `benchmarks.png`）+ 并发请求 2（横图 OCR） | 总 `wall=1.52s`（`r1=1.41s, r2=1.52s`） | 双路均无死锁、无阻塞，结果完全正确 |

---

## 六、回滚方案（回退至 EdgeLLM `v5-ifb`）

若需从 `pico-thor-qwen4` 回退至 EdgeLLM `qwen4_http_server_mm_v5_ifb_step1`（同为 `4` 并发 + `256K` + 多模态）：
```bash
# 1. 停止 pico 三进程
pkill -f "<board-data>/qwen4-pico/server.py" || true
pkill -f "<board-data>/qwen4-pico/pico-qwen4" || true
pkill -f "<board-data>/qwen4-pico/[q]wen4-vision-worker" || true
sleep 3

# 2. 启动 EdgeLLM v5-ifb (8080)
cd <board-data>/qwen4-edgellm
setsid nohup bash ./start-cpp-server.sh > server-mm-v5-ifb-rollback.log 2>&1 < /dev/null &
```
