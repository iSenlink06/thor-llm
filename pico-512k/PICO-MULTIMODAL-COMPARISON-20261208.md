# `pico-thor-qwen4` 技术渊源与多模态方案对比分析（2026-12-08）

---

## 一、上游技术渊源与演进脉络

本项目的技术栈并非孤立出现，其核心「纯 CUDA C++/PTX、零 PyTorch/零 `transformers`、直接加载原始权重、静态 KV + 前缀缓存」设计理念一脉相承：

1. **源起项目：[`blaesus/dsgx10`](https://github.com/blaesus/dsgx10)**
   - 最早面向 NVIDIA DGX Spark（GB10）的底层纯 CUDA 推理实现之一。
2. **核心源头：[`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)**（`Fork of blaesus/dsgx10`，2026-11 发布）
   - 面向 4× DGX Spark 上的 **DeepSeek V4.1 Flash**：实现单用户 90/144 tok/s（对话/代码）、16 用户并发 376 tok/s、1M 上下文以及原生图像（images）支持，确立了 `pico` 系列的纯 CUDA / 零框架工程范式。
3. **Thor 适配分支：[`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4)**（2026-12-05 创建，当前本地采用基线 `v0.2.1` commit `d652f99`）
   - 原作者明确致谢 `Picom-code/pico-dgx-ds4`：参考其纯 CUDA / 零框架设计理念与工程架构，针对 **NVIDIA DRIVE Thor（Blackwell `sm_110a`）** 与 **`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2`** 从零深度定制（纯文本 + 4×/8×262K KV + GPU Prefix Cache，但 `v0.2.1` 主线本身尚未合入多模态视觉模块）。
4. **两条并行多模态扩展方案**：
   - **我们的现役方案（`02-pico-v021-qwen4-vision`）**：在 `tu95/pico-thor-qwen4 v0.2.1` 上合入 3D mRoPE / `inject_image_embeds_bf16` / `MMREQ` 补丁，并外挂独立自研 C++ 进程 **`qwen4-vision-worker`**（封装 TensorRT 11.5 `Qwen3VLViTRunner` + 现成 `visual.engine`）。
   - **社区 PR #2 方案（[`tu95/pico-thor-qwen4#2`](https://github.com/tu95/pico-thor-qwen4/pull/2)，作者 `9penny`，2026-12-06 提交，17 文件 `+2742 / -169`）**：直接在 `pico-qwen4` 内部用纯 CUDA/PTX 从零手写原生 ViT 编码器，并补齐图像感知 Prefix Cache 与 Claude Code / Anthropic 工具链适配。

---

## 二、两种多模态方案逐维度对比

| 对比维度 | 我们的方案（`pico v0.2.1` + `qwen4-vision-worker`） | 网友 PR #2（`9penny` / `tu95/pico-thor-qwen4#2`） |
| --- | --- | --- |
| **ViT 视觉编码路线** | **外置进程 + TRT 引擎**：独立进程 `qwen4-vision-worker` 封装 TRT 11.5 `Qwen3VLViTRunner` + `visual.engine`，经 Unix Socket 输出 BF16 embedding 给 `pico-qwen4` | **原生内嵌纯 CUDA/PTX**：`pico-qwen4` 新增 `src/kernels/vision.{cuh,cu}`（792 行），实现 `mma_bf16_m16n8k16` FlashAttention-2、2D Axial RoPE、Bilinear `pos_embed` 与 2×2 `PatchMerger` |
| **外部依赖** | 依赖 **TensorRT 11.5**、EdgeLLM `libNvInfer_edgellm_plugin.so`、预编译 `visual.engine` 与 `cu135lib` | **零 TensorRT / 零 EdgeLLM / 零 PyTorch**：直接从 HF Safetensors 加载 333 个 `model.visual.*` BF16 权重，`server.py` 仅依赖 `Pillow + numpy` |
| **视觉显存占用** | 仅 **`72.00 MiB`**（`qwen4-vision-worker` 上下文），`pico-qwen4` 权重保持 `20.51 GiB` | 视觉权重常驻 **`851.77 MiB`**（总权重 VRAM `21.34 GiB`，支持 `--no-vision` 关闭） |
| **3D mRoPE 与 `rope_delta`** | 已实现 `[11, 11, 10]` 交错 `pick_mrope_pos` 与 `rope_delta` 全链路透传（Decode / Verify / Static CUDA Graph / DFlash2 均正常） | 同样实现 `[11, 11, 10]` 交错 `apply_mrope64_pair` 与 `rope_delta` 透传，并新增 **`QsaLayerCache::idx_tail_pos3d`** 在 4-token Indexer K 压缩边界与 `k_qsa_commit_tail` 持久化 3D 坐标（我们当前 `k_qsa_idx_k_compress` 仅取当前批 `t-3`，跨 chunk 尾块边界存在 3D 坐标退化隐患） |
| **多模态 Prefix Cache** | **未打通（直接禁用）**：`main.cu` 中 `allow_pc = qr.img_embeds_bf16.empty()`，带图请求跳过 Prefix Cache，同图多轮追问每次均重编与重算图像 Prefill | **图像感知 Prefix Cache**：`CachedImageSpan(start_pos, num_tokens, grid_h, grid_w, 64-bit blake2b hash)` + checkpoint 持久化 `rope_delta` 与 `idx_tail_pos3d`，同图多轮追问 **100% 命中（0ms 重编码）**，并防同分辨率不同图碰撞 |
| **API 与 Agent 适配** | OpenAI `/v1/chat/completions`、`/v1/responses`、Anthropic `/v1/messages`；但 `tool_result` **仅提取文本（会丢弃其中图片）**，`/v1/messages/count_tokens` **未展开图像 token** | OpenAI `image_url`、Anthropic `user` + **`tool_result` 图像块**（适配 Claude Code `Read` 工具读图）、**`/v1/messages/count_tokens` 视觉 token 展开**、EXIF 自动旋转、畸形图 HTTP 400 |
| **测试与数值校验** | 8 项端到端实测全部通过（真实高密度图表、多面板、横图 OCR、单轮多图、Anthropic SSE、2 路并发，解码 `82–194 t/s`） | 自带 `--test-vision`（vs PyTorch Golden：512 patches `27.9 ms`，merged `cos=0.999422`）、`--test-kernels` 46/46、`--test-prefix-cache` 5/5 bit-exact、`test_vision_e2e.py` 及 Claude Code CLI 实测 |

---

## 三、核心差异与工程评估

1. **PR #2 的突出长处（工程完整度高）**
   - **同图多轮对话性能**：在 Claude Code / 多轮看图对话中，历史消息每轮会重复携带同一张图。PR #2 命中图像感知 Prefix Cache 后可 **0ms 跳过 ViT 编码与图片 Prefill**；当前 `qwen4-vision-worker` 方案因 `allow_pc = false`，每轮都要重算。
   - **Agent 工具链细节**：PR #2 原生支持 `tool_result` 里的图片块、EXIF 方向校正以及 `count_tokens` 视觉 token 展开，这些都是实际 Coding Agent 场景的刚需。
   - **零外部推理库依赖**：完全摆脱 TRT 与 EdgeLLM 编译产物，部署体量更纯粹。

2. **我们当前方案的现实优势**
   - **极省显存（约省 `780 MiB`）**：`qwen4-vision-worker` 仅占 `72 MiB`，在 Thor `58 GiB` 统一内存下给 `4×262K` KV Cache 与大页留出了更大安全余量。
   - **保留 `v0.2.1` 新特性与本地适配**：包含 `/v1/responses`、`/v1/responses/input_tokens` 以及针对 Thor DriveOS 环境的 `cu135lib` 交叉编译链接和 `cublasLt NVFP4` fallback 修复（PR #2 基于更早基线，未包含这几项）。

---

## 四、后续演进建议

1. **短期维持稳态**：Thor 现役 `pico v0.2.1 + qwen4-vision-worker` 已通过全部多模态与并发验收，可保持在线服务。
2. **中期整合路线（二选一）**：
   - **路线 A（全面纯 CUDA 化）**：基于 PR #2（或待上游合并后）合入我们的 `cu135lib` 交叉编译补丁与 `/v1/responses` 路由，彻底移除 TRT / EdgeLLM 依赖并获得完整图像 Prefix Cache。
   - **路线 B（保留省显存外置 ViT，局部吸收 PR #2 修复）**：继续使用 `qwen4-vision-worker`，仅从 PR #2 移植 **3 项关键补丁**：① `QsaLayerCache::idx_tail_pos3d` 跨块 3D 坐标持久化；② `CachedImageSpan` 图像感知 Prefix Cache（将图片 `blake2b` hash 随 `MMREQ` 传入）；③ `server.py` 补齐 `tool_result` 图像提取、EXIF 校正与 `count_tokens` 图像展开。
