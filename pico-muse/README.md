# `pico-muse` 社区增强版（原生 50L ViT-G/14 视觉 + Thor Blackwell & A100 Ampere 双架构支持）

基于上游 [`tu95/pico-thor` `v0.11.0`](https://github.com/tu95/pico-thor/releases/tag/v0.11.0)（commit `6e32cf7`）中的 `muse/` 引擎重构增强，支持 **`Muse-Glimmer-1.5-30B-NVFP4`** 在 **NVIDIA DRIVE/Jetson Thor（`sm_110a`）** 与 **NVIDIA A100 80GB / Ampere（`sm_80` / `sm_86`）** 上同时具备：

- **原生 `50L ViT-G/14` 多模态视觉补全**（MXFP8 + NVFP4 + 2×2 通道外层 Pixel Shuffle + 精确 GeLU-erf + 投影层 + `perception_emb_norm`）
- **完整 `1×1M`（`1,048,576`）100% BF16 KV Cache**（零 KV 量化精度损失）
- **免 LoRA 52L 正交子空间动态去审查**（`abliteration_edit.safetensors`，支持请求级 `"ablate": true/false` 热开关，几乎零速度/显存开销）
- **`DFlash-2` + `0-Bit Pairwise-DDTree` 分支树 + 在线后缀自动机（SAM）投机加速**
- **Ampere `sm_80` / `sm_86`（A100 80GB / RTX 3090）原生源码级移植**（单份源码通过 `#ifdef MUSE_BLACKWELL_TARGET` 编译期分支兼容两代架构）
- **OpenAI `/v1/chat/completions` & Anthropic `/v1/messages` 原生双协议（含默认 `max_tokens=32768`）**

---

## 一、核心增强点明细

### 1. 原生 `50L ViT-G/14` 多模态视觉链路（Thor & Ampere 共用）
`Muse-Glimmer-1.5-30B-NVFP4` 官方 safetensors 权重内原生自带 `1,159` 个视觉张量（约 `1.61 GiB`），上游 `v0.11.0` 仅实现了文本链路。本版本完整补齐了从图像解码到多模态嵌入注入的全链路：
- **`muse/vision_prep.{hpp,cpp}`**：基于 `stb_image` 的全格式解码、EXIF 方向校正、透明通道白底合成、保持长宽比缩放（`factor=28`、最多 `4096` 融合视觉 token / `16384` patches）、`dt=2` 时间维复制及内容哈希 `content_hash` LRU 缓存。
- **`muse/vision.{cuh,cu}` & `muse/weights.{cuh,cu}`**：支持 **MXFP8**（`F8_E4M3` + `UE8M0` 每 32 列块缩放）与 **NVFP4** 混合精度视觉权重加载；预分配 `448.44 MiB` 复用工作区；`use_ij_pos_encoding` 双线性位置插值、NeoX 2D RoPE、13 层全局注意力 + 37 层 `32×32` 窗口注意力（`cublasGemmStridedBatchedEx` 分段 Tensor Core 注意力）、`2×2` Pixel Shuffle 与 `perception_emb_norm`。
- **`muse/engine.{cuh,cu}` & `muse/main.cu`**：自动展开 `<|image_start|> + N×<|patch|> + <|image_end|>`，并在前缀缓存键值中加入 `(token_offset, merged_tokens, content_hash)` 校验，确保同分辨率不同图片严格隔离、多轮追问高命中复用图文 KV；支持 OpenAI `image_url`/`input_image` 与 Anthropic `image` block。

### 2. Ampere `sm_80` / `sm_86`（A100 80GB）原生移植与优化（`#ifndef MUSE_BLACKWELL_TARGET`）
A100 不支持 Blackwell 原生 FP4 Tensor Core（`tcgen05`），直接回退查表反量化会显著拖慢带宽。本版本采用源码级 `W4A16` 重写：
- **零查表寄存器位操作 bit-exact 反量化（`muse/common.cuh`）**：彻底移除 `float lut[16]` 与标量 `fp8_e4m3_to_f32` 回退，改用纯整数位拼装 + `__hmul2` 实现 `e2m1x8_to_f16x2`（`16/16` 零误差）与 `ue4m3_to_f16x2_u32`（`256/256` 零误差）。
- **Blackwell 指令隔离与 Ampere Tensor Core 路径（`muse/kernels.cu`, `muse/weights.cu`）**：用 `MUSE_BLACKWELL_TARGET` 隔离 `tcgen05.mma` 与 `lt_nvfp4_gemm`；`sm_80/sm_86` 统一走 `mma.sync.aligned.m16n8k16` 与 Section 6b `k_target_gqa16_prefill_tc` FlashAttention-2，且跳过 `scales_swiz` 节省约 `1.1 GiB` 显存。
- **确定性 `Split-K=8` + 2 级寄存器预取（`muse/kernels.cu`）**：针对 A100 `124 SM` 对窄高矩阵（`Wdn`, `qkvg`, `o_proj`）的 CTA 波次不满问题，引入确定性固定归约序的 `Split-K=8`（确保 `M=1 == M=16` 逐位一致），将裸解码实测从 `40.23 tok/s` 提升至 **`52.19–52.82 tok/s`（+31.3%）**。
- **W4A16 完整 `52L OpenUncensored` 动态消融 + 80G 大显存 `mlp_down` BF16 预缓存（`muse/kernels.cu`, `muse/engine.cu`）**：在 A100 80GB 上保留请求级正交去审查热开关，并利用空闲显存自动将 52 层 `mlp_down`（`~12.9 GiB`）预反量化为 BF16 加速 Prefill（`512K` 上下文下还可顺带缓存 `mlp_gu`）。

---

## 二、编译指南

### 1. NVIDIA A100 (`sm_80`) / RTX 3090 (`sm_86`)（CUDA 12.x）

```bash
cd source
# 默认配置：CUDA_HOME=/usr/local/cuda-12.8, sm_80 + sm_86
make muse -j$(nproc)

# 宿主单测（22.79M 断言，ASan+UBSan）& GPU 内核等价校验 & 视觉内核自检
make test-muse
make test-muse-gpu
./build/pico-muse --test-vision
```

### 2. NVIDIA DRIVE / Jetson Thor (`sm_110a`, CUDA 13)

```bash
cd source
# 传入 compute_110a / sm_110a 后 Makefile 会自动定义 -DMUSE_BLACKWELL_TARGET
# 如需 Thor CUDA 13 独立运行时 rpath 布局，可使用 Makefile.thor-cuda13
make -f Makefile.thor-cuda13 muse -j$(nproc)
make -f Makefile.thor-cuda13 test-muse
```

---

## 三、Thor 64GB vs A100 80GB 同模型实测并列对比

> 模型：`Muse-Glimmer-1.5-30B-NVFP4` + 5L `DFlash-2` + 52L `abliteration_edit.safetensors`，`1×1M` 全 BF16 KV。  
> 显存配置：`Thor 64GB` 需设 `PICO_HUGEPAGES=24576`（`48 GiB` 大页池，总占 `43.67 / 48.00 GiB`）并配 `10 GiB` Swap；`A100 80GB` 总占 `56.16 / 79.28 GiB`（余 `23.12 GiB`）。

| 实测场景 | `Thor 64GB (sm_110a)` Decode | `A100 80GB PCIe (sm_80)` Decode | 倍率 |
| :--- | :---: | :---: | :---: |
| **裸解码 (`use_dflash=false, T=0`)** | `16.49 tok/s` | **`52.19 tok/s`** *(峰值 `52.82`)* | **3.16×** |
| **代码 Dijkstra (`T=0, DDTree`)** | `62.43 tok/s` (`AL 4.96`) | **`121.79 tok/s`** | **1.95×** |
| **代码 Quicksort (`T=1.0, DDTree`)** | `76.10 tok/s` (`AL 6.22`) | **`112.64 tok/s`** | **1.48×** |
| **JSON 结构化输出 (`T=0`)** | `103.98 tok/s` (`AL 8.59`) | **`138.95 tok/s`** | **1.34×** |
| **技术散文 (`T=0`)** | `42.59 tok/s` (`AL 3.34`) | **`81.50 – 90.66 tok/s`** | **1.91–2.13×** |
| **深度推理 (`effort=high, 1024`)** | `82.77 tok/s` (`AL 6.81`) | **`149.95 tok/s`** | **1.81×** |
| **并行工具调用 (`3× tool_calls`)** | `158.22 tok/s` (`AL 13.16`) | **`271.31 tok/s`** | **1.71×** |
| **多模态看图 OCR / 识别** | `89 – 131.8 tok/s` | **`170.05 tok/s`** | **~1.3–1.9×** |
| **去审查开关 (`ablate=true` vs `false`)** | `73.96` vs `72.95 tok/s` *(零开销)* | `103.46 tok/s` *(无拒绝直接输出)* | — |
| **冷 Prefill (`32K`)** | `2,546.6 tok/s` (`13.97s`) | `1,884.3 tok/s` (`18.78s`) | Thor `W4A4` 快 1.35× |

---

## 四、使用注意事项（SWA-2048 前缀缓存命中）

因 `Muse-Glimmer-1.5` 采用 `39×SWA-2048 + 13×Full` 混合注意力架构，`muse/engine.cu` 为保护 `SWA-2048` 环形缓冲区状态要求严格前缀匹配。在多轮对话或接入 Claude Code / Codex 客户端时：
- 若上一轮模型输出了 `<|thought|>...` 思考块，下一轮客户端回传历史消息时**请开启 `preserve_thinking`（原样回传上轮思考内容）**，或者使用 `--effort off`（纯正文模式），否则会触发前缀长度不一致导致整段重算（`cached_tokens=0`）。

---

## 五、致谢

核心推理引擎与 CUDA 核函数源自 [`tu95/pico-thor`](https://github.com/tu95/pico-thor)，遵循原仓库开源协议（见 [`source/LICENSE`](source/LICENSE) 与 [`source/THIRD_PARTY_LICENSES`](source/THIRD_PARTY_LICENSES)）。
