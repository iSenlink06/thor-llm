# `pico-muse` `sm_80`（A100 80GB）源码移植与 Ampere 校验报告

- **日期**：2026-12-22
- **编译主机**：`ai01`（`agy01@build host`），独立工作区 `/workspace/pico-muse-a100/`（未改动 Thor `sm_110a` 主仓 `/workspace/cu135u1/build/pico-thor-0.11.0-512k/`）
- **产物二进制**：`/workspace/pico-muse-a100/build/pico-muse`（`5.7 MiB`，SHA256 `0a8fec87ad21345e424d07a050683ec94ec0545e19063e62d92e2f4c2232d1f3`）
- **目标架构**：CUDA `12.8.93`（`nvcc -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86`），静态链接 `libcudart_static`
- **当前状态**：已完成移植编译与 `ai01` Ampere（`RTX 3090 sm_86`）全套自检；**遵循指令尚未上板 `ai02`（A100）测试，等待用户通知**。

---

## 一、核心移植改造清单

1. **构建系统（`Makefile`）**：
   - 切换至 `/usr/local/cuda-12.8/bin/nvcc`，目标架构改为 `sm_80`（A100）+ `sm_86`（RTX 3090 验证）；通过 `MUSE_BLACKWELL_TARGET` 宏控制 Blackwell 路径隔离；静态链接 `libcudart_static` 并配置 `RPATH`（`$ORIGIN/../cuda12/lib:/usr/local/cuda-12.8/lib64`）。
2. **`sm_80` 零查表高速位操作反量化（`muse/common.cuh`）**：
   - 将非 Blackwell `#else` 回退分支中的 `float` 查表与 `fp8_e4m3_to_f32` 软件转换，重写为 **零 LUT、零浮点转换的 bit-exact 位操作**：
     - `e2m1x8_to_f16x2`：提取符号位至 bit15、幅值至 bits[9..11]，单条 `__hmul2(..., 16384.0)` 完成 16/16 精确还原；
     - `ue4m3_to_f16x2_u32`：直接按 `0x7F` / 次正规数 / 正规数位偏移拼装 IEEE-754 FP16，256/256 精确还原。
3. **Blackwell `tcgen05` / `CUDA_R_4F_E2M1` 隔离与 W4A16 全功能打通（`muse/kernels.cuh`、`muse/kernels.cu`、`muse/weights.cu`）**：
   - 使用 `#ifdef MUSE_BLACKWELL_TARGET` 隔离 `lt_nvfp4_gemm`、`k_nvfp4_w4a16_tc05_gemm`、`k_target_gqa16_prefill_tc05` 及 `profile_mlp_subkernels`；
   - `sm_80` 上所有 Decode/树验证（`M=1..64`）继续走原生 `mma.sync.aligned.m16n8k16`（FP16 Tensor Core），Prefill Attention 走 Section 6b `k_target_gqa16_prefill_tc`（`ldmatrix.x4` + `cp.async` + `mma.sync`）+ `sigmoid_gate_mul_fused_inplace`；
   - `weights.cu` 在非 Blackwell 目标下跳过 `pre_swizzle`（节省约 `1.1 GiB` 显存与加载时间）。
4. **W4A16 模式下完整保留 `OpenUncensored` 52 层去审查（`muse/kernels.cu`、`muse/engine.cu`）**：
   - 修正了原版 `!w4a4_mlp_` 回退分支不走 `abliteration_edit` 的缺口：扩展 `k_scale_post_norm_add_pre_norm` 支持 `row_s == nullptr`（直接以 `w_s2 = 1.0f` 融合 BF16 输出），并在 `target_fused_attn_to_mlp_to_next` 的 `#else` 分支完整打通 **`abl_v_attn` 预投影 → PostAttnNorm → PreFFNNorm → `nvfp4_silu_gate_up_fused`（W4A16）→ `nvfp4_linear`（W4A16）→ `abl_v_mlp` 预投影 → PostFFNNorm → `aux_concat` tap → `abl_u` 残差投影 → Next InputNorm**。
5. **80G A100 大显存全量 Prefill BF16 预缓存（`muse/engine.cu`）**：
   - 扩展 `MuseEngine::init` 中 `precache_w4a16` 逻辑：在缓存 `qkvg_proj / o_proj / df.fc / dl.kv_proj` 后，若剩余显存充裕（`>= need + 4 GiB`），自动进一步预反量化缓存 52 层 `mlp_down`（`~12.9 GiB`）及 `mlp_gu`（`~25.7 GiB`），使 A100 Prefill 阶段直接零反量化开销跑满 `cublasLt` BF16 Tensor Core。
6. **原生多模态 `50L ViT-G/14`（`muse/vision.cu`）**：
   - 原本即通过 `MXFP8 -> BF16` 反量化 + `cublasGemmStridedBatchedEx` 实现，零 `tcgen05` 依赖，在 Ampere 上原生可用。

---

## 二、`ai01`（RTX 3090 `sm_86`）实机校验与微基准结果

1. **编译产物核验**：`ptxas -v` 全核 **`0 bytes spill stores, 0 bytes spill loads`**，零报错。
2. **宿主 ASan+UBSan 单测（`make test-muse`）**：`ALL MUSE UNIT TESTS PASSED (22793604 assertions, ASan+UBSan clean)`。
3. **原生视觉内核自检（`./build/pico-muse --test-vision`）**：
   - `[1] MXFP8 dequant max_err = 0.000000`
   - `[2] Bilinear ij pos_emb + ln_pre + winperm max_err = 0.003905`
   - `[3] NeoX 2D RoPE + Segmented Attn max_err = 0.001086`
   - `[4] Pixel Shuffle channel-outer + GeLU-erf max_err = 0.001943`
4. **Ampere CUDA 核心算子数值对齐自检（`make test-muse-gpu` -> `tests/test_muse_sm80_kernels.cu`）**：
   - `[1] E2M1(16/16) & UE4M3(256/256) bit-hacks: 0.000000 error PASS`
   - `[2] nvfp4_linear W4A16 (M=1==M=16 bit-exact!): rel_err M16=0.00207 M128=0.00313`
   - `[3] Fused Abliterated W4A16 MLP (M=1,16,80): abl_delta=0.4688 | M1==M16=0.000000 | M1~M80=0.03125 PASS`
   - `[4] Target GQA-16:1 (FA2 Prefill T=64 + Split-K T=16): max_err pf=0.00092 dec=0.00092 PASS`
5. **RTX 3090（与 `strata-qwen4-api` 共享 GPU 下）`20480 × 6656` 矩阵实测有效权重带宽**：
   - `M= 1`: `0.1233 ms` → **`621.9 GB/s`**
   - `M=16`: `0.1196 ms` → **`641.3 GB/s`**（16-token 树验证与单 token 耗时几乎完全一致）
   - `M=32`: `0.1365 ms` → **`561.6 GB/s`**
   - `M=48`: `0.1706 ms` → **`449.5 GB/s`**
