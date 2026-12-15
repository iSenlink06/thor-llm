from pathlib import Path

ROOT = Path("<build-host>/Thor-pico-v021-mm-20261207")

def edit(rel: str, reps: list[tuple[str, str]], allow_multi: bool = False):
    p = ROOT / rel
    s = p.read_text(encoding="utf-8")
    for idx, (old, new) in enumerate(reps):
        cnt = s.count(old)
        if cnt == 0:
            raise RuntimeError(f"[{rel}] edit #{idx} target not found:\n{old[:240]}")
        if not allow_multi and cnt != 1:
            raise RuntimeError(f"[{rel}] edit #{idx} matched {cnt} times:\n{old[:240]}")
        s = s.replace(old, new)
    p.write_text(s, encoding="utf-8")
    print(f"PATCHED {rel} ({len(reps)} edits)")

# 1. Makefile.cross -> link cu135link first
edit("Makefile.cross", [
    (
        "LDFLAGS  := -L<build-host>/trt11-eval/cuda131-aarch64/toolkit/targets/sbsa-linux/lib",
        "LDFLAGS  := -L<build-host>/Thor-pico-mm-20261207/cu135link -L<build-host>/trt11-eval/cuda131-aarch64/toolkit/targets/sbsa-linux/lib",
    )
])

# 2. src/common.cuh
edit("src/common.cuh", [
    (
        "constexpr int kEosTokenId    = 248044;\nconstexpr int kImEndTokenId  = 248046;",
        "constexpr int kEosTokenId      = 248044;\nconstexpr int kImEndTokenId    = 248046;\nconstexpr int kImagePadTokenId = 248056;",
    ),
    (
        "struct StepMeta {\n    int32_t pos_start;\n    int32_t anchor_token;\n    float   temperature;\n    int32_t _pad;\n};",
        "struct StepMeta {\n    int32_t pos_start;\n    int32_t anchor_token;\n    float   temperature;\n    int32_t rope_delta;\n};",
    ),
    (
        "struct BatchStepMeta {\n    int32_t pos_start[kMaxSlots];",
        "struct BatchStepMeta {\n    int32_t pos_start[kMaxSlots];\n    int32_t rope_delta[kMaxSlots];",
    ),
])

# 3. src/kernels/dense.cuh & dense.cu
edit("src/kernels/dense.cuh", [
    (
        "void embed_lookup_bf16(const __nv_bfloat16* embed_table,\n"
        "                       const int32_t* token_ids,\n"
        "                       __nv_bfloat16* out,\n"
        "                       int T,\n"
        "                       bool expand_hc4,\n"
        "                       cudaStream_t stream);",
        "void embed_lookup_bf16(const __nv_bfloat16* embed_table,\n"
        "                       const int32_t* token_ids,\n"
        "                       __nv_bfloat16* out,\n"
        "                       int T,\n"
        "                       bool expand_hc4,\n"
        "                       cudaStream_t stream);\n\n"
        "void inject_image_embeds_bf16(const __nv_bfloat16* img_embeds,\n"
        "                              const int32_t* img_idx_map,\n"
        "                              __nv_bfloat16* hyper_out,\n"
        "                              int T,\n"
        "                              cudaStream_t stream);",
    )
])

edit("src/kernels/dense.cu", [
    (
        "    k_embed_lookup<<<T, 256, 0, stream>>>(embed_table, token_ids, out, T, expand_hc4);\n}",
        "    k_embed_lookup<<<T, 256, 0, stream>>>(embed_table, token_ids, out, T, expand_hc4);\n}\n\n"
        "__global__ void k_inject_image_embeds(const __nv_bfloat16* __restrict__ img_embeds,\n"
        "                                      const int32_t* __restrict__ img_idx_map,\n"
        "                                      __nv_bfloat16* __restrict__ hyper_out) {\n"
        "    const int t  = blockIdx.x;\n"
        "    const int tx = threadIdx.x;\n"
        "    const int idx = __ldg(img_idx_map + t);\n"
        "    if (idx < 0) return;\n"
        "    const uint4 v = __ldg(reinterpret_cast<const uint4*>(img_embeds + (size_t)idx * kHidden) + tx);\n"
        "    uint4* dst = reinterpret_cast<uint4*>(hyper_out + (size_t)t * kHCDim);\n"
        "#pragma unroll\n"
        "    for (int s = 0; s < kHC; ++s) {\n"
        "        dst[s * 256 + tx] = v;\n"
        "    }\n"
        "}\n\n"
        "void inject_image_embeds_bf16(const __nv_bfloat16* img_embeds, const int32_t* img_idx_map,\n"
        "                              __nv_bfloat16* hyper_out, int T, cudaStream_t stream) {\n"
        "    if (!img_embeds || !img_idx_map || T <= 0) return;\n"
        "    k_inject_image_embeds<<<T, 256, 0, stream>>>(img_embeds, img_idx_map, hyper_out);\n"
        "}",
    )
])

# 4. src/kernels/qsa.cuh & qsa.cu
edit("src/kernels/qsa.cuh", [
    (
        "                 bool is_verify,\n"
        "                 cudaStream_t stream,\n"
        "                 const int32_t* d_pos_start = nullptr);",
        "                 bool is_verify,\n"
        "                 cudaStream_t stream,\n"
        "                 const int32_t* d_pos_start = nullptr,\n"
        "                 int rope_delta = 0,\n"
        "                 const int32_t* d_rope_delta = nullptr,\n"
        "                 const int32_t* d_mrope_pos = nullptr);",
    )
])

edit("src/kernels/qsa.cu", [
    (
        "// 25% partial NeoX RoPE helper (rotary_dim=64 -> pairs (d, d+32) for d=0..31, theta=1e7)\n"
        "__device__ __forceinline__ void apply_rope64_pair(",
        "// 25% partial NeoX RoPE helper (rotary_dim=64 -> pairs (d, d+32) for d=0..31, theta=1e7)\n"
        "__device__ __forceinline__ int pick_mrope_pos(const int32_t* __restrict__ mrope_pos3, int t, int d) {\n"
        "    const int mod3 = d % 3;\n"
        "    const int g = (mod3 == 1 && d < 33) ? 1 : ((mod3 == 2 && d < 30) ? 2 : 0);\n"
        "    return __ldg(mrope_pos3 + t * 3 + g);\n"
        "}\n\n"
        "__device__ __forceinline__ void apply_rope64_pair(",
    ),
    (
        "__global__ void k_qsa_q_norm_rope(__nv_bfloat16* __restrict__ q_gate,\n"
        "                                  const __nv_bfloat16* __restrict__ w_qnorm,\n"
        "                                  const float* __restrict__ q_row_scale, // nullptr if already scaled\n"
        "                                  int pos_start,\n"
        "                                  const int32_t* __restrict__ d_pos_start = nullptr) {\n"
        "    const int pos0 = d_pos_start ? *d_pos_start : pos_start;",
        "__global__ void k_qsa_q_norm_rope(__nv_bfloat16* __restrict__ q_gate,\n"
        "                                  const __nv_bfloat16* __restrict__ w_qnorm,\n"
        "                                  const float* __restrict__ q_row_scale, // nullptr if already scaled\n"
        "                                  int pos_start,\n"
        "                                  const int32_t* __restrict__ d_pos_start = nullptr,\n"
        "                                  int rope_delta = 0,\n"
        "                                  const int32_t* __restrict__ d_rope_delta = nullptr,\n"
        "                                  const int32_t* __restrict__ d_mrope_pos = nullptr) {\n"
        "    const int pos0 = d_pos_start ? *d_pos_start : pos_start;\n"
        "    const int rdelta = d_rope_delta ? *d_rope_delta : rope_delta;",
    ),
    (
        "        float x0 = sm_q[d];\n"
        "        float x1 = sm_q[d + 32];\n"
        "        apply_rope64_pair(x0, x1, pos0 + t, d);",
        "        float x0 = sm_q[d];\n"
        "        float x1 = sm_q[d + 32];\n"
        "        const int rpos = d_mrope_pos ? pick_mrope_pos(d_mrope_pos, t, d) : (pos0 + t + rdelta);\n"
        "        apply_rope64_pair(x0, x1, rpos, d);",
    ),
    (
        "__global__ void k_qsa_kv_norm_rope_store(const __nv_bfloat16* __restrict__ k_in,\n"
        "                                         const __nv_bfloat16* __restrict__ v_in,\n"
        "                                         const __nv_bfloat16* __restrict__ w_knorm,\n"
        "                                         QsaLayerCache cache,\n"
        "                                         int pos_start,\n"
        "                                         const int32_t* __restrict__ d_pos_start = nullptr) {\n"
        "    const int pos0 = d_pos_start ? *d_pos_start : pos_start;",
        "__global__ void k_qsa_kv_norm_rope_store(const __nv_bfloat16* __restrict__ k_in,\n"
        "                                         const __nv_bfloat16* __restrict__ v_in,\n"
        "                                         const __nv_bfloat16* __restrict__ w_knorm,\n"
        "                                         QsaLayerCache cache,\n"
        "                                         int pos_start,\n"
        "                                         const int32_t* __restrict__ d_pos_start = nullptr,\n"
        "                                         int rope_delta = 0,\n"
        "                                         const int32_t* __restrict__ d_rope_delta = nullptr,\n"
        "                                         const int32_t* __restrict__ d_mrope_pos = nullptr) {\n"
        "    const int pos0 = d_pos_start ? *d_pos_start : pos_start;\n"
        "    const int rdelta = d_rope_delta ? *d_rope_delta : rope_delta;",
    ),
    (
        "        float x0 = sm_k[d];\n"
        "        float x1 = sm_k[d + 32];\n"
        "        apply_rope64_pair(x0, x1, pos, d);",
        "        float x0 = sm_k[d];\n"
        "        float x1 = sm_k[d + 32];\n"
        "        const int rpos = d_mrope_pos ? pick_mrope_pos(d_mrope_pos, t, d) : (pos + rdelta);\n"
        "        apply_rope64_pair(x0, x1, rpos, d);",
    ),
    (
        "__global__ void k_qsa_idx_q_norm_rope(__nv_bfloat16* __restrict__ iqk,\n"
        "                                      const __nv_bfloat16* __restrict__ w_qnorm,\n"
        "                                      int pos_start,\n"
        "                                      const int32_t* __restrict__ d_pos_start = nullptr) {\n"
        "    const int pos0 = d_pos_start ? *d_pos_start : pos_start;",
        "__global__ void k_qsa_idx_q_norm_rope(__nv_bfloat16* __restrict__ iqk,\n"
        "                                      const __nv_bfloat16* __restrict__ w_qnorm,\n"
        "                                      int pos_start,\n"
        "                                      const int32_t* __restrict__ d_pos_start = nullptr,\n"
        "                                      int rope_delta = 0,\n"
        "                                      const int32_t* __restrict__ d_rope_delta = nullptr,\n"
        "                                      const int32_t* __restrict__ d_mrope_pos = nullptr) {\n"
        "    const int pos0 = d_pos_start ? *d_pos_start : pos_start;\n"
        "    const int rdelta = d_rope_delta ? *d_rope_delta : rope_delta;",
    ),
    (
        "        float x0 = sm[d];\n"
        "        float x1 = sm[d + 32];\n"
        "        apply_rope64_pair(x0, x1, pos0 + t, d);\n"
        "        q[d]      = f32_to_bf16(x0);\n"
        "        q[d + 32] = f32_to_bf16(x1);\n"
        "    } else if (d >= 64) {\n"
        "        q[d] = f32_to_bf16(normed);\n"
        "    }\n"
        "}",
        "        float x0 = sm[d];\n"
        "        float x1 = sm[d + 32];\n"
        "        const int rpos = d_mrope_pos ? pick_mrope_pos(d_mrope_pos, t, d) : (pos0 + t + rdelta);\n"
        "        apply_rope64_pair(x0, x1, rpos, d);\n"
        "        q[d]      = f32_to_bf16(x0);\n"
        "        q[d + 32] = f32_to_bf16(x1);\n"
        "    } else if (d >= 64) {\n"
        "        q[d] = f32_to_bf16(normed);\n"
        "    }\n"
        "}",
    ),
    (
        "__global__ void k_qsa_idx_k_compress(const __nv_bfloat16* __restrict__ iqk,\n"
        "                                     const __nv_bfloat16* __restrict__ w_knorm,\n"
        "                                     QsaLayerCache cache,\n"
        "                                     int pos_start,\n"
        "                                     int T,\n"
        "                                     bool is_verify,\n"
        "                                     const int32_t* __restrict__ d_pos_start = nullptr) {\n"
        "    const int pos0 = d_pos_start ? *d_pos_start : pos_start;",
        "__global__ void k_qsa_idx_k_compress(const __nv_bfloat16* __restrict__ iqk,\n"
        "                                     const __nv_bfloat16* __restrict__ w_knorm,\n"
        "                                     QsaLayerCache cache,\n"
        "                                     int pos_start,\n"
        "                                     int T,\n"
        "                                     bool is_verify,\n"
        "                                     const int32_t* __restrict__ d_pos_start = nullptr,\n"
        "                                     int rope_delta = 0,\n"
        "                                     const int32_t* __restrict__ d_rope_delta = nullptr,\n"
        "                                     const int32_t* __restrict__ d_mrope_pos = nullptr) {\n"
        "    const int pos0 = d_pos_start ? *d_pos_start : pos_start;\n"
        "    const int rdelta = d_rope_delta ? *d_rope_delta : rope_delta;",
    ),
    (
        "                float x0 = sm_mean[d];\n"
        "                float x1 = sm_mean[d + 32];\n"
        "                apply_rope64_pair(x0, x1, g_pos, d);",
        "                float x0 = sm_mean[d];\n"
        "                float x1 = sm_mean[d + 32];\n"
        "                const int t_first = (t >= 3) ? (t - 3) : 0;\n"
        "                const int rpos = d_mrope_pos ? pick_mrope_pos(d_mrope_pos, t_first, d) : (g_pos + rdelta);\n"
        "                apply_rope64_pair(x0, x1, rpos, d);",
    ),
    (
        "__global__ void k_qsa_prep_fused_smallt(__nv_bfloat16* __restrict__ q_gate,\n"
        "                                        const __nv_bfloat16* __restrict__ k_in,\n"
        "                                        const __nv_bfloat16* __restrict__ v_in,\n"
        "                                        __nv_bfloat16* __restrict__ iqk,\n"
        "                                        const __nv_bfloat16* __restrict__ w_qnorm,\n"
        "                                        const __nv_bfloat16* __restrict__ w_knorm,\n"
        "                                        const __nv_bfloat16* __restrict__ w_iqnorm,\n"
        "                                        const __nv_bfloat16* __restrict__ w_iknorm,\n"
        "                                        QsaLayerCache cache,\n"
        "                                        int pos_start,\n"
        "                                        int T,\n"
        "                                        bool is_verify,\n"
        "                                        const int32_t* __restrict__ d_pos_start) {\n"
        "    const int pos0 = d_pos_start ? *d_pos_start : pos_start;",
        "__global__ void k_qsa_prep_fused_smallt(__nv_bfloat16* __restrict__ q_gate,\n"
        "                                        const __nv_bfloat16* __restrict__ k_in,\n"
        "                                        const __nv_bfloat16* __restrict__ v_in,\n"
        "                                        __nv_bfloat16* __restrict__ iqk,\n"
        "                                        const __nv_bfloat16* __restrict__ w_qnorm,\n"
        "                                        const __nv_bfloat16* __restrict__ w_knorm,\n"
        "                                        const __nv_bfloat16* __restrict__ w_iqnorm,\n"
        "                                        const __nv_bfloat16* __restrict__ w_iknorm,\n"
        "                                        QsaLayerCache cache,\n"
        "                                        int pos_start,\n"
        "                                        int T,\n"
        "                                        bool is_verify,\n"
        "                                        const int32_t* __restrict__ d_pos_start,\n"
        "                                        int rope_delta = 0,\n"
        "                                        const int32_t* __restrict__ d_rope_delta = nullptr,\n"
        "                                        const int32_t* __restrict__ d_mrope_pos = nullptr) {\n"
        "    const int pos0 = d_pos_start ? *d_pos_start : pos_start;\n"
        "    const int rdelta = d_rope_delta ? *d_rope_delta : rope_delta;",
    ),
    (
        "                    float x0 = sm_mean[d], x1 = sm_mean[d + 32];\n"
        "                    apply_rope64_pair(x0, x1, g_pos, d);\n"
        "                    dst[d]      = f32_to_bf16(x0);",
        "                    float x0 = sm_mean[d], x1 = sm_mean[d + 32];\n"
        "                    const int t_first = (t >= 3) ? (t - 3) : 0;\n"
        "                    const int rpos = d_mrope_pos ? pick_mrope_pos(d_mrope_pos, t_first, d) : (g_pos + rdelta);\n"
        "                    apply_rope64_pair(x0, x1, rpos, d);\n"
        "                    dst[d]      = f32_to_bf16(x0);",
    ),
    (
        "        if (d < 32) {\n"
        "            float x0 = sm_q[d], x1 = sm_q[d + 32];\n"
        "            apply_rope64_pair(x0, x1, pos0 + t, d);\n"
        "            q[d]      = f32_to_bf16(x0);",
        "        if (d < 32) {\n"
        "            float x0 = sm_q[d], x1 = sm_q[d + 32];\n"
        "            const int rpos = d_mrope_pos ? pick_mrope_pos(d_mrope_pos, t, d) : (pos0 + t + rdelta);\n"
        "            apply_rope64_pair(x0, x1, rpos, d);\n"
        "            q[d]      = f32_to_bf16(x0);",
    ),
    (
        "        if (d < 32) {\n"
        "            float x0 = sm_k[d], x1 = sm_k[d + 32];\n"
        "            apply_rope64_pair(x0, x1, pos, d);\n"
        "            sm_k[d] = x0; sm_k[d + 32] = x1;\n"
        "        }\n"
        "        __syncthreads();\n"
        "        float k_final = sm_k[d];\n"
        "        const size_t slot_off = ((size_t)pos * kQsaKVHeads + h) * 256 + d;\n"
        "        if (cache.kv_dtype == KvDType::BF16) {\n"
        "            cache.k_bf16[slot_off] = f32_to_bf16(k_final);\n"
        "            cache.v_bf16[slot_off] = f32_to_bf16(vv);\n"
        "        } else {\n"
        "            float mk = warp_reduce_max(fabsf(k_final));",
        "        if (d < 32) {\n"
        "            float x0 = sm_k[d], x1 = sm_k[d + 32];\n"
        "            const int rpos = d_mrope_pos ? pick_mrope_pos(d_mrope_pos, t, d) : (pos + rdelta);\n"
        "            apply_rope64_pair(x0, x1, rpos, d);\n"
        "            sm_k[d] = x0; sm_k[d + 32] = x1;\n"
        "        }\n"
        "        __syncthreads();\n"
        "        float k_final = sm_k[d];\n"
        "        const size_t slot_off = ((size_t)pos * kQsaKVHeads + h) * 256 + d;\n"
        "        if (cache.kv_dtype == KvDType::BF16) {\n"
        "            cache.k_bf16[slot_off] = f32_to_bf16(k_final);\n"
        "            cache.v_bf16[slot_off] = f32_to_bf16(vv);\n"
        "        } else {\n"
        "            float mk = warp_reduce_max(fabsf(k_final));",
    ),
    (
        "    if (d < 32) {\n"
        "        float x0 = sm[d], x1 = sm[d + 32];\n"
        "        apply_rope64_pair(x0, x1, pos0 + t, d);\n"
        "        q[d]      = f32_to_bf16(x0);\n"
        "        q[d + 32] = f32_to_bf16(x1);\n"
        "    } else if (d >= 64 && d < 128) {\n"
        "        q[d] = f32_to_bf16(normed);\n"
        "    }\n"
        "}",
        "    if (d < 32) {\n"
        "        float x0 = sm[d], x1 = sm[d + 32];\n"
        "        const int rpos = d_mrope_pos ? pick_mrope_pos(d_mrope_pos, t, d) : (pos0 + t + rdelta);\n"
        "        apply_rope64_pair(x0, x1, rpos, d);\n"
        "        q[d]      = f32_to_bf16(x0);\n"
        "        q[d + 32] = f32_to_bf16(x1);\n"
        "    } else if (d >= 64 && d < 128) {\n"
        "        q[d] = f32_to_bf16(normed);\n"
        "    }\n"
        "}",
    ),
    # Batch meta kernel in qsa.cu (line ~6415)
    (
        "    const int pos0 = meta->pos_start[b];\n"
        "    const QsaLayerCache cache = meta->qsa_cache[qi][b];\n\n"
        "    __nv_bfloat16* qg_b  = q_gate + (size_t)b * blk * kQsaQGateDim;",
        "    const int pos0 = meta->pos_start[b];\n"
        "    const int rdelta = meta->rope_delta[b];\n"
        "    const QsaLayerCache cache = meta->qsa_cache[qi][b];\n\n"
        "    __nv_bfloat16* qg_b  = q_gate + (size_t)b * blk * kQsaQGateDim;",
    ),
    (
        "                    float x0 = sm_mean[d], x1 = sm_mean[d + 32];\n"
        "                    apply_rope64_pair(x0, x1, g_pos, d);\n"
        "                    dst[d] = f32_to_bf16(x0); dst[d + 32] = f32_to_bf16(x1);",
        "                    float x0 = sm_mean[d], x1 = sm_mean[d + 32];\n"
        "                    apply_rope64_pair(x0, x1, g_pos + rdelta, d);\n"
        "                    dst[d] = f32_to_bf16(x0); dst[d + 32] = f32_to_bf16(x1);",
    ),
    (
        "        if (d < 32) {\n"
        "            float x0 = sm_q[d], x1 = sm_q[d + 32];\n"
        "            apply_rope64_pair(x0, x1, pos0 + t, d);\n"
        "            q[d] = f32_to_bf16(x0); q[d + 32] = f32_to_bf16(x1);",
        "        if (d < 32) {\n"
        "            float x0 = sm_q[d], x1 = sm_q[d + 32];\n"
        "            apply_rope64_pair(x0, x1, pos0 + t + rdelta, d);\n"
        "            q[d] = f32_to_bf16(x0); q[d + 32] = f32_to_bf16(x1);",
    ),
    (
        "        if (d < 32) {\n"
        "            float x0 = sm_k[d], x1 = sm_k[d + 32];\n"
        "            apply_rope64_pair(x0, x1, pos, d);\n"
        "            sm_k[d] = x0; sm_k[d + 32] = x1;",
        "        if (d < 32) {\n"
        "            float x0 = sm_k[d], x1 = sm_k[d + 32];\n"
        "            apply_rope64_pair(x0, x1, pos + rdelta, d);\n"
        "            sm_k[d] = x0; sm_k[d + 32] = x1;",
    ),
    (
        "    if (d < 32) {\n"
        "        float x0 = sm[d], x1 = sm[d + 32];\n"
        "        apply_rope64_pair(x0, x1, pos0 + t, d);\n"
        "        q[d] = f32_to_bf16(x0); q[d + 32] = f32_to_bf16(x1);",
        "    if (d < 32) {\n"
        "        float x0 = sm[d], x1 = sm[d + 32];\n"
        "        apply_rope64_pair(x0, x1, pos0 + t + rdelta, d);\n"
        "        q[d] = f32_to_bf16(x0); q[d + 32] = f32_to_bf16(x1);",
    ),
])

print("First half ready to check qsa_forward")

edit("src/kernels/qsa.cu", [
    (
        "void qsa_forward(cublasHandle_t cublas,\n"
        "                 const QsaWeights& w,\n"
        "                 QsaLayerCache& cache,\n"
        "                 const __nv_bfloat16* x_in,\n"
        "                 __nv_bfloat16* out,\n"
        "                 __nv_bfloat16* scratch_qgate,\n"
        "                 __nv_bfloat16* scratch_k,\n"
        "                 __nv_bfloat16* scratch_v,\n"
        "                 __nv_bfloat16* scratch_iqk,\n"
        "                 __nv_bfloat16* scratch_attn_out,\n"
        "                 void*          scratch_idx_buf,\n"
        "                 size_t         scratch_idx_bytes,\n"
        "                 int32_t*       scratch_topk_groups,\n"
        "                 float*         scratch_split_o,\n"
        "                 float*         scratch_split_ml,\n"
        "                 __nv_bfloat16* fp8_scratch,\n"
        "                 int pos_start,\n"
        "                 int T,\n"
        "                 bool is_verify,\n"
        "                 cudaStream_t stream,\n"
        "                 const int32_t* d_pos_start) {",
        "void qsa_forward(cublasHandle_t cublas,\n"
        "                 const QsaWeights& w,\n"
        "                 QsaLayerCache& cache,\n"
        "                 const __nv_bfloat16* x_in,\n"
        "                 __nv_bfloat16* out,\n"
        "                 __nv_bfloat16* scratch_qgate,\n"
        "                 __nv_bfloat16* scratch_k,\n"
        "                 __nv_bfloat16* scratch_v,\n"
        "                 __nv_bfloat16* scratch_iqk,\n"
        "                 __nv_bfloat16* scratch_attn_out,\n"
        "                 void*          scratch_idx_buf,\n"
        "                 size_t         scratch_idx_bytes,\n"
        "                 int32_t*       scratch_topk_groups,\n"
        "                 float*         scratch_split_o,\n"
        "                 float*         scratch_split_ml,\n"
        "                 __nv_bfloat16* fp8_scratch,\n"
        "                 int pos_start,\n"
        "                 int T,\n"
        "                 bool is_verify,\n"
        "                 cudaStream_t stream,\n"
        "                 const int32_t* d_pos_start,\n"
        "                 int rope_delta,\n"
        "                 const int32_t* d_rope_delta,\n"
        "                 const int32_t* d_mrope_pos) {",
    ),
    (
        "    if (T <= 8 && !q_need_sc) {\n"
        "        k_qsa_prep_fused_smallt<<<T * (kQsaQHeads + kQsaKVHeads + kIdxQHeads) + 1, 256, 0, stream>>>(\n"
        "            scratch_qgate, scratch_k, scratch_v, scratch_iqk,\n"
        "            w.q_norm, w.k_norm, w.idx_q_norm, w.idx_k_norm,\n"
        "            cache, pos_start, T, is_verify, d_pos_start);\n"
        "    } else {\n"
        "        dim3 gq(T, kQsaQHeads), gkv(T, kQsaKVHeads);\n"
        "        k_qsa_q_norm_rope<<<gq, 256, 0, stream>>>(\n"
        "            scratch_qgate, w.q_norm, q_need_sc ? w.q_proj.row_scale : nullptr, pos_start, d_pos_start);\n"
        "        k_qsa_kv_norm_rope_store<<<gkv, 256, 0, stream>>>(\n"
        "            scratch_k, scratch_v, w.k_norm, cache, pos_start, d_pos_start);\n"
        "\n"
        "        dim3 giq(T, kIdxQHeads);\n"
        "        k_qsa_idx_q_norm_rope<<<giq, 128, 0, stream>>>(scratch_iqk, w.idx_q_norm, pos_start, d_pos_start);\n"
        "        k_qsa_idx_k_compress<<<1, 128, 0, stream>>>(\n"
        "            scratch_iqk, w.idx_k_norm, cache, pos_start, T, is_verify, d_pos_start);\n"
        "    }",
        "    if (T <= 8 && !q_need_sc && !d_mrope_pos) {\n"
        "        k_qsa_prep_fused_smallt<<<T * (kQsaQHeads + kQsaKVHeads + kIdxQHeads) + 1, 256, 0, stream>>>(\n"
        "            scratch_qgate, scratch_k, scratch_v, scratch_iqk,\n"
        "            w.q_norm, w.k_norm, w.idx_q_norm, w.idx_k_norm,\n"
        "            cache, pos_start, T, is_verify, d_pos_start, rope_delta, d_rope_delta, d_mrope_pos);\n"
        "    } else {\n"
        "        dim3 gq(T, kQsaQHeads), gkv(T, kQsaKVHeads);\n"
        "        k_qsa_q_norm_rope<<<gq, 256, 0, stream>>>(\n"
        "            scratch_qgate, w.q_norm, q_need_sc ? w.q_proj.row_scale : nullptr, pos_start, d_pos_start, rope_delta, d_rope_delta, d_mrope_pos);\n"
        "        k_qsa_kv_norm_rope_store<<<gkv, 256, 0, stream>>>(\n"
        "            scratch_k, scratch_v, w.k_norm, cache, pos_start, d_pos_start, rope_delta, d_rope_delta, d_mrope_pos);\n"
        "\n"
        "        dim3 giq(T, kIdxQHeads);\n"
        "        k_qsa_idx_q_norm_rope<<<giq, 128, 0, stream>>>(\n"
        "            scratch_iqk, w.idx_q_norm, pos_start, d_pos_start, rope_delta, d_rope_delta, d_mrope_pos);\n"
        "        k_qsa_idx_k_compress<<<1, 128, 0, stream>>>(\n"
        "            scratch_iqk, w.idx_k_norm, cache, pos_start, T, is_verify, d_pos_start, rope_delta, d_rope_delta, d_mrope_pos);\n"
        "    }",
    ),
])

# 5. src/kernels/dflash2.cuh & dflash2.cu
edit("src/kernels/dflash2.cuh", [
    (
        "void dflash2_materialize_ctx_kv(cublasHandle_t cublas,\n"
        "                                const DFlash2Weights& df,\n"
        "                                DFlash2KvRing& ring,\n"
        "                                DFlash2Workspace& ws,\n"
        "                                const __nv_bfloat16* aux_concat, // [n_tok, 10240]\n"
        "                                __nv_bfloat16* fp8_scratch,\n"
        "                                int pos_start,\n"
        "                                int n_tok,\n"
        "                                cudaStream_t stream);",
        "void dflash2_materialize_ctx_kv(cublasHandle_t cublas,\n"
        "                                const DFlash2Weights& df,\n"
        "                                DFlash2KvRing& ring,\n"
        "                                DFlash2Workspace& ws,\n"
        "                                const __nv_bfloat16* aux_concat, // [n_tok, 10240]\n"
        "                                __nv_bfloat16* fp8_scratch,\n"
        "                                int pos_start,\n"
        "                                int n_tok,\n"
        "                                cudaStream_t stream,\n"
        "                                int rope_delta = 0,\n"
        "                                const int32_t* d_mrope_pos = nullptr);",
    ),
    (
        "                                      const int* h_pos_starts,              // [B]\n"
        "                                      const int* h_n_toks,                  // [B]\n"
        "                                      cudaStream_t stream);",
        "                                      const int* h_pos_starts,              // [B]\n"
        "                                      const int* h_n_toks,                  // [B]\n"
        "                                      cudaStream_t stream,\n"
        "                                      const int* h_rope_deltas = nullptr);",
    ),
])

edit("src/kernels/dflash2.cu", [
    (
        "                                  __nv_bfloat16* __restrict__ k_ring_l,      // [kDfRingCap, 2, 128]\n"
        "                                  __nv_bfloat16* __restrict__ v_ring_l,      // [kDfRingCap, 2, 128]\n"
        "                                  int pos_start) {",
        "                                  __nv_bfloat16* __restrict__ k_ring_l,      // [kDfRingCap, 2, 128]\n"
        "                                  __nv_bfloat16* __restrict__ v_ring_l,      // [kDfRingCap, 2, 128]\n"
        "                                  int pos_start,\n"
        "                                  int rope_delta = 0,\n"
        "                                  const int32_t* __restrict__ d_mrope_pos = nullptr) {",
    ),
    (
        "    if (d < 64) {\n"
        "        float x0 = sm_k[d], x1 = sm_k[d + 64];\n"
        "        apply_rope128_pair(x0, x1, pos, d);\n"
        "        k_dst[d]      = f32_to_bf16(x0);",
        "    if (d < 64) {\n"
        "        float x0 = sm_k[d], x1 = sm_k[d + 64];\n"
        "        const int mpos = d_mrope_pos ? __ldg(d_mrope_pos + t * 3) : (pos + rope_delta);\n"
        "        apply_rope128_pair(x0, x1, mpos, d);\n"
        "        k_dst[d]      = f32_to_bf16(x0);",
    ),
    (
        "    const int pa = d_meta ? d_meta->pos_start : pos_anchor;",
        "    const int pa = d_meta ? d_meta->pos_start : pos_anchor;\n    const int rdelta = d_meta ? d_meta->rope_delta : 0;",
    ),
    (
        "    if (d < 64) {\n"
        "        float x0 = sm[d], x1 = sm[d + 64];\n"
        "        apply_rope128_pair(x0, x1, pa + t, d);\n"
        "        ptr[d]      = f32_to_bf16(x0);\n"
        "        ptr[d + 64] = f32_to_bf16(x1);\n"
        "    }\n"
        "}\n\n"
        "// ============================================================================",
        "    if (d < 64) {\n"
        "        float x0 = sm[d], x1 = sm[d + 64];\n"
        "        apply_rope128_pair(x0, x1, pa + t + rdelta, d);\n"
        "        ptr[d]      = f32_to_bf16(x0);\n"
        "        ptr[d + 64] = f32_to_bf16(x1);\n"
        "    }\n"
        "}\n\n"
        "// ============================================================================",
    ),
    (
        "    const int pa = meta->pos_start[b];\n"
        "    const bool is_k = (h >= kDfQHeads);",
        "    const int pa = meta->pos_start[b];\n"
        "    const int rdelta = meta->rope_delta[b];\n"
        "    const bool is_k = (h >= kDfQHeads);",
    ),
    (
        "        apply_rope128_pair(x0, x1, pa + t, d);\n"
        "        ptr[d]      = f32_to_bf16(x0);\n"
        "        ptr[d + 64] = f32_to_bf16(x1);\n"
        "    }\n"
        "}\n\n"
        "__global__ void k_df_sliding_attn_mma_split1_batch(",
        "        apply_rope128_pair(x0, x1, pa + t + rdelta, d);\n"
        "        ptr[d]      = f32_to_bf16(x0);\n"
        "        ptr[d + 64] = f32_to_bf16(x1);\n"
        "    }\n"
        "}\n\n"
        "__global__ void k_df_sliding_attn_mma_split1_batch(",
    ),
    (
        "void dflash2_materialize_ctx_kv(cublasHandle_t cublas,\n"
        "                                const DFlash2Weights& df,\n"
        "                                DFlash2KvRing& ring,\n"
        "                                DFlash2Workspace& ws,\n"
        "                                const __nv_bfloat16* aux_concat,\n"
        "                                __nv_bfloat16* fp8_scratch,\n"
        "                                int pos_start,\n"
        "                                int n_tok,\n"
        "                                cudaStream_t stream) {",
        "void dflash2_materialize_ctx_kv(cublasHandle_t cublas,\n"
        "                                const DFlash2Weights& df,\n"
        "                                DFlash2KvRing& ring,\n"
        "                                DFlash2Workspace& ws,\n"
        "                                const __nv_bfloat16* aux_concat,\n"
        "                                __nv_bfloat16* fp8_scratch,\n"
        "                                int pos_start,\n"
        "                                int n_tok,\n"
        "                                cudaStream_t stream,\n"
        "                                int rope_delta,\n"
        "                                const int32_t* d_mrope_pos) {",
    ),
    (
        "            ring.k_ring + (size_t)l * layer_stride,\n"
        "            ring.v_ring + (size_t)l * layer_stride,\n"
        "            pos_start);",
        "            ring.k_ring + (size_t)l * layer_stride,\n"
        "            ring.v_ring + (size_t)l * layer_stride,\n"
        "            pos_start, rope_delta, d_mrope_pos);",
    ),
    (
        "                                      const int* h_pos_starts,\n"
        "                                      const int* h_n_toks,\n"
        "                                      cudaStream_t stream) {\n"
        "    if (!df.loaded || B <= 0) return;\n"
        "    if (B == 1) {\n"
        "        dflash2_materialize_ctx_kv(\n"
        "            cublas, df, *rings[0], ws,\n"
        "            aux_concat_base + (size_t)h_bidx[0] * verify_blk * kDfNumTaps * kHidden,\n"
        "            fp8_scratch, h_pos_starts[0], h_n_toks[0], stream);",
        "                                      const int* h_pos_starts,\n"
        "                                      const int* h_n_toks,\n"
        "                                      cudaStream_t stream,\n"
        "                                      const int* h_rope_deltas) {\n"
        "    if (!df.loaded || B <= 0) return;\n"
        "    if (B == 1) {\n"
        "        dflash2_materialize_ctx_kv(\n"
        "            cublas, df, *rings[0], ws,\n"
        "            aux_concat_base + (size_t)h_bidx[0] * verify_blk * kDfNumTaps * kHidden,\n"
        "            fp8_scratch, h_pos_starts[0], h_n_toks[0], stream,\n"
        "            h_rope_deltas ? h_rope_deltas[0] : 0, nullptr);",
    ),
    (
        "                rings[i]->k_ring + (size_t)l * layer_stride,\n"
        "                rings[i]->v_ring + (size_t)l * layer_stride,\n"
        "                h_pos_starts[i]);",
        "                rings[i]->k_ring + (size_t)l * layer_stride,\n"
        "                rings[i]->v_ring + (size_t)l * layer_stride,\n"
        "                h_pos_starts[i], h_rope_deltas ? h_rope_deltas[i] : 0, nullptr);",
    ),
])

# 6. src/engine.cuh
edit("src/engine.cuh", [
    (
        "    int32_t prev_tokens[2] = {kEosTokenId, kEosTokenId};",
        "    int32_t rope_delta = 0;\n    int32_t prev_tokens[2] = {kEosTokenId, kEosTokenId};",
    ),
    (
        "    int  seq_len = 0;",
        "    int  seq_len = 0;\n    int32_t rope_delta = 0;",
    ),
    (
        "        int slot_id = -1;\n        std::vector<int32_t> prompt_ids;",
        "        int slot_id = -1;\n"
        "        std::vector<int32_t> prompt_ids;\n"
        "        int32_t rope_delta = 0;\n"
        "        std::vector<uint16_t> img_embeds_bf16;\n"
        "        std::vector<int32_t>  img_embed_map;\n"
        "        std::vector<int32_t>  mrope_pos;",
    ),
    (
        "    int  alloc_slot_for_prompt(const std::vector<int32_t>& prompt_ids);",
        "    int  alloc_slot_for_prompt(const std::vector<int32_t>& prompt_ids, bool allow_prefix_cache = true);",
    ),
    (
        "    void forward_target(SlotState& slot,\n"
        "                        const int32_t* h_tokens,\n"
        "                        int T,\n"
        "                        int pos_start,\n"
        "                        bool update_state,\n"
        "                        bool capture_aux,\n"
        "                        bool compute_logits,\n"
        "                        bool logits_last_only,\n"
        "                        const uint16_t* preloaded_ple_host = nullptr);",
        "    void forward_target(SlotState& slot,\n"
        "                        const int32_t* h_tokens,\n"
        "                        int T,\n"
        "                        int pos_start,\n"
        "                        bool update_state,\n"
        "                        bool capture_aux,\n"
        "                        bool compute_logits,\n"
        "                        bool logits_last_only,\n"
        "                        const uint16_t* preloaded_ple_host = nullptr,\n"
        "                        const uint16_t* chunk_img_embeds = nullptr,\n"
        "                        const int32_t* chunk_img_map = nullptr,\n"
        "                        int n_chunk_img_embeds = 0,\n"
        "                        const int32_t* chunk_mrope_pos = nullptr);",
    ),
    (
        "    GpuBuf ws_token_ids_;       // [2048] I32",
        "    GpuBuf ws_token_ids_;       // [2048] I32\n"
        "    GpuBuf ws_img_embeds_;      // [kMaxChunk, kHidden] BF16\n"
        "    GpuBuf ws_img_idx_map_;     // [kMaxChunk] I32\n"
        "    GpuBuf ws_mrope_pos_;       // [kMaxChunk, 3] I32",
    ),
    (
        "    int32_t*  h_ids_pinned_ = nullptr;               // [4096] I32",
        "    int32_t*  h_ids_pinned_ = nullptr;               // [4096] I32\n"
        "    uint16_t* h_img_embeds_pinned_ = nullptr;\n"
        "    int32_t*  h_img_idx_pinned_ = nullptr;\n"
        "    int32_t*  h_mrope_pinned_ = nullptr;",
    ),
])

# 7. src/engine.cu
edit("src/engine.cu", [
    (
        "void SlotState::reset(cudaStream_t st) {\n"
        "    seq_len = 0;",
        "void SlotState::reset(cudaStream_t st) {\n"
        "    seq_len = 0;\n"
        "    rope_delta = 0;",
    ),
    (
        "    if (h_ids_pinned_) cudaFreeHost(h_ids_pinned_);",
        "    if (h_ids_pinned_)        cudaFreeHost(h_ids_pinned_);\n"
        "    if (h_img_embeds_pinned_) cudaFreeHost(h_img_embeds_pinned_);\n"
        "    if (h_img_idx_pinned_)    cudaFreeHost(h_img_idx_pinned_);\n"
        "    if (h_mrope_pinned_)      cudaFreeHost(h_mrope_pinned_);",
    ),
    (
        "    ws_token_ids_.alloc((size_t)kMaxChunk * 4);",
        "    ws_token_ids_.alloc((size_t)kMaxChunk * 4);\n"
        "    ws_img_embeds_.alloc((size_t)kMaxChunk * kHidden * 2);\n"
        "    ws_img_idx_map_.alloc((size_t)kMaxChunk * sizeof(int32_t));\n"
        "    ws_mrope_pos_.alloc((size_t)kMaxChunk * 3 * sizeof(int32_t));",
    ),
    (
        "    CUDA_CHECK(cudaHostAlloc(&h_ids_pinned_, (size_t)(kMaxChunk + kMaxSlots * kDfBlock) * sizeof(int32_t), cudaHostAllocDefault));",
        "    CUDA_CHECK(cudaHostAlloc(&h_ids_pinned_, (size_t)(kMaxChunk + kMaxSlots * kDfBlock) * sizeof(int32_t), cudaHostAllocDefault));\n"
        "    CUDA_CHECK(cudaHostAlloc(&h_img_embeds_pinned_, (size_t)kMaxChunk * kHidden * 2, cudaHostAllocDefault));\n"
        "    CUDA_CHECK(cudaHostAlloc(&h_img_idx_pinned_, (size_t)kMaxChunk * sizeof(int32_t), cudaHostAllocDefault));\n"
        "    CUDA_CHECK(cudaHostAlloc(&h_mrope_pinned_, (size_t)kMaxChunk * 3 * sizeof(int32_t), cudaHostAllocDefault));",
    ),
    (
        "                        fp8_scr, pos_start, T, !update_state, stream_main_, d_pos_start);",
        "                        fp8_scr, pos_start, T, !update_state, stream_main_, d_pos_start,\n"
        "                        slot.rope_delta, d_pos_start ? &d_step_meta_.as<StepMeta>()->rope_delta : nullptr, nullptr);",
    ),
    (
        "    h_step_meta_->pos_start    = pos_anchor;\n"
        "    h_step_meta_->anchor_token = anchor;\n"
        "    h_step_meta_->temperature  = temperature;",
        "    h_step_meta_->pos_start    = pos_anchor;\n"
        "    h_step_meta_->anchor_token = anchor;\n"
        "    h_step_meta_->temperature  = temperature;\n"
        "    h_step_meta_->rope_delta   = slot.rope_delta;",
    ),
    (
        "    for (int b = 0; b < B; ++b) {\n"
        "        const SlotState& sl = slots_[slot_ids[b]];\n"
        "        m.ple_conv[b]   = sl.ple_conv.as<__nv_bfloat16>();",
        "    for (int b = 0; b < B; ++b) {\n"
        "        const SlotState& sl = slots_[slot_ids[b]];\n"
        "        m.rope_delta[b] = sl.rope_delta;\n"
        "        m.ple_conv[b]   = sl.ple_conv.as<__nv_bfloat16>();",
    ),
    (
        "void Engine::forward_target(SlotState& slot,\n"
        "                            const int32_t* h_tokens,\n"
        "                            int T,\n"
        "                            int pos_start,\n"
        "                            bool update_state,\n"
        "                            bool capture_aux,\n"
        "                            bool compute_logits,\n"
        "                            bool logits_last_only,\n"
        "                            const uint16_t* preloaded_ple_host) {",
        "void Engine::forward_target(SlotState& slot,\n"
        "                            const int32_t* h_tokens,\n"
        "                            int T,\n"
        "                            int pos_start,\n"
        "                            bool update_state,\n"
        "                            bool capture_aux,\n"
        "                            bool compute_logits,\n"
        "                            bool logits_last_only,\n"
        "                            const uint16_t* preloaded_ple_host,\n"
        "                            const uint16_t* chunk_img_embeds,\n"
        "                            const int32_t* chunk_img_map,\n"
        "                            int n_chunk_img_embeds,\n"
        "                            const int32_t* chunk_mrope_pos) {",
    ),
    (
        "    // 2) Embed tokens and expand to 4 HC streams [T, 4, 2048]\n"
        "    embed_lookup_bf16(weights_.embed_tokens, ws_token_ids_.as<int32_t>(),\n"
        "                      ws_hyper_.as<__nv_bfloat16>(), T, true, stream_main_);",
        "    const bool use_img = (chunk_img_embeds != nullptr && chunk_img_map != nullptr && n_chunk_img_embeds > 0);\n"
        "    const int32_t* d_mrope = nullptr;\n"
        "    if (chunk_mrope_pos != nullptr) {\n"
        "        std::memcpy(h_mrope_pinned_, chunk_mrope_pos, (size_t)T * 3 * sizeof(int32_t));\n"
        "        CUDA_CHECK(cudaMemcpyAsync(ws_mrope_pos_.ptr, h_mrope_pinned_, (size_t)T * 3 * sizeof(int32_t),\n"
        "                                   cudaMemcpyHostToDevice, stream_main_));\n"
        "        d_mrope = ws_mrope_pos_.as<int32_t>();\n"
        "    }\n"
        "    if (use_img) {\n"
        "        std::memcpy(h_img_embeds_pinned_, chunk_img_embeds, (size_t)n_chunk_img_embeds * kHidden * sizeof(uint16_t));\n"
        "        std::memcpy(h_img_idx_pinned_, chunk_img_map, (size_t)T * sizeof(int32_t));\n"
        "        CUDA_CHECK(cudaMemcpyAsync(ws_img_embeds_.ptr, h_img_embeds_pinned_, (size_t)n_chunk_img_embeds * kHidden * sizeof(uint16_t),\n"
        "                                   cudaMemcpyHostToDevice, stream_main_));\n"
        "        CUDA_CHECK(cudaMemcpyAsync(ws_img_idx_map_.ptr, h_img_idx_pinned_, (size_t)T * sizeof(int32_t),\n"
        "                                   cudaMemcpyHostToDevice, stream_main_));\n"
        "    }\n\n"
        "    // 2) Embed tokens and expand to 4 HC streams [T, 4, 2048]\n"
        "    embed_lookup_bf16(weights_.embed_tokens, ws_token_ids_.as<int32_t>(),\n"
        "                      ws_hyper_.as<__nv_bfloat16>(), T, true, stream_main_);\n"
        "    if (use_img) {\n"
        "        inject_image_embeds_bf16(ws_img_embeds_.as<__nv_bfloat16>(), ws_img_idx_map_.as<int32_t>(),\n"
        "                                 ws_hyper_.as<__nv_bfloat16>(), T, stream_main_);\n"
        "    }",
    ),
    (
        "                        ws_qsa_split_ml_.as<float>(),\n"
        "                        fp8_scr, pos_start, T, !update_state, stream_main_);",
        "                        ws_qsa_split_ml_.as<float>(),\n"
        "                        fp8_scr, pos_start, T, !update_state, stream_main_, nullptr,\n"
        "                        slot.rope_delta, nullptr, d_mrope);",
    ),
    (
        "    ck.pos = pos;\n"
        "    ck.prev_tokens[0] = slot.prev_tokens[0];",
        "    ck.pos = pos;\n"
        "    ck.rope_delta = slot.rope_delta;\n"
        "    ck.prev_tokens[0] = slot.prev_tokens[0];",
    ),
    (
        "    slot.seq_len = ck.pos;\n"
        "    slot.pending_token = -1;",
        "    slot.seq_len = ck.pos;\n"
        "    slot.rope_delta = ck.rope_delta;\n"
        "    slot.pending_token = -1;",
    ),
    (
        "int Engine::alloc_slot_for_prompt(const std::vector<int32_t>& prompt_ids) {\n"
        "    // 1) Check longest usable prefix match among idle slots AND busy slots (eligible for D2D clone!)\n"
        "    int best_s = -1;\n"
        "    int best_pos = 0;\n"
        "    uint64_t best_lru = 0;\n"
        "    int best_busy_pos = 0;\n"
        "    for (int s = 0; s < cfg_.max_slots; ++s) {",
        "int Engine::alloc_slot_for_prompt(const std::vector<int32_t>& prompt_ids, bool allow_prefix_cache) {\n"
        "    // 1) Check longest usable prefix match among idle slots AND busy slots (eligible for D2D clone!)\n"
        "    int best_s = -1;\n"
        "    int best_pos = 0;\n"
        "    uint64_t best_lru = 0;\n"
        "    int best_busy_pos = 0;\n"
        "    if (allow_prefix_cache) for (int s = 0; s < cfg_.max_slots; ++s) {",
    ),
    (
        "    } else {\n"
        "        slot.reset(stream_main_);\n"
        "        s.prefill_off = 0;\n"
        "        s.stats.cached_tokens = 0;\n"
        "    }",
        "    } else {\n"
        "        slot.reset(stream_main_);\n"
        "        slot.rope_delta = s.rope_delta;\n"
        "        s.prefill_off = 0;\n"
        "        s.stats.cached_tokens = 0;\n"
        "    }",
    ),
    (
        "    forward_target(slot, s.prompt_ids.data() + chunk_start, chunk, chunk_start,\n"
        "                   /*update_state=*/true,\n"
        "                   /*capture_aux=*/need_aux,\n"
        "                   /*compute_logits=*/is_last,\n"
        "                   /*logits_last_only=*/true,\n"
        "                   preloaded);\n"
        "    update_prev_tokens(slot.prev_tokens, s.prompt_ids.data() + chunk_start, chunk);\n"
        "\n"
        "    // If other slots are decoding on the same tick, join the overlapped prefetch (already done!)\n"
        "    // before step_decode_batch touches ple_disk so ple_disk stays 100% single-threaded!\n"
        "    if (spawn_next_ple && other_decoding && s.ple_th.joinable()) {\n"
        "        s.ple_th.join();\n"
        "    }\n"
        "\n"
        "    if (need_aux) {\n"
        "        int sub_beg = std::max(0, df_win_start - chunk_start);\n"
        "        int sub_n   = chunk - sub_beg;\n"
        "        dflash2_materialize_ctx_kv(\n"
        "            cublas_main_, weights_.dflash2, slot.df_ring, df2_ws_,\n"
        "            ws_aux_concat_.as<__nv_bfloat16>() + (size_t)sub_beg * kDfNumTaps * kHidden,\n"
        "            ws_fp8_dequant_.as<__nv_bfloat16>(),\n"
        "            chunk_start + sub_beg, sub_n, stream_main_);\n"
        "    }",
        "    const uint16_t* c_img_ptr = nullptr;\n"
        "    const int32_t*  c_map_ptr = nullptr;\n"
        "    int             c_img_cnt = 0;\n"
        "    std::vector<int32_t>  local_img_map;\n"
        "    std::vector<uint16_t> local_img_embeds;\n"
        "    if (!s.img_embeds_bf16.empty() && (int)s.img_embed_map.size() == L) {\n"
        "        local_img_map.assign(chunk, -1);\n"
        "        for (int ti = 0; ti < chunk; ++ti) {\n"
        "            int gi = s.img_embed_map[chunk_start + ti];\n"
        "            if (gi >= 0) {\n"
        "                local_img_map[ti] = c_img_cnt++;\n"
        "                const uint16_t* src_e = s.img_embeds_bf16.data() + (size_t)gi * kHidden;\n"
        "                local_img_embeds.insert(local_img_embeds.end(), src_e, src_e + kHidden);\n"
        "            }\n"
        "        }\n"
        "        if (c_img_cnt > 0) {\n"
        "            c_img_ptr = local_img_embeds.data();\n"
        "            c_map_ptr = local_img_map.data();\n"
        "        }\n"
        "    }\n"
        "    const int32_t* c_mrope_ptr = (!s.mrope_pos.empty() && (int)s.mrope_pos.size() == L * 3)\n"
        "        ? (s.mrope_pos.data() + (size_t)chunk_start * 3)\n"
        "        : nullptr;\n"
        "    forward_target(slot, s.prompt_ids.data() + chunk_start, chunk, chunk_start,\n"
        "                   /*update_state=*/true,\n"
        "                   /*capture_aux=*/need_aux,\n"
        "                   /*compute_logits=*/is_last,\n"
        "                   /*logits_last_only=*/true,\n"
        "                   preloaded,\n"
        "                   c_img_ptr, c_map_ptr, c_img_cnt, c_mrope_ptr);\n"
        "    update_prev_tokens(slot.prev_tokens, s.prompt_ids.data() + chunk_start, chunk);\n"
        "\n"
        "    // If other slots are decoding on the same tick, join the overlapped prefetch (already done!)\n"
        "    // before step_decode_batch touches ple_disk so ple_disk stays 100% single-threaded!\n"
        "    if (spawn_next_ple && other_decoding && s.ple_th.joinable()) {\n"
        "        s.ple_th.join();\n"
        "    }\n"
        "\n"
        "    if (need_aux) {\n"
        "        int sub_beg = std::max(0, df_win_start - chunk_start);\n"
        "        int sub_n   = chunk - sub_beg;\n"
        "        const int32_t* df_mrope = c_mrope_ptr ? (ws_mrope_pos_.as<int32_t>() + (size_t)sub_beg * 3) : nullptr;\n"
        "        dflash2_materialize_ctx_kv(\n"
        "            cublas_main_, weights_.dflash2, slot.df_ring, df2_ws_,\n"
        "            ws_aux_concat_.as<__nv_bfloat16>() + (size_t)sub_beg * kDfNumTaps * kHidden,\n"
        "            ws_fp8_dequant_.as<__nv_bfloat16>(),\n"
        "            chunk_start + sub_beg, sub_n, stream_main_, slot.rope_delta, df_mrope);\n"
        "    }",
    ),
    (
        "        int ctx_bidx[kMaxSlots], ctx_pos[kMaxSlots], ctx_ntok[kMaxSlots];\n"
        "        const int n_act = (int)still_active.size();\n"
        "        for (int i = 0; i < n_act; ++i) {\n"
        "            int b = active_bidx[i];\n"
        "            ctx_rings[i] = &slots_[still_active[i]->slot_id].df_ring;\n"
        "            ctx_bidx[i]  = b;\n"
        "            ctx_pos[i]   = pos_verifys[b];\n"
        "            ctx_ntok[i]  = commit_n[b];\n"
        "        }\n"
        "        dflash2_materialize_ctx_kv_batch(\n"
        "            cublas_main_, weights_.dflash2, ctx_rings, df2_ws_,\n"
        "            ws_aux_concat_.as<__nv_bfloat16>(),\n"
        "            ws_fp8_dequant_.as<__nv_bfloat16>(),\n"
        "            n_act, verify_blk, ctx_bidx, ctx_pos, ctx_ntok, stream_main_);",
        "        int ctx_bidx[kMaxSlots], ctx_pos[kMaxSlots], ctx_ntok[kMaxSlots], ctx_rdelta[kMaxSlots];\n"
        "        const int n_act = (int)still_active.size();\n"
        "        for (int i = 0; i < n_act; ++i) {\n"
        "            int b = active_bidx[i];\n"
        "            ctx_rings[i]  = &slots_[still_active[i]->slot_id].df_ring;\n"
        "            ctx_bidx[i]   = b;\n"
        "            ctx_pos[i]    = pos_verifys[b];\n"
        "            ctx_ntok[i]   = commit_n[b];\n"
        "            ctx_rdelta[i] = slots_[still_active[i]->slot_id].rope_delta;\n"
        "        }\n"
        "        dflash2_materialize_ctx_kv_batch(\n"
        "            cublas_main_, weights_.dflash2, ctx_rings, df2_ws_,\n"
        "            ws_aux_concat_.as<__nv_bfloat16>(),\n"
        "            ws_fp8_dequant_.as<__nv_bfloat16>(),\n"
        "            n_act, verify_blk, ctx_bidx, ctx_pos, ctx_ntok, stream_main_, ctx_rdelta);",
    ),
])

# 8. src/main.cu -> add MMREQ support + pass allow_prefix_cache
edit("src/main.cu", [
    (
        "struct QueuedReq {\n"
        "    int fd = -1;\n"
        "    std::string req_id;\n"
        "    pico::SamplingParams sp;\n"
        "    std::vector<int32_t> prompt_ids;\n"
        "};",
        "struct QueuedReq {\n"
        "    int fd = -1;\n"
        "    std::string req_id;\n"
        "    pico::SamplingParams sp;\n"
        "    std::vector<int32_t> prompt_ids;\n"
        "    int32_t rope_delta = 0;\n"
        "    std::vector<uint16_t> img_embeds_bf16;\n"
        "    std::vector<int32_t>  img_embed_map;\n"
        "    std::vector<int32_t>  mrope_pos;\n"
        "};",
    ),
    (
        "                        } else if (line.rfind(\"REQ \", 0) == 0) {\n"
        "                            std::istringstream iss(line.substr(4));\n"
        "                            QueuedReq qr;\n"
        "                            std::string stop_csv, prompt_csv;\n"
        "                            if (!(iss >> qr.req_id >> qr.sp.max_tokens >> qr.sp.temperature\n"
        "                                      >> qr.sp.top_p >> qr.sp.top_k >> qr.sp.seed >> stop_csv >> prompt_csv)) {",
        "                        } else if (line.rfind(\"REQ \", 0) == 0 || line.rfind(\"MMREQ \", 0) == 0) {\n"
        "                            const bool is_mm = (line.rfind(\"MMREQ \", 0) == 0);\n"
        "                            std::istringstream iss(line.substr(is_mm ? 6 : 4));\n"
        "                            QueuedReq qr;\n"
        "                            std::string stop_csv, prompt_csv, mm_path;\n"
        "                            bool hdr_ok = bool(iss >> qr.req_id >> qr.sp.max_tokens >> qr.sp.temperature\n"
        "                                                    >> qr.sp.top_p >> qr.sp.top_k >> qr.sp.seed >> stop_csv >> prompt_csv);\n"
        "                            if (hdr_ok && is_mm) hdr_ok = bool(iss >> mm_path);\n"
        "                            if (!hdr_ok) {",
    ),
    (
        "                                } else {\n"
        "                                    qr.fd = c.fd;\n"
        "                                    c.fd = -1; // ownership transferred to queue\n"
        "                                    queue.push_back(std::move(qr));\n"
        "                                }\n"
        "                            }\n"
        "                        } else {\n"
        "                            write_all_fd(c.fd, \"ERR unknown_cmd\\n\");",
        "                                } else {\n"
        "                                    bool mm_ok = true;\n"
        "                                    if (is_mm) {\n"
        "                                        std::ifstream mf(mm_path, std::ios::binary);\n"
        "                                        if (!mf) {\n"
        "                                            mm_ok = false;\n"
        "                                        } else {\n"
        "                                            int32_t hdr[3] = {};\n"
        "                                            mf.read(reinterpret_cast<char*>(hdr), sizeof(hdr));\n"
        "                                            int32_t mdelta = hdr[0];\n"
        "                                            uint32_t mlen = static_cast<uint32_t>(hdr[1]);\n"
        "                                            uint32_t nimg = static_cast<uint32_t>(hdr[2]);\n"
        "                                            if (!mf || mlen != qr.prompt_ids.size()) {\n"
        "                                                mm_ok = false;\n"
        "                                            } else {\n"
        "                                                qr.rope_delta = mdelta;\n"
        "                                                qr.mrope_pos.resize((size_t)mlen * 3);\n"
        "                                                mf.read(reinterpret_cast<char*>(qr.mrope_pos.data()), qr.mrope_pos.size() * sizeof(int32_t));\n"
        "                                                qr.img_embeds_bf16.resize((size_t)nimg * pico::kHidden);\n"
        "                                                if (nimg > 0) {\n"
        "                                                    mf.read(reinterpret_cast<char*>(qr.img_embeds_bf16.data()), qr.img_embeds_bf16.size() * sizeof(uint16_t));\n"
        "                                                }\n"
        "                                                if (!mf) mm_ok = false;\n"
        "                                                if (mm_ok && nimg > 0) {\n"
        "                                                    qr.img_embed_map.assign(mlen, -1);\n"
        "                                                    uint32_t cur_img = 0;\n"
        "                                                    for (size_t k = 0; k < mlen; ++k) {\n"
        "                                                        if (qr.prompt_ids[k] == pico::kImagePadTokenId && cur_img < nimg) {\n"
        "                                                            qr.img_embed_map[k] = static_cast<int32_t>(cur_img++);\n"
        "                                                        }\n"
        "                                                    }\n"
        "                                                }\n"
        "                                            }\n"
        "                                        }\n"
        "                                        ::unlink(mm_path.c_str());\n"
        "                                    }\n"
        "                                    if (!mm_ok) {\n"
        "                                        write_all_fd(c.fd, \"ERR bad_mm_payload\\n\");\n"
        "                                        ::close(c.fd);\n"
        "                                        c.fd = -1;\n"
        "                                    } else {\n"
        "                                        qr.fd = c.fd;\n"
        "                                        c.fd = -1;\n"
        "                                        queue.push_back(std::move(qr));\n"
        "                                    }\n"
        "                                }\n"
        "                            }\n"
        "                        } else {\n"
        "                            write_all_fd(c.fd, \"ERR unknown_cmd\\n\");",
    ),
    (
        "            int sid = eng.alloc_slot_for_prompt(qr.prompt_ids);",
        "            const bool allow_pc = qr.img_embeds_bf16.empty();\n"
        "            int sid = eng.alloc_slot_for_prompt(qr.prompt_ids, allow_pc);",
    ),
    (
        "            job->sess.prompt_ids = std::move(qr.prompt_ids);",
        "            job->sess.prompt_ids = std::move(qr.prompt_ids);\n"
        "            job->sess.rope_delta = qr.rope_delta;\n"
        "            job->sess.img_embeds_bf16 = std::move(qr.img_embeds_bf16);\n"
        "            job->sess.img_embed_map = std::move(qr.img_embed_map);\n"
        "            job->sess.mrope_pos = std::move(qr.mrope_pos);",
    ),
    (
        "            eng.start_session(job->sess, sid, /*allow_prefix_cache=*/true);",
        "            eng.start_session(job->sess, sid, /*allow_prefix_cache=*/allow_pc);",
    ),
])

print("ALL_CPP_PATCHED_OK")
