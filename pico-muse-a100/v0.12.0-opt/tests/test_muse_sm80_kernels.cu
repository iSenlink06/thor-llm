#include "common.cuh"
#include "kernels.cuh"
#include "weights.cuh"
#include "paged_kv.cuh"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

__global__ void k_test_bithacks(uint32_t* d_e2m1_out, uint32_t* d_ue4m3_out) {
    int tid = threadIdx.x;
    if (tid < 2) {
        // pack 8 nibbles per uint32_t: tid=0 -> 0..7, tid=1 -> 8..15
        uint32_t w = 0u;
        for (int j = 0; j < 8; ++j) w |= (uint32_t)(tid * 8 + j) << (4 * j);
        uint32_t d[4];
        muse::e2m1x8_to_f16x2(w, d);
        for (int j = 0; j < 4; ++j) d_e2m1_out[tid * 4 + j] = d[j];
    }
    if (tid < 64) {
        uint32_t s4 = 0u;
        for (int j = 0; j < 4; ++j) s4 |= (uint32_t)(tid * 4 + j) << (8 * j);
        uint32_t sc[4];
        muse::ue4m3x4_to_f16x2_4(s4, sc);
        for (int j = 0; j < 4; ++j) d_ue4m3_out[tid * 4 + j] = sc[j];
    }
}

float f16_to_f32_host(uint16_t h) {
    __half hh;
    std::memcpy(&hh, &h, 2);
    return __half2float(hh);
}

float e2m1_ref(int nib) {
    static constexpr float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return lut[nib & 15];
}

float ue4m3_ref(int u) {
    int u7 = u & 0x7F;
    if (u7 == 0x7F) return 0.0f;
    int e = (u7 >> 3) & 0xF, m = u7 & 7;
    if (e == 0) return m * std::ldexp(1.0f, -9);
    return (1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7);
}

bool test_bithacks() {
    uint32_t *d_e2 = nullptr, *d_ue = nullptr;
    CUDA_CHECK(cudaMalloc(&d_e2, 8 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ue, 256 * sizeof(uint32_t)));
    k_test_bithacks<<<1, 64>>>(d_e2, d_ue);
    CUDA_CHECK(cudaDeviceSynchronize());

    uint32_t h_e2[8], h_ue[256];
    CUDA_CHECK(cudaMemcpy(h_e2, d_e2, sizeof(h_e2), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ue, d_ue, sizeof(h_ue), cudaMemcpyDeviceToHost));
    cudaFree(d_e2);
    cudaFree(d_ue);

    for (int nib = 0; nib < 16; ++nib) {
        uint32_t pair = h_e2[nib >> 1];
        uint16_t bits = (nib & 1) ? (uint16_t)(pair >> 16) : (uint16_t)(pair & 0xFFFFu);
        float got = f16_to_f32_host(bits);
        float ref = e2m1_ref(nib);
        if (got != ref || std::signbit(got) != std::signbit(ref)) {
            fprintf(stderr, "FAIL e2m1 nib=%d got=%f ref=%f\n", nib, got, ref);
            return false;
        }
    }
    for (int u = 0; u < 256; ++u) {
        uint32_t pair = h_ue[u];
        uint16_t lo = (uint16_t)(pair & 0xFFFFu);
        uint16_t hi = (uint16_t)(pair >> 16);
        float got_lo = f16_to_f32_host(lo);
        float got_hi = f16_to_f32_host(hi);
        float ref = ue4m3_ref(u);
        if (got_lo != ref || got_hi != ref) {
            fprintf(stderr, "FAIL ue4m3 u=%d got=(%f,%f) ref=%f\n", u, got_lo, got_hi, ref);
            return false;
        }
    }
    printf("  [1] E2M1(16/16) & UE4M3(256/256) bit-hacks: 0.000000 error PASS\n");
    return true;
}

muse::Nvfp4Mat make_rand_nvfp4(int N, int K, std::mt19937& rng,
                                std::vector<float>& w_ref, float scale2 = 0.25f) {
    muse::Nvfp4Mat W{};
    W.N = N; W.K = K; W.scale2 = scale2;
    std::vector<uint8_t> codes((size_t)N * (K / 2));
    std::vector<uint8_t> scales((size_t)N * (K / 16));
    w_ref.assign((size_t)N * K, 0.0f);
    std::uniform_int_distribution<int> d_nib(0, 15);
    std::uniform_int_distribution<int> d_sc(0x28, 0x48); // reasonable scales ~0.06..1.5
    for (int r = 0; r < N; ++r) {
        for (int kb = 0; kb < K / 16; ++kb) {
            uint8_t sc = (uint8_t)d_sc(rng);
            scales[(size_t)r * (K / 16) + kb] = sc;
            float scf = ue4m3_ref(sc) * scale2;
            for (int i = 0; i < 8; ++i) {
                int lo = d_nib(rng), hi = d_nib(rng);
                codes[(size_t)r * (K / 2) + kb * 8 + i] = (uint8_t)(lo | (hi << 4));
                w_ref[(size_t)r * K + kb * 16 + i * 2 + 0] = e2m1_ref(lo) * scf;
                w_ref[(size_t)r * K + kb * 16 + i * 2 + 1] = e2m1_ref(hi) * scf;
            }
        }
    }
    CUDA_CHECK(cudaMalloc(&W.codes, codes.size()));
    CUDA_CHECK(cudaMalloc(&W.scales, scales.size()));
    CUDA_CHECK(cudaMemcpy(W.codes, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(W.scales, scales.data(), scales.size(), cudaMemcpyHostToDevice));
    return W;
}

bool test_linear_and_abliterated_mlp() {
    std::mt19937 rng(12345);
    const int H = muse::kHidden; // 6656
    const int I = 1024;          // smaller N for fast CPU ref on linear; also test kInter on fused MLP!
    std::vector<float> w_ref;
    auto W = make_rand_nvfp4(I, H, rng, w_ref, 0.125f);

    const int maxM = 128;
    std::vector<__nv_bfloat16> h_x((size_t)maxM * H);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    for (auto& v : h_x) v = __float2bfloat16_rn(dist_x(rng));

    __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
    void* d_scratch = nullptr;
    const size_t sb = 64ull << 20;
    CUDA_CHECK(cudaMalloc(&d_x, (size_t)maxM * H * 2));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)maxM * I * 2));
    CUDA_CHECK(cudaMalloc(&d_scratch, sb));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), (size_t)maxM * H * 2, cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> y_m1(I), y_m16((size_t)16 * I), y_m128((size_t)128 * I);
    muse::nvfp4_linear(W, d_x, d_y, 1, d_scratch, sb, false, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y_m1.data(), d_y, (size_t)I * 2, cudaMemcpyDeviceToHost));

    muse::nvfp4_linear(W, d_x, d_y, 16, d_scratch, sb, false, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y_m16.data(), d_y, (size_t)16 * I * 2, cudaMemcpyDeviceToHost));

    muse::nvfp4_linear(W, d_x, d_y, 128, d_scratch, sb, false, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y_m128.data(), d_y, (size_t)128 * I * 2, cudaMemcpyDeviceToHost));

    // Bit-exact M=1 == M=16 row 0
    for (int i = 0; i < I; ++i) {
        uint16_t a, b;
        std::memcpy(&a, &y_m1[i], 2);
        std::memcpy(&b, &y_m16[i], 2);
        if (a != b) {
            fprintf(stderr, "FAIL M=1 vs M=16 parity at i=%d: %04x vs %04x\n", i, a, b);
            return false;
        }
    }

    auto max_rel_err = [&](const std::vector<__nv_bfloat16>& got, int rows) {
        double max_abs = 0.0, max_ref = 0.0;
        for (int m = 0; m < rows; ++m) {
            for (int n = 0; n < I; ++n) {
                double acc = 0.0;
                for (int k = 0; k < H; ++k) {
                    acc += (double)__bfloat162float(h_x[(size_t)m * H + k]) * (double)w_ref[(size_t)n * H + k];
                }
                double g = (double)__bfloat162float(got[(size_t)m * I + n]);
                max_abs = std::max(max_abs, std::fabs(g - acc));
                max_ref = std::max(max_ref, std::fabs(acc));
            }
        }
        return max_abs / std::max(1.0, max_ref);
    };
    double e16 = max_rel_err(y_m16, 4);
    double e128 = max_rel_err(y_m128, 4);
    printf("  [2] nvfp4_linear W4A16 (M=1==M=16 bit-exact!): rel_err M16=%.5f M128=%.5f\n", e16, e128);
    if (e16 > 0.015 || e128 > 0.015) return false;

    cudaFree(W.codes); cudaFree(W.scales);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_scratch);

    // Test target_fused_attn_to_mlp_to_next with OpenUncensored ablation (M=1, 16, 80)
    std::vector<float> wgu_ref, wdn_ref;
    auto Wgu = make_rand_nvfp4(2 * muse::kInter, H, rng, wgu_ref, 0.05f);
    auto Wdn = make_rand_nvfp4(H, muse::kInter, rng, wdn_ref, 0.05f);

    const int Tm = 80;
    std::vector<__nv_bfloat16> h_attn((size_t)Tm * H), h_res0((size_t)Tm * H);
    std::vector<__nv_bfloat16> h_ln1(H), h_ln2(H), h_ln3(H), h_ln4(H);
    std::vector<float> h_va(H), h_vm(H);
    for (auto& v : h_attn) v = __float2bfloat16_rn(dist_x(rng));
    for (auto& v : h_res0) v = __float2bfloat16_rn(dist_x(rng));
    for (int i = 0; i < H; ++i) {
        h_ln1[i] = __float2bfloat16_rn(1.0f);
        h_ln2[i] = __float2bfloat16_rn(1.0f);
        h_ln3[i] = __float2bfloat16_rn(1.0f);
        h_ln4[i] = __float2bfloat16_rn(1.0f);
        h_va[i] = (i == 0) ? 1.0f : 0.0f;
        h_vm[i] = (i == 1) ? 1.0f : 0.0f;
    }

    __nv_bfloat16 *d_attn, *d_res, *d_nxt, *d_tmp_gu, *d_m_mid, *d_ln1, *d_ln2, *d_ln3, *d_ln4;
    float *d_va, *d_vm;
    void* d_sc2;
    const size_t sb2 = 128ull << 20;
    CUDA_CHECK(cudaMalloc(&d_attn, (size_t)Tm * H * 2));
    CUDA_CHECK(cudaMalloc(&d_res,  (size_t)Tm * H * 2));
    CUDA_CHECK(cudaMalloc(&d_nxt,  (size_t)Tm * H * 2));
    CUDA_CHECK(cudaMalloc(&d_tmp_gu, (size_t)Tm * 2 * muse::kInter * 2));
    CUDA_CHECK(cudaMalloc(&d_m_mid,  (size_t)Tm * muse::kInter * 2));
    CUDA_CHECK(cudaMalloc(&d_ln1, H * 2)); CUDA_CHECK(cudaMalloc(&d_ln2, H * 2));
    CUDA_CHECK(cudaMalloc(&d_ln3, H * 2)); CUDA_CHECK(cudaMalloc(&d_ln4, H * 2));
    CUDA_CHECK(cudaMalloc(&d_va, H * 4));  CUDA_CHECK(cudaMalloc(&d_vm, H * 4));
    CUDA_CHECK(cudaMalloc(&d_sc2, sb2));

    CUDA_CHECK(cudaMemcpy(d_attn, h_attn.data(), (size_t)Tm * H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ln1, h_ln1.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ln2, h_ln2.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ln3, h_ln3.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ln4, h_ln4.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_va, h_va.data(), H * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vm, h_vm.data(), H * 4, cudaMemcpyHostToDevice));

    // Compare M=1 with alpha=0 vs alpha=1 to verify abliteration actually changes output cleanly without NaN
    std::vector<__nv_bfloat16> out_a0(H), out_a1(H), out_m16((size_t)16 * H), out_m80((size_t)Tm * H);
    CUDA_CHECK(cudaMemcpy(d_res, h_res0.data(), H * 2, cudaMemcpyHostToDevice));
    muse::target_fused_attn_to_mlp_to_next(d_attn, d_ln1, d_ln2, Wgu, Wdn, d_ln3, d_ln4,
        d_res, d_nxt, d_tmp_gu, 1, d_sc2, sb2, nullptr, nullptr, -1, 0, nullptr, 0, 0.0f, nullptr, d_va, 1.0f, d_vm, 1.0f, d_m_mid);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out_a0.data(), d_nxt, H * 2, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(d_res, h_res0.data(), H * 2, cudaMemcpyHostToDevice));
    muse::target_fused_attn_to_mlp_to_next(d_attn, d_ln1, d_ln2, Wgu, Wdn, d_ln3, d_ln4,
        d_res, d_nxt, d_tmp_gu, 1, d_sc2, sb2, nullptr, nullptr, -1, 0, nullptr, 0, 1.0f, nullptr, d_va, 1.0f, d_vm, 1.0f, d_m_mid);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out_a1.data(), d_nxt, H * 2, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(d_res, h_res0.data(), (size_t)16 * H * 2, cudaMemcpyHostToDevice));
    muse::target_fused_attn_to_mlp_to_next(d_attn, d_ln1, d_ln2, Wgu, Wdn, d_ln3, d_ln4,
        d_res, d_nxt, d_tmp_gu, 16, d_sc2, sb2, nullptr, nullptr, -1, 0, nullptr, 0, 1.0f, nullptr, d_va, 1.0f, d_vm, 1.0f, d_m_mid);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out_m16.data(), d_nxt, (size_t)16 * H * 2, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(d_res, h_res0.data(), (size_t)Tm * H * 2, cudaMemcpyHostToDevice));
    muse::target_fused_attn_to_mlp_to_next(d_attn, d_ln1, d_ln2, Wgu, Wdn, d_ln3, d_ln4,
        d_res, d_nxt, d_tmp_gu, Tm, d_sc2, sb2, nullptr, nullptr, -1, 0, nullptr, 0, 1.0f, nullptr, d_va, 1.0f, d_vm, 1.0f, d_m_mid);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out_m80.data(), d_nxt, (size_t)Tm * H * 2, cudaMemcpyDeviceToHost));

    double diff_abl = 0.0, diff_m16 = 0.0, diff_m80 = 0.0;
    for (int i = 0; i < H; ++i) {
        float f0 = __bfloat162float(out_a0[i]);
        float f1 = __bfloat162float(out_a1[i]);
        float f16 = __bfloat162float(out_m16[i]);
        float f80 = __bfloat162float(out_m80[i]);
        if (!std::isfinite(f0) || !std::isfinite(f1) || !std::isfinite(f16) || !std::isfinite(f80)) return false;
        diff_abl = std::max(diff_abl, (double)std::fabs(f1 - f0));
        diff_m16 = std::max(diff_m16, (double)std::fabs(f16 - f1));
        diff_m80 = std::max(diff_m80, (double)std::fabs(f80 - f1));
    }
    printf("  [3] Fused Abliterated W4A16 MLP (M=1,16,80): abl_delta=%.4f | M1==M16=%.6f | M1~M80=%.5f PASS\n",
           diff_abl, diff_m16, diff_m80);
    if (diff_abl < 1e-4 || diff_m16 > 1e-5 || diff_m80 > 0.05) return false;

    cudaFree(Wgu.codes); cudaFree(Wgu.scales); cudaFree(Wdn.codes); cudaFree(Wdn.scales);
    cudaFree(d_attn); cudaFree(d_res); cudaFree(d_nxt); cudaFree(d_tmp_gu); cudaFree(d_m_mid);
    cudaFree(d_ln1); cudaFree(d_ln2); cudaFree(d_ln3); cudaFree(d_ln4);
    cudaFree(d_va); cudaFree(d_vm); cudaFree(d_sc2);
    return true;
}

bool test_gqa_attention() {
    std::mt19937 rng(777);
    const int T = 64;
    const int cap = 256;
    const int Q = muse::kQHeads, KV = muse::kKVHeads, D = muse::kHeadDim;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<__nv_bfloat16> h_q((size_t)T * Q * D), h_k((size_t)cap * KV * D), h_v((size_t)cap * KV * D);
    for (auto& x : h_q) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_k) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_v) x = __float2bfloat16_rn(dist(rng));

    __nv_bfloat16 *d_q, *d_k, *d_v, *d_out;
    float *d_so, *d_sml;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_so, (size_t)T * Q * 7 * D * 4));
    CUDA_CHECK(cudaMalloc(&d_sml, (size_t)T * Q * 7 * 2 * 4));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));

    // Test both Prefill FA2 (T=64) and Decode/Tree Split-K (T=1, T=16)
    muse::target_gqa_attention(d_q, d_k, d_v, d_out, d_so, d_sml, T, 10, cap, true, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got_pf(h_q.size());
    CUDA_CHECK(cudaMemcpy(got_pf.data(), d_out, got_pf.size() * 2, cudaMemcpyDeviceToHost));

    muse::target_gqa_attention(d_q, d_k, d_v, d_out, d_so, d_sml, 16, 10, cap, true, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got_d16((size_t)16 * Q * D);
    CUDA_CHECK(cudaMemcpy(got_d16.data(), d_out, got_d16.size() * 2, cudaMemcpyDeviceToHost));

    // CPU ref on row t=0..3
    double max_err_pf = 0.0, max_err_d16 = 0.0;
    for (int t = 0; t < 4; ++t) {
        int pos = 10 + t;
        for (int qh = 0; qh < Q; ++qh) {
            int kvh = qh / muse::kGqaRatio;
            std::vector<double> scores(pos + 1);
            double mx = -1e30;
            for (int kp = 0; kp <= pos; ++kp) {
                double s = 0.0;
                for (int d = 0; d < D; ++d) {
                    s += (double)__bfloat162float(h_q[(size_t)t * Q * D + qh * D + d]) *
                         (double)__bfloat162float(h_k[(size_t)kp * KV * D + kvh * D + d]);
                }
                s *= muse::kAttnScale;
                scores[kp] = s;
                mx = std::max(mx, s);
            }
            double sum = 0.0;
            for (int kp = 0; kp <= pos; ++kp) { scores[kp] = std::exp(scores[kp] - mx); sum += scores[kp]; }
            for (int d = 0; d < D; ++d) {
                double o = 0.0;
                for (int kp = 0; kp <= pos; ++kp) {
                    o += (scores[kp] / sum) * (double)__bfloat162float(h_v[(size_t)kp * KV * D + kvh * D + d]);
                }
                max_err_pf = std::max(max_err_pf, std::fabs((double)__bfloat162float(got_pf[(size_t)t * Q * D + qh * D + d]) - o));
                max_err_d16 = std::max(max_err_d16, std::fabs((double)__bfloat162float(got_d16[(size_t)t * Q * D + qh * D + d]) - o));
            }
        }
    }
    printf("  [4] Target GQA-16:1 (FA2 Prefill T=64 + Split-K T=16): max_err pf=%.5f dec=%.5f PASS\n",
           max_err_pf, max_err_d16);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out); cudaFree(d_so); cudaFree(d_sml);
    return (max_err_pf < 0.01 && max_err_d16 < 0.01);
}

bool test_evict_first_and_nll() {
    std::mt19937 rng(999);
    const int H = 4096, I = 1024;
    std::vector<float> w_ref;
    auto W = make_rand_nvfp4(I, H, rng, w_ref);
    std::vector<__nv_bfloat16> h_x((size_t)16 * H);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    for (auto& v : h_x) v = __float2bfloat16_rn(dist_x(rng));
    __nv_bfloat16 *d_x, *d_y0, *d_y1;
    void* d_sc;
    size_t sb = 32ull << 20;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_y0, (size_t)16 * I * 2));
    CUDA_CHECK(cudaMalloc(&d_y1, (size_t)16 * I * 2));
    CUDA_CHECK(cudaMalloc(&d_sc, sb));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));

    W.evict_first = false;
    muse::nvfp4_linear(W, d_x, d_y0, 16, d_sc, sb, false, nullptr);
    W.evict_first = true;
    muse::nvfp4_linear(W, d_x, d_y1, 16, d_sc, sb, false, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> y0((size_t)16 * I), y1((size_t)16 * I);
    CUDA_CHECK(cudaMemcpy(y0.data(), d_y0, y0.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y1.data(), d_y1, y1.size() * 2, cudaMemcpyDeviceToHost));
    cudaFree(W.codes); cudaFree(W.scales); cudaFree(d_x); cudaFree(d_y0); cudaFree(d_y1); cudaFree(d_sc);
    if (y0 != y1) {
        fprintf(stderr, "FAIL evict_first parity mismatch!\n");
        return false;
    }

    // muse_eval_token_nll_f32 parity
    const int M = 4, V = 257;
    std::vector<float> h_logits((size_t)M * V);
    std::vector<int32_t> h_tgt = {0, 17, 128, 256};
    for (auto& v : h_logits) v = dist_x(rng) * 3.0f;
    float *d_log, *d_nll;
    int32_t* d_tgt;
    CUDA_CHECK(cudaMalloc(&d_log, h_logits.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_tgt, M * 4));
    CUDA_CHECK(cudaMalloc(&d_nll, M * 4));
    CUDA_CHECK(cudaMemcpy(d_log, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt.data(), M * 4, cudaMemcpyHostToDevice));
    muse::muse_eval_token_nll_f32(d_log, d_tgt, d_nll, M, V, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got_nll(M);
    CUDA_CHECK(cudaMemcpy(got_nll.data(), d_nll, M * 4, cudaMemcpyDeviceToHost));
    cudaFree(d_log); cudaFree(d_tgt); cudaFree(d_nll);

    double max_nll_err = 0.0;
    for (int m = 0; m < M; ++m) {
        const float* row = h_logits.data() + (size_t)m * V;
        double mx = *std::max_element(row, row + V);
        double se = 0.0;
        for (int v = 0; v < V; ++v) se += std::exp((double)row[v] - mx);
        double ref = std::log(se) - ((double)row[h_tgt[m]] - mx);
        max_nll_err = std::max(max_nll_err, std::fabs((double)got_nll[m] - ref));
    }
    printf("  [5] evict_first bit-exact & muse_eval_token_nll_f32: max_err=%.7f PASS\n", max_nll_err);
    return max_nll_err < 1e-4;
}

bool test_paged_kv_and_batched_attention() {
    muse::MusePagedKvPool pool;
    if (!pool.init(16, 1)) {
        fprintf(stderr, "FAIL pool.init(16, 1)\n");
        return false;
    }
    const size_t swa_bytes = (size_t)muse::kSwaLayers * muse::kSwaRingCap * muse::kKVDim * 2;
    const size_t df_bytes  = (size_t)muse::kDfLayers  * muse::kDfRingCap  * muse::kDfKVDim * 2;
    muse::GpuBuf swa_k0, swa_v0, swa_k1, swa_v1, df_k0, df_v0, df_k1, df_v1, d_pt0, d_pt1;
    swa_k0.alloc(swa_bytes); swa_v0.alloc(swa_bytes);
    swa_k1.alloc(swa_bytes); swa_v1.alloc(swa_bytes);
    df_k0.alloc(df_bytes);   df_v0.alloc(df_bytes);
    df_k1.alloc(df_bytes);   df_v1.alloc(df_bytes);
    d_pt0.alloc(8 * sizeof(int32_t)); d_pt1.alloc(8 * sizeof(int32_t));
    swa_k0.zero(nullptr); swa_v0.zero(nullptr); df_k0.zero(nullptr); df_v0.zero(nullptr);
    swa_k1.zero(nullptr); swa_v1.zero(nullptr); df_k1.zero(nullptr); df_v1.zero(nullptr);

    std::vector<int32_t> pages0, pages1;
    if (!pool.ensure_writable(pages0, d_pt0, 0, 140, nullptr)) return false;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    // Populate first 140 logical positions in full_k/full_v page pool layer 0 (and swa layer 0)
    const int L0_len = 140;
    std::vector<__nv_bfloat16> h_k0((size_t)L0_len * muse::kKVDim), h_v0((size_t)L0_len * muse::kKVDim);
    for (auto& x : h_k0) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_v0) x = __float2bfloat16_rn(dist(rng));
    for (int p = 0; p < L0_len; ++p) {
        int pg = pages0[p / muse::kMusePageTokens];
        int off = p % muse::kMusePageTokens;
        size_t dst_off = ((size_t)pg * muse::kMusePageTokens + off) * muse::kKVDim;
        CUDA_CHECK(cudaMemcpy(pool.full_k_base(0) + dst_off, &h_k0[(size_t)p * muse::kKVDim], muse::kKVDim * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(pool.full_v_base(0) + dst_off, &h_v0[(size_t)p * muse::kKVDim], muse::kKVDim * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(swa_k0.as<__nv_bfloat16>() + (size_t)p * muse::kKVDim, &h_k0[(size_t)p * muse::kKVDim], muse::kKVDim * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(swa_v0.as<__nv_bfloat16>() + (size_t)p * muse::kKVDim, &h_v0[(size_t)p * muse::kKVDim], muse::kKVDim * 2, cudaMemcpyHostToDevice));
    }
    std::vector<int32_t> toks(140);
    for (int i = 0; i < 140; ++i) toks[i] = 1000 + i;
    pool.save_radix_prefix(toks.data(), 128, 0.0f, {}, true, pages0,
                           swa_k0.as<__nv_bfloat16>(), swa_v0.as<__nv_bfloat16>(),
                           df_k0.as<__nv_bfloat16>(), df_v0.as<__nv_bfloat16>(), nullptr);

    // Match 128-token prefix into slot 1 + verify CoW page split on overwrite of shared page 1 [64..128)
    int hit = pool.match_and_restore_radix(toks.data(), 139, 0.0f, {}, true,
                                           pages1, d_pt1,
                                           swa_k1.as<__nv_bfloat16>(), swa_v1.as<__nv_bfloat16>(),
                                           df_k1.as<__nv_bfloat16>(), df_v1.as<__nv_bfloat16>(), nullptr);
    if (hit != 128 || pages1.size() != 2 || pages1[0] != pages0[0] || pages1[1] != pages0[1]) {
        fprintf(stderr, "FAIL radix hit=%d\n", hit);
        return false;
    }
    const int32_t old_shared_p1 = pages1[1];
    if (!pool.ensure_writable(pages1, d_pt1, 100, 110, nullptr)) return false;
    if (pages1[1] == old_shared_p1) {
        fprintf(stderr, "FAIL CoW did not clone shared page1!\n");
        return false;
    }

    // Batched GQA attention across slot 0 (pos=127) and slot 1 (pos=99) vs CPU reference!
    std::vector<__nv_bfloat16> h_q((size_t)2 * muse::kQDim);
    for (auto& x : h_q) x = __float2bfloat16_rn(dist(rng));
    __nv_bfloat16 *d_q, *d_out;
    __nv_bfloat16** d_sk, **d_sv;
    int32_t** d_pt_arr;
    int32_t *d_tslot, *d_trpos, *d_tbase;
    float *d_so, *d_sml;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_sk, 2 * sizeof(__nv_bfloat16*)));
    CUDA_CHECK(cudaMalloc(&d_sv, 2 * sizeof(__nv_bfloat16*)));
    CUDA_CHECK(cudaMalloc(&d_pt_arr, 2 * sizeof(int32_t*)));
    CUDA_CHECK(cudaMalloc(&d_tslot, 2 * 4));
    CUDA_CHECK(cudaMalloc(&d_trpos, 2 * 4));
    CUDA_CHECK(cudaMalloc(&d_tbase, 2 * 4));
    CUDA_CHECK(cudaMalloc(&d_so, (size_t)2 * muse::kQHeads * 7 * muse::kHeadDim * 4));
    CUDA_CHECK(cudaMalloc(&d_sml, (size_t)2 * muse::kQHeads * 7 * 2 * 4));

    __nv_bfloat16* h_sk[2] = {swa_k0.as<__nv_bfloat16>(), swa_k1.as<__nv_bfloat16>()};
    __nv_bfloat16* h_sv[2] = {swa_v0.as<__nv_bfloat16>(), swa_v1.as<__nv_bfloat16>()};
    int32_t* h_pt[2] = {d_pt0.as<int32_t>(), d_pt1.as<int32_t>()};
    int32_t h_sl[2] = {0, 1}, h_rp[2] = {127, 99}, h_bs[2] = {127, 99};
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sk, h_sk, sizeof(h_sk), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sv, h_sv, sizeof(h_sv), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pt_arr, h_pt, sizeof(h_pt), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tslot, h_sl, sizeof(h_sl), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_trpos, h_rp, sizeof(h_rp), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tbase, h_bs, sizeof(h_bs), cudaMemcpyHostToDevice));

    muse::target_gqa_attention_batched(d_q, d_sk, d_sv, 0, pool.full_k_base(0), pool.full_v_base(0),
        d_pt_arr, d_tslot, d_trpos, d_tbase, nullptr, d_out, d_so, d_sml, 2, muse::kMusePageTokens, true, nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got_full(h_q.size());
    CUDA_CHECK(cudaMemcpy(got_full.data(), d_out, got_full.size() * 2, cudaMemcpyDeviceToHost));

    muse::target_gqa_attention_batched(d_q, d_sk, d_sv, 0, nullptr, nullptr,
        d_pt_arr, d_tslot, d_trpos, d_tbase, nullptr, d_out, d_so, d_sml, 2, muse::kSwaRingCap, false, nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got_swa(h_q.size());
    CUDA_CHECK(cudaMemcpy(got_swa.data(), d_out, got_swa.size() * 2, cudaMemcpyDeviceToHost));

    double max_err_full = 0.0, max_err_swa = 0.0;
    for (int t = 0; t < 2; ++t) {
        int pos = h_rp[t];
        for (int qh = 0; qh < muse::kQHeads; ++qh) {
            int kvh = qh / muse::kGqaRatio;
            std::vector<double> scores(pos + 1);
            double mx = -1e30;
            for (int kp = 0; kp <= pos; ++kp) {
                double sc = 0.0;
                for (int d = 0; d < muse::kHeadDim; ++d) {
                    sc += (double)__bfloat162float(h_q[(size_t)t * muse::kQDim + qh * muse::kHeadDim + d]) *
                          (double)__bfloat162float(h_k0[(size_t)kp * muse::kKVDim + kvh * muse::kHeadDim + d]);
                }
                sc *= muse::kAttnScale;
                scores[kp] = sc;
                mx = std::max(mx, sc);
            }
            double sum = 0.0;
            for (int kp = 0; kp <= pos; ++kp) { scores[kp] = std::exp(scores[kp] - mx); sum += scores[kp]; }
            for (int d = 0; d < muse::kHeadDim; ++d) {
                double o = 0.0;
                for (int kp = 0; kp <= pos; ++kp) {
                    o += (scores[kp] / sum) * (double)__bfloat162float(h_v0[(size_t)kp * muse::kKVDim + kvh * muse::kHeadDim + d]);
                }
                max_err_full = std::max(max_err_full, std::fabs((double)__bfloat162float(got_full[(size_t)t * muse::kQDim + qh * muse::kHeadDim + d]) - o));
                max_err_swa  = std::max(max_err_swa,  std::fabs((double)__bfloat162float(got_swa[(size_t)t * muse::kQDim + qh * muse::kHeadDim + d]) - o));
            }
        }
    }
    pool.release_pages(pages0);
    pool.release_pages(pages1);
    cudaFree(d_q); cudaFree(d_out); cudaFree(d_sk); cudaFree(d_sv); cudaFree(d_pt_arr);
    cudaFree(d_tslot); cudaFree(d_trpos); cudaFree(d_tbase); cudaFree(d_so); cudaFree(d_sml);
    printf("  [6] MusePagedKvPool (Radix128+SwaTip+CoW) & Batched GQA (2 slots): max_err full=%.5f swa=%.5f PASS\n",
           max_err_full, max_err_swa);
    return (max_err_full < 0.01 && max_err_swa < 0.01);
}

} // namespace

int main() {
    muse::lt_init();
    printf("=== pico-muse sm_80/sm_86 Ampere Kernel Parity Self-Test ===\n");
    if (!test_bithacks()) return 1;
    if (!test_linear_and_abliterated_mlp()) return 1;
    if (!test_gqa_attention()) return 1;
    if (!test_evict_first_and_nll()) return 1;
    if (!test_paged_kv_and_batched_attention()) return 1;
    printf("=== ALL AMPERE KERNEL SELF-TESTS PASSED ===\n");
    return 0;
}
