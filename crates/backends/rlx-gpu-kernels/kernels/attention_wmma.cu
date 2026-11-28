// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Tensor-Core FlashAttention (FlashAttention-2 layout) on `mma.sync`, f32
// accumulate, every running value in registers. One templated body, four
// entry points:
//   attention_wmma               4 warps, 64-query tile, head_dim <= 64, f16
//   attention_wmma_d128          2 warps, 32-query tile, head_dim <= 128, f16
//   attention_mma_precise        4 warps, 64-query tile, head_dim <= 64, split
//   attention_mma_precise_d128   2 warps, 32-query tile, head_dim <= 128, split
// The f16 kernels round Q, K, V and P to f16 (~5e-4 on the output). The split
// ("precise") kernels carry each operand as f16 hi + f16 lo, where
// lo = (x − hi) · 2¹¹ keeps the residual in f16's normal range, and form
// hi·hi + (hi·lo + lo·hi) / 2¹¹ — three products per one, about 22 mantissa
// bits, so the output matches the f32 scalar kernel to ~1e-6. They also use
// `expf` rather than `__expf`.
//
// The host dispatches by head_dim and policy (see backend/run.rs). All four
// have the SAME signature as the scalar `attention` kernel (drop-in) and take
// every mask kind it does (0 none, 1 causal, 2 binary keep mask, 3 sliding
// window, 4 additive bias); a logit soft-cap still falls back to scalar. The
// static shared-memory working set stays under the 48 KB default budget.
// CUDA-only (inline PTX), so rlx-rocm never hipRTC-compiles this file. The
// "wmma" names come from the first version, which used `nvcuda::wmma` with its
// scores and output in shared memory.
//
// Each warp owns 16 query rows. Per key tile:
//   S = Q·Kᵀ    m16n8k16 tiles. Q's fragments are read from global memory once
//               per block; K is in shared memory as [key][d].
//   softmax     on the S accumulators in place: each thread holds two rows
//               (g and g+8) × BC/4 keys; row max / sum combine over the 4
//               threads of a row group by shuffle.
//   O += P·V    P's accumulators are repacked as A fragments directly (the
//               m16n8 C layout of two adjacent S tiles is the m16n16 A layout).
//               V is in shared memory transposed ([d][key]), so each B
//               fragment is one 32-bit load.
// m16n8k16 is issued as two m16n8k8 (same fragments: a0,a1|a2,a3 and b0|b1),
// which needs sm_75 rather than sm_80 — the portable NVRTC target.

#include <cuda_fp16.h>


__device__ __forceinline__ unsigned int am_pack(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned int*>(&h);
}

__device__ __forceinline__ unsigned int am_ld(const __half* p) {
    return *reinterpret_cast<const unsigned int*>(p);
}

// c (16x8 f32) += a (16x16 f16, row-major) · b (16x8 f16, col-major).
__device__ __forceinline__ void am_mma(float* c, const unsigned int* a, const unsigned int* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[2]), "r"(a[3]), "r"(b[1]));
}

// Residual scale of the split kernels: lo = (x − hi) · AM_LO.
#define AM_LO 2048.0f
#define AM_LO_INV (1.0f / 2048.0f)

__device__ __forceinline__ void am_split(float a, float b, unsigned int& hi, unsigned int& lo) {
    __half2 h = __floats2half2_rn(a, b);
    float2 hf = __half22float2(h);
    __half2 l = __floats2half2_rn((a - hf.x) * AM_LO, (b - hf.y) * AM_LO);
    hi = *reinterpret_cast<unsigned int*>(&h);
    lo = *reinterpret_cast<unsigned int*>(&l);
}

template <int WARPS, int DPAD, int BC, bool PRECISE>
__device__ __forceinline__ void attn_mma_impl(
    float* arena, unsigned int batch, unsigned int heads, unsigned int seq_q,
    unsigned int seq_k, unsigned int head_dim, unsigned int q_off,
    unsigned int k_off, unsigned int v_off, unsigned int out_off,
    unsigned int mask_off, unsigned int mask_kind, unsigned int scale_bits,
    unsigned int window, unsigned int seq_q_stride, unsigned int seq_k_stride,
    unsigned int mask_batch_stride, unsigned int mask_head_stride,
    unsigned int q_batch_stride, unsigned int q_head_stride,
    unsigned int q_seq_stride, unsigned int k_batch_stride,
    unsigned int k_head_stride, unsigned int k_seq_stride,
    unsigned int v_batch_stride, unsigned int v_head_stride,
    unsigned int v_seq_stride, unsigned int o_batch_stride,
    unsigned int o_head_stride, unsigned int o_seq_stride,
    unsigned int softcap_bits) {
    constexpr int BR = WARPS * 16;
    constexpr int THREADS = WARPS * 32;
    constexpr int ND = DPAD / 16;  // head_dim chunks of Q·Kᵀ
    constexpr int NO = DPAD / 8;   // output n-tiles
    constexpr int NS = BC / 8;     // score n-tiles per key tile
    // Row pitches in halves: +8 puts the 8 rows a fragment load touches in
    // distinct banks.
    constexpr int KP = DPAD + 8;
    constexpr int VP = BC + 8;
    constexpr int LO_ROWS = PRECISE ? 1 : 0;
    (void)softcap_bits;
    if (head_dim > (unsigned)DPAD) return;
    const float scale = __int_as_float((int)scale_bits);

    const unsigned int bh = blockIdx.y;
    if (bh >= batch * heads) return;
    const unsigned int qi0 = blockIdx.x * BR;
    if (qi0 >= seq_q) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;

    const unsigned int h_idx = bh % heads, b_idx = bh / heads;
    const unsigned int q_bh = q_off + b_idx * q_batch_stride + h_idx * q_head_stride;
    const unsigned int k_bh = k_off + b_idx * k_batch_stride + h_idx * k_head_stride;
    const unsigned int v_bh = v_off + b_idx * v_batch_stride + h_idx * v_head_stride;
    const unsigned int o_bh = out_off + b_idx * o_batch_stride + h_idx * o_head_stride;
    const unsigned int mask_bh = mask_off + b_idx * mask_batch_stride + h_idx * mask_head_stride;
    // Chunks / tiles that hold real head_dim columns (the rest are zero).
    const unsigned int n_dk = (head_dim + 15u) / 16u;
    const unsigned int n_do = (head_dim + 7u) / 8u;

    __shared__ __align__(16) __half ks[BC][KP];
    __shared__ __align__(16) __half vts[DPAD][VP];
    // The split kernels' residuals (one dummy row otherwise).
    __shared__ __align__(16) __half ks_lo[PRECISE ? BC : 1][KP];
    __shared__ __align__(16) __half vts_lo[PRECISE ? DPAD : 1][VP];
    (void)LO_ROWS;

    // This thread's rows within the block tile and as query indices.
    const unsigned int r0 = warp * 16u + g;
    const unsigned int qa = qi0 + r0, qb = qa + 8u;
    const unsigned int pos_a = (seq_k >= seq_q) ? qa + (seq_k - seq_q) : qa;
    const unsigned int pos_b = pos_a + 8u;

    auto qval = [&](unsigned int qi, unsigned int d) -> float {
        return (qi < seq_q && d < head_dim) ? arena[q_bh + qi * q_seq_stride + d] : 0.0f;
    };
    unsigned int qf[ND][4];
    unsigned int qlo[PRECISE ? ND : 1][4];
#pragma unroll
    for (int dk = 0; dk < ND; ++dk) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int qi = (i & 1) ? qb : qa;
            unsigned int d = dk * 16 + (i >> 1) * 8 + t * 2;
            float x0 = qval(qi, d), x1 = qval(qi, d + 1);
            if constexpr (PRECISE) am_split(x0, x1, qf[dk][i], qlo[dk][i]);
            else qf[dk][i] = am_pack(x0, x1);
        }
    }

    float o[NO][4];
#pragma unroll
    for (int n = 0; n < NO; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m_a = -3.4e38f, m_b = -3.4e38f, l_a = 0.0f, l_b = 0.0f;

    // Key tiles this block can see. Causal / sliding window: none past the
    // last row's position, and (window) none wholly before the first row's
    // window. A skipped tile would only add exact zeros.
    const unsigned int off = (seq_k >= seq_q) ? seq_k - seq_q : 0u;
    unsigned int kc_begin = 0, kc_end = seq_k;
    if (mask_kind == 1 || mask_kind == 3) {
        unsigned int q_last = min(qi0 + (unsigned)BR, seq_q) - 1u;
        kc_end = min(seq_k, q_last + off + 1u);
        if (mask_kind == 3 && qi0 + off > window)
            kc_begin = ((qi0 + off - window) / (unsigned)BC) * (unsigned)BC;
    }
    for (unsigned int kc0 = kc_begin; kc0 < kc_end; kc0 += BC) {
        __syncthreads();  // the previous tile's readers are done
        for (unsigned int idx = tid; idx < (unsigned)(BC * DPAD); idx += THREADS) {
            unsigned int r = idx / DPAD, d = idx % DPAD;
            unsigned int s = kc0 + r;
            bool ok = s < seq_k && d < head_dim;
            float kx = ok ? arena[k_bh + s * k_seq_stride + d] : 0.0f;
            float vx = ok ? arena[v_bh + s * v_seq_stride + d] : 0.0f;
            __half kh = __float2half(kx), vh = __float2half(vx);
            ks[r][d] = kh;
            vts[d][r] = vh;
            if constexpr (PRECISE) {
                ks_lo[r][d] = __float2half((kx - __half2float(kh)) * AM_LO);
                vts_lo[d][r] = __float2half((vx - __half2float(vh)) * AM_LO);
            }
        }
        __syncthreads();

        float sc[NS][4];
#pragma unroll
        for (int n = 0; n < NS; ++n) {
            sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
            float cr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int dk = 0; dk < ND; ++dk) {
                if ((unsigned)dk < n_dk) {
                    unsigned int b[2] = {am_ld(&ks[n * 8 + g][dk * 16 + t * 2]),
                                         am_ld(&ks[n * 8 + g][dk * 16 + 8 + t * 2])};
                    am_mma(sc[n], qf[dk], b);
                    if constexpr (PRECISE) {
                        unsigned int bl[2] = {am_ld(&ks_lo[n * 8 + g][dk * 16 + t * 2]),
                                              am_ld(&ks_lo[n * 8 + g][dk * 16 + 8 + t * 2])};
                        am_mma(cr, qf[dk], bl);
                        am_mma(cr, qlo[dk], b);
                    }
                }
            }
            if constexpr (PRECISE) {
#pragma unroll
                for (int e = 0; e < 4; ++e) sc[n][e] += cr[e] * AM_LO_INV;
            }
        }

        // Scale and mask, in the scalar kernel's order and with its sentinels:
        // -1e9 for a binary-masked key, -3.4e38 for one out of range or outside
        // the causal / sliding window; the bias is added to the scaled score.
        float mx_a = m_a, mx_b = m_b;
#pragma unroll
        for (int n = 0; n < NS; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                bool lo = e < 2;
                unsigned int qi = lo ? qa : qb, pos = lo ? pos_a : pos_b;
                unsigned int s = kc0 + n * 8 + t * 2 + (e & 1);
                float d = sc[n][e] * scale;
                bool valid = s < seq_k && qi < seq_q;
                if (valid) {
                    if (mask_kind == 1 || mask_kind == 3) {
                        if (s > pos) valid = false;
                        else if (mask_kind == 3 && pos - s > window) valid = false;
                    } else if (mask_kind == 2 || mask_kind == 4) {
                        float m = arena[mask_bh + qi * seq_q_stride + s * seq_k_stride];
                        if (mask_kind == 4) d += m;
                        else if (m < 0.5f) d = -1e9f;
                    }
                }
                d = valid ? d : -3.4e38f;
                sc[n][e] = d;
                if (lo) mx_a = fmaxf(mx_a, d);
                else mx_b = fmaxf(mx_b, d);
            }
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        auto ex = [](float x) { return PRECISE ? expf(x) : __expf(x); };
        const float al_a = (m_a <= -1e30f) ? 0.0f : ex(m_a - mx_a);
        const float al_b = (m_b <= -1e30f) ? 0.0f : ex(m_b - mx_b);

        float sum_a = 0.0f, sum_b = 0.0f;
#pragma unroll
        for (int n = 0; n < NS; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                bool lo = e < 2;
                float mx = lo ? mx_a : mx_b;
                float p = (sc[n][e] <= -1e30f) ? 0.0f : ex(sc[n][e] - mx);
                sc[n][e] = p;
                if (lo) sum_a += p;
                else sum_b += p;
            }
        }
        sum_a += __shfl_xor_sync(0xffffffffu, sum_a, 1);
        sum_a += __shfl_xor_sync(0xffffffffu, sum_a, 2);
        sum_b += __shfl_xor_sync(0xffffffffu, sum_b, 1);
        sum_b += __shfl_xor_sync(0xffffffffu, sum_b, 2);
        l_a = l_a * al_a + sum_a;
        l_b = l_b * al_b + sum_b;
        m_a = mx_a;
        m_b = mx_b;
#pragma unroll
        for (int n = 0; n < NO; ++n) {
            o[n][0] *= al_a;
            o[n][1] *= al_a;
            o[n][2] *= al_b;
            o[n][3] *= al_b;
        }

        // O += P·V, 16 keys at a time: S tiles 2kk and 2kk+1 are P's A fragment.
#pragma unroll
        for (int kk = 0; kk < BC / 16; ++kk) {
            unsigned int a[4], al[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float* c = sc[2 * kk + (i >> 1)] + (i & 1) * 2;
                if constexpr (PRECISE) am_split(c[0], c[1], a[i], al[i]);
                else a[i] = am_pack(c[0], c[1]);
            }
#pragma unroll
            for (int n = 0; n < NO; ++n) {
                if ((unsigned)n < n_do) {
                    unsigned int b[2] = {am_ld(&vts[n * 8 + g][kk * 16 + t * 2]),
                                         am_ld(&vts[n * 8 + g][kk * 16 + 8 + t * 2])};
                    am_mma(o[n], a, b);
                    if constexpr (PRECISE) {
                        unsigned int bl[2] = {am_ld(&vts_lo[n * 8 + g][kk * 16 + t * 2]),
                                              am_ld(&vts_lo[n * 8 + g][kk * 16 + 8 + t * 2])};
                        float cr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        am_mma(cr, a, bl);
                        am_mma(cr, al, b);
#pragma unroll
                        for (int e = 0; e < 4; ++e) o[n][e] += cr[e] * AM_LO_INV;
                    }
                }
            }
        }
    }

    const float inv_a = (l_a > 0.0f) ? 1.0f / l_a : 0.0f;
    const float inv_b = (l_b > 0.0f) ? 1.0f / l_b : 0.0f;
#pragma unroll
    for (int n = 0; n < NO; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int d = n * 8 + t * 2 + (e & 1);
            unsigned int qi = e < 2 ? qa : qb;
            if (d < head_dim && qi < seq_q)
                arena[o_bh + qi * o_seq_stride + d] = o[n][e] * (e < 2 ? inv_a : inv_b);
        }
    }
}

#define AW_ARGS \
    arena, batch, heads, seq_q, seq_k, head_dim, q_off, k_off, v_off, out_off, \
    mask_off, mask_kind, scale_bits, window, seq_q_stride, seq_k_stride, \
    mask_batch_stride, mask_head_stride, q_batch_stride, q_head_stride, \
    q_seq_stride, k_batch_stride, k_head_stride, k_seq_stride, v_batch_stride, \
    v_head_stride, v_seq_stride, o_batch_stride, o_head_stride, o_seq_stride, \
    softcap_bits

#define AW_PARAMS \
    float* arena, unsigned int batch, unsigned int heads, unsigned int seq_q, \
    unsigned int seq_k, unsigned int head_dim, unsigned int q_off, \
    unsigned int k_off, unsigned int v_off, unsigned int out_off, \
    unsigned int mask_off, unsigned int mask_kind, unsigned int scale_bits, \
    unsigned int window, unsigned int seq_q_stride, unsigned int seq_k_stride, \
    unsigned int mask_batch_stride, unsigned int mask_head_stride, \
    unsigned int q_batch_stride, unsigned int q_head_stride, \
    unsigned int q_seq_stride, unsigned int k_batch_stride, \
    unsigned int k_head_stride, unsigned int k_seq_stride, \
    unsigned int v_batch_stride, unsigned int v_head_stride, \
    unsigned int v_seq_stride, unsigned int o_batch_stride, \
    unsigned int o_head_stride, unsigned int o_seq_stride, \
    unsigned int softcap_bits

// 4 warps, 64-query tile, head_dim <= 64, f16 operands.
extern "C" __global__ void __launch_bounds__(128) attention_wmma(AW_PARAMS) {
    attn_mma_impl<4, 64, 64, false>(AW_ARGS);
}

// 2 warps, 32-query tile, head_dim <= 128, f16 operands.
extern "C" __global__ void __launch_bounds__(64) attention_wmma_d128(AW_PARAMS) {
    attn_mma_impl<2, 128, 64, false>(AW_ARGS);
}

// 4 warps, 64-query tile, head_dim <= 64, split (hi + lo) operands.
extern "C" __global__ void __launch_bounds__(128) attention_mma_precise(AW_PARAMS) {
    attn_mma_impl<4, 64, 64, true>(AW_ARGS);
}

// 2 warps, 32-query tile, head_dim <= 128, split operands; 32-key tiles to
// keep the four f16 tiles under 48 KB.
extern "C" __global__ void __launch_bounds__(64) attention_mma_precise_d128(AW_PARAMS) {
    attn_mma_impl<2, 128, 32, true>(AW_ARGS);
}
