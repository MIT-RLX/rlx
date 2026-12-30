// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Custom MSL compute kernels for element-wise + fused operations.
//!
//! Each kernel is a Metal compute pipeline. Compiled once at startup
//! from inline MSL source, dispatched via command encoder at runtime.
//!
//! Mirrors rlx-cpu/src/kernels.rs but for GPU.

use crate::device::metal_device;
use crate::mtl::{Buffer, ComputePipelineState, Library, MTLResourceOptions};
use std::sync::OnceLock;

/// Inline MSL source for all kernels — compiled once at startup.
pub const RLX_KERNELS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Scalar activation math — one `inline float rlx_<name>_scalar(float x)` per
// activation, generated from the shared rlxsl manifest. Every activation kernel
// below (scalar f32/f16 + tuned vec4) calls these, so each activation's math
// (the A&S erf polynomial, softplus trick, …) has a single on-device definition.
// @@RLX_SCALAR_ACT_FNS@@

// Rust-`powf`-matching scalar pow (signed for negative base + integer exponent;
// bare MSL `pow` NaNs on any negative base). Generated from rlxsl so the tuned
// broadcast kernels below get the correct semantics at zero perf cost (inlined).
// @@RLX_POW_SCALAR_FN@@

// Naive sgemm: one thread per output element, one dot product each.
// C[m,n] = A[m,k] @ B[k,n]. Good baseline; tiled version below for speed.
kernel void sgemm(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y;
    uint col = gid.x;
    if (row >= M || col >= N) return;
    float sum = 0.0;
    for (uint k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// F16 activations × F32 weights → F32, f32 accumulate. Mirror of `sgemm_f16w`
// for the A operand. Training's mixed-precision backward produces grad matmuls
// `A_f16^T @ grad_f32` (activation cast to f16, upstream grad in f32); routing
// those through the plain f32 `sgemm` would reinterpret the 2-byte f16 A bytes
// as f32 and corrupt the result. This reads A as half and accumulates in f32,
// so K-long reductions (e.g. K=B*T=1024) never overflow f16's ±65504 range.
kernel void sgemm_f16a(
    device const half* A  [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y;
    uint col = gid.x;
    if (row >= M || col >= N) return;
    float sum = 0.0;
    for (uint k = 0; k < K; ++k) {
        sum += float(A[row * K + k]) * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// F32 activations × F16 weights → F32 (Zonos Metal Linear). Avoids casting
// the full weight matrix to F32 on every decode step.
kernel void sgemm_f16w(
    device const float* A [[buffer(0)]],
    device const half* B  [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y;
    uint col = gid.x;
    if (row >= M || col >= N) return;
    float sum = 0.0;
    for (uint k = 0; k < K; ++k) {
        sum += A[row * K + k] * float(B[k * N + col]);
    }
    C[row * N + col] = sum;
}

// Small-M F16-weight GEMM (CFG decode: M=2). One thread per output column;
// all M rows share each B load — padded simdgroup wastes 6/8 A rows when M=2.
kernel void sgemm_f16w_small_m(
    device const float* A [[buffer(0)]],
    device const half* B  [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint col = gid;
    if (col >= N || M == 0u || M > 4u) return;

    // Hot path: M==2 (Zonos CFG) — no per-k row branches.
    if (M == 2u) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        uint k = 0;
        for (; k + 3u < K; k += 4u) {
            float4 bv = float4(
                float(B[(k + 0u) * N + col]),
                float(B[(k + 1u) * N + col]),
                float(B[(k + 2u) * N + col]),
                float(B[(k + 3u) * N + col]));
            float4 a0 = *(device const float4*)(A + k);
            float4 a1 = *(device const float4*)(A + K + k);
            acc0 += a0.x * bv.x + a0.y * bv.y + a0.z * bv.z + a0.w * bv.w;
            acc1 += a1.x * bv.x + a1.y * bv.y + a1.z * bv.z + a1.w * bv.w;
        }
        for (; k < K; ++k) {
            float b = float(B[k * N + col]);
            acc0 += A[k] * b;
            acc1 += A[K + k] * b;
        }
        C[col] = acc0;
        C[N + col] = acc1;
        return;
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    uint k = 0;
    for (; k + 3u < K; k += 4u) {
        float b0 = float(B[(k + 0u) * N + col]);
        float b1 = float(B[(k + 1u) * N + col]);
        float b2 = float(B[(k + 2u) * N + col]);
        float b3 = float(B[(k + 3u) * N + col]);
        float4 bv = float4(b0, b1, b2, b3);
        {
            float4 a = *(device const float4*)(A + k);
            acc0 += a.x * bv.x + a.y * bv.y + a.z * bv.z + a.w * bv.w;
        }
        if (M > 1u) {
            float4 a = *(device const float4*)(A + K + k);
            acc1 += a.x * bv.x + a.y * bv.y + a.z * bv.z + a.w * bv.w;
        }
        if (M > 2u) {
            float4 a = *(device const float4*)(A + 2u * K + k);
            acc2 += a.x * bv.x + a.y * bv.y + a.z * bv.z + a.w * bv.w;
        }
        if (M > 3u) {
            float4 a = *(device const float4*)(A + 3u * K + k);
            acc3 += a.x * bv.x + a.y * bv.y + a.z * bv.z + a.w * bv.w;
        }
    }
    for (; k < K; ++k) {
        float b = float(B[k * N + col]);
        acc0 += A[k] * b;
        if (M > 1u) acc1 += A[K + k] * b;
        if (M > 2u) acc2 += A[2u * K + k] * b;
        if (M > 3u) acc3 += A[3u * K + k] * b;
    }
    C[col] = acc0;
    if (M > 1u) C[N + col] = acc1;
    if (M > 2u) C[2u * N + col] = acc2;
    if (M > 3u) C[3u * N + col] = acc3;
}

// M=1 F16-weight GEMV with K-splitting. `sgemm_f16w_small_m` launches one
// thread per output column — for the decode projections (N ~1-3k) that is only
// ~1-3k threads, too few to saturate memory bandwidth (~37 GB/s of ~273 peak).
// Here KSPLIT threads cooperate per column: each strides k by KSPLIT and sums a
// K/KSPLIT slice, then the partials reduce through threadgroup memory. The
// threadgroup is (32 cols × KSPLIT), and a simdgroup is the 32 columns for one
// `ks`, so `B[k*N + col .. col+31]` stays fully coalesced (KSPLIT× the threads
// at the same DRAM traffic). A: [1,K] f32, B: [K,N] f16, C: [1,N] f32.
kernel void gemv_f16w_splitk(
    device const float* A [[buffer(0)]],
    device const half*  B [[buffer(1)]],
    device float*       C [[buffer(2)]],
    constant uint& K      [[buffer(3)]],
    constant uint& N      [[buffer(4)]],
    uint2 tid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint KSPLIT = 32u;
    threadgroup float2 partial[32][32];
    // Two columns per thread via half2 loads: 32 threads × 4 B = 128-byte
    // coalesced transactions (full Apple cache line) vs 64 B for scalar half.
    // Requires N even & col-pair aligned — the dispatch only routes here for
    // even N (all transformer projection widths); odd N falls to scalar.
    uint col = tgid.x * 64u + tid.x * 2u;
    uint ks = tid.y;
    float2 acc = float2(0.0f);
    if (col < N) {
        device const half2* Bp = (device const half2*)(B + col);
        for (uint k = ks; k < K; k += KSPLIT) {
            float a = A[k];
            half2 b = Bp[k * (N / 2u)];
            acc.x += a * float(b.x);
            acc.y += a * float(b.y);
        }
    }
    partial[tid.x][ks] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0u && col < N) {
        float2 s = float2(0.0f);
        for (uint j = 0u; j < KSPLIT; ++j) s += partial[tid.x][j];
        C[col] = s.x;
        if (col + 1u < N) {
            C[col + 1u] = s.y;
        }
    }
}

// K-partitioned F16 GEMV — CEILING PROBE for small-N decode projections.
// gemv_f16w_splitk launches only N/64 threadgroups (o_proj/down_proj n=1024 →
// 16 tgs), under-occupying the GPU. This variant adds a Kparts z-axis so each
// (col-block, k-partition) tg attends a K-slice and atomic-adds its partial
// into a pre-zeroed C — raising the tg count to (N/64)*Kparts. NOTE: float
// atomic-add is order-nondeterministic, so this is a measurement probe; a
// production version must reduce partials deterministically (scratch + fixed
// order) to stay token-identical.
kernel void gemv_f16w_kpart(
    device const float* A [[buffer(0)]],
    device const half*  B [[buffer(1)]],
    device atomic_float* C [[buffer(2)]],
    constant uint& K      [[buffer(3)]],
    constant uint& N      [[buffer(4)]],
    constant uint& Kparts [[buffer(5)]],
    uint3 tid  [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint KSPLIT = 32u;
    threadgroup float2 partial[32][32];
    uint col = tgid.x * 64u + tid.x * 2u;
    uint ks = tid.y;
    uint kchunk = (K + Kparts - 1u) / Kparts;
    uint kstart = tgid.z * kchunk;
    uint kend = min(kstart + kchunk, K);
    float2 acc = float2(0.0f);
    if (col < N) {
        device const half2* Bp = (device const half2*)(B + col);
        for (uint k = kstart + ks; k < kend; k += KSPLIT) {
            float a = A[k];
            half2 b = Bp[k * (N / 2u)];
            acc.x += a * float(b.x);
            acc.y += a * float(b.y);
        }
    }
    partial[tid.x][ks] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0u && col < N) {
        float2 s = float2(0.0f);
        for (uint j = 0u; j < KSPLIT; ++j) s += partial[tid.x][j];
        atomic_fetch_add_explicit(&C[col], s.x, memory_order_relaxed);
        if (col + 1u < N) atomic_fetch_add_explicit(&C[col + 1u], s.y, memory_order_relaxed);
    }
}

// Zero N floats of an atomic_float region (pre-zero for gemv_f16w_kpart).
kernel void gemv_zero_f32(
    device atomic_float* C [[buffer(0)]],
    constant uint& N      [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) atomic_store_explicit(&C[gid], 0.0f, memory_order_relaxed);
}

// Padded simdgroup with F16 B (same staging as sgemm_simd_padded).
kernel void sgemm_simd_padded_f16w(
    device const float* A [[buffer(0)]],
    device const half* B  [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    uint row_base = tgid.y * 8;
    uint col_base = tgid.x * 8;
    threadgroup float A_pad[64];
    threadgroup float B_pad[64];
    simdgroup_float8x8 a, b, c;
    c = simdgroup_float8x8(0.0f);
    for (uint k = 0; k < K; k += 8) {
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 32 + slid;
            uint ar = idx / 8;
            uint ac = idx % 8;
            uint src_row = row_base + ar;
            uint src_col = k + ac;
            float v = (src_row < M && src_col < K) ? A[src_row * K + src_col] : 0.0f;
            A_pad[idx] = v;
        }
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 32 + slid;
            uint br = idx / 8;
            uint bc = idx % 8;
            uint src_row = k + br;
            uint src_col = col_base + bc;
            float v = (src_row < K && src_col < N) ? float(B[src_row * N + src_col]) : 0.0f;
            B_pad[idx] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(a, A_pad, 8);
        simdgroup_load(b, B_pad, 8);
        simdgroup_multiply_accumulate(c, a, b, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Write back with bounds (same as sgemm_simd_padded).
    threadgroup float C_pad[64];
    simdgroup_store(c, C_pad, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 2; ++i) {
        uint idx = i * 32 + slid;
        uint cr = idx / 8;
        uint cc = idx % 8;
        uint out_row = row_base + cr;
        uint out_col = col_base + cc;
        if (out_row < M && out_col < N) {
            C[out_row * N + out_col] = C_pad[idx];
        }
    }
}

// 64×64 F16-weight GEMM tile (8 simdgroups) — the prefill fix.
// sgemm_simd_padded_f16w computes one 8×8 output tile per threadgroup (1 MMA
// per K-step, A re-loaded per column block) → ~650 GFLOPS, 4–10× slower than
// MPS per the mps_re_bench RE. This computes a 64×64 tile per threadgroup:
// 8 simdgroups × 8 column-block accumulators, with half→float A/B staged
// cooperatively by 256 threads into threadgroup memory (bounds-zeroed, so any
// M/N/K works) — each staged A/B slab feeds 64 MMAs/K-step, the register-reuse
// MPS exploits. F32 accumulate (more accurate than MPS's f16). Grid
// (ceil(N/64), ceil(M/64)); dispatch with 256 threads/threadgroup.
kernel void sgemm_wide8x64_f16w(
    device const float* A [[buffer(0)]],
    device const half*  B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    constexpr uint TR = 64u, TC = 64u, NACC = 8u;
    uint row0 = tgid.y * TR;
    uint col0 = tgid.x * TC;
    uint tix = sgid * 32u + slid; // 0..255
    threadgroup float As[64u * 8u]; // 64 rows(M) × 8 (K)
    threadgroup float Bs[8u * 64u]; // 8 (K) × 64 cols(N)
    threadgroup float Cs[64u * 64u]; // 64×64 output tile
    simdgroup_float8x8 acc[NACC];
    for (uint j = 0; j < NACC; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kk = 0; kk < K; kk += 8u) {
        // Stage A [64×8] and B [8×64], 512 elems each, 256 threads → 2 each.
        for (uint i = 0; i < 2u; ++i) {
            uint idx = i * 256u + tix;
            uint ar = idx / 8u, ac = idx % 8u;
            uint sr = row0 + ar, sc = kk + ac;
            As[idx] = (sr < M && sc < K) ? A[sr * K + sc] : 0.0f;
            uint br = idx / 64u, bc = idx % 64u;
            uint tr = kk + br, tc = col0 + bc;
            Bs[idx] = (tr < K && tc < N) ? float(B[tr * N + tc]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 a, b;
        simdgroup_load(a, As + sgid * 8u * 8u, 8); // this simdgroup's 8 rows
        for (uint j = 0; j < NACC; ++j) {
            simdgroup_load(b, Bs + j * 8u, 64);
            simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < NACC; ++j) simdgroup_store(acc[j], Cs + (sgid * 8u) * 64u + j * 8u, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Guarded write Cs → C: 4096 elems / 256 threads = 16 each.
    for (uint i = 0; i < 16u; ++i) {
        uint idx = i * 256u + tix;
        uint cr = idx / 64u, cc = idx % 64u;
        uint orow = row0 + cr, ocol = col0 + cc;
        if (orow < M && ocol < N) C[orow * N + ocol] = Cs[idx];
    }
}

// ── Half-precision (f16) variants ──────────────────────────────────────
// Apple Silicon supports simdgroup_half8x8 — same tensor unit pipeline
// but 2× peak FLOPs and ½ memory bandwidth vs simdgroup_float8x8.

// Tiled half-precision matmul: 32x32 output per TG, 16 simdgroups cooperate.
// Inputs A, B and output C all in f16; bias also f16 if provided.
kernel void hgemm_simd_4x4(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C       [[buffer(2)]],
    constant uint& M     [[buffer(3)]],
    constant uint& K     [[buffer(4)]],
    constant uint& N     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    uint sg_row = sgid / 4;
    uint sg_col = sgid % 4;
    uint tg_row_base = tgid.y * 32;
    uint tg_col_base = tgid.x * 32;

    threadgroup half A_tg[32 * 32];
    threadgroup half B_tg[32 * 32];

    simdgroup_half8x8 a, b;
    simdgroup_half8x8 c = simdgroup_half8x8(0.0h);

    for (uint kk = 0; kk < K; kk += 32) {
        uint linear = sgid * 32 + slid;
        // Zero-padded edge loads — see `sgemm_simd_4x4`.
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 512 + linear;
            uint ar = tg_row_base + idx / 32, ac = kk + idx % 32;
            A_tg[idx] = (ar < M && ac < K) ? A[ar * K + ac] : 0.0h;
        }
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 512 + linear;
            uint br = kk + idx / 32, bc = tg_col_base + idx % 32;
            B_tg[idx] = (br < K && bc < N) ? B[br * N + bc] : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k_inner = 0; k_inner < 32; k_inner += 8) {
            simdgroup_load(a, &A_tg[sg_row * 8 * 32 + k_inner], 32);
            simdgroup_load(b, &B_tg[k_inner * 32 + sg_col * 8], 32);
            simdgroup_multiply_accumulate(c, a, b, c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint out_row = tg_row_base + sg_row * 8;
    uint out_col = tg_col_base + sg_col * 8;
    if (out_row + 8u <= M && out_col + 8u <= N) {
        simdgroup_store(c, &C[out_row * N + out_col], N);
    } else if (out_row < M && out_col < N) {
        // Masked edge store — see `sgemm_simd_4x4`. This is the only half
        // GEMM in the file, so there is no padded variant to fall back to:
        // `metal_hgemm_bufs` dispatches ceil-div threadgroups and relies on
        // this mask for any M/N that is not a multiple of 32.
        threadgroup half* stage = &A_tg[sgid * 64];
        simdgroup_store(c, stage, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 32 + slid;
            uint r = out_row + idx / 8;
            uint cc = out_col + idx % 8;
            if (r < M && cc < N) {
                C[r * N + cc] = stage[idx];
            }
        }
    }
}

// Half-precision matmul + bias + activation fused.
kernel void hgemm_simd_4x4_bias(
    device const half* A     [[buffer(0)]],
    device const half* B     [[buffer(1)]],
    device const half* bias  [[buffer(2)]],
    device half* C           [[buffer(3)]],
    constant uint& M         [[buffer(4)]],
    constant uint& K         [[buffer(5)]],
    constant uint& N         [[buffer(6)]],
    constant uint& act_kind  [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    uint sg_row = sgid / 4;
    uint sg_col = sgid % 4;
    uint tg_row_base = tgid.y * 32;
    uint tg_col_base = tgid.x * 32;

    threadgroup half A_tg[32 * 32];
    threadgroup half B_tg[32 * 32];

    simdgroup_half8x8 a, b;
    simdgroup_half8x8 c = simdgroup_half8x8(0.0h);

    for (uint kk = 0; kk < K; kk += 32) {
        uint linear = sgid * 32 + slid;
        // Zero-padded edge loads — see `sgemm_simd_4x4`.
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 512 + linear;
            uint ar = tg_row_base + idx / 32, ac = kk + idx % 32;
            A_tg[idx] = (ar < M && ac < K) ? A[ar * K + ac] : 0.0h;
        }
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 512 + linear;
            uint br = kk + idx / 32, bc = tg_col_base + idx % 32;
            B_tg[idx] = (br < K && bc < N) ? B[br * N + bc] : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k_inner = 0; k_inner < 32; k_inner += 8) {
            simdgroup_load(a, &A_tg[sg_row * 8 * 32 + k_inner], 32);
            simdgroup_load(b, &B_tg[k_inner * 32 + sg_col * 8], 32);
            simdgroup_multiply_accumulate(c, a, b, c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup half tile[16 * 64];
    simdgroup_store(c, &tile[sgid * 64], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_row_base = tg_row_base + sg_row * 8;
    uint out_col_base = tg_col_base + sg_col * 8;
    for (uint i = 0; i < 2; ++i) {
        uint idx = i * 32 + slid;
        uint r = out_row_base + idx / 8;
        uint cc = out_col_base + idx % 8;
        // Ragged M/N — see `sgemm_simd_4x4_bias`.
        if (r >= M || cc >= N) {
            continue;
        }
        // Promote to fp32 for activation math (more accurate)
        float v = float(tile[sgid * 64 + idx]) + float(bias[cc]);
        if (act_kind == 1) {
            v = rlx_gelu_scalar(v);
        } else if (act_kind == 2) {
            v = rlx_silu_scalar(v);
        }
        C[r * N + cc] = half(v);
    }
}

// ── Half-precision element-wise + reduction kernels ─────────────────

kernel void bias_add_h(
    device half* data       [[buffer(0)]],
    device const half* bias [[buffer(1)]],
    constant uint& m        [[buffer(2)]],
    constant uint& n        [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y, col = gid.x;
    if (row >= m || col >= n) return;
    data[row * n + col] += bias[col];
}

// Core scalar-activation f16 in-place kernels — generated once from the shared
// rlxsl manifest (was hand-written MSL re-inlining the A&S erf polynomial with
// drift: unclamped erf arg + ties-away `round`). Injected by msl_source().
// @@RLX_ACT_INPLACE_H@@

// f16 input, f32 reduction, f16 output (mixed precision LayerNorm)
kernel void layer_norm_h(
    device const half* input [[buffer(0)]],
    device const half* gamma [[buffer(1)]],
    device const half* beta  [[buffer(2)]],
    device half* output      [[buffer(3)]],
    constant uint& h         [[buffer(4)]],
    constant float& eps      [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    threadgroup float partial_sum[256];
    threadgroup float partial_sumsq[256];

    float local_sum = 0.0f, local_sumsq = 0.0f;
    for (uint i = tid; i < h; i += tsize) {
        float v = float(input[row * h + i]);
        local_sum += v;
        local_sumsq += v * v;
    }
    partial_sum[tid] = local_sum;
    partial_sumsq[tid] = local_sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_sum[tid] += partial_sum[tid + stride];
            partial_sumsq[tid] += partial_sumsq[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float mean = partial_sum[0] / float(h);
    float var = fmax(0.0f, partial_sumsq[0] / float(h) - mean * mean);
    float inv_std = rsqrt(var + eps);

    for (uint i = tid; i < h; i += tsize) {
        float v = float(input[row * h + i]);
        output[row * h + i] = half((v - mean) * inv_std * float(gamma[i]) + float(beta[i]));
    }
}

kernel void fused_residual_ln_h(
    device const half* x      [[buffer(0)]],
    device const half* res    [[buffer(1)]],
    device const half* gamma  [[buffer(2)]],
    device const half* beta   [[buffer(3)]],
    device half* out          [[buffer(4)]],
    constant uint& h          [[buffer(5)]],
    constant float& eps       [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    threadgroup float partial_sum[256];
    threadgroup float partial_sumsq[256];

    float local_sum = 0.0f, local_sumsq = 0.0f;
    for (uint i = tid; i < h; i += tsize) {
        float v = float(x[row * h + i]) + float(res[row * h + i]);
        local_sum += v;
        local_sumsq += v * v;
    }
    partial_sum[tid] = local_sum;
    partial_sumsq[tid] = local_sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_sum[tid] += partial_sum[tid + stride];
            partial_sumsq[tid] += partial_sumsq[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float mean = partial_sum[0] / float(h);
    float var = fmax(0.0f, partial_sumsq[0] / float(h) - mean * mean);
    float inv_std = rsqrt(var + eps);

    for (uint i = tid; i < h; i += tsize) {
        float v = float(x[row * h + i]) + float(res[row * h + i]);
        out[row * h + i] = half((v - mean) * inv_std * float(gamma[i]) + float(beta[i]));
    }
}

kernel void fused_residual_rms_norm_h(
    device const char* arena  [[buffer(0)]],
    constant ulong& x_off     [[buffer(1)]],
    constant ulong& res_off   [[buffer(2)]],
    constant ulong& g_off     [[buffer(3)]],
    constant ulong& b_off     [[buffer(4)]],
    constant ulong& out_off   [[buffer(5)]],
    constant uint& h          [[buffer(6)]],
    constant float& eps       [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    device const half* x = (device const half*)(arena + x_off);
    device const half* res = (device const half*)(arena + res_off);
    device const half* gamma = (device const half*)(arena + g_off);
    device const half* beta = (device const half*)(arena + b_off);
    device half* out = (device half*)(arena + out_off);
    threadgroup float partial_sumsq[256];
    float local_sumsq = 0.0f;
    for (uint i = tid; i < h; i += tsize) {
        float v = float(x[row * h + i]) + float(res[row * h + i]);
        local_sumsq += v * v;
    }
    partial_sumsq[tid] = local_sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_sumsq[tid] += partial_sumsq[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(partial_sumsq[0] / float(h) + eps);
    for (uint i = tid; i < h; i += tsize) {
        float v = float(x[row * h + i]) + float(res[row * h + i]);
        out[row * h + i] = half(v * inv_rms * float(gamma[i]) + float(beta[i]));
    }
}

kernel void elem_add_h(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* c       [[buffer(2)]],
    constant uint& len   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    c[gid] = a[gid] + b[gid];
}

kernel void elem_mul_h(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* c       [[buffer(2)]],
    constant uint& len   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    c[gid] = a[gid] * b[gid];
}

kernel void elem_sub_h(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* c       [[buffer(2)]],
    constant uint& len   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    c[gid] = a[gid] - b[gid];
}

kernel void elem_div_h(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* c       [[buffer(2)]],
    constant uint& len   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    c[gid] = a[gid] / b[gid];
}

kernel void elem_max_h(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* c       [[buffer(2)]],
    constant uint& len   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= len) return; c[gid] = max(a[gid], b[gid]); }

kernel void elem_min_h(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* c       [[buffer(2)]],
    constant uint& len   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= len) return; c[gid] = min(a[gid], b[gid]); }

kernel void elem_pow_h(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* c       [[buffer(2)]],
    constant uint& len   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    c[gid] = half(pow(float(a[gid]), float(b[gid])));
}

kernel void gather_axis0_h(
    device const half* table [[buffer(0)]],
    device const half* idx   [[buffer(1)]],
    device half* out         [[buffer(2)]],
    constant uint& num_idx   [[buffer(3)]],
    constant uint& trailing  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.y, j = gid.x;
    if (i >= num_idx || j >= trailing) return;
    uint row = uint(float(idx[i]));
    out[i * trailing + j] = table[row * trailing + j];
}

// `gather_axis0_h` with the indices f32, as the arena holds integer ids: a
// half embedding table's rows (a package opened with `weight_dtype: f16`).
kernel void gather_axis0_h_fidx(
    device const half* table [[buffer(0)]],
    device const float* idx  [[buffer(1)]],
    device half* out         [[buffer(2)]],
    constant uint& num_idx   [[buffer(3)]],
    constant uint& trailing  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.y, j = gid.x;
    if (i >= num_idx || j >= trailing) return;
    uint row = uint(idx[i]);
    out[i * trailing + j] = table[row * trailing + j];
}

kernel void narrow_lastax_h(
    device const char* arena_src [[buffer(0)]],
    device char* arena_dst       [[buffer(1)]],
    constant uint& outer     [[buffer(2)]],
    constant uint& src_axis  [[buffer(3)]],
    constant uint& start     [[buffer(4)]],
    constant uint& len       [[buffer(5)]],
    constant ulong& src_byte_off [[buffer(6)]],
    constant ulong& dst_byte_off [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    device const half* src = (device const half*)(arena_src + src_byte_off);
    device half* dst       = (device half*)(arena_dst + dst_byte_off);
    uint i = gid.y, j = gid.x;
    if (i >= outer || j >= len) return;
    dst[i * len + j] = src[i * src_axis + start + j];
}

kernel void sdpa_h(
    device const half* Q    [[buffer(0)]],
    device const half* K    [[buffer(1)]],
    device const half* V    [[buffer(2)]],
    device const half* M    [[buffer(3)]],
    device half* OUT        [[buffer(4)]],
    constant uint& batch      [[buffer(5)]],
    constant uint& seq        [[buffer(6)]],
    constant uint& heads      [[buffer(7)]],
    constant uint& head_dim   [[buffer(8)]],
    constant uint& seq_stride [[buffer(9)]],
    constant uint& mask_kind  [[buffer(10)]],
    constant uint& seq_k      [[buffer(11)]],  // unused; mirrors sdpa signature
    constant uint& k_stride   [[buffer(12)]],  // unused; mirrors sdpa signature
    constant uint& bhsd       [[buffer(13)]],  // unused; mirrors sdpa signature
    constant uint& window     [[buffer(14)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint tsize  [[threads_per_threadgroup]]
) {
    (void)seq_k; (void)k_stride; (void)bhsd;  // accepted to share encode_sdpa layout
    threadgroup float scores[64 * 64];
    threadgroup float row_max;
    threadgroup float row_sum;

    uint bi = tgid_x / heads;
    uint hi = tgid_x % heads;
    if (bi >= batch) return;

    uint hs = heads * head_dim;
    float scale = rsqrt(float(head_dim));
    uint per_batch_stride = seq_stride * hs;

    uint total = seq * seq;
    for (uint idx = tid; idx < total; idx += tsize) {
        uint qi = idx / seq;
        uint ki = idx % seq;
        float dot = 0.0f;
        uint q_base = bi * per_batch_stride + qi * hs + hi * head_dim;
        uint k_base = bi * per_batch_stride + ki * hs + hi * head_dim;
        for (uint d = 0; d < head_dim; ++d) {
            dot += float(Q[q_base + d]) * float(K[k_base + d]);
        }
        float s = dot * scale;
        if (mask_kind == 1u) {
            if (ki > qi) s = -1e9f;
        } else if (mask_kind == 2u) {
            if (float(M[bi * seq_stride + ki]) < 0.5f) s = -1e9f;
        } else if (mask_kind == 3u) {
            // Additive per-head bias [B, H, S, S] — see `sdpa`. Lq == Lk here.
            s += float(M[((bi * heads + hi) * seq + qi) * seq + ki]);
        } else if (mask_kind == 4u) {
            // Lq == Lk here (sdpa_h is prefill-only), so abs_q == qi.
            uint lo = qi > window ? qi - window : 0u;
            if (ki < lo || ki > qi) s = -1e9f;
        }
        scores[qi * seq + ki] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint qi = 0; qi < seq; ++qi) {
        if (tid == 0) {
            float mx = -1e30f;
            for (uint ki = 0; ki < seq; ++ki) {
                mx = max(mx, scores[qi * seq + ki]);
            }
            row_max = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float sum = 0.0f;
            for (uint ki = 0; ki < seq; ++ki) {
                float e = precise::exp(scores[qi * seq + ki] - row_max);
                scores[qi * seq + ki] = e;
                sum += e;
            }
            row_sum = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ki = tid; ki < seq; ki += tsize) {
            scores[qi * seq + ki] /= row_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint out_total = seq * head_dim;
    for (uint idx = tid; idx < out_total; idx += tsize) {
        uint qi = idx / head_dim;
        uint d = idx % head_dim;
        float acc = 0.0f;
        for (uint ki = 0; ki < seq; ++ki) {
            uint v_base = bi * per_batch_stride + ki * hs + hi * head_dim;
            acc += scores[qi * seq + ki] * float(V[v_base + d]);
        }
        uint o_base = bi * per_batch_stride + qi * hs + hi * head_dim;
        OUT[o_base + d] = half(acc);
    }
}

kernel void rope_h(
    device const half* x   [[buffer(0)]],
    device const half* cos [[buffer(1)]],
    device const half* sin [[buffer(2)]],
    device half* out       [[buffer(3)]],
    constant uint& batch          [[buffer(4)]],
    constant uint& seq            [[buffer(5)]],
    constant uint& hidden         [[buffer(6)]],
    constant uint& head_dim       [[buffer(7)]],
    constant uint& src_row_stride [[buffer(8)]],
    constant uint& seq_stride     [[buffer(9)]],
    constant uint& n_rot          [[buffer(10)]],
    constant uint& cos_per_token  [[buffer(11)]],
    constant uint& interleaved    [[buffer(12)]],
    constant uint& cos_row_stride [[buffer(13)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint rot_half = n_rot / 2;
    uint tab_stride = max(cos_row_stride, 1u);
    if (gid.x >= head_dim) return;

    uint bs = gid.z;
    uint bi = bs / seq;
    uint si = bs % seq;
    if (bi >= batch || si >= seq) return;

    uint nh = hidden / head_dim;
    uint hi = gid.y;
    if (hi >= nh) return;

    // Per-seq-position table by default; per global token for ragged decode.
    uint cos_row = (cos_per_token != 0u) ? bs : si;

    // PLAN L1 — `seq_stride` is the compile-time full extent for buffer
    // offsets; `seq` is the (possibly scaled) iteration bound.
    uint src_base = bi * seq_stride * src_row_stride + si * src_row_stride + hi * head_dim;
    uint dst_base = bi * seq_stride * hidden + si * hidden + hi * head_dim;
    uint d = gid.x;
    if (interleaved != 0u) {
        // GPT-J / llama.cpp-NORM: pairs are adjacent (2d, 2d+1). cos/sin
        // row index is the freq d (0..rot_half).
        if (d < rot_half) {
            uint a = 2u * d;
            uint b = 2u * d + 1u;
            float x1 = float(x[src_base + a]);
            float x2 = float(x[src_base + b]);
            float c = float(cos[cos_row * tab_stride + d]);
            float s = float(sin[cos_row * tab_stride + d]);
            out[dst_base + a] = half(x1 * c - x2 * s);
            out[dst_base + b] = half(x2 * c + x1 * s);
        } else if (d >= n_rot) {
            out[dst_base + d] = x[src_base + d];
        }
    } else if (d < rot_half) {
        float x1 = float(x[src_base + d]);
        float x2 = float(x[src_base + rot_half + d]);
        float c = float(cos[cos_row * tab_stride + d]);
        float s = float(sin[cos_row * tab_stride + d]);
        out[dst_base + d] = half(x1 * c - x2 * s);
        out[dst_base + rot_half + d] = half(x2 * c + x1 * s);
    } else if (d >= n_rot) {
        out[dst_base + d] = x[src_base + d];
    }
}

// Native f32 fused-attention core for `Op::FusedAttentionBlock` (no-bias
// path). Reads the PACKED QKV projection `[B,S,3*inner]` (per token
// `[Q(inner)|K(inner)|V(inner)]`, heads interleaved), applies optional NeoX
// RoPE to Q/K inline, runs softmax SDPA with the score matrix resident in
// threadgroup memory (one threadgroup per batch·head), and writes the
// attention output `[B,S,inner]`. Collapses narrow×3 + transpose×3 + rope×2
// + attention into a single dispatch; the QKV / out projections stay GEMMs.
// mask_kind: 0=None, 1=Causal, 2=Custom (binary [B,S], <0.5 ⇒ drop).
kernel void fused_attn_block(
    device const float* QKV  [[buffer(0)]],
    device const float* M    [[buffer(1)]],
    device const float* COS  [[buffer(2)]],
    device const float* SIN  [[buffer(3)]],
    device float* OUT        [[buffer(4)]],
    constant uint& batch     [[buffer(5)]],
    constant uint& seq       [[buffer(6)]],
    constant uint& heads     [[buffer(7)]],
    constant uint& head_dim  [[buffer(8)]],
    constant uint& mask_kind [[buffer(9)]],
    constant uint& scale_bits[[buffer(10)]],
    constant uint& has_rope  [[buffer(11)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    threadgroup float scores[64 * 64];   // seq ≤ 64 (gated in rlx-metal)
    uint inner = heads * head_dim;
    uint bi = tgid / heads;
    uint hi = tgid % heads;
    if (bi >= batch) return;
    float scale = as_type<float>(scale_bits);
    uint half_d = head_dim / 2;
    uint tok = 3u * inner;                // per-token stride in QKV

    uint total = seq * seq;
    for (uint idx = tid; idx < total; idx += tsize) {
        uint qi = idx / seq;
        uint ki = idx % seq;
        uint qb = (bi * seq + qi) * tok + hi * head_dim;            // Q
        uint kb = (bi * seq + ki) * tok + inner + hi * head_dim;    // K
        float dot = 0.0f;
        if (has_rope != 0u) {
            uint qc = qi * half_d;
            uint kc = ki * half_d;
            for (uint i = 0; i < half_d; ++i) {
                float q1 = QKV[qb + i],        q2 = QKV[qb + half_d + i];
                float k1 = QKV[kb + i],        k2 = QKV[kb + half_d + i];
                float cq = COS[qc + i], sq = SIN[qc + i];
                float ck = COS[kc + i], sk = SIN[kc + i];
                float qr1 = q1 * cq - q2 * sq, qr2 = q2 * cq + q1 * sq;
                float kr1 = k1 * ck - k2 * sk, kr2 = k2 * ck + k1 * sk;
                dot += qr1 * kr1 + qr2 * kr2;
            }
        } else {
            for (uint d = 0; d < head_dim; ++d) dot += QKV[qb + d] * QKV[kb + d];
        }
        float s = dot * scale;
        if (mask_kind == 1u) {
            if (ki > qi) s = -1e9f;
        } else if (mask_kind == 2u) {
            if (M[bi * seq + ki] < 0.5f) s = -1e9f;
        }
        scores[qi * seq + ki] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint qi = tid; qi < seq; qi += tsize) {
        float mx = -1e30f;
        for (uint ki = 0; ki < seq; ++ki) mx = max(mx, scores[qi * seq + ki]);
        float sum = 0.0f;
        for (uint ki = 0; ki < seq; ++ki) {
            float e = precise::exp(scores[qi * seq + ki] - mx);
            scores[qi * seq + ki] = e;
            sum += e;
        }
        float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (uint ki = 0; ki < seq; ++ki) scores[qi * seq + ki] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint otot = seq * head_dim;
    for (uint idx = tid; idx < otot; idx += tsize) {
        uint qi = idx / head_dim;
        uint d = idx % head_dim;
        float acc = 0.0f;
        for (uint ki = 0; ki < seq; ++ki) {
            uint vb = (bi * seq + ki) * tok + 2u * inner + hi * head_dim;
            acc += scores[qi * seq + ki] * QKV[vb + d];
        }
        OUT[(bi * seq + qi) * inner + hi * head_dim + d] = acc;
    }
}

// Round an f32 buffer to BF16 precision, keeping f32 STORAGE.
//
// Metal has no `bfloat` kernels — `HalfFlag` has no BF16 lane, so every kernel
// reads a bf16 tensor as f32 and `ArenaWidthPolicy::NativeBf16Widened` gives it
// a 4 B/elem slot. A `Cast(F32 -> BF16)` therefore has to round in place rather
// than pack, exactly like rlx-cpu's `RoundHalf` thunk.
kernel void round_bf16_f32(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint& len      [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    uint b = as_type<uint>(src[gid]);
    // NaN/Inf keep their payload; rounding the mantissa could turn an Inf into
    // a NaN by carrying into the exponent.
    if ((b & 0x7f800000u) == 0x7f800000u) { dst[gid] = src[gid]; return; }
    uint r = ((b >> 16) & 1u) + 0x7fffu;  // round-to-nearest-even
    dst[gid] = as_type<float>((b + r) & 0xffff0000u);
}

// A packed BF16 weight (2 B/elem) unpacked to f32 — exact: bf16 is the top
// half of an f32. Feeds the f32 GEMM for `Sgemm { b_bf16 }`.
kernel void bf16_unpack_f32(
    device const ushort* src [[buffer(0)]],
    device float* dst        [[buffer(1)]],
    constant uint& len       [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    dst[gid] = as_type<float>(uint(src[gid]) << 16);
}

// BF16-weight decode GEMV/GEMM — read the packed weight directly instead of
// unpacking it to f32 first (`bf16_unpack_f32` + f32 GEMM moves 5 bytes per
// weight per step; these move 2). bf16 is the top half of an f32, so the
// widening is exact and the products equal the f32 path's. Mirrors
// `gemv_f16w_splitk` / `sgemm_f16w_small_m`. A: [M,K] f32, B: [K,N] bf16.
kernel void gemv_bf16w_splitk(
    device const float*  A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float*        C [[buffer(2)]],
    constant uint& K       [[buffer(3)]],
    constant uint& N       [[buffer(4)]],
    uint2 tid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint KSPLIT = 32u;
    threadgroup float2 partial[32][32];
    uint col = tgid.x * 64u + tid.x * 2u;
    uint ks = tid.y;
    float2 acc = float2(0.0f);
    if (col < N) {
        device const uint* Bp = (device const uint*)(B + col);
        for (uint k = ks; k < K; k += KSPLIT) {
            float a = A[k];
            uint b = Bp[k * (N / 2u)];
            acc.x += a * as_type<float>(b << 16);
            acc.y += a * as_type<float>(b & 0xffff0000u);
        }
    }
    partial[tid.x][ks] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0u && col < N) {
        float2 s = float2(0.0f);
        for (uint j = 0u; j < KSPLIT; ++j) s += partial[tid.x][j];
        C[col] = s.x;
        if (col + 1u < N) {
            C[col + 1u] = s.y;
        }
    }
}

// M=1 BF16 GEMV, 8 columns per thread: one 16-byte load per k gives a
// simdgroup 512 contiguous bytes of a weight row (vs 128 B for the 2-column
// kernel above), which is what it takes to approach DRAM bandwidth on [K, N]
// weights. K is split 16 ways across the threadgroup's simdgroups and reduced
// in threadgroup memory in a fixed order (deterministic). Needs N % 8 == 0.
kernel void gemv_bf16w_splitk8(
    device const float*  A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float*        C [[buffer(2)]],
    constant uint& K       [[buffer(3)]],
    constant uint& N       [[buffer(4)]],
    uint2 tid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint KS = 16u;
    threadgroup float4 partial[KS][32][2];
    uint col = tgid.x * 256u + tid.x * 8u;
    float4 lo = float4(0.0f);
    float4 hi = float4(0.0f);
    if (col < N) {
        for (uint k = tid.y; k < K; k += KS) {
            float a = A[k];
            uint4 w = *(device const uint4*)(B + (ulong)k * N + col);
            lo += a * float4(as_type<float>(w.x << 16), as_type<float>(w.x & 0xffff0000u),
                             as_type<float>(w.y << 16), as_type<float>(w.y & 0xffff0000u));
            hi += a * float4(as_type<float>(w.z << 16), as_type<float>(w.z & 0xffff0000u),
                             as_type<float>(w.w << 16), as_type<float>(w.w & 0xffff0000u));
        }
    }
    partial[tid.y][tid.x][0] = lo;
    partial[tid.y][tid.x][1] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid.y == 0u && col < N) {
        float4 s0 = float4(0.0f);
        float4 s1 = float4(0.0f);
        for (uint j = 0u; j < KS; ++j) {
            s0 += partial[j][tid.x][0];
            s1 += partial[j][tid.x][1];
        }
        *(device float4*)(C + col) = s0;
        *(device float4*)(C + col + 4u) = s1;
    }
}

// `gemv_bf16w_splitk8` with a 64-column tile and a 64-way K split: 4× the
// threadgroups for the narrow projections (N = 1–3 k), which otherwise leave
// most of the GPU idle. Each simdgroup reads 4 k-rows × 128 contiguous bytes.
kernel void gemv_bf16w_splitk8_n64(
    device const float*  A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float*        C [[buffer(2)]],
    constant uint& K       [[buffer(3)]],
    constant uint& N       [[buffer(4)]],
    uint2 tid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint KS = 64u;
    threadgroup float4 partial[KS][8][2];
    uint col = tgid.x * 64u + tid.x * 8u;
    float4 lo = float4(0.0f);
    float4 hi = float4(0.0f);
    if (col < N) {
        for (uint k = tid.y; k < K; k += KS) {
            float a = A[k];
            uint4 w = *(device const uint4*)(B + (ulong)k * N + col);
            lo += a * float4(as_type<float>(w.x << 16), as_type<float>(w.x & 0xffff0000u),
                             as_type<float>(w.y << 16), as_type<float>(w.y & 0xffff0000u));
            hi += a * float4(as_type<float>(w.z << 16), as_type<float>(w.z & 0xffff0000u),
                             as_type<float>(w.w << 16), as_type<float>(w.w & 0xffff0000u));
        }
    }
    partial[tid.y][tid.x][0] = lo;
    partial[tid.y][tid.x][1] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid.y == 0u && col < N) {
        float4 s0 = float4(0.0f);
        float4 s1 = float4(0.0f);
        for (uint j = 0u; j < KS; ++j) {
            s0 += partial[j][tid.x][0];
            s1 += partial[j][tid.x][1];
        }
        *(device float4*)(C + col) = s0;
        *(device float4*)(C + col + 4u) = s1;
    }
}

// Contiguous f32 block copy, four floats per thread — the `outer == 1` case
// of a mid-axis concat (a KV cache plus its new rows), where each segment is
// one block. Byte offsets must be 16-aligned and `n4` counts float4s.
kernel void copy_f32x4(
    device char* arena       [[buffer(0)]],
    constant ulong& dst_byte [[buffer(1)]],
    constant ulong& src_byte [[buffer(2)]],
    constant uint& n4        [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n4) return;
    device const float4* src = (device const float4*)(arena + src_byte);
    device float4* dst = (device float4*)(arena + dst_byte);
    dst[gid] = src[gid];
}

// `gemv_bf16w_splitk8` / `_n64` for 2–8 rows (sequences decoded together):
// each weight load serves every row, and each row's sum runs in the same order
// as the one-row kernel's, so a row's result is bit-identical to running it
// alone. The partials go through threadgroup memory one row at a time.
template <uint KS, uint TX>
inline void gemv_bf16w_rows8(
    device const float* A, device const ushort* B, device float* C,
    uint M, uint K, uint N, uint2 tid, uint2 tgid,
    threadgroup float4 (*partial)[TX][2]
) {
    uint col = tgid.x * (TX * 8u) + tid.x * 8u;
    float4 lo[8];
    float4 hi[8];
    for (uint r = 0u; r < 8u; ++r) {
        lo[r] = float4(0.0f);
        hi[r] = float4(0.0f);
    }
    if (col < N) {
        for (uint k = tid.y; k < K; k += KS) {
            uint4 w = *(device const uint4*)(B + (ulong)k * N + col);
            float4 wl = float4(as_type<float>(w.x << 16), as_type<float>(w.x & 0xffff0000u),
                               as_type<float>(w.y << 16), as_type<float>(w.y & 0xffff0000u));
            float4 wh = float4(as_type<float>(w.z << 16), as_type<float>(w.z & 0xffff0000u),
                               as_type<float>(w.w << 16), as_type<float>(w.w & 0xffff0000u));
            for (uint r = 0u; r < M; ++r) {
                float a = A[r * K + k];
                lo[r] += a * wl;
                hi[r] += a * wh;
            }
        }
    }
    for (uint r = 0u; r < M; ++r) {
        partial[tid.y][tid.x][0] = lo[r];
        partial[tid.y][tid.x][1] = hi[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid.y == 0u && col < N) {
            float4 s0 = float4(0.0f);
            float4 s1 = float4(0.0f);
            for (uint j = 0u; j < KS; ++j) {
                s0 += partial[j][tid.x][0];
                s1 += partial[j][tid.x][1];
            }
            *(device float4*)(C + r * N + col) = s0;
            *(device float4*)(C + r * N + col + 4u) = s1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void gemv_bf16w_splitk8_rows(
    device const float*  A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float*        C [[buffer(2)]],
    constant uint& M       [[buffer(3)]],
    constant uint& K       [[buffer(4)]],
    constant uint& N       [[buffer(5)]],
    uint2 tid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float4 partial[16][32][2];
    gemv_bf16w_rows8<16u, 32u>(A, B, C, M, K, N, tid, tgid, partial);
}

kernel void gemv_bf16w_splitk8_n64_rows(
    device const float*  A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float*        C [[buffer(2)]],
    constant uint& M       [[buffer(3)]],
    constant uint& K       [[buffer(4)]],
    constant uint& N       [[buffer(5)]],
    uint2 tid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float4 partial[64][8][2];
    gemv_bf16w_rows8<64u, 8u>(A, B, C, M, K, N, tid, tgid, partial);
}

kernel void sgemm_bf16w_small_m(
    device const float*  A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float*        C [[buffer(2)]],
    constant uint& M       [[buffer(3)]],
    constant uint& K       [[buffer(4)]],
    constant uint& N       [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint col = gid;
    if (col >= N || M == 0u || M > 4u) return;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0; k < K; ++k) {
        float b = as_type<float>(uint(B[k * N + col]) << 16);
        for (uint r = 0; r < M; ++r) acc[r] += A[r * K + k] * b;
    }
    for (uint r = 0; r < M; ++r) C[r * N + col] = acc[r];
}

// Cast f32 → f16 (used at I/O boundary)
kernel void cast_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst        [[buffer(1)]],
    constant uint& len      [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    dst[gid] = half(src[gid]);
}

// Cast f16 → f32 (used at I/O boundary)
kernel void cast_f16_to_f32(
    device const half* src [[buffer(0)]],
    device float* dst      [[buffer(1)]],
    constant uint& len     [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    dst[gid] = float(src[gid]);
}

// Plain f32 buffer copy — used for Reshape/Expand thunks when we want
// to stay on the shared compute encoder instead of switching to a blit
// encoder (encoder-switch overhead dominates for small ops).
kernel void copy_f32(
    device const char* arena [[buffer(0)]],
    constant ulong& src_byte_off [[buffer(1)]],
    constant ulong& dst_byte_off [[buffer(2)]],
    constant uint& len [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    device const float* src = (device const float*)(arena + src_byte_off);
    device float* dst = (device float*)(arena + dst_byte_off);
    dst[gid] = src[gid];
}

// `Op::DynamicUpdateSlice`: `rows` rows into the operand at the start the
// arena holds, clamped to `[0, extent - rows]`, in 2-byte lanes. `p` is
// (outer, extent, rows, row lanes, start kind: 0 f32, 1 i32, 2 i64, 3 u32).
kernel void dynamic_update_slice(
    device char* arena [[buffer(0)]],
    constant ulong& src_byte_off [[buffer(1)]],
    constant ulong& dst_byte_off [[buffer(2)]],
    constant ulong& start_byte_off [[buffer(3)]],
    constant uint* p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint outer = p[0], extent = p[1], rows = p[2], lanes = p[3], kind = p[4];
    uint span = rows * lanes;
    if (gid >= outer * span) return;
    device const char* s = arena + start_byte_off;
    long at;
    if (kind == 0) at = (long)(*(device const float*)s);
    else if (kind == 1) at = (long)(*(device const int*)s);
    else if (kind == 2) at = *(device const long*)s;
    else at = (long)(*(device const uint*)s);
    long hi = (long)extent - (long)rows;
    at = at < 0 ? 0 : (at > hi ? hi : at);
    uint o = gid / span, i = gid % span;
    device const ushort* src = (device const ushort*)(arena + src_byte_off);
    device ushort* dst = (device ushort*)(arena + dst_byte_off);
    dst[(ulong)o * extent * lanes + (ulong)at * lanes + i] = src[(ulong)o * span + i];
}

kernel void copy4(
    device const char* arena [[buffer(0)]],
    constant ulong& src_byte_off [[buffer(1)]],
    constant ulong& dst_byte_off [[buffer(2)]],
    constant uint& len4 [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len4) return;
    device const packed_float4* src = (device const packed_float4*)(arena + src_byte_off);
    device packed_float4* dst = (device packed_float4*)(arena + dst_byte_off);
    dst[gid] = src[gid];
}

// SIMD-group matrix sgemm: uses Apple Silicon's dedicated tensor units.
// One simdgroup computes an 8x8 output tile via simdgroup_multiply_accumulate.
// Threadgroup has 32 threads = 1 simdgroup, computing one 8x8 tile of C.
// For larger output, dispatch more threadgroups.
//
// All dimensions must be multiples of 8 for this kernel. Caller is responsible
// for routing non-multiple-of-8 cases to the scalar tiled fallback.
kernel void sgemm_simd(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]]
) {
    uint row_base = tgid.y * 8;
    uint col_base = tgid.x * 8;
    if (row_base >= M || col_base >= N) return;

    simdgroup_float8x8 a;
    simdgroup_float8x8 b;
    simdgroup_float8x8 c;
    c = simdgroup_float8x8(0.0f);

    for (uint k = 0; k < K; k += 8) {
        simdgroup_load(a, A + row_base * K + k, K);
        simdgroup_load(b, B + k * N + col_base, N);
        simdgroup_multiply_accumulate(c, a, b, c);
    }

    simdgroup_store(c, C + row_base * N + col_base, N);
}

// High-throughput simdgroup matmul: 32x32 output per threadgroup,
// 4x4 = 16 simdgroups cooperate through threadgroup memory.
// Each B element is reused 4× across rows of simdgroups; each A element 4× across cols.
// K loaded in 32-wide stripes into threadgroup memory.
//
// Tuned for M%32==K%32==N%32==0 — which is what `pick_sgemm` gates the
// `Simd4x4` variant to — but correct at any M/K/N: the tile loads zero-pad and
// the store masks. That matters because this kernel is also the MSL stand-in
// for the `Mps` variant (`dispatch_sgemm_variant`), which weight-split graphs
// fall back to whenever an operand lives in the separate weight MTLBuffer and
// the single-buffer MPS helpers cannot encode it — at whatever shape the model
// has. Unmasked, a ragged M wrote whole extra tile rows past C.
kernel void sgemm_simd_4x4(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    // 4x4 simdgroup grid within threadgroup
    uint sg_row = sgid / 4;  // 0..3
    uint sg_col = sgid % 4;  // 0..3

    uint tg_row_base = tgid.y * 32;
    uint tg_col_base = tgid.x * 32;

    threadgroup float A_tg[32 * 32];  // 4 KB
    threadgroup float B_tg[32 * 32];  // 4 KB

    simdgroup_float8x8 a, b, c;
    c = simdgroup_float8x8(0.0f);

    for (uint kk = 0; kk < K; kk += 32) {
        // Cooperative load: 16 simdgroups × 32 threads = 512 threads
        // load 32×32 A tile and 32×32 B tile (1024 floats each = 4 elements per thread)
        // Zero-padded at the edges so a ragged M/K/N contributes nothing to the
        // accumulator instead of multiplying in whatever the planner put next.
        uint linear = sgid * 32 + slid; // 0..511
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 512 + linear;
            uint ar = tg_row_base + idx / 32;
            uint ac = kk + idx % 32;
            A_tg[idx] = (ar < M && ac < K) ? A[ar * K + ac] : 0.0f;
        }
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 512 + linear;
            uint br = kk + idx / 32;
            uint bc = tg_col_base + idx % 32;
            B_tg[idx] = (br < K && bc < N) ? B[br * N + bc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4 inner-K steps of 8 each, accumulating into c
        for (uint k_inner = 0; k_inner < 32; k_inner += 8) {
            simdgroup_load(a, &A_tg[sg_row * 8 * 32 + k_inner], 32);
            simdgroup_load(b, &B_tg[k_inner * 32 + sg_col * 8], 32);
            simdgroup_multiply_accumulate(c, a, b, c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint out_row = tg_row_base + sg_row * 8;
    uint out_col = tg_col_base + sg_col * 8;
    if (out_row + 8u <= M && out_col + 8u <= N) {
        simdgroup_store(c, &C[out_row * N + out_col], N);
    } else if (out_row < M && out_col < N) {
        // Edge tile. `simdgroup_store` has no mask, so storing the full 8×8
        // here would write past C — a ragged M used to land 16 extra rows on
        // top of whatever the memory planner placed next (nomic-bert prefill
        // at m=16 overwrote the embedding gather's output with zeros). Stage
        // through the A tile, dead once the K loop has ended, and copy only
        // the in-range elements. Each simdgroup owns its own 64-float slice,
        // and the branch is simdgroup-uniform, so a simdgroup-scoped barrier
        // is the right (and legal) synchronisation here.
        threadgroup float* stage = &A_tg[sgid * 64];
        simdgroup_store(c, stage, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 32 + slid; // 0..63
            uint r = out_row + idx / 8;
            uint cc = out_col + idx % 8;
            if (r < M && cc < N) {
                C[r * N + cc] = stage[idx];
            }
        }
    }
}

// Batched `sgemm_simd_4x4`: one dispatch for a whole `BatchedSgemm`, batch on
// grid z. `strides` = per-matrix element strides of (A, B, C); 0 broadcasts
// matrix 0. Same tile math as `sgemm_simd_4x4` — replaces `batch` separate MPS
// encodes, which dominated many-head attention (B*H tiny matmuls per call).
// `T` is the storage type: half tiles and half MMA operands, float
// accumulators; `stage` (16 x 64 floats) holds an 8x8 output tile on its
// way to memory — the f32 kernels pass `A_tg`, half ones a buffer of their
// own (a float matrix cannot be stored into half memory directly).
template <typename T>
inline void bmm_simd_4x4_tile(
    device const T* A,
    device const T* B,
    device T* C,
    uint M, uint K, uint N,
    uint3 tgid, uint sgid, uint slid,
    threadgroup T* A_tg,
    threadgroup T* B_tg,
    threadgroup float* stage_all
) {
    uint sg_row = sgid / 4;
    uint sg_col = sgid % 4;
    uint tg_row_base = tgid.y * 32;
    uint tg_col_base = tgid.x * 32;

    simdgroup_matrix<T, 8, 8> a, b;
    simdgroup_float8x8 c = simdgroup_float8x8(0.0f);

    for (uint kk = 0; kk < K; kk += 32) {
        uint linear = sgid * 32 + slid;
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 512 + linear;
            uint ar = tg_row_base + idx / 32;
            uint ac = kk + idx % 32;
            A_tg[idx] = (ar < M && ac < K) ? A[ar * K + ac] : T(0);
        }
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 512 + linear;
            uint br = kk + idx / 32;
            uint bc = tg_col_base + idx % 32;
            B_tg[idx] = (br < K && bc < N) ? B[br * N + bc] : T(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k_inner = 0; k_inner < 32; k_inner += 8) {
            simdgroup_load(a, &A_tg[sg_row * 8 * 32 + k_inner], 32);
            simdgroup_load(b, &B_tg[k_inner * 32 + sg_col * 8], 32);
            simdgroup_multiply_accumulate(c, a, b, c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint out_row = tg_row_base + sg_row * 8;
    uint out_col = tg_col_base + sg_col * 8;
    if (is_same<T, float>::value && out_row + 8u <= M && out_col + 8u <= N) {
        simdgroup_store(c, reinterpret_cast<device float*>(&C[out_row * N + out_col]), N);
    } else if (out_row < M && out_col < N) {
        // Masked edge store (and every half store) — see `sgemm_simd_4x4`.
        threadgroup float* stage = &stage_all[sgid * 64];
        simdgroup_store(c, stage, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 32 + slid;
            uint r = out_row + idx / 8;
            uint cc = out_col + idx % 8;
            if (r < M && cc < N) {
                C[r * N + cc] = T(stage[idx]);
            }
        }
    }
}

kernel void bmm_simd_4x4(
    device const float* A0 [[buffer(0)]],
    device const float* B0 [[buffer(1)]],
    device float* C0       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    constant uint3& strides [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    threadgroup float A_tg[32 * 32];
    threadgroup float B_tg[32 * 32];
    bmm_simd_4x4_tile<float>(A0 + (ulong)tgid.z * strides.x, B0 + (ulong)tgid.z * strides.y,
                      C0 + (ulong)tgid.z * strides.z, M, K, N, tgid, sgid, slid, A_tg, B_tg, A_tg);
}

// `bmm_simd_4x4` over half matrices. f16 batched matmuls looped over MPS, one
// encode a matrix — SwinUNETR's window attention has 343 a call.
kernel void bmm_simd_4x4_h(
    device const half* A0 [[buffer(0)]],
    device const half* B0 [[buffer(1)]],
    device half* C0       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    constant uint3& strides [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    threadgroup half A_tg[32 * 32];
    threadgroup half B_tg[32 * 32];
    threadgroup float stage[16 * 64];
    bmm_simd_4x4_tile<half>(A0 + (ulong)tgid.z * strides.x, B0 + (ulong)tgid.z * strides.y,
                      C0 + (ulong)tgid.z * strides.z, M, K, N, tgid, sgid, slid, A_tg, B_tg, stage);
}

// `bmm_simd_4x4` for broadcasts no single stride expresses (`[2,1,M,K]·[2,3,K,N]`):
// output matrix `z0 + z` reads A matrix `a_index[z]` and B matrix `b_index[z]`.
// `strides` are whole-matrix sizes. The buffers stay bound at their base, so an
// unaligned matrix offset never reaches a `set_buffer` offset.
kernel void bmm_simd_4x4_indexed(
    device const float* A0 [[buffer(0)]],
    device const float* B0 [[buffer(1)]],
    device float* C0       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    constant uint3& strides [[buffer(6)]],
    constant uint* a_index [[buffer(7)]],
    constant uint* b_index [[buffer(8)]],
    constant uint& z0     [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    threadgroup float A_tg[32 * 32];
    threadgroup float B_tg[32 * 32];
    bmm_simd_4x4_tile<float>(A0 + (ulong)a_index[tgid.z] * strides.x,
                      B0 + (ulong)b_index[tgid.z] * strides.y,
                      C0 + (ulong)(z0 + tgid.z) * strides.z, M, K, N, tgid, sgid, slid, A_tg, B_tg, A_tg);
}

// Register-blocked simdgroup GEMM family (plain + split-K) — generated per tile
// config by `sgemm_tile_variant!` / `sgemm_splitk_variant!` (see msl_source). Each
// config is TROWS×TCOLS output/threadgroup, TROWS/8 simdgroups × NACC 8×8-col
// accumulators. Measured: beats MPS on aligned shapes (plain on tall/short-K,
// split-K on fat-K). NO edge handling — `pick_sgemm` gates to 64/8 alignment.
// @@RLX_SGEMM_TILES@@

// Zero an f32 buffer region (for split-K accumulation init).
kernel void zero_f32(
    device float* C [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) C[i] = 0.0f;
}

// 32x32-tiled with bias + optional activation fused.
kernel void sgemm_simd_4x4_bias(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* C       [[buffer(3)]],
    constant uint& M      [[buffer(4)]],
    constant uint& K      [[buffer(5)]],
    constant uint& N      [[buffer(6)]],
    constant uint& act_kind [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    uint sg_row = sgid / 4;
    uint sg_col = sgid % 4;
    uint tg_row_base = tgid.y * 32;
    uint tg_col_base = tgid.x * 32;

    threadgroup float A_tg[32 * 32];
    threadgroup float B_tg[32 * 32];

    simdgroup_float8x8 a, b, c;
    c = simdgroup_float8x8(0.0f);

    for (uint kk = 0; kk < K; kk += 32) {
        uint linear = sgid * 32 + slid;
        // Zero-padded edge loads — see `sgemm_simd_4x4`.
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 512 + linear;
            uint ar = tg_row_base + idx / 32;
            uint ac = kk + idx % 32;
            A_tg[idx] = (ar < M && ac < K) ? A[ar * K + ac] : 0.0f;
        }
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 512 + linear;
            uint br = kk + idx / 32;
            uint bc = tg_col_base + idx % 32;
            B_tg[idx] = (br < K && bc < N) ? B[br * N + bc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k_inner = 0; k_inner < 32; k_inner += 8) {
            simdgroup_load(a, &A_tg[sg_row * 8 * 32 + k_inner], 32);
            simdgroup_load(b, &B_tg[k_inner * 32 + sg_col * 8], 32);
            simdgroup_multiply_accumulate(c, a, b, c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage 8x8 output, apply bias + activation per element
    threadgroup float tile[16 * 64]; // 16 simdgroups × 64 elements each
    simdgroup_store(c, &tile[sgid * 64], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_row_base = tg_row_base + sg_row * 8;
    uint out_col_base = tg_col_base + sg_col * 8;
    for (uint i = 0; i < 2; ++i) {
        uint idx = i * 32 + slid;
        uint r = out_row_base + idx / 8;
        uint cc = out_col_base + idx % 8;
        // Ragged M/N: the dispatch rounds the grid up to whole 32×32 tiles, so
        // the trailing tile has rows/cols past the end of C. Writing them would
        // corrupt the next tensor in the arena — see `sgemm_simd_4x4`.
        if (r >= M || cc >= N) {
            continue;
        }
        float v = tile[sgid * 64 + idx] + bias[cc];
        if (act_kind == 1) {
            v = rlx_gelu_scalar(v);
        } else if (act_kind == 2) {
            v = rlx_silu_scalar(v);
        }
        C[r * N + cc] = v;
    }
}

// sgemm + bias (broadcast per column) fused into one kernel.
// Dispatched same as sgemm_simd: 1 threadgroup per 8x8 output tile.
kernel void sgemm_simd_bias(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* C       [[buffer(3)]],
    constant uint& M      [[buffer(4)]],
    constant uint& K      [[buffer(5)]],
    constant uint& N      [[buffer(6)]],
    constant uint& act_kind [[buffer(7)]],  // 0=none, 1=gelu, 2=silu
    uint2 tgid [[threadgroup_position_in_grid]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    uint row_base = tgid.y * 8;
    uint col_base = tgid.x * 8;
    if (row_base >= M || col_base >= N) return;

    simdgroup_float8x8 a, b, c;
    c = simdgroup_float8x8(0.0f);

    for (uint k = 0; k < K; k += 8) {
        simdgroup_load(a, A + row_base * K + k, K);
        simdgroup_load(b, B + k * N + col_base, N);
        simdgroup_multiply_accumulate(c, a, b, c);
    }

    // Stage tile in threadgroup memory, then apply bias + activation per element
    threadgroup float tile[64];
    simdgroup_store(c, tile, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 32 threads × 2 elements each cover the 8x8 tile
    for (uint i = 0; i < 2; ++i) {
        uint idx = i * 32 + slid;
        uint r = idx / 8;
        uint cc = idx % 8;
        float v = tile[idx] + bias[col_base + cc];
        if (act_kind == 1) {
            v = rlx_gelu_scalar(v);
        } else if (act_kind == 2) {
            v = rlx_silu_scalar(v);
        }
        C[(row_base + r) * N + (col_base + cc)] = v;
    }
}

// Padded variant: arbitrary M with bounds-checked stores + bias + optional act.
kernel void sgemm_simd_padded_bias(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* C       [[buffer(3)]],
    constant uint& M      [[buffer(4)]],
    constant uint& K      [[buffer(5)]],
    constant uint& N      [[buffer(6)]],
    constant uint& act_kind [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    uint row_base = tgid.y * 8;
    uint col_base = tgid.x * 8;

    threadgroup float A_pad[64];
    threadgroup float B_pad[64];

    simdgroup_float8x8 a, b, c;
    c = simdgroup_float8x8(0.0f);

    for (uint k = 0; k < K; k += 8) {
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 32 + slid;
            uint ar = idx / 8, ac = idx % 8;
            uint sr = row_base + ar, sc = k + ac;
            A_pad[idx] = (sr < M && sc < K) ? A[sr * K + sc] : 0.0f;
        }
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 32 + slid;
            uint br = idx / 8, bc = idx % 8;
            uint sr = k + br, sc = col_base + bc;
            B_pad[idx] = (sr < K && sc < N) ? B[sr * N + sc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_load(a, A_pad, 8);
        simdgroup_load(b, B_pad, 8);
        simdgroup_multiply_accumulate(c, a, b, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float C_pad[64];
    simdgroup_store(c, C_pad, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0; i < 2; ++i) {
        uint idx = i * 32 + slid;
        uint r = idx / 8;
        uint cc = idx % 8;
        uint dst_row = row_base + r;
        uint dst_col = col_base + cc;
        if (dst_row < M && dst_col < N) {
            float v = C_pad[idx] + bias[dst_col];
            if (act_kind == 1) {
                v = rlx_gelu_scalar(v);
            } else if (act_kind == 2) {
                v = rlx_silu_scalar(v);
            }
            C[dst_row * N + dst_col] = v;
        }
    }
}

// Padded simdgroup sgemm: handles arbitrary M/K/N by zero-padding.
// Reads A row-by-row with bounds checks, computes 8x8 simdgroup tiles,
// writes back row-by-row with bounds checks. Slower than sgemm_simd for
// aligned dims but works for the common batch=1 case (m=6).
//
// Strategy: pre-stage A's relevant rows into threadgroup memory (zero-pad
// missing rows), then use simdgroup ops on the padded tile. Same for B's
// columns.
kernel void sgemm_simd_padded(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    uint row_base = tgid.y * 8;
    uint col_base = tgid.x * 8;

    // Per-tile staging in threadgroup memory: 8x8 A tile, 8x8 B tile.
    // 32 threads collaborate to stage; reuse the simdgroup_load API for
    // the multiply once data is in threadgroup or device memory.
    threadgroup float A_pad[64];
    threadgroup float B_pad[64];

    simdgroup_float8x8 a, b, c;
    c = simdgroup_float8x8(0.0f);

    for (uint k = 0; k < K; k += 8) {
        // Stage 8x8 A tile with bounds-checked loads (32 threads cover 64 elements: 2 each)
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 32 + slid;
            uint ar = idx / 8;
            uint ac = idx % 8;
            uint src_row = row_base + ar;
            uint src_col = k + ac;
            float v = (src_row < M && src_col < K) ? A[src_row * K + src_col] : 0.0f;
            A_pad[idx] = v;
        }
        // Stage 8x8 B tile
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 32 + slid;
            uint br = idx / 8;
            uint bc = idx % 8;
            uint src_row = k + br;
            uint src_col = col_base + bc;
            float v = (src_row < K && src_col < N) ? B[src_row * N + src_col] : 0.0f;
            B_pad[idx] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_load(a, A_pad, 8);
        simdgroup_load(b, B_pad, 8);
        simdgroup_multiply_accumulate(c, a, b, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Bounds-checked store of the 8x8 C tile (32 threads × 2 elements each)
    threadgroup float C_pad[64];
    simdgroup_store(c, C_pad, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 2; ++i) {
        uint idx = i * 32 + slid;
        uint cr = idx / 8;
        uint cc = idx % 8;
        uint dst_row = row_base + cr;
        uint dst_col = col_base + cc;
        if (dst_row < M && dst_col < N) {
            C[dst_row * N + dst_col] = C_pad[idx];
        }
    }
}

// sgemm_simd_padded with a fused full-tensor residual add in the epilogue:
// C = A·B + R (R same shape as C, [M,N]). Emitted for Op::FusedMatMulResidual
// so the transformer residual `add(skip, matmul_out)` folds into the matmul's
// store instead of a separate elementwise-add dispatch — one fewer launch on a
// launch-latency-bound decode. Body is identical to sgemm_simd_padded; only the
// store adds R[idx].
kernel void sgemm_simd_padded_residual(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    device const float* R [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    uint row_base = tgid.y * 8;
    uint col_base = tgid.x * 8;

    threadgroup float A_pad[64];
    threadgroup float B_pad[64];

    simdgroup_float8x8 a, b, c;
    c = simdgroup_float8x8(0.0f);

    for (uint k = 0; k < K; k += 8) {
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 32 + slid;
            uint ar = idx / 8;
            uint ac = idx % 8;
            uint src_row = row_base + ar;
            uint src_col = k + ac;
            float v = (src_row < M && src_col < K) ? A[src_row * K + src_col] : 0.0f;
            A_pad[idx] = v;
        }
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 32 + slid;
            uint br = idx / 8;
            uint bc = idx % 8;
            uint src_row = k + br;
            uint src_col = col_base + bc;
            float v = (src_row < K && src_col < N) ? B[src_row * N + src_col] : 0.0f;
            B_pad[idx] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_load(a, A_pad, 8);
        simdgroup_load(b, B_pad, 8);
        simdgroup_multiply_accumulate(c, a, b, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float C_pad[64];
    simdgroup_store(c, C_pad, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 2; ++i) {
        uint idx = i * 32 + slid;
        uint cr = idx / 8;
        uint cc = idx % 8;
        uint dst_row = row_base + cr;
        uint dst_col = col_base + cc;
        if (dst_row < M && dst_col < N) {
            uint o = dst_row * N + dst_col;
            C[o] = C_pad[idx] + R[o];
        }
    }
}

// Tiled sgemm: TILExTILE output blocks, K loaded in TILE-wide stripes
// into threadgroup memory. Used for non-multiple-of-8 dimensions.
constant uint TILE = 16;

kernel void sgemm_tiled(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    uint2 gid  [[thread_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float Asub[16][16];
    threadgroup float Bsub[16][16];

    uint row = tgid.y * TILE + tid.y;
    uint col = tgid.x * TILE + tid.x;

    float sum = 0.0;
    uint num_tiles = (K + TILE - 1) / TILE;

    for (uint t = 0; t < num_tiles; ++t) {
        uint a_col = t * TILE + tid.x;
        uint b_row = t * TILE + tid.y;
        Asub[tid.y][tid.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0;
        Bsub[tid.y][tid.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < TILE; ++k) {
            sum += Asub[tid.y][k] * Bsub[k][tid.x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// out = bias_add(data, bias, m, n)
kernel void bias_add(
    device float* data [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant uint& m [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y;
    uint col = gid.x;
    if (row >= m || col >= n) return;
    data[row * n + col] += bias[col];
}

// in-place GELU using Abramowitz & Stegun erf approximation
// (matches CPU NEON kernel for parity)
// f32 gelu / gelu_approx in-place (arena form) — generated from rlxsl. The tuned
// vec4 `*_inplace4` variants below stay hand-written (peak-perf hot path).
// @@RLX_GELU_INPLACE_F32@@

kernel void gelu_approx_inplace4(
    device char* arena [[buffer(0)]],
    constant ulong& data_byte_off [[buffer(1)]],
    constant uint& len4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len4) return;
    device packed_float4* data = (device packed_float4*)(arena + data_byte_off);
    packed_float4 px = data[gid];
    packed_float4 out;
    for (uint c = 0; c < 4; ++c) {
        out[c] = rlx_gelu_approx_scalar(px[c]);
    }
    data[gid] = out;
}

kernel void gelu_approx_out4(
    device const char* arena [[buffer(0)]],
    constant ulong& src_off [[buffer(1)]],
    constant ulong& dst_off [[buffer(2)]],
    constant uint& len4 [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len4) return;
    device const packed_float4* src = (device const packed_float4*)(arena + src_off);
    device packed_float4* dst = (device packed_float4*)(arena + dst_off);
    packed_float4 px = src[gid];
    packed_float4 out;
    for (uint c = 0; c < 4; ++c) {
        out[c] = rlx_gelu_approx_scalar(px[c]);
    }
    dst[gid] = out;
}

kernel void gelu_inplace4(
    device char* arena [[buffer(0)]],
    constant ulong& data_byte_off [[buffer(1)]],
    constant uint& len4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len4) return;
    device packed_float4* data = (device packed_float4*)(arena + data_byte_off);
    packed_float4 px = data[gid];
    packed_float4 out;
    for (uint c = 0; c < 4; ++c) {
        out[c] = rlx_gelu_scalar(px[c]);
    }
    data[gid] = out;
}

kernel void silu_inplace4(
    device char* arena [[buffer(0)]],
    constant ulong& data_byte_off [[buffer(1)]],
    constant uint& len4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len4) return;
    device packed_float4* data = (device packed_float4*)(arena + data_byte_off);
    packed_float4 px = data[gid];
    packed_float4 out;
    for (uint c = 0; c < 4; ++c) {
        out[c] = rlx_silu_scalar(px[c]);
    }
    data[gid] = out;
}

// Out-of-place SiLU: dst = src * sigmoid(src) — skips a prior Copy.
kernel void silu_out4(
    device char* arena [[buffer(0)]],
    constant ulong& src_byte_off [[buffer(1)]],
    constant ulong& dst_byte_off [[buffer(2)]],
    constant uint& len4 [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len4) return;
    device const packed_float4* src = (device const packed_float4*)(arena + src_byte_off);
    device packed_float4* dst = (device packed_float4*)(arena + dst_byte_off);
    packed_float4 px = src[gid];
    packed_float4 out;
    for (uint c = 0; c < 4; ++c) {
        out[c] = rlx_silu_scalar(px[c]);
    }
    dst[gid] = out;
}

// rhs [cols] broadcast across rows: out[m, n] = lhs[m*cols+n] op rhs[n]
kernel void binary_broadcast_rhs_col_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rhs [[buffer(1)]],
    device float* dst       [[buffer(2)]],
    constant uint& rows     [[buffer(3)]],
    constant uint& cols     [[buffer(4)]],
    constant uint& op       [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint m = gid.y;
    uint n = gid.x;
    if (m >= rows || n >= cols) return;
    float lv = lhs[m * cols + n];
    float rv = rhs[n];
    float out;
    switch (op) {
        case 0: out = lv + rv; break;
        case 1: out = lv - rv; break;
        case 2: out = lv * rv; break;
        case 3: out = lv / rv; break;
        case 4: out = max(lv, rv); break;
        case 5: out = min(lv, rv); break;
        default: out = rlx_pow_scalar(lv, rv); break;
    }
    dst[m * cols + n] = out;
}

kernel void binary_broadcast_rhs_col4(
    device const float* lhs [[buffer(0)]],
    device const float* rhs [[buffer(1)]],
    device float* dst       [[buffer(2)]],
    constant uint& rows     [[buffer(3)]],
    constant uint& cols4    [[buffer(4)]],
    constant uint& op       [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint m = gid.y;
    uint n4 = gid.x;
    uint cols = cols4 * 4u;
    if (m >= rows || n4 >= cols4) return;
    device const packed_float4* lhs4 =
        (device const packed_float4*)(lhs + m * cols);
    device const packed_float4* rhs4 = (device const packed_float4*)(rhs);
    device packed_float4* dst4 = (device packed_float4*)(dst + m * cols);
    packed_float4 lv = lhs4[n4];
    packed_float4 rv = rhs4[n4];
    packed_float4 out;
    switch (op) {
        case 0: out = lv + rv; break;
        case 1: out = lv - rv; break;
        case 2: out = lv * rv; break;
        case 3: out = lv / rv; break;
        case 4: out = max(lv, rv); break;
        case 5: out = min(lv, rv); break;
        default: out = rlx_pow_scalar(lv, rv); break;
    }
    dst4[n4] = out;
}

// Dense lhs + rhs row vector broadcast on the last axis (e.g. `[rows, cols] op [rows, 1]`).
kernel void binary_broadcast_rhs_row_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rhs [[buffer(1)]],
    device float* dst       [[buffer(2)]],
    constant uint& rows     [[buffer(3)]],
    constant uint& cols     [[buffer(4)]],
    constant uint& op       [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint m = gid.y;
    uint n = gid.x;
    if (m >= rows || n >= cols) return;
    float lv = lhs[m * cols + n];
    float rv = rhs[m];
    float out;
    switch (op) {
        case 0: out = lv + rv; break;
        case 1: out = lv - rv; break;
        case 2: out = lv * rv; break;
        case 3: out = lv / rv; break;
        case 4: out = max(lv, rv); break;
        case 5: out = min(lv, rv); break;
        default: out = rlx_pow_scalar(lv, rv); break;
    }
    dst[m * cols + n] = out;
}

kernel void binary_broadcast_rhs_row4(
    device const float* lhs [[buffer(0)]],
    device const float* rhs [[buffer(1)]],
    device float* dst       [[buffer(2)]],
    constant uint& rows     [[buffer(3)]],
    constant uint& cols4    [[buffer(4)]],
    constant uint& op       [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint m = gid.y;
    uint n4 = gid.x;
    uint cols = cols4 * 4u;
    if (m >= rows || n4 >= cols4) return;
    device const packed_float4* lhs4 =
        (device const packed_float4*)(lhs + m * cols);
    float rv = rhs[m];
    packed_float4 rv4 = packed_float4(rv);
    device packed_float4* dst4 = (device packed_float4*)(dst + m * cols);
    packed_float4 lv = lhs4[n4];
    packed_float4 out;
    switch (op) {
        case 0: out = lv + rv4; break;
        case 1: out = lv - rv4; break;
        case 2: out = lv * rv4; break;
        case 3: out = lv / rv4; break;
        case 4: out = max(lv, rv4); break;
        case 5: out = min(lv, rv4); break;
        default: out = rlx_pow_scalar(lv, rv4); break;
    }
    dst4[n4] = out;
}

// Dense lhs + scalar rhs (all broadcast strides zero).
kernel void binary_broadcast_rhs_scalar_f32(
    device const char* arena [[buffer(0)]],
    constant ulong& lhs_off [[buffer(1)]],
    constant ulong& rhs_off [[buffer(2)]],
    constant ulong& dst_off [[buffer(3)]],
    constant uint& len      [[buffer(4)]],
    constant uint& op       [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    device const float* lhs = (device const float*)(arena + lhs_off);
    device const float* rhs = (device const float*)(arena + rhs_off);
    device float* dst = (device float*)(arena + dst_off);
    float lv = lhs[gid];
    float rv = rhs[0];
    float out;
    switch (op) {
        case 0: out = lv + rv; break;
        case 1: out = lv - rv; break;
        case 2: out = lv * rv; break;
        case 3: out = lv / rv; break;
        case 4: out = max(lv, rv); break;
        case 5: out = min(lv, rv); break;
        default: out = rlx_pow_scalar(lv, rv); break;
    }
    dst[gid] = out;
}

kernel void binary_broadcast_rhs_scalar4(
    device const char* arena [[buffer(0)]],
    constant ulong& lhs_off [[buffer(1)]],
    constant ulong& rhs_off [[buffer(2)]],
    constant ulong& dst_off [[buffer(3)]],
    constant uint& len4             [[buffer(4)]],
    constant uint& op               [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len4) return;
    device const packed_float4* lhs = (device const packed_float4*)(arena + lhs_off);
    device const float* rhs = (device const float*)(arena + rhs_off);
    device packed_float4* dst = (device packed_float4*)(arena + dst_off);
    float rv = rhs[0];
    packed_float4 rv4 = packed_float4(rv);
    packed_float4 lv = lhs[gid];
    packed_float4 out;
    switch (op) {
        case 0: out = lv + rv4; break;
        case 1: out = lv - rv4; break;
        case 2: out = lv * rv4; break;
        case 3: out = lv / rv4; break;
        case 4: out = max(lv, rv4); break;
        case 5: out = min(lv, rv4); break;
        default: out = rlx_pow_scalar(lv, rv4); break;
    }
    dst[gid] = out;
}

// Dense lhs + rhs broadcast on exactly one axis (e.g. `[B, T, H] op [B, 1, H]`).
kernel void binary_broadcast_1ax_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rhs [[buffer(1)]],
    device float* dst       [[buffer(2)]],
    constant uint& rows     [[buffer(3)]],
    constant uint& cols     [[buffer(4)]],
    constant uint& mid      [[buffer(5)]],
    constant uint& op       [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= cols || row >= rows) return;
    uint pre_i = row / mid;
    uint li = row * cols + col;
    uint ri = pre_i * cols + col;
    float lv = lhs[li];
    float rv = rhs[ri];
    float out;
    switch (op) {
        case 0: out = lv + rv; break;
        case 1: out = lv - rv; break;
        case 2: out = lv * rv; break;
        case 3: out = lv / rv; break;
        case 4: out = max(lv, rv); break;
        case 5: out = min(lv, rv); break;
        default: out = rlx_pow_scalar(lv, rv); break;
    }
    dst[li] = out;
}

// `binary_broadcast_1ax_f32` over half tensors (float arithmetic). SwinUNETR's
// attention bias and shift mask, at f16, took the general strided kernel
// without it.
kernel void binary_broadcast_1ax_h(
    device const half* lhs [[buffer(0)]],
    device const half* rhs [[buffer(1)]],
    device half* dst       [[buffer(2)]],
    constant uint& rows     [[buffer(3)]],
    constant uint& cols     [[buffer(4)]],
    constant uint& mid      [[buffer(5)]],
    constant uint& op       [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= cols || row >= rows) return;
    uint pre_i = row / mid;
    uint li = row * cols + col;
    uint ri = pre_i * cols + col;
    float lv = float(lhs[li]);
    float rv = float(rhs[ri]);
    float out;
    switch (op) {
        case 0: out = lv + rv; break;
        case 1: out = lv - rv; break;
        case 2: out = lv * rv; break;
        case 3: out = lv / rv; break;
        case 4: out = max(lv, rv); break;
        case 5: out = min(lv, rv); break;
        default: out = rlx_pow_scalar(lv, rv); break;
    }
    dst[li] = half(out);
}

kernel void binary_broadcast_1ax4(
    device const float* lhs [[buffer(0)]],
    device const float* rhs [[buffer(1)]],
    device float* dst       [[buffer(2)]],
    constant uint& rows     [[buffer(3)]],
    constant uint& cols4    [[buffer(4)]],
    constant uint& mid      [[buffer(5)]],
    constant uint& op       [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col4 = gid.x;
    uint row = gid.y;
    uint cols = cols4 * 4u;
    if (col4 >= cols4 || row >= rows) return;
    uint pre_i = row / mid;
    device const packed_float4* lhs4 =
        (device const packed_float4*)(lhs + row * cols);
    device const float* rhs_row = rhs + pre_i * cols;
    device const packed_float4* rhs4 =
        (device const packed_float4*)(rhs_row);
    device packed_float4* dst4 =
        (device packed_float4*)(dst + row * cols);
    packed_float4 lv = lhs4[col4];
    packed_float4 rv = rhs4[col4];
    packed_float4 out;
    switch (op) {
        case 0: out = lv + rv; break;
        case 1: out = lv - rv; break;
        case 2: out = lv * rv; break;
        case 3: out = lv / rv; break;
        case 4: out = max(lv, rv); break;
        case 5: out = min(lv, rv); break;
        default: out = rlx_pow_scalar(lv, rv); break;
    }
    dst4[col4] = out;
}

// Binary-op math generated once from the shared rlxsl manifest (fixes the
// negative-base `pow` and 32-bit-bitwise drift the hand-written switch had).
// @@RLX_BINARY_FN@@
inline float fused_bin(float lv, float rv, uint op) { return rlx_binary_apply(op, lv, rv); }

// Same-size element-wise binary by opcode (Mod/bitwise: no dedicated elem_*).
kernel void elem_binop(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c        [[buffer(2)]],
    constant uint& n       [[buffer(3)]],
    constant uint& op      [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= n) return; c[gid] = fused_bin(a[gid], b[gid], op); }

kernel void elem_binop_h(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* c       [[buffer(2)]],
    constant uint& n     [[buffer(3)]],
    constant uint& op    [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= n) return; c[gid] = half(fused_bin(float(a[gid]), float(b[gid]), op)); }

// Fused-region activation dispatch. Its mini opcode scheme (0=gelu 1=silu
// 2=relu 3=sigmoid 4=tanh) routes to the shared `rlx_<name>_scalar` functions
// generated from rlxsl — so the A&S erf polynomial (and its drift) is no longer
// re-inlined here. Metal inlines these, so the fused epilogue stays as fast.
inline float fused_act(float x, uint act) {
    switch (act) {
        case 0: return rlx_gelu_scalar(x);
        case 1: return rlx_silu_scalar(x);
        case 2: return rlx_relu_scalar(x);
        case 3: return rlx_sigmoid_scalar(x);
        case 4: return rlx_tanh_scalar(x);
        default: return x;
    }
}

kernel void fused_binary_activation_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rhs [[buffer(1)]],
    device float* dst       [[buffer(2)]],
    constant uint& len      [[buffer(3)]],
    constant uint& bin_op   [[buffer(4)]],
    constant uint& act_op   [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    float v = fused_bin(lhs[gid], rhs[gid], bin_op);
    dst[gid] = fused_act(v, act_op);
}

kernel void fused_binary_activation4(
    device const packed_float4* lhs [[buffer(0)]],
    device const packed_float4* rhs [[buffer(1)]],
    device packed_float4* dst       [[buffer(2)]],
    constant uint& len4             [[buffer(3)]],
    constant uint& bin_op           [[buffer(4)]],
    constant uint& act_op           [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len4) return;
    packed_float4 lv = lhs[gid];
    packed_float4 rv = rhs[gid];
    packed_float4 out;
    for (uint c = 0; c < 4; ++c) {
        float v = fused_bin(lv[c], rv[c], bin_op);
        out[c] = fused_act(v, act_op);
    }
    dst[gid] = out;
}

kernel void fused_ternary_activation_f32(
    device const float* lhs [[buffer(0)]],
    device const float* rhs0 [[buffer(1)]],
    device const float* rhs1 [[buffer(2)]],
    device float* dst       [[buffer(3)]],
    constant uint& len      [[buffer(4)]],
    constant uint& bin_op0  [[buffer(5)]],
    constant uint& bin_op1  [[buffer(6)]],
    constant uint& act_op   [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    float v = fused_bin(lhs[gid], rhs0[gid], bin_op0);
    v = fused_bin(v, rhs1[gid], bin_op1);
    dst[gid] = fused_act(v, act_op);
}

kernel void fused_ternary_activation4(
    device const packed_float4* lhs [[buffer(0)]],
    device const packed_float4* rhs0 [[buffer(1)]],
    device const packed_float4* rhs1 [[buffer(2)]],
    device packed_float4* dst       [[buffer(3)]],
    constant uint& len4             [[buffer(4)]],
    constant uint& bin_op0          [[buffer(5)]],
    constant uint& bin_op1          [[buffer(6)]],
    constant uint& act_op           [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len4) return;
    packed_float4 lv = lhs[gid];
    packed_float4 r0 = rhs0[gid];
    packed_float4 r1 = rhs1[gid];
    packed_float4 out;
    for (uint c = 0; c < 4; ++c) {
        float v = fused_bin(lv[c], r0[c], bin_op0);
        v = fused_bin(v, r1[c], bin_op1);
        out[c] = fused_act(v, act_op);
    }
    dst[gid] = out;
}

// Element-wise add: c = a + b (same length)
kernel void elem_add(
    device const char* arena [[buffer(0)]],
    constant ulong& a_off [[buffer(1)]],
    constant ulong& b_off [[buffer(2)]],
    constant ulong& c_off [[buffer(3)]],
    constant uint& len [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    device const float* a = (device const float*)(arena + a_off);
    device const float* b = (device const float*)(arena + b_off);
    device float* c = (device float*)(arena + c_off);
    c[gid] = a[gid] + b[gid];
}

kernel void elem_add4(
    device const char* arena [[buffer(0)]],
    constant ulong& a_off [[buffer(1)]],
    constant ulong& b_off [[buffer(2)]],
    constant ulong& c_off [[buffer(3)]],
    constant uint& len4 [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len4) return;
    device const packed_float4* a = (device const packed_float4*)(arena + a_off);
    device const packed_float4* b = (device const packed_float4*)(arena + b_off);
    device packed_float4* c = (device packed_float4*)(arena + c_off);
    c[gid] = a[gid] + b[gid];
}

kernel void elem_sub4(
    device const char* arena [[buffer(0)]],
    constant ulong& a_off [[buffer(1)]],
    constant ulong& b_off [[buffer(2)]],
    constant ulong& c_off [[buffer(3)]],
    constant uint& len4 [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len4) return;
    device const packed_float4* a = (device const packed_float4*)(arena + a_off);
    device const packed_float4* b = (device const packed_float4*)(arena + b_off);
    device packed_float4* c = (device packed_float4*)(arena + c_off);
    c[gid] = a[gid] - b[gid];
}

// Rank-2 broadcast without a per-element rank loop (fallback after vec fast paths).
kernel void binary_broadcast_rank2_f32(
    device const float* lhs       [[buffer(0)]],
    device const float* rhs       [[buffer(1)]],
    device float* dst             [[buffer(2)]],
    constant uint& len            [[buffer(3)]],
    constant uint& dim0           [[buffer(4)]],
    constant uint& dim1           [[buffer(5)]],
    constant uint& lhs_stride0    [[buffer(6)]],
    constant uint& lhs_stride1    [[buffer(7)]],
    constant uint& rhs_stride0    [[buffer(8)]],
    constant uint& rhs_stride1    [[buffer(9)]],
    constant uint& op             [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    uint j = gid % dim1;
    uint i = gid / dim1;
    uint li = i * lhs_stride0 + j * lhs_stride1;
    uint ri = i * rhs_stride0 + j * rhs_stride1;
    float lv = lhs[li];
    float rv = rhs[ri];
    float out;
    switch (op) {
        case 0: out = lv + rv; break;
        case 1: out = lv - rv; break;
        case 2: out = lv * rv; break;
        case 3: out = lv / rv; break;
        case 4: out = max(lv, rv); break;
        case 5: out = min(lv, rv); break;
        default: out = rlx_pow_scalar(lv, rv); break;
    }
    dst[gid] = out;
}

kernel void binary_broadcast_rank24(
    device const float* lhs       [[buffer(0)]],
    device const float* rhs       [[buffer(1)]],
    device float* dst             [[buffer(2)]],
    constant uint& len4           [[buffer(3)]],
    constant uint& dim0           [[buffer(4)]],
    constant uint& dim1           [[buffer(5)]],
    constant uint& lhs_stride0    [[buffer(6)]],
    constant uint& lhs_stride1    [[buffer(7)]],
    constant uint& rhs_stride0    [[buffer(8)]],
    constant uint& rhs_stride1    [[buffer(9)]],
    constant uint& op             [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len4) return;
    uint cols4 = dim1 / 4u;
    uint j4 = gid % cols4;
    uint i = gid / cols4;
    uint j = j4 * 4u;
    device const packed_float4* lhs4 =
        (device const packed_float4*)(lhs + i * lhs_stride0 + j * lhs_stride1);
    device const packed_float4* rhs4 =
        (device const packed_float4*)(rhs + i * rhs_stride0 + j * rhs_stride1);
    device packed_float4* dst4 = (device packed_float4*)(dst + i * dim1 + j);
    packed_float4 lv = *lhs4;
    packed_float4 rv = *rhs4;
    packed_float4 out;
    switch (op) {
        case 0: out = lv + rv; break;
        case 1: out = lv - rv; break;
        case 2: out = lv * rv; break;
        case 3: out = lv / rv; break;
        case 4: out = max(lv, rv); break;
        case 5: out = min(lv, rv); break;
        default: out = rlx_pow_scalar(lv, rv); break;
    }
    *dst4 = out;
}

// Shape-aware broadcast binary op. Each thread computes one output
// element by decomposing gid into coords against `out_dims` (row-major)
// and walking `lhs_strides`/`rhs_strides` (stride 0 ⇒ broadcast).
// Op encoding matches `rlx_ir::op::BinaryOp` discriminant order:
//   0=Add, 1=Sub, 2=Mul, 3=Div, 4=Max, 5=Min, 6=Pow. Rank capped at 8.
// `T` is the storage type; the arithmetic is float.
template <typename T>
void binary_broadcast_impl(
    device const T* lhs,
    device const T* rhs,
    device T* dst,
    constant uint& len,
    constant uint& rank,
    constant uint* out_dims,
    constant uint* lhs_strides,
    constant uint* rhs_strides,
    constant uint& op,
    uint gid
) {
    if (gid >= len) return;
    uint rem = gid;
    uint li = 0;
    uint ri = 0;
    // Walk from innermost dim to outermost (matches row-major decomposition).
    for (uint ax_rev = 0; ax_rev < rank; ++ax_rev) {
        uint ax = rank - 1 - ax_rev;
        uint sz = out_dims[ax];
        uint coord = rem % sz;
        rem /= sz;
        li += coord * lhs_strides[ax];
        ri += coord * rhs_strides[ax];
    }
    float lv = float(lhs[li]);
    float rv = float(rhs[ri]);
    float out;
    switch (op) {
        case 0: out = lv + rv; break;
        case 1: out = lv - rv; break;
        case 2: out = lv * rv; break;
        case 3: out = lv / rv; break;
        case 4: out = max(lv, rv); break;
        case 5: out = min(lv, rv); break;
        default: out = rlx_pow_scalar(lv, rv); break;
    }
    dst[gid] = T(out);
}

#define RLX_BINARY_BROADCAST_ARGS(T) \
    device const T* lhs [[buffer(0)]], device const T* rhs [[buffer(1)]], \
    device T* dst [[buffer(2)]], constant uint& len [[buffer(3)]], \
    constant uint& rank [[buffer(4)]], constant uint* out_dims [[buffer(5)]], \
    constant uint* lhs_strides [[buffer(6)]], constant uint* rhs_strides [[buffer(7)]], \
    constant uint& op [[buffer(8)]], uint gid [[thread_position_in_grid]]

kernel void binary_broadcast_f32(RLX_BINARY_BROADCAST_ARGS(float)) {
    binary_broadcast_impl<float>(lhs, rhs, dst, len, rank, out_dims, lhs_strides, rhs_strides, op, gid);
}

// `binary_broadcast_f32` over half tensors. Without it an f16 broadcast fell
// back to the host: a full GPU sync and a single-threaded loop (SegResNet's
// output bias at 128^3: ~40 ms, the whole of f16's gain).
kernel void binary_broadcast_h(RLX_BINARY_BROADCAST_ARGS(half)) {
    binary_broadcast_impl<half>(lhs, rhs, dst, len, rank, out_dims, lhs_strides, rhs_strides, op, gid);
}

// Element-wise multiply: c = a * b
kernel void elem_mul(
    device const char* arena [[buffer(0)]],
    constant ulong& a_off [[buffer(1)]],
    constant ulong& b_off [[buffer(2)]],
    constant ulong& c_off [[buffer(3)]],
    constant uint& len [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    device const float* a = (device const float*)(arena + a_off);
    device const float* b = (device const float*)(arena + b_off);
    device float* c = (device float*)(arena + c_off);
    c[gid] = a[gid] * b[gid];
}

kernel void elem_mul4(
    device const char* arena [[buffer(0)]],
    constant ulong& a_off [[buffer(1)]],
    constant ulong& b_off [[buffer(2)]],
    constant ulong& c_off [[buffer(3)]],
    constant uint& len4 [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len4) return;
    device const packed_float4* a = (device const packed_float4*)(arena + a_off);
    device const packed_float4* b = (device const packed_float4*)(arena + b_off);
    device packed_float4* c = (device packed_float4*)(arena + c_off);
    c[gid] = a[gid] * b[gid];
}

kernel void elem_div4(
    device const char* arena [[buffer(0)]],
    constant ulong& a_off [[buffer(1)]],
    constant ulong& b_off [[buffer(2)]],
    constant ulong& c_off [[buffer(3)]],
    constant uint& len4 [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len4) return;
    device const packed_float4* a = (device const packed_float4*)(arena + a_off);
    device const packed_float4* b = (device const packed_float4*)(arena + b_off);
    device packed_float4* c = (device packed_float4*)(arena + c_off);
    c[gid] = a[gid] / b[gid];
}

// Element-wise subtract: c = a - b
kernel void elem_sub(
    device const char* arena [[buffer(0)]],
    constant ulong& a_off [[buffer(1)]],
    constant ulong& b_off [[buffer(2)]],
    constant ulong& c_off [[buffer(3)]],
    constant uint& len [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    device const float* a = (device const float*)(arena + a_off);
    device const float* b = (device const float*)(arena + b_off);
    device float* c = (device float*)(arena + c_off);
    c[gid] = a[gid] - b[gid];
}

// Element-wise divide: c = a / b
kernel void elem_div(
    device const char* arena [[buffer(0)]],
    constant ulong& a_off [[buffer(1)]],
    constant ulong& b_off [[buffer(2)]],
    constant ulong& c_off [[buffer(3)]],
    constant uint& len [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    device const float* a = (device const float*)(arena + a_off);
    device const float* b = (device const float*)(arena + b_off);
    device float* c = (device float*)(arena + c_off);
    c[gid] = a[gid] / b[gid];
}

kernel void elem_max(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c       [[buffer(2)]],
    constant uint& len    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= len) return; c[gid] = max(a[gid], b[gid]); }

kernel void elem_min(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c       [[buffer(2)]],
    constant uint& len    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= len) return; c[gid] = min(a[gid], b[gid]); }

kernel void elem_pow(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c       [[buffer(2)]],
    constant uint& len    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= len) return; c[gid] = rlx_pow_scalar(a[gid], b[gid]); }

// Element-wise compare: writes 1.0 / 0.0 per element. `op_kind` selects:
//   0=Eq 1=Ne 2=Lt 3=Le 4=Gt 5=Ge
// One kernel for all six variants keeps the binary-shaped dispatch path
// uniform — the encoder picks op_kind at submit time.
// Compare-op math generated once from the shared rlxsl manifest.
// @@RLX_COMPARE_FN@@
kernel void elem_compare(
    device const float* a    [[buffer(0)]],
    device const float* b    [[buffer(1)]],
    device float* c          [[buffer(2)]],
    constant uint& len       [[buffer(3)]],
    constant uint& op_kind   [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    c[gid] = rlx_compare_apply(op_kind, a[gid], b[gid]);
}

/// Compare with optional scalar broadcast (`flags`: bit0=lhs scalar, bit1=rhs).
kernel void elem_compare_bcast(
    device const float* a    [[buffer(0)]],
    device const float* b    [[buffer(1)]],
    device float* c          [[buffer(2)]],
    constant uint& len       [[buffer(3)]],
    constant uint& op_kind   [[buffer(4)]],
    constant uint& flags     [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    float x = (flags & 1u) ? a[0] : a[gid];
    float y = (flags & 2u) ? b[0] : b[gid];
    c[gid] = rlx_compare_apply(op_kind, x, y);
}

// 2D convolution (naive direct, NCHW input). One thread per output
// element. Supports groups, dilation. Bias is a separate Op (matches the
// IR's two-input Conv shape). Two u32-arrays of dims pack into one
// constant buffer; an `aux` buffer carries the param triplets.
kernel void conv2d(
    device const float* src    [[buffer(0)]],
    device const float* wt     [[buffer(1)]],
    device float* dst          [[buffer(2)]],
    constant uint4& nch        [[buffer(3)]],   // [N, C_in, H, W]
    constant uint4& out_dims   [[buffer(4)]],   // [C_out, H_out, W_out, groups]
    constant uint4& kshape     [[buffer(5)]],   // [kh, kw, sh, sw]
    constant uint4& padd       [[buffer(6)]],   // [ph, pw, dh, dw]
    uint3 gid [[thread_position_in_grid]]
) {
    uint nco = gid.z;            // n * c_out + co
    uint ho = gid.y;
    uint wo = gid.x;
    uint c_out = out_dims.x;
    uint h_out = out_dims.y;
    uint w_out = out_dims.z;
    uint groups = out_dims.w;
    if (ho >= h_out || wo >= w_out || nco >= nch.x * c_out) return;
    uint n = nco / c_out;
    uint co = nco % c_out;
    uint c_in = nch.y;
    uint h = nch.z;
    uint w = nch.w;
    uint c_in_per_g = c_in / groups;
    uint c_out_per_g = c_out / groups;
    uint g = co / c_out_per_g;
    uint ci_start = g * c_in_per_g;
    uint kh = kshape.x; uint kw = kshape.y;
    uint sh = kshape.z; uint sw = kshape.w;
    uint ph = padd.x; uint pw = padd.y;
    uint dh = padd.z; uint dw = padd.w;

    float acc = 0.0f;
    for (uint ci_off = 0; ci_off < c_in_per_g; ++ci_off) {
        uint ci = ci_start + ci_off;
        uint in_chan = ((n * c_in) + ci) * h * w;
        uint wt_chan = ((co * c_in_per_g) + ci_off) * kh * kw;
        for (uint ki = 0; ki < kh; ++ki) {
            for (uint kj = 0; kj < kw; ++kj) {
                int hi = (int)(ho * sh + ki * dh) - (int)ph;
                int wi = (int)(wo * sw + kj * dw) - (int)pw;
                if (hi < 0 || wi < 0 || hi >= (int)h || wi >= (int)w) continue;
                acc += src[in_chan + (uint)hi * w + (uint)wi]
                     * wt[wt_chan + ki * kw + kj];
            }
        }
    }
    dst[((n * c_out) + co) * h_out * w_out + ho * w_out + wo] = acc;
}

// Forward conv2d (groups = 1) as an implicit GEMM on simdgroup matrices:
// out[co, p] = sum_k W[co, k] · X[k, p], k = (ci, ki, kj), p = (ho, wo). The
// weight IS the row-major [c_out × c_in·kh·kw] A operand; B is the im2col
// patch matrix, gathered per tile (zero outside the image) and never
// materialized. `conv2d` above is one thread per output reading every input
// from device memory: a FLUX VAE decode at 160 px spent ~0.8 s in it.
// 256 threads = 8 simdgroups, each an 8 (c_out) × 64 (pixels) strip of a
// 64×64 tile; K in steps of 32. Grid (ceil(HW_out/64), ceil(c_out/64), n).
// `encode_conv2d` (ops.rs) MUST match: 256 threads per group.
kernel void conv2d_sg(
    device const float* src    [[buffer(0)]],
    device const float* wt     [[buffer(1)]],
    device float* dst          [[buffer(2)]],
    constant uint4& nch        [[buffer(3)]],   // [N, C_in, H, W]
    constant uint4& out_dims   [[buffer(4)]],   // [C_out, H_out, W_out, groups]
    constant uint4& kshape     [[buffer(5)]],   // [kh, kw, sh, sw]
    constant uint4& padd       [[buffer(6)]],   // [ph, pw, dh, dw]
    uint3 tgid  [[threadgroup_position_in_grid]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort slid [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_[64u * 64u];
    threadgroup float* As = sh_;              // [64 c_out × 32 k]
    threadgroup float* Bs = sh_ + 64u * 32u;  // [32 k × 64 p]

    const uint c_in = nch.y, h = nch.z, w = nch.w;
    const uint c_out = out_dims.x, w_out = out_dims.z;
    const uint hw_out = out_dims.y * w_out;
    const uint kh = kshape.x, kw = kshape.y, sh = kshape.z, sw = kshape.w;
    const uint ph = padd.x, pw = padd.y, dh = padd.z, dw = padd.w;
    const uint khw = kh * kw;
    const uint k_tot = c_in * khw;

    const uint p0 = tgid.x * 64u;
    const uint co0 = tgid.y * 64u;
    const uint n = tgid.z;
    const uint tix = (uint)sgid * 32u + (uint)slid;
    device const float* x = src + (ulong)n * c_in * h * w;

    // A staging: 4 threads per weight row, 8 k each.
    const uint arow = tix >> 2u, akq = (tix & 3u) * 8u;
    const bool arow_ok = co0 + arow < c_out;
    device const float* wrow = wt + (ulong)min(co0 + arow, c_out - 1u) * k_tot;
    // B staging: one pixel per thread, 8 k rows each.
    const uint bp = tix & 63u, bk = (tix >> 6u) * 8u;
    const uint p = p0 + bp;
    const bool p_ok = p < hw_out;
    const int hbase = (int)((p_ok ? p / w_out : 0u) * sh) - (int)ph;
    const int wbase = (int)((p_ok ? p % w_out : 0u) * sw) - (int)pw;

    simdgroup_float8x8 acc[8];
    for (uint j = 0u; j < 8u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < k_tot; k0 += 32u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint l = 0u; l < 8u; ++l) {
            const uint kk = k0 + akq + l;
            As[arow * 32u + akq + l] = (arow_ok && kk < k_tot) ? wrow[kk] : 0.0f;
        }
        for (uint l = 0u; l < 8u; ++l) {
            const uint kk = k0 + bk + l;
            float v = 0.0f;
            if (p_ok && kk < k_tot) {
                const uint ci = kk / khw, r = kk - ci * khw;
                const uint ki = r / kw, kj = r - ki * kw;
                const int hi = hbase + (int)(ki * dh);
                const int wi = wbase + (int)(kj * dw);
                if (hi >= 0 && wi >= 0 && hi < (int)h && wi < (int)w)
                    v = x[((ulong)ci * h + (uint)hi) * w + (uint)wi];
            }
            Bs[(bk + l) * 64u + bp] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 a;
            simdgroup_load(a, As + (uint)sgid * 8u * 32u + ks, 32u);
            for (uint j = 0u; j < 8u; ++j) {
                simdgroup_float8x8 b;
                simdgroup_load(b, Bs + ks * 64u + j * 8u, 64u);
                simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0u; j < 8u; ++j)
        simdgroup_store(acc[j], sh_ + (uint)sgid * 8u * 64u + j * 8u, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* out = dst + (ulong)n * c_out * hw_out;
    for (uint i = 0u; i < 16u; ++i) {
        const uint idx = i * 256u + tix;
        const uint co = co0 + idx / 64u, pp = p0 + idx % 64u;
        if (co < c_out && pp < hw_out) out[(ulong)co * hw_out + pp] = sh_[idx];
    }
}

// Depthwise causal 1-D conv on BSC layout `[B, W, C]` → `[B, out_seq, C]`.
// Weight is NCHW-packed `[C, 1, 1, K]` (same as `Op::Conv` depthwise). Optional
// fused SiLU. Replaces Transpose→Copy→Conv2D→Copy→Transpose(+Silu) for GDN.
kernel void depthwise_conv1d_bsc(
    device float* arena            [[buffer(0)]],
    constant ulong& src_off        [[buffer(1)]],
    constant ulong& wt_off         [[buffer(2)]],
    constant ulong& dst_off        [[buffer(3)]],
    constant uint4& dims           [[buffer(4)]], // batch, width, out_seq, channels
    constant uint2& k_silu         [[buffer(5)]], // k, silu!=0
    device const float* wt_buf     [[buffer(7)]],
    uint gid                       [[thread_position_in_grid]]
) {
    const uint batch = dims.x;
    const uint width = dims.y;
    const uint out_seq = dims.z;
    const uint channels = dims.w;
    const uint k = k_silu.x;
    const bool do_silu = k_silu.y != 0u;
    const uint total = batch * out_seq * channels;
    if (gid >= total || k == 0u) return;

    const uint c = gid % channels;
    const uint tmp = gid / channels;
    const uint t = tmp % out_seq;
    const uint b = tmp / out_seq;

    device const float* src = (device const float*)((device char*)arena + src_off);
    device float* dst = (device float*)((device char*)arena + dst_off);
    device const float* wt = (device const float*)((device const char*)wt_buf + wt_off);

    const uint src_base = b * width * channels + t * channels + c;
    const uint wt_base = c * k;
    float acc = 0.f;
    if (k == 4u) {
        acc += src[src_base + 0u * channels] * wt[wt_base + 0u];
        acc += src[src_base + 1u * channels] * wt[wt_base + 1u];
        acc += src[src_base + 2u * channels] * wt[wt_base + 2u];
        acc += src[src_base + 3u * channels] * wt[wt_base + 3u];
    } else {
        for (uint ki = 0u; ki < k; ++ki) {
            acc += src[src_base + ki * channels] * wt[wt_base + ki];
        }
    }
    if (do_silu) {
        acc = acc / (1.0f + exp(-acc));
    }
    dst[b * out_seq * channels + t * channels + c] = acc;
}

// 1-D conv (W_in = W_out = 1) — Voxtral codec layout `[N,C,T,1]`.
kernel void conv2d_w1(
    device const float* src [[buffer(0)]],
    device const float* wt [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint4& nch [[buffer(3)]],       // [N, C_in, H, 1]
    constant uint4& out_dims [[buffer(4)]],  // [C_out, H_out, 1, groups]
    constant uint4& kshape [[buffer(5)]],
    constant uint4& padd [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint nco = gid.z;
    uint ho = gid.y;
    uint h_out = out_dims.y;
    uint c_out = out_dims.x;
    uint groups = out_dims.w;
    if (ho >= h_out || nco >= nch.x * c_out) return;
    uint n = nco / c_out;
    uint co = nco % c_out;
    uint c_in = nch.y;
    uint h = nch.z;
    uint c_in_per_g = c_in / groups;
    uint c_out_per_g = c_out / groups;
    uint g = co / c_out_per_g;
    uint ci_start = g * c_in_per_g;
    uint kh = kshape.x;
    uint kw = kshape.y;
    uint sh = kshape.z;
    uint ph = padd.x;
    uint pw = padd.y;
    uint dh = padd.z;
    uint dw = padd.w;

    float acc = 0.0f;
    for (uint ci_off = 0; ci_off < c_in_per_g; ++ci_off) {
        uint ci = ci_start + ci_off;
        uint in_chan = ((n * c_in) + ci) * h;
        uint wt_chan = ((co * c_in_per_g) + ci_off) * kh * kw;
        for (uint ki = 0; ki < kh; ++ki) {
            for (uint kj = 0; kj < kw; ++kj) {
                int hi = (int)(ho * sh + ki * dh) - (int)ph;
                int wi = (int)(kj * dw) - (int)pw;
                if (hi < 0 || wi < 0 || hi >= (int)h || wi >= 1) continue;
                acc += src[in_chan + (uint)hi] * wt[wt_chan + ki * kw + kj];
            }
        }
    }
    dst[((n * c_out) + co) * h_out + ho] = acc;
}

// LayerNorm2d (candle / SAM semantics): normalize across channels at each
// spatial position. One thread per (batch, ho, wo). gamma/beta are [C].
kernel void layer_norm2d(
    device const float* src    [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta  [[buffer(2)]],
    device float* dst          [[buffer(3)]],
    constant uint4& nchw      [[buffer(4)]],   // [N, C, H, W]
    constant float& eps       [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint n = gid.z;
    uint ho = gid.y;
    uint wo = gid.x;
    uint batch = nchw.x;
    uint c = nchw.y;
    uint h = nchw.z;
    uint w = nchw.w;
    if (n >= batch || ho >= h || wo >= w) return;

    float mean = 0.0f;
    for (uint ch = 0; ch < c; ++ch) {
        mean += src[((n * c + ch) * h + ho) * w + wo];
    }
    mean /= (float)c;
    float var = 0.0f;
    for (uint ch = 0; ch < c; ++ch) {
        float d = src[((n * c + ch) * h + ho) * w + wo] - mean;
        var += d * d;
    }
    var /= (float)c;
    float inv = rsqrt(var + eps);
    for (uint ch = 0; ch < c; ++ch) {
        uint idx = ((n * c + ch) * h + ho) * w + wo;
        float v = (src[idx] - mean) * inv;
        dst[idx] = v * gamma[ch] + beta[ch];
    }
}

// Transposed 2D convolution (NCHW, PyTorch ConvTranspose2d, no bias).
// Weight layout [C_in, C_out/groups, kH, kW]. One thread per output
// element; accumulates in-register (no output zero pass).
kernel void conv_transpose2d(
    device const float* src    [[buffer(0)]],
    device const float* wt     [[buffer(1)]],
    device float* dst          [[buffer(2)]],
    constant uint4& nch        [[buffer(3)]],   // [N, C_in, H, W]
    constant uint4& out_dims   [[buffer(4)]],   // [C_out, H_out, W_out, groups]
    constant uint4& kshape     [[buffer(5)]],   // [kh, kw, sh, sw]
    constant uint4& padd       [[buffer(6)]],   // [ph, pw, dh, dw]
    uint3 gid [[thread_position_in_grid]]
) {
    uint nco = gid.z;
    uint ho = gid.y;
    uint wo = gid.x;
    uint c_out = out_dims.x;
    uint h_out = out_dims.y;
    uint w_out = out_dims.z;
    uint groups = out_dims.w;
    if (ho >= h_out || wo >= w_out || nco >= nch.x * c_out) return;
    uint n = nco / c_out;
    uint co = nco % c_out;
    uint c_in = nch.y;
    uint h = nch.z;
    uint w = nch.w;
    uint c_in_per_g = c_in / groups;
    uint c_out_per_g = c_out / groups;
    uint g = co / c_out_per_g;
    uint oc_off = co % c_out_per_g;
    uint kh = kshape.x; uint kw = kshape.y;
    uint sh = kshape.z; uint sw = kshape.w;
    uint ph = padd.x; uint pw = padd.y;
    uint dh = padd.z; uint dw = padd.w;

    float acc = 0.0f;
    for (uint ci_off = 0; ci_off < c_in_per_g; ++ci_off) {
        uint ci = g * c_in_per_g + ci_off;
        for (uint ky = 0; ky < kh; ++ky) {
            int t_h = (int)ho + (int)ph - (int)ky * (int)dh;
            if (t_h < 0 || t_h % (int)sh != 0) continue;
            int iy = t_h / (int)sh;
            if (iy < 0 || iy >= (int)h) continue;
            for (uint kx = 0; kx < kw; ++kx) {
                int t_w = (int)wo + (int)pw - (int)kx * (int)dw;
                if (t_w < 0 || t_w % (int)sw != 0) continue;
                int ix = t_w / (int)sw;
                if (ix < 0 || ix >= (int)w) continue;
                uint w_idx = ((ci * c_out_per_g + oc_off) * kh + ky) * kw + kx;
                float v = src[((n * c_in + ci) * h + (uint)iy) * w + (uint)ix];
                acc += v * wt[w_idx];
            }
        }
    }
    dst[((n * c_out) + co) * h_out * w_out + ho * w_out + wo] = acc;
}

// 3D NCDHW convolution. Weight: [C_out, C_in/groups, kD, kH, kW].
// One thread per output element; grid (w_out, h_out, n*c_out*d_out).

// The implicit-GEMM conv3d, with the index arithmetic taken out of the loop.
//
// `conv3d_gemm` below gets the arithmetic onto the tensor units, but pays six
// integer divisions per gathered element to turn a (position, tap) pair into
// an input offset — and kw/kh/kd are runtime uniforms, so the compiler cannot
// strength-reduce any of them. On a GPU with no integer divide that is not a
// rounding error.
//
// MLX's answer is a precomputed `inp_jump_c`, and this is the same trick: make
// the K-tile exactly one input channel wide, so a step through K is a step of
// one channel and nothing else. Then
//
//   * the tap (kz, ky, kx) a slot reads is fixed for the whole loop,
//   * so is the output position, so is the bounds test,
//   * and the gather collapses to `src[base + ci * D*H*W]` — one add.
//
// The same holds for the filter: `wt[co * K + tap + ci * ktap]`.
//
// The cost is padding: 3^3 is 27 taps in a 32-wide tile, so 5/32 of the MMA
// work multiplies zeros. Trading 16% of the tensor units for all of the
// integer unit is a good trade.
//
// Slot indexing is chosen so that within a simdgroup the lane walks
// consecutive output positions (contiguous input) for A and consecutive taps
// (contiguous filter) for B, so both gathers coalesce. Threadgroup rows are
// padded by one float to keep 32 lanes off the same bank.
//
// Requires groups == 1, which `encode_conv3d` checks; a filter of more than
// 32 taps runs in 32-tap chunks.
// Templated on the channel-tile width. A tile loads BM*K values of A and
// serves BN output channels with them, so total A traffic is
// `M * K * ceil(C_out / BN)` — doubling BN from 32 to 64 halves the reads for
// every 64-channel layer, and SynthStrip has eight of them. Threadgroup
// arrays come in as pointers because MSL only allows them at kernel scope.
//
// `T` is the tensors' storage type: float, or half for an f16 graph, where
// the input, filter, bias and output are all half, the tiles are staged as
// half and fed to the MMA as half matrices, and the accumulators stay float.
// `Cs` is the float output tile; the f32 kernel aliases it onto `As`.
// `TI` and `TW` are the input's and filter's storage when they differ from
// `T`: `uchar`, one f8 (e4m3) code a byte, decoded to `T` as it is gathered.
// Storage to arithmetic: float and half as they are; a byte is an f8 e4m3
// code (sign, 4 exponent bits biased 7, 3 mantissa bits). Moved into half's
// bit layout, exponent bias 15, that is the value / 2^8, subnormals
// included — so one shift, one or and one multiply. (e4m3's NaN, 0x7f,
// decodes to 480; f8 producers saturate rather than emit it.)
inline float rlx_decode(float v) { return v; }
inline half rlx_decode(half v) { return v; }
inline half rlx_decode(uchar b) {
    ushort bits = ushort((uint(b & 0x7fu) << 7) | (uint(b & 0x80u) << 8));
    return as_type<half>(bits) * half(256.0h);
}

template <typename T, uint BM_T, uint BN_T, uint PAD_T, typename TI = T, typename TW = T>
void conv3d_gemm_c_impl(
    device const TI* src,
    device const TW* wt,
    device T* dst,
    constant uint4& a, constant uint4& b, constant uint4& c,
    constant uint4& d, constant uint4& e, constant uint4& f,
    device const T* bias,       // per-output-channel; f.z says whether it is real
    constant float& leaky_alpha, // epilogue slope; f.w selects the epilogue
    device const TI* src2,      // second half of a channel-concatenated input
    constant uint& c_split,     // channels taken from `src`; == c_in when unfused
    constant uint4& up,         // [sc_d, sc_h, sc_w, _]; all 1 when `src` is not upsampled
    threadgroup T* As,
    threadgroup T* Bs,
    threadgroup float* Cs,
    uint2 tgid, uint sgid, uint slid
) {
    constexpr uint BM = BM_T, BK = 32u, NT = 128u;
    // One float of row padding keeps 32 lanes writing consecutive rows off the
    // same bank. It also costs 256 bytes of threadgroup memory, which is the
    // difference between 8448 and 8192 — potentially a whole extra resident
    // threadgroup. PAD_T = 0 trades the conflict-freedom for that.
    constexpr uint LDA = BK + PAD_T, LDB = BN_T + PAD_T, LDC = BN_T + PAD_T;
    constexpr uint SLOTS = (BM * BK) / NT;      // A elements per thread
    constexpr uint BSLOTS = (BK * BN_T) / NT;   // B elements per thread
    constexpr uint CSLOTS = (BM * BN_T) / NT;   // output elements per thread
    constexpr uint NACC = BN_T / 8u;            // 8-wide column blocks
    constexpr uint RB = BM / 32u;               // 8-row blocks per simdgroup
    // Slot p = tix + j*NT. Because BM divides NT, `p % BM` does not depend on
    // j, so every thread owns one row for the whole kernel and the output
    // position decodes exactly once — the property the whole design rests on.
    constexpr uint KK_STRIDE = NT / BM;

    uint nb = a.x; uint c_in = a.y; uint din = a.z; uint hin = a.w;
    uint win = b.x; uint c_out = b.y; uint d_out = b.z; uint h_out = b.w;
    uint w_out = c.x; uint kd = c.y; uint kh = c.z; uint kw = c.w;
    uint sd = d.x; uint sh = d.y; uint sw = d.z;
    uint pd = e.x; uint ph = e.y; uint pw = e.z; uint dd = e.w;
    uint dh = f.x; uint dw = f.y;

    uint ktap = kd * kh * kw;
    uint K = c_in * ktap;
    uint dhw = din * hin * win;
    uint M = nb * d_out * h_out * w_out;
    uint m0 = tgid.x * BM;
    uint n0 = tgid.y * BN_T;

    uint tix = sgid * 32u + slid;   // 0..127
    uint row = tix % BM;
    uint kk_base = tix / BM;
    uint m = m0 + row;
    bool m_ok = m < M;
    uint wo = 0, ho = 0, d_o = 0, nn = 0;
    if (m_ok) {
        uint t = m;
        wo = t % w_out; t /= w_out;
        ho = t % h_out; t /= h_out;
        d_o = t % d_out; nn = t / d_out;
    }
    // Two spatial offsets per slot, because the two concatenated sources need
    // not share a resolution. `src` may be a nearest-neighbour upscale of a
    // smaller tensor — the decoder's `upsample(x)` — in which case the voxel
    // this position reads is at `in/scale` in that tensor's own grid. Folding
    // that division in here means the upsampled volume is never built.
    uint scd = max(up.x, 1u), sch = max(up.y, 1u), scw = max(up.z, 1u);
    uint din_a = din / scd, hin_a = hin / sch, win_a = win / scw;
    uint dhw_a = din_a * hin_a * win_a;
    // Only the values that cannot be recomputed cheaply are kept per slot.
    // The tap index, and every B-slot quantity below, are affine in the slot
    // number — holding them in registers costs occupancy, which is what
    // decides this kernel.
    simdgroup_float8x8 acc[RB * NACC];
    for (uint j = 0; j < RB * NACC; ++j)
        acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // A filter of more than BK taps (5^3: 125) runs in chunks of BK taps,
    // each a full pass over the input channels into the same accumulators;
    // the slots' offsets are decoded once a chunk. One chunk below BK taps.
    for (uint t0 = 0; t0 < ktap; t0 += BK) {
    uint a_base[SLOTS]; uint a_base_a[SLOTS]; bool a_ok[SLOTS];
    for (uint j = 0; j < SLOTS; ++j) {
        uint tap = t0 + kk_base + KK_STRIDE * j;
        a_ok[j] = false;
        a_base[j] = 0u;
        a_base_a[j] = 0u;
        if (!m_ok || tap >= ktap) continue;
        uint kx = tap % kw; uint r = tap / kw;
        uint ky = r % kh;   uint kz = r / kh;
        int in_d = (int)(d_o * sd + kz * dd) - (int)pd;
        int in_h = (int)(ho * sh + ky * dh) - (int)ph;
        int in_w = (int)(wo * sw + kx * dw) - (int)pw;
        if (in_d < 0 || in_h < 0 || in_w < 0
            || in_d >= (int)din || in_h >= (int)hin || in_w >= (int)win) continue;
        a_ok[j] = true;
        // Spatial offset only. The channel and batch terms are added in the
        // loop, because with a concatenated input they differ per source.
        a_base[j] = ((uint)in_d * hin + (uint)in_h) * win + (uint)in_w;
        a_base_a[j] = (((uint)in_d / scd) * hin_a + ((uint)in_h / sch)) * win_a
                    + ((uint)in_w / scw);
    }
    // B is staged through threadgroup memory rather than read from device
    // memory in the MMA. `simdgroup_load` has a transpose flag and the filter
    // is already a [co][tap] matrix with row stride K, so the tile *can* be
    // loaded straight from `wt` with no staging at all — and that was measured
    // at 40 ms against 22 ms for the whole network. A transposed device load
    // walks eight columns that are K floats apart, so it touches eight distant
    // cache lines per 8x8 block; staging reads the same values contiguously
    // (stride 1 in tap) and pays one threadgroup round-trip for it.
    //
    // Removing the B staging is still worth 1.13x-1.26x on the large shapes
    // (measured by hoisting it out of the loop). Getting it needs the weights
    // pre-transposed to [ci][tap][co] so the direct load is contiguous in the
    // output channel — a one-time layout change at parameter upload, not
    // something the kernel can do for itself.
    // B slots: column = sgid + 4j, tap = slid — recomputed where used.
    bool b_tap_ok = t0 + slid < ktap;

    uint nblk = (min(ktap - t0, BK) + 7u) / 8u;

    // Software pipeline. The device loads for channel ci+1 depend on nothing
    // in the threadgroup, so they are issued before the MMAs for channel ci
    // and their latency is paid while the tensor units are busy.
    T a_reg[SLOTS], b_reg[BSLOTS];
    // A channel-concatenated input is read in place rather than materialised:
    // channels below `c_split` come from `src`, the rest from `src2`. The
    // branch is on the loop counter, so it is uniform across the threadgroup —
    // no divergence, and it costs one compare per input channel against a
    // whole extra pass to build the concatenated tensor. When there is no
    // concat the host sets `c_split = c_in` and `src2 = src`, and this reduces
    // to the plain form.
    uint base_a = nn * c_split * dhw_a;
    uint base_b = nn * (c_in - c_split) * dhw;
    for (uint j = 0; j < SLOTS; ++j) a_reg[j] = a_ok[j] ? T(rlx_decode(src[base_a + a_base_a[j]])) : T(0);
    for (uint j = 0; j < BSLOTS; ++j) {
        uint co = n0 + sgid + 4u * j;
        b_reg[j] = (b_tap_ok && co < c_out) ? T(rlx_decode(wt[co * K + t0 + slid])) : T(0);
    }

    for (uint ci = 0; ci < c_in; ++ci) {
        for (uint j = 0; j < SLOTS; ++j)
            As[row * LDA + (kk_base + KK_STRIDE * j)] = a_reg[j];
        for (uint j = 0; j < BSLOTS; ++j)
            Bs[slid * LDB + (sgid + 4u * j)] = b_reg[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ci + 1u < c_in) {
            uint nci = ci + 1u;
            uint woff = nci * ktap;
            if (nci < c_split) {
                uint soff = base_a + nci * dhw_a;
                for (uint j = 0; j < SLOTS; ++j)
                    a_reg[j] = a_ok[j] ? T(rlx_decode(src[a_base_a[j] + soff])) : T(0);
            } else {
                uint soff = base_b + (nci - c_split) * dhw;
                for (uint j = 0; j < SLOTS; ++j)
                    a_reg[j] = a_ok[j] ? T(rlx_decode(src2[a_base[j] + soff])) : T(0);
            }
            for (uint j = 0; j < BSLOTS; ++j) {
                uint co = n0 + sgid + 4u * j;
                b_reg[j] = (b_tap_ok && co < c_out) ? T(rlx_decode(wt[co * K + t0 + slid + woff])) : T(0);
            }
        }

        // Each B tile is loaded once and multiplied against every row-block
        // this simdgroup owns, so widening BM raises MMA work per staged
        // element without touching the B staging at all. The staging — gather,
        // threadgroup write, two barriers — is what bounds this kernel:
        // measured, its runtime is flat from 1 tap to 32.
        for (uint kb = 0; kb < nblk; ++kb) {
            simdgroup_matrix<T, 8, 8> bv;
            for (uint j = 0; j < NACC; ++j) {
                simdgroup_load(bv, Bs + kb * 8u * LDB + j * 8u, LDB);
                for (uint r = 0; r < RB; ++r) {
                    simdgroup_matrix<T, 8, 8> av;
                    simdgroup_load(av, As + (sgid * RB + r) * 8u * LDA + kb * 8u, LDA);
                    simdgroup_multiply_accumulate(acc[r * NACC + j], av, bv,
                                                  acc[r * NACC + j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    }

    // Bs is dead once the last MMA has run, and it is the larger of the two
    // staging buffers, so the output tile lands there rather than claiming a
    // third allocation.
    // As is dead once the last MMA has run and is the buffer sized BM x 33,
    // which is exactly what the BM x BN output tile needs.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < RB; ++r)
        for (uint j = 0; j < NACC; ++j)
            simdgroup_store(acc[r * NACC + j],
                            Cs + ((sgid * RB + r) * 8u) * LDC + j * 8u, LDC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scatter back into [N, C_out, D, H, W]; the lane walks output positions,
    // so the stores coalesce too.
    for (uint j = 0; j < CSLOTS; ++j) {
        uint col = kk_base + KK_STRIDE * j;
        uint co = n0 + col;
        if (!m_ok || co >= c_out) continue;
        // The bias epilogue is free here: the accumulator is already in
        // registers, so folding it in costs one add per output element and
        // saves a whole separate pass over the tensor.
        float v = Cs[row * LDC + col];
        if (f.z) v += float(bias[co]);
        // LeakyReLU in the store. `max(v, alpha*v)` is exactly LeakyReLU for
        // any alpha < 1, and here it is two instructions on a value already in
        // a register — against two more full passes over the tensor if the
        // activation is left as its own Mul and Max nodes.
        if (f.w == 1u) v = max(v, leaky_alpha * v);
        dst[(((nn * c_out + co) * d_out + d_o) * h_out + ho) * w_out + wo] = T(v);
    }
}

// Only 32x32 is instantiated, and both dimensions have been tried wider.
//
//   BN=64 — halves A traffic for 64-channel layers: 0.90x (slower).
//   BM=64 — doubles MMA work per staged B element: 0.90x / 0.95x / 1.06x /
//           0.87x per-op, and 0.78x on the whole network.
//
// Both are interleaved, same-process measurements. The pattern is occupancy:
// this kernel already uses 8.4 KiB of threadgroup memory, three threadgroups
// resident per core on an M4 Pro's 32 KiB, and either widening pushes that to
// two. The template keeps both knobs visible so the results are not
// re-discovered by hand.
//
// Written out rather than macro-generated: the MSL audit test scans this
// source for `kernel void <name>(`, and a macro body declares one literally
// named `NAME`.
kernel void conv3d_gemm_c(
    device const float* src [[buffer(0)]],
    device const float* wt  [[buffer(1)]],
    device float* dst       [[buffer(2)]],
    constant uint4& a       [[buffer(3)]],
    constant uint4& b       [[buffer(4)]],
    constant uint4& c       [[buffer(5)]],
    constant uint4& d       [[buffer(6)]],
    constant uint4& e       [[buffer(7)]],
    constant uint4& f       [[buffer(8)]],
    device const float* bias [[buffer(9)]],
    constant float& leaky_alpha [[buffer(10)]],
    device const float* src2 [[buffer(11)]],
    constant uint& c_split [[buffer(12)]],
    constant uint4& up [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  slid [[thread_index_in_simdgroup]]
) {
    threadgroup float As[32u * 33u];
    threadgroup float Bs[32u * 33u];
    conv3d_gemm_c_impl<float, 32u, 32u, 1u>(src, wt, dst, a, b, c, d, e, f, bias, leaky_alpha,
                                            src2, c_split, up, As, Bs, As, tgid, sgid, slid);
}

// `conv3d_gemm_c` over half tensors, with 64-position tiles. At f32 the
// wider tile lost to occupancy (see above); half tiles bring it back to the
// f32 32x32 kernel's 8.4 KiB, the float output tile holding both staging
// tiles. Measured against 32-position half tiles: SegResNet 128^3, 312 ->
// 292 ms GPU.
kernel void conv3d_gemm_c_h(
    device const half* src [[buffer(0)]],
    device const half* wt  [[buffer(1)]],
    device half* dst       [[buffer(2)]],
    constant uint4& a       [[buffer(3)]],
    constant uint4& b       [[buffer(4)]],
    constant uint4& c       [[buffer(5)]],
    constant uint4& d       [[buffer(6)]],
    constant uint4& e       [[buffer(7)]],
    constant uint4& f       [[buffer(8)]],
    device const half* bias [[buffer(9)]],
    constant float& leaky_alpha [[buffer(10)]],
    device const half* src2 [[buffer(11)]],
    constant uint& c_split [[buffer(12)]],
    constant uint4& up [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  slid [[thread_index_in_simdgroup]]
) {
    threadgroup float Cs[64u * 33u];
    threadgroup half* As = reinterpret_cast<threadgroup half*>(Cs);
    conv3d_gemm_c_impl<half, 64u, 32u, 1u>(src, wt, dst, a, b, c, d, e, f, bias, leaky_alpha,
                                           src2, c_split, up, As, As + 64u * 33u, Cs,
                                           tgid, sgid, slid);
}


// A conv3d that never builds its im2col matrix.
//
// After MLX's `implicit_gemm_conv_3d`. A convolution is a matrix multiply
// wearing a disguise: with
//
//     M = N * D_out * H_out * W_out   one row per output position
//     N = C_out                       one column per output channel
//     K = C_in * kd * kh * kw         one entry per tap
//
// the output is A x B, where A[m, k] is the input voxel that tap k reads for
// output position m, and B[k, n] is the filter. im2col materialises A, which
// for a 3^3 kernel is 27x the input — that is why `Conv::Im2col` upstream has
// to be size-gated, and why it loses on the big early layers. Here A is never
// built: each tile gathers its own 32x16 patch straight from the input, so the
// multiply gets GEMM's arithmetic intensity with none of GEMM's memory.
//
// That intensity is the whole point. The naive `conv3d` below reads every
// input voxel once per output channel and does one scalar FMA per two loads.
// This reads each voxel once per 32-channel tile and runs the arithmetic on
// the tensor units as 8x8 simdgroup matrices: 16 MACs per float loaded, a
// factor of ~32.
//
// Restricted to groups == 1 and kernels whose K fits the addressing below;
// `encode_conv3d` sends everything else to the naive kernel.
//
// Tile: 32 positions x 32 channels, 16 taps per pass, 128 threads
// (4 simdgroups, one per 8 rows, each holding 4 column accumulators).
template <typename T>
void conv3d_gemm_impl(
    device const T* src,
    device const T* wt,
    device T* dst,
    constant uint4& a,  // [N, C_in, D, H]
    constant uint4& b,  // [W, C_out, D_out, H_out]
    constant uint4& c,  // [W_out, kd, kh, kw]
    constant uint4& d,  // [sd, sh, sw, groups]
    constant uint4& e,  // [pd, ph, pw, dd]
    constant uint4& f,  // [dh, dw, has_bias, act]
    device const T* bias,  // per-channel; f.z = present
    constant float& leaky_alpha, // epilogue slope; f.w selects
    device const T* src2, // second half of a concat input
    constant uint& c_split, // channels from `src`; == c_in if none
    constant uint4& up, // [sc_d, sc_h, sc_w, _]; 1 = not upsampled
    uint2 tgid,
    uint  sgid,
    uint  slid,
    threadgroup T* As,
    threadgroup T* Bs,
    threadgroup float* Cs
) {
    constexpr uint BM = 32u, BN = 32u, BK = 16u, NT = 128u;

    uint nb = a.x; uint c_in = a.y; uint din = a.z; uint hin = a.w;
    uint win = b.x; uint c_out = b.y; uint d_out = b.z; uint h_out = b.w;
    uint w_out = c.x; uint kd = c.y; uint kh = c.z; uint kw = c.w;
    uint sd = d.x; uint sh = d.y; uint sw = d.z;
    uint pd = e.x; uint ph = e.y; uint pw = e.z; uint dd = e.w;
    uint dh = f.x; uint dw = f.y;

    uint K = c_in * kd * kh * kw;
    uint M = nb * d_out * h_out * w_out;
    uint m0 = tgid.x * BM;
    uint n0 = tgid.y * BN;
    uint tix = sgid * 32u + slid;  // 0..127


    simdgroup_float8x8 acc[4];
    for (uint j = 0; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < K; k0 += BK) {
        // A, gathered. Indexed so that consecutive threads walk consecutive
        // output positions, which for a stride-1 conv is contiguous in the
        // input — the gather reads coalesce even though it is a gather.
        for (uint p = tix; p < BM * BK; p += NT) {
            uint kk = p / BM;
            uint row = p - kk * BM;
            uint m = m0 + row;
            uint k = k0 + kk;
            T v = T(0);
            if (m < M && k < K) {
                uint wo = m % w_out; uint t = m / w_out;
                uint ho = t % h_out; t /= h_out;
                uint d_o = t % d_out; uint nn = t / d_out;
                uint kx = k % kw; uint r = k / kw;
                uint ky = r % kh; r /= kh;
                uint kz = r % kd; uint ci = r / kd;
                int in_d = (int)(d_o * sd + kz * dd) - (int)pd;
                int in_h = (int)(ho * sh + ky * dh) - (int)ph;
                int in_w = (int)(wo * sw + kx * dw) - (int)pw;
                if (in_d >= 0 && in_h >= 0 && in_w >= 0
                    && in_d < (int)din && in_h < (int)hin && in_w < (int)win) {
                    // Concatenated (and possibly upsampled) input read in
                    // place — see conv3d_gemm_c.
                    uint dhw = din * hin * win;
                    uint sp = ((uint)in_d * hin + (uint)in_h) * win + (uint)in_w;
                    uint scd = max(up.x, 1u), sch = max(up.y, 1u), scw = max(up.z, 1u);
                    uint da = din / scd, ha = hin / sch, wa = win / scw;
                    uint spa = (((uint)in_d / scd) * ha + ((uint)in_h / sch)) * wa
                             + ((uint)in_w / scw);
                    v = (ci < c_split)
                        ? src[(nn * c_split + ci) * (da * ha * wa) + spa]
                        : src2[(nn * (c_in - c_split) + (ci - c_split)) * dhw + sp];
                }
            }
            As[row * BK + kk] = v;
        }
        // B, straight out of the filter. Consecutive threads walk consecutive
        // taps, which is how the filter is laid out.
        for (uint p = tix; p < BK * BN; p += NT) {
            uint col = p / BK;
            uint kk = p - col * BK;
            uint k = k0 + kk;
            uint co = n0 + col;
            Bs[kk * BN + col] = (co < c_out && k < K) ? wt[co * K + k] : T(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0; kb < BK / 8u; ++kb) {
            simdgroup_matrix<T, 8, 8> av, bv;
            simdgroup_load(av, As + sgid * 8u * BK + kb * 8u, BK);
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_load(bv, Bs + kb * 8u * BN + j * 8u, BN);
                simdgroup_multiply_accumulate(acc[j], av, bv, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint j = 0; j < 4u; ++j)
        simdgroup_store(acc[j], Cs + (sgid * 8u) * BN + j * 8u, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scatter back into [N, C_out, D, H, W]. Consecutive threads take
    // consecutive positions again, so the stores coalesce too.
    for (uint p = tix; p < BM * BN; p += NT) {
        uint col = p / BM;
        uint row = p - col * BM;
        uint m = m0 + row;
        uint co = n0 + col;
        if (m >= M || co >= c_out) continue;
        uint wo = m % w_out; uint t = m / w_out;
        uint ho = t % h_out; t /= h_out;
        uint d_o = t % d_out; uint nn = t / d_out;
        float v = Cs[row * BN + col];
        if (f.z) v += float(bias[co]);
        if (f.w == 1u) v = max(v, leaky_alpha * v);
        dst[(((nn * c_out + co) * d_out + d_o) * h_out + ho) * w_out + wo] = T(v);
    }
}

kernel void conv3d_gemm(
    device const float* src    [[buffer(0)]],
    device const float* wt     [[buffer(1)]],
    device float* dst          [[buffer(2)]],
    constant uint4& a          [[buffer(3)]],  // [N, C_in, D, H]
    constant uint4& b          [[buffer(4)]],  // [W, C_out, D_out, H_out]
    constant uint4& c          [[buffer(5)]],  // [W_out, kd, kh, kw]
    constant uint4& d          [[buffer(6)]],  // [sd, sh, sw, groups]
    constant uint4& e          [[buffer(7)]],  // [pd, ph, pw, dd]
    constant uint4& f          [[buffer(8)]],  // [dh, dw, has_bias, act]
    device const float* bias   [[buffer(9)]],  // per-channel; f.z = present
    constant float& leaky_alpha [[buffer(10)]], // epilogue slope; f.w selects
    device const float* src2   [[buffer(11)]], // second half of a concat input
    constant uint& c_split     [[buffer(12)]], // channels from `src`; == c_in if none
    constant uint4& up         [[buffer(13)]], // [sc_d, sc_h, sc_w, _]; 1 = not upsampled
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  slid [[thread_index_in_simdgroup]]
) {
    threadgroup float As[32u * 16u];
    threadgroup float Bs[16u * 32u];
    threadgroup float Cs[32u * 32u];
    conv3d_gemm_impl<float>(src, wt, dst, a, b, c, d, e, f, bias, leaky_alpha, src2, c_split, up, tgid, sgid, slid, As, Bs, Cs);
}

// `conv3d_gemm` over half tensors; accumulates in float.
kernel void conv3d_gemm_h(
    device const half* src    [[buffer(0)]],
    device const half* wt     [[buffer(1)]],
    device half* dst          [[buffer(2)]],
    constant uint4& a          [[buffer(3)]],  // [N, C_in, D, H]
    constant uint4& b          [[buffer(4)]],  // [W, C_out, D_out, H_out]
    constant uint4& c          [[buffer(5)]],  // [W_out, kd, kh, kw]
    constant uint4& d          [[buffer(6)]],  // [sd, sh, sw, groups]
    constant uint4& e          [[buffer(7)]],  // [pd, ph, pw, dd]
    constant uint4& f          [[buffer(8)]],  // [dh, dw, has_bias, act]
    device const half* bias   [[buffer(9)]],  // per-channel; f.z = present
    constant float& leaky_alpha [[buffer(10)]], // epilogue slope; f.w selects
    device const half* src2   [[buffer(11)]], // second half of a concat input
    constant uint& c_split     [[buffer(12)]], // channels from `src`; == c_in if none
    constant uint4& up         [[buffer(13)]], // [sc_d, sc_h, sc_w, _]; 1 = not upsampled
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  slid [[thread_index_in_simdgroup]]
) {
    threadgroup half As[32u * 16u];
    threadgroup half Bs[16u * 32u];
    threadgroup float Cs[32u * 32u];
    conv3d_gemm_impl<half>(src, wt, dst, a, b, c, d, e, f, bias, leaky_alpha, src2, c_split, up, tgid, sgid, slid, As, Bs, Cs);
}

// The scalar conv3d: one thread, one output element, a walk over every tap.
//
// Correct for every shape, and the reference the GEMM kernels above are
// tested against. It still runs for the cases they decline — grouped
// convolution, and tiles too small to be worth filling.
template <typename T>
void conv3d_impl(
    device const T* src,
    device const T* wt,
    device T* dst,
    constant uint4& a,  // [N, C_in, D, H]
    constant uint4& b,  // [W, C_out, D_out, H_out]
    constant uint4& c,  // [W_out, kd, kh, kw]
    constant uint4& d,  // [sd, sh, sw, groups]
    constant uint4& e,  // [pd, ph, pw, dd]
    constant uint4& f,  // [dh, dw, has_bias, act]
    device const T* bias,  // per-channel; f.z = present
    constant float& leaky_alpha, // epilogue slope; f.w selects
    device const T* src2, // second half of a concat input
    constant uint& c_split, // channels from `src`; == c_in if none
    constant uint4& up, // [sc_d, sc_h, sc_w, _]; 1 = not upsampled
    uint3 gid
) {
    uint n = a.x; uint c_in = a.y; uint din = a.z; uint hin = a.w;
    uint win = b.x; uint c_out = b.y; uint d_out = b.z; uint h_out = b.w;
    uint w_out = c.x; uint kd = c.y; uint kh = c.z; uint kw = c.w;
    uint sd = d.x; uint sh = d.y; uint sw = d.z; uint groups = d.w;
    uint pd = e.x; uint ph = e.y; uint pw = e.z; uint dd = e.w;
    uint dh = f.x; uint dw = f.y;

    uint wo = gid.x;
    uint ho = gid.y;
    uint ndco = gid.z;
    if (wo >= w_out || ho >= h_out || ndco >= n * c_out * d_out) return;
    uint d_o = ndco % d_out;
    uint nco = ndco / d_out;
    uint nn = nco / c_out;
    uint co = nco % c_out;

    uint c_in_per_g = c_in / groups;
    uint c_out_per_g = c_out / groups;
    uint g = co / c_out_per_g;
    uint ci_start = g * c_in_per_g;

    float acc = 0.0f;
    for (uint ci_off = 0; ci_off < c_in_per_g; ++ci_off) {
        uint ci = ci_start + ci_off;
        for (uint kz = 0; kz < kd; ++kz) {
            for (uint ky = 0; ky < kh; ++ky) {
                for (uint kx = 0; kx < kw; ++kx) {
                    int in_d = (int)(d_o * sd + kz * dd) - (int)pd;
                    int in_h = (int)(ho * sh + ky * dh) - (int)ph;
                    int in_w = (int)(wo * sw + kx * dw) - (int)pw;
                    if (in_d < 0 || in_h < 0 || in_w < 0
                        || in_d >= (int)din || in_h >= (int)hin || in_w >= (int)win) {
                        continue;
                    }
                    // Concatenated (and possibly upsampled) input read in
                    // place — see conv3d_gemm_c.
                    uint dhw = din * hin * win;
                    uint sp = ((uint)in_d * hin + (uint)in_h) * win + (uint)in_w;
                    uint scd = max(up.x, 1u), sch = max(up.y, 1u), scw = max(up.z, 1u);
                    uint da = din / scd, ha = hin / sch, wa = win / scw;
                    uint spa = (((uint)in_d / scd) * ha + ((uint)in_h / sch)) * wa
                             + ((uint)in_w / scw);
                    float sv = (ci < c_split)
                        ? src[(nn * c_split + ci) * (da * ha * wa) + spa]
                        : src2[(nn * (c_in - c_split) + (ci - c_split)) * dhw + sp];
                    uint w_idx = (((co * c_in_per_g + ci_off) * kd + kz) * kh + ky) * kw + kx;
                    acc += sv * wt[w_idx];
                }
            }
        }
    }
    if (f.z) acc += float(bias[co]);
    if (f.w == 1u) acc = max(acc, leaky_alpha * acc);
    dst[(((nn * c_out + co) * d_out + d_o) * h_out + ho) * w_out + wo] = T(acc);
}

kernel void conv3d(
    device const float* src    [[buffer(0)]],
    device const float* wt     [[buffer(1)]],
    device float* dst          [[buffer(2)]],
    constant uint4& a          [[buffer(3)]],  // [N, C_in, D, H]
    constant uint4& b          [[buffer(4)]],  // [W, C_out, D_out, H_out]
    constant uint4& c          [[buffer(5)]],  // [W_out, kd, kh, kw]
    constant uint4& d          [[buffer(6)]],  // [sd, sh, sw, groups]
    constant uint4& e          [[buffer(7)]],  // [pd, ph, pw, dd]
    constant uint4& f          [[buffer(8)]],  // [dh, dw, has_bias, act]
    device const float* bias   [[buffer(9)]],  // per-channel; f.z = present
    constant float& leaky_alpha [[buffer(10)]], // epilogue slope; f.w selects
    device const float* src2   [[buffer(11)]], // second half of a concat input
    constant uint& c_split     [[buffer(12)]], // channels from `src`; == c_in if none
    constant uint4& up         [[buffer(13)]], // [sc_d, sc_h, sc_w, _]; 1 = not upsampled
    uint3 gid [[thread_position_in_grid]]
) {
    conv3d_impl<float>(src, wt, dst, a, b, c, d, e, f, bias, leaky_alpha, src2, c_split, up, gid);
}

// `conv3d` over half tensors; accumulates in float.
kernel void conv3d_h(
    device const half* src    [[buffer(0)]],
    device const half* wt     [[buffer(1)]],
    device half* dst          [[buffer(2)]],
    constant uint4& a          [[buffer(3)]],  // [N, C_in, D, H]
    constant uint4& b          [[buffer(4)]],  // [W, C_out, D_out, H_out]
    constant uint4& c          [[buffer(5)]],  // [W_out, kd, kh, kw]
    constant uint4& d          [[buffer(6)]],  // [sd, sh, sw, groups]
    constant uint4& e          [[buffer(7)]],  // [pd, ph, pw, dd]
    constant uint4& f          [[buffer(8)]],  // [dh, dw, has_bias, act]
    device const half* bias   [[buffer(9)]],  // per-channel; f.z = present
    constant float& leaky_alpha [[buffer(10)]], // epilogue slope; f.w selects
    device const half* src2   [[buffer(11)]], // second half of a concat input
    constant uint& c_split     [[buffer(12)]], // channels from `src`; == c_in if none
    constant uint4& up         [[buffer(13)]], // [sc_d, sc_h, sc_w, _]; 1 = not upsampled
    uint3 gid [[thread_position_in_grid]]
) {
    conv3d_impl<half>(src, wt, dst, a, b, c, d, e, f, bias, leaky_alpha, src2, c_split, up, gid);
}

// 3D NCDHW transposed conv (output-centric gather).
// Weight: [C_in, C_out/groups, kD, kH, kW] (PyTorch ConvTranspose3d).
// `T` is the storage type; accumulation is float.
template <typename T>
void conv_transpose3d_impl(
    device const T* src,
    device const T* wt,
    device T* dst,
    constant uint4& a,  // [N, C_in, D, H]
    constant uint4& b,  // [W, C_out, D_out, H_out]
    constant uint4& c,  // [W_out, kd, kh, kw]
    constant uint4& d,  // [sd, sh, sw, groups]
    constant uint4& e,  // [pd, ph, pw, dd]
    constant uint4& f,  // [dh, dw, has_bias, act]
    uint3 gid
) {
    uint n = a.x; uint c_in = a.y; uint din = a.z; uint hin = a.w;
    uint win = b.x; uint c_out = b.y; uint d_out = b.z; uint h_out = b.w;
    uint w_out = c.x; uint kd = c.y; uint kh = c.z; uint kw = c.w;
    uint sd = d.x; uint sh = d.y; uint sw = d.z; uint groups = d.w;
    uint pd = e.x; uint ph = e.y; uint pw = e.z; uint dd = e.w;
    uint dh = f.x; uint dw = f.y;

    uint wo = gid.x;
    uint ho = gid.y;
    uint ndco = gid.z;
    if (wo >= w_out || ho >= h_out || ndco >= n * c_out * d_out) return;
    uint d_o = ndco % d_out;
    uint nco = ndco / d_out;
    uint nn = nco / c_out;
    uint co = nco % c_out;

    uint c_in_per_g = c_in / groups;
    uint c_out_per_g = c_out / groups;
    uint g = co / c_out_per_g;
    uint oc_off = co % c_out_per_g;
    uint ci_start = g * c_in_per_g;

    float acc = 0.0f;
    for (uint kz = 0; kz < kd; ++kz) {
        int num_d = (int)d_o + (int)pd - (int)(kz * dd);
        if (num_d < 0 || (num_d % (int)sd) != 0) continue;
        uint id = (uint)(num_d / (int)sd);
        if (id >= din) continue;
        for (uint ky = 0; ky < kh; ++ky) {
            int num_h = (int)ho + (int)ph - (int)(ky * dh);
            if (num_h < 0 || (num_h % (int)sh) != 0) continue;
            uint ih = (uint)(num_h / (int)sh);
            if (ih >= hin) continue;
            for (uint kx = 0; kx < kw; ++kx) {
                int num_w = (int)wo + (int)pw - (int)(kx * dw);
                if (num_w < 0 || (num_w % (int)sw) != 0) continue;
                uint iw = (uint)(num_w / (int)sw);
                if (iw >= win) continue;
                for (uint ci_off = 0; ci_off < c_in_per_g; ++ci_off) {
                    uint ci = ci_start + ci_off;
                    uint in_idx = (((nn * c_in + ci) * din + id) * hin + ih) * win + iw;
                    uint w_idx = (((ci * c_out_per_g + oc_off) * kd + kz) * kh + ky) * kw + kx;
                    acc += float(src[in_idx]) * float(wt[w_idx]);
                }
            }
        }
    }
    dst[(((nn * c_out + co) * d_out + d_o) * h_out + ho) * w_out + wo] = T(acc);
}

kernel void conv_transpose3d(
    device const float* src    [[buffer(0)]],
    device const float* wt     [[buffer(1)]],
    device float* dst          [[buffer(2)]],
    constant uint4& a          [[buffer(3)]],  // [N, C_in, D, H]
    constant uint4& b          [[buffer(4)]],  // [W, C_out, D_out, H_out]
    constant uint4& c          [[buffer(5)]],  // [W_out, kd, kh, kw]
    constant uint4& d          [[buffer(6)]],  // [sd, sh, sw, groups]
    constant uint4& e          [[buffer(7)]],  // [pd, ph, pw, dd]
    constant uint4& f          [[buffer(8)]],  // [dh, dw, has_bias, act]
    uint3 gid [[thread_position_in_grid]]
) {
    conv_transpose3d_impl<float>(src, wt, dst, a, b, c, d, e, f, gid);
}

// `conv_transpose3d` over half tensors.
kernel void conv_transpose3d_h(
    device const half* src    [[buffer(0)]],
    device const half* wt     [[buffer(1)]],
    device half* dst          [[buffer(2)]],
    constant uint4& a          [[buffer(3)]],  // [N, C_in, D, H]
    constant uint4& b          [[buffer(4)]],  // [W, C_out, D_out, H_out]
    constant uint4& c          [[buffer(5)]],  // [W_out, kd, kh, kw]
    constant uint4& d          [[buffer(6)]],  // [sd, sh, sw, groups]
    constant uint4& e          [[buffer(7)]],  // [pd, ph, pw, dd]
    constant uint4& f          [[buffer(8)]],  // [dh, dw, has_bias, act]
    uint3 gid [[thread_position_in_grid]]
) {
    conv_transpose3d_impl<half>(src, wt, dst, a, b, c, d, e, f, gid);
}

// The transposed conv UNETR-style decoders use, kernel 2 = stride 2, no
// padding, ungrouped, as the matrix multiply it is. Each output voxel reads
// one input voxel, so with
//
//     M = N * D * H * W   input positions      K = C_in
//     cols = C_out * 8    (channel, tap) pairs
//
// the output is A x B with A[m, ci] the input and B[ci, col] the filter
// exactly as stored ([C_in, C_out, 2, 2, 2] is [C_in, cols] row-major), then
// scattered into each position's 2x2x2 block. The gather kernel above does
// the same products but walks every tap with a divisibility test, one scalar
// FMA per two loads; here they run as 8x8 simdgroup matrices.
//
// Tile: 32 positions x 32 columns, 16 channels a pass, 128 threads (4
// simdgroups, one per 8 rows, 4 column accumulators each). `T` is the
// storage type; accumulation is float.
template <typename T>
void conv_transpose3d_k2s2_impl(
    device const T* src, device const T* wt, device T* dst,
    constant uint4& a, constant uint4& b,
    uint2 tgid, uint sgid, uint slid,
    threadgroup T* As, threadgroup T* Bs, threadgroup float* Cs
) {
    constexpr uint BM = 32u, BN = 32u, BK = 16u, NT = 128u;
    uint nb = a.x, c_in = a.y, din = a.z, hin = a.w, win = b.x, c_out = b.y;
    uint dhw = din * hin * win;
    uint M = nb * dhw, COLS = c_out * 8u;
    uint m0 = tgid.x * BM, n0 = tgid.y * BN;
    uint tix = sgid * 32u + slid;
    simdgroup_float8x8 acc[4];
    for (uint j = 0; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < c_in; k0 += BK) {
        // A: consecutive threads take consecutive positions, contiguous in
        // NCDHW for one channel.
        for (uint p = tix; p < BM * BK; p += NT) {
            uint kk = p / BM, row = p % BM;
            uint m = m0 + row, ci = k0 + kk;
            T v = T(0);
            if (m < M && ci < c_in) {
                uint nn = m / dhw, sp = m % dhw;
                v = src[(nn * c_in + ci) * dhw + sp];
            }
            As[row * BK + kk] = v;
        }
        // B: consecutive threads take consecutive columns of a filter row.
        for (uint p = tix; p < BK * BN; p += NT) {
            uint kk = p / BN, col = p % BN;
            uint ci = k0 + kk, cc = n0 + col;
            Bs[kk * BN + col] = (ci < c_in && cc < COLS) ? wt[ci * COLS + cc] : T(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kb = 0; kb < BK / 8u; ++kb) {
            simdgroup_matrix<T, 8, 8> av, bv;
            simdgroup_load(av, As + sgid * 8u * BK + kb * 8u, BK);
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_load(bv, Bs + kb * 8u * BN + j * 8u, BN);
                simdgroup_multiply_accumulate(acc[j], av, bv, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < 4u; ++j)
        simdgroup_store(acc[j], Cs + (sgid * 8u) * BN + j * 8u, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Scatter: column (co, tz, ty, tx) of position (n, z, y, x) lands at
    // (n, co, 2z + tz, 2y + ty, 2x + tx).
    uint h_out = 2u * hin, w_out = 2u * win, d_out = 2u * din;
    for (uint p = tix; p < BM * BN; p += NT) {
        uint col = p / BM, row = p % BM;
        uint m = m0 + row, cc = n0 + col;
        if (m >= M || cc >= COLS) continue;
        uint nn = m / dhw, sp = m % dhw;
        uint x = sp % win, t = sp / win, y = t % hin, z = t / hin;
        uint co = cc / 8u, tap = cc % 8u;
        uint tz = tap / 4u, ty = (tap / 2u) % 2u, tx = tap % 2u;
        dst[(((nn * c_out + co) * d_out + 2u * z + tz) * h_out + 2u * y + ty) * w_out + 2u * x + tx]
            = T(Cs[row * BN + col]);
    }
}

#define RLX_CT3_K2S2_ARGS(T) \
    device const T* src [[buffer(0)]], device const T* wt [[buffer(1)]], \
    device T* dst [[buffer(2)]], constant uint4& a [[buffer(3)]], \
    constant uint4& b [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], \
    uint sgid [[simdgroup_index_in_threadgroup]], uint slid [[thread_index_in_simdgroup]]

kernel void conv_transpose3d_k2s2(RLX_CT3_K2S2_ARGS(float)) {
    threadgroup float As[32u * 16u];
    threadgroup float Bs[16u * 32u];
    threadgroup float Cs[32u * 32u];
    conv_transpose3d_k2s2_impl<float>(src, wt, dst, a, b, tgid, sgid, slid, As, Bs, Cs);
}

kernel void conv_transpose3d_k2s2_h(RLX_CT3_K2S2_ARGS(half)) {
    threadgroup half As[32u * 16u];
    threadgroup half Bs[16u * 32u];
    threadgroup float Cs[32u * 32u];
    conv_transpose3d_k2s2_impl<half>(src, wt, dst, a, b, tgid, sgid, slid, As, Bs, Cs);
}

// NCHW group norm, split across the GPU. One threadgroup per (batch, group)
// left SegResNet's 8 groups to 8 threadgroups and the norm a third of the
// network's time (118 of 351 ms at 128^3; 15 ms split). A group is cut into
// `GN_CHUNK`-element chunks:
//
//   group_norm_stats   one threadgroup a chunk: the chunk's mean, then its
//                      centred sum of squares. Two passes because the single
//                      pass E[x^2] - mean^2 cancels on data with a DC offset
//                      (7e-4 relative error over a 96^3 group at offset 50),
//                      and chunks because one float running sum over a whole
//                      group drifts (SegResNet's 96^3 logits moved 1e-4);
//   group_norm_apply   one threadgroup a chunk again: merges the group's
//                      chunk statistics (Chan et al.'s pairwise update, stable
//                      for any number of chunks), normalises its chunk,
//                      applies gamma and beta, then the activation the graph
//                      had after the norm — `act` 0 none, 1 ReLU, 2 LeakyReLU
//                      (`alpha`), 3 SiLU — saving that activation's own pass.
//
// `stats` holds (mean, M2) per (batch, group, chunk), in a slice of the
// arena tail this node owns.
constant uint GN_CHUNK = 8192u;

template <typename T>
void group_norm_stats_impl(
    device const T* src, device float* stats,
    constant uint4& nchw, constant uint& num_groups,
    uint2 tg, uint tid, uint tsize, threadgroup float* partial
) {
    uint c = nchw.y, plane = nchw.z * nchw.w;
    uint cpg = c / num_groups, count = cpg * plane;
    uint chunks = (count + GN_CHUNK - 1u) / GN_CHUNK;
    uint ng = tg.y, k = tg.x;
    if (k >= chunks) return;
    uint n = ng / num_groups, g = ng % num_groups;
    uint base = (n * c + g * cpg) * plane;
    uint start = k * GN_CHUNK, end = min(count, start + GN_CHUNK);
    float s = 0.0f;
    for (uint i = start + tid; i < end; i += tsize) s += float(src[base + i]);
    partial[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tsize / 2; st > 0; st /= 2) {
        if (tid < st) partial[tid] += partial[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = partial[0] / float(end - start);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q = 0.0f;
    for (uint i = start + tid; i < end; i += tsize) {
        float d = float(src[base + i]) - mean;
        q += d * d;
    }
    partial[tid] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tsize / 2; st > 0; st /= 2) {
        if (tid < st) partial[tid] += partial[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        stats[(ng * chunks + k) * 2u] = mean;
        stats[(ng * chunks + k) * 2u + 1u] = partial[0];
    }
}

// Merge (nb, mb, qb) into (na, ma, qa): count, mean, centred sum of squares.
inline void gn_merge(thread float& na, thread float& ma, thread float& qa,
                     float nb, float mb, float qb) {
    if (nb == 0.0f) return;
    float nt = na + nb, d = mb - ma;
    ma += d * (nb / nt);
    qa += qb + d * d * (na * nb / nt);
    na = nt;
}

template <typename T>
void group_norm_apply_impl(
    device const T* src, device const T* gamma, device const T* beta, device T* dst,
    device const float* stats, constant uint4& nchw, constant uint& num_groups,
    constant float& eps, constant uint& act, constant float& alpha,
    uint2 tg, uint tid, uint tsize, threadgroup float* sm
) {
    uint c = nchw.y, plane = nchw.z * nchw.w;
    uint cpg = c / num_groups, count = cpg * plane;
    uint chunks = (count + GN_CHUNK - 1u) / GN_CHUNK;
    uint ng = tg.y, k = tg.x;
    if (k >= chunks) return;
    uint n = ng / num_groups, g = ng % num_groups;
    // The group's statistics, from its chunks: each thread folds a strided
    // share, then a tree merges the threads'.
    float na = 0.0f, ma = 0.0f, qa = 0.0f;
    for (uint j = tid; j < chunks; j += tsize) {
        float nb = float(min(count - j * GN_CHUNK, GN_CHUNK));
        gn_merge(na, ma, qa, nb, stats[(ng * chunks + j) * 2u], stats[(ng * chunks + j) * 2u + 1u]);
    }
    sm[tid] = na; sm[tsize + tid] = ma; sm[2u * tsize + tid] = qa;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tsize / 2; st > 0; st /= 2) {
        if (tid < st) {
            float a0 = sm[tid], a1 = sm[tsize + tid], a2 = sm[2u * tsize + tid];
            gn_merge(a0, a1, a2, sm[tid + st], sm[tsize + tid + st], sm[2u * tsize + tid + st]);
            sm[tid] = a0; sm[tsize + tid] = a1; sm[2u * tsize + tid] = a2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = sm[tsize], inv = rsqrt(sm[2u * tsize] / float(count) + eps);
    uint c0 = g * cpg;
    uint base = (n * c + c0) * plane;
    uint start = k * GN_CHUNK, end = min(count, start + GN_CHUNK);
    for (uint i = start + tid; i < end; i += tsize) {
        uint ch = c0 + i / plane;
        float v = (float(src[base + i]) - mean) * inv * float(gamma[ch]) + float(beta[ch]);
        if (act == 1u) v = max(v, 0.0f);
        else if (act == 2u) v = max(v, alpha * v);
        else if (act == 3u) v = v / (1.0f + exp(-v));
        dst[base + i] = T(v);
    }
}

#define RLX_GN_STATS_ARGS(T) \
    device const T* src [[buffer(0)]], device float* stats [[buffer(1)]], \
    constant uint4& nchw [[buffer(2)]], constant uint& num_groups [[buffer(3)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]], \
    uint2 tsize2 [[threads_per_threadgroup]]
#define RLX_GN_APPLY_ARGS(T) \
    device const T* src [[buffer(0)]], device const T* gamma [[buffer(1)]], \
    device const T* beta [[buffer(2)]], device T* dst [[buffer(3)]], \
    device const float* stats [[buffer(4)]], constant uint4& nchw [[buffer(5)]], \
    constant uint& num_groups [[buffer(6)]], constant float& eps [[buffer(7)]], \
    constant uint& act [[buffer(8)]], constant float& alpha [[buffer(9)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]], \
    uint2 tsize2 [[threads_per_threadgroup]]

kernel void group_norm_stats(RLX_GN_STATS_ARGS(float)) {
    threadgroup float partial[256];
    group_norm_stats_impl<float>(src, stats, nchw, num_groups, tg, tid2.x, tsize2.x, partial);
}
kernel void group_norm_stats_h(RLX_GN_STATS_ARGS(half)) {
    threadgroup float partial[256];
    group_norm_stats_impl<half>(src, stats, nchw, num_groups, tg, tid2.x, tsize2.x, partial);
}
kernel void group_norm_apply(RLX_GN_APPLY_ARGS(float)) {
    threadgroup float sm[3 * 256];
    group_norm_apply_impl<float>(src, gamma, beta, dst, stats, nchw, num_groups, eps, act, alpha,
                                 tg, tid2.x, tsize2.x, sm);
}
kernel void group_norm_apply_h(RLX_GN_APPLY_ARGS(half)) {
    threadgroup float sm[3 * 256];
    group_norm_apply_impl<half>(src, gamma, beta, dst, stats, nchw, num_groups, eps, act, alpha,
                                tg, tid2.x, tsize2.x, sm);
}

// Nearest-neighbor 2× upsample on planar NCHW. One thread per output pixel.
kernel void resize_nearest_2x(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint4& nchw    [[buffer(2)]],   // [N, C, H, W] input
    uint3 gid [[thread_position_in_grid]]
) {
    uint wo = gid.x;
    uint ho = gid.y;
    uint nc = gid.z;
    uint n = nchw.x;
    uint c = nchw.y;
    uint h = nchw.z;
    uint w = nchw.w;
    uint h2 = h * 2u;
    uint w2 = w * 2u;
    if (nc >= n * c || ho >= h2 || wo >= w2) return;
    uint ni = nc / c;
    uint ci = nc % c;
    uint hi = ho / 2u;
    uint wi = wo / 2u;
    float v = src[((ni * c + ci) * h + hi) * w + wi];
    dst[((ni * c + ci) * h2 + ho) * w2 + wo] = v;
}

// 2D pooling. One thread per output element (n, c, ho, wo). Padding is
// implicit-zero; Mean divides by the full kernel area to match torch's
// `count_include_pad=True`. `kind`: 0=Mean (catch-all), 2=Max.
kernel void pool2d(
    device const float* src   [[buffer(0)]],
    device float* dst         [[buffer(1)]],
    constant uint4& nchw      [[buffer(2)]],   // [N, C, H, W]
    constant uint2& hw_out    [[buffer(3)]],   // [H_out, W_out]
    constant uint4& khsw      [[buffer(4)]],   // [kh, kw, sh, sw]
    constant uint2& pad       [[buffer(5)]],   // [ph, pw]
    constant uint& kind       [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint nc = gid.z;
    uint ho = gid.y;
    uint wo = gid.x;
    uint n_total = nchw.x;
    uint c_total = nchw.y;
    if (nc >= n_total * c_total || ho >= hw_out.x || wo >= hw_out.y) return;
    uint n = nc / c_total;
    uint c = nc % c_total;
    uint h = nchw.z;
    uint w = nchw.w;
    uint h_out = hw_out.x;
    uint w_out = hw_out.y;
    uint kh = khsw.x; uint kw = khsw.y;
    uint sh = khsw.z; uint sw = khsw.w;
    uint ph = pad.x; uint pw = pad.y;

    float acc = (kind == 2) ? -INFINITY : 0.0f;
    uint in_chan = ((n * c_total) + c) * h * w;
    for (uint ki = 0; ki < kh; ++ki) {
        for (uint kj = 0; kj < kw; ++kj) {
            int hi = (int)(ho * sh + ki) - (int)ph;
            int wi = (int)(wo * sw + kj) - (int)pw;
            if (hi < 0 || wi < 0 || hi >= (int)h || wi >= (int)w) continue;
            float v = src[in_chan + (uint)hi * w + (uint)wi];
            if (kind == 2) acc = max(acc, v); else acc += v;
        }
    }
    if (kind == 0 || kind == 1) acc /= (float)(kh * kw);  // Mean
    dst[((n * c_total) + c) * h_out * w_out + ho * w_out + wo] = acc;
}

// 3-D pooling (NCDHW). One thread per output element.
//
// The 2-D kernel above cannot serve here and silently did nothing when handed
// a rank-5 tensor: the compile step fell through to a no-op and left the output
// buffer untouched, so a network with a 3-D pool returned zeros — or, once the
// following layers added their biases, an input-independent constant, which is
// worse because it looks like an answer.
//
// n, c and the output depth are packed into gid.z so the dispatch stays three
// dimensional.
kernel void pool3d(
    device const float* src   [[buffer(0)]],
    device float* dst         [[buffer(1)]],
    constant uint4& ncdh      [[buffer(2)]],   // [N, C, D, H]
    constant uint4& w_dhw_out [[buffer(3)]],   // [W, D_out, H_out, W_out]
    constant uint4& kdhw_sd   [[buffer(4)]],   // [kd, kh, kw, sd]
    constant uint4& shw_pd    [[buffer(5)]],   // [sh, sw, pd, ph]
    constant uint2& pw_kind   [[buffer(6)]],   // [pw, kind]
    uint3 gid [[thread_position_in_grid]]
) {
    uint n_total = ncdh.x;
    uint c_total = ncdh.y;
    uint d = ncdh.z;
    uint h = ncdh.w;
    uint w = w_dhw_out.x;
    uint d_out = w_dhw_out.y;
    uint h_out = w_dhw_out.z;
    uint w_out = w_dhw_out.w;
    uint kd = kdhw_sd.x; uint kh = kdhw_sd.y; uint kw = kdhw_sd.z;
    uint sd = kdhw_sd.w; uint sh = shw_pd.x;  uint sw = shw_pd.y;
    uint pd = shw_pd.z;  uint ph = shw_pd.w;  uint pw = pw_kind.x;
    uint kind = pw_kind.y;

    uint wo = gid.x;
    uint ho = gid.y;
    uint ncd = gid.z;
    if (wo >= w_out || ho >= h_out || ncd >= n_total * c_total * d_out) return;
    uint dobj = ncd % d_out;
    uint nc = ncd / d_out;

    float acc = (kind == 2) ? -INFINITY : 0.0f;
    uint in_chan = nc * d * h * w;
    for (uint ki = 0; ki < kd; ++ki) {
        int di = (int)(dobj * sd + ki) - (int)pd;
        if (di < 0 || di >= (int)d) continue;
        for (uint kj = 0; kj < kh; ++kj) {
            int hi = (int)(ho * sh + kj) - (int)ph;
            if (hi < 0 || hi >= (int)h) continue;
            for (uint kk = 0; kk < kw; ++kk) {
                int wi = (int)(wo * sw + kk) - (int)pw;
                if (wi < 0 || wi >= (int)w) continue;
                float v = src[in_chan + ((uint)di * h + (uint)hi) * w + (uint)wi];
                if (kind == 2) acc = max(acc, v); else acc += v;
            }
        }
    }
    // Mean divides by the whole window, padding included, matching pool2d and
    // the CPU reference.
    if (kind == 0 || kind == 1) acc /= (float)(kd * kh * kw);
    dst[(nc * d_out + dobj) * h_out * w_out + ho * w_out + wo] = acc;
}

// ──────────────────────────────────────────────────────────────────────
// Training backward kernels. All three are OUTPUT-PARALLEL: each thread owns
// exactly one output element and writes it once — no atomics, no pre-zeroing,
// no scratch buffers, and (critically) no GPU→CPU sync. They mirror the CPU
// reference (crates/rlx-cpu/src/{conv_bwd,training_bwd}.rs) bit-for-bit,
// including the max-pool strict-`>` first-in-scan arg-max tie-break.
// ──────────────────────────────────────────────────────────────────────

// Max-pool backward. One thread per INPUT element (n,c,ih,iw); it accumulates
// dy from every output window in which it is the arg-max. Handles overlapping
// windows and padding. Race-free: distinct threads write distinct dx.
kernel void maxpool2d_backward(
    device const float* x   [[buffer(0)]],
    device const float* dy  [[buffer(1)]],
    device float* dx        [[buffer(2)]],
    constant uint4& p0      [[buffer(3)]],  // [N, C, H, W]
    constant uint4& p1      [[buffer(4)]],  // [H_out, W_out, kh, kw]
    constant uint4& p2      [[buffer(5)]],  // [sh, sw, ph, pw]
    uint3 gid [[thread_position_in_grid]]
) {
    uint N = p0.x, C = p0.y, H = p0.z, W = p0.w;
    uint h_out = p1.x, w_out = p1.y, kh = p1.z, kw = p1.w;
    uint sh = p2.x, sw = p2.y, ph = p2.z, pw = p2.w;
    uint iw = gid.x, ih = gid.y, nc = gid.z;
    if (nc >= N * C || ih >= H || iw >= W) return;

    int p_h = (int)ih + (int)ph;
    int p_w = (int)iw + (int)pw;
    int oh_max = p_h / (int)sh;
    int ow_max = p_w / (int)sw;
    if (oh_max >= (int)h_out) oh_max = (int)h_out - 1;
    if (ow_max >= (int)w_out) ow_max = (int)w_out - 1;
    // floor((p - k)/s)+1, clamped: integer div is floor only for non-neg args.
    int oh_min = (p_h - (int)kh < 0) ? 0 : (p_h - (int)kh) / (int)sh + 1;
    int ow_min = (p_w - (int)kw < 0) ? 0 : (p_w - (int)kw) / (int)sw + 1;

    uint in_chan = nc * H * W;
    uint out_chan = nc * h_out * w_out;
    float acc = 0.0f;
    for (int oh = oh_min; oh <= oh_max; ++oh) {
        for (int ow = ow_min; ow <= ow_max; ++ow) {
            float best_v = -INFINITY;
            int best_h = -1, best_w = -1;
            for (uint ki = 0; ki < kh; ++ki) {
                int hh = oh * (int)sh + (int)ki - (int)ph;
                if (hh < 0 || hh >= (int)H) continue;
                for (uint kj = 0; kj < kw; ++kj) {
                    int ww = ow * (int)sw + (int)kj - (int)pw;
                    if (ww < 0 || ww >= (int)W) continue;
                    float v = x[in_chan + (uint)hh * W + (uint)ww];
                    if (v > best_v) { best_v = v; best_h = hh; best_w = ww; }
                }
            }
            if (best_h == (int)ih && best_w == (int)iw)
                acc += dy[out_chan + (uint)oh * w_out + (uint)ow];
        }
    }
    dx[in_chan + ih * W + iw] = acc;
}

// Conv2d backward-input (transposed-conv gather). One thread per dx element
// (n, ci, ih, iw); gathers from every (co,ki,kj) whose forward map lands here.
kernel void conv2d_backward_input(
    device const float* dy  [[buffer(0)]],
    device const float* wt  [[buffer(1)]],
    device float* dx        [[buffer(2)]],
    constant uint4& a       [[buffer(3)]],  // [N, C_in, H, W_in]
    constant uint4& b       [[buffer(4)]],  // [C_out, H_out, W_out, kh]
    constant uint4& cc      [[buffer(5)]],  // [kw, sh, sw, ph]
    constant uint4& d       [[buffer(6)]],  // [pw, dh, dw, groups]
    uint3 gid [[thread_position_in_grid]]
) {
    uint N=a.x, C_in=a.y, H=a.z, W_in=a.w;
    uint C_out=b.x, H_out=b.y, W_out=b.z, kh=b.w;
    uint kw=cc.x, sh=cc.y, sw=cc.z, ph=cc.w;
    uint pw=d.x, dh=d.y, dw=d.z, groups=d.w;

    uint iw = gid.x, ih = gid.y, nci = gid.z;
    if (nci >= N * C_in || ih >= H || iw >= W_in) return;
    uint n = nci / C_in;
    uint ci = nci % C_in;
    uint c_in_per_g = C_in / groups;
    uint c_out_per_g = C_out / groups;
    uint g = ci / c_in_per_g;
    uint ci_local = ci % c_in_per_g;

    float acc = 0.0f;
    for (uint ki = 0; ki < kh; ++ki) {
        int num_h = (int)ih + (int)ph - (int)(ki * dh);
        if (num_h < 0 || (num_h % (int)sh) != 0) continue;
        int ho = num_h / (int)sh;
        if (ho >= (int)H_out) continue;
        for (uint kj = 0; kj < kw; ++kj) {
            int num_w = (int)iw + (int)pw - (int)(kj * dw);
            if (num_w < 0 || (num_w % (int)sw) != 0) continue;
            int wo = num_w / (int)sw;
            if (wo >= (int)W_out) continue;
            for (uint col = 0; col < c_out_per_g; ++col) {
                uint co = g * c_out_per_g + col;
                uint w_idx = ((co * c_in_per_g + ci_local) * kh + ki) * kw + kj;
                uint dy_idx = ((n * C_out + co) * H_out + (uint)ho) * W_out + (uint)wo;
                acc += wt[w_idx] * dy[dy_idx];
            }
        }
    }
    dx[((n * C_in + ci) * H + ih) * W_in + iw] = acc;
}

// Conv2d backward-weight (direct, batch-reduced). One thread per dw element
// (co, ci_local, ki, kj); sums dy*x over (n, ho, wo).
kernel void conv2d_backward_weight(
    device const float* x   [[buffer(0)]],
    device const float* dy  [[buffer(1)]],
    device float* dw        [[buffer(2)]],
    constant uint4& a       [[buffer(3)]],  // [N, C_in, H, W]
    constant uint4& b       [[buffer(4)]],  // [C_out, H_out, W_out, kh]
    constant uint4& cc      [[buffer(5)]],  // [kw, sh, sw, ph]
    constant uint4& d       [[buffer(6)]],  // [pw, dh, dw_dil, groups]
    uint3 gid [[thread_position_in_grid]]
) {
    uint N=a.x, C_in=a.y, H=a.z, W=a.w;
    uint C_out=b.x, H_out=b.y, W_out=b.z, kh=b.w;
    uint kw=cc.x, sh=cc.y, sw=cc.z, ph=cc.w;
    uint pw=d.x, dh=d.y, dwd=d.z, groups=d.w;

    uint kj = gid.x, ki = gid.y, coci = gid.z;
    uint c_in_per_g = C_in / groups;
    uint c_out_per_g = C_out / groups;
    if (kj >= kw || ki >= kh || coci >= C_out * c_in_per_g) return;
    uint co = coci / c_in_per_g;
    uint ci_local = coci % c_in_per_g;
    uint g = co / c_out_per_g;
    uint ci = g * c_in_per_g + ci_local;

    float acc = 0.0f;
    for (uint n = 0; n < N; ++n) {
        for (uint ho = 0; ho < H_out; ++ho) {
            int hh = (int)(ho * sh + ki * dh) - (int)ph;
            if (hh < 0 || hh >= (int)H) continue;
            for (uint wo = 0; wo < W_out; ++wo) {
                int ww = (int)(wo * sw + kj * dwd) - (int)pw;
                if (ww < 0 || ww >= (int)W) continue;
                uint x_idx = ((n * C_in + ci) * H + (uint)hh) * W + (uint)ww;
                uint dy_idx = ((n * C_out + co) * H_out + ho) * W_out + wo;
                acc += x[x_idx] * dy[dy_idx];
            }
        }
    }
    dw[((co * c_in_per_g + ci_local) * kh + ki) * kw + kj] = acc;
}

// MaxPool3d backward (NCDHW). One thread per input element; accumulates dy
// from every window whose argmax (strict `>`) lands here.
kernel void maxpool3d_backward(
    device const float* x   [[buffer(0)]],
    device const float* dy  [[buffer(1)]],
    device float* dx        [[buffer(2)]],
    constant uint4& p0      [[buffer(3)]],  // [N, C, D, H]
    constant uint4& p1      [[buffer(4)]],  // [W, D_out, H_out, W_out]
    constant uint4& p2      [[buffer(5)]],  // [kd, kh, kw, sd]
    constant uint4& p3      [[buffer(6)]],  // [sh, sw, pd, ph]
    constant uint&  pw      [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint N = p0.x, C = p0.y, D = p0.z, H = p0.w;
    uint W = p1.x, d_out = p1.y, h_out = p1.z, w_out = p1.w;
    uint kd = p2.x, kh = p2.y, kw = p2.z, sd = p2.w;
    uint sh = p3.x, sw = p3.y, pd = p3.z, ph = p3.w;
    uint total = N * C * D * H * W;
    if (gid >= total) return;

    uint iw = gid % W;
    uint q1 = gid / W;
    uint ih = q1 % H;
    uint q2 = q1 / H;
    uint id = q2 % D;
    uint q3 = q2 / D;
    uint cc = q3 % C;
    uint nn = q3 / C;
    uint base_nc = (nn * C + cc) * D * H * W;

    int do_lo = (int)id + (int)pd - (int)kd + 1;
    do_lo = do_lo <= 0 ? 0 : (do_lo + (int)sd - 1) / (int)sd;
    int do_hi = ((int)id + (int)pd) / (int)sd;
    int ho_lo = (int)ih + (int)ph - (int)kh + 1;
    ho_lo = ho_lo <= 0 ? 0 : (ho_lo + (int)sh - 1) / (int)sh;
    int ho_hi = ((int)ih + (int)ph) / (int)sh;
    int wo_lo = (int)iw + (int)pw - (int)kw + 1;
    wo_lo = wo_lo <= 0 ? 0 : (wo_lo + (int)sw - 1) / (int)sw;
    int wo_hi = ((int)iw + (int)pw) / (int)sw;

    float acc = 0.0f;
    for (int do_ = do_lo; do_ <= do_hi && do_ < (int)d_out; ++do_) {
        int dstart = do_ * (int)sd - (int)pd;
        for (int ho = ho_lo; ho <= ho_hi && ho < (int)h_out; ++ho) {
            int hstart = ho * (int)sh - (int)ph;
            for (int wo = wo_lo; wo <= wo_hi && wo < (int)w_out; ++wo) {
                int wstart = wo * (int)sw - (int)pw;
                float best = -INFINITY;
                int best_idx = -1;
                for (uint kz = 0; kz < kd; ++kz) {
                    int irz = dstart + (int)kz;
                    if (irz < 0 || irz >= (int)D) continue;
                    for (uint i = 0; i < kh; ++i) {
                        int ir = hstart + (int)i;
                        if (ir < 0 || ir >= (int)H) continue;
                        for (uint j = 0; j < kw; ++j) {
                            int ic = wstart + (int)j;
                            if (ic < 0 || ic >= (int)W) continue;
                            uint id3 = base_nc + ((uint)irz * H + (uint)ir) * W + (uint)ic;
                            float v = x[id3];
                            if (v > best) { best = v; best_idx = (int)id3; }
                        }
                    }
                }
                if (best_idx == (int)gid)
                    acc += dy[((((nn * C + cc) * d_out + (uint)do_) * h_out + (uint)ho) * w_out + (uint)wo)];
            }
        }
    }
    dx[gid] = acc;
}

// Conv3d backward-input (NCDHW gather). Weight [C_out, C_in/groups, kD, kH, kW].
kernel void conv3d_backward_input(
    device const float* dy  [[buffer(0)]],
    device const float* wt  [[buffer(1)]],
    device float* dx        [[buffer(2)]],
    constant uint4& a       [[buffer(3)]],  // [N, C_in, D, H]
    constant uint4& b       [[buffer(4)]],  // [W, C_out, D_out, H_out]
    constant uint4& cc      [[buffer(5)]],  // [W_out, kd, kh, kw]
    constant uint4& d       [[buffer(6)]],  // [sd, sh, sw, pd]
    constant uint4& e       [[buffer(7)]],  // [ph, pw, dd, dh]
    constant uint2& f       [[buffer(8)]],  // [dw, groups]
    uint gid [[thread_position_in_grid]]
) {
    uint N=a.x, C_in=a.y, D=a.z, H=a.w;
    uint W=b.x, C_out=b.y, D_out=b.z, H_out=b.w;
    uint W_out=cc.x, kd=cc.y, kh=cc.z, kw=cc.w;
    uint sd=d.x, sh=d.y, sw=d.z, pd=d.w;
    uint ph=e.x, pw=e.y, dd=e.z, dh=e.w;
    uint dw=f.x, groups=f.y;

    uint total = N * C_in * D * H * W;
    if (gid >= total) return;
    uint iw = gid % W;
    uint q1 = gid / W;
    uint ih = q1 % H;
    uint q2 = q1 / H;
    uint id = q2 % D;
    uint q3 = q2 / D;
    uint ci = q3 % C_in;
    uint nn = q3 / C_in;

    uint c_in_per_g = C_in / groups;
    uint c_out_per_g = C_out / groups;
    uint g = ci / c_in_per_g;
    uint ci_off = ci - g * c_in_per_g;
    uint co_start = g * c_out_per_g;

    float acc = 0.0f;
    for (uint kz = 0; kz < kd; ++kz) {
        int num_d = (int)id + (int)pd - (int)(kz * dd);
        if (num_d < 0 || (num_d % (int)sd) != 0) continue;
        int do_ = num_d / (int)sd;
        if (do_ >= (int)D_out) continue;
        for (uint ki = 0; ki < kh; ++ki) {
            int num_h = (int)ih + (int)ph - (int)(ki * dh);
            if (num_h < 0 || (num_h % (int)sh) != 0) continue;
            int ho = num_h / (int)sh;
            if (ho >= (int)H_out) continue;
            for (uint kj = 0; kj < kw; ++kj) {
                int num_w = (int)iw + (int)pw - (int)(kj * dw);
                if (num_w < 0 || (num_w % (int)sw) != 0) continue;
                int wo = num_w / (int)sw;
                if (wo >= (int)W_out) continue;
                for (uint co_off = 0; co_off < c_out_per_g; ++co_off) {
                    uint co = co_start + co_off;
                    float dyv = dy[((((nn * C_out + co) * D_out + (uint)do_) * H_out + (uint)ho) * W_out + (uint)wo)];
                    float wv = wt[((((co * c_in_per_g + ci_off) * kd + kz) * kh + ki) * kw + kj)];
                    acc += dyv * wv;
                }
            }
        }
    }
    dx[gid] = acc;
}

// Conv3d backward-weight (NCDHW). One thread per dw element.
kernel void conv3d_backward_weight(
    device const float* x   [[buffer(0)]],
    device const float* dy  [[buffer(1)]],
    device float* dw        [[buffer(2)]],
    constant uint4& a       [[buffer(3)]],  // [N, C_in, D, H]
    constant uint4& b       [[buffer(4)]],  // [W, C_out, D_out, H_out]
    constant uint4& cc      [[buffer(5)]],  // [W_out, kd, kh, kw]
    constant uint4& d       [[buffer(6)]],  // [sd, sh, sw, pd]
    constant uint4& e       [[buffer(7)]],  // [ph, pw, dd, dh]
    constant uint2& f       [[buffer(8)]],  // [dw, groups]
    uint gid [[thread_position_in_grid]]
) {
    uint N=a.x, C_in=a.y, D=a.z, H=a.w;
    uint W=b.x, C_out=b.y, D_out=b.z, H_out=b.w;
    uint W_out=cc.x, kd=cc.y, kh=cc.z, kw=cc.w;
    uint sd=d.x, sh=d.y, sw=d.z, pd=d.w;
    uint ph=e.x, pw=e.y, dd=e.z, dh=e.w;
    uint dw_dil=f.x, groups=f.y;

    uint c_in_per_g = C_in / groups;
    uint c_out_per_g = C_out / groups;
    uint total = C_out * c_in_per_g * kd * kh * kw;
    if (gid >= total) return;

    uint kj = gid % kw;
    uint q1 = gid / kw;
    uint ki = q1 % kh;
    uint q2 = q1 / kh;
    uint kz = q2 % kd;
    uint q3 = q2 / kd;
    uint ci_off = q3 % c_in_per_g;
    uint co = q3 / c_in_per_g;
    uint g = co / c_out_per_g;
    uint ci = g * c_in_per_g + ci_off;

    float acc = 0.0f;
    for (uint nn = 0; nn < N; ++nn) {
        for (uint do_ = 0; do_ < D_out; ++do_) {
            int id = (int)(do_ * sd + kz * dd) - (int)pd;
            if (id < 0 || id >= (int)D) continue;
            for (uint ho = 0; ho < H_out; ++ho) {
                int ih = (int)(ho * sh + ki * dh) - (int)ph;
                if (ih < 0 || ih >= (int)H) continue;
                for (uint wo = 0; wo < W_out; ++wo) {
                    int iw = (int)(wo * sw + kj * dw_dil) - (int)pw;
                    if (iw < 0 || iw >= (int)W) continue;
                    float dyv = dy[((((nn * C_out + co) * D_out + do_) * H_out + ho) * W_out + wo)];
                    float xv = x[((((nn * C_in + ci) * D + (uint)id) * H + (uint)ih) * W + (uint)iw)];
                    acc += dyv * xv;
                }
            }
        }
    }
    dw[gid] = acc;
}

// Conv2d backward-weight, pass 1 (batch-parallel). One thread per
// (n, co, ci_local, ki, kj) writes a per-sample partial sum into `part`,
// laid out [N, C_out, c_in_per_g, kh, kw]. Threads scale with N, so small
// kernels (conv1: 288 dw elems) no longer starve the GPU.
kernel void conv2d_backward_weight_partial(
    device const float* x   [[buffer(0)]],
    device const float* dy  [[buffer(1)]],
    device float* part      [[buffer(2)]],
    constant uint4& a       [[buffer(3)]],  // [N, C_in, H, W]
    constant uint4& b       [[buffer(4)]],  // [C_out, H_out, W_out, kh]
    constant uint4& cc      [[buffer(5)]],  // [kw, sh, sw, ph]
    constant uint4& d       [[buffer(6)]],  // [pw, dh, dw_dil, groups]
    uint3 gid [[thread_position_in_grid]]
) {
    uint N=a.x, C_in=a.y, H=a.z, W=a.w;
    uint C_out=b.x, H_out=b.y, W_out=b.z, kh=b.w;
    uint kw=cc.x, sh=cc.y, sw=cc.z, ph=cc.w;
    uint pw=d.x, dh=d.y, dwd=d.z, groups=d.w;
    uint c_in_per_g = C_in / groups;
    uint c_out_per_g = C_out / groups;
    uint wsz = c_in_per_g * kh * kw;   // per-(n,co) weight slab

    uint j = gid.x, co = gid.y, n = gid.z;
    if (j >= wsz || co >= C_out || n >= N) return;
    uint kj = j % kw;
    uint ki = (j / kw) % kh;
    uint ci_local = j / (kw * kh);
    uint g = co / c_out_per_g;
    uint ci = g * c_in_per_g + ci_local;

    float acc = 0.0f;
    for (uint ho = 0; ho < H_out; ++ho) {
        int hh = (int)(ho * sh + ki * dh) - (int)ph;
        if (hh < 0 || hh >= (int)H) continue;
        for (uint wo = 0; wo < W_out; ++wo) {
            int ww = (int)(wo * sw + kj * dwd) - (int)pw;
            if (ww < 0 || ww >= (int)W) continue;
            uint x_idx = ((n * C_in + ci) * H + (uint)hh) * W + (uint)ww;
            uint dy_idx = ((n * C_out + co) * H_out + ho) * W_out + wo;
            acc += x[x_idx] * dy[dy_idx];
        }
    }
    part[(n * C_out + co) * wsz + j] = acc;
}

// Conv2d backward-weight, pass 2: sum the per-sample partials over the batch.
// One thread per dw element. `wslab` = C_out * c_in_per_g * kh * kw.
kernel void conv2d_backward_weight_reduce(
    device const float* part [[buffer(0)]],
    device float* dw         [[buffer(1)]],
    constant uint2& dims     [[buffer(2)]],   // [N, wslab]
    uint gid [[thread_position_in_grid]]
) {
    uint N = dims.x, wslab = dims.y;
    if (gid >= wslab) return;
    float acc = 0.0f;
    for (uint n = 0; n < N; ++n) acc += part[n * wslab + gid];
    dw[gid] = acc;
}

// Gather along an arbitrary axis. One thread per output element. Output
// is laid out as [outer, num_idx, trailing]; source as [outer, axis_dim, trailing].
kernel void gather_axis(
    device const float* table [[buffer(0)]],
    device const float* idx   [[buffer(1)]],
    device float* dst         [[buffer(2)]],
    constant uint& outer      [[buffer(3)]],
    constant uint& axis_dim   [[buffer(4)]],
    constant uint& num_idx    [[buffer(5)]],
    constant uint& trailing   [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint o = gid.z;
    uint k = gid.y;
    uint t = gid.x;
    if (o >= outer || k >= num_idx || t >= trailing) return;
    uint row = (uint)(idx[k]);
    dst[(o * num_idx + k) * trailing + t] =
        table[(o * axis_dim + row) * trailing + t];
}

// General N-D transpose. One thread per output element. The encoder packs
// out_dims and in_strides into a single u32 buffer of length 2*rank:
//   buffer = [out_dim_0, ..., out_dim_{r-1}, in_stride_0, ..., in_stride_{r-1}]
// Rank is bounded at 8 (sufficient for current models).
kernel void transpose_nd(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint& rank     [[buffer(2)]],
    constant uint& total    [[buffer(3)]],
    constant uint* meta     [[buffer(4)]],   // [out_dims..., in_strides...]
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    uint src_idx = 0;
    uint remaining = gid;
    // Decompose flat output index into multi-dim coords (outer-to-inner)
    // using stride math, then accumulate the source index from in_strides.
    // Compute denominators on the fly to avoid a separate divisor table.
    uint stride_rem = total;
    for (uint d = 0; d < rank; ++d) {
        uint dim = meta[d];
        stride_rem /= dim;
        uint coord = remaining / stride_rem;
        remaining = remaining - coord * stride_rem;
        src_idx += coord * meta[rank + d];
    }
    dst[gid] = src[src_idx];
}

// `Op::GatherElements` for 4-byte elements, one thread per output element:
//   out[i] = data[i with its `axis` coordinate replaced by idx[i]]
// Index rules match rlx-cpu's `gather_elements_f32`: i64 indices, or f32 ones
// truncated; negatives wrap once, then clamp to the axis; other coordinates
// clamp to the data's extent. `meta` = [rank, axis, idx_i64, total,
// out_dims[rank], data_dims[rank]], rank ≤ 8.
kernel void gather_elements_b32(
    device const uint* data  [[buffer(0)]],
    device const uchar* idx  [[buffer(1)]],
    device uint* dst         [[buffer(2)]],
    constant uint* meta      [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint rank = meta[0], axis = meta[1], total = meta[3];
    if (gid >= total) return;
    constant uint* out_dims = meta + 4;
    constant uint* data_dims = meta + 4 + rank;
    long ix = meta[2] != 0u ? ((device const long*)idx)[gid]
                            : long(((device const float*)idx)[gid]);
    const long ad = long(max(data_dims[axis], 1u));
    if (ix < 0) ix += ad;
    ix = clamp(ix, 0l, ad - 1);
    uint rem = gid;
    ulong off = 0, stride = 1;
    for (int k = int(rank) - 1; k >= 0; --k) {
        const uint od = max(out_dims[k], 1u), dd = max(data_dims[k], 1u);
        const uint c = rem % od;
        rem /= od;
        const uint coord = uint(k) == axis ? uint(ix) : min(c, dd - 1u);
        off += ulong(coord) * stride;
        stride *= dd;
    }
    dst[gid] = data[off];
}

// F16 reindex — same index math as `transpose_nd`, half elements. Emitted for
// Expand/Transpose/repeat_kv on an F16-resident KV cache (`RLX_QWEN3_F16_KV`).
kernel void transpose_nd_h(
    device const half* src [[buffer(0)]],
    device half* dst       [[buffer(1)]],
    constant uint& rank    [[buffer(2)]],
    constant uint& total   [[buffer(3)]],
    constant uint* meta    [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    uint src_idx = 0;
    uint remaining = gid;
    uint stride_rem = total;
    for (uint d = 0; d < rank; ++d) {
        uint dim = meta[d];
        stride_rem /= dim;
        uint coord = remaining / stride_rem;
        remaining = remaining - coord * stride_rem;
        src_idx += coord * meta[rank + d];
    }
    dst[gid] = src[src_idx];
}

// Rank-2 swap (row-major [rows, cols] → [cols, rows]). Cheaper than transpose_nd
// for attention/layout reshapes — 2D thread grid, coalesced reads.
kernel void transpose_2d_f32(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint& rows     [[buffer(2)]],
    constant uint& cols     [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint r = gid.x;
    uint c = gid.y;
    if (r >= rows || c >= cols) return;
    dst[c * rows + r] = src[r * cols + c];
}

// Tiled transpose for large matrices (32x32 tile staged through threadgroup memory).
// Threadgroup size: (32, 8, 1). Each thread loads 4 rows of the tile.
kernel void transpose_2d_tiled_f32(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint& rows     [[buffer(2)]],
    constant uint& cols     [[buffer(3)]],
    ushort2 tid [[thread_position_in_threadgroup]],
    // 32-bit: a 16-bit grid position wrapped past 65 535 tiles, i.e. any side
    // over 2^21 elements, and silently re-read the first rows.
    uint2 tgp [[threadgroup_position_in_grid]]
) {
    // Coalesced both ways: tid.x (the 32-wide fast lane) indexes the CONTIGUOUS
    // dimension on BOTH the global load (src col) and the store (dst row); the
    // transpose happens in the padded [32][33] threadgroup tile (+1 avoids bank
    // conflicts). The prior version indexed the ROW with tid.x on both sides, so
    // both global accesses were strided and the tile delivered ZERO coalescing —
    // profiling measured this rewrite at 1.1–2.7× (2.7× on the
    // common 192² weight-grad transpose). Same grid (tgp.x=row-block, tgp.y=col-block).
    threadgroup float tile[32][33];
    uint row_base = tgp.x * 32u;
    uint col_base = tgp.y * 32u;
    uint col = col_base + (uint)tid.x;
    for (uint i = 0; i < 32; i += 8) {
        uint row = row_base + (uint)tid.y + i;
        if (row < rows && col < cols) {
            tile[tid.y + i][tid.x] = src[row * cols + col];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint drow = row_base + (uint)tid.x;
    for (uint i = 0; i < 32; i += 8) {
        uint dcol = col_base + (uint)tid.y + i;
        if (drow < rows && dcol < cols) {
            dst[dcol * rows + drow] = tile[tid.x][tid.y + i];
        }
    }
}

// Batched swap of the last two dims: src [batch, rows, cols] -> dst [batch, cols, rows]
kernel void transpose_last2_batched_f32(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint& batch    [[buffer(2)]],
    constant uint& rows     [[buffer(3)]],
    constant uint& cols     [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint b = gid.z;
    uint r = gid.x;
    uint c = gid.y;
    if (b >= batch || r >= rows || c >= cols) return;
    uint src_base = b * rows * cols;
    uint dst_base = b * rows * cols;
    dst[dst_base + c * rows + r] = src[src_base + r * cols + c];
}

// Tiled batched last2 transpose. Dispatch threadgroups over (rows, cols, batch).
// Threadgroup size: (32, 8, 1).
kernel void transpose_last2_batched_tiled_f32(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint& batch    [[buffer(2)]],
    constant uint& rows     [[buffer(3)]],
    constant uint& cols     [[buffer(4)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]
) {
    threadgroup float tile[32][33];
    uint b = tgp.z;
    if (b >= batch) return;
    uint r0 = tgp.x * 32u + tid.x;
    uint c0 = tgp.y * 32u + tid.y;
    uint base = b * rows * cols;
    for (uint i = 0; i < 32; i += 8) {
        uint c = c0 + i;
        if (r0 < rows && c < cols) {
            tile[tid.x][tid.y + i] = src[base + r0 * cols + c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rr0 = tgp.y * 32u + tid.x; // out row (col index)
    uint cc0 = tgp.x * 32u + tid.y; // out col (row index)
    for (uint i = 0; i < 32; i += 8) {
        uint rr = rr0;
        uint cc = cc0 + i;
        if (rr < cols && cc < rows) {
            dst[base + rr * rows + cc] = tile[tid.y + i][tid.x];
        }
    }
}

// `[B, A, C, D] → [B, C, A, D]` — swap axes 1 and 2 with trailing axis contiguous.
kernel void transpose_swap12_batched_trail_f32(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint& batch    [[buffer(2)]],
    constant uint& rows     [[buffer(3)]],
    constant uint& cols     [[buffer(4)]],
    constant uint& trail    [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint bd = gid.z;
    uint b = bd / trail;
    uint d = bd % trail;
    uint r = gid.x;
    uint c = gid.y;
    if (b >= batch || r >= rows || c >= cols) return;
    uint block = rows * cols * trail;
    uint src_idx = b * block + c * rows * trail + r * trail + d;
    uint dst_idx = b * block + r * cols * trail + c * trail + d;
    dst[dst_idx] = src[src_idx];
}

// Same permutation, one thread per OUTPUT element in output order (`d`
// fastest): writes coalesce fully and reads come in contiguous `trail` runs.
// The 3-D kernel above puts `d` on grid z, so neighbouring threads stride by
// whole rows on both sides — ~9 GB/s on multi-head attention's
// `[B,S,H,Dh] <-> [B,H,S,Dh]` (H rows, too few for the tiled kernel).
kernel void transpose_swap12_trail_rows_f32(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint& batch    [[buffer(2)]],
    constant uint& rows     [[buffer(3)]],
    constant uint& cols     [[buffer(4)]],
    constant uint& trail    [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint block = rows * cols * trail;
    if (gid >= batch * block) return;
    uint d = gid % trail;
    uint t = gid / trail;
    uint c = t % cols;
    t /= cols;
    uint r = t % rows;
    uint b = t / rows;
    dst[gid] = src[b * block + c * rows * trail + r * trail + d];
}

kernel void transpose_swap12_batched_trail_tiled_f32(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint& batch    [[buffer(2)]],
    constant uint& rows     [[buffer(3)]],
    constant uint& cols     [[buffer(4)]],
    constant uint& trail    [[buffer(5)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]
) {
    threadgroup float tile[32][33];
    uint bd = tgp.z;
    uint b = bd / trail;
    uint d = bd % trail;
    if (b >= batch) return;
    uint block = rows * cols * trail;
    uint plane = b * block + d;
    uint r0 = tgp.x * 32u + tid.x;
    uint c0 = tgp.y * 32u + tid.y;
    for (uint i = 0; i < 32; i += 8) {
        uint c = c0 + i;
        if (r0 < rows && c < cols) {
            tile[tid.x][tid.y + i] =
                src[plane + c * rows * trail + r0 * trail];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rr0 = tgp.y * 32u + tid.x;
    uint cc0 = tgp.x * 32u + tid.y;
    for (uint i = 0; i < 32; i += 8) {
        uint rr = rr0;          // output column index (in `cols` range)
        uint cc = cc0 + i;      // output row index    (in `rows` range)
        if (rr < cols && cc < rows) {
            // Output layout [batch, rows, cols, trail]: element (row=cc, col=rr)
            // lives at cc*cols*trail + rr*trail (+ plane carries batch & trail).
            dst[plane + cc * cols * trail + rr * trail] = tile[tid.y + i][tid.x];
        }
    }
}

// Two-phase scatter-add: phase 0 zeros the output buffer, phase 1
// accumulates updates atomically. Atomic add is required because
// multiple updates may target the same destination row from different
// threads. `op_phase`: 0 = zero, 1 = accumulate.
//
// Each phase is a single dispatch: phase 0 runs over `out_total` threads,
// phase 1 over `num_updates * trailing` threads. The encoder fires both
// in sequence within one command buffer.
kernel void scatter_add_zero(
    device atomic_float* dst [[buffer(0)]],
    constant uint& out_total [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= out_total) return;
    atomic_store_explicit(&dst[gid], 0.0f, memory_order_relaxed);
}

kernel void scatter_add_accumulate(
    device const float* updates [[buffer(0)]],
    device const float* indices [[buffer(1)]],
    device atomic_float* dst    [[buffer(2)]],
    constant uint& trailing     [[buffer(3)]],
    constant uint& num_updates  [[buffer(4)]],
    constant uint& out_dim      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.y;     // which update
    uint j = gid.x;     // which trailing element
    if (i >= num_updates || j >= trailing) return;
    uint row = (uint)indices[i];
    if (row >= out_dim) return;            // OOB safety
    float v = updates[i * trailing + j];
    // Native hardware-arbitrated float atomic-add. Replaces the old f32
    // CAS-retry loop (as_type<uint> + compare_exchange_weak); profiling
    // measured 10.5× under codebook-grad contention (~36 threads/entry, where
    // the CAS spun). `atomic_float` compiles on metal3.1+ (all Apple-silicon
    // Metal targets); same bits + same unordered-fadd (non-)determinism as the
    // CAS.
    atomic_fetch_add_explicit(&dst[row * trailing + j], v, memory_order_relaxed);
}

// Indexed batched matmul (MoE GEMM). One thread per output element
// (i, j). Token i looks up its expert via expert_idx, then dot-products
// the row of `input` against the column of `weight[expert_idx[i]]`.
// F32-weight GEMV with K-splitting — the plain-`sgemm` counterpart of
// `gemv_f16w_splitk` and `grouped_gemv_splitk`. `sgemm` launches one thread per
// output element, so at decode (M == 1) that is only N threads: not enough
// outstanding loads to use the bandwidth. KSPLIT threads cooperate per column,
// each striding `k` and summing a K/KSPLIT slice, then partials reduce through
// threadgroup memory. Scalar columns already give a full 128-byte coalesced line
// for f32 (32 threads x 4 B), so no vector loads are needed.
//
// Deterministic: partials are summed in fixed order (unlike the atomic-accumulate
// `Simd64SplitK` variant). Reassociating K moves results ~1 ulp from the
// sequential kernel.
kernel void gemv_f32_splitk(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float*       C [[buffer(2)]],
    constant uint& K      [[buffer(3)]],
    constant uint& N      [[buffer(4)]],
    uint2 tid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint KSPLIT = 32u;
    threadgroup float partial[32][KSPLIT];
    uint col = tgid.x * 32u + tid.x;
    uint ks  = tid.y;
    float acc = 0.0f;
    if (col < N) {
        for (uint k = ks; k < K; k += KSPLIT) {
            acc += A[k] * B[k * N + col];
        }
    }
    partial[tid.x][ks] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0u && col < N) {
        float s = 0.0f;
        for (uint j = 0u; j < KSPLIT; ++j) s += partial[tid.x][j];
        C[col] = s;
    }
}

// Narrow product (`n < 64`, a few rows): one threadgroup of 256 threads per
// output element, each thread striding K, `simd_sum` then a fixed-order sum of
// the eight simdgroups (deterministic). The split-K GEMVs launch ONE
// threadgroup when n < 32, so the whole product ran on one core (3 × 2304 × 1:
// ~0.2 ms); here the m·n outputs spread across the GPU.
kernel void gemv_small_n_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float*       C [[buffer(2)]],
    constant uint& K      [[buffer(3)]],
    constant uint& N      [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float part[8];
    const uint row = tgid / N, col = tgid % N;
    device const float* a = A + row * K;
    float acc = 0.0f;
    for (uint k = tid; k < K; k += 256u) acc += a[k] * B[k * N + col];
    acc = simd_sum(acc);
    if (lane == 0u) part[sgid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s = 0.0f;
        for (uint j = 0u; j < 8u; ++j) s += part[j];
        C[row * N + col] = s;
    }
}

// `gemv_f32_splitk` for a few rows (2 ≤ M ≤ 4: sequences decoded together).
// Each weight element is read once for all M rows, so a decode step for a few
// sequences reads the weights once, as one sequence's does; the tiled sgemm,
// built for large M, rereads them (2× a single step at M = 2-4, measured on
// Qwen3-0.6B decode). Same 32-way K split and reduction order per row as
// `gemv_f32_splitk`, so each row is bit-identical to that row decoded alone.
// 4 rows of partials is 16 KB of threadgroup memory; 8 (all 32 KB) cost
// occupancy and lost to the sgemm at M = 8.
kernel void gemv_f32_splitk_rows(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float*       C [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& K      [[buffer(4)]],
    constant uint& N      [[buffer(5)]],
    uint2 tid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint KSPLIT = 32u;
    constexpr uint MR = 4u;
    threadgroup float partial[MR][32][KSPLIT];
    uint col = tgid.x * 32u + tid.x;
    uint ks  = tid.y;
    float acc[MR];
    for (uint r = 0u; r < MR; ++r) acc[r] = 0.0f;
    if (col < N) {
        for (uint k = ks; k < K; k += KSPLIT) {
            float w = B[k * N + col];
            for (uint r = 0u; r < MR; ++r) {
                if (r < M) acc[r] += A[r * K + k] * w;
            }
        }
    }
    for (uint r = 0u; r < MR; ++r) partial[r][tid.x][ks] = acc[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Thread `ks` reduces row `ks`.
    if (ks < M && col < N) {
        float s = 0.0f;
        for (uint j = 0u; j < KSPLIT; ++j) s += partial[ks][tid.x][j];
        C[ks * N + col] = s;
    }
}

// MoE GEMV with K-splitting — the `grouped_matmul` counterpart of
// `gemv_f16w_splitk`, and for the same reason. `grouped_matmul` launches one
// thread per output element, so at DECODE (m == 1) that is only `n` threads
// (~1-1.5k for MoE expert projections): far too few outstanding loads to use the
// bandwidth. Here KSPLIT threads cooperate per column — each strides `k` by
// KSPLIT and sums a K/KSPLIT slice, then partials reduce through threadgroup
// memory. The threadgroup is (32 cols x KSPLIT) and a simdgroup is the 32 columns
// for one `ks`, so `weight[e*K*N + k*N + col .. col+31]` is a fully coalesced
// 128-byte line — 32x the threads at identical DRAM traffic.
//
// Split-K reassociates the K reduction, so results differ from the sequential
// kernel by ~1 ulp (partials are summed in a fixed order, so it stays
// deterministic and run-to-run identical).
kernel void grouped_gemv_splitk(
    device const float* input      [[buffer(0)]],
    device const float* weight     [[buffer(1)]],
    device const float* expert_idx [[buffer(2)]],
    device float* dst              [[buffer(3)]],
    constant uint& k_dim           [[buffer(4)]],
    constant uint& n               [[buffer(5)]],
    constant uint& num_experts     [[buffer(6)]],
    uint2 tid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint KSPLIT = 32u;
    threadgroup float partial[32][KSPLIT];
    uint col = tgid.x * 32u + tid.x;
    uint row = tgid.y;
    uint ks  = tid.y;
    uint e = (uint)(expert_idx[row]);
    float acc = 0.0f;
    bool live = (col < n) && (e < num_experts);
    if (live) {
        uint w_base = e * k_dim * n;
        uint in_base = row * k_dim;
        for (uint kk = ks; kk < k_dim; kk += KSPLIT) {
            acc += input[in_base + kk] * weight[w_base + kk * n + col];
        }
    }
    partial[tid.x][ks] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0u && live) {
        float s = 0.0f;
        for (uint j = 0u; j < KSPLIT; ++j) s += partial[tid.x][j];
        dst[row * n + col] = s;
    }
}

// `grouped_gemv_splitk` over a bank still in GGUF's `[E, N, K]` order, so the
// caller can skip materializing `Transpose(bank, [0,2,1])`.
//
// Why this is worth a second kernel rather than a transpose: at decode each of a
// layer's `top_k` grouped matmuls reads ONE expert slab, so the eight of them
// move ~67 MB, while transposing the whole `top_k`-slot bank first moves 201 MB.
// The copy costs three times what the maths it feeds does. (Measured on an M4
// Pro: 5.5 ms per bank transposed, ~16 ms per layer, and a RESIDENT 288-expert
// bank is 36x that again.)
//
// Coalescing survives the layout change because the split moves with it. In
// `grouped_gemv_splitk` the 32 lanes of a simdgroup span `col`, and consecutive
// `col` are adjacent in `[E, K, N]`. Here they span `k` instead, and consecutive
// `k` are adjacent in `[E, N, K]` — `weight[e*N*K + col*K + kk .. +31]` is the
// same fully-coalesced 128-byte line. Reusing the original thread mapping on this
// layout would have strided by K between lanes and thrown the bandwidth away.
//
// Same split-K reassociation as its sibling, so ~1 ulp from the sequential
// kernel and deterministic run to run.
kernel void grouped_gemv_splitk_bt(
    device const float* input      [[buffer(0)]],
    device const float* weight     [[buffer(1)]],
    device const float* expert_idx [[buffer(2)]],
    device float* dst              [[buffer(3)]],
    constant uint& k_dim           [[buffer(4)]],
    constant uint& n               [[buffer(5)]],
    constant uint& num_experts     [[buffer(6)]],
    uint2 tid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint KSPLIT = 32u;
    // [col within tile][k-lane] — mirrors the sibling so the reduction is
    // identical; only the weight indexing differs.
    threadgroup float partial[32][KSPLIT];
    uint col = tgid.x * 32u + tid.y;
    uint row = tgid.y;
    uint ks  = tid.x;
    uint e = (uint)(expert_idx[row]);
    float acc = 0.0f;
    bool live = (col < n) && (e < num_experts);
    if (live) {
        uint w_base = e * n * k_dim + col * k_dim;
        uint in_base = row * k_dim;
        for (uint kk = ks; kk < k_dim; kk += KSPLIT) {
            acc += input[in_base + kk] * weight[w_base + kk];
        }
    }
    partial[tid.y][ks] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0u && live) {
        float s = 0.0f;
        for (uint j = 0u; j < KSPLIT; ++j) s += partial[tid.y][j];
        dst[row * n + col] = s;
    }
}

kernel void grouped_matmul(
    device const float* input      [[buffer(0)]],
    device const float* weight     [[buffer(1)]],
    device const float* expert_idx [[buffer(2)]],
    device float* dst              [[buffer(3)]],
    constant uint& m               [[buffer(4)]],
    constant uint& k_dim           [[buffer(5)]],
    constant uint& n               [[buffer(6)]],
    constant uint& num_experts     [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.y;
    uint j = gid.x;
    if (i >= m || j >= n) return;
    uint e = (uint)(expert_idx[i]);
    if (e >= num_experts) return;          // OOB safety
    uint w_base = e * k_dim * n;
    uint in_base = i * k_dim;
    // Four independent accumulators. The single-chain version serialises on the
    // FMA dependency, so with only `n` threads at decode (m == 1) there are never
    // enough loads in flight to use the bandwidth — this kernel measured ~21 GB/s
    // where Metal's tuned sgemm gets ~60 GB/s on the same shapes. Unrolling breaks
    // the chain and quadruples outstanding loads; `weight` reads stay coalesced
    // across `j` exactly as before.
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint kk = 0;
    for (; kk + 4u <= k_dim; kk += 4u) {
        acc0 += input[in_base + kk + 0u] * weight[w_base + (kk + 0u) * n + j];
        acc1 += input[in_base + kk + 1u] * weight[w_base + (kk + 1u) * n + j];
        acc2 += input[in_base + kk + 2u] * weight[w_base + (kk + 2u) * n + j];
        acc3 += input[in_base + kk + 3u] * weight[w_base + (kk + 3u) * n + j];
    }
    float acc = (acc0 + acc1) + (acc2 + acc3);
    for (; kk < k_dim; ++kk) {
        acc += input[in_base + kk] * weight[w_base + kk * n + j];
    }
    dst[i * n + j] = acc;
}

// Top-K indices along the last axis. One thread per output row. Repeated
// argmax with masking — O(k * axis_dim) per row; fine for small k (MoE
// typical k=2–8). Each thread maintains its own scratch space in private
// memory, no threadgroup coordination needed.
//
// Important: rlx writes float32-encoded indices; downstream Gather reads
// them via `(uint)idx[k]`. Cast on store mirrors that.
kernel void topk_lastax(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint& axis_dim [[buffer(2)]],
    constant uint& k        [[buffer(3)]],
    uint o  [[threadgroup_position_in_grid]],
    uint t  [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]]
) {
    // One threadgroup per row, any row length. Pass `ki` picks the best
    // element ranked after pick `ki - 1` in (value descending, index
    // ascending) order — a strict total order, so ties go to the lower index
    // (as torch.topk and the CPU) and no scratch copy of the row is needed.
    // (The single-thread version this replaces kept the row in a 1024-entry
    // array and wrote nothing for longer rows: indices read as 0.)
    threadgroup float bv[256];
    threadgroup uint  bi[256];
    threadgroup float pv;
    threadgroup uint  pi;
    const uint NONE = 0xffffffffu;
    uint base = o * axis_dim;
    for (uint ki = 0; ki < k; ++ki) {
        float best = -INFINITY;
        uint  besti = NONE;
        for (uint i = t; i < axis_dim; i += nt) {
            float v = src[base + i];
            bool after = ki == 0 || v < pv || (v == pv && i > pi);
            if (after && (besti == NONE || v > best)) { best = v; besti = i; }
        }
        bv[t] = best;
        bi[t] = besti;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = nt / 2; s > 0; s >>= 1) {
            if (t < s) {
                float ov = bv[t + s];
                uint  oi = bi[t + s];
                bool better = oi != NONE && (bi[t] == NONE || ov > bv[t] || (ov == bv[t] && oi < bi[t]));
                if (better) { bv[t] = ov; bi[t] = oi; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0) {
            dst[o * k + ki] = (float)bi[0];
            pv = bv[0];
            pi = bi[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Reduce over a contiguous axis range. Input layout [outer, reduced, inner];
// output [outer, inner]. One thread per output element walks `reduced`
// values with stride `inner`. `op_kind`: 0=Sum 1=Mean 2=Max 3=Min 4=Prod.
//
// Trade-off: a serial reduction loop per thread is slower than threadgroup
// reduction when `reduced` is large, but it generalises trivially to any
// axis range and avoids the per-row threadgroup setup cost. For the shapes
// we care about (Reduce::Sum on 60×768 is 22 µs CPU vs 135 µs Metal — the
// wait latency dominates either way), kernel choice barely moves the
// needle. Revisit if a launch-bound reduction shows up.
kernel void reduce_axes(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint& reduced  [[buffer(2)]],
    constant uint& inner    [[buffer(3)]],
    constant uint& op_kind  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;            // inner axis index
    uint o = gid.y;            // outer axis index
    if (i >= inner) return;
    float acc;
    if      (op_kind == 2) acc = -INFINITY;
    else if (op_kind == 3) acc =  INFINITY;
    else if (op_kind == 4) acc =  1.0f;
    else                   acc =  0.0f;        // Sum / Mean

    uint base = o * reduced * inner + i;
    for (uint r = 0; r < reduced; ++r) {
        float v = src[base + r * inner];
        if      (op_kind == 0 || op_kind == 1) acc += v;
        else if (op_kind == 2) acc = max(acc, v);
        else if (op_kind == 3) acc = min(acc, v);
        else                   acc *= v;
    }
    if (op_kind == 1) acc /= float(reduced);
    dst[o * inner + i] = acc;
}

// SIMD-parallel Sum/Mean reduction: one 32-wide threadgroup (== 1 SIMD group)
// per output element; the 32 lanes split the `reduced` axis and combine with
// simd_sum. `reduce_axes` above dispatches ONE thread per output, each serially
// summing the whole reduced axis — for grad-sums (bias/beta: reduced = batch·seq
// ≈ 1024, few outputs) that is a serial reduction at low occupancy. Sum/Mean
// only (op_kind 0/1); max/min/prod stay on the scalar kernel.
kernel void reduce_axes_sum_simd(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint& reduced  [[buffer(2)]],
    constant uint& inner    [[buffer(3)]],
    constant uint& op_kind  [[buffer(4)]],
    uint out_idx [[threadgroup_position_in_grid]],
    uint tid     [[thread_position_in_threadgroup]],
    uint tsize   [[threads_per_threadgroup]]
) {
    uint i = out_idx % inner;
    uint o = out_idx / inner;
    uint base = o * reduced * inner + i;
    float local = 0.0f;
    for (uint r = tid; r < reduced; r += tsize) {
        local += src[base + r * inner];
    }
    float total = simd_sum(local);
    if (tid == 0) {
        dst[out_idx] = (op_kind == 1u) ? total / float(reduced) : total;
    }
}

// Ternary select: cond != 0 ? a : b. cond is treated as bool via != 0.
kernel void elem_where(
    device const float* cond [[buffer(0)]],
    device const float* a    [[buffer(1)]],
    device const float* b    [[buffer(2)]],
    device float* out        [[buffer(3)]],
    constant uint& len       [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    out[gid] = cond[gid] != 0.0f ? a[gid] : b[gid];
}

/// Where with optional scalar broadcast on any operand.
/// `flags`: bit0=cond scalar, bit1=a scalar, bit2=b scalar.
kernel void elem_where_bcast(
    device const float* cond [[buffer(0)]],
    device const float* a    [[buffer(1)]],
    device const float* b    [[buffer(2)]],
    device float* out        [[buffer(3)]],
    constant uint& len       [[buffer(4)]],
    constant uint& flags     [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    float c = (flags & 1u) ? cond[0] : cond[gid];
    float x = (flags & 2u) ? a[0] : a[gid];
    float y = (flags & 4u) ? b[0] : b[gid];
    out[gid] = c != 0.0f ? x : y;
}

// Single-rounded fused multiply-add: out = fma(a, b, c). MSL `fma` is a true
// fused op (one rounding) — required for compensated / error-free-transform math.
kernel void elem_fma(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* c [[buffer(2)]],
    device float* out     [[buffer(3)]],
    constant uint& len    [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    out[gid] = fma(a[gid], b[gid], c[gid]);
}

// Element-wise ReLU / activation backward. `op` matches CUDA
// `activation_op_id` / unary forward ids (0=relu … 16=atan).
// Formulas mirror rlx-cpu `activation_backward_kernel`.
kernel void relu_backward(
    device const float* x  [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dx       [[buffer(2)]],
    constant uint& len     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    float xv = x[gid];
    float dyv = dy[gid];
    dx[gid] = (xv > 0.0f) ? dyv : 0.0f;
}

// @@RLX_ACTIVATION_BACKWARD@@
kernel void activation_backward(
    device const float* x  [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dx       [[buffer(2)]],
    constant uint& len     [[buffer(3)]],
    constant uint& op      [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    float xv = x[gid];
    float dyv = dy[gid];
    // Derivative dispatch generated from the rlxsl manifest (auto-differentiated
    // from the forward); definition substituted for the marker below at runtime.
    dx[gid] = rlx_activation_backward(op, xv, dyv);
}

// C64 Wirtinger surface on interleaved [re, im] f32 pairs (mirrors
// `complex_wirtinger.cu` / rlx-cpu `exec_complex_norm_sq{,_backward}_f32` /
// `exec_conjugate_c64`). Dispatched over the complex-element index `k ∈ [0, n)`.
// Buffer pointers are already advanced to each tensor's byte offset.
kernel void complex_norm_sq(
    device const float* in [[buffer(0)]],
    device float* out      [[buffer(1)]],
    constant uint& n       [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float re = in[2u * gid];
    float im = in[2u * gid + 1u];
    out[gid] = re * re + im * im;
}

kernel void complex_norm_sq_backward(
    device const float* z  [[buffer(0)]],
    device const float* g  [[buffer(1)]],
    device float* dz       [[buffer(2)]],
    constant uint& n       [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float re = z[2u * gid];
    float im = z[2u * gid + 1u];
    float gv = g[gid];
    dz[2u * gid]      = gv * re;
    dz[2u * gid + 1u] = gv * im;
}

kernel void conjugate_c64(
    device const float* in [[buffer(0)]],
    device float* out      [[buffer(1)]],
    constant uint& n       [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    out[2u * gid]      =  in[2u * gid];
    out[2u * gid + 1u] = -in[2u * gid + 1u];
}

// Ternary-pruned radix-2 butterfly stage (interleaved C64 [batch, n_fft, 2]).
// Mirrors CUDA `fft_butterfly_stage.cu` / CPU `execute_fft_butterfly_stage_f32`.
// One thread per (batch, butterfly); gate=0 copies the pair, else twiddle + optional rev.
struct FftButterflyStageParams {
    uint batch;
    uint n_fft;
    uint stage;
    uint n_half;
};

kernel void fft_butterfly_stage(
    device const float* state [[buffer(0)]],
    device float* out         [[buffer(1)]],
    device const float* gate  [[buffer(2)]],
    device const float* rev   [[buffer(3)]],
    device const float* tw_re [[buffer(4)]],
    device const float* tw_im [[buffer(5)]],
    constant FftButterflyStageParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint bf = gid.x;
    uint b = gid.y;
    if (b >= p.batch || bf >= p.n_half) return;

    uint stride = 1u << p.stage;
    uint row_elems = p.n_fft * 2u;
    device const float* inp = state + b * row_elems;
    device float* o = out + b * row_elems;

    uint group = bf / stride;
    uint k = bf % stride;
    uint i0 = group * 2u * stride + k;
    uint i1 = i0 + stride;

    if (gate[bf] == 0.0f) {
        o[i0 * 2u]      = inp[i0 * 2u];
        o[i0 * 2u + 1u] = inp[i0 * 2u + 1u];
        o[i1 * 2u]      = inp[i1 * 2u];
        o[i1 * 2u + 1u] = inp[i1 * 2u + 1u];
        return;
    }

    float w_re = tw_re[bf];
    float w_im = tw_im[bf];
    float in_a_re = inp[i0 * 2u];
    float in_a_im = inp[i0 * 2u + 1u];
    float in_b_re = inp[i1 * 2u];
    float in_b_im = inp[i1 * 2u + 1u];

    float b_re = in_b_re * w_re - in_b_im * w_im;
    float b_im = in_b_re * w_im + in_b_im * w_re;
    float top_re = in_a_re + b_re;
    float top_im = in_a_im + b_im;
    float bot_re = in_a_re - b_re;
    float bot_im = in_a_im - b_im;

    float oa_re, oa_im, ob_re, ob_im;
    if (rev[bf] >= 0.5f) {
        oa_re = bot_re; oa_im = bot_im;
        ob_re = top_re; ob_im = top_im;
    } else {
        oa_re = top_re; oa_im = top_im;
        ob_re = bot_re; ob_im = bot_im;
    }
    o[i0 * 2u]      = oa_re;
    o[i0 * 2u + 1u] = oa_im;
    o[i1 * 2u]      = ob_re;
    o[i1 * 2u + 1u] = ob_im;
}

// FakeQuantize forward: clamp(round(x / s), -q_max, q_max) * s.
// Matches `rlx_cpu::thunk::ops::quant::exec_fake_quantize` for Fixed and
// PerBatch (EMA stays on HostOp). Channel layout: c = (i / inner) % chan_dim.
// Rounding: Rust `f32::round` (half away from zero), not ties-to-even.
struct FakeQuantizeParams {
    uint n;
    uint chan_dim;
    uint inner;
    float q_max;
};

inline float apply_fq(float x, float s, float q_max) {
    float scaled = x / s;
    float rounded = sign(scaled) * floor(fabs(scaled) + 0.5f);
    float qv = clamp(rounded, -q_max, q_max);
    return qv * s;
}

inline uint fq_channel_of(uint i, uint chan_dim, uint inner) {
    if (chan_dim <= 1u) return 0u;
    return (i / inner) % chan_dim;
}

// One thread per element. Scale from `scale[c]` (Fixed).
kernel void fake_quantize_fixed(
    device const float* in [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant FakeQuantizeParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    uint c = fq_channel_of(gid, p.chan_dim, p.inner);
    float s = max(scale[c], 1e-12f);
    out[gid] = apply_fq(in[gid], s, p.q_max);
}

// One thread per channel. s = max(|x|) / q_max, then quantize that channel
// (PerBatch).
kernel void fake_quantize_perbatch(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant FakeQuantizeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c = gid;
    if (c >= p.chan_dim) return;

    float max_abs = 0.0f;
    uint stride = p.chan_dim * p.inner;
    uint outer = p.n / max(stride, 1u);
    for (uint o = 0u; o < outer; o++) {
        uint base = o * stride + c * p.inner;
        for (uint j = 0u; j < p.inner; j++) {
            max_abs = max(max_abs, fabs(in[base + j]));
        }
    }
    // axis=None: chan_dim=1, inner=n → outer=1, single scan of all elements.
    if (outer * stride != p.n) {
        for (uint i = 0u; i < p.n; i++) {
            if (fq_channel_of(i, p.chan_dim, p.inner) == c) {
                max_abs = max(max_abs, fabs(in[i]));
            }
        }
    }

    float s = max(max_abs / p.q_max, 1e-12f);

    for (uint o = 0u; o < outer; o++) {
        uint base = o * stride + c * p.inner;
        for (uint j = 0u; j < p.inner; j++) {
            uint idx = base + j;
            out[idx] = apply_fq(in[idx], s, p.q_max);
        }
    }
    if (outer * stride != p.n) {
        for (uint i = 0u; i < p.n; i++) {
            if (fq_channel_of(i, p.chan_dim, p.inner) == c) {
                out[i] = apply_fq(in[i], s, p.q_max);
            }
        }
    }
}

// In-place ReLU: data = max(0, data)
kernel void relu_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    data[gid] = max(0.0f, data[gid]);
}

// In-place sigmoid: 1 / (1 + exp(-x))
kernel void sigmoid_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    data[gid] = 1.0f / (1.0f + exp(-data[gid]));
}

// In-place tan
kernel void tan_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    data[gid] = tan(data[gid]);
}

// In-place atan
kernel void atan_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    data[gid] = atan(data[gid]);
}

// In-place sin
kernel void sin_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    data[gid] = sin(data[gid]);
}

// In-place cos
kernel void cos_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    data[gid] = cos(data[gid]);
}

// In-place tanh
kernel void tanh_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    // Clamp to the tanh saturation range: Metal's fast-math `tanh` returns NaN for
    // large |x| (it evaluates via exp, which overflows) — e.g. VITS posterior
    // WaveNet pre-activations reach ~300. tanh(±15)≈±1 to f32 precision, matching
    // CPU's stable tanh; clamp also folds ±inf to ±15.
    data[gid] = tanh(clamp(data[gid], -15.0f, 15.0f));
}

// In-place exp / log / sqrt / rsqrt / neg / abs — one kernel each so the
// dispatch path stays uniform with the existing `*_inplace` family.
kernel void exp_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= len) return; data[gid] = exp(data[gid]); }

kernel void log_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= len) return; data[gid] = log(data[gid]); }

kernel void sqrt_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= len) return; data[gid] = sqrt(data[gid]); }

kernel void rsqrt_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= len) return; data[gid] = rsqrt(data[gid]); }

kernel void rec_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= len) return; data[gid] = 1.0f / data[gid]; }

kernel void neg_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= len) return; data[gid] = -data[gid]; }

kernel void abs_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= len) return; data[gid] = abs(data[gid]); }

kernel void round_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) { if (gid >= len) return; data[gid] = round(data[gid]); }

// Standalone softmax along the last axis. One threadgroup per row,
// reduces max + exp-sum across the row, then normalizes. tg_size is
// the actual number of threads per group (passed via threads_per_threadgroup).
kernel void softmax_lastax(
    device float* data    [[buffer(0)]],
    constant uint& cols   [[buffer(1)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    threadgroup float partial[256];
    uint base = row * cols;

    // Pass 1: find row max for numerical stability.
    float local_max = -INFINITY;
    for (uint i = tid; i < cols; i += tsize) {
        local_max = max(local_max, data[base + i]);
    }
    partial[tid] = (float)local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] = max(partial[tid], partial[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = partial[0];
    // `partial` is reused for the sum below and every thread has just read
    // `partial[0]`. Without this barrier a thread reaching the reuse first
    // overwrites `partial[0]` while another SIMD group is still reading
    // `row_max` from it — a threadgroup spans several SIMD groups, which
    // diverge freely, so the race is real and intermittent. The cross-entropy
    // softmax kernels below already carry this barrier.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: exp(x - max) and sum.
    float local_sum = 0.0f;
    for (uint i = tid; i < cols; i += tsize) {
        float e = exp(data[base + i] - row_max);
        data[base + i] = e;
        local_sum += e;
    }
    partial[tid] = (float)local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = 1.0f / partial[0];

    // Pass 3: normalize.
    for (uint i = tid; i < cols; i += tsize) {
        data[base + i] *= inv_sum;
    }
}

// `softmax_lastax` reading `src` and writing `data` — the same arithmetic in the
// same order, so bit-identical to Copy(src→data) + the in-place kernel, minus
// the copy's full read+write pass.
// Last-axis softmax, out of place, of `src` plus up to two broadcast
// addends: what attention computes as `softmax(q·kᵀ + bias + mask)`, with the
// adds folded in instead of each a full pass over the scores. Addend `a` is
// present when `ax.x` is 1; element `i` of the scores reads element
// `(i / (mid*post)) * post + i % post` of it (`mid = ax.y`, `post = ax.z`):
// a broadcast along one axis of size `mid` with `post` elements after it.
// `T` is the storage type (float, half); arithmetic is float. With no
// addends this is also the out-of-place f16 softmax, which used to need a
// copy in front of the in-place kernel.
template <typename T>
inline float softmax_add_load(device const T* src, device const T* add0, device const T* add1,
                              constant uint4& a0, constant uint4& a1, uint li) {
    float v = float(src[li]);
    if (a0.x != 0u) v += float(add0[(li / (a0.y * a0.z)) * a0.z + li % a0.z]);
    if (a1.x != 0u) v += float(add1[(li / (a1.y * a1.z)) * a1.z + li % a1.z]);
    return v;
}

template <typename T>
void softmax_lastax_add_impl(
    device const T* src, constant uint& cols, device T* dst,
    device const T* add0, device const T* add1,
    constant uint4& a0, constant uint4& a1,
    uint row, uint tid, uint tsize, threadgroup float* partial
) {
    uint base = row * cols;
#define load(i) softmax_add_load(src, add0, add1, a0, a1, base + (i))
    constexpr uint MAXV = 8;
    bool cached = cols <= MAXV * tsize;
    float v[MAXV];
    float local_max = -INFINITY;
    if (cached) {
        for (uint j = 0; j < MAXV; ++j) {
            uint i = tid + j * tsize;
            if (i < cols) {
                v[j] = load(i);
                local_max = max(local_max, v[j]);
            }
        }
    } else {
        for (uint i = tid; i < cols; i += tsize) local_max = max(local_max, load(i));
    }
    partial[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tsize / 2; st > 0; st /= 2) {
        if (tid < st) partial[tid] = max(partial[tid], partial[tid + st]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float local_sum = 0.0f;
    if (cached) {
        for (uint j = 0; j < MAXV; ++j) {
            uint i = tid + j * tsize;
            if (i < cols) {
                v[j] = exp(v[j] - row_max);
                local_sum += v[j];
            }
        }
    } else {
        for (uint i = tid; i < cols; i += tsize) local_sum += exp(load(i) - row_max);
    }
    partial[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tsize / 2; st > 0; st /= 2) {
        if (tid < st) partial[tid] += partial[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = 1.0f / partial[0];
    if (cached) {
        for (uint j = 0; j < MAXV; ++j) {
            uint i = tid + j * tsize;
            if (i < cols) dst[base + i] = T(v[j] * inv);
        }
    } else {
        for (uint i = tid; i < cols; i += tsize) dst[base + i] = T(exp(load(i) - row_max) * inv);
    }
#undef load
}

#define RLX_SOFTMAX_ADD_ARGS(T) \
    device const T* src [[buffer(0)]], constant uint& cols [[buffer(1)]], \
    device T* dst [[buffer(2)]], device const T* add0 [[buffer(3)]], \
    device const T* add1 [[buffer(4)]], constant uint4& a0 [[buffer(5)]], \
    constant uint4& a1 [[buffer(6)]], uint row [[threadgroup_position_in_grid]], \
    uint tid [[thread_position_in_threadgroup]], uint tsize [[threads_per_threadgroup]]

kernel void softmax_lastax_add(RLX_SOFTMAX_ADD_ARGS(float)) {
    threadgroup float partial[256];
    softmax_lastax_add_impl<float>(src, cols, dst, add0, add1, a0, a1, row, tid, tsize, partial);
}
kernel void softmax_lastax_add_h(RLX_SOFTMAX_ADD_ARGS(half)) {
    threadgroup float partial[256];
    softmax_lastax_add_impl<half>(src, cols, dst, add0, add1, a0, a1, row, tid, tsize, partial);
}

kernel void softmax_lastax_out(
    device const float* src [[buffer(0)]],
    constant uint& cols   [[buffer(1)]],
    device float* data    [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    // Each thread's elements (tid, tid+tsize, ...) are kept in registers when
    // the row fits (cols <= 8*tsize): one read of `src` and one write of `data`
    // instead of two reads + read-modify-write. Per-thread order and the tree
    // reductions are unchanged, so the bits are too.
    constexpr uint MAXV = 8;
    threadgroup float partial[256];
    uint base = row * cols;
    bool cached = cols <= MAXV * tsize;
    float v[MAXV];

    float local_max = -INFINITY;
    if (cached) {
        for (uint j = 0; j < MAXV; ++j) {
            uint i = tid + j * tsize;
            if (i < cols) {
                v[j] = src[base + i];
                local_max = max(local_max, v[j]);
            }
        }
    } else {
        for (uint i = tid; i < cols; i += tsize) {
            local_max = max(local_max, src[base + i]);
        }
    }
    partial[tid] = (float)local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] = max(partial[tid], partial[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = partial[0];
    // See `softmax_lastax`: `partial` is reused below.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    if (cached) {
        for (uint j = 0; j < MAXV; ++j) {
            uint i = tid + j * tsize;
            if (i < cols) {
                v[j] = exp(v[j] - row_max);
                local_sum += v[j];
            }
        }
    } else {
        for (uint i = tid; i < cols; i += tsize) {
            float e = exp(src[base + i] - row_max);
            data[base + i] = e;
            local_sum += e;
        }
    }
    partial[tid] = (float)local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = 1.0f / partial[0];

    if (cached) {
        for (uint j = 0; j < MAXV; ++j) {
            uint i = tid + j * tsize;
            if (i < cols) {
                data[base + i] = v[j] * inv_sum;
            }
        }
    } else {
        for (uint i = tid; i < cols; i += tsize) {
            data[base + i] *= inv_sum;
        }
    }
}

// Causal-bounded row softmax for the attention-backward score recompute. Row
// r = slot*sq + qi softmaxes over only its causal band [0, qi]; cols ki>qi are
// masked sentinels (-1e4) whose exp underflows to EXACTLY 0, so they contribute
// nothing to the row max/sum — making this bit-identical to `softmax_lastax` for
// the band that the consumers (attn_bwd dv/ds) actually read. Cols>qi are left
// untouched (never read). ~2× less work per row for causal prefill.
kernel void softmax_lastax_causal(
    device float* data    [[buffer(0)]],
    constant uint& cols   [[buffer(1)]],
    constant uint& sq     [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    threadgroup float partial[256];
    uint qi = row % sq;
    uint active = min(qi + 1u, cols);   // causal band [0, qi]
    uint base = row * cols;

    float local_max = -INFINITY;
    for (uint i = tid; i < active; i += tsize) {
        local_max = max(local_max, data[base + i]);
    }
    partial[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] = max(partial[tid], partial[tid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = partial[0];
    // `partial` is reused for the sum below and every thread has just read
    // `partial[0]`. Without this barrier a thread reaching the reuse first
    // overwrites `partial[0]` while another SIMD group is still reading
    // `row_max` from it — a threadgroup spans several SIMD groups, which
    // diverge freely, so the race is real and intermittent. The cross-entropy
    // softmax kernels below already carry this barrier.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint i = tid; i < active; i += tsize) {
        float e = exp(data[base + i] - row_max);
        data[base + i] = e;
        local_sum += e;
    }
    partial[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = 1.0f / partial[0];

    for (uint i = tid; i < active; i += tsize) {
        data[base + i] *= inv_sum;
    }
}

// Fused dense / soft-label softmax cross-entropy along the last axis.
// One threadgroup per row computes, numerically stably,
//   loss[n] = logsumexp(logits[n]) - Σ_c targets[n,c]·logits[n,c]
// via three threadgroup reductions (row max, Σexp, Σtargets·logits).
// `cols` is the class count C; output is one scalar per row.
kernel void softmax_cross_entropy_dense(
    device const float* logits  [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device float* out           [[buffer(2)]],
    constant uint& cols         [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    threadgroup float partial[256];
    uint base = row * cols;

    // Pass 1: row max for numerical stability.
    float local_max = -INFINITY;
    for (uint i = tid; i < cols; i += tsize) {
        local_max = max(local_max, logits[base + i]);
    }
    partial[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] = max(partial[tid], partial[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: Σ exp(x - max) and Σ targets·logits in one sweep.
    float local_sum = 0.0f;
    float local_dot = 0.0f;
    for (uint i = tid; i < cols; i += tsize) {
        float v = logits[base + i];
        local_sum += exp(v - row_max);
        local_dot += targets[base + i] * v;
    }
    partial[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum_exp = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    partial[tid] = local_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float dot = partial[0];

    if (tid == 0) {
        out[row] = (row_max + log(sum_exp)) - dot;
    }
}

// Softmax cross-entropy with integer labels (forward). One threadgroup per row.
// loss[row] = logsumexp(logits[row]) - logits[row, label]. Replaces the
// softmax + one-hot(compare/where) + gather decomposition on Metal.
kernel void softmax_cross_entropy_with_logits(
    device const float* logits [[buffer(0)]],
    device const float* labels [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant uint& cols        [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    threadgroup float partial[256];
    uint base = row * cols;

    float local_max = -INFINITY;
    for (uint i = tid; i < cols; i += tsize) local_max = max(local_max, logits[base + i]);
    partial[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] = max(partial[tid], partial[tid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint i = tid; i < cols; i += tsize) local_sum += exp(logits[base + i] - row_max);
    partial[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        uint label = (uint)labels[row];
        out[row] = (row_max + log(partial[0])) - logits[base + label];
    }
}

// Softmax cross-entropy backward (integer labels). One threadgroup per row.
// dlogits[row,k] = (softmax(logits[row])[k] - [k==label]) * d_loss[row].
kernel void softmax_cross_entropy_backward(
    device const float* logits [[buffer(0)]],
    device const float* labels [[buffer(1)]],
    device const float* d_loss [[buffer(2)]],
    device float* dlogits      [[buffer(3)]],
    constant uint& cols        [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    threadgroup float partial[256];
    uint base = row * cols;

    float local_max = -INFINITY;
    for (uint i = tid; i < cols; i += tsize) local_max = max(local_max, logits[base + i]);
    partial[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] = max(partial[tid], partial[tid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint i = tid; i < cols; i += tsize) local_sum += exp(logits[base + i] - row_max);
    partial[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = 1.0f / partial[0];
    float scale = d_loss[row];
    uint label = (uint)labels[row];
    for (uint k = tid; k < cols; k += tsize) {
        float p = exp(logits[base + k] - row_max) * inv_sum;
        dlogits[base + k] = (p - (k == label ? 1.0f : 0.0f)) * scale;
    }
}

// Embedding lookup: out[i, .] = table[idx[i], .]
// table: [vocab, trailing], idx: [num_idx], out: [num_idx, trailing]
kernel void gather_axis0(
    device const float* table [[buffer(0)]],
    device const float* idx   [[buffer(1)]],
    device float* out         [[buffer(2)]],
    constant uint& num_idx    [[buffer(3)]],
    constant uint& trailing   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.y;
    uint j = gid.x;
    if (i >= num_idx || j >= trailing) return;
    uint row = uint(idx[i]);
    out[i * trailing + j] = table[row * trailing + j];
}

// Narrow / slice along last axis. src is [outer, src_axis], dst is [outer, len].
// Each invocation copies one (outer, j) element.
kernel void narrow_lastax(
    device const char* arena_src [[buffer(0)]],
    device char* arena_dst       [[buffer(1)]],
    constant uint& outer    [[buffer(2)]],
    constant uint& src_axis [[buffer(3)]],
    constant uint& start    [[buffer(4)]],
    constant uint& len      [[buffer(5)]],
    constant ulong& src_byte_off [[buffer(6)]],
    constant ulong& dst_byte_off [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // Task #50: > 4 GB activations need ulong byte offsets.
    device const float* src = (device const float*)(arena_src + src_byte_off);
    device float* dst       = (device float*)(arena_dst + dst_byte_off);
    uint i = gid.y;
    uint j = gid.x;
    if (i >= outer || j >= len) return;
    dst[i * len + j] = src[i * src_axis + start + j];
}

// Vectorized narrow for aligned shapes: src/dst treated as packed_float4.
// Requirements (enforced in encoder): start, src_axis, len are divisible by 4.
kernel void narrow_lastax4(
    device const char* arena_src    [[buffer(0)]],
    device char* arena_dst          [[buffer(1)]],
    constant uint& outer            [[buffer(2)]],
    constant uint& src_axis4        [[buffer(3)]],
    constant uint& start4           [[buffer(4)]],
    constant uint& len4             [[buffer(5)]],
    constant ulong& src_byte_off    [[buffer(6)]],
    constant ulong& dst_byte_off    [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    device const packed_float4* src = (device const packed_float4*)(arena_src + src_byte_off);
    device packed_float4* dst       = (device packed_float4*)(arena_dst + dst_byte_off);
    uint i = gid.y;
    uint j4 = gid.x;
    if (i >= outer || j4 >= len4) return;
    dst[i * len4 + j4] = src[i * src_axis4 + start4 + j4];
}

// `dst` widened to ulong (task #50: ≥4 GB models have activation byte
// offsets that exceed u32 — truncated wrap-around made K_rep narrows
// write to the wrong slot and SDPA saw all-zero K_rep).
struct NarrowSeg {
    ulong dst;
    uint start;
    uint len;
};

// Concat VJP: multiple last-axis slices from one source in one dispatch.
kernel void split_lastax(
    device const char* arena_src [[buffer(0)]],
    device char* arena    [[buffer(1)]],
    constant uint& outer    [[buffer(2)]],
    constant uint& src_axis [[buffer(3)]],
    constant uint& num_seg  [[buffer(4)]],
    constant NarrowSeg* segs [[buffer(5)]],
    constant ulong& src_byte_off [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    device const float* src = (device const float*)(arena_src + src_byte_off);
    uint s = gid.z;
    uint i = gid.y;
    uint j = gid.x;
    if (s >= num_seg) return;
    NarrowSeg seg = segs[s];
    if (i >= outer || j >= seg.len) return;
    device float* dst = (device float*)(arena + seg.dst);
    dst[i * seg.len + j] = src[i * src_axis + seg.start + j];
}

kernel void split_lastax4(
    device const char* arena_src    [[buffer(0)]],
    device char* arena            [[buffer(1)]],
    constant uint& outer            [[buffer(2)]],
    constant uint& src_axis4        [[buffer(3)]],
    constant uint& num_seg          [[buffer(4)]],
    constant NarrowSeg* segs        [[buffer(5)]],
    constant ulong& src_byte_off    [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    device const packed_float4* src = (device const packed_float4*)(arena_src + src_byte_off);
    uint s = gid.z;
    uint i = gid.y;
    uint j4 = gid.x;
    if (s >= num_seg) return;
    NarrowSeg seg = segs[s];
    uint len4 = seg.len / 4u;
    if (i >= outer || j4 >= len4) return;
    device packed_float4* dst = (device packed_float4*)(arena + seg.dst);
    uint start4 = seg.start / 4u;
    dst[i * len4 + j4] = src[i * src_axis4 + start4 + j4];
}

// Concat segment: copy one [outer, src_axis] tensor into [outer, dst_axis]
// at the column slice [dst_col .. dst_col + src_axis]. Multi-input concat
// = N dispatches of this kernel, one per source. Mirror of narrow_lastax.
kernel void concat_segment_lastax(
    device const char* arena_src [[buffer(0)]],
    device char* arena_dst       [[buffer(1)]],
    constant uint& outer    [[buffer(2)]],
    constant uint& src_axis [[buffer(3)]],
    constant uint& dst_axis [[buffer(4)]],
    constant uint& dst_col  [[buffer(5)]],
    constant ulong& src_byte_off [[buffer(6)]],
    constant ulong& dst_byte_off [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // Task #50: large set_buffer offsets silently lose kernel writes on
    // M-series — bind arena base and apply byte offsets here.
    device const float* src = (device const float*)(arena_src + src_byte_off);
    device float* dst       = (device float*)(arena_dst + dst_byte_off);
    uint i = gid.y;
    uint j = gid.x;
    if (i >= outer || j >= src_axis) return;
    dst[i * dst_axis + dst_col + j] = src[i * src_axis + j];
}

kernel void concat_segment_lastax4(
    device const char* arena_src [[buffer(0)]],
    device char* arena_dst       [[buffer(1)]],
    constant uint& outer            [[buffer(2)]],
    constant uint& src_axis4        [[buffer(3)]],
    constant uint& dst_axis4        [[buffer(4)]],
    constant uint& dst_col4         [[buffer(5)]],
    constant ulong& src_byte_off [[buffer(6)]],
    constant ulong& dst_byte_off [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    device const packed_float4* src = (device const packed_float4*)(arena_src + src_byte_off);
    device packed_float4* dst       = (device packed_float4*)(arena_dst + dst_byte_off);
    uint i = gid.y;
    uint j4 = gid.x;
    if (i >= outer || j4 >= src_axis4) return;
    dst[i * dst_axis4 + dst_col4 + j4] = src[i * src_axis4 + j4];
}

// `src` widened to ulong (task #50: ≥4 GB models have activation byte
// offsets > u32 — truncated wrap-around made `repeat_kv` write the wrong
// slot and SDPA saw all-zero K_rep).
struct ConcatSeg {
    ulong src;
    uint dst_col;
    uint len;
};

kernel void concat_lastax_multi(
    device char* arena       [[buffer(0)]],
    constant ulong& dst_byte [[buffer(1)]],
    constant uint& outer     [[buffer(2)]],
    constant uint& dst_axis  [[buffer(3)]],
    constant uint& num_seg   [[buffer(4)]],
    constant ConcatSeg* segs [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint s = gid.z;
    uint i = gid.y;
    uint j = gid.x;
    if (s >= num_seg) return;
    ConcatSeg seg = segs[s];
    if (i >= outer || j >= seg.len) return;
    device const float* src = (device const float*)(arena + seg.src);
    device float* dst = (device float*)(arena + dst_byte);
    dst[i * dst_axis + seg.dst_col + j] = src[i * seg.len + j];
}

kernel void concat_lastax_multi4(
    device char* arena       [[buffer(0)]],
    constant ulong& dst_byte [[buffer(1)]],
    constant uint& outer     [[buffer(2)]],
    constant uint& dst_axis4 [[buffer(3)]],
    constant uint& num_seg   [[buffer(4)]],
    constant ConcatSeg* segs [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint s = gid.z;
    uint i = gid.y;
    uint j4 = gid.x;
    if (s >= num_seg) return;
    ConcatSeg seg = segs[s];
    uint len4 = seg.len / 4u;
    if (i >= outer || j4 >= len4) return;
    device const packed_float4* src =
        (device const packed_float4*)(arena + seg.src);
    device packed_float4* dst =
        (device packed_float4*)(arena + dst_byte);
    uint dst_col4 = seg.dst_col / 4u;
    dst[i * dst_axis4 + dst_col4 + j4] = src[i * len4 + j4];
}

kernel void concat_segment_lastax_h(
    device const char* arena_src [[buffer(0)]],
    device char* arena_dst       [[buffer(1)]],
    constant uint& outer    [[buffer(2)]],
    constant uint& src_axis [[buffer(3)]],
    constant uint& dst_axis [[buffer(4)]],
    constant uint& dst_col  [[buffer(5)]],
    constant ulong& src_byte_off [[buffer(6)]],
    constant ulong& dst_byte_off [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    device const half* src = (device const half*)(arena_src + src_byte_off);
    device half* dst       = (device half*)(arena_dst + dst_byte_off);
    uint i = gid.y;
    uint j = gid.x;
    if (i >= outer || j >= src_axis) return;
    dst[i * dst_axis + dst_col + j] = src[i * src_axis + j];
}

// Mid-axis concat (inner > 1): copy one segment src[outer][src_axis][inner]
// into dst[outer][dst_axis][inner] starting at axis offset `dst_col`. One 1D
// dispatch per segment, encoded into the live command buffer (NO commit/wait)
// — the host-copy fallback used to commit+wait per concat, serializing a
// decode step into ~100 tiny GPU submissions (the dominant cost on GGUF KV
// caches). `arena` bound at 0 + ulong byte offsets so it is correct on
// >4 GiB arenas (task #50). Generic: subsumes last-axis concat when inner==1.
// Mid-axis concat segment kernels, one per (input, output) precision pair —
// generated from CONCAT_MIDAXIS_SEG_TMPL by `concat_midaxis_variant!`. The
// converting variants (f32→f16 / f16→f32) let a concat with a mismatched-dtype
// input (e.g. an f32 `k_rope` into the f16 KV concat) convert on write instead
// of reading the source bytes at the wrong width (→ inf/NaN saturation).
// @@RLX_CONCAT_MIDAXIS@@

// Fused residual + LN: out = LN(x + residual + bias, gamma, beta)
// (bias is broadcast per row; pass empty/null offset for no-bias variant)
kernel void fused_residual_ln(
    device const float* x      [[buffer(0)]],
    device const float* res    [[buffer(1)]],
    device const float* gamma  [[buffer(2)]],
    device const float* beta   [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& h           [[buffer(5)]],
    constant float& eps        [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    threadgroup float partial_sum[256];
    threadgroup float partial_sumsq[256];

    // Pass 1: compute (x + res) on the fly, accumulate sum/sumsq
    float local_sum = 0.0;
    float local_sumsq = 0.0;
    for (uint i = tid; i < h; i += tsize) {
        float v = x[row * h + i] + res[row * h + i];
        local_sum += v;
        local_sumsq += v * v;
    }
    partial_sum[tid] = local_sum;
    partial_sumsq[tid] = local_sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_sum[tid] += partial_sum[tid + stride];
            partial_sumsq[tid] += partial_sumsq[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float mean = partial_sum[0] / float(h);
    float var = fmax(0.0f, partial_sumsq[0] / float(h) - mean * mean);
    float inv_std = rsqrt(var + eps);

    // Pass 2: write normalized output
    for (uint i = tid; i < h; i += tsize) {
        float v = x[row * h + i] + res[row * h + i];
        out[row * h + i] = (v - mean) * inv_std * gamma[i] + beta[i];
    }
}

// DiT adaLN-Zero: out = norm(x) * (1 + scale) + shift
// scale/shift broadcast over leading dims (typically [B,1,D] over [B,S,D]).
// `layer_norm != 0` → mean-subtract; else RMS only.
// Packed lead dims: [lead_rank, x_lead[8], mod_lead[8]] as 17 uints.
kernel void ada_layer_norm(
    device const float* x      [[buffer(0)]],
    device const float* scale  [[buffer(1)]],
    device const float* shift  [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant uint& h           [[buffer(4)]],
    constant float& eps        [[buffer(5)]],
    constant uint& layer_norm  [[buffer(6)]],
    constant uint* lead_pack   [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    uint lead_rank = lead_pack[0];
    // Decode `row` into a multi-index over x_lead; fold into mod base offset.
    uint rem = row;
    uint mod_base = 0;
    uint mod_stride = h;
    for (int j = int(lead_rank) - 1; j >= 0; --j) {
        uint xd = lead_pack[1 + j];
        if (xd == 0u) { xd = 1u; }
        uint xi = rem % xd;
        rem /= xd;
        uint md = lead_pack[9 + j];
        if (md == 0u) { md = 1u; }
        if (md != 1u) {
            mod_base += xi * mod_stride;
        }
        mod_stride *= md;
    }

    threadgroup float partial_sum[256];
    threadgroup float partial_sumsq[256];

    float local_sum = 0.0;
    float local_sumsq = 0.0;
    for (uint i = tid; i < h; i += tsize) {
        float v = x[row * h + i];
        local_sum += v;
        local_sumsq += v * v;
    }
    partial_sum[tid] = local_sum;
    partial_sumsq[tid] = local_sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_sum[tid] += partial_sum[tid + stride];
            partial_sumsq[tid] += partial_sumsq[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float mean = 0.0;
    float inv;
    if (layer_norm != 0u) {
        mean = partial_sum[0] / float(h);
        float var = fmax(0.0f, partial_sumsq[0] / float(h) - mean * mean);
        inv = rsqrt(var + eps);
    } else {
        float ms = partial_sumsq[0] / float(h);
        inv = rsqrt(ms + eps);
    }

    for (uint i = tid; i < h; i += tsize) {
        float n = (x[row * h + i] - mean) * inv;
        out[row * h + i] = n * (1.0f + scale[mod_base + i]) + shift[mod_base + i];
    }
}

// f16 DiT adaLN — accumulate in f32, store half.
kernel void ada_layer_norm_h(
    device const half* x      [[buffer(0)]],
    device const half* scale  [[buffer(1)]],
    device const half* shift  [[buffer(2)]],
    device half* out          [[buffer(3)]],
    constant uint& h           [[buffer(4)]],
    constant float& eps        [[buffer(5)]],
    constant uint& layer_norm  [[buffer(6)]],
    constant uint* lead_pack   [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    uint lead_rank = lead_pack[0];
    uint rem = row;
    uint mod_base = 0;
    uint mod_stride = h;
    for (int j = int(lead_rank) - 1; j >= 0; --j) {
        uint xd = lead_pack[1 + j];
        if (xd == 0u) { xd = 1u; }
        uint xi = rem % xd;
        rem /= xd;
        uint md = lead_pack[9 + j];
        if (md == 0u) { md = 1u; }
        if (md != 1u) {
            mod_base += xi * mod_stride;
        }
        mod_stride *= md;
    }

    threadgroup float partial_sum[256];
    threadgroup float partial_sumsq[256];

    float local_sum = 0.0;
    float local_sumsq = 0.0;
    for (uint i = tid; i < h; i += tsize) {
        float v = float(x[row * h + i]);
        local_sum += v;
        local_sumsq += v * v;
    }
    partial_sum[tid] = local_sum;
    partial_sumsq[tid] = local_sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_sum[tid] += partial_sum[tid + stride];
            partial_sumsq[tid] += partial_sumsq[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float mean = 0.0;
    float inv;
    if (layer_norm != 0u) {
        mean = partial_sum[0] / float(h);
        float var = fmax(0.0f, partial_sumsq[0] / float(h) - mean * mean);
        inv = rsqrt(var + eps);
    } else {
        float ms = partial_sumsq[0] / float(h);
        inv = rsqrt(ms + eps);
    }

    for (uint i = tid; i < h; i += tsize) {
        float n = (float(x[row * h + i]) - mean) * inv;
        out[row * h + i] = half(n * (1.0f + float(scale[mod_base + i])) + float(shift[mod_base + i]));
    }
}

// DiT gated residual: out = x + gate * y  (gate broadcasts like adaLN scale).
// lead_pack: [lead_rank, x_lead[8], gate_lead[8]].
kernel void gated_residual(
    device const float* x      [[buffer(0)]],
    device const float* y      [[buffer(1)]],
    device const float* gate   [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant uint& h           [[buffer(4)]],
    constant uint* lead_pack   [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint lead_rank = lead_pack[0];
    uint row = gid / h;
    uint col = gid % h;
    uint rem = row;
    uint gate_base = 0;
    uint gate_stride = h;
    for (int j = int(lead_rank) - 1; j >= 0; --j) {
        uint xd = lead_pack[1 + j];
        if (xd == 0u) { xd = 1u; }
        uint xi = rem % xd;
        rem /= xd;
        uint gd = lead_pack[9 + j];
        if (gd == 0u) { gd = 1u; }
        if (gd != 1u) {
            gate_base += xi * gate_stride;
        }
        gate_stride *= gd;
    }
    uint i = row * h + col;
    out[i] = x[i] + gate[gate_base + col] * y[i];
}

kernel void gated_residual_h(
    device const half* x      [[buffer(0)]],
    device const half* y      [[buffer(1)]],
    device const half* gate   [[buffer(2)]],
    device half* out          [[buffer(3)]],
    constant uint& h           [[buffer(4)]],
    constant uint* lead_pack   [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint lead_rank = lead_pack[0];
    uint row = gid / h;
    uint col = gid % h;
    uint rem = row;
    uint gate_base = 0;
    uint gate_stride = h;
    for (int j = int(lead_rank) - 1; j >= 0; --j) {
        uint xd = lead_pack[1 + j];
        if (xd == 0u) { xd = 1u; }
        uint xi = rem % xd;
        rem /= xd;
        uint gd = lead_pack[9 + j];
        if (gd == 0u) { gd = 1u; }
        if (gd != 1u) {
            gate_base += xi * gate_stride;
        }
        gate_stride *= gd;
    }
    uint i = row * h + col;
    out[i] = half(float(x[i]) + float(gate[gate_base + col]) * float(y[i]));
}

// Packed DiT gated residual backward: out = [dx ∥ dy ∥ dgate] (1-D).
// Threadgroups = mod_rows (unique gate rows); each TG owns one gate slice
// and loops `seq_per_mod` x-rows that share it (DiT [B,S,D] / [B,1,D]).
kernel void gated_residual_backward(
    device const float* y       [[buffer(0)]],
    device const float* gate    [[buffer(1)]],
    device const float* dy      [[buffer(2)]],
    device float* packed        [[buffer(3)]],
    constant uint& h            [[buffer(4)]],
    constant uint& seq_per_mod  [[buffer(5)]],
    constant uint& mod_rows     [[buffer(6)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    if (m >= mod_rows) return;
    uint nx = mod_rows * seq_per_mod * h;
    uint gate_base = m * h;
    device float* dx = packed;
    device float* dy_out = packed + nx;
    device float* dgate = packed + 2 * nx;

    for (uint i = tid; i < h; i += tsize) {
        float acc = 0.0f;
        for (uint s = 0; s < seq_per_mod; s++) {
            uint row = m * seq_per_mod + s;
            uint idx = row * h + i;
            float g = gate[gate_base + i];
            float d = dy[idx];
            dx[idx] = d;
            dy_out[idx] = d * g;
            acc += d * y[idx];
        }
        dgate[gate_base + i] = acc;
    }
}

kernel void gated_residual_backward_h(
    device const half* y       [[buffer(0)]],
    device const half* gate    [[buffer(1)]],
    device const half* dy      [[buffer(2)]],
    device half* packed        [[buffer(3)]],
    constant uint& h            [[buffer(4)]],
    constant uint& seq_per_mod  [[buffer(5)]],
    constant uint& mod_rows     [[buffer(6)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    if (m >= mod_rows) return;
    uint nx = mod_rows * seq_per_mod * h;
    uint gate_base = m * h;
    device half* dx = packed;
    device half* dy_out = packed + nx;
    device half* dgate = packed + 2 * nx;

    for (uint i = tid; i < h; i += tsize) {
        float acc = 0.0f;
        for (uint s = 0; s < seq_per_mod; s++) {
            uint row = m * seq_per_mod + s;
            uint idx = row * h + i;
            float g = float(gate[gate_base + i]);
            float d = float(dy[idx]);
            dx[idx] = half(d);
            dy_out[idx] = half(d * g);
            acc += d * float(y[idx]);
        }
        dgate[gate_base + i] = half(acc);
    }
}

// Packed AdaLayerNorm backward: out = [dx ∥ dscale ∥ dshift] (1-D).
// Same launch geometry as gated_residual_backward.
kernel void ada_layer_norm_backward(
    device const float* x       [[buffer(0)]],
    device const float* scale   [[buffer(1)]],
    device const float* dy      [[buffer(2)]],
    device float* packed        [[buffer(3)]],
    constant uint& h            [[buffer(4)]],
    constant float& eps         [[buffer(5)]],
    constant uint& layer_norm   [[buffer(6)]],
    constant uint& seq_per_mod  [[buffer(7)]],
    constant uint& mod_rows     [[buffer(8)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    if (m >= mod_rows) return;
    uint nx = mod_rows * seq_per_mod * h;
    uint mod_len = mod_rows * h;
    uint mod_base = m * h;
    device float* dx = packed;
    device float* dscale = packed + nx;
    device float* dshift = packed + nx + mod_len;

    threadgroup float partial_sum[256];
    threadgroup float partial_sumsq[256];

    // Zero modulation grads for this slice.
    for (uint i = tid; i < h; i += tsize) {
        dscale[mod_base + i] = 0.0f;
        dshift[mod_base + i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device);

    float inv_h = 1.0f / float(h);
    for (uint s = 0; s < seq_per_mod; s++) {
        uint row = m * seq_per_mod + s;

        float local_sum = 0.0f;
        float local_sumsq = 0.0f;
        for (uint i = tid; i < h; i += tsize) {
            float v = x[row * h + i];
            local_sum += v;
            local_sumsq += v * v;
        }
        partial_sum[tid] = local_sum;
        partial_sumsq[tid] = local_sumsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = tsize / 2; stride > 0; stride /= 2) {
            if (tid < stride) {
                partial_sum[tid] += partial_sum[tid + stride];
                partial_sumsq[tid] += partial_sumsq[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mean = 0.0f;
        float inv;
        if (layer_norm != 0u) {
            mean = partial_sum[0] * inv_h;
            float var = fmax(0.0f, partial_sumsq[0] * inv_h - mean * mean);
            inv = rsqrt(var + eps);
        } else {
            inv = rsqrt(partial_sumsq[0] * inv_h + eps);
        }

        // First pass: accumulate dscale/dshift and reduction stats for dx.
        float local_sy = 0.0f;
        float local_sxh = 0.0f;
        for (uint i = tid; i < h; i += tsize) {
            float n = (x[row * h + i] - mean) * inv;
            float d = dy[row * h + i];
            float sc = scale[mod_base + i];
            float sy = d * (1.0f + sc);
            dscale[mod_base + i] += d * n;
            dshift[mod_base + i] += d;
            local_sy += sy;
            local_sxh += sy * n;
        }
        // Barrier before `partial*` is reused for the next reduction: every
        // thread has just read slot 0, and a threadgroup spans several SIMD
        // groups that diverge freely, so without this one group can overwrite
        // slot 0 while another is still reading it. Intermittent by nature.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        partial_sum[tid] = local_sy;
        partial_sumsq[tid] = local_sxh;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = tsize / 2; stride > 0; stride /= 2) {
            if (tid < stride) {
                partial_sum[tid] += partial_sum[tid + stride];
                partial_sumsq[tid] += partial_sumsq[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float m_sy = partial_sum[0] * inv_h;
        float m_sxh = partial_sumsq[0] * inv_h;

        for (uint i = tid; i < h; i += tsize) {
            float n = (x[row * h + i] - mean) * inv;
            float d = dy[row * h + i];
            float sc = scale[mod_base + i];
            float sy = d * (1.0f + sc);
            if (layer_norm != 0u) {
                dx[row * h + i] = inv * (sy - m_sy - n * m_sxh);
            } else {
                float n_rms = x[row * h + i] * inv;
                dx[row * h + i] = inv * (sy - n_rms * m_sxh);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ada_layer_norm_backward_h(
    device const half* x       [[buffer(0)]],
    device const half* scale   [[buffer(1)]],
    device const half* dy      [[buffer(2)]],
    device half* packed        [[buffer(3)]],
    constant uint& h            [[buffer(4)]],
    constant float& eps         [[buffer(5)]],
    constant uint& layer_norm   [[buffer(6)]],
    constant uint& seq_per_mod  [[buffer(7)]],
    constant uint& mod_rows     [[buffer(8)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    if (m >= mod_rows) return;
    uint nx = mod_rows * seq_per_mod * h;
    uint mod_len = mod_rows * h;
    uint mod_base = m * h;
    device half* dx = packed;
    device half* dscale = packed + nx;
    device half* dshift = packed + nx + mod_len;

    threadgroup float partial_sum[256];
    threadgroup float partial_sumsq[256];

    for (uint i = tid; i < h; i += tsize) {
        dscale[mod_base + i] = half(0.0h);
        dshift[mod_base + i] = half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_device);

    float inv_h = 1.0f / float(h);
    for (uint s = 0; s < seq_per_mod; s++) {
        uint row = m * seq_per_mod + s;

        float local_sum = 0.0f;
        float local_sumsq = 0.0f;
        for (uint i = tid; i < h; i += tsize) {
            float v = float(x[row * h + i]);
            local_sum += v;
            local_sumsq += v * v;
        }
        partial_sum[tid] = local_sum;
        partial_sumsq[tid] = local_sumsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = tsize / 2; stride > 0; stride /= 2) {
            if (tid < stride) {
                partial_sum[tid] += partial_sum[tid + stride];
                partial_sumsq[tid] += partial_sumsq[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mean = 0.0f;
        float inv;
        if (layer_norm != 0u) {
            mean = partial_sum[0] * inv_h;
            float var = fmax(0.0f, partial_sumsq[0] * inv_h - mean * mean);
            inv = rsqrt(var + eps);
        } else {
            inv = rsqrt(partial_sumsq[0] * inv_h + eps);
        }

        float local_sy = 0.0f;
        float local_sxh = 0.0f;
        for (uint i = tid; i < h; i += tsize) {
            float n = (float(x[row * h + i]) - mean) * inv;
            float d = float(dy[row * h + i]);
            float sc = float(scale[mod_base + i]);
            float sy = d * (1.0f + sc);
            dscale[mod_base + i] = half(float(dscale[mod_base + i]) + d * n);
            dshift[mod_base + i] = half(float(dshift[mod_base + i]) + d);
            local_sy += sy;
            local_sxh += sy * n;
        }
        // Barrier before `partial*` is reused for the next reduction: every
        // thread has just read slot 0, and a threadgroup spans several SIMD
        // groups that diverge freely, so without this one group can overwrite
        // slot 0 while another is still reading it. Intermittent by nature.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        partial_sum[tid] = local_sy;
        partial_sumsq[tid] = local_sxh;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = tsize / 2; stride > 0; stride /= 2) {
            if (tid < stride) {
                partial_sum[tid] += partial_sum[tid + stride];
                partial_sumsq[tid] += partial_sumsq[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float m_sy = partial_sum[0] * inv_h;
        float m_sxh = partial_sumsq[0] * inv_h;

        for (uint i = tid; i < h; i += tsize) {
            float n = (float(x[row * h + i]) - mean) * inv;
            float d = float(dy[row * h + i]);
            float sc = float(scale[mod_base + i]);
            float sy = d * (1.0f + sc);
            if (layer_norm != 0u) {
                dx[row * h + i] = half(inv * (sy - m_sy - n * m_sxh));
            } else {
                float n_rms = float(x[row * h + i]) * inv;
                dx[row * h + i] = half(inv * (sy - n_rms * m_sxh));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused residual + RMSNorm: out = RmsNorm(x + residual, gamma, beta).
// Arena + byte offsets (task #50) — `set_buffer(..., large_offset)` silently
// drops writes on M-series for big Qwen3.5 / Bonsai arenas.
kernel void fused_residual_rms_norm(
    device const char* arena   [[buffer(0)]],
    constant ulong& x_off      [[buffer(1)]],
    constant ulong& res_off    [[buffer(2)]],
    constant ulong& g_off      [[buffer(3)]],
    constant ulong& b_off      [[buffer(4)]],
    constant ulong& out_off    [[buffer(5)]],
    constant uint& h           [[buffer(6)]],
    constant float& eps        [[buffer(7)]],
    constant ulong& sum_off    [[buffer(8)]],   // dual output: pre-norm sum (x+res), 0 = disabled
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    device const float* x = (device const float*)(arena + x_off);
    device const float* res = (device const float*)(arena + res_off);
    device const float* gamma = (device const float*)(arena + g_off);
    device const float* beta = (device const float*)(arena + b_off);
    device float* out = (device float*)(arena + out_off);
    device float* sum = (sum_off != 0) ? (device float*)(arena + sum_off) : (device float*)0;
    threadgroup float partial_sumsq[256];
    float local_sumsq = 0.0;
    for (uint i = tid; i < h; i += tsize) {
        float v = x[row * h + i] + res[row * h + i];
        local_sumsq += v * v;
        if (sum != 0) sum[row * h + i] = v;   // emit the residual sum for the skip stream
    }
    partial_sumsq[tid] = local_sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_sumsq[tid] += partial_sumsq[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(partial_sumsq[0] / float(h) + eps);
    for (uint i = tid; i < h; i += tsize) {
        float v = x[row * h + i] + res[row * h + i];
        out[row * h + i] = v * inv_rms * gamma[i] + beta[i];
    }
}

// Packed SDPA byte offsets (task #50: lets the kernel reach activations
// that sit past 4 GB in the arena without needing `set_buffer(... ,large)`,
// which silently dropped kernel writes on M-series).
struct SdpaOffsets {
    ulong q;
    ulong k;
    ulong v;
    ulong m;
    ulong o;
    // GQA/MQA: K/V head count (equals `heads` for MHA). Packed here so we
    // don't need a 7th set_bytes slot past the Metal arg-table quirk.
    uint kv_heads;
    // V/output per-head width. Equals `head_dim` for symmetric SDPA; smaller
    // for asymmetric MLA (DeepSeek/Kimi qk=192, v=128). Packed into the high
    // 32 bits of the kv_heads slot on the host side. 0 ⇒ fall back to head_dim.
    uint v_head_dim;
};

// Q/K/V offset helpers — BSNH [B, L, H*D] vs BHSD [B, H, L, D].
static inline uint qkv_q_offset(
    uint bi, uint hi, uint qi,
    uint heads, uint seq_q, uint head_dim, uint q_stride, uint bhsd
) {
    if (bhsd != 0u) {
        return bi * heads * seq_q * head_dim + hi * seq_q * head_dim + qi * head_dim;
    }
    uint hs = heads * head_dim;
    return bi * q_stride * hs + qi * hs + hi * head_dim;
}
static inline uint qkv_kv_offset(
    uint bi, uint hi, uint ki,
    uint heads, uint kv_heads, uint seq_k, uint head_dim, uint k_stride, uint bhsd
) {
    // Map query head → shared KV head (GQA/MQA). MHA: kv_heads == heads.
    uint nkv = (kv_heads == 0u) ? heads : kv_heads;
    uint group = heads / nkv;
    uint hi_kv = (group > 1u) ? (hi / group) : hi;
    if (bhsd != 0u) {
        return bi * nkv * seq_k * head_dim + hi_kv * seq_k * head_dim + ki * head_dim;
    }
    uint hs = nkv * head_dim;
    return bi * k_stride * hs + ki * hs + hi_kv * head_dim;
}
// V read offset — like qkv_kv_offset but the per-head width is `v_head_dim`
// (asymmetric MLA). Reduces exactly to qkv_kv_offset when v_head_dim==head_dim.
static inline uint qkv_v_offset(
    uint bi, uint hi, uint ki,
    uint heads, uint kv_heads, uint seq_k, uint v_head_dim, uint k_stride, uint bhsd
) {
    uint nkv = (kv_heads == 0u) ? heads : kv_heads;
    uint group = heads / nkv;
    uint hi_kv = (group > 1u) ? (hi / group) : hi;
    if (bhsd != 0u) {
        return bi * nkv * seq_k * v_head_dim + hi_kv * seq_k * v_head_dim + ki * v_head_dim;
    }
    uint hs = nkv * v_head_dim;
    return bi * k_stride * hs + ki * hs + hi_kv * v_head_dim;
}
// Output write offset — the attention output row is `heads * v_head_dim` wide
// (asymmetric MLA). Reduces exactly to qkv_q_offset when v_head_dim==head_dim.
static inline uint qkv_out_offset(
    uint bi, uint hi, uint qi,
    uint heads, uint seq_q, uint v_head_dim, uint q_stride, uint bhsd
) {
    if (bhsd != 0u) {
        return bi * heads * seq_q * v_head_dim + hi * seq_q * v_head_dim + qi * v_head_dim;
    }
    uint hs = heads * v_head_dim;
    return bi * q_stride * hs + qi * hs + hi * v_head_dim;
}

// Multi-head SDPA: attention(Q, K, V, mask) → out
// Shapes: Q/out [batch, seq_q, heads*head_dim]; K/V [batch, seq_k, heads*head_dim]
// One threadgroup per (batch, head). Each TG computes [seq_q, seq_k] scores
// in threadgroup memory (seq_q * seq_k ≤ 64*64), applies softmax, then
// accumulates scores @ V.
kernel void sdpa(
    device const float* arena_q   [[buffer(0)]],
    device const float* arena_k   [[buffer(1)]],
    device const float* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch      [[buffer(5)]],
    constant uint& seq_q      [[buffer(6)]],
    constant uint& heads      [[buffer(7)]],
    constant uint& head_dim   [[buffer(8)]],
    constant uint& q_stride   [[buffer(9)]],
    constant uint& mask_kind  [[buffer(10)]],
    constant uint& seq_k      [[buffer(11)]],
    constant uint& k_stride   [[buffer(12)]],
    constant uint& bhsd       [[buffer(13)]],
    constant uint& window     [[buffer(14)]],
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    // Byte offsets relative to the arena buffer, packed as one struct.
    // For ≥4 GB models the activation byte offsets exceed u32 — and Metal
    // silently drops kernel writes when `set_buffer` is called with
    // `offset > 4 GB`. Binding all five buffers to `offset=0` and adding
    // the offsets here is the workaround proven by the dequant kernel
    // (works for offsets ≥ 14 GB). One inline-constant slot for all five
    // (task #50).
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint tsize  [[threads_per_threadgroup]]
) {
    ulong q_byte_off = byte_offs.q;
    ulong k_byte_off = byte_offs.k;
    ulong v_byte_off = byte_offs.v;
    ulong m_byte_off = byte_offs.m;
    ulong o_byte_off = byte_offs.o;
    device const float* Q = (device const float*)((device const char*)arena_q + q_byte_off);
    device const float* K = (device const float*)((device const char*)arena_k + k_byte_off);
    device const float* V = (device const float*)((device const char*)arena_v + v_byte_off);
    device const float* M = (device const float*)((device const char*)arena_m + m_byte_off);
    device float* OUT     = (device float*)((device char*)arena_o + o_byte_off);
    // mask_kind:
    //   0 = None           (no masking)
    //   1 = Causal         (mask ki > (seq_k - seq_q) + qi)
    //   2 = Custom         (column-wise binary mask buffer M; 0 = padded)
    //   4 = SlidingWindow  (visible range [abs_q - window, abs_q],
    //                       absolute positions so decode w/ cached K/V works)
    threadgroup float scores[64 * 64];   // up to seq_q * seq_k = 4096
    threadgroup float row_max;
    threadgroup float row_sum;

    // Linearized: tgid_x = bi * heads + hi
    uint bi = tgid_x / heads;
    uint hi = tgid_x % heads;
    if (bi >= batch) return;

    // `score_scale` is the host-provided multiplier (Gemma 4 sets 1.0
    // because Q is per-head RMS-normed before attention). Sentinel `0.0`
    // means "use the relaxed-precision default `1/sqrt(head_dim)`".
    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(head_dim));
    // Gemma 2 carries an attention-logit softcap (50.0); Gemma 4 sets 0.
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint q_offset = seq_k - seq_q;


    // 1. Compute scores[qi, ki] = scale * (Q[bi, qi, hi*dh:] · K[bi, ki, hi*dh:]) + mask.
    uint total = seq_q * seq_k;
    for (uint idx = tid; idx < total; idx += tsize) {
        uint qi = idx / seq_k;
        uint ki = idx % seq_k;
        float dot = 0.0;
        uint q_base = qkv_q_offset(bi, hi, qi, heads, seq_q, head_dim, q_stride, bhsd);
        uint k_base = qkv_kv_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd);
        for (uint d = 0; d < head_dim; ++d) {
            dot += Q[q_base + d] * K[k_base + d];
        }
        float s = dot * scale;
        if (softcap_inv > 0.0f) {
            s = precise::tanh(s * softcap_inv) * attn_softcap;
        }
        if (mask_kind == 1u) {
            if (ki > q_offset + qi) s = -1e9;
        } else if (mask_kind == 2u) {
            if (M[bi * k_stride + ki] < 0.5) s = -1e9;
        } else if (mask_kind == 3u) {
            // Additive per-head bias [B, H, Sq, Sk]. Every long/flash kernel
            // handled this; the short-sequence family silently dropped it, so a
            // model with a learned position bias and seq <= 64 (W2v-BERT's
            // `relative_key`, DETR-style boxRPB) quietly got plain attention.
            s += M[((bi * heads + hi) * seq_q + qi) * seq_k + ki];
        } else if (mask_kind == 4u) {
            uint abs_q = q_offset + qi;
            uint lo = abs_q > window ? abs_q - window : 0u;
            if (ki < lo || ki > abs_q) s = -1e9;
        }
        scores[qi * seq_k + ki] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Softmax row-by-row over scores[seq_q, seq_k]. `precise::exp`
    // matches CPU `f32::exp` to within 1 ULP; the default fast-math
    // `exp` accumulates several ULPs of error per token, which the
    // softcap + LM head amplify into visible logit drift.
    for (uint qi = 0; qi < seq_q; ++qi) {
        if (tid == 0) {
            float mx = -1e30;
            for (uint ki = 0; ki < seq_k; ++ki) {
                mx = max(mx, scores[qi * seq_k + ki]);
            }
            row_max = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float sum = 0.0;
            for (uint ki = 0; ki < seq_k; ++ki) {
                float e = precise::exp(scores[qi * seq_k + ki] - row_max);
                scores[qi * seq_k + ki] = e;
                sum += e;
            }
            row_sum = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ki = tid; ki < seq_k; ki += tsize) {
            scores[qi * seq_k + ki] /= row_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Output[qi, d] = sum_ki scores[qi, ki] * V[bi, ki, hi*vdh + d]
    // V is read and the output is written `v_head_dim`-wide (asymmetric MLA;
    // == head_dim for symmetric SDPA). Q/K scores above stay head_dim-wide.
    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;
    uint out_total = seq_q * vdh;
    for (uint idx = tid; idx < out_total; idx += tsize) {
        uint qi = idx / vdh;
        uint d = idx % vdh;
        float acc = 0.0;
        for (uint ki = 0; ki < seq_k; ++ki) {
            uint v_base = qkv_v_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd);
            acc += scores[qi * seq_k + ki] * V[v_base + d];
        }
        uint o_base = qkv_out_offset(bi, hi, qi, heads, seq_q, vdh, q_stride, bhsd);
        OUT[o_base + d] = acc;
    }
}

// SIMD-group-parallel SDPA (seq<=64 prefill). Identical math to `sdpa`, but the
// per-row softmax reduction uses simd_max / simd_sum across the 32-wide
// threadgroup (== one Apple SIMD group) instead of a serial `tid==0` scan. This
// removes the single-thread softmax bottleneck and all per-row threadgroup
// barriers; the score-matmul and A·V steps are already thread-parallel and are
// kept verbatim. Dispatched with exactly 32 threads/threadgroup so the SIMD
// reductions cover the whole threadgroup.
kernel void sdpa_simd(
    device const float* arena_q   [[buffer(0)]],
    device const float* arena_k   [[buffer(1)]],
    device const float* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch      [[buffer(5)]],
    constant uint& seq_q      [[buffer(6)]],
    constant uint& heads      [[buffer(7)]],
    constant uint& head_dim   [[buffer(8)]],
    constant uint& q_stride   [[buffer(9)]],
    constant uint& mask_kind  [[buffer(10)]],
    constant uint& seq_k      [[buffer(11)]],
    constant uint& k_stride   [[buffer(12)]],
    constant uint& bhsd       [[buffer(13)]],
    constant uint& window     [[buffer(14)]],
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint tsize  [[threads_per_threadgroup]]
) {
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const float* K = (device const float*)((device const char*)arena_k + byte_offs.k);
    device const float* V = (device const float*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    device float* OUT     = (device float*)((device char*)arena_o + byte_offs.o);
    threadgroup float scores[64 * 64];

    uint bi = tgid_x / heads;
    uint hi = tgid_x % heads;
    if (bi >= batch) return;

    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(head_dim));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint q_offset = seq_k - seq_q;

    // 1. scores[qi,ki] = scale·(Q·K) + mask  (thread-parallel, verbatim from sdpa).
    uint total = seq_q * seq_k;
    for (uint idx = tid; idx < total; idx += tsize) {
        uint qi = idx / seq_k;
        uint ki = idx % seq_k;
        float dot = 0.0;
        uint q_base = qkv_q_offset(bi, hi, qi, heads, seq_q, head_dim, q_stride, bhsd);
        uint k_base = qkv_kv_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd);
        for (uint d = 0; d < head_dim; ++d) {
            dot += Q[q_base + d] * K[k_base + d];
        }
        float s = dot * scale;
        if (softcap_inv > 0.0f) {
            s = precise::tanh(s * softcap_inv) * attn_softcap;
        }
        if (mask_kind == 1u) {
            if (ki > q_offset + qi) s = -1e9;
        } else if (mask_kind == 2u) {
            if (M[bi * k_stride + ki] < 0.5) s = -1e9;
        } else if (mask_kind == 3u) {
            // Additive per-head bias [B, H, Sq, Sk]. Every long/flash kernel
            // handled this; the short-sequence family silently dropped it, so a
            // model with a learned position bias and seq <= 64 (W2v-BERT's
            // `relative_key`, DETR-style boxRPB) quietly got plain attention.
            s += M[((bi * heads + hi) * seq_q + qi) * seq_k + ki];
        } else if (mask_kind == 4u) {
            uint abs_q = q_offset + qi;
            uint lo = abs_q > window ? abs_q - window : 0u;
            if (ki < lo || ki > abs_q) s = -1e9;
        }
        scores[qi * seq_k + ki] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Softmax per row via SIMD-group reductions. Each thread owns the strided
    // columns ki = tid, tid+32, …; simd_max / simd_sum combine across the 32
    // lanes. Each thread only reads/writes its own columns, so no barrier is
    // needed between the phases (the SIMD ops synchronize the reduction).
    for (uint qi = 0; qi < seq_q; ++qi) {
        float lmax = -1e30;
        for (uint ki = tid; ki < seq_k; ki += tsize) {
            lmax = max(lmax, scores[qi * seq_k + ki]);
        }
        float mx = simd_max(lmax);
        float lsum = 0.0;
        for (uint ki = tid; ki < seq_k; ki += tsize) {
            float e = precise::exp(scores[qi * seq_k + ki] - mx);
            scores[qi * seq_k + ki] = e;
            lsum += e;
        }
        float inv = 1.0f / simd_sum(lsum);
        for (uint ki = tid; ki < seq_k; ki += tsize) {
            scores[qi * seq_k + ki] *= inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Output[qi,d] = Σ_ki scores[qi,ki]·V[…]  (thread-parallel, verbatim).
    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;
    uint out_total = seq_q * vdh;
    for (uint idx = tid; idx < out_total; idx += tsize) {
        uint qi = idx / vdh;
        uint d = idx % vdh;
        float acc = 0.0;
        for (uint ki = 0; ki < seq_k; ++ki) {
            uint v_base = qkv_v_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd);
            acc += scores[qi * seq_k + ki] * V[v_base + d];
        }
        uint o_base = qkv_out_offset(bi, hi, qi, heads, seq_q, vdh, q_stride, bhsd);
        OUT[o_base + d] = acc;
    }
}

// f16-scores variant of `sdpa_simd`: the threadgroup scores matrix is stored as
// `half` (8 KiB vs 16 KiB) so 2× as many threadgroups fit per core — the one real
// occupancy limiter the shader trace found. ALL arithmetic stays f32 (Q·K dot,
// softmax max/exp/sum, A·V accumulate); only the on-chip *storage* of scores /
// probabilities is half. The scores are O(1) after scaling and softmax is
// range-robust, so the accuracy cost is ~1 half-ULP in the probabilities.
kernel void sdpa_simd_h16(
    device const float* arena_q   [[buffer(0)]],
    device const float* arena_k   [[buffer(1)]],
    device const float* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch      [[buffer(5)]],
    constant uint& seq_q      [[buffer(6)]],
    constant uint& heads      [[buffer(7)]],
    constant uint& head_dim   [[buffer(8)]],
    constant uint& q_stride   [[buffer(9)]],
    constant uint& mask_kind  [[buffer(10)]],
    constant uint& seq_k      [[buffer(11)]],
    constant uint& k_stride   [[buffer(12)]],
    constant uint& bhsd       [[buffer(13)]],
    constant uint& window     [[buffer(14)]],
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint tsize  [[threads_per_threadgroup]]
) {
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const float* K = (device const float*)((device const char*)arena_k + byte_offs.k);
    device const float* V = (device const float*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    device float* OUT     = (device float*)((device char*)arena_o + byte_offs.o);
    threadgroup half scores[64 * 64];   // 8 KiB (half of the f32 version)

    uint bi = tgid_x / heads;
    uint hi = tgid_x % heads;
    if (bi >= batch) return;

    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(head_dim));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint q_offset = seq_k - seq_q;

    uint total = seq_q * seq_k;
    for (uint idx = tid; idx < total; idx += tsize) {
        uint qi = idx / seq_k, ki = idx % seq_k;
        float dot = 0.0;
        uint q_base = qkv_q_offset(bi, hi, qi, heads, seq_q, head_dim, q_stride, bhsd);
        uint k_base = qkv_kv_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd);
        // AIR/AGX opt: vectorized float4 loads (4× fewer load ops) + explicit
        // fma (1 fused instr, single-rounding ⇒ *more* accurate than mul+add).
        // float4 needs 16-byte-aligned bases; head_dim/hs are multiples of 4 for
        // real head dims, so the fast path applies. Scalar+fma fallback otherwise.
        if ((head_dim & 3u) == 0u) {
            device const float4* Q4 = (device const float4*)(Q + q_base);
            device const float4* K4 = (device const float4*)(K + k_base);
            for (uint d4 = 0; d4 < (head_dim >> 2); ++d4) {
                float4 qv = Q4[d4], kv = K4[d4];
                dot = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, fma(qv.w, kv.w, dot))));
            }
        } else {
            for (uint d = 0; d < head_dim; ++d) {
                dot = fma(Q[q_base + d], K[k_base + d], dot);
            }
        }
        float s = dot * scale;
        if (softcap_inv > 0.0f) {
            s = precise::tanh(s * softcap_inv) * attn_softcap;
        }
        if (mask_kind == 1u) {
            if (ki > q_offset + qi) s = -65504.0f;
        } else if (mask_kind == 2u) {
            if (M[bi * k_stride + ki] < 0.5) s = -65504.0f;
        } else if (mask_kind == 3u) {
            // Additive per-head bias [B, H, Sq, Sk] — see `sdpa`.
            s += M[((bi * heads + hi) * seq_q + qi) * seq_k + ki];
        } else if (mask_kind == 4u) {
            uint abs_q = q_offset + qi;
            uint lo = abs_q > window ? abs_q - window : 0u;
            if (ki < lo || ki > abs_q) s = -65504.0f;
        }
        scores[qi * seq_k + ki] = half(s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint qi = 0; qi < seq_q; ++qi) {
        float lmax = -1e30;
        for (uint ki = tid; ki < seq_k; ki += tsize) {
            lmax = max(lmax, float(scores[qi * seq_k + ki]));
        }
        float mx = simd_max(lmax);
        float lsum = 0.0;
        for (uint ki = tid; ki < seq_k; ki += tsize) {
            float e = precise::exp(float(scores[qi * seq_k + ki]) - mx);
            scores[qi * seq_k + ki] = half(e);
            lsum += e;
        }
        float inv = 1.0f / simd_sum(lsum);
        for (uint ki = tid; ki < seq_k; ki += tsize) {
            scores[qi * seq_k + ki] = half(float(scores[qi * seq_k + ki]) * inv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;
    uint out_total = seq_q * vdh;
    for (uint idx = tid; idx < out_total; idx += tsize) {
        uint qi = idx / vdh, d = idx % vdh;
        float acc = 0.0;
        for (uint ki = 0; ki < seq_k; ++ki) {
            uint v_base = qkv_v_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd);
            acc += float(scores[qi * seq_k + ki]) * V[v_base + d];
        }
        OUT[qkv_out_offset(bi, hi, qi, heads, seq_q, vdh, q_stride, bhsd) + d] = acc;
    }
}

// Online-softmax SDPA (FlashAttention v1 inner-row form). Same algorithm
// as `wgpu/src/kernels/attention.wgsl` and `cpu/src/thunk.rs` Attention.
// One thread per (batch, head, q_row); each thread walks the K dimension
// exactly once, maintaining a running (m, l, O[D]) tuple — no scores
// matrix in threadgroup memory, so it scales to arbitrary seq length.
//
// The plain `sdpa` kernel above uses `threadgroup float scores[64*64]`;
// for vision (seq=257) that overflows. This kernel handles seq > 64.
//
// Mask layout (vision constant all-ones is `[batch, seq_stride]`):
// reads M[bi * seq_stride + ki] just like `sdpa`.
//
// MAX_HEAD_DIM = 128 covers BERT/Nomic/Vision (head_dim ≤ 128); larger
// head dims would need a per-thread spill buffer.
kernel void sdpa_long(
    device const float* arena_q   [[buffer(0)]],
    device const float* arena_k   [[buffer(1)]],
    device const float* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& seq_q       [[buffer(6)]],   // query length Lq
    constant uint& heads       [[buffer(7)]],
    constant uint& head_dim    [[buffer(8)]],
    constant uint& q_stride    [[buffer(9)]],   // per-batch Q row stride (= Lq for dense)
    constant uint& mask_kind   [[buffer(10)]],
    constant uint& seq_k       [[buffer(11)]],  // key/value length Lk
    constant uint& k_stride    [[buffer(12)]],  // per-batch K/V row stride (= Lk for dense)
    constant uint& bhsd        [[buffer(13)]],  // 1 = [B,H,S,D]
    constant uint& window      [[buffer(14)]],  // SlidingWindow lookback (0 otherwise)
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    // Task #50: > 4 GB activations need offsets in inline constants.
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    uint tid_x [[thread_position_in_grid]]
) {
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const float* K = (device const float*)((device const char*)arena_k + byte_offs.k);
    device const float* V = (device const float*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    device float* OUT     = (device float*)((device char*)arena_o + byte_offs.o);
    // mask_kind:
    //   0 = None
    //   1 = Causal           (prefill — Lq == Lk required)
    //   2 = Custom            (binary key-padding mask M[B, Lk])
    //   3 = Bias              (additive per-head bias M[B, H, Lq, Lk])
    //   4 = SlidingWindow     (visible range [abs_q - window, abs_q])
    //
    // Gemma 4 12B's SWA layers use head_dim=256 and the FULL layers use
    // head_dim=512. The previous 128 cap silently overflowed q_reg/o_acc
    // and produced all-NaN logits when decode picked this kernel.
    constexpr uint MAX_HEAD_DIM = 512u;
    uint total = batch * heads * seq_q;
    if (tid_x >= total) return;

    uint qi = tid_x % seq_q;
    uint bh = tid_x / seq_q;
    uint hi = bh % heads;
    uint bi = bh / heads;

    // Precise scale; honour caller's `score_scale` (Gemma 4 = 1.0).
    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(head_dim));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;

    // V/output per-head width (asymmetric MLA; == head_dim for symmetric).
    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;

    // Cache Q[qi, hi*dh : (hi+1)*dh] in registers — read seq_k times below.
    float q_reg[MAX_HEAD_DIM];
    uint q_base = qkv_q_offset(bi, hi, qi, heads, seq_q, head_dim, q_stride, bhsd);
    for (uint d = 0; d < head_dim; ++d) q_reg[d] = Q[q_base + d];

    // Bias base offset (only read when mask_kind == 3).
    uint bias_row_base = ((bi * heads + hi) * seq_q + qi) * seq_k;
    uint q_offset = seq_k - seq_q;

    // Online softmax accumulators. O is v_head_dim-wide.
    float m_acc = -1e30;
    float l_acc = 0.0;
    float o_acc[MAX_HEAD_DIM];
    for (uint d = 0; d < vdh; ++d) o_acc[d] = 0.0;

    for (uint ki = 0; ki < seq_k; ++ki) {
        // Causal early-exit: keys ki > q_offset+qi are fully masked and contribute
        // EXACTLY zero to the online softmax (m unchanged, e_cur = exp(-1e9-m) = 0,
        // l/o += 0). Since ki increases monotonically, once past the diagonal every
        // remaining key is masked — stop. Bit-identical; ~2× fewer iterations for
        // causal prefill. Only fires for mask_kind==1 (non-causal graphs — vision
        // seq=257, BERT, cross-attn — keep the full loop).
        if (mask_kind == 1u && ki > q_offset + qi) break;
        // Score: scale * (Q · K[ki]) + mask
        uint k_base = qkv_kv_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd);
        float dot = 0.0;
        for (uint d = 0; d < head_dim; ++d) dot += q_reg[d] * K[k_base + d];
        float s = dot * scale;
        if (softcap_inv > 0.0f) {
            s = precise::tanh(s * softcap_inv) * attn_softcap;
        }
        if (mask_kind == 1u) {
            if (ki > q_offset + qi) s = -1e9;
        } else if (mask_kind == 2u) {
            if (M[bi * k_stride + ki] < 0.5) s = -1e9;
        } else if (mask_kind == 3u) {
            s += M[bias_row_base + ki];
        } else if (mask_kind == 4u) {
            uint abs_q = q_offset + qi;
            uint lo = abs_q > window ? abs_q - window : 0u;
            if (ki < lo || ki > abs_q) s = -1e9;
        }

        // Online softmax update with precise exp.
        float m_new = max(m_acc, s);
        float e_old = precise::exp(m_acc - m_new);
        float e_cur = precise::exp(s - m_new);
        l_acc = e_old * l_acc + e_cur;
        uint v_base = qkv_v_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd);
        for (uint d = 0; d < vdh; ++d) {
            o_acc[d] = e_old * o_acc[d] + e_cur * V[v_base + d];
        }
        m_acc = m_new;
    }

    // Normalize and emit (v_head_dim-wide output).
    float inv_l = 1.0 / l_acc;
    uint o_base = qkv_out_offset(bi, hi, qi, heads, seq_q, vdh, q_stride, bhsd);
    for (uint d = 0; d < vdh; ++d) {
        OUT[o_base + d] = o_acc[d] * inv_l;
    }
}

// ── Occupancy-isolation probe (benchmark only) ──────────────────────────────
// Byte-for-byte identical WORK to `sdpa_long` (same memory traffic, same
// instruction stream) but declares a 20 KB dummy threadgroup array — matching
// sdpa_fa2/attn_bwd_fused's tgMem footprint — so the compiler's
// staticThreadgroupMemoryLength (hence concurrent-threadgroups-per-core /
// occupancy) drops to their level while everything else is held constant. If
// this runs ~2-3× slower than `sdpa_long`, threadgroup-memory-limited occupancy
// is proven the cause of the flash-kernel slowdowns, independent of cache/roofline.
kernel void sdpa_long_occpad(
    device const float* arena_q   [[buffer(0)]],
    device const float* arena_k   [[buffer(1)]],
    device const float* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& seq_q       [[buffer(6)]],
    constant uint& heads       [[buffer(7)]],
    constant uint& head_dim    [[buffer(8)]],
    constant uint& q_stride    [[buffer(9)]],
    constant uint& mask_kind   [[buffer(10)]],
    constant uint& seq_k       [[buffer(11)]],
    constant uint& k_stride    [[buffer(12)]],
    constant uint& bhsd        [[buffer(13)]],
    constant uint& window      [[buffer(14)]],
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    uint tid_x [[thread_position_in_grid]],
    uint tlid  [[thread_index_in_threadgroup]]
) {
    // 20 KB of threadgroup memory — declared (so it counts against occupancy)
    // and lightly touched (so the compiler can't eliminate it), but it plays no
    // role in the math below.
    threadgroup float occ_pad[5120];
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const float* K = (device const float*)((device const char*)arena_k + byte_offs.k);
    device const float* V = (device const float*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    device float* OUT     = (device float*)((device char*)arena_o + byte_offs.o);
    constexpr uint MAX_HEAD_DIM = 512u;
    uint total = batch * heads * seq_q;
    if (tid_x >= total) return;
    uint qi = tid_x % seq_q;
    uint bh = tid_x / seq_q;
    uint hi = bh % heads;
    uint bi = bh / heads;
    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(head_dim));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;
    occ_pad[tlid] = scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q_reg[MAX_HEAD_DIM];
    uint q_base = qkv_q_offset(bi, hi, qi, heads, seq_q, head_dim, q_stride, bhsd);
    for (uint d = 0; d < head_dim; ++d) q_reg[d] = Q[q_base + d];
    uint bias_row_base = ((bi * heads + hi) * seq_q + qi) * seq_k;
    uint q_offset = seq_k - seq_q;
    float m_acc = -1e30;
    float l_acc = 0.0;
    float o_acc[MAX_HEAD_DIM];
    for (uint d = 0; d < vdh; ++d) o_acc[d] = 0.0;
    for (uint ki = 0; ki < seq_k; ++ki) {
        if (mask_kind == 1u && ki > q_offset + qi) break;
        uint k_base = qkv_kv_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd);
        float dot = 0.0;
        for (uint d = 0; d < head_dim; ++d) dot += q_reg[d] * K[k_base + d];
        float s = dot * scale;
        if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
        if (mask_kind == 1u) { if (ki > q_offset + qi) s = -1e9; }
        else if (mask_kind == 2u) { if (M[bi * k_stride + ki] < 0.5) s = -1e9; }
        else if (mask_kind == 3u) { s += M[bias_row_base + ki]; }
        else if (mask_kind == 4u) { uint abs_q = q_offset + qi; uint lo = abs_q > window ? abs_q - window : 0u; if (ki < lo || ki > abs_q) s = -1e9; }
        float m_new = max(m_acc, s);
        float e_old = precise::exp(m_acc - m_new);
        float e_cur = precise::exp(s - m_new);
        l_acc = e_old * l_acc + e_cur;
        uint v_base = qkv_v_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd);
        for (uint d = 0; d < vdh; ++d) o_acc[d] = e_old * o_acc[d] + e_cur * V[v_base + d];
        m_acc = m_new;
    }
    float inv_l = 1.0 / l_acc;
    uint o_base = qkv_out_offset(bi, hi, qi, heads, seq_q, vdh, q_stride, bhsd);
    // The dummy tgMem feeds a never-true branch so it can't be optimized away.
    float pad_guard = occ_pad[tlid];
    for (uint d = 0; d < vdh; ++d) {
        float o = o_acc[d] * inv_l;
        if (pad_guard > 1e38f) o += occ_pad[(tlid + d) % 5120];
        OUT[o_base + d] = o;
    }
}

// Decode-step SDPA fast path (Lq == 1, Lk arbitrary).
//
// One threadgroup per (batch, head); threads split the K axis and merge
// online-softmax states. The old 1-thread-per-head launch left Apple GPUs
// nearly idle on GQA decode (Zonos: batch=2 × 16 heads = 32 threads).
// @@RLX_SDPA_DECODE_M1@@

// Flash-attention tile kernel with optional additive bias mask.
//
// Targets the SAM3 detector decoder image cross-attention where the
// scalar `sdpa_long` is bandwidth-bound (each query thread re-reads K
// and V for all 5184 positions). This kernel processes Br=8 query
// rows per threadgroup with K, V, and bias tiles loaded cooperatively
// into threadgroup memory — each K/V/bias element is read once per
// row tile instead of once per query.
//
// Layout matches `sdpa_long`: Q/K/V are [B, Lq_or_Lk, heads*head_dim],
// bias is [B, H, Lq, Lk]. head_dim is dynamic but capped at 128 for
// the per-thread output accumulator.
kernel void sdpa_fa_f32(
    device const float* Q   [[buffer(0)]],
    device const float* K   [[buffer(1)]],
    device const float* V   [[buffer(2)]],
    device const float* M   [[buffer(3)]],
    device float* OUT       [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& seq_q       [[buffer(6)]],
    constant uint& heads       [[buffer(7)]],
    constant uint& head_dim    [[buffer(8)]],
    constant uint& q_stride    [[buffer(9)]],
    constant uint& mask_kind   [[buffer(10)]],
    constant uint& seq_k       [[buffer(11)]],
    constant uint& k_stride    [[buffer(12)]],
    constant uint& bhsd        [[buffer(13)]],
    constant uint& window      [[buffer(14)]],  // reserved; not yet wired in FA tile path
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]]
) {
    (void)window;  // SlidingWindow falls through to sdpa_long today
    // Tile sizes — tuned for SAM3 image CA (dh=16) but kernel is
    // generic. With Br=8, Bc=64, the per-TG threadgroup memory is
    // 8*128 (Q) + 64*128 (K) + 64*128 (V) + 8*64 (S/M) ≈ 71KB at
    // dh=128; well under the 32–64KB per-TG hard limit at dh=16
    // (where it's ~10KB).
    // Tile sizes — the threadgroup-memory cap on Apple7/8 (32KB) and
    // Apple9 (64KB) bounds `MAX_DH`. At MAX_DH=32 we use ~20KB,
    // leaving headroom for larger Bc later. dh up to 32 covers SAM
    // family models (dh=16) and DETR-style detectors. Larger dh
    // (LLM 64–128) falls back to scalar sdpa_long via the dispatch
    // guard in `encode_sdpa`.
    constexpr uint Br = 8u;
    constexpr uint Bc = 64u;
    constexpr uint MAX_DH = 32u;
    constexpr uint THREADS = 64u;

    threadgroup float Q_tg[Br * MAX_DH];     // 1 KB
    threadgroup float K_tg[Bc * MAX_DH];     // 8 KB
    threadgroup float V_tg[Bc * MAX_DH];     // 8 KB
    threadgroup float S_tg[Br * Bc];         // 2 KB

    // Per-row online softmax state.
    threadgroup float m_row[Br];
    threadgroup float l_row[Br];
    threadgroup float o_row[Br * MAX_DH];    // 1 KB

    uint q_tile = tgid.x;          // index over Lq / Br
    uint hi     = tgid.y;          // head
    uint bi     = tgid.z;          // batch
    uint q_start = q_tile * Br;

    float scale = rsqrt(float(head_dim));

    // ── Load Q tile cooperatively ────────────────────────────────────
    for (uint i = tid_in_tg; i < Br * head_dim; i += THREADS) {
        uint qi = i / head_dim;
        uint di = i % head_dim;
        uint pos = q_start + qi;
        Q_tg[qi * MAX_DH + di] = (pos < seq_q)
            ? Q[qkv_q_offset(bi, hi, pos, heads, seq_q, head_dim, q_stride, bhsd) + di]
            : 0.0f;
    }

    // Initialize per-row state.
    if (tid_in_tg < Br) {
        m_row[tid_in_tg] = -1e30f;
        l_row[tid_in_tg] = 0.0f;
    }
    for (uint i = tid_in_tg; i < Br * head_dim; i += THREADS) {
        o_row[(i / head_dim) * MAX_DH + (i % head_dim)] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ── Iterate K/V tiles ─────────────────────────────────────────────
    uint bias_row_base = (bi * heads + hi) * seq_q * seq_k;

    for (uint kt = 0; kt < seq_k; kt += Bc) {
        // Load K and V tiles (Bc * head_dim elements each).
        for (uint i = tid_in_tg; i < Bc * head_dim; i += THREADS) {
            uint ki = i / head_dim;
            uint di = i % head_dim;
            uint pos = kt + ki;
            uint kv_off = qkv_kv_offset(bi, hi, pos, heads, heads, seq_k, head_dim, k_stride, bhsd);
            bool in_range = pos < seq_k;
            K_tg[ki * MAX_DH + di] = in_range ? K[kv_off + di] : 0.0f;
            V_tg[ki * MAX_DH + di] = in_range ? V[kv_off + di] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute scores S[Br, Bc] = Q_tg @ K_tg^T, scaled, +bias, +pad-mask.
        // Each thread covers Br*Bc/THREADS = 8*64/64 = 8 cells.
        for (uint c = tid_in_tg; c < Br * Bc; c += THREADS) {
            uint qi = c / Bc;
            uint ki = c % Bc;
            uint pos = kt + ki;
            bool valid = (q_start + qi) < seq_q && pos < seq_k;
            float s = 0.0f;
            if (valid) {
                for (uint di = 0; di < head_dim; ++di) {
                    s += Q_tg[qi * MAX_DH + di] * K_tg[ki * MAX_DH + di];
                }
                s *= scale;
                if (mask_kind == 1u) {
                    uint q_offset = seq_k - seq_q;
                    if (pos > q_offset + q_start + qi) s = -1e9f;
                } else if (mask_kind == 2u) {
                    if (M[bi * k_stride + pos] < 0.5f) s = -1e9f;
                } else if (mask_kind == 3u) {
                    s += M[bias_row_base + (q_start + qi) * seq_k + pos];
                }
            } else {
                s = -1e9f;
            }
            S_tg[c] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax update — one thread per row (Br threads).
        if (tid_in_tg < Br) {
            uint qi = tid_in_tg;
            float m_new = m_row[qi];
            for (uint ki = 0; ki < Bc; ++ki) {
                m_new = max(m_new, S_tg[qi * Bc + ki]);
            }
            float e_old = exp(m_row[qi] - m_new);
            float l_new = e_old * l_row[qi];
            for (uint ki = 0; ki < Bc; ++ki) {
                float p = exp(S_tg[qi * Bc + ki] - m_new);
                S_tg[qi * Bc + ki] = p;
                l_new += p;
            }
            // O ← e_old * O + P @ V
            for (uint di = 0; di < head_dim; ++di) {
                float o = o_row[qi * MAX_DH + di] * e_old;
                for (uint ki = 0; ki < Bc; ++ki) {
                    o += S_tg[qi * Bc + ki] * V_tg[ki * MAX_DH + di];
                }
                o_row[qi * MAX_DH + di] = o;
            }
            m_row[qi] = m_new;
            l_row[qi] = l_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ── Normalize + emit ─────────────────────────────────────────────
    for (uint i = tid_in_tg; i < Br * head_dim; i += THREADS) {
        uint qi = i / head_dim;
        uint di = i % head_dim;
        uint pos = q_start + qi;
        if (pos < seq_q) {
            float o = o_row[qi * MAX_DH + di] / l_row[qi];
            OUT[qkv_q_offset(bi, hi, pos, heads, seq_q, head_dim, q_stride, bhsd) + di] = o;
        }
    }
}

// ── Variant 1: split-K SIMD prefill SDPA ────────────────────────────────────
// One SIMD group (32 threads) per (batch, head, query-row). The 32 lanes split
// the key axis (ki = lane, lane+32, …), each maintaining a partial online-softmax
// state (m,l,O) over its strided keys, then merge across lanes via simd_max /
// simd_sum. This parallelizes `sdpa_long`'s serial K walk 32-way while keeping
// the same O(D)-register / no-scores-matrix footprint (scales to any seq).
// head_dim, v_head_dim ≤ 128 (per-lane register accumulators). MUST be launched
// with exactly 32 threads/threadgroup (== one Apple SIMD group).
kernel void sdpa_splitk(
    device const float* arena_q   [[buffer(0)]],
    device const float* arena_k   [[buffer(1)]],
    device const float* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& seq_q       [[buffer(6)]],
    constant uint& heads       [[buffer(7)]],
    constant uint& head_dim    [[buffer(8)]],
    constant uint& q_stride    [[buffer(9)]],
    constant uint& mask_kind   [[buffer(10)]],
    constant uint& seq_k       [[buffer(11)]],
    constant uint& k_stride    [[buffer(12)]],
    constant uint& bhsd        [[buffer(13)]],
    constant uint& window      [[buffer(14)]],
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_threadgroup]]
) {
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const float* K = (device const float*)((device const char*)arena_k + byte_offs.k);
    device const float* V = (device const float*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    device float* OUT     = (device float*)((device char*)arena_o + byte_offs.o);

    constexpr uint MAX_DH = 128u;
    constexpr uint LANES = 32u;

    uint total_rows = batch * heads * seq_q;
    if (tgid_x >= total_rows) return;
    uint qi = tgid_x % seq_q;
    uint bh = tgid_x / seq_q;
    uint hi = bh % heads;
    uint bi = bh / heads;

    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(head_dim));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;
    uint q_offset = seq_k - seq_q;

    // Q row into per-lane registers (small; head_dim ≤ 128).
    float q_reg[MAX_DH];
    uint q_base = qkv_q_offset(bi, hi, qi, heads, seq_q, head_dim, q_stride, bhsd);
    for (uint d = 0; d < head_dim; ++d) q_reg[d] = Q[q_base + d];

    // Per-lane online softmax over strided keys.
    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_i[MAX_DH];
    for (uint d = 0; d < vdh; ++d) o_i[d] = 0.0f;
    uint bias_row_base = ((bi * heads + hi) * seq_q + qi) * seq_k;

    for (uint ki = lane; ki < seq_k; ki += LANES) {
        uint k_base = qkv_kv_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd);
        float dot = 0.0f;
        for (uint d = 0; d < head_dim; ++d) dot = fma(q_reg[d], K[k_base + d], dot);
        float s = dot * scale;
        if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
        bool masked = false;
        if (mask_kind == 1u) {
            if (ki > q_offset + qi) masked = true;
        } else if (mask_kind == 2u) {
            if (M[bi * k_stride + ki] < 0.5f) masked = true;
        } else if (mask_kind == 3u) {
            s += M[bias_row_base + ki];
        } else if (mask_kind == 4u) {
            uint abs_q = q_offset + qi;
            uint lo = abs_q > window ? abs_q - window : 0u;
            if (ki < lo || ki > abs_q) masked = true;
        }
        if (masked) continue;
        float m_new = max(m_i, s);
        float e_old = precise::exp(m_i - m_new);
        float e_cur = precise::exp(s - m_new);
        l_i = e_old * l_i + e_cur;
        uint v_base = qkv_v_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd);
        for (uint d = 0; d < vdh; ++d) o_i[d] = e_old * o_i[d] + e_cur * V[v_base + d];
        m_i = m_new;
    }

    // Merge the 32 partial states across the SIMD group. Empty lanes keep
    // m_i = -1e30 ⇒ scale_i = exp(-inf) = 0, so they contribute nothing.
    float m_g = simd_max(m_i);
    float scale_i = precise::exp(m_i - m_g);
    float l_g = simd_sum(l_i * scale_i);
    float inv_l = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;
    uint o_base = qkv_out_offset(bi, hi, qi, heads, seq_q, vdh, q_stride, bhsd);
    for (uint d = 0; d < vdh; ++d) {
        float o_d = simd_sum(o_i[d] * scale_i);
        if (lane == 0u) OUT[o_base + d] = o_d * inv_l;
    }
}

// ── Variant 2: improved flash-attention tile (full thread utilization) ───────
// Rewrite of `sdpa_fa_f32`: Br=8 query rows per threadgroup with K/V loaded
// cooperatively into threadgroup memory (each K/V element read once per row-tile,
// not once per query), BUT — unlike sdpa_fa_f32, whose softmax + O update ran on
// only Br of the 64 threads — the score matmul AND the O=P·V update both run
// across all 64 threads. Only the tiny per-row softmax-stat reduction is Br-wide.
// Uses proper SdpaOffsets byte offsets (sdpa_fa_f32 ignored them). head_dim,
// v_head_dim ≤ 64 (MAX_DH); larger falls back to sdpa_long via the dispatch gate.
kernel void sdpa_fa2(
    device const float* arena_q   [[buffer(0)]],
    device const float* arena_k   [[buffer(1)]],
    device const float* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& seq_q       [[buffer(6)]],
    constant uint& heads       [[buffer(7)]],
    constant uint& head_dim    [[buffer(8)]],
    constant uint& q_stride    [[buffer(9)]],
    constant uint& mask_kind   [[buffer(10)]],
    constant uint& seq_k       [[buffer(11)]],
    constant uint& k_stride    [[buffer(12)]],
    constant uint& bhsd        [[buffer(13)]],
    constant uint& window      [[buffer(14)]],
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const float* K = (device const float*)((device const char*)arena_k + byte_offs.k);
    device const float* V = (device const float*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    device float* OUT     = (device float*)((device char*)arena_o + byte_offs.o);

    constexpr uint Br = 8u;
    constexpr uint Bc = 32u;
    constexpr uint MAX_DH = 64u;
    constexpr uint THREADS = 64u;

    threadgroup float Q_tg[Br * MAX_DH];
    threadgroup float K_tg[Bc * MAX_DH];
    threadgroup float V_tg[Bc * MAX_DH];
    threadgroup float S_tg[Br * Bc];
    threadgroup float O_tg[Br * MAX_DH];
    threadgroup float m_row[Br];
    threadgroup float l_row[Br];
    threadgroup float eold_row[Br];

    uint q_tile = tgid.x;
    uint hi     = tgid.y;
    uint bi     = tgid.z;
    uint q_start = q_tile * Br;

    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(head_dim));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;
    uint q_offset = seq_k - seq_q;

    // Load Q tile cooperatively.
    for (uint i = tid; i < Br * head_dim; i += THREADS) {
        uint qi = i / head_dim, di = i % head_dim;
        uint pos = q_start + qi;
        Q_tg[qi * MAX_DH + di] = (pos < seq_q)
            ? Q[qkv_q_offset(bi, hi, pos, heads, seq_q, head_dim, q_stride, bhsd) + di]
            : 0.0f;
    }
    if (tid < Br) { m_row[tid] = -1e30f; l_row[tid] = 0.0f; }
    for (uint i = tid; i < Br * MAX_DH; i += THREADS) O_tg[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0; kt < seq_k; kt += Bc) {
        // Load K and V tiles cooperatively.
        for (uint i = tid; i < Bc * head_dim; i += THREADS) {
            uint ki = i / head_dim, di = i % head_dim;
            uint pos = kt + ki;
            K_tg[ki * MAX_DH + di] = (pos < seq_k)
                ? K[qkv_kv_offset(bi, hi, pos, heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd) + di]
                : 0.0f;
        }
        for (uint i = tid; i < Bc * vdh; i += THREADS) {
            uint ki = i / vdh, di = i % vdh;
            uint pos = kt + ki;
            V_tg[ki * MAX_DH + di] = (pos < seq_k)
                ? V[qkv_v_offset(bi, hi, pos, heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd) + di]
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Scores S[Br,Bc] = scale·(Q·Kᵀ) + mask — all 64 threads (Br·Bc/64 cells each).
        for (uint c = tid; c < Br * Bc; c += THREADS) {
            uint qi = c / Bc, ki = c % Bc;
            uint pos = kt + ki;
            bool valid = (q_start + qi) < seq_q && pos < seq_k;
            float s = -1e30f;
            if (valid) {
                float acc = 0.0f;
                for (uint di = 0; di < head_dim; ++di)
                    acc = fma(Q_tg[qi * MAX_DH + di], K_tg[ki * MAX_DH + di], acc);
                s = acc * scale;
                if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
                uint abs_q = q_offset + q_start + qi;
                if (mask_kind == 1u) {
                    if (pos > abs_q) s = -1e30f;
                } else if (mask_kind == 2u) {
                    if (M[bi * k_stride + pos] < 0.5f) s = -1e30f;
                } else if (mask_kind == 3u) {
                    s += M[((bi * heads + hi) * seq_q + (q_start + qi)) * seq_k + pos];
                } else if (mask_kind == 4u) {
                    uint lo = abs_q > window ? abs_q - window : 0u;
                    if (pos < lo || pos > abs_q) s = -1e30f;
                }
            }
            S_tg[c] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Per-row online-softmax stats (Br threads): update m,l; rewrite S←P.
        if (tid < Br) {
            uint qi = tid;
            float m_old = m_row[qi];
            float m_new = m_old;
            for (uint ki = 0; ki < Bc; ++ki) m_new = max(m_new, S_tg[qi * Bc + ki]);
            float e_old = precise::exp(m_old - m_new);
            float l_new = e_old * l_row[qi];
            for (uint ki = 0; ki < Bc; ++ki) {
                float p = precise::exp(S_tg[qi * Bc + ki] - m_new);
                S_tg[qi * Bc + ki] = p;
                l_new += p;
            }
            m_row[qi] = m_new;
            l_row[qi] = l_new;
            eold_row[qi] = e_old;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O ← e_old·O + P·V — all 64 threads over (qi,di) = Br·vdh work items.
        for (uint c = tid; c < Br * vdh; c += THREADS) {
            uint qi = c / vdh, di = c % vdh;
            float o = O_tg[qi * MAX_DH + di] * eold_row[qi];
            for (uint ki = 0; ki < Bc; ++ki)
                o = fma(S_tg[qi * Bc + ki], V_tg[ki * MAX_DH + di], o);
            O_tg[qi * MAX_DH + di] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize + emit.
    for (uint c = tid; c < Br * vdh; c += THREADS) {
        uint qi = c / vdh, di = c % vdh;
        uint pos = q_start + qi;
        if (pos < seq_q) {
            float inv = (l_row[qi] > 0.0f) ? (1.0f / l_row[qi]) : 0.0f;
            OUT[qkv_out_offset(bi, hi, pos, heads, seq_q, vdh, q_stride, bhsd) + di]
                = O_tg[qi * MAX_DH + di] * inv;
        }
    }
}

// ── Variant 3: simdgroup-matrix (float8x8 tensor-unit) flash attention ───────
// One SIMD group (32 threads) per (Br=8 query rows, head, batch). QK^T and P·V
// run on Apple's simdgroup_float8x8 matrix units (8×8×8 MMAs) instead of scalar
// dot loops; the online-softmax rescale of the O accumulator is kept in scalar
// threadgroup memory (simdgroup registers can't be row-scaled). Small Bc=8 blocks
// keep threadgroup memory ~5 KB (vs sdpa_fa2's ~21 KB) so occupancy stays high.
// Requires head_dim % 8 == 0 and head_dim, v_head_dim ≤ 64 (dispatch-gated).
kernel void sdpa_mma(
    device const float* arena_q   [[buffer(0)]],
    device const float* arena_k   [[buffer(1)]],
    device const float* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& seq_q       [[buffer(6)]],
    constant uint& heads       [[buffer(7)]],
    constant uint& head_dim    [[buffer(8)]],
    constant uint& q_stride    [[buffer(9)]],
    constant uint& mask_kind   [[buffer(10)]],
    constant uint& seq_k       [[buffer(11)]],
    constant uint& k_stride    [[buffer(12)]],
    constant uint& bhsd        [[buffer(13)]],
    constant uint& window      [[buffer(14)]],
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const float* K = (device const float*)((device const char*)arena_k + byte_offs.k);
    device const float* V = (device const float*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    device float* OUT     = (device float*)((device char*)arena_o + byte_offs.o);

    constexpr uint Br = 8u;
    constexpr uint Bc = 8u;
    constexpr uint MAX_DH = 64u;
    constexpr uint THREADS = 32u;

    threadgroup float Q_tg[Br * MAX_DH];
    threadgroup float K_tg[Bc * MAX_DH];
    threadgroup float V_tg[Bc * MAX_DH];
    threadgroup float S_tg[Br * Bc];
    threadgroup float PV_tg[Br * MAX_DH];
    threadgroup float O_tg[Br * MAX_DH];
    threadgroup float m_row[Br];
    threadgroup float l_row[Br];
    threadgroup float eold_row[Br];

    uint q_tile = tgid.x, hi = tgid.y, bi = tgid.z;
    uint q_start = q_tile * Br;
    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(head_dim));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;
    uint q_offset = seq_k - seq_q;

    // Load Q tile (Br × head_dim), zero-pad rows past seq_q.
    for (uint i = tid; i < Br * head_dim; i += THREADS) {
        uint qi = i / head_dim, di = i % head_dim;
        uint pos = q_start + qi;
        Q_tg[qi * MAX_DH + di] = (pos < seq_q)
            ? Q[qkv_q_offset(bi, hi, pos, heads, seq_q, head_dim, q_stride, bhsd) + di]
            : 0.0f;
    }
    if (tid < Br) { m_row[tid] = -1e30f; l_row[tid] = 0.0f; }
    for (uint i = tid; i < Br * MAX_DH; i += THREADS) O_tg[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint dh_chunks = head_dim / 8u;   // exact (dispatch-gated to head_dim%8==0)
    uint vd_chunks = vdh / 8u;

    for (uint kt = 0; kt < seq_k; kt += Bc) {
        // Load K, V blocks (Bc × head_dim / vdh), zero-pad past seq_k.
        for (uint i = tid; i < Bc * head_dim; i += THREADS) {
            uint ki = i / head_dim, di = i % head_dim;
            uint pos = kt + ki;
            K_tg[ki * MAX_DH + di] = (pos < seq_k)
                ? K[qkv_kv_offset(bi, hi, pos, heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd) + di]
                : 0.0f;
        }
        for (uint i = tid; i < Bc * vdh; i += THREADS) {
            uint ki = i / vdh, di = i % vdh;
            uint pos = kt + ki;
            V_tg[ki * MAX_DH + di] = (pos < seq_k)
                ? V[qkv_v_offset(bi, hi, pos, heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd) + di]
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S[Br,Bc] = Q @ Kᵀ via simdgroup MMA (accumulate over head_dim chunks).
        simdgroup_float8x8 sacc = simdgroup_float8x8(0.0f);
        for (uint c = 0; c < dh_chunks; ++c) {
            simdgroup_float8x8 qmat, kmat;
            simdgroup_load(qmat, &Q_tg[c * 8u], MAX_DH);
            simdgroup_load(kmat, &K_tg[c * 8u], MAX_DH, ulong2(0, 0), /*transpose=*/true);
            simdgroup_multiply_accumulate(sacc, qmat, kmat, sacc);
        }
        simdgroup_store(sacc, &S_tg[0], Bc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Scale + mask + online-softmax stats (Br threads); rewrite S ← P.
        if (tid < Br) {
            uint qi = tid;
            uint abs_q = q_offset + q_start + qi;
            bool row_valid = (q_start + qi) < seq_q;
            float m_old = m_row[qi];
            float m_new = m_old;
            for (uint ki = 0; ki < Bc; ++ki) {
                uint pos = kt + ki;
                float s = S_tg[qi * Bc + ki] * scale;
                if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
                bool ok = row_valid && pos < seq_k;
                if (ok) {
                    if (mask_kind == 1u) { if (pos > abs_q) ok = false; }
                    else if (mask_kind == 2u) { if (M[bi * k_stride + pos] < 0.5f) ok = false; }
                    else if (mask_kind == 3u) { s += M[((bi * heads + hi) * seq_q + (q_start + qi)) * seq_k + pos]; }
                    else if (mask_kind == 4u) { uint lo = abs_q > window ? abs_q - window : 0u; if (pos < lo || pos > abs_q) ok = false; }
                }
                if (!ok) s = -1e30f;
                S_tg[qi * Bc + ki] = s;
                m_new = max(m_new, s);
            }
            float e_old = precise::exp(m_old - m_new);
            float l_new = e_old * l_row[qi];
            for (uint ki = 0; ki < Bc; ++ki) {
                float p = precise::exp(S_tg[qi * Bc + ki] - m_new);
                S_tg[qi * Bc + ki] = p;
                l_new += p;
            }
            m_row[qi] = m_new;
            l_row[qi] = l_new;
            eold_row[qi] = e_old;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // PV[Br,vdh] = P @ V via simdgroup MMA (P is 8×8; V in 8-col chunks).
        for (uint dc = 0; dc < vd_chunks; ++dc) {
            simdgroup_float8x8 pmat, vmat;
            simdgroup_load(pmat, &S_tg[0], Bc);
            simdgroup_load(vmat, &V_tg[dc * 8u], MAX_DH);
            simdgroup_float8x8 pvacc = simdgroup_float8x8(0.0f);
            simdgroup_multiply_accumulate(pvacc, pmat, vmat, pvacc);
            simdgroup_store(pvacc, &PV_tg[dc * 8u], MAX_DH);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O ← e_old·O + PV  (scalar rescale, all 32 threads).
        for (uint i = tid; i < Br * vdh; i += THREADS) {
            uint qi = i / vdh, di = i % vdh;
            O_tg[qi * MAX_DH + di] = eold_row[qi] * O_tg[qi * MAX_DH + di] + PV_tg[qi * MAX_DH + di];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize + emit.
    for (uint i = tid; i < Br * vdh; i += THREADS) {
        uint qi = i / vdh, di = i % vdh;
        uint pos = q_start + qi;
        if (pos < seq_q) {
            float inv = (l_row[qi] > 0.0f) ? (1.0f / l_row[qi]) : 0.0f;
            OUT[qkv_out_offset(bi, hi, pos, heads, seq_q, vdh, q_stride, bhsd) + di]
                = O_tg[qi * MAX_DH + di] * inv;
        }
    }
}

// RoPE: apply rotary position embeddings to one tensor (Q or K).
// x: [batch, seq, hidden], hidden = num_heads * head_dim
// cos/sin: [max_pos, head_dim/2]
// Out-of-place into out (or in-place via aliasing).
kernel void rope(
    device const float* x   [[buffer(0)]],
    device const float* cos [[buffer(1)]],
    device const float* sin [[buffer(2)]],
    device float* out       [[buffer(3)]],
    constant uint& batch          [[buffer(4)]],
    constant uint& seq            [[buffer(5)]],
    constant uint& hidden         [[buffer(6)]],
    constant uint& head_dim       [[buffer(7)]],
    constant uint& src_row_stride [[buffer(8)]],
    constant uint& seq_stride     [[buffer(9)]],
    constant uint& n_rot          [[buffer(10)]],
    constant uint& cos_per_token  [[buffer(11)]],
    constant uint& interleaved    [[buffer(12)]],
    constant uint& cos_row_stride [[buffer(13)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // gid.x = dim index within head (0..head_dim)
    // gid.y = head index
    // gid.z = batch * seq + seq pos (linearized)
    uint rot_half = n_rot / 2;
    // Row stride comes from the table's own last dim (see CPU
    // `rope_table_stride`). Hardcoding `rot_half` broke partial rotary when
    // tables are allocated at `head_dim/2` (Moonshine / Qwen3.5).
    uint tab_stride = max(cos_row_stride, 1u);
    if (gid.x >= head_dim) return;

    uint bs = gid.z;
    uint bi = bs / seq;
    uint si = bs % seq;
    if (bi >= batch || si >= seq) return;

    uint nh = hidden / head_dim;
    uint hi = gid.y;
    if (hi >= nh) return;

    // RoPE table row: per-seq-position by default; per global (batch·seq)
    // token for ragged batched decode, where each sequence sits at its own
    // absolute position.
    uint cos_row = (cos_per_token != 0u) ? bs : si;

    // PLAN L1 — `seq_stride` is the compile-time full extent for buffer
    // offsets; `seq` is the (possibly scaled) iteration bound. This
    // separation lets active-extent dispatch shrink the loop without
    // corrupting per-batch strides.
    uint src_base = bi * seq_stride * src_row_stride + si * src_row_stride + hi * head_dim;
    uint dst_base = bi * seq_stride * hidden + si * hidden + hi * head_dim;
    uint d = gid.x;
    if (interleaved != 0u) {
        // GPT-J / llama.cpp-NORM: rotated pairs are adjacent (2d, 2d+1);
        // cos/sin indexed by freq d. GGUF Llama weights need this flavor.
        if (d < rot_half) {
            uint a = 2u * d;
            uint b = 2u * d + 1u;
            float x1 = x[src_base + a];
            float x2 = x[src_base + b];
            float c = cos[cos_row * tab_stride + d];
            float s = sin[cos_row * tab_stride + d];
            out[dst_base + a] = x1 * c - x2 * s;
            out[dst_base + b] = x2 * c + x1 * s;
        } else if (d >= n_rot) {
            out[dst_base + d] = x[src_base + d];
        }
    } else if (d < rot_half) {
        float x1 = x[src_base + d];
        float x2 = x[src_base + rot_half + d];
        float c = cos[cos_row * tab_stride + d];
        float s = sin[cos_row * tab_stride + d];
        out[dst_base + d] = x1 * c - x2 * s;
        out[dst_base + rot_half + d] = x2 * c + x1 * s;
    } else if (d >= n_rot) {
        out[dst_base + d] = x[src_base + d];
    }
}

// ArgMax / ArgMin along the middle axis of [outer, reduced, inner], emitting
// the winning index (f32). One thread per (outer, inner) output element. Strict
// comparison with first-best tie-break — matches rlx-cpu execute_argreduce_f32.
kernel void argreduce(
    device const float* src [[buffer(0)]],
    device float* out       [[buffer(1)]],
    constant uint& outer    [[buffer(2)]],
    constant uint& reduced  [[buffer(3)]],
    constant uint& inner    [[buffer(4)]],
    constant uint& is_max   [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = outer * inner;
    if (gid >= total) return;
    uint o = gid / inner;
    uint i = gid % inner;
    uint base = o * reduced * inner + i;
    float best = src[base];
    uint best_idx = 0u;
    for (uint r = 1u; r < reduced; ++r) {
        float v = src[base + r * inner];
        bool better = (is_max != 0u) ? (v > best) : (v < best);
        if (better) { best = v; best_idx = r; }
    }
    out[o * inner + i] = float(best_idx);
}

// Cooperative last-axis ArgMax/ArgMin: one threadgroup reduces one `outer`
// row over the `reduced` axis (inner == 1 — the decode logits case, where the
// naive one-thread-per-output `argreduce` would loop a 128k-vocab row on a
// single GPU lane). Tie-break = lowest index wins, matching the strict `>`/`<`
// in rlx-cpu execute_argreduce_f32. Threadgroup size must be a power of two.
kernel void argreduce_lastaxis(
    device const float* src [[buffer(0)]],
    device float* out       [[buffer(1)]],
    constant uint& outer    [[buffer(2)]],
    constant uint& reduced  [[buffer(3)]],
    constant uint& is_max   [[buffer(4)]],
    uint tg       [[threadgroup_position_in_grid]],
    uint tid      [[thread_position_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]]
) {
    if (tg >= outer) return;
    device const float* row = src + (ulong)tg * (ulong)reduced;

    threadgroup float sval[256];
    threadgroup uint  sidx[256];

    float best = (is_max != 0u) ? -INFINITY : INFINITY;
    uint  bidx = 0u;
    // Strided scan: within a lane, strict comparison keeps the lowest index.
    for (uint r = tid; r < reduced; r += nthreads) {
        float v = row[r];
        bool better = (is_max != 0u) ? (v > best) : (v < best);
        if (better) { best = v; bidx = r; }
    }
    sval[tid] = best;
    sidx[tid] = bidx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = nthreads >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            float v  = sval[tid + s];
            uint  i  = sidx[tid + s];
            float cv = sval[tid];
            uint  ci = sidx[tid];
            bool better = (is_max != 0u) ? (v > cv) : (v < cv);
            // Equal value → keep the lower source index (CPU first-best).
            if (better || (v == cv && i < ci)) { sval[tid] = v; sidx[tid] = i; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out[tg] = float(sidx[0]);
}

// Fused vector-quantization: one threadgroup per input row cooperatively finds
// the nearest codebook entry over the reduced K axis — no [N,K] materialization,
// no D2H copy (the host-callback custom-op path was ~100× slower on Metal).
// metric 0 = L2 (argmin ‖x−C‖²), 1 = cosine (argmax x·C/‖C‖). Output is the
// f32-encoded code index (ready for gather). Lowest index wins ties.
kernel void vq_assign(
    device const float* x   [[buffer(0)]],   // [N, D]
    device const float* cb  [[buffer(1)]],   // [K, D]
    device float* out       [[buffer(2)]],   // [N]
    constant uint& n        [[buffer(3)]],
    constant uint& d        [[buffer(4)]],
    constant uint& k        [[buffer(5)]],
    constant uint& metric   [[buffer(6)]],
    uint tg       [[threadgroup_position_in_grid]],
    uint tid      [[thread_position_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]]
) {
    if (tg >= n) return;
    device const float* xi = x + (ulong)tg * (ulong)d;
    threadgroup float sval[256];
    threadgroup uint  sidx[256];

    // float4 fast path when D is a multiple of 4 (the common case); the tail
    // loop handles any remainder. Vectorizing the dot closes most of the gap to
    // MPS's matrix units.
    const uint d4 = d >> 2;
    const uint drem = d & 3u;
    device const float4* xi4 = (device const float4*)xi;

    float best = (metric == 0u) ? INFINITY : -INFINITY;
    uint  bidx = 0u;
    for (uint j = tid; j < k; j += nthreads) {
        device const float* cj = cb + (ulong)j * (ulong)d;
        device const float4* cj4 = (device const float4*)cj;
        if (metric == 0u) {
            float4 acc = 0.0f;
            for (uint t = 0u; t < d4; ++t) { float4 df = xi4[t] - cj4[t]; acc += df * df; }
            float dist = acc.x + acc.y + acc.z + acc.w;
            for (uint t = d - drem; t < d; ++t) { float df = xi[t] - cj[t]; dist += df * df; }
            if (dist < best) { best = dist; bidx = j; }
        } else {
            float4 dacc = 0.0f, nacc = 0.0f;
            for (uint t = 0u; t < d4; ++t) { dacc += xi4[t] * cj4[t]; nacc += cj4[t] * cj4[t]; }
            float dot = dacc.x + dacc.y + dacc.z + dacc.w;
            float nc = nacc.x + nacc.y + nacc.z + nacc.w;
            for (uint t = d - drem; t < d; ++t) { dot += xi[t] * cj[t]; nc += cj[t] * cj[t]; }
            float sim = (nc > 0.0f) ? dot * rsqrt(nc) : 0.0f;
            if (sim > best) { best = sim; bidx = j; }
        }
    }
    sval[tid] = best;
    sidx[tid] = bidx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nthreads >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            bool take = (metric == 0u) ? (sval[tid + s] < sval[tid]) : (sval[tid + s] > sval[tid]);
            if (take || (sval[tid + s] == sval[tid] && sidx[tid + s] < sidx[tid])) {
                sval[tid] = sval[tid + s];
                sidx[tid] = sidx[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out[tg] = float(sidx[0]);
}

// k-NN top-k selection for `Op::Custom("umap.knn")`: the k smallest
// off-diagonal entries of each row of a square [N, N] distance matrix, packed
// [idx_0..idx_{k-1}, dist_0..dist_{k-1}] per row (indices f32-encoded). One
// threadgroup per row: each thread keeps a sorted top-k of its strided columns
// in private memory, then k rounds of a threadgroup argmin merge them. Matches
// the CPU `knn_forward_packed` exactly: ascending (distance, column), entries
// that are NaN or >= FLT_MAX skipped, empty slots (idx = N, dist = FLT_MAX).
// Threadgroup size must be a power of two (dispatched at 256); k <= 64.
#define UMAP_KNN_KMAX 64u
kernel void umap_knn_topk(
    device const float* pw  [[buffer(0)]],   // [N, N]
    device float* out       [[buffer(1)]],   // [N, 2k]
    constant uint& n        [[buffer(2)]],
    constant uint& k        [[buffer(3)]],
    uint tg       [[threadgroup_position_in_grid]],
    uint tid      [[thread_position_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]]
) {
    if (tg >= n) return;
    device const float* row = pw + (ulong)tg * (ulong)n;
    float bd[UMAP_KNN_KMAX];
    uint  bi[UMAP_KNN_KMAX];
    uint cnt = 0u;
    // Columns arrive in increasing order per thread, so an equal distance
    // never displaces an earlier column (strict comparisons).
    for (uint j = tid; j < n; j += nthreads) {
        float d = row[j];
        if (j == tg || !(d < FLT_MAX)) continue;
        if (cnt < k || d < bd[cnt - 1u]) {
            uint s = (cnt < k) ? cnt++ : cnt - 1u;
            while (s > 0u && d < bd[s - 1u]) { bd[s] = bd[s - 1u]; bi[s] = bi[s - 1u]; s--; }
            bd[s] = d;
            bi[s] = j;
        }
    }
    threadgroup float sval[256];
    threadgroup uint  sidx[256];
    threadgroup uint  swho[256];
    device float* o = out + (ulong)tg * 2ul * (ulong)k;
    uint head = 0u;
    for (uint r = 0u; r < k; ++r) {
        bool has = head < cnt;
        sval[tid] = has ? bd[head] : INFINITY;
        sidx[tid] = has ? bi[head] : 0xFFFFFFFFu;
        swho[tid] = tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = nthreads >> 1; s > 0u; s >>= 1) {
            if (tid < s) {
                float v = sval[tid + s];
                uint  i = sidx[tid + s];
                if (v < sval[tid] || (v == sval[tid] && i < sidx[tid])) {
                    sval[tid] = v;
                    sidx[tid] = i;
                    swho[tid] = swho[tid + s];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        bool found = sidx[0] != 0xFFFFFFFFu;
        if (found && tid == swho[0]) head++;
        if (tid == 0u) {
            o[r]      = found ? float(sidx[0]) : float(n);
            o[k + r]  = found ? sval[0] : FLT_MAX;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// On-GPU logit sampling: temperature -> top-k -> softmax -> top-p -> Philox
// inverse-CDF draw. One threadgroup per batch row. Mirrors the CPU algorithm
// in rlx-cpu `sample_row` / `execute_sample_f32` exactly, including the
// Philox4x32 stream (rlx_ir::rng), so a fixed seed is bit-comparable.
//
// top-k / top-p cutoffs are found by parallel bisection on the value/prob
// range rather than a full sort: for distinct logits this selects the
// identical kept set (the cutoff lands strictly between the two order
// statistics that bracket it). The final inverse-CDF walk (thread 0) recomputes
// each token's filtered probability in original index order so the sequential
// float accumulation matches the CPU reference element-for-element.
//
// Threadgroup size must be a power of two (dispatched at 256).
kernel void sample_logits(
    device float* arena         [[buffer(0)]],
    constant ulong& logits_off  [[buffer(1)]],
    constant ulong& dst_off     [[buffer(2)]],
    constant uint& batch        [[buffer(3)]],
    constant uint& vocab        [[buffer(4)]],
    constant uint& top_k        [[buffer(5)]],
    constant float& top_p       [[buffer(6)]],
    constant float& temperature [[buffer(7)]],
    constant ulong& seed        [[buffer(8)]],
    uint tg       [[threadgroup_position_in_grid]],
    uint tid      [[thread_position_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]]
) {
    if (tg >= batch) return;
    device const float* logits =
        (device const float*)((device char*)arena + logits_off);
    device float* dst = (device float*)((device char*)arena + dst_off);
    device const float* row = logits + (ulong)tg * (ulong)vocab;

    const uint v = vocab;
    const float MIN_POS = 1.1754944e-38f;          // f32::MIN_POSITIVE
    const float temp = max(temperature, 1e-6f);
    const uint  kk   = min(top_k, v);
    const bool use_topk = (kk > 0u) && (kk < v);
    const bool use_topp = (top_p < 1.0f);

    if (v == 0u) { if (tid == 0u) dst[tg] = 0.0f; return; }

    // `red` is the reduction scratch; `bounds[0..1]` carries the bisection
    // lo/hi (an array, so per-element-init warnings don't fire). All cross-lane
    // values are read back from `red[0]` after the reduction barrier.
    threadgroup float red[256];
    threadgroup float bounds[2];

    // ── max(scaled) ────────────────────────────────────────────────
    float lmax = -INFINITY;
    for (uint i = tid; i < v; i += nthreads) lmax = max(lmax, row[i]);
    red[tid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nthreads >> 1; s > 0u; s >>= 1) {
        if (tid < s) red[tid] = max(red[tid], red[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float max_l = red[0] / temp;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ── min(scaled) (bisection lower bound) ────────────────────────
    float lmin = INFINITY;
    for (uint i = tid; i < v; i += nthreads) lmin = min(lmin, row[i]);
    red[tid] = lmin;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nthreads >> 1; s > 0u; s >>= 1) {
        if (tid < s) red[tid] = min(red[tid], red[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float min_l = red[0] / temp;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ── top-k cutoff = kk-th largest scaled value (bisection) ──────
    float cutoff = -INFINITY;
    if (use_topk) {
        if (tid == 0u) { bounds[0] = min_l; bounds[1] = max_l; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint it = 0u; it < 50u; ++it) {
            float mid = 0.5f * (bounds[0] + bounds[1]);
            float cnt = 0.0f;
            for (uint i = tid; i < v; i += nthreads)
                if (row[i] / temp >= mid) cnt += 1.0f;
            red[tid] = cnt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = nthreads >> 1; s > 0u; s >>= 1) {
                if (tid < s) red[tid] += red[tid + s];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                if (red[0] >= float(kk)) bounds[0] = mid; else bounds[1] = mid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cutoff = bounds[0];
    }

    // ── softmax denom over the top-k set ───────────────────────────
    float s1 = 0.0f;
    for (uint i = tid; i < v; i += nthreads) {
        float sc = row[i] / temp;
        if (!use_topk || sc >= cutoff) s1 += exp(sc - max_l);
    }
    red[tid] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nthreads >> 1; s > 0u; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sum1 = red[0];
    const float inv1 = 1.0f / max(sum1, MIN_POS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ── top-p prob cutoff (bisection over [0,1]) ───────────────────
    float pcut = 0.0f;
    if (use_topp) {
        if (tid == 0u) { bounds[0] = 0.0f; bounds[1] = 1.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint it = 0u; it < 60u; ++it) {
            float mid = 0.5f * (bounds[0] + bounds[1]);
            float psum = 0.0f;
            for (uint i = tid; i < v; i += nthreads) {
                float sc = row[i] / temp;
                if (use_topk && sc < cutoff) continue;
                float p = exp(sc - max_l) * inv1;
                if (p >= mid) psum += p;
            }
            red[tid] = psum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = nthreads >> 1; s > 0u; s >>= 1) {
                if (tid < s) red[tid] += red[tid + s];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                if (red[0] >= top_p) bounds[0] = mid; else bounds[1] = mid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        pcut = bounds[0];
    }

    // ── renorm denom over the top-p set ────────────────────────────
    float sum2 = 1.0f;
    if (use_topp) {
        float s2 = 0.0f;
        for (uint i = tid; i < v; i += nthreads) {
            float sc = row[i] / temp;
            if (use_topk && sc < cutoff) continue;
            float p = exp(sc - max_l) * inv1;
            if (p >= pcut) s2 += p;
        }
        red[tid] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = nthreads >> 1; s > 0u; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        sum2 = red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ── thread 0: Philox draw + sequential inverse-CDF in index order ─
    if (tid == 0u) {
        ulong sd  = (seed == 0ul) ? 0xDEADBEEFul : seed;
        uint  k0  = (uint)(sd & 0xFFFFFFFFul);
        uint  k1  = (uint)(sd >> 32);
        uint  st0 = (uint)(tg / 4u), st1 = 0u, st2 = 0u, st3 = 0u;
        for (uint rr = 0u; rr < 10u; ++rr) {
            ulong p0 = (ulong)st0 * 0xD2561A75ul;
            ulong p1 = (ulong)st2 * 0xCD9E8D57ul;
            uint hi0 = (uint)(p0 >> 32), lo0 = (uint)(p0 & 0xFFFFFFFFul);
            uint hi1 = (uint)(p1 >> 32), lo1 = (uint)(p1 & 0xFFFFFFFFul);
            uint n0 = hi1 ^ st1 ^ k0;
            uint n1 = lo1;
            uint n2 = hi0 ^ st3 ^ k1;
            uint n3 = lo0;
            st0 = n0; st1 = n1; st2 = n2; st3 = n3;
            k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
        }
        uint lane = tg % 4u;
        uint bits = (lane == 0u ? st0 : (lane == 1u ? st1 : (lane == 2u ? st2 : st3))) >> 8;
        float r = (float)bits / 16777216.0f;

        float inv2 = use_topp ? (1.0f / max(sum2, MIN_POS)) : 1.0f;
        float acc = 0.0f;
        uint chosen = v - 1u;
        for (uint i = 0u; i < v; ++i) {
            float sc = row[i] / temp;
            float p;
            if (use_topk && sc < cutoff) {
                p = 0.0f;
            } else {
                p = exp(sc - max_l) * inv1;
                if (use_topp) { p = (p >= pcut) ? (p * inv2) : 0.0f; }
            }
            acc += p;
            if (r <= acc) { chosen = i; break; }
        }
        dst[tg] = float(chosen);
    }
}

// Block-quantized int8 weight matmul: out[m,n] = x[m,k] @ dequant(wq[k,n]).
// Per-(block-of-k, n) scale (+ optional zero-point). One thread per output
// element. Matches rlx-cpu dequant_matmul_int8.
kernel void dequant_matmul_int8(
    device const float* x      [[buffer(0)]],
    device const char*  wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* zps    [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& m           [[buffer(5)]],
    constant uint& k           [[buffer(6)]],
    constant uint& n           [[buffer(7)]],
    constant uint& block_size  [[buffer(8)]],
    constant uint& asym        [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= m * n) return;
    uint i = gid / n;
    uint j = gid % n;
    // Accumulate one block at a time and fold in that block's scale ONCE, not
    // per element (see rlx_cpu dequant_matmul_int8). Reassociation only —
    // fewer multiplies, tighter running-sum dynamic range, bit-consistent
    // with the CPU oracle.
    uint nblk = (k + block_size - 1u) / block_size;
    float acc = 0.0f;
    for (uint b = 0u; b < nblk; ++b) {
        float s = scales[b * n + j];
        float z = (asym != 0u) ? zps[b * n + j] : 0.0f;
        uint lo = b * block_size;
        uint hi = min(lo + block_size, k);
        float bacc = 0.0f;
        for (uint p = lo; p < hi; ++p) {
            float q = float(wq[p * n + j]);
            bacc += x[i * k + p] * (q - z);
        }
        acc += bacc * s;
    }
    out[i * n + j] = acc;
}

// Block-quantized int4 (two nibbles per byte) weight matmul. Low nibble first;
// nibbles are signed two's complement in [-8, 7] (`QuantScheme::Int4Block`).
kernel void dequant_matmul_int4(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* zps    [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& m           [[buffer(5)]],
    constant uint& k           [[buffer(6)]],
    constant uint& n           [[buffer(7)]],
    constant uint& block_size  [[buffer(8)]],
    constant uint& asym        [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= m * n) return;
    uint i = gid / n;
    uint j = gid % n;
    // Block-at-a-time accumulation, scale folded once per block (see int8).
    uint nblk = (k + block_size - 1u) / block_size;
    float acc = 0.0f;
    for (uint b = 0u; b < nblk; ++b) {
        float s = scales[b * n + j];
        float z = (asym != 0u) ? zps[b * n + j] : 0.0f;
        uint lo = b * block_size;
        uint hi = min(lo + block_size, k);
        float bacc = 0.0f;
        for (uint p = lo; p < hi; ++p) {
            uint idx = p * n + j;
            uchar byte = wq[idx >> 1];
            uint nib = ((idx & 1u) == 0u) ? (uint(byte) & 0x0Fu) : (uint(byte) >> 4);
            int q = int(nib) - int((nib & 8u) << 1);
            bacc += x[i * k + p] * (float(q) - z);
        }
        acc += bacc * s;
    }
    out[i * n + j] = acc;
}

inline float dq_fp8_e4m3(uchar byte) {
    // Match rlx-mlx-io `dequant_scale_fp8_e4m3` (bit-exact OCP E4M3).
    uint sign = (uint(byte) >> 7) & 1u;
    int exp_v = int((uint(byte) >> 3) & 0x0Fu);
    uint mant = uint(byte) & 0x7u;
    if (exp_v == 0x0f && mant == 0x7u) {
        return NAN; // Match rlx-mlx-io host decode
    }
    if (exp_v == 0) {
        if (mant == 0u) {
            return (sign != 0u) ? -0.0f : 0.0f;
        }
        uint m = mant;
        int e = -6;
        while ((m & 0x8u) == 0u) {
            m <<= 1;
            e -= 1;
        }
        m &= 0x7u;
        uint bits = (sign << 31) | (uint(e + 127) << 23) | (m << 20);
        return as_type<float>(bits);
    }
    uint bits = (sign << 31) | (uint(exp_v - 7 + 127) << 23) | (mant << 20);
    return as_type<float>(bits);
}

inline float dq_fp8_e5m2(uchar byte) {
    uint sign = (uint(byte) >> 7) & 1u;
    uint exp_v = (uint(byte) >> 2) & 0x1Fu;
    uint mant = uint(byte) & 0x3u;
    float v;
    if (exp_v == 0u) {
        v = (mant == 0u) ? 0.0f : (float(mant) / 4.0f) * exp2(-14.0f);
    } else if (exp_v == 0x1Fu) {
        v = 0.0f;
    } else {
        v = (1.0f + float(mant) / 4.0f) * exp2(float(int(exp_v) - 15));
    }
    return (sign != 0u) ? -v : v;
}

constant float DQ_FP4_E2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

kernel void dequant_matmul_fp8(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* out          [[buffer(4)]],
    constant uint& m           [[buffer(5)]],
    constant uint& k           [[buffer(6)]],
    constant uint& n           [[buffer(7)]],
    constant uint& e5m2        [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= m * n) return;
    uint i = gid / n;
    uint j = gid % n;
    // The per-column scale is loop-invariant: apply it once to the finished dot
    // instead of every term. Reassociation only.
    float col_scale = scales[j];
    float acc = 0.0f;
    for (uint p = 0u; p < k; ++p) {
        uchar byte = wq[p * n + j];
        float w = (e5m2 != 0u) ? dq_fp8_e5m2(byte) : dq_fp8_e4m3(byte);
        acc += x[i * k + p] * w;
    }
    out[i * n + j] = acc * col_scale;
}

kernel void dequant_matmul_nvfp4(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* gs_ptr [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& m           [[buffer(5)]],
    constant uint& k           [[buffer(6)]],
    constant uint& n           [[buffer(7)]],
    constant uint& group_size  [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= m * n) return;
    uint i = gid / n;
    uint j = gid % n;
    // Fold the per-group E4M3 scale in once per group and the single global
    // scale in once at the end (see rlx_cpu dequant_matmul_nvfp4).
    float gs = gs_ptr[0];
    uint nblk = (k + group_size - 1u) / group_size;
    float acc = 0.0f;
    for (uint b = 0u; b < nblk; ++b) {
        float s = dq_fp8_e4m3(scales[b * n + j]);
        uint lo = b * group_size;
        uint hi = min(lo + group_size, k);
        float bacc = 0.0f;
        for (uint p = lo; p < hi; ++p) {
            uint idx = p * n + j;
            uint byte_idx = idx >> 1;
            uint nib = ((idx & 1u) == 0u) ? (uint(wq[byte_idx]) & 0x0Fu) : (uint(wq[byte_idx]) >> 4);
            bacc += x[i * k + p] * DQ_FP4_E2M1[nib];
        }
        acc += bacc * s;
    }
    out[i * n + j] = acc * gs;
}

// MxFp4x2 two-level residual E2M1 fused decode-matmul. wq = [plane0|plane1]
// (E2M1 nibbles packed 2/byte over the [k,n] grid); scales = [s0|s1] f32 per
// (block = k/group_size, n). out[i,j] = sum_p x[i,p]·(s0·LUT[q0] + s1·LUT[q1]).
// Same math + layout as rlx_cpu::dequant_matmul_mxfp4x2.
kernel void dequant_matmul_mxfp4x2(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant uint& m           [[buffer(4)]],
    constant uint& k           [[buffer(5)]],
    constant uint& n           [[buffer(6)]],
    constant uint& group_size  [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= m * n) return;
    uint i = gid / n;
    uint j = gid % n;
    uint total = k * n;
    uint plane = (total + 1u) >> 1;                     // bytes per nibble plane
    uint g = (group_size == 0u) ? 1u : group_size;
    uint nblk = (k + g - 1u) / g;
    // Accumulate each residual plane's dot per block, then fold each plane's
    // block scale in once (s0·Σq0 + s1·Σq1). Reassociation only.
    float acc = 0.0f;
    for (uint b = 0u; b < nblk; ++b) {
        float s0 = scales[b * n + j];
        float s1 = scales[nblk * n + b * n + j];
        uint lo = b * g;
        uint hi = min(lo + g, k);
        float a0 = 0.0f;
        float a1 = 0.0f;
        for (uint p = lo; p < hi; ++p) {
            uint idx = p * n + j;
            uint byte_idx = idx >> 1;
            uint sh = ((idx & 1u) == 0u) ? 0u : 4u;
            uint q0 = (uint(wq[byte_idx]) >> sh) & 0x0Fu;
            uint q1 = (uint(wq[plane + byte_idx]) >> sh) & 0x0Fu;
            float xv = x[i * k + p];
            a0 += xv * DQ_FP4_E2M1[q0];
            a1 += xv * DQ_FP4_E2M1[q1];
        }
        acc += a0 * s0 + a1 * s1;
    }
    out[i * n + j] = acc;
}

// MLX Linear packs: w [n,k] along K. kind 0=affine, 1=mxfp4, 2=mxfp8.
inline float mlx_e8m0(uint s) {
    if (s == 0u) return as_type<float>(uint(0x0040u) << 16);
    return as_type<float>(s << 23);
}
inline float mlx_group_scale(uint s, uint gs) {
    return (gs == 16u) ? dq_fp8_e4m3(uchar(s)) : mlx_e8m0(s);
}
inline uint mlx_pack_factor(uint bits) {
    if (bits == 2u || bits == 4u || bits == 8u) return 8u / bits;
    if (bits == 3u || bits == 5u) return 8u;
    if (bits == 6u) return 4u;
    return 1u;
}
inline uint mlx_bpp(uint bits) {
    if (bits == 2u || bits == 4u || bits == 8u) return 1u;
    if (bits == 3u || bits == 6u) return 3u;
    if (bits == 5u) return 5u;
    return 1u;
}

// Decode GEMV (m==1): one threadgroup per output column; threads split K.
kernel void dequant_matmul_mlx_gemv(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* biases [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& k           [[buffer(5)]],
    constant uint& n           [[buffer(6)]],
    constant uint& kind        [[buffer(7)]],
    constant uint& bits        [[buffer(8)]],
    constant uint& group_size  [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint j [[threadgroup_position_in_grid]],
    uint tpg [[threads_per_threadgroup]]
) {
    if (j >= n) return;
    uint gs = group_size;
    uint n_groups = k / gs;
    device const uchar* scale_u = (device const uchar*)scales;
    threadgroup float smem[256];
    float acc = 0.0f;
    for (uint p = tid; p < k; p += tpg) {
        uint g = p / gs;
        float w_dq;
        if (kind == 0u) {
            uint pf = mlx_pack_factor(bits);
            uint bpp = mlx_bpp(bits);
            uint packs_in_group = gs / pf;
            uint local = p % gs;
            uint row_base = j * n_groups * packs_in_group * bpp + g * packs_in_group * bpp;
            uint code = 0u;
            if (bits == 2u || bits == 4u || bits == 8u) {
                uint pack_idx = local / pf;
                uint in_pack = local % pf;
                uchar byte = wq[row_base + pack_idx];
                uint mask = (1u << bits) - 1u;
                code = (uint(byte) >> (in_pack * bits)) & mask;
            } else if (bits == 3u) {
                uint pack_idx = local / 8u;
                uint in_pack = local % 8u;
                uint bo = row_base + pack_idx * 3u;
                uchar b0 = wq[bo], b1 = wq[bo + 1], b2 = wq[bo + 2];
                uint codes[8] = {
                    uint(b0) & 0x7u,
                    (uint(b0) & 0x38u) >> 3,
                    ((uint(b0) & 0xc0u) >> 6) + ((uint(b1) & 0x1u) << 2),
                    (uint(b1) & 0xeu) >> 1,
                    (uint(b1) & 0x70u) >> 4,
                    ((uint(b1) & 0x80u) >> 7) + ((uint(b2) & 0x3u) << 1),
                    (uint(b2) & 0x1cu) >> 2,
                    (uint(b2) & 0xe0u) >> 5
                };
                code = codes[in_pack];
            } else if (bits == 5u) {
                uint pack_idx = local / 8u;
                uint in_pack = local % 8u;
                uint bo = row_base + pack_idx * 5u;
                uchar b0 = wq[bo], b1 = wq[bo+1], b2 = wq[bo+2], b3 = wq[bo+3], b4 = wq[bo+4];
                uint codes[8] = {
                    uint(b0) & 0x1fu,
                    ((uint(b0) & 0xe0u) >> 5) + ((uint(b1) & 0x3u) << 3),
                    (uint(b1) & 0x7cu) >> 2,
                    ((uint(b1) & 0x80u) >> 7) + ((uint(b2) & 0xfu) << 1),
                    ((uint(b2) & 0xf0u) >> 4) + ((uint(b3) & 0x1u) << 4),
                    (uint(b3) & 0x3eu) >> 1,
                    ((uint(b3) & 0xc0u) >> 6) + ((uint(b4) & 0x7u) << 2),
                    (uint(b4) & 0xf8u) >> 3
                };
                code = codes[in_pack];
            } else {
                uint pack_idx = local / 4u;
                uint in_pack = local % 4u;
                uint bo = row_base + pack_idx * 3u;
                uchar b0 = wq[bo], b1 = wq[bo+1], b2 = wq[bo+2];
                uint codes[4] = {
                    uint(b0) & 0x3fu,
                    ((uint(b0) >> 6) & 0x03u) + ((uint(b1) & 0x0fu) << 2),
                    ((uint(b1) >> 4) & 0x0fu) + ((uint(b2) & 0x03u) << 4),
                    (uint(b2) >> 2) & 0x3fu
                };
                code = codes[in_pack];
            }
            w_dq = scales[j * n_groups + g] * float(code) + biases[j * n_groups + g];
        } else if (kind == 1u) {
            uint bidx = j * (k / 2u) + (p / 2u);
            uchar byte = wq[bidx];
            uint nib = ((p & 1u) == 0u) ? (uint(byte) & 0x0Fu) : (uint(byte) >> 4);
            w_dq = DQ_FP4_E2M1[nib] * mlx_group_scale(uint(scale_u[j * n_groups + g]), gs);
        } else {
            w_dq = dq_fp8_e4m3(wq[j * k + p]) * mlx_group_scale(uint(scale_u[j * n_groups + g]), gs);
        }
        acc += x[p] * w_dq;
    }
    smem[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out[j] = smem[0];
}

inline float mlx_bf16(ushort b) { return as_type<float>(uint(b) << 16); }

// An FP4/FP8 group scale by storage (`scale_bf16`, a kind despite the name):
// 1 = BF16 and 2 = f32 hold the decoded value, 0 = raw E8M0 bytes.
inline float mlx_scale_at(device const float* scales, uint si, uint gs, uint kind) {
    if (kind == 1u) return mlx_bf16(((device const ushort*)scales)[si]);
    if (kind == 2u) return scales[si];
    return mlx_group_scale(uint(((device const uchar*)scales)[si]), gs);
}

// Grouped decode GEMV (m==1) — the native MoE expert kernel. Identical dequant
// math to dequant_matmul_mlx_gemv, but the (single) row's expert e = e_idx[0]
// offsets into the stacked [E,n,k] weight slab (wq + e*slab_bytes) and the
// [E,n,n_groups] scales/biases (+ e*n*n_groups). Replaces the CPU host-delegate
// for the DeepSeek-V4 MoE — reads packed codes straight from unified memory and
// dequant+matmuls on-GPU. `scale_bf16`: scales/biases are BF16 (2B, the model's
// per-expert slab format — already e8m0-decoded) rather than f32/e8m0-uchar.
// One threadgroup per output column; threads split K.
kernel void grouped_dequant_matmul_mlx_gemv(
    device const float* x       [[buffer(0)]],
    device const uchar* wq      [[buffer(1)]],
    device const float* scales  [[buffer(2)]],
    device const float* biases  [[buffer(3)]],
    device float* out           [[buffer(4)]],
    device const float* e_idx   [[buffer(5)]],
    constant uint& k            [[buffer(6)]],
    constant uint& n            [[buffer(7)]],
    constant uint& kind         [[buffer(8)]],
    constant uint& bits         [[buffer(9)]],
    constant uint& group_size   [[buffer(10)]],
    constant uint& slab_bytes   [[buffer(11)]],
    constant uint& scale_bf16   [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint j [[threadgroup_position_in_grid]],
    uint tpg [[threads_per_threadgroup]]
) {
    if (j >= n) return;
    uint gs = group_size;
    uint n_groups = k / gs;
    uint e = uint(e_idx[0] + 0.5f);              // this row's expert
    device const uchar* wqe = wq + e * slab_bytes;   // expert weight slab
    uint sc_off = e * n * n_groups;                  // expert scale/bias base
    device const uchar* scale_u = (device const uchar*)scales;
    device const ushort* scale_bf = (device const ushort*)scales;
    device const ushort* bias_bf = (device const ushort*)biases;
    threadgroup float smem[256];
    float acc = 0.0f;
    for (uint p = tid; p < k; p += tpg) {
        uint g = p / gs;
        float w_dq;
        if (kind == 0u) {
            uint pf = mlx_pack_factor(bits);
            uint bpp = mlx_bpp(bits);
            uint packs_in_group = gs / pf;
            uint local = p % gs;
            uint row_base = j * n_groups * packs_in_group * bpp + g * packs_in_group * bpp;
            uint code = 0u;
            if (bits == 2u || bits == 4u || bits == 8u) {
                uint pack_idx = local / pf;
                uint in_pack = local % pf;
                uchar byte = wqe[row_base + pack_idx];
                uint mask = (1u << bits) - 1u;
                code = (uint(byte) >> (in_pack * bits)) & mask;
            } else if (bits == 3u) {
                uint pack_idx = local / 8u;
                uint in_pack = local % 8u;
                uint bo = row_base + pack_idx * 3u;
                uchar b0 = wqe[bo], b1 = wqe[bo + 1], b2 = wqe[bo + 2];
                uint codes[8] = {
                    uint(b0) & 0x7u,
                    (uint(b0) & 0x38u) >> 3,
                    ((uint(b0) & 0xc0u) >> 6) + ((uint(b1) & 0x1u) << 2),
                    (uint(b1) & 0xeu) >> 1,
                    (uint(b1) & 0x70u) >> 4,
                    ((uint(b1) & 0x80u) >> 7) + ((uint(b2) & 0x3u) << 1),
                    (uint(b2) & 0x1cu) >> 2,
                    (uint(b2) & 0xe0u) >> 5
                };
                code = codes[in_pack];
            } else if (bits == 5u) {
                uint pack_idx = local / 8u;
                uint in_pack = local % 8u;
                uint bo = row_base + pack_idx * 5u;
                uchar b0 = wqe[bo], b1 = wqe[bo+1], b2 = wqe[bo+2], b3 = wqe[bo+3], b4 = wqe[bo+4];
                uint codes[8] = {
                    uint(b0) & 0x1fu,
                    ((uint(b0) & 0xe0u) >> 5) + ((uint(b1) & 0x3u) << 3),
                    (uint(b1) & 0x7cu) >> 2,
                    ((uint(b1) & 0x80u) >> 7) + ((uint(b2) & 0xfu) << 1),
                    ((uint(b2) & 0xf0u) >> 4) + ((uint(b3) & 0x1u) << 4),
                    (uint(b3) & 0x3eu) >> 1,
                    ((uint(b3) & 0xc0u) >> 6) + ((uint(b4) & 0x7u) << 2),
                    (uint(b4) & 0xf8u) >> 3
                };
                code = codes[in_pack];
            } else {
                uint pack_idx = local / 4u;
                uint in_pack = local % 4u;
                uint bo = row_base + pack_idx * 3u;
                uchar b0 = wqe[bo], b1 = wqe[bo+1], b2 = wqe[bo+2];
                uint codes[4] = {
                    uint(b0) & 0x3fu,
                    ((uint(b0) >> 6) & 0x03u) + ((uint(b1) & 0x0fu) << 2),
                    ((uint(b1) >> 4) & 0x0fu) + ((uint(b2) & 0x03u) << 4),
                    (uint(b2) >> 2) & 0x3fu
                };
                code = codes[in_pack];
            }
            uint si = sc_off + j * n_groups + g;
            float sv = (scale_bf16 == 1u) ? mlx_bf16(scale_bf[si]) : scales[si];
            float bv = (scale_bf16 == 1u) ? mlx_bf16(bias_bf[si]) : biases[si];
            w_dq = sv * float(code) + bv;
        } else if (kind == 1u) {
            uint bidx = j * (k / 2u) + (p / 2u);
            uchar byte = wqe[bidx];
            uint nib = ((p & 1u) == 0u) ? (uint(byte) & 0x0Fu) : (uint(byte) >> 4);
            uint si = sc_off + j * n_groups + g;
            float sv = mlx_scale_at(scales, si, gs, scale_bf16);
            w_dq = DQ_FP4_E2M1[nib] * sv;
        } else {
            uint si = sc_off + j * n_groups + g;
            float sv = mlx_scale_at(scales, si, gs, scale_bf16);
            w_dq = dq_fp8_e4m3(wqe[j * k + p]) * sv;
        }
        acc += x[p] * w_dq;
    }
    smem[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out[j] = smem[0];
}

// Prefill: one threadgroup per (col, row_tile); threads split K and stage
// an X tile in threadgroup memory (TM=8 rows × threads_per_threadgroup).
// Threadgroup id is linearized: tg = col * n_row_tiles + row_tile.
kernel void dequant_matmul_mlx_gemm(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* biases [[buffer(3)]],
    device float* out          [[buffer(4)]],
    constant uint& m           [[buffer(5)]],
    constant uint& k           [[buffer(6)]],
    constant uint& n           [[buffer(7)]],
    constant uint& kind        [[buffer(8)]],
    constant uint& bits        [[buffer(9)]],
    constant uint& group_size  [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]],
    uint tpg [[threads_per_threadgroup]]
) {
    const uint TM = 8u;
    uint n_row_tiles = (m + TM - 1u) / TM;
    uint col = tg / n_row_tiles;
    uint row0 = (tg - col * n_row_tiles) * TM;
    if (col >= n) return;
    uint gs = group_size;
    uint n_groups = k / gs;
    device const uchar* scale_u = (device const uchar*)scales;
    // Only the final cross-thread reduction needs threadgroup memory. X used to
    // be staged here too (`xs[t*tpg+tid]`), but every thread wrote and read back
    // its OWN slot — a no-op round-trip costing 8 KB of occupancy-limiting
    // threadgroup memory plus a barrier per K-chunk. It lives in registers now.
    //
    // X stays f32 there. Staging it as `half` looks safe per-term — its partner
    // is a 3.3-mantissa-bit MXFP4 weight, so f16's 11 bits are far more than one
    // product can resolve — but this is a DOT product, and per-term rounding is
    // amplified by Σ|terms| / |result| wherever the sum cancels. Measured, that
    // pushed CPU-parity error to 2.9e-4 … 6.5e-4 (f16 eps is 4.9e-4) against the
    // 1e-4 bound the mlx parity tests hold this kernel to. The ACCUMULATOR stays
    // f32 for the same reason — k runs to 1536 terms and would lose the tail.
    threadgroup float smem[8 * 256];
    float acc[8];
    for (uint t = 0u; t < TM; ++t) acc[t] = 0.0f;
    for (uint p0 = 0u; p0 < k; p0 += tpg) {
        uint p = p0 + tid;
        float xv[8];
        for (uint t = 0u; t < TM; ++t) {
            uint row = row0 + t;
            xv[t] = (row < m && p < k) ? x[row * k + p] : 0.0f;
        }
        if (p < k) {
            uint g = p / gs;
            float w_dq;
            if (kind == 0u) {
                uint pf = mlx_pack_factor(bits);
                uint bpp = mlx_bpp(bits);
                uint packs_in_group = gs / pf;
                uint local = p % gs;
                uint row_base = col * n_groups * packs_in_group * bpp + g * packs_in_group * bpp;
                uint code = 0u;
                if (bits == 2u || bits == 4u || bits == 8u) {
                    uint pack_idx = local / pf;
                    uint in_pack = local % pf;
                    uchar byte = wq[row_base + pack_idx];
                    uint mask = (1u << bits) - 1u;
                    code = (uint(byte) >> (in_pack * bits)) & mask;
                } else if (bits == 3u) {
                    uint pack_idx = local / 8u;
                    uint in_pack = local % 8u;
                    uint bo = row_base + pack_idx * 3u;
                    uchar b0 = wq[bo], b1 = wq[bo + 1], b2 = wq[bo + 2];
                    uint codes[8] = {
                        uint(b0) & 0x7u, (uint(b0) & 0x38u) >> 3,
                        ((uint(b0) & 0xc0u) >> 6) + ((uint(b1) & 0x1u) << 2),
                        (uint(b1) & 0xeu) >> 1, (uint(b1) & 0x70u) >> 4,
                        ((uint(b1) & 0x80u) >> 7) + ((uint(b2) & 0x3u) << 1),
                        (uint(b2) & 0x1cu) >> 2, (uint(b2) & 0xe0u) >> 5
                    };
                    code = codes[in_pack];
                } else if (bits == 5u) {
                    uint pack_idx = local / 8u;
                    uint in_pack = local % 8u;
                    uint bo = row_base + pack_idx * 5u;
                    uchar b0 = wq[bo], b1 = wq[bo+1], b2 = wq[bo+2], b3 = wq[bo+3], b4 = wq[bo+4];
                    uint codes[8] = {
                        uint(b0) & 0x1fu,
                        ((uint(b0) & 0xe0u) >> 5) + ((uint(b1) & 0x3u) << 3),
                        (uint(b1) & 0x7cu) >> 2,
                        ((uint(b1) & 0x80u) >> 7) + ((uint(b2) & 0xfu) << 1),
                        ((uint(b2) & 0xf0u) >> 4) + ((uint(b3) & 0x1u) << 4),
                        (uint(b3) & 0x3eu) >> 1,
                        ((uint(b3) & 0xc0u) >> 6) + ((uint(b4) & 0x7u) << 2),
                        (uint(b4) & 0xf8u) >> 3
                    };
                    code = codes[in_pack];
                } else {
                    uint pack_idx = local / 4u;
                    uint in_pack = local % 4u;
                    uint bo = row_base + pack_idx * 3u;
                    uchar b0 = wq[bo], b1 = wq[bo+1], b2 = wq[bo+2];
                    uint codes[4] = {
                        uint(b0) & 0x3fu,
                        ((uint(b0) >> 6) & 0x03u) + ((uint(b1) & 0x0fu) << 2),
                        ((uint(b1) >> 4) & 0x0fu) + ((uint(b2) & 0x03u) << 4),
                        (uint(b2) >> 2) & 0x3fu
                    };
                    code = codes[in_pack];
                }
                w_dq = scales[col * n_groups + g] * float(code) + biases[col * n_groups + g];
            } else if (kind == 1u) {
                uint bidx = col * (k / 2u) + (p / 2u);
                uchar byte = wq[bidx];
                uint nib = ((p & 1u) == 0u) ? (uint(byte) & 0x0Fu) : (uint(byte) >> 4);
                w_dq = DQ_FP4_E2M1[nib] * mlx_group_scale(uint(scale_u[col * n_groups + g]), gs);
            } else {
                w_dq = dq_fp8_e4m3(wq[col * k + p]) * mlx_group_scale(uint(scale_u[col * n_groups + g]), gs);
            }
            for (uint t = 0u; t < TM; ++t) {
                acc[t] += float(xv[t]) * w_dq;
            }
        }
    }
    for (uint t = 0u; t < TM; ++t) smem[t * tpg + tid] = acc[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            for (uint t = 0u; t < TM; ++t) {
                smem[t * tpg + tid] += smem[t * tpg + tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        for (uint t = 0u; t < TM; ++t) {
            uint row = row0 + t;
            if (row < m) out[row * n + col] = smem[t * tpg];
        }
    }
}

// Dequant one weight element w[col, p] from expert slab `wqe` (+ scale base
// `sc_off`) for the grouped MoE GEMM — mirrors the GEMV dequant math (all bit
// widths + scale_bf16). `col` is the output/weight-row index.
inline float mlx_grouped_w(
    device const uchar* wqe,
    device const float* scales,
    device const float* biases,
    uint sc_off, uint col, uint p, uint g,
    uint n_groups, uint gs, uint kind, uint bits, uint scale_bf16, uint k
) {
    device const uchar* scale_u = (device const uchar*)scales;
    device const ushort* scale_bf = (device const ushort*)scales;
    device const ushort* bias_bf = (device const ushort*)biases;
    if (kind == 0u) {
        uint pf = mlx_pack_factor(bits);
        uint bpp = mlx_bpp(bits);
        uint packs_in_group = gs / pf;
        uint local = p % gs;
        uint row_base = col * n_groups * packs_in_group * bpp + g * packs_in_group * bpp;
        uint code = 0u;
        if (bits == 2u || bits == 4u || bits == 8u) {
            uint pack_idx = local / pf;
            uint in_pack = local % pf;
            uchar byte = wqe[row_base + pack_idx];
            uint mask = (1u << bits) - 1u;
            code = (uint(byte) >> (in_pack * bits)) & mask;
        } else if (bits == 3u) {
            uint pack_idx = local / 8u; uint in_pack = local % 8u;
            uint bo = row_base + pack_idx * 3u;
            uchar b0 = wqe[bo], b1 = wqe[bo+1], b2 = wqe[bo+2];
            uint codes[8] = {
                uint(b0) & 0x7u, (uint(b0) & 0x38u) >> 3,
                ((uint(b0) & 0xc0u) >> 6) + ((uint(b1) & 0x1u) << 2),
                (uint(b1) & 0xeu) >> 1, (uint(b1) & 0x70u) >> 4,
                ((uint(b1) & 0x80u) >> 7) + ((uint(b2) & 0x3u) << 1),
                (uint(b2) & 0x1cu) >> 2, (uint(b2) & 0xe0u) >> 5
            };
            code = codes[in_pack];
        } else if (bits == 5u) {
            uint pack_idx = local / 8u; uint in_pack = local % 8u;
            uint bo = row_base + pack_idx * 5u;
            uchar b0 = wqe[bo], b1 = wqe[bo+1], b2 = wqe[bo+2], b3 = wqe[bo+3], b4 = wqe[bo+4];
            uint codes[8] = {
                uint(b0) & 0x1fu,
                ((uint(b0) & 0xe0u) >> 5) + ((uint(b1) & 0x3u) << 3),
                (uint(b1) & 0x7cu) >> 2,
                ((uint(b1) & 0x80u) >> 7) + ((uint(b2) & 0xfu) << 1),
                ((uint(b2) & 0xf0u) >> 4) + ((uint(b3) & 0x1u) << 4),
                (uint(b3) & 0x3eu) >> 1,
                ((uint(b3) & 0xc0u) >> 6) + ((uint(b4) & 0x7u) << 2),
                (uint(b4) & 0xf8u) >> 3
            };
            code = codes[in_pack];
        } else {
            uint pack_idx = local / 4u; uint in_pack = local % 4u;
            uint bo = row_base + pack_idx * 3u;
            uchar b0 = wqe[bo], b1 = wqe[bo+1], b2 = wqe[bo+2];
            uint codes[4] = {
                uint(b0) & 0x3fu,
                ((uint(b0) >> 6) & 0x03u) + ((uint(b1) & 0x0fu) << 2),
                ((uint(b1) >> 4) & 0x0fu) + ((uint(b2) & 0x03u) << 4),
                (uint(b2) >> 2) & 0x3fu
            };
            code = codes[in_pack];
        }
        uint si = sc_off + col * n_groups + g;
        float sv = (scale_bf16 == 1u) ? mlx_bf16(scale_bf[si]) : scales[si];
        float bv = (scale_bf16 == 1u) ? mlx_bf16(bias_bf[si]) : biases[si];
        return sv * float(code) + bv;
    } else if (kind == 1u) {
        uint bidx = col * (k / 2u) + (p / 2u);
        uchar byte = wqe[bidx];
        uint nib = ((p & 1u) == 0u) ? (uint(byte) & 0x0Fu) : (uint(byte) >> 4);
        uint si = sc_off + col * n_groups + g;
        float sv = mlx_scale_at(scales, si, gs, scale_bf16);
        return DQ_FP4_E2M1[nib] * sv;
    } else {
        uint si = sc_off + col * n_groups + g;
        float sv = mlx_scale_at(scales, si, gs, scale_bf16);
        return dq_fp8_e4m3(wqe[col * k + p]) * sv;
    }
}

// Grouped prefill GEMM — the native MoE expert kernel for m>1. Each row's expert
// e = e_idx[row] offsets into the stacked slab; since rows in a TM-tile can route
// to different experts, w is dequanted per row (no column-share). One threadgroup
// per (col, row_tile); threads split K and stage an X tile in threadgroup memory.
kernel void grouped_dequant_matmul_mlx_gemm(
    device const float* x      [[buffer(0)]],
    device const uchar* wq     [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* biases [[buffer(3)]],
    device float* out          [[buffer(4)]],
    device const float* e_idx  [[buffer(5)]],
    constant uint& m           [[buffer(6)]],
    constant uint& k           [[buffer(7)]],
    constant uint& n           [[buffer(8)]],
    constant uint& kind        [[buffer(9)]],
    constant uint& bits        [[buffer(10)]],
    constant uint& group_size  [[buffer(11)]],
    constant uint& slab_bytes  [[buffer(12)]],
    constant uint& scale_bf16  [[buffer(13)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]],
    uint tpg [[threads_per_threadgroup]]
) {
    const uint TM = 8u;
    uint n_row_tiles = (m + TM - 1u) / TM;
    uint col = tg / n_row_tiles;
    uint row0 = (tg - col * n_row_tiles) * TM;
    if (col >= n) return;
    uint gs = group_size;
    uint n_groups = k / gs;
    // Only the final cross-thread reduction needs threadgroup memory. X used to
    // be staged here too (`xs[t*tpg+tid]`), but every thread wrote and read back
    // its OWN slot — a no-op round-trip costing 8 KB of occupancy-limiting
    // threadgroup memory plus a barrier per K-chunk. It lives in registers now.
    //
    // X stays f32 there. Staging it as `half` looks safe per-term — its partner
    // is a 3.3-mantissa-bit MXFP4 weight, so f16's 11 bits are far more than one
    // product can resolve — but this is a DOT product, and per-term rounding is
    // amplified by Σ|terms| / |result| wherever the sum cancels. Measured, that
    // pushed CPU-parity error to 2.9e-4 … 6.5e-4 (f16 eps is 4.9e-4) against the
    // 1e-4 bound the mlx parity tests hold this kernel to. The ACCUMULATOR stays
    // f32 for the same reason — k runs to 1536 terms and would lose the tail.
    threadgroup float smem[8 * 256];
    float acc[8];
    for (uint t = 0u; t < TM; ++t) acc[t] = 0.0f;
    for (uint p0 = 0u; p0 < k; p0 += tpg) {
        uint p = p0 + tid;
        float xv[8];
        for (uint t = 0u; t < TM; ++t) {
            uint row = row0 + t;
            xv[t] = (row < m && p < k) ? x[row * k + p] : 0.0f;
        }
        if (p < k) {
            uint g = p / gs;
            for (uint t = 0u; t < TM; ++t) {
                uint row = row0 + t;
                if (row < m) {
                    uint e = uint(e_idx[row] + 0.5f);
                    device const uchar* wqe = wq + e * slab_bytes;
                    uint sc_off = e * n * n_groups;
                    float w_dq = mlx_grouped_w(wqe, scales, biases, sc_off, col, p, g, n_groups, gs, kind, bits, scale_bf16, k);
                    acc[t] += float(xv[t]) * w_dq;
                }
            }
        }
    }
    for (uint t = 0u; t < TM; ++t) smem[t * tpg + tid] = acc[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            for (uint t = 0u; t < TM; ++t) {
                smem[t * tpg + tid] += smem[t * tpg + tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        for (uint t = 0u; t < TM; ++t) {
            uint row = row0 + t;
            if (row < m) out[row * n + col] = smem[t * tpg];
        }
    }
}

// in-place SiLU: x * sigmoid(x)
kernel void silu_inplace(
    device float* data [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    float x = data[gid];
    data[gid] = x / (1.0 + exp(-x));
}

// Fused SwiGLU: input is concat'd [outer, 2N] (per-row up || gate).
// Output: [outer, N] where out[r,i] = up[r,i] * silu(gate[r,i]).
// One thread per output element. Each thread reads exactly two source
// values from the same row (up + gate) and writes one — no inter-thread
// communication, no shared memory, no reductions.
//
// Grid: total output elements (outer * N). The thread maps to (row, col)
// via the n_half stride. Up and gate live at offsets [row*2N + col] and
// [row*2N + N + col] respectively.
kernel void fused_swiglu(
    device const float* x  [[buffer(0)]],   // [outer, 2*n_half]
    device float* out      [[buffer(1)]],   // [outer, n_half]
    constant uint& n_half  [[buffer(2)]],
    constant uint& total   [[buffer(3)]],   // outer * n_half
    constant uint& gate_first [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    uint row = gid / n_half;
    uint col = gid % n_half;
    uint base = row * (2u * n_half);
    float up;
    float gate;
    if (gate_first != 0u) {
        gate = x[base + col];
        up   = x[base + n_half + col];
    } else {
        up   = x[base + col];
        gate = x[base + n_half + col];
    }
    out[gid] = up * (gate / (1.0f + exp(-gate)));
}

// Half-precision variant: f16 in/out. Computation in f32 (silu's exp can
// underflow at half precision). Same dispatch as fused_swiglu.
kernel void fused_swiglu_h(
    device const half* x   [[buffer(0)]],
    device half* out       [[buffer(1)]],
    constant uint& n_half  [[buffer(2)]],
    constant uint& total   [[buffer(3)]],
    constant uint& gate_first [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    uint row = gid / n_half;
    uint col = gid % n_half;
    uint base = row * (2u * n_half);
    float up;
    float gate;
    if (gate_first != 0u) {
        gate = float(x[base + col]);
        up   = float(x[base + n_half + col]);
    } else {
        up   = float(x[base + col]);
        gate = float(x[base + n_half + col]);
    }
    out[gid] = half(up * (gate / (1.0f + exp(-gate))));
}

// SwiGLU + cast: f32 input, f16 output. Saves a separate cast pass when
// the next consumer wants half precision. Reserved for paths where the
// AutoMixedPrecision boundary lands right after SwiGLU.
kernel void fused_swiglu_cast_f32_to_f16(
    device const float* x  [[buffer(0)]],
    device half* out       [[buffer(1)]],
    constant uint& n_half  [[buffer(2)]],
    constant uint& total   [[buffer(3)]],
    constant uint& gate_first [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    uint row = gid / n_half;
    uint col = gid % n_half;
    uint base = row * (2u * n_half);
    float up;
    float gate;
    if (gate_first != 0u) {
        gate = x[base + col];
        up   = x[base + n_half + col];
    } else {
        up   = x[base + col];
        gate = x[base + n_half + col];
    }
    out[gid] = half(up * (gate / (1.0f + exp(-gate))));
}

// SwiGLU + cast: f16 input, f32 output. Symmetric to the above.
kernel void fused_swiglu_cast_f16_to_f32(
    device const half* x   [[buffer(0)]],
    device float* out      [[buffer(1)]],
    constant uint& n_half  [[buffer(2)]],
    constant uint& total   [[buffer(3)]],
    constant uint& gate_first [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    uint row = gid / n_half;
    uint col = gid % n_half;
    uint base = row * (2u * n_half);
    float up;
    float gate;
    if (gate_first != 0u) {
        gate = float(x[base + col]);
        up   = float(x[base + n_half + col]);
    } else {
        up   = float(x[base + col]);
        gate = float(x[base + n_half + col]);
    }
    out[gid] = up * (gate / (1.0f + exp(-gate)));
}

// LayerNorm: out = (x - mean) * inv_std * gamma + beta, per row
// One threadgroup per row; reductions via threadgroup memory.
kernel void layer_norm(
    device const float* input [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta  [[buffer(2)]],
    device float* output      [[buffer(3)]],
    constant uint& h          [[buffer(4)]],
    constant float& eps       [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    threadgroup float partial_sum[256];
    threadgroup float partial_dev[256];

    // TWO-PASS: var = mean((x−mean)²). The one-pass E[x²]−mean² catastrophically
    // cancels in f32 on rows with a large DC offset (pre-norm ViT/DINOv2) — this
    // matches the CPU oracle.
    // Pass 1: mean.
    float local_sum = 0.0;
    for (uint i = tid; i < h; i += tsize) {
        local_sum += input[row * h + i];
    }
    partial_sum[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_sum[tid] += partial_sum[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = partial_sum[0] / float(h);

    // Pass 2: mean of squared deviation (separate array → no extra barrier).
    float local_dev = 0.0;
    for (uint i = tid; i < h; i += tsize) {
        float d = input[row * h + i] - mean;
        local_dev += d * d;
    }
    partial_dev[tid] = local_dev;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_dev[tid] += partial_dev[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float var = fmax(0.0f, partial_dev[0] / float(h));
    float inv_std = rsqrt(var + eps);

    // Pass 3: normalize.
    for (uint i = tid; i < h; i += tsize) {
        float v = input[row * h + i];
        output[row * h + i] = (v - mean) * inv_std * gamma[i] + beta[i];
    }
}

// RMSNorm: out = (x / sqrt(mean(x^2) + eps)) * gamma + beta. No mean
// subtraction. Same dispatch shape as layer_norm (one threadgroup per row,
// power-of-2 reduction within the group).
kernel void rms_norm(
    device const char* arena [[buffer(0)]],
    constant ulong& in_off [[buffer(1)]],
    constant ulong& g_off [[buffer(2)]],
    constant ulong& b_off [[buffer(3)]],
    constant ulong& out_off [[buffer(4)]],
    constant uint& h [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    device const float* input = (device const float*)(arena + in_off);
    device const float* gamma = (device const float*)(arena + g_off);
    device const float* beta = (device const float*)(arena + b_off);
    device float* output = (device float*)(arena + out_off);
    threadgroup float partial[256];
    // Two-pass: mean(x²) = mean((x−mean)²) + mean². Subtract the row mean first
    // so the deviation sum stays well-conditioned under a large DC offset (the
    // canonical form CPU + all backends match).
    // Pass 1: row mean.
    float local_sum = 0.0f;
    for (uint i = tid; i < h; i += tsize) {
        local_sum += input[row * h + i];
    }
    partial[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = partial[0] / float(h);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Pass 2: mean of squared deviation.
    float local_sumsq = 0.0f;
    for (uint i = tid; i < h; i += tsize) {
        float d = input[row * h + i] - mean;
        local_sumsq += d * d;
    }
    partial[tid] = local_sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(partial[0] / float(h) + mean * mean + eps);
    for (uint i = tid; i < h; i += tsize) {
        output[row * h + i] = input[row * h + i] * inv_rms * gamma[i] + beta[i];
    }
}

// ggml `L2_NORM` over the last dim: out = x / max(sqrt(sum(x^2)), eps).
//
// Replaces the 6-thunk HIR expansion (mul → reduce → copy → sqrt →
// max → div) that Gated-DeltaNet runs twice per linear layer to normalise q
// and k. Same dispatch shape as `rms_norm`: one threadgroup per row, power-of-2
// threadgroup reduction.
//
// `eps` is read from the arena rather than passed by value: it originates as a
// `Constant` node, so its value is not known when thunks are compiled — only
// its arena offset is.
//
// NOTE — the arithmetic must mirror the expansion exactly: sum, then `sqrt`,
// then clamp with `max`, then *divide*. `rsqrt(max(sum, eps*eps))` followed by
// a multiply is algebraically equal but rounds differently and diverges in the
// clamped branch, which would break bit-exactness with ggml.
kernel void l2_norm_lastdim(
    device const char* arena [[buffer(0)]],
    constant ulong& in_off [[buffer(1)]],
    constant ulong& eps_off [[buffer(2)]],
    constant ulong& out_off [[buffer(3)]],
    constant uint& h [[buffer(4)]],
    // Optional second output: the per-row `max(sqrt(Σx²), eps)` this kernel
    // computes anyway. `ULONG_MAX` = not wanted. Lets the fusion absorb the
    // chain even when a later thunk still reads the denominator — which a
    // backward graph does, since it recomputes the forward normalize.
    constant ulong& denom_out_off [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    device const float* input = (device const float*)(arena + in_off);
    device float* output = (device float*)(arena + out_off);
    const float eps = *((device const float*)(arena + eps_off));
    threadgroup float partial[256];
    float local_sumsq = 0.0f;
    for (uint i = tid; i < h; i += tsize) {
        float v = input[row * h + i];
        local_sumsq += v * v;
    }
    partial[tid] = local_sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float denom = max(sqrt(partial[0]), eps);
    if (denom_out_off != ULONG_MAX && tid == 0) {
        ((device float*)(arena + denom_out_off))[row] = denom;
    }
    for (uint i = tid; i < h; i += tsize) {
        output[row * h + i] = input[row * h + i] / denom;
    }
}

// GDN gated norm: out = rms_norm(x) * silu(z). Same dispatch as rms_norm.
kernel void rms_norm_mul_silu(
    device const char* arena [[buffer(0)]],
    constant ulong& in_off [[buffer(1)]],
    constant ulong& g_off [[buffer(2)]],
    constant ulong& b_off [[buffer(3)]],
    constant ulong& z_off [[buffer(4)]],
    constant ulong& out_off [[buffer(5)]],
    constant uint& h [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    // Optional second output: `silu(z)`, which this kernel computes anyway.
    // `ULONG_MAX` = not wanted. It exists so the fusion can absorb the standalone
    // silu thunk even when a LATER thunk still reads its result — a backward
    // graph re-reads the recomputed forward values, and without this the fusion
    // has to decline there, which costs ~2x on a training step.
    constant ulong& silu_out_off [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    device const float* input = (device const float*)(arena + in_off);
    device const float* gamma = (device const float*)(arena + g_off);
    device const float* beta = (device const float*)(arena + b_off);
    device const float* z = (device const float*)(arena + z_off);
    device float* output = (device float*)(arena + out_off);
    const bool want_silu = silu_out_off != ULONG_MAX;
    device float* silu_out = want_silu
        ? (device float*)(arena + silu_out_off)
        : (device float*)0;
    threadgroup float partial_sumsq[256];
    float local_sumsq = 0.0f;
    for (uint i = tid; i < h; i += tsize) {
        float v = input[row * h + i];
        local_sumsq += v * v;
    }
    partial_sumsq[tid] = local_sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_sumsq[tid] += partial_sumsq[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(partial_sumsq[0] / float(h) + eps);
    for (uint i = tid; i < h; i += tsize) {
        float zv = z[row * h + i];
        float silu = zv / (1.0f + exp(-zv));
        if (want_silu) {
            silu_out[row * h + i] = silu;
        }
        output[row * h + i] =
            (input[row * h + i] * inv_rms * gamma[i] + beta[i]) * silu;
    }
}

// f16 RMSNorm: half I/O, float accumulation.
kernel void rms_norm_h(
    device const char* arena [[buffer(0)]],
    constant ulong& in_off [[buffer(1)]],
    constant ulong& g_off [[buffer(2)]],
    constant ulong& b_off [[buffer(3)]],
    constant ulong& out_off [[buffer(4)]],
    constant uint& h [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    device const half* input = (device const half*)(arena + in_off);
    device const half* gamma = (device const half*)(arena + g_off);
    device const half* beta = (device const half*)(arena + b_off);
    device half* output = (device half*)(arena + out_off);
    threadgroup float partial_sumsq[256];
    float local_sumsq = 0.0f;
    for (uint i = tid; i < h; i += tsize) {
        float v = float(input[row * h + i]);
        local_sumsq += v * v;
    }
    partial_sumsq[tid] = local_sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_sumsq[tid] += partial_sumsq[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(partial_sumsq[0] / float(h) + eps);
    for (uint i = tid; i < h; i += tsize) {
        float v = float(input[row * h + i]);
        output[row * h + i] = half(v * inv_rms * float(gamma[i]) + float(beta[i]));
    }
}

// f16 standalone softmax along the last axis. Half I/O, float accumulation
// for max + exp-sum (matters: f16 sum overflows above ~65k summands and
// exp() loses precision for moderate negatives).
kernel void softmax_lastax_h(
    device half* data     [[buffer(0)]],
    constant uint& cols   [[buffer(1)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    threadgroup float partial[256];
    uint base = row * cols;

    float local_max = -INFINITY;
    for (uint i = tid; i < cols; i += tsize) {
        local_max = max(local_max, float(data[base + i]));
    }
    partial[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] = max(partial[tid], partial[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = partial[0];
    // `partial` is reused for the sum below and every thread has just read
    // `partial[0]`. Without this barrier a thread reaching the reuse first
    // overwrites `partial[0]` while another SIMD group is still reading
    // `row_max` from it — a threadgroup spans several SIMD groups, which
    // diverge freely, so the race is real and intermittent. The cross-entropy
    // softmax kernels below already carry this barrier.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint i = tid; i < cols; i += tsize) {
        float e = exp(float(data[base + i]) - row_max);
        data[base + i] = half(e);
        local_sum += e;
    }
    partial[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = 1.0f / partial[0];

    for (uint i = tid; i < cols; i += tsize) {
        data[base + i] = half(float(data[base + i]) * inv_sum);
    }
}

// f16 multi-axis reduce. Same op_kind encoding as reduce_axes; accumulate
// in float so 1e-2 .. 1e+4 f16 values don't lose precision summing across
// the reduced axis.
kernel void reduce_axes_h(
    device const half* src  [[buffer(0)]],
    device half* dst        [[buffer(1)]],
    constant uint& reduced  [[buffer(2)]],
    constant uint& inner    [[buffer(3)]],
    constant uint& op_kind  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint o = gid.y;
    if (i >= inner) return;
    float acc;
    if      (op_kind == 2) acc = -INFINITY;
    else if (op_kind == 3) acc =  INFINITY;
    else if (op_kind == 4) acc =  1.0f;
    else                   acc =  0.0f;

    uint base = o * reduced * inner + i;
    for (uint r = 0; r < reduced; ++r) {
        float v = float(src[base + r * inner]);
        if      (op_kind == 0 || op_kind == 1) acc += v;
        else if (op_kind == 2) acc = max(acc, v);
        else if (op_kind == 3) acc = min(acc, v);
        else                   acc *= v;
    }
    if (op_kind == 1) acc /= float(reduced);
    dst[o * inner + i] = half(acc);
}

// PLAN L2 — interpreted N-ary element-wise chain kernel.
// One thread per output element. Walks the chain encoding (4 u32s
// per step: op_kind, op_sub, lhs_enc, rhs_enc) into a private
// scratch register array. Operand encoding: bit 31 = src kind
// (0=Input, 1=Step), bits 0..30 = index. Caps: 32 steps, 16 inputs.
inline uint region_input_row_resize2x_nchw(
    uint gid,
    uint out_n,
    uint out_c,
    uint out_h,
    uint out_w
) {
    uint plane = out_c * out_h * out_w;
    uint local = gid % plane;
    uint batch = gid / plane;
    uint w_pos = local % out_w;
    uint tmp = local / out_w;
    uint h_pos = tmp % out_h;
    uint c_pos = tmp / out_h;
    uint in_w = out_w / 2u;
    uint in_h = out_h / 2u;
    uint in_plane = out_c * in_h * in_w;
    return batch * in_plane + c_pos * in_h * in_w + (h_pos / 2u) * in_w + (w_pos / 2u);
}

inline uint region_resolve_row(
    uint gid,
    uint kind,
    uint idx,
    uint prologue_row0,
    uint has_prologue_row0,
    uint prologue_input,
    uint scalar_input_mask,
    device const uint* input_modulus
) {
    if (kind != 0u) { return 0u; }
    if (has_prologue_row0 != 0u && idx == prologue_input) {
        return prologue_row0;
    }
    if ((scalar_input_mask & (1u << idx)) != 0u) { return 0u; }
    if (input_modulus[idx] != 0u) { return gid % input_modulus[idx]; }
    return gid;
}

kernel void elementwise_region(
    device float* arena              [[buffer(0)]],
    constant uint& len               [[buffer(1)]],
    constant uint& num_inputs        [[buffer(2)]],
    constant uint& num_steps         [[buffer(3)]],
    constant uint& dst_off           [[buffer(4)]],
    device const uint* input_offs    [[buffer(5)]],   // 16 entries
    device const uint* chain         [[buffer(6)]],   // 128 entries (32 steps * 4)
    constant uint& scalar_input_mask [[buffer(7)]],
    device const uint* input_modulus [[buffer(8)]],   // 16 entries
    constant uint& prologue          [[buffer(9)]],
    constant uint& out_n             [[buffer(10)]],
    constant uint& out_c             [[buffer(11)]],
    constant uint& out_h             [[buffer(12)]],
    constant uint& out_w             [[buffer(13)]],
    constant uint& prologue_input    [[buffer(14)]],
    uint3 gpos [[thread_position_in_grid]]
) {
    uint gid;
    if (prologue == 1u) {
        uint nc = gpos.z;
        uint ho = gpos.y;
        uint wo = gpos.x;
        if (nc >= out_n * out_c || ho >= out_h || wo >= out_w) { return; }
        gid = nc * out_h * out_w + ho * out_w + wo;
    } else {
        gid = gpos.x;
        if (gid >= len) { return; }
    }
    uint prologue_row0 = 0u;
    uint has_prologue_row0 = 0u;
    if (prologue == 1u) {
        prologue_row0 = region_input_row_resize2x_nchw(gid, out_n, out_c, out_h, out_w);
        has_prologue_row0 = 1u;
    }
    float scratch[32];
    uint last_idx = 0;
    for (uint k = 0; k < num_steps; ++k) {
        uint base    = k * 4;
        uint op_kind = chain[base + 0];
        uint op_sub  = chain[base + 1];
        uint lhs_enc = chain[base + 2];
        uint rhs_enc = chain[base + 3];

        // resolve_operand inline. Scalar-broadcast inputs read element
        // 0 regardless of gid (fast path); trailing-shape broadcast
        // reads `gid % input_modulus[idx]`. `input_modulus[idx]==0`
        // means "no broadcast" and the kernel reads gid directly.
        float lhs;
        {
            uint kind = lhs_enc >> 31;
            uint idx  = lhs_enc & 0x7FFFFFFFu;
            uint row = region_resolve_row(
                gid, kind, idx, prologue_row0, has_prologue_row0, prologue_input,
                scalar_input_mask, input_modulus);
            lhs = (kind == 0u) ? arena[input_offs[idx] + row] : scratch[idx];
        }
        float result;
        if (op_kind == 4u) {
            // Where (3-operand select). op_sub carries cond_enc; lhs_enc
            // / rhs_enc carry on_true / on_false. lhs already resolved
            // above is on_true; resolve cond from op_sub and on_false
            // from rhs_enc here.
            float cond;
            {
                uint kind = op_sub >> 31;
                uint idx  = op_sub & 0x7FFFFFFFu;
                uint row = region_resolve_row(
                    gid, kind, idx, prologue_row0, has_prologue_row0, prologue_input,
                    scalar_input_mask, input_modulus);
                cond = (kind == 0u) ? arena[input_offs[idx] + row] : scratch[idx];
            }
            float on_false;
            {
                uint kind = rhs_enc >> 31;
                uint idx  = rhs_enc & 0x7FFFFFFFu;
                uint row = region_resolve_row(
                    gid, kind, idx, prologue_row0, has_prologue_row0, prologue_input,
                    scalar_input_mask, input_modulus);
                on_false = (kind == 0u) ? arena[input_offs[idx] + row] : scratch[idx];
            }
            result = (cond != 0.0f) ? lhs : on_false;
        } else if (op_kind == 0u) {
            // Activation
            if      (op_sub == 3u) result = max(lhs, 0.0f);                // Relu
            else if (op_sub == 0u || op_sub == 1u) {
                float c = 0.7978845608f;
                float inner = clamp(c * (lhs + 0.044715f * lhs * lhs * lhs), -15.0f, 15.0f);
                result = 0.5f * lhs * (1.0f + tanh(inner));                // Gelu
            }
            else if (op_sub == 2u) result = lhs / (1.0f + exp(-lhs));      // Silu
            else if (op_sub == 4u) result = 1.0f / (1.0f + exp(-lhs));     // Sigmoid
            else if (op_sub == 5u) result = tanh(clamp(lhs, -15.0f, 15.0f));
            else if (op_sub == 6u) result = exp(lhs);
            else if (op_sub == 7u) result = log(lhs);
            else if (op_sub == 8u) result = sqrt(lhs);
            else if (op_sub == 9u) result = 1.0f / sqrt(lhs);
            else if (op_sub == 10u) result = -lhs;
            else if (op_sub == 11u) result = fabs(lhs);
            else if (op_sub == 12u) result = round(lhs);
            else if (op_sub == 13u) result = sin(lhs);
            else if (op_sub == 14u) result = cos(lhs);
            else if (op_sub == 15u) result = tan(lhs);
            else if (op_sub == 16u) result = atan(lhs);
            else                    result = lhs;
        } else if (op_kind == 1u) {
            // Cast at f32-arena layer is identity
            result = lhs;
        } else {
            float rhs;
            {
                uint kind = rhs_enc >> 31;
                uint idx  = rhs_enc & 0x7FFFFFFFu;
                uint row = region_resolve_row(
                    gid, kind, idx, prologue_row0, has_prologue_row0, prologue_input,
                    scalar_input_mask, input_modulus);
                rhs = (kind == 0u) ? arena[input_offs[idx] + row] : scratch[idx];
            }
            if (op_kind == 2u) {
                if      (op_sub == 0u) result = lhs + rhs;
                else if (op_sub == 1u) result = lhs - rhs;
                else if (op_sub == 2u) result = lhs * rhs;
                else if (op_sub == 3u) result = lhs / rhs;
                else if (op_sub == 4u) result = max(lhs, rhs);
                else if (op_sub == 5u) result = min(lhs, rhs);
                else                   result = rlx_pow_scalar(lhs, rhs);
            } else {
                bool b;
                if      (op_sub == 0u) b = (lhs == rhs);
                else if (op_sub == 1u) b = (lhs != rhs);
                else if (op_sub == 2u) b = (lhs <  rhs);
                else if (op_sub == 3u) b = (lhs <= rhs);
                else if (op_sub == 4u) b = (lhs >  rhs);
                else                   b = (lhs >= rhs);
                result = b ? 1.0f : 0.0f;
            }
        }
        scratch[k] = result;
        last_idx = k;
    }
    arena[dst_off + gid] = scratch[last_idx];
}

inline uint batch_region_resolve_row(
    uint gid,
    uint kind,
    uint idx,
    uint scalar_input_mask,
    constant uint* input_modulus
) {
    if (kind != 0u) { return 0u; }
    if ((scalar_input_mask & (1u << idx)) != 0u) { return 0u; }
    if (input_modulus[idx] != 0u) { return gid % input_modulus[idx]; }
    return gid;
}

// FKL batch horizontal fusion: one dispatch, thread_position_in_grid.z = slice index.
// Requires prologue == 0 (no resize prologue on batch slices).
kernel void batch_elementwise_region(
    device float* arena              [[buffer(0)]],
    constant uint& slice_len         [[buffer(1)]],
    constant uint& num_batch         [[buffer(2)]],
    constant uint& num_steps         [[buffer(3)]],
    constant uint& base_dst_off      [[buffer(4)]],
    constant uint& slice_elems       [[buffer(5)]],
    constant uint* batch_input_offs  [[buffer(6)]],   // 64 entries
    constant uint* chain             [[buffer(7)]],   // 128 entries
    constant uint& scalar_input_mask [[buffer(8)]],
    constant uint* input_modulus     [[buffer(9)]],   // 16 entries
    uint3 gpos [[thread_position_in_grid]]
) {
    uint batch_idx = gpos.z;
    if (batch_idx >= num_batch) { return; }
    uint i = gpos.x;
    if (i >= slice_len) { return; }

    uint input_offs[16];
    for (uint k = 0; k < 16u; ++k) { input_offs[k] = 0u; }
    input_offs[0] = batch_input_offs[batch_idx];
    uint dst_off = base_dst_off + batch_idx * slice_elems;

    float scratch[32];
    uint last_idx = 0;
    for (uint k = 0; k < num_steps; ++k) {
        uint base    = k * 4;
        uint op_kind = chain[base + 0];
        uint op_sub  = chain[base + 1];
        uint lhs_enc = chain[base + 2];
        uint rhs_enc = chain[base + 3];

        float lhs;
        {
            uint kind = lhs_enc >> 31;
            uint idx  = lhs_enc & 0x7FFFFFFFu;
            uint row = batch_region_resolve_row(
                i, kind, idx, scalar_input_mask, input_modulus);
            lhs = (kind == 0u) ? arena[input_offs[idx] + row] : scratch[idx];
        }
        float result;
        if (op_kind == 4u) {
            float cond;
            {
                uint kind = op_sub >> 31;
                uint idx  = op_sub & 0x7FFFFFFFu;
                uint row = batch_region_resolve_row(
                    i, kind, idx, scalar_input_mask, input_modulus);
                cond = (kind == 0u) ? arena[input_offs[idx] + row] : scratch[idx];
            }
            float on_false;
            {
                uint kind = rhs_enc >> 31;
                uint idx  = rhs_enc & 0x7FFFFFFFu;
                uint row = batch_region_resolve_row(
                    i, kind, idx, scalar_input_mask, input_modulus);
                on_false = (kind == 0u) ? arena[input_offs[idx] + row] : scratch[idx];
            }
            result = (cond != 0.0f) ? lhs : on_false;
        } else if (op_kind == 0u) {
            if      (op_sub == 3u) result = max(lhs, 0.0f);
            else if (op_sub == 0u || op_sub == 1u) {
                float c = 0.7978845608f;
                float inner = clamp(c * (lhs + 0.044715f * lhs * lhs * lhs), -15.0f, 15.0f);
                result = 0.5f * lhs * (1.0f + tanh(inner));
            }
            else if (op_sub == 2u) result = lhs / (1.0f + exp(-lhs));
            else if (op_sub == 4u) result = 1.0f / (1.0f + exp(-lhs));
            else if (op_sub == 5u) result = tanh(clamp(lhs, -15.0f, 15.0f));
            else if (op_sub == 6u) result = exp(lhs);
            else if (op_sub == 7u) result = log(lhs);
            else if (op_sub == 8u) result = sqrt(lhs);
            else if (op_sub == 9u) result = 1.0f / sqrt(lhs);
            else if (op_sub == 10u) result = -lhs;
            else if (op_sub == 11u) result = fabs(lhs);
            else if (op_sub == 12u) result = round(lhs);
            else if (op_sub == 13u) result = sin(lhs);
            else if (op_sub == 14u) result = cos(lhs);
            else if (op_sub == 15u) result = tan(lhs);
            else if (op_sub == 16u) result = atan(lhs);
            else                    result = lhs;
        } else if (op_kind == 1u) {
            result = lhs;
        } else {
            float rhs;
            {
                uint kind = rhs_enc >> 31;
                uint idx  = rhs_enc & 0x7FFFFFFFu;
                uint row = batch_region_resolve_row(
                    i, kind, idx, scalar_input_mask, input_modulus);
                rhs = (kind == 0u) ? arena[input_offs[idx] + row] : scratch[idx];
            }
            if (op_kind == 2u) {
                if      (op_sub == 0u) result = lhs + rhs;
                else if (op_sub == 1u) result = lhs - rhs;
                else if (op_sub == 2u) result = lhs * rhs;
                else if (op_sub == 3u) result = lhs / rhs;
                else if (op_sub == 4u) result = max(lhs, rhs);
                else if (op_sub == 5u) result = min(lhs, rhs);
                else                   result = rlx_pow_scalar(lhs, rhs);
            } else {
                bool b;
                if      (op_sub == 0u) b = (lhs == rhs);
                else if (op_sub == 1u) b = (lhs != rhs);
                else if (op_sub == 2u) b = (lhs <  rhs);
                else if (op_sub == 3u) b = (lhs <= rhs);
                else if (op_sub == 4u) b = (lhs >  rhs);
                else                   b = (lhs >= rhs);
                result = b ? 1.0f : 0.0f;
            }
        }
        scratch[k] = result;
        last_idx = k;
    }
    arena[dst_off + i] = scratch[last_idx];
}

// ── Gated DeltaNet scan (f32) ───────────────────────────────────────
// One thread per (batch, head) — same dispatch model as `selective_scan`.
// Each thread owns the full n×n state in device scratch (exclusive) and
// scans seq serially. Matches CPU `execute_gated_delta_net_f32`.
// Offsets are ulong float indices: Fara-sized arenas place ephemeral GDN
// scratch past 16 GiB, which overflows uint indexing.
#define GDN_MAX_N 128u

kernel void gated_delta_net(
    device float* arena        [[buffer(0)]],
    constant ulong& q_off      [[buffer(1)]],
    constant ulong& k_off      [[buffer(2)]],
    constant ulong& v_off      [[buffer(3)]],
    constant ulong& g_off      [[buffer(4)]],
    constant ulong& beta_off   [[buffer(5)]],
    constant ulong& state_off  [[buffer(6)]],
    constant ulong& dst_off    [[buffer(7)]],
    constant uint4& dims       [[buffer(8)]], // batch, seq, heads, n
    constant uint& use_carry   [[buffer(9)]],
    constant uint& gate_per_channel [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint b = dims.x, s = dims.y, h = dims.z, n = dims.w;
    if (n > GDN_MAX_N || n == 0u || gid >= b * h) return;

    const uint bi = gid / h;
    const uint hi = gid % h;
    const float scale = rsqrt(float(n));
    const uint hs_n = h * n;
    const ulong s_base = state_off + (ulong)((bi * h + hi) * n * n);
    device float* s_mat = arena + s_base;

    if (use_carry == 0u) {
        for (uint i = 0u; i < n * n; ++i) {
            s_mat[i] = 0.0f;
        }
    }

    float sk[GDN_MAX_N];

    for (uint ti = 0u; ti < s; ++ti) {
        const uint qkv_step = bi * s * hs_n + ti * hs_n + hi * n;
        const uint gb_step = bi * s * h + ti * h + hi;
        device const float* q_ptr = arena + q_off + qkv_step;
        device const float* k_ptr = arena + k_off + qkv_step;
        device const float* v_ptr = arena + v_off + qkv_step;
        const float g_exp = (gate_per_channel == 0u) ? exp(arena[g_off + gb_step]) : 0.0f;
        const float beta_t = arena[beta_off + gb_step];

        if (gate_per_channel != 0u) {
            // per-channel decay: S[i,j] *= exp(g[i]), g is [b,s,h,n]
            for (uint i = 0u; i < n; ++i) {
                const float a = exp(arena[g_off + qkv_step + i]);
                for (uint jj = 0u; jj < n; ++jj) {
                    s_mat[i * n + jj] *= a;
                }
            }
        } else {
            for (uint i = 0u; i < n * n; ++i) {
                s_mat[i] *= g_exp;
            }
        }
        for (uint j = 0u; j < n; ++j) {
            float acc = 0.0f;
            for (uint i = 0u; i < n; ++i) {
                acc += s_mat[i * n + j] * k_ptr[i];
            }
            sk[j] = (v_ptr[j] - acc) * beta_t;
        }
        device float* out = arena + dst_off + qkv_step;
        for (uint j = 0u; j < n; ++j) {
            const float d = sk[j];
            float y = 0.0f;
            for (uint i = 0u; i < n; ++i) {
                s_mat[i * n + j] += k_ptr[i] * d;
                y += s_mat[i * n + j] * q_ptr[i];
            }
            out[j] = y * scale;
        }
    }
}
// Simdgroup-cooperative GDN for n == 128 (Bonsai / Qwen3.5) and n == 64
// (Dory 2.0). llama.cpp-style:
// one simdgroup owns one state column; 32 threads × n/32 floats keep that column
// in registers and use simd_sum — no threadgroup barriers inside the scan.
// Grid: (n/NSG, heads, batch) threadgroups, threads (32, NSG, 1).
// Opt-in via RLX_METAL_GDN_SG=1; column-private kernel above is the default.
constant uint GDN_SG_NSG = 4u;

template <uint N>
void gated_delta_net_sg_impl(
    device float* arena,
    constant ulong& q_off,
    constant ulong& k_off,
    constant ulong& v_off,
    constant ulong& g_off,
    constant ulong& beta_off,
    constant ulong& state_off,
    constant ulong& dst_off,
    constant uint4& dims, // batch, seq, heads, n
    constant uint& use_carry,
    constant uint& gate_per_channel,
    uint3 tgpig,
    uint3 tpitg
) {
    const uint R = N / 32u; // state rows per thread
    const uint b = dims.x, s = dims.y, h = dims.z, n = dims.w;
    if (n != N) return;

    const uint tx = tpitg.x; // 0..31 within simdgroup
    const uint ty = tpitg.y; // simdgroup index in threadgroup
    const uint bi = tgpig.z;
    const uint hi = tgpig.y;
    const uint col = tgpig.x * GDN_SG_NSG + ty; // state column j
    if (bi >= b || hi >= h || col >= n || tx >= 32u) return;

    const float scale = rsqrt(float(n));
    const ulong s_base = state_off + (ulong)((bi * h + hi) * n * n);
    device float* s_mat = arena + s_base;

    // Register tile of column `col`: S[is][col] for is = tx*R .. tx*R+R-1.
    float ls[R];
    #pragma unroll
    for (uint j = 0u; j < R; ++j) {
        const uint is = tx * R + j;
        ls[j] = (use_carry != 0u) ? s_mat[is * n + col] : 0.0f;
    }

    const uint hs_n = h * n;
    for (uint ti = 0u; ti < s; ++ti) {
        const uint qkv_step = bi * s * hs_n + ti * hs_n + hi * n;
        const uint gb_step  = bi * s * h + ti * h + hi;
        device const float* q_ptr = arena + q_off + qkv_step;
        device const float* k_ptr = arena + k_off + qkv_step;
        device const float* v_ptr = arena + v_off + qkv_step;
        const float g_exp = (gate_per_channel == 0u) ? exp(arena[g_off + gb_step]) : 0.0f;
        const float beta_t = arena[beta_off + gb_step];

        float s_k = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < R; ++j) {
            const uint is = tx * R + j;
            // per-channel decay uses the row/key channel `is`; per-head uses g_exp.
            const float a = (gate_per_channel != 0u) ? exp(arena[g_off + qkv_step + is]) : g_exp;
            ls[j] *= a;
            s_k += ls[j] * k_ptr[is];
        }
        s_k = simd_sum(s_k);

        const float d = (v_ptr[col] - s_k) * beta_t;

        float y = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < R; ++j) {
            const uint is = tx * R + j;
            ls[j] += k_ptr[is] * d;
            y += ls[j] * q_ptr[is];
        }
        y = simd_sum(y);

        if (tx == 0u) {
            arena[dst_off + qkv_step + col] = y * scale;
        }
    }

    // Write column back (carry / next step).
    #pragma unroll
    for (uint j = 0u; j < R; ++j) {
        const uint is = tx * R + j;
        s_mat[is * n + col] = ls[j];
    }
}

kernel void gated_delta_net_sg(
    device float* arena        [[buffer(0)]],
    constant ulong& q_off      [[buffer(1)]],
    constant ulong& k_off      [[buffer(2)]],
    constant ulong& v_off      [[buffer(3)]],
    constant ulong& g_off      [[buffer(4)]],
    constant ulong& beta_off   [[buffer(5)]],
    constant ulong& state_off  [[buffer(6)]],
    constant ulong& dst_off    [[buffer(7)]],
    constant uint4& dims       [[buffer(8)]], // batch, seq, heads, n
    constant uint& use_carry   [[buffer(9)]],
    constant uint& gate_per_channel [[buffer(10)]],
    uint3 tgpig                [[threadgroup_position_in_grid]],
    uint3 tpitg                [[thread_position_in_threadgroup]]
) {
    gated_delta_net_sg_impl<128u>(
        arena, q_off, k_off, v_off, g_off, beta_off, state_off, dst_off, dims, use_carry, gate_per_channel, tgpig, tpitg);
}

kernel void gated_delta_net_sg64(
    device float* arena        [[buffer(0)]],
    constant ulong& q_off      [[buffer(1)]],
    constant ulong& k_off      [[buffer(2)]],
    constant ulong& v_off      [[buffer(3)]],
    constant ulong& g_off      [[buffer(4)]],
    constant ulong& beta_off   [[buffer(5)]],
    constant ulong& state_off  [[buffer(6)]],
    constant ulong& dst_off    [[buffer(7)]],
    constant uint4& dims       [[buffer(8)]], // batch, seq, heads, n
    constant uint& use_carry   [[buffer(9)]],
    constant uint& gate_per_channel [[buffer(10)]],
    uint3 tgpig                [[threadgroup_position_in_grid]],
    uint3 tpitg                [[thread_position_in_threadgroup]]
) {
    gated_delta_net_sg_impl<64u>(
        arena, q_off, k_off, v_off, g_off, beta_off, state_off, dst_off, dims, use_carry, gate_per_channel, tgpig, tpitg);
}

// ── Gated DeltaNet backward (f32) ────────────────────────────────────
// One thread per (batch, head), matching the forward's dispatch. Each
// thread replays its own scan forward into `hist` — the state entering
// every timestep — then walks it backwards accumulating gradients.
//
// The history is what costs memory: (seq + 1) n×n floats per (batch,
// head). Reconstructing states backwards instead, by dividing out
// exp(g), would avoid it, but the decay is < 1 so undoing it amplifies
// rounding by the product of its reciprocals — unbounded over a long
// prompt. `P = A ⊙ S[t-1]` and `m = kᵀP` are recomputed on the fly
// instead of stored, which costs two extra n² passes and keeps register
// pressure to two [n] rows.
//
// Forward, with S row-major [key, value] and A = exp(g):
//   P = A ⊙ S_{t-1};  m = kᵀP;  u = (v − m)·β;  S_t = P + k ⊗ u
//   y = c·qᵀS_t,  c = 1/√n
// Backward, dS carried from later timesteps:
//   dq  = c·S_t·dy          dS += c·q ⊗ dy
//   dk += dS·u              du  = kᵀdS
//   dv += β·du              dβ += ⟨v − m, du⟩       dm = −β·du
//   dk += P·dm              dS += k ⊗ dm           (dS is now dP)
//   dg  = A ⊙ ⟨S_{t-1}, dP⟩ dS_{t-1} = A ⊙ dP
// `dk` and `dS` each take two contributions and `du` must be read out of
// dS before the second pair lands — the order above is load-bearing.
//
// Gradients are written into one packed buffer; the host passes each
// slice's offset so `rlx_ir::GdnBackwardLayout` stays the single source
// of truth for the packing.
kernel void gated_delta_net_backward(
    device float* arena          [[buffer(0)]],
    constant ulong& q_off        [[buffer(1)]],
    constant ulong& k_off        [[buffer(2)]],
    constant ulong& v_off        [[buffer(3)]],
    constant ulong& g_off        [[buffer(4)]],
    constant ulong& beta_off     [[buffer(5)]],
    constant ulong& state_off    [[buffer(6)]],
    constant ulong& dy_off       [[buffer(7)]],
    constant ulong& hist_off     [[buffer(8)]],
    constant uint4& dims         [[buffer(9)]],  // batch, seq, heads, n
    constant uint& use_carry     [[buffer(10)]],
    constant uint& gate_per_channel [[buffer(11)]],
    constant ulong& dq_off       [[buffer(12)]],
    constant ulong& dk_off       [[buffer(13)]],
    constant ulong& dv_off       [[buffer(14)]],
    constant ulong& dg_off       [[buffer(15)]],
    constant ulong& dbeta_off    [[buffer(16)]],
    constant ulong& dstate_off   [[buffer(17)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]]
) {
    const uint b = dims.x, s = dims.y, h = dims.z, n = dims.w;
    if (n > GDN_MAX_N || n == 0u || tg_id >= b * h) return;

    const uint bi = tg_id / h;
    const uint hi = tg_id % h;
    const float scale = rsqrt(float(n));
    const uint hs_n = h * n;
    const ulong nn = (ulong)n * (ulong)n;

    // One threadgroup per (batch, head); `tid` indexes a row or a column
    // depending on the phase, so every reduction stays thread-local — a row
    // phase walks `ds[tid*n + j]` contiguously, a column phase walks
    // `ds[i*n + tid]` so neighbouring threads touch neighbouring addresses.
    //
    // This kernel is **memory-bound**, not compute-bound: the state history is
    // `(seq+1)·n²` floats per (batch, head) — 822 MB at the shapes a lens fit
    // uses — and it measured at ~93% of the machine's memory bandwidth. So the
    // phases below are fused as far as the barriers allow, to touch each n²
    // tile as few times as possible rather than to minimize arithmetic. Each
    // reverse timestep now reads `s_cur` once, `s_prev` once, and `ds` twice
    // read-modify-write; splitting them into one loop per term instead cost
    // ~12 tile passes against these 7.
    threadgroup float ta[GDN_MAX_N];    // the per-row gate A(i) for this timestep
    threadgroup float tvm[GDN_MAX_N];   // (v − m), carried from the forward
    threadgroup float tdm[GDN_MAX_N];   // dm
    threadgroup float tred[GDN_MAX_N];  // cross-thread reduction staging

    device float* hist = arena + hist_off
        + (ulong)tg_id * ((ulong)(s + 2u) * nn + (ulong)s * (ulong)n);
    device float* ds = hist + (ulong)(s + 1u) * nn;
    // `v − m` per timestep, recorded by the forward. It is `seq·n` floats
    // against the history's `seq·n²`, and keeping it removes a whole n²-tile
    // read of `s_prev` from every reverse step.
    device float* vmm_hist = hist + (ulong)(s + 2u) * nn;

    #define GDN_A(row_i, qkv, gb) (gate_per_channel != 0u \
        ? exp(arena[g_off + (qkv) + (row_i)]) : exp(arena[g_off + (gb)]))

    // ── forward, recording the state entering each timestep ──
    if (tid < n) {
        device const float* init = arena + state_off + (ulong)(bi * h + hi) * nn;
        for (uint j = 0u; j < n; ++j) {
            hist[tid * n + j] = (use_carry != 0u) ? init[tid * n + j] : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint ti = 0u; ti < s; ++ti) {
        const uint qkv_step = bi * s * hs_n + ti * hs_n + hi * n;
        const uint gb_step = bi * s * h + ti * h + hi;
        device const float* k_ptr = arena + k_off + qkv_step;
        device const float* v_ptr = arena + v_off + qkv_step;
        const float beta_t = arena[beta_off + gb_step];
        device const float* prev = hist + (ulong)ti * nn;
        device float* cur = hist + (ulong)(ti + 1u) * nn;

        // The gate, once per timestep rather than once per n² element — the
        // reductions below want `A(i)` inside their inner loop, and `exp` is far
        // too expensive to pay n² times for n distinct values.
        if (tid < n) { ta[tid] = GDN_A(tid, qkv_step, gb_step); }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // m = kᵀ(A ⊙ S_{t-1}), taken straight off S_{t-1}; keep (v − m) for the
        // reverse.   (column phase)
        //
        // Materializing `P = A ⊙ S_{t-1}` first would be the literal reading of
        // the recurrence, but it costs an extra write *and* read of an n² tile
        // to store a value used twice — and this kernel is bandwidth-bound, so
        // that is the whole cost. Folding `A` into both consumers takes the
        // forward scan from 5 n²-tile passes per timestep to 3.
        if (tid < n) {
            float acc = 0.0f;
            for (uint i = 0u; i < n; ++i) { acc += k_ptr[i] * ta[i] * prev[i * n + tid]; }
            const float vmm = v_ptr[tid] - acc;
            vmm_hist[ti * n + tid] = vmm;
            tvm[tid] = vmm * beta_t;   // u
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // S_t = A ⊙ S_{t-1} + k ⊗ u   (row phase)
        if (tid < n) {
            const float a = ta[tid];
            const float ki = k_ptr[tid];
            for (uint j = 0u; j < n; ++j) {
                cur[tid * n + j] = a * prev[tid * n + j] + ki * tvm[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // ── reverse ──
    if (tid < n) {
        for (uint j = 0u; j < n; ++j) { ds[tid * n + j] = 0.0f; }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint back = 0u; back < s; ++back) {
        const uint ti = s - 1u - back;
        const uint qkv_step = bi * s * hs_n + ti * hs_n + hi * n;
        const uint gb_step = bi * s * h + ti * h + hi;
        device const float* q_ptr = arena + q_off + qkv_step;
        device const float* k_ptr = arena + k_off + qkv_step;
        device const float* dy_ptr = arena + dy_off + qkv_step;
        const float beta_t = arena[beta_off + gb_step];
        device const float* s_prev = hist + (ulong)ti * nn;
        device const float* s_cur = hist + (ulong)(ti + 1u) * nn;
        device float* dq = arena + dq_off + qkv_step;
        device float* dk = arena + dk_off + qkv_step;
        device float* dv = arena + dv_off + qkv_step;

        if (tid < n) { tvm[tid] = vmm_hist[ti * n + tid]; }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // dq = c·S_t·dy ; dS += c·q ⊗ dy ; dk = β·(dS·(v − m))
        // Fused: `dS` is updated and immediately consumed by `dk`, so the tile
        // is read once and written once instead of three separate sweeps.
        if (tid < n) {
            const float qi = scale * q_ptr[tid];
            float dq_acc = 0.0f;
            float dk_acc = 0.0f;
            for (uint j = 0u; j < n; ++j) {
                dq_acc += s_cur[tid * n + j] * dy_ptr[j];
                const float d = ds[tid * n + j] + qi * dy_ptr[j];
                ds[tid * n + j] = d;
                dk_acc += d * tvm[j];
            }
            dq[tid] = scale * dq_acc;
            dk[tid] = beta_t * dk_acc;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // du = kᵀdS ; dv = β·du ; dβ += ⟨v − m, du⟩ ; dm = −β·du   (column phase)
        if (tid < n) {
            float du = 0.0f;
            for (uint i = 0u; i < n; ++i) { du += k_ptr[i] * ds[i * n + tid]; }
            dv[tid] = beta_t * du;
            tred[tid] = tvm[tid] * du;
            tdm[tid] = -beta_t * du;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float acc = 0.0f;
            for (uint j = 0u; j < n; ++j) { acc += tred[j]; }
            arena[dbeta_off + gb_step] = acc;
        }
        // `tred` is reused for dg below, so the dβ sum must finish reading it.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // dk += P·dm ; dS += k ⊗ dm ; dg = A·⟨S_{t-1}, dP⟩ ; dS_{t-1} = A ⊙ dP
        // All four need `s_prev` or `ds` at the same (i, j), so they collapse
        // into one sweep: one `s_prev` read, one `ds` read-modify-write.
        if (tid < n) {
            const float a = GDN_A(tid, qkv_step, gb_step);
            const float ki = k_ptr[tid];
            float dk_acc = 0.0f;
            float dg_acc = 0.0f;
            for (uint j = 0u; j < n; ++j) {
                const float sp = s_prev[tid * n + j];
                dk_acc += sp * tdm[j];
                const float d = ds[tid * n + j] + ki * tdm[j];
                dg_acc += sp * d;
                ds[tid * n + j] = d * a;
            }
            dk[tid] += a * dk_acc;
            if (gate_per_channel != 0u) {
                arena[dg_off + qkv_step + tid] = dg_acc * a;
            } else {
                tred[tid] = dg_acc * a;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if (gate_per_channel == 0u && tid == 0u) {
            float acc = 0.0f;
            for (uint i = 0u; i < n; ++i) { acc += tred[i]; }
            arena[dg_off + gb_step] = acc;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    if (use_carry != 0u && tid < n) {
        device float* dstate = arena + dstate_off + (ulong)(bi * h + hi) * nn;
        for (uint j = 0u; j < n; ++j) { dstate[tid * n + j] = ds[tid * n + j]; }
    }
    #undef GDN_A
}

// ── Selective scan (Mamba SSM, f32) ─────────────────────────────────
// One thread per (batch, channel); each thread owns a private state
// vector of size n (n ≤ SSM_MAX_N) and scans sequentially over seq.
// Inputs (float indices): x, delta [b,s,h]; a [h,n]; b, c [b,s,n].
// Output [b,s,h]. Matches `execute_selective_scan_f32` on CPU:
//   h[t] = exp(Δ·A)·h[t-1] + Δ·B·x;   y[t] = Σ_n C·h[t]
#define SSM_MAX_N 128u
kernel void selective_scan(
    device float* arena       [[buffer(0)]],
    constant uint& x_off      [[buffer(1)]],
    constant uint& delta_off  [[buffer(2)]],
    constant uint& a_off      [[buffer(3)]],
    constant uint& b_off      [[buffer(4)]],
    constant uint& c_off      [[buffer(5)]],
    constant uint& dst_off    [[buffer(6)]],
    constant uint4& dims      [[buffer(7)]], // batch, seq, hidden, n
    uint gid [[thread_position_in_grid]]
) {
    uint b = dims.x, s = dims.y, h = dims.z, n = dims.w;
    if (n > SSM_MAX_N || gid >= b * h) return;

    uint bi = gid / h;
    uint ci = gid % h;

    float state[SSM_MAX_N];
    for (uint i = 0; i < n; ++i) {
        state[i] = 0.0f;
    }

    // a[ci, :] is constant across the sequence for this channel.
    uint a_base = a_off + ci * n;

    for (uint si = 0; si < s; ++si) {
        uint bsh = bi * s * h + si * h + ci;   // x/delta/out element offset
        uint bsn = (bi * s + si) * n;          // b/c row base
        float d = arena[delta_off + bsh];
        float xv = arena[x_off + bsh];
        float acc = 0.0f;
        for (uint ni = 0; ni < n; ++ni) {
            float da = exp(d * arena[a_base + ni]);
            float st = da * state[ni] + d * arena[b_off + bsn + ni] * xv;
            state[ni] = st;
            acc += arena[c_off + bsn + ni] * st;
        }
        arena[dst_off + bsh] = acc;
    }
}

// Input projection for `lstm`: xproj[b,t,r] = bias[r] + dot(W_ih[r,:], x[b,t,:])
// for every (batch, timestep, gate row) at once.
//
// `W_ih · x_t` does not depend on the recurrent state, so evaluating it inside the
// timestep loop wastes the machine: that loop runs in ONE threadgroup per batch
// item (the recurrence is inherently sequential), so at batch=1 a single core
// grinds through `seq × 4H × in_sz` MACs while the rest of the GPU idles.
// Hoisting it here makes it a fully parallel pass over `batch·seq·4H` threads and
// leaves the recurrence with only the `W_hh · h_prev` term — for a 192→128 LSTM
// that is 2.5× less sequential work per step.
//
// Accumulation order is preserved exactly (bias, then `j` ascending, then the
// hidden term `j` ascending back in `lstm`), so results stay bit-identical to the
// old fused form and to `execute_lstm_f32`.
kernel void lstm_input_proj(
    device float* arena      [[buffer(0)]],
    constant uint& x_off     [[buffer(1)]],
    constant uint& wih_off   [[buffer(2)]],
    constant uint& bias_off  [[buffer(3)]],
    constant uint& dst_off   [[buffer(4)]],
    constant uint4& dims     [[buffer(5)]], // batch, seq, in_l, four_h
    uint gid [[thread_position_in_grid]]
) {
    uint b = dims.x, s = dims.y, in_sz = dims.z, four_h = dims.w;
    if (gid >= b * s * four_h) return;
    uint r = gid % four_h;   // gate row within [4H]
    uint bt = gid / four_h;  // flattened (batch, timestep)
    float acc = arena[bias_off + r];
    uint wih_row = wih_off + r * in_sz;
    uint x_base = x_off + bt * in_sz;
    for (uint j = 0u; j < in_sz; ++j) {
        acc += arena[wih_row + j] * arena[x_base + j];
    }
    arena[dst_off + bt * four_h + r] = acc;
}

// LSTM (gate order i, f, g, o; single merged bias). Dispatched once per (layer,
// direction) by `encode_lstm`, which loops layers×dirs and ping-pongs
// intermediate layer outputs through an in-arena scratch region (x_off/dst_off
// are absolute arena word offsets). The `bias + W_ih·x` term is precomputed per
// (batch, timestep, gate row) by `lstm_input_proj` and read from `xproj_off`, so
// this kernel only walks the recurrent term. `h0_off`/`c0_off` (0 → 0) seed
// hidden/cell state; `more` = (h0_off, out_width, dir_off, reverse). Matches
// `execute_lstm_f32` on CPU. hidden ≤ LSTM_MAX_H.
//
// One threadgroup per batch item, and **one thread per gate row** (`4·hidden`
// threads, capped at the pipeline limit). The dominant cost is the `W_hh·h_prev`
// dot product, which has `4·hidden` independent rows; giving each its own thread
// makes that phase 4× wider than the older one-thread-per-*unit* layout, where a
// single thread walked all four gate rows in sequence. Threads past `hidden` own
// no unit and sit out the gate phase, but still take every barrier.
//
// Two threadgroup arrays: `h_sh` holds `h_prev` (static, `LSTM_MAX_H`), and `z_sh`
// holds the `4·hidden` gate pre-activations (dynamic, sized by the encoder — a
// static `4·LSTM_MAX_H` would burn 16 KiB and cut occupancy for every shape).
#define LSTM_MAX_H 1024u
kernel void lstm(
    device float* arena          [[buffer(0)]],
    constant uint& xproj_off     [[buffer(1)]],
    constant uint& whh_off       [[buffer(2)]],
    constant uint& dst_off       [[buffer(3)]],
    constant uint4& dims         [[buffer(4)]], // batch, seq, carry, hidden
    constant uint4& more         [[buffer(5)]], // h0_off, out_width, dir_off, reverse
    constant uint& c0_off        [[buffer(6)]],
    threadgroup float* z_sh      [[threadgroup(0)]], // 4·hidden floats
    uint gid      [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint tg_size  [[threads_per_threadgroup]]
) {
    uint b = dims.x, s = dims.y, h = dims.w;
    // No `tid >= h` early-out: every thread must reach every barrier below.
    if (h > LSTM_MAX_H || gid >= b) return;
    uint bi = gid;
    uint k = tid; // owns hidden unit `k` only while `k < h`
    uint four_h = 4u * h;
    uint h0_off = more.x, out_width = more.y, dir_off = more.z, reverse = more.w;

    threadgroup float h_sh[LSTM_MAX_H];
    float c_k = 0.0f;
    if (k < h) {
        h_sh[k] = (h0_off != 0u) ? arena[h0_off + bi * h + k] : 0.0f;
        c_k = (c0_off != 0u) ? arena[c0_off + bi * h + k] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0; step < s; ++step) {
        uint t = (reverse != 0u) ? (s - 1u - step) : step;
        uint proj_base = xproj_off + (bi * s + t) * four_h;

        // Phase 1 — gate pre-activations, one row per thread (strided when the
        // threadgroup is narrower than `4·hidden`).
        for (uint r = tid; r < four_h; r += tg_size) {
            float acc = arena[proj_base + r];
            uint whh_row = whh_off + r * h;
            for (uint j = 0u; j < h; ++j) {
                acc += arena[whh_row + j] * h_sh[j];
            }
            z_sh[r] = acc;
        }
        // Publish z_sh, and finish every h_prev read before phase 2 overwrites it.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2 — one thread per hidden unit: gates, cell update, output.
        // Rows for unit k are i=k, f=h+k, g=2h+k, o=3h+k.
        if (k < h) {
            float zi = z_sh[k];
            float zf = z_sh[h + k];
            float zg = z_sh[2u * h + k];
            float zo = z_sh[3u * h + k];
            // PRECISE transcendentals, deliberately.
            //
            // Metal's default `exp`/`tanh` are the fast variants, and they are
            // not accurate enough for this recurrence: with them the output is
            // correct for hidden <= 32 and then diverges by O(1) at wider
            // hidden — individual units collapsing to exactly 0.0 for a couple
            // of steps before the (contractive) state recovers. CPU, CUDA and
            // wgpu-on-NVIDIA-Vulkan all match an independent f64 reference;
            // only the Apple GPU path did not.
            //
            // It is specifically the transcendentals: the same wrong answer
            // survives changing the thread layout (4·hidden vs hidden), moving
            // the gate values between threadgroup memory and registers, making
            // `z_sh` static instead of dynamic, computing the input projection
            // inline instead of reading the table, carrying the cell state in
            // threadgroup memory, and turning off fast-math via
            // `MTLCompileOptions`. Swapping in `precise::` fixes it at every
            // width. See `rlx-runtime/tests/lstm_three_way.rs`.
            float i_g = 1.0f / (1.0f + metal::precise::exp(-zi));
            float f_g = 1.0f / (1.0f + metal::precise::exp(-zf));
            float g_g = metal::precise::tanh(clamp(zg, -15.0f, 15.0f));
            float o_g = 1.0f / (1.0f + metal::precise::exp(-zo));
            c_k = f_g * c_k + i_g * g_g;
            float h_k = o_g * metal::precise::tanh(c_k);
            h_sh[k] = h_k;
            arena[dst_off + (bi * s + t) * out_width + dir_off + k] = h_k;
        }
        // Publish h_sh, and finish every z_sh read before the next step rewrites it.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Carry: thread the final state back into h0/c0 IN PLACE. `Op::Lstm`'s
    // contract for `carry` is that `hn`/`cn` overwrite `h0`/`c0` so the next
    // decode step continues the sequence — without this the state is only ever
    // *seeded*, every step restarts from the same h0/c0, and the wrongness is
    // silent (plausible-looking outputs, wrong sequence). `dims.z` carries the
    // flag rather than testing `h0_off != 0`, because arena offset 0 is a legal
    // placement for the state tensor.
    if (dims.z != 0u && k < h) {
        arena[h0_off + bi * h + k] = h_sh[k];
        arena[c0_off + bi * h + k] = c_k;
    }
}

// Single-layer unidirectional GRU (gate order r, z, n; linear_before_reset=1;
// separate b_ih/b_hh; h0 = 0). One threadgroup per batch item; thread `k` owns
// hidden unit `k`. Matches `execute_gru_f32` on CPU.
#define GRU_MAX_H 1024u
// GRU dispatched once per (layer, direction) — the caller (`encode_gru`) loops
// layers×dirs, ping-ponging intermediate layer outputs through an in-arena
// scratch region (x_off/dst_off are absolute arena word offsets, possibly into
// scratch). `dims.z` = in_l (input_size for layer 0, else dirs·hidden). `more`
// carries h0_off (0 → h0=0, else seed from arena[h0_off+bi·h+k]), out_width =
// dirs·hidden, dir_off = dir·hidden (this dir owns [dir_off,dir_off+h)), and
// reverse (walk the sequence backwards). Single-layer/unidir/no-carry reduces to
// the original kernel (h0_off=0, out_width=h, dir_off=0, reverse=0).
kernel void gru(
    device float* arena      [[buffer(0)]],
    constant uint& x_off     [[buffer(1)]],
    constant uint& wih_off   [[buffer(2)]],
    constant uint& whh_off   [[buffer(3)]],
    constant uint& bih_off   [[buffer(4)]],
    constant uint& bhh_off   [[buffer(5)]],
    constant uint& dst_off   [[buffer(6)]],
    constant uint4& dims     [[buffer(7)]], // batch, seq, in_l, hidden
    constant uint4& more     [[buffer(8)]], // h0_off, out_width, dir_off, reverse
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint b = dims.x, s = dims.y, in_sz = dims.z, h = dims.w;
    if (h > GRU_MAX_H || gid >= b || tid >= h) return;
    uint bi = gid, k = tid;
    uint h0_off = more.x, out_width = more.y, dir_off = more.z, reverse = more.w;

    threadgroup float h_sh[GRU_MAX_H];
    h_sh[k] = (h0_off != 0u) ? arena[h0_off + bi * h + k] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0; step < s; ++step) {
        uint t = (reverse != 0u) ? (s - 1u - step) : step;
        uint x_base = x_off + (bi * s + t) * in_sz;
        // Gate rows r=k, z=h+k, n=2h+k. Input and hidden parts kept separate
        // because the reset gate multiplies the hidden term after its bias.
        float xi[3], hi[3];
        for (uint g = 0u; g < 3u; ++g) {
            uint r = g * h + k;
            float ax = arena[bih_off + r];
            uint wih_row = wih_off + r * in_sz;
            for (uint j = 0u; j < in_sz; ++j) {
                ax += arena[wih_row + j] * arena[x_base + j];
            }
            float ah = arena[bhh_off + r];
            uint whh_row = whh_off + r * h;
            for (uint j = 0u; j < h; ++j) {
                ah += arena[whh_row + j] * h_sh[j];
            }
            xi[g] = ax;
            hi[g] = ah;
        }
        // NOT `precise::` here, unlike `kernel void lstm`. GRU drifts with size
        // (3.0e-7 at hidden 32 up to 3.6e-6 at hidden 256 / seq 1024) but that
        // drift is ordinary f32 accumulation in the O(hidden^2) matvec, not fast
        // `exp` error: switching these three to `precise::` moved the numbers by
        // less than noise (2.03e-6 -> 1.43e-6 at one size, 2.68e-6 -> 2.80e-6 at
        // another) and never crossed a cliff out to hidden 256 / seq 1024. The
        // LSTM is different because its error feeds a saturating gate.
        float rg = 1.0f / (1.0f + exp(-(xi[0] + hi[0])));
        float zg = 1.0f / (1.0f + exp(-(xi[1] + hi[1])));
        float ng = tanh(clamp(xi[2] + rg * hi[2], -15.0f, 15.0f));
        float h_k = (1.0f - zg) * ng + zg * h_sh[k];
        // Finish reading h_prev across all threads before overwriting.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        h_sh[k] = h_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        arena[dst_off + (bi * s + t) * out_width + dir_off + k] = h_k;
    }
}

// Elman RNN (`relu_flag` ? relu : tanh). Dispatched once per (layer, direction)
// by `encode_rnn` — same in-arena scratch ping-pong and `dims.z`=in_l / `more`
// convention as `gru` above. Single-layer/unidir/no-carry reduces to the
// original kernel. Matches `execute_rnn_f32` on CPU.
#define RNN_MAX_H 1024u
kernel void rnn(
    device float* arena       [[buffer(0)]],
    constant uint& x_off      [[buffer(1)]],
    constant uint& wih_off    [[buffer(2)]],
    constant uint& whh_off    [[buffer(3)]],
    constant uint& bias_off   [[buffer(4)]],
    constant uint& dst_off    [[buffer(5)]],
    constant uint4& dims      [[buffer(6)]], // batch, seq, in_l, hidden
    constant uint& relu_flag  [[buffer(7)]],
    constant uint4& more      [[buffer(8)]], // h0_off, out_width, dir_off, reverse
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint b = dims.x, s = dims.y, in_sz = dims.z, h = dims.w;
    if (h > RNN_MAX_H || gid >= b || tid >= h) return;
    uint bi = gid, k = tid;
    uint h0_off = more.x, out_width = more.y, dir_off = more.z, reverse = more.w;

    threadgroup float h_sh[RNN_MAX_H];
    h_sh[k] = (h0_off != 0u) ? arena[h0_off + bi * h + k] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0; step < s; ++step) {
        uint t = (reverse != 0u) ? (s - 1u - step) : step;
        uint x_base = x_off + (bi * s + t) * in_sz;
        float acc = arena[bias_off + k];
        uint wih_row = wih_off + k * in_sz;
        for (uint j = 0u; j < in_sz; ++j) {
            acc += arena[wih_row + j] * arena[x_base + j];
        }
        uint whh_row = whh_off + k * h;
        for (uint j = 0u; j < h; ++j) {
            acc += arena[whh_row + j] * h_sh[j];
        }
        float h_k = relu_flag != 0u ? fmax(acc, 0.0f) : tanh(acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        h_sh[k] = h_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        arena[dst_off + (bi * s + t) * out_width + dir_off + k] = h_k;
    }
}

// Mamba-2 / SSD scalar-decay scan. One thread per (batch, head, head_dim_pos);
// each owns a private N-state vector and scans the sequence. Matches
// `execute_mamba2_f32` on CPU. n ≤ MAMBA2_MAX_N.
#define MAMBA2_MAX_N 128u
kernel void mamba2(
    device float* arena      [[buffer(0)]],
    constant uint& x_off     [[buffer(1)]],
    constant uint& dt_off    [[buffer(2)]],
    constant uint& a_off     [[buffer(3)]],
    constant uint& b_off     [[buffer(4)]],
    constant uint& c_off     [[buffer(5)]],
    constant uint& dst_off   [[buffer(6)]],
    constant uint4& dims     [[buffer(7)]], // batch, seq, heads, (head_dim<<16 | state_size)
    uint gid [[thread_position_in_grid]]
) {
    uint bn = dims.x, s = dims.y, hh = dims.z;
    uint p = dims.w >> 16, n = dims.w & 0xffffu;
    if (n > MAMBA2_MAX_N || gid >= bn * hh * p) return;

    uint pi = gid % p;
    uint hi = (gid / p) % hh;
    uint bi = gid / (p * hh);

    float state[MAMBA2_MAX_N];
    for (uint i = 0u; i < n; ++i) {
        state[i] = 0.0f;
    }
    float ah = arena[a_off + hi];

    for (uint t = 0u; t < s; ++t) {
        uint bsh = (bi * s + t) * hh + hi;
        float dt_t = arena[dt_off + bsh];
        float da = exp(dt_t * ah);
        float dtx = dt_t * arena[x_off + bsh * p + pi];
        uint bc = bsh * n;
        float acc = 0.0f;
        for (uint ni = 0u; ni < n; ++ni) {
            float st = da * state[ni] + dtx * arena[b_off + bc + ni];
            state[ni] = st;
            acc += st * arena[c_off + bc + ni];
        }
        arena[dst_off + bsh * p + pi] = acc;
    }
}

// RMSNorm backward (wrt: 0=dx, 1=dgamma, 2=dbeta). One threadgroup per row.
kernel void rms_norm_bwd(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device const float* dy [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& inner [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint& wrt [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    if (wrt != 0u) return;
    threadgroup float partial[256];
    float local_dot = 0.0f;
    for (uint i = tid; i < inner; i += tsize) {
        float xv = x[row * inner + i];
        float gv = gamma[i];
        float dyv = dy[row * inner + i];
        local_dot += dyv * gv * xv;
    }
    // Both reductions halve with `(n + 1) / 2` rather than `tsize / 2`. A
    // threadgroup is `min(256, inner)` threads, so a row narrower than 256 and
    // not a power of two — 1536/2 heads, say — would otherwise drop the odd
    // element at every level and silently under-sum.
    partial[tid] = local_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = tsize; n > 1u; ) {
        uint half_n = (n + 1u) / 2u;
        if (tid + half_n < n) partial[tid] += partial[tid + half_n];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        n = half_n;
    }
    float dot = partial[0] / float(inner);
    // `partial` is reused for the sum of squares below, and every thread has
    // just read `partial[0]`. Without this barrier a thread that reaches the
    // reuse first overwrites `partial[0]` while another SIMD group is still
    // reading `dot` from it — 256 threads span 8 SIMD groups, which diverge
    // freely, so that race is real and intermittent.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float local_ss = 0.0f;
    for (uint i = tid; i < inner; i += tsize) {
        float xv = x[row * inner + i];
        local_ss += xv * xv;
    }
    partial[tid] = local_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = tsize; n > 1u; ) {
        uint half_n = (n + 1u) / 2u;
        if (tid + half_n < n) partial[tid] += partial[tid + half_n];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        n = half_n;
    }
    float inv_r = rsqrt(partial[0] / float(inner) + eps);
    // Cross term is inv_r³ (= inv_r2·inv_r below), NOT inv_r⁴: outer ·inv_r already supplies
    // one factor, so the inner term uses inv_r2. The prior inv_r3-then-·inv_r was a stray 1/r.
    float inv_r2 = inv_r * inv_r;
    for (uint i = tid; i < inner; i += tsize) {
        float xv = x[row * inner + i];
        float gv = gamma[i];
        float dyv = dy[row * inner + i];
        float term = gv * dyv - xv * dot * inv_r2;
        out[row * inner + i] = term * inv_r;
    }
}

kernel void rms_norm_bwd_param(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device const float* dy [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& inner [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant uint& wrt [[buffer(8)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tid != 0u) return;
    for (uint i = 0; i < inner; ++i) out[i] = 0.0f;
    for (uint row = 0; row < rows; ++row) {
        float sumsq = 0.0f;
        for (uint i = 0; i < inner; ++i) {
            float xv = x[row * inner + i];
            sumsq += xv * xv;
        }
        float inv_r = rsqrt(sumsq / float(inner) + eps);
        if (wrt == 1u) {
            for (uint i = 0; i < inner; ++i) {
                out[i] += dy[row * inner + i] * x[row * inner + i] * inv_r;
            }
        } else {
            for (uint i = 0; i < inner; ++i) {
                out[i] += dy[row * inner + i];
            }
        }
    }
}

// Per-row RMS inverse scale — scratch for parallel dgamma/dbeta.
kernel void rms_norm_bwd_inv_r_f32(
    device const float* x [[buffer(0)]],
    device float* inv_r [[buffer(1)]],
    constant uint& inner [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint row [[thread_position_in_grid]]
) {
    float sumsq = 0.0f;
    for (uint i = 0; i < inner; ++i) {
        float xv = x[row * inner + i];
        sumsq += xv * xv;
    }
    inv_r[row] = rsqrt(sumsq / float(inner) + eps);
}

// Reduce dy·x·inv_r (gamma) or dy (beta) across rows — one thread per param.
kernel void rms_norm_bwd_param_reduce_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device const float* inv_r [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& inner [[buffer(5)]],
    constant uint& wrt [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= inner) return;
    float acc = 0.0f;
    for (uint row = 0; row < rows; ++row) {
        if (wrt == 1u) {
            acc += dy[row * inner + i] * x[row * inner + i] * inv_r[row];
        } else {
            acc += dy[row * inner + i];
        }
    }
    out[i] = acc;
}

// LayerNorm backward (last-axis rows). Matches CPU `LayerNormBackward*`.
// One threadgroup per row; power-of-2 TG reduction.
kernel void layer_norm_bwd(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* dy [[buffer(2)]],
    device float* dx [[buffer(3)]],
    constant uint& inner [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    threadgroup float partial_a[256];
    threadgroup float partial_b[256];
    float n_inv = 1.0f / float(inner);

    float local_sum = 0.0f;
    for (uint i = tid; i < inner; i += tsize) {
        local_sum += x[row * inner + i];
    }
    partial_a[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial_a[tid] += partial_a[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = partial_a[0] * n_inv;

    float local_var = 0.0f;
    for (uint i = tid; i < inner; i += tsize) {
        float d = x[row * inner + i] - mean;
        local_var += d * d;
    }
    // Barrier before `partial*` is reused for the next reduction: every
    // thread has just read slot 0, and a threadgroup spans several SIMD
    // groups that diverge freely, so without this one group can overwrite
    // slot 0 while another is still reading it. Intermittent by nature.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    partial_a[tid] = local_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial_a[tid] += partial_a[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(partial_a[0] * n_inv + eps);

    float local_sy = 0.0f;
    float local_sxh = 0.0f;
    for (uint i = tid; i < inner; i += tsize) {
        float xh = (x[row * inner + i] - mean) * inv_std;
        float sy = dy[row * inner + i] * gamma[i];
        local_sy += sy;
        local_sxh += sy * xh;
    }
    // Barrier before `partial*` is reused for the next reduction: every
    // thread has just read slot 0, and a threadgroup spans several SIMD
    // groups that diverge freely, so without this one group can overwrite
    // slot 0 while another is still reading it. Intermittent by nature.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    partial_a[tid] = local_sy;
    partial_b[tid] = local_sxh;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_a[tid] += partial_a[tid + stride];
            partial_b[tid] += partial_b[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float m_sy = partial_a[0] * n_inv;
    float m_sxh = partial_b[0] * n_inv;

    for (uint i = tid; i < inner; i += tsize) {
        float xh = (x[row * inner + i] - mean) * inv_std;
        float sy = dy[row * inner + i] * gamma[i];
        dx[row * inner + i] = inv_std * (sy - m_sy - xh * m_sxh);
    }
}

// Serial dgamma: one thread walks all rows (small-row / no-scratch path).
kernel void layer_norm_bwd_gamma(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dgamma [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& inner [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tid != 0u) return;
    for (uint i = 0; i < inner; ++i) dgamma[i] = 0.0f;
    float n_inv = 1.0f / float(inner);
    for (uint row = 0; row < rows; ++row) {
        float sum = 0.0f;
        for (uint i = 0; i < inner; ++i) sum += x[row * inner + i];
        float mean = sum * n_inv;
        float var = 0.0f;
        for (uint i = 0; i < inner; ++i) {
            float d = x[row * inner + i] - mean;
            var += d * d;
        }
        float inv_std = rsqrt(var * n_inv + eps);
        for (uint i = 0; i < inner; ++i) {
            float xh = (x[row * inner + i] - mean) * inv_std;
            dgamma[i] += dy[row * inner + i] * xh;
        }
    }
}

// Per-row mean + inv_std into scratch[row*2 + {0,1}] for parallel dgamma.
kernel void layer_norm_bwd_stats_f32(
    device const float* x [[buffer(0)]],
    device float* stats [[buffer(1)]],
    constant uint& inner [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint row [[thread_position_in_grid]]
) {
    float n_inv = 1.0f / float(inner);
    float sum = 0.0f;
    for (uint i = 0; i < inner; ++i) sum += x[row * inner + i];
    float mean = sum * n_inv;
    float var = 0.0f;
    for (uint i = 0; i < inner; ++i) {
        float d = x[row * inner + i] - mean;
        var += d * d;
    }
    stats[row * 2u + 0u] = mean;
    stats[row * 2u + 1u] = rsqrt(var * n_inv + eps);
}

// One thread per last-axis index: sum_r dy[r,i] * x_hat[r,i].
kernel void layer_norm_bwd_gamma_reduce_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device const float* stats [[buffer(2)]],
    device float* dgamma [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& inner [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= inner) return;
    float acc = 0.0f;
    for (uint row = 0; row < rows; ++row) {
        float mean = stats[row * 2u + 0u];
        float inv_std = stats[row * 2u + 1u];
        float xh = (x[row * inner + i] - mean) * inv_std;
        acc += dy[row * inner + i] * xh;
    }
    dgamma[i] = acc;
}

// SIMD-parallel variant: one 32-wide threadgroup (== 1 SIMD group) per column
// `i`; the 32 lanes split the `rows` reduction and combine with simd_sum. The
// scalar kernel above dispatches ONE thread per column, each serially summing
// all rows (batch·seq ≈ 1024) — low occupancy + a fully serial reduction. This
// adds 32× row parallelism (same win as `sdpa_simd`'s softmax).
kernel void layer_norm_bwd_gamma_reduce_simd(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device const float* stats [[buffer(2)]],
    device float* dgamma [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& inner [[buffer(5)]],
    uint i [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    if (i >= inner) return;
    float local = 0.0f;
    for (uint row = tid; row < rows; row += tsize) {
        float mean = stats[row * 2u + 0u];
        float inv_std = stats[row * 2u + 1u];
        float xh = (x[row * inner + i] - mean) * inv_std;
        local += dy[row * inner + i] * xh;
    }
    float total = simd_sum(local);
    if (tid == 0) {
        dgamma[i] = total;
    }
}

// GroupNorm (NCHW) backward — matches CPU `training_bwd::group_norm_backward_*`.
// One threadgroup per (batch, group); 256-wide reductions.
kernel void group_norm_bwd_input(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* dy [[buffer(2)]],
    device float* dx [[buffer(3)]],
    constant uint4& nchw [[buffer(4)]],
    constant uint& num_groups [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint ng [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    uint batch = nchw.x;
    uint c = nchw.y;
    uint h = nchw.z;
    uint w = nchw.w;
    if (ng >= batch * num_groups) return;
    uint n = ng / num_groups;
    uint g = ng % num_groups;
    uint cpg = c / num_groups;
    uint c0 = g * cpg;
    uint spatial = h * w;
    uint count = cpg * spatial;
    float n_inv = 1.0f / float(count);
    uint plane = c * spatial;
    uint b_base = n * plane;

    threadgroup float partial_a[256];
    threadgroup float partial_b[256];

    float local_sum = 0.0f;
    for (uint i = tid; i < count; i += tsize) {
        uint c_off = i / spatial;
        uint s = i % spatial;
        local_sum += x[b_base + (c0 + c_off) * spatial + s];
    }
    partial_a[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial_a[tid] += partial_a[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = partial_a[0] * n_inv;

    float local_var = 0.0f;
    for (uint i = tid; i < count; i += tsize) {
        uint c_off = i / spatial;
        uint s = i % spatial;
        float d = x[b_base + (c0 + c_off) * spatial + s] - mean;
        local_var += d * d;
    }
    // Barrier before `partial*` is reused for the next reduction: every
    // thread has just read slot 0, and a threadgroup spans several SIMD
    // groups that diverge freely, so without this one group can overwrite
    // slot 0 while another is still reading it. Intermittent by nature.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    partial_a[tid] = local_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial_a[tid] += partial_a[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(partial_a[0] * n_inv + eps);

    float local_sy = 0.0f;
    float local_sxh = 0.0f;
    for (uint i = tid; i < count; i += tsize) {
        uint c_off = i / spatial;
        uint s = i % spatial;
        uint gi = c0 + c_off;
        float xh = (x[b_base + gi * spatial + s] - mean) * inv_std;
        float sy = dy[b_base + gi * spatial + s] * gamma[gi];
        local_sy += sy;
        local_sxh += sy * xh;
    }
    // Barrier before `partial*` is reused for the next reduction: every
    // thread has just read slot 0, and a threadgroup spans several SIMD
    // groups that diverge freely, so without this one group can overwrite
    // slot 0 while another is still reading it. Intermittent by nature.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    partial_a[tid] = local_sy;
    partial_b[tid] = local_sxh;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_a[tid] += partial_a[tid + stride];
            partial_b[tid] += partial_b[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float m_sy = partial_a[0] * n_inv;
    float m_sxh = partial_b[0] * n_inv;

    for (uint i = tid; i < count; i += tsize) {
        uint c_off = i / spatial;
        uint s = i % spatial;
        uint gi = c0 + c_off;
        float xh = (x[b_base + gi * spatial + s] - mean) * inv_std;
        float sy = dy[b_base + gi * spatial + s] * gamma[gi];
        dx[b_base + gi * spatial + s] = inv_std * (sy - m_sy - xh * m_sxh);
    }
}

kernel void group_norm_bwd_gamma(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dgamma [[buffer(2)]],
    constant uint4& nchw [[buffer(3)]],
    constant uint& num_groups [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tid != 0u) return;
    uint n = nchw.x;
    uint c = nchw.y;
    uint h = nchw.z;
    uint w = nchw.w;
    uint spatial = h * w;
    uint plane = c * spatial;
    uint cpg = c / num_groups;
    float n_inv = 1.0f / float(cpg * spatial);
    for (uint ch = 0; ch < c; ++ch) dgamma[ch] = 0.0f;
    for (uint bn = 0; bn < n; ++bn) {
        uint b_base = bn * plane;
        for (uint g = 0; g < num_groups; ++g) {
            uint c0 = g * cpg;
            float mean = 0.0f;
            for (uint ci = 0; ci < cpg; ++ci) {
                uint base = b_base + (c0 + ci) * spatial;
                for (uint s = 0; s < spatial; ++s) mean += x[base + s];
            }
            mean *= n_inv;
            float var = 0.0f;
            for (uint ci = 0; ci < cpg; ++ci) {
                uint base = b_base + (c0 + ci) * spatial;
                for (uint s = 0; s < spatial; ++s) {
                    float d = x[base + s] - mean;
                    var += d * d;
                }
            }
            float inv_std = rsqrt(var * n_inv + eps);
            for (uint ci = 0; ci < cpg; ++ci) {
                uint gi = c0 + ci;
                uint x_base = b_base + gi * spatial;
                uint dy_base = b_base + gi * spatial;
                float acc = dgamma[gi];
                for (uint s = 0; s < spatial; ++s) {
                    float xh = (x[x_base + s] - mean) * inv_std;
                    acc += dy[dy_base + s] * xh;
                }
                dgamma[gi] = acc;
            }
        }
    }
}

kernel void group_norm_bwd_beta(
    device const float* dy [[buffer(0)]],
    device float* dbeta [[buffer(1)]],
    constant uint4& nchw [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tid != 0u) return;
    uint n = nchw.x;
    uint c = nchw.y;
    uint h = nchw.z;
    uint w = nchw.w;
    uint spatial = h * w;
    uint plane = c * spatial;
    for (uint ch = 0; ch < c; ++ch) dbeta[ch] = 0.0f;
    for (uint bn = 0; bn < n; ++bn) {
        uint b_base = bn * plane;
        for (uint ch = 0; ch < c; ++ch) {
            uint dy_base = b_base + ch * spatial;
            float acc = dbeta[ch];
            for (uint s = 0; s < spatial; ++s) acc += dy[dy_base + s];
            dbeta[ch] = acc;
        }
    }
}

kernel void rope_bwd(
    device const float* dy [[buffer(0)]],
    device const float* cos [[buffer(1)]],
    device const float* sin [[buffer(2)]],
    device float* dx [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& seq [[buffer(5)]],
    constant uint& hidden [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant uint& n_rot [[buffer(8)]],
    constant uint& cos_len [[buffer(9)]],
    constant uint& cos_row_stride [[buffer(10)]],
    constant uint& interleaved [[buffer(11)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint hi = gid.y;
    uint bs = gid.z;
    if (d >= head_dim) return;
    uint nh = hidden / head_dim;
    if (hi >= nh) return;
    if (bs >= batch * seq) return;
    uint bi = bs / seq;
    uint si = bs % seq;
    uint rot_half = n_rot / 2u;
    // The table's ACTUAL row width, passed in from its last dimension. Neither
    // head_dim/2 nor n_rot/2 is right in general — the layout is a per-model
    // choice (Qwen3.5 pads to head_dim/2 and uses the leading n_rot/2 columns;
    // DeepSeek-V4 MLA packs n_rot/2 exactly). Hardcoding `rot_half` here agreed
    // with every other backward kernel and disagreed with the forward.
    uint tab_off = (si * cos_row_stride) % max(cos_len, 1u);
    uint dy_base = bi * seq * hidden + si * hidden + hi * head_dim;
    uint dx_base = dy_base;
    // `interleaved` = GptJ pairing (adjacent lanes 2i / 2i+1), the GGUF
    // convention; else NeoX rotate-half (lane i with lane i + rot_half). The
    // forward carried this distinction and the backward did not, so every GptJ
    // rotation used to get a NeoX adjoint.
    if (interleaved != 0u) {
        // One thread per PAIR: the even lane writes both halves of its pair.
        if (d < n_rot && (d & 1u) == 0u) {
            uint i = d >> 1u;
            float y1 = dy[dy_base + 2u * i];
            float y2 = dy[dy_base + 2u * i + 1u];
            float c = cos[tab_off + i];
            float s = sin[tab_off + i];
            dx[dx_base + 2u * i] = y1 * c + y2 * s;
            dx[dx_base + 2u * i + 1u] = -y1 * s + y2 * c;
        } else if (d >= n_rot) {
            dx[dx_base + d] = dy[dy_base + d];
        }
    } else {
        if (d < rot_half) {
            float y1 = dy[dy_base + d];
            float y2 = dy[dy_base + rot_half + d];
            float c = cos[tab_off + d];
            float s = sin[tab_off + d];
            dx[dx_base + d] = y1 * c + y2 * s;
            dx[dx_base + rot_half + d] = -y1 * s + y2 * c;
        } else if (d >= n_rot) {
            dx[dx_base + d] = dy[dy_base + d];
        }
    }
}

// Threads per row in `cumsum_fwd` (and its dispatch in `encode_cumsum`).
constant uint CUMSUM_THREADS = 256u;

kernel void cumsum_fwd(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& inner [[buffer(2)]],
    constant uint& exclusive [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]]
) {
    // Blocked scan, one threadgroup per row: each thread sums a contiguous
    // chunk, thread 0 turns the chunk sums into offsets, then each thread
    // scans its chunk from zero and adds its offset once per element. A
    // single running f32 sum over a long row (a vocoder's phase, 80k samples)
    // adds tiny steps to a large total and drifts by ~1e-2; here every output
    // is one offset rounding plus a short local scan.
    threadgroup float part[CUMSUM_THREADS];
    uint chunk = (inner + nt - 1u) / nt;
    uint lo = min(tid * chunk, inner);
    uint hi = min(lo + chunk, inner);
    device const float* s = src + row * inner;
    device float* d = dst + row * inner;
    float sum = 0.0f;
    for (uint i = lo; i < hi; ++i) {
        sum += s[i];
    }
    part[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float run = 0.0f;
        for (uint t = 0u; t < nt; ++t) {
            float v = part[t];
            part[t] = run;
            run += v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float offset = part[tid];
    float local = 0.0f;
    for (uint i = lo; i < hi; ++i) {
        if (exclusive != 0u) {
            d[i] = offset + local;
            local += s[i];
        } else {
            local += s[i];
            d[i] = offset + local;
        }
    }
}

// Cumulative product / maximum along the last axis (one threadgroup per row).
// is_max=1 runs a running max (identity -inf) else a running product (identity 1).
kernel void cum_scan(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& inner [[buffer(2)]],
    constant uint& exclusive [[buffer(3)]],
    constant uint& is_max [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]]
) {
    float acc = (is_max != 0u) ? (-INFINITY) : 1.0f;
    for (uint i = 0; i < inner; ++i) {
        float v = src[row * inner + i];
        if (exclusive != 0u) {
            dst[row * inner + i] = acc;
            acc = (is_max != 0u) ? fmax(acc, v) : (acc * v);
        } else {
            acc = (is_max != 0u) ? fmax(acc, v) : (acc * v);
            dst[row * inner + i] = acc;
        }
    }
}

kernel void cumsum_bwd(
    device const float* dy [[buffer(0)]],
    device float* dx [[buffer(1)]],
    constant uint& inner [[buffer(2)]],
    constant uint& exclusive [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]]
) {
    float suffix = 0.0f;
    for (int i = int(inner) - 1; i >= 0; --i) {
        uint ui = uint(i);
        if (exclusive != 0u) {
            dx[row * inner + ui] = suffix;
            suffix += dy[row * inner + ui];
        } else {
            suffix += dy[row * inner + ui];
            dx[row * inner + ui] = suffix;
        }
    }
}

// Single im2col element for conv weight backward GEMM (B[k_idx, n_col]).
inline float conv_bwd_im2col_elem(
    device const float* x,
    uint k_idx,
    uint n_col,
    uint c_in,
    uint h,
    uint w_in,
    uint h_out,
    uint w_out,
    uint kh,
    uint kw,
    uint sh,
    uint sw,
    uint ph,
    uint pw,
    uint dh,
    uint dw_dil
) {
    uint ho = k_idx / w_out;
    uint wo = k_idx % w_out;
    uint rem = n_col;
    uint ci = rem / (kh * kw);
    rem = rem % (kh * kw);
    uint ki = rem / kw;
    uint kj = rem % kw;
    int hi = (int)(ho * sh + ki * dh) - (int)ph;
    int wi = (int)(wo * sw + kj * dw_dil) - (int)pw;
    if (hi < 0 || wi < 0 || hi >= (int)h || wi >= (int)w_in) {
        return 0.0f;
    }
    return x[(ci * h + (uint)hi) * w_in + (uint)wi];
}

// dw = dy @ im2col(x) — 8×8 simdgroup tiles, B generated on the fly (no scratch).
kernel void conv2d_bwd_weight_gemm(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* dw [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint4& nchw [[buffer(6)]],
    constant uint4& out_dims [[buffer(7)]],
    constant uint4& kshape [[buffer(8)]],
    constant uint4& padd [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint slid [[thread_index_in_threadgroup]]
) {
    uint row_base = tgid.y * 8;
    uint col_base = tgid.x * 8;
    if (row_base >= M || col_base >= N) return;

    uint c_in = nchw.x;
    uint h = nchw.y;
    uint w_in = nchw.z;
    uint h_out = out_dims.y;
    uint w_out = out_dims.z;
    uint kh = kshape.x;
    uint kw = kshape.y;
    uint sh = kshape.z;
    uint sw = kshape.w;
    uint ph = padd.x;
    uint pw = padd.y;
    uint dh = padd.z;
    uint dw_dil = padd.w;

    threadgroup float B_tg[64];
    simdgroup_float8x8 a, b, c;
    c = simdgroup_float8x8(0.0f);

    for (uint k0 = 0; k0 < K; k0 += 8) {
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 32 + slid;
            if (idx < 64) {
                uint br = idx / 8;
                uint bc = idx % 8;
                uint k_idx = k0 + br;
                uint n_col = col_base + bc;
                B_tg[idx] = (k_idx < K && n_col < N)
                    ? conv_bwd_im2col_elem(
                          x, k_idx, n_col, c_in, h, w_in, h_out, w_out, kh, kw, sh, sw, ph, pw,
                          dh, dw_dil)
                    : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(a, dy + row_base * K + k0, K);
        simdgroup_load(b, B_tg, 8);
        simdgroup_multiply_accumulate(c, a, b, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c, dw + row_base * N + col_base, N);
}

// dw = dy @ im2col(x) — 32×32 threadgroup tiles (requires M,K,N % 32 == 0).
kernel void conv2d_bwd_weight_gemm_4x4(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* dw [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint4& nchw [[buffer(6)]],
    constant uint4& out_dims [[buffer(7)]],
    constant uint4& kshape [[buffer(8)]],
    constant uint4& padd [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]
) {
    uint sg_row = sgid / 4;
    uint sg_col = sgid % 4;
    uint tg_row_base = tgid.y * 32;
    uint tg_col_base = tgid.x * 32;

    uint c_in = nchw.x;
    uint h = nchw.y;
    uint w_in = nchw.z;
    uint h_out = out_dims.y;
    uint w_out = out_dims.z;
    uint kh = kshape.x;
    uint kw = kshape.y;
    uint sh = kshape.z;
    uint sw = kshape.w;
    uint ph = padd.x;
    uint pw = padd.y;
    uint dh = padd.z;
    uint dw_dil = padd.w;

    threadgroup float A_tg[32 * 32];
    threadgroup float B_tg[32 * 32];
    simdgroup_float8x8 a, b, c;
    c = simdgroup_float8x8(0.0f);

    for (uint kk = 0; kk < K; kk += 32) {
        uint linear = sgid * 32 + slid;
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 512 + linear;
            uint ar = idx / 32;
            uint ac = idx % 32;
            A_tg[idx] = dy[(tg_row_base + ar) * K + (kk + ac)];
        }
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 512 + linear;
            uint br = idx / 32;
            uint bc = idx % 32;
            uint k_idx = kk + br;
            uint n_col = tg_col_base + bc;
            B_tg[idx] = conv_bwd_im2col_elem(
                x, k_idx, n_col, c_in, h, w_in, h_out, w_out, kh, kw, sh, sw, ph, pw, dh,
                dw_dil);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k_inner = 0; k_inner < 32; k_inner += 8) {
            simdgroup_load(a, &A_tg[sg_row * 8 * 32 + k_inner], 32);
            simdgroup_load(b, &B_tg[k_inner * 32 + sg_col * 8], 32);
            simdgroup_multiply_accumulate(c, a, b, c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint out_row = tg_row_base + sg_row * 8;
    uint out_col = tg_col_base + sg_col * 8;
    simdgroup_store(c, &dw[out_row * N + out_col], N);
}

// Fast im2col when W_in = W_out = 1 (Voxtral codec `[1,C,T,1]` slices).
kernel void im2col_group_w1(
    device const float* x [[buffer(0)]],
    device float* col [[buffer(1)]],
    constant uint4& nchw [[buffer(2)]],     // [C_in/g, H, 1, unused]
    constant uint4& out_dims [[buffer(3)]], // [unused, H_out, 1, unused]
    constant uint4& kshape [[buffer(4)]],
    constant uint4& padd [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint h_out = out_dims.y;
    uint c_in = nchw.x;
    uint h = nchw.y;
    uint kh = kshape.x;
    uint kw = kshape.y;
    uint sh = kshape.z;
    uint ph = padd.x;
    uint dh = padd.z;
    uint n_dim = c_in * kh * kw;
    uint k_dim = h_out;
    uint idx = gid;
    if (idx >= n_dim * k_dim) return;
    uint row = idx / k_dim;
    uint ho = idx % k_dim;
    uint rem = row;
    uint ci = rem / (kh * kw);
    rem = rem % (kh * kw);
    uint ki = rem / kw;
    int hi = (int)(ho * sh + ki * dh) - (int)ph;
    col[ho * n_dim + row] = (hi < 0 || hi >= (int)h)
        ? 0.0f
        : x[ci * h + (uint)hi];
}

// im2col for one (batch, group) slice — layout matches `rlx_cpu::conv_bwd` /
// `[n_dim, k_dim]` row-major with `n_dim = C_in/g · kH · kW`, `k_dim = H_out · W_out`.
kernel void im2col_group(
    device const float* x [[buffer(0)]],
    device float* col [[buffer(1)]],
    constant uint4& nchw [[buffer(2)]],     // [C_in/g, H, W, unused] (group slice)
    constant uint4& out_dims [[buffer(3)]], // [unused, H_out, W_out, unused]
    constant uint4& kshape [[buffer(4)]],
    constant uint4& padd [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h_out = out_dims.y;
    uint w_out = out_dims.z;
    uint c_in = nchw.x;
    uint h = nchw.y;
    uint w = nchw.z;
    uint kh = kshape.x;
    uint kw = kshape.y;
    uint sh = kshape.z;
    uint sw = kshape.w;
    uint ph = padd.x;
    uint pw = padd.y;
    uint dh = padd.z;
    uint dw_dil = padd.w;
    uint n_dim = c_in * kh * kw;
    uint k_dim = h_out * w_out;
    uint idx = gid.x;
    if (idx >= n_dim * k_dim) return;
    uint row = idx / k_dim;
    uint k_idx = idx % k_dim;
    uint ho = k_idx / w_out;
    uint wo = k_idx % w_out;
    uint rem = row;
    uint ci = rem / (kh * kw);
    rem = rem % (kh * kw);
    uint ki = rem / kw;
    uint kj = rem % kw;
    int hi = (int)(ho * sh + ki * dh) - (int)ph;
    int wi = (int)(wo * sw + kj * dw_dil) - (int)pw;
    col[k_idx * n_dim + row] = (hi < 0 || wi < 0 || hi >= (int)h || wi >= (int)w)
        ? 0.0f
        : x[(ci * h + (uint)hi) * w + (uint)wi];
}

// ── Attention backward (recompute scores + softmax) ─────────────────────

kernel void attn_bwd_scores_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint& sq [[buffer(3)]],
    constant uint& sk [[buffer(4)]],
    constant uint& hs [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    constant uint& mask_kind [[buffer(8)]],
    constant uint& window [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint qi = gid.y;
    uint ki = gid.x;
    if (qi >= sq || ki >= sk) return;
    float dot = 0.0f;
    for (uint d = 0; d < head_dim; ++d) {
        dot += q[qi * hs + d] * k[ki * hs + d];
    }
    float s = dot * scale;
    if (mask_kind == 1u) {
        if (ki > qi) s = -1e4f;
    } else if (mask_kind == 3u) {
        uint lo = qi > window ? qi - window : 0u;
        if (ki < lo || ki > qi) s = -1e4f;
    }
    scores[qi * sk + ki] = s;
}

kernel void attn_bwd_dp_f32(
    device const float* dy [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device float* dp [[buffer(2)]],
    constant uint& sq [[buffer(3)]],
    constant uint& sk [[buffer(4)]],
    constant uint& hs [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint qi = gid.y;
    uint ki = gid.x;
    if (qi >= sq || ki >= sk) return;
    float acc = 0.0f;
    for (uint d = 0; d < head_dim; ++d) {
        acc += dy[qi * hs + d] * v[ki * hs + d];
    }
    dp[qi * sk + ki] = acc;
}

kernel void attn_bwd_ds_f32(
    device const float* scores [[buffer(0)]],
    device const float* dp [[buffer(1)]],
    device float* ds [[buffer(2)]],
    constant uint& sq [[buffer(3)]],
    constant uint& sk [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    if (row >= sq) return;
    float row_sum = 0.0f;
    for (uint ki = tid; ki < sk; ki += tsize) {
        row_sum += scores[row * sk + ki] * dp[row * sk + ki];
    }
    threadgroup float partial[256];
    partial[tid] = row_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum = partial[0];
    for (uint ki = tid; ki < sk; ki += tsize) {
        uint idx = row * sk + ki;
        float p = scores[idx];
        ds[idx] = p * (dp[idx] - sum) * scale;
    }
}

kernel void attn_bwd_dv_f32(
    device const float* scores [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& sq [[buffer(3)]],
    constant uint& sk [[buffer(4)]],
    constant uint& hs [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint ki = gid.y;
    uint d = gid.x;
    if (ki >= sk || d >= head_dim) return;
    float acc = 0.0f;
    for (uint qi = 0; qi < sq; ++qi) {
        acc += scores[qi * sk + ki] * dy[qi * hs + d];
    }
    out[ki * hs + d] = acc;
}

kernel void attn_bwd_dq_f32(
    device const float* ds [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& sq [[buffer(3)]],
    constant uint& sk [[buffer(4)]],
    constant uint& hs [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint qi = gid.y;
    uint d = gid.x;
    if (qi >= sq || d >= head_dim) return;
    float acc = 0.0f;
    for (uint ki = 0; ki < sk; ++ki) {
        acc += ds[qi * sk + ki] * k[ki * hs + d];
    }
    out[qi * hs + d] = acc;
}

kernel void attn_bwd_dk_f32(
    device const float* ds [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& sq [[buffer(3)]],
    constant uint& sk [[buffer(4)]],
    constant uint& hs [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint ki = gid.y;
    uint d = gid.x;
    if (ki >= sk || d >= head_dim) return;
    float acc = 0.0f;
    for (uint qi = 0; qi < sq; ++qi) {
        acc += ds[qi * sk + ki] * q[qi * hs + d];
    }
    out[ki * hs + d] = acc;
}

// ── Batched attention-backward kernels ────────────────────────────────────
// One 3D dispatch (grid.z = head-slot) processes MANY (batch,head) pairs in
// parallel instead of the per-(b,h) host loop, which serialized on the shared
// scratch (Metal hazard-tracks at buffer granularity). Per-slot pointers are
// computed in-kernel from `tile_base + slot`; scratch is laid out as
// `[tile][sq][sk]` (scores/dp/ds each a `tile*ss` region). `hs = heads*head_dim`.
kernel void attn_bwd_scores_batched_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint& sq [[buffer(3)]],
    constant uint& sk [[buffer(4)]],
    constant uint& heads [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    constant uint& mask_kind [[buffer(8)]],
    constant uint& window [[buffer(9)]],
    constant uint& tile_base [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint ki = gid.x, qi = gid.y, slot = gid.z;
    if (qi >= sq || ki >= sk) return;
    // Causal / sliding-window: masked pairs become 0 after softmax
    // (exp(-1e4)=0 in f32), so write -1e4 and SKIP the dot — ~half the work.
    bool masked = (mask_kind == 1u && ki > qi)
        || (mask_kind == 3u && (ki > qi || (qi > window && ki < qi - window)));
    if (masked) {
        scores[slot * sq * sk + qi * sk + ki] = -1e4f;
        return;
    }
    uint hs = heads * head_dim;
    uint gp = tile_base + slot;
    uint bi = gp / heads, hi = gp % heads;
    uint qbase = bi * sq * hs + hi * head_dim;
    uint kbase = bi * sk * hs + hi * head_dim;
    float dot = 0.0f;
    for (uint d = 0; d < head_dim; ++d) {
        dot += q[qbase + qi * hs + d] * k[kbase + ki * hs + d];
    }
    scores[slot * sq * sk + qi * sk + ki] = dot * scale;
}

kernel void attn_bwd_dp_batched_f32(
    device const float* dy [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device float* dp [[buffer(2)]],
    constant uint& sq [[buffer(3)]],
    constant uint& sk [[buffer(4)]],
    constant uint& heads [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant uint& tile_base [[buffer(7)]],
    constant uint& mask_kind [[buffer(8)]],
    constant uint& window [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint ki = gid.x, qi = gid.y, slot = gid.z;
    if (qi >= sq || ki >= sk) return;
    // Masked pairs contribute 0 to ds (scores=0); write 0, skip the dot.
    bool masked = (mask_kind == 1u && ki > qi)
        || (mask_kind == 3u && (ki > qi || (qi > window && ki < qi - window)));
    if (masked) {
        dp[slot * sq * sk + qi * sk + ki] = 0.0f;
        return;
    }
    uint hs = heads * head_dim;
    uint gp = tile_base + slot;
    uint bi = gp / heads, hi = gp % heads;
    uint qbase = bi * sq * hs + hi * head_dim;
    uint kbase = bi * sk * hs + hi * head_dim;
    float acc = 0.0f;
    for (uint d = 0; d < head_dim; ++d) {
        acc += dy[qbase + qi * hs + d] * v[kbase + ki * hs + d];
    }
    dp[slot * sq * sk + qi * sk + ki] = acc;
}

// Per-row softmax-jacobian; one threadgroup per (slot,row). `row = slot*sq + lr`.
kernel void attn_bwd_ds_batched_f32(
    device const float* scores [[buffer(0)]],
    device const float* dp [[buffer(1)]],
    device float* ds [[buffer(2)]],
    constant uint& sq [[buffer(3)]],
    constant uint& sk [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    constant uint& mask_kind [[buffer(6)]],
    constant uint& window [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tsize [[threads_per_threadgroup]]
) {
    uint slot = row / sq;
    uint lr = row % sq;
    uint base = slot * sq * sk + lr * sk;
    // Only the causal/window band contributes (masked scores are 0); bound the
    // reduction AND the write to `[ki_lo, ki_hi]`. dq/dk are bounded the same
    // way, so they never read the un-written masked entries.
    uint ki_lo = 0u;
    uint ki_hi = sk - 1u;
    if (mask_kind == 1u) {
        ki_hi = min(lr, sk - 1u);
    } else if (mask_kind == 3u) {
        ki_hi = min(lr, sk - 1u);
        ki_lo = lr > window ? lr - window : 0u;
    }
    float row_sum = 0.0f;
    for (uint ki = ki_lo + tid; ki <= ki_hi; ki += tsize) {
        row_sum += scores[base + ki] * dp[base + ki];
    }
    threadgroup float partial[256];
    partial[tid] = row_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tsize / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum = partial[0];
    for (uint ki = ki_lo + tid; ki <= ki_hi; ki += tsize) {
        uint idx = base + ki;
        ds[idx] = scores[idx] * (dp[idx] - sum) * scale;
    }
}

kernel void attn_bwd_dv_batched_f32(
    device const float* scores [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& sq [[buffer(3)]],
    constant uint& sk [[buffer(4)]],
    constant uint& heads [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant uint& tile_base [[buffer(7)]],
    constant uint& mask_kind [[buffer(8)]],
    constant uint& window [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, ki = gid.y, slot = gid.z;
    if (ki >= sk || d >= head_dim) return;
    // scores[qi,ki] is 0 unless ki is in qi's causal/window band ⇒ qi ≥ ki
    // (and qi ≤ ki+window for sliding). Bound the qi accumulation to that band.
    uint qi_lo = 0u;
    uint qi_hi = sq - 1u;
    if (mask_kind == 1u) {
        qi_lo = ki;
    } else if (mask_kind == 3u) {
        qi_lo = ki;
        qi_hi = min(sq - 1u, ki + window);
    }
    uint hs = heads * head_dim;
    uint gp = tile_base + slot;
    uint bi = gp / heads, hi = gp % heads;
    uint qbase = bi * sq * hs + hi * head_dim;
    uint kbase = bi * sk * hs + hi * head_dim;
    float acc = 0.0f;
    for (uint qi = qi_lo; qi <= qi_hi; ++qi) {
        acc += scores[slot * sq * sk + qi * sk + ki] * dy[qbase + qi * hs + d];
    }
    out[kbase + ki * hs + d] = acc;
}

kernel void attn_bwd_dq_batched_f32(
    device const float* ds [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& sq [[buffer(3)]],
    constant uint& sk [[buffer(4)]],
    constant uint& heads [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant uint& tile_base [[buffer(7)]],
    constant uint& mask_kind [[buffer(8)]],
    constant uint& window [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, qi = gid.y, slot = gid.z;
    if (qi >= sq || d >= head_dim) return;
    // ds[qi,ki] is 0 outside qi's causal/window band ⇒ ki ≤ qi (and ki ≥
    // qi-window for sliding). Bound the ki accumulation to that band.
    uint ki_lo = 0u;
    uint ki_hi = sk - 1u;
    if (mask_kind == 1u) {
        ki_hi = min(qi, sk - 1u);
    } else if (mask_kind == 3u) {
        ki_hi = min(qi, sk - 1u);
        ki_lo = qi > window ? qi - window : 0u;
    }
    uint hs = heads * head_dim;
    uint gp = tile_base + slot;
    uint bi = gp / heads, hi = gp % heads;
    uint qbase = bi * sq * hs + hi * head_dim;
    uint kbase = bi * sk * hs + hi * head_dim;
    float acc = 0.0f;
    for (uint ki = ki_lo; ki <= ki_hi; ++ki) {
        acc += ds[slot * sq * sk + qi * sk + ki] * k[kbase + ki * hs + d];
    }
    out[qbase + qi * hs + d] = acc;
}

kernel void attn_bwd_dk_batched_f32(
    device const float* ds [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& sq [[buffer(3)]],
    constant uint& sk [[buffer(4)]],
    constant uint& heads [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant uint& tile_base [[buffer(7)]],
    constant uint& mask_kind [[buffer(8)]],
    constant uint& window [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, ki = gid.y, slot = gid.z;
    if (ki >= sk || d >= head_dim) return;
    // ds[qi,ki] is 0 unless ki is in qi's causal/window band ⇒ qi ≥ ki (and
    // qi ≤ ki+window for sliding). Bound the qi accumulation to that band.
    uint qi_lo = 0u;
    uint qi_hi = sq - 1u;
    if (mask_kind == 1u) {
        qi_lo = ki;
    } else if (mask_kind == 3u) {
        qi_lo = ki;
        qi_hi = min(sq - 1u, ki + window);
    }
    uint hs = heads * head_dim;
    uint gp = tile_base + slot;
    uint bi = gp / heads, hi = gp % heads;
    uint qbase = bi * sq * hs + hi * head_dim;
    uint kbase = bi * sk * hs + hi * head_dim;
    float acc = 0.0f;
    for (uint qi = qi_lo; qi <= qi_hi; ++qi) {
        acc += ds[slot * sq * sk + qi * sk + ki] * q[qbase + qi * hs + d];
    }
    out[kbase + ki * hs + d] = acc;
}

// ── Fused flash-attention backward (single kernel) ──────────────────────────
// One threadgroup per (query-tile of Br rows, head, batch). Recomputes S=QKᵀ·scale
// and the row softmax P entirely in THREADGROUP memory (never written to device —
// no scores/dp/ds S² scratch buffers), then:
//   dQ[qi] = Σ_ki dS[qi,ki]·K[ki]          — written directly (each query once)
//   dV[ki] += Σ_qi P[qi,ki]·dO[qi]          — atomic-add across query-tiles
//   dK[ki] += Σ_qi dS[qi,ki]·Q[qi]          — atomic-add across query-tiles
// where dS = P∘(dP - rowsum(P∘dP))·scale, dP = dO·Vᵀ. dK/dV MUST be pre-zeroed.
// Same math as the 6-pass attn_bwd_* kernels, fused. Causal (mask_kind==1) bounds
// ki to [0, qi_abs]. Requires sk ≤ MAX_SK and head_dim ≤ MAX_DH (threadgroup tiles).
// mask_kind ∈ {0,1} only (padding/bias fall back to the 6-pass path).
kernel void attn_bwd_fused_f32(
    device const float* q    [[buffer(0)]],
    device const float* k    [[buffer(1)]],
    device const float* v    [[buffer(2)]],
    device const float* dy   [[buffer(3)]],
    device float*        dq  [[buffer(4)]],
    device atomic_float* dk  [[buffer(5)]],
    device atomic_float* dv  [[buffer(6)]],
    constant uint&  sq        [[buffer(7)]],
    constant uint&  sk        [[buffer(8)]],
    constant uint&  heads     [[buffer(9)]],
    constant uint&  head_dim  [[buffer(10)]],
    constant float& scale     [[buffer(11)]],
    constant uint&  mask_kind [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    constexpr uint Br = 8u;
    constexpr uint MAX_SK = 256u;
    constexpr uint MAX_DH = 64u;
    constexpr uint THREADS = 64u;

    threadgroup float Ptile[Br * MAX_SK];    // S, then softmax P
    threadgroup float dStile[Br * MAX_SK];   // dP, then dS
    threadgroup float Qtile[Br * MAX_DH];
    threadgroup float dOtile[Br * MAX_DH];
    threadgroup float Drow[Br];

    uint q_tile = tgid.x, hi = tgid.y, bi = tgid.z;
    uint qi0 = q_tile * Br;
    uint hs = heads * head_dim;
    uint qbase = bi * sq * hs + hi * head_dim;
    uint kbase = bi * sk * hs + hi * head_dim;
    bool causal = (mask_kind == 1u);

    // Load Q, dO tiles (Br × head_dim), zero-pad rows past sq.
    for (uint i = tid; i < Br * head_dim; i += THREADS) {
        uint qi = i / head_dim, d = i % head_dim;
        uint pos = qi0 + qi;
        Qtile[qi * MAX_DH + d]  = (pos < sq) ? q[qbase + pos * hs + d]  : 0.0f;
        dOtile[qi * MAX_DH + d] = (pos < sq) ? dy[qbase + pos * hs + d] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: S[qi,ki] = scale·(Q·K), causal-masked to -INF. Store in Ptile.
    for (uint c = tid; c < Br * sk; c += THREADS) {
        uint qi = c / sk, ki = c % sk;
        uint pos = qi0 + qi;
        float s = -INFINITY;
        if (pos < sq && !(causal && ki > pos)) {
            float acc = 0.0f;
            for (uint d = 0; d < head_dim; ++d)
                acc = fma(Qtile[qi * MAX_DH + d], k[kbase + ki * hs + d], acc);
            s = acc * scale;
        }
        Ptile[qi * MAX_SK + ki] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Softmax each row over its causal band [0, khi]; Br threads.
    if (tid < Br) {
        uint qi = tid;
        uint pos = qi0 + qi;
        if (pos < sq) {
            uint khi = causal ? min(pos, sk - 1u) : (sk - 1u);
            float m = -INFINITY;
            for (uint ki = 0; ki <= khi; ++ki) m = max(m, Ptile[qi * MAX_SK + ki]);
            float l = 0.0f;
            for (uint ki = 0; ki <= khi; ++ki) {
                float e = exp(Ptile[qi * MAX_SK + ki] - m);
                Ptile[qi * MAX_SK + ki] = e;
                l += e;
            }
            float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (uint ki = 0; ki <= khi; ++ki) Ptile[qi * MAX_SK + ki] *= inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: dP[qi,ki] = dO[qi]·V[ki] over the band (else 0). Store in dStile.
    for (uint c = tid; c < Br * sk; c += THREADS) {
        uint qi = c / sk, ki = c % sk;
        uint pos = qi0 + qi;
        float acc = 0.0f;
        if (pos < sq && !(causal && ki > pos)) {
            for (uint d = 0; d < head_dim; ++d)
                acc = fma(dOtile[qi * MAX_DH + d], v[kbase + ki * hs + d], acc);
        }
        dStile[qi * MAX_SK + ki] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Drow[qi] = Σ_ki P·dP over the band; Br threads.
    if (tid < Br) {
        uint qi = tid;
        uint pos = qi0 + qi;
        float D = 0.0f;
        if (pos < sq) {
            uint khi = causal ? min(pos, sk - 1u) : (sk - 1u);
            for (uint ki = 0; ki <= khi; ++ki)
                D += Ptile[qi * MAX_SK + ki] * dStile[qi * MAX_SK + ki];
        }
        Drow[qi] = D;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // dS[qi,ki] = P·(dP - D)·scale, in place in dStile (0 outside band).
    for (uint c = tid; c < Br * sk; c += THREADS) {
        uint qi = c / sk, ki = c % sk;
        uint pos = qi0 + qi;
        float ds = 0.0f;
        if (pos < sq && !(causal && ki > pos))
            ds = Ptile[qi * MAX_SK + ki] * (dStile[qi * MAX_SK + ki] - Drow[qi]) * scale;
        dStile[qi * MAX_SK + ki] = ds;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // dQ[qi,d] = Σ_ki dS·K — direct write (each query row owned by this tile).
    for (uint c = tid; c < Br * head_dim; c += THREADS) {
        uint qi = c / head_dim, d = c % head_dim;
        uint pos = qi0 + qi;
        if (pos < sq) {
            uint khi = causal ? min(pos, sk - 1u) : (sk - 1u);
            float acc = 0.0f;
            for (uint ki = 0; ki <= khi; ++ki)
                acc = fma(dStile[qi * MAX_SK + ki], k[kbase + ki * hs + d], acc);
            dq[qbase + pos * hs + d] = acc;
        }
    }

    // dV[ki,d] += Σ_qi P·dO ; dK[ki,d] += Σ_qi dS·Q — atomic across query-tiles.
    for (uint c = tid; c < sk * head_dim; c += THREADS) {
        uint ki = c / head_dim, d = c % head_dim;
        float dvacc = 0.0f, dkacc = 0.0f;
        for (uint qi = 0; qi < Br; ++qi) {
            uint pos = qi0 + qi;
            if (pos < sq && !(causal && ki > pos)) {
                dvacc = fma(Ptile[qi * MAX_SK + ki], dOtile[qi * MAX_DH + d], dvacc);
                dkacc = fma(dStile[qi * MAX_SK + ki], Qtile[qi * MAX_DH + d], dkacc);
            }
        }
        if (dvacc != 0.0f)
            atomic_fetch_add_explicit(&dv[kbase + ki * hs + d], dvacc, memory_order_relaxed);
        if (dkacc != 0.0f)
            atomic_fetch_add_explicit(&dk[kbase + ki * hs + d], dkacc, memory_order_relaxed);
    }
}

kernel void gather_bwd_zero(
    device float* dst [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) dst[i] = 0.0f;
}

kernel void gather_bwd_acc(
    device const float* dy [[buffer(0)]],
    device const float* idx [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& outer [[buffer(3)]],
    constant uint& axis_dim [[buffer(4)]],
    constant uint& num_idx [[buffer(5)]],
    constant uint& trailing [[buffer(6)]],
    uint o [[threadgroup_position_in_grid]]
) {
    if (o >= outer) return;
    for (uint k = 0; k < num_idx; ++k) {
        uint row = uint(idx[k]);
        if (row >= axis_dim) continue;
        for (uint j = 0; j < trailing; ++j) {
            float v = dy[(o * num_idx + k) * trailing + j];
            dst[(o * axis_dim + row) * trailing + j] += v;
        }
    }
}

// ── On-device Philox4x32-10 RNG ──────────────────────────────────────────
// Bit-matched to `rlx_ir::Philox4x32` / the shared `rng_philox.cu` (CUDA/ROCm):
// normal sample i reads Philox block i/2 lanes {0,1}|{2,3}; uniform i reads
// block i/4 lane i%4; `u32_to_unit=(bits>>8)/2^24`. The arena buffer is bound
// at the destination byte offset, so each entry writes `out[i]`.
static inline void rlx_philox_round(thread uint* s, uint k0, uint k1) {
    const ulong M0 = 0xD2561A75UL;
    const ulong M1 = 0xCD9E8D57UL;
    ulong p0 = (ulong)s[0] * M0;
    ulong p1 = (ulong)s[2] * M1;
    uint hi0 = (uint)(p0 >> 32); uint lo0 = (uint)p0;
    uint hi1 = (uint)(p1 >> 32); uint lo1 = (uint)p1;
    s[0] = hi1 ^ s[1] ^ k0;
    s[1] = lo1;
    s[2] = hi0 ^ s[3] ^ k1;
    s[3] = lo0;
}
static inline void rlx_philox_10(uint blk, uint seed_lo, uint seed_hi, thread uint* out) {
    // Counter for block `blk` (blk < 2^31 for u32 len → high words zero).
    uint s[4] = { blk, 0u, 0u, 0u };
    uint k0 = seed_lo, k1 = seed_hi;
    for (int i = 0; i < 10; ++i) {
        rlx_philox_round(s, k0, k1);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = s[0]; out[1] = s[1]; out[2] = s[2]; out[3] = s[3];
}
static inline float rlx_u32_to_unit(uint bits) {
    return (float)(bits >> 8) / (float)(1u << 24);
}
kernel void rng_normal_philox(
    device float* out [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    constant float& mean [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant uint& seed_lo [[buffer(4)]],
    constant uint& seed_hi [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= len) return;
    uint lane0 = (i & 1u) ? 2u : 0u;
    uint buf[4];
    rlx_philox_10(i / 2u, seed_lo, seed_hi, buf);
    float u1 = rlx_u32_to_unit(buf[lane0]);
    float u2 = rlx_u32_to_unit(buf[lane0 + 1u]);
    if (u1 < 1.17549435e-38f) u1 = 1.17549435e-38f; // f32::MIN_POSITIVE
    float r = sqrt(-2.0f * log(u1));
    float theta = 6.283185307179586f * u2;
    out[i] = mean + scale * (r * cos(theta));
}
kernel void rng_uniform_philox(
    device float* out [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    constant float& low [[buffer(2)]],
    constant float& high [[buffer(3)]],
    constant uint& seed_lo [[buffer(4)]],
    constant uint& seed_hi [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= len) return;
    uint buf[4];
    rlx_philox_10(i / 4u, seed_lo, seed_hi, buf);
    float u = rlx_u32_to_unit(buf[i & 3u]);
    out[i] = low + u * (high - low);
}
kernel void rng_fill_zero(
    device float* out [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= len) return;
    out[i] = 0.0f;
}
"#;

const RLX_KERNELS_MSL_DEQUANT: &str = include_str!("dequant_gguf.msl");
const RLX_KERNELS_MSL_FFT_GPU: &str = include_str!("fft_gpu.msl");
const RLX_KERNELS_MSL_SPLAT: &str = include_str!("splat.msl");
const RLX_KERNELS_MSL_SPLAT_CONIC: &str = include_str!("splat_conic_bin.msl");

// ── Register-blocked simdgroup GEMM tile configs (macro-generated) ──────────
// One MSL template per structure (plain / split-K), parameterized by tile:
//   {NAME}  kernel name          {NACC}  8×8-col accumulators / simdgroup
//   {TROWS} rows per threadgroup  {TCOLS} cols per threadgroup (= NACC*8)
// A config is TROWS×TCOLS output, (TROWS/8) simdgroups × NACC accumulators.
// `sgemm_tile_variant!(name, trows, nacc)` stamps a config; add a tile size by
// adding one call in `msl_source`. Keeps the kernel families DRY + tunable.
const SGEMM_TILE_TMPL: &str = r#"
kernel void {NAME}(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& N [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = tgid.y * {TROWS} + sgid * 8;
    uint col0 = tgid.x * {TCOLS};
    simdgroup_float8x8 acc[{NACC}];
    for (int j = 0; j < {NACC}; j++) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0);
    for (uint kk = 0; kk < K; kk += 8) {
        simdgroup_float8x8 a, b[{NACC}];
        simdgroup_load(a, A + row0 * K + kk, K);
        for (int j = 0; j < {NACC}; j++) simdgroup_load(b[j], B + kk * N + col0 + j * 8, N);
        for (int j = 0; j < {NACC}; j++) simdgroup_multiply_accumulate(acc[j], a, b[j], acc[j]);
    }
    for (int j = 0; j < {NACC}; j++) simdgroup_store(acc[j], C + row0 * N + col0 + j * 8, N);
}
"#;

// Split-K variant: grid gains a Ksplits z-axis; each z-slice sums a K-chunk into
// its tile, then hardware-atomic-adds into a pre-zeroed C. For fat-K / small-MN.
const SGEMM_SPLITK_TMPL: &str = r#"
kernel void {NAME}(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device atomic_float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& N [[buffer(5)]],
    constant uint& Ksplits [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    uint row0 = tgid.y * {TROWS} + sgid * 8;
    uint col0 = tgid.x * {TCOLS};
    uint kchunk = K / Ksplits;
    uint kstart = tgid.z * kchunk;
    simdgroup_float8x8 acc[{NACC}];
    for (int j = 0; j < {NACC}; j++) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0);
    for (uint kk = kstart; kk < kstart + kchunk; kk += 8) {
        simdgroup_float8x8 a, b[{NACC}];
        simdgroup_load(a, A + row0 * K + kk, K);
        for (int j = 0; j < {NACC}; j++) simdgroup_load(b[j], B + kk * N + col0 + j * 8, N);
        for (int j = 0; j < {NACC}; j++) simdgroup_multiply_accumulate(acc[j], a, b[j], acc[j]);
    }
    threadgroup float scratch[{TROWS} * {TCOLS}];
    for (int j = 0; j < {NACC}; j++) simdgroup_store(acc[j], scratch + (sgid * 8) * {TCOLS} + j * 8, {TCOLS});
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tile_elems = {TROWS} * {TCOLS};
    uint threads = ({TROWS} / 8) * 32;
    for (uint idx = sgid * 32 + slid; idx < tile_elems; idx += threads) {
        uint r = idx / {TCOLS}, c = idx % {TCOLS};
        atomic_fetch_add_explicit(&C[(tgid.y * {TROWS} + r) * N + col0 + c], scratch[idx],
                                  memory_order_relaxed);
    }
}
"#;

macro_rules! sgemm_tile_variant {
    ($name:literal, $trows:expr, $nacc:expr) => {
        SGEMM_TILE_TMPL
            .replace("{NAME}", $name)
            .replace("{NACC}", &($nacc).to_string())
            .replace("{TROWS}", &($trows).to_string())
            .replace("{TCOLS}", &(($nacc) * 8).to_string())
    };
}
macro_rules! sgemm_splitk_variant {
    ($name:literal, $trows:expr, $nacc:expr) => {
        SGEMM_SPLITK_TMPL
            .replace("{NAME}", $name)
            .replace("{NACC}", &($nacc).to_string())
            .replace("{TROWS}", &($trows).to_string())
            .replace("{TCOLS}", &(($nacc) * 8).to_string())
    };
}

/// Single source of truth for Metal's scalar activation kernels. Each entry
/// `(Variant, "name", "msl_expr")` generates an f32 + f16 in-place MSL kernel
/// (the expr sees `float x`) and its pipeline pair. Adding an activation is one
/// line here — no struct field, no dispatch arm, no separate kernel edit.
// The macro owns the (Activation → kernel-name) binding once; the scalar MATH
// comes from the shared `rlxsl` manifest (a single definition across all
// backends; the A&S erf polynomial now lives once in rlxsl rather than a
// hand-written `rlx_erf` helper — MSL has no erf builtin). Metal compiles MSL
// at runtime, so the source is assembled as a `String`; no build.rs needed.
macro_rules! scalar_activation_kernels {
    ( $( $variant:ident, $name:literal );+ $(;)? ) => {
        /// Build the standalone scalar-activation MSL kernels (f32 + f16) from
        /// the rlxsl manifest.
        fn scalar_act_msl() -> String {
            let mut src = String::new();
            $(
                {
                    let (stmts, expr) = rlxsl::emit_activation(
                        rlx_ir::op::Activation::$variant, rlxsl::Lang::Msl);
                    let body = stmts.join(" ");
                    src.push_str(&format!(
                        "kernel void {n}_sa(device float* d [[buffer(0)]], constant uint& n [[buffer(1)]], uint g [[thread_position_in_grid]]) {{ if (g>=n) return; float x = d[g]; {b} d[g] = {e}; }}\n",
                        n = $name, b = body, e = expr));
                    src.push_str(&format!(
                        "kernel void {n}_sa_h(device half* d [[buffer(0)]], constant uint& n [[buffer(1)]], uint g [[thread_position_in_grid]]) {{ if (g>=n) return; float x = float(d[g]); {b} d[g] = half({e}); }}\n",
                        n = $name, b = body, e = expr));
                }
            )+
            src
        }

        /// Build the (f32, f16) pipeline pair for each scalar activation.
        fn build_scalar_act_kernels(
            pipeline: &dyn Fn(&str) -> ComputePipelineState,
        ) -> std::collections::HashMap<rlx_ir::op::Activation, (ComputePipelineState, ComputePipelineState)>
        {
            let mut m = std::collections::HashMap::new();
            $(
                m.insert(
                    rlx_ir::op::Activation::$variant,
                    (pipeline(concat!($name, "_sa")), pipeline(concat!($name, "_sa_h"))),
                );
            )+
            m
        }
    };
}

scalar_activation_kernels! {
    Floor,       "floor";
    Ceil,        "ceil";
    Trunc,       "trunc";
    Sign,        "sign";
    Softplus,    "softplus";
    Elu,         "elu";
    Erf,         "erf";
    HardSwish,   "hardswish";
    HardSigmoid, "hardsigmoid";
    Mish,        "mish";
    Softsign,    "softsign";
    LogSigmoid,  "logsigmoid";
}

/// MSL template for the split-K codebook weight-synthesis kernel (decode). `{S}`
/// = name suffix, `{T}` = x/dst element type (`float` or `half`); accumulation
/// is always f32 and the codebook stays f32 (only x/dst change precision).
const SYNTH_SPLITK_TMPL: &str = r#"
kernel void synth_matmul_codebook{S}(
    device float* arena          [[buffer(0)]],
    constant ulong& x_off        [[buffer(1)]],
    constant ulong& idx_off      [[buffer(2)]],
    constant ulong& cb_off       [[buffer(3)]],
    constant ulong& dst_off      [[buffer(4)]],
    constant uint& k_dim         [[buffer(5)]],
    constant uint& n_dim         [[buffer(6)]],
    constant uint& entry_dim     [[buffer(7)]],
    constant uint& num_entries   [[buffer(8)]],
    constant uint& m_dim         [[buffer(9)]],
    uint3 gid                    [[thread_position_in_grid]]
) {
    uint split = gid.x; uint j = gid.y; uint r = gid.z;
    if (j >= n_dim || r >= m_dim) return;
    (void)num_entries;
    uint nb = k_dim / entry_dim;
    device const {T}* xr    = (device const {T}*)((device const char*)arena + x_off) + (ulong)r * k_dim;
    device const uchar* idx = (device const uchar*)arena + idx_off + (ulong)j * nb;
    device const float* cb  = (device const float*)((device const char*)arena + cb_off);
    device {T}*         dst  = (device {T}*)((device char*)arena + dst_off);
    float acc = 0.0f;
    for (uint b = split; b < nb; b += 32u) {
        uint code = uint(idx[b]);
        device const float* c = cb + (ulong)code * entry_dim;
        uint base = b * entry_dim;
        for (uint t = 0u; t < entry_dim; ++t) acc += float(xr[base + t]) * c[t];
    }
    acc = simd_sum(acc);
    if (split == 0u) dst[(ulong)r * n_dim + j] = ({T})acc;
}
"#;

/// MSL template for the one-thread-per-output prefill kernel. NOTE: register-
/// tiling (reuse centroids across a row tile) was measured SLOWER here — the 4 KB
/// codebook is L1-resident so there's nothing to amortize, and tiling hurts x
/// coalescing + occupancy. A fused GPU kernel can't beat MPS for prefill anyway
/// (reconstruction is cache-cheap; MPS is a world-class tiled GEMM); the fast
/// prefill path is reconstruct→f32→MPS/AMX (see the CPU m>1 path). `{S}`=suffix,
/// `{T}`=x/dst element type.
const SYNTH_MM_TMPL: &str = r#"
kernel void synth_matmul_codebook_mm{S}(
    device float* arena          [[buffer(0)]],
    constant ulong& x_off        [[buffer(1)]],
    constant ulong& idx_off      [[buffer(2)]],
    constant ulong& cb_off       [[buffer(3)]],
    constant ulong& dst_off      [[buffer(4)]],
    constant uint& k_dim         [[buffer(5)]],
    constant uint& n_dim         [[buffer(6)]],
    constant uint& entry_dim     [[buffer(7)]],
    constant uint& num_entries   [[buffer(8)]],
    constant uint& m_dim         [[buffer(9)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    uint j = gid.x; uint r = gid.y;
    if (j >= n_dim || r >= m_dim) return;
    (void)num_entries;
    uint nb = k_dim / entry_dim;
    device const {T}* xr    = (device const {T}*)((device const char*)arena + x_off) + (ulong)r * k_dim;
    device const uchar* idx = (device const uchar*)arena + idx_off + (ulong)j * nb;
    device const float* cb  = (device const float*)((device const char*)arena + cb_off);
    device {T}*         dst  = (device {T}*)((device char*)arena + dst_off);
    float acc = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint code = uint(idx[b]);
        device const float* c = cb + (ulong)code * entry_dim;
        uint base = b * entry_dim;
        for (uint t = 0u; t < entry_dim; ++t) acc += float(xr[base + t]) * c[t];
    }
    dst[(ulong)r * n_dim + j] = ({T})acc;
}
"#;

/// Generate the codebook weight-synthesis MSL kernels for each
/// `(suffix => element-type)` pair from ONE template, so the f32 and f16
/// variants can't drift (mirrors `scalar_activation_kernels!`).
/// MSL kernel that reconstructs the dense f32 weight Wᵀ [n, k] (row-major,
/// contiguous) from u8 codebook indices — the weight-only half used by the m>8
/// prefill path (reconstruct → MPS sgemm, which beats any fused kernel). One
/// thread per (kb block, column j) writes entry_dim contiguous weights:
/// W[j, kb·entry_dim + t] = codebook[indices[j,kb], t]. Not dtype-templated
/// (MPS consumes f32); paired with `encode_mps_sgemm_bt` (B stored [n,k]).
const SYNTH_RECON_MSL: &str = r#"
kernel void synth_reconstruct(
    device float* arena          [[buffer(0)]],
    constant ulong& idx_off      [[buffer(1)]],
    constant ulong& cb_off       [[buffer(2)]],
    constant ulong& w_off        [[buffer(3)]],
    constant uint& k_dim         [[buffer(4)]],
    constant uint& n_dim         [[buffer(5)]],
    constant uint& entry_dim     [[buffer(6)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    uint nb = k_dim / entry_dim;
    uint kb = gid.x;
    uint j = gid.y;
    if (kb >= nb || j >= n_dim) return;
    device const uchar* idx = (device const uchar*)arena + idx_off + (ulong)j * nb;
    device const float* cb  = (device const float*)((device const char*)arena + cb_off);
    device float* w = (device float*)((device char*)arena + w_off)
                    + (ulong)j * k_dim + (ulong)kb * entry_dim;
    uint code = uint(idx[kb]);
    device const float* c = cb + (ulong)code * entry_dim;
    for (uint t = 0u; t < entry_dim; ++t) w[t] = c[t];
}
"#;

/// f16 reconstruct for the RLX_METAL_SYNTH_RECON_F16 prefill path: writes the dense
/// weight W[k,n] (row-major, stride n — the NON-transposed layout MPS `hgemm` reads)
/// as `half` from u8 indices + f32 codebook. Half the scratch bytes of the f32
/// reconstruct; paired with `encode_mps_hgemm` after casting x→f16. `W[b·d+t, j] =
/// codebook[indices[j,b], t]`.
const SYNTH_RECON_H_MSL: &str = r#"
kernel void synth_reconstruct_h(
    device float* arena          [[buffer(0)]],
    constant ulong& idx_off      [[buffer(1)]],
    constant ulong& cb_off       [[buffer(2)]],
    constant ulong& w_off        [[buffer(3)]],
    constant uint& k_dim         [[buffer(4)]],
    constant uint& n_dim         [[buffer(5)]],
    constant uint& entry_dim     [[buffer(6)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    uint nb = k_dim / entry_dim;
    uint kb = gid.x, j = gid.y;
    if (kb >= nb || j >= n_dim) return;
    device const uchar* idx = (device const uchar*)arena + idx_off + (ulong)j * nb;
    device const float* cb  = (device const float*)((device const char*)arena + cb_off);
    device half* w = (device half*)((device char*)arena + w_off);
    uint code = uint(idx[kb]);
    device const float* c = cb + (ulong)code * entry_dim;
    for (uint t = 0u; t < entry_dim; ++t) w[(ulong)(kb * entry_dim + t) * n_dim + j] = (half)c[t];
}
"#;

/// Threadgroup-tiled FUSED codebook matmul via `simdgroup_float8x8` MMAs. A 4×4
/// grid of 16 simdgroups (512 threads) computes a 32×32 output tile. Each K-step
/// stages the x tile (A) into threadgroup memory AND reconstructs the weight tile
/// (Bᵀ) from u8 indices + the L1-resident codebook directly into threadgroup memory
/// — the dense weight is NEVER materialized to DRAM. Bounds-checked on all three
/// dims (zero-fill loads, staged bounds-safe store), so it handles M/N/K not
/// multiples of 32. f32 only. Pairs with `encode_synth_matmul_tiled`.
///
/// MEASURED (M4 Pro, `synth_m_sweep_bench`): register blocking (this 64×64/2×2
/// version) cut large-M time ~15–20% vs the first 32×32/1×1 tiling (M=256: 1.5→1.27
/// ms) — but it STILL does NOT beat recon→MPS (M=256: 1.27 vs 0.71 ms; ~1.8× off
/// MPS's tuned GEMM). Two honest kernel iterations confirm the physics: at large M
/// you can't out-GEMM MPS by hand and the ceiling (dense-MPS) is only ~20% under
/// recon→MPS; at small/medium M the theoretical win is bigger (16× fewer weight
/// bytes) but a big register-blocked tile wastes rows + starves occupancy there — it
/// wants a different small-M split-K GEMM. Diminishing returns, so recon→MPS stays
/// the DEFAULT for m>8. Kept opt-in (`RLX_METAL_SYNTH_TILED`) for its non-speed wins:
/// zero scratch DRAM (recon→MPS needs a k·n·4 scratch — 16 MB at 2048²) and a single
/// capture-friendly pure-MSL dispatch (no MPS call). Next lever if ever needed:
/// double-buffer the K-panel (blocked here by the 32 KB threadgroup budget) +
/// a small-M split-K variant.
const SYNTH_TILED_MSL: &str = r#"
kernel void synth_matmul_codebook_tiled(
    device float* arena          [[buffer(0)]],
    constant ulong& x_off        [[buffer(1)]],
    constant ulong& idx_off      [[buffer(2)]],
    constant ulong& cb_off       [[buffer(3)]],
    constant ulong& dst_off      [[buffer(4)]],
    constant uint& k_dim         [[buffer(5)]],
    constant uint& n_dim         [[buffer(6)]],
    constant uint& entry_dim     [[buffer(7)]],
    constant uint& num_entries   [[buffer(8)]],
    constant uint& m_dim         [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    (void)num_entries;
    // 64×64 output tile per threadgroup, K-panel 32. 16 simdgroups (4×4); each owns
    // a 16×16 sub-tile = a 2×2 grid of 8×8 accumulators, so every A/B tile load feeds
    // FOUR MMAs (4× the arithmetic intensity of one 8×8 per load).
    uint sg_row = sgid / 4;            // 0..3
    uint sg_col = sgid % 4;            // 0..3
    uint tg_row_base = tgid.y * 64;    // output rows = m
    uint tg_col_base = tgid.x * 64;    // output cols = n
    uint nb = k_dim / entry_dim;

    threadgroup float A_tg[64 * 32];   // [m64][k32]
    threadgroup float B_tg[32 * 64];   // [k32][n64]

    simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c01 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c11 = simdgroup_float8x8(0.0f);

    device const float* xbase   = (device const float*)((device const char*)arena + x_off);
    device const uchar* idxbase = (device const uchar*)arena + idx_off;
    device const float* cb      = (device const float*)((device const char*)arena + cb_off);

    uint linear = sgid * 32 + slid;    // 0..511

    for (uint kk = 0; kk < k_dim; kk += 32) {
        // A tile (x): 64×32 = 2048 elems, 4 per thread.
        for (uint i = 0; i < 4; ++i) {
            uint idx = i * 512 + linear;
            uint ar = idx / 32, ac = idx % 32;
            uint r = tg_row_base + ar;
            uint kcol = kk + ac;
            A_tg[idx] = (r < m_dim && kcol < k_dim) ? xbase[(ulong)r * k_dim + kcol] : 0.0f;
        }
        // B tile (Wᵀ) reconstructed on-chip: B[k,j] = codebook[indices[j,k/D]*D + k%D].
        for (uint i = 0; i < 4; ++i) {
            uint idx = i * 512 + linear;
            uint br = idx / 64, bc = idx % 64;
            uint krow = kk + br;
            uint j = tg_col_base + bc;
            float w = 0.0f;
            if (j < n_dim && krow < k_dim) {
                uint blk = krow / entry_dim;
                uint t   = krow % entry_dim;
                uint code = uint(idxbase[(ulong)j * nb + blk]);
                w = cb[(ulong)code * entry_dim + t];
            }
            B_tg[idx] = w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kin = 0; kin < 32; kin += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &A_tg[(sg_row * 16 + 0) * 32 + kin], 32);
            simdgroup_load(a1, &A_tg[(sg_row * 16 + 8) * 32 + kin], 32);
            simdgroup_load(b0, &B_tg[kin * 64 + sg_col * 16 + 0], 64);
            simdgroup_load(b1, &B_tg[kin * 64 + sg_col * 16 + 8], 64);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Bounds-safe store of the four 8×8 blocks via a reused staging buffer.
    threadgroup float stage[16 * 64];
    device float* dst = (device float*)((device char*)arena + dst_off);
#define SYNTH_STORE_BLOCK(CC, DI, DJ)                                              \
    simdgroup_store(CC, &stage[sgid * 64], 8);                                     \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
    {                                                                             \
        uint row_base = tg_row_base + sg_row * 16 + (DI) * 8;                      \
        uint col_base = tg_col_base + sg_col * 16 + (DJ) * 8;                      \
        for (uint e = slid; e < 64; e += 32) {                                    \
            uint rr = e / 8, cc2 = e % 8;                                         \
            uint r = row_base + rr, col = col_base + cc2;                          \
            if (r < m_dim && col < n_dim)                                          \
                dst[(ulong)r * n_dim + col] = stage[sgid * 64 + rr * 8 + cc2];     \
        }                                                                         \
    }                                                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);
    SYNTH_STORE_BLOCK(c00, 0, 0)
    SYNTH_STORE_BLOCK(c01, 0, 1)
    SYNTH_STORE_BLOCK(c10, 1, 0)
    SYNTH_STORE_BLOCK(c11, 1, 1)
#undef SYNTH_STORE_BLOCK
}
"#;

/// f16 ("relaxed precision") variant of the tiled kernel: identical 64×64/2×2
/// structure, but the A/B threadgroup tiles are `half` and the MMAs use
/// `simdgroup_half8x8` inputs with an f32 accumulator — the fast path Apple's
/// matrix units + MPS/`matmul2d` actually take (`dv_f16_dv_f16_dv_f32`). External
/// I/O stays f32 (x/codebook cast to half on load; f32 accumulate → f32 dst), so it
/// drops into the same dispatch/bench harness. Half-width tiles also HALVE the
/// threadgroup-memory footprint (8 KB vs 16 KB), the headroom double-buffering needs.
/// Opt-in via `RLX_METAL_SYNTH_TILED` + `RLX_METAL_SYNTH_TILED_F16`.
///
/// MEASURED: correct (rel err ~1e-4 vs f32 CPU) but ~0 speedup over the f32 tiled
/// kernel (M=256: 1.24 vs 1.22 ms). That's the tell: this kernel is bound by the
/// SYNCHRONOUS-load + barrier stall (see the note on `simdgroup_async_copy`), NOT
/// matrix-ALU throughput — so switching to the faster f16 MMA path moves nothing.
/// It still loses to recon→MPS. The freed SRAM would let double-buffering hide some
/// of that stall (the one remaining lever short of the async-copy intrinsic).
const SYNTH_TILED_H_MSL: &str = r#"
kernel void synth_matmul_codebook_tiled_h(
    device float* arena          [[buffer(0)]],
    constant ulong& x_off        [[buffer(1)]],
    constant ulong& idx_off      [[buffer(2)]],
    constant ulong& cb_off       [[buffer(3)]],
    constant ulong& dst_off      [[buffer(4)]],
    constant uint& k_dim         [[buffer(5)]],
    constant uint& n_dim         [[buffer(6)]],
    constant uint& entry_dim     [[buffer(7)]],
    constant uint& num_entries   [[buffer(8)]],
    constant uint& m_dim         [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    (void)num_entries;
    uint sg_row = sgid / 4;
    uint sg_col = sgid % 4;
    uint tg_row_base = tgid.y * 64;
    uint tg_col_base = tgid.x * 64;
    uint nb = k_dim / entry_dim;

    threadgroup half A_tg[64 * 32];    // f16 tiles (half the SRAM of the f32 kernel)
    threadgroup half B_tg[32 * 64];

    simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c01 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c11 = simdgroup_float8x8(0.0f);

    device const float* xbase   = (device const float*)((device const char*)arena + x_off);
    device const uchar* idxbase = (device const uchar*)arena + idx_off;
    device const float* cb      = (device const float*)((device const char*)arena + cb_off);

    uint linear = sgid * 32 + slid;

    for (uint kk = 0; kk < k_dim; kk += 32) {
        for (uint i = 0; i < 4; ++i) {
            uint idx = i * 512 + linear;
            uint ar = idx / 32, ac = idx % 32;
            uint r = tg_row_base + ar;
            uint kcol = kk + ac;
            A_tg[idx] = (r < m_dim && kcol < k_dim) ? (half)xbase[(ulong)r * k_dim + kcol] : (half)0.0h;
        }
        for (uint i = 0; i < 4; ++i) {
            uint idx = i * 512 + linear;
            uint br = idx / 64, bc = idx % 64;
            uint krow = kk + br;
            uint j = tg_col_base + bc;
            half w = (half)0.0h;
            if (j < n_dim && krow < k_dim) {
                uint blk = krow / entry_dim;
                uint t   = krow % entry_dim;
                uint code = uint(idxbase[(ulong)j * nb + blk]);
                w = (half)cb[(ulong)code * entry_dim + t];
            }
            B_tg[idx] = w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kin = 0; kin < 32; kin += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &A_tg[(sg_row * 16 + 0) * 32 + kin], 32);
            simdgroup_load(a1, &A_tg[(sg_row * 16 + 8) * 32 + kin], 32);
            simdgroup_load(b0, &B_tg[kin * 64 + sg_col * 16 + 0], 64);
            simdgroup_load(b1, &B_tg[kin * 64 + sg_col * 16 + 8], 64);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float stage[16 * 64];
    device float* dst = (device float*)((device char*)arena + dst_off);
#define SYNTH_STORE_BLOCK_H(CC, DI, DJ)                                            \
    simdgroup_store(CC, &stage[sgid * 64], 8);                                     \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
    {                                                                             \
        uint row_base = tg_row_base + sg_row * 16 + (DI) * 8;                      \
        uint col_base = tg_col_base + sg_col * 16 + (DJ) * 8;                      \
        for (uint e = slid; e < 64; e += 32) {                                    \
            uint rr = e / 8, cc2 = e % 8;                                         \
            uint r = row_base + rr, col = col_base + cc2;                          \
            if (r < m_dim && col < n_dim)                                          \
                dst[(ulong)r * n_dim + col] = stage[sgid * 64 + rr * 8 + cc2];     \
        }                                                                         \
    }                                                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);
    SYNTH_STORE_BLOCK_H(c00, 0, 0)
    SYNTH_STORE_BLOCK_H(c01, 0, 1)
    SYNTH_STORE_BLOCK_H(c10, 1, 0)
    SYNTH_STORE_BLOCK_H(c11, 1, 1)
#undef SYNTH_STORE_BLOCK_H
}
"#;

/// Fused backward of `Op::SynthMatMul` (`SynthKind::Codebook`) — the two
/// gradients as single dispatches each, replacing the ~11-op decomposition.
/// Arena-buffer + byte-offset convention (matches `synth_reconstruct`); f32.
const SYNTH_BWD_MSL: &str = r#"
// dx[m,k] = upstream[m,n] · Ŵᵀ[n,k], where Ŵᵀ[j, kb·d+t] = codebook[idx[j·nb+kb]][t].
// One thread per output element (i,p); the codebook entry is reconstructed in the
// inner loop over n — no materialized weight, no separate gather.
kernel void synth_bwd_dx(
    device float* arena     [[buffer(0)]],
    constant ulong& up_off  [[buffer(1)]],   // upstream [m,n] f32
    constant ulong& idx_off [[buffer(2)]],   // indices  [n,nb] u8
    constant ulong& cb_off  [[buffer(3)]],   // codebook [ne,d] f32
    constant ulong& dst_off [[buffer(4)]],   // dx       [m,k] f32
    constant uint& m [[buffer(5)]],
    constant uint& n [[buffer(6)]],
    constant uint& k [[buffer(7)]],
    constant uint& d [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint p = gid.x;
    uint i = gid.y;
    if (i >= m || p >= k) return;
    device const float* up  = (device const float*)((device const char*)arena + up_off);
    device const uchar* idx = (device const uchar*)arena + idx_off;
    device const float* cb  = (device const float*)((device const char*)arena + cb_off);
    device float* dx        = (device float*)((device char*)arena + dst_off);
    uint nb = k / d;
    uint kb = p / d;
    uint t  = p - kb * d;
    float acc = 0.0f;
    for (uint j = 0; j < n; ++j) {
        uint code = uint(idx[j * nb + kb]);
        acc += up[i * n + j] * cb[code * d + t];
    }
    dx[i * k + p] = acc;
}

// d_codebook[ne,d]: each entry gets the summed weight-gradient of the blocks that
// index it. grad_W = upstreamᵀ·x; block bi=j·nb+kb contributes
// grad_W_block[bi][t] = Σ_i upstream[i,j]·x[i, kb·d+t] to codebook[idx[bi]][t].
// One thread per output (e,t) scans all blocks — no atomics, no pre-zero.
kernel void synth_bwd_codebook(
    device float* arena     [[buffer(0)]],
    constant ulong& up_off  [[buffer(1)]],   // upstream [m,n] f32
    constant ulong& idx_off [[buffer(2)]],   // indices  [n,nb] u8
    constant ulong& x_off   [[buffer(3)]],   // x        [m,k] f32
    constant ulong& dst_off [[buffer(4)]],   // d_codebook [ne,d] f32
    constant uint& m  [[buffer(5)]],
    constant uint& n  [[buffer(6)]],
    constant uint& k  [[buffer(7)]],
    constant uint& d  [[buffer(8)]],
    constant uint& ne [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint t = gid.x;
    uint e = gid.y;
    if (e >= ne || t >= d) return;
    device const float* up  = (device const float*)((device const char*)arena + up_off);
    device const uchar* idx = (device const uchar*)arena + idx_off;
    device const float* x   = (device const float*)((device const char*)arena + x_off);
    device float* dcb       = (device float*)((device char*)arena + dst_off);
    uint nb = k / d;
    float acc = 0.0f;
    for (uint j = 0; j < n; ++j) {
        for (uint kb = 0; kb < nb; ++kb) {
            if (uint(idx[j * nb + kb]) != e) continue;
            uint col = kb * d + t;
            float g = 0.0f;
            for (uint i = 0; i < m; ++i) {
                g += up[i * n + j] * x[i * k + col];
            }
            acc += g;
        }
    }
    dcb[e * d + t] = acc;
}
"#;

/// Register-blocked simdgroup GEMM with a bias + activation epilogue folded into
/// the store (one dispatch, no separate epilogue pass). 64×64 tile, 4×4
/// simdgroups × 2×2 accumulators — MPS-class arithmetic intensity (measured).
/// Arena-buffer + byte-offset convention; f32; m,n multiple of 64, k of 16.
/// `act`: 0 = none, 1 = ReLU. Beats MPS+separate-epilogue on small/aligned shapes
/// (2.14× on 192²) — the win on kernels MPS can't fuse. Opt-in via encode gate.
const RB_GEMM_BIAS_MSL: &str = r#"
kernel void gemm_rb_bias(
    device const float* A    [[buffer(0)]],   // A [M,K] f32 (arena)
    device const float* B    [[buffer(1)]],   // B [K,N] f32 (arena or weight buf)
    device const float* bias [[buffer(2)]],   // bias [N] f32
    device float* C          [[buffer(3)]],   // C [M,N] f32 (arena)
    constant uint& M [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& act [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint slid  [[thread_index_in_simdgroup]]
) {
    const uint KT = 16;
    uint sg_row = sgid / 4, sg_col = sgid % 4;
    uint rbase = tgid.y * 64, cbase = tgid.x * 64;
    threadgroup float A_tg[64 * 16];
    threadgroup float B_tg[16 * 64];
    threadgroup float C_tg[64 * 64];
    simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f), c01 = c00, c10 = c00, c11 = c00;
    uint lin = sgid * 32 + slid;
    for (uint kk = 0; kk < K; kk += KT) {
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 512 + lin;
            uint ar = idx / KT, ac = idx % KT;
            A_tg[idx] = A[(rbase + ar) * K + (kk + ac)];
        }
        for (uint i = 0; i < 2; ++i) {
            uint idx = i * 512 + lin;
            uint br = idx / 64, bc = idx % 64;
            B_tg[br * 64 + bc] = B[(kk + br) * N + (cbase + bc)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ki = 0; ki < KT; ki += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &A_tg[(sg_row * 16 + 0) * KT + ki], KT);
            simdgroup_load(a1, &A_tg[(sg_row * 16 + 8) * KT + ki], KT);
            simdgroup_load(b0, &B_tg[ki * 64 + sg_col * 16 + 0], 64);
            simdgroup_load(b1, &B_tg[ki * 64 + sg_col * 16 + 8], 64);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint cr = sg_row * 16, cc = sg_col * 16;
    simdgroup_store(c00, &C_tg[(cr + 0) * 64 + cc + 0], 64);
    simdgroup_store(c01, &C_tg[(cr + 0) * 64 + cc + 8], 64);
    simdgroup_store(c10, &C_tg[(cr + 8) * 64 + cc + 0], 64);
    simdgroup_store(c11, &C_tg[(cr + 8) * 64 + cc + 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 8; ++i) {
        uint idx = i * 512 + lin;
        uint r = idx / 64, cn = idx % 64;
        uint gc = cbase + cn;
        float v = C_tg[idx] + bias[gc];
        if (act == 1u) v = max(v, 0.0f);
        C[(rbase + r) * N + gc] = v;
    }
}
"#;

/// Fused reconstruct of the dense weight `W[k,n]` directly (coalesced write over
/// n) from u8 indices + codebook — one dispatch replacing cast+gather+reshape+
/// transpose. `W[kb·d+t, j] = codebook[idx[j·nb+kb], t]`, `nb=k/d`.
// Fused reconstruct of the codebook weight in the BACKWARD-friendly `w_bt[n,k]`
// layout (cast+gather+reshape in one dispatch, no transpose). The model emits
// `W[k,n] = Transpose(this)`, so the forward transpose is the only conversion and
// the backward `dx = dy·w_bt` reuses this buffer for free (AD cancels `Transposeᵀ`).
// Coalesced write over the fast `k` axis.
const SYNTH_RECON_NK_MSL: &str = r#"
kernel void synth_reconstruct_nk(
    device float* arena     [[buffer(0)]],
    constant ulong& idx_off [[buffer(1)]],
    constant ulong& cb_off  [[buffer(2)]],
    constant ulong& w_off   [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant uint& k [[buffer(5)]],
    constant uint& d [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;   // k (fast → coalesced write)
    uint i = gid.y;   // n
    if (j >= k || i >= n) return;
    uint nb = k / d;
    device const uchar* idx = (device const uchar*)arena + idx_off;
    device const float* cb  = (device const float*)((device const char*)arena + cb_off);
    device float* w         = (device float*)((device char*)arena + w_off);
    uint kb = j / d, t = j - kb * d;
    uint code = uint(idx[i * nb + kb]);
    w[i * k + j] = cb[code * d + t];
}
"#;

macro_rules! synth_matmul_kernels {
    ( $( $suffix:literal => $elem:literal );+ $(;)? ) => {
        fn synth_matmul_msl() -> String {
            let mut src = String::new();
            $(
                src.push_str(&SYNTH_SPLITK_TMPL.replace("{S}", $suffix).replace("{T}", $elem));
                src.push_str(&SYNTH_MM_TMPL.replace("{S}", $suffix).replace("{T}", $elem));
            )+
            src.push_str(SYNTH_RECON_MSL);
            src.push_str(SYNTH_RECON_H_MSL);
            src.push_str(SYNTH_TILED_MSL);
            src.push_str(SYNTH_TILED_H_MSL);
            src.push_str(SYNTH_BWD_MSL);
            src.push_str(RB_GEMM_BIAS_MSL);
            src.push_str(SYNTH_RECON_NK_MSL);
            src
        }
    };
}

synth_matmul_kernels! {
    ""   => "float";
    "_h" => "half";
}

/// The core scalar activations paired with their Metal kernel base name — the
/// single list driving the generated inline functions and the f16/f32 kernels.
const CORE_ACTS: &[(rlx_ir::op::Activation, &str)] = {
    use rlx_ir::op::Activation as A;
    &[
        (A::Gelu, "gelu"),
        (A::GeluApprox, "gelu_approx"),
        (A::Silu, "silu"),
        (A::Relu, "relu"),
        (A::Sigmoid, "sigmoid"),
        (A::Tanh, "tanh"),
        (A::Exp, "exp"),
        (A::Log, "log"),
        (A::Sqrt, "sqrt"),
        (A::Rsqrt, "rsqrt"),
        (A::Recip, "rec"),
        (A::Neg, "neg"),
        (A::Abs, "abs"),
        (A::Sin, "sin"),
        (A::Cos, "cos"),
        (A::Tan, "tan"),
        (A::Atan, "atan"),
        (A::Round, "round"),
    ]
};

/// One `inline float rlx_<name>_scalar(float x)` per core activation, generated
/// from the shared rlxsl manifest — the single on-device definition of each
/// activation's scalar math. The f16/f32/vec4 kernels below all call these, so
/// the A&S erf polynomial (etc.) is no longer re-inlined per kernel. Metal
/// inlines these, so routing through them costs no performance.
fn scalar_act_fns_msl() -> String {
    let mut src = String::from("// @generated from rlxsl — scalar activation device functions.\n");
    for (act, name) in CORE_ACTS {
        let (stmts, expr) = rlxsl::emit_activation(*act, rlxsl::Lang::Msl);
        let body = stmts.join(" ");
        src.push_str(&format!(
            "inline float rlx_{name}_scalar(float x) {{ {body} return {expr}; }}\n"
        ));
    }
    src
}

/// The core scalar-activation **f16** in-place kernels (`{name}_inplace_h`),
/// each just calling the shared `rlx_<name>_scalar`. Replaces the hand-written
/// MSL that re-inlined the A&S erf polynomial (and had drifted: unclamped erf
/// arg, ties-away `round`). Signature matches the dispatch: `buffer(0)=half*
/// data`, `buffer(1)=len`.
fn core_act_inplace_h_msl() -> String {
    let mut src =
        String::from("// @generated from rlxsl — core scalar-activation f16 in-place kernels.\n");
    for (_act, name) in CORE_ACTS {
        src.push_str(&format!(
            "kernel void {name}_inplace_h(device half* data [[buffer(0)]], constant uint& len [[buffer(1)]], uint gid [[thread_position_in_grid]]) {{ if (gid >= len) return; data[gid] = half(rlx_{name}_scalar(float(data[gid]))); }}\n"
        ));
    }
    src
}

/// The f32 `gelu`/`gelu_approx` in-place kernels (char-arena form), each calling
/// the shared `rlx_<name>_scalar`. These were the f32 scalar `_inplace` kernels
/// that re-inlined non-trivial math; the trivial ones (relu/exp/…) stay
/// hand-written.
fn gelu_inplace_f32_msl() -> String {
    let mut src = String::from("// @generated from rlxsl — f32 gelu/gelu_approx in-place.\n");
    for name in ["gelu", "gelu_approx"] {
        src.push_str(&format!(
            "kernel void {name}_inplace(device char* arena [[buffer(0)]], constant ulong& data_byte_off [[buffer(1)]], constant uint& len [[buffer(2)]], uint gid [[thread_position_in_grid]]) {{ if (gid >= len) return; device float* data = (device float*)(arena + data_byte_off); data[gid] = rlx_{name}_scalar(data[gid]); }}\n"
        ));
    }
    src
}

/// `inline float rlx_pow_scalar(float a, float b)` — the Rust-`powf`-matching
/// pow generated from rlxsl, for the tuned broadcast kernels (whose bare MSL
/// `pow` NaN'd on a negative base). Metal inlines it → no perf cost.
fn pow_scalar_fn_msl() -> String {
    let (stmts, expr) = rlxsl::binary::emit_binary(rlx_ir::op::BinaryOp::Pow, rlxsl::Lang::Msl);
    format!(
        "// @generated from rlxsl — Rust-powf-matching scalar pow (+ a vec4 overload\n\
         // for the packed_float4 broadcast kernels).\n\
         inline float rlx_pow_scalar(float a, float b) {{ {} return {expr}; }}\n\
         inline packed_float4 rlx_pow_scalar(packed_float4 a, packed_float4 b) {{ \
         packed_float4 r; for (uint i = 0u; i < 4u; ++i) {{ r[i] = rlx_pow_scalar(a[i], b[i]); }} return r; }}\n",
        stmts.join(" ")
    )
}

/// f32 + f16-KV decode SDPA generated from ONE template (below): the K/V
/// buffers are `__KV__` (`float` or `half`), while Q, the online-softmax
/// accumulation, and the output stay f32 — so `sdpa_decode_m1_f16kv` reads a
/// half-sized KV cache with no accumulation-precision change. `float()` /
/// `float4()` are no-ops on the f32 variant.
const SDPA_DECODE_M1_TEMPLATE: &str = r####"kernel void __NAME__(
    device const float* arena_q   [[buffer(0)]],
    device const __KV__* arena_k   [[buffer(1)]],
    device const __KV__* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& heads       [[buffer(6)]],
    constant uint& head_dim    [[buffer(7)]],
    constant uint& q_stride    [[buffer(8)]],
    constant uint& mask_kind   [[buffer(9)]],
    constant uint& seq_k       [[buffer(10)]],
    constant uint& k_stride    [[buffer(11)]],
    constant uint& bhsd        [[buffer(12)]],
    constant uint& window      [[buffer(13)]],
    constant float& score_scale  [[buffer(14)]],
    constant float& attn_softcap [[buffer(15)]],
    constant SdpaOffsets& byte_offs [[buffer(16)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tsize [[threads_per_threadgroup]]
) {
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const __KV__* K = (device const __KV__*)((device const char*)arena_k + byte_offs.k);
    device const __KV__* V = (device const __KV__*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    device float* OUT     = (device float*)((device char*)arena_o + byte_offs.o);

    // TG=32 × dh≤128 → 16 KiB for partial O; fits Apple7/8 32 KiB tg limit.
    constexpr uint MAX_DH = 128u;
    constexpr uint TG = 32u;
    threadgroup float tg_m[TG];
    threadgroup float tg_l[TG];
    threadgroup float tg_o[TG * MAX_DH];

    uint bi = tgid / heads;
    uint hi = tgid % heads;
    if (bi >= batch) return;

    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(head_dim));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint q_offset = seq_k - 1u;
    uint q_base = qkv_q_offset(bi, hi, 0u, heads, 1u, head_dim, q_stride, bhsd);
    // V/output per-head width (asymmetric MLA; == head_dim for symmetric).
    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;

    // Large head_dim OR v_head_dim: one thread walks all of K (rare for LLM
    // decode; Gemma-4, and MLA where qk=192 exceeds MAX_DH).
    if (head_dim > MAX_DH || vdh > MAX_DH || tsize < 2u) {
        if (tid != 0u) return;
        float q_reg[512];
        for (uint d = 0; d < head_dim; ++d) q_reg[d] = Q[q_base + d];
        float m_acc = -1e30f;
        float l_acc = 0.0f;
        float o_acc[512];
        for (uint d = 0; d < vdh; ++d) o_acc[d] = 0.0f;
        for (uint ki = 0; ki < seq_k; ++ki) {
            uint k_base = qkv_kv_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd);
            float dot = 0.0f;
            for (uint d = 0; d < head_dim; ++d) dot += q_reg[d] * float(K[k_base + d]);
            float s = dot * scale;
            if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
            if (mask_kind == 1u) {
                if (ki > q_offset) s = -1e9f;
            } else if (mask_kind == 2u) {
                if (M[bi * k_stride + ki] < 0.5f) s = -1e9f;
            } else if (mask_kind == 3u) {
                s += M[(bi * heads + hi) * seq_k + ki];
            } else if (mask_kind == 4u) {
                uint lo = q_offset > window ? q_offset - window : 0u;
                if (ki < lo || ki > q_offset) s = -1e9f;
            }
            // Masked positions contribute 0; skip them so a masked V slot holding
            // inf (uninitialized f16 KV padding) can't poison the accumulator via
            // 0*inf = NaN. Bit-identical for finite (f32) padding.
            if (s <= -1.0e9f) continue;
            float m_new = max(m_acc, s);
            float e_old = exp(m_acc - m_new);
            float e_cur = exp(s - m_new);
            l_acc = e_old * l_acc + e_cur;
            uint v_base = qkv_v_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd);
            for (uint d = 0; d < vdh; ++d) {
                o_acc[d] = e_old * o_acc[d] + e_cur * float(V[v_base + d]);
            }
            m_acc = m_new;
        }
        float inv_l = 1.0f / l_acc;
        uint o_base = qkv_out_offset(bi, hi, 0u, heads, 1u, vdh, q_stride, bhsd);
        for (uint d = 0; d < vdh; ++d) OUT[o_base + d] = o_acc[d] * inv_l;
        return;
    }

    float q_reg[MAX_DH];
    for (uint d = tid; d < head_dim; d += tsize) tg_o[d] = Q[q_base + d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = 0; d < head_dim; ++d) q_reg[d] = tg_o[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_acc = -1e30f;
    float l_acc = 0.0f;
    float o_acc[MAX_DH];
    for (uint d = 0; d < vdh; ++d) o_acc[d] = 0.0f;

    for (uint ki = tid; ki < seq_k; ki += tsize) {
        uint k_base = qkv_kv_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd);
        float dot = 0.0f;
        for (uint d = 0; d < head_dim; d += 4u) {
            if (d + 3u < head_dim) {
                float4 qv = float4(q_reg[d], q_reg[d + 1u], q_reg[d + 2u], q_reg[d + 3u]);
                float4 kv = float4(*(device const __KV__4*)(K + k_base + d));
                dot += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            } else {
                for (uint dd = d; dd < head_dim; ++dd) dot += q_reg[dd] * float(K[k_base + dd]);
            }
        }
        float s = dot * scale;
        if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
        if (mask_kind == 1u) {
            if (ki > q_offset) s = -1e9f;
        } else if (mask_kind == 2u) {
            if (M[bi * k_stride + ki] < 0.5f) s = -1e9f;
        } else if (mask_kind == 3u) {
            s += M[(bi * heads + hi) * seq_k + ki];
        } else if (mask_kind == 4u) {
            uint lo = q_offset > window ? q_offset - window : 0u;
            if (ki < lo || ki > q_offset) s = -1e9f;
        }
        // Skip masked positions (contribute 0) so an inf in a masked V slot
        // (uninitialized f16 KV padding) can't poison the accumulator via
        // 0*inf = NaN. Bit-identical for finite (f32) padding.
        if (s <= -1.0e9f) continue;
        float m_new = max(m_acc, s);
        float e_old = exp(m_acc - m_new);
        float e_cur = exp(s - m_new);
        l_acc = e_old * l_acc + e_cur;
        uint v_base = qkv_v_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd);
        for (uint d = 0; d < vdh; ++d) {
            o_acc[d] = e_old * o_acc[d] + e_cur * float(V[v_base + d]);
        }
        m_acc = m_new;
    }

    // Idle lanes beyond TG keep identity merge state (already set if tid>=TG).
    if (tid < TG) {
        tg_m[tid] = m_acc;
        tg_l[tid] = l_acc;
        for (uint d = 0; d < vdh; ++d) tg_o[tid * MAX_DH + d] = o_acc[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = TG / 2u; stride > 0u; stride /= 2u) {
        if (tid < stride) {
            float m1 = tg_m[tid];
            float m2 = tg_m[tid + stride];
            float m_new = max(m1, m2);
            float e1 = exp(m1 - m_new);
            float e2 = exp(m2 - m_new);
            tg_l[tid] = e1 * tg_l[tid] + e2 * tg_l[tid + stride];
            tg_m[tid] = m_new;
            for (uint d = 0; d < vdh; ++d) {
                tg_o[tid * MAX_DH + d] =
                    e1 * tg_o[tid * MAX_DH + d] + e2 * tg_o[(tid + stride) * MAX_DH + d];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float inv_l = 1.0f / tg_l[0];
        uint o_base = qkv_out_offset(bi, hi, 0u, heads, 1u, vdh, q_stride, bhsd);
        for (uint d = 0; d < vdh; ++d) OUT[o_base + d] = tg_o[d] * inv_l;
    }
}"####;

macro_rules! sdpa_decode_m1_variant {
    ($name:expr, $kv:expr) => {
        SDPA_DECODE_M1_TEMPLATE
            .replace("__NAME__", $name)
            .replace("__KV__", $kv)
    };
}

// ── Flash-decoding (split-KV) for m=1 decode ────────────────────────────────
// The base `sdpa_decode_m1` launches exactly `batch*heads` threadgroups (one
// per head), each 32 threads walking ALL of K. At batch=1 that's ~16 tgs —
// far too few to fill the GPU, so decode attention is occupancy-starved (~37%
// of decode GPU time for trivial FLOPs). Flash-decoding adds a KV-partition
// axis: `batch*heads*P` threadgroups each attend one KV slice and write a
// partial online-softmax state {m, l, o[vdh]} to `scratch`; a tiny combine
// kernel then merges the P partials per head. Raises tg count 16→16*P.
//
// Scratch layout: float[(bi*heads+hi)*n_part + part][SLOT], SLOT = 2 + MAX_DH
// (m at +0, l at +1, un-normalized o at +2+d). Partial writes o WITHOUT the
// 1/l divide; combine does the cross-partition rescale then normalizes.
const SDPA_DECODE_M1_PARTIAL_TEMPLATE: &str = r####"kernel void __NAME__(
    device const float* arena_q   [[buffer(0)]],
    device const __KV__* arena_k   [[buffer(1)]],
    device const __KV__* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& heads       [[buffer(6)]],
    constant uint& head_dim    [[buffer(7)]],
    constant uint& q_stride    [[buffer(8)]],
    constant uint& mask_kind   [[buffer(9)]],
    constant uint& seq_k       [[buffer(10)]],
    constant uint& k_stride    [[buffer(11)]],
    constant uint& bhsd        [[buffer(12)]],
    constant uint& window      [[buffer(13)]],
    constant float& score_scale  [[buffer(14)]],
    constant float& attn_softcap [[buffer(15)]],
    constant SdpaOffsets& byte_offs [[buffer(16)]],
    device float* scratch      [[buffer(17)]],
    constant uint& n_part      [[buffer(18)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tsize [[threads_per_threadgroup]]
) {
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const __KV__* K = (device const __KV__*)((device const char*)arena_k + byte_offs.k);
    device const __KV__* V = (device const __KV__*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);

    constexpr uint MAX_DH = 128u;
    constexpr uint SLOT = 2u + MAX_DH;
    // No threadgroup memory: the threadgroup is exactly one simdgroup (32
    // threads), so the online-softmax reduction below uses simd_max/simd_sum
    // (warp-level) instead of a threadgroup-memory tree. This frees the old
    // 16 KB tg_o[32*128] scratch — the real occupancy limiter — so many more
    // decode-attention threadgroups stay resident per core, and it drops the
    // reduction barriers. Numerically identical to the tree merge.

    uint part = tgid % n_part;
    uint t    = tgid / n_part;
    uint hi   = t % heads;
    uint bi   = t / heads;
    if (bi >= batch) return;

    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;
    uint slot = (bi * heads + hi) * n_part + part;

    uint chunk = (seq_k + n_part - 1u) / n_part;
    uint start = part * chunk;
    uint end   = min(start + chunk, seq_k);
    if (start >= seq_k) {
        if (tid == 0u) {
            scratch[slot * SLOT + 0u] = -1e30f;
            scratch[slot * SLOT + 1u] = 0.0f;
            for (uint d = 0; d < vdh; ++d) scratch[slot * SLOT + 2u + d] = 0.0f;
        }
        return;
    }

    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(head_dim));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint q_offset = seq_k - 1u;
    uint q_base = qkv_q_offset(bi, hi, 0u, heads, 1u, head_dim, q_stride, bhsd);

    // Each lane loads the full query row directly (≤128 floats, L1-cached — the
    // 32× redundancy is far cheaper than tg-memory staging + two barriers).
    float q_reg[MAX_DH];
    for (uint d = 0; d < head_dim; ++d) q_reg[d] = Q[q_base + d];

    float m_acc = -1e30f;
    float l_acc = 0.0f;
    float o_acc[MAX_DH];
    for (uint d = 0; d < vdh; ++d) o_acc[d] = 0.0f;

    for (uint ki = start + tid; ki < end; ki += tsize) {
        uint k_base = qkv_kv_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd);
        float dot = 0.0f;
        for (uint d = 0; d < head_dim; d += 4u) {
            if (d + 3u < head_dim) {
                float4 qv = float4(q_reg[d], q_reg[d + 1u], q_reg[d + 2u], q_reg[d + 3u]);
                float4 kv = float4(*(device const __KV__4*)(K + k_base + d));
                dot += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            } else {
                for (uint dd = d; dd < head_dim; ++dd) dot += q_reg[dd] * float(K[k_base + dd]);
            }
        }
        float s = dot * scale;
        if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
        if (mask_kind == 1u) {
            if (ki > q_offset) s = -1e9f;
        } else if (mask_kind == 2u) {
            if (M[bi * k_stride + ki] < 0.5f) s = -1e9f;
        } else if (mask_kind == 3u) {
            s += M[(bi * heads + hi) * seq_k + ki];
        } else if (mask_kind == 4u) {
            uint lo = q_offset > window ? q_offset - window : 0u;
            if (ki < lo || ki > q_offset) s = -1e9f;
        }
        if (s <= -1.0e9f) continue;
        float m_new = max(m_acc, s);
        float e_old = exp(m_acc - m_new);
        float e_cur = exp(s - m_new);
        l_acc = e_old * l_acc + e_cur;
        uint v_base = qkv_v_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd);
        for (uint d = 0; d < vdh; ++d) o_acc[d] = e_old * o_acc[d] + e_cur * float(V[v_base + d]);
        m_acc = m_new;
    }

    // Warp-level online-softmax reduction across the 32 lanes: global max, then
    // rescale each lane by exp(m_lane - m_global) and sum l + each o dim.
    // Identical to the tree merge; no threadgroup memory, no barriers.
    float m_g = simd_max(m_acc);
    float resc = exp(m_acc - m_g);          // lanes with no keys (m_acc=-1e30) → 0
    float l_g = simd_sum(l_acc * resc);
    if (tid == 0u) {
        scratch[slot * SLOT + 0u] = m_g;
        scratch[slot * SLOT + 1u] = l_g;
    }
    for (uint d = 0; d < vdh; ++d) {
        float og = simd_sum(o_acc[d] * resc);
        if (tid == 0u) scratch[slot * SLOT + 2u + d] = og;
    }
}"####;

macro_rules! sdpa_decode_m1_partial_variant {
    ($name:expr, $kv:expr) => {
        SDPA_DECODE_M1_PARTIAL_TEMPLATE
            .replace("__NAME__", $name)
            .replace("__KV__", $kv)
    };
}

// ── Head-dim-split flash-decode partial (register-pressure fix) ─────────────
// The KV-split partial above has every lane hold the FULL q_reg[head_dim] +
// o_acc[vdh] (256 regs/thread at D=128) → occupancy is register-capped. This
// variant splits head_dim ACROSS the 32 lanes instead: each lane owns
// `head_dim/32` dims (4 at D=128), all lanes process each key in lockstep, a
// `simd_sum` forms the full q·k score (broadcast to every lane), and each lane
// accumulates only its o-slice — so q_reg[4]+o_acc[4] = 8 regs/thread and the
// final o needs NO cross-lane reduction (m/l are identical on every lane; each
// lane writes its disjoint o dims). K/V reads are coalesced (consecutive lanes →
// consecutive addresses). Requires head_dim % 32 == 0 and vdh % 32 == 0 (caller
// guards; else the KV-split kernel above is used). Port of the llama.cpp
// `flash_attn_ext_vec` thread mapping. `MAX_DPL` = 128/32.
const SDPA_DECODE_M1_PARTIAL_HD_TEMPLATE: &str = r####"kernel void __NAME__(
    device const float* arena_q   [[buffer(0)]],
    device const __KV__* arena_k   [[buffer(1)]],
    device const __KV__* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& heads       [[buffer(6)]],
    constant uint& head_dim    [[buffer(7)]],
    constant uint& q_stride    [[buffer(8)]],
    constant uint& mask_kind   [[buffer(9)]],
    constant uint& seq_k       [[buffer(10)]],
    constant uint& k_stride    [[buffer(11)]],
    constant uint& bhsd        [[buffer(12)]],
    constant uint& window      [[buffer(13)]],
    constant float& score_scale  [[buffer(14)]],
    constant float& attn_softcap [[buffer(15)]],
    constant SdpaOffsets& byte_offs [[buffer(16)]],
    device float* scratch      [[buffer(17)]],
    constant uint& n_part      [[buffer(18)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tsize [[threads_per_threadgroup]]
) {
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const __KV__* K = (device const __KV__*)((device const char*)arena_k + byte_offs.k);
    device const __KV__* V = (device const __KV__*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);

    constexpr uint MAX_DPL = __MAX_DPL__u;
    constexpr uint SLOT = 2u + __MAX_DH__u;

    uint part = tgid % n_part;
    uint t    = tgid / n_part;
    uint hi   = t % heads;
    uint bi   = t / heads;
    if (bi >= batch) return;

    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;
    uint slot = (bi * heads + hi) * n_part + part;

    uint chunk = (seq_k + n_part - 1u) / n_part;
    uint start = part * chunk;
    uint end   = min(start + chunk, seq_k);
    if (start >= seq_k) {
        if (tid == 0u) {
            scratch[slot * SLOT + 0u] = -1e30f;
            scratch[slot * SLOT + 1u] = 0.0f;
            for (uint d = 0; d < vdh; ++d) scratch[slot * SLOT + 2u + d] = 0.0f;
        }
        return;
    }

    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(head_dim));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint q_offset = seq_k - 1u;
    uint q_base = qkv_q_offset(bi, hi, 0u, heads, 1u, head_dim, q_stride, bhsd);

    // This lane owns dims [d0, d0+dpl) of q/k and [vd0, vd0+vdpl) of v/o.
    uint dpl  = head_dim / 32u;   // head_dim % 32 == 0 guaranteed by the caller
    uint d0   = tid * dpl;
    uint vdpl = vdh / 32u;
    uint vd0  = tid * vdpl;

    float q_reg[MAX_DPL];
    for (uint j = 0; j < dpl; ++j) q_reg[j] = Q[q_base + d0 + j];

    float o_acc[MAX_DPL];
    for (uint j = 0; j < vdpl; ++j) o_acc[j] = 0.0f;
    float m_acc = -1e30f;
    float l_acc = 0.0f;

    // All 32 lanes walk the SAME key range in lockstep; the score reduction is a
    // per-key simd_sum (barrier-free warp op), so m/l stay identical on every lane.
    for (uint ki = start; ki < end; ++ki) {
        uint k_base = qkv_kv_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd);
        float pd = 0.0f;
        for (uint j = 0; j < dpl; ++j) pd += q_reg[j] * float(K[k_base + d0 + j]);
        float s = simd_sum(pd) * scale;
        if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
        if (mask_kind == 1u) {
            if (ki > q_offset) s = -1e9f;
        } else if (mask_kind == 2u) {
            if (M[bi * k_stride + ki] < 0.5f) s = -1e9f;
        } else if (mask_kind == 3u) {
            s += M[(bi * heads + hi) * seq_k + ki];
        } else if (mask_kind == 4u) {
            uint lo = q_offset > window ? q_offset - window : 0u;
            if (ki < lo || ki > q_offset) s = -1e9f;
        }
        if (s <= -1.0e9f) continue;
        float m_new = max(m_acc, s);
        float e_old = exp(m_acc - m_new);
        float e_cur = exp(s - m_new);
        l_acc = e_old * l_acc + e_cur;
        uint v_base = qkv_v_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd);
        for (uint j = 0; j < vdpl; ++j) o_acc[j] = e_old * o_acc[j] + e_cur * float(V[v_base + vd0 + j]);
        m_acc = m_new;
    }

    if (tid == 0u) {
        scratch[slot * SLOT + 0u] = m_acc;
        scratch[slot * SLOT + 1u] = l_acc;
    }
    for (uint j = 0; j < vdpl; ++j) scratch[slot * SLOT + 2u + vd0 + j] = o_acc[j];
}"####;

macro_rules! sdpa_decode_m1_partial_hd_variant {
    ($name:expr, $kv:expr, $dpl:expr, $dh:expr) => {
        SDPA_DECODE_M1_PARTIAL_HD_TEMPLATE
            .replace("__NAME__", $name)
            .replace("__KV__", $kv)
            .replace("__MAX_DPL__", $dpl)
            .replace("__MAX_DH__", $dh)
    };
}

// Combine the P partial online-softmax states per (batch, head) → final OUT.
// One threadgroup per (bi,hi); threads parallelize over vdh. m_g/l_g are cheap
// (loop over n_part ≤ ~16) so each thread recomputes them rather than sharing.
const SDPA_DECODE_M1_COMBINE_TEMPLATE: &str = r####"kernel void __NAME__(
    device const float* scratch [[buffer(0)]],
    device float*       arena_o [[buffer(1)]],
    constant uint& batch     [[buffer(2)]],
    constant uint& heads     [[buffer(3)]],
    constant uint& n_part    [[buffer(4)]],
    constant uint& head_dim  [[buffer(5)]],
    constant uint& q_stride  [[buffer(6)]],
    constant uint& bhsd      [[buffer(7)]],
    constant SdpaOffsets& byte_offs [[buffer(8)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tsize [[threads_per_threadgroup]]
) {
    constexpr uint MAX_DH = __MAX_DH__u;
    constexpr uint SLOT = 2u + MAX_DH;
    device float* OUT = (device float*)((device char*)arena_o + byte_offs.o);
    uint hi = tgid % heads;
    uint bi = tgid / heads;
    if (bi >= batch) return;
    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;
    uint base = (bi * heads + hi) * n_part;

    float m_g = -1e30f;
    for (uint p = 0; p < n_part; ++p) m_g = max(m_g, scratch[(base + p) * SLOT + 0u]);
    float l_g = 0.0f;
    for (uint p = 0; p < n_part; ++p) {
        float mp = scratch[(base + p) * SLOT + 0u];
        float lp = scratch[(base + p) * SLOT + 1u];
        l_g += exp(mp - m_g) * lp;
    }
    float inv_l = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;
    uint o_base = qkv_out_offset(bi, hi, 0u, heads, 1u, vdh, q_stride, bhsd);
    for (uint d = tid; d < vdh; d += tsize) {
        float acc = 0.0f;
        for (uint p = 0; p < n_part; ++p) {
            float mp = scratch[(base + p) * SLOT + 0u];
            float op = scratch[(base + p) * SLOT + 2u + d];
            acc += exp(mp - m_g) * op;
        }
        OUT[o_base + d] = acc * inv_l;
    }
}"####;

macro_rules! sdpa_decode_m1_combine_variant {
    ($name:expr, $dh:expr) => {
        SDPA_DECODE_M1_COMBINE_TEMPLATE
            .replace("__NAME__", $name)
            .replace("__MAX_DH__", $dh)
    };
}

// ── Prefill flash attention, head-dim-split for head_dim=256 (qwen3.5) ───────
// The tiled prefill FA + splitk kernels cap at head_dim<=128 (per-lane q_reg),
// so head_dim=256 prefill fell to `sdpa_long` at 1 thread/threadgroup (single-
// threaded per head → ~1.3s/layer @4K, 55% of TTFT). This kernel is the decode
// flash-256 head-dim-split applied per query row: one threadgroup per (b,h,qi),
// 32 lanes each own head_dim/32 dims; the Q·K dot is a per-key simd_sum
// (barrier-free), online-softmax accumulates each lane's own output dims. Causal
// breaks past the query position (halves the walk). No scores matrix, O(D/32)
// registers/lane. Token-identical to sdpa_long.
const SDPA_PREFILL_HD256: &str = r####"kernel void sdpa_prefill_hd256(
    device const float* arena_q   [[buffer(0)]],
    device const float* arena_k   [[buffer(1)]],
    device const float* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& seq_q       [[buffer(6)]],
    constant uint& heads       [[buffer(7)]],
    constant uint& head_dim    [[buffer(8)]],
    constant uint& q_stride    [[buffer(9)]],
    constant uint& mask_kind   [[buffer(10)]],
    constant uint& seq_k       [[buffer(11)]],
    constant uint& k_stride    [[buffer(12)]],
    constant uint& bhsd        [[buffer(13)]],
    constant uint& window      [[buffer(14)]],
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_threadgroup]]
) {
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const float* K = (device const float*)((device const char*)arena_k + byte_offs.k);
    device const float* V = (device const float*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    device float* OUT     = (device float*)((device char*)arena_o + byte_offs.o);

    // Per-lane register arrays: head_dim / 32 dims each. Sized for head_dim
    // <= 512 (the dispatch gate); 8 here silently overran for 320..512.
    constexpr uint MAX_DPL = 16u;

    uint total_rows = batch * heads * seq_q;
    if (tgid_x >= total_rows) return;
    uint qi = tgid_x % seq_q;
    uint bh = tgid_x / seq_q;
    uint hi = bh % heads;
    uint bi = bh / heads;

    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(head_dim));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;
    uint q_offset = seq_k - seq_q;
    uint abs_q = q_offset + qi;

    // This lane owns dims [d0, d0+dpl) of q/k and [vd0, vd0+vdpl) of v/o.
    uint dpl  = head_dim / 32u;   // head_dim % 32 == 0 guaranteed by the caller
    uint d0   = lane * dpl;
    uint vdpl = vdh / 32u;
    uint vd0  = lane * vdpl;

    float q_reg[MAX_DPL];
    uint q_base = qkv_q_offset(bi, hi, qi, heads, seq_q, head_dim, q_stride, bhsd);
    for (uint j = 0; j < dpl; ++j) q_reg[j] = Q[q_base + d0 + j];

    float o_acc[MAX_DPL];
    for (uint j = 0; j < vdpl; ++j) o_acc[j] = 0.0f;
    float m_acc = -1e30f;
    float l_acc = 0.0f;
    uint bias_row_base = ((bi * heads + hi) * seq_q + qi) * seq_k;

    // Sliding window (mask_kind==4): START the key scan at the window lower
    // bound and (with causal) break at `abs_q`, so each query iterates only
    // ~`window` keys instead of all `seq_k` → prefill attention is O(seq·window)
    // (LINEAR in seq) instead of O(seq²). The prior code masked with `continue`
    // but still iterated every key (quadratic). Other mask kinds start at 0.
    uint ki_start = (mask_kind == 4u && abs_q > window) ? (abs_q - window) : 0u;
    // Attention sinks (StreamingLLM): the first few tokens anchor the softmax, so
    // keep attending them even after the sliding window scrolls past. Only for
    // SWA (mask_kind==4), and only the sinks that fall before the window start.
    // All 32 lanes share `ki` (cooperative simd_sum), so this control flow is
    // uniform — no divergence.
    const uint SINKS = 4u;
    uint sink_end = (mask_kind == 4u) ? min(SINKS, ki_start) : 0u;
    #define HD256_KV_STEP(KI) { \
        uint k_base = qkv_kv_offset(bi, hi, (KI), heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd); \
        float pd = 0.0f; \
        for (uint j = 0; j < dpl; ++j) pd += q_reg[j] * K[k_base + d0 + j]; \
        float s = simd_sum(pd) * scale; \
        if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap; \
        if (mask_kind == 3u) s += M[bias_row_base + (KI)]; \
        float m_new = max(m_acc, s); \
        float e_old = precise::exp(m_acc - m_new); \
        float e_cur = precise::exp(s - m_new); \
        l_acc = e_old * l_acc + e_cur; \
        uint v_base = qkv_v_offset(bi, hi, (KI), heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd); \
        for (uint j = 0; j < vdpl; ++j) o_acc[j] = e_old * o_acc[j] + e_cur * V[v_base + vd0 + j]; \
        m_acc = m_new; \
    }
    // Sink pass (SWA only): [0, sink_end) — the anchor tokens.
    for (uint ki = 0; ki < sink_end; ++ki) HD256_KV_STEP(ki)
    // Window / causal pass: [ki_start, abs_q].
    for (uint ki = ki_start; ki < seq_k; ++ki) {
        if ((mask_kind == 1u || mask_kind == 4u) && ki > abs_q) break;
        if (mask_kind == 2u && M[bi * k_stride + ki] < 0.5f) continue;
        HD256_KV_STEP(ki)
    }
    #undef HD256_KV_STEP

    uint o_base = qkv_out_offset(bi, hi, qi, heads, seq_q, vdh, q_stride, bhsd);
    float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    for (uint j = 0; j < vdpl; ++j) OUT[o_base + vd0 + j] = o_acc[j] * inv_l;
}"####;

// ── W8A8 decode attention (int8 Q·K integer dot + int8 V) ───────────────────
// Quantize one KV row to int8 (contiguous kv-major) + a per-row f32 absmax
// scale, for the W8A8 flash-decode path. One thread per row;
// gid = (bi*kv_heads + hkv)*seq + ki. The arena K/V may be f32 or f16 (__KV__);
// the int8 output layout is always contiguous [row][dh] so the partial reads it
// independently of the arena's BSNH/BHSD layout. `src_off` is a BYTE offset.
const KV_QUANT_I8_TEMPLATE: &str = r####"kernel void __NAME__(
    device const void*  arena_raw [[buffer(0)]],
    device char*        i8out     [[buffer(1)]],
    device float*       scout     [[buffer(2)]],
    constant ulong& src_off       [[buffer(3)]],
    constant uint&  nrows         [[buffer(4)]],
    constant uint&  dh            [[buffer(5)]],
    constant uint&  bhsd          [[buffer(6)]],
    constant uint&  kv_heads      [[buffer(7)]],
    constant uint&  seq           [[buffer(8)]],
    constant uint&  kstride        [[buffer(9)]],
    constant uint&  blk           [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= nrows) return;
    uint ki  = gid % seq;
    uint bh  = gid / seq;
    uint hkv = bh % kv_heads;
    uint bi  = bh / kv_heads;
    device const __KV__* src = (device const __KV__*)((device const char*)arena_raw + src_off);
    uint aoff;
    if (bhsd != 0u) aoff = (bi * kv_heads + hkv) * seq * dh + ki * dh;
    else            aoff = bi * kstride * kv_heads * dh + ki * kv_heads * dh + hkv * dh;
    // blk=0: one absmax scale per `dh` row. blk=1: one scale per 32-element
    // sub-block (Q8_0-style) → ~4-8× lower rounding error at 4 scales/row.
    uint nb = (blk != 0u) ? (dh / 32u) : 1u;
    uint bs = (blk != 0u) ? 32u : dh;
    device char* dst = i8out + (ulong)gid * dh;
    for (uint b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (uint j = 0; j < bs; ++j) amax = max(amax, fabs(float(src[aoff + b * bs + j])));
        float s = amax * (1.0f / 127.0f);
        scout[(ulong)gid * nb + b] = s;
        float inv = (s > 1e-20f) ? (1.0f / s) : 0.0f;
        for (uint j = 0; j < bs; ++j)
            dst[b * bs + j] = char(clamp(round(float(src[aoff + b * bs + j]) * inv), -127.0f, 127.0f));
    }
}"####;

macro_rules! kv_quant_i8_variant {
    ($name:expr, $kv:expr) => {
        KV_QUANT_I8_TEMPLATE
            .replace("__NAME__", $name)
            .replace("__KV__", $kv)
    };
}

// W8A8 flash-decode partial: identical online-softmax / warp-reduction / scratch
// layout to `sdpa_decode_m1_partial` (so the SAME combine kernel merges it), but
// K/V come from the int8 scratch (contiguous kv-major) + per-row scales, and the
// query row is quantized to int8 in-kernel so the Q·K score is an INTEGER dot
// (int8×int8→int32 on the int ALU — ~1.6× the f32 dot on M-series). Score =
// int_dot * qscale * kscale * scale; V is dequantized per element (int8 * vscale).
// Gated by RLX_METAL_W8A8_ATTN; f32 KV only (arena K/V pre-quantized by kv_quant_i8).
const SDPA_DECODE_M1_PARTIAL_W8A8: &str = r####"kernel void sdpa_decode_m1_partial_w8a8(
    device const float* arena_q [[buffer(0)]],
    device const char*  i8k     [[buffer(1)]],
    device const char*  i8v     [[buffer(2)]],
    device const float* arena_m [[buffer(3)]],
    device const float* ksc     [[buffer(4)]],
    device const float* vsc     [[buffer(5)]],
    constant uint& batch        [[buffer(6)]],
    constant uint& heads        [[buffer(7)]],
    constant uint& head_dim     [[buffer(8)]],
    constant uint& q_stride     [[buffer(9)]],
    constant uint& mask_kind    [[buffer(10)]],
    constant uint& seq_k        [[buffer(11)]],
    constant uint& k_stride     [[buffer(12)]],
    constant uint& bhsd         [[buffer(13)]],
    constant uint& window       [[buffer(14)]],
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    device float* scratch       [[buffer(18)]],
    constant uint& packed       [[buffer(19)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tsize [[threads_per_threadgroup]]
) {
    // n_part + mode flags packed into one slot: Metal's arg-table aliases
    // individual set_bytes past index 16, so separate flag slots (20/21/22)
    // clobber each other. Unpack: n_part = low 16b; q_i8/v_i8/blk = bits 16/17/18.
    uint n_part = packed & 0xFFFFu;
    uint q_i8   = (packed >> 16) & 1u;
    uint v_i8   = (packed >> 17) & 1u;
    uint blk    = (packed >> 18) & 1u;
    uint k_i8   = (packed >> 19) & 1u;
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    // {k,v}_i8==0: read K/V straight from the f32 arena (exact) instead of the int8
    // scratch — isolates each operand's quant error. arena_q is the arena base.
    device const float* Vf = (device const float*)((device const char*)arena_q + byte_offs.v);
    device const float* Kf = (device const float*)((device const char*)arena_q + byte_offs.k);
    constexpr uint MAX_DH = 128u;
    constexpr uint SLOT = 2u + MAX_DH;
    uint part = tgid % n_part;
    uint t    = tgid / n_part;
    uint hi   = t % heads;
    uint bi   = t / heads;
    if (bi >= batch) return;
    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;
    uint slot = (bi * heads + hi) * n_part + part;
    uint chunk = (seq_k + n_part - 1u) / n_part;
    uint start = part * chunk;
    uint end   = min(start + chunk, seq_k);
    if (start >= seq_k) {
        if (tid == 0u) {
            scratch[slot * SLOT + 0u] = -1e30f;
            scratch[slot * SLOT + 1u] = 0.0f;
            for (uint d = 0; d < vdh; ++d) scratch[slot * SLOT + 2u + d] = 0.0f;
        }
        return;
    }
    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(head_dim));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint q_offset = seq_k - 1u;
    uint q_base = qkv_q_offset(bi, hi, 0u, heads, 1u, head_dim, q_stride, bhsd);

    // Sub-block layout (blk=1 → 32-elem blocks, one scale each; blk=0 → whole row).
    uint nb = (blk != 0u) ? (head_dim / 32u) : 1u;
    uint bs = (blk != 0u) ? 32u : head_dim;
    uint vnb = (blk != 0u) ? (vdh / 32u) : 1u;

    // Load the query row; quantize to int8 per-block when q_i8 (else f32 Q is kept
    // and dotted against dequantized int8 K — isolates whether int8-Q matters).
    float q_reg[MAX_DH];
    for (uint d = 0; d < head_dim; ++d) q_reg[d] = Q[q_base + d];
    float qs_b[4];
    char qi[MAX_DH];
    if (q_i8 != 0u) {
        for (uint b = 0; b < nb; ++b) {
            float am = 0.0f;
            for (uint j = 0; j < bs; ++j) am = max(am, fabs(q_reg[b * bs + j]));
            qs_b[b] = am * (1.0f / 127.0f);
            float inv = (qs_b[b] > 1e-20f) ? (1.0f / qs_b[b]) : 0.0f;
            for (uint j = 0; j < bs; ++j)
                qi[b * bs + j] = char(clamp(round(q_reg[b * bs + j] * inv), -127.0f, 127.0f));
        }
    }

    // GQA kv head + contiguous int8 row base (matches kv_quant_i8's gid layout).
    uint nkv   = (byte_offs.kv_heads == 0u) ? heads : byte_offs.kv_heads;
    uint group = heads / nkv;
    uint hkv   = (group > 1u) ? (hi / group) : hi;
    uint rb    = (bi * nkv + hkv) * seq_k;

    float m_acc = -1e30f;
    float l_acc = 0.0f;
    float o_acc[MAX_DH];
    for (uint d = 0; d < vdh; ++d) o_acc[d] = 0.0f;

    for (uint ki = start + tid; ki < end; ki += tsize) {
        device const char* kr = i8k + (ulong)(rb + ki) * head_dim;
        ulong kscrow = (ulong)(rb + ki) * nb;
        uint k_base = (k_i8 != 0u)
            ? 0u
            : qkv_kv_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd);
        float s = 0.0f;
        // Per-block score. Fast path (int8 Q & int8 K): integer dot × block scales.
        // Otherwise an f32 accumulate so any exact operand (q_i8/k_i8==0) is used
        // directly — lets the all-exact case validate the kernel vs CPU (~1e-5).
        for (uint b = 0; b < nb; ++b) {
            if (q_i8 != 0u && k_i8 != 0u) {
                int idot = 0;
                for (uint j = 0; j < bs; ++j) idot += int(qi[b * bs + j]) * int(kr[b * bs + j]);
                s += float(idot) * qs_b[b] * ksc[kscrow + b];
            } else {
                float bd = 0.0f;
                for (uint j = 0; j < bs; ++j) {
                    uint d = b * bs + j;
                    float qv = (q_i8 != 0u) ? (float(qi[d]) * qs_b[b]) : q_reg[d];
                    float kv = (k_i8 != 0u) ? (float(kr[d]) * ksc[kscrow + b]) : Kf[k_base + d];
                    bd += qv * kv;
                }
                s += bd;
            }
        }
        s *= scale;
        if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
        if (mask_kind == 1u) {
            if (ki > q_offset) s = -1e9f;
        } else if (mask_kind == 2u) {
            if (M[bi * k_stride + ki] < 0.5f) s = -1e9f;
        } else if (mask_kind == 3u) {
            s += M[(bi * heads + hi) * seq_k + ki];
        } else if (mask_kind == 4u) {
            uint lo = q_offset > window ? q_offset - window : 0u;
            if (ki < lo || ki > q_offset) s = -1e9f;
        }
        if (s <= -1.0e9f) continue;
        float m_new = max(m_acc, s);
        float e_old = exp(m_acc - m_new);
        float e_cur = exp(s - m_new);
        l_acc = e_old * l_acc + e_cur;
        // V: int8 (per-block or per-row scale) from scratch, or exact f32 from arena.
        device const char* vr = i8v + (ulong)(rb + ki) * vdh;
        ulong vscrow = (ulong)(rb + ki) * vnb;
        uint v_base = (v_i8 != 0u)
            ? 0u
            : qkv_v_offset(bi, hi, ki, heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd);
        for (uint d = 0; d < vdh; ++d) {
            float vval;
            if (v_i8 != 0u) {
                uint b = (blk != 0u) ? (d >> 5) : 0u;
                vval = float(vr[d]) * vsc[vscrow + b];
            } else {
                vval = Vf[v_base + d];
            }
            o_acc[d] = e_old * o_acc[d] + e_cur * vval;
        }
        m_acc = m_new;
    }

    float m_g  = simd_max(m_acc);
    float resc = exp(m_acc - m_g);
    float l_g  = simd_sum(l_acc * resc);
    if (tid == 0u) {
        scratch[slot * SLOT + 0u] = m_g;
        scratch[slot * SLOT + 1u] = l_g;
    }
    for (uint d = 0; d < vdh; ++d) {
        float og = simd_sum(o_acc[d] * resc);
        if (tid == 0u) scratch[slot * SLOT + 2u + d] = og;
    }
}"####;

// Flash-attention-2 PREFILL kernel (seq_q>1) supporting head_dim ≤ 128 + GQA.
// Fixes the O(seq²) DRAM bottleneck of the scalar `sdpa_long` at qwen3's
// head_dim=128 (which no existing tiled FA kernel handles: sdpa_fa_f32 caps at
// MAX_DH=32, sdpa_fa2 at 64). Each threadgroup owns Br=8 query rows of one
// (batch, head) and streams the K/V sequence in Bc=16 tiles staged to
// threadgroup memory — so each K/V element is read once per 8-query tile, not
// once per query (≈Br× less DRAM traffic). Online softmax, F32 accumulate.
// Uses the sdpa_long/FA arg layout (buffers 0-17, SdpaOffsets @17 → byte
// offsets + kv_heads for GQA + v_head_dim). tg mem @ Br=8,Bc=16,MAX_DH=128:
// Q 4KB + K 8KB + V 8KB + o 4KB + S 0.5KB ≈ 24.5KB < 32KB. Dispatch 128 threads,
// grid (ceil(seq_q/8), heads, batch).
// Shared skeleton for the flash-attention prefill kernels. The staging, online
// softmax, causal early-exit and emit are identical across variants; only the
// score (Q@Kᵀ) and P@V matmuls differ (scalar FMA vs simdgroup-matrix MMA), and
// the tile sizes (Br/Bc/MAX_DH) are parameters — so both kernels are generated
// from this one template via `sdpa_prefill_fa_variant!` instead of being
// hand-duplicated. Placeholders: __NAME__, __SG_DECL__ (extra sig params),
// __EXTRA_TG__ (extra threadgroup buffers), __BR__/__BC__/__MDH__ (tile dims),
// __SCORE_IMPL__ (fills masked/scaled S_tg), __PV_IMPL__ (updates o_row from P).
const SDPA_PREFILL_FA_SKELETON: &str = r####"kernel void __NAME__(
    device const float* arena_q   [[buffer(0)]],
    device const float* arena_k   [[buffer(1)]],
    device const float* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& seq_q       [[buffer(6)]],
    constant uint& heads       [[buffer(7)]],
    constant uint& head_dim    [[buffer(8)]],
    constant uint& q_stride    [[buffer(9)]],
    constant uint& mask_kind   [[buffer(10)]],
    constant uint& seq_k       [[buffer(11)]],
    constant uint& k_stride    [[buffer(12)]],
    constant uint& bhsd        [[buffer(13)]],
    constant uint& window      [[buffer(14)]],
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint3 tid3  [[thread_position_in_threadgroup]],
    uint3 tsz   [[threads_per_threadgroup]]__SG_DECL__
) {
    uint tid = tid3.x;
    uint tsize = tsz.x;
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const float* K = (device const float*)((device const char*)arena_k + byte_offs.k);
    device const float* V = (device const float*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    device float* OUT     = (device float*)((device char*)arena_o + byte_offs.o);

    constexpr uint Br = __BR__u;
    constexpr uint Bc = __BC__u;
    constexpr uint MAX_DH = __MDH__u;
    threadgroup float Q_tg[Br * MAX_DH];
    threadgroup float K_tg[Bc * MAX_DH];
    threadgroup float V_tg[Bc * MAX_DH];
    threadgroup float S_tg[Br * Bc];__EXTRA_TG__
    threadgroup float m_row[Br];
    threadgroup float l_row[Br];
    threadgroup float o_row[Br * MAX_DH];
    threadgroup float m_new_tg[Br];
    threadgroup float e_old_tg[Br];

    uint q_tile = tgid.x;
    uint hi     = tgid.y;
    uint bi     = tgid.z;
    if (bi >= batch) return;
    uint q_start = q_tile * Br;

    uint vdh = (byte_offs.v_head_dim == 0u) ? head_dim : byte_offs.v_head_dim;
    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(head_dim));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint q_off = seq_k - seq_q;

    for (uint i = tid; i < Br * head_dim; i += tsize) {
        uint qi = i / head_dim, di = i % head_dim;
        uint pos = q_start + qi;
        Q_tg[qi * MAX_DH + di] = (pos < seq_q)
            ? Q[qkv_q_offset(bi, hi, pos, heads, seq_q, head_dim, q_stride, bhsd) + di]
            : 0.0f;
    }
    if (tid < Br) { m_row[tid] = -1e30f; l_row[tid] = 0.0f; }
    for (uint i = tid; i < Br * vdh; i += tsize) o_row[(i / vdh) * MAX_DH + (i % vdh)] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kt_end = seq_k;
    if (mask_kind == 1u) kt_end = min(seq_k, q_off + q_start + Br);

    for (uint kt = 0; kt < kt_end; kt += Bc) {
        for (uint i = tid; i < Bc * head_dim; i += tsize) {
            uint ki = i / head_dim, di = i % head_dim;
            uint pos = kt + ki;
            bool ok = pos < seq_k;
            uint koff = ok ? qkv_kv_offset(bi, hi, pos, heads, byte_offs.kv_heads, seq_k, head_dim, k_stride, bhsd) : 0u;
            K_tg[ki * MAX_DH + di] = ok ? K[koff + di] : 0.0f;
        }
        for (uint i = tid; i < Bc * vdh; i += tsize) {
            uint ki = i / vdh, di = i % vdh;
            uint pos = kt + ki;
            bool ok = pos < seq_k;
            uint voff = ok ? qkv_v_offset(bi, hi, pos, heads, byte_offs.kv_heads, seq_k, vdh, k_stride, bhsd) : 0u;
            V_tg[ki * MAX_DH + di] = ok ? V[voff + di] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

__SCORE_IMPL__

        // Online softmax: (A) running max, (B) P=exp(S-m), (C) row-sum l.
        if (tid < Br) {
            uint qi = tid;
            float m_prev = m_row[qi];
            float m_new = m_prev;
            for (uint ki = 0; ki < Bc; ++ki) m_new = max(m_new, S_tg[qi * Bc + ki]);
            m_new_tg[qi] = m_new;
            e_old_tg[qi] = exp(m_prev - m_new);
            m_row[qi] = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = tid; c < Br * Bc; c += tsize) {
            uint qi = c / Bc;
            S_tg[c] = exp(S_tg[c] - m_new_tg[qi]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < Br) {
            uint qi = tid;
            float lsum = 0.0f;
            for (uint ki = 0; ki < Bc; ++ki) lsum += S_tg[qi * Bc + ki];
            l_row[qi] = e_old_tg[qi] * l_row[qi] + lsum;
        }

__PV_IMPL__
    }

    for (uint i = tid; i < Br * vdh; i += tsize) {
        uint qi = i / vdh, di = i % vdh;
        uint pos = q_start + qi;
        if (pos < seq_q) {
            float l = l_row[qi];
            float o = (l > 0.0f) ? (o_row[qi * MAX_DH + di] / l) : 0.0f;
            OUT[qkv_out_offset(bi, hi, pos, heads, seq_q, vdh, q_stride, bhsd) + di] = o;
        }
    }
}"####;

/// FlashAttention-2-style f32 prefill: 32 query rows per threadgroup (four
/// simdgroups × 8 rows), 32-key tiles, Q and the output accumulator held in
/// simdgroup-matrix registers, QKᵀ and PV on the matrix units, softmax per
/// row with `simd_max` / `simd_sum` (one lane per key), the per-row rescale
/// as a product with a diagonal matrix. `sdpa_prefill_fa` (8 rows, 16 keys,
/// everything through threadgroup memory) re-read K/V once per 8 queries and
/// ran at ~0.2 TFLOPS at head_dim 128; this reads them once per 32 and keeps
/// the arithmetic on the tensor units. Same arguments, masks and layouts.
/// `__D__` is the head dim (Q/K and V alike), a multiple of 8.
const SDPA_PREFILL_FA2_TMPL: &str = r####"kernel void __NAME__(
    device const float* arena_q   [[buffer(0)]],
    device const float* arena_k   [[buffer(1)]],
    device const float* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& seq_q       [[buffer(6)]],
    constant uint& heads       [[buffer(7)]],
    constant uint& head_dim    [[buffer(8)]],
    constant uint& q_stride    [[buffer(9)]],
    constant uint& mask_kind   [[buffer(10)]],
    constant uint& seq_k       [[buffer(11)]],
    constant uint& k_stride    [[buffer(12)]],
    constant uint& bhsd        [[buffer(13)]],
    constant uint& window      [[buffer(14)]],
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint3 tid3  [[thread_position_in_threadgroup]],
    uint sgid   [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint D = __D__u;
    constexpr uint ND = D / 8u;
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint NT = 128u;
    threadgroup float KV_tg[BK * D];   // stages Q, then each K and V tile, then O
    threadgroup float S_tg[BQ * BK];
    threadgroup float G_tg[4u * 64u];  // per-simdgroup 8x8 diagonal
    threadgroup uint live_tg[4];       // per simdgroup: a padding-mask key is live

    uint tid = tid3.x;
    uint q_start = tgid.x * BQ;
    uint hi = tgid.y;
    uint bi = tgid.z;
    if (bi >= batch) return;
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const float* K = (device const float*)((device const char*)arena_k + byte_offs.k);
    device const float* V = (device const float*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    device float* OUT     = (device float*)((device char*)arena_o + byte_offs.o);
    uint nkv = byte_offs.kv_heads;
    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(D));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint q_off = seq_k - seq_q;
    // Row bases and strides, so the tile loops do no per-element index math
    // (`qkv_kv_offset` divides by the GQA group on every call).
    uint q_base = qkv_q_offset(bi, hi, 0u, heads, seq_q, D, q_stride, bhsd);
    uint q_rs = qkv_q_offset(bi, hi, 1u, heads, seq_q, D, q_stride, bhsd) - q_base;
    uint k_base = qkv_kv_offset(bi, hi, 0u, heads, nkv, seq_k, D, k_stride, bhsd);
    uint k_rs = qkv_kv_offset(bi, hi, 1u, heads, nkv, seq_k, D, k_stride, bhsd) - k_base;
    uint v_base = qkv_v_offset(bi, hi, 0u, heads, nkv, seq_k, D, k_stride, bhsd);
    uint v_rs = qkv_v_offset(bi, hi, 1u, heads, nkv, seq_k, D, k_stride, bhsd) - v_base;
    uint o_base = qkv_out_offset(bi, hi, 0u, heads, seq_q, D, q_stride, bhsd);
    uint o_rs = qkv_out_offset(bi, hi, 1u, heads, seq_q, D, q_stride, bhsd) - o_base;
    constexpr uint D4 = D / 4u;
    threadgroup float4* KV4 = (threadgroup float4*)KV_tg;

    for (uint i = tid; i < BQ * D4; i += NT) {
        uint qi = i / D4, d4 = i % D4;
        uint pos = q_start + qi;
        KV4[i] = (pos < seq_q)
            ? *((device const float4*)(Q + q_base + pos * q_rs) + d4)
            : float4(0.0f);
    }
    for (uint i = tid; i < 4u * 64u; i += NT) G_tg[i] = 0.0f;
    // A padding mask (kind 2) is the same for every query row, so a 32-key
    // tile it masks entirely can be skipped by the whole threadgroup. Exact
    // whenever some key is live: once a live key is seen, a masked tile adds
    // exp(-1e9 - m) = 0 with rescale 1, and masked tiles before it are wiped
    // by its rescale exp(-1e9 - s) = 0. A row with no live key keeps the
    // unskipped behaviour.
    bool any_live = false;
    if (mask_kind == 2u) {
        for (uint kp = tid; kp < seq_k; kp += NT) any_live |= M[bi * k_stride + kp] >= 0.5f;
        any_live = simd_any(any_live);
        if (lane == 0u) live_tg[sgid] = any_live ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool skip_masked = mask_kind == 2u && (live_tg[0] | live_tg[1] | live_tg[2] | live_tg[3]) != 0u;

    simdgroup_float8x8 qf[ND];
    simdgroup_float8x8 of[ND];
    for (uint d = 0; d < ND; ++d) {
        simdgroup_load(qf[d], KV_tg + sgid * 8u * D + d * 8u, D);
        of[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m_r[8];
    float l_r[8];
    for (uint r = 0; r < 8u; ++r) { m_r[r] = -1e30f; l_r[r] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kt_end = seq_k;
    if (mask_kind == 1u) kt_end = min(seq_k, q_off + q_start + BQ);
    threadgroup float* Ssg = S_tg + sgid * 8u * BK;
    threadgroup float* Gsg = G_tg + sgid * 64u;

    for (uint kt = 0; kt < kt_end; kt += BK) {
        // Uniform across the threadgroup: every simdgroup reads the same keys.
        if (skip_masked && !simd_any(kt + lane < seq_k && M[bi * k_stride + kt + lane] >= 0.5f)) continue;
        for (uint i = tid; i < BK * D4; i += NT) {
            uint ki = i / D4, d4 = i % D4;
            uint pos = kt + ki;
            KV4[i] = (pos < seq_k)
                ? *((device const float4*)(K + k_base + pos * k_rs) + d4)
                : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint n = 0; n < BK / 8u; ++n) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d = 0; d < ND; ++d) {
                simdgroup_float8x8 kb;
                simdgroup_load(kb, KV_tg + n * 8u * D + d * 8u, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, qf[d], kb, acc);
            }
            simdgroup_store(acc, Ssg + n * 8u, BK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < BK * D4; i += NT) {
            uint ki = i / D4, d4 = i % D4;
            uint pos = kt + ki;
            KV4[i] = (pos < seq_k)
                ? *((device const float4*)(V + v_base + pos * v_rs) + d4)
                : float4(0.0f);
        }
        uint kpos = kt + lane;
        for (uint r = 0; r < 8u; ++r) {
            uint qpos = q_start + sgid * 8u + r;
            float s = Ssg[r * BK + lane] * scale;
            if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
            if (!(qpos < seq_q && kpos < seq_k)) { s = -1e9f; }
            else if (mask_kind == 1u) { if (kpos > q_off + qpos) s = -1e9f; }
            else if (mask_kind == 2u) { if (M[bi * k_stride + kpos] < 0.5f) s = -1e9f; }
            else if (mask_kind == 3u) { s += M[((bi * heads + hi) * seq_q + qpos) * seq_k + kpos]; }
            else if (mask_kind == 4u) { uint hp = q_off + qpos; uint lo = hp > window ? hp - window : 0u; if (kpos < lo || kpos > hp) s = -1e9f; }
            float m_new = max(m_r[r], simd_max(s));
            float p = exp(s - m_new);
            float alpha = exp(m_r[r] - m_new);
            l_r[r] = l_r[r] * alpha + simd_sum(p);
            m_r[r] = m_new;
            Ssg[r * BK + lane] = p;
            if (lane == 0u) Gsg[r * 9u] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 g;
        simdgroup_load(g, Gsg, 8u);
        for (uint d = 0; d < ND; ++d) {
            simdgroup_float8x8 t;
            simdgroup_multiply(t, g, of[d]);
            of[d] = t;
        }
        for (uint kk = 0; kk < BK / 8u; ++kk) {
            simdgroup_float8x8 pa;
            simdgroup_load(pa, Ssg + kk * 8u, BK);
            for (uint d = 0; d < ND; ++d) {
                simdgroup_float8x8 vb;
                simdgroup_load(vb, KV_tg + kk * 8u * D + d * 8u, D);
                simdgroup_multiply_accumulate(of[d], pa, vb, of[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        for (uint r = 0; r < 8u; ++r) Gsg[r * 9u] = (l_r[r] > 0.0f) ? (1.0f / l_r[r]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 g;
    simdgroup_load(g, Gsg, 8u);
    for (uint d = 0; d < ND; ++d) {
        simdgroup_float8x8 t;
        simdgroup_multiply(t, g, of[d]);
        simdgroup_store(t, KV_tg + sgid * 8u * D + d * 8u, D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < BQ * D4; i += NT) {
        uint qi = i / D4, d4 = i % D4;
        uint pos = q_start + qi;
        if (pos < seq_q) *((device float4*)(OUT + o_base + pos * o_rs) + d4) = KV4[i];
    }
}"####;

/// `sdpa_prefill_fa2` at head_dim 128 with Q and O moved between device
/// memory and simdgroup-matrix registers directly (a lane holds row `fm`,
/// columns `fn` and `fn + 1` of each 8x8 fragment), so threadgroup memory
/// holds only the K/V tile and the scores, and `__SG__` simdgroups of 8 query
/// rows share each staged tile; the QKᵀ key blocks run as four independent
/// accumulator chains and the online rescale is elementwise. FA2 at head_dim
/// 128 holds 64 fragment registers per lane and ran at ~0.3 TFLOPS; this
/// runs 2-2.8x faster (`metal_prefill_fa2_parity`). At head_dim 64 FA2 is
/// faster. Same arguments, masks and layouts as FA2; the grid is `8 · SG`
/// rows and `32 · SG` threads per threadgroup.
const SDPA_PREFILL_FA2W_TMPL: &str = r####"kernel void __NAME__(
    device const float* arena_q   [[buffer(0)]],
    device const float* arena_k   [[buffer(1)]],
    device const float* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& seq_q       [[buffer(6)]],
    constant uint& heads       [[buffer(7)]],
    constant uint& head_dim    [[buffer(8)]],
    constant uint& q_stride    [[buffer(9)]],
    constant uint& mask_kind   [[buffer(10)]],
    constant uint& seq_k       [[buffer(11)]],
    constant uint& k_stride    [[buffer(12)]],
    constant uint& bhsd        [[buffer(13)]],
    constant uint& window      [[buffer(14)]],
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint3 tid3  [[thread_position_in_threadgroup]],
    uint sgid   [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint D = __D__u;
    constexpr uint ND = D / 8u;
    constexpr uint SG = __SG__u;       // simdgroups, 8 query rows each
    constexpr uint BQ = 8u * SG;
    constexpr uint BK = 32u;
    constexpr uint NT = 32u * SG;
    threadgroup float KV_tg[BK * D];   // each K tile, then each V tile
    threadgroup float S_tg[BQ * BK];
    threadgroup uint live_tg[SG];

    uint tid = tid3.x;
    uint q_start = tgid.x * BQ;
    uint hi = tgid.y;
    uint bi = tgid.z;
    if (bi >= batch) return;
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const float* K = (device const float*)((device const char*)arena_k + byte_offs.k);
    device const float* V = (device const float*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    device float* OUT     = (device float*)((device char*)arena_o + byte_offs.o);
    uint nkv = byte_offs.kv_heads;
    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(D));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    uint q_off = seq_k - seq_q;
    // Row bases and strides, so the tile loops do no per-element index math
    // (`qkv_kv_offset` divides by the GQA group on every call).
    uint q_base = qkv_q_offset(bi, hi, 0u, heads, seq_q, D, q_stride, bhsd);
    uint q_rs = qkv_q_offset(bi, hi, 1u, heads, seq_q, D, q_stride, bhsd) - q_base;
    uint k_base = qkv_kv_offset(bi, hi, 0u, heads, nkv, seq_k, D, k_stride, bhsd);
    uint k_rs = qkv_kv_offset(bi, hi, 1u, heads, nkv, seq_k, D, k_stride, bhsd) - k_base;
    uint v_base = qkv_v_offset(bi, hi, 0u, heads, nkv, seq_k, D, k_stride, bhsd);
    uint v_rs = qkv_v_offset(bi, hi, 1u, heads, nkv, seq_k, D, k_stride, bhsd) - v_base;
    uint o_base = qkv_out_offset(bi, hi, 0u, heads, seq_q, D, q_stride, bhsd);
    uint o_rs = qkv_out_offset(bi, hi, 1u, heads, seq_q, D, q_stride, bhsd) - o_base;
    constexpr uint D4 = D / 4u;
    threadgroup float4* KV4 = (threadgroup float4*)KV_tg;

    // A lane holds row fm, columns fn and fn + 1 of each 8x8 fragment.
    uint qid = lane / 4u;
    uint fm = (qid & 4u) + ((lane / 2u) % 4u);
    uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    uint my_q = q_start + sgid * 8u + fm;
    bool my_qok = my_q < seq_q;
    simdgroup_float8x8 qf[ND];
    simdgroup_float8x8 of[ND];
    for (uint d = 0; d < ND; ++d) {
        float2 x = my_qok ? *((device const float2*)(Q + q_base + my_q * q_rs + d * 8u + fn)) : float2(0.0f);
        qf[d].thread_elements()[0] = x.x;
        qf[d].thread_elements()[1] = x.y;
        of[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m_r[8];
    float l_r[8];
    for (uint r = 0; r < 8u; ++r) { m_r[r] = -1e30f; l_r[r] = 0.0f; }
    // Padding-mask tiles masked entirely are skipped when any key is live
    // (exact; see `sdpa_prefill_fa2`).
    bool any_live = false;
    if (mask_kind == 2u) {
        for (uint kp = tid; kp < seq_k; kp += NT) any_live |= M[bi * k_stride + kp] >= 0.5f;
        any_live = simd_any(any_live);
        if (lane == 0u) live_tg[sgid] = any_live ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool skip_masked = false;
    if (mask_kind == 2u) {
        for (uint g = 0; g < SG; ++g) skip_masked |= live_tg[g] != 0u;
    }

    uint kt_end = seq_k;
    if (mask_kind == 1u) kt_end = min(seq_k, q_off + q_start + BQ);
    threadgroup float* Ssg = S_tg + sgid * 8u * BK;

    for (uint kt = 0; kt < kt_end; kt += BK) {
        // Uniform across the threadgroup: every simdgroup reads the same keys.
        if (skip_masked && !simd_any(kt + lane < seq_k && M[bi * k_stride + kt + lane] >= 0.5f)) continue;
        for (uint i = tid; i < BK * D4; i += NT) {
            uint ki = i / D4, d4 = i % D4;
            uint pos = kt + ki;
            KV4[i] = (pos < seq_k)
                ? *((device const float4*)(K + k_base + pos * k_rs) + d4)
                : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Four independent accumulator chains (one per key block).
        simdgroup_float8x8 acc[BK / 8u];
        for (uint n = 0; n < BK / 8u; ++n) acc[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0; d < ND; ++d) {
            for (uint n = 0; n < BK / 8u; ++n) {
                simdgroup_float8x8 kb;
                simdgroup_load(kb, KV_tg + n * 8u * D + d * 8u, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[n], qf[d], kb, acc[n]);
            }
        }
        for (uint n = 0; n < BK / 8u; ++n) simdgroup_store(acc[n], Ssg + n * 8u, BK);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < BK * D4; i += NT) {
            uint ki = i / D4, d4 = i % D4;
            uint pos = kt + ki;
            KV4[i] = (pos < seq_k)
                ? *((device const float4*)(V + v_base + pos * v_rs) + d4)
                : float4(0.0f);
        }
        uint kpos = kt + lane;
        float my_alpha = 1.0f;
        for (uint r = 0; r < 8u; ++r) {
            uint qpos = q_start + sgid * 8u + r;
            float s = Ssg[r * BK + lane] * scale;
            if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
            if (!(qpos < seq_q && kpos < seq_k)) { s = -1e9f; }
            else if (mask_kind == 1u) { if (kpos > q_off + qpos) s = -1e9f; }
            else if (mask_kind == 2u) { if (M[bi * k_stride + kpos] < 0.5f) s = -1e9f; }
            else if (mask_kind == 3u) { s += M[((bi * heads + hi) * seq_q + qpos) * seq_k + kpos]; }
            else if (mask_kind == 4u) { uint hp = q_off + qpos; uint lo = hp > window ? hp - window : 0u; if (kpos < lo || kpos > hp) s = -1e9f; }
            float m_new = max(m_r[r], simd_max(s));
            float p = exp(s - m_new);
            float alpha = exp(m_r[r] - m_new);
            l_r[r] = l_r[r] * alpha + simd_sum(p);
            m_r[r] = m_new;
            Ssg[r * BK + lane] = p;
            if (r == fm) my_alpha = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Online rescale, elementwise: this lane's elements are all row fm.
        for (uint d = 0; d < ND; ++d) {
            of[d].thread_elements()[0] *= my_alpha;
            of[d].thread_elements()[1] *= my_alpha;
        }
        for (uint kk = 0; kk < BK / 8u; ++kk) {
            simdgroup_float8x8 pa;
            simdgroup_load(pa, Ssg + kk * 8u, BK);
            for (uint d = 0; d < ND; ++d) {
                simdgroup_float8x8 vb;
                simdgroup_load(vb, KV_tg + kk * 8u * D + d * 8u, D);
                simdgroup_multiply_accumulate(of[d], pa, vb, of[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float my_l = 0.0f;
    for (uint r = 0; r < 8u; ++r) if (r == fm) my_l = l_r[r];
    if (my_qok) {
        float inv = (my_l > 0.0f) ? (1.0f / my_l) : 0.0f;
        for (uint d = 0; d < ND; ++d) {
            float2 o = float2(of[d].thread_elements()[0], of[d].thread_elements()[1]) * inv;
            *((device float2*)(OUT + o_base + my_q * o_rs + d * 8u + fn)) = o;
        }
    }
}"####;

/// The head_dim 64, 80, 96 and 128 f32 prefill attention (`sdpa_prefill_fa2m`), laid
/// out as MLX's f32 steel attention is on this class of GPU: 4 simdgroups of 8
/// query rows, Q staged once in threadgroup memory, 16-key tiles, and the
/// scores, softmax and probabilities held in registers and fed to the PV
/// multiply as the A operand. Every lane loads its own fragment elements (row
/// `fm`, columns `fn`, `fn + 1`) from padded rows, and the loops over
/// fragments are fully unrolled; without the unrolling the same kernel ran
/// 1.5x slower than `sdpa_prefill_fa2w`, with it 1.4-1.5x faster
/// (`metal_prefill_fa2_parity`). K is stored row-major like V (the transposed
/// store was slower), full tiles load through per-thread pointers with no
/// bounds checks, and full tiles that need no mask (no mask, every key live
/// under a padding mask, or below the causal diagonal) skip the per-score
/// checks; with those, 30 ms became 19-20 ms at 2x24 heads of 1664 tokens,
/// against 15-16 ms for MLX's kernel on the same buffers, and head_dim 64 runs
/// 1.5-1.7x FA2 (`examples/prefill_attention_bench.rs`). Same arguments,
/// masks and layouts as FA2, with one difference: keys past `seq_k` get
/// weight 0 rather than the masked score, so a row with every key masked
/// averages V over the `seq_k` keys, as the CPU backend does, not over the
/// padded tile. The grid is 32 rows and 128 threads per threadgroup. At
/// head_dim 80 and 96 a row is not a whole number of per-thread float4 loads,
/// so full tiles load as a flat float4 index; these head dims had run on the
/// 8-row `sdpa_prefill_fa`, 18-40x slower.
const SDPA_PREFILL_FA2M_TMPL: &str = r####"[[max_total_threads_per_threadgroup(128)]]
kernel void __NAME__(
    device const float* arena_q   [[buffer(0)]],
    device const float* arena_k   [[buffer(1)]],
    device const float* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& seq_q       [[buffer(6)]],
    constant uint& heads       [[buffer(7)]],
    constant uint& head_dim    [[buffer(8)]],
    constant uint& q_stride    [[buffer(9)]],
    constant uint& mask_kind_arg [[buffer(10)]],
    constant uint& seq_k       [[buffer(11)]],
    constant uint& k_stride    [[buffer(12)]],
    constant uint& bhsd        [[buffer(13)]],
    constant uint& window      [[buffer(14)]],
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint3 tid3  [[thread_position_in_threadgroup]],
    uint sgid   [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint D = __D__u;
    constexpr uint ND = D / 8u;
    constexpr uint D4 = D / 4u;
    constexpr uint SG = 4u;            // simdgroups, 8 query rows each
    constexpr uint BQ = 8u * SG;
    constexpr uint BK = 16u;
    constexpr uint NT = 32u * SG;
    constexpr uint LDQ = D + 4u;       // padded row strides
    constexpr uint LDV = D + 4u;
    // Rows per load pass (each thread moves one float4 per row) and passes,
    // when a row's float4s divide the threads (head_dim 64, 128); otherwise
    // (80, 96) full tiles load NL float4s per thread at stride NT.
    constexpr bool ROWWISE = NT % D4 == 0u;
    constexpr uint RS = ROWWISE ? NT / D4 : 1u;
    constexpr uint LR = ROWWISE ? BK / RS : 1u;
    constexpr uint NL = (BK * D4 + NT - 1u) / NT;
    threadgroup float Q_tg[BQ * LDQ];
    threadgroup float KV_tg[BK * LDV]; // the K tile [BK][LDV], then the V tile
    threadgroup uint live_tg[SG];

    uint tid = tid3.x;
    uint q_start = tgid.x * BQ;
    uint hi = tgid.y;
    uint bi = tgid.z;
    if (bi >= batch) return;
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const float* K = (device const float*)((device const char*)arena_k + byte_offs.k);
    device const float* V = (device const float*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    device float* OUT     = (device float*)((device char*)arena_o + byte_offs.o);
    uint nkv = byte_offs.kv_heads;
    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(D));
__MASK_DECL__
    uint q_off = seq_k - seq_q;
    // Row bases and strides, so the tile loops do no per-element index math
    // (`qkv_kv_offset` divides by the GQA group on every call).
    uint q_base = qkv_q_offset(bi, hi, 0u, heads, seq_q, D, q_stride, bhsd);
    uint q_rs = qkv_q_offset(bi, hi, 1u, heads, seq_q, D, q_stride, bhsd) - q_base;
    uint k_base = qkv_kv_offset(bi, hi, 0u, heads, nkv, seq_k, D, k_stride, bhsd);
    uint k_rs = qkv_kv_offset(bi, hi, 1u, heads, nkv, seq_k, D, k_stride, bhsd) - k_base;
    uint v_base = qkv_v_offset(bi, hi, 0u, heads, nkv, seq_k, D, k_stride, bhsd);
    uint v_rs = qkv_v_offset(bi, hi, 1u, heads, nkv, seq_k, D, k_stride, bhsd) - v_base;
    uint o_base = qkv_out_offset(bi, hi, 0u, heads, seq_q, D, q_stride, bhsd);
    uint o_rs = qkv_out_offset(bi, hi, 1u, heads, seq_q, D, q_stride, bhsd) - o_base;

    // A lane holds row fm, columns fn and fn + 1 of each 8x8 fragment; the
    // lanes of a row differ in lane bits 0 and 3.
    uint qid = lane / 4u;
    uint fm = (qid & 4u) + ((lane / 2u) % 4u);
    uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    uint my_q = q_start + sgid * 8u + fm;
    bool my_qok = my_q < seq_q;

    for (uint i = tid; i < BQ * D4; i += NT) {
        uint qi = i / D4, d4 = i % D4;
        uint pos = q_start + qi;
        *((threadgroup float4*)(Q_tg + qi * LDQ) + d4) = (pos < seq_q)
            ? *((device const float4*)(Q + q_base + pos * q_rs) + d4)
            : float4(0.0f);
    }
    simdgroup_float8x8 of[ND];
    for (uint d = 0; d < ND; ++d) of[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_run = -1e30f;
    float l_run = 0.0f;
    bool any_live = false;
    if (mask_kind == 2u) {
        for (uint kp = tid; kp < seq_k; kp += NT) any_live |= M[bi * k_stride + kp] >= 0.5f;
        any_live = simd_any(any_live);
        if (lane == 0u) live_tg[sgid] = any_live ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool skip_masked = false;
    if (mask_kind == 2u) {
        for (uint g = 0; g < SG; ++g) skip_masked |= live_tg[g] != 0u;
    }
    uint kt_end = seq_k;
    if (mask_kind == 1u) kt_end = min(seq_k, q_off + q_start + BQ);
    threadgroup const float* Qrow = Q_tg + (sgid * 8u + fm) * LDQ + fn;
    uint qpos = q_start + sgid * 8u + fm;
    // Full tiles load with no bounds checks through per-thread pointers.
    uint k_rs4 = k_rs / 4u, v_rs4 = v_rs / 4u;
    device const float4* Kp = (device const float4*)(K + k_base + (tid / D4) * k_rs) + tid % D4;
    device const float4* Vp = (device const float4*)(V + v_base + (tid / D4) * v_rs) + tid % D4;
    threadgroup float4* KVd = (threadgroup float4*)(KV_tg + (tid / D4) * LDV) + tid % D4;

    for (uint kt = 0; kt < kt_end; kt += BK) {
        bool full = kt + BK <= seq_k;
        // Padding mask: skip a tile with no live key; a tile whose keys are
        // all live needs no per-score mask check.
        bool all_live = false;
        if (mask_kind == 2u) {
            bool live = lane < BK && kt + lane < seq_k && M[bi * k_stride + kt + lane] >= 0.5f;
            if (skip_masked && !simd_any(live)) continue;
            all_live = simd_all(lane >= BK || live);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (full && ROWWISE) {
            device const float4* src = Kp + kt * k_rs4;
            float4 x[LR];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < LR; ++r) x[r] = src[r * RS * k_rs4];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < LR; ++r) KVd[r * RS * (LDV / 4u)] = x[r];
        } else if (full) {
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < NL; ++r) {
                uint i = tid + r * NT;
                if (BK * D4 % NT == 0u || i < BK * D4) {
                    uint ki = i / D4, d4 = i % D4;
                    *((threadgroup float4*)(KV_tg + ki * LDV) + d4) =
                        *((device const float4*)(K + k_base + (kt + ki) * k_rs) + d4);
                }
            }
        } else {
            for (uint i = tid; i < BK * D4; i += NT) {
                uint ki = i / D4, d4 = i % D4;
                uint pos = kt + ki;
                *((threadgroup float4*)(KV_tg + ki * LDV) + d4) = (pos < seq_k)
                    ? *((device const float4*)(K + k_base + pos * k_rs) + d4) : float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 sf[BK / 8u];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < BK / 8u; ++j) sf[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        _Pragma("clang loop unroll(full)")
        for (uint d = 0; d < ND; ++d) {
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_float8x8 qa;
            float2 qx = *(threadgroup const float2*)(Qrow + d * 8u);
            qa.thread_elements()[0] = qx.x;
            qa.thread_elements()[1] = qx.y;
            // B(d, k) = K[k][d]: row fm of the fragment is head dim d * 8 + fm.
            threadgroup const float* kr = KV_tg + fn * LDV + d * 8u + fm;
            simdgroup_float8x8 kb[BK / 8u];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < BK / 8u; ++j) {
                kb[j].thread_elements()[0] = kr[j * 8u * LDV];
                kb[j].thread_elements()[1] = kr[j * 8u * LDV + LDV];
            }
            simdgroup_barrier(mem_flags::mem_none);
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < BK / 8u; ++j) simdgroup_multiply_accumulate(sf[j], qa, kb[j], sf[j]);
        }
        // Scores in registers, in log2 units for exp2: scale, softcap, masks.
        // Masked scores become -1e9 and keys past seq_k -1e30, so those get
        // weight 0 even in a row whose every key is masked. A full tile with
        // no mask, all keys live, or wholly below the causal diagonal skips
        // the checks (the branch is uniform across the threadgroup).
        float sv[2u * (BK / 8u)];
        float mx = -1e30f;
        bool plain = full && q_start + BQ <= seq_q
            && (mask_kind == 0u || all_live
                || (mask_kind == 1u && kt + BK <= q_off + q_start + 1u));
        if (plain) {
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < BK / 8u; ++j) {
                _Pragma("clang loop unroll(full)")
                for (uint e = 0; e < 2u; ++e) {
                    float s = sf[j].thread_elements()[e] * scale;
                    if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
                    s *= M_LOG2E_F;
                    sv[2u * j + e] = s;
                    mx = max(mx, s);
                }
            }
        } else {
            for (uint j = 0; j < BK / 8u; ++j) {
                for (uint e = 0; e < 2u; ++e) {
                    uint kpos = kt + j * 8u + fn + e;
                    float s = sf[j].thread_elements()[e] * scale;
                    if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
                    if (!(qpos < seq_q)) { s = -1e9f; }
                    else if (mask_kind == 1u) { if (kpos > q_off + qpos) s = -1e9f; }
                    else if (mask_kind == 2u) { if (kpos < seq_k && M[bi * k_stride + kpos] < 0.5f) s = -1e9f; }
                    else if (mask_kind == 3u) { if (kpos < seq_k) s += M[((bi * heads + hi) * seq_q + qpos) * seq_k + kpos]; }
                    else if (mask_kind == 4u) { uint hp = q_off + qpos; uint lo = hp > window ? hp - window : 0u; if (kpos < lo || kpos > hp) s = -1e9f; }
                    s = (kpos < seq_k) ? s * M_LOG2E_F : -1e30f;
                    sv[2u * j + e] = s;
                    mx = max(mx, s);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (full && ROWWISE) {
            device const float4* src = Vp + kt * v_rs4;
            float4 x[LR];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < LR; ++r) x[r] = src[r * RS * v_rs4];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < LR; ++r) KVd[r * RS * (LDV / 4u)] = x[r];
        } else if (full) {
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < NL; ++r) {
                uint i = tid + r * NT;
                if (BK * D4 % NT == 0u || i < BK * D4) {
                    uint ki = i / D4, d4 = i % D4;
                    *((threadgroup float4*)(KV_tg + ki * LDV) + d4) =
                        *((device const float4*)(V + v_base + (kt + ki) * v_rs) + d4);
                }
            }
        } else {
            for (uint i = tid; i < BK * D4; i += NT) {
                uint ki = i / D4, d4 = i % D4;
                uint pos = kt + ki;
                *((threadgroup float4*)(KV_tg + ki * LDV) + d4) = (pos < seq_k)
                    ? *((device const float4*)(V + v_base + pos * v_rs) + d4) : float4(0.0f);
            }
        }
        mx = max(mx, simd_shuffle_xor(mx, 1u));
        mx = max(mx, simd_shuffle_xor(mx, 8u));
        float m_new = max(m_run, mx);
        float alpha = exp2(m_run - m_new);
        float ps = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < BK / 8u; ++j) {
            _Pragma("clang loop unroll(full)")
            for (uint e = 0; e < 2u; ++e) {
                float p = exp2(sv[2u * j + e] - m_new);
                sf[j].thread_elements()[e] = p;
                ps += p;
            }
        }
        ps += simd_shuffle_xor(ps, 1u);
        ps += simd_shuffle_xor(ps, 8u);
        l_run = l_run * alpha + ps;
        m_run = m_new;
        _Pragma("clang loop unroll(full)")
        for (uint d = 0; d < ND; ++d) {
            of[d].thread_elements()[0] *= alpha;
            of[d].thread_elements()[1] *= alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint d = 0; d < ND; ++d) {
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < BK / 8u; ++j) {
                threadgroup const float* vr = KV_tg + (j * 8u + fm) * LDV + d * 8u + fn;
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_float8x8 vb;
                float2 vx = *(threadgroup const float2*)vr;
                vb.thread_elements()[0] = vx.x;
                vb.thread_elements()[1] = vx.y;
                simdgroup_barrier(mem_flags::mem_none);
                simdgroup_multiply_accumulate(of[d], sf[j], vb, of[d]);
            }
        }
    }

    if (my_qok) {
        float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        for (uint d = 0; d < ND; ++d) {
            float2 o = float2(of[d].thread_elements()[0], of[d].thread_elements()[1]) * inv;
            *((device float2*)(OUT + o_base + my_q * o_rs + d * 8u + fn)) = o;
        }
    }
}"####;

/// Every `sdpa_prefill_fa2m` instance: per head dim (64, 80, 96, 128), the
/// general kernel, which reads the mask kind and softcap at run time, and
/// kernels for no mask, causal and padding masks without a softcap
/// (`_m0`, `_m1`, `_m2`), whose other mask paths compile away. At head_dim 128
/// that takes the GPU code from 14 KB to 7 KB for no mask and runs 4-20%
/// faster (largest under the padding mask: 125 against 141 ms at 4680 x 20280
/// tokens); MLX builds one pipeline per mask setting the same way (function
/// constants).
fn fa2m_kernels() -> String {
    let general = "    uint mask_kind = mask_kind_arg;\n    \
                   float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;";
    let mut out = String::new();
    for d in FA2M_HEAD_DIMS {
        for (suffix, decl) in [
            ("", general.to_string()),
            ("_m0", fa2m_fixed_mask(0)),
            ("_m1", fa2m_fixed_mask(1)),
            ("_m2", fa2m_fixed_mask(2)),
        ] {
            out += &SDPA_PREFILL_FA2M_TMPL
                .replace("__NAME__", &format!("sdpa_prefill_fa2m_d{d}{suffix}"))
                .replace("__D__", &d.to_string())
                .replace("__MASK_DECL__", &decl);
            out.push('\n');
        }
    }
    out
}

fn fa2m_fixed_mask(kind: u32) -> String {
    format!(
        "    (void)mask_kind_arg;\n    constexpr uint mask_kind = {kind}u;\n    \
         constexpr float softcap_inv = 0.0f;"
    )
}

/// Head dims with `sdpa_prefill_fa2m` instances; `Kernels::sdpa_prefill_fa2m`
/// is indexed by position here, then by mask setting (general, no mask,
/// causal, padding).
pub(crate) const FA2M_HEAD_DIMS: [u32; 4] = [64, 80, 96, 128];

/// `sdpa_prefill_fa2_d64` with K and V in separate threadgroup tiles loaded
/// together, so a 32-key step needs two threadgroup barriers instead of four
/// (the score scratch is per simdgroup, so the softmax needs only a
/// simdgroup barrier). Q is pre-scaled by `scale * log2(e)` and the softmax
/// uses `exp2`. The key-padding mask is read once per key, not once per row.
/// Same arguments, masks and layouts as the FA2 kernel; head_dim 64 only
/// (two 64-wide f32 tiles fill the threadgroup memory budget).
/// `__BQ__` query rows per threadgroup (`__BQ__ / 8` simdgroups): 64 halves
/// the K/V traffic, since every threadgroup streams its head's whole K and V.
const SDPA_PREFILL_FA3_D64_TMPL: &str = r####"kernel void __NAME__(
    device const float* arena_q   [[buffer(0)]],
    device const float* arena_k   [[buffer(1)]],
    device const float* arena_v   [[buffer(2)]],
    device const float* arena_m   [[buffer(3)]],
    device float*       arena_o   [[buffer(4)]],
    constant uint& batch       [[buffer(5)]],
    constant uint& seq_q       [[buffer(6)]],
    constant uint& heads       [[buffer(7)]],
    constant uint& head_dim    [[buffer(8)]],
    constant uint& q_stride    [[buffer(9)]],
    constant uint& mask_kind   [[buffer(10)]],
    constant uint& seq_k       [[buffer(11)]],
    constant uint& k_stride    [[buffer(12)]],
    constant uint& bhsd        [[buffer(13)]],
    constant uint& window      [[buffer(14)]],
    constant float& score_scale  [[buffer(15)]],
    constant float& attn_softcap [[buffer(16)]],
    constant SdpaOffsets& byte_offs [[buffer(17)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint3 tid3  [[thread_position_in_threadgroup]],
    uint sgid   [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint D = 64u;
    constexpr uint ND = D / 8u;
    constexpr uint BQ = __BQ__u;
    constexpr uint BK = 32u;
    constexpr uint NSG = BQ / 8u;
    constexpr uint NT = NSG * 32u;
    constexpr uint D4 = D / 4u;
    constexpr float LOG2E = 1.4426950408889634f;
    // K tile then V tile; the whole array also stages Q first and O last
    // (BQ * D <= 2 * BK * D).
    threadgroup float KV_tg[2u * BK * D];
    threadgroup float S_tg[BQ * BK];
    threadgroup float G_tg[NSG * 64u];  // per-simdgroup 8x8 diagonal
    threadgroup float* K_tg = KV_tg;
    threadgroup float* V_tg = KV_tg + BK * D;

    uint tid = tid3.x;
    uint q_start = tgid.x * BQ;
    uint hi = tgid.y;
    uint bi = tgid.z;
    if (bi >= batch) return;
    device const float* Q = (device const float*)((device const char*)arena_q + byte_offs.q);
    device const float* K = (device const float*)((device const char*)arena_k + byte_offs.k);
    device const float* V = (device const float*)((device const char*)arena_v + byte_offs.v);
    device const float* M = (device const float*)((device const char*)arena_m + byte_offs.m);
    device float* OUT     = (device float*)((device char*)arena_o + byte_offs.o);
    uint nkv = byte_offs.kv_heads;
    float scale = (score_scale > 0.0f) ? score_scale : rsqrt(float(D));
    float softcap_inv = (attn_softcap > 0.0f) ? (1.0f / attn_softcap) : 0.0f;
    // Scores come out of the QK product in log2 units.
    float qscale = scale * LOG2E;
    uint q_off = seq_k - seq_q;
    uint q_base = qkv_q_offset(bi, hi, 0u, heads, seq_q, D, q_stride, bhsd);
    uint q_rs = qkv_q_offset(bi, hi, 1u, heads, seq_q, D, q_stride, bhsd) - q_base;
    uint k_base = qkv_kv_offset(bi, hi, 0u, heads, nkv, seq_k, D, k_stride, bhsd);
    uint k_rs = qkv_kv_offset(bi, hi, 1u, heads, nkv, seq_k, D, k_stride, bhsd) - k_base;
    uint v_base = qkv_v_offset(bi, hi, 0u, heads, nkv, seq_k, D, k_stride, bhsd);
    uint v_rs = qkv_v_offset(bi, hi, 1u, heads, nkv, seq_k, D, k_stride, bhsd) - v_base;
    uint o_base = qkv_out_offset(bi, hi, 0u, heads, seq_q, D, q_stride, bhsd);
    uint o_rs = qkv_out_offset(bi, hi, 1u, heads, seq_q, D, q_stride, bhsd) - o_base;
    threadgroup float4* K4 = (threadgroup float4*)K_tg;
    threadgroup float4* V4 = (threadgroup float4*)V_tg;
    threadgroup float4* KV4 = (threadgroup float4*)KV_tg;

    for (uint i = tid; i < BQ * D4; i += NT) {
        uint qi = i / D4, d4 = i % D4;
        uint pos = q_start + qi;
        KV4[i] = (pos < seq_q)
            ? *((device const float4*)(Q + q_base + pos * q_rs) + d4) * qscale
            : float4(0.0f);
    }
    for (uint i = tid; i < NSG * 64u; i += NT) G_tg[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 qf[ND];
    simdgroup_float8x8 of[ND];
    for (uint d = 0; d < ND; ++d) {
        simdgroup_load(qf[d], KV_tg + sgid * 8u * D + d * 8u, D);
        of[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m_r[8];
    float l_r[8];
    for (uint r = 0; r < 8u; ++r) { m_r[r] = -1e30f; l_r[r] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kt_end = seq_k;
    if (mask_kind == 1u) kt_end = min(seq_k, q_off + q_start + BQ);
    threadgroup float* Ssg = S_tg + sgid * 8u * BK;
    threadgroup float* Gsg = G_tg + sgid * 64u;
    uint q_row0 = q_start + sgid * 8u;

    for (uint kt = 0; kt < kt_end; kt += BK) {
        for (uint i = tid; i < BK * D4; i += NT) {
            uint ki = i / D4, d4 = i % D4;
            uint pos = kt + ki;
            bool in = pos < seq_k;
            K4[i] = in ? *((device const float4*)(K + k_base + pos * k_rs) + d4) : float4(0.0f);
            V4[i] = in ? *((device const float4*)(V + v_base + pos * v_rs) + d4) : float4(0.0f);
        }
        // This lane's key: one validity test for all eight rows.
        uint kpos = kt + lane;
        bool key_ok = kpos < seq_k;
        if (key_ok && mask_kind == 2u) key_ok = M[bi * k_stride + kpos] >= 0.5f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint n = 0; n < BK / 8u; ++n) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d = 0; d < ND; ++d) {
                simdgroup_float8x8 kb;
                simdgroup_load(kb, K_tg + n * 8u * D + d * 8u, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, qf[d], kb, acc);
            }
            simdgroup_store(acc, Ssg + n * 8u, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0; r < 8u; ++r) {
            uint qpos = q_row0 + r;
            float s = Ssg[r * BK + lane];
            if (softcap_inv > 0.0f) s = precise::tanh(s * (softcap_inv / LOG2E)) * (attn_softcap * LOG2E);
            bool ok = key_ok && qpos < seq_q;
            if (ok) {
                if (mask_kind == 1u) { if (kpos > q_off + qpos) ok = false; }
                else if (mask_kind == 3u) { s += M[((bi * heads + hi) * seq_q + qpos) * seq_k + kpos] * LOG2E; }
                else if (mask_kind == 4u) { uint hp = q_off + qpos; uint lo = hp > window ? hp - window : 0u; if (kpos < lo || kpos > hp) ok = false; }
            }
            if (!ok) s = -1e9f;
            float m_new = max(m_r[r], simd_max(s));
            float p = exp2(s - m_new);
            float alpha = exp2(m_r[r] - m_new);
            l_r[r] = l_r[r] * alpha + simd_sum(p);
            m_r[r] = m_new;
            Ssg[r * BK + lane] = p;
            if (lane == 0u) Gsg[r * 9u] = alpha;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 g;
        simdgroup_load(g, Gsg, 8u);
        for (uint d = 0; d < ND; ++d) {
            simdgroup_float8x8 t;
            simdgroup_multiply(t, g, of[d]);
            of[d] = t;
        }
        for (uint kk = 0; kk < BK / 8u; ++kk) {
            simdgroup_float8x8 pa;
            simdgroup_load(pa, Ssg + kk * 8u, BK);
            for (uint d = 0; d < ND; ++d) {
                simdgroup_float8x8 vb;
                simdgroup_load(vb, V_tg + kk * 8u * D + d * 8u, D);
                simdgroup_multiply_accumulate(of[d], pa, vb, of[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        for (uint r = 0; r < 8u; ++r) Gsg[r * 9u] = (l_r[r] > 0.0f) ? (1.0f / l_r[r]) : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 g;
    simdgroup_load(g, Gsg, 8u);
    for (uint d = 0; d < ND; ++d) {
        simdgroup_float8x8 t;
        simdgroup_multiply(t, g, of[d]);
        simdgroup_store(t, KV_tg + sgid * 8u * D + d * 8u, D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < BQ * D4; i += NT) {
        uint qi = i / D4, d4 = i % D4;
        uint pos = q_start + qi;
        if (pos < seq_q) *((device float4*)(OUT + o_base + pos * o_rs) + d4) = KV4[i];
    }
}"####;

// Scalar score: fused Q·K dot + scale + mask → S_tg.
const FA_SCORE_SCALAR: &str = r####"        for (uint c = tid; c < Br * Bc; c += tsize) {
            uint qi = c / Bc, ki = c % Bc;
            uint qpos = q_start + qi, kpos = kt + ki;
            float s;
            if (qpos < seq_q && kpos < seq_k) {
                float dot = 0.0f;
                for (uint di = 0; di < head_dim; ++di) dot += Q_tg[qi * MAX_DH + di] * K_tg[ki * MAX_DH + di];
                s = dot * scale;
                if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
                if (mask_kind == 1u) { if (kpos > q_off + qpos) s = -1e9f; }
                else if (mask_kind == 2u) { if (M[bi * k_stride + kpos] < 0.5f) s = -1e9f; }
                else if (mask_kind == 3u) { s += M[((bi * heads + hi) * seq_q + qpos) * seq_k + kpos]; }
                else if (mask_kind == 4u) { uint hp = q_off + qpos; uint lo = hp > window ? hp - window : 0u; if (kpos < lo || kpos > hp) s = -1e9f; }
            } else { s = -1e9f; }
            S_tg[c] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);"####;

// MMA score: simdgroups 0..Bc/8 compute raw Q@Kᵀ via tensor units → S_tg, then
// scalar scale+mask. Bc/8 n-tiles; one simdgroup each.
const FA_SCORE_MMA: &str = r####"        if (sgid < (Bc / 8u)) {
            simdgroup_float8x8 sacc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kd = 0; kd < head_dim; kd += 8u) {
                simdgroup_float8x8 qa, kb;
                simdgroup_load(qa, Q_tg + kd, MAX_DH);
                simdgroup_load(kb, K_tg + sgid * 8u * MAX_DH + kd, MAX_DH, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sacc, qa, kb, sacc);
            }
            simdgroup_store(sacc, S_tg + sgid * 8u, Bc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = tid; c < Br * Bc; c += tsize) {
            uint qi = c / Bc, ki = c % Bc;
            uint qpos = q_start + qi, kpos = kt + ki;
            float s = S_tg[c] * scale;
            if (softcap_inv > 0.0f) s = precise::tanh(s * softcap_inv) * attn_softcap;
            if (!(qpos < seq_q && kpos < seq_k)) { s = -1e9f; }
            else if (mask_kind == 1u) { if (kpos > q_off + qpos) s = -1e9f; }
            else if (mask_kind == 2u) { if (M[bi * k_stride + kpos] < 0.5f) s = -1e9f; }
            else if (mask_kind == 3u) { s += M[((bi * heads + hi) * seq_q + qpos) * seq_k + kpos]; }
            else if (mask_kind == 4u) { uint hp = q_off + qpos; uint lo = hp > window ? hp - window : 0u; if (kpos < lo || kpos > hp) s = -1e9f; }
            S_tg[c] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);"####;

// Scalar P@V: each thread accumulates its o_row dims (rescaled by e_old) over Bc.
const FA_PV_SCALAR: &str = r####"        for (uint i = tid; i < Br * vdh; i += tsize) {
            uint qi = i / vdh, di = i % vdh;
            float o = o_row[qi * MAX_DH + di] * e_old_tg[qi];
            for (uint ki = 0; ki < Bc; ++ki) o += S_tg[qi * Bc + ki] * V_tg[ki * MAX_DH + di];
            o_row[qi * MAX_DH + di] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);"####;

// MMA P@V: 16 n-tiles (MAX_DH/8) striped across the 4 simdgroups → PV_tg, then
// scalar per-row rescale o = o·e_old + PV.
const FA_PV_MMA: &str = r####"        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint mm = 0; mm < (MAX_DH / 32u); ++mm) {
            uint n = (sgid + mm * 4u) * 8u;
            if (n < vdh) {
                simdgroup_float8x8 pacc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint kk = 0; kk < Bc; kk += 8u) {
                    simdgroup_float8x8 pa, vb;
                    simdgroup_load(pa, S_tg + kk, Bc);
                    simdgroup_load(vb, V_tg + kk * MAX_DH + n, MAX_DH);
                    simdgroup_multiply_accumulate(pacc, pa, vb, pacc);
                }
                simdgroup_store(pacc, PV_tg + n, MAX_DH);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < Br * vdh; i += tsize) {
            uint qi = i / vdh, di = i % vdh;
            o_row[qi * MAX_DH + di] = o_row[qi * MAX_DH + di] * e_old_tg[qi] + PV_tg[qi * MAX_DH + di];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);"####;

/// Generate one prefill flash-attention kernel from the shared skeleton with
/// the given name, extra signature/threadgroup decls, tile sizes, and score/PV
/// matmul implementations.
macro_rules! sdpa_prefill_fa_variant {
    ($name:expr, $sg_decl:expr, $extra_tg:expr, $br:expr, $bc:expr, $mdh:expr, $score:expr, $pv:expr) => {
        SDPA_PREFILL_FA_SKELETON
            .replace("__SCORE_IMPL__", $score)
            .replace("__PV_IMPL__", $pv)
            .replace("__NAME__", $name)
            .replace("__SG_DECL__", $sg_decl)
            .replace("__EXTRA_TG__", $extra_tg)
            .replace("__BR__", $br)
            .replace("__BC__", $bc)
            .replace("__MDH__", $mdh)
    };
}

/// Mid-axis concat segment, parameterized by input (`__IN__`) and output
/// (`__OUT__`) element type. The write casts `(__OUT__)(src)`, so a mismatched
/// pair converts precision (f32↔f16) instead of reinterpreting raw bytes.
const CONCAT_MIDAXIS_SEG_TMPL: &str = r####"kernel void __NAME__(
    device char* arena       [[buffer(0)]],
    constant ulong& dst_byte [[buffer(1)]],
    constant ulong& src_byte [[buffer(2)]],
    constant uint& outer     [[buffer(3)]],
    constant uint& dst_axis  [[buffer(4)]],
    constant uint& src_axis  [[buffer(5)]],
    constant uint& inner     [[buffer(6)]],
    constant uint& dst_col   [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = outer * src_axis * inner;
    if (gid >= total) return;
    uint ii = gid % inner;
    uint tmp = gid / inner;
    uint a = tmp % src_axis;
    uint o = tmp / src_axis;
    device const __IN__* src = (device const __IN__*)(arena + src_byte);
    device __OUT__* dst      = (device __OUT__*)(arena + dst_byte);
    dst[(o * dst_axis + dst_col + a) * inner + ii] = (__OUT__)(src[(o * src_axis + a) * inner + ii]);
}
"####;

/// Generate one concat-midaxis kernel `$name` reading `$in`, writing `$out`.
macro_rules! concat_midaxis_variant {
    ($name:expr, $in:expr, $out:expr) => {
        CONCAT_MIDAXIS_SEG_TMPL
            .replace("__NAME__", $name)
            .replace("__IN__", $in)
            .replace("__OUT__", $out)
    };
}

/// The full kernel library source, generated parts substituted: what the
/// pipelines compile. Public so a benchmark can compile its own kernel
/// variants against the same templates (`examples/conv3d_f8_bench.rs`).
pub fn msl_source() -> String {
    // Substitute the generated dispatch/kernels at their markers. The backward
    // derivative dispatch must be defined before the `activation_backward` kernel
    // that calls it; the in-place activation kernels are standalone entry points.
    let core = RLX_KERNELS_MSL
        .replace("// @@RLX_SCALAR_ACT_FNS@@", &scalar_act_fns_msl())
        .replace("// @@RLX_POW_SCALAR_FN@@", &pow_scalar_fn_msl())
        .replace(
            "// @@RLX_ACTIVATION_BACKWARD@@",
            &rlxsl::msl_activation_backward_module(),
        )
        .replace("// @@RLX_ACT_INPLACE_H@@", &core_act_inplace_h_msl())
        .replace("// @@RLX_GELU_INPLACE_F32@@", &gelu_inplace_f32_msl())
        .replace("// @@RLX_BINARY_FN@@", &rlxsl::binary::msl_binary_module())
        .replace(
            "// @@RLX_COMPARE_FN@@",
            &rlxsl::compare::msl_compare_module(),
        )
        .replace(
            "// @@RLX_SDPA_DECODE_M1@@",
            &format!(
                "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
                SDPA_PREFILL_HD256,
                sdpa_decode_m1_variant!("sdpa_decode_m1", "float"),
                sdpa_decode_m1_variant!("sdpa_decode_m1_f16kv", "half"),
                sdpa_decode_m1_partial_variant!("sdpa_decode_m1_partial", "float"),
                sdpa_decode_m1_partial_variant!("sdpa_decode_m1_partial_f16kv", "half"),
                sdpa_decode_m1_partial_hd_variant!(
                    "sdpa_decode_m1_partial_hd",
                    "float",
                    "4",
                    "128"
                ),
                sdpa_decode_m1_partial_hd_variant!(
                    "sdpa_decode_m1_partial_hd_f16kv",
                    "half",
                    "4",
                    "128"
                ),
                sdpa_decode_m1_partial_hd_variant!(
                    "sdpa_decode_m1_partial_hd_256",
                    "float",
                    "8",
                    "256"
                ),
                sdpa_decode_m1_partial_hd_variant!(
                    "sdpa_decode_m1_partial_hd_256_f16kv",
                    "half",
                    "8",
                    "256"
                ),
                sdpa_decode_m1_combine_variant!("sdpa_decode_m1_combine", "128"),
                sdpa_decode_m1_combine_variant!("sdpa_decode_m1_combine_256", "256"),
                sdpa_prefill_fa_variant!(
                    "sdpa_prefill_fa",
                    "",
                    "",
                    "8",
                    "16",
                    "128",
                    FA_SCORE_SCALAR,
                    FA_PV_SCALAR
                ),
                sdpa_prefill_fa_variant!(
                    "sdpa_prefill_fa_mma",
                    ",\n    uint sgid   [[simdgroup_index_in_threadgroup]]",
                    "\n    threadgroup float PV_tg[Br * MAX_DH];",
                    "8",
                    "16",
                    "128",
                    FA_SCORE_MMA,
                    FA_PV_MMA
                ),
                SDPA_PREFILL_FA2_TMPL
                    .replace("__NAME__", "sdpa_prefill_fa2_d128")
                    .replace("__D__", "128"),
                SDPA_PREFILL_FA2_TMPL
                    .replace("__NAME__", "sdpa_prefill_fa2_d64")
                    .replace("__D__", "64"),
                SDPA_PREFILL_FA2W_TMPL
                    .replace("__NAME__", "sdpa_prefill_fa2w4_d128")
                    .replace("__D__", "128")
                    .replace("__SG__", "4"),
                SDPA_PREFILL_FA2W_TMPL
                    .replace("__NAME__", "sdpa_prefill_fa2w8_d128")
                    .replace("__D__", "128")
                    .replace("__SG__", "8"),
                fa2m_kernels(),
                SDPA_PREFILL_FA3_D64_TMPL
                    .replace("__NAME__", "sdpa_prefill_fa3_d64")
                    .replace("__BQ__", "32"),
                SDPA_PREFILL_FA3_D64_TMPL
                    .replace("__NAME__", "sdpa_prefill_fa3_d64_q64")
                    .replace("__BQ__", "64"),
                kv_quant_i8_variant!("kv_quant_i8", "float"),
                kv_quant_i8_variant!("kv_quant_i8_f16", "half"),
                SDPA_DECODE_M1_PARTIAL_W8A8,
            ),
        )
        .replace(
            "// @@RLX_CONCAT_MIDAXIS@@",
            &format!(
                "{}\n{}\n{}\n{}",
                concat_midaxis_variant!("concat_midaxis_seg", "float", "float"),
                concat_midaxis_variant!("concat_midaxis_seg_h", "half", "half"),
                concat_midaxis_variant!("concat_midaxis_seg_f32_to_f16", "float", "half"),
                concat_midaxis_variant!("concat_midaxis_seg_f16_to_f32", "half", "float"),
            ),
        )
        .replace(
            "// @@RLX_SGEMM_TILES@@",
            // 64×64 tile config (TROWS=64 → 8 simdgroups, NACC=8 → TCOLS=64).
            // Add a config (e.g. 64×128: trows=64, nacc=16) in one line + a pipeline.
            &format!(
                "{}\n{}",
                sgemm_tile_variant!("sgemm_simd64", 64, 8),
                sgemm_splitk_variant!("sgemm_simd64_splitk", 64, 8),
            ),
        );
    format!(
        "{core}\n{RLX_KERNELS_MSL_DEQUANT}\n{RLX_KERNELS_MSL_FFT_GPU}\n{RLX_KERNELS_MSL_SPLAT}\n{RLX_KERNELS_MSL_SPLAT_CONIC}\n{}\n{}",
        scalar_act_msl(),
        synth_matmul_msl()
    )
}

pub struct Kernels {
    pub library: Library,
    pub sgemm: ComputePipelineState,
    pub sgemm_f16a: ComputePipelineState,
    pub sgemm_f16w: ComputePipelineState,
    pub sgemm_f16w_small_m: ComputePipelineState,
    pub sgemm_simd: ComputePipelineState,
    pub sgemm_simd_bias: ComputePipelineState,
    pub sgemm_simd_4x4: ComputePipelineState,
    pub bmm_simd_4x4: ComputePipelineState,
    pub bmm_simd_4x4_indexed: ComputePipelineState,
    pub bmm_simd_4x4_h: ComputePipelineState,
    pub sgemm_simd64: ComputePipelineState,
    pub sgemm_simd64_splitk: ComputePipelineState,
    pub zero_f32: ComputePipelineState,
    pub sgemm_simd_4x4_bias: ComputePipelineState,
    pub hgemm_simd_4x4: ComputePipelineState,
    pub hgemm_simd_4x4_bias: ComputePipelineState,
    pub bias_add_h: ComputePipelineState,
    pub gelu_inplace_h: ComputePipelineState,
    pub gelu_approx_inplace_h: ComputePipelineState,
    pub silu_inplace_h: ComputePipelineState,
    pub relu_inplace_h: ComputePipelineState,
    pub sigmoid_inplace_h: ComputePipelineState,
    pub tanh_inplace_h: ComputePipelineState,
    pub exp_inplace_h: ComputePipelineState,
    pub log_inplace_h: ComputePipelineState,
    pub sqrt_inplace_h: ComputePipelineState,
    pub rsqrt_inplace_h: ComputePipelineState,
    pub rec_inplace_h: ComputePipelineState,
    pub neg_inplace_h: ComputePipelineState,
    pub abs_inplace_h: ComputePipelineState,
    pub sin_inplace_h: ComputePipelineState,
    pub cos_inplace_h: ComputePipelineState,
    pub tan_inplace_h: ComputePipelineState,
    pub atan_inplace_h: ComputePipelineState,
    pub round_inplace_h: ComputePipelineState,
    pub layer_norm_h: ComputePipelineState,
    pub fused_residual_ln_h: ComputePipelineState,
    pub fused_residual_rms_norm_h: ComputePipelineState,
    pub rms_norm_h: ComputePipelineState,
    pub softmax_lastax_h: ComputePipelineState,
    pub reduce_axes_h: ComputePipelineState,
    pub elem_add_h: ComputePipelineState,
    pub elem_mul_h: ComputePipelineState,
    pub elem_sub_h: ComputePipelineState,
    pub elem_div_h: ComputePipelineState,
    pub elem_max_h: ComputePipelineState,
    pub elem_min_h: ComputePipelineState,
    pub elem_pow_h: ComputePipelineState,
    pub gather_axis0_h: ComputePipelineState,
    pub gather_axis0_h_fidx: ComputePipelineState,
    pub narrow_lastax_h: ComputePipelineState,
    pub sdpa_h: ComputePipelineState,
    /// Native f32 fused-attention core for `Op::FusedAttentionBlock`.
    pub fused_attn_block: ComputePipelineState,
    pub rope_h: ComputePipelineState,
    pub round_bf16_f32: ComputePipelineState,
    pub bf16_unpack_f32: ComputePipelineState,
    pub cast_f32_to_f16: ComputePipelineState,
    pub cast_f16_to_f32: ComputePipelineState,
    pub copy_f32: ComputePipelineState,
    pub copy4: ComputePipelineState,
    pub dynamic_update_slice: ComputePipelineState,
    pub sgemm_simd_padded: ComputePipelineState,
    pub sgemm_simd_padded_residual: ComputePipelineState,
    pub sgemm_simd_padded_f16w: ComputePipelineState,
    pub sgemm_wide8x64_f16w: ComputePipelineState,
    pub gemv_f16w_splitk: ComputePipelineState,
    pub gemv_bf16w_splitk: ComputePipelineState,
    pub gemv_bf16w_splitk8: ComputePipelineState,
    pub gemv_bf16w_splitk8_n64: ComputePipelineState,
    pub sgemm_bf16w_small_m: ComputePipelineState,
    pub gemv_bf16w_splitk8_rows: ComputePipelineState,
    pub gemv_bf16w_splitk8_n64_rows: ComputePipelineState,
    pub gemv_f16w_kpart: ComputePipelineState,
    pub gemv_zero_f32: ComputePipelineState,
    pub sgemm_simd_padded_bias: ComputePipelineState,
    pub sgemm_tiled: ComputePipelineState,
    pub bias_add: ComputePipelineState,
    pub gelu_inplace: ComputePipelineState,
    pub gelu_inplace4: ComputePipelineState,
    pub gelu_approx_inplace: ComputePipelineState,
    pub gelu_approx_inplace4: ComputePipelineState,
    pub gelu_approx_out4: ComputePipelineState,
    pub silu_inplace: ComputePipelineState,
    pub silu_inplace4: ComputePipelineState,
    pub silu_out4: ComputePipelineState,
    pub binary_broadcast_rhs_col_f32: ComputePipelineState,
    pub binary_broadcast_rhs_col4: ComputePipelineState,
    pub binary_broadcast_rhs_row_f32: ComputePipelineState,
    pub binary_broadcast_rhs_row4: ComputePipelineState,
    pub binary_broadcast_rhs_scalar_f32: ComputePipelineState,
    pub binary_broadcast_rhs_scalar4: ComputePipelineState,
    pub binary_broadcast_1ax_f32: ComputePipelineState,
    pub binary_broadcast_1ax4: ComputePipelineState,
    pub fused_binary_activation_f32: ComputePipelineState,
    pub fused_binary_activation4: ComputePipelineState,
    pub fused_ternary_activation_f32: ComputePipelineState,
    pub fused_ternary_activation4: ComputePipelineState,
    pub layer_norm: ComputePipelineState,
    pub rms_norm: ComputePipelineState,
    /// ggml `L2_NORM` over the last dim, fused from the 6-thunk expansion.
    pub l2_norm_lastdim: ComputePipelineState,
    pub rms_norm_mul_silu: ComputePipelineState,
    pub elem_add: ComputePipelineState,
    pub elem_add4: ComputePipelineState,
    pub elem_sub4: ComputePipelineState,
    pub binary_broadcast_f32: ComputePipelineState,
    pub binary_broadcast_h: ComputePipelineState,
    pub binary_broadcast_1ax_h: ComputePipelineState,
    pub binary_broadcast_rank2_f32: ComputePipelineState,
    pub binary_broadcast_rank24: ComputePipelineState,
    pub elem_mul: ComputePipelineState,
    pub elem_mul4: ComputePipelineState,
    pub elem_div4: ComputePipelineState,
    pub gather_axis0: ComputePipelineState,
    pub narrow_lastax: ComputePipelineState,
    pub narrow_lastax4: ComputePipelineState,
    pub split_lastax: ComputePipelineState,
    pub split_lastax4: ComputePipelineState,
    pub fused_residual_ln: ComputePipelineState,
    pub fused_residual_rms_norm: ComputePipelineState,
    pub ada_layer_norm: ComputePipelineState,
    pub ada_layer_norm_h: ComputePipelineState,
    pub gated_residual: ComputePipelineState,
    pub gated_residual_h: ComputePipelineState,
    pub ada_layer_norm_backward: ComputePipelineState,
    pub ada_layer_norm_backward_h: ComputePipelineState,
    pub gated_residual_backward: ComputePipelineState,
    pub gated_residual_backward_h: ComputePipelineState,
    pub sdpa: ComputePipelineState,
    pub sdpa_simd: ComputePipelineState,
    pub sdpa_simd_h16: ComputePipelineState,
    pub sdpa_long: ComputePipelineState,
    pub sdpa_long_occpad: ComputePipelineState,
    pub sdpa_decode_m1: ComputePipelineState,
    pub sdpa_decode_m1_f16kv: ComputePipelineState,
    pub sdpa_decode_m1_partial: ComputePipelineState,
    pub sdpa_decode_m1_partial_f16kv: ComputePipelineState,
    /// Head-dim-split flash-decode partials (`head_dim % 32 == 0`): split D
    /// across the 32 lanes → 8 regs/thread vs 256, no cross-lane o reduction,
    /// coalesced K/V. Off-switch RLX_METAL_SDPA_HDSPLIT=0.
    pub sdpa_decode_m1_partial_hd: ComputePipelineState,
    pub sdpa_decode_m1_partial_hd_f16kv: ComputePipelineState,
    pub sdpa_decode_m1_partial_hd_256: ComputePipelineState,
    pub sdpa_decode_m1_partial_hd_256_f16kv: ComputePipelineState,
    pub sdpa_decode_m1_combine: ComputePipelineState,
    pub sdpa_decode_m1_combine_256: ComputePipelineState,
    pub sdpa_prefill_hd256: ComputePipelineState,
    pub sdpa_decode_m1_partial_w8a8: ComputePipelineState,
    pub kv_quant_i8: ComputePipelineState,
    pub kv_quant_i8_f16: ComputePipelineState,
    pub sdpa_prefill_fa: ComputePipelineState,
    pub sdpa_prefill_fa_mma: ComputePipelineState,
    pub sdpa_prefill_fa2_d128: ComputePipelineState,
    pub sdpa_prefill_fa2_d64: ComputePipelineState,
    pub sdpa_prefill_fa2w4_d128: ComputePipelineState,
    pub sdpa_prefill_fa2w8_d128: ComputePipelineState,
    /// `[head dim (FA2M_HEAD_DIMS)][general, no mask, causal, padding]`.
    pub sdpa_prefill_fa2m: [[ComputePipelineState; 4]; 4],
    pub sdpa_prefill_fa3_d64: ComputePipelineState,
    pub sdpa_prefill_fa3_d64_q64: ComputePipelineState,
    pub sdpa_fa_f32: ComputePipelineState,
    pub sdpa_splitk: ComputePipelineState,
    pub sdpa_fa2: ComputePipelineState,
    pub sdpa_mma: ComputePipelineState,
    pub argreduce: ComputePipelineState,
    /// Cooperative last-axis ArgMax/ArgMin (one threadgroup per row) — used
    /// for `inner == 1` (decode logits) instead of the serial `argreduce`.
    pub argreduce_lastaxis: ComputePipelineState,
    /// Fused nearest-codebook assignment (`Op::Custom("rlx.vq_assign")`).
    pub vq_assign: ComputePipelineState,
    /// k-NN top-k over a square distance matrix (`Op::Custom("umap.knn")`).
    pub umap_knn_topk: ComputePipelineState,
    /// On-GPU temperature/top-k/top-p/Philox logit sampler (one threadgroup
    /// per batch row). Replaces the unified-memory host fallback.
    pub sample_logits: ComputePipelineState,
    pub rng_normal_philox: ComputePipelineState,
    pub rng_uniform_philox: ComputePipelineState,
    pub rng_fill_zero: ComputePipelineState,
    pub dequant_matmul_int8: ComputePipelineState,
    pub dequant_matmul_int4: ComputePipelineState,
    pub dequant_matmul_fp8: ComputePipelineState,
    pub dequant_matmul_nvfp4: ComputePipelineState,
    pub dequant_matmul_mxfp4x2: ComputePipelineState,
    pub dequant_matmul_mlx_gemv: ComputePipelineState,
    pub dequant_matmul_mlx_gemm: ComputePipelineState,
    pub grouped_dequant_matmul_mlx_gemv: ComputePipelineState,
    pub grouped_dequant_matmul_mlx_gemm: ComputePipelineState,
    pub rope: ComputePipelineState,
    pub fused_swiglu: ComputePipelineState,
    pub fused_swiglu_h: ComputePipelineState,
    /// PLAN L2 — interpreted N-ary element-wise region kernel.
    pub elementwise_region: ComputePipelineState,
    /// FKL batch horizontal fusion (one launch; no prologue).
    pub batch_elementwise_region: ComputePipelineState,
    pub fused_swiglu_cast_f32_to_f16: ComputePipelineState,
    pub fused_swiglu_cast_f16_to_f32: ComputePipelineState,
    pub concat_segment_lastax: ComputePipelineState,
    pub concat_segment_lastax4: ComputePipelineState,
    pub concat_lastax_multi: ComputePipelineState,
    pub concat_lastax_multi4: ComputePipelineState,
    pub concat_segment_lastax_h: ComputePipelineState,
    pub concat_midaxis_seg: ComputePipelineState,
    pub copy_f32x4: ComputePipelineState,
    pub concat_midaxis_seg_h: ComputePipelineState,
    pub concat_midaxis_seg_f32_to_f16: ComputePipelineState,
    pub concat_midaxis_seg_f16_to_f32: ComputePipelineState,
    pub elem_sub: ComputePipelineState,
    pub elem_div: ComputePipelineState,
    pub elem_max: ComputePipelineState,
    pub elem_min: ComputePipelineState,
    pub elem_pow: ComputePipelineState,
    pub elem_binop: ComputePipelineState,
    pub elem_binop_h: ComputePipelineState,
    pub elem_compare: ComputePipelineState,
    pub elem_compare_bcast: ComputePipelineState,
    pub elem_where: ComputePipelineState,
    pub elem_where_bcast: ComputePipelineState,
    pub elem_fma: ComputePipelineState,
    pub relu_backward: ComputePipelineState,
    pub activation_backward: ComputePipelineState,
    pub complex_norm_sq: ComputePipelineState,
    pub complex_norm_sq_backward: ComputePipelineState,
    pub conjugate_c64: ComputePipelineState,
    pub fft_butterfly_stage: ComputePipelineState,
    pub fake_quantize_fixed: ComputePipelineState,
    pub fake_quantize_perbatch: ComputePipelineState,
    pub reduce_axes: ComputePipelineState,
    pub reduce_axes_sum_simd: ComputePipelineState,
    /// Double-single (2× f32 ≈ f64) full-sum reduction — high-precision
    /// `Op::Reduce{Sum}` on Metal (opt-in via `RLX_METAL_DW_SUM`).
    pub dw_sum_arena: ComputePipelineState,
    /// `Op::RoundToFormat` (precise-math library).
    pub round_to_format: ComputePipelineState,
    /// `Op::DoubleSingle` (precise-math library): elementwise, matmul, sum.
    pub df_elementwise: ComputePipelineState,
    pub df_matmul: ComputePipelineState,
    pub df_sum: ComputePipelineState,
    pub topk_lastax: ComputePipelineState,
    pub grouped_matmul: ComputePipelineState,
    pub grouped_gemv_splitk: ComputePipelineState,
    pub grouped_gemv_splitk_bt: ComputePipelineState,
    pub gemv_f32_splitk: ComputePipelineState,
    pub gemv_f32_splitk_rows: ComputePipelineState,
    pub gemv_small_n_f32: ComputePipelineState,
    pub scatter_add_zero: ComputePipelineState,
    pub scatter_add_accumulate: ComputePipelineState,
    pub transpose_nd: ComputePipelineState,
    pub transpose_nd_h: ComputePipelineState,
    pub transpose_2d_f32: ComputePipelineState,
    pub transpose_2d_tiled_f32: ComputePipelineState,
    pub transpose_last2_batched_f32: ComputePipelineState,
    pub transpose_last2_batched_tiled_f32: ComputePipelineState,
    pub transpose_swap12_batched_trail_f32: ComputePipelineState,
    pub transpose_swap12_batched_trail_tiled_f32: ComputePipelineState,
    pub transpose_swap12_trail_rows_f32: ComputePipelineState,
    pub gather_axis: ComputePipelineState,
    pub pool2d: ComputePipelineState,
    pub pool3d: ComputePipelineState,
    pub maxpool2d_backward: ComputePipelineState,
    pub conv2d_backward_input: ComputePipelineState,
    pub conv2d_backward_weight: ComputePipelineState,
    pub conv2d_backward_weight_partial: ComputePipelineState,
    pub conv2d_backward_weight_reduce: ComputePipelineState,
    pub maxpool3d_backward: ComputePipelineState,
    pub conv3d_backward_input: ComputePipelineState,
    pub conv3d_backward_weight: ComputePipelineState,
    pub conv2d: ComputePipelineState,
    /// Forward conv2d as an implicit simdgroup-matrix GEMM (groups = 1).
    pub conv2d_sg: ComputePipelineState,
    pub depthwise_conv1d_bsc: ComputePipelineState,
    pub conv2d_w1: ComputePipelineState,
    pub layer_norm2d: ComputePipelineState,
    /// Split group norm: per-chunk statistics, then merge + apply (+ act).
    pub group_norm_stats: ComputePipelineState,
    pub group_norm_stats_h: ComputePipelineState,
    pub group_norm_apply: ComputePipelineState,
    pub group_norm_apply_h: ComputePipelineState,
    pub resize_nearest_2x: ComputePipelineState,
    pub conv_transpose2d: ComputePipelineState,
    pub conv3d: ComputePipelineState,
    pub conv3d_gemm: ComputePipelineState,
    pub conv3d_gemm_c: ComputePipelineState,
    /// The three conv3d kernels over half tensors (float accumulation).
    pub conv3d_h: ComputePipelineState,
    pub conv3d_gemm_h: ComputePipelineState,
    pub conv3d_gemm_c_h: ComputePipelineState,
    pub conv_transpose3d: ComputePipelineState,
    pub conv_transpose3d_h: ComputePipelineState,
    /// Kernel 2 = stride 2 transposed conv as a simdgroup GEMM (+ half).
    pub conv_transpose3d_k2s2: ComputePipelineState,
    pub conv_transpose3d_k2s2_h: ComputePipelineState,
    pub relu_inplace: ComputePipelineState,
    pub sigmoid_inplace: ComputePipelineState,
    pub tanh_inplace: ComputePipelineState,
    pub exp_inplace: ComputePipelineState,
    pub log_inplace: ComputePipelineState,
    pub sqrt_inplace: ComputePipelineState,
    pub rsqrt_inplace: ComputePipelineState,
    pub rec_inplace: ComputePipelineState,
    pub neg_inplace: ComputePipelineState,
    pub abs_inplace: ComputePipelineState,
    pub round_inplace: ComputePipelineState,
    pub sin_inplace: ComputePipelineState,
    pub cos_inplace: ComputePipelineState,
    pub tan_inplace: ComputePipelineState,
    pub atan_inplace: ComputePipelineState,
    pub softmax_lastax: ComputePipelineState,
    pub softmax_lastax_out: ComputePipelineState,
    /// Out-of-place softmax with up to two folded broadcast addends (+ half).
    pub softmax_lastax_add: ComputePipelineState,
    pub softmax_lastax_add_h: ComputePipelineState,
    pub softmax_lastax_causal: ComputePipelineState,
    pub softmax_cross_entropy_dense: ComputePipelineState,
    pub softmax_cross_entropy_with_logits: ComputePipelineState,
    pub softmax_cross_entropy_backward: ComputePipelineState,
    pub fft_radix2_full_f32: ComputePipelineState,
    /// native-gpu-fft: single-kernel on-chip FFT for n in (1024, 4096].
    #[cfg(feature = "native-gpu-fft")]
    pub fft_radix2_full_big_f32: ComputePipelineState,
    /// native-gpu-fft: radix-4 in-place single-kernel FFT (pow-4 and 2·pow-4).
    #[cfg(feature = "native-gpu-fft")]
    pub fft_radix4_full_f32: ComputePipelineState,
    /// native-gpu-fft: radix-8 in-place single-kernel FFT for pow-8 sizes.
    #[cfg(feature = "native-gpu-fft")]
    pub fft_radix8_full_f32: ComputePipelineState,
    /// native-gpu-fft: radix-16 in-place single-kernel FFT for pow-16 sizes.
    #[cfg(feature = "native-gpu-fft")]
    pub fft_radix16_full_f32: ComputePipelineState,
    pub fft_bit_reverse_f32: ComputePipelineState,
    pub fft_inner_f32: ComputePipelineState,
    pub fft_outer_r4_f32: ComputePipelineState,
    pub fft_outer_r2_f32: ComputePipelineState,
    pub gated_delta_net: ComputePipelineState,
    pub gated_delta_net_sg: ComputePipelineState,
    pub gated_delta_net_sg64: ComputePipelineState,
    pub gated_delta_net_backward: ComputePipelineState,
    pub selective_scan: ComputePipelineState,
    pub lstm: ComputePipelineState,
    /// Parallel `bias + W_ih·x` prepass feeding [`Self::lstm`].
    pub lstm_input_proj: ComputePipelineState,
    pub gru: ComputePipelineState,
    pub rnn: ComputePipelineState,
    pub mamba2: ComputePipelineState,
    pub dequant_gguf: ComputePipelineState,
    /// Fused Q4_K_M GEMV — skips the f32 dequant scratch and produces
    /// `dst[n] = sum_k x[k] * dequant(w[n,k])` in a single pass. Used
    /// for `m == 1` (decode) GgufQ4K matmuls; m > 1 still goes through
    /// `dequant_gguf + encode_mps_sgemm_bt`.
    pub q4k_mv_f32: ComputePipelineState,
    /// Fused single-pass Q3_K decode GEMV (`m == 1`); mirrors `q4k_mv_f32`.
    pub q3k_mv_f32: ComputePipelineState,
    /// Fused single-pass Q6_K decode GEMV (`m == 1`) — the Q6_K LM head.
    pub q6k_mv_f32: ComputePipelineState,
    pub q4_0_mv_f32: ComputePipelineState,
    pub q4_1_mv_f32: ComputePipelineState,
    pub q8_0_mv_f32: ComputePipelineState,
    /// Fused NVFP4 GEMV (ggml blocks, weights at buffer 6).
    pub nvfp4_mv_f32: ComputePipelineState,
    /// Routed MoE GEMVs (expert per row read on the GPU).
    pub q8_0_mv_routed_f32: ComputePipelineState,
    pub nvfp4_mv_routed_f32: ComputePipelineState,
    /// Simdgroup IQ4_XS GEMV (m == 1).
    pub iq4_xs_mv_f32_sg: ComputePipelineState,
    /// BF16 `[n, k]` decode GEMV, weight at buffer 6 (arena or weight buffer).
    pub bf16_mv_f32_sg: ComputePipelineState,
    /// BF16 `[n, k]` GEMM (`m > 1`), weight at buffer 7 (arena or weight buffer).
    pub bf16_mm_f32_sg: ComputePipelineState,
    /// `Op::GatherElements` (4-byte elements) on the GPU.
    pub gather_elements_b32: ComputePipelineState,
    pub q5k_mv_routed_f32: ComputePipelineState,
    pub q5k_mv_routed_f32_sg: ComputePipelineState,
    /// The same for the K-quant / IQ / Q2_0 / MXFP4 banks (`DQ_MV_ROUTED`).
    pub q3k_mv_routed_f32: ComputePipelineState,
    pub iq4_nl_mv_routed_f32: ComputePipelineState,
    pub mxfp4_mv_routed_f32: ComputePipelineState,
    pub q2_0_g64_mv_routed_f32: ComputePipelineState,
    pub iq2_xxs_mv_routed_f32: ComputePipelineState,
    pub iq2_xs_mv_routed_f32: ComputePipelineState,
    pub iq2_s_mv_routed_f32: ComputePipelineState,
    pub iq3_xxs_mv_routed_f32: ComputePipelineState,
    pub iq3_s_mv_routed_f32: ComputePipelineState,
    pub iq1_s_mv_routed_f32: ComputePipelineState,
    pub iq1_m_mv_routed_f32: ComputePipelineState,
    pub bf16_mv_routed_f32: ComputePipelineState,
    /// Fused Q1_0 (Bonsai-27B 1-bit) GEMV (decode) + GEMM (prefill): read the
    /// packed weight directly, skipping the dequant-to-f32 staging + MPS sgemm
    /// path (whose shared scratch raced and zeroed large-n Q1_0 projections).
    pub q1_0_mv_f32: ComputePipelineState,
    /// Simdgroup-cooperative Q1_0 GEMV: 32 threads → 8 outputs via `simd_sum`
    /// (llama.cpp `kernel_mul_mv_q1_0_f32`). Used when `n_dim % 8 == 0`.
    pub q1_0_mv_f32_sg: ComputePipelineState,
    pub ptq1_0_mv_f32_sg: ComputePipelineState,
    pub ptq1_0_mv_f32_sg_fp: ComputePipelineState,
    pub q1_0_dual_mv_f32_sg: ComputePipelineState,
    pub q1_0_mm_f32: ComputePipelineState,
    pub q2_0_mv_f32: ComputePipelineState,
    pub q2_0_mv_f32_sg: ComputePipelineState,
    /// Fused G8_0 decode GEMV (Pestle `token_embd` / lm_head) — see
    /// `dequant_gguf.msl`. Keeps the 248320x5120 head off the f32 scratch path.
    pub g8_0_mv_f32_sg: ComputePipelineState,
    pub q2_0_dual_mv_f32_sg: ComputePipelineState,
    pub q2_0_mm_f32: ComputePipelineState,
    pub iq4_nl_mv_f32: ComputePipelineState,
    pub iq2_xxs_mv_f32: ComputePipelineState,
    pub synth_matmul_codebook: ComputePipelineState,
    pub gemm_rb_bias: ComputePipelineState,
    pub synth_reconstruct_nk: ComputePipelineState,
    pub synth_bwd_dx: ComputePipelineState,
    pub synth_bwd_codebook: ComputePipelineState,
    pub synth_matmul_codebook_mm: ComputePipelineState,
    pub synth_matmul_codebook_h: ComputePipelineState,
    pub synth_matmul_codebook_mm_h: ComputePipelineState,
    pub synth_matmul_codebook_tiled: ComputePipelineState,
    pub synth_matmul_codebook_tiled_h: ComputePipelineState,
    pub synth_reconstruct: ComputePipelineState,
    pub synth_reconstruct_h: ComputePipelineState,
    pub spline_activation: ComputePipelineState,
    pub spline_activation_backward_x: ComputePipelineState,
    pub spline_activation_backward_coeff: ComputePipelineState,
    pub iq2_xs_mv_f32: ComputePipelineState,
    pub iq2_s_mv_f32: ComputePipelineState,
    pub iq3_xxs_mv_f32: ComputePipelineState,
    pub iq3_s_mv_f32: ComputePipelineState,
    /// Simdgroup-cooperative IQ3_XXS / IQ3_S GEMV — distributing the codebook
    /// LUT lookups across 32 lanes (the serial bottleneck in the 1-thread
    /// kernels) makes these ~2× Q3_K, second only to Q4_K.
    pub iq3_xxs_mv_f32_sg: ComputePipelineState,
    pub iq3_s_mv_f32_sg: ComputePipelineState,
    pub iq1_s_mv_f32: ComputePipelineState,
    pub iq1_m_mv_f32: ComputePipelineState,
    /// Simdgroup-cooperative Q4_K_M GEMV: 32 threads cooperate on 8
    /// output columns with `simd_sum`. Better x cache reuse than the
    /// single-thread-per-output `q4k_mv_f32`. Used when `n_dim % 8 == 0`.
    pub q4k_mv_f32_sg: ComputePipelineState,
    pub q5k_mv_f32: ComputePipelineState,
    /// Simdgroup-cooperative Q5_K decode GEMV (32 threads per output row).
    pub q5k_mv_f32_sg: ComputePipelineState,
    pub q2k_mv_f32: ComputePipelineState,
    /// Simdgroup-cooperative Q6_K GEMV (32 threads reduce one output row via
    /// `simd_sum`; `Q6K_NSG` rows per threadgroup) and Q8_0 GEMV (32 threads →
    /// `Q8_0_NR0` rows). Replace the occupancy-starved one-thread-per-row
    /// `q6k_mv_f32` / `q8_0_mv_f32` on decode. Off: RLX_METAL_Q6K_SG_DISABLE /
    /// RLX_METAL_Q8_0_SG_DISABLE.
    pub q6k_mv_f32_sg: ComputePipelineState,
    pub q8_0_mv_f32_sg: ComputePipelineState,
    /// Native NVFP4 GEMMs: a small-M tile for 2..=8 rows (`tm4` / `tm8`, 64
    /// threads, 8 columns per group) and a 64×64 `simdgroup_float8x8` tile
    /// above 8 rows. Replaces dequant-to-f32 staging + MPS for those matmuls.
    /// Off: `RLX_METAL_NVFP4_MM_OFF`.
    pub nvfp4_mm_f32_tm4: ComputePipelineState,
    pub nvfp4_mm_f32_tm8: ComputePipelineState,
    pub nvfp4_mm_f32_sg: ComputePipelineState,
    /// Token-grouped MoE prefill GEMM (`RLX_METAL_MOE_GEMM=1`): a routing count
    /// pass, a scatter pass, then one 64×64 tile per (expert group, column
    /// band) over a shared route buffer.
    pub moe_route_count_u32: ComputePipelineState,
    pub moe_route_scatter_u32: ComputePipelineState,
    pub q8_0_mm_grouped_f32_sg: ComputePipelineState,
    pub nvfp4_mm_grouped_f32_sg: ComputePipelineState,
    /// Simdgroup-cooperative `Fp8E4m3B128` decode GEMV (HF fp8 blocks).
    pub fp8b128_mv_f32_sg: ComputePipelineState,
    /// Simdgroup-cooperative Q4_0 / Q4_1 (32 threads → 4 rows) and Q3_K (one
    /// row per simdgroup) decode GEMVs — same simd_sum treatment as Q4_K/Q6_K,
    /// replacing the one-thread-per-row kernels. Off: RLX_METAL_Q40_SG_DISABLE /
    /// RLX_METAL_Q41_SG_DISABLE / RLX_METAL_Q3K_SG_DISABLE.
    pub q4_0_mv_f32_sg: ComputePipelineState,
    pub q4_1_mv_f32_sg: ComputePipelineState,
    pub q3k_mv_f32_sg: ComputePipelineState,
    /// Fused Q4_K / Q6_K GEMM (m > 1, prefill) — reads packed weight directly,
    /// dequants in-register and accumulates a row tile, replacing the
    /// `dequant_gguf` f32 scratch + MPS sgemm path for these two schemes.
    pub q4k_mm_f32: ComputePipelineState,
    pub q4k_mm_f32_xs: ComputePipelineState,
    pub q5k_mm_f32_xs: ComputePipelineState,
    pub q6k_mm_f32_xs: ComputePipelineState,
    pub q8_0_mm_f32_xs: ComputePipelineState,
    /// Q8_0 GEMM on simdgroup matrices for large `m` (`dequant_gguf.msl`).
    pub q8_0_mm_f32_sg: ComputePipelineState,
    pub q6k_mm_f32: ComputePipelineState,
    /// Fused decode-layer MLP GEMVs (m == 1). Q4_K / Q5_0 gate+up + silu/gelu;
    /// Q4_K / Q5_0 / Q6_K down + residual. Produced by `fuse_decode_mlp*`
    /// (off-switch `RLX_METAL_FUSE_DECODE=0`).
    pub q4k_swiglu_mv_f32: ComputePipelineState,
    /// Simdgroup-cooperative Q4_K gate+up+SwiGLU (`_sg`): ~40% of peak vs the
    /// naive `q4k_swiglu_mv_f32`'s ~8% (one-thread-per-row).
    pub q4k_swiglu_mv_f32_sg: ComputePipelineState,
    pub q4k_gelu_mv_f32_sg: ComputePipelineState,
    pub q4k_gelu_mv_f32: ComputePipelineState,
    pub q5_0_swiglu_mv_f32: ComputePipelineState,
    pub q5_0_gelu_mv_f32: ComputePipelineState,
    pub q4k_mv_residual_f32: ComputePipelineState,
    /// Simdgroup-cooperative Q4_K down+residual (`_sg`), sibling of the above.
    pub q4k_mv_residual_f32_sg: ComputePipelineState,
    pub q6k_mv_residual_f32_sg: ComputePipelineState,
    pub q6k_mv_residual_f32: ComputePipelineState,
    pub q5_0_mv_residual_f32: ComputePipelineState,
    /// Fused Q1_0 decode MLP (Bonsai): gate+up+SwiGLU and down+residual.
    pub q1_0_swiglu_mv_f32: ComputePipelineState,
    pub q1_0_swiglu_mv_f32_sg: ComputePipelineState,
    pub q1_0_mv_residual_f32: ComputePipelineState,
    pub q1_0_mv_residual_f32_sg: ComputePipelineState,
    pub q2_0_swiglu_mv_f32: ComputePipelineState,
    pub q2_0_swiglu_mv_f32_sg: ComputePipelineState,
    pub q2_0_mv_residual_f32: ComputePipelineState,
    pub q2_0_mv_residual_f32_sg: ComputePipelineState,
    /// Device buffer holding the concatenated IQ grid LUTs. Built once
    /// at Kernels init from `rlx_gguf::iq_grids::*`. Layout — see
    /// `dequant_gguf.msl` `IQ_GRID_OFF_*` constants.
    iq_grid_lut: Buffer,
    pub rms_norm_bwd: ComputePipelineState,
    pub rms_norm_bwd_param: ComputePipelineState,
    pub rms_norm_bwd_inv_r_f32: ComputePipelineState,
    pub rms_norm_bwd_param_reduce_f32: ComputePipelineState,
    pub layer_norm_bwd: ComputePipelineState,
    pub layer_norm_bwd_gamma: ComputePipelineState,
    pub layer_norm_bwd_stats_f32: ComputePipelineState,
    pub layer_norm_bwd_gamma_reduce_f32: ComputePipelineState,
    pub layer_norm_bwd_gamma_reduce_simd: ComputePipelineState,
    pub group_norm_bwd_input: ComputePipelineState,
    pub group_norm_bwd_gamma: ComputePipelineState,
    pub group_norm_bwd_beta: ComputePipelineState,
    pub rope_bwd: ComputePipelineState,
    pub cumsum_fwd: ComputePipelineState,
    pub cum_scan: ComputePipelineState,
    pub cumsum_bwd: ComputePipelineState,
    pub im2col_group: ComputePipelineState,
    pub im2col_group_w1: ComputePipelineState,
    pub conv2d_bwd_weight_gemm: ComputePipelineState,
    pub conv2d_bwd_weight_gemm_4x4: ComputePipelineState,
    pub attn_bwd_scores_f32: ComputePipelineState,
    pub attn_bwd_dp_f32: ComputePipelineState,
    pub attn_bwd_ds_f32: ComputePipelineState,
    pub attn_bwd_dv_f32: ComputePipelineState,
    pub attn_bwd_dq_f32: ComputePipelineState,
    pub attn_bwd_dk_f32: ComputePipelineState,
    pub attn_bwd_scores_batched_f32: ComputePipelineState,
    pub attn_bwd_dp_batched_f32: ComputePipelineState,
    pub attn_bwd_ds_batched_f32: ComputePipelineState,
    pub attn_bwd_dv_batched_f32: ComputePipelineState,
    pub attn_bwd_dq_batched_f32: ComputePipelineState,
    pub attn_bwd_dk_batched_f32: ComputePipelineState,
    pub attn_bwd_fused_f32: ComputePipelineState,
    pub gather_bwd_zero: ComputePipelineState,
    pub gather_bwd_acc: ComputePipelineState,
    /// Native Gaussian splat tile raster (see `splat.msl`).
    pub gaussian_splat_rasterize: ComputePipelineState,
    /// Training linear radiance raster (no display gamma).
    pub gaussian_splat_rasterize_linear: ComputePipelineState,
    pub gaussian_splat_rasterize_linear_traced: ComputePipelineState,
    pub gaussian_splat_rasterize_backward_linear: ComputePipelineState,
    pub gaussian_splat_adam_step: ComputePipelineState,
    pub gaussian_splat_mse_loss_grad: ComputePipelineState,
    pub gaussian_splat_ssim_stats: ComputePipelineState,
    pub gaussian_splat_blended_loss_grad: ComputePipelineState,
    pub gaussian_splat_project_training: ComputePipelineState,
    pub gaussian_splat_geometry_backward: ComputePipelineState,
    pub gaussian_splat_scene_grad_projection: ComputePipelineState,
    pub gaussian_splat_splat_color_backward: ComputePipelineState,
    pub gaussian_splat_emit_tile_keys: ComputePipelineState,
    pub gaussian_splat_project_screen_ellipse: ComputePipelineState,
    pub gaussian_splat_emit_tile_keys_conic: ComputePipelineState,
    pub gaussian_splat_bin_histogram: ComputePipelineState,
    pub gaussian_splat_bin_copy_counts: ComputePipelineState,
    pub gaussian_splat_bin_prefix_sum: ComputePipelineState,
    pub gaussian_splat_bin_scatter: ComputePipelineState,
    pub gaussian_splat_build_tile_ranges: ComputePipelineState,
    pub gaussian_splat_pack_grads: ComputePipelineState,
    /// Macro-generated scalar activation kernels (Floor/Ceil/Sign/Softplus/Elu):
    /// `Activation → (f32_pipeline, f16_pipeline)`. See `scalar_activation_kernels!`.
    pub scalar_acts: std::collections::HashMap<
        rlx_ir::op::Activation,
        (ComputePipelineState, ComputePipelineState),
    >,
}

unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

/// Double-single (2× f32 ≈ f64) sum reduction over the f32 arena — the
/// high-precision path for `Op::Reduce{Sum}` on Metal (no native f64). Prepended
/// with the `rlxsl::dw` prelude and compiled with PRECISE math (fast-math would
/// break the error-free transforms). See [`Kernels::new`].
const DW_SUM_ARENA_MSL: &str = r#"
// Buffers are bound at the src/dst byte offsets (mirrors encode_reduce_axes),
// so index from 0. Writes the correctly-rounded scalar sum to out[0].
kernel void dw_sum_arena(device const float* x [[buffer(0)]],
                         device float* out      [[buffer(1)]],
                         constant uint& n       [[buffer(2)]],
                         uint tid      [[thread_position_in_threadgroup]],
                         uint nthreads [[threads_per_threadgroup]]) {
    threadgroup DwF32 shared[256];
    DwF32 acc = DwF32{0.0f, 0.0f};
    for (uint i = tid; i < n; i += nthreads) { acc = dw_add(acc, DwF32{x[i], 0.0f}); }
    shared[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nthreads >> 1; s > 0u; s >>= 1) {
        if (tid < s) { shared[tid] = dw_add(shared[tid], shared[tid + s]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) { out[0] = shared[0].hi + shared[0].lo; }
}
"#;

/// `Op::RoundToFormat`: round to a float format emulated on f32. Compiled with
/// PRECISE math in its own library: the NaN/inf tests and the exponent work
/// read the f32 bits, and `ldexp` / `rint` must not be relaxed. Bit-identical
/// to `rlx_ir::FloatFormat::round_slice_scaled`.
/// `Op::DoubleSingle` kernels over `(hi, lo)` pairs (`float2`), indexed by
/// `rlx_ir::double_single::DfPlan`. Compiled with precise math: fast-math
/// reassociation zeroes the error terms the pairs carry.
const DF_MSL: &str = r#"
struct DfParams {
    uint len; uint rank; uint op; uint k;
    uint m; uint n; uint a_batch; uint b_batch;
    uint red_len; uint kept_rank; uint red_rank; uint pad;
    uint d0[8]; uint s0[8]; uint s1[8];
    uint d1[8]; uint s2[8];
};
inline uint df_off(uint i, uint rank, constant uint* dims, constant uint* strides) {
    uint off = 0;
    for (int d = int(rank) - 1; d >= 0; --d) {
        uint n = dims[d];
        off += (i % n) * strides[d];
        i /= n;
    }
    return off;
}
inline DwF32 ld(device const float2* p, uint i) { float2 v = p[i]; return DwF32{v.x, v.y}; }
kernel void df_elementwise(device const float2* a [[buffer(0)]],
                           device const float2* b [[buffer(1)]],
                           device float2* out     [[buffer(2)]],
                           constant DfParams& p   [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= p.len) return;
    DwF32 x = ld(a, df_off(gid, p.rank, p.d0, p.s0));
    DwF32 y = ld(b, df_off(gid, p.rank, p.d0, p.s1));
    DwF32 r;
    switch (p.op) {
        case 0: r = dw_add(x, y); break;
        case 1: r = dw_sub(x, y); break;
        case 2: r = dw_mul(x, y); break;
        case 4: r = dw_sqrt(x); break;
        case 5: r = dw_exp(x); break;
        case 6: r = (y.hi > x.hi || (y.hi == x.hi && y.lo > x.lo)) ? y : x; break;
        default: r = dw_div(x, y); break;
    }
    out[gid] = float2(r.hi, r.lo);
}
kernel void df_matmul(device const float2* a [[buffer(0)]],
                      device const float2* b [[buffer(1)]],
                      device float2* out     [[buffer(2)]],
                      constant DfParams& p   [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid >= p.len) return;
    uint j = gid % p.n;
    uint row = gid / p.n;
    uint i = row % p.m;
    uint bi = row / p.m;
    uint a0 = bi * p.a_batch + i * p.k;
    uint b0 = bi * p.b_batch + j;
    DwF32 acc = DwF32{0.0f, 0.0f};
    for (uint kk = 0; kk < p.k; ++kk) {
        acc = dw_add(acc, dw_mul(ld(a, a0 + kk), ld(b, b0 + kk * p.n)));
    }
    out[gid] = float2(acc.hi, acc.lo);
}
kernel void df_sum(device const float2* a [[buffer(0)]],
                   device const float2* b [[buffer(1)]],
                   device float2* out     [[buffer(2)]],
                   constant DfParams& p   [[buffer(3)]],
                   uint gid [[thread_position_in_grid]]) {
    if (gid >= p.len) return;
    uint base = df_off(gid, p.kept_rank, p.d0, p.s0);
    // op 0: sum; op 1: max (by hi, then lo).
    DwF32 acc = p.op == 1u ? ld(a, base) : DwF32{0.0f, 0.0f};
    for (uint r = p.op == 1u ? 1u : 0u; r < p.red_len; ++r) {
        DwF32 x = ld(a, base + df_off(r, p.red_rank, p.d1, p.s2));
        if (p.op == 1u) {
            if (x.hi > acc.hi || (x.hi == acc.hi && x.lo > acc.lo)) { acc = x; }
        } else {
            acc = dw_add(acc, x);
        }
    }
    out[gid] = float2(acc.hi, acc.lo);
}
"#;

const ROUND_TO_FORMAT_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct RoundFmtParams {
    uint n;          // elements
    uint last_dim;   // row length (blocks never cross a row)
    uint block;      // block length for mode 2
    uint mode;       // 0 = no scale, 1 = per-tensor (amax buffer), 2 = per block
    int man_bits;
    int emin;        // smallest normal exponent of the format
    int emax;        // exponent of max_normal
    float max_normal;
};

inline int f32_exp(float a) { return int((as_type<uint>(a) >> 23) & 0xffu) - 127; }

inline float round_fmt(float x, constant RoundFmtParams& p) {
    uint bits = as_type<uint>(x);
    uint ab = bits & 0x7fffffffu;
    uint sign = bits & 0x80000000u;
    if (ab == 0u || ab > 0x7f800000u) { return x; }          // +-0, NaN
    if (ab < 0x00800000u) { return as_type<float>(sign); }   // f32 subnormal: flush
    float ax = as_type<float>(ab);
    if (ax >= p.max_normal) { return as_type<float>(sign | as_type<uint>(p.max_normal)); }
    int ee = max(f32_exp(ax), p.emin);
    int shift = p.man_bits - ee;
    float q = ldexp(rint(ldexp(ax, shift)), -shift);
    q = min(q, p.max_normal);
    uint qb = as_type<uint>(q);
    return as_type<float>(sign | (qb < 0x00800000u ? 0u : qb));
}

inline float flush(float y) {
    uint b = as_type<uint>(y);
    return (b & 0x7fffffffu) < 0x00800000u ? as_type<float>(b & 0x80000000u) : y;
}

// Exponent of the OCP MX power-of-two scale for a block maximum `amax`.
inline int scale_exp(float amax, constant RoundFmtParams& p) {
    uint b = as_type<uint>(amax);
    if (amax == 0.0f || b >= 0x7f800000u) { return 0; }
    return clamp(f32_exp(amax) - p.emax, -126, 127);
}

inline float round_scaled(float x, int e, constant RoundFmtParams& p) {
    return flush(ldexp(round_fmt(ldexp(x, -e), p), e));
}

// `FloatFormat::fine_scale`: the smallest (1 + m/8)·2^k with s·max ≥ amax; every
// product is exact. `fine_rcp`: 1/s from the 8-entry table and the exponent.
inline float fine_scale(float amax, constant RoundFmtParams& p) {
    int k0 = clamp(f32_exp(amax) - p.emax - 1, -126, 125);
    for (int k = k0; k <= k0 + 2; k++) {
        float pw = as_type<float>(uint(k + 127) << 23);
        for (int m = 0; m < 8; m++) {
            float s = (1.0f + 0.125f * float(m)) * pw;
            if (as_type<uint>(s * p.max_normal) >= as_type<uint>(amax)) { return s; }
        }
    }
    return as_type<float>(0x7f700000u);
}
inline float fine_rcp(float s) {
    const uint tab[8] = {0x3f800000u, 0x3f638e39u, 0x3f4ccccdu, 0x3f3a2e8cu,
                         0x3f2aaaabu, 0x3f1d89d9u, 0x3f124925u, 0x3f088889u};
    uint b = as_type<uint>(s);
    int ne = 127 - int((b >> 23) & 0xffu);
    if (ne < -126) { return 0.0f; }
    ne = min(ne, 127);
    return as_type<float>(tab[(b >> 20) & 7u]) * as_type<float>(uint(ne + 127) << 23);
}

// Squared error of rounding x[start..end) with scale 2^e, summed in index order
// as `FloatFormat::block_scale` does; the multiply and the add stay separate
// statements so they are not contracted into an FMA.
inline float sq_err(device const float* x, uint start, uint end, int e, constant RoundFmtParams& p) {
    float acc = 0.0f;
    for (uint i = start; i < end; i++) {
        float d = round_scaled(x[i], e, p) - x[i];
        float d2 = d * d;
        acc = acc + d2;
    }
    return acc;
}

kernel void round_to_format(device const float* x    [[buffer(0)]],
                            device float* out        [[buffer(1)]],
                            device const float* amax [[buffer(2)]],
                            constant RoundFmtParams& p [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (p.mode >= 2u) {
        uint per_row = (p.last_dim + p.block - 1u) / p.block;
        uint row = gid / per_row;
        uint start = row * p.last_dim + (gid % per_row) * p.block;
        if (start >= p.n) { return; }
        uint end = min(start + p.block, row * p.last_dim + p.last_dim);
        float m = 0.0f;
        for (uint i = start; i < end; i++) { m = max(m, fabs(x[i])); }
        if (p.mode == 3u) {
            float s = 1.0f, r = 1.0f;
            uint fb = as_type<uint>(m);
            if (fb != 0u && fb < 0x7f800000u) { s = fine_scale(m, p); r = fine_rcp(s); }
            for (uint i = start; i < end; i++) { out[i] = flush(round_fmt(x[i] * r, p) * s); }
            return;
        }
        int e = scale_exp(m, p);
        // One binade up when the MX scale clips the block max and that rounds
        // the block with a smaller squared error (ties keep the MX scale).
        uint mb = as_type<uint>(m);
        if (mb != 0u && mb < 0x7f800000u && e < 127 && ldexp(m, -e) > p.max_normal
            && sq_err(x, start, end, e + 1, p) < sq_err(x, start, end, e, p)) {
            e += 1;
        }
        for (uint i = start; i < end; i++) { out[i] = round_scaled(x[i], e, p); }
        return;
    }
    if (gid >= p.n) { return; }
    int e = p.mode == 1u ? scale_exp(amax[0], p) : 0;
    out[gid] = round_scaled(x[gid], e, p);
}
"#;

impl Kernels {
    fn new() -> Self {
        let dev = metal_device().expect("Metal device required");
        if let Some(path) = rlx_ir::env::var("RLX_METAL_DUMP_MSL") {
            let s = msl_source();
            let _ = std::fs::write(&path, &s);
            eprintln!("[msl-dump] wrote {} bytes of MSL source to {path}", s.len());
        }
        #[cfg(has_aot_dequant_metallib)]
        let aot_dequant_lib: Option<crate::mtl::Library> = {
            static AOT_DEQUANT_METALLIB: &[u8] =
                include_bytes!(concat!(env!("OUT_DIR"), "/dequant_gguf.metallib"));
            dev.device.new_library_with_data(AOT_DEQUANT_METALLIB).ok()
        };
        #[cfg(not(has_aot_dequant_metallib))]
        let aot_dequant_lib: Option<crate::mtl::Library> = None;

        let library = crate::pipeline_cache::load_or_compile_library(&dev.device, &msl_source());
        let pipeline = |name: &str| -> ComputePipelineState {
            let f = aot_dequant_lib
                .as_ref()
                .and_then(|lib| lib.get_function(name, None).ok())
                .unwrap_or_else(|| library.get_function(name, None).expect(name));
            dev.device
                .new_compute_pipeline_state_with_function(&f)
                .unwrap_or_else(|_| panic!("pipeline {name}"))
        };
        // Separate PRECISE-math library for the double-single reduction.
        let dw_sum_arena = {
            let src = format!(
                "#include <metal_stdlib>\nusing namespace metal;\n{}\n{DW_SUM_ARENA_MSL}",
                rlxsl::dw::double_single_prelude(rlxsl::Lang::Msl)
            );
            let opts = crate::mtl::CompileOptions::new();
            opts.set_fast_math_enabled(false);
            let lib = dev
                .device
                .new_library_with_source(&src, &opts)
                .expect("rlx-metal: compile dw_sum_arena library");
            let f = lib
                .get_function("dw_sum_arena", None)
                .expect("dw_sum_arena");
            dev.device
                .new_compute_pipeline_state_with_function(&f)
                .expect("rlx-metal: dw_sum_arena pipeline")
        };
        let round_to_format = {
            let opts = crate::mtl::CompileOptions::new();
            opts.set_fast_math_enabled(false);
            let lib = dev
                .device
                .new_library_with_source(ROUND_TO_FORMAT_MSL, &opts)
                .expect("rlx-metal: compile round_to_format library");
            let f = lib
                .get_function("round_to_format", None)
                .expect("round_to_format");
            dev.device
                .new_compute_pipeline_state_with_function(&f)
                .expect("rlx-metal: round_to_format pipeline")
        };
        let (df_elementwise, df_matmul, df_sum) = {
            let src = format!(
                "#include <metal_stdlib>\nusing namespace metal;\n{}\n{DF_MSL}",
                rlxsl::dw::double_single_prelude(rlxsl::Lang::Msl)
            );
            let opts = crate::mtl::CompileOptions::new();
            opts.set_fast_math_enabled(false);
            let lib = dev
                .device
                .new_library_with_source(&src, &opts)
                .expect("rlx-metal: compile double-single library");
            let mk = |name: &str| {
                let f = lib.get_function(name, None).expect(name);
                dev.device
                    .new_compute_pipeline_state_with_function(&f)
                    .unwrap_or_else(|_| panic!("rlx-metal: {name} pipeline"))
            };
            (mk("df_elementwise"), mk("df_matmul"), mk("df_sum"))
        };
        Self {
            dw_sum_arena,
            round_to_format,
            df_elementwise,
            df_matmul,
            df_sum,
            sgemm: pipeline("sgemm"),
            sgemm_f16a: pipeline("sgemm_f16a"),
            sgemm_f16w: pipeline("sgemm_f16w"),
            sgemm_f16w_small_m: pipeline("sgemm_f16w_small_m"),
            sgemm_simd: pipeline("sgemm_simd"),
            sgemm_simd_bias: pipeline("sgemm_simd_bias"),
            sgemm_simd_4x4: pipeline("sgemm_simd_4x4"),
            bmm_simd_4x4: pipeline("bmm_simd_4x4"),
            bmm_simd_4x4_indexed: pipeline("bmm_simd_4x4_indexed"),
            bmm_simd_4x4_h: pipeline("bmm_simd_4x4_h"),
            sgemm_simd64: pipeline("sgemm_simd64"),
            sgemm_simd64_splitk: pipeline("sgemm_simd64_splitk"),
            zero_f32: pipeline("zero_f32"),
            sgemm_simd_4x4_bias: pipeline("sgemm_simd_4x4_bias"),
            hgemm_simd_4x4: pipeline("hgemm_simd_4x4"),
            hgemm_simd_4x4_bias: pipeline("hgemm_simd_4x4_bias"),
            bias_add_h: pipeline("bias_add_h"),
            gelu_inplace_h: pipeline("gelu_inplace_h"),
            gelu_approx_inplace_h: pipeline("gelu_approx_inplace_h"),
            silu_inplace_h: pipeline("silu_inplace_h"),
            relu_inplace_h: pipeline("relu_inplace_h"),
            sigmoid_inplace_h: pipeline("sigmoid_inplace_h"),
            tanh_inplace_h: pipeline("tanh_inplace_h"),
            exp_inplace_h: pipeline("exp_inplace_h"),
            log_inplace_h: pipeline("log_inplace_h"),
            sqrt_inplace_h: pipeline("sqrt_inplace_h"),
            rsqrt_inplace_h: pipeline("rsqrt_inplace_h"),
            rec_inplace_h: pipeline("rec_inplace_h"),
            neg_inplace_h: pipeline("neg_inplace_h"),
            abs_inplace_h: pipeline("abs_inplace_h"),
            sin_inplace_h: pipeline("sin_inplace_h"),
            cos_inplace_h: pipeline("cos_inplace_h"),
            tan_inplace_h: pipeline("tan_inplace_h"),
            atan_inplace_h: pipeline("atan_inplace_h"),
            round_inplace_h: pipeline("round_inplace_h"),
            layer_norm_h: pipeline("layer_norm_h"),
            fused_residual_ln_h: pipeline("fused_residual_ln_h"),
            fused_residual_rms_norm_h: pipeline("fused_residual_rms_norm_h"),
            rms_norm_h: pipeline("rms_norm_h"),
            softmax_lastax_h: pipeline("softmax_lastax_h"),
            reduce_axes_h: pipeline("reduce_axes_h"),
            elem_add_h: pipeline("elem_add_h"),
            elem_mul_h: pipeline("elem_mul_h"),
            elem_sub_h: pipeline("elem_sub_h"),
            elem_div_h: pipeline("elem_div_h"),
            elem_max_h: pipeline("elem_max_h"),
            elem_min_h: pipeline("elem_min_h"),
            elem_pow_h: pipeline("elem_pow_h"),
            gather_axis0_h: pipeline("gather_axis0_h"),
            gather_axis0_h_fidx: pipeline("gather_axis0_h_fidx"),
            narrow_lastax_h: pipeline("narrow_lastax_h"),
            sdpa_h: pipeline("sdpa_h"),
            fused_attn_block: pipeline("fused_attn_block"),
            rope_h: pipeline("rope_h"),
            round_bf16_f32: pipeline("round_bf16_f32"),
            bf16_unpack_f32: pipeline("bf16_unpack_f32"),
            cast_f32_to_f16: pipeline("cast_f32_to_f16"),
            cast_f16_to_f32: pipeline("cast_f16_to_f32"),
            copy_f32: pipeline("copy_f32"),
            copy4: pipeline("copy4"),
            dynamic_update_slice: pipeline("dynamic_update_slice"),
            sgemm_simd_padded: pipeline("sgemm_simd_padded"),
            sgemm_simd_padded_residual: pipeline("sgemm_simd_padded_residual"),
            sgemm_simd_padded_f16w: pipeline("sgemm_simd_padded_f16w"),
            sgemm_wide8x64_f16w: pipeline("sgemm_wide8x64_f16w"),
            gemv_f16w_splitk: pipeline("gemv_f16w_splitk"),
            gemv_bf16w_splitk: pipeline("gemv_bf16w_splitk"),
            gemv_bf16w_splitk8: pipeline("gemv_bf16w_splitk8"),
            gemv_bf16w_splitk8_n64: pipeline("gemv_bf16w_splitk8_n64"),
            sgemm_bf16w_small_m: pipeline("sgemm_bf16w_small_m"),
            gemv_bf16w_splitk8_rows: pipeline("gemv_bf16w_splitk8_rows"),
            gemv_bf16w_splitk8_n64_rows: pipeline("gemv_bf16w_splitk8_n64_rows"),
            gemv_f16w_kpart: pipeline("gemv_f16w_kpart"),
            gemv_zero_f32: pipeline("gemv_zero_f32"),
            sgemm_simd_padded_bias: pipeline("sgemm_simd_padded_bias"),
            sgemm_tiled: pipeline("sgemm_tiled"),
            bias_add: pipeline("bias_add"),
            gelu_inplace: pipeline("gelu_inplace"),
            gelu_inplace4: pipeline("gelu_inplace4"),
            gelu_approx_inplace: pipeline("gelu_approx_inplace"),
            gelu_approx_inplace4: pipeline("gelu_approx_inplace4"),
            gelu_approx_out4: pipeline("gelu_approx_out4"),
            silu_inplace: pipeline("silu_inplace"),
            silu_inplace4: pipeline("silu_inplace4"),
            silu_out4: pipeline("silu_out4"),
            binary_broadcast_rhs_col_f32: pipeline("binary_broadcast_rhs_col_f32"),
            binary_broadcast_rhs_col4: pipeline("binary_broadcast_rhs_col4"),
            binary_broadcast_rhs_row_f32: pipeline("binary_broadcast_rhs_row_f32"),
            binary_broadcast_rhs_row4: pipeline("binary_broadcast_rhs_row4"),
            binary_broadcast_rhs_scalar_f32: pipeline("binary_broadcast_rhs_scalar_f32"),
            binary_broadcast_rhs_scalar4: pipeline("binary_broadcast_rhs_scalar4"),
            binary_broadcast_1ax_f32: pipeline("binary_broadcast_1ax_f32"),
            binary_broadcast_1ax4: pipeline("binary_broadcast_1ax4"),
            fused_binary_activation_f32: pipeline("fused_binary_activation_f32"),
            fused_binary_activation4: pipeline("fused_binary_activation4"),
            fused_ternary_activation_f32: pipeline("fused_ternary_activation_f32"),
            fused_ternary_activation4: pipeline("fused_ternary_activation4"),
            layer_norm: pipeline("layer_norm"),
            rms_norm: pipeline("rms_norm"),
            l2_norm_lastdim: pipeline("l2_norm_lastdim"),
            rms_norm_mul_silu: pipeline("rms_norm_mul_silu"),
            elem_add: pipeline("elem_add"),
            elem_add4: pipeline("elem_add4"),
            elem_sub4: pipeline("elem_sub4"),
            binary_broadcast_f32: pipeline("binary_broadcast_f32"),
            binary_broadcast_h: pipeline("binary_broadcast_h"),
            binary_broadcast_1ax_h: pipeline("binary_broadcast_1ax_h"),
            binary_broadcast_rank2_f32: pipeline("binary_broadcast_rank2_f32"),
            binary_broadcast_rank24: pipeline("binary_broadcast_rank24"),
            elem_mul: pipeline("elem_mul"),
            elem_mul4: pipeline("elem_mul4"),
            elem_div4: pipeline("elem_div4"),
            gather_axis0: pipeline("gather_axis0"),
            narrow_lastax: pipeline("narrow_lastax"),
            narrow_lastax4: pipeline("narrow_lastax4"),
            split_lastax: pipeline("split_lastax"),
            split_lastax4: pipeline("split_lastax4"),
            fused_residual_ln: pipeline("fused_residual_ln"),
            fused_residual_rms_norm: pipeline("fused_residual_rms_norm"),
            ada_layer_norm: pipeline("ada_layer_norm"),
            ada_layer_norm_h: pipeline("ada_layer_norm_h"),
            gated_residual: pipeline("gated_residual"),
            gated_residual_h: pipeline("gated_residual_h"),
            ada_layer_norm_backward: pipeline("ada_layer_norm_backward"),
            ada_layer_norm_backward_h: pipeline("ada_layer_norm_backward_h"),
            gated_residual_backward: pipeline("gated_residual_backward"),
            gated_residual_backward_h: pipeline("gated_residual_backward_h"),
            sdpa: pipeline("sdpa"),
            sdpa_simd: pipeline("sdpa_simd"),
            sdpa_simd_h16: pipeline("sdpa_simd_h16"),
            sdpa_long: pipeline("sdpa_long"),
            sdpa_long_occpad: pipeline("sdpa_long_occpad"),
            sdpa_decode_m1: pipeline("sdpa_decode_m1"),
            sdpa_decode_m1_f16kv: pipeline("sdpa_decode_m1_f16kv"),
            sdpa_decode_m1_partial: pipeline("sdpa_decode_m1_partial"),
            sdpa_decode_m1_partial_f16kv: pipeline("sdpa_decode_m1_partial_f16kv"),
            sdpa_decode_m1_partial_hd: pipeline("sdpa_decode_m1_partial_hd"),
            sdpa_decode_m1_partial_hd_f16kv: pipeline("sdpa_decode_m1_partial_hd_f16kv"),
            sdpa_decode_m1_partial_hd_256: pipeline("sdpa_decode_m1_partial_hd_256"),
            sdpa_decode_m1_partial_hd_256_f16kv: pipeline("sdpa_decode_m1_partial_hd_256_f16kv"),
            sdpa_decode_m1_combine: pipeline("sdpa_decode_m1_combine"),
            sdpa_decode_m1_combine_256: pipeline("sdpa_decode_m1_combine_256"),
            sdpa_prefill_hd256: pipeline("sdpa_prefill_hd256"),
            sdpa_decode_m1_partial_w8a8: pipeline("sdpa_decode_m1_partial_w8a8"),
            kv_quant_i8: pipeline("kv_quant_i8"),
            kv_quant_i8_f16: pipeline("kv_quant_i8_f16"),
            sdpa_prefill_fa: pipeline("sdpa_prefill_fa"),
            sdpa_prefill_fa_mma: pipeline("sdpa_prefill_fa_mma"),
            sdpa_prefill_fa2_d128: pipeline("sdpa_prefill_fa2_d128"),
            sdpa_prefill_fa2_d64: pipeline("sdpa_prefill_fa2_d64"),
            sdpa_prefill_fa2w4_d128: pipeline("sdpa_prefill_fa2w4_d128"),
            sdpa_prefill_fa2w8_d128: pipeline("sdpa_prefill_fa2w8_d128"),
            sdpa_prefill_fa2m: FA2M_HEAD_DIMS.map(|d| {
                ["", "_m0", "_m1", "_m2"].map(|m| pipeline(&format!("sdpa_prefill_fa2m_d{d}{m}")))
            }),
            sdpa_prefill_fa3_d64: pipeline("sdpa_prefill_fa3_d64"),
            sdpa_prefill_fa3_d64_q64: pipeline("sdpa_prefill_fa3_d64_q64"),
            sdpa_fa_f32: pipeline("sdpa_fa_f32"),
            sdpa_splitk: pipeline("sdpa_splitk"),
            sdpa_fa2: pipeline("sdpa_fa2"),
            sdpa_mma: pipeline("sdpa_mma"),
            argreduce: pipeline("argreduce"),
            argreduce_lastaxis: pipeline("argreduce_lastaxis"),
            vq_assign: pipeline("vq_assign"),
            umap_knn_topk: pipeline("umap_knn_topk"),
            sample_logits: pipeline("sample_logits"),
            rng_normal_philox: pipeline("rng_normal_philox"),
            rng_uniform_philox: pipeline("rng_uniform_philox"),
            rng_fill_zero: pipeline("rng_fill_zero"),
            dequant_matmul_int8: pipeline("dequant_matmul_int8"),
            dequant_matmul_int4: pipeline("dequant_matmul_int4"),
            dequant_matmul_fp8: pipeline("dequant_matmul_fp8"),
            dequant_matmul_nvfp4: pipeline("dequant_matmul_nvfp4"),
            dequant_matmul_mxfp4x2: pipeline("dequant_matmul_mxfp4x2"),
            dequant_matmul_mlx_gemv: pipeline("dequant_matmul_mlx_gemv"),
            dequant_matmul_mlx_gemm: pipeline("dequant_matmul_mlx_gemm"),
            grouped_dequant_matmul_mlx_gemv: pipeline("grouped_dequant_matmul_mlx_gemv"),
            grouped_dequant_matmul_mlx_gemm: pipeline("grouped_dequant_matmul_mlx_gemm"),
            rope: pipeline("rope"),
            fused_swiglu: pipeline("fused_swiglu"),
            fused_swiglu_h: pipeline("fused_swiglu_h"),
            elementwise_region: pipeline("elementwise_region"),
            batch_elementwise_region: pipeline("batch_elementwise_region"),
            fused_swiglu_cast_f32_to_f16: pipeline("fused_swiglu_cast_f32_to_f16"),
            fused_swiglu_cast_f16_to_f32: pipeline("fused_swiglu_cast_f16_to_f32"),
            concat_segment_lastax: pipeline("concat_segment_lastax"),
            concat_segment_lastax4: pipeline("concat_segment_lastax4"),
            concat_lastax_multi: pipeline("concat_lastax_multi"),
            concat_lastax_multi4: pipeline("concat_lastax_multi4"),
            concat_segment_lastax_h: pipeline("concat_segment_lastax_h"),
            concat_midaxis_seg: pipeline("concat_midaxis_seg"),
            copy_f32x4: pipeline("copy_f32x4"),
            concat_midaxis_seg_h: pipeline("concat_midaxis_seg_h"),
            concat_midaxis_seg_f32_to_f16: pipeline("concat_midaxis_seg_f32_to_f16"),
            concat_midaxis_seg_f16_to_f32: pipeline("concat_midaxis_seg_f16_to_f32"),
            elem_sub: pipeline("elem_sub"),
            elem_div: pipeline("elem_div"),
            elem_max: pipeline("elem_max"),
            elem_min: pipeline("elem_min"),
            elem_pow: pipeline("elem_pow"),
            elem_binop: pipeline("elem_binop"),
            elem_binop_h: pipeline("elem_binop_h"),
            elem_compare: pipeline("elem_compare"),
            elem_compare_bcast: pipeline("elem_compare_bcast"),
            elem_where: pipeline("elem_where"),
            elem_where_bcast: pipeline("elem_where_bcast"),
            elem_fma: pipeline("elem_fma"),
            relu_backward: pipeline("relu_backward"),
            activation_backward: pipeline("activation_backward"),
            complex_norm_sq: pipeline("complex_norm_sq"),
            complex_norm_sq_backward: pipeline("complex_norm_sq_backward"),
            conjugate_c64: pipeline("conjugate_c64"),
            fft_butterfly_stage: pipeline("fft_butterfly_stage"),
            fake_quantize_fixed: pipeline("fake_quantize_fixed"),
            fake_quantize_perbatch: pipeline("fake_quantize_perbatch"),
            reduce_axes: pipeline("reduce_axes"),
            reduce_axes_sum_simd: pipeline("reduce_axes_sum_simd"),
            topk_lastax: pipeline("topk_lastax"),
            grouped_matmul: pipeline("grouped_matmul"),
            grouped_gemv_splitk: pipeline("grouped_gemv_splitk"),
            grouped_gemv_splitk_bt: pipeline("grouped_gemv_splitk_bt"),
            gemv_f32_splitk: pipeline("gemv_f32_splitk"),
            gemv_f32_splitk_rows: pipeline("gemv_f32_splitk_rows"),
            gemv_small_n_f32: pipeline("gemv_small_n_f32"),
            scatter_add_zero: pipeline("scatter_add_zero"),
            scatter_add_accumulate: pipeline("scatter_add_accumulate"),
            transpose_nd: pipeline("transpose_nd"),
            transpose_nd_h: pipeline("transpose_nd_h"),
            transpose_2d_f32: pipeline("transpose_2d_f32"),
            transpose_2d_tiled_f32: pipeline("transpose_2d_tiled_f32"),
            transpose_last2_batched_f32: pipeline("transpose_last2_batched_f32"),
            transpose_last2_batched_tiled_f32: pipeline("transpose_last2_batched_tiled_f32"),
            transpose_swap12_batched_trail_f32: pipeline("transpose_swap12_batched_trail_f32"),
            transpose_swap12_batched_trail_tiled_f32: pipeline(
                "transpose_swap12_batched_trail_tiled_f32",
            ),
            transpose_swap12_trail_rows_f32: pipeline("transpose_swap12_trail_rows_f32"),
            gather_axis: pipeline("gather_axis"),
            pool2d: pipeline("pool2d"),
            pool3d: pipeline("pool3d"),
            maxpool2d_backward: pipeline("maxpool2d_backward"),
            conv2d_backward_input: pipeline("conv2d_backward_input"),
            conv2d_backward_weight: pipeline("conv2d_backward_weight"),
            conv2d_backward_weight_partial: pipeline("conv2d_backward_weight_partial"),
            conv2d_backward_weight_reduce: pipeline("conv2d_backward_weight_reduce"),
            maxpool3d_backward: pipeline("maxpool3d_backward"),
            conv3d_backward_input: pipeline("conv3d_backward_input"),
            conv3d_backward_weight: pipeline("conv3d_backward_weight"),
            conv2d: pipeline("conv2d"),
            conv2d_sg: pipeline("conv2d_sg"),
            depthwise_conv1d_bsc: pipeline("depthwise_conv1d_bsc"),
            conv2d_w1: pipeline("conv2d_w1"),
            layer_norm2d: pipeline("layer_norm2d"),
            group_norm_stats: pipeline("group_norm_stats"),
            group_norm_stats_h: pipeline("group_norm_stats_h"),
            group_norm_apply: pipeline("group_norm_apply"),
            group_norm_apply_h: pipeline("group_norm_apply_h"),
            resize_nearest_2x: pipeline("resize_nearest_2x"),
            conv_transpose2d: pipeline("conv_transpose2d"),
            conv3d: pipeline("conv3d"),
            conv3d_gemm: pipeline("conv3d_gemm"),
            conv3d_gemm_c: pipeline("conv3d_gemm_c"),
            conv3d_h: pipeline("conv3d_h"),
            conv3d_gemm_h: pipeline("conv3d_gemm_h"),
            conv3d_gemm_c_h: pipeline("conv3d_gemm_c_h"),
            conv_transpose3d: pipeline("conv_transpose3d"),
            conv_transpose3d_h: pipeline("conv_transpose3d_h"),
            conv_transpose3d_k2s2: pipeline("conv_transpose3d_k2s2"),
            conv_transpose3d_k2s2_h: pipeline("conv_transpose3d_k2s2_h"),
            relu_inplace: pipeline("relu_inplace"),
            sigmoid_inplace: pipeline("sigmoid_inplace"),
            tanh_inplace: pipeline("tanh_inplace"),
            exp_inplace: pipeline("exp_inplace"),
            log_inplace: pipeline("log_inplace"),
            sqrt_inplace: pipeline("sqrt_inplace"),
            rsqrt_inplace: pipeline("rsqrt_inplace"),
            rec_inplace: pipeline("rec_inplace"),
            neg_inplace: pipeline("neg_inplace"),
            abs_inplace: pipeline("abs_inplace"),
            round_inplace: pipeline("round_inplace"),
            sin_inplace: pipeline("sin_inplace"),
            cos_inplace: pipeline("cos_inplace"),
            tan_inplace: pipeline("tan_inplace"),
            atan_inplace: pipeline("atan_inplace"),
            softmax_lastax: pipeline("softmax_lastax"),
            softmax_lastax_out: pipeline("softmax_lastax_out"),
            softmax_lastax_add: pipeline("softmax_lastax_add"),
            softmax_lastax_add_h: pipeline("softmax_lastax_add_h"),
            softmax_lastax_causal: pipeline("softmax_lastax_causal"),
            softmax_cross_entropy_dense: pipeline("softmax_cross_entropy_dense"),
            softmax_cross_entropy_with_logits: pipeline("softmax_cross_entropy_with_logits"),
            softmax_cross_entropy_backward: pipeline("softmax_cross_entropy_backward"),
            fft_radix2_full_f32: pipeline("fft_radix2_full_f32"),
            #[cfg(feature = "native-gpu-fft")]
            fft_radix2_full_big_f32: pipeline("fft_radix2_full_big_f32"),
            #[cfg(feature = "native-gpu-fft")]
            fft_radix4_full_f32: pipeline("fft_radix4_full_f32"),
            #[cfg(feature = "native-gpu-fft")]
            fft_radix8_full_f32: pipeline("fft_radix8_full_f32"),
            #[cfg(feature = "native-gpu-fft")]
            fft_radix16_full_f32: pipeline("fft_radix16_full_f32"),
            fft_bit_reverse_f32: pipeline("fft_bit_reverse_f32"),
            fft_inner_f32: pipeline("fft_inner_f32"),
            fft_outer_r4_f32: pipeline("fft_outer_r4_f32"),
            fft_outer_r2_f32: pipeline("fft_outer_r2_f32"),
            gated_delta_net: pipeline("gated_delta_net"),
            gated_delta_net_sg: pipeline("gated_delta_net_sg"),
            gated_delta_net_sg64: pipeline("gated_delta_net_sg64"),
            gated_delta_net_backward: pipeline("gated_delta_net_backward"),
            selective_scan: pipeline("selective_scan"),
            lstm: pipeline("lstm"),
            lstm_input_proj: pipeline("lstm_input_proj"),
            gru: pipeline("gru"),
            rnn: pipeline("rnn"),
            mamba2: pipeline("mamba2"),
            dequant_gguf: pipeline("dequant_gguf"),
            q4k_mv_f32: pipeline("q4k_mv_f32"),
            q3k_mv_f32: pipeline("q3k_mv_f32"),
            q6k_mv_f32: pipeline("q6k_mv_f32"),
            q6k_mv_f32_sg: pipeline("q6k_mv_f32_sg"),
            q8_0_mv_f32_sg: pipeline("q8_0_mv_f32_sg"),
            nvfp4_mm_f32_tm4: pipeline("nvfp4_mm_f32_tm4"),
            nvfp4_mm_f32_tm8: pipeline("nvfp4_mm_f32_tm8"),
            nvfp4_mm_f32_sg: pipeline("nvfp4_mm_f32_sg"),
            moe_route_count_u32: pipeline("moe_route_count_u32"),
            moe_route_scatter_u32: pipeline("moe_route_scatter_u32"),
            q8_0_mm_grouped_f32_sg: pipeline("q8_0_mm_grouped_f32_sg"),
            nvfp4_mm_grouped_f32_sg: pipeline("nvfp4_mm_grouped_f32_sg"),
            fp8b128_mv_f32_sg: pipeline("fp8b128_mv_f32_sg"),
            q4_0_mv_f32_sg: pipeline("q4_0_mv_f32_sg"),
            q4_1_mv_f32_sg: pipeline("q4_1_mv_f32_sg"),
            q3k_mv_f32_sg: pipeline("q3k_mv_f32_sg"),
            q1_0_mv_f32: pipeline("q1_0_mv_f32"),
            q1_0_mv_f32_sg: pipeline("q1_0_mv_f32_sg"),
            ptq1_0_mv_f32_sg: pipeline("ptq1_0_mv_f32_sg"),
            ptq1_0_mv_f32_sg_fp: pipeline("ptq1_0_mv_f32_sg_fp"),
            q1_0_dual_mv_f32_sg: pipeline("q1_0_dual_mv_f32_sg"),
            q1_0_mm_f32: pipeline("q1_0_mm_f32"),
            q2_0_mv_f32: pipeline("q2_0_mv_f32"),
            q2_0_mv_f32_sg: pipeline("q2_0_mv_f32_sg"),
            g8_0_mv_f32_sg: pipeline("g8_0_mv_f32_sg"),
            q2_0_dual_mv_f32_sg: pipeline("q2_0_dual_mv_f32_sg"),
            q2_0_mm_f32: pipeline("q2_0_mm_f32"),
            q4_0_mv_f32: pipeline("q4_0_mv_f32"),
            q4_1_mv_f32: pipeline("q4_1_mv_f32"),
            q8_0_mv_f32: pipeline("q8_0_mv_f32"),
            nvfp4_mv_f32: pipeline("nvfp4_mv_f32"),
            q8_0_mv_routed_f32: pipeline("q8_0_mv_routed_f32"),
            nvfp4_mv_routed_f32: pipeline("nvfp4_mv_routed_f32"),
            iq4_xs_mv_f32_sg: pipeline("iq4_xs_mv_f32_sg"),
            bf16_mv_f32_sg: pipeline("bf16_mv_f32_sg"),
            bf16_mm_f32_sg: pipeline("bf16_mm_f32_sg"),
            gather_elements_b32: pipeline("gather_elements_b32"),
            q5k_mv_routed_f32: pipeline("q5k_mv_routed_f32"),
            q5k_mv_routed_f32_sg: pipeline("q5k_mv_routed_f32_sg"),
            q3k_mv_routed_f32: pipeline("q3k_mv_routed_f32"),
            iq4_nl_mv_routed_f32: pipeline("iq4_nl_mv_routed_f32"),
            mxfp4_mv_routed_f32: pipeline("mxfp4_mv_routed_f32"),
            q2_0_g64_mv_routed_f32: pipeline("q2_0_g64_mv_routed_f32"),
            iq2_xxs_mv_routed_f32: pipeline("iq2_xxs_mv_routed_f32"),
            iq2_xs_mv_routed_f32: pipeline("iq2_xs_mv_routed_f32"),
            iq2_s_mv_routed_f32: pipeline("iq2_s_mv_routed_f32"),
            iq3_xxs_mv_routed_f32: pipeline("iq3_xxs_mv_routed_f32"),
            iq3_s_mv_routed_f32: pipeline("iq3_s_mv_routed_f32"),
            iq1_s_mv_routed_f32: pipeline("iq1_s_mv_routed_f32"),
            iq1_m_mv_routed_f32: pipeline("iq1_m_mv_routed_f32"),
            bf16_mv_routed_f32: pipeline("bf16_mv_routed_f32"),
            iq4_nl_mv_f32: pipeline("iq4_nl_mv_f32"),
            iq2_xxs_mv_f32: pipeline("iq2_xxs_mv_f32"),
            synth_matmul_codebook: pipeline("synth_matmul_codebook"),
            gemm_rb_bias: pipeline("gemm_rb_bias"),
            synth_reconstruct_nk: pipeline("synth_reconstruct_nk"),
            synth_bwd_dx: pipeline("synth_bwd_dx"),
            synth_bwd_codebook: pipeline("synth_bwd_codebook"),
            synth_matmul_codebook_mm: pipeline("synth_matmul_codebook_mm"),
            synth_matmul_codebook_h: pipeline("synth_matmul_codebook_h"),
            synth_matmul_codebook_mm_h: pipeline("synth_matmul_codebook_mm_h"),
            synth_matmul_codebook_tiled: pipeline("synth_matmul_codebook_tiled"),
            synth_matmul_codebook_tiled_h: pipeline("synth_matmul_codebook_tiled_h"),
            synth_reconstruct: pipeline("synth_reconstruct"),
            synth_reconstruct_h: pipeline("synth_reconstruct_h"),
            spline_activation: pipeline("spline_activation"),
            spline_activation_backward_x: pipeline("spline_activation_backward_x"),
            spline_activation_backward_coeff: pipeline("spline_activation_backward_coeff"),
            iq2_xs_mv_f32: pipeline("iq2_xs_mv_f32"),
            iq2_s_mv_f32: pipeline("iq2_s_mv_f32"),
            iq3_xxs_mv_f32: pipeline("iq3_xxs_mv_f32"),
            iq3_s_mv_f32: pipeline("iq3_s_mv_f32"),
            iq3_xxs_mv_f32_sg: pipeline("iq3_xxs_mv_f32_sg"),
            iq3_s_mv_f32_sg: pipeline("iq3_s_mv_f32_sg"),
            iq1_s_mv_f32: pipeline("iq1_s_mv_f32"),
            iq1_m_mv_f32: pipeline("iq1_m_mv_f32"),
            q4k_mv_f32_sg: pipeline("q4k_mv_f32_sg"),
            q5k_mv_f32: pipeline("q5k_mv_f32"),
            q5k_mv_f32_sg: pipeline("q5k_mv_f32_sg"),
            q2k_mv_f32: pipeline("q2k_mv_f32"),
            q4k_mm_f32: pipeline("q4k_mm_f32"),
            q4k_mm_f32_xs: pipeline("q4k_mm_f32_xs"),
            q5k_mm_f32_xs: pipeline("q5k_mm_f32_xs"),
            q6k_mm_f32_xs: pipeline("q6k_mm_f32_xs"),
            q8_0_mm_f32_xs: pipeline("q8_0_mm_f32_xs"),
            q8_0_mm_f32_sg: pipeline("q8_0_mm_f32_sg"),
            q6k_mm_f32: pipeline("q6k_mm_f32"),
            q4k_swiglu_mv_f32: pipeline("q4k_swiglu_mv_f32"),
            q4k_swiglu_mv_f32_sg: pipeline("q4k_swiglu_mv_f32_sg"),
            q4k_gelu_mv_f32_sg: pipeline("q4k_gelu_mv_f32_sg"),
            q4k_gelu_mv_f32: pipeline("q4k_gelu_mv_f32"),
            q5_0_swiglu_mv_f32: pipeline("q5_0_swiglu_mv_f32"),
            q5_0_gelu_mv_f32: pipeline("q5_0_gelu_mv_f32"),
            q4k_mv_residual_f32: pipeline("q4k_mv_residual_f32"),
            q4k_mv_residual_f32_sg: pipeline("q4k_mv_residual_f32_sg"),
            q6k_mv_residual_f32_sg: pipeline("q6k_mv_residual_f32_sg"),
            q6k_mv_residual_f32: pipeline("q6k_mv_residual_f32"),
            q5_0_mv_residual_f32: pipeline("q5_0_mv_residual_f32"),
            q1_0_swiglu_mv_f32: pipeline("q1_0_swiglu_mv_f32"),
            q1_0_swiglu_mv_f32_sg: pipeline("q1_0_swiglu_mv_f32_sg"),
            q1_0_mv_residual_f32: pipeline("q1_0_mv_residual_f32"),
            q1_0_mv_residual_f32_sg: pipeline("q1_0_mv_residual_f32_sg"),
            q2_0_swiglu_mv_f32: pipeline("q2_0_swiglu_mv_f32"),
            q2_0_swiglu_mv_f32_sg: pipeline("q2_0_swiglu_mv_f32_sg"),
            q2_0_mv_residual_f32: pipeline("q2_0_mv_residual_f32"),
            q2_0_mv_residual_f32_sg: pipeline("q2_0_mv_residual_f32_sg"),
            rms_norm_bwd: pipeline("rms_norm_bwd"),
            rms_norm_bwd_param: pipeline("rms_norm_bwd_param"),
            rms_norm_bwd_inv_r_f32: pipeline("rms_norm_bwd_inv_r_f32"),
            rms_norm_bwd_param_reduce_f32: pipeline("rms_norm_bwd_param_reduce_f32"),
            layer_norm_bwd: pipeline("layer_norm_bwd"),
            layer_norm_bwd_gamma: pipeline("layer_norm_bwd_gamma"),
            layer_norm_bwd_stats_f32: pipeline("layer_norm_bwd_stats_f32"),
            layer_norm_bwd_gamma_reduce_f32: pipeline("layer_norm_bwd_gamma_reduce_f32"),
            layer_norm_bwd_gamma_reduce_simd: pipeline("layer_norm_bwd_gamma_reduce_simd"),
            group_norm_bwd_input: pipeline("group_norm_bwd_input"),
            group_norm_bwd_gamma: pipeline("group_norm_bwd_gamma"),
            group_norm_bwd_beta: pipeline("group_norm_bwd_beta"),
            rope_bwd: pipeline("rope_bwd"),
            cumsum_fwd: pipeline("cumsum_fwd"),
            cum_scan: pipeline("cum_scan"),
            cumsum_bwd: pipeline("cumsum_bwd"),
            im2col_group: pipeline("im2col_group"),
            im2col_group_w1: pipeline("im2col_group_w1"),
            conv2d_bwd_weight_gemm: pipeline("conv2d_bwd_weight_gemm"),
            conv2d_bwd_weight_gemm_4x4: pipeline("conv2d_bwd_weight_gemm_4x4"),
            attn_bwd_scores_f32: pipeline("attn_bwd_scores_f32"),
            attn_bwd_dp_f32: pipeline("attn_bwd_dp_f32"),
            attn_bwd_ds_f32: pipeline("attn_bwd_ds_f32"),
            attn_bwd_dv_f32: pipeline("attn_bwd_dv_f32"),
            attn_bwd_dq_f32: pipeline("attn_bwd_dq_f32"),
            attn_bwd_dk_f32: pipeline("attn_bwd_dk_f32"),
            attn_bwd_scores_batched_f32: pipeline("attn_bwd_scores_batched_f32"),
            attn_bwd_dp_batched_f32: pipeline("attn_bwd_dp_batched_f32"),
            attn_bwd_ds_batched_f32: pipeline("attn_bwd_ds_batched_f32"),
            attn_bwd_dv_batched_f32: pipeline("attn_bwd_dv_batched_f32"),
            attn_bwd_dq_batched_f32: pipeline("attn_bwd_dq_batched_f32"),
            attn_bwd_dk_batched_f32: pipeline("attn_bwd_dk_batched_f32"),
            attn_bwd_fused_f32: pipeline("attn_bwd_fused_f32"),
            gather_bwd_zero: pipeline("gather_bwd_zero"),
            gather_bwd_acc: pipeline("gather_bwd_acc"),
            gaussian_splat_rasterize: pipeline("gaussian_splat_rasterize"),
            gaussian_splat_rasterize_linear: pipeline("gaussian_splat_rasterize_linear"),
            gaussian_splat_rasterize_linear_traced: pipeline(
                "gaussian_splat_rasterize_linear_traced",
            ),
            gaussian_splat_rasterize_backward_linear: pipeline(
                "gaussian_splat_rasterize_backward_linear",
            ),
            gaussian_splat_adam_step: pipeline("gaussian_splat_adam_step"),
            gaussian_splat_mse_loss_grad: pipeline("gaussian_splat_mse_loss_grad"),
            gaussian_splat_ssim_stats: pipeline("gaussian_splat_ssim_stats"),
            gaussian_splat_blended_loss_grad: pipeline("gaussian_splat_blended_loss_grad"),
            gaussian_splat_project_training: pipeline("gaussian_splat_project_training"),
            gaussian_splat_geometry_backward: pipeline("gaussian_splat_geometry_backward"),
            gaussian_splat_scene_grad_projection: pipeline("gaussian_splat_scene_grad_projection"),
            gaussian_splat_splat_color_backward: pipeline("gaussian_splat_splat_color_backward"),
            gaussian_splat_emit_tile_keys: pipeline("gaussian_splat_emit_tile_keys"),
            gaussian_splat_project_screen_ellipse: pipeline(
                "gaussian_splat_project_screen_ellipse",
            ),
            gaussian_splat_emit_tile_keys_conic: pipeline("gaussian_splat_emit_tile_keys_conic"),
            gaussian_splat_bin_histogram: pipeline("gaussian_splat_bin_histogram"),
            gaussian_splat_bin_copy_counts: pipeline("gaussian_splat_bin_copy_counts"),
            gaussian_splat_bin_prefix_sum: pipeline("gaussian_splat_bin_prefix_sum"),
            gaussian_splat_bin_scatter: pipeline("gaussian_splat_bin_scatter"),
            gaussian_splat_build_tile_ranges: pipeline("gaussian_splat_build_tile_ranges"),
            gaussian_splat_pack_grads: pipeline("gaussian_splat_pack_grads"),
            scalar_acts: build_scalar_act_kernels(&pipeline),
            iq_grid_lut: build_iq_grid_lut(
                &metal_device()
                    .expect("rlx-metal: no Metal device for IQ grid LUT staging")
                    .device,
            ),
            library,
        }
    }

    /// Device buffer holding the IQ grid LUTs (see field docs).
    pub fn iq_grid_buffer(&self) -> &Buffer {
        &self.iq_grid_lut
    }

    /// Dump compiled-pipeline occupancy characteristics for the training-hot
    /// kernels (`RLX_METAL_KERNEL_STATS=1`). Reports, per kernel:
    ///   maxTG   = maxTotalThreadsPerThreadgroup — the register-limited ceiling
    ///             on threads/threadgroup (low ⇒ high register pressure).
    ///   simdW   = threadExecutionWidth (32 on Apple).
    ///   tgMem   = staticThreadgroupMemoryLength (bytes) — more ⇒ fewer
    ///             concurrent threadgroups per core (occupancy).
    ///   dispatch= threads/threadgroup we actually launch → occupancy vs maxTG.
    pub fn dump_stats(&self) {
        let rows: &[(&str, &ComputePipelineState, u64)] = &[
            // (name, pipeline, threads/threadgroup we dispatch)
            ("sdpa (serial softmax)", &self.sdpa, 32),
            ("sdpa_simd (parallel)", &self.sdpa_simd, 32),
            ("sdpa_simd_h16 (f16 scores)", &self.sdpa_simd_h16, 32),
            ("sdpa_long (baseline fwd, seq>64)", &self.sdpa_long, 64),
            (
                "sdpa_long_occpad (same work +20KB tg)",
                &self.sdpa_long_occpad,
                64,
            ),
            ("sdpa_splitk (V1 split-K)", &self.sdpa_splitk, 32),
            ("sdpa_fa2 (V2 flash-tile)", &self.sdpa_fa2, 64),
            ("sdpa_mma (V3 simdgroup)", &self.sdpa_mma, 32),
            (
                "attn_bwd_dv_batched (6-pass bwd)",
                &self.attn_bwd_dv_batched_f32,
                64,
            ),
            (
                "attn_bwd_dq_batched (6-pass bwd)",
                &self.attn_bwd_dq_batched_f32,
                64,
            ),
            (
                "attn_bwd_fused (Level 2 fused bwd)",
                &self.attn_bwd_fused_f32,
                64,
            ),
            ("sgemm_simd_4x4", &self.sgemm_simd_4x4, 64),
            ("sgemm_simd", &self.sgemm_simd, 64),
            ("sgemm_tiled", &self.sgemm_tiled, 256),
            ("layer_norm (fwd)", &self.layer_norm, 128),
            ("layer_norm_bwd (dx)", &self.layer_norm_bwd, 128),
            (
                "layer_norm_bwd_gamma_reduce_f32 (serial)",
                &self.layer_norm_bwd_gamma_reduce_f32,
                128,
            ),
            (
                "layer_norm_bwd_gamma_reduce_simd",
                &self.layer_norm_bwd_gamma_reduce_simd,
                32,
            ),
            ("reduce_axes (serial)", &self.reduce_axes, 256),
            ("reduce_axes_sum_simd", &self.reduce_axes_sum_simd, 32),
            (
                "attn_bwd_scores_batched",
                &self.attn_bwd_scores_batched_f32,
                64,
            ),
            ("attn_bwd_ds_batched", &self.attn_bwd_ds_batched_f32, 256),
            ("gather_axis0 (embed fwd)", &self.gather_axis0, 64),
            (
                "scatter_add_accumulate (embed bwd)",
                &self.scatter_add_accumulate,
                64,
            ),
            ("softmax_lastax (lm head)", &self.softmax_lastax, 256),
            (
                "softmax_cross_entropy_dense",
                &self.softmax_cross_entropy_dense,
                256,
            ),
        ];
        eprintln!("[kernel-stats] compiled-pipeline occupancy (Apple SIMD width 32):");
        eprintln!(
            "  {:42}  {:>6} {:>6} {:>7}  {:>8}  {:>6}",
            "kernel", "maxTG", "simdW", "tgMem", "dispatch", "occ%"
        );
        for (name, p, disp) in rows {
            let maxtg = p.max_total_threads_per_threadgroup();
            let simdw = p.thread_execution_width();
            let tgmem = p.static_threadgroup_memory_length();
            let occ = if maxtg > 0 {
                (*disp as f64) / (maxtg as f64) * 100.0
            } else {
                0.0
            };
            eprintln!(
                "  {:42}  {:>6} {:>6} {:>6}B  {:>8} {:>6.1}",
                name, maxtg, simdw, tgmem, disp, occ
            );
        }
    }
}

/// Concatenate every IQ LUT into one shared Metal buffer in the layout
/// declared at the top of `dequant_gguf.msl`. Offsets must match the
/// `IQ_GRID_OFF_*` constants.
fn build_iq_grid_lut(device: &crate::mtl::DeviceRef) -> Buffer {
    use rlx_gguf::iq_grids::{
        IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
        KSIGNS_IQ2XS,
    };

    let mut bytes = Vec::with_capacity(33_944);
    // KMASK_IQ2XS (8) | KSIGNS_IQ2XS (128).
    bytes.extend_from_slice(&KMASK_IQ2XS);
    bytes.extend_from_slice(&KSIGNS_IQ2XS);
    // Each u64/u32 grid entry is stored little-endian — matches the
    // `to_le_bytes` cast used by the CPU kernel.
    for v in IQ2XXS_GRID.iter() {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for v in IQ2XS_GRID.iter() {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for v in IQ2S_GRID.iter() {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for v in IQ3XXS_GRID.iter() {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for v in IQ3S_GRID.iter() {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for v in IQ1S_GRID.iter() {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    device.new_buffer_with_data(
        bytes.as_ptr() as *const _,
        bytes.len() as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

/// Get or compile the global kernel library.
pub fn kernels() -> &'static Kernels {
    static K: OnceLock<Kernels> = OnceLock::new();
    let k = K.get_or_init(Kernels::new);
    if rlx_ir::env::flag("RLX_METAL_KERNEL_STATS") {
        static ONCE: OnceLock<()> = OnceLock::new();
        ONCE.get_or_init(|| k.dump_stats());
    }
    k
}

/// Force MSL/metallib + pipeline state init (call once at process load).
pub fn prewarm() -> &'static Kernels {
    kernels()
}

/// Buffer indices each kernel declares, parsed from the assembled MSL.
///
/// Feeds `mtl::bind_validate`, which cross-checks these against what an encoder
/// actually bound. Metal's own pipeline reflection would be the natural source,
/// but requesting it (`MTLPipelineOptionArgumentInfo`) perturbs pipeline
/// creation badly enough to abort unrelated encoders, so we read the signatures
/// straight from the source we compiled.
///
/// Limitation vs real reflection: this cannot tell whether an argument survived
/// optimisation. A declared-but-unused buffer would be reported active here and
/// flagged if unbound. In practice these kernels don't carry unused parameters,
/// and a false positive is loud and immediate rather than silent.
pub(crate) fn declared_buffer_indices(kernel: &str) -> Option<std::collections::BTreeSet<u64>> {
    use std::collections::{BTreeSet, HashMap};
    use std::sync::OnceLock;
    static TABLE: OnceLock<HashMap<String, BTreeSet<u64>>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let src = msl_source();
        let mut out: HashMap<String, BTreeSet<u64>> = HashMap::new();
        let mut rest = src.as_str();
        while let Some(pos) = rest.find("kernel void ") {
            rest = &rest[pos + "kernel void ".len()..];
            let Some(paren) = rest.find('(') else { break };
            let name = rest[..paren].trim().to_string();
            // Parameter list ends at the closing paren before the body.
            let body = rest.find(") {").unwrap_or(rest.len().min(4096));
            let params = &rest[paren..body.max(paren)];
            let mut idxs = BTreeSet::new();
            let mut scan = params;
            while let Some(b) = scan.find("[[buffer(") {
                scan = &scan[b + "[[buffer(".len()..];
                if let Some(close) = scan.find(')')
                    && let Ok(i) = scan[..close].trim().parse::<u64>()
                {
                    idxs.insert(i);
                }
            }
            if !name.is_empty() {
                out.insert(name, idxs);
            }
        }
        out
    });
    table.get(kernel).cloned()
}

#[cfg(test)]
mod msl_audit_tests {
    /// Every `kernel void NAME(` in the assembled source, in declaration order,
    /// plus the kernels `DQ_MV_ROUTED(NAME, …)` invocations stamp out (the
    /// macro body's own `kernel void NAME(` is a parameter, not a kernel).
    fn kernel_names(src: &str) -> Vec<String> {
        src.lines()
            .filter(|l| !l.trim_end().ends_with('\\'))
            .filter_map(|l| {
                let l = l.trim();
                l.strip_prefix("kernel void ")
                    .and_then(|rest| rest.split('(').next())
                    .or_else(|| {
                        l.strip_prefix("DQ_MV_ROUTED(")
                            .and_then(|rest| rest.split(',').next())
                    })
            })
            .map(|n| n.trim().to_string())
            .filter(|n| !n.is_empty())
            .collect()
    }

    /// The first `[[buffer(0)]]` parameter of `name`, as written.
    fn buffer0_decl(src: &str, name: &str) -> Option<String> {
        let start = src.find(&format!("kernel void {name}("))?;
        let tail = &src[start..];
        let end = tail.find(") {").unwrap_or(tail.len().min(2000));
        tail[..end]
            .lines()
            .find(|l| l.contains("[[buffer(0)]]"))
            .map(|l| l.trim().trim_end_matches(',').to_string())
    }

    /// The whole MSL blob must compile, and every kernel it declares must be
    /// retrievable by name.
    ///
    /// The source is assembled at *runtime* from string constants plus
    /// generated fragments, so nothing checks it until a pipeline is first
    /// built — a syntax error, or a kernel referencing a helper that moved,
    /// ships fine and fails on first use of that one op. Compiling the whole
    /// thing here moves that to the gate.
    #[test]
    fn msl_source_compiles_and_all_kernels_resolve() {
        let Some(dev) = crate::device::metal_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let src = super::msl_source();
        let opts = crate::mtl::CompileOptions::new();
        let lib = match dev.device.new_library_with_source(&src, &opts) {
            Ok(l) => l,
            Err(e) => panic!("assembled MSL failed to compile: {e}"),
        };

        let names = kernel_names(&src);
        assert!(
            names.len() > 100,
            "kernel scrape found only {} — parser is out of date, not the source",
            names.len()
        );
        let missing: Vec<&String> = names
            .iter()
            .filter(|n| lib.get_function(n, None).is_err())
            .collect();
        assert!(missing.is_empty(), "declared but unresolvable: {missing:?}");
    }

    /// The kernels `icb.rs` encodes must keep the buffer-0 ABI that encoder
    /// assumes.
    ///
    /// Two conventions coexist in this file: "arena-base" takes
    /// `device char* arena` plus explicit `ulong` byte offsets, and
    /// "offset-pointer" takes a typed pointer already offset to the data. They
    /// are indistinguishable by name, and `icb.rs` binds by *index*, so moving
    /// a kernel from one to the other silently shifts every later index — the
    /// unbound one reads 0, `len` comes back 0, and the dispatch writes
    /// nothing. That is a real bug this repo shipped. If this test fails,
    /// update the matching arm in `icb.rs` rather than the expectation here.
    #[test]
    fn icb_encoded_kernels_keep_their_buffer0_abi() {
        let src = super::msl_source();
        // (kernel, buffer-0 is the arena base rather than a typed data pointer)
        let expected: &[(&str, bool)] = &[
            ("elem_add", true),
            ("elem_mul", true),
            ("copy_f32", true),
            ("gelu_inplace", true),
            ("narrow_lastax", true),
            ("silu_inplace", false),
            ("bias_add", false),
            ("layer_norm", false),
            ("fused_residual_ln", false),
            ("rope", false),
        ];
        let mut wrong = Vec::new();
        for &(name, want_arena_base) in expected {
            let decl = buffer0_decl(&src, name)
                .unwrap_or_else(|| panic!("kernel `{name}` not found — icb.rs references it"));
            let is_arena_base = decl.contains("char*");
            if is_arena_base != want_arena_base {
                wrong.push(format!(
                    "{name}: expected arena_base={want_arena_base}, found `{decl}`"
                ));
            }
        }
        assert!(
            wrong.is_empty(),
            "ICB kernel ABI drift:\n  {}",
            wrong.join("\n  ")
        );
    }
}
