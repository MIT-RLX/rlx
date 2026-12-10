// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Top-K indices along the last axis, sorted (value descending, ties to the
// smaller index — torch.topk(largest=True, sorted=True)). Output: f32-encoded
// indices, shape [..., k].
//
// One block per row (launch: grid = outer, block = TOPK_BLOCK). Pass `s`
// picks, across the block, the best element ranked after pick `s - 1` in that
// strict total order, so nothing but the previous pick is tracked:
// O(k · inner / TOPK_BLOCK) per thread. (One thread per row, re-checking all
// previous picks for every element, took 4.5 s for k = 10 over 10 rows of
// 1.2 M.) The Metal and wgpu kernels have the same layout.

#define TOPK_BLOCK 256
#define TOPK_NONE 0xffffffffu

extern "C" __global__ void topk(
    float* arena,
    unsigned int outer,
    unsigned int inner,
    unsigned int k,
    unsigned int in_off,
    unsigned int out_off
) {
    __shared__ float bv[TOPK_BLOCK];
    __shared__ unsigned int bi[TOPK_BLOCK];
    __shared__ float pv;
    __shared__ unsigned int pi;

    const unsigned int row = blockIdx.x;
    if (row >= outer) return; // uniform across the block
    const unsigned int t = threadIdx.x;
    const float* src = arena + in_off + (size_t)row * inner;
    float* dst = arena + out_off + (size_t)row * k;

    for (unsigned int s = 0; s < k; ++s) {
        float best = 0.0f;
        unsigned int besti = TOPK_NONE;
        for (unsigned int j = t; j < inner; j += TOPK_BLOCK) {
            float v = src[j];
            bool after = s == 0 || v < pv || (v == pv && j > pi);
            if (after && (besti == TOPK_NONE || v > best)) {
                best = v;
                besti = j;
            }
        }
        bv[t] = best;
        bi[t] = besti;
        __syncthreads();
        for (unsigned int w = TOPK_BLOCK / 2; w > 0; w >>= 1) {
            if (t < w) {
                float ov = bv[t + w];
                unsigned int oi = bi[t + w];
                bool better = oi != TOPK_NONE
                    && (bi[t] == TOPK_NONE || ov > bv[t] || (ov == bv[t] && oi < bi[t]));
                if (better) {
                    bv[t] = ov;
                    bi[t] = oi;
                }
            }
            __syncthreads();
        }
        if (t == 0) {
            // k > inner leaves no candidate: index 0, as the serial kernel wrote.
            dst[s] = bi[0] == TOPK_NONE ? 0.0f : (float)bi[0];
            pv = bv[0];
            pi = bi[0];
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Split-N top-k for k = 16 (`Op::TopK { k: 16 }` over a wide row — e.g.
// vocabulary-wide top-k selection).
//
// The single-block form above re-reads the whole row k times; this form reads
// the row once in 64 chunks and reduces in two passes:
//   pass 1 — grid (64, outer):  each block keeps the top 16 of its chunk
//   pass 2 — grid (outer):      one block merges the 64 * 16 = 1024 candidates
//
// Both passes rank by the same strict total order as the single-block form
// (value descending, ties to the smaller index).
// ---------------------------------------------------------------------------
#define TOPK_SPLIT_BLOCKS 64u
#define TOPK_SPLIT_K      16u
#define TOPK_SPLIT_VALUE_NONE (-3.402823466e+38f)
#define TOPK_SPLIT_INDEX_NONE (-1.0f)

extern "C" __global__ void topk_split_p1(
    float* arena,
    unsigned long long scratch_addr,
    unsigned int outer,
    unsigned int inner,
    unsigned int in_off
) {
    __shared__ float bv[TOPK_BLOCK];
    __shared__ unsigned int bi[TOPK_BLOCK];
    __shared__ float pv;
    __shared__ unsigned int pi;

    const unsigned int row = blockIdx.y;
    const unsigned int b = blockIdx.x;
    const unsigned int t = threadIdx.x;
    if (row >= outer) return;

    float* scratch = (float*)scratch_addr;
    float* dst = scratch
        + ((size_t)row * TOPK_SPLIT_BLOCKS + b) * (2 * TOPK_SPLIT_K);
    const unsigned int chunk = (inner + TOPK_SPLIT_BLOCKS - 1) / TOPK_SPLIT_BLOCKS;
    const unsigned int lo = b * chunk;
    const unsigned int hi = lo + chunk < inner ? lo + chunk : inner;

    if (lo >= hi) {
        for (unsigned int s = t; s < TOPK_SPLIT_K; s += TOPK_BLOCK) {
            dst[2 * s] = TOPK_SPLIT_VALUE_NONE;
            dst[2 * s + 1] = TOPK_SPLIT_INDEX_NONE;
        }
        return;
    }

    const float* src = arena + in_off + (size_t)row * inner;
    for (unsigned int s = 0; s < TOPK_SPLIT_K; ++s) {
        float best = 0.0f;
        unsigned int besti = TOPK_NONE;
        for (unsigned int j = lo + t; j < hi; j += TOPK_BLOCK) {
            float v = src[j];
            bool after = s == 0 || v < pv || (v == pv && j > pi);
            if (after && (besti == TOPK_NONE || v > best)) {
                best = v;
                besti = j;
            }
        }
        bv[t] = best;
        bi[t] = besti;
        __syncthreads();
        for (unsigned int w = TOPK_BLOCK / 2; w > 0; w >>= 1) {
            if (t < w) {
                float ov = bv[t + w];
                unsigned int oi = bi[t + w];
                bool better = oi != TOPK_NONE
                    && (bi[t] == TOPK_NONE || ov > bv[t] || (ov == bv[t] && oi < bi[t]));
                if (better) {
                    bv[t] = ov;
                    bi[t] = oi;
                }
            }
            __syncthreads();
        }
        if (t == 0) {
            dst[2 * s] = bi[0] == TOPK_NONE ? TOPK_SPLIT_VALUE_NONE : bv[0];
            dst[2 * s + 1] = bi[0] == TOPK_NONE ? TOPK_SPLIT_INDEX_NONE : (float)bi[0];
            pv = bv[0];
            pi = bi[0];
        }
        __syncthreads();
    }
}

extern "C" __global__ void topk_split_p2(
    float* arena,
    unsigned long long scratch_addr,
    unsigned int outer,
    unsigned int inner,
    unsigned int k,
    unsigned int in_off,
    unsigned int out_off
) {
    __shared__ float cv[TOPK_SPLIT_BLOCKS * TOPK_SPLIT_K];
    __shared__ unsigned int ci[TOPK_SPLIT_BLOCKS * TOPK_SPLIT_K];
    __shared__ float bv[TOPK_BLOCK];
    __shared__ unsigned int bi[TOPK_BLOCK];
    __shared__ float pv;
    __shared__ unsigned int pi;

    const unsigned int row = blockIdx.x;
    const unsigned int t = threadIdx.x;
    if (row >= outer) return;

    const float* scratch = (const float*)scratch_addr;
    const float* src =
        scratch + (size_t)row * TOPK_SPLIT_BLOCKS * (2 * TOPK_SPLIT_K);
    float* dst = arena + out_off + (size_t)row * k;
    const int n = TOPK_SPLIT_BLOCKS * TOPK_SPLIT_K;

    for (int i = t; i < n; i += TOPK_BLOCK) {
        cv[i] = src[2 * i];
        float fi = src[2 * i + 1];
        ci[i] = fi < 0.0f ? TOPK_NONE : (unsigned int)fi;
    }
    __syncthreads();

    for (unsigned int s = 0; s < k; ++s) {
        float best = 0.0f;
        unsigned int besti = TOPK_NONE;
        for (int i = t; i < n; i += TOPK_BLOCK) {
            const unsigned int j = ci[i];
            if (j == TOPK_NONE) continue;
            const float v = cv[i];
            bool after = s == 0 || v < pv || (v == pv && j > pi);
            if (after && (besti == TOPK_NONE || v > best)) {
                best = v;
                besti = j;
            }
        }
        bv[t] = best;
        bi[t] = besti;
        __syncthreads();
        for (unsigned int w = TOPK_BLOCK / 2; w > 0; w >>= 1) {
            if (t < w) {
                float ov = bv[t + w];
                unsigned int oi = bi[t + w];
                bool better = oi != TOPK_NONE
                    && (bi[t] == TOPK_NONE || ov > bv[t] || (ov == bv[t] && oi < bi[t]));
                if (better) {
                    bv[t] = ov;
                    bi[t] = oi;
                }
            }
            __syncthreads();
        }
        if (t == 0) {
            dst[s] = bi[0] == TOPK_NONE ? 0.0f : (float)bi[0];
            pv = bv[0];
            pi = bi[0];
        }
        __syncthreads();
    }
}
