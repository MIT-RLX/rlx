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
