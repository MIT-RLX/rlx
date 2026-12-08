// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// k-NN top-k for `Op::Custom("umap.knn")`: the k smallest off-diagonal
// entries of each row of a square [n, n] distance matrix, packed
// [idx_0..idx_{k-1}, dist_0..dist_{k-1}] per row (indices f32-encoded), on
// the device — in place of the host fallback that copies the whole matrix to
// the CPU. Port of rlx-metal's `umap_knn_topk`.
//
// One block per row (blockDim.x a power of two, at most 256): each thread
// keeps a sorted top-k of its strided columns, then k rounds of a block argmin
// merge them. Matches `rlx_cpu::umap_knn::knn_forward_packed` exactly:
// ascending (distance, column); NaN and entries >= FLT_MAX skipped; empty
// slots get idx = n, dist = FLT_MAX. k <= UMAP_KNN_KMAX.

#define UMAP_KNN_KMAX 64u
#define UMAP_KNN_FLT_MAX 3.402823466e+38f
#define UMAP_KNN_NONE 0xFFFFFFFFu

extern "C" __global__ void umap_knn_topk(
    float* arena,
    unsigned int pw_off,
    unsigned int out_off,
    unsigned int n,
    unsigned int k
) {
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int nthreads = blockDim.x;
    if (row >= n) return;
    const float* pw = arena + pw_off + (unsigned long long)row * n;

    float bd[UMAP_KNN_KMAX];
    unsigned int bi[UMAP_KNN_KMAX];
    unsigned int cnt = 0;
    // Columns arrive in increasing order per thread, so an equal distance
    // never displaces an earlier column (strict comparisons).
    for (unsigned int j = tid; j < n; j += nthreads) {
        float d = pw[j];
        if (j == row || !(d < UMAP_KNN_FLT_MAX)) continue;
        if (cnt < k || d < bd[cnt - 1]) {
            unsigned int s = (cnt < k) ? cnt++ : cnt - 1;
            while (s > 0 && d < bd[s - 1]) { bd[s] = bd[s - 1]; bi[s] = bi[s - 1]; s--; }
            bd[s] = d;
            bi[s] = j;
        }
    }

    __shared__ float sval[256];
    __shared__ unsigned int sidx[256];
    __shared__ unsigned int swho[256];
    float* o = arena + out_off + (unsigned long long)row * 2ull * k;
    unsigned int head = 0;
    for (unsigned int r = 0; r < k; ++r) {
        bool has = head < cnt;
        sval[tid] = has ? bd[head] : __int_as_float(0x7f800000);
        sidx[tid] = has ? bi[head] : UMAP_KNN_NONE;
        swho[tid] = tid;
        __syncthreads();
        for (unsigned int s = nthreads >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                float v = sval[tid + s];
                unsigned int i = sidx[tid + s];
                if (v < sval[tid] || (v == sval[tid] && i < sidx[tid])) {
                    sval[tid] = v;
                    sidx[tid] = i;
                    swho[tid] = swho[tid + s];
                }
            }
            __syncthreads();
        }
        bool found = sidx[0] != UMAP_KNN_NONE;
        if (found && tid == swho[0]) head++;
        if (tid == 0) {
            o[r] = found ? (float)sidx[0] : (float)n;
            o[k + r] = found ? sval[0] : UMAP_KNN_FLT_MAX;
        }
        __syncthreads();
    }
}
