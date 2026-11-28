// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// N-D transpose with arbitrary perm. The kernel reads dims+strides
// metadata from a side buffer to keep the uniform layout small.
//
// `meta` layout (4 * 2 * rank u32 words, packed by the caller):
//   [out_dims[0..rank], in_strides_for_out[0..rank], perm_unused..]
// Caller pre-computes `in_strides_for_out[i] = in_stride[perm[i]]`.

extern "C" __global__ void transpose(
    float* arena,
    unsigned int rank,
    unsigned int out_total,
    unsigned int in_off,
    unsigned int out_off,
    const unsigned int* meta
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out_total) return;
    unsigned int idx = i;
    unsigned int src = 0;
    for (int axis = (int)rank - 1; axis >= 0; --axis) {
        unsigned int d = meta[axis];
        unsigned int s = meta[rank + axis];
        unsigned int coord = idx % d;
        idx /= d;
        src += coord * s;
    }
    arena[out_off + i] = arena[in_off + src];
}

// `c = (a · b)ᵀ` for row-major a [m, k], b [k, n] → c [n, m]: the fallback of
// rlx-cuda's `Step::MatmulT` when cuBLAS is unavailable (a thread an output).
extern "C" __global__ void matmul_t_naive(
    float* arena,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    unsigned int a_off,
    unsigned int b_off,
    unsigned int c_off
) {
    unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= m * n) return;
    unsigned int j = o / m;  // column of a · b
    unsigned int i = o % m;  // row of a · b
    float acc = 0.0f;
    for (unsigned int s = 0; s < k; ++s) {
        acc += arena[a_off + i * k + s] * arena[b_off + s * n + j];
    }
    arena[c_off + o] = acc;
}
