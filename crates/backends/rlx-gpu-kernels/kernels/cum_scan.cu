// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Cumulative product / maximum along the last axis. One thread per outer row,
// sequential inner. `is_max=1` runs a running max (identity -inf), else a
// running product (identity 1). `exclusive=1` shifts so out[0] = identity.
// Mirrors cumsum.cu — the native O(L) scan behind Op::{CumProd, CumMax}.

extern "C" __global__ void cum_scan(
    float* arena,
    unsigned int outer,
    unsigned int inner,
    unsigned int in_off,
    unsigned int out_off,
    unsigned int exclusive,
    unsigned int is_max
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= outer) return;
    unsigned int in_base  = in_off  + row * inner;
    unsigned int out_base = out_off + row * inner;
    // NVRTC doesn't define the <math.h> INFINITY macro — build -inf from bits.
    float acc = (is_max != 0) ? __uint_as_float(0xff800000u) : 1.0f;
    for (unsigned int i = 0; i < inner; ++i) {
        float v = arena[in_base + i];
        if (exclusive != 0) {
            arena[out_base + i] = acc;
            acc = (is_max != 0) ? fmaxf(acc, v) : (acc * v);
        } else {
            acc = (is_max != 0) ? fmaxf(acc, v) : (acc * v);
            arena[out_base + i] = acc;
        }
    }
}

// `cumsum` / `cum_scan` for long rows: a 256-thread block per row, which
// walks it in chunks of 256 — each scanned in shared memory (Hillis–Steele),
// then combined with the running result of the chunks before. In double, as
// `cumsum` accumulates (a long f32 scan drifts). op: 0 sum, 1 product, 2 max.
// `exclusive=1` shifts so out[0] = identity. `reverse=1` scans from the end
// (a suffix scan: the cumsum backward).
__device__ __forceinline__ double scan_ident(unsigned int op) {
    return op == 1 ? 1.0 : op == 2 ? (double)__uint_as_float(0xff800000u) : 0.0;
}

__device__ __forceinline__ double scan_combine(unsigned int op, double a, double b) {
    return op == 1 ? a * b : op == 2 ? fmax(a, b) : a + b;
}

extern "C" __global__ void cumscan_row(
    float* arena,
    unsigned int rows,
    unsigned int cols,
    unsigned int in_off,
    unsigned int out_off,
    unsigned int exclusive,
    unsigned int op,
    unsigned int reverse
) {
    __shared__ double s[256];
    unsigned int row = blockIdx.x;
    unsigned int t = threadIdx.x;
    if (row >= rows) return;  // uniform per block
    unsigned int in_base = in_off + row * cols;
    unsigned int out_base = out_off + row * cols;
    double carry = scan_ident(op);
    for (unsigned int start = 0; start < cols; start += 256) {
        unsigned int j = start + t;
        unsigned int at = reverse != 0 ? cols - 1 - j : j;
        double v = j < cols ? (double)arena[in_base + at] : scan_ident(op);
        s[t] = v;
        __syncthreads();
        for (unsigned int d = 1; d < 256; d <<= 1) {
            double x = t >= d ? s[t - d] : scan_ident(op);
            __syncthreads();
            s[t] = scan_combine(op, x, s[t]);
            __syncthreads();
        }
        double incl = s[t];
        double excl = t > 0 ? s[t - 1] : scan_ident(op);
        double total = s[255];
        __syncthreads();
        if (j < cols) {
            arena[out_base + at] = (float)scan_combine(op, carry, exclusive != 0 ? excl : incl);
        }
        carry = scan_combine(op, carry, total);
    }
}
