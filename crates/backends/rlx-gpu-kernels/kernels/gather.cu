// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Embedding-style gather along the leading axis.
//   input  [vocab, dim], indices [n_idx]  →  output [n_idx, dim]

extern "C" __global__ void gather(
    float* arena,
    unsigned int n_out,
    unsigned int n_idx,
    unsigned int dim,
    unsigned int vocab,
    unsigned int in_off,
    unsigned int idx_off,
    unsigned int out_off
) {
    unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    unsigned int d = o % dim;
    unsigned int i = o / dim;
    float idx_f = arena[idx_off + i];
    unsigned int idx_u = (unsigned int)fmaxf(idx_f, 0.0f);
    if (idx_u >= vocab) idx_u = vocab - 1;
    arena[out_off + o] = arena[in_off + idx_u * dim + d];
}

// Row `r` of a table stored as up to eight row segments (an axis-0 concat
// read in place): segment j holds rows [e[j-1], e[j]) at `o[j]`, negated
// when bit j of `neg` is set; unused ends are `rows`. Clamped like `gather`.
__device__ __forceinline__ float seg_row(
    const float* arena, float idx_f, unsigned int d, unsigned int dim,
    unsigned int rows, const unsigned int* e, const unsigned int* o,
    unsigned int neg
) {
    unsigned int r = (unsigned int)fmaxf(idx_f, 0.0f);
    if (r >= rows) r = rows - 1;
    // Every array index constant after unrolling: registers, not the local
    // memory a runtime index (e[j - 1], o[j]) forces — 4× slower here.
    unsigned int j = 0, lo = 0, off = o[0];
    if (e[0] < rows) {  // more than one segment (uniform per launch)
#pragma unroll
        for (int k = 0; k < 7; ++k) {
            if (r < e[k]) break;
            j = k + 1;
            lo = e[k];
            off = o[k + 1];
        }
    }
    float v = arena[off + (r - lo) * dim + d];
    return (neg >> j) & 1u ? -v : v;
}

__device__ __forceinline__ float bin_op(unsigned int op, float x, float y) {
    return op == 0 ? x + y : op == 1 ? x - y : op == 2 ? x * y : x / y;
}

#define SEG(T) T##_rows, T##_e, T##_o, T##_neg

// Leading-axis gathers fused with what reads them (`op*`: the IR binary
// opcodes, 0 add, 1 sub, 2 mul, 3 div). Output row i, by `mode`:
//   0  A[ia[i]]                                  (a Concat table in place)
//   1  op(A[ia[i]], B[ib[i]])
//   2  op2(v(s1 + i), v(s2 + i)), v(r) = op(A[ia[r]], B[ib[r]])  (half-sum)
//   3  op3(v(i), C[ic[i]]), or op3(C[ic[i]], v(i)) when c_first
// With contract_k > 0 (modes 0, 1, 3), output row i is instead
// Σ_s coef[i·k + s] · value(i·k + s), coef at `coef_off` (a term bucket summed
// with its coefficients, k = contract_k). Element o lands at out_off +
// out_map[o] when has_out_map (written through the Transpose that follows).
// `split` > 1 splits each contraction over that many threads (launch: a block
// of dim · split threads per output row, dim · split floats shared).
extern "C" __global__ void gather_binary(
    float* arena,
    unsigned int n_out,
    unsigned int dim,
    unsigned int a_rows, unsigned int a_e0, unsigned int a_e1, unsigned int a_e2, unsigned int a_e3, unsigned int a_e4, unsigned int a_e5, unsigned int a_e6, unsigned int a_o0, unsigned int a_o1, unsigned int a_o2, unsigned int a_o3, unsigned int a_o4, unsigned int a_o5, unsigned int a_o6, unsigned int a_o7, unsigned int a_neg,
    unsigned int ia_off,
    unsigned int b_rows, unsigned int b_e0, unsigned int b_e1, unsigned int b_e2, unsigned int b_e3, unsigned int b_e4, unsigned int b_e5, unsigned int b_e6, unsigned int b_o0, unsigned int b_o1, unsigned int b_o2, unsigned int b_o3, unsigned int b_o4, unsigned int b_o5, unsigned int b_o6, unsigned int b_o7, unsigned int b_neg,
    unsigned int ib_off,
    unsigned int c_rows, unsigned int c_e0, unsigned int c_e1, unsigned int c_e2, unsigned int c_e3, unsigned int c_e4, unsigned int c_e5, unsigned int c_e6, unsigned int c_o0, unsigned int c_o1, unsigned int c_o2, unsigned int c_o3, unsigned int c_o4, unsigned int c_o5, unsigned int c_o6, unsigned int c_o7, unsigned int c_neg,
    unsigned int ic_off,
    unsigned int out_off,
    unsigned int mode,
    unsigned int op,
    unsigned int op2,
    unsigned int s1,
    unsigned int s2,
    unsigned int op3,
    unsigned int c_first,
    const unsigned int* out_map,
    unsigned int has_out_map,
    unsigned int contract_k,
    unsigned int coef_off,
    unsigned int split
) {
    // `split` > 1 (contract only): a block per output row, `split` threads
    // per column each summing every split-th term, then a shared-memory
    // reduction — long buckets left most threads idle one-thread-a-sum.
    extern __shared__ float red[];
    unsigned int o, d, i, lane = 0;
    if (split > 1) {
        i = blockIdx.x;
        d = threadIdx.x % dim;
        lane = threadIdx.x / dim;
        o = i * dim + d;
        if (o >= n_out || lane >= split) return;
    } else {
        o = blockIdx.x * blockDim.x + threadIdx.x;
        if (o >= n_out) return;
        d = o % dim;
        i = o / dim;
    }
    const unsigned int a_e[7] = {a_e0, a_e1, a_e2, a_e3, a_e4, a_e5, a_e6};
    const unsigned int a_o[8] = {a_o0, a_o1, a_o2, a_o3, a_o4, a_o5, a_o6, a_o7};
    const unsigned int b_e[7] = {b_e0, b_e1, b_e2, b_e3, b_e4, b_e5, b_e6};
    const unsigned int b_o[8] = {b_o0, b_o1, b_o2, b_o3, b_o4, b_o5, b_o6, b_o7};
    const unsigned int c_e[7] = {c_e0, c_e1, c_e2, c_e3, c_e4, c_e5, c_e6};
    const unsigned int c_o[8] = {c_o0, c_o1, c_o2, c_o3, c_o4, c_o5, c_o6, c_o7};
    // The fused value at row r of the gathered operands, by `mode`.
#define AT(T, IX, r) seg_row(arena, arena[IX + (r)], d, dim, SEG(T))
#define AB(r) bin_op(op, AT(a, ia_off, r), AT(b, ib_off, r))
#define BASE(r)                                                              \
    (mode == 0 ? AT(a, ia_off, r)                                            \
     : mode == 3 ? (c_first ? bin_op(op3, AT(c, ic_off, r), AB(r))           \
                            : bin_op(op3, AB(r), AT(c, ic_off, r)))          \
                 : AB(r))
    float v;
    if (mode == 2) {
        v = bin_op(op2, BASE(s1 + i), BASE(s2 + i));
    } else if (contract_k) {
        // Σ_s coef[i·k + s] · value(i·k + s): a term bucket's weighted sum.
        v = 0.0f;
        unsigned int step = split > 1 ? split : 1;
        for (unsigned int s = lane; s < contract_k; s += step) {
            unsigned int r = i * contract_k + s;
            v += arena[coef_off + r] * BASE(r);
        }
        if (split > 1) {
            red[lane * dim + d] = v;
            __syncthreads();
            for (unsigned int h = split / 2; h > 0; h >>= 1) {
                if (lane < h) red[lane * dim + d] += red[(lane + h) * dim + d];
                __syncthreads();
            }
            if (lane != 0) return;
            v = red[d];
        }
    } else {
        v = BASE(i);
    }
#undef BASE
#undef AB
#undef AT
    arena[out_off + (has_out_map ? out_map[o] : o)] = v;
}
