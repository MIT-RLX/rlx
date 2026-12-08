// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//
// Scaled dot-product attention backward for [B, H, S, D] f32 layout.
// Recomputes per-row scores + softmax, then emits dQ, dK, or dV
// selected by `wrt` (0=Query, 1=Key, 2=Value).
//
// Mask kinds (match forward `attention.cu`): 0=None 1=Causal 2=Custom
// 3=SlidingWindow 4=Bias (additive [B,H,S_q,S_k] tensor at mask_off).
//
// PERF: dQ is thread-per-query, so each query's softmax row is built once —
// O(S_q·S_k·D). The dK/dV outputs are indexed by key, so a naive thread-per-key
// kernel rebuilds the WHOLE S_q×S_k softmax matrix once per key = O(S_q·S_k²·D),
// i.e. ~S_k× slower (this dominated training: 91% of GPU time, 136ms vs 0.8ms
// forward). When one block spans all keys of a (batch,head) — the common case,
// seq_k ≤ blockDim.x — the key-threads instead build each query's softmax row
// ONCE cooperatively in shared memory, restoring O(S_q·S_k·D). The original
// per-key loops are kept as a correctness fallback for seq_k > blockDim.x.
//
// rlx-cuda no longer launches this kernel: it takes `attention_bwd_small` for
// small shapes and the tiled `attention_bwd_stats` + `attention_bwd_rows` pair
// (end of this file, no sequence bound) for the rest. ROCm still uses it.

#define MAX_HEAD_DIM 128
#define MAX_ATTN_SEQ 512

__device__ inline float mask_score(
    float dot,
    unsigned qi,
    unsigned ki,
    unsigned bh,
    unsigned seq_q,
    unsigned seq_k,
    unsigned mask_kind,
    unsigned mask_off,
    unsigned window,
    float* arena
) {
    if (mask_kind == 1u) {
        if (ki > qi) return -3.4e38f;
    } else if (mask_kind == 2u) {
        unsigned int m_idx = (bh * seq_q + qi) * seq_k + ki;
        if (arena[mask_off + m_idx] < 0.5f) return -1e9f;
    } else if (mask_kind == 3u) {
        if (ki > qi) return -3.4e38f;
        else if (qi - ki > window) return -3.4e38f;
    } else if (mask_kind == 4u) {
        dot += arena[mask_off + (bh * seq_q + qi) * seq_k + ki];
    }
    return dot;
}

__device__ inline void softmax_row(float* scores, unsigned seq_k) {
    float m = -3.4e38f;
    for (unsigned int s = 0; s < seq_k; ++s) {
        m = fmaxf(m, scores[s]);
    }
    float sum = 0.0f;
    for (unsigned int s = 0; s < seq_k; ++s) {
        float e = (scores[s] <= -1e30f) ? 0.0f : expf(scores[s] - m);
        scores[s] = e;
        sum += e;
    }
    float inv = (sum > 0.0f) ? 1.0f / sum : 0.0f;
    for (unsigned int s = 0; s < seq_k; ++s) {
        scores[s] *= inv;
    }
}

extern "C" __global__ void attention_bwd(
    float* arena,
    unsigned int batch,
    unsigned int heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    unsigned int q_off,
    unsigned int k_off,
    unsigned int v_off,
    unsigned int dy_off,
    unsigned int out_off,
    unsigned int mask_off,
    unsigned int mask_kind,
    unsigned int scale_bits,
    unsigned int window,
    unsigned int wrt
) {
    // head_dim is no longer bounded: the only head_dim-sized accumulator is
    // tiled below. `scores`/`dp` are still fixed at MAX_ATTN_SEQ, so a sequence
    // past that cannot be served — and returning here writes *nothing*, which
    // the caller reads as an all-zero gradient. A silent zero gradient is the
    // worst failure this kernel has: training proceeds and quietly learns
    // nothing from these tensors. The host asserts the same bound before
    // launch (see rlx-cuda / rlx-rocm compile.rs) so this is a backstop, not
    // the diagnostic.
    if (seq_k > MAX_ATTN_SEQ || seq_q > MAX_ATTN_SEQ) return;
    float scale = __int_as_float((int)scale_bits);

    unsigned int bh = blockIdx.x;
    if (bh >= batch * heads) return;

    unsigned int q_base_g = q_off + bh * seq_q * head_dim;
    unsigned int k_base_g = k_off + bh * seq_k * head_dim;
    unsigned int v_base_g = v_off + bh * seq_k * head_dim;
    unsigned int dy_base_g = dy_off + bh * seq_q * head_dim;

    float scores[MAX_ATTN_SEQ];
    float dp[MAX_ATTN_SEQ];

    if (wrt == 0u) {
        unsigned int qi = blockIdx.y * blockDim.x + threadIdx.x;
        if (qi >= seq_q) return;
        unsigned int q_base = q_base_g + qi * head_dim;
        unsigned int dy_base = dy_base_g + qi * head_dim;
        unsigned int o_base = out_off + (bh * seq_q + qi) * head_dim;

        for (unsigned int ki = 0; ki < seq_k; ++ki) {
            float dot = 0.0f;
            unsigned int k_base = k_base_g + ki * head_dim;
            for (unsigned int d = 0; d < head_dim; ++d) {
                dot += arena[q_base + d] * arena[k_base + d];
            }
            dot *= scale;
            scores[ki] = mask_score(dot, qi, ki, bh, seq_q, seq_k, mask_kind, mask_off, window, arena);
        }
        softmax_row(scores, seq_k);

        for (unsigned int ki = 0; ki < seq_k; ++ki) {
            float acc = 0.0f;
            unsigned int v_base = v_base_g + ki * head_dim;
            for (unsigned int d = 0; d < head_dim; ++d) {
                acc += arena[dy_base + d] * arena[v_base + d];
            }
            dp[ki] = acc;
        }
        float row_sum = 0.0f;
        for (unsigned int ki = 0; ki < seq_k; ++ki) {
            row_sum += scores[ki] * dp[ki];
        }
        for (unsigned int d = 0; d < head_dim; ++d) {
            float acc = 0.0f;
            for (unsigned int ki = 0; ki < seq_k; ++ki) {
                float ds = scores[ki] * (dp[ki] - row_sum) * scale;
                acc += ds * arena[k_base_g + ki * head_dim + d];
            }
            arena[o_base + d] = acc;
        }
        return;
    }

    // wrt == 1 (dK) or wrt == 2 (dV).
    if (seq_k <= blockDim.x) {
        // ---- Fast path: one block spans all keys; softmax row built ONCE ----
        __shared__ float sh_p[MAX_ATTN_SEQ];   // holds row scores, then P[qi,:]
        __shared__ float sh_dp[MAX_ATTN_SEQ];  // dV-projection dp[qi,:] (dK only)
        unsigned int ki = threadIdx.x;
        bool active = (ki < seq_k);
        unsigned int k_base = k_base_g + ki * head_dim;
        unsigned int v_base = v_base_g + ki * head_dim;
        unsigned int o_base = out_off + (bh * seq_k + ki) * head_dim;

        // `acc` is a per-thread register/local array that has to survive the
        // whole `qi` loop, so its size caps head_dim. Sizing it to the largest
        // head_dim anyone might use would charge every call for the worst case;
        // instead sweep head_dim in tiles of MAX_HEAD_DIM. head_dim is uniform
        // across the block, so every thread runs the same tile count and the
        // __syncthreads() below stay matched.
        //
        // head_dim <= MAX_HEAD_DIM is one tile and byte-for-byte the old path.
        // Beyond that the per-tile cost is recomputing the scores, which is the
        // price of not having written anything at all before.
        for (unsigned int d0 = 0; d0 < head_dim; d0 += MAX_HEAD_DIM) {
            unsigned int dn = head_dim - d0;
            if (dn > MAX_HEAD_DIM) dn = MAX_HEAD_DIM;

            float acc[MAX_HEAD_DIM];
            for (unsigned int d = 0; d < dn; ++d) acc[d] = 0.0f;

            for (unsigned int qi = 0; qi < seq_q; ++qi) {
                unsigned int q_base = q_base_g + qi * head_dim;
                unsigned int dy_base = dy_base_g + qi * head_dim;

                // (1) each key-thread computes its own score s = scale·Q[qi]·K[ki].
                float s = -3.4e38f;
                if (active) {
                    float dot = 0.0f;
                    for (unsigned int d = 0; d < head_dim; ++d) {
                        dot += arena[q_base + d] * arena[k_base + d];
                    }
                    dot *= scale;
                    s = mask_score(dot, qi, ki, bh, seq_q, seq_k, mask_kind, mask_off, window, arena);
                    sh_p[ki] = s;
                }
                __syncthreads();

                // (2) each thread reduces the shared row to (max, sum) → P[qi,ki].
                float m = -3.4e38f;
                for (unsigned int kk = 0; kk < seq_k; ++kk) m = fmaxf(m, sh_p[kk]);
                float Z = 0.0f;
                for (unsigned int kk = 0; kk < seq_k; ++kk) {
                    Z += (sh_p[kk] <= -1e30f) ? 0.0f : expf(sh_p[kk] - m);
                }
                float invZ = (Z > 0.0f) ? 1.0f / Z : 0.0f;
                float p = active ? (((s <= -1e30f) ? 0.0f : expf(s - m)) * invZ) : 0.0f;

                if (wrt == 2u) {
                    // dV[ki,d] += P[qi,ki] · dY[qi,d]
                    if (active) {
                        for (unsigned int d = 0; d < dn; ++d) {
                            acc[d] += p * arena[dy_base + d0 + d];
                        }
                    }
                    __syncthreads(); // sh_p reused by next qi
                } else {
                    // dK: dp[qi,ki] = dY[qi]·V[ki]; delta = Σ_k P[qi,k]·dp[qi,k]
                    __syncthreads(); // all threads done reading s before overwrite
                    float dpk = 0.0f;
                    if (active) {
                        for (unsigned int d = 0; d < head_dim; ++d) {
                            dpk += arena[dy_base + d] * arena[v_base + d];
                        }
                        sh_dp[ki] = dpk;
                        sh_p[ki] = p; // overwrite row scores with P for the delta reduction
                    }
                    __syncthreads();
                    float delta = 0.0f;
                    for (unsigned int kk = 0; kk < seq_k; ++kk) delta += sh_p[kk] * sh_dp[kk];
                    float dscore = active ? (p * (dpk - delta) * scale) : 0.0f;
                    if (active) {
                        for (unsigned int d = 0; d < dn; ++d) {
                            acc[d] += dscore * arena[q_base + d0 + d];
                        }
                    }
                    __syncthreads(); // sh_p/sh_dp reused by next qi
                }
            }
            if (active) {
                for (unsigned int d = 0; d < dn; ++d) arena[o_base + d0 + d] = acc[d];
            }
        }
    } else if (wrt == 2u) {
        // ---- Fallback (seq_k > blockDim.x): original thread-per-key dV ----
        unsigned int ki = blockIdx.y * blockDim.x + threadIdx.x;
        if (ki >= seq_k) return;
        unsigned int v_base = v_base_g + ki * head_dim;
        unsigned int o_base = out_off + (bh * seq_k + ki) * head_dim;
        (void)v_base;

        for (unsigned int d = 0; d < head_dim; ++d) {
            arena[o_base + d] = 0.0f;
        }

        for (unsigned int qi = 0; qi < seq_q; ++qi) {
            unsigned int q_base = q_base_g + qi * head_dim;
            unsigned int dy_base = dy_base_g + qi * head_dim;
            for (unsigned int kj = 0; kj < seq_k; ++kj) {
                float dot = 0.0f;
                unsigned int kb = k_base_g + kj * head_dim;
                for (unsigned int d = 0; d < head_dim; ++d) {
                    dot += arena[q_base + d] * arena[kb + d];
                }
                dot *= scale;
                scores[kj] = mask_score(dot, qi, kj, bh, seq_q, seq_k, mask_kind, mask_off, window, arena);
            }
            softmax_row(scores, seq_k);
            for (unsigned int d = 0; d < head_dim; ++d) {
                arena[o_base + d] += scores[ki] * arena[dy_base + d];
            }
        }
    } else {
        // ---- Fallback (seq_k > blockDim.x): original thread-per-key dK ----
        unsigned int ki = blockIdx.y * blockDim.x + threadIdx.x;
        if (ki >= seq_k) return;
        unsigned int o_base = out_off + (bh * seq_k + ki) * head_dim;
        for (unsigned int d = 0; d < head_dim; ++d) {
            arena[o_base + d] = 0.0f;
        }

        for (unsigned int qi = 0; qi < seq_q; ++qi) {
            unsigned int q_base = q_base_g + qi * head_dim;
            unsigned int dy_base = dy_base_g + qi * head_dim;
            for (unsigned int kj = 0; kj < seq_k; ++kj) {
                float dot = 0.0f;
                unsigned int kb = k_base_g + kj * head_dim;
                for (unsigned int d = 0; d < head_dim; ++d) {
                    dot += arena[q_base + d] * arena[kb + d];
                }
                dot *= scale;
                scores[kj] = mask_score(dot, qi, kj, bh, seq_q, seq_k, mask_kind, mask_off, window, arena);
            }
            softmax_row(scores, seq_k);

            for (unsigned int kj = 0; kj < seq_k; ++kj) {
                float acc = 0.0f;
                unsigned int vb = v_base_g + kj * head_dim;
                for (unsigned int d = 0; d < head_dim; ++d) {
                    acc += arena[dy_base + d] * arena[vb + d];
                }
                dp[kj] = acc;
            }
            float row_sum = 0.0f;
            for (unsigned int kj = 0; kj < seq_k; ++kj) {
                row_sum += scores[kj] * dp[kj];
            }
            float ds_ki = scores[ki] * (dp[ki] - row_sum) * scale;
            for (unsigned int d = 0; d < head_dim; ++d) {
                arena[o_base + d] += ds_ki * arena[q_base + d];
            }
        }
    }
}

// Small-attention backward: one block (256 threads) per (batch, head), for
// seq_q·seq_k ≤ SMALL_ATTN_ELEMS so the whole score matrix fits in shared
// memory. P = softmax(scale·QKᵀ + mask) is built once by all threads (warp per
// row for the softmax), then the requested gradient is a block-wide product:
//   dV = Pᵀ·dY,  dQ = dS·K,  dK = dSᵀ·Q,  dS = P∘(dY·Vᵀ − δ)·scale,
//   δ_i = Σ_j P_ij (dY·Vᵀ)_ij.
// K, then V, is staged through one padded shared tile (row stride head_dim+1,
// conflict-free) so the S_q×S_k dot products read shared memory, not strided
// global rows. Same math (and mask/softmax conventions) as `attention_bwd`; the
// host picks this kernel when seq_q·seq_k ≤ SMALL_ATTN_ELEMS and
// seq_k·(head_dim+1) ≤ SMALL_ATTN_STAGE, launching grid (batch·heads, 1, 1).
#define SMALL_ATTN_ELEMS 4096
#define SMALL_ATTN_STAGE 2560

// Width-32 sub-group butterfly, portable to HIP (wave32/64) like
// `attention_warp.cu`; ROCm compiles this file too (it launches only
// `attention_bwd`, but the whole TU must build).
#if defined(__HIP_DEVICE_COMPILE__)
#define SMALL_ATTN_SHFL_XOR(v, m) __shfl_xor((v), (m), 32)
#else
#define SMALL_ATTN_SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m), 32)
#endif

extern "C" __global__ void attention_bwd_small(
    float* arena,
    unsigned int batch,
    unsigned int heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    unsigned int q_off,
    unsigned int k_off,
    unsigned int v_off,
    unsigned int dy_off,
    unsigned int out_off,
    unsigned int mask_off,
    unsigned int mask_kind,
    unsigned int scale_bits,
    unsigned int window,
    unsigned int wrt
) {
    if (seq_q * seq_k > SMALL_ATTN_ELEMS || seq_k * (head_dim + 1u) > SMALL_ATTN_STAGE) return;
    unsigned int bh = blockIdx.x;
    if (bh >= batch * heads) return;
    float scale = __int_as_float((int)scale_bits);
    unsigned int tid = threadIdx.x, bsz = blockDim.x;
    unsigned int lane = tid & 31u, warp = tid >> 5, n_warps = bsz >> 5;
    const float* Q = arena + q_off + bh * seq_q * head_dim;
    const float* K = arena + k_off + bh * seq_k * head_dim;
    const float* V = arena + v_off + bh * seq_k * head_dim;
    const float* dY = arena + dy_off + bh * seq_q * head_dim;
    float* out = arena + out_off + bh * (wrt == 0u ? seq_q : seq_k) * head_dim;

    __shared__ float sP[SMALL_ATTN_ELEMS];
    __shared__ float sD[SMALL_ATTN_ELEMS];
    __shared__ float sT[SMALL_ATTN_STAGE];
    unsigned int n = seq_q * seq_k, ld = head_dim + 1u;

    // scores = mask(scale · Q·Kᵀ), and dP = dY·Vᵀ (dQ/dK only), each through sT.
    for (unsigned int pass = 0; pass < (wrt == 2u ? 1u : 2u); ++pass) {
        const float* src = pass == 0u ? K : V;
        const float* lhs = pass == 0u ? Q : dY;
        for (unsigned int e = tid; e < seq_k * head_dim; e += bsz)
            sT[(e / head_dim) * ld + e % head_dim] = src[e];
        __syncthreads();
        for (unsigned int e = tid; e < n; e += bsz) {
            unsigned int i = e / seq_k, j = e % seq_k;
            float dot = 0.0f;
            for (unsigned int d = 0; d < head_dim; ++d) dot += lhs[i * head_dim + d] * sT[j * ld + d];
            if (pass == 0u)
                sP[e] = mask_score(dot * scale, i, j, bh, seq_q, seq_k, mask_kind, mask_off, window, arena);
            else
                sD[e] = dot;
        }
        __syncthreads();
    }

    // Row softmax (and, for dQ/dK, dS in place) — one warp owns each row.
    for (unsigned int i = warp; i < seq_q; i += n_warps) {
        float* row = sP + i * seq_k;
        float m = -3.4e38f;
        for (unsigned int j = lane; j < seq_k; j += 32u) m = fmaxf(m, row[j]);
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, SMALL_ATTN_SHFL_XOR(m, off));
        float z = 0.0f;
        for (unsigned int j = lane; j < seq_k; j += 32u) {
            float ex = (row[j] <= -1e30f) ? 0.0f : expf(row[j] - m);
            row[j] = ex;
            z += ex;
        }
        for (int off = 16; off > 0; off >>= 1) z += SMALL_ATTN_SHFL_XOR(z, off);
        float inv = (z > 0.0f) ? 1.0f / z : 0.0f;
        float delta = 0.0f;
        for (unsigned int j = lane; j < seq_k; j += 32u) {
            row[j] *= inv;
            if (wrt != 2u) delta += row[j] * sD[i * seq_k + j];
        }
        if (wrt != 2u) {
            for (int off = 16; off > 0; off >>= 1) delta += SMALL_ATTN_SHFL_XOR(delta, off);
            for (unsigned int j = lane; j < seq_k; j += 32u)
                row[j] = row[j] * (sD[i * seq_k + j] - delta) * scale;
        }
    }
    __syncthreads();

    if (wrt == 0u) {
        for (unsigned int e = tid; e < seq_q * head_dim; e += bsz) {
            unsigned int i = e / head_dim, d = e % head_dim;
            float acc = 0.0f;
            for (unsigned int j = 0; j < seq_k; ++j) acc += sP[i * seq_k + j] * K[j * head_dim + d];
            out[e] = acc;
        }
    } else {
        const float* R = (wrt == 1u) ? Q : dY;
        for (unsigned int e = tid; e < seq_k * head_dim; e += bsz) {
            unsigned int j = e / head_dim, d = e % head_dim;
            float acc = 0.0f;
            for (unsigned int i = 0; i < seq_q; ++i) acc += sP[i * seq_k + j] * R[i * head_dim + d];
            out[e] = acc;
        }
    }
}

// ── Tiled backward for any sequence length (FlashAttention-2 style) ─────────
//
// `attention_bwd` keeps fixed MAX_ATTN_SEQ score rows per thread and, once
// seq_k exceeds one block, rebuilds the whole softmax matrix per key
// (O(S_q·S_k²·D)). These two kernels need neither:
//
//   1. `attention_bwd_stats` — one warp per query row: an online softmax
//      over the keys gives lse_i = log Σ_j exp(s_ij) and, when the gradient
//      is dQ or dK, δ_i = Σ_j P_ij · (dY_i·V_j). Written to `stats_off` as
//      [B·H·S_q][2] = (lse, δ).
//   2. `attention_bwd_rows` — one warp per output row (a query for dQ, a key
//      for dK / dV), lanes across head_dim, so the K / Q / dY rows it walks
//      are read coalesced. P_ij = exp(s_ij − lse_i) is rebuilt from the
//      statistics; dS_ij = P_ij (dY_i·V_j − δ_i) · scale.
//
// Total work O(S_q·S_k·D) per gradient, no sequence bound. Masks and the
// "≤ −1e30 is excluded" convention match `attention_bwd`. Launch both with
// 256 threads (8 warps): grid (B·H, ceil(rows / 8)).

#define ROWS_LANE_CHUNKS 4 // head_dim tile = 32 · ROWS_LANE_CHUNKS = 128

__device__ inline float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += SMALL_ATTN_SHFL_XOR(v, off);
    return v;
}

// Σ_d a[d]·b[d] over the whole head, lanes striding by 32, reduced across
// the warp (every lane gets the sum).
__device__ inline float warp_dot(const float* a, const float* b, unsigned int head_dim, unsigned int lane) {
    float s = 0.0f;
    for (unsigned int d = lane; d < head_dim; d += 32u) s += a[d] * b[d];
    return warp_sum(s);
}

extern "C" __global__ void attention_bwd_stats(
    float* arena,
    unsigned int batch,
    unsigned int heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    unsigned int q_off,
    unsigned int k_off,
    unsigned int v_off,
    unsigned int dy_off,
    unsigned int stats_off,
    unsigned int mask_off,
    unsigned int mask_kind,
    unsigned int scale_bits,
    unsigned int window,
    unsigned int need_delta
) {
    unsigned int bh = blockIdx.x;
    if (bh >= batch * heads) return;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int qi = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (qi >= seq_q) return; // whole warp exits together
    float scale = __int_as_float((int)scale_bits);
    const float* Q = arena + q_off + (bh * seq_q + qi) * head_dim;
    const float* dY = arena + dy_off + (bh * seq_q + qi) * head_dim;
    const float* K = arena + k_off + bh * seq_k * head_dim;
    const float* V = arena + v_off + bh * seq_k * head_dim;

    // Online softmax over keys: running max m, normaliser l, and the
    // P-weighted dP sum a (all relative to m).
    float m = -3.4e38f, l = 0.0f, a = 0.0f;
    for (unsigned int kj = 0; kj < seq_k; ++kj) {
        float s = warp_dot(Q, K + kj * head_dim, head_dim, lane) * scale;
        s = mask_score(s, qi, kj, bh, seq_q, seq_k, mask_kind, mask_off, window, arena);
        float dp = need_delta ? warp_dot(dY, V + kj * head_dim, head_dim, lane) : 0.0f;
        if (s <= -1e30f) continue;
        if (s > m) {
            float r = expf(m - s);
            l = l * r + 1.0f;
            a = a * r + dp;
            m = s;
        } else {
            float e = expf(s - m);
            l += e;
            a += e * dp;
        }
    }
    if (lane == 0u) {
        float* st = arena + stats_off + 2u * (bh * seq_q + qi);
        st[0] = (l > 0.0f) ? m + logf(l) : 3.4e38f; // +inf-like: every P_ij = 0
        st[1] = (l > 0.0f) ? a / l : 0.0f;
    }
}

extern "C" __global__ void attention_bwd_rows(
    float* arena,
    unsigned int batch,
    unsigned int heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    unsigned int q_off,
    unsigned int k_off,
    unsigned int v_off,
    unsigned int dy_off,
    unsigned int out_off,
    unsigned int stats_off,
    unsigned int mask_off,
    unsigned int mask_kind,
    unsigned int scale_bits,
    unsigned int window,
    unsigned int wrt
) {
    unsigned int bh = blockIdx.x;
    if (bh >= batch * heads) return;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5);
    unsigned int rows = (wrt == 0u) ? seq_q : seq_k;
    if (row >= rows) return; // whole warp exits together
    float scale = __int_as_float((int)scale_bits);
    const float* Qb = arena + q_off + bh * seq_q * head_dim;
    const float* Kb = arena + k_off + bh * seq_k * head_dim;
    const float* Vb = arena + v_off + bh * seq_k * head_dim;
    const float* dYb = arena + dy_off + bh * seq_q * head_dim;
    const float* St = arena + stats_off + 2u * bh * seq_q;
    float* out = arena + out_off + (bh * rows + row) * head_dim;

    // head_dim in tiles of 32·ROWS_LANE_CHUNKS; each lane owns columns
    // d0 + lane + 32·c. Beyond one tile the scores are recomputed per tile.
    for (unsigned int d0 = 0; d0 < head_dim; d0 += 32u * ROWS_LANE_CHUNKS) {
        float acc[ROWS_LANE_CHUNKS];
        for (unsigned int c = 0; c < ROWS_LANE_CHUNKS; ++c) acc[c] = 0.0f;

        if (wrt == 0u) {
            // dQ_i = Σ_j dS_ij · K_j
            unsigned int qi = row;
            const float* Q = Qb + qi * head_dim;
            const float* dY = dYb + qi * head_dim;
            float lse = St[2u * qi], delta = St[2u * qi + 1u];
            for (unsigned int kj = 0; kj < seq_k; ++kj) {
                const float* K = Kb + kj * head_dim;
                float s = warp_dot(Q, K, head_dim, lane) * scale;
                s = mask_score(s, qi, kj, bh, seq_q, seq_k, mask_kind, mask_off, window, arena);
                float dp = warp_dot(dY, Vb + kj * head_dim, head_dim, lane);
                float p = (s <= -1e30f) ? 0.0f : expf(s - lse);
                float ds = p * (dp - delta) * scale;
                for (unsigned int c = 0; c < ROWS_LANE_CHUNKS; ++c) {
                    unsigned int d = d0 + lane + 32u * c;
                    if (d < head_dim) acc[c] += ds * K[d];
                }
            }
        } else {
            // dV_j = Σ_i P_ij · dY_i;   dK_j = Σ_i dS_ij · Q_i
            unsigned int kj = row;
            const float* K = Kb + kj * head_dim;
            const float* V = Vb + kj * head_dim;
            for (unsigned int qi = 0; qi < seq_q; ++qi) {
                const float* Q = Qb + qi * head_dim;
                const float* dY = dYb + qi * head_dim;
                float s = warp_dot(Q, K, head_dim, lane) * scale;
                s = mask_score(s, qi, kj, bh, seq_q, seq_k, mask_kind, mask_off, window, arena);
                float p = (s <= -1e30f) ? 0.0f : expf(s - St[2u * qi]);
                float w;
                const float* R;
                if (wrt == 2u) {
                    w = p;
                    R = dY;
                } else {
                    float dp = warp_dot(dY, V, head_dim, lane);
                    w = p * (dp - St[2u * qi + 1u]) * scale;
                    R = Q;
                }
                for (unsigned int c = 0; c < ROWS_LANE_CHUNKS; ++c) {
                    unsigned int d = d0 + lane + 32u * c;
                    if (d < head_dim) acc[c] += w * R[d];
                }
            }
        }
        for (unsigned int c = 0; c < ROWS_LANE_CHUNKS; ++c) {
            unsigned int d = d0 + lane + 32u * c;
            if (d < head_dim) out[d] = acc[c];
        }
    }
}
