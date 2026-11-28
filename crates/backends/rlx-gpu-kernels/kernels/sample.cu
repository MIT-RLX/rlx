// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Multinomial sampling kernel with optional top-k / top-p / temperature.
// Threefry-2×32-20 RNG + JAX-style key derivation + Gumbel-max categorical
// sampling. Mirrors rlx-wgpu's sample.wgsl exactly so picks are
// algorithmically equivalent across backends.
//
// One thread per batch row; serial inside each row.

__device__ __forceinline__ unsigned int rotl32(unsigned int x, unsigned int n) {
    return (x << n) | (x >> (32u - n));
}

__device__ void threefry2x32_20(
    unsigned int c0_in, unsigned int c1_in,
    unsigned int k0_in, unsigned int k1_in,
    unsigned int* out0, unsigned int* out1
) {
    const unsigned int KS_PARITY = 0x1BD11BDAu;
    unsigned int ks0 = k0_in;
    unsigned int ks1 = k1_in;
    unsigned int ks2 = ks0 ^ ks1 ^ KS_PARITY;
    unsigned int x0 = c0_in + ks0;
    unsigned int x1 = c1_in + ks1;

    // Rounds 1-4
    x0 += x1; x1 = rotl32(x1, 13); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1, 15); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1, 26); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1,  6); x1 ^= x0;
    x0 += ks1; x1 += ks2; x1 += 1;

    // Rounds 5-8
    x0 += x1; x1 = rotl32(x1, 17); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1, 29); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1, 16); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1, 24); x1 ^= x0;
    x0 += ks2; x1 += ks0; x1 += 2;

    // Rounds 9-12
    x0 += x1; x1 = rotl32(x1, 13); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1, 15); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1, 26); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1,  6); x1 ^= x0;
    x0 += ks0; x1 += ks1; x1 += 3;

    // Rounds 13-16
    x0 += x1; x1 = rotl32(x1, 17); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1, 29); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1, 16); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1, 24); x1 ^= x0;
    x0 += ks1; x1 += ks2; x1 += 4;

    // Rounds 17-20
    x0 += x1; x1 = rotl32(x1, 13); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1, 15); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1, 26); x1 ^= x0;
    x0 += x1; x1 = rotl32(x1,  6); x1 ^= x0;
    x0 += ks2; x1 += ks0; x1 += 5;

    *out0 = x0;
    *out1 = x1;
}

extern "C" __global__ void sample(
    float* arena,
    unsigned int outer,
    unsigned int inner,
    unsigned int in_off,
    unsigned int out_off,
    unsigned int top_k,
    unsigned int top_p_bits,
    unsigned int temp_bits,
    unsigned int seed_lo,
    unsigned int seed_hi
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= outer) return;
    unsigned int base = in_off + row * inner;
    float temp = __int_as_float((int)temp_bits);
    float top_p = __int_as_float((int)top_p_bits);
    float inv_temp = 1.0f / fmaxf(temp, 1e-6f);

    // Apply temperature; track row max.
    float m = -3.4e38f;
    for (unsigned int i = 0; i < inner; ++i) {
        float v = arena[base + i] * inv_temp;
        arena[base + i] = v;
        m = fmaxf(m, v);
    }
    // exp / sum → probabilities.
    float sum_e = 0.0f;
    for (unsigned int i = 0; i < inner; ++i) {
        float e = expf(arena[base + i] - m);
        arena[base + i] = e;
        sum_e += e;
    }
    float inv_sum = 1.0f / sum_e;
    for (unsigned int i = 0; i < inner; ++i) {
        arena[base + i] *= inv_sum;
    }

    // Top-K / Top-P selection (negate-mark sentinel).
    bool need_filter = (top_k > 0) || (top_p < 1.0f && top_p > 0.0f);
    if (need_filter) {
        const float SENTINEL_EPS = 1e-30f;
        float cum = 0.0f;
        unsigned int picked_count = 0;
        unsigned int k_limit = (top_k > 0) ? top_k : inner;
        while (picked_count < k_limit) {
            float best_v = -1.0f;
            unsigned int best_i = 0;
            bool found = false;
            for (unsigned int i = 0; i < inner; ++i) {
                float v = arena[base + i];
                if (v >= 0.0f && v > best_v) {
                    best_v = v; best_i = i; found = true;
                }
            }
            if (!found) break;
            arena[base + best_i] = -best_v - SENTINEL_EPS;
            cum += best_v;
            picked_count++;
            if (top_p < 1.0f && cum >= top_p) break;
        }
        float new_sum = 0.0f;
        for (unsigned int i = 0; i < inner; ++i) {
            float v = arena[base + i];
            if (v < 0.0f) {
                float restored = -v - SENTINEL_EPS;
                arena[base + i] = restored;
                new_sum += restored;
            } else {
                arena[base + i] = 0.0f;
            }
        }
        float inv_new = 1.0f / fmaxf(new_sum, 1e-12f);
        for (unsigned int i = 0; i < inner; ++i) {
            arena[base + i] *= inv_new;
        }
    }

    // JAX-style seed → key derivation (one Threefry round on the seed).
    unsigned int kx, ky;
    threefry2x32_20(0, 0, seed_lo, seed_hi, &kx, &ky);

    // Gumbel-max sampling: argmax(log p + g) where g = -log(-log(u)).
    float best_score = -3.4e38f;
    unsigned int picked = 0;
    for (unsigned int i = 0; i < inner; ++i) {
        float p = arena[base + i];
        if (p <= 0.0f) continue;
        unsigned int rx, ry;
        threefry2x32_20(row, i, kx, ky, &rx, &ry);
        float u = (float)(rx >> 8) / 16777216.0f;
        float u_safe = fmaxf(u, 1e-30f);
        float g = -logf(-logf(u_safe));
        float score = logf(p) + g;
        if (score > best_score) {
            best_score = score;
            picked = i;
        }
    }
    arena[out_off + row] = (float)picked;
}

// `sample` with a 256-thread block per row. The serial kernel's top-k /
// top-p loop rescans the whole row once per kept token (k · V loads in one
// thread: 201 ms for k = 50 over a 152k vocabulary, and minutes for a
// top-p that keeps thousands). Here the kept set — the m largest
// probabilities, ties by index, as the serial picks — is found by binary
// search over the (non-negative, so monotone) f32 bit patterns, each probe
// one block-wide count or sum. Same temperature, softmax, Threefry key and
// Gumbel-max draw (ties to the lower index).
#define SR_BLOCK 256

__device__ float sr_sum(float v, float* sh) {
    unsigned int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (unsigned int h = SR_BLOCK / 2; h > 0; h >>= 1) {
        if (t < h) sh[t] += sh[t + h];
        __syncthreads();
    }
    float r = sh[0];
    __syncthreads();
    return r;
}

__device__ float sr_max(float v, float* sh) {
    unsigned int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (unsigned int h = SR_BLOCK / 2; h > 0; h >>= 1) {
        if (t < h) sh[t] = fmaxf(sh[t], sh[t + h]);
        __syncthreads();
    }
    float r = sh[0];
    __syncthreads();
    return r;
}

__device__ unsigned int sr_count(unsigned int v, unsigned int* sh) {
    unsigned int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (unsigned int h = SR_BLOCK / 2; h > 0; h >>= 1) {
        if (t < h) sh[t] += sh[t + h];
        __syncthreads();
    }
    unsigned int r = sh[0];
    __syncthreads();
    return r;
}

// Elements of the row whose probability bits are >= x (count) / their sum.
__device__ unsigned int sr_count_ge(const float* row, unsigned int inner, unsigned int x, unsigned int* sh) {
    unsigned int c = 0;
    for (unsigned int i = threadIdx.x; i < inner; i += SR_BLOCK) c += __float_as_uint(row[i]) >= x;
    return sr_count(c, sh);
}

__device__ float sr_sum_ge(const float* row, unsigned int inner, unsigned int x, float* sh) {
    float s = 0.0f;
    for (unsigned int i = threadIdx.x; i < inner; i += SR_BLOCK) {
        float p = row[i];
        if (__float_as_uint(p) >= x) s += p;
    }
    return sr_sum(s, sh);
}

extern "C" __global__ void sample_row(
    float* arena,
    unsigned int outer,
    unsigned int inner,
    unsigned int in_off,
    unsigned int out_off,
    unsigned int top_k,
    unsigned int top_p_bits,
    unsigned int temp_bits,
    unsigned int seed_lo,
    unsigned int seed_hi
) {
    __shared__ float shf[SR_BLOCK];
    __shared__ unsigned int shu[SR_BLOCK];
    __shared__ unsigned int shi[SR_BLOCK];
    unsigned int row = blockIdx.x;
    unsigned int t = threadIdx.x;
    if (row >= outer) return;  // uniform per block
    float* p = arena + in_off + row * inner;
    float temp = __int_as_float((int)temp_bits);
    float top_p = __int_as_float((int)top_p_bits);
    float inv_temp = 1.0f / fmaxf(temp, 1e-6f);

    float m = -3.4e38f;
    for (unsigned int i = t; i < inner; i += SR_BLOCK) {
        float v = p[i] * inv_temp;
        p[i] = v;
        m = fmaxf(m, v);
    }
    m = sr_max(m, shf);
    float se = 0.0f;
    for (unsigned int i = t; i < inner; i += SR_BLOCK) {
        float e = expf(p[i] - m);
        p[i] = e;
        se += e;
    }
    float inv_sum = 1.0f / sr_sum(se, shf);
    for (unsigned int i = t; i < inner; i += SR_BLOCK) p[i] *= inv_sum;
    __syncthreads();

    bool need_filter = (top_k > 0) || (top_p < 1.0f && top_p > 0.0f);
    if (need_filter) {
        // Kept count: k, or fewer when the top-p prefix closes first.
        unsigned int mm = (top_k > 0 && top_k < inner) ? top_k : inner;
        if (top_p < 1.0f && top_p > 0.0f && sr_sum_ge(p, inner, 0u, shf) >= top_p) {
            // Largest x whose ≥x mass reaches top_p — a probability present
            // in the row, where the descending prefix crosses top_p.
            unsigned int lo = 0u, hi = 0x7f800000u;
            while (hi - lo > 1u) {
                unsigned int mid = lo + (hi - lo) / 2u;
                if (sr_sum_ge(p, inner, mid, shf) >= top_p) lo = mid; else hi = mid;
            }
            float above = sr_sum_ge(p, inner, lo + 1u, shf);
            unsigned int c_above = sr_count_ge(p, inner, lo + 1u, shu);
            unsigned int c_eq = sr_count_ge(p, inner, lo, shu) - c_above;
            float val = __uint_as_float(lo);
            unsigned int need = 1u;
            if (val > 0.0f) {
                float r = ceilf((top_p - above) / val);
                need = r < 1.0f ? 1u : (r > (float)c_eq ? c_eq : (unsigned int)r);
            } else {
                need = c_eq;
            }
            unsigned int mp = c_above + need;
            if (mp < mm) mm = mp;
        }
        // The mm-th largest probability (bits), and how many of its ties stay.
        unsigned int lo = 0u, hi = 0x7f800000u;
        while (hi - lo > 1u) {
            unsigned int mid = lo + (hi - lo) / 2u;
            if (sr_count_ge(p, inner, mid, shu) >= mm) lo = mid; else hi = mid;
        }
        unsigned int c_above = sr_count_ge(p, inner, lo + 1u, shu);
        unsigned int ties_kept = mm - c_above;
        // Keep bits > lo, and the first `ties_kept` (by index) at lo; zero the
        // rest. A running count over 256-wide chunks ranks the ties.
        float kept = 0.0f;
        unsigned int tie_base = 0u;
        for (unsigned int start = 0; start < inner; start += SR_BLOCK) {
            unsigned int i = start + t;
            float v = i < inner ? p[i] : 0.0f;
            unsigned int b = __float_as_uint(v);
            unsigned int is_tie = (i < inner && b == lo) ? 1u : 0u;
            shi[t] = is_tie;
            __syncthreads();
            for (unsigned int d = 1; d < SR_BLOCK; d <<= 1) {
                unsigned int x = t >= d ? shi[t - d] : 0u;
                __syncthreads();
                shi[t] += x;
                __syncthreads();
            }
            unsigned int rank = tie_base + shi[t] - is_tie;
            unsigned int chunk_ties = shi[SR_BLOCK - 1];
            __syncthreads();
            if (i < inner) {
                bool keep = b > lo || (is_tie && rank < ties_kept);
                if (keep) kept += v; else p[i] = 0.0f;
            }
            tie_base += chunk_ties;
        }
        float inv_new = 1.0f / fmaxf(sr_sum(kept, shf), 1e-12f);
        for (unsigned int i = t; i < inner; i += SR_BLOCK) p[i] *= inv_new;
        __syncthreads();
    }

    unsigned int kx, ky;
    threefry2x32_20(0, 0, seed_lo, seed_hi, &kx, &ky);
    float best = -3.4e38f;
    unsigned int pick = 0u;
    for (unsigned int i = t; i < inner; i += SR_BLOCK) {
        float pi = p[i];
        if (pi <= 0.0f) continue;
        unsigned int rx, ry;
        threefry2x32_20(row, i, kx, ky, &rx, &ry);
        float u = (float)(rx >> 8) / 16777216.0f;
        float g = -logf(-logf(fmaxf(u, 1e-30f)));
        float score = logf(pi) + g;
        if (score > best) { best = score; pick = i; }  // ascending i: lowest on ties
    }
    // Block argmax, ties to the lower index (the serial scan's first max).
    shf[t] = best;
    shu[t] = pick;
    __syncthreads();
    for (unsigned int h = SR_BLOCK / 2; h > 0; h >>= 1) {
        if (t < h) {
            float a = shf[t], c = shf[t + h];
            if (c > a || (c == a && shu[t + h] < shu[t])) {
                shf[t] = c;
                shu[t] = shu[t + h];
            }
        }
        __syncthreads();
    }
    if (t == 0) arena[out_off + row] = (float)shu[0];
}
