// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
//
// SPDX-License-Identifier: MIT OR Apache-2.0
// Fused GGUF K-quant dequant + GEMV (decode, m == 1).
// Mirrors rlx-vulkan/shaders/dequant_matmul.comp and rlx-cpu gguf_matmul_bt.
//
// Schemes: 0 = Q4_K (256 elems / 144 B), 2 = Q6_K (256 / 210 B), 20 = Q8_0,
// 24 = Q1_0 (128 elems / 18 B) — Bonsai-27B decode path.

// 64-bit weight-base index: packed 27B arenas exceed 4 GiB, so a u32
// `w_word + (rel>>2)` truncates and the GEMV reads the wrong bytes.
// Portable full-lane shuffle mask. HIP static_asserts that the mask is a
// 64-BIT integer (AMD wavefronts are 64 lanes), so the CUDA-idiomatic
// `0xFFFFFFFFu` fails to compile under hipRTC with
// "The mask must be a 64-bit integer" — which kept this whole translation
// unit, and therefore the fused GEMV, off ROCm entirely.
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
#define RLX_SHFL_ALL_LANES 0xFFFFFFFFFFFFFFFFull
#else
#define RLX_SHFL_ALL_LANES 0xFFFFFFFFu
#endif

__device__ __forceinline__ unsigned int rd_byte(
    const float* arena,
    unsigned long long w_word,
    unsigned long long rel
) {
    unsigned int w = __float_as_uint(arena[w_word + (rel >> 2ull)]);
    return (w >> ((rel & 3ull) * 8ull)) & 0xFFu;
}

__device__ __forceinline__ float rd_f16(
    const float* arena,
    unsigned long long w_word,
    unsigned long long rel
) {
    unsigned int w = __float_as_uint(arena[w_word + (rel >> 2ull)]);
    unsigned int h = (w >> ((unsigned int)(rel & 3ull) * 8u)) & 0xFFFFu;
    unsigned int sign = (h >> 15u) & 1u;
    unsigned int exp = (h >> 10u) & 0x1Fu;
    unsigned int mant = (unsigned int)h & 0x3FFu;
    float v;
    if (exp == 0u) {
        v = (float)mant / 1024.0f * exp2f(-14.0f);
    } else if (exp == 31u) {
        v = (mant == 0u) ? __int_as_float(0x7f800000) : 0.0f;
    } else {
        v = (1.0f + (float)mant / 1024.0f) * exp2f((float)((int)exp - 15));
    }
    return (sign != 0u) ? -v : v;
}

// Neumaier compensated sum — same scheme as matmul_bt.cu `precise`.
// Plain f32 reduction on Q1_0 (coarse ±d weights) can flip near-tie argmaxes
// vs dequant+matmul / Metal / CPU.
__device__ __forceinline__ void neumaier_add(float& acc, float& comp, float x) {
    float s = acc + x;
    float err = (fabsf(acc) >= fabsf(x)) ? ((acc - s) + x) : ((x - s) + acc);
    acc = s;
    comp += err;
}

__device__ __forceinline__ int sx8(unsigned int b) {
    return (int)b - 256 * (int)((b >> 7u) & 1u);
}

__device__ __forceinline__ void scale_min_k4(
    const float* arena,
    unsigned long long w_word,
    unsigned int j,
    unsigned int sc_base,
    unsigned int& sc,
    unsigned int& mn
) {
    if (j < 4u) {
        sc = rd_byte(arena, w_word, sc_base + j) & 63u;
        mn = rd_byte(arena, w_word, sc_base + j + 4u) & 63u;
    } else {
        unsigned int a = rd_byte(arena, w_word, sc_base + j + 4u);
        sc = (a & 0x0Fu) | ((rd_byte(arena, w_word, sc_base + j - 4u) >> 6u) << 4u);
        mn = (a >> 4u) | ((rd_byte(arena, w_word, sc_base + j) >> 6u) << 4u);
    }
}

extern "C" __global__ void dequant_matmul_gguf(
    float* arena,
    unsigned int n,
    unsigned int k,
    unsigned int x_off,
    unsigned int w_byte_off,
    unsigned int out_off,
    unsigned int scheme_id
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;

    unsigned long long w_word = (unsigned long long)(w_byte_off / 4u);
    float acc = 0.0f;
    float comp = 0.0f;

    // Q1_0: 128 elems / 18 bytes — fuse dequant into the dot (no local slab).
    if (scheme_id == 24u) {
        unsigned int blocks_per_row = k / 128u;
        for (unsigned int r = 0u; r < blocks_per_row; r++) {
            unsigned long long base =
                ((unsigned long long)j * (unsigned long long)blocks_per_row + (unsigned long long)r)
                * 18ull;
            float d = rd_f16(arena, w_word, base);
            float neg_d = -d;
            unsigned int xb = x_off + r * 128u;
            #pragma unroll 4
            for (unsigned int byte = 0u; byte < 16u; byte++) {
                unsigned int qs = rd_byte(arena, w_word, base + 2ull + (unsigned long long)byte);
                #pragma unroll
                for (unsigned int bit = 0u; bit < 8u; bit++) {
                    float w = ((qs >> bit) & 1u) ? d : neg_d;
                    float p = arena[xb + byte * 8u + bit] * w;
                    float e = __fmaf_rn(arena[xb + byte * 8u + bit], w, -p);
                    neumaier_add(acc, comp, p);
                    comp += e;
                }
            }
        }
        arena[out_off + j] = acc + comp;
        return;
    }

    unsigned int blocks_per_row = k / 256u;
    unsigned int block_bytes = (scheme_id == 0u) ? 144u : 210u;
    float blk[256];

    for (unsigned int r = 0u; r < blocks_per_row; r++) {
        unsigned int gbi = j * blocks_per_row + r;
        unsigned int base = gbi * block_bytes;

        if (scheme_id == 0u) {
            float d = rd_f16(arena, w_word, base);
            float dmin = rd_f16(arena, w_word, base + 2u);
            unsigned int sc_base = base + 4u;
            unsigned int qs_base = base + 16u;
            unsigned int out_i = 0u;
            unsigned int is = 0u;
            for (unsigned int jj = 0u; jj < 8u; jj += 2u) {
                unsigned int sc0, m0, sc1, m1;
                scale_min_k4(arena, w_word, jj, sc_base, sc0, m0);
                scale_min_k4(arena, w_word, jj + 1u, sc_base, sc1, m1);
                float d0 = d * (float)sc0;
                float m0f = dmin * (float)m0;
                float d1 = d * (float)sc1;
                float m1f = dmin * (float)m1;
                for (unsigned int l = 0u; l < 32u; l++) {
                    unsigned int q = rd_byte(arena, w_word, qs_base + is + l);
                    blk[out_i++] = d0 * (float)(q & 0x0Fu) - m0f;
                }
                for (unsigned int l = 0u; l < 32u; l++) {
                    unsigned int q = rd_byte(arena, w_word, qs_base + is + l);
                    blk[out_i++] = d1 * (float)(q >> 4u) - m1f;
                }
                is += 32u;
            }
        } else {
            unsigned int ql_base = base;
            unsigned int qh_base = base + 128u;
            unsigned int sc_base = base + 192u;
            float d = rd_f16(arena, w_word, base + 208u);
            for (unsigned int h = 0u; h < 2u; h++) {
                unsigned int dst_base = h * 128u;
                unsigned int ql_off = h * 64u;
                unsigned int qh_off = h * 32u;
                unsigned int sc_off = h * 8u;
                for (unsigned int l = 0u; l < 32u; l++) {
                    unsigned int isb = l / 16u;
                    unsigned int qhb = rd_byte(arena, w_word, qh_base + qh_off + l);
                    unsigned int lo0 = rd_byte(arena, w_word, ql_base + ql_off + l);
                    unsigned int lo1 = rd_byte(arena, w_word, ql_base + ql_off + l + 32u);
                    int q1 = (int)((lo0 & 0x0Fu) | ((qhb & 3u) << 4u)) - 32;
                    int q2 = (int)((lo1 & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32;
                    int q3 = (int)((lo0 >> 4u) | (((qhb >> 4u) & 3u) << 4u)) - 32;
                    int q4 = (int)((lo1 >> 4u) | (((qhb >> 6u) & 3u) << 4u)) - 32;
                    blk[dst_base + l] =
                        d * (float)sx8(rd_byte(arena, w_word, sc_base + sc_off + isb)) * (float)q1;
                    blk[dst_base + l + 32u] =
                        d * (float)sx8(rd_byte(arena, w_word, sc_base + sc_off + isb + 2u)) * (float)q2;
                    blk[dst_base + l + 64u] =
                        d * (float)sx8(rd_byte(arena, w_word, sc_base + sc_off + isb + 4u)) * (float)q3;
                    blk[dst_base + l + 96u] =
                        d * (float)sx8(rd_byte(arena, w_word, sc_base + sc_off + isb + 6u)) * (float)q4;
                }
            }
        }

        unsigned int xb = x_off + r * 256u;
        for (unsigned int t = 0u; t < 256u; t++) {
            acc += arena[xb + t] * blk[t];
        }
    }

    arena[out_off + j] = acc;
}


// Cooperative Q1_0 GEMV: one block per output row, threads split weight blocks.
// Uses 64-bit offsets so packed arenas >4 GiB address correctly.
// Compensated (Neumaier) accumulation matches matmul_bt precise / Metal
// dequant+matmul so decode argmaxes stay on the Metal token path.
extern "C" __global__ void dequant_matmul_gguf_q1_gemv(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned long long j = blockIdx.x;
    if (j >= n) return;

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long blocks_per_row = k / 128ull;
    float acc = 0.0f;
    float comp = 0.0f;

    for (unsigned long long r = threadIdx.x; r < blocks_per_row; r += blockDim.x) {
        unsigned long long base = (j * blocks_per_row + r) * 18ull;
        float d = rd_f16(arena, w_word, base);
        float neg_d = -d;
        unsigned long long xb = x_off + r * 128ull;
        #pragma unroll 4
        for (unsigned int byte = 0u; byte < 16u; byte++) {
            unsigned int qs = rd_byte(arena, w_word, base + 2ull + (unsigned long long)byte);
            #pragma unroll
            for (unsigned int bit = 0u; bit < 8u; bit++) {
                float w = ((qs >> bit) & 1u) ? d : neg_d;
                float xv = arena[xb + (unsigned long long)(byte * 8u + bit)];
                float p = xv * w;
                float e = __fmaf_rn(xv, w, -p);
                neumaier_add(acc, comp, p);
                comp += e;
            }
        }
    }

    // Tree-reduce (acc, comp) pairs — fold compensation after each add.
    __shared__ float smem_acc[256];
    __shared__ float smem_comp[256];
    unsigned int tid = threadIdx.x;
    smem_acc[tid] = acc;
    smem_comp[tid] = comp;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float a = smem_acc[tid];
            float c = smem_comp[tid];
            float a2 = smem_acc[tid + s];
            float c2 = smem_comp[tid + s];
            float ssum = a + a2;
            float err = (fabsf(a) >= fabsf(a2)) ? ((a - ssum) + a2) : ((a2 - ssum) + a);
            smem_acc[tid] = ssum;
            smem_comp[tid] = c + c2 + err;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        arena[out_off + j] = smem_acc[0] + smem_comp[0];
    }
}

// Cooperative Q2_0 GEMV (PrismML Ternary-Bonsai / Doses AI Pestle factors).
// One block per output row; threads split the k/128 blocks. Fusing dequant
// into the dot is what makes this worth having: the scratch path materializes
// the whole [n, k] weight as f32 first, which for Pestle's 248320-row lm_head
// is a 5.1 GiB slab that will not fit beside the packed weights on a 16 GiB
// card. Block layout: f16 scale + 32 bytes of 2-bit codes, value = (q-1)*d.
// Neumaier-compensated accumulation + tree reduce, matching the Q1_0 path.
extern "C" __global__ void dequant_matmul_gguf_q2_gemv(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned long long j = blockIdx.x;
    if (j >= n) return;

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long blocks_per_row = k / 128ull;
    float acc = 0.0f;
    float comp = 0.0f;

    for (unsigned long long r = threadIdx.x; r < blocks_per_row; r += blockDim.x) {
        unsigned long long base = (j * blocks_per_row + r) * 34ull;
        float d = rd_f16(arena, w_word, base);
        unsigned long long xb = x_off + r * 128ull;
        #pragma unroll 4
        for (unsigned int byte = 0u; byte < 32u; byte++) {
            unsigned int qs = rd_byte(arena, w_word, base + 2ull + (unsigned long long)byte);
            #pragma unroll
            for (unsigned int c = 0u; c < 4u; c++) {
                float w = (float)((int)((qs >> (2u * c)) & 3u) - 1) * d;
                float xv = arena[xb + (unsigned long long)(byte * 4u + c)];
                float p = xv * w;
                float e = __fmaf_rn(xv, w, -p);
                neumaier_add(acc, comp, p);
                comp += e;
            }
        }
    }

    __shared__ float smem_acc[256];
    __shared__ float smem_comp[256];
    unsigned int tid = threadIdx.x;
    smem_acc[tid] = acc;
    smem_comp[tid] = comp;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float a = smem_acc[tid];
            float c = smem_comp[tid];
            float a2 = smem_acc[tid + s];
            float c2 = smem_comp[tid + s];
            float ssum = a + a2;
            float err = (fabsf(a) >= fabsf(a2)) ? ((a - ssum) + a2) : ((a2 - ssum) + a);
            smem_acc[tid] = ssum;
            smem_comp[tid] = c + c2 + err;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        arena[out_off + j] = smem_acc[0] + smem_comp[0];
    }
}

// Cooperative G8_0 GEMV (Doses AI Pestle `token_embd` / lm_head). 32 elements
// per block / 16 bytes: four **bf16** scales, one per group of 8, then 8 bytes
// of 2-bit codes; value = (q-1)*bf16(d[j/8]). The per-group-of-8 scale is the
// whole point of the format — a single block-wide scale reads as garbage.
extern "C" __global__ void dequant_matmul_gguf_g8_gemv(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned long long j = blockIdx.x;
    if (j >= n) return;

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long blocks_per_row = k / 32ull;
    float acc = 0.0f;
    float comp = 0.0f;

    for (unsigned long long r = threadIdx.x; r < blocks_per_row; r += blockDim.x) {
        unsigned long long base = (j * blocks_per_row + r) * 16ull;
        unsigned long long xb = x_off + r * 32ull;
        #pragma unroll
        for (unsigned int g = 0u; g < 4u; g++) {
            // bf16 = the top 16 bits of an f32.
            unsigned int lo = rd_byte(arena, w_word, base + (unsigned long long)(g * 2u));
            unsigned int hi = rd_byte(arena, w_word, base + (unsigned long long)(g * 2u + 1u));
            float d = __uint_as_float((lo | (hi << 8u)) << 16u);
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; t++) {
                unsigned int e = g * 8u + t;
                unsigned int qs = rd_byte(arena, w_word, base + 8ull + (unsigned long long)(e >> 2u));
                float w = (float)((int)((qs >> (2u * (e & 3u))) & 3u) - 1) * d;
                float xv = arena[xb + (unsigned long long)e];
                float p = xv * w;
                float er = __fmaf_rn(xv, w, -p);
                neumaier_add(acc, comp, p);
                comp += er;
            }
        }
    }

    __shared__ float smem_acc[256];
    __shared__ float smem_comp[256];
    unsigned int tid = threadIdx.x;
    smem_acc[tid] = acc;
    smem_comp[tid] = comp;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float a = smem_acc[tid];
            float c = smem_comp[tid];
            float a2 = smem_acc[tid + s];
            float c2 = smem_comp[tid + s];
            float ssum = a + a2;
            float err = (fabsf(a) >= fabsf(a2)) ? ((a - ssum) + a2) : ((a2 - ssum) + a);
            smem_acc[tid] = ssum;
            smem_comp[tid] = c + c2 + err;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        arena[out_off + j] = smem_acc[0] + smem_comp[0];
    }
}

// Cooperative Q4_K GEMV: one block per output row, threads split the k/256
// super-blocks (contiguous in the row-major weight → coalesced loads, unlike
// the one-thread-per-row `dequant_matmul_gguf` whose 32 lanes each stride a
// whole row). Dequant is fused into the dot on-the-fly (no `float blk[256]`
// local slab → no local-memory spill). Neumaier-compensated accumulation +
// tree reduce, matching the Q1_0 path — tighter than the plain-f32 `acc +=`
// of the scalar kernel, so decode argmaxes stay on the reference token path.
// 64-bit offsets for packed arenas > 4 GiB. Block size ≤ 256 (smem sizing).
extern "C" __global__ void dequant_matmul_gguf_q4k_gemv(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned long long j = blockIdx.x;
    if (j >= n) return;

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long blocks_per_row = k / 256ull;
    float acc = 0.0f;
    float comp = 0.0f;

    for (unsigned long long r = threadIdx.x; r < blocks_per_row; r += blockDim.x) {
        unsigned long long base = (j * blocks_per_row + r) * 144ull;
        float d = rd_f16(arena, w_word, base);
        float dmin = rd_f16(arena, w_word, base + 2ull);
        unsigned int sc_base = (unsigned int)(base + 4ull); // within-tensor byte off
        unsigned long long qs_base = base + 16ull;
        unsigned long long xb = x_off + r * 256ull;
        unsigned int out_i = 0u;
        unsigned int is = 0u;
        for (unsigned int jj = 0u; jj < 8u; jj += 2u) {
            unsigned int sc0, m0, sc1, m1;
            scale_min_k4(arena, w_word, jj, sc_base, sc0, m0);
            scale_min_k4(arena, w_word, jj + 1u, sc_base, sc1, m1);
            float d0 = d * (float)sc0;
            float m0f = dmin * (float)m0;
            float d1 = d * (float)sc1;
            float m1f = dmin * (float)m1;
            for (unsigned int l = 0u; l < 32u; l++) {
                unsigned int q = rd_byte(arena, w_word, qs_base + (unsigned long long)(is + l));
                float w = d0 * (float)(q & 0x0Fu) - m0f;
                float xv = arena[xb + (unsigned long long)out_i];
                float p = xv * w;
                float e = __fmaf_rn(xv, w, -p);
                neumaier_add(acc, comp, p);
                comp += e;
                out_i++;
            }
            for (unsigned int l = 0u; l < 32u; l++) {
                unsigned int q = rd_byte(arena, w_word, qs_base + (unsigned long long)(is + l));
                float w = d1 * (float)(q >> 4u) - m1f;
                float xv = arena[xb + (unsigned long long)out_i];
                float p = xv * w;
                float e = __fmaf_rn(xv, w, -p);
                neumaier_add(acc, comp, p);
                comp += e;
                out_i++;
            }
            is += 32u;
        }
    }

    __shared__ float smem_acc[256];
    __shared__ float smem_comp[256];
    unsigned int tid = threadIdx.x;
    smem_acc[tid] = acc;
    smem_comp[tid] = comp;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float a = smem_acc[tid];
            float c = smem_comp[tid];
            float a2 = smem_acc[tid + s];
            float c2 = smem_comp[tid + s];
            float ssum = a + a2;
            float err = (fabsf(a) >= fabsf(a2)) ? ((a - ssum) + a2) : ((a2 - ssum) + a);
            smem_acc[tid] = ssum;
            smem_comp[tid] = c + c2 + err;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        arena[out_off + j] = smem_acc[0] + smem_comp[0];
    }
}

// Warp-per-row Q4_K GEMV: one WARP (32 lanes) per output row; the 32 lanes
// split the 256 elements of each super-block (strided -> coalesced x + qs loads),
// so occupancy stays full at small k (k=1024 -> 4 super-blocks/row would leave
// the block-per-row `..._q4k_gemv` kernel with only 4 active lanes of 128).
// Same fused dequant math + per-lane Neumaier accumulation; warp-shuffle reduce.
// One thread block holds `blockDim.x / 32` output rows.
extern "C" __global__ void dequant_matmul_gguf_q4k_gemv_warp(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    const unsigned int WARP = 32u;
    unsigned int warps_per_block = blockDim.x / WARP;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp_id = threadIdx.x >> 5u;
    unsigned long long j = (unsigned long long)blockIdx.x * warps_per_block + warp_id;
    if (j >= n) return;

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long blocks_per_row = k / 256ull;
    float acc = 0.0f;
    float comp = 0.0f;

    for (unsigned long long r = 0ull; r < blocks_per_row; r++) {
        unsigned long long base = (j * blocks_per_row + r) * 144ull;
        float d = rd_f16(arena, w_word, base);
        float dmin = rd_f16(arena, w_word, base + 2ull);
        unsigned int sc_base = (unsigned int)(base + 4ull);
        unsigned long long qs_base = base + 16ull;
        unsigned long long xb = x_off + r * 256ull;
        // lane strides the 256 elements: oi = lane, lane+32, ... (8 per lane).
        for (unsigned int oi = lane; oi < 256u; oi += WARP) {
            unsigned int pair = oi >> 6u;      // 0..3 (which 64-elem low/high pair)
            unsigned int wp = oi & 63u;        // 0..63 within the pair
            unsigned int hi = wp >> 5u;        // 0 = low nibble, 1 = high nibble
            unsigned int l = wp & 31u;         // 0..31 byte index within sub-block
            unsigned int sub = pair * 2u + hi; // 0..7 sub-block (scale/min index)
            unsigned int sc, mn;
            scale_min_k4(arena, w_word, sub, sc_base, sc, mn);
            unsigned int q = rd_byte(arena, w_word, qs_base + (unsigned long long)(pair * 32u + l));
            unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
            float w = d * (float)sc * (float)nib - dmin * (float)mn;
            float xv = arena[xb + (unsigned long long)oi];
            float p = xv * w;
            float e = __fmaf_rn(xv, w, -p);
            neumaier_add(acc, comp, p);
            comp += e;
        }
    }

    // Warp-shuffle reduce acc and comp separately, then combine (mirrors the
    // block kernel's smem_acc[0] + smem_comp[0]).
    for (unsigned int off = WARP >> 1u; off > 0u; off >>= 1u) {
        acc += __shfl_down_sync(RLX_SHFL_ALL_LANES, acc, off);
        comp += __shfl_down_sync(RLX_SHFL_ALL_LANES, comp, off);
    }
    if (lane == 0u) {
        arena[out_off + j] = acc + comp;
    }
}

// 8 bytes from tensor byte `rel` at any alignment: three word loads (not
// eight `rd_byte`s), returned as two little-endian words.
__device__ __forceinline__ void rd8(
    const float* arena,
    unsigned long long w_word,
    unsigned long long rel,
    unsigned int& lo,
    unsigned int& hi
) {
    unsigned long long w = w_word + (rel >> 2ull);
    unsigned int a = __float_as_uint(arena[w]);
    unsigned int b = __float_as_uint(arena[w + 1ull]);
    unsigned int sh = (unsigned int)(rel & 3ull) * 8u;
    if (sh == 0u) {
        lo = a;
        hi = b;
        return;
    }
    unsigned int c = __float_as_uint(arena[w + 2ull]);
    lo = (a >> sh) | (b << (32u - sh));
    hi = (b >> sh) | (c << (32u - sh));
}

// f16 at tensor byte `rel`, by bits: normals and zero exactly, the rest
// through `rd_f16`. No `exp2f` on the common path.
__device__ __forceinline__ float rd_f16_bits(
    const float* arena,
    unsigned long long w_word,
    unsigned long long rel
) {
    unsigned int w = __float_as_uint(arena[w_word + (rel >> 2ull)]);
    unsigned int h = (w >> ((unsigned int)(rel & 3ull) * 8u)) & 0xFFFFu;
    unsigned int exp = (h >> 10u) & 0x1Fu;
    if (exp == 0u || exp == 31u) {
        return ((h & 0x7FFFu) == 0u) ? __uint_as_float((h & 0x8000u) << 16u)
                                      : rd_f16(arena, w_word, rel);
    }
    return __uint_as_float(((h & 0x8000u) << 16u) | ((exp + 112u) << 23u) | ((h & 0x3FFu) << 13u));
}

// Accumulate `x · w` over 8 consecutive weights of a GGUF row from element
// `e0` (a multiple of 8, so all 8 share one scale group): the block's scales
// decode once per chunk, not per element. `row_base` = the row's first byte.
// Q8_0 (20): 32 elems / 34 B, f16 d then 32 i8. Q4_K (0): 256 / 144 B.
// Q5_K (1): 256 / 176 B, Q4_K's layout plus a 32-byte plane of fifth bits.
// Q6_K (2): 256 / 210 B. Same decode as the scalar `dequant_matmul_gguf`
// above and rlx-gguf.
// The 8 weights at elements `e0..e0+8` of the row at `row_base`, decoded.
// One OCP FP8 code to f32 by building its bits — exact, no exp2: E4M3
// (`Fp8E4m3B128`; only S.1111.111 is NaN) or E5M2 (`Fp8E5m2B128`; IEEE-like
// inf / NaN at exponent 31), like the CPU codec.
__device__ __forceinline__ float fp8_dec(unsigned int c, bool e5) {
    float v;
    if (e5) {
        unsigned int e = (c >> 2u) & 31u, m = c & 3u;
        v = (e == 0u) ? (float)m * 1.52587890625e-05f
            : (e == 31u) ? __uint_as_float(m == 0u ? 0x7F800000u : 0x7FC00000u)
            : __uint_as_float(((e + 112u) << 23u) | (m << 21u));
    } else {
        unsigned int e = (c >> 3u) & 15u, m = c & 7u;
        v = (e == 0u) ? (float)m * 0.001953125f
            : __uint_as_float(((e + 120u) << 23u) | (m << 20u));
        if ((c & 0x7Fu) == 0x7Fu) v = __uint_as_float(0x7FC00000u);
    }
    return (c & 0x80u) ? -v : v;
}

__device__ __forceinline__ void gguf_load8(
    const float* arena,
    unsigned long long w_word,
    unsigned long long row_base,
    unsigned int scheme_id,
    unsigned long long e0,
    float w[8]
) {
    if (scheme_id == 30u || scheme_id == 31u) {
        // Fp8E4m3B128 / Fp8E5m2B128: f32 scale | 128 codes (132 bytes / 128 elems).
        bool e5 = scheme_id == 31u;
        unsigned long long base = row_base + (e0 >> 7ull) * 132ull;
        unsigned int sb, unused, q0, q1;
        rd8(arena, w_word, base, sb, unused);
        float d = __uint_as_float(sb);
        rd8(arena, w_word, base + 4ull + (e0 & 127ull), q0, q1);
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
            w[t] = fp8_dec(b, e5) * d;
        }
    } else if (scheme_id == 20u) {
        unsigned long long base = row_base + (e0 >> 5ull) * 34ull;
        float d = rd_f16_bits(arena, w_word, base);
        unsigned int q0, q1;
        rd8(arena, w_word, base + 2ull + (e0 & 31ull), q0, q1);
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
            w[t] = d * (float)sx8(b);
        }
    } else if (scheme_id == 11u) {
        // NVFP4: 4 UE4M3 sub-block scales + 32 nibble bytes (36 B / 64 elems).
        unsigned long long base = row_base + (e0 >> 6ull) * 36ull;
        unsigned int oi = (unsigned int)(e0 & 63ull);
        unsigned int sb = oi >> 4u;
        unsigned int hi = (oi >> 3u) & 1u;
        unsigned int e = rd_byte(arena, w_word, base + (unsigned long long)sb);
        unsigned int exp_v = (e >> 3u) & 0xFu;
        unsigned int mant = e & 0x7u;
        float s;
        if (e == 0u || e == 0x7Fu) {
            s = 0.0f;
        } else if (exp_v == 0u) {
            s = (float)mant * exp2f(-9.0f);
        } else {
            s = (1.0f + (float)mant / 8.0f) * exp2f((float)((int)exp_v - 7));
        }
        unsigned int q0, q1;
        rd8(arena, w_word, base + 4ull + (unsigned long long)(sb * 8u), q0, q1);
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int b = ((t < 4u) ? (q0 >> (t * 8u)) : (q1 >> ((t - 4u) * 8u))) & 0xFFu;
            unsigned int nib = hi ? (b >> 4u) : (b & 0x0Fu);
            const float mag = (nib & 7u) == 0u ? 0.0f
                : (nib & 7u) == 1u ? 0.5f
                : (nib & 7u) == 2u ? 1.0f
                : (nib & 7u) == 3u ? 1.5f
                : (nib & 7u) == 4u ? 2.0f
                : (nib & 7u) == 5u ? 3.0f
                : (nib & 7u) == 6u ? 4.0f
                : 6.0f;
            w[t] = s * ((nib & 8u) ? -mag : mag);
        }
    } else if (scheme_id <= 1u) {
        unsigned int q5 = scheme_id;
        unsigned int oi = (unsigned int)(e0 & 255ull);
        unsigned long long base = row_base + (e0 >> 8ull) * (q5 ? 176ull : 144ull);
        unsigned int pair = oi >> 6u;
        unsigned int hi = (oi >> 5u) & 1u;
        unsigned int l0 = oi & 31u;
        unsigned int sc, mn;
        scale_min_k4(arena, w_word, pair * 2u + hi, (unsigned int)(base + 4ull), sc, mn);
        float dl = rd_f16_bits(arena, w_word, base) * (float)sc;
        float ml = rd_f16_bits(arena, w_word, base + 2ull) * (float)mn;
        unsigned int q0, q1, h0 = 0u, h1 = 0u;
        rd8(arena, w_word, base + (q5 ? 48ull : 16ull) + (unsigned long long)(pair * 32u + l0), q0, q1);
        if (q5) {
            rd8(arena, w_word, base + 16ull + (unsigned long long)l0, h0, h1);
        }
        unsigned int bit = pair * 2u + hi;
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int sh = (t & 3u) * 8u;
            unsigned int q = ((t < 4u) ? (q0 >> sh) : (q1 >> sh)) & 0xFFu;
            unsigned int nib = hi ? (q >> 4u) : (q & 0x0Fu);
            if (q5) {
                unsigned int qh = ((t < 4u) ? (h0 >> sh) : (h1 >> sh)) & 0xFFu;
                nib += ((qh >> bit) & 1u) << 4u;
            }
            w[t] = dl * (float)nib - ml;
        }
    } else {
        // Q6_K: two halves of 128; in each, four runs of 32 (`quad`).
        unsigned int oi = (unsigned int)(e0 & 255ull);
        unsigned long long base = row_base + (e0 >> 8ull) * 210ull;
        unsigned int h = oi >> 7u;
        unsigned int quad = (oi >> 5u) & 3u;
        unsigned int l0 = oi & 31u;
        float dl = rd_f16_bits(arena, w_word, base + 208ull)
            * (float)sx8(rd_byte(arena, w_word, base + 192ull + (unsigned long long)(h * 8u + (l0 >> 4u) + quad * 2u)));
        unsigned int l0w, l1w, h0w, h1w;
        rd8(arena, w_word, base + (unsigned long long)(h * 64u + l0 + (quad & 1u) * 32u), l0w, l1w);
        rd8(arena, w_word, base + 128ull + (unsigned long long)(h * 32u + l0), h0w, h1w);
        unsigned int lo_shift = (quad >> 1u) * 4u;
        unsigned int qh_shift = quad * 2u;
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            unsigned int sh = (t & 3u) * 8u;
            unsigned int lo = ((t < 4u) ? (l0w >> sh) : (l1w >> sh)) & 0xFFu;
            unsigned int qhb = ((t < 4u) ? (h0w >> sh) : (h1w >> sh)) & 0xFFu;
            int q = (int)(((lo >> lo_shift) & 0x0Fu) | (((qhb >> qh_shift) & 3u) << 4u)) - 32;
            w[t] = dl * (float)q;
        }
    }
}

// `total` consecutive weights to f32 at `dst_off` (16-byte aligned), for the
// schemes `gguf_load8` reads: 8 neighbouring values per thread, so a warp
// fills whole 32-byte transactions. `dequant_gguf` runs one thread per block,
// whose stores lie a block (1 KiB) apart. `total` is a multiple of 8.
extern "C" __global__ void dequant_gguf_elem(
    float* arena,
    unsigned long long w_byte_off,
    unsigned long long dst_off,
    unsigned long long total,
    unsigned int scheme_id
) {
    unsigned long long e0 =
        ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) * 8ull;
    if (e0 >= total) return;
    float w[8];
    gguf_load8(arena, w_byte_off / 4ull, w_byte_off & 3ull, scheme_id, e0, w);
    float4* dst = reinterpret_cast<float4*>(arena + dst_off + e0);
    dst[0] = make_float4(w[0], w[1], w[2], w[3]);
    dst[1] = make_float4(w[4], w[5], w[6], w[7]);
}

// `x[e0..e0+8] · w`, compensated into `acc` / `comp`. Where `x` is 16-byte
// aligned (`x4`) the 8 values come in two vector loads rather than eight:
// the same values, so the same sums.
__device__ __forceinline__ void gguf_acc8(
    const float* w,
    const float* x,
    unsigned long long e0,
    float& acc,
    float& comp,
    bool x4 = false
) {
    float xs[8];
    if (x4) {
        float4 a = *reinterpret_cast<const float4*>(x + e0);
        float4 b = *reinterpret_cast<const float4*>(x + e0 + 4ull);
        xs[0] = a.x; xs[1] = a.y; xs[2] = a.z; xs[3] = a.w;
        xs[4] = b.x; xs[5] = b.y; xs[6] = b.z; xs[7] = b.w;
    } else {
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; t++) {
            xs[t] = x[e0 + t];
        }
    }
    #pragma unroll
    for (unsigned int t = 0u; t < 8u; t++) {
        float xv = xs[t];
        float p = xv * w[t];
        float er = __fmaf_rn(xv, w[t], -p);
        neumaier_add(acc, comp, p);
        comp += er;
    }
}

__device__ __forceinline__ void gguf_dot8(
    const float* arena,
    unsigned long long w_word,
    unsigned long long row_base,
    unsigned int scheme_id,
    unsigned long long e0,
    const float* x,
    float& acc,
    float& comp
) {
    float w[8];
    gguf_load8(arena, w_word, row_base, scheme_id, e0, w);
    gguf_acc8(w, x, e0, acc, comp);
}

// The compensated sum of one output row's 32 lanes (an aligned group of 32
// threads), at its first lane: the pairwise tree lane i += lane i + s for
// s = 16 … 1, each pair merged Neumaier-style. Register shuffles (width 32,
// so a 64-lane wavefront holds two rows) instead of shared memory: the old
// form paid five block-wide barriers per row, a second set for each further
// activation row, and that — not the weight bytes — set a 3584×1024 Q8_0
// GEMV at ~30 GB/s on a 780M. Same pairs in the same order, so the same bits.
__device__ __forceinline__ float row32_sum(float acc, float comp) {
    #pragma unroll
    for (unsigned int s = 16u; s > 0u; s >>= 1u) {
        float a2 = __shfl_down_sync(RLX_SHFL_ALL_LANES, acc, s, 32);
        float c2 = __shfl_down_sync(RLX_SHFL_ALL_LANES, comp, s, 32);
        float ssum = acc + a2;
        float err = (fabsf(acc) >= fabsf(a2)) ? ((acc - ssum) + a2) : ((a2 - ssum) + acc);
        acc = ssum;
        comp = comp + c2 + err;
    }
    return acc + comp;
}

// Decode GEMV (m == 1) for Q8_0 / Q4_K / Q5_K / Q6_K / FP8-B128: 32 threads per output
// row, `blockDim.x / 32` rows per block, each thread taking chunks of 8
// consecutive elements — every thread works at any k (the block-strided
// kernels leave all but k/256 of 128 threads idle at k = 1024), and one
// block-wide reduction serves several rows. Neumaier accumulation and tree
// reduce as in the kernels above. Needs k % 8 == 0; block size ≤ 256 and a
// multiple of 32 (smem sizing). Launch ceil(n / (blockDim.x / 32)) blocks.
extern "C" __global__ void dequant_matmul_gguf_gemv_elem(
    float* arena,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off,
    unsigned int scheme_id
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (scheme_id == 20u) ? (k / 32ull) * 34ull
        : (scheme_id == 30u || scheme_id == 31u) ? (k / 128ull) * 132ull
        : (k / 256ull) * ((scheme_id == 0u) ? 144ull : (scheme_id == 1u) ? 176ull : 210ull);
    float acc = 0.0f;
    float comp = 0.0f;
    // No early return: every thread reaches the barriers below.
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        bool x4 = (x_off & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            float w[8];
            gguf_load8(arena, w_word, row_base, scheme_id, e0, w);
            gguf_acc8(w, arena + x_off, e0, acc, comp, x4);
        }
    }
    // Every lane of a row shuffles (a row is all in or all out of range).
    float sum = row32_sum(acc, comp);
    if (lane == 0u && j < n) {
        arena[out_off + j] = sum;
    }
}

// `dequant_matmul_gguf_gemv_elem` for `m` (≤ 4) activation rows at once, a
// speculative verify step's: each weight chunk is decoded once and dotted with
// every row. A row's sums run in the m = 1 kernel's order, so each output row
// is that kernel's bit for bit.
#define GGUF_GEMV_MAX_ROWS 4u
extern "C" __global__ void dequant_matmul_gguf_gemv_rows(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off,
    unsigned int scheme_id
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (scheme_id == 20u) ? (k / 32ull) * 34ull
        : (scheme_id == 30u || scheme_id == 31u) ? (k / 128ull) * 132ull
        : (k / 256ull) * ((scheme_id == 0u) ? 144ull : (scheme_id == 1u) ? 176ull : 210ull);
    float acc[GGUF_GEMV_MAX_ROWS] = {0.0f, 0.0f, 0.0f, 0.0f};
    float comp[GGUF_GEMV_MAX_ROWS] = {0.0f, 0.0f, 0.0f, 0.0f};
    // No early return: every thread reaches the barriers below.
    if (j < n) {
        unsigned long long row_base = j * row_bytes;
        // Row r's x starts r·k floats on: aligned for every row when k % 4 == 0.
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            float w[8];
            gguf_load8(arena, w_word, row_base, scheme_id, e0, w);
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
                if (r < m) {
                    gguf_acc8(w, arena + x_off + r * k, e0, acc[r], comp[r], x4);
                }
            }
        }
    }

    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_MAX_ROWS; r++) {
        if (r < m) {
            float sum = row32_sum(acc[r], comp[r]);
            if (lane == 0u && j < n) {
                arena[out_off + r * n + j] = sum;
            }
        }
    }
}


// Grouped (MoE) GEMV for a small row block (m <= 16) — capture-safe path for
// gguf_gpu::run_dequant_grouped_matmul_gguf_small_m (no host counting-sort DtoH).
#define GGUF_GEMV_ID_ROWS 16u
extern "C" __global__ void dequant_matmul_gguf_gemv_rows_id(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off,
    unsigned int scheme_id,
    unsigned long long ids_off,
    unsigned long long slab_bytes
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (tid >> 5u);
    unsigned long long expert = (unsigned long long)blockIdx.y;

    bool take[GGUF_GEMV_ID_ROWS];
    unsigned int rows = (unsigned int)((m < GGUF_GEMV_ID_ROWS) ? m : GGUF_GEMV_ID_ROWS);
    bool any = false;
    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_ID_ROWS; r++) {
        take[r] = false;
        if (r < rows) {
            float f = arena[ids_off + (unsigned long long)r];
            int e = (int)f;
            take[r] = (e >= 0) && ((unsigned long long)e == expert);
            any = any || take[r];
            // No expert block claims a row routed outside `[0, gridDim.y)`;
            // zero it so the output doesn't keep the previous run's values.
            if (expert == 0ull && lane == 0u && j < n
                && (e < 0 || (unsigned int)e >= gridDim.y)) {
                arena[out_off + (unsigned long long)r * n + j] = 0.0f;
            }
        }
    }
    if (!any) return;

    unsigned long long w_word = w_byte_off / 4ull;
    unsigned long long row_bytes = (scheme_id == 20u) ? (k / 32ull) * 34ull
        : (scheme_id == 11u) ? (k / 64ull) * 36ull
        : (scheme_id == 30u || scheme_id == 31u) ? (k / 128ull) * 132ull
        : (k / 256ull) * ((scheme_id == 0u) ? 144ull : (scheme_id == 1u) ? 176ull : 210ull);
    float acc[GGUF_GEMV_ID_ROWS];
    float comp[GGUF_GEMV_ID_ROWS];
    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_ID_ROWS; r++) {
        acc[r] = 0.0f;
        comp[r] = 0.0f;
    }
    if (j < n) {
        // Expert offset in bytes: a slab need not be a whole number of words
        // (Q8_0 rows are 34 B each), and `rd8` / `rd_byte` take the remainder.
        unsigned long long row_base = expert * slab_bytes + j * row_bytes;
        bool x4 = (x_off & 3ull) == 0ull && (k & 3ull) == 0ull;
        for (unsigned long long e0 = (unsigned long long)lane * 8ull; e0 < k; e0 += 256ull) {
            float w[8];
            gguf_load8(arena, w_word, row_base, scheme_id, e0, w);
            #pragma unroll
            for (unsigned int r = 0u; r < GGUF_GEMV_ID_ROWS; r++) {
                if (take[r]) {
                    gguf_acc8(w, arena + x_off + (unsigned long long)r * k, e0, acc[r], comp[r], x4);
                }
            }
        }
    }

    #pragma unroll
    for (unsigned int r = 0u; r < GGUF_GEMV_ID_ROWS; r++) {
        if (r < rows && take[r]) {
            float sum = row32_sum(acc[r], comp[r]);
            if (lane == 0u && j < n) {
                arena[out_off + (unsigned long long)r * n + j] = sum;
            }
        }
    }
}

// ── Q4_K with plain f32 sums ─────────────────────────────────────────────
//
// The kernels above compensate every product (a dozen operations per weight),
// which leaves a GEMV waiting for arithmetic instead of memory. These read a
// weight as 16 packed bytes per thread and spend two multiply-adds on it.
// `k` is a multiple of 256, `x_off` of 4 and `w_byte_off` of 16.

// f16 bits to f32 (finite values).
__device__ __forceinline__ float rd_f16_half(unsigned int h) {
    unsigned int e = (h >> 10u) & 0x1Fu;
    float v = e == 0u ? (float)(h & 0x3FFu) * 5.9604644775390625e-8f
                      : __uint_as_float(((e + 112u) << 23u) | ((h & 0x3FFu) << 13u));
    return (h & 0x8000u) ? -v : v;
}

// Scale and minimum of group `j`, from a block's 16-byte header.
__device__ __forceinline__ void q4k_group(uint4 h, unsigned int j, float d, float dmin, float& s, float& b) {
    unsigned int sh = (j & 3u) * 8u;
    unsigned int lo = (h.y >> sh) & 0xFFu;
    unsigned int mid = (h.z >> sh) & 0xFFu;
    unsigned int hi = (h.w >> sh) & 0xFFu;
    unsigned int sc = j < 4u ? (lo & 63u) : ((hi & 15u) | ((lo >> 6u) << 4u));
    unsigned int mn = j < 4u ? (mid & 63u) : ((hi >> 4u) | ((mid >> 6u) << 4u));
    s = d * (float)sc;
    b = dmin * (float)mn;
}

// One output row per 32 lanes for M rows of X, each row's sums independent of
// M. A lane takes 16 packed bytes at a time, 32 weights of two groups, so a
// warp covers four neighbouring 144-byte blocks. Block a multiple of 32.
template <unsigned int M>
__device__ __forceinline__ void q4k_gemv(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long j =
        (unsigned long long)blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    if (j >= n) return;
    unsigned int blocks = (unsigned int)(k / 256ull);
    const unsigned char* w =
        reinterpret_cast<const unsigned char*>(arena) + w_byte_off + j * blocks * 144ull;
    unsigned int pair = (lane & 7u) >> 1u;
    unsigned int part = (lane & 1u) * 16u;
    float acc[M];
    #pragma unroll
    for (unsigned int r = 0u; r < M; r++) acc[r] = 0.0f;
    for (unsigned int b = lane >> 3u; b < blocks; b += 4u) {
        const unsigned char* p = w + (unsigned long long)b * 144ull;
        uint4 h = *reinterpret_cast<const uint4*>(p);
        uint4 v = *reinterpret_cast<const uint4*>(p + 16u + pair * 32u + part);
        float d = rd_f16_half(h.x & 0xFFFFu);
        float dmin = rd_f16_half(h.x >> 16u);
        float s0, b0, s1, b1;
        q4k_group(h, pair * 2u, d, dmin, s0, b0);
        q4k_group(h, pair * 2u + 1u, d, dmin, s1, b1);
        const float* x = arena + x_off + (unsigned long long)b * 256ull + pair * 64u + part;
        unsigned int q[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (unsigned int c = 0u; c < 4u; c++) {
            float lo[4], hi[4];
            #pragma unroll
            for (unsigned int t = 0u; t < 4u; t++) {
                unsigned int byte = (q[c] >> (t * 8u)) & 0xFFu;
                lo[t] = __fmaf_rn(s0, (float)(byte & 15u), -b0);
                hi[t] = __fmaf_rn(s1, (float)(byte >> 4u), -b1);
            }
            #pragma unroll
            for (unsigned int r = 0u; r < M; r++) {
                if (r < m) {
                    const float* xr = x + (unsigned long long)r * k + c * 4u;
                    float4 a = *reinterpret_cast<const float4*>(xr);
                    float4 e = *reinterpret_cast<const float4*>(xr + 32u);
                    acc[r] = __fmaf_rn(a.x, lo[0], acc[r]);
                    acc[r] = __fmaf_rn(a.y, lo[1], acc[r]);
                    acc[r] = __fmaf_rn(a.z, lo[2], acc[r]);
                    acc[r] = __fmaf_rn(a.w, lo[3], acc[r]);
                    acc[r] = __fmaf_rn(e.x, hi[0], acc[r]);
                    acc[r] = __fmaf_rn(e.y, hi[1], acc[r]);
                    acc[r] = __fmaf_rn(e.z, hi[2], acc[r]);
                    acc[r] = __fmaf_rn(e.w, hi[3], acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned int r = 0u; r < M; r++) {
        if (r < m) {
            float sum = acc[r];
            #pragma unroll
            for (unsigned int s = 16u; s > 0u; s >>= 1u) {
                sum += __shfl_down_sync(RLX_SHFL_ALL_LANES, sum, s, 32);
            }
            if (lane == 0u) arena[out_off + (unsigned long long)r * n + j] = sum;
        }
    }
}

extern "C" __global__ void dequant_matmul_gguf_q4k_gemv1(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    q4k_gemv<1u>(arena, 1ull, n, k, x_off, w_byte_off, out_off);
}

// `dequant_matmul_gguf_q4k_gemv1` for m = 2 to 4 rows, bit for bit.
extern "C" __global__ void dequant_matmul_gguf_q4k_gemv4(
    float* arena,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    q4k_gemv<4u>(arena, m, n, k, x_off, w_byte_off, out_off);
}

// C[m,n] = X[m,k] @ W[n,k]^T, decoded inside the multiply: a tile of weights
// goes from its packed bytes to shared memory and never to the arena. Writing
// the weights out as f32 first (`dequant_gguf_elem`, then `matmul_bt`) moves
// 14 times the packed bytes through device memory, whatever `m` is; here they
// are read twice per tile of `TM` rows of X.
//
// Block (16, TM / RM), grid (ceil(n / 128), ceil(m / TM)); a thread holds
// RM x 8 sums. A step covers one group of 32 values of k, few enough that
// several blocks share a core: with taller tiles two or three warps did, and
// waited for memory. Tiles are [k][row], a word wider than their rows, and a
// thread's rows and columns lie a block's width apart, so the 32 lanes of a
// warp store to and load from different banks.
#define Q4G_N 128u
#define Q4G_K 32u
#define Q4G_RN 8u

template <unsigned int RM, unsigned int TM>
__device__ __forceinline__ void q4k_gemm(
    float (*ta)[TM + 1u],
    float (*tb)[Q4G_N + 1u],
    float* arena,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    const unsigned int LR = TM / RM;
    const unsigned int threads = LR * 16u;
    unsigned int lr = threadIdx.y;
    unsigned int lc = threadIdx.x;
    unsigned int tid = lr * 16u + lc;
    unsigned long long row0 = (unsigned long long)blockIdx.y * TM;
    unsigned long long col0 = (unsigned long long)blockIdx.x * Q4G_N;
    const unsigned char* w = reinterpret_cast<const unsigned char*>(arena) + w_byte_off;
    unsigned long long row_bytes = k / 256ull * 144ull;
    bool live = row0 + lr < m;

    float acc[RM][Q4G_RN];
    #pragma unroll
    for (unsigned int i = 0u; i < RM; i++) {
        #pragma unroll
        for (unsigned int j = 0u; j < Q4G_RN; j++) acc[i][j] = 0.0f;
    }

    unsigned int steps = (unsigned int)(k / Q4G_K);
    for (unsigned int t = 0u; t < steps; t++) {
        unsigned int group = t & 7u;
        unsigned int shift = (group & 1u) * 4u;
        unsigned long long block = (unsigned long long)(t >> 3u) * 144ull;
        // 16 values of one weight row at a time: 256 such parts.
        #pragma unroll
        for (unsigned int i = 0u; i < 2u * Q4G_N / threads; i++) {
            unsigned int at = i * threads + tid;
            unsigned int col = at >> 1u;
            unsigned int part = (at & 1u) * 16u;
            float s = 0.0f, b = 0.0f;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (col0 + col < n) {
                const unsigned char* p = w + (col0 + col) * row_bytes + block;
                uint4 h = *reinterpret_cast<const uint4*>(p);
                q4k_group(h, group, rd_f16_half(h.x & 0xFFFFu), rd_f16_half(h.x >> 16u), s, b);
                v = *reinterpret_cast<const uint4*>(p + 16u + (group >> 1u) * 32u + part);
            }
            unsigned int q[4] = {v.x >> shift, v.y >> shift, v.z >> shift, v.w >> shift};
            #pragma unroll
            for (unsigned int c = 0u; c < 16u; c++) {
                unsigned int nibble = (q[c >> 2u] >> ((c & 3u) * 8u)) & 15u;
                tb[part + c][col] = __fmaf_rn(s, (float)nibble, -b);
            }
        }
        #pragma unroll
        for (unsigned int i = 0u; i < TM * 8u / threads; i++) {
            unsigned int at = i * threads + tid;
            unsigned int row = at >> 3u;
            unsigned int c = (at & 7u) * 4u;
            if (row0 + row < m) {
                float4 v = *reinterpret_cast<const float4*>(
                    arena + x_off + (row0 + row) * k + (unsigned long long)t * Q4G_K + c);
                ta[c][row] = v.x;
                ta[c + 1u][row] = v.y;
                ta[c + 2u][row] = v.z;
                ta[c + 3u][row] = v.w;
            }
        }
        __syncthreads();
        if (live) {
            #pragma unroll 4
            for (unsigned int kk = 0u; kk < Q4G_K; kk++) {
                float a[RM], b[Q4G_RN];
                #pragma unroll
                for (unsigned int i = 0u; i < RM; i++) a[i] = ta[kk][lr + i * LR];
                #pragma unroll
                for (unsigned int j = 0u; j < Q4G_RN; j++) b[j] = tb[kk][lc + j * 16u];
                #pragma unroll
                for (unsigned int i = 0u; i < RM; i++) {
                    #pragma unroll
                    for (unsigned int j = 0u; j < Q4G_RN; j++) {
                        acc[i][j] = __fmaf_rn(a[i], b[j], acc[i][j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned int i = 0u; i < RM; i++) {
        unsigned long long row = row0 + lr + i * LR;
        if (row < m) {
            #pragma unroll
            for (unsigned int j = 0u; j < Q4G_RN; j++) {
                unsigned long long col = col0 + lc + j * 16u;
                if (col < n) arena[out_off + row * n + col] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(64) dequant_matmul_gguf_q4k_gemm16(
    float* arena,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    __shared__ float ta[Q4G_K][17u];
    __shared__ float tb[Q4G_K][Q4G_N + 1u];
    q4k_gemm<4u, 16u>(ta, tb, arena, m, k, n, x_off, w_byte_off, out_off);
}

extern "C" __global__ void __launch_bounds__(64) dequant_matmul_gguf_q4k_gemm32(
    float* arena,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    __shared__ float ta[Q4G_K][33u];
    __shared__ float tb[Q4G_K][Q4G_N + 1u];
    q4k_gemm<8u, 32u>(ta, tb, arena, m, k, n, x_off, w_byte_off, out_off);
}

extern "C" __global__ void __launch_bounds__(256) dequant_matmul_gguf_q4k_gemm128(
    float* arena,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long x_off,
    unsigned long long w_byte_off,
    unsigned long long out_off
) {
    __shared__ float ta[Q4G_K][129u];
    __shared__ float tb[Q4G_K][Q4G_N + 1u];
    q4k_gemm<8u, 128u>(ta, tb, arena, m, k, n, x_off, w_byte_off, out_off);
}
