// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! [`row_dot_f32`](crate::row_dot_f32) where there is no AVX: wasm simd128 and NEON.
//! Plain Rust over arrays of 16, which the compiler turns into vectors: each group of
//! 16 codes is unpacked to bytes and `(code · scale - min) · x` added to 16 separate
//! sums. One running sum, as in the scalar kernels, cannot be vectorized and waits
//! for every addition.

use super::{GgmlType, K_SCALE_SIZE, Q4K_BLOCK_BYTES, QK_K, QK8_0, RowDot};

const Q5K_BLOCK_BYTES: usize = Q4K_BLOCK_BYTES + QK_K / 8;
const Q6K_BLOCK_BYTES: usize = QK_K / 2 + QK_K / 4 + QK_K / 16 + 2;
const Q8_0_BLOCK_BYTES: usize = 2 + QK8_0;
const Q4_0_BLOCK_BYTES: usize = 2 + QK8_0 / 2;

pub fn kernel(ty: GgmlType) -> Option<RowDot> {
    Some(match ty {
        GgmlType::Q4K => q45_k::<false, Q4K_BLOCK_BYTES>,
        GgmlType::Q5K => q45_k::<true, Q5K_BLOCK_BYTES>,
        GgmlType::Q6K => q6_k,
        GgmlType::Q8_0 => q8_0,
        GgmlType::Q4_0 => q4_0,
        _ => return None,
    })
}

#[inline(always)]
fn at<const N: usize>(b: &[u8], i: usize) -> &[u8; N] {
    b[i..i + N].try_into().expect("N bytes")
}

/// Sixteen sums, held in four vector registers: through memory, as LLVM leaves an
/// array here, every step waits for the store of the one before.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod lanes {
    use std::arch::wasm32::*;

    pub type Acc = [v128; 4];
    /// Sixteen codes, a byte each.
    pub type Codes = v128;

    #[inline(always)]
    pub fn load(b: &[u8; 16]) -> Codes {
        // SAFETY: 16 bytes, read unaligned.
        unsafe { v128_load(b.as_ptr().cast()) }
    }

    /// Each byte's low four bits, or its high ones.
    #[inline(always)]
    pub fn nibbles(b: Codes, high: bool) -> Codes {
        if high {
            u8x16_shr(b, 4)
        } else {
            v128_and(b, u8x16_splat(15))
        }
    }

    /// `q | ((bits >> shift) & mask) << 4`.
    #[inline(always)]
    pub fn with_bits(q: Codes, bits: Codes, shift: u32, mask: u8) -> Codes {
        let bits = v128_and(u8x16_shr(bits, shift), u8x16_splat(mask));
        v128_or(q, u8x16_shl(bits, 4))
    }

    #[inline(always)]
    pub fn less(q: Codes, by: i8) -> Codes {
        i8x16_sub(q, i8x16_splat(by))
    }

    #[inline(always)]
    pub fn zero() -> Acc {
        [f32x4_splat(0.0); 4]
    }

    /// `acc + (q · scale - min) · x`, lane by lane.
    #[inline(always)]
    pub fn madd16([a, b, c, d]: Acc, q: Codes, scale: f32, min: f32, x: &[f32; 16]) -> Acc {
        let (vs, vm) = (f32x4_splat(scale), f32x4_splat(min));
        let (lo, hi) = (i16x8_extend_low_i8x16(q), i16x8_extend_high_i8x16(q));
        let add = |acc: v128, wide: v128, at: usize| {
            let w = f32x4_sub(f32x4_mul(f32x4_convert_i32x4(wide), vs), vm);
            // SAFETY: `at` is 0, 4, 8 or 12: four of the 16 floats, read unaligned.
            let x = unsafe { v128_load(x.as_ptr().add(at).cast()) };
            f32x4_add(acc, f32x4_mul(w, x))
        };
        [
            add(a, i32x4_extend_low_i16x8(lo), 0),
            add(b, i32x4_extend_high_i16x8(lo), 4),
            add(c, i32x4_extend_low_i16x8(hi), 8),
            add(d, i32x4_extend_high_i16x8(hi), 12),
        ]
    }

    /// `acc + (q0 · x0 + q1 · x1) · scale`, lane by lane.
    #[inline(always)]
    pub fn madd32(acc: Acc, q: [Codes; 2], scale: f32, x: [&[f32; 16]; 2]) -> Acc {
        let [q0, q1] = q;
        let (l0, h0) = (i16x8_extend_low_i8x16(q0), i16x8_extend_high_i8x16(q0));
        let (l1, h1) = (i16x8_extend_low_i8x16(q1), i16x8_extend_high_i8x16(q1));
        let vs = f32x4_splat(scale);
        let add = |acc: v128, w0: v128, w1: v128, at: usize| {
            // SAFETY: `at` is 0, 4, 8 or 12: four of the 16 floats, read unaligned.
            let [x0, x1] = x.map(|x| unsafe { v128_load(x.as_ptr().add(at).cast()) });
            let t0 = f32x4_mul(f32x4_convert_i32x4(w0), x0);
            let t1 = f32x4_mul(f32x4_convert_i32x4(w1), x1);
            f32x4_add(acc, f32x4_mul(f32x4_add(t0, t1), vs))
        };
        [
            add(
                acc[0],
                i32x4_extend_low_i16x8(l0),
                i32x4_extend_low_i16x8(l1),
                0,
            ),
            add(
                acc[1],
                i32x4_extend_high_i16x8(l0),
                i32x4_extend_high_i16x8(l1),
                4,
            ),
            add(
                acc[2],
                i32x4_extend_low_i16x8(h0),
                i32x4_extend_low_i16x8(h1),
                8,
            ),
            add(
                acc[3],
                i32x4_extend_high_i16x8(h0),
                i32x4_extend_high_i16x8(h1),
                12,
            ),
        ]
    }

    #[inline(always)]
    pub fn sum([a, b, c, d]: Acc) -> f32 {
        let v = f32x4_add(f32x4_add(a, b), f32x4_add(c, d));
        (f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v))
            + (f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v))
    }
}

/// The same in plain Rust, to the bit.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod lanes {
    pub type Acc = [f32; 16];
    pub type Codes = [i8; 16];

    #[inline(always)]
    pub fn load(b: &[u8; 16]) -> Codes {
        b.map(|b| b as i8)
    }

    #[inline(always)]
    pub fn nibbles(b: Codes, high: bool) -> Codes {
        b.map(|b| if high { b as u8 >> 4 } else { b as u8 & 15 } as i8)
    }

    #[inline(always)]
    pub fn with_bits(mut q: Codes, bits: Codes, shift: u32, mask: u8) -> Codes {
        for (q, b) in q.iter_mut().zip(bits) {
            *q |= ((b as u8 >> shift & mask) << 4) as i8;
        }
        q
    }

    #[inline(always)]
    pub fn less(q: Codes, by: i8) -> Codes {
        q.map(|q| q - by)
    }

    #[inline(always)]
    pub fn zero() -> Acc {
        [0.0; 16]
    }

    #[inline(always)]
    pub fn madd16(mut acc: Acc, q: Codes, scale: f32, min: f32, x: &[f32; 16]) -> Acc {
        for i in 0..16 {
            acc[i] += (f32::from(q[i]) * scale - min) * x[i];
        }
        acc
    }

    #[inline(always)]
    pub fn madd32(mut acc: Acc, q: [Codes; 2], scale: f32, x: [&[f32; 16]; 2]) -> Acc {
        for i in 0..16 {
            let [a, b] = [0, 1].map(|h| f32::from(q[h][i]) * x[h][i]);
            acc[i] += (a + b) * scale;
        }
        acc
    }

    #[inline(always)]
    pub fn sum(acc: Acc) -> f32 {
        let q = [0, 1, 2, 3].map(|i| (acc[i] + acc[i + 4]) + (acc[i + 8] + acc[i + 12]));
        (q[0] + q[1]) + (q[2] + q[3])
    }
}
use lanes::{less, load, madd16, madd32, nibbles, sum, with_bits, zero};

fn q45_k<const FIFTH: bool, const BYTES: usize>(row: &[u8], x: &[f32]) -> f32 {
    let (blocks, xs) = (row.as_chunks::<BYTES>().0, x.as_chunks::<QK_K>().0);
    assert!(x.len().is_multiple_of(QK_K) && blocks.len() >= xs.len());
    let mut acc = zero();
    for (block, x) in blocks.iter().zip(xs) {
        let (d, dmin) = (super::read_f16_le(block), super::read_f16_le(&block[2..]));
        let scales = &block[4..4 + K_SCALE_SIZE];
        let (high, low) = block[4 + K_SCALE_SIZE..].split_at(BYTES - Q4K_BLOCK_BYTES);
        let x = x.as_chunks::<16>().0;
        // Sub-block `j`: 32 codes, the low (even j) or high nibbles of 32 bytes.
        for j in 0..8 {
            let (s, m) = super::get_scale_min_k4(j, scales);
            let (scale, min) = (d * f32::from(s), dmin * f32::from(m));
            for half in 0..2 {
                let bytes = load(at(low, j / 2 * 32 + half * 16));
                let mut q = nibbles(bytes, j % 2 == 1);
                if FIFTH {
                    q = with_bits(q, load(at(high, half * 16)), j as u32, 1);
                }
                acc = madd16(acc, q, scale, min, &x[j * 2 + half]);
            }
        }
    }
    sum(acc)
}

fn q6_k(row: &[u8], x: &[f32]) -> f32 {
    let (blocks, xs) = (
        row.as_chunks::<Q6K_BLOCK_BYTES>().0,
        x.as_chunks::<QK_K>().0,
    );
    assert!(x.len().is_multiple_of(QK_K) && blocks.len() >= xs.len());
    let mut acc = zero();
    for (block, x) in blocks.iter().zip(xs) {
        let (low, rest) = block.split_at(QK_K / 2);
        let (high, rest) = rest.split_at(QK_K / 4);
        let d = super::read_f16_le(&rest[QK_K / 16..]);
        let x = x.as_chunks::<16>().0;
        // Groups of 32 codes: four share the 32 bytes of `high`, two bits each.
        for g in 0..8 {
            let (part, quarter) = (g / 4, g % 4);
            for half in 0..2 {
                let lo = load(at(low, part * 64 + quarter % 2 * 32 + half * 16));
                let hi = load(at(high, part * 32 + half * 16));
                let q = with_bits(nibbles(lo, quarter >= 2), hi, 2 * quarter as u32, 3);
                let q = less(q, 32);
                let k = g * 2 + half;
                acc = madd16(acc, q, d * f32::from(rest[k] as i8), 0.0, &x[k]);
            }
        }
    }
    sum(acc)
}

fn q8_0(row: &[u8], x: &[f32]) -> f32 {
    let (blocks, xs) = (
        row.as_chunks::<Q8_0_BLOCK_BYTES>().0,
        x.as_chunks::<QK8_0>().0,
    );
    assert!(x.len().is_multiple_of(QK8_0) && blocks.len() >= xs.len());
    let mut acc = zero();
    for (block, x) in blocks.iter().zip(xs) {
        let (q, _) = block[2..].as_chunks::<16>();
        let (x, _) = x.as_chunks::<16>();
        acc = madd32(
            acc,
            [load(&q[0]), load(&q[1])],
            super::read_f16_le(block),
            [&x[0], &x[1]],
        );
    }
    sum(acc)
}

/// 32 codes from 0 to 15, less 8, in 16 bytes: the low nibbles, then the high ones.
fn q4_0(row: &[u8], x: &[f32]) -> f32 {
    let (blocks, xs) = (
        row.as_chunks::<Q4_0_BLOCK_BYTES>().0,
        x.as_chunks::<QK8_0>().0,
    );
    assert!(x.len().is_multiple_of(QK8_0) && blocks.len() >= xs.len());
    let mut acc = zero();
    for (block, x) in blocks.iter().zip(xs) {
        let bytes = load(at(block, 2));
        let q = [
            less(nibbles(bytes, false), 8),
            less(nibbles(bytes, true), 8),
        ];
        let (x, _) = x.as_chunks::<16>();
        acc = madd32(acc, q, super::read_f16_le(block), [&x[0], &x[1]]);
    }
    sum(acc)
}
