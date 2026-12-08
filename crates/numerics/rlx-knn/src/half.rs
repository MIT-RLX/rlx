// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! IEEE half-precision rows: half the memory of `f32` rows, scored against an
//! `f32` query by widening on the fly (NEON `fcvtl` on aarch64, F16C on
//! x86_64, a bit-exact scalar conversion elsewhere). Rows are stored as the
//! raw `u16` bit patterns.
//!
//! The kernels widen each half to the exact `f32` it represents and then
//! accumulate exactly as [`crate::distance`] does, so a half row scores the
//! same as its widened `f32` copy.

#[cfg(not(target_arch = "aarch64"))]
use crate::distance::{dot, dot4, sq_l2, sq_l2_4};
#[cfg(all(test, target_arch = "aarch64"))]
use crate::distance::{dot, sq_l2};

/// `x` rounded to the nearest half (ties to even); overflow → ±inf, NaN kept.
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x007f_ffff;
    if exp == 0xff {
        return sign
            | 0x7c00
            | if man != 0 {
                0x200 | (man >> 13) as u16
            } else {
                0
            };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // Subnormal half (or zero): shift the implicit-one mantissa down.
        if e < -10 {
            return sign;
        }
        let m = man | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let round = (rem > mid || (rem == mid && half & 1 == 1)) as u32;
        return sign | (half + round) as u16;
    }
    let half = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    let round = (rem > 0x1000 || (rem == 0x1000 && half & 1 == 1)) as u32;
    // A carry out of the mantissa bumps the exponent (and may reach inf).
    sign | (half + round) as u16
}

/// The `f32` a half represents (exact).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            // Subnormal: normalise.
            let shift = man.leading_zeros() - 21;
            let man = (man << shift) & 0x3ff;
            sign | ((127 - 15 + 1 - shift) << 23) | (man << 13)
        }
        0x1f => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// Encode a row.
pub fn encode(row: &[f32], out: &mut Vec<u16>) {
    out.extend(row.iter().map(|&x| f32_to_f16(x)));
}

/// Widen a half row into `out` (cleared first).
pub fn decode(row: &[u16], out: &mut Vec<f32>) {
    out.clear();
    out.resize(row.len(), 0.0);
    widen(row, out);
}

fn widen(row: &[u16], out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline; loads stay in bounds.
        unsafe {
            use std::arch::aarch64::*;
            let n = row.len() / 4 * 4;
            let mut i = 0;
            while i < n {
                vst1q_f32(
                    out.as_mut_ptr().add(i),
                    fcvtl(vld1_u16(row.as_ptr().add(i))),
                );
                i += 4;
            }
            for j in n..row.len() {
                out[j] = f16_to_f32(row[j]);
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx") {
            // SAFETY: F16C and AVX were detected.
            unsafe { widen_f16c(row, out) };
            return;
        }
        for (o, &h) in out.iter_mut().zip(row) {
            *o = f16_to_f32(h);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for (o, &h) in out.iter_mut().zip(row) {
        *o = f16_to_f32(h);
    }
}

/// Four halves → four `f32` (`fcvtl`, exact). Written as one instruction
/// rather than `vcvt_f32_f16`, whose half-vector types need Rust 1.94 (the
/// workspace supports 1.89).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fcvtl(h: std::arch::aarch64::uint16x4_t) -> std::arch::aarch64::float32x4_t {
    let out;
    // SAFETY: a register-only conversion.
    unsafe {
        std::arch::asm!("fcvtl {out:v}.4s, {h:v}.4h", out = lateout(vreg) out, h = in(vreg) h, options(pure, nomem, nostack, preserves_flags));
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c,avx")]
unsafe fn widen_f16c(row: &[u16], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = row.len() / 8 * 8;
    let mut i = 0;
    while i < n {
        // SAFETY: `i + 8 <= row.len() == out.len()`.
        unsafe {
            let h = _mm_loadu_si128(row.as_ptr().add(i) as *const __m128i);
            _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_cvtph_ps(h));
        }
        i += 8;
    }
    for j in n..row.len() {
        out[j] = f16_to_f32(row[j]);
    }
}

#[cfg(not(target_arch = "aarch64"))]
thread_local! {
    static SCRATCH: std::cell::RefCell<[Vec<f32>; 4]> = Default::default();
}

/// Run `f` on up to four rows widened to `f32` (per-thread scratch, no
/// allocation after the first call per width).
#[cfg(not(target_arch = "aarch64"))]
fn with_widened<R, const N: usize>(rows: [&[u16]; N], f: impl FnOnce([&[f32]; N]) -> R) -> R {
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        for (buf, row) in s.iter_mut().zip(rows) {
            buf.resize(row.len(), 0.0);
            widen(row, buf);
        }
        let refs: [&[f32]; N] = std::array::from_fn(|i| &s[i][..rows[i].len()]);
        f(refs)
    })
}

/// `q · row` for a half row.
#[inline]
pub fn dot_f16(q: &[f32], row: &[u16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of the aarch64 baseline.
    return unsafe { neon::dot(q, row) };
    #[cfg(not(target_arch = "aarch64"))]
    with_widened([row], |[r]| dot(q, r))
}

/// `‖q − row‖²` for a half row.
#[inline]
pub fn sq_l2_f16(q: &[f32], row: &[u16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of the aarch64 baseline.
    return unsafe { neon::sq_l2(q, row) };
    #[cfg(not(target_arch = "aarch64"))]
    with_widened([row], |[r]| sq_l2(q, r))
}

/// [`dot_f16`] for four rows.
#[inline]
pub fn dot4_f16(q: &[f32], rows: [&[u16]; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of the aarch64 baseline.
    return unsafe { neon::dot4(q, rows) };
    #[cfg(not(target_arch = "aarch64"))]
    with_widened(rows, |r| dot4(q, r))
}

/// [`sq_l2_f16`] for four rows.
#[inline]
pub fn sq_l2_4_f16(q: &[f32], rows: [&[u16]; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of the aarch64 baseline.
    return unsafe { neon::sq_l2_4(q, rows) };
    #[cfg(not(target_arch = "aarch64"))]
    with_widened(rows, |r| sq_l2_4(q, r))
}

/// Fused NEON kernels: halves are widened four at a time in registers, with
/// the accumulator layout and reduction order of [`crate::distance`]'s NEON
/// kernels, so each result has the bits of the same kernel on the widened row.
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn half4(p: *const u16) -> float32x4_t {
        unsafe { super::fcvtl(vld1_u16(p)) }
    }

    #[inline(always)]
    unsafe fn reduce(acc: [float32x4_t; 4]) -> f32 {
        unsafe {
            vaddvq_f32(vaddq_f32(
                vaddq_f32(acc[0], acc[1]),
                vaddq_f32(acc[2], acc[3]),
            ))
        }
    }

    #[inline(always)]
    unsafe fn step_dot(acc: float32x4_t, x: float32x4_t, y: float32x4_t) -> float32x4_t {
        unsafe { vfmaq_f32(acc, x, y) }
    }

    #[inline(always)]
    unsafe fn step_l2(acc: float32x4_t, x: float32x4_t, y: float32x4_t) -> float32x4_t {
        unsafe {
            let d = vsubq_f32(x, y);
            vfmaq_f32(acc, d, d)
        }
    }

    macro_rules! pair {
        ($name:ident, $step:ident, $tail:expr) => {
            #[inline]
            pub unsafe fn $name(q: &[f32], row: &[u16]) -> f32 {
                unsafe {
                    let n = q.len().min(row.len());
                    let (pq, pr) = (q.as_ptr(), row.as_ptr());
                    let mut acc = [vdupq_n_f32(0.0); 4];
                    let mut i = 0;
                    while i + 16 <= n {
                        for l in 0..4 {
                            acc[l] = $step(
                                acc[l],
                                vld1q_f32(pq.add(i + 4 * l)),
                                half4(pr.add(i + 4 * l)),
                            );
                        }
                        i += 16;
                    }
                    while i + 4 <= n {
                        acc[0] = $step(acc[0], vld1q_f32(pq.add(i)), half4(pr.add(i)));
                        i += 4;
                    }
                    let mut s = reduce(acc);
                    while i < n {
                        s += $tail(
                            *q.get_unchecked(i),
                            super::f16_to_f32(*row.get_unchecked(i)),
                        );
                        i += 1;
                    }
                    s
                }
            }
        };
    }

    pair!(dot, step_dot, |x: f32, y: f32| x * y);
    pair!(sq_l2, step_l2, |x: f32, y: f32| (x - y) * (x - y));

    macro_rules! four {
        ($name:ident, $step:ident, $tail:expr) => {
            #[inline]
            pub unsafe fn $name(q: &[f32], rows: [&[u16]; 4]) -> [f32; 4] {
                unsafe {
                    let n = q.len();
                    let pq = q.as_ptr();
                    let pr = rows.map(|r| r.as_ptr());
                    let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
                    let mut i = 0;
                    while i + 16 <= n {
                        for l in 0..4 {
                            let x = vld1q_f32(pq.add(i + 4 * l));
                            for r in 0..4 {
                                acc[r][l] = $step(acc[r][l], x, half4(pr[r].add(i + 4 * l)));
                            }
                        }
                        i += 16;
                    }
                    while i + 4 <= n {
                        let x = vld1q_f32(pq.add(i));
                        for r in 0..4 {
                            acc[r][0] = $step(acc[r][0], x, half4(pr[r].add(i)));
                        }
                        i += 4;
                    }
                    let mut out = [
                        reduce(acc[0]),
                        reduce(acc[1]),
                        reduce(acc[2]),
                        reduce(acc[3]),
                    ];
                    while i < n {
                        let x = *q.get_unchecked(i);
                        for r in 0..4 {
                            out[r] += $tail(x, super::f16_to_f32(*rows[r].get_unchecked(i)));
                        }
                        i += 1;
                    }
                    out
                }
            }
        };
    }

    four!(dot4, step_dot, |x: f32, y: f32| x * y);
    four!(sq_l2_4, step_l2, |x: f32, y: f32| (x - y) * (x - y));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_round_trip_every_half() {
        for h in 0..=u16::MAX {
            let x = f16_to_f32(h);
            if x.is_nan() {
                assert!(f16_to_f32(f32_to_f16(x)).is_nan());
            } else {
                assert_eq!(f32_to_f16(x), h, "half {h:#06x} → {x}");
            }
        }
        // Rounding: ties to even, overflow to inf, underflow to signed zero.
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(f32_to_f16(70000.0), 0x7c00);
        assert_eq!(f32_to_f16(-1e-9), 0x8000);
        assert_eq!(f32_to_f16(65519.0), 0x7bff);
    }

    #[test]
    fn widening_matches_scalar_and_kernels_match_widened_rows() {
        let row: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin() * 30.0).collect();
        let mut h = Vec::new();
        encode(&row, &mut h);
        let mut wide = Vec::new();
        decode(&h, &mut wide);
        for (a, &b) in wide.iter().zip(&h) {
            assert_eq!(a.to_bits(), f16_to_f32(b).to_bits());
        }
        let q: Vec<f32> = (0..37).map(|i| (i as f32 * 0.11).cos()).collect();
        assert_eq!(dot_f16(&q, &h).to_bits(), dot(&q, &wide).to_bits());
        assert_eq!(sq_l2_f16(&q, &h).to_bits(), sq_l2(&q, &wide).to_bits());
        let four = sq_l2_4_f16(&q, [&h, &h, &h, &h]);
        assert_eq!(four[3].to_bits(), sq_l2(&q, &wide).to_bits());
        assert_eq!(
            dot4_f16(&q, [&h, &h, &h, &h])[1].to_bits(),
            dot(&q, &wide).to_bits()
        );
        // Every length, including the 16- and 4-wide loop boundaries.
        for len in [1, 3, 4, 5, 15, 16, 17, 33, 64, 784] {
            let row: Vec<f32> = (0..len).map(|i| (i as f32 * 0.29).cos() * 7.0).collect();
            let q: Vec<f32> = (0..len).map(|i| (i as f32 * 0.13).sin()).collect();
            let mut h = Vec::new();
            encode(&row, &mut h);
            let mut wide = Vec::new();
            decode(&h, &mut wide);
            assert_eq!(
                dot_f16(&q, &h).to_bits(),
                dot(&q, &wide).to_bits(),
                "dot len {len}"
            );
            assert_eq!(
                sq_l2_f16(&q, &h).to_bits(),
                sq_l2(&q, &wide).to_bits(),
                "l2 len {len}"
            );
            let f = dot4_f16(&q, [&h, &h, &h, &h]);
            assert!(
                f.iter().all(|x| x.to_bits() == dot(&q, &wide).to_bits()),
                "dot4 len {len}"
            );
        }
    }
}
