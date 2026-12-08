// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Distance kernels: NEON on aarch64, AVX2+FMA on x86_64 (detected at run
//! time), scalar elsewhere.
//!
//! Three shapes, after rinnd's kernels:
//! - one pair ([`dot`], [`sq_l2`]);
//! - one query against four rows ([`dot4`], [`sq_l2_4`]) — graph search
//!   scores a vertex's unvisited neighbours four at a time, loading the query
//!   once per lane group;
//! - a 2×4 register tile ([`dot_2x4`], [`sq_l2_2x4`]) — two queries against
//!   four rows, for the blocked exact k-NN.
//!
//! [`dot_u8`] / [`dot_u8_4`] score `f32` weights against `u8` codes (see
//! [`crate::quant`]).
//!
//! Every shape reduces in the same lane order as the one-pair kernel, so a
//! pair scores the same whichever kernel computed it.

/// Distance between rows, lower = closer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Metric {
    /// Squared euclidean distance.
    SqEuclidean,
    /// Euclidean distance (searched as squared, reported as the root).
    Euclidean,
    /// `1 − cos(a, b)`. Rows are normalised once, then scored as `1 − a·b`.
    Cosine,
    /// `−a·b` (maximum inner product). Not a metric, but graphs built on it
    /// directly search inner products better than the euclidean reduction
    /// (measured in `rlx-runtime`'s HNSW).
    InnerProduct,
}

impl Metric {
    /// The kernel the metric is computed with.
    #[inline]
    pub fn kernel(self) -> Kernel {
        match self {
            Metric::SqEuclidean | Metric::Euclidean => Kernel::SqL2,
            Metric::Cosine => Kernel::OneMinusDot,
            Metric::InnerProduct => Kernel::NegDot,
        }
    }

    /// Whether rows must be L2-normalised before use.
    #[inline]
    pub fn normalizes(self) -> bool {
        self == Metric::Cosine
    }

    /// Turn a kernel distance into the reported one.
    #[inline]
    pub fn finish(self, d: f32) -> f32 {
        match self {
            Metric::Euclidean => d.max(0.0).sqrt(),
            _ => d,
        }
    }
}

/// What a kernel computes from two rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    SqL2,
    OneMinusDot,
    NegDot,
}

impl Kernel {
    #[inline]
    pub fn distance(self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Kernel::SqL2 => sq_l2(a, b),
            Kernel::OneMinusDot => 1.0 - dot(a, b),
            Kernel::NegDot => -dot(a, b),
        }
    }

    #[inline]
    pub fn distance4(self, q: &[f32], rows: [&[f32]; 4]) -> [f32; 4] {
        match self {
            Kernel::SqL2 => sq_l2_4(q, rows),
            Kernel::OneMinusDot => dot4(q, rows).map(|d| 1.0 - d),
            Kernel::NegDot => dot4(q, rows).map(|d| -d),
        }
    }

    #[inline]
    pub fn distance_2x4(self, q0: &[f32], q1: &[f32], rows: [&[f32]; 4]) -> [[f32; 4]; 2] {
        match self {
            Kernel::SqL2 => sq_l2_2x4(q0, q1, rows),
            Kernel::OneMinusDot => dot_2x4(q0, q1, rows).map(|r| r.map(|d| 1.0 - d)),
            Kernel::NegDot => dot_2x4(q0, q1, rows).map(|r| r.map(|d| -d)),
        }
    }
}

/// Euclidean norm.
#[inline]
pub fn norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

/// Scale `a` to unit length in place (zero rows stay zero).
pub fn normalize(a: &mut [f32]) {
    let n = norm(a);
    if n > 0.0 {
        let inv = 1.0 / n;
        a.iter_mut().for_each(|x| *x *= inv);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

macro_rules! dispatch {
    ($name:ident ( $($arg:expr),* )) => {{
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is part of the aarch64 baseline.
            unsafe { neon::$name($($arg),*) }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2() {
                // SAFETY: AVX2 and FMA were detected above.
                unsafe { avx2::$name($($arg),*) }
            } else {
                scalar::$name($($arg),*)
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            scalar::$name($($arg),*)
        }
    }};
}

/// `a · b`.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    dispatch!(dot(a, b))
}

/// `‖a − b‖²`.
#[inline]
pub fn sq_l2(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    dispatch!(sq_l2(a, b))
}

/// `q · rows[i]` for four rows.
#[inline]
pub fn dot4(q: &[f32], rows: [&[f32]; 4]) -> [f32; 4] {
    dispatch!(dot4(q, rows))
}

/// `‖q − rows[i]‖²` for four rows.
#[inline]
pub fn sq_l2_4(q: &[f32], rows: [&[f32]; 4]) -> [f32; 4] {
    dispatch!(sq_l2_4(q, rows))
}

/// `[q0, q1] · rows[i]`.
#[inline]
pub fn dot_2x4(q0: &[f32], q1: &[f32], rows: [&[f32]; 4]) -> [[f32; 4]; 2] {
    dispatch!(dot_2x4(q0, q1, rows))
}

/// `‖[q0, q1] − rows[i]‖²`.
#[inline]
pub fn sq_l2_2x4(q0: &[f32], q1: &[f32], rows: [&[f32]; 4]) -> [[f32; 4]; 2] {
    dispatch!(sq_l2_2x4(q0, q1, rows))
}

/// `Σ w[j] · codes[j]`.
#[inline]
pub fn dot_u8(w: &[f32], codes: &[u8]) -> f32 {
    debug_assert!(codes.len() >= w.len());
    dispatch!(dot_u8(w, codes))
}

/// [`dot_u8`] against four code rows.
#[inline]
pub fn dot_u8_4(w: &[f32], codes: [&[u8]; 4]) -> [f32; 4] {
    dispatch!(dot_u8_4(w, codes))
}

/// Hint the cache to load `row` (first `lines` cache lines).
#[inline(always)]
pub fn prefetch<T>(row: &[T], lines: usize) {
    let bytes = std::mem::size_of_val(row).min(lines * 64);
    let p = row.as_ptr() as *const u8;
    let mut off = 0;
    while off < bytes {
        // SAFETY: `off < size_of_val(row)`, so the address is inside `row`;
        // prefetches never fault anyway.
        unsafe { prefetch_ptr(p.add(off)) };
        off += 64;
    }
}

#[inline(always)]
unsafe fn prefetch_ptr(p: *const u8) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(p as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = p;
}

// The fallback for other targets, and the reference the SIMD kernels are
// tested against.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
mod scalar {
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    pub fn sq_l2(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
    }

    pub fn dot4(q: &[f32], rows: [&[f32]; 4]) -> [f32; 4] {
        rows.map(|r| dot(q, r))
    }

    pub fn sq_l2_4(q: &[f32], rows: [&[f32]; 4]) -> [f32; 4] {
        rows.map(|r| sq_l2(q, r))
    }

    pub fn dot_2x4(q0: &[f32], q1: &[f32], rows: [&[f32]; 4]) -> [[f32; 4]; 2] {
        [dot4(q0, rows), dot4(q1, rows)]
    }

    pub fn sq_l2_2x4(q0: &[f32], q1: &[f32], rows: [&[f32]; 4]) -> [[f32; 4]; 2] {
        [sq_l2_4(q0, rows), sq_l2_4(q1, rows)]
    }

    pub fn dot_u8(w: &[f32], codes: &[u8]) -> f32 {
        w.iter().zip(codes).map(|(&x, &c)| x * c as f32).sum()
    }

    pub fn dot_u8_4(w: &[f32], codes: [&[u8]; 4]) -> [f32; 4] {
        codes.map(|c| dot_u8(w, c))
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    // One pair: four accumulators of four lanes (16 floats per step), then a
    // fixed pairwise reduction. The multi-row kernels keep exactly the same
    // per-row accumulator layout so a pair always gets the same bits.

    #[inline(always)]
    unsafe fn reduce(acc: [float32x4_t; 4]) -> f32 {
        unsafe {
            let s = vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]));
            vaddvq_f32(s)
        }
    }

    macro_rules! pair_kernel {
        ($name:ident, $step:ident, $tail:expr) => {
            #[inline]
            pub unsafe fn $name(a: &[f32], b: &[f32]) -> f32 {
                unsafe {
                    let n = a.len().min(b.len());
                    let (pa, pb) = (a.as_ptr(), b.as_ptr());
                    let mut acc = [vdupq_n_f32(0.0); 4];
                    let mut i = 0;
                    while i + 16 <= n {
                        for l in 0..4 {
                            acc[l] = $step(
                                acc[l],
                                vld1q_f32(pa.add(i + 4 * l)),
                                vld1q_f32(pb.add(i + 4 * l)),
                            );
                        }
                        i += 16;
                    }
                    while i + 4 <= n {
                        acc[0] = $step(acc[0], vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
                        i += 4;
                    }
                    let mut s = reduce(acc);
                    while i < n {
                        s += $tail(*a.get_unchecked(i), *b.get_unchecked(i));
                        i += 1;
                    }
                    s
                }
            }
        };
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

    pair_kernel!(dot, step_dot, |x: f32, y: f32| x * y);
    pair_kernel!(sq_l2, step_l2, |x: f32, y: f32| (x - y) * (x - y));

    macro_rules! rows_kernel {
        ($name:ident, $step:ident, $tail:expr) => {
            #[inline]
            pub unsafe fn $name(q: &[f32], rows: [&[f32]; 4]) -> [f32; 4] {
                unsafe {
                    let n = q.len();
                    let pq = q.as_ptr();
                    let pr = rows.map(|r| r.as_ptr());
                    // acc[row][lane group]; 16 registers.
                    let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
                    let mut i = 0;
                    while i + 16 <= n {
                        for l in 0..4 {
                            let x = vld1q_f32(pq.add(i + 4 * l));
                            for r in 0..4 {
                                acc[r][l] = $step(acc[r][l], x, vld1q_f32(pr[r].add(i + 4 * l)));
                            }
                        }
                        i += 16;
                    }
                    while i + 4 <= n {
                        let x = vld1q_f32(pq.add(i));
                        for r in 0..4 {
                            acc[r][0] = $step(acc[r][0], x, vld1q_f32(pr[r].add(i)));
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
                            out[r] += $tail(x, *rows[r].get_unchecked(i));
                        }
                        i += 1;
                    }
                    out
                }
            }
        };
    }

    rows_kernel!(dot4, step_dot, |x: f32, y: f32| x * y);
    rows_kernel!(sq_l2_4, step_l2, |x: f32, y: f32| (x - y) * (x - y));

    // The 2×4 tile keeps one accumulator per (query, row) per four-lane group
    // and walks the lane groups in the pair kernel's order, adding each group
    // into its own accumulator slot, so results match `dot` / `sq_l2`.
    macro_rules! tile_kernel {
        ($name:ident, $step:ident, $tail:expr) => {
            #[inline]
            pub unsafe fn $name(q0: &[f32], q1: &[f32], rows: [&[f32]; 4]) -> [[f32; 4]; 2] {
                unsafe {
                    let n = q0.len();
                    let pq = [q0.as_ptr(), q1.as_ptr()];
                    let pr = rows.map(|r| r.as_ptr());
                    let mut acc = [[[vdupq_n_f32(0.0); 4]; 4]; 2];
                    let mut i = 0;
                    while i + 16 <= n {
                        for l in 0..4 {
                            let y = [
                                vld1q_f32(pr[0].add(i + 4 * l)),
                                vld1q_f32(pr[1].add(i + 4 * l)),
                                vld1q_f32(pr[2].add(i + 4 * l)),
                                vld1q_f32(pr[3].add(i + 4 * l)),
                            ];
                            for qi in 0..2 {
                                let x = vld1q_f32(pq[qi].add(i + 4 * l));
                                for r in 0..4 {
                                    acc[qi][r][l] = $step(acc[qi][r][l], x, y[r]);
                                }
                            }
                        }
                        i += 16;
                    }
                    while i + 4 <= n {
                        for qi in 0..2 {
                            let x = vld1q_f32(pq[qi].add(i));
                            for r in 0..4 {
                                acc[qi][r][0] = $step(acc[qi][r][0], x, vld1q_f32(pr[r].add(i)));
                            }
                        }
                        i += 4;
                    }
                    let mut out = [[0.0f32; 4]; 2];
                    for qi in 0..2 {
                        for r in 0..4 {
                            out[qi][r] = reduce(acc[qi][r]);
                        }
                    }
                    let qs = [q0, q1];
                    while i < n {
                        for qi in 0..2 {
                            let x = *qs[qi].get_unchecked(i);
                            for r in 0..4 {
                                out[qi][r] += $tail(x, *rows[r].get_unchecked(i));
                            }
                        }
                        i += 1;
                    }
                    out
                }
            }
        };
    }

    tile_kernel!(dot_2x4, step_dot, |x: f32, y: f32| x * y);
    tile_kernel!(sq_l2_2x4, step_l2, |x: f32, y: f32| (x - y) * (x - y));

    /// Widen 16 codes to four f32x4 vectors.
    #[inline(always)]
    unsafe fn widen(c: *const u8) -> [float32x4_t; 4] {
        unsafe {
            let v = vld1q_u8(c);
            let lo = vmovl_u8(vget_low_u8(v));
            let hi = vmovl_u8(vget_high_u8(v));
            [
                vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))),
                vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))),
                vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))),
                vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))),
            ]
        }
    }

    #[inline]
    pub unsafe fn dot_u8(w: &[f32], codes: &[u8]) -> f32 {
        unsafe {
            let n = w.len();
            let (pw, pc) = (w.as_ptr(), codes.as_ptr());
            let mut acc = [vdupq_n_f32(0.0); 4];
            let mut i = 0;
            while i + 16 <= n {
                let c = widen(pc.add(i));
                for l in 0..4 {
                    acc[l] = vfmaq_f32(acc[l], vld1q_f32(pw.add(i + 4 * l)), c[l]);
                }
                i += 16;
            }
            let mut s = reduce(acc);
            while i < n {
                s += *w.get_unchecked(i) * *codes.get_unchecked(i) as f32;
                i += 1;
            }
            s
        }
    }

    #[inline]
    pub unsafe fn dot_u8_4(w: &[f32], codes: [&[u8]; 4]) -> [f32; 4] {
        unsafe {
            let n = w.len();
            let pw = w.as_ptr();
            let pc = codes.map(|c| c.as_ptr());
            let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
            let mut i = 0;
            while i + 16 <= n {
                let x = [
                    vld1q_f32(pw.add(i)),
                    vld1q_f32(pw.add(i + 4)),
                    vld1q_f32(pw.add(i + 8)),
                    vld1q_f32(pw.add(i + 12)),
                ];
                for r in 0..4 {
                    let c = widen(pc[r].add(i));
                    for l in 0..4 {
                        acc[r][l] = vfmaq_f32(acc[r][l], x[l], c[l]);
                    }
                }
                i += 16;
            }
            let mut out = [
                reduce(acc[0]),
                reduce(acc[1]),
                reduce(acc[2]),
                reduce(acc[3]),
            ];
            while i < n {
                let x = *w.get_unchecked(i);
                for r in 0..4 {
                    out[r] += x * *codes[r].get_unchecked(i) as f32;
                }
                i += 1;
            }
            out
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    // Two 8-lane accumulators per row (16 floats per step); the multi-row
    // kernels keep the same layout and reduction as the pair kernels.

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn reduce(a: __m256, b: __m256) -> f32 {
        let s = _mm256_add_ps(a, b);
        let lo = _mm256_castps256_ps128(s);
        let hi = _mm256_extractf128_ps(s, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn step_dot(acc: __m256, x: __m256, y: __m256) -> __m256 {
        _mm256_fmadd_ps(x, y, acc)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn step_l2(acc: __m256, x: __m256, y: __m256) -> __m256 {
        let d = _mm256_sub_ps(x, y);
        _mm256_fmadd_ps(d, d, acc)
    }

    macro_rules! pair_kernel {
        ($name:ident, $step:ident, $tail:expr) => {
            #[target_feature(enable = "avx2,fma")]
            pub unsafe fn $name(a: &[f32], b: &[f32]) -> f32 {
                unsafe {
                    let n = a.len().min(b.len());
                    let (pa, pb) = (a.as_ptr(), b.as_ptr());
                    let mut acc = [_mm256_setzero_ps(); 2];
                    let mut i = 0;
                    while i + 16 <= n {
                        for l in 0..2 {
                            acc[l] = $step(
                                acc[l],
                                _mm256_loadu_ps(pa.add(i + 8 * l)),
                                _mm256_loadu_ps(pb.add(i + 8 * l)),
                            );
                        }
                        i += 16;
                    }
                    while i + 8 <= n {
                        acc[0] = $step(
                            acc[0],
                            _mm256_loadu_ps(pa.add(i)),
                            _mm256_loadu_ps(pb.add(i)),
                        );
                        i += 8;
                    }
                    let mut s = reduce(acc[0], acc[1]);
                    while i < n {
                        s += $tail(*a.get_unchecked(i), *b.get_unchecked(i));
                        i += 1;
                    }
                    s
                }
            }
        };
    }

    pair_kernel!(dot, step_dot, |x: f32, y: f32| x * y);
    pair_kernel!(sq_l2, step_l2, |x: f32, y: f32| (x - y) * (x - y));

    macro_rules! rows_kernel {
        ($name:ident, $step:ident, $tail:expr) => {
            #[target_feature(enable = "avx2,fma")]
            pub unsafe fn $name(q: &[f32], rows: [&[f32]; 4]) -> [f32; 4] {
                unsafe {
                    let n = q.len();
                    let pq = q.as_ptr();
                    let pr = rows.map(|r| r.as_ptr());
                    let mut acc = [[_mm256_setzero_ps(); 2]; 4];
                    let mut i = 0;
                    while i + 16 <= n {
                        for l in 0..2 {
                            let x = _mm256_loadu_ps(pq.add(i + 8 * l));
                            for r in 0..4 {
                                acc[r][l] =
                                    $step(acc[r][l], x, _mm256_loadu_ps(pr[r].add(i + 8 * l)));
                            }
                        }
                        i += 16;
                    }
                    while i + 8 <= n {
                        let x = _mm256_loadu_ps(pq.add(i));
                        for r in 0..4 {
                            acc[r][0] = $step(acc[r][0], x, _mm256_loadu_ps(pr[r].add(i)));
                        }
                        i += 8;
                    }
                    let mut out = [
                        reduce(acc[0][0], acc[0][1]),
                        reduce(acc[1][0], acc[1][1]),
                        reduce(acc[2][0], acc[2][1]),
                        reduce(acc[3][0], acc[3][1]),
                    ];
                    while i < n {
                        let x = *q.get_unchecked(i);
                        for r in 0..4 {
                            out[r] += $tail(x, *rows[r].get_unchecked(i));
                        }
                        i += 1;
                    }
                    out
                }
            }
        };
    }

    rows_kernel!(dot4, step_dot, |x: f32, y: f32| x * y);
    rows_kernel!(sq_l2_4, step_l2, |x: f32, y: f32| (x - y) * (x - y));

    macro_rules! tile_kernel {
        ($name:ident, $step:ident, $tail:expr) => {
            #[target_feature(enable = "avx2,fma")]
            pub unsafe fn $name(q0: &[f32], q1: &[f32], rows: [&[f32]; 4]) -> [[f32; 4]; 2] {
                unsafe {
                    let n = q0.len();
                    let pq = [q0.as_ptr(), q1.as_ptr()];
                    let pr = rows.map(|r| r.as_ptr());
                    // 16 accumulators; the second lane group is processed
                    // after the first within each 16-float step, matching the
                    // pair kernel's accumulator assignment.
                    let mut acc = [[[_mm256_setzero_ps(); 2]; 4]; 2];
                    let mut i = 0;
                    while i + 16 <= n {
                        for l in 0..2 {
                            let x0 = _mm256_loadu_ps(pq[0].add(i + 8 * l));
                            let x1 = _mm256_loadu_ps(pq[1].add(i + 8 * l));
                            for r in 0..4 {
                                let y = _mm256_loadu_ps(pr[r].add(i + 8 * l));
                                acc[0][r][l] = $step(acc[0][r][l], x0, y);
                                acc[1][r][l] = $step(acc[1][r][l], x1, y);
                            }
                        }
                        i += 16;
                    }
                    while i + 8 <= n {
                        let x0 = _mm256_loadu_ps(pq[0].add(i));
                        let x1 = _mm256_loadu_ps(pq[1].add(i));
                        for r in 0..4 {
                            let y = _mm256_loadu_ps(pr[r].add(i));
                            acc[0][r][0] = $step(acc[0][r][0], x0, y);
                            acc[1][r][0] = $step(acc[1][r][0], x1, y);
                        }
                        i += 8;
                    }
                    let mut out = [[0.0f32; 4]; 2];
                    for qi in 0..2 {
                        for r in 0..4 {
                            out[qi][r] = reduce(acc[qi][r][0], acc[qi][r][1]);
                        }
                    }
                    let qs = [q0, q1];
                    while i < n {
                        for qi in 0..2 {
                            let x = *qs[qi].get_unchecked(i);
                            for r in 0..4 {
                                out[qi][r] += $tail(x, *rows[r].get_unchecked(i));
                            }
                        }
                        i += 1;
                    }
                    out
                }
            }
        };
    }

    tile_kernel!(dot_2x4, step_dot, |x: f32, y: f32| x * y);
    tile_kernel!(sq_l2_2x4, step_l2, |x: f32, y: f32| (x - y) * (x - y));

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn widen8(c: *const u8) -> __m256 {
        unsafe { _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(c as *const __m128i))) }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_u8(w: &[f32], codes: &[u8]) -> f32 {
        unsafe {
            let n = w.len();
            let (pw, pc) = (w.as_ptr(), codes.as_ptr());
            let mut acc = [_mm256_setzero_ps(); 2];
            let mut i = 0;
            while i + 16 <= n {
                for l in 0..2 {
                    acc[l] = _mm256_fmadd_ps(
                        _mm256_loadu_ps(pw.add(i + 8 * l)),
                        widen8(pc.add(i + 8 * l)),
                        acc[l],
                    );
                }
                i += 16;
            }
            let mut s = reduce(acc[0], acc[1]);
            while i < n {
                s += *w.get_unchecked(i) * *codes.get_unchecked(i) as f32;
                i += 1;
            }
            s
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_u8_4(w: &[f32], codes: [&[u8]; 4]) -> [f32; 4] {
        unsafe {
            let n = w.len();
            let pw = w.as_ptr();
            let pc = codes.map(|c| c.as_ptr());
            let mut acc = [[_mm256_setzero_ps(); 2]; 4];
            let mut i = 0;
            while i + 16 <= n {
                for l in 0..2 {
                    let x = _mm256_loadu_ps(pw.add(i + 8 * l));
                    for r in 0..4 {
                        acc[r][l] = _mm256_fmadd_ps(x, widen8(pc[r].add(i + 8 * l)), acc[r][l]);
                    }
                }
                i += 16;
            }
            let mut out = [
                reduce(acc[0][0], acc[0][1]),
                reduce(acc[1][0], acc[1][1]),
                reduce(acc[2][0], acc[2][1]),
                reduce(acc[3][0], acc[3][1]),
            ];
            while i < n {
                let x = *w.get_unchecked(i);
                for r in 0..4 {
                    out[r] += x * *codes[r].get_unchecked(i) as f32;
                }
                i += 1;
            }
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(n: usize, dim: usize) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| {
                (0..dim)
                    .map(|j| ((i * 31 + j * 17) % 23) as f32 * 0.37 - 4.0)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn kernels_agree_with_scalar_and_with_each_other() {
        for dim in [1, 3, 4, 7, 8, 15, 16, 17, 31, 64, 100, 129] {
            let r = rows(6, dim);
            let rs = [&r[2][..], &r[3][..], &r[4][..], &r[5][..]];
            let tol = 1e-3 * dim as f32;
            let d4 = dot4(&r[0], rs);
            let l4 = sq_l2_4(&r[0], rs);
            let t_dot = dot_2x4(&r[0], &r[1], rs);
            let t_l2 = sq_l2_2x4(&r[0], &r[1], rs);
            for i in 0..4 {
                assert!(
                    (d4[i] - scalar::dot(&r[0], rs[i])).abs() < tol,
                    "dot4 dim {dim}"
                );
                assert!(
                    (l4[i] - scalar::sq_l2(&r[0], rs[i])).abs() < tol,
                    "sq_l2_4 dim {dim}"
                );
                // Same reduction order: bit-identical to the pair kernels.
                assert_eq!(
                    d4[i].to_bits(),
                    dot(&r[0], rs[i]).to_bits(),
                    "dot4 bits dim {dim}"
                );
                assert_eq!(
                    l4[i].to_bits(),
                    sq_l2(&r[0], rs[i]).to_bits(),
                    "l2 bits dim {dim}"
                );
                for q in 0..2 {
                    assert_eq!(
                        t_dot[q][i].to_bits(),
                        dot(&r[q], rs[i]).to_bits(),
                        "tile dot dim {dim}"
                    );
                    assert_eq!(
                        t_l2[q][i].to_bits(),
                        sq_l2(&r[q], rs[i]).to_bits(),
                        "tile l2 dim {dim}"
                    );
                }
            }
        }
    }

    #[test]
    fn u8_kernels_match_scalar() {
        for dim in [1, 5, 16, 33, 128] {
            let w: Vec<f32> = (0..dim).map(|j| (j as f32 * 0.13).sin()).collect();
            let codes: Vec<Vec<u8>> = (0..4)
                .map(|r| (0..dim).map(|j| ((r * 77 + j * 13) % 256) as u8).collect())
                .collect();
            let four = dot_u8_4(&w, [&codes[0], &codes[1], &codes[2], &codes[3]]);
            for r in 0..4 {
                let want = scalar::dot_u8(&w, &codes[r]);
                assert!((dot_u8(&w, &codes[r]) - want).abs() < 1e-2 * dim as f32);
                assert_eq!(four[r].to_bits(), dot_u8(&w, &codes[r]).to_bits());
            }
        }
    }
}
