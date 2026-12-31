// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Q4_K matmuls on packed blocks with **f32 activations**, in AVX2 + FMA or
//! NEON.
//!
//! The same product as dequantizing `W` and multiplying — nothing is rounded
//! but the f32 sums, whose order differs. (The int8 kernels, which quantize the
//! activation, are elsewhere and opt-in: see [`crate::gguf_route`].)
//!
//! A block's weights are `s_g·q − b_g` over eight groups of 32, so its dot with
//! `x` is `Σ_g s_g·(Σ q·x) − Σ_g b_g·(Σ x)`. The second sums do not depend on
//! the weights: [`gemv`] takes them once per call, and a weight costs one
//! widening and one multiply-add. That is fast enough for the packed bytes'
//! memory bandwidth to be the limit.
//!
//! [`gemm`] widens each block once and dots it with every activation row, four
//! weight rows by three activation rows at a time so the loads are shared.

use rlx_gguf::{Q4K_BLOCK_BYTES, QK_K};

/// Weights that share a scale and a minimum.
const GROUP: usize = 32;
const GROUPS: usize = QK_K / GROUP;
/// Weight rows dotted together in [`gemm`].
const TILE: usize = 4;
/// Weight rows per task in [`gemm`]: for each block column its activations
/// (1 KiB per row) are read this many times over `TILE` while in cache.
const TASK_ROWS: usize = 32;
/// Multiply-adds worth waking a thread for (tens of microseconds). Smaller
/// matrices run on fewer threads, down to the caller's.
#[cfg(not(target_family = "wasm"))]
const MIN_TASK_WORK: usize = 1 << 19;

/// Whether this CPU has the instructions and may use them: a portable run
/// adds in the scalar kernels' order, the same on every host.
#[inline]
pub(crate) fn available() -> bool {
    !crate::config::portable() && supported()
}

#[inline]
fn supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OK.get_or_init(|| {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// `d·scale` and `dmin·min` of the eight groups.
#[inline(always)]
fn scales_mins(block: &[u8; Q4K_BLOCK_BYTES]) -> ([f32; GROUPS], [f32; GROUPS]) {
    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32_const();
    let dmin = half::f16::from_le_bytes([block[2], block[3]]).to_f32_const();
    let q = &block[4..16];
    let (mut s, mut b) = ([0f32; GROUPS], [0f32; GROUPS]);
    for j in 0..4 {
        s[j] = d * (q[j] & 63) as f32;
        b[j] = dmin * (q[j + 4] & 63) as f32;
        s[j + 4] = d * ((q[j + 8] & 15) | ((q[j] >> 6) << 4)) as f32;
        b[j + 4] = dmin * ((q[j + 8] >> 4) | ((q[j + 4] >> 6) << 4)) as f32;
    }
    (s, b)
}

/// `Σ x` over every group.
fn group_sums(x: &[f32]) -> Vec<f32> {
    x.as_chunks::<GROUP>()
        .0
        .iter()
        .map(|g| {
            let mut acc = [0f32; 8];
            for c in g.as_chunks::<8>().0 {
                for (a, v) in acc.iter_mut().zip(c) {
                    *a += v;
                }
            }
            acc.iter().sum()
        })
        .collect()
}

/// `out[j] = W[j, :] · x`, `W` packed `[out.len(), x.len()]`. A row past the
/// end of `w` gives 0. `false`, with `out` untouched, when the CPU lacks the
/// instructions or `x` is not whole blocks.
pub(crate) fn gemv(x: &[f32], w: &[u8], out: &mut [f32], parallel: bool) -> bool {
    if !available() || x.is_empty() || !x.len().is_multiple_of(QK_K) {
        return false;
    }
    let row_bytes = x.len() / QK_K * Q4K_BLOCK_BYTES;
    let sums = group_sums(x);
    let one = |(j, slot): (usize, &mut f32)| {
        *slot = match w.get(j * row_bytes..(j + 1) * row_bytes) {
            // SAFETY: `available()` checked the features.
            Some(row) => unsafe { simd::row_dot(row, x, &sums) },
            None => 0.0,
        };
    };
    #[cfg(not(target_family = "wasm"))]
    if parallel {
        use rayon::prelude::*;
        out.par_iter_mut()
            .with_min_len(MIN_TASK_WORK.div_ceil(x.len()))
            .enumerate()
            .for_each(one);
        return true;
    }
    let _ = parallel;
    out.iter_mut().enumerate().for_each(one);
    true
}

/// `out[i, j] = x[i, :] · W[j, :]`, `x` `[m, k]`, `W` packed `[n, k]`; else as
/// [`gemv`].
pub(crate) fn gemm(
    x: &[f32],
    w: &[u8],
    out: &mut [f32],
    k: usize,
    n: usize,
    parallel: bool,
) -> bool {
    if !available() || k == 0 || n == 0 || !k.is_multiple_of(QK_K) {
        return false;
    }
    let m = x.len() / k;
    let row_bytes = k / QK_K * Q4K_BLOCK_BYTES;
    // Rows `at..at + TASK_ROWS` of W against every row of x, `[TASK_ROWS, m]`.
    let task = |t: usize| {
        let at = t * TASK_ROWS;
        let rows = (n - at)
            .min(TASK_ROWS)
            .min((w.len() / row_bytes).saturating_sub(at));
        let mut acc = vec![0f32; TASK_ROWS * m];
        let mut wide = [[0f32; QK_K]; TILE];
        for b in 0..k / QK_K {
            for (tile, acc) in acc.chunks_exact_mut(TILE * m).enumerate() {
                let first = tile * TILE;
                if first >= rows {
                    break;
                }
                for (r, wide) in wide.iter_mut().enumerate() {
                    if first + r < rows {
                        let from = (at + first + r) * row_bytes + b * Q4K_BLOCK_BYTES;
                        let block = w[from..].first_chunk().expect("whole rows");
                        // SAFETY: `available()` checked the features.
                        unsafe { simd::widen(block, wide) };
                    } else {
                        wide.fill(0.0);
                    }
                }
                let acc = acc.as_chunks_mut::<TILE>().0;
                let xs = |i: usize| x[i * k + b * QK_K..].first_chunk().expect("whole rows");
                let mut i = 0;
                while i < m {
                    // SAFETY: `available()` checked the features.
                    i += unsafe {
                        match m - i {
                            1 => simd::dot_tile(&wide, [xs(i)], &mut acc[i..]),
                            2 | 4 => simd::dot_tile(&wide, [xs(i), xs(i + 1)], &mut acc[i..]),
                            _ => {
                                let xs = [xs(i), xs(i + 1), xs(i + 2)];
                                simd::dot_tile(&wide, xs, &mut acc[i..])
                            }
                        }
                    };
                }
            }
        }
        acc
    };
    let tasks = n.div_ceil(TASK_ROWS);
    let place = |parts: &[Vec<f32>], i: usize, row: &mut [f32]| {
        for (part, dst) in parts.iter().zip(row.chunks_mut(TASK_ROWS)) {
            for (r, d) in dst.iter_mut().enumerate() {
                *d = part[(r / TILE * m + i) * TILE + r % TILE];
            }
        }
    };
    #[cfg(not(target_family = "wasm"))]
    if parallel {
        use rayon::prelude::*;
        let parts: Vec<_> = (0..tasks)
            .into_par_iter()
            .with_min_len(MIN_TASK_WORK.div_ceil(TASK_ROWS * x.len()))
            .map(task)
            .collect();
        out.par_chunks_mut(n)
            .enumerate()
            .for_each(|(i, row)| place(&parts, i, row));
        return true;
    }
    let _ = parallel;
    let parts: Vec<_> = (0..tasks).map(task).collect();
    for (i, row) in out.chunks_mut(n).enumerate() {
        place(&parts, i, row);
    }
    true
}

/// `Σ a·b` over one block, for the other schemes' kernels.
#[inline]
pub(crate) fn dot_block(a: &[f32; QK_K], b: &[f32; QK_K]) -> Option<f32> {
    // SAFETY: `available()` checks the features.
    available().then(|| unsafe { simd::dot(a, b) })
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
    }

    /// The 8 bytes at `p` as `(low nibbles, high nibbles)` in f32.
    ///
    /// # Safety
    /// 8 readable bytes at `p`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn nibbles(p: *const u8) -> (__m256, __m256) {
        // SAFETY: the caller's.
        let v = _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(p.cast()) });
        (
            _mm256_cvtepi32_ps(_mm256_and_si256(v, _mm256_set1_epi32(15))),
            _mm256_cvtepi32_ps(_mm256_srli_epi32(v, 4)),
        )
    }

    /// One weight row; `sums` from [`group_sums`].
    ///
    /// # Safety
    /// AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn row_dot(row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let blocks = row.as_chunks::<Q4K_BLOCK_BYTES>().0;
        let xs = x.as_chunks::<QK_K>().0;
        for ((w, x), sum) in blocks.iter().zip(xs).zip(sums.as_chunks::<GROUPS>().0) {
            let (s, b) = scales_mins(w);
            // SAFETY: a pair's 32 bytes end at 16 + 128 = the block's length;
            // its 64 activations end at 256. `b` and `sum` hold eight values.
            unsafe {
                acc = _mm256_fnmadd_ps(
                    _mm256_loadu_ps(b.as_ptr()),
                    _mm256_loadu_ps(sum.as_ptr()),
                    acc,
                );
                for p in 0..GROUPS / 2 {
                    let q = w.as_ptr().add(16 + 32 * p);
                    let xp = x.as_ptr().add(64 * p);
                    let (mut lo, mut hi) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                    for i in 0..4 {
                        let (l, h) = nibbles(q.add(8 * i));
                        lo = _mm256_fmadd_ps(l, _mm256_loadu_ps(xp.add(8 * i)), lo);
                        hi = _mm256_fmadd_ps(h, _mm256_loadu_ps(xp.add(32 + 8 * i)), hi);
                    }
                    acc = _mm256_fmadd_ps(lo, _mm256_set1_ps(s[2 * p]), acc);
                    acc = _mm256_fmadd_ps(hi, _mm256_set1_ps(s[2 * p + 1]), acc);
                }
            }
        }
        hsum(acc)
    }

    /// One block in f32.
    ///
    /// # Safety
    /// AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn widen(w: &[u8; Q4K_BLOCK_BYTES], out: &mut [f32; QK_K]) {
        let (s, b) = scales_mins(w);
        for p in 0..GROUPS / 2 {
            let (s0, b0) = (_mm256_set1_ps(s[2 * p]), _mm256_set1_ps(b[2 * p]));
            let (s1, b1) = (_mm256_set1_ps(s[2 * p + 1]), _mm256_set1_ps(b[2 * p + 1]));
            for i in 0..4 {
                // SAFETY: as in `row_dot`.
                unsafe {
                    let (l, h) = nibbles(w.as_ptr().add(16 + 32 * p + 8 * i));
                    let o = out.as_mut_ptr().add(64 * p + 8 * i);
                    _mm256_storeu_ps(o, _mm256_fmsub_ps(l, s0, b0));
                    _mm256_storeu_ps(o.add(32), _mm256_fmsub_ps(h, s1, b1));
                }
            }
        }
    }

    /// Adds `x[i] · w[r]` to `acc[i][r]` for `R` blocks of activations and four
    /// widened blocks; returns `R`. Three rows fill the 16 registers: 12 sums,
    /// 3 activations, 1 weight.
    ///
    /// # Safety
    /// AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_tile<const R: usize>(
        w: &[[f32; QK_K]; TILE],
        x: [&[f32; QK_K]; R],
        acc: &mut [[f32; TILE]],
    ) -> usize {
        let mut a = [[_mm256_setzero_ps(); TILE]; R];
        for t in (0..QK_K).step_by(8) {
            // SAFETY: `t + 8 <= QK_K`.
            unsafe {
                let mut xs = [_mm256_setzero_ps(); R];
                for (v, x) in xs.iter_mut().zip(x) {
                    *v = _mm256_loadu_ps(x.as_ptr().add(t));
                }
                for (r, w) in w.iter().enumerate() {
                    let w = _mm256_loadu_ps(w.as_ptr().add(t));
                    for (a, x) in a.iter_mut().zip(xs) {
                        a[r] = _mm256_fmadd_ps(x, w, a[r]);
                    }
                }
            }
        }
        for (acc, a) in acc.iter_mut().zip(a) {
            // The four sums' lanes, added pairwise into one vector.
            let v = _mm256_hadd_ps(_mm256_hadd_ps(a[0], a[1]), _mm256_hadd_ps(a[2], a[3]));
            let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            // SAFETY: `acc` holds four values.
            unsafe { _mm_storeu_ps(acc.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(acc.as_ptr()), v)) };
        }
        R
    }

    /// # Safety
    /// AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot(a: &[f32; QK_K], b: &[f32; QK_K]) -> f32 {
        let mut acc = [_mm256_setzero_ps(); 8];
        for t in (0..QK_K).step_by(64) {
            for (i, acc) in acc.iter_mut().enumerate() {
                // SAFETY: `t + 8·i + 8 <= QK_K`.
                unsafe {
                    *acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(a.as_ptr().add(t + 8 * i)),
                        _mm256_loadu_ps(b.as_ptr().add(t + 8 * i)),
                        *acc,
                    );
                }
            }
        }
        hsum(
            acc.into_iter()
                .fold(_mm256_setzero_ps(), |s, a| _mm256_add_ps(s, a)),
        )
    }
}

#[cfg(target_arch = "aarch64")]
mod simd {
    use super::*;
    use std::arch::aarch64::*;

    /// 16 bytes below 16 as four f32 vectors.
    #[target_feature(enable = "neon")]
    #[inline]
    fn floats(v: uint8x16_t) -> [float32x4_t; 4] {
        let (l, h) = (vmovl_u8(vget_low_u8(v)), vmovl_high_u8(v));
        [
            vcvtq_f32_u32(vmovl_u16(vget_low_u16(l))),
            vcvtq_f32_u32(vmovl_high_u16(l)),
            vcvtq_f32_u32(vmovl_u16(vget_low_u16(h))),
            vcvtq_f32_u32(vmovl_high_u16(h)),
        ]
    }

    /// One weight row; `sums` from [`group_sums`].
    ///
    /// # Safety
    /// NEON.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn row_dot(row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
        let mut acc = [vdupq_n_f32(0.0); 2];
        let blocks = row.as_chunks::<Q4K_BLOCK_BYTES>().0;
        let xs = x.as_chunks::<QK_K>().0;
        for ((w, x), sum) in blocks.iter().zip(xs).zip(sums.as_chunks::<GROUPS>().0) {
            let (s, b) = scales_mins(w);
            // SAFETY: a pair's 32 bytes end at 16 + 128 = the block's length;
            // its 64 activations end at 256. `b` and `sum` hold eight values.
            unsafe {
                for (h, acc) in acc.iter_mut().enumerate() {
                    let at = 4 * h;
                    *acc = vfmsq_f32(
                        *acc,
                        vld1q_f32(b.as_ptr().add(at)),
                        vld1q_f32(sum.as_ptr().add(at)),
                    );
                }
                for p in 0..GROUPS / 2 {
                    let xp = x.as_ptr().add(64 * p);
                    let mut lo = [vdupq_n_f32(0.0); 4];
                    let mut hi = [vdupq_n_f32(0.0); 4];
                    for i in 0..2 {
                        let q = vld1q_u8(w.as_ptr().add(16 + 32 * p + 16 * i));
                        let l = floats(vandq_u8(q, vdupq_n_u8(15)));
                        let h = floats(vshrq_n_u8::<4>(q));
                        for c in 0..4 {
                            let at = 16 * i + 4 * c;
                            lo[c] = vfmaq_f32(lo[c], l[c], vld1q_f32(xp.add(at)));
                            hi[c] = vfmaq_f32(hi[c], h[c], vld1q_f32(xp.add(32 + at)));
                        }
                    }
                    let sum4 = |v: [float32x4_t; 4]| {
                        vaddq_f32(vaddq_f32(v[0], v[1]), vaddq_f32(v[2], v[3]))
                    };
                    acc[0] = vfmaq_n_f32(acc[0], sum4(lo), s[2 * p]);
                    acc[1] = vfmaq_n_f32(acc[1], sum4(hi), s[2 * p + 1]);
                }
            }
        }
        vaddvq_f32(vaddq_f32(acc[0], acc[1]))
    }

    /// One block in f32.
    ///
    /// # Safety
    /// NEON.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn widen(w: &[u8; Q4K_BLOCK_BYTES], out: &mut [f32; QK_K]) {
        let (s, b) = scales_mins(w);
        for p in 0..GROUPS / 2 {
            for i in 0..2 {
                // SAFETY: as in `row_dot`.
                unsafe {
                    let q = vld1q_u8(w.as_ptr().add(16 + 32 * p + 16 * i));
                    let halves = [vandq_u8(q, vdupq_n_u8(15)), vshrq_n_u8::<4>(q)];
                    for (h, v) in halves.into_iter().enumerate() {
                        let g = 2 * p + h;
                        for (c, v) in floats(v).into_iter().enumerate() {
                            let y = vfmaq_n_f32(vdupq_n_f32(-b[g]), v, s[g]);
                            vst1q_f32(out.as_mut_ptr().add(32 * g + 16 * i + 4 * c), y);
                        }
                    }
                }
            }
        }
    }

    /// Adds `x[i] · w[r]` to `acc[i][r]` for `R` blocks of activations and four
    /// widened blocks; returns `R`.
    ///
    /// # Safety
    /// NEON.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot_tile<const R: usize>(
        w: &[[f32; QK_K]; TILE],
        x: [&[f32; QK_K]; R],
        acc: &mut [[f32; TILE]],
    ) -> usize {
        let mut a = [[[vdupq_n_f32(0.0); 2]; TILE]; R];
        for t in (0..QK_K).step_by(8) {
            // SAFETY: `t + 8 <= QK_K`.
            unsafe {
                for (a, x) in a.iter_mut().zip(x) {
                    let x = [
                        vld1q_f32(x.as_ptr().add(t)),
                        vld1q_f32(x.as_ptr().add(t + 4)),
                    ];
                    for (a, w) in a.iter_mut().zip(w) {
                        a[0] = vfmaq_f32(a[0], x[0], vld1q_f32(w.as_ptr().add(t)));
                        a[1] = vfmaq_f32(a[1], x[1], vld1q_f32(w.as_ptr().add(t + 4)));
                    }
                }
            }
        }
        for (acc, a) in acc.iter_mut().zip(a) {
            for (acc, a) in acc.iter_mut().zip(a) {
                *acc += vaddvq_f32(vaddq_f32(a[0], a[1]));
            }
        }
        R
    }

    /// # Safety
    /// NEON.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot(a: &[f32; QK_K], b: &[f32; QK_K]) -> f32 {
        let mut acc = [vdupq_n_f32(0.0); 8];
        for t in (0..QK_K).step_by(32) {
            for (i, acc) in acc.iter_mut().enumerate() {
                // SAFETY: `t + 4·i + 4 <= QK_K`.
                unsafe {
                    *acc = vfmaq_f32(
                        *acc,
                        vld1q_f32(a.as_ptr().add(t + 4 * i)),
                        vld1q_f32(b.as_ptr().add(t + 4 * i)),
                    );
                }
            }
        }
        vaddvq_f32(
            acc.into_iter()
                .fold(vdupq_n_f32(0.0), |s, a| vaddq_f32(s, a)),
        )
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod simd {
    //! Never called: [`available`] is false here.
    use super::*;
    pub(super) unsafe fn row_dot(_: &[u8], _: &[f32], _: &[f32]) -> f32 {
        unreachable!()
    }
    pub(super) unsafe fn widen(_: &[u8; Q4K_BLOCK_BYTES], _: &mut [f32; QK_K]) {
        unreachable!()
    }
    pub(super) unsafe fn dot_tile<const R: usize>(
        _: &[[f32; QK_K]; TILE],
        _: [&[f32; QK_K]; R],
        _: &mut [[f32; TILE]],
    ) -> usize {
        unreachable!()
    }
    pub(super) unsafe fn dot(_: &[f32; QK_K], _: &[f32; QK_K]) -> f32 {
        unreachable!()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(seed: &mut u64) -> u8 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (*seed >> 33) as u8
    }

    /// Random bytes, so every scale / minimum pattern occurs; `d` and `dmin`
    /// set to ordinary values.
    fn weights(blocks: usize) -> Vec<u8> {
        let mut seed = 7;
        let mut w: Vec<u8> = (0..blocks * Q4K_BLOCK_BYTES)
            .map(|_| bytes(&mut seed))
            .collect();
        for (i, b) in w
            .as_chunks_mut::<Q4K_BLOCK_BYTES>()
            .0
            .iter_mut()
            .enumerate()
        {
            let d = half::f16::from_f32(1e-3 * (1 + i % 5) as f32);
            b[..2].copy_from_slice(&d.to_le_bytes());
            let dmin = half::f16::from_f32(2e-3 * (1 + i % 3) as f32);
            b[2..4].copy_from_slice(&dmin.to_le_bytes());
        }
        w
    }

    /// Both kernels, serial and parallel, against f64 sums over the scalar
    /// dequantizer's weights, for row counts that leave part tiles and tasks.
    #[test]
    fn matches_dequantized_f64() {
        if !available() {
            return;
        }
        for (m, k, n) in [(1, 256, 1), (3, 512, 5), (7, 768, 67), (2, 1024, 32)] {
            let w = weights(n * k / QK_K);
            let dense = rlx_gguf::dequant_q4_k(&w, n * k).unwrap();
            let mut seed = 3;
            let x: Vec<f32> = (0..m * k)
                .map(|_| bytes(&mut seed) as f32 / 64.0 - 2.0)
                .collect();
            let check = |what: &str, got: &[f32], rows: usize| {
                for i in 0..rows {
                    for j in 0..n {
                        let (mut want, mut size) = (0f64, 0f64);
                        for t in 0..k {
                            let p = x[i * k + t] as f64 * dense[j * k + t] as f64;
                            want += p;
                            size += p.abs();
                        }
                        let off = (got[i * n + j] as f64 - want).abs();
                        assert!(
                            off <= 1e-6 * size,
                            "{what} {m}x{k}x{n} [{i},{j}] off by {off}"
                        );
                    }
                }
            };
            for parallel in [false, true] {
                let mut out = vec![0f32; m * n];
                assert!(gemm(&x, &w, &mut out, k, n, parallel));
                check("gemm", &out, m);
                let mut out = vec![0f32; n];
                assert!(gemv(&x[..k], &w, &mut out, parallel));
                check("gemv", &out, 1);
            }
        }
    }

    /// A row the packed bytes do not reach is 0, as in the scalar kernels.
    #[test]
    fn short_weights_give_zero_rows() {
        if !available() {
            return;
        }
        let (k, n) = (256, 6);
        let w = weights(5);
        let x = vec![1f32; 2 * k];
        let mut out = vec![9f32; 2 * n];
        assert!(gemm(&x, &w, &mut out, k, n, false));
        assert!(out[5] == 0.0 && out[11] == 0.0 && out[4] != 0.0);
        let mut out = vec![9f32; n];
        assert!(gemv(&x[..k], &w, &mut out, false));
        assert!(out[5] == 0.0 && out[4] != 0.0);
    }

    /// Packed kernels against cached f32 weights and BLAS, over weights well
    /// past the last-level cache:
    /// `cargo test -p rlx-cpu --release q4k_simd -- --ignored --nocapture`
    #[test]
    #[ignore = "manual kernel timing"]
    fn timing() {
        for (k, n, mats) in [
            (6144usize, 6144usize, 12usize),
            (1024, 1024, 24),
            (1024, 3072, 1),
        ] {
            eprintln!("{mats} x [{n}, {k}]");
            let ws: Vec<Vec<u8>> = (0..mats).map(|_| weights(k * n / QK_K)).collect();
            let gb = (mats * ws[0].len()) as f64 / 1e9;
            for m in [1usize, 2, 4, 8, 16, 32, 128] {
                let x: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.01).sin()).collect();
                let mut out = vec![0f32; m * n];
                let mut time = |f: &mut dyn FnMut(&[u8], &mut [f32], usize)| {
                    let mut best = f64::MAX;
                    for _ in 0..4 {
                        let t = std::time::Instant::now();
                        for (i, w) in ws.iter().enumerate() {
                            f(w, &mut out, i);
                        }
                        best = best.min(t.elapsed().as_secs_f64());
                    }
                    best
                };
                let packed = time(&mut |w, out, _| {
                    if m == 1 {
                        gemv(&x, w, out, true);
                    } else {
                        gemm(&x, w, out, k, n, true);
                    }
                });
                let blas = time(&mut |w, out, i| {
                    crate::gguf_matmul::gguf_matmul_bt_cached(
                        &x,
                        w,
                        out,
                        m,
                        k,
                        n,
                        rlx_ir::quant::QuantScheme::GgufQ4K,
                        i,
                    );
                });
                eprintln!(
                    "m={m}: packed {:.1} ms ({:.1} GB/s, {:.0} GMAC/s), cached {:.1} ms",
                    packed * 1e3,
                    gb / packed,
                    (m * k * n * mats) as f64 / packed / 1e9,
                    blas * 1e3,
                );
            }
        }
    }
}
