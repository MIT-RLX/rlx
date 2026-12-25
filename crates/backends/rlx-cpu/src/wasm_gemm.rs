// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! simd128 GEMM for wasm32, where no BLAS is linked.
//!
//! Register-tiled: a 4-row × 8-column tile of C lives in eight `v128`
//! accumulators while `k` runs. The operands are packed first, so every load is
//! contiguous: B in panels of eight columns, A, unless its rows can be read as they
//! are, in tiles of four rows, broadcast one element per row and step. Each element of C still takes one
//! multiply and one add per term, in `k` order, from the same starting value
//! as the scalar fallback in `blas.rs`, so the result is bit-identical to it;
//! only the speed changes (wasm SIMD arithmetic is IEEE per lane).
//!
//! Built with relaxed-simd on an engine whose `relaxed_madd` is a real fused
//! multiply-add ([`crate::avx2_mirror::simd::fused`]), each term is one
//! hardware FMA instead: every element of C is then the in-order FMA chain
//! (as on the GPU kernels), and the multiply-add pair becomes one
//! instruction. Under `portable` an engine without it (no relaxed-simd, or a
//! `relaxed_madd` that does not fuse — Safari) takes the same chain with each
//! term an exact software FMA ([`crate::avx2_mirror::simd::fma_f32x4`]):
//! slower, but the result of every other portable build.

use crate::wasm_arch::*;

const MR: usize = 4;
const NR: usize = 8;
/// Panels of B packed per pass over it.
const PANELS: usize = 8;
/// From this many rows an untransposed B is packed into the tiles' layout.
const PACK_MIN_M: usize = 8;
/// From this many columns a fused few-row product streams B rows.
const STREAM_MIN_N: usize = 32;

/// How each term `s + a·b` is formed: one multiply and one add …
const PLAIN: u8 = 0;
/// … one hardware fused multiply-add (`relaxed_madd` where it fuses) …
#[cfg(target_feature = "relaxed-simd")]
const HW_FMA: u8 = 1;
/// … or one exact software fused multiply-add.
const SOFT_FMA: u8 = 2;

/// How the fallback it replaces starts and finishes each element.
#[derive(Clone, Copy)]
enum Mode {
    /// `NoTrans · NoTrans`: C scaled by `beta` first, then `C += (alpha·a)·b`
    /// for every `k` whose `alpha·a` is nonzero.
    Accumulate,
    /// The transposed cases: `acc` from 0, `acc += a·b`, then
    /// `C = alpha·acc (+ beta·C)`.
    Scale,
}

/// Row-major `C = alpha·op(A)·op(B) + beta·C`; the contract of the
/// `cblas_sgemm` fallback in `blas.rs`.
///
/// # Safety
/// The pointers cover the strided extents.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sgemm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    trans_a: bool,
    b: *const f32,
    ldb: usize,
    trans_b: bool,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    #[cfg(target_feature = "relaxed-simd")]
    if crate::avx2_mirror::simd::fused() {
        unsafe {
            sgemm_with::<HW_FMA>(
                m, n, k, alpha, a, lda, trans_a, b, ldb, trans_b, beta, c, ldc,
            )
        };
        return;
    }
    if crate::config::portable() {
        unsafe {
            sgemm_with::<SOFT_FMA>(
                m, n, k, alpha, a, lda, trans_a, b, ldb, trans_b, beta, c, ldc,
            )
        };
        return;
    }
    #[allow(unreachable_code)]
    unsafe {
        sgemm_with::<PLAIN>(
            m, n, k, alpha, a, lda, trans_a, b, ldb, trans_b, beta, c, ldc,
        )
    };
}

/// One term of an element's sum: `s + a·b`, fused unless `F` is [`PLAIN`]
/// (in hardware, one lane of `relaxed_madd`, only chosen where that is fused).
#[inline(always)]
fn term<const F: u8>(s: f32, a: f32, b: f32) -> f32 {
    #[cfg(target_feature = "relaxed-simd")]
    if F == HW_FMA {
        return f32x4_extract_lane::<0>(f32x4_relaxed_madd(
            f32x4_splat(a),
            f32x4_splat(b),
            f32x4_splat(s),
        ));
    }
    if F == SOFT_FMA {
        return crate::avx2_mirror::fmaf(a, b, s);
    }
    s + a * b
}

/// [`term`] on four lanes.
#[inline(always)]
fn term4<const F: u8>(s: v128, a: v128, b: v128) -> v128 {
    #[cfg(target_feature = "relaxed-simd")]
    if F == HW_FMA {
        return f32x4_relaxed_madd(a, b, s);
    }
    if F == SOFT_FMA {
        return crate::avx2_mirror::simd::fma_f32x4(a, b, s);
    }
    f32x4_add(s, f32x4_mul(a, b))
}

/// [`sgemm`] with each term formed as `F` says.
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_with<const F: u8>(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    trans_a: bool,
    b: *const f32,
    ldb: usize,
    trans_b: bool,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    let mode = if !trans_a && !trans_b {
        Mode::Accumulate
    } else {
        Mode::Scale
    };
    // A few rows of an untransposed product: the fallback's i→p→j loop
    // streams whole rows of B and is faster than packing them (decode-shaped
    // m = 1 ran at 0.7x through the tiles).
    if matches!(mode, Mode::Accumulate) && m < PACK_MIN_M && F == PLAIN {
        unsafe {
            crate::blas::sgemm_loops(
                m, n, k, alpha, a, lda, trans_a, b, ldb, trans_b, beta, c, ldc,
            )
        };
        return;
    }
    if let Mode::Accumulate = mode {
        for i in 0..m {
            let row = unsafe { std::slice::from_raw_parts_mut(c.add(i * ldc), n) };
            if beta == 0.0 {
                row.fill(0.0);
            } else if beta != 1.0 {
                for v in row {
                    *v *= beta;
                }
            }
        }
    }
    // ... and its fused form: the same i→p→j stream, one FMA per term.
    // (Narrower rows go through the tiles: the stream's per-`k` store and
    // reload of C is a dependency chain the tiles keep in registers.)
    if matches!(mode, Mode::Accumulate) && m < PACK_MIN_M && n >= STREAM_MIN_N {
        let n4 = n / 4 * 4;
        for i in 0..m {
            let crow = unsafe { c.add(i * ldc) };
            for p in 0..k {
                let av = alpha * unsafe { *a.add(i * lda + p) };
                if av == 0.0 {
                    continue;
                }
                let (sv, brow) = (f32x4_splat(av), unsafe { b.add(p * ldb) });
                let mut j = 0;
                while j < n4 {
                    unsafe {
                        let cj = crow.add(j) as *mut v128;
                        v128_store(
                            cj,
                            term4::<F>(v128_load(cj), sv, v128_load(brow.add(j) as *const v128)),
                        );
                    }
                    j += 4;
                }
                for j in n4..n {
                    unsafe { *crow.add(j) = term::<F>(*crow.add(j), av, *brow.add(j)) };
                }
            }
        }
        return;
    }
    // A in tiles of four rows, read where it is, or, transposed or scaled, from a copy:
    // `k` groups of four floats a tile, a short last one padded with zeros that are
    // never stored. `Accumulate` skips a zero `alpha·a`, so a tile without one can run
    // without asking.
    let accumulate = matches!(mode, Mode::Accumulate);
    let in_place = !trans_a && (!accumulate || alpha == 1.0);
    let pack = |t: usize, dst: &mut [f32]| {
        for r in 0..(m - t * MR).min(MR) {
            let i = t * MR + r;
            for (p, d) in dst.as_chunks_mut::<MR>().0.iter_mut().enumerate() {
                let v = unsafe { *a.add(if trans_a { p * lda + i } else { i * lda + p }) };
                d[r] = if accumulate { alpha * v } else { v };
            }
        }
    };
    let tiles = m.div_ceil(MR);
    let mut ap = vec![0f32; if in_place { 0 } else { tiles * MR * k }];
    for (t, dst) in ap.chunks_exact_mut((MR * k).max(1)).enumerate() {
        pack(t, dst);
    }
    let any_zero = |t: usize| {
        (t * MR..m.min((t + 1) * MR)).any(|i| {
            // Without an early exit, so that it runs in vectors.
            let zero = |v: &f32| u32::from(alpha * *v == 0.0);
            if trans_a {
                (0..k).any(|p| unsafe { zero(&*a.add(p * lda + i)) } != 0)
            } else {
                let row = unsafe { std::slice::from_raw_parts(a.add(i * lda), k) };
                row.iter().map(zero).fold(0, |x, y| x | y) != 0
            }
        })
    };
    let skips: Vec<bool> = (0..tiles).map(|t| accumulate && any_zero(t)).collect();
    let k_ = Tile::<F> {
        k,
        alpha,
        beta,
        mode,
        c,
        ldc,
    };
    let full = n / NR * NR;
    // `op(B)` in panels of eight columns, `k` rows of 8 contiguous floats, reused by
    // every tile of rows. Several panels are packed per pass over B, which is usually a
    // weight larger than the cache: one at a time reads half a cache line per row.
    let mut packed = vec![0f32; k * NR * PANELS.min(n / NR)];
    for j_ in (0..full).step_by(NR * PANELS) {
        let panels = ((full - j_) / NR).min(PANELS);
        if trans_b {
            for (q, dst) in packed
                .chunks_exact_mut((k * NR).max(1))
                .take(panels)
                .enumerate()
            {
                for jj in 0..NR {
                    let col = unsafe { b.add((j_ + q * NR + jj) * ldb) };
                    for (p, d) in dst.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
                        d[jj] = unsafe { *col.add(p) };
                    }
                }
            }
        } else {
            for p in 0..k {
                let row = unsafe { std::slice::from_raw_parts(b.add(p * ldb + j_), panels * NR) };
                for (q, src) in row.as_chunks::<NR>().0.iter().enumerate() {
                    packed[(q * k + p) * NR..][..NR].copy_from_slice(src);
                }
            }
        }
        for q in 0..panels {
            let (j0, bp) = (j_ + q * NR, unsafe { packed.as_ptr().add(q * k * NR) });
            for (t, &skip) in skips.iter().enumerate() {
                let i = t * MR;
                // SAFETY: panel `q` and a packed tile `t` hold `k` groups, rows `i..` of A
                // `k` columns, and the rows and columns written are inside C.
                unsafe {
                    if in_place {
                        k_.rows::<false>(m - i, skip, i, j0, a.add(i * lda), lda, bp);
                    } else {
                        k_.rows::<true>(m - i, skip, i, j0, ap.as_ptr().add(i * k), 0, bp);
                    }
                }
            }
        }
    }
    // The last `n % 8` columns (all of them when n < 8), four rows to a vector: every
    // tail column's accumulator live at once so their `k` chains overlap. The fallback
    // skips a zero `alpha·a` in `Accumulate`; here a lane keeps its old sum where that
    // is zero.
    let bt = |p: usize, j: usize| unsafe {
        if trans_b {
            *b.add(j * ldb + p)
        } else {
            *b.add(p * ldb + j)
        }
    };
    let tail = n - full;
    if tail > 0 {
        let mut one = vec![0f32; if in_place { MR * k } else { 0 }];
        for i0 in (0..m).step_by(MR) {
            let rows = (m - i0).min(MR);
            let ap = if in_place {
                if rows < MR {
                    one.fill(0.0);
                }
                pack(i0 / MR, &mut one);
                &one[..]
            } else {
                &ap[i0 * k..][..MR * k]
            };
            let cp = |r: usize, t: usize| unsafe { c.add((i0 + r) * ldc + full + t) };
            let mut acc = [f32x4_splat(0.0); NR - 1];
            if let Mode::Accumulate = mode {
                for (t, v) in acc[..tail].iter_mut().enumerate() {
                    let x: [f32; 4] =
                        std::array::from_fn(|r| if r < rows { unsafe { *cp(r, t) } } else { 0.0 });
                    *v = f32x4(x[0], x[1], x[2], x[3]);
                }
            }
            for (p, av) in ap.as_chunks::<MR>().0.iter().enumerate() {
                let av = unsafe { v128_load(av.as_ptr() as *const v128) };
                let live = f32x4_ne(av, f32x4_splat(0.0));
                for (t, v) in acc[..tail].iter_mut().enumerate() {
                    let next = term4::<F>(*v, av, f32x4_splat(bt(p, full + t)));
                    *v = match mode {
                        Mode::Accumulate => v128_bitselect(next, *v, live),
                        Mode::Scale => next,
                    };
                }
            }
            for (t, v) in acc[..tail].iter().enumerate() {
                let lanes = [
                    f32x4_extract_lane::<0>(*v),
                    f32x4_extract_lane::<1>(*v),
                    f32x4_extract_lane::<2>(*v),
                    f32x4_extract_lane::<3>(*v),
                ];
                for (r, &l) in lanes.iter().enumerate().take(rows) {
                    unsafe {
                        *cp(r, t) = match mode {
                            Mode::Accumulate => l,
                            Mode::Scale => finish(alpha, beta, l, *cp(r, t)),
                        }
                    };
                }
            }
        }
    }
}

/// `alpha·acc`, plus `beta·C` unless `beta == 0` (then C is not read, as in
/// CBLAS: stale NaN / Inf in a reused buffer must not leak through `0·NaN`).
#[inline(always)]
fn finish(alpha: f32, beta: f32, acc: f32, c: f32) -> f32 {
    if beta == 0.0 {
        alpha * acc
    } else {
        alpha * acc + beta * c
    }
}

struct Tile<const F: u8> {
    k: usize,
    alpha: f32,
    beta: f32,
    mode: Mode,
    c: *mut f32,
    ldc: usize,
}

impl<const F: u8> Tile<F> {
    /// [`Self::run`] for up to [`MR`] of `left` rows.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn rows<const PACKED: bool>(
        &self,
        left: usize,
        skip: bool,
        i: usize,
        j0: usize,
        ap: *const f32,
        lda: usize,
        bp: *const f32,
    ) {
        unsafe {
            match (left, skip) {
                (1, false) => self.run::<1, false, PACKED>(i, j0, ap, lda, bp),
                (1, true) => self.run::<1, true, PACKED>(i, j0, ap, lda, bp),
                (2, false) => self.run::<2, false, PACKED>(i, j0, ap, lda, bp),
                (2, true) => self.run::<2, true, PACKED>(i, j0, ap, lda, bp),
                (3, false) => self.run::<3, false, PACKED>(i, j0, ap, lda, bp),
                (3, true) => self.run::<3, true, PACKED>(i, j0, ap, lda, bp),
                (_, false) => self.run::<MR, false, PACKED>(i, j0, ap, lda, bp),
                (_, true) => self.run::<MR, true, PACKED>(i, j0, ap, lda, bp),
            }
        }
    }

    /// Rows `i..i+R`, columns `j0..j0+8`: `k` groups of [`MR`] floats at `ap` times `k`
    /// groups of [`NR`] at `bp`. Without `PACKED`, `ap` is A itself, rows `lda` apart. `SKIP`: leave out the terms whose `a` is zero.
    #[inline(always)]
    unsafe fn run<const R: usize, const SKIP: bool, const PACKED: bool>(
        &self,
        i: usize,
        j0: usize,
        ap: *const f32,
        lda: usize,
        bp: *const f32,
    ) {
        let cp: [*mut f32; R] =
            std::array::from_fn(|r| unsafe { self.c.add((i + r) * self.ldc + j0) });
        let mut acc = [[f32x4_splat(0.0); 2]; R];
        if let Mode::Accumulate = self.mode {
            for r in 0..R {
                acc[r] = unsafe {
                    [
                        v128_load(cp[r] as *const v128),
                        v128_load(cp[r].add(4) as *const v128),
                    ]
                };
            }
        }
        for p in 0..self.k {
            let (b0, b1) = unsafe {
                let row = bp.add(p * NR);
                (
                    v128_load(row as *const v128),
                    v128_load(row.add(4) as *const v128),
                )
            };
            for r in 0..R {
                let av = unsafe { *ap.add(if PACKED { p * MR + r } else { r * lda + p }) };
                if SKIP && av == 0.0 {
                    continue;
                }
                let s = f32x4_splat(av);
                acc[r][0] = term4::<F>(acc[r][0], s, b0);
                acc[r][1] = term4::<F>(acc[r][1], s, b1);
            }
        }
        for r in 0..R {
            if let Mode::Scale = self.mode {
                let al = f32x4_splat(self.alpha);
                for h in 0..2 {
                    let scaled = f32x4_mul(al, acc[r][h]);
                    acc[r][h] = if self.beta == 0.0 {
                        scaled
                    } else {
                        let old = unsafe { v128_load(cp[r].add(4 * h) as *const v128) };
                        f32x4_add(scaled, f32x4_mul(f32x4_splat(self.beta), old))
                    };
                }
            }
            unsafe {
                v128_store(cp[r] as *mut v128, acc[r][0]);
                v128_store(cp[r].add(4) as *mut v128, acc[r][1]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    /// The kernel against the scalar fallback loops, bit for bit, over every
    /// transpose pair, edge sizes on each axis (row and column tails), alpha /
    /// beta in and out of `{0, 1}`, zeros in A (the fallback skips them) and
    /// a NaN-poisoned C under `beta == 0`.
    #[test]
    fn simd128_gemm_is_the_fallback_loops() {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / 8_388_608.0) - 1.0
        };
        let mut cases = 0;
        for &(m, n, k) in &[
            (1, 8, 1),
            (1, 2304, 768),
            (3, 7, 5),
            (4, 8, 16),
            (5, 17, 33),
            (9, 24, 0),
            (40, 77, 64),
            (13, 1, 9),
        ] {
            for (ta, tb) in [(false, false), (true, false), (false, true), (true, true)] {
                for (alpha, beta) in [
                    (1.0f32, 0.0f32),
                    (1.0, 1.0),
                    (0.5, 0.0),
                    (-1.25, 0.75),
                    (2.0, 1.0),
                ] {
                    let (lda, ldb, ldc) = (
                        if ta { m + 3 } else { k + 2 },
                        if tb { k + 1 } else { n + 5 },
                        n + 4,
                    );
                    let a: Vec<f32> = (0..lda * if ta { k } else { m })
                        .map(|i| if i % 11 == 0 { 0.0 } else { rnd() })
                        .collect();
                    let b: Vec<f32> = (0..ldb * if tb { n } else { k })
                        // an infinity every 37th: a zero `alpha·a` that is not skipped turns an
                        // infinite sum into NaN
                        .enumerate()
                        .map(|(i, _)| {
                            if i % 37 == 5 {
                                if i % 2 == 0 {
                                    f32::INFINITY
                                } else {
                                    f32::NEG_INFINITY
                                }
                            } else {
                                rnd() * 3.0
                            }
                        })
                        .collect();
                    let c0: Vec<f32> = (0..ldc * m)
                        .map(|i| {
                            if beta == 0.0 && i % 5 == 0 {
                                f32::NAN
                            } else {
                                rnd()
                            }
                        })
                        .collect();
                    let (mut want, mut got) = (c0.clone(), c0.clone());
                    unsafe {
                        crate::blas::sgemm_loops(
                            m,
                            n,
                            k,
                            alpha,
                            a.as_ptr(),
                            lda,
                            ta,
                            b.as_ptr(),
                            ldb,
                            tb,
                            beta,
                            want.as_mut_ptr(),
                            ldc,
                        );
                        super::sgemm_with::<{ super::PLAIN }>(
                            m,
                            n,
                            k,
                            alpha,
                            a.as_ptr(),
                            lda,
                            ta,
                            b.as_ptr(),
                            ldb,
                            tb,
                            beta,
                            got.as_mut_ptr(),
                            ldc,
                        );
                    }
                    for i in 0..m {
                        for j in 0..n {
                            let (w, g) = (want[i * ldc + j], got[i * ldc + j]);
                            assert!(
                                w.to_bits() == g.to_bits() || (w.is_nan() && g.is_nan()),
                                "m{m} n{n} k{k} ta{ta} tb{tb} a{alpha} b{beta} at ({i},{j}): {w} vs {g}"
                            );
                        }
                    }
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 8 * 4 * 5);
    }

    /// With relaxed-simd on a fusing engine, or under `portable` on any
    /// engine (each term then an exact software FMA): every element is the
    /// in-order chain of fused multiply-adds (the scalar reference below,
    /// through the exact `fmaf`), from the fallback's start value and with
    /// its zero-skip.
    #[cfg(any(target_feature = "relaxed-simd", rlx_cpu_portable))]
    #[test]
    fn fused_gemm_is_the_in_order_fma_chain() {
        #[cfg(not(rlx_cpu_portable))]
        assert!(
            crate::avx2_mirror::simd::fused(),
            "node's V8 fuses relaxed_madd on arm64"
        );
        let fma = crate::avx2_mirror::fmaf;
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / 8_388_608.0) - 1.0
        };
        let mut cases = 0;
        for &(m, n, k) in &[
            (1, 8, 1),
            (1, 2303, 768),
            (3, 7, 5),
            (5, 17, 33),
            (8, 24, 9),
            (9, 24, 0),
            (40, 77, 64),
            (13, 1, 9),
        ] {
            for (ta, tb) in [(false, false), (true, false), (false, true), (true, true)] {
                for (alpha, beta) in [(1.0f32, 0.0f32), (1.0, 1.0), (-1.25, 0.75)] {
                    let (lda, ldb, ldc) = (
                        if ta { m + 3 } else { k + 2 },
                        if tb { k + 1 } else { n + 5 },
                        n + 4,
                    );
                    let a: Vec<f32> = (0..lda * if ta { k } else { m })
                        .map(|i| if i % 11 == 0 { 0.0 } else { rnd() })
                        .collect();
                    let b: Vec<f32> = (0..ldb * if tb { n } else { k })
                        // an infinity every 37th: a zero `alpha·a` that is not skipped turns an
                        // infinite sum into NaN
                        .enumerate()
                        .map(|(i, _)| {
                            if i % 37 == 5 {
                                if i % 2 == 0 {
                                    f32::INFINITY
                                } else {
                                    f32::NEG_INFINITY
                                }
                            } else {
                                rnd() * 3.0
                            }
                        })
                        .collect();
                    let c0: Vec<f32> = (0..ldc * m).map(|_| rnd()).collect();
                    let at = |i: usize, p: usize| if ta { a[p * lda + i] } else { a[i * lda + p] };
                    let bt = |p: usize, j: usize| if tb { b[j * ldb + p] } else { b[p * ldb + j] };
                    let mut got = c0.clone();
                    unsafe {
                        super::sgemm(
                            m,
                            n,
                            k,
                            alpha,
                            a.as_ptr(),
                            lda,
                            ta,
                            b.as_ptr(),
                            ldb,
                            tb,
                            beta,
                            got.as_mut_ptr(),
                            ldc,
                        )
                    };
                    for i in 0..m {
                        for j in 0..n {
                            let old = c0[i * ldc + j];
                            let want = if !ta && !tb {
                                let mut s = if beta == 0.0 {
                                    0.0
                                } else if beta != 1.0 {
                                    old * beta
                                } else {
                                    old
                                };
                                for p in 0..k {
                                    let av = alpha * at(i, p);
                                    if av != 0.0 {
                                        s = fma(av, bt(p, j), s);
                                    }
                                }
                                s
                            } else {
                                let mut s = 0f32;
                                for p in 0..k {
                                    s = fma(at(i, p), bt(p, j), s);
                                }
                                super::finish(alpha, beta, s, old)
                            };
                            let g = got[i * ldc + j];
                            assert!(
                                g.to_bits() == want.to_bits() || (g.is_nan() && want.is_nan()),
                                "m{m} n{n} k{k} ta{ta} tb{tb} a{alpha} b{beta} at ({i},{j}): {g} vs {want}"
                            );
                        }
                    }
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 8 * 4 * 3);
    }
}
