// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `C = A·Bᵀ` by dot products, for x86-64 with AVX-512 or AVX2 + FMA.
//!
//! With B row-major both operands are read along their rows, so nothing is
//! packed. A blocked GEMM packs Bᵀ first, which for a few rows of A costs
//! several times the product.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// `c[i·ldc + j] = Σ a[i·k + p]·b[j·k + p]` for `m` rows of A and the `n` rows
/// of `b`. `false`, with nothing written, where the CPU or `k` (which must be
/// a multiple of 16) does not suit.
///
/// # Safety
/// `c` is writable for `n` floats at each of the `m` row starts.
pub(crate) unsafe fn dot_gemm(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    c: *mut f32,
    ldc: usize,
) -> bool {
    if k == 0 || !k.is_multiple_of(16) || b.is_empty() {
        return false;
    }
    assert!(a.len() >= m * k && b.len().is_multiple_of(k));
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: the features are detected, the extents checked above.
        if std::arch::is_x86_feature_detected!("avx512f") {
            unsafe { avx512::run(a, b, m, k, c, ldc) };
            return true;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe { avx2::run(a, b, m, k, c, ldc) };
            return true;
        }
    }
    let _ = (m, c, ldc);
    false
}

/// The driver and the register tile, for one vector width: `$rows` rows of A
/// by 4 of B, a sum per pair kept in a register.
#[cfg(target_arch = "x86_64")]
macro_rules! dot_tiles {
    ($feat:literal, $lanes:literal, $rows:literal, [$($r:literal)+],
     $zero:ident, $load:ident, $fma:ident) => {
        #[target_feature(enable = $feat)]
        pub(super) unsafe fn run(
            a: &[f32],
            b: &[f32],
            m: usize,
            k: usize,
            c: *mut f32,
            ldc: usize,
        ) {
            /// Depth of a pass: the tile's rows of A and B stay in L1.
            const DEPTH: usize = 512;
            let n = b.len() / k;
            for p in (0..k).step_by(DEPTH) {
                let depth = DEPTH.min(k - p);
                for i in (0..m).step_by($rows) {
                    let rows = $rows.min(m - i);
                    for j in (0..n).step_by(4) {
                        let cols = 4.min(n - j);
                        // SAFETY: row `i + r` of A and row `j + l` of B hold
                        // `k >= p + depth` floats; the caller vouches for C.
                        unsafe {
                            let a = a.as_ptr().add(i * k + p);
                            // A short last group repeats its last row.
                            let b = [0, 1, 2, 3]
                                .map(|l| b.as_ptr().add((j + l.min(cols - 1)) * k + p));
                            let c = c.add(i * ldc + j);
                            match rows {
                                $($r => tile::<$r>(a, k, b, depth, c, ldc, cols, p == 0),)+
                                _ => unreachable!(),
                            }
                        }
                    }
                }
            }
        }

        #[inline]
        #[target_feature(enable = $feat)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn tile<const R: usize>(
            a: *const f32,
            lda: usize,
            b: [*const f32; 4],
            depth: usize,
            c: *mut f32,
            ldc: usize,
            cols: usize,
            first: bool,
        ) {
            let mut acc = [[$zero(); 4]; R];
            // SAFETY: `run` passes rows with `depth` floats left.
            unsafe {
                for p in (0..depth).step_by($lanes) {
                    let bv = [
                        $load(b[0].add(p)),
                        $load(b[1].add(p)),
                        $load(b[2].add(p)),
                        $load(b[3].add(p)),
                    ];
                    for (r, acc) in acc.iter_mut().enumerate() {
                        let av = $load(a.add(r * lda + p));
                        for (acc, bv) in acc.iter_mut().zip(bv) {
                            *acc = $fma(av, bv, *acc);
                        }
                    }
                }
                for (r, acc) in acc.into_iter().enumerate() {
                    let mut s = [0f32; 4];
                    _mm_storeu_ps(s.as_mut_ptr(), sums(acc));
                    for (l, s) in s[..cols].iter().enumerate() {
                        let c = c.add(r * ldc + l);
                        *c = if first { *s } else { *c + s };
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::*;

    /// The sum of each vector's lanes.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn sums(v: [__m512; 4]) -> __m128 {
        let ab = _mm512_add_ps(
            _mm512_unpacklo_ps(v[0], v[1]),
            _mm512_unpackhi_ps(v[0], v[1]),
        );
        let cd = _mm512_add_ps(
            _mm512_unpacklo_ps(v[2], v[3]),
            _mm512_unpackhi_ps(v[2], v[3]),
        );
        let s = _mm512_add_ps(
            _mm512_shuffle_ps::<0x44>(ab, cd),
            _mm512_shuffle_ps::<0xEE>(ab, cd),
        );
        let s = _mm512_add_ps(s, _mm512_shuffle_f32x4::<0x4E>(s, s));
        _mm_add_ps(_mm512_castps512_ps128(s), _mm512_extractf32x4_ps::<1>(s))
    }

    dot_tiles!("avx512f", 16, 6, [1 2 3 4 5 6], _mm512_setzero_ps, _mm512_loadu_ps, _mm512_fmadd_ps);
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;

    /// The sum of each vector's lanes.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn sums(v: [__m256; 4]) -> __m128 {
        let s = _mm256_hadd_ps(_mm256_hadd_ps(v[0], v[1]), _mm256_hadd_ps(v[2], v[3]));
        _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s))
    }

    dot_tiles!("avx2,fma", 8, 2, [1 2], _mm256_setzero_ps, _mm256_loadu_ps, _mm256_fmadd_ps);
}

#[cfg(test)]
mod tests {
    /// Both widths, whole and partial tiles, against a plain f64 product.
    #[test]
    fn matches_a_plain_product() {
        for (m, k, n) in [
            (1, 16, 1),
            (7, 48, 5),
            (13, 1040, 64),
            (32, 512, 66),
            (6, 528, 3),
        ] {
            let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.37).sin()).collect();
            let b: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.11).cos()).collect();
            let ldc = n + 3;
            let check = |run: &dyn Fn(*mut f32) -> bool| {
                let mut c = vec![7f32; m * ldc];
                if !run(c.as_mut_ptr()) {
                    return;
                }
                for (at, got) in c.iter().enumerate() {
                    let (i, j) = (at / ldc, at % ldc);
                    let want: f64 = if j < n {
                        (0..k)
                            .map(|p| f64::from(a[i * k + p]) * f64::from(b[j * k + p]))
                            .sum()
                    } else {
                        7.0
                    };
                    assert!(
                        (f64::from(*got) - want).abs() < 1e-3,
                        "m{m} k{k} n{n} [{i},{j}]"
                    );
                }
            };
            // SAFETY: `c` holds `m` rows of `ldc >= n` floats.
            check(&|c| unsafe { super::dot_gemm(&a, &b, m, k, c, ldc) });
            #[cfg(target_arch = "x86_64")]
            check(&|c| {
                let ok = std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma");
                if ok {
                    // SAFETY: as above, and the features were detected.
                    unsafe { super::avx2::run(&a, &b, m, k, c, ldc) };
                }
                ok
            });
        }
    }
}
