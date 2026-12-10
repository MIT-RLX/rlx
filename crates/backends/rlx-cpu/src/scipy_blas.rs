// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The BLAS / LAPACK routines SciPy's compiled extensions call, by the symbols they link: on
//! macOS the Accelerate `…$NEWLAPACK` Fortran interface with 32-bit integers (`nm -u
//! scipy/optimize/_lbfgsb*.so`). Their results are vendor properties — Accelerate's `daxpy`
//! fuses, its `ddot` / `dnrm2` pick their own summation — so a port of SciPy code reaches
//! bit parity only through these. Without Accelerate each falls back to the reference-BLAS
//! loop (NOT at parity).
//!
//! Strides are `1` and matrices column-major with a leading dimension, as the callers pass.

#[cfg(rlx_cpu_blas_accelerate)]
unsafe extern "C" {
    #[link_name = "ddot$NEWLAPACK"]
    fn sp_ddot(
        n: *const i32,
        x: *const f64,
        incx: *const i32,
        y: *const f64,
        incy: *const i32,
    ) -> f64;
    #[link_name = "dnrm2$NEWLAPACK"]
    fn sp_dnrm2(n: *const i32, x: *const f64, incx: *const i32) -> f64;
    #[link_name = "daxpy$NEWLAPACK"]
    fn sp_daxpy(
        n: *const i32,
        a: *const f64,
        x: *const f64,
        incx: *const i32,
        y: *mut f64,
        incy: *const i32,
    );
    #[link_name = "dscal$NEWLAPACK"]
    fn sp_dscal(n: *const i32, a: *const f64, x: *mut f64, incx: *const i32);
    #[link_name = "dpotrf$NEWLAPACK"]
    fn sp_dpotrf(uplo: *const u8, n: *const i32, a: *mut f64, lda: *const i32, info: *mut i32);
    #[link_name = "dtrtrs$NEWLAPACK"]
    fn sp_dtrtrs(
        uplo: *const u8,
        trans: *const u8,
        diag: *const u8,
        n: *const i32,
        nrhs: *const i32,
        a: *const f64,
        lda: *const i32,
        b: *mut f64,
        ldb: *const i32,
        info: *mut i32,
    );
}

fn accelerate() -> bool {
    cfg!(rlx_cpu_blas_accelerate) && !crate::config::portable()
}

/// Whether these calls go to Accelerate (else the reference loops, not at parity).
pub fn uses_accelerate() -> bool {
    accelerate()
}

/// `ddot(n, x, 1, y, 1)`.
pub fn ddot(n: usize, x: &[f64], y: &[f64]) -> f64 {
    #[cfg(rlx_cpu_blas_accelerate)]
    if accelerate() {
        let (nn, one) = (n as i32, 1i32);
        return unsafe { sp_ddot(&nn, x.as_ptr(), &one, y.as_ptr(), &one) };
    }
    let _ = accelerate;
    (0..n).fold(0.0, |s, i| s + x[i] * y[i])
}

/// `dnrm2(n, x, 1)`.
pub fn dnrm2(n: usize, x: &[f64]) -> f64 {
    #[cfg(rlx_cpu_blas_accelerate)]
    if accelerate() {
        let (nn, one) = (n as i32, 1i32);
        return unsafe { sp_dnrm2(&nn, x.as_ptr(), &one) };
    }
    x[..n].iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// `y += a x` (`daxpy(n, a, x, 1, y, 1)`).
pub fn daxpy(n: usize, a: f64, x: &[f64], y: &mut [f64]) {
    #[cfg(rlx_cpu_blas_accelerate)]
    if accelerate() {
        let (nn, one) = (n as i32, 1i32);
        unsafe { sp_daxpy(&nn, &a, x.as_ptr(), &one, y.as_mut_ptr(), &one) };
        return;
    }
    for i in 0..n {
        y[i] += a * x[i];
    }
}

/// `x *= a` (`dscal(n, a, x, 1)`).
pub fn dscal(n: usize, a: f64, x: &mut [f64]) {
    #[cfg(rlx_cpu_blas_accelerate)]
    if accelerate() {
        let (nn, one) = (n as i32, 1i32);
        unsafe { sp_dscal(&nn, &a, x.as_mut_ptr(), &one) };
        return;
    }
    for v in &mut x[..n] {
        *v *= a;
    }
}

/// `dpotrf('U', n, a, lda)`: the upper Cholesky factor in place; LAPACK's `info`.
pub fn dpotrf_upper(n: usize, a: &mut [f64], lda: usize) -> i32 {
    #[cfg(rlx_cpu_blas_accelerate)]
    if accelerate() {
        let (nn, ld, mut info) = (n as i32, lda as i32, 0i32);
        unsafe { sp_dpotrf(b"U".as_ptr(), &nn, a.as_mut_ptr(), &ld, &mut info) };
        return info;
    }
    // unblocked dpotf2 (upper)
    for j in 0..n {
        let mut ajj = a[j + j * lda];
        for k in 0..j {
            ajj -= a[k + j * lda] * a[k + j * lda];
        }
        if ajj <= 0.0 || ajj.is_nan() {
            a[j + j * lda] = ajj;
            return j as i32 + 1;
        }
        let ajj = ajj.sqrt();
        a[j + j * lda] = ajj;
        for i in j + 1..n {
            let mut s = a[j + i * lda];
            for k in 0..j {
                s -= a[k + j * lda] * a[k + i * lda];
            }
            a[j + i * lda] = s / ajj;
        }
    }
    0
}

/// `dtrtrs('U', trans, 'N', n, nrhs, a, lda, b, ldb)`: solve `U x = b` (`transpose`:
/// `Uᵀ x = b`) in place; LAPACK's `info` (> 0: a zero diagonal).
pub fn dtrtrs_upper(
    transpose: bool,
    n: usize,
    nrhs: usize,
    a: &[f64],
    lda: usize,
    b: &mut [f64],
    ldb: usize,
) -> i32 {
    #[cfg(rlx_cpu_blas_accelerate)]
    if accelerate() {
        let (nn, nr, la, lb, mut info) = (n as i32, nrhs as i32, lda as i32, ldb as i32, 0i32);
        let t: &[u8] = if transpose { b"T" } else { b"N" };
        unsafe {
            sp_dtrtrs(
                b"U".as_ptr(),
                t.as_ptr(),
                b"N".as_ptr(),
                &nn,
                &nr,
                a.as_ptr(),
                &la,
                b.as_mut_ptr(),
                &lb,
                &mut info,
            )
        };
        return info;
    }
    for i in 0..n {
        if a[i + i * lda] == 0.0 {
            return i as i32 + 1;
        }
    }
    for r in 0..nrhs {
        let x = &mut b[r * ldb..r * ldb + n];
        if transpose {
            for i in 0..n {
                let mut s = x[i];
                for k in 0..i {
                    s -= a[k + i * lda] * x[k];
                }
                x[i] = s / a[i + i * lda];
            }
        } else {
            for i in (0..n).rev() {
                let mut s = x[i];
                for k in i + 1..n {
                    s -= a[i + k * lda] * x[k];
                }
                x[i] = s / a[i + i * lda];
            }
        }
    }
    0
}
