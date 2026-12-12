// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `numpy_openblas` against NumPy 2.3.5 on OpenBLAS 0.3.30 Haswell (msi, 20 threads):
//! `tests/fixtures/openblas_haswell_*.txt`, from `tools/openblas_ref_*.py`. Zero tolerance.

/// `tests/fixtures/<name>.txt`.
macro_rules! fixture {
    ($name:literal) => {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/",
            $name,
            ".txt"
        ))
    };
}
fn setup() {}

include!("common/openblas_cases.rs");

// SciPy's own bundled OpenBLAS (0.3.30 / 0.3.31): independent of the numpy release

#[test]
fn dnrm2_and_drot_match_scipy_on_openblas_haswell() {
    setup();
    let text = fixture!("openblas_haswell_l1");
    let (mut bad, mut n_cases) = (vec![], 0);
    for line in text.lines() {
        let t: Vec<&str> = line.split(' ').collect();
        n_cases += 1;
        match t[0] {
            "nrm2" => {
                let (n, inc, k): (usize, usize, i32) = (
                    t[1].parse().unwrap(),
                    t[2].parse().unwrap(),
                    t[3].parse().unwrap(),
                );
                let x: Vec<f64> = stream(
                    ((0x1717 + n * 13 + inc) as i64 + i64::from(k)) as u64,
                    (n * inc).max(1),
                )
                .iter()
                .map(|v| v * 2f64.powi(k))
                .collect();
                let got = rlx_linux_ref::openblas::dnrm2(n, &x, inc);
                if got.to_bits() != u64::from_str_radix(t[4], 16).unwrap() {
                    bad.push(line.chars().take(40).collect::<String>());
                }
            }
            "rot" => {
                let n: usize = t[1].parse().unwrap();
                let (mut x, mut y) = (stream(0x2323 + n as u64, n), stream(0x4545 + n as u64, n));
                rlx_linux_ref::openblas::drot(n, &mut x, 1, &mut y, 1, 0.6, 0.8 + 1e-9);
                let bar = t.iter().position(|s| *s == "|").unwrap();
                if !same(&t[2..bar], &x) || !same(&t[bar + 1..], &y) {
                    bad.push(format!("rot {n}"));
                }
            }
            op => panic!("{op}"),
        }
    }
    assert!(n_cases > 300);
    assert!(
        bad.is_empty(),
        "{} of {n_cases} differ: {:?}",
        bad.len(),
        &bad[..bad.len().min(20)]
    );
}

#[test]
fn trmm_gemm_gemv_alpha_beta_match_scipy_on_openblas_haswell() {
    setup();
    use rlx_linux_ref::openblas as ob;
    let text = fixture!("openblas_haswell_l3ab");
    const ALPHA: [f64; 3] = [1.0, -1.0, 0.7];
    const BETA: [f64; 3] = [0.0, 1.0, -0.3];
    let (mut bad, mut n_cases) = (std::collections::BTreeMap::<String, Vec<String>>::new(), 0);
    for line in text.lines() {
        let (head, want) = line.split_once(" | ").unwrap();
        let want: Vec<&str> = want.split(' ').collect();
        let h: Vec<&str> = head.split(' ').collect();
        let p = |i: usize| h[i].parse::<usize>().unwrap();
        n_cases += 1;
        let (kind, got) = match h[0] {
            "trmm" => {
                let (m, n, side, lower, trans, unit, ai) =
                    (p(1), p(2), p(3), p(4), p(5), p(6), p(7));
                let k = if side == 0 { m } else { n };
                let seed = 0x6161
                    + m * 101
                    + n * 7
                    + side * 3
                    + lower * 5
                    + trans * 11
                    + unit * 13
                    + ai * 17;
                let u = stream(seed as u64, k * k + m * n);
                let a = u[..k * k].to_vec();
                let mut b = u[k * k..].to_vec();
                ob::dtrmm(
                    side == 0,
                    lower == 1,
                    trans == 1,
                    unit == 1,
                    m,
                    n,
                    ALPHA[ai],
                    &a,
                    k,
                    &mut b,
                    m,
                );
                (
                    format!("trmm side{side} lower{lower} trans{trans} unit{unit}"),
                    b,
                )
            }
            "gemm" => {
                let (m, n, k, ta, tb, ai, bi) = (p(1), p(2), p(3), p(4), p(5), p(6), p(7));
                let seed = 0x7272 + m * 3 + n * 5 + k * 7 + ta + tb * 2 + ai * 9 + bi * 27;
                let u = stream(seed as u64, m * k + k * n + m * n);
                let a = u[..m * k].to_vec();
                let b = u[m * k..m * k + k * n].to_vec();
                let mut c = u[m * k + k * n..].to_vec();
                let (lda, ldb) = (if ta == 1 { k } else { m }, if tb == 1 { n } else { k });
                ob::dgemm_ab(
                    102,
                    if ta == 1 { 112 } else { 111 },
                    if tb == 1 { 112 } else { 111 },
                    m,
                    n,
                    k,
                    ALPHA[ai],
                    &a,
                    lda,
                    &b,
                    ldb,
                    BETA[bi],
                    &mut c,
                    m,
                );
                ("gemm".to_string(), c)
            }
            "gemv" => {
                let (m, n, trans, ai, bi) = (p(1), p(2), p(3), p(4), p(5));
                let seed = 0x8383 + m * 3 + n * 5 + trans + ai * 9 + bi * 27;
                let (lx, ly) = if trans == 0 { (n, m) } else { (m, n) };
                let u = stream(seed as u64, m * n + lx + ly);
                let a = u[..m * n].to_vec();
                let x = u[m * n..m * n + lx].to_vec();
                let mut y = u[m * n + lx..].to_vec();
                assert!(ob::dgemv_ab(
                    102,
                    if trans == 0 { 111 } else { 112 },
                    m,
                    n,
                    ALPHA[ai],
                    &a,
                    m,
                    &x,
                    1,
                    BETA[bi],
                    &mut y,
                    1
                ));
                ("gemv".to_string(), y)
            }
            k => panic!("{k}"),
        };
        if !same(&want, &got) {
            bad.entry(kind).or_default().push(head.to_string());
        }
    }
    assert!(n_cases > 5000);
    let total: usize = bad.values().map(Vec::len).sum();
    assert!(
        total == 0,
        "{total} of {n_cases} differ: {:#?}",
        bad.iter()
            .map(|(k, v)| (k, v.len(), &v[..v.len().min(3)]))
            .collect::<Vec<_>>()
    );
}

#[test]
fn dsyevr_matches_scipy_eigh_on_openblas_haswell() {
    setup();
    let text = fixture!("openblas_haswell_dsyevr");
    let (mut bad_trd, mut bad_w, mut bad_v, mut checked) = (vec![], vec![], vec![], 0);
    for line in text.lines() {
        let parts: Vec<&str> = line.split(" | ").collect();
        let h: Vec<usize> = parts[0].split(' ').map(|v| v.parse().unwrap()).collect();
        let (n, kind) = (h[0], h[1]);
        let f = |k: usize| parts[k].split(' ').collect::<Vec<&str>>();
        let a0 = dsyevr_matrix(n, kind);
        // the reduction alone
        let mut a = a0.clone();
        let (d, e, tau) = rlx_linux_ref::dsytrd_lower(n, &mut a, n, 28 * n as i64);
        if !(same(&f(3), &a)
            && same(&f(4), &d)
            && same(&f(5), &e[..n - 1])
            && same(&f(6), &tau[..n - 1]))
        {
            bad_trd.push((n, kind));
        }
        let mut a = a0.clone();
        match rlx_linux_ref::dsyevr_lower(n, &mut a, n, 33 * n as i64) {
            Ok((w, v)) => {
                if !same(&f(1), &w) {
                    bad_w.push((n, kind));
                }
                if !same(&f(2), &v) {
                    bad_v.push((n, kind));
                }
            }
            Err(info) => bad_w.push((n, 100 + info as usize)),
        }
        checked += 1;
    }
    assert!(
        bad_trd.is_empty() && bad_w.is_empty() && bad_v.is_empty(),
        "{checked} cases: dsytrd {bad_trd:?}, w {bad_w:?}, v {bad_v:?}"
    );
}

#[test]
fn dgesdd_matches_scipy_svd_on_openblas_haswell() {
    setup();
    let text = fixture!("openblas_haswell_dgesdd");
    let (mut bad, mut checked) = (vec![], 0);
    for line in text.lines() {
        let parts: Vec<&str> = line.split(" | ").collect();
        let h: Vec<usize> = parts[0].split(' ').map(|v| v.parse().unwrap()).collect();
        let (m, n, kind) = (h[0], h[1], h[2]);
        let u = stream(0x5d5d + (m * 101 + n * 7 + kind) as u64, m * n);
        // row-major m×n as numpy builds it, then the Fortran copy LAPACK sees
        let mut a = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut v = u[i * n + j];
                if kind == 1 && n > 1 && j == n - 1 {
                    v = u[i * n];
                }
                if kind == 2 {
                    v *= rlx_libm::pow(10.0, -(j as f64));
                }
                a[i + j * m] = v;
            }
        }
        let Some(r) = rlx_linux_ref::lapack::dgesdd_s(m, n, &mut a, m) else {
            continue;
        };
        let (uu, s, vt) = r.unwrap();
        let f = |k: usize| parts[k].split(' ').collect::<Vec<&str>>();
        checked += 1;
        if !(same(&f(1), &uu) && same(&f(2), &s) && same(&f(3), &vt)) {
            bad.push((m, n, kind));
        }
    }
    assert!(checked >= 40, "{checked}");
    assert!(bad.is_empty(), "{checked} checked: {bad:?}");
}

/// The routines SciPy's own extensions call (L-BFGS-B) and `np.linalg.inv`'s small orders,
/// against SciPy 1.18.1's bundled OpenBLAS 0.3.31 and NumPy 2.5.5 on 0.3.34
/// (`fixtures/openblas_scipy_lapack.txt`, `tools/openblas_ref_scipy_lapack.py`).
#[test]
fn scipy_lapack_matches_scipy_openblas() {
    setup();
    use rlx_linux_ref::openblas as ob;
    let spd = |n: usize| {
        let u = stream(0x7070 + n as u64, n * n);
        let mut s = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                s[i + j * n] = u[i.min(j) * n + i.max(j)];
            }
            s[i + i * n] = n as f64 + 1.0 + u[i * n + i].abs();
        }
        s
    };
    let upper = |n: usize| {
        let u = stream(0x5a5a + n as u64, n * n);
        let mut t = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..=j {
                t[i + j * n] = u[i + j * n];
            }
            t[j + j * n] = u[j + j * n] + 3.0;
        }
        t
    };
    let text = fixture!("openblas_scipy_lapack");
    let mut bad: Vec<String> = vec![];
    for line in text.lines() {
        let t: Vec<&str> = line.split(' ').collect();
        let n: usize = t[1].parse().unwrap();
        match t[0] {
            "axpy" => {
                let x = stream(0x3131 + n as u64, n);
                let mut y = stream(0x4141 + n as u64, n);
                ob::daxpy_blas(n, -0.75, &x, &mut y);
                if !same(&t[2..], &y) {
                    bad.push(line[..line.len().min(14)].into());
                }
            }
            "potrf" => {
                let mut a = spd(n);
                let info = ob::dpotrf_upper(n, &mut a, n).unwrap();
                let up: Vec<f64> = (0..n)
                    .flat_map(|j| (0..=j).map(move |i| (i, j)))
                    .map(|(i, j)| a[i + j * n])
                    .collect();
                if info.to_string() != t[2] || !same(&t[3..], &up) {
                    bad.push(format!("potrf {n}"));
                }
            }
            "trtrs" => {
                let (trans, nrhs): (u64, usize) = (t[2].parse().unwrap(), t[3].parse().unwrap());
                let a = upper(n);
                let mut b = stream(0x6b6b + n as u64 * 37 + nrhs as u64, n * nrhs);
                let info = if nrhs == 1 {
                    ob::dtrtrs_upper(trans == 1, n, &a, n, &mut b)
                } else {
                    ob::dtrtrs_upper_t_nrhs(n, nrhs, &a, n, &mut b, n)
                };
                if info != Some(0) || !same(&t[4..], &b) {
                    bad.push(format!("trtrs {n} {trans} {nrhs}"));
                }
            }
            "inv" => {
                let seed: u64 = t[2].parse().unwrap();
                let mut a = stream(0x1d1d + 97 * seed + n as u64, n * n);
                for i in 0..n {
                    a[i * n + i] += 3.0;
                }
                let mut col: Vec<f64> = (0..n * n).map(|k| a[(k % n) * n + k / n]).collect();
                let mut x: Vec<f64> = (0..n * n)
                    .map(|k| f64::from(u8::from(k % n == k / n)))
                    .collect();
                assert_eq!(ob::dgesv_nrhs(n, &mut col, &mut x, n), Some(0));
                let rows: Vec<f64> = (0..n * n).map(|k| x[(k / n) + (k % n) * n]).collect();
                if !same(&t[3..], &rows) {
                    bad.push(format!("inv {n} {seed}"));
                }
            }
            k => panic!("unknown case {k}"),
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {} differ: {:?}",
        bad.len(),
        text.lines().count(),
        &bad[..bad.len().min(30)]
    );
}
