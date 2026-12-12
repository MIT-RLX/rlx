// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

// numpy's OpenBLAS cases, shared by `openblas_haswell.rs` (numpy's OpenBLAS 0.3.30) and
// `openblas_0_3_34.rs`: each defines `fixture!` and `setup()` and includes this.

fn stream(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect()
}

/// Whether `got` equals the fixture's values (hex bits, or `fnv:<hash>` of the bits).
fn same(want: &[&str], got: &[f64]) -> bool {
    if let Some(h) = want.first().and_then(|w| w.strip_prefix("fnv:")) {
        let mut x: u64 = 0xcbf29ce484222325;
        for v in got {
            for b in v.to_bits().to_le_bytes() {
                x = (x ^ u64::from(b)).wrapping_mul(0x100000001b3);
            }
        }
        return u64::from_str_radix(h, 16).unwrap() == x;
    }
    want.len() == got.len()
        && want
            .iter()
            .zip(got)
            .all(|(w, g)| u64::from_str_radix(w, 16).unwrap() == g.to_bits())
}

#[test]
fn ddot_matches_numpy_on_openblas_haswell() {
    setup();
    let text = fixture!("openblas_haswell_ddot");
    let mut bad = vec![];
    for line in text.lines() {
        let t: Vec<&str> = line.split(' ').collect();
        let (n, inc): (usize, usize) = (t[0].parse().unwrap(), t[1].parse().unwrap());
        let want = u64::from_str_radix(t[2], 16).unwrap();
        let x = stream(0x1234 + n as u64 * 7 + inc as u64, n * inc);
        let y = stream(0x9876 + n as u64 * 11 + inc as u64, n * inc);
        let got = rlx_linux_ref::openblas::ddot(n, &x, inc, &y, inc);
        if got.to_bits() != want {
            bad.push((n, inc));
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

#[test]
fn dsyrk_matches_numpy_on_openblas_haswell() {
    setup();
    let text = fixture!("openblas_haswell_dsyrk");
    let (mut bad, mut tot, mut cases) = (vec![], 0usize, vec![]);
    for line in text.lines() {
        let t: Vec<&str> = line.split(' ').collect();
        let (n, k, tr): (usize, usize, u64) = (
            t[0].parse().unwrap(),
            t[1].parse().unwrap(),
            t[2].parse().unwrap(),
        );
        let a = stream(0x5151 + n as u64 * 131 + k as u64 * 7 + tr, n * k);
        let (trans, lda) = if tr == 0 { (111, k) } else { (112, n) };
        let mut c = vec![0.0; n * n];
        if n == 1 {
            // NumPy's matmul takes a 1×k·k×1 product as a dot product (`cblas_ddot`)
            c[0] = rlx_linux_ref::openblas::ddot(k, &a, 1, &a, 1);
        } else {
            rlx_linux_ref::openblas::dsyrk_upper(101, trans, n, k, &a, lda, &mut c, n);
        }
        let up: Vec<f64> = (0..n)
            .flat_map(|i| (i..n).map(move |j| (i, j)))
            .map(|(i, j)| c[i * n + j])
            .collect();
        tot += up.len();
        if !same(&t[3..], &up) {
            bad.push((n, k, tr, 1));
        }
        cases.push(());
    }
    assert!(
        bad.is_empty(),
        "{} of {} cases differ ({tot} elements): {:?}",
        bad.len(),
        cases.len(),
        &bad[..bad.len().min(40)]
    );
}

#[test]
fn dgesv_matches_numpy_on_openblas_haswell() {
    setup();
    let text = fixture!("openblas_haswell_dgesv");
    let mut bad = vec![];
    for line in text.lines() {
        let t: Vec<&str> = line.split(' ').collect();
        let (n, kind, seed): (usize, u64, u64) = (
            t[0].parse().unwrap(),
            t[1].parse().unwrap(),
            t[2].parse().unwrap(),
        );
        let u = stream(0x7777 + n as u64 * 1009 + kind * 31 + seed, n * n + n);
        let (mut a, mut b) = (u[..n * n].to_vec(), u[n * n..].to_vec());
        if kind == 1 {
            a.iter_mut().for_each(|v| *v = (*v * 3.0).round_ties_even());
            b.iter_mut().for_each(|v| *v = (*v * 5.0).round_ties_even());
        }
        if kind == 2 {
            // np.logspace(-8, 0, n) = 10 ** np.linspace(-8, 0, n)
            for i in 0..n {
                let e = if n == 1 {
                    -8.0
                } else {
                    -8.0 + i as f64 * (8.0 / (n - 1) as f64)
                };
                let s = 10f64.powf(e);
                a[i * n..(i + 1) * n].iter_mut().for_each(|v| *v *= s);
            }
        }
        // np.linalg.solve hands LAPACK a Fortran-order copy
        let mut col = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                col[i + j * n] = a[i * n + j];
            }
        }
        let info = rlx_linux_ref::openblas::dgesv(n, &mut col, &mut b).unwrap();
        let ok = if t[3] == "singular" {
            info != 0
        } else {
            info == 0
                && t[3..]
                    .iter()
                    .zip(&b)
                    .all(|(w, g)| u64::from_str_radix(w, 16).unwrap() == g.to_bits())
        };
        if !ok {
            bad.push((n, kind, seed));
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {} differ: {:?}",
        bad.len(),
        text.lines().count(),
        &bad[..bad.len().min(40)]
    );
}

#[test]
fn dgemm_matches_numpy_on_openblas_haswell() {
    setup();
    let text = fixture!("openblas_haswell_dgemm");
    let mut bad = vec![];
    let mut checked = 0;
    for line in text.lines() {
        let t: Vec<&str> = line.split(' ').collect();
        let p = |i: usize| t[i].parse::<usize>().unwrap();
        let (m, n, k, ta, tb) = (p(0), p(1), p(2), p(3), p(4));
        let u = stream(
            0x3131 + (m * 7 + n * 131 + k * 1031 + ta * 2 + tb) as u64,
            m * k + k * n,
        );
        let (a, b) = (&u[..m * k], &u[m * k..]);
        let lda = if ta == 1 { m } else { k };
        let ldb = if tb == 1 { k } else { n };
        let mut c = vec![0.0; m * n];
        let tr = |x: usize| if x == 1 { 112 } else { 111 };
        rlx_linux_ref::openblas::dgemm(101, tr(ta), tr(tb), m, n, k, a, lda, b, ldb, &mut c, n);
        checked += 1;
        if !same(&t[5..], &c) {
            bad.push((m, n, k, ta, tb));
        }
    }
    assert!(checked > 500, "{checked}");
    assert!(
        bad.is_empty(),
        "{} of {checked} differ: {:?}",
        bad.len(),
        &bad[..bad.len().min(40)]
    );
}

#[test]
fn dgemv_matches_numpy_on_openblas_haswell() {
    setup();
    let text = fixture!("openblas_haswell_dgemv");
    let (mut bad, mut checked) = (vec![], 0);
    for line in text.lines() {
        let t: Vec<&str> = line.split(' ').collect();
        let p = |i: usize| t[i].parse::<usize>().unwrap();
        let (m, n, trans, incx) = (p(0), p(1), p(2), p(3));
        let lx = if trans == 0 { n } else { m };
        let u = stream(
            0x4242 + (m * 3 + n * 101 + trans * 7 + incx) as u64,
            m * n + lx * incx,
        );
        let (a, x) = (&u[..m * n], &u[m * n..]);
        let ly = if trans == 0 { m } else { n };
        let mut y = vec![0.0; ly];
        if !rlx_linux_ref::openblas::dgemv(
            101,
            if trans == 0 { 111 } else { 112 },
            m,
            n,
            a,
            n,
            x,
            incx,
            &mut y,
            1,
        ) {
            continue;
        }
        checked += 1;
        if !same(&t[4..], &y) {
            bad.push((m, n, trans, incx));
        }
    }
    assert!(checked > 400, "{checked}");
    assert!(
        bad.is_empty(),
        "{} of {checked} differ: {:?}",
        bad.len(),
        &bad[..bad.len().min(40)]
    );
}

#[test]
fn dgelsd_matches_numpy_lstsq_on_openblas_haswell() {
    setup();
    let text = fixture!("openblas_haswell_dgelsd");
    let (mut bad, mut checked, mut skipped) = (vec![], 0, 0);
    for line in text.lines() {
        let parts: Vec<&str> = line.split(" | ").collect();
        let h: Vec<usize> = parts[0].split(' ').map(|v| v.parse().unwrap()).collect();
        let (m, n, nrhs, kind, rc) = (h[0], h[1], h[2], h[3], h[4]);
        let u = stream(
            0x5a5a + (m * 977 + n * 131 + nrhs * 7 + kind) as u64,
            m * n + m * nrhs,
        );
        let mut a = u[..m * n].to_vec(); // row-major m×n
        let bm = &u[m * n..];
        if kind == 1 && n > 1 {
            for i in 0..m {
                a[i * n + n - 1] = a[i * n];
            }
        }
        if kind == 2 {
            // np.vander(x, n) via multiply.accumulate, then A /= sqrt((A*A).sum(axis=0))
            for i in 0..m {
                let x = (i + 1) as f64;
                let mut p = 1.0;
                for k in 0..n {
                    a[i * n + (n - 1 - k)] = p;
                    p *= x;
                }
            }
            for j in 0..n {
                let mut s = 0.0;
                for i in 0..m {
                    s += a[i * n + j] * a[i * n + j];
                }
                let s = s.sqrt();
                for i in 0..m {
                    a[i * n + j] /= s;
                }
            }
        }
        let rcond = if rc == 0 {
            f64::EPSILON * m.max(n) as f64
        } else {
            1e-3
        };
        let ldb = m.max(n);
        let mut ac = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                ac[i + j * m] = a[i * n + j];
            }
        }
        let mut b = vec![0.0; ldb * nrhs];
        for i in 0..m {
            for j in 0..nrhs {
                b[i + j * ldb] = bm[i * nrhs + j];
            }
        }
        let Some(r) = rlx_linux_ref::lapack::dgelsd(m, n, nrhs, &mut ac, &mut b, ldb, rcond) else {
            skipped += 1;
            continue;
        };
        checked += 1;
        let mut x = vec![0.0; n * nrhs];
        for i in 0..n {
            for j in 0..nrhs {
                x[i * nrhs + j] = b[i + j * ldb];
            }
        }
        let want_x: Vec<&str> = parts[1].split(' ').collect();
        let want_rank: usize = parts[2].parse().unwrap();
        let want_s: Vec<&str> = parts[3].split(' ').collect();
        if r.info != 0 || r.rank != want_rank || !same(&want_x, &x) || !same(&want_s, &r.s) {
            bad.push((m, n, nrhs, kind, rc));
        }
    }
    eprintln!("dgelsd: {checked} checked, {skipped} outside the ported branches");
    assert!(checked > 900, "{checked}");
    assert!(
        bad.is_empty(),
        "{} of {checked} differ: {:?}",
        bad.len(),
        &bad[..bad.len().min(40)]
    );
}

#[test]
fn dgelsd_blocked_matches_numpy_lstsq_on_openblas_haswell() {
    setup();
    let text = fixture!("openblas_haswell_dgelsd_big");
    let (mut bad, mut checked, mut skipped) = (vec![], 0, 0);
    for line in text.lines() {
        let parts: Vec<&str> = line.split(" | ").collect();
        let h: Vec<usize> = parts[0].split(' ').map(|v| v.parse().unwrap()).collect();
        let (m, n, nrhs, kind, rc) = (h[0], h[1], h[2], h[3], h[4]);
        let u = stream(
            0x5a5a + (m * 977 + n * 131 + nrhs * 7 + kind) as u64,
            m * n + m * nrhs,
        );
        let mut a = u[..m * n].to_vec(); // row-major m×n
        let bm = &u[m * n..];
        if kind == 1 && n > 1 {
            for i in 0..m {
                a[i * n + n - 1] = a[i * n];
            }
        }
        if kind == 2 {
            // np.vander(x, n) via multiply.accumulate, then A /= sqrt((A*A).sum(axis=0))
            for i in 0..m {
                let x = (i + 1) as f64;
                let mut p = 1.0;
                for k in 0..n {
                    a[i * n + (n - 1 - k)] = p;
                    p *= x;
                }
            }
            for j in 0..n {
                let mut s = 0.0;
                for i in 0..m {
                    s += a[i * n + j] * a[i * n + j];
                }
                let s = s.sqrt();
                for i in 0..m {
                    a[i * n + j] /= s;
                }
            }
        }
        let rcond = if rc == 0 {
            f64::EPSILON * m.max(n) as f64
        } else {
            1e-3
        };
        let ldb = m.max(n);
        let mut ac = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                ac[i + j * m] = a[i * n + j];
            }
        }
        let mut b = vec![0.0; ldb * nrhs];
        for i in 0..m {
            for j in 0..nrhs {
                b[i + j * ldb] = bm[i * nrhs + j];
            }
        }
        let Some(r) = rlx_linux_ref::lapack::dgelsd(m, n, nrhs, &mut ac, &mut b, ldb, rcond) else {
            skipped += 1;
            continue;
        };
        checked += 1;
        let mut x = vec![0.0; n * nrhs];
        for i in 0..n {
            for j in 0..nrhs {
                x[i * nrhs + j] = b[i + j * ldb];
            }
        }
        let want_x: Vec<&str> = parts[1].split(' ').collect();
        let want_rank: usize = parts[2].parse().unwrap();
        let want_s: Vec<&str> = parts[3].split(' ').collect();
        if r.info != 0 || r.rank != want_rank || !same(&want_x, &x) || !same(&want_s, &r.s) {
            bad.push((m, n, nrhs, kind, rc));
        }
    }
    eprintln!("dgelsd: {checked} checked, {skipped} outside the ported branches");
    assert!(checked > 150, "{checked}");
    assert!(
        bad.is_empty(),
        "{} of {checked} differ: {:?}",
        bad.len(),
        &bad[..bad.len().min(40)]
    );
}

#[test]
fn dgelsd_divide_and_conquer_matches_numpy_lstsq_on_openblas_haswell() {
    setup();
    let text = fixture!("openblas_haswell_dgelsd_dc");
    let (mut bad, mut checked, mut skipped) = (vec![], 0, 0);
    for line in text.lines() {
        let parts: Vec<&str> = line.split(" | ").collect();
        let h: Vec<usize> = parts[0].split(' ').map(|v| v.parse().unwrap()).collect();
        let (m, n, nrhs, kind, rc) = (h[0], h[1], h[2], h[3], h[4]);
        let u = stream(
            0x5a5a + (m * 977 + n * 131 + nrhs * 7 + kind) as u64,
            m * n + m * nrhs,
        );
        let mut a = u[..m * n].to_vec(); // row-major m×n
        let bm = &u[m * n..];
        if kind == 1 && n > 1 {
            for i in 0..m {
                a[i * n + n - 1] = a[i * n];
            }
        }
        if kind == 2 {
            // np.vander(x, n) via multiply.accumulate, then A /= sqrt((A*A).sum(axis=0))
            for i in 0..m {
                let x = (i + 1) as f64;
                let mut p = 1.0;
                for k in 0..n {
                    a[i * n + (n - 1 - k)] = p;
                    p *= x;
                }
            }
            for j in 0..n {
                let mut s = 0.0;
                for i in 0..m {
                    s += a[i * n + j] * a[i * n + j];
                }
                let s = s.sqrt();
                for i in 0..m {
                    a[i * n + j] /= s;
                }
            }
        }
        let rcond = if rc == 0 {
            f64::EPSILON * m.max(n) as f64
        } else {
            1e-3
        };
        let ldb = m.max(n);
        let mut ac = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                ac[i + j * m] = a[i * n + j];
            }
        }
        let mut b = vec![0.0; ldb * nrhs];
        for i in 0..m {
            for j in 0..nrhs {
                b[i + j * ldb] = bm[i * nrhs + j];
            }
        }
        let Some(r) = rlx_linux_ref::lapack::dgelsd(m, n, nrhs, &mut ac, &mut b, ldb, rcond) else {
            skipped += 1;
            continue;
        };
        checked += 1;
        let mut x = vec![0.0; n * nrhs];
        for i in 0..n {
            for j in 0..nrhs {
                x[i * nrhs + j] = b[i + j * ldb];
            }
        }
        let want_x: Vec<&str> = parts[1].split(' ').collect();
        let want_rank: usize = parts[2].parse().unwrap();
        let want_s: Vec<&str> = parts[3].split(' ').collect();
        if r.info != 0 || r.rank != want_rank || !same(&want_x, &x) || !same(&want_s, &r.s) {
            bad.push((m, n, nrhs, kind, rc));
        }
    }
    eprintln!("dgelsd: {checked} checked, {skipped} outside the ported branches");
    assert!(checked > 200, "{checked}");
    assert!(
        bad.is_empty(),
        "{} of {checked} differ: {:?}",
        bad.len(),
        &bad[..bad.len().min(40)]
    );
}

/// `tools/openblas_ref_dsyevd.py`'s input `(n, kind)`: kinds 0-7 as the dsyevr fixture,
/// 8 diagonal, 9 block-diagonal with blocks of 20 and 40 — column-major.
fn dsyevd_matrix(n: usize, kind: usize) -> Vec<f64> {
    match kind {
        8 => {
            let u = stream(0x9d1a + n as u64, n);
            let mut a = vec![0.0f64; n * n];
            for i in 0..n {
                a[i + i * n] = u[i] * 3.0;
            }
            a
        }
        9 => {
            let mut a = vec![0.0f64; n * n];
            let (mut start, mut s) = (0usize, 0usize);
            while start < n {
                let b = [20usize, 40][s % 2].min(n - start);
                s += 1;
                let u = stream(0x5b10 + (n + start) as u64, b * b);
                for i in 0..b {
                    for j in 0..b {
                        a[(start + i) + (start + j) * n] = (u[i * b + j] + u[j * b + i]) * 0.5;
                    }
                }
                start += b;
            }
            a
        }
        _ => dsyevr_matrix(n, kind),
    }
}

#[test]
fn dsyevd_matches_numpy_eigh_and_dstevd_on_openblas_haswell() {
    setup();
    let text = fixture!("openblas_haswell_dsyevd");
    let (mut bad_w, mut bad_v, mut bad_trd, mut bad_stw, mut bad_stz, mut checked) =
        (vec![], vec![], vec![], vec![], vec![], 0);
    for line in text.lines() {
        let parts: Vec<&str> = line.split(" | ").collect();
        let h: Vec<usize> = parts[0].split(' ').map(|v| v.parse().unwrap()).collect();
        let (n, kind) = (h[0], h[1]);
        let f = |k: usize| parts[k].split(' ').collect::<Vec<&str>>();
        let a0 = dsyevd_matrix(n, kind);
        match rlx_linux_ref::dsyevd_lower(n, &a0, n) {
            Ok((w, v)) => {
                if !same(&f(1), &w) {
                    bad_w.push((n, kind));
                }
                if !same(&f(2), &v) {
                    bad_v.push((n, kind));
                }
            }
            Err(info) => bad_w.push((n, 1000 + info as usize)),
        }
        // DSTEDC alone (scipy's dstevd), on this matrix's tridiagonal form as the
        // fixture made it: scipy's dsytrd, whose default lwork = max(1, n). SciPy bundles
        // its own OpenBLAS (old LAPACK), so this half is checked only where the process
        // reproduces numpy's 0.3.30 — the same LAPACK
        if rlx_linux_ref::numpy_openblas() != rlx_linux_ref::OpenBlas::V0_3_30 {
            checked += 1;
            continue;
        }
        let mut a = a0.clone();
        let (d, e, _) = rlx_linux_ref::dsytrd_lower(n, &mut a, n, n.max(1) as i64);
        if !(same(&f(3), &d) && same(&f(4), &e[..n - 1])) {
            bad_trd.push((n, kind));
            continue;
        }
        match rlx_linux_ref::dstevd_v(&d, &e[..n - 1]) {
            Ok((w, z)) => {
                if !same(&f(5), &w) {
                    bad_stw.push((n, kind));
                }
                if !same(&f(6), &z) {
                    bad_stz.push((n, kind));
                }
            }
            Err(info) => bad_stw.push((n, 1000 + info as usize)),
        }
        checked += 1;
    }
    assert!(
        bad_w.is_empty()
            && bad_v.is_empty()
            && bad_trd.is_empty()
            && bad_stw.is_empty()
            && bad_stz.is_empty(),
        "{checked} cases: eigh w {bad_w:?}\nv {bad_v:?}\ndsytrd {bad_trd:?}\ndstevd w {bad_stw:?}\nz {bad_stz:?}"
    );
}

/// Past `DSYEVR_MAX_N` the reduction's trailing update is plain-order (no reference
/// to match bit for bit): the decomposition must still be right.
#[test]
fn dsyevd_beyond_the_modelled_size_is_an_eigendecomposition() {
    setup();
    let n = 700;
    let u = stream(0x7a11, n * n);
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i + j * n] = (u[i * n + j] + u[j * n + i]) * 0.5;
        }
    }
    let (w, v) = rlx_linux_ref::dsyevd_lower(n, &a, n).unwrap();
    assert!(w.windows(2).all(|p| p[0] <= p[1]), "ascending");
    let (mut res, mut orth) = (0.0f64, 0.0f64);
    for j in 0..n {
        for i in 0..n {
            let av: f64 = (0..n).map(|k| a[i + k * n] * v[k + j * n]).sum();
            res = res.max((av - w[j] * v[i + j * n]).abs());
        }
    }
    for j in (0..n).step_by(37) {
        for k in (0..n).step_by(41) {
            let d: f64 = (0..n).map(|r| v[r + j * n] * v[r + k * n]).sum();
            orth = orth.max((d - if j == k { 1.0 } else { 0.0 }).abs());
        }
    }
    assert!(
        res < 1e-11 && orth < 1e-12,
        "residual {res:e}, orthogonality {orth:e}"
    );
}

/// The input of `tools/openblas_ref_dsyevr.py`'s case `(n, kind)`, column-major.
fn dsyevr_matrix(n: usize, kind: usize) -> Vec<f64> {
    let mut a = vec![0.0f64; n * n];
    match kind {
        7 => {
            return dsyevr_matrix(n, 0)
                .iter()
                .map(|v| v * 2f64.powi(-500))
                .collect();
        }
        4 => {
            for i in 0..n {
                a[i + i * n] = ((n - 1) as f64 / 2.0 - i as f64).abs();
                if i + 1 < n {
                    a[i + (i + 1) * n] = 1.0;
                    a[i + 1 + i * n] = 1.0;
                }
            }
            return a;
        }
        5 => {
            for i in 0..n {
                for j in 0..n {
                    a[i + j * n] = 1.0 + if i == j { 2.0 } else { 0.0 };
                }
            }
            return a;
        }
        6 => {
            let v = stream(0x7c11 + n as u64, n);
            let mut vtv = 0.0f64;
            for x in &v {
                vtv += x * x;
            }
            let q =
                |i: usize, j: usize| (if i == j { 1.0 } else { 0.0 }) - (2.0 * v[i] * v[j]) / vtv;
            let d: Vec<f64> = (0..n)
                .map(|i| match i % 3 {
                    0 => 1.0 + i as f64 * 1e-9,
                    1 => 2.0 + i as f64 * 1e-13,
                    _ => 3.0 + i as f64,
                })
                .collect();
            for i in 0..n {
                for j in 0..=i {
                    let mut s = 0.0f64;
                    for k in 0..n {
                        s += q(i, k) * d[k] * q(j, k);
                    }
                    a[i + j * n] = s;
                    a[j + i * n] = s;
                }
            }
            return a;
        }
        _ => {}
    }
    if kind == 0 || kind == 3 {
        let u = stream(0x51e7 + (n * 31 + kind) as u64, n * n);
        for i in 0..n {
            for j in 0..n {
                let mut v = (u[i * n + j] + u[j * n + i]) * 0.5;
                if kind == 3 {
                    // Python's `round` returns an int: a rounded −0.4 is +0
                    v = (v * 4.0).round_ties_even() / 4.0 + 0.0;
                }
                a[i + j * n] = v;
            }
        }
        return a;
    }
    let f = if kind == 1 { n / 2 + 1 } else { 2 * n };
    let u = stream(0x6a3d + (n * 17 + kind) as u64, n * f);
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0f64;
            for l in 0..f {
                s += u[i * f + l] * u[j * f + l];
            }
            a[i + j * n] = s + 1.0;
            a[j + i * n] = s + 1.0;
        }
    }
    a
}
