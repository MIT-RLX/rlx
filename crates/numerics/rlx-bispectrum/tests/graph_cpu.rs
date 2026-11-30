// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The emitted graph on the CPU backend: forward vs the host f64
//! reference (F64 and F32), reverse-mode gradients vs central differences,
//! and selective inversion for the abelian groups.

mod common;

use common::{bytes_f64, f64_bytes, rel_err, signal};
use rlx_bispectrum::{
    Bispectrum, CnOnCn, DnOnDn, FourierPath, OctaOnOcta, So2OnDisk, So3OnS2, TorusOnTorus,
};
use rlx_ir::DType;
use rlx_runtime::{Device, Session};

fn modules() -> Vec<(&'static str, Box<dyn Bispectrum>)> {
    vec![
        ("C8", Box::new(CnOnCn::new(8, true).unwrap())),
        ("C6 full", Box::new(CnOnCn::new(6, false).unwrap())),
        ("T4x6", Box::new(TorusOnTorus::new(&[4, 6], true).unwrap())),
        (
            "T4x8 fft",
            Box::new(
                TorusOnTorus::new(&[4, 8], true)
                    .unwrap()
                    .with_fourier(FourierPath::Fft)
                    .unwrap(),
            ),
        ),
        (
            "T2x4x8 fft",
            Box::new(
                TorusOnTorus::new(&[2, 4, 8], true)
                    .unwrap()
                    .with_fourier(FourierPath::Fft)
                    .unwrap(),
            ),
        ),
        (
            "C32 full fft",
            Box::new(
                CnOnCn::new(32, false)
                    .unwrap()
                    .with_fourier(FourierPath::Fft)
                    .unwrap(),
            ),
        ),
        (
            "T2x3x4",
            Box::new(TorusOnTorus::new(&[2, 3, 4], true).unwrap()),
        ),
        (
            "T3x5 full",
            Box::new(TorusOnTorus::new(&[3, 5], false).unwrap()),
        ),
        ("D5", Box::new(DnOnDn::new(5, true).unwrap())),
        ("D8", Box::new(DnOnDn::new(8, true).unwrap())),
        ("O", Box::new(OctaOnOcta::new(true).unwrap())),
        ("D5 full", Box::new(DnOnDn::new(5, false).unwrap())),
        ("O full", Box::new(OctaOnOcta::new(false).unwrap())),
        (
            "Disk L=8 full",
            Box::new(So2OnDisk::new(8, None, false).unwrap()),
        ),
        (
            "Disk L=12",
            Box::new(So2OnDisk::new(12, None, true).unwrap()),
        ),
        ("SO3 L=4", Box::new(So3OnS2::new(4, 12, 16, true).unwrap())),
        (
            "SO3 L=5 8x8",
            Box::new(So3OnS2::new(5, 8, 8, true).unwrap()),
        ),
        (
            "SO3 full L=3",
            Box::new(So3OnS2::new(3, 10, 12, false).unwrap()),
        ),
    ]
}

#[test]
fn graph_forward_matches_host_reference() {
    const BATCH: usize = 3;
    for (name, bsp) in modules() {
        let n = bsp.output_len();
        let f = signal(BATCH * bsp.input_len(), 21);
        let want = bsp.eval(&f);

        let mut s64 = Session::new(Device::Cpu).compile(bsp.graph(BATCH, DType::F64));
        let got64 = bytes_f64(&s64.run_typed(&[("f", &f64_bytes(&f), DType::F64)])[0].0);
        let f32s: Vec<f32> = f.iter().map(|&v| v as f32).collect();
        let mut s32 = Session::new(Device::Cpu).compile(bsp.graph(BATCH, DType::F32));
        let got32: Vec<f64> = s32.run(&[("f", &f32s)])[0]
            .iter()
            .map(|&v| v as f64)
            .collect();
        for b in 0..BATCH {
            let r = b * n..(b + 1) * n;
            let e64 = rel_err(&got64[r.clone()], &want[r.clone()]);
            let e32 = rel_err(&got32[r.clone()], &want[r]);
            assert!(e64 < 1e-12, "{name} row {b}: F64 rel err {e64:.3e}");
            assert!(e32 < 1e-5, "{name} row {b}: F32 rel err {e32:.3e}");
        }
    }
}

#[test]
fn reverse_mode_gradient_matches_finite_differences() {
    for (name, bsp) in modules() {
        let (n_in, n_out) = (bsp.input_len(), bsp.output_len());
        let w = signal(n_out, 5);
        // L(f) = Σ_o w_o β_o(f), one row.
        let loss_host = |f: &[f64]| -> f64 { bsp.eval(f).iter().zip(&w).map(|(b, w)| b * w).sum() };

        let (g, f_in) = common::weighted_loss_graph(bsp.as_ref(), &w, DType::F64);
        let bwd = rlx_autodiff::grad_with_loss(&g, &[f_in]);

        let f = signal(n_in, 9);
        let mut sess = Session::new(Device::Cpu).compile(bwd);
        let outs = sess.run_typed(&[
            ("f", &f64_bytes(&f), DType::F64),
            ("d_output", &f64_bytes(&[1.0]), DType::F64),
        ]);
        let l_graph = bytes_f64(&outs[0].0)[0];
        let grad = bytes_f64(&outs[1].0);
        assert!((l_graph - loss_host(&f)).abs() <= 1e-10 * loss_host(&f).abs().max(1.0));

        let h = 1e-5;
        let fd: Vec<f64> = (0..n_in)
            .map(|i| {
                let (mut p, mut m) = (f.clone(), f.clone());
                p[i] += h;
                m[i] -= h;
                (loss_host(&p) - loss_host(&m)) / (2.0 * h)
            })
            .collect();
        let e = rel_err(&grad, &fd);
        assert!(e < 1e-6, "{name}: gradient rel err {e:.3e}");
    }
}

/// `β` of a complex spectrum `f̂` (no real-input symmetry), for checking an
/// inversion's Fourier representative.
fn products(fh: &[(f64, f64)], pairs: &[(usize, usize)], ns: &[usize]) -> Vec<f64> {
    let unravel = |mut flat: usize| {
        let mut k = vec![0; ns.len()];
        for i in (0..ns.len()).rev() {
            k[i] = flat % ns[i];
            flat /= ns[i];
        }
        k
    };
    let add = |a: usize, b: usize| {
        let (ka, kb) = (unravel(a), unravel(b));
        ka.iter()
            .zip(&kb)
            .zip(ns)
            .fold(0, |acc, ((&x, &y), &n)| acc * n + (x + y) % n)
    };
    let mul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let (re, im): (Vec<f64>, Vec<f64>) = pairs
        .iter()
        .map(|&(k1, k2)| {
            let c = fh[add(k1, k2)];
            mul(mul(fh[k1], fh[k2]), (c.0, -c.1))
        })
        .unzip();
    re.into_iter().chain(im).collect()
}

fn dft(z: &[f64], ns: &[usize]) -> Vec<(f64, f64)> {
    let g: usize = ns.iter().product();
    let unravel = |mut flat: usize| {
        let mut k = vec![0; ns.len()];
        for i in (0..ns.len()).rev() {
            k[i] = flat % ns[i];
            flat /= ns[i];
        }
        k
    };
    (0..g)
        .map(|k| {
            let km = unravel(k);
            (0..g).fold((0.0, 0.0), |acc, t| {
                let tm = unravel(t);
                let ph: f64 = km
                    .iter()
                    .zip(&tm)
                    .zip(ns)
                    .map(|((&a, &b), &n)| ((a * b) % n) as f64 / n as f64)
                    .sum();
                let (c, s) = (
                    (std::f64::consts::TAU * ph).cos(),
                    (std::f64::consts::TAU * ph).sin(),
                );
                let (zr, zi) = (z[t], z[g + t]);
                (acc.0 + zr * c + zi * s, acc.1 + zi * c - zr * s)
            })
        })
        .collect()
}

#[test]
fn selective_inversion_reproduces_coefficients() {
    for ns in [vec![8usize], vec![7], vec![4, 6], vec![2, 3, 4]] {
        let bsp = TorusOnTorus::new(&ns, true).unwrap();
        let f = signal(bsp.input_len() * 2, 31);
        let beta = bsp.eval(&f);
        let rec = bsp.invert(&beta).unwrap();
        let g = bsp.group_order();
        for (row, (z, b)) in rec.chunks(2 * g).zip(beta.chunks(2 * g)).enumerate() {
            let again = products(&dft(z, &ns), bsp.index_map(), &ns);
            let e = rel_err(&again, b);
            assert!(e < 1e-9, "ns={ns:?} row {row}: {e:.3e}");
        }
    }
    // C_n: the representative matches the signal's spectrum in modulus.
    let bsp = CnOnCn::new(9, true).unwrap();
    let f = signal(9, 41);
    let rec = bsp.invert(&bsp.eval(&f)).unwrap();
    let mut z = f.clone();
    z.extend(vec![0.0; 9]);
    let (a, b) = (dft(&rec, &[9]), dft(&z, &[9]));
    for k in 0..9 {
        let (ma, mb) = (a[k].0.hypot(a[k].1), b[k].0.hypot(b[k].1));
        assert!(
            (ma - mb).abs() < 1e-9 * mb.max(1.0),
            "|f̂[{k}]| {ma} vs {mb}"
        );
    }
}

#[test]
fn custom_pairs_match_full_set_and_invert() {
    let n = 12;
    let full = CnOnCn::new(n, false).unwrap();
    // Out of upper-triangle order, one pair swapped, plus every selective pair.
    let mut pairs = vec![(3, 5), (7, 2), (0, 4)];
    pairs.extend(
        CnOnCn::new(n, true)
            .unwrap()
            .index_map()
            .iter()
            .rev()
            .map(|&(a, b)| (b, a)),
    );
    let bsp = CnOnCn::with_pairs(n, pairs.clone()).unwrap();
    assert_eq!(bsp.output_size(), pairs.len());

    const BATCH: usize = 3;
    let f = signal(BATCH * n, 17);
    let (mf, m) = (full.output_size(), bsp.output_size());
    let want = full.eval(&f);
    let pick: Vec<f64> = (0..BATCH)
        .flat_map(|r| {
            let row = &want[r * 2 * mf..(r + 1) * 2 * mf];
            let at: Vec<usize> = pairs
                .iter()
                .map(|&(a, b)| {
                    full.index_map()
                        .iter()
                        .position(|&p| p == (a.min(b), a.max(b)))
                        .unwrap()
                })
                .collect();
            let re: Vec<f64> = at.iter().map(|&i| row[i]).collect();
            let im: Vec<f64> = at.iter().map(|&i| row[mf + i]).collect();
            re.into_iter().chain(im)
        })
        .collect();
    assert!(rel_err(&bsp.eval(&f), &pick) < 1e-12);

    let mut s = Session::new(Device::Cpu).compile(bsp.graph(BATCH, DType::F64));
    let got = bytes_f64(&s.run_typed(&[("f", &f64_bytes(&f), DType::F64)])[0].0);
    assert!(rel_err(&got, &pick) < 1e-12);

    // Inverts like the selective set; a set without the selective pairs refuses.
    let sel = CnOnCn::new(n, true).unwrap();
    let a = bsp.invert(&bsp.eval(&f)).unwrap();
    let b = sel.invert(&sel.eval(&f)).unwrap();
    assert!(rel_err(&a, &b) < 1e-9);
    let partial = CnOnCn::with_pairs(n, vec![(0, 0), (2, 3)]).unwrap();
    assert!(matches!(
        partial.invert(&partial.eval(&f[..n])),
        Err(rlx_bispectrum::BispectrumError::Invalid(_))
    ));
    assert!(CnOnCn::with_pairs(n, vec![(0, n)]).is_err());
    assert_eq!(m, pairs.len());
}

#[test]
fn inversion_rejects_zero_pivot() {
    let bsp = CnOnCn::new(6, true).unwrap();
    // Constant signal: every non-DC coefficient is zero.
    let beta = bsp.eval(&[1.0; 6]);
    assert!(matches!(
        bsp.invert(&beta),
        Err(rlx_bispectrum::BispectrumError::Singular(_))
    ));
}

#[test]
fn fourier_paths_agree_and_fft_needs_power_of_two_axes() {
    let f = signal(16 * 16, 77);
    for path in [FourierPath::Auto, FourierPath::Dft, FourierPath::Fft] {
        let bsp = TorusOnTorus::new(&[16, 16], true)
            .unwrap()
            .with_fourier(path)
            .unwrap();
        let mut s = Session::new(Device::Cpu).compile(bsp.graph(1, DType::F64));
        let got = bytes_f64(&s.run_typed(&[("f", &f64_bytes(&f), DType::F64)])[0].0);
        let e = rel_err(&got, &bsp.eval(&f));
        assert!(e < 1e-12, "{path:?}: rel err {e:.3e}");
    }
    assert!(
        TorusOnTorus::new(&[4, 6], true)
            .unwrap()
            .with_fourier(FourierPath::Fft)
            .is_err()
    );
    assert!(
        CnOnCn::new(7, true)
            .unwrap()
            .with_fourier(FourierPath::Fft)
            .is_err()
    );
}

#[test]
fn large_grid_needs_no_dense_fourier_matrix() {
    // 128×128: a dense real-DFT matrix would be 16384² f64 (2 GiB); the grid
    // plan evaluates the host DFT axis by axis and the graph by per-axis FFT.
    let bsp = TorusOnTorus::new(&[128, 128], true).unwrap();
    let f = signal(bsp.input_len(), 3);
    let want = bsp.eval(&f);
    let f32s: Vec<f32> = f.iter().map(|&v| v as f32).collect();
    let mut s = Session::new(Device::Cpu).compile(bsp.graph(1, DType::F32));
    let got: Vec<f64> = s.run(&[("f", &f32s)])[0]
        .iter()
        .map(|&v| v as f64)
        .collect();
    let e = rel_err(&got, &want);
    assert!(e < 1e-4, "128×128 graph vs host: {e:.3e}");
}

#[test]
fn batch_pairing_matches_host_on_every_grid_path() {
    // Pairing packs rows j and j + B/2: check even and odd batches, 1-, 2-
    // and 3-axis grids, FFT and the large-grid per-axis DFT, both settings.
    let cases: Vec<(Vec<usize>, FourierPath)> = vec![
        (vec![1024], FourierPath::Fft),
        (vec![16, 16], FourierPath::Fft),
        (vec![8, 4, 16], FourierPath::Fft),
        (vec![17, 17, 17], FourierPath::Dft),
    ];
    for (ns, path) in cases {
        for pair in [true, false] {
            let bsp = TorusOnTorus::new(&ns, true)
                .unwrap()
                .with_fourier(path)
                .unwrap()
                .with_batch_pairing(pair)
                .unwrap();
            for batch in [1usize, 3, 4] {
                let f = signal(batch * bsp.input_len(), 31 + batch as u64);
                let mut s = Session::new(Device::Cpu).compile(bsp.graph(batch, DType::F64));
                let got = bytes_f64(&s.run_typed(&[("f", &f64_bytes(&f), DType::F64)])[0].0);
                let e = rel_err(&got, &bsp.eval(&f));
                assert!(e < 1e-11, "{ns:?} {path:?} pair={pair} B={batch}: {e:.3e}");
            }
        }
    }
}
