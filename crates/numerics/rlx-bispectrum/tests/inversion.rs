// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Inversion of every invertible bispectrum, selective and full: the
//! reconstruction reproduces the coefficients and lies in the input's
//! orbit; the disk bootstrap matches the PyTorch library's `invert`.

mod common;

use common::{flat, raw_cases, rel_err, signal};
use rlx_bispectrum::{
    Bispectrum, CnOnCn, DnOnDn, FiniteGroup, OctaOnOcta, So2OnDisk, TorusOnTorus,
};

/// `min_h ‖T_h f − rec‖ / ‖f‖` over the whole group.
fn orbit_distance(group: &FiniteGroup, f: &[f64], rec: &[f64]) -> f64 {
    let nf = f.iter().map(|v| v * v).sum::<f64>().sqrt();
    (0..group.order())
        .map(|h| {
            group
                .translate(f, h)
                .iter()
                .zip(rec)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt()
        })
        .fold(f64::INFINITY, f64::min)
        / nf
}

fn check_finite(
    name: &str,
    bsp: &dyn Bispectrum,
    group: &FiniteGroup,
    invert: &dyn Fn(&[f64]) -> Vec<f64>,
    seeds: u64,
) {
    for seed in 0..seeds {
        let f = signal(group.order(), 1000 + seed);
        let beta = bsp.eval(&f);
        let rec = invert(&beta);
        let e_beta = rel_err(&bsp.eval(&rec), &beta);
        let e_orbit = orbit_distance(group, &f, &rec);
        assert!(e_beta < 1e-9, "{name} seed {seed}: β residual {e_beta:.3e}");
        assert!(
            e_orbit < 1e-7,
            "{name} seed {seed}: orbit distance {e_orbit:.3e}"
        );
    }
}

#[test]
fn dihedral_inversion_recovers_the_orbit() {
    for n in [3, 4, 5, 6, 7, 8, 12, 32] {
        for sel in [true, false] {
            if !sel && n > 12 {
                continue;
            }
            let bsp = DnOnDn::new(n, sel).unwrap();
            let group = bsp.group().clone();
            let name = format!("D{n} selective={sel}");
            check_finite(&name, &bsp, &group, &|b| bsp.invert(b).unwrap(), 6);
        }
    }
}

#[test]
fn octahedral_inversion_recovers_the_orbit() {
    for sel in [true, false] {
        let bsp = OctaOnOcta::new(sel).unwrap();
        let group = bsp.group().clone();
        check_finite(
            &format!("O selective={sel}"),
            &bsp,
            &group,
            &|b| bsp.invert(b).unwrap(),
            10,
        );
    }
}

#[test]
fn dihedral_pytorch_reconstructions_share_our_orbit() {
    // The library's own D_n inversion picks some orbit element; ours must
    // land in the same orbit.
    for c in raw_cases().iter().filter(|c| c["kind"] == "dn") {
        let n = c["params"]["n"].as_u64().unwrap() as usize;
        let bsp = DnOnDn::new(n, true).unwrap();
        let group = bsp.group();
        let (input, theirs) = (flat(&c["input"]), flat(&c["inverse"]));
        let ours = bsp.invert(&bsp.eval(&input)).unwrap();
        for (row, (t, o)) in theirs.chunks(2 * n).zip(ours.chunks(2 * n)).enumerate() {
            let e = orbit_distance(group, t, o);
            assert!(
                e < 1e-7,
                "D{n} row {row}: orbit distance to PyTorch inverse {e:.3e}"
            );
        }
    }
}

#[test]
fn disk_inversion_matches_pytorch() {
    for c in raw_cases().iter().filter(|c| c["kind"] == "disk") {
        let p = &c["params"];
        let l = p["L"].as_u64().unwrap() as usize;
        let bl = p["bandlimit"].as_f64();
        let sel = So2OnDisk::new(l, bl, true).unwrap();
        let theirs = flat(&c["inverse"]);
        let ours = sel.invert(&flat(&c["output"])).unwrap();
        let e = rel_err(&ours, &theirs);
        assert!(e < 1e-9, "disk {p}: inverse vs PyTorch {e:.3e}");
        // The reconstruction reproduces the coefficients …
        let beta = sel.eval(&flat(&c["input"]));
        assert!(
            rel_err(&sel.eval(&ours), &beta) < 1e-9,
            "disk {p}: β residual"
        );
        // … and the full set inverts to the same image.
        let full = So2OnDisk::new(l, bl, false).unwrap();
        let from_full = full.invert(&full.eval(&flat(&c["input"]))).unwrap();
        assert!(
            rel_err(&from_full, &ours) < 1e-9,
            "disk {p}: full-set inverse"
        );
    }
}

#[test]
fn full_abelian_inversion_matches_selective() {
    for ns in [vec![7usize], vec![8], vec![3, 4], vec![2, 3, 2]] {
        let (sel, full): (
            Box<dyn Fn(&[f64]) -> Vec<f64>>,
            Box<dyn Fn(&[f64]) -> Vec<f64>>,
        ) = if ns.len() == 1 {
            let s = CnOnCn::new(ns[0], true).unwrap();
            let f = CnOnCn::new(ns[0], false).unwrap();
            (
                Box::new(move |x| s.invert(&s.eval(x)).unwrap()),
                Box::new(move |x| f.invert(&f.eval(x)).unwrap()),
            )
        } else {
            let s = TorusOnTorus::new(&ns, true).unwrap();
            let f = TorusOnTorus::new(&ns, false).unwrap();
            (
                Box::new(move |x| s.invert(&s.eval(x)).unwrap()),
                Box::new(move |x| f.invert(&f.eval(x)).unwrap()),
            )
        };
        let g: usize = ns.iter().product();
        let x = signal(2 * g, 55);
        let e = rel_err(&full(&x), &sel(&x));
        assert!(e < 1e-10, "ns={ns:?}: full vs selective inverse {e:.3e}");
    }
}

#[test]
fn degenerate_finite_signals_are_rejected() {
    let bsp = DnOnDn::new(5, true).unwrap();
    // Zero mean ⇒ F(ρ0) = 0: outside the bootstrap's domain.
    let mut f = signal(10, 3);
    let mean = f.iter().sum::<f64>() / 10.0;
    f.iter_mut().for_each(|v| *v -= mean);
    assert!(matches!(
        bsp.invert(&bsp.eval(&f)),
        Err(rlx_bispectrum::BispectrumError::Singular(_))
    ));
}
