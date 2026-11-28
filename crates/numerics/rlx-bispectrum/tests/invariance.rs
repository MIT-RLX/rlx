// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exact invariance under every element of each group action (host f64),
//! plus a check that the invariant is not trivially constant.

mod common;

use common::{rel_err, signal};
use rlx_bispectrum::{Bispectrum, CnOnCn, DnOnDn, OctaOnOcta, So2OnDisk, TorusOnTorus};

fn shift_torus(f: &[f64], ns: &[usize], s: &[usize]) -> Vec<f64> {
    let g: usize = ns.iter().product();
    let mut out = vec![0.0; g];
    for (flat, &v) in f.iter().enumerate() {
        let mut rem = flat;
        let mut k = vec![0; ns.len()];
        for i in (0..ns.len()).rev() {
            k[i] = rem % ns[i];
            rem /= ns[i];
        }
        let dst = k
            .iter()
            .zip(s)
            .zip(ns)
            .fold(0, |acc, ((&ki, &si), &n)| acc * n + (ki + si) % n);
        out[dst] = v;
    }
    out
}

#[test]
fn cyclic_and_torus_shift_invariance() {
    for (ns, sel) in [
        (vec![9], true),
        (vec![8], false),
        (vec![4, 6], true),
        (vec![2, 3, 4], true),
        (vec![3, 4], false),
    ] {
        let bsp: Box<dyn Bispectrum> = if ns.len() == 1 {
            Box::new(CnOnCn::new(ns[0], sel).unwrap())
        } else {
            Box::new(TorusOnTorus::new(&ns, sel).unwrap())
        };
        let f = signal(bsp.input_len(), 7);
        let base = bsp.eval(&f);
        // A different signal must give a different invariant.
        assert!(rel_err(&bsp.eval(&signal(bsp.input_len(), 8)), &base) > 1e-3);
        let shifts: Vec<Vec<usize>> = match ns.len() {
            1 => (0..ns[0]).map(|s| vec![s]).collect(),
            _ => vec![vec![1; ns.len()], ns.iter().map(|n| n - 1).collect(), {
                let mut v = vec![0; ns.len()];
                v[0] = 1;
                v
            }],
        };
        for s in shifts {
            let e = rel_err(&bsp.eval(&shift_torus(&f, &ns, &s)), &base);
            assert!(e < 1e-12, "ns={ns:?} shift {s:?}: {e:.3e}");
        }
    }
}

#[test]
fn dihedral_and_octahedral_translation_invariance() {
    let modules: Vec<(
        &str,
        Box<dyn Fn() -> (Box<dyn Bispectrum>, rlx_bispectrum::FiniteGroup)>,
    )> = vec![
        (
            "D3",
            Box::new(|| {
                let b = DnOnDn::new(3, true).unwrap();
                let g = b.group().clone();
                (Box::new(b) as Box<dyn Bispectrum>, g)
            }),
        ),
        (
            "D6",
            Box::new(|| {
                let b = DnOnDn::new(6, true).unwrap();
                let g = b.group().clone();
                (Box::new(b) as Box<dyn Bispectrum>, g)
            }),
        ),
        (
            "D7",
            Box::new(|| {
                let b = DnOnDn::new(7, true).unwrap();
                let g = b.group().clone();
                (Box::new(b) as Box<dyn Bispectrum>, g)
            }),
        ),
        (
            "O",
            Box::new(|| {
                let b = OctaOnOcta::new(true).unwrap();
                let g = b.group().clone();
                (Box::new(b) as Box<dyn Bispectrum>, g)
            }),
        ),
    ];
    for (name, make) in modules {
        let (bsp, group) = make();
        let f = signal(group.order(), 11);
        let base = bsp.eval(&f);
        assert!(rel_err(&bsp.eval(&signal(group.order(), 12)), &base) > 1e-3);
        for h in 0..group.order() {
            let e = rel_err(&bsp.eval(&group.translate(&f, h)), &base);
            assert!(e < 1e-12, "{name}: element {h}: {e:.3e}");
        }
    }
}

#[test]
fn disk_quarter_turn_invariance() {
    // A quarter turn permutes the centered pixel grid and maps each disk
    // harmonic onto a phase of itself, so least-squares analysis commutes
    // with it exactly — for any image, band-limited or not.
    for (l, sel) in [(8, true), (15, true), (16, true), (8, false), (11, false)] {
        let bsp = So2OnDisk::new(l, None, sel).unwrap();
        let f = signal(l * l, 3);
        let base = bsp.eval(&f);
        let mut img = f.clone();
        for turn in 1..4 {
            let mut rot = vec![0.0; l * l];
            for iy in 0..l {
                for ix in 0..l {
                    rot[iy * l + ix] = img[ix * l + (l - 1 - iy)];
                }
            }
            img = rot;
            let e = rel_err(&bsp.eval(&img), &base);
            assert!(e < 1e-10, "L={l} selective={sel} turn {turn}: {e:.3e}");
        }
        // A mirror image is a different orbit (generically).
        let mut mirror = vec![0.0; l * l];
        for iy in 0..l {
            for ix in 0..l {
                mirror[iy * l + ix] = f[iy * l + (l - 1 - ix)];
            }
        }
        assert!(rel_err(&bsp.eval(&mirror), &base) > 1e-3, "L={l}: mirror");
    }
}

#[test]
fn full_sets_contain_the_selective_coefficients() {
    use rlx_bispectrum::{DiskCoefficient, FiniteGroupBispectrum};
    // Finite groups: the selective pairs are a subset of all pairs, so the
    // matching output blocks must be identical.
    let check = |name: &str, sel: &FiniteGroupBispectrum, full: &FiniteGroupBispectrum| {
        let f = signal(sel.group().order(), 21);
        let (bs, bf) = (sel.eval(&f), full.eval(&f));
        let dim = |i: usize| sel.group().irreps()[i].dim;
        let block = |pairs: &[(usize, usize)], beta: &[f64], want: (usize, usize)| -> Vec<f64> {
            let mut off = 0;
            for &(i, j) in pairs {
                let len = (dim(i) * dim(j)).pow(2);
                if (i, j) == want {
                    return beta[off..off + len].to_vec();
                }
                off += len;
            }
            panic!("{name}: pair {want:?} missing");
        };
        for &p in sel.pairs() {
            let e = rel_err(&block(full.pairs(), &bf, p), &block(sel.pairs(), &bs, p));
            assert!(e < 1e-12, "{name} pair {p:?}: {e:.3e}");
        }
    };
    check(
        "D7",
        &DnOnDn::new(7, true).unwrap(),
        &DnOnDn::new(7, false).unwrap(),
    );
    check(
        "D8",
        &DnOnDn::new(8, true).unwrap(),
        &DnOnDn::new(8, false).unwrap(),
    );
    check(
        "O",
        &OctaOnOcta::new(true).unwrap(),
        &OctaOnOcta::new(false).unwrap(),
    );

    // Disk: every selective coefficient is a full-set triple.
    let (sel, full) = (
        So2OnDisk::new(10, None, true).unwrap(),
        So2OnDisk::new(10, None, false).unwrap(),
    );
    let f = signal(100, 4);
    let (bs, bf) = (sel.eval(&f), full.eval(&f));
    let (ms, mf) = (sel.output_size(), full.output_size());
    let pos: std::collections::HashMap<_, _> = full
        .index_map()
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i))
        .collect();
    let triple = |a: (usize, usize), b: (usize, usize), k3: usize| {
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        DiskCoefficient::Triple {
            n1: a.0,
            k1: a.1,
            n2: b.0,
            k2: b.1,
            k3,
        }
    };
    for (i, c) in sel.index_map().iter().enumerate() {
        let t = match *c {
            DiskCoefficient::Radial { k } => triple((0, 1), (0, 1), k),
            DiskCoefficient::Chain { n, k } => triple((1, 1), (n, 1), k),
            t => t,
        };
        let j = pos[&t];
        for (u, v) in [(bs[i], bf[j]), (bs[ms + i], bf[mf + j])] {
            assert!(
                (u - v).abs() <= 1e-12 * u.abs().max(1e-12),
                "disk {c:?}: {u} vs {v}"
            );
        }
    }
}
