// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Trellis codes against the scalar bound on Gaussian data.

use rlx_quantc::Code;
use rlx_quantc::trellis::Trellis;

/// Box–Muller Gaussians.
fn gaussian(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut u = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| ((-2.0 * u().ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos()) as f32)
        .collect()
}

fn rel_mse(a: &[f32], b: &[f32]) -> f64 {
    let e: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    e / a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>()
}

#[test]
fn trellis_beats_the_scalar_bound() {
    let w = gaussian(256 * 64, 7);
    // Lloyd–Max (the best scalar code) on N(0, 1): 0.1175 at 2 bits, 0.03454 at 3.
    for (k, scalar) in [(2u32, 0.1175), (3, 0.03454)] {
        let t = Trellis::new(k);
        let q = t.round_trip(&w).unwrap();
        let e = rel_mse(&w, &q);
        eprintln!(
            "trellis k={k} ({:.3} bpw): relative MSE {e:.4} (scalar bound {scalar})",
            t.bits_per_weight()
        );
        assert!(e < 0.85 * scalar, "k={k}: {e}");
    }
    let q2k: Code = "Q2_K".parse().unwrap();
    eprintln!(
        "Q2_K (2.625 bpw): relative MSE {:.4}",
        rel_mse(&w, &q2k.round_trip(&w).unwrap())
    );
}

#[test]
fn trellis_edges() {
    let t = Trellis::new(2);
    // A zero sequence stays zero; a partial sequence or a bad code is refused.
    assert_eq!(t.round_trip(&[0.0; 256]).unwrap(), vec![0.0; 256]);
    assert!(t.round_trip(&[1.0; 100]).is_err());
    assert!(
        Trellis {
            k: 12,
            l: 12,
            t: 256
        }
        .round_trip(&[1.0; 256])
        .is_err()
    );
    // The 1MAD values are about unit variance over the states.
    let v: Vec<f32> = (0..1u32 << 12).map(Trellis::value).collect();
    let var = v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32;
    assert!((var - 1.0).abs() < 0.05, "variance {var}");
}
