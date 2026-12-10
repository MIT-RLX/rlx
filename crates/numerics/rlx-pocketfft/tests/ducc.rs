// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bit-exact parity of [`rlx_pocketfft::ducc`] against `scipy.fft` of SciPy 1.18.1 (ducc0)
//! on macOS arm64 (`tests/vectors/scipy118_ducc.txt` from `tools/gen_vectors_ducc.py`).
//! Every output is compared through an FNV-1a hash of its IEEE-754 bits.
#![cfg(all(target_os = "macos", target_arch = "aarch64", feature = "libm"))]

use rlx_pocketfft::{ducc, Norm, C64};

const VECTORS: &str = include_str!("vectors/scipy118_ducc.txt");

fn lcg(n: usize, seed: u64) -> Vec<f64> {
    (0..n as u64).map(|k| ((k.wrapping_mul(2654435761).wrapping_add(seed)) % (1u64 << 32)) as f64 / 4294967296.0 - 0.5).collect()
}
fn flat(v: &[C64]) -> Vec<f64> {
    v.iter().flat_map(|c| [c[0], c[1]]).collect()
}
fn fnv(v: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
    h
}

#[test]
fn matches_scipy_1_18_bit_for_bit() {
    let (mut n_ok, mut fails) = (0usize, Vec::new());
    let mut last_rfft: Vec<C64> = Vec::new();
    for line in VECTORS.lines() {
        let t: Vec<&str> = line.split(' ').collect();
        let n: usize = t[1].parse().unwrap();
        let norm = match t[2] {
            "backward" => Norm::Backward,
            "ortho" => Norm::Ortho,
            _ => Norm::Forward,
        };
        let z: Vec<C64> = lcg(2 * n, 7 * n as u64).chunks(2).map(|c| [c[0], c[1]]).collect();
        let got = match t[0] {
            "rfft" => {
                last_rfft = ducc::rfft(&lcg(n, n as u64), None, norm);
                flat(&last_rfft)
            }
            "irfft" => ducc::irfft(&last_rfft, Some(n), norm),
            "fft" => flat(&ducc::fft(&z, None, norm)),
            "ifft" => flat(&ducc::ifft(&z, None, norm)),
            o => panic!("op {o}"),
        };
        let (h, len) = (u64::from_str_radix(t[3], 16).unwrap(), t[4].parse::<usize>().unwrap());
        if got.len() == len && fnv(&got) == h {
            n_ok += 1;
        } else {
            fails.push(format!("{} n={n} {}", t[0], t[2]));
        }
    }
    assert!(fails.is_empty(), "{} of {} differ: {}", fails.len(), fails.len() + n_ok, fails.join(", "));
    assert!(n_ok > 5000, "only {n_ok} cases ran");
}
