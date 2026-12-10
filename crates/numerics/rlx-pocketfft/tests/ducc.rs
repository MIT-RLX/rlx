// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bit-exact parity of [`rlx_pocketfft::ducc`] against `scipy.fft` of SciPy 1.18.1 (ducc0)
//! on macOS arm64 (`tests/vectors/scipy118_ducc.txt` from `tools/gen_vectors_ducc.py`).
//! Every output is compared through an FNV-1a hash of its IEEE-754 bits.
//!
//! The Linux x86-64 wheel's outputs (`vectors/linux-x86_64/`, generated on msi) are checked
//! on every host: that build is SSE2 (no FMA, no AVX), glibc `sincos` and x87 `long double`,
//! all of which `Options { contraction: None, twiddles: Linux }` reproduces in pure Rust.

use rlx_pocketfft::{C64, Contraction, Norm, Options, Twiddles, ducc};

#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "libm"))]
const VECTORS: &str = include_str!("vectors/scipy118_ducc.txt");
const LINUX: &str = include_str!("vectors/linux-x86_64/scipy118_ducc.txt");

fn lcg(n: usize, seed: u64) -> Vec<f64> {
    (0..n as u64)
        .map(|k| {
            ((k.wrapping_mul(2654435761).wrapping_add(seed)) % (1u64 << 32)) as f64 / 4294967296.0
                - 0.5
        })
        .collect()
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

#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "libm"))]
#[test]
fn matches_scipy_1_18_bit_for_bit() {
    check(VECTORS, Options::default());
}

#[test]
fn matches_scipy_1_18_linux_x86_64_bit_for_bit() {
    check(
        LINUX,
        Options {
            contraction: Contraction::None,
            twiddles: Twiddles::Linux,
        },
    );
}

fn check(vectors: &str, opt: Options) {
    let (mut n_ok, mut fails) = (0usize, Vec::new());
    let mut last_rfft: Vec<C64> = Vec::new();
    for line in vectors.lines() {
        let t: Vec<&str> = line.split(' ').collect();
        let n: usize = t[1].parse().unwrap();
        let norm = match t[2] {
            "backward" => Norm::Backward,
            "ortho" => Norm::Ortho,
            _ => Norm::Forward,
        };
        let z: Vec<C64> = lcg(2 * n, 7 * n as u64)
            .chunks(2)
            .map(|c| [c[0], c[1]])
            .collect();
        let got = match t[0] {
            "rfft" => {
                last_rfft = ducc::rfft_with(&lcg(n, n as u64), None, norm, opt);
                flat(&last_rfft)
            }
            "irfft" => ducc::irfft_with(&last_rfft, Some(n), norm, opt),
            "fft" => flat(&ducc::fft_with(&z, None, norm, opt)),
            "ifft" => flat(&ducc::ifft_with(&z, None, norm, opt)),
            o => panic!("op {o}"),
        };
        let (h, len) = (
            u64::from_str_radix(t[3], 16).unwrap(),
            t[4].parse::<usize>().unwrap(),
        );
        if got.len() == len && fnv(&got) == h {
            n_ok += 1;
        } else {
            fails.push(format!("{} n={n} {}", t[0], t[2]));
        }
    }
    assert!(
        fails.is_empty(),
        "{} of {} differ: {}",
        fails.len(),
        fails.len() + n_ok,
        fails.join(", ")
    );
    assert!(n_ok > 5000, "only {n_ok} cases ran");
}
