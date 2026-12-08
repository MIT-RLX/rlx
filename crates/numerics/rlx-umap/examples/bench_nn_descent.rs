// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! NN-Descent k-NN graph time and recall against the exact graph.
//!
//! ```text
//! cargo run --release -p rlx-umap --example bench_nn_descent -- [n] [dim] [k]
//! ```

use std::time::Instant;

use rayon::prelude::*;

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn gaussian(seed: u64) -> f32 {
    let u1 = ((splitmix(seed) >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
    let u2 = (splitmix(seed ^ 0xABCD) >> 11) as f64 / (1u64 << 53) as f64;
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

/// `rows` points around 64 centres.
fn mixture(rows: usize, dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * dim);
    for i in 0..rows as u64 {
        let c = splitmix(i) % 64;
        for j in 0..dim as u64 {
            out.push(3.0 * gaussian(c * 7919 + j) + gaussian((i << 20) ^ (j + 1)));
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20_000);
    let dim: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(50);
    let k: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(15);
    let data = mixture(n, dim);
    println!("n={n} dim={dim} k={k}");

    let started = Instant::now();
    let truth: Vec<Vec<u32>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let q = &data[i * dim..(i + 1) * dim];
            let mut s: Vec<(u32, f32)> = data
                .chunks_exact(dim)
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(j, v)| {
                    (
                        j as u32,
                        q.iter().zip(v).map(|(a, b)| (a - b) * (a - b)).sum(),
                    )
                })
                .collect();
            s.select_nth_unstable_by(k - 1, |a, b| a.1.total_cmp(&b.1));
            s.truncate(k);
            s.into_iter().map(|(j, _)| j).collect()
        })
        .collect();
    println!(
        "exact (scalar brute force): {:.3}s",
        started.elapsed().as_secs_f64()
    );

    let started = Instant::now();
    let (idx, _) = rlx_umap::nn_descent::nn_descent(&data, n, dim, k);
    let seconds = started.elapsed().as_secs_f64();
    let found: usize = (0..n)
        .map(|i| {
            idx[i * k..(i + 1) * k]
                .iter()
                .filter(|&&j| truth[i].contains(&(j as u32)))
                .count()
        })
        .sum();
    println!(
        "nn_descent: {seconds:.3}s  recall@{k}={:.4}",
        found as f64 / (n * k) as f64
    );
}
