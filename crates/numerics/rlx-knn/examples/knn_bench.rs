// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exact k-NN, NN-Descent and graph search: time and recall against the
//! exact answer.
//!
//! ```text
//! cargo run --release -p rlx-knn --example knn_bench -- [n] [dim] [metric] [spread] [fvecs]
//! ```
//!
//! `metric` is `euclidean` (default), `cosine` or `ip`. With an `.fvecs`
//! file (SIFT/GIST format) the first `n` rows are the data and the next 1000
//! the queries; otherwise both come from a Gaussian mixture of 1024 centres
//! with relative spread `spread` (default 1: overlapping, hard).
//!
//! `KNN_BENCH_DUMP=<prefix>` writes the data (`<prefix>.f32`) and its exact
//! 15-NN graph (`<prefix>.truth.u32`) for comparison with other libraries.

use std::time::Instant;

use rlx_knn::graph::KnnGraph;
use rlx_knn::{
    IndexParams, Metric, NnDescentParams, Order, SearchIndex, exact_knn, exact_knn_gemm,
    nn_descent_with_stats,
};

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

fn mixture(rows: usize, dim: usize, spread: f32, salt: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * dim);
    for i in 0..rows as u64 {
        let c = splitmix(i ^ salt) % 1024;
        let scale = 0.5 + (splitmix(i ^ salt ^ 7) >> 11) as f32 / (1u64 << 53) as f32;
        for j in 0..dim as u64 {
            out.push(
                scale * (spread * gaussian(c * 7919 + j) + gaussian((i << 20) ^ (j + 1) ^ salt)),
            );
        }
    }
    out
}

fn read_fvecs(path: &str, rows: usize) -> (Vec<f32>, usize) {
    let bytes = std::fs::read(path).expect("read fvecs");
    let dim = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let stride = 4 + 4 * dim;
    let rows = rows.min(bytes.len() / stride);
    let mut out = Vec::with_capacity(rows * dim);
    for r in 0..rows {
        let row = &bytes[r * stride + 4..(r + 1) * stride];
        out.extend(
            row.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b)),
        );
    }
    (out, dim)
}

/// The previous CPU path: full `[n, n]` matrix, then a top-k per row.
fn pairwise_then_topk(data: &[f32], dim: usize, k: usize) -> Vec<u32> {
    use rayon::prelude::*;
    let n = data.len() / dim;
    let mut pw = vec![0f32; n * n];
    pw.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
        let xi = &data[i * dim..(i + 1) * dim];
        for (j, v) in row.iter_mut().enumerate() {
            *v = xi
                .iter()
                .zip(&data[j * dim..(j + 1) * dim])
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>();
        }
    });
    pw.par_chunks(n)
        .enumerate()
        .flat_map_iter(|(i, row)| {
            let mut idx: Vec<u32> = (0..n as u32).filter(|&j| j as usize != i).collect();
            idx.select_nth_unstable_by(k - 1, |&a, &b| row[a as usize].total_cmp(&row[b as usize]));
            idx.truncate(k);
            idx
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let dim_arg: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let metric = match args.get(3).map(String::as_str).unwrap_or("euclidean") {
        "cosine" => Metric::Cosine,
        "ip" => Metric::InnerProduct,
        _ => Metric::Euclidean,
    };
    let spread: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let n_queries = 1000;
    let (data, queries, dim) = match args.get(5) {
        Some(path) => {
            let (all, dim) = read_fvecs(path, n + n_queries);
            let split = (all.len() / dim - n_queries) * dim;
            (all[..split].to_vec(), all[split..].to_vec(), dim)
        }
        None => (
            mixture(n, dim_arg, spread, 1),
            mixture(n_queries, dim_arg, spread, 2),
            dim_arg,
        ),
    };
    let n = data.len() / dim;
    println!(
        "n={n} dim={dim} metric={metric:?} spread={spread} threads={}",
        rayon::current_num_threads()
    );

    // Exact self-graph: fused tiled kernel vs. matrix + top-k (small n only).
    let k = 15;
    let started = Instant::now();
    let truth = exact_knn(&data, &data, dim, k, metric, true);
    println!(
        "exact k-NN graph (fused tiled): {:.3}s",
        started.elapsed().as_secs_f64()
    );
    let started = Instant::now();
    let blas = exact_knn_gemm(&data, &data, dim, k, metric, true, &|a, b, c, m, kk, n| {
        rlx_cpu::blas::sgemm_bt(a, b, c, m, kk, n, 1.0)
    });
    println!(
        "exact k-NN graph (GEMM on {}, exact rescoring): {:.3}s  identical={}",
        rlx_cpu::blas::linked_blas().unwrap_or("no BLAS"),
        started.elapsed().as_secs_f64(),
        blas == truth
    );
    if let Ok(prefix) = std::env::var("KNN_BENCH_DUMP") {
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(format!("{prefix}.f32"), bytes).expect("write data");
        let bytes: Vec<u8> = truth.indices.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(format!("{prefix}.truth.u32"), bytes).expect("write truth");
    }
    if n <= 30_000 && metric == Metric::Euclidean {
        let started = Instant::now();
        let reference = pairwise_then_topk(&data, dim, k);
        let seconds = started.elapsed().as_secs_f64();
        let agree = KnnGraph {
            n,
            k,
            indices: reference,
            distances: vec![0.0; n * k],
        }
        .recall_against(&truth);
        println!(
            "  pairwise matrix ({} MB) + top-k: {seconds:.3}s  agreement={agree:.5}",
            n * n * 4 / (1 << 20)
        );
    }

    // NN-Descent.
    let started = Instant::now();
    let (graph, stats) = nn_descent_with_stats(&data, dim, metric, &NnDescentParams::new(k));
    println!(
        "nn_descent k={k}: {:.3}s  recall@{k}={:.4}  (forest {:.3}s, init {:.3}s, {} iterations)",
        started.elapsed().as_secs_f64(),
        graph.recall_against(&truth),
        stats.forest_seconds,
        stats.init_seconds,
        stats.iteration_seconds.len()
    );

    // Search.
    let k = 10;
    let truth = exact_knn(&data, &queries, dim, k, metric, false);
    for (order, quantize) in [
        (Order::Tree, false),
        (Order::Rcm, false),
        (Order::Tree, true),
    ] {
        let started = Instant::now();
        let index = SearchIndex::build(
            &data,
            dim,
            metric,
            &IndexParams {
                order,
                quantize,
                ..IndexParams::default()
            },
        );
        println!(
            "index {order:?}{}: build {:.3}s, {} edges",
            if quantize { " sq8" } else { "" },
            started.elapsed().as_secs_f64(),
            index.graph().num_edges()
        );
        let mut ws = rlx_knn::Workspace::default();
        for (ef, eps) in [
            (10, 0.0),
            (16, 0.0),
            (32, 0.0),
            (64, 0.0),
            (10, 0.1),
            (10, 0.2),
        ] {
            let started = Instant::now();
            let rows: Vec<Vec<(u32, f32)>> = queries
                .chunks_exact(dim)
                .map(|q| index.search(q, k, ef, eps, &mut ws))
                .collect();
            let seconds = started.elapsed().as_secs_f64();
            let mut g = KnnGraph {
                n: rows.len(),
                k,
                indices: vec![u32::MAX; rows.len() * k],
                distances: vec![0.0; rows.len() * k],
            };
            for (i, r) in rows.iter().enumerate() {
                for (s, &(j, _)) in r.iter().enumerate() {
                    g.indices[i * k + s] = j;
                }
            }
            println!(
                "  ef={ef:<3} eps={eps:<4} recall@{k}={:.4}  qps(1 thread)={:.0}",
                g.recall_against(&truth),
                rows.len() as f64 / seconds
            );
        }
    }
}
