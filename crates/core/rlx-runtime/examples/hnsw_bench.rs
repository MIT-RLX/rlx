// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! HNSW build time, query throughput and recall@k against brute force.
//!
//! ```text
//! cargo run --release -p rlx-runtime --example hnsw_bench -- [n] [dim] [metric] [spread] [fvecs]
//! ```
//!
//! `metric` is `dot` (default), `cosine` or `l2`. With an `.fvecs`
//! file the first `n` rows are the data and the next 1000 the queries;
//! otherwise both come from a fixed Gaussian mixture of 1024 centres whose
//! spread relative to the unit noise is `spread` (default 1: overlapping
//! clusters, a hard high-intrinsic-dimension set; 3 is easy).
//! `HNSW_QUANTIZE=1`, `HNSW_HALF=1` and `HNSW_EPSILON=<ε>` set those options. Each
//! configuration is built twice: by `insert` and by `Hnsw::build`.

use std::time::Instant;

use rlx_runtime::hnsw::{Hnsw, HnswConfig, Metric};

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

/// `rows` points around 1024 centres, with per-point norm jitter.
fn mixture(rows: usize, dim: usize, spread: f32, salt: u64) -> Vec<f32> {
    let centres = 1024u64;
    let mut out = Vec::with_capacity(rows * dim);
    for i in 0..rows as u64 {
        let c = splitmix(i ^ salt) % centres;
        let scale = 0.5 + (splitmix(i ^ salt ^ 7) >> 11) as f32 / (1u64 << 53) as f32;
        for j in 0..dim as u64 {
            let centre = spread * gaussian(c * 7919 + j);
            out.push(scale * (centre + gaussian((i << 20) ^ (j + 1) ^ salt)));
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

fn score(metric: Metric, q: &[f32], v: &[f32]) -> f32 {
    let dot: f32 = q.iter().zip(v).map(|(a, b)| a * b).sum();
    match metric {
        Metric::L2 => -q.iter().zip(v).map(|(a, b)| (a - b) * (a - b)).sum::<f32>(),
        Metric::Cosine => {
            let nq = q.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nv = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            dot / (nq * nv).max(1e-12)
        }
        _ => dot,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20_000);
    let dim_arg: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let metric_name = args.get(3).map(String::as_str).unwrap_or("dot");
    let metric = match metric_name {
        "cosine" => Metric::Cosine,
        "l2" => Metric::L2,
        "dot" => Metric::Dot,
        other => panic!("unknown metric {other}"),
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
    let k = 10;
    println!("n={n} dim={dim} metric={metric_name} spread={spread} queries={n_queries} k={k}");

    let truth: Vec<Vec<u32>> = queries
        .chunks_exact(dim)
        .map(|q| {
            let mut s: Vec<(u32, f32)> = data
                .chunks_exact(dim)
                .enumerate()
                .map(|(i, v)| (i as u32, score(metric, q, v)))
                .collect();
            s.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            s.truncate(k);
            s.into_iter().map(|(i, _)| i).collect()
        })
        .collect();

    let cfg = HnswConfig {
        metric,
        quantize: std::env::var("HNSW_QUANTIZE").is_ok_and(|v| v == "1"),
        half_storage: std::env::var("HNSW_HALF").is_ok_and(|v| v == "1"),
        epsilon: std::env::var("HNSW_EPSILON")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        ..HnswConfig::default()
    };
    let started = Instant::now();
    let mut h = Hnsw::new(dim, cfg);
    for v in data.chunks_exact(dim) {
        h.insert(v);
    }
    let insert_seconds = started.elapsed().as_secs_f64();
    println!("insert build: {insert_seconds:.3}s");
    report(&h, &queries, dim, k, &truth);
    bulk(&data, dim, cfg, &queries, k, &truth);
}

fn report(h: &Hnsw, queries: &[f32], dim: usize, k: usize, truth: &[Vec<u32>]) {
    for ef in [16usize, 32, 64, 128, 256] {
        let started = Instant::now();
        let mut found = 0usize;
        for (q, want) in queries.chunks_exact(dim).zip(truth) {
            let got = h.search(q, k, ef);
            found += got.iter().filter(|(id, _)| want.contains(id)).count();
        }
        let seconds = started.elapsed().as_secs_f64();
        println!(
            "  ef={ef:<4} recall@{k}={:.4}  qps={:.0}",
            found as f64 / (truth.len() * k) as f64,
            truth.len() as f64 / seconds
        );
    }
}

fn bulk(data: &[f32], dim: usize, cfg: HnswConfig, queries: &[f32], k: usize, truth: &[Vec<u32>]) {
    let started = Instant::now();
    let h = Hnsw::build(dim, cfg, data);
    println!("bulk build: {:.3}s", started.elapsed().as_secs_f64());
    report(&h, queries, dim, k, truth);
}
