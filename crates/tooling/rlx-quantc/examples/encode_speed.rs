// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Round-trip time and relative MSE of each GGUF code on 16M random weights
//! (2304-wide rows): `cargo run -p rlx-quantc --release --example encode_speed -- Q4_K IQ2_S …`.
use rlx_quantc::Code;
fn main() {
    // Whole 2304-wide rows, a multiple of every block size.
    let n = 16 << 20;
    let n = n / 2304 * 2304 / 256 * 256;
    let mut s = 1u64;
    let w: Vec<f32> = (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / 16777216.0 - 0.5) * 0.05
        })
        .collect();
    for name in std::env::args().skip(1) {
        let c: Code = name.parse().unwrap();
        let t = std::time::Instant::now();
        match c.round_trip(&w) {
            Ok(q) => {
                let e: f64 = w
                    .iter()
                    .zip(&q)
                    .map(|(a, b)| ((a - b) as f64).powi(2))
                    .sum::<f64>()
                    / w.iter().map(|a| (*a as f64).powi(2)).sum::<f64>();
                println!(
                    "{name:8} {:6.2} s / 16M  rel mse {e:.5}  bpw {:.3}",
                    t.elapsed().as_secs_f64(),
                    c.row_bits(2304).map_or(f64::NAN, |b| b as f64 / 2304.0)
                );
            }
            Err(e) => println!("{name:8} error {e:#}"),
        }
    }
}
