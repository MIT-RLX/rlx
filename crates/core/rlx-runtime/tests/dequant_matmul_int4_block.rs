// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Op::DequantMatMul` with `QuantScheme::Int4Block` on every available
//! backend, against `x · (q · scale)` in f64. The contract (rlx-ir `quant.rs`):
//! `[K, N]` code stream packed two per byte, low nibble first, each nibble a
//! signed two's-complement code in `[-8, 7]`, one scale per `block_size` rows
//! of K, zero-point input unused.
//!
//! Backends used to split on the nibble domain (CUDA/ROCm/wgpu signed, CPU/
//! Metal/CoreML/MLX unsigned `[0, 15]`), so codes `-8..=-1` decoded as
//! `8..=15` on half of them (issue #25). Every code appears at both nibble
//! positions here, the zero-point is filled with a nonzero value it must
//! ignore, and the shapes cover decode (`m = 1`), the multi-row path, a
//! partial last block and an odd `k · n` (dangling low nibble).

use rlx_ir::quant::QuantScheme;
use rlx_ir::*;
use rlx_runtime::{Device, Session};

mod common;

struct Case {
    packed: Vec<u8>,
    scales: Vec<f32>,
    /// Signed code per `[k, n]` element.
    codes: Vec<i8>,
}

fn case(k: usize, n: usize, block: usize) -> Case {
    // Walk all 16 codes with a stride coprime to 16 and to 2, so each code
    // lands at both even (low nibble) and odd (high nibble) element indices.
    let codes: Vec<i8> = (0..k * n)
        .map(|e| ((e * 7 + e / 16) % 16) as i8 - 8)
        .collect();
    let mut packed = vec![0u8; (k * n).div_ceil(2)];
    for (e, &q) in codes.iter().enumerate() {
        packed[e / 2] |= ((q as u8) & 0x0f) << ((e & 1) * 4);
    }
    // Scales away from powers of two, so a dropped or misplaced scale shows.
    let scales = (0..k.div_ceil(block) * n)
        .map(|t| 0.013 * (1.0 + ((t * 5) % 11) as f32))
        .collect();
    Case {
        packed,
        scales,
        codes,
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn run_case(device: Device, m: usize, k: usize, n: usize, block: usize) {
    let c = case(k, n, block);
    let nb = k.div_ceil(block);
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i * 37 % 101) as f32) * 0.02 - 1.0)
        .collect();
    // Must be ignored: `Int4Block` is symmetric.
    let zp = vec![3.0f32; nb * n];

    let scheme = QuantScheme::Int4Block {
        block_size: block as u32,
    };
    let mut g = Graph::new("int4_block");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let w = g.param("w", Shape::new(&[c.packed.len()], DType::U8));
    let s = g.param("scale", Shape::new(&[nb, n], DType::F32));
    let z = g.param("zp", Shape::new(&[nb, n], DType::F32));
    let y = g.add_node(
        Op::DequantMatMul { scheme },
        vec![x_in, w, s, z],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = Session::new(device).compile(g);
    exe.set_param_typed("w", &c.packed, DType::U8);
    exe.set_param_typed("scale", &f32_bytes(&c.scales), DType::F32);
    exe.set_param_typed("zp", &f32_bytes(&zp), DType::F32);
    let got = exe.run(&[("x", &x)]).pop().unwrap();
    assert_eq!(got.len(), m * n);

    // ANE computes in f16.
    let tol = if device == Device::Ane { 2e-2 } else { 1e-5 };
    let mut max_rel = 0f64;
    for r in 0..m {
        for col in 0..n {
            let term = |p: usize| {
                x[r * k + p] as f64
                    * c.codes[p * n + col] as f64
                    * c.scales[(p / block) * n + col] as f64
            };
            let want: f64 = (0..k).map(term).sum();
            let mag: f64 = (0..k).map(|p| term(p).abs()).sum();
            let v = got[r * n + col] as f64;
            let rel = (v - want).abs() / mag.max(1e-6);
            max_rel = max_rel.max(rel);
            assert!(
                rel < tol,
                "{device:?} int4/{block} m={m} k={k} n={n} [{r}, {col}]: {v} vs {want} (rel {rel:.2e})"
            );
        }
    }
    eprintln!("{device:?} int4/{block} m={m} k={k} n={n} max_rel={max_rel:.2e}");
}

const DEVICES: &[Device] = &[
    Device::Cpu,
    Device::Metal,
    Device::Mlx,
    Device::Ane,
    Device::Gpu,
    Device::Vulkan,
    Device::Cuda,
    Device::Rocm,
];

#[test]
fn int4_block_dequant_matmul_matches_signed_reference_on_every_backend() {
    let _gpu = common::serialize_gpu();
    for &device in DEVICES {
        if common::skip_unless(device) {
            continue;
        }
        for (m, k, n, block) in [
            (1, 32, 4, 32),
            (1, 33, 5, 32),
            (1, 256, 37, 64),
            (2, 64, 8, 32),
            (4, 96, 9, 16),
            (17, 128, 64, 32),
        ] {
            run_case(device, m, k, n, block);
        }
    }
}
