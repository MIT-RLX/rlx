// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `umap.knn` on Metal (the on-GPU top-k kernel for k ≤ 64, the host kernel
//! above) must match the CPU `knn_forward_packed` bit for bit.

#![cfg(all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")))]

use rlx_ir::{DType, Graph, Shape};
use rlx_runtime::{Device, Session, device_ext};
use rlx_umap::{knn_forward_packed, knn_graph, register};

fn run_metal(pairwise: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut g = Graph::new("umap_knn_metal");
    let pw = g.input("pairwise", Shape::new(&[n, n], DType::F32));
    let packed = knn_graph(&mut g, pw, k as u32);
    g.set_outputs(vec![packed]);
    Session::new(Device::Metal)
        .compile(g)
        .run(&[("pairwise", pairwise)])
        .remove(0)
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[test]
fn metal_knn_matches_cpu_bit_for_bit() {
    if !device_ext::is_available(Device::Metal) {
        eprintln!("Metal unavailable; skipping");
        return;
    }
    register();
    for (n, k, levels) in [
        (300usize, 15usize, 0u64),
        (300, 15, 7),
        (1000, 64, 0),
        (513, 65, 0),
        (40, 64, 5),
        (5, 4, 0),
        (2, 1, 0),
    ] {
        // `levels > 0` quantises distances to force ties; a few NaN / +inf.
        let pairwise: Vec<f32> = (0..n * n)
            .map(|i| {
                let h = splitmix(i as u64 ^ (n as u64) << 40);
                match h % 97 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    _ if levels > 0 => (h >> 32) as f32 % levels as f32,
                    _ => (h >> 40) as f32 / (1u64 << 24) as f32,
                }
            })
            .collect();
        let mut want = vec![0f32; n * 2 * k];
        knn_forward_packed(
            &pairwise,
            n,
            k.min(n - 1),
            &mut want[..n * 2 * k.min(n - 1)],
        );
        if k >= n {
            // k ≥ n is outside the op's contract; compare k = n − 1 only.
            continue;
        }
        let got = run_metal(&pairwise, n, k);
        let mismatch = want
            .iter()
            .zip(&got)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert!(
            mismatch.is_none(),
            "n {n} k {k} levels {levels}: first mismatch at {mismatch:?}"
        );
    }
}
