// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A bank split into expert groups at different codes computes what each
//! expert's own code gives.

use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_quantc::Code;
use rlx_quantc::moe::{ExpertGroup, group_params, split_bank};
use rlx_runtime::{Device, Session};

fn rand(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

/// `RLX_TEST_DEVICE=metal` (with `--features metal`) runs on Metal.
fn dev() -> Device {
    match rlx_ir::env::var("RLX_TEST_DEVICE").as_deref() {
        Some("metal") => Device::Metal,
        _ => Device::Cpu,
    }
}

#[test]
fn split_bank_matches_per_expert_codes() {
    let (e, k, n, m) = (4usize, 256usize, 32usize, 12usize);
    let q8: Code = "Q8_0".parse().unwrap();
    let bank = rand(e * n * k, 1, 0.2);
    let bytes = q8.encode(&bank).unwrap();
    let mut g = Graph::new("moe");
    let x = g.input("x", Shape::new(&[m, k], DType::F32));
    let idx = g.input("idx", Shape::new(&[m], DType::F32));
    let w = g.param("bank", Shape::new(&[bytes.len()], DType::U8));
    let y = g.add_node(
        Op::DequantGroupedMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![x, w, idx],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let groups = vec![
        ExpertGroup {
            code: "Q4_K".parse().unwrap(),
            experts: vec![0, 2],
        },
        ExpertGroup {
            code: q8,
            experts: vec![1, 3],
        },
    ];
    let split = split_bank(&g, "bank", e, &groups).unwrap();
    let xs = rand(m * k, 2, 1.0);
    let ids: Vec<f32> = (0..m).map(|i| ((i * 7 + 1) % e) as f32).collect();
    let mut c = Session::new(dev()).compile(split);
    for (name, b) in group_params("bank", &bank, n, k, &groups, None).unwrap() {
        c.set_param_typed(&name, &b, DType::U8);
    }
    let got = c.run(&[("x", &xs), ("idx", &ids)]).remove(0);

    // Each expert's weights at its own group's code.
    let slab = n * k;
    let code_of = |ex: usize| {
        groups
            .iter()
            .find(|g| g.experts.contains(&ex))
            .unwrap()
            .code
    };
    let deq: Vec<Vec<f32>> = (0..e)
        .map(|ex| {
            code_of(ex)
                .round_trip(&bank[ex * slab..(ex + 1) * slab])
                .unwrap()
        })
        .collect();
    for i in 0..m {
        let w = &deq[ids[i] as usize];
        for o in 0..n {
            let want: f32 = (0..k).map(|j| xs[i * k + j] * w[o * k + j]).sum();
            let d = (got[i * n + o] - want).abs();
            assert!(
                d <= 1e-3 * want.abs().max(1.0),
                "row {i} out {o}: {} vs {want}",
                got[i * n + o]
            );
        }
    }

    // The unsplit bank still runs (sanity of the graph), and bad groups fail.
    let mut c0 = Session::new(dev()).compile(g.clone());
    c0.set_param_typed("bank", &bytes, DType::U8);
    assert_eq!(c0.run(&[("x", &xs), ("idx", &ids)])[0].len(), m * n);
    let overlap = vec![
        ExpertGroup {
            code: q8,
            experts: vec![0, 1],
        },
        ExpertGroup {
            code: q8,
            experts: vec![1, 2, 3],
        },
    ];
    assert!(split_bank(&g, "bank", e, &overlap).is_err());
}
