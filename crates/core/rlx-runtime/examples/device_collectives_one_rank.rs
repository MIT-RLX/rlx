// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The device collective path (NCCL on CUDA, RCCL on ROCm) on one GPU: a
//! one-rank communicator, then `collective.all_reduce` and
//! `collective.all_gather` graphs on the device. With one rank both return
//! their input, so this checks the binding, the arena offsets and the stream
//! — the parts a single GPU can check (NCCL and RCCL refuse two ranks on one
//! device) — and that the device path, not the host one, ran.
//!
//! ```text
//! cargo run -p rlx-runtime --release --features nccl --example device_collectives_one_rank
//! cargo run -p rlx-runtime --release --features rccl --example device_collectives_one_rank
//! ```

#[cfg(not(any(feature = "nccl", feature = "rccl")))]
fn main() {
    eprintln!("build with --features nccl or rccl");
}

#[cfg(any(feature = "nccl", feature = "rccl"))]
fn main() {
    use rlx_ir::{DType, Graph, GraphExt, Op, Shape};
    use rlx_runtime::{Device, Session};

    let gid: u64 = 0x7e57;
    let (device, calls): (Device, fn() -> u64) = {
        #[cfg(feature = "nccl")]
        {
            rlx_cuda::distributed::init_with_bootstrap(gid, 0, 1, |m| Ok(m.unwrap()))
                .expect("one-rank NCCL communicator");
            (Device::Cuda, rlx_cuda::distributed::calls)
        }
        #[cfg(all(feature = "rccl", not(feature = "nccl")))]
        {
            rlx_rocm::rccl::init_with_bootstrap(gid, 0, 1, |m| Ok(m.unwrap()))
                .expect("one-rank RCCL communicator");
            (Device::Rocm, rlx_rocm::rccl::calls)
        }
    };
    let n = 3001usize;
    let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01).sin()).collect();
    for (name, attrs) in [
        ("collective.all_reduce", {
            let mut a = gid.to_le_bytes().to_vec();
            a.push(0); // sum
            a
        }),
        ("collective.all_gather", {
            let mut a = gid.to_le_bytes().to_vec();
            a.extend_from_slice(&1u32.to_le_bytes()); // world
            a
        }),
    ] {
        let mut g = Graph::new("dc");
        let inp = g.input("x", Shape::new(&[n], DType::F32));
        // work on the device before and after, so the offsets are not 0
        let a = g.add(inp, inp); // 2x
        let c = g.add_node(
            Op::Custom {
                name: name.into(),
                num_inputs: 1,
                attrs,
            },
            vec![a],
            Shape::new(&[n], DType::F32),
        );
        let y = g.sub(c, inp); // 2x - x
        g.set_outputs(vec![y]);
        let before = calls();
        let out = Session::new(device)
            .compile(g)
            .run(&[("x", x.as_slice())])
            .remove(0);
        let worst = out
            .iter()
            .zip(&x)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let ran = calls() - before;
        println!("{name}: max |Δ| = {worst:.3e}, device collective calls {ran}");
        assert!(worst < 1e-6, "{name}: wrong values");
        assert!(ran >= 1, "{name}: the host path ran, not the device one");
    }
    println!("ok");
}
