// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sharded activation arenas vs CPU.
//!
//! Arenas larger than `maxStorageBufferRange` (4 GiB on RADV) are striped
//! across shard buffers, and each dispatch binds one shard. Operands in other
//! shards are staged into it before the dispatch, but an output outside the
//! bound shard used to be written to the staging window and never copied
//! back: a GPU SIFT octave at 6400x4800 (8 GiB arena) returned garbage.
//! `RLX_VULKAN_MAX_RANGE_MIB` caps the range so small graphs shard; this file
//! is its own test binary because the cap must be set before the device
//! initializes.

use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, Shape};
use rlx_vulkan::backend::VulkanExecutable;

mod common;

const N: usize = 800;
const M: usize = 600;

/// Twelve live products of the input (each ~1.9 MB) summed at the end, so
/// that operands and outputs land in different 24 MiB shards.
fn build() -> Graph {
    let s = Shape::new(&[N, M], DType::F32);
    let mut g = Graph::new("sharded_chain");
    let x = g.input("x", s);
    let mut keep = Vec::new();
    let mut y = x;
    for _ in 0..12 {
        y = g.mul(y, x);
        y = g.add(y, x);
        keep.push(y);
    }
    let mut acc = keep[0];
    for k in &keep[1..] {
        acc = g.add(acc, *k);
    }
    g.set_outputs(vec![acc]);
    g
}

#[test]
fn sharded_arena_matches_cpu() {
    // SAFETY: set before any other thread or the Vulkan device exists.
    unsafe {
        std::env::set_var("RLX_VULKAN_MAX_RANGE_MIB", "24");
        std::env::set_var("RLX_VULKAN_SHARD_STAGE_MIB", "8");
    }
    if rlx_ir::env::skip_unless_device("vulkan", true, rlx_vulkan::is_available()) {
        return;
    }
    let _gpu = common::serialize_gpu();
    let x: Vec<f32> = (0..N * M)
        .map(|i| ((i * 2654435761) % 2001) as f32 / 4000.0)
        .collect();
    let inputs: Vec<(&str, &[f32])> = vec![("x", &x)];
    let want = {
        use rlx::prelude::*;
        Session::new(Device::Cpu)
            .compile(build())
            .run(&inputs)
            .remove(0)
    };
    let got = VulkanExecutable::compile(build()).run(&inputs).remove(0);
    assert_eq!(want.len(), got.len());
    let worst = want
        .iter()
        .zip(&got)
        .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
        .fold(0f32, f32::max);
    assert!(worst < 1e-4, "sharded arena: worst relative error {worst}");
}
