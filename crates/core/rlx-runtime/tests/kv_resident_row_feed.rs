// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **The resident-KV row feed must actually accumulate on the device.**
//!
//! `Op::KvAppend` alone does not remove the O(context) decode cost: the concat
//! it replaces copies the cache on-GPU, but the runtime still re-uploads the
//! past KV as a graph input every step, so the cost merely moves. Residency is
//! the other half — `bind_gpu_handle` keeps the cache on the device and
//! `feed_kv_row` folds each new row into it without a host round trip.
//!
//! This is easy to wire up and have silently do nothing: registering a feed and
//! calling it returns `true` whether or not any bytes moved. So the check is
//! behavioural — run twice, feeding a different row each time, and require the
//! resident buffer to show BOTH rows. A no-op feed shows neither.
//!
//! Backends without residency return `false` from `register_kv_row_feed`; the
//! test reports and skips rather than asserting a capability they never claimed
//! (`ExecutableCapabilities::kv_resident`).

use rlx_ir::{DType, Graph, GraphExt, Shape};
use rlx_runtime::{Device, Session};

mod common;

const F: DType = DType::F32;
const ROW: usize = 4;
const CAP: usize = 4;

/// `out = cache * 1.0` — an identity pass whose output shares the cache's
/// layout, so a row of the output can be fed back into the resident input.
fn feed_graph() -> Graph {
    let mut g = Graph::new("kv_feed");
    let cache = g.input("past_k", Shape::new(&[1, CAP, ROW], F));
    let one = g.param("one", Shape::new(&[1, CAP, ROW], F));
    let out = g.mul(cache, one);
    g.set_outputs(vec![out]);
    g
}

fn devices() -> Vec<(&'static str, Device)> {
    [
        ("metal", Device::Metal),
        ("mlx", Device::Mlx),
        ("wgpu", Device::Gpu),
        ("cuda", Device::Cuda),
        ("rocm", Device::Rocm),
        ("vulkan", Device::Vulkan),
    ]
    .into_iter()
    .filter(|(_, d)| rlx_runtime::is_available(*d))
    .collect()
}

#[test]
fn a_registered_row_feed_accumulates_into_the_resident_handle() {
    let _gpu = common::serialize_gpu();
    for (name, dev) in devices() {
        let mut c = Session::new(dev).compile(feed_graph());
        c.set_param("one", &[1.0f32; CAP * ROW]);
        c.finalize_params();

        // Cache starts zeroed and lives on the device.
        let zeros = vec![0.0f32; CAP * ROW];
        if !c.bind_gpu_handle("past_k", &zeros) {
            eprintln!("  {name}: no GPU-resident handles — skipping");
            continue;
        }
        if !c.register_kv_row_feed("past_k", 0) {
            eprintln!("  {name}: no resident KV row feed — skipping");
            continue;
        }

        // Step 1: put a marker in row 0 of the output, fold it into row 1.
        let mut seed = zeros.clone();
        seed[0..ROW].copy_from_slice(&[11.0, 12.0, 13.0, 14.0]);
        c.bind_gpu_handle("past_k", &seed);
        let _ = c.run(&[]);
        c.feed_kv_row(0, 1, ROW);

        // Step 2: a different marker in row 0, folded into row 2. If the feed
        // is a no-op this leaves row 1 empty; if it re-uploads from the host it
        // loses row 1 as well.
        let out = c.run(&[]);
        let after = &out[0];
        let row1 = &after[ROW..2 * ROW];

        assert_eq!(
            row1,
            &[11.0, 12.0, 13.0, 14.0],
            "{name}: row 1 of the resident cache does not hold what \
             `feed_kv_row(0, 1, ..)` folded into it — the feed moved no bytes \
             (got {row1:?})"
        );
        eprintln!("  {name}: row feed accumulated correctly");
    }
}

/// A rewind, a growth or a snapshot reads the cache back: it must come from the
/// device, where the fed rows are, and a rebind of it must go on from there.
#[test]
fn a_fed_handle_reads_back_what_the_device_holds() {
    let _gpu = common::serialize_gpu();
    for (name, dev) in devices() {
        let mut c = Session::new(dev).compile(feed_graph());
        c.set_param("one", &[1.0f32; CAP * ROW]);
        c.finalize_params();
        let mut want = vec![0.0f32; CAP * ROW];
        want[..ROW].copy_from_slice(&[11.0, 12.0, 13.0, 14.0]);
        if !c.bind_gpu_handle("past_k", &want) || !c.register_kv_row_feed("past_k", 0) {
            eprintln!("  {name}: no resident KV row feed — skipping");
            continue;
        }
        let _ = c.run(&[]);
        if !c.feed_kv_row(0, 1, ROW) {
            eprintln!("  {name}: no resident KV row feed — skipping");
            continue;
        }
        want.copy_within(..ROW, ROW);
        let read = c.read_gpu_handle("past_k").expect("a bound handle");
        assert_eq!(read, want, "{name}: the fed handle");

        assert!(c.bind_gpu_handle("past_k", &read), "{name}");
        assert_eq!(c.run(&[])[0], want, "{name}: after a rebind");
        eprintln!("  {name}: reads back and rebinds");
    }
}

/// Keys split into heads leave a step as a transpose, which a backend may hold
/// as a strided view: the fed row is a row of the output's shape, not of the
/// buffer behind it.
#[test]
fn a_transposed_output_feeds_its_own_rows() {
    let _gpu = common::serialize_gpu();
    const HEADS: usize = 2;
    for (name, dev) in devices() {
        // [3 rows, 2 heads, ROW] -> [2 heads, 3 rows, ROW], fed into a cache of
        // CAP rows per head.
        let mut g = Graph::new("kv_feed_heads");
        let cache = g.input("past_k", Shape::new(&[HEADS, CAP, ROW], F));
        let new = g.input("new", Shape::new(&[3, HEADS, ROW], F));
        let rows = g.transpose_(new, vec![1, 0, 2]);
        let one = g.param("one", Shape::new(&[1], F));
        let seen = g.mul(cache, one);
        g.set_outputs(vec![seen, rows]);
        let mut c = Session::new(dev).compile(g);
        c.set_param("one", &[1.0]);
        c.finalize_params();
        let mut want = vec![0.0f32; HEADS * CAP * ROW];
        if !c.bind_gpu_handle("past_k", &want) || !c.register_kv_row_feed("past_k", 1) {
            eprintln!("  {name}: no resident KV row feed — skipping");
            continue;
        }
        let new: Vec<f32> = (0..3 * HEADS * ROW).map(|i| 1.0 + i as f32).collect();
        let _ = c.run_read_outputs(&[("new", &new)], Some(&[0]));
        for h in 0..HEADS {
            // Row 2 of head `h` into row 1 of its cache.
            assert!(c.feed_kv_row(h * 3 + 2, h * CAP + 1, ROW), "{name}");
            let from = (2 * HEADS + h) * ROW;
            want[(h * CAP + 1) * ROW..][..ROW].copy_from_slice(&new[from..from + ROW]);
        }
        let got = c.run_read_outputs(&[("new", &new)], Some(&[0]));
        assert_eq!(got[0], want, "{name}");
        eprintln!("  {name}: heads fed");
    }
}
