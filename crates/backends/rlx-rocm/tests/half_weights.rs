// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! F16 / BF16 weights live in one side buffer that grows as they are set. Each
//! must keep its bits when another one is set, or set again, and the GEMM that
//! reads them must give the f32 answer over every row and batch.

use rlx_ir::{DType, Graph, GraphExt, Shape};
use rlx_rocm::RocmExecutable;
use rlx_rocm::arena::{Arena, HalfDtype, plan_f32_uniform};

const F: DType = DType::F32;

fn device_missing() -> bool {
    rlx_ir::env::skip_unless_device("rocm", true, rlx_rocm::is_available())
}

/// The bits of small integers, exact in both formats.
fn bits(dtype: HalfDtype, v: &[f32]) -> Vec<u16> {
    let one = |v: f32| match dtype {
        HalfDtype::Bf16 => (v.to_bits() >> 16) as u16,
        HalfDtype::F16 if v == 0.0 => 0,
        HalfDtype::F16 => {
            let b = v.to_bits();
            let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
            ((b >> 16) & 0x8000) as u16 | (exp as u16) << 10 | ((b >> 13) & 0x3ff) as u16
        }
    };
    v.iter().map(|&v| one(v)).collect()
}

/// `x @ a` and `x @ b`.
fn graph(dims: &[usize]) -> Graph {
    let mut g = Graph::new("half_weights");
    let x = g.input("x", Shape::new(dims, F));
    let a = g.param("a", Shape::new(&[4, 2], F));
    let b = g.param("b", Shape::new(&[4, 2], F));
    let ya = g.mm(x, a);
    let yb = g.mm(x, b);
    g.set_outputs(vec![ya, yb]);
    g
}

fn product(x: &[f32], w: &[f32]) -> Vec<f32> {
    x.chunks(4)
        .flat_map(|r| (0..2).map(|j| (0..4).map(|i| r[i] * w[i * 2 + j]).sum()))
        .collect()
}

#[test]
fn a_half_weight_keeps_its_bits_when_another_is_set() {
    if device_missing() {
        return;
    }
    let ctx = rlx_rocm::device::rocm_context().unwrap();
    let g = graph(&[3, 4]);
    let mut arena = Arena::from_plan(&ctx, &plan_f32_uniform(&g, 16));
    let ids: Vec<_> = g.nodes().iter().map(|n| n.id).collect();
    let mut held: Vec<(usize, Vec<u16>)> = Vec::new();
    let set = |arena: &mut Arena, held: &mut Vec<(usize, Vec<u16>)>, i: usize, v: Vec<u16>| {
        let off = arena.register_half_param(&ctx, ids[i], i as u32, v.len(), HalfDtype::F16);
        let at = arena.half_buffer.as_ref().unwrap().ptr + (off * 2) as u64;
        unsafe {
            (ctx.runtime.hip_memcpy_htod)(at, v.as_ptr() as *const _, v.len() * 2)
                .ok()
                .unwrap();
        }
        held.retain(|(o, _)| *o != off);
        held.push((off, v));
    };
    set(&mut arena, &mut held, 1, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    set(
        &mut arena,
        &mut held,
        2,
        vec![11, 12, 13, 14, 15, 16, 17, 18],
    );
    let size = arena.half_size;
    set(
        &mut arena,
        &mut held,
        1,
        vec![21, 22, 23, 24, 25, 26, 27, 28],
    );
    assert_eq!(arena.half_size, size, "set again, in its own place");
    let mut host = vec![0u16; arena.half_size];
    arena
        .half_buffer
        .as_ref()
        .unwrap()
        .copy_to_host(&mut host)
        .unwrap();
    for (off, v) in held {
        assert_eq!(host[off..off + v.len()], v, "at {off}");
    }
}

#[test]
fn matmuls_over_half_weights_give_the_f32_answer() {
    if device_missing() {
        return;
    }
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let b = [2.0, -1.0, 4.0, 3.0, -2.0, 1.0, 8.0, 5.0];
    let c = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0];
    for dtype in [HalfDtype::F16, HalfDtype::Bf16] {
        for dims in [&[1, 4][..], &[3, 4], &[2, 3, 4]] {
            let n: usize = dims.iter().product();
            let x: Vec<f32> = (0..n).map(|i| (i % 7) as f32 - 2.0).collect();
            let mut exe = RocmExecutable::compile(graph(dims));
            let set = |exe: &mut RocmExecutable, name: &str, v: &[f32]| {
                // The f32 slot too, as the runtime does.
                exe.set_param_half(name, dtype, &bits(dtype, v));
                exe.set_param(name, v);
            };
            set(&mut exe, "a", &a);
            set(&mut exe, "b", &b);
            let want = vec![product(&x, &a), product(&x, &b)];
            assert_eq!(exe.run(&[("x", &x)]), want, "{dtype:?} {dims:?}");
            set(&mut exe, "a", &c);
            let want = vec![product(&x, &c), product(&x, &b)];
            assert_eq!(exe.run(&[("x", &x)]), want, "{dtype:?} {dims:?} set again");
        }
    }
}

/// A weight per batch.
#[test]
fn a_batched_half_weight_gives_the_f32_answer() {
    if device_missing() {
        return;
    }
    let w: Vec<f32> = (0..16).map(|i| (i % 5) as f32 + 1.0).collect();
    let x: Vec<f32> = (0..24).map(|i| (i % 7) as f32 - 2.0).collect();
    let mut want = product(&x[..12], &w[..8]);
    want.extend(product(&x[12..], &w[8..]));
    for dtype in [HalfDtype::F16, HalfDtype::Bf16] {
        let mut g = Graph::new("batched_half");
        let xi = g.input("x", Shape::new(&[2, 3, 4], F));
        let wi = g.param("w", Shape::new(&[2, 4, 2], F));
        let y = g.mm(xi, wi);
        g.set_outputs(vec![y]);
        let mut exe = RocmExecutable::compile(g);
        exe.set_param_half("w", dtype, &bits(dtype, &w));
        exe.set_param("w", &w);
        for run in 0..2 {
            assert_eq!(exe.run(&[("x", &x)])[0], want, "{dtype:?} run {run}");
        }
    }
}
