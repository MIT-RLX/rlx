// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `ExecMode::MultiStream` gives the bits `ExecMode::Stream` does: over random
//! graphs whose tensors reuse each other's slots, run after run.

use rlx_cuda::backend::{CompileMode, CudaExecutable, ExecMode};
use rlx_ir::{DType, Graph, GraphExt, NodeId, Op, Shape};

const F: DType = DType::F32;
const ROWS: usize = 64;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// `[ROWS, w]` tensors of varying width, each op over earlier ones.
fn graph(seed: u64, steps: usize) -> Graph {
    let mut r = Rng(seed);
    let mut g = Graph::new("random");
    let mut pool: Vec<(NodeId, usize)> = Vec::new();
    for (i, w) in [64, 512, 4096].into_iter().enumerate() {
        pool.push((g.input(format!("x{i}"), Shape::new(&[ROWS, w], F)), w));
    }
    let a = g.param("a", Shape::new(&[64, 32], F));
    let b = g.param("b", Shape::new(&[64, 32], F));
    for _ in 0..steps {
        let (x, w) = pool[r.below(pool.len())];
        let same: Vec<NodeId> = pool.iter().filter(|p| p.1 == w).map(|p| p.0).collect();
        let y = same[r.below(same.len())];
        pool.push(match r.below(6) {
            0 => (g.relu(x), w),
            1 => (g.add(x, y), w),
            2 => (g.sub(x, y), w),
            3 if w <= 2048 => (g.concat_(vec![x, y], 1), 2 * w),
            4 if w >= 64 => (g.narrow_(x, 1, w / 4, w / 2), w / 2),
            _ if w == 64 => {
                let pack = g.concat_(vec![a, b], 1);
                let shape = Shape::new(&[ROWS, 64], F);
                (g.add_node(Op::MatMul, vec![x, pack], shape), 64)
            }
            _ => (g.tanh(x), w),
        });
    }
    let last = pool.len();
    let outputs = pool[last - 6..].iter().map(|p| p.0).collect();
    g.set_outputs(outputs);
    g
}

#[test]
fn multi_stream_gives_the_single_stream_bits() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let mut r = Rng(7);
    let mut data = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| r.below(2001) as f32 / 1000.0 - 1.0)
            .collect()
    };
    let (a, b) = (data(64 * 32), data(64 * 32));
    let xs: Vec<[Vec<f32>; 3]> = (0..3)
        .map(|_| [data(ROWS * 64), data(ROWS * 512), data(ROWS * 4096)])
        .collect();
    for seed in 1..=12 {
        let run = |mode: ExecMode| -> Vec<Vec<Vec<f32>>> {
            let mut exe = CudaExecutable::compile_with(graph(seed, 60), CompileMode::Jit, mode);
            exe.set_param("a", &a);
            exe.set_param("b", &b);
            let inputs = |x: &'_ [Vec<f32>; 3]| {
                let named = ["x0", "x1", "x2"].into_iter().zip(x.clone());
                named.collect::<Vec<_>>()
            };
            xs.iter()
                .map(|x| {
                    let x = inputs(x);
                    let refs: Vec<(&str, &[f32])> =
                        x.iter().map(|(n, v)| (*n, v.as_slice())).collect();
                    exe.run(&refs)
                })
                .collect()
        };
        let want = run(ExecMode::Stream);
        for n in [2, 3, 4] {
            assert!(
                run(ExecMode::MultiStream(n)) == want,
                "seed {seed}, {n} streams"
            );
        }
    }
}

/// The process shares one cuBLAS handle: a multi-stream executable that is gone
/// must not leave it on a stream that is gone too.
#[test]
fn a_dropped_multi_stream_executable_leaves_the_handle_usable() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    let matmul = || {
        let mut g = Graph::new("matmul");
        let x = g.input("x", Shape::new(&[512, 512], F));
        let w = g.param("w", Shape::new(&[512, 512], F));
        let y = g.mm(x, w);
        g.set_outputs(vec![y]);
        g
    };
    let x: Vec<f32> = (0..512 * 512).map(|i| (i % 7) as f32).collect();
    let mut eye = vec![0.0f32; 512 * 512];
    for i in 0..512 {
        eye[i * 513] = 1.0;
    }
    for _ in 0..4 {
        for mode in [ExecMode::MultiStream(3), ExecMode::Stream] {
            let mut exe = CudaExecutable::compile_with(matmul(), CompileMode::Jit, mode);
            exe.set_param("w", &eye);
            assert!(exe.run(&[("x", &x)])[0] == x, "{mode:?}");
        }
    }
}
