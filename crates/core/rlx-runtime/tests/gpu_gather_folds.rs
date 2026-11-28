// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fused leading-axis Gathers (`rlx_opt::gather_fold`) against the unfused
//! CPU, on the CPU and every GPU backend compiled in: the binary of two Gathers, half-sums of two
//! row windows, three-factor products, axis-0 Concat tables read in place
//! (negated and constant segments, 1–8 segments, nine staying a Concat), a
//! term bucket's batched MatMul summed in (short and long sums), and tables
//! the plan has to keep live until the fused step runs; and FFTs reading and
//! writing through the Transposes around them (`rlx_opt::fft_fold`). Each
//! fold is also checked next to the cases that must stay unfused.

#![cfg(feature = "cpu")]

use rlx_ir::infer::GraphExt as _;
use rlx_ir::op::BinaryOp;
use rlx_ir::{DType, Graph, NodeId, Op, Shape};
use rlx_runtime::{Device, Session};

mod common;

const F: DType = DType::F32;

fn seeded(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 7919 + salt * 104729) % 211) as f32 - 105.0) / 37.0)
        .collect()
}

fn index_const(g: &mut Graph, idx: &[i32]) -> NodeId {
    let data = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
    g.add_node(
        Op::Constant { data },
        vec![],
        Shape::new(&[idx.len()], DType::I32),
    )
}

fn devices() -> Vec<Device> {
    [
        (Device::Cpu, "cpu"),
        (Device::Vulkan, "vulkan"),
        (Device::Gpu, "gpu"),
        (Device::Cuda, "cuda"),
    ]
    .into_iter()
    .filter(|&(d, label)| !common::skip_unless_available(d, label))
    .map(|(d, _)| d)
    .collect()
}

/// Every output of `graph` on each backend (the CPU's own folds included)
/// equals the unfused CPU's within `tol` (relative to max(|reference|, 1));
/// twice, so the second run reuses the arena the first left behind. Callers
/// hold `serialize_gpu`, which also guards the env option set here.
fn check(name: &str, graph: impl Fn() -> Graph, feeds: &[(&str, Vec<f32>)], tol: f32) {
    let inputs: Vec<(&str, &[f32])> = feeds.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    rlx_ir::env::set("RLX_CPU_NO_GATHER_FOLD", "1");
    let want = Session::new(Device::Cpu).compile(graph()).run(&inputs);
    rlx_ir::env::unset("RLX_CPU_NO_GATHER_FOLD");
    for device in devices() {
        let mut s = Session::new(device).compile(graph());
        for run in 0..2 {
            let got = s.run(&inputs);
            assert_eq!(got.len(), want.len(), "{name} {device:?}: output count");
            for (k, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(a.len(), b.len(), "{name} {device:?} output {k}: length");
                let worst = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
                    .fold(0f32, nan_max);
                assert!(
                    worst <= tol,
                    "{name} {device:?} output {k} run {run}: max rel |Δ| {worst}"
                );
            }
        }
    }
}

#[test]
fn gathers_folded_into_binary_match_cpu() {
    let _gpu = common::serialize_gpu();
    let graph = || {
        let mut g = Graph::new("gather_binary");
        let x = g.input("x", Shape::new(&[9, 16], F));
        let z = g.input("z", Shape::new(&[5, 16], F));
        let a = g.add(x, x);
        let b = g.sigmoid(z); // positive divisors
        // Distinct index tables per case, so CSE leaves every Gather pair
        // separate (shared Gathers have two readers and are not folded).
        let mut outs = Vec::new();
        for (k, op) in [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div]
            .into_iter()
            .enumerate()
        {
            let k = k as i32;
            let ia = index_const(&mut g, &[k, 8, 3, 3, 7 - k, 1]);
            let ib = index_const(&mut g, &[4 - k, 0, 2, 2, 1, k]);
            let ga = g.gather_(a, ia, 0);
            let gb = g.gather_(b, ib, 0);
            let sh = g.shape(ga).clone();
            outs.push(g.binary(op, ga, gb, sh));
        }
        // a Gather read twice stays a Gather
        let ia = index_const(&mut g, &[0, 8, 3, 3, 7, 1]);
        let ib = index_const(&mut g, &[4, 0, 2, 2, 1, 3]);
        let ga = g.gather_(a, ia, 0);
        let gb = g.gather_(b, ib, 0);
        let m = g.mul(ga, gb);
        outs.push(g.add(ga, m));
        // tables dead after their gathers unless kept live
        let ta = g.sub(a, x);
        let tb = g.add(b, b);
        let ia = index_const(&mut g, &[5, 6, 0, 2, 8, 4]);
        let ib = index_const(&mut g, &[1, 1, 4, 0, 3, 2]);
        let ga = g.gather_(ta, ia, 0);
        let gb = g.gather_(tb, ib, 0);
        let mut big = g.mul(x, a);
        for _ in 0..3 {
            let q = g.add(big, big);
            big = g.sub(q, x);
        }
        let late = g.sub(ga, gb);
        let big = g.narrow_(big, 0, 0, 6);
        outs.push(g.add(late, big));
        g.set_outputs(outs);
        g
    };
    check(
        "gathers into binary",
        graph,
        &[("x", seeded(9 * 16, 8)), ("z", seeded(5 * 16, 9))],
        1e-5,
    );
}

#[test]
fn fused_gather_pairs_and_concat_tables_match_cpu() {
    let _gpu = common::serialize_gpu();
    let graph = || {
        let mut g = Graph::new("gather_pairs");
        let x = g.input("x", Shape::new(&[6, 8], F));
        let s = g.add(x, x);
        let ns = g.neg(s);
        let zero = g.add_node(
            Op::Constant {
                data: [0f32; 8].iter().flat_map(|v| v.to_le_bytes()).collect(),
            },
            vec![],
            Shape::new(&[1, 8], F),
        );
        // [s; −s; 0]: the complex-triple source table
        let src = g.concat_(vec![s, ns, zero], 0); // 13 rows
        let mut outs = Vec::new();
        let mut salt = 0i32;
        let mut idx = |g: &mut Graph, n: usize, rows: i32| {
            salt += 1;
            let v: Vec<i32> = (0..n as i32).map(|i| (i * 7 + salt * 5) % rows).collect();
            index_const(g, &v)
        };
        // half-sum: top + bottom of a 2m-row product
        let (l, r) = (idx(&mut g, 10, 13), idx(&mut g, 10, 13));
        let (gl, gr) = (g.gather_(src, l, 0), g.gather_(src, r, 0));
        let p = g.mul(gl, gr);
        let top = g.narrow_(p, 0, 0, 5);
        let bot = g.narrow_(p, 0, 5, 5);
        outs.push(g.add(top, bot));
        // windows reversed, outer Sub
        let (l, r) = (idx(&mut g, 10, 13), idx(&mut g, 10, 13));
        let (gl, gr) = (g.gather_(src, l, 0), g.gather_(src, r, 0));
        let p = g.sub(gl, gr);
        let top = g.narrow_(p, 0, 0, 5);
        let bot = g.narrow_(p, 0, 5, 5);
        outs.push(g.sub(bot, top));
        // one window is the whole product
        let (l, r) = (idx(&mut g, 4, 13), idx(&mut g, 4, 13));
        let (gl, gr) = (g.gather_(src, l, 0), g.gather_(src, r, 0));
        let p = g.mul(gl, gr);
        let p2 = g.narrow_(p, 0, 0, 4);
        outs.push(g.add(p2, p));
        // 1, 2, 5 and 8 segments; a nine-input concat stays a Concat
        for parts in [1usize, 2, 5, 8, 9] {
            let ins: Vec<NodeId> = (0..parts)
                .map(|k| if k % 2 == 1 { ns } else { s })
                .collect();
            let t = g.concat_(ins, 0);
            let rows = 6 * parts as i32;
            let (ia, ib) = (idx(&mut g, 9, rows), idx(&mut g, 9, rows));
            let (ga, gb) = (g.gather_(t, ia, 0), g.gather_(t, ib, 0));
            outs.push(g.mul(ga, gb));
        }
        // three-factor products: (A·B)·C and C − (A·B)
        for c_first in [false, true] {
            let (ia, ib, ic) = (idx(&mut g, 8, 13), idx(&mut g, 8, 13), idx(&mut g, 8, 13));
            let (ga, gb) = (g.gather_(src, ia, 0), g.gather_(src, ib, 0));
            let gc = g.gather_(src, ic, 0);
            let ab = g.mul(ga, gb);
            outs.push(if c_first {
                g.sub(gc, ab)
            } else {
                g.mul(ab, gc)
            });
        }
        // a plain Gather of a Concat table (with a negated segment)
        let t = g.concat_(vec![ns, s], 0);
        let ia = idx(&mut g, 11, 12);
        outs.push(g.gather_(t, ia, 0));
        // a Concat table also read elsewhere stays materialised
        let t = g.concat_(vec![s, ns], 0);
        let (ia, ib) = (idx(&mut g, 7, 12), idx(&mut g, 7, 12));
        let (ga, gb) = (g.gather_(t, ia, 0), g.gather_(t, ib, 0));
        outs.push(g.add(ga, gb));
        outs.push(t);
        g.set_outputs(outs);
        g
    };
    check(
        "gather pairs + concat tables",
        graph,
        &[("x", seeded(6 * 8, 10))],
        1e-5,
    );
}

/// Term buckets summed by the fused step: short (k = 3) and long (k = 8, 40:
/// split over a workgroup) sums, three factors, a single Gather of a Concat
/// table, and a long contraction over many rows whose table and indices are
/// dead after their Gathers unless the plan keeps them live — work between
/// the Gathers and the MatMul reuses arena slots.
#[test]
fn gather_contractions_match_cpu() {
    let _gpu = common::serialize_gpu();
    let graph = || {
        let mut g = Graph::new("contract");
        let x = g.input("x", Shape::new(&[20, 16], F));
        let s = g.add(x, x);
        let ns = g.neg(s);
        let mut outs = Vec::new();
        let mut salt = 0usize;
        let mut idx = |g: &mut Graph, len: usize, rows: usize| {
            salt += 1;
            let v: Vec<i32> = (0..len)
                .map(|i| ((i * 13 + salt * 7) % rows) as i32)
                .collect();
            index_const(g, &v)
        };
        let coef = |g: &mut Graph, n: usize, k: usize, salt: usize| {
            let c = seeded(n * k, 30 + salt);
            g.add_node(
                Op::Constant {
                    data: c.iter().flat_map(|v| v.to_le_bytes()).collect(),
                },
                vec![],
                Shape::new(&[n, 1, k], F),
            )
        };
        let sum = |g: &mut Graph, prod: NodeId, n: usize, k: usize, salt: usize| {
            let p = g.reshape_(prod, vec![n as i64, k as i64, 16]);
            let c = coef(g, n, k, salt);
            let r = g.mm(c, p);
            g.reshape_(r, vec![n as i64, 16])
        };
        for (j, (n, k)) in [(7usize, 3usize), (5, 8), (3, 40)].into_iter().enumerate() {
            let (ia, ib) = (idx(&mut g, n * k, 20), idx(&mut g, n * k, 20));
            let (ga, gb) = (g.gather_(s, ia, 0), g.gather_(s, ib, 0));
            let p = g.mul(ga, gb);
            outs.push(sum(&mut g, p, n, k, j));
        }
        // three factors
        let (n, k) = (4, 16);
        let (ia, ib, ic) = (
            idx(&mut g, n * k, 20),
            idx(&mut g, n * k, 20),
            idx(&mut g, n * k, 20),
        );
        let (ga, gb, gc) = (
            g.gather_(s, ia, 0),
            g.gather_(s, ib, 0),
            g.gather_(s, ic, 0),
        );
        let ab = g.mul(ga, gb);
        let p = g.mul(ab, gc);
        outs.push(sum(&mut g, p, n, k, 7));
        // a single Gather of a Concat table
        let t = g.concat_(vec![s, ns], 0);
        let (n, k) = (6, 10);
        let ia = idx(&mut g, n * k, 40);
        let ga = g.gather_(t, ia, 0);
        outs.push(sum(&mut g, ga, n, k, 8));
        // many rows; table computed, then dead to the planner after its
        // Gathers but for the fold
        let table = g.sub(s, x);
        let (n, k) = (2048, 12);
        let (ia, ib) = (idx(&mut g, n * k, 20), idx(&mut g, n * k, 20));
        let (ga, gb) = (g.gather_(table, ia, 0), g.gather_(table, ib, 0));
        let mut big = g.mul(x, s);
        for _ in 0..4 {
            let q = g.add(big, big);
            big = g.sub(q, x);
        }
        let p = g.mul(ga, gb);
        let r = sum(&mut g, p, n, k, 9);
        let tail = g.narrow_(r, 0, 0, 20);
        outs.push(g.add(tail, big));
        g.set_outputs(outs);
        g
    };
    check(
        "gather contractions",
        graph,
        &[("x", seeded(20 * 16, 14))],
        1e-4,
    );
}

/// Transposes folded into the FFTs around them (per-element offset maps): a
/// 2-D FFT as `Fft → Transpose → Fft → Transpose`, a scaled input read
/// through a Transpose (the scale folded into the FFT), an inverse FFT, a
/// Transpose something else also reads (kept), a Neg only a fused Concat
/// table reads (skipped), a fused gather writing through a Transpose, and a
/// computed source whose slot the FFT's output would take if not kept live.
#[test]
fn transposes_folded_into_ffts_match_cpu() {
    use rlx_ir::fft::FftNorm;
    let _gpu = common::serialize_gpu();
    let fft = |g: &mut Graph, x: NodeId, inverse: bool| {
        let shape = g.shape(x).clone();
        g.add_node(
            Op::Fft {
                inverse,
                norm: FftNorm::Backward,
                algo: Default::default(),
            },
            vec![x],
            shape,
        )
    };
    let graph = move || {
        let mut g = Graph::new("fft_folds");
        // [batch 4, rows 8, re/im 2, cols 16] as FFT rows of 2·16
        let z = g.input("z", Shape::new(&[32, 32], F));
        let half = g.add_node(
            Op::Constant {
                data: 0.5f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1, 1], F),
        );
        let zs = g.mul(z, half);
        let zs = g.reshape_(zs, vec![4, 8, 2, 16]);
        let zt = g.transpose_(zs, vec![1, 0, 2, 3]); // [8, 4, 2, 16]
        let zt = g.reshape_(zt, vec![32, 32]);
        let a = fft(&mut g, zt, false); // along cols
        // between-axis permute, read through by the second FFT
        let a = g.reshape_(a, vec![8, 4, 2, 16]);
        let at = g.transpose_(a, vec![1, 3, 2, 0]); // [4, 16, 2, 8]
        let at = g.reshape_(at, vec![64, 16]);
        let b = fft(&mut g, at, false); // along rows
        // written straight into the output Transpose
        let b = g.reshape_(b, vec![4, 16, 2, 8]);
        let bt = g.transpose_(b, vec![2, 0, 3, 1]); // [2, 4, 8, 16]
        // inverse, its input Transpose also read by an Add: kept
        let w = g.input("w", Shape::new(&[8, 2, 4], F));
        let wt = g.transpose_(w, vec![2, 1, 0]); // [4, 2, 8]
        let wt2 = g.reshape_(wt, vec![4, 16]);
        let inv = fft(&mut g, wt2, true);
        let also = g.add(wt, wt);
        // a Neg only a Concat table read in place reads
        let s = g.add(z, z);
        let ns = g.neg(s);
        let t = g.concat_(vec![s, ns], 0);
        let ia = index_const(&mut g, &[3, 40, 4, 33, 5, 63]);
        let ib = index_const(&mut g, &[2, 7, 61, 8, 34, 8]);
        let (ga, gb) = (g.gather_(t, ia, 0), g.gather_(t, ib, 0));
        let p = g.mul(ga, gb);
        // a fused gather writing through a Transpose
        let ic = index_const(&mut g, &[3, 1, 4, 1, 5, 9]);
        let id = index_const(&mut g, &[2, 7, 1, 8, 2, 8]);
        let (gc, gd) = (g.gather_(s, ic, 0), g.gather_(s, id, 0));
        let q = g.mul(gc, gd); // [6, 32]
        let q = g.reshape_(q, vec![6, 2, 16]);
        let qt = g.transpose_(q, vec![2, 0, 1]);
        // an FFT written into a [1, 0] Transpose that fused Gathers read as
        // their table: the FFT's fold takes the Transpose, the Gathers read it
        let zz = g.add(z, z);
        let e = fft(&mut g, zz, false); // [32, 32]
        let et = g.transpose_(e, vec![1, 0]);
        let ie = index_const(&mut g, &[0, 31, 5, 17, 9]);
        let jf = index_const(&mut g, &[30, 1, 12, 7, 22]);
        let (ge, gf) = (g.gather_(et, ie, 0), g.gather_(et, jf, 0));
        let r = g.mul(ge, gf);
        g.set_outputs(vec![bt, inv, also, p, qt, r]);
        g
    };
    check(
        "fft folds",
        graph,
        &[("z", seeded(32 * 32, 11)), ("w", seeded(8 * 2 * 4, 12))],
        1e-4,
    );
    // A computed source read only through the Transpose: without the planner
    // keeping it live, the FFT's own (same-size) output takes its slot and
    // the FFT reads rows other workgroups are overwriting. More rows than can
    // be resident at once.
    let reuse = move || {
        let mut g = Graph::new("fft_fold_reuse");
        let z = g.input("z", Shape::new(&[16384, 64], F));
        let x = g.add(z, z);
        let x = g.reshape_(x, vec![64, 256, 2, 32]);
        let xt = g.transpose_(x, vec![1, 0, 2, 3]);
        let xt = g.reshape_(xt, vec![16384, 64]);
        let y = fft(&mut g, xt, false);
        g.set_outputs(vec![y]);
        g
    };
    check(
        "fft fold reuse",
        reuse,
        &[("z", seeded(16384 * 64, 13))],
        1e-4,
    );
}

/// Tables read through a 2-D `[1, 0]` Transpose (`GatherFolds::read_through`):
/// a GEMM's transposed product as a plain table, as Concat-table segments
/// (one negated, eight in all), and a Transpose something else also reads
/// (kept).
#[test]
fn tables_read_through_transposes_match_cpu() {
    let _gpu = common::serialize_gpu();
    let graph = || {
        let mut g = Graph::new("read_through");
        let x = g.input("x", Shape::new(&[16, 12], F));
        let w = g.add_node(
            Op::Constant {
                data: seeded(12 * 10, 40)
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            },
            vec![],
            Shape::new(&[12, 10], F),
        );
        let y = g.mm(x, w); // [16, 10]
        let t = g.transpose_(y, vec![1, 0]); // [10, 16]
        let mut outs = Vec::new();
        let mut salt = 0i32;
        let mut idx = |g: &mut Graph, n: usize, rows: i32| {
            salt += 1;
            let v: Vec<i32> = (0..n as i32).map(|i| (i * 7 + salt * 3) % rows).collect();
            index_const(g, &v)
        };
        let (ia, ib) = (idx(&mut g, 9, 10), idx(&mut g, 9, 10));
        let (ga, gb) = (g.gather_(t, ia, 0), g.gather_(t, ib, 0));
        outs.push(g.mul(ga, gb));
        // Concat-table segments: [t; −t; t; …] (8 segments)
        let y2 = g.add(y, y);
        let t2 = g.transpose_(y2, vec![1, 0]);
        let nt2 = g.neg(t2);
        let ins: Vec<NodeId> = (0..8).map(|k| if k % 2 == 1 { nt2 } else { t2 }).collect();
        let tab = g.concat_(ins, 0); // [80, 16]
        let (ia, ib) = (idx(&mut g, 11, 80), idx(&mut g, 11, 80));
        let (ga, gb) = (g.gather_(tab, ia, 0), g.gather_(tab, ib, 0));
        outs.push(g.sub(ga, gb));
        // also read by an Add: stays a Transpose
        let y3 = g.sub(y, y2);
        let t3 = g.transpose_(y3, vec![1, 0]);
        let (ia, ib) = (idx(&mut g, 7, 10), idx(&mut g, 7, 10));
        let (ga, gb) = (g.gather_(t3, ia, 0), g.gather_(t3, ib, 0));
        outs.push(g.add(ga, gb));
        outs.push(g.add(t3, t3));
        g.set_outputs(outs);
        g
    };
    check("read through", graph, &[("x", seeded(16 * 12, 41))], 1e-4);
}

/// `f32::max` that keeps NaN: a NaN difference fails the check instead of
/// vanishing from the fold.
fn nan_max(m: f32, d: f32) -> f32 {
    if d.is_nan() || d > m { d } else { m }
}
