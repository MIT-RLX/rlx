// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! CUDA vs CPU for the two copy elisions in rlx-cuda's schedule:
//!
//! - `Op::Concat` dispatches one `concat_group` kernel per run of up to four
//!   inputs (was one per input): 1–9 inputs on every axis, a zero-length
//!   operand.
//! - A `Narrow` that is one contiguous block of a computed tensor is an
//!   offset view into its slot (no copy): chains of narrows and reshapes,
//!   views read by binary / transpose / gather / matmul, a view read long
//!   after its parent's other readers while slot reuse recycles memory
//!   around it, and the cases that stay copies (unaligned block, a Param,
//!   a graph output).
//! - `Op::Binary` of two leading-axis Gathers read by nothing else runs as one
//!   `gather_binary` kernel.

#![cfg(feature = "cuda")]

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

/// Every output of `graph` on CUDA equals the CPU's (all ops here are
/// copies, adds and short matmuls: 1e-5 absolute).
fn check(name: &str, graph: impl Fn() -> Graph, feeds: &[(&str, Vec<f32>)]) {
    let inputs: Vec<(&str, &[f32])> = feeds.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let want = Session::new(Device::Cpu).compile(graph()).run(&inputs);
    let mut cuda = Session::new(Device::Cuda).compile(graph());
    // Twice: the second run reuses the arena the first one left behind.
    for run in 0..2 {
        let got = cuda.run(&inputs);
        assert_eq!(got.len(), want.len(), "{name}: output count");
        for (k, (a, b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(a.len(), b.len(), "{name} output {k}: length");
            let worst = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            assert!(
                worst <= 1e-5,
                "{name} output {k} run {run}: max |Δ| {worst}"
            );
        }
    }
}

#[test]
fn concat_groups_match_cpu() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Cuda, "cuda") {
        eprintln!("skip: no CUDA device");
        return;
    }
    for n in [1usize, 2, 3, 4, 5, 8, 9] {
        for axis in 0..3 {
            // Input i is 1–3 long on the concat axis; with five inputs the
            // third is empty.
            let len = |i: usize| if n == 5 && i == 2 { 0 } else { 1 + i % 3 };
            let dims = |i: usize| {
                let mut d = [3usize, 2, 4];
                d[axis] = len(i);
                d
            };
            let graph = || {
                let mut g = Graph::new("concat");
                let parts = (0..n)
                    .map(|i| {
                        let x = g.input(format!("x{i}"), Shape::new(&dims(i), F));
                        g.add(x, x) // computed, so it lives in the arena
                    })
                    .collect();
                let y = g.concat_(parts, axis);
                g.set_outputs(vec![y]);
                g
            };
            let feeds: Vec<(String, Vec<f32>)> = (0..n)
                .map(|i| (format!("x{i}"), seeded(dims(i).iter().product(), i)))
                .collect();
            let feeds: Vec<(&str, Vec<f32>)> =
                feeds.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
            check(&format!("concat n={n} axis={axis}"), graph, &feeds);
        }
    }
}

#[test]
fn narrow_views_match_cpu() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Cuda, "cuda") {
        eprintln!("skip: no CUDA device");
        return;
    }
    let graph = || {
        let mut g = Graph::new("narrow_views");
        let x = g.input("x", Shape::new(&[6, 5, 8], F));
        let w = g.input("w", Shape::new(&[8, 3], F));
        let z_in = g.input("z", Shape::new(&[7, 3], F));
        let u_in = g.input("u", Shape::new(&[1, 6, 4], F));
        let p = g.param("p", Shape::new(&[4, 8], F));
        let y = g.add(x, x);

        // Views of views: narrow → narrow → reshape → transpose.
        let a = g.narrow_(y, 0, 2, 3); // [3, 5, 8]
        let b = g.narrow_(a, 0, 1, 2); // rows 3..5 of y
        let c = g.reshape_(b, vec![10, 8]);
        let t = g.transpose_(c, vec![1, 0]);
        // Two views of one tensor into one binary.
        let lo = g.narrow_(y, 0, 0, 3);
        let hi = g.narrow_(y, 0, 3, 3);
        let s = g.add(lo, hi);
        // Gather from a view, matmul on a view.
        let rows = g.narrow_(y, 0, 1, 4);
        let rows = g.reshape_(rows, vec![4, 40]);
        let idx = index_const(&mut g, &[3, 0, 2, 2]);
        let gathered = g.gather_(rows, idx, 0);
        let m = g.narrow_(y, 0, 4, 2);
        let m = g.reshape_(m, vec![10, 8]);
        let mm = g.mm(m, w);
        // Slot reuse around a live view: `late` is read only after several
        // larger temporaries have come and gone.
        let late = g.narrow_(y, 0, 5, 1);
        let late = g.reshape_(late, vec![5, 8]);
        let mut big = g.add(x, y);
        for _ in 0..4 {
            let sq = g.mul(big, big);
            big = g.sub(sq, big);
        }
        let big = g.narrow_(big, 0, 0, 1);
        let big = g.reshape_(big, vec![5, 8]);
        let late = g.add(late, big);
        // Not views: an unaligned block (12 bytes in), a block of a Param,
        // a block of a leading-1 tensor along axis 1, and a graph output.
        let z = g.add(z_in, z_in);
        let z = g.narrow_(z, 0, 1, 5);
        let z = g.add(z, z);
        let pn = g.narrow_(p, 0, 1, 2);
        let pn = g.add(pn, pn);
        let u = g.add(u_in, u_in);
        let un = g.narrow_(u, 1, 2, 3);
        let un = g.add(un, un);
        let out_view = g.narrow_(y, 0, 2, 2);
        g.set_outputs(vec![t, s, gathered, mm, late, z, pn, un, out_view]);
        g
    };
    let inputs = [
        ("x", seeded(6 * 5 * 8, 1)),
        ("w", seeded(8 * 3, 2)),
        ("z", seeded(7 * 3, 3)),
        ("u", seeded(6 * 4, 4)),
    ];
    let p = seeded(4 * 8, 5);
    let feeds: Vec<(&str, &[f32])> = inputs.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let run = |device| {
        let mut s = Session::new(device).compile(graph());
        s.set_param("p", &p);
        (s.run(&feeds), s.run(&feeds))
    };
    let (want, _) = run(Device::Cpu);
    let (first, second) = run(Device::Cuda);
    for got in [first, second] {
        assert_eq!(got.len(), want.len());
        for (k, (a, b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(a.len(), b.len(), "output {k}: length");
            let worst = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
                .fold(0f32, f32::max);
            assert!(worst <= 1e-5, "output {k}: max rel |Δ| {worst}");
        }
    }
}

/// `Neg`s read only by Concats are folded into the concat kernel's sign
/// mask: rotate-half, several negated inputs in one group, a Neg also read
/// by another op (not folded), a Neg of a narrow view, and a Neg whose input
/// would be dead — and its slot recycled by the temporaries built — before
/// the Concat runs, were the planner not keeping it live.
#[test]
fn negs_folded_into_concat_match_cpu() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Cuda, "cuda") {
        eprintln!("skip: no CUDA device");
        return;
    }
    let graph = || {
        let mut g = Graph::new("neg_concat");
        let x = g.input("x", Shape::new(&[6, 16], F));
        let y = g.add(x, x);
        // rotate-half: [-x2, x1]
        let x1 = g.narrow_(y, 1, 0, 8);
        let x2 = g.narrow_(y, 1, 8, 8);
        let nx2 = g.neg(x2);
        let rot = g.concat_(vec![nx2, x1], 1);
        // several negated inputs, one group of four plus a second group
        let a = g.mul(y, y);
        let na = g.neg(a);
        let ny = g.neg(y);
        let five = g.concat_(vec![na, y, ny, a, na], 0);
        // read by a Concat and by an Add: stays a kernel
        let shared = g.neg(a);
        let both = g.concat_(vec![shared, y], 0);
        let other = g.add(shared, y);
        // Neg of a block view
        let rows = g.narrow_(a, 0, 2, 3);
        let nrows = g.neg(rows);
        let blk = g.concat_(vec![nrows, rows], 0);
        // input dead after the Neg unless kept live: temporaries in between
        let t = g.sub(y, x);
        let nt = g.neg(t);
        let mut big = g.mul(x, y);
        for _ in 0..3 {
            let q = g.add(big, big);
            big = g.sub(q, x);
        }
        let late = g.concat_(vec![nt, big], 0);
        g.set_outputs(vec![rot, five, both, other, blk, late]);
        g
    };
    check("neg into concat", graph, &[("x", seeded(6 * 16, 7))]);
}

/// Binaries fused with their two operand Gathers: every op, two tables of
/// different heights, repeated indices, a Gather with a second reader (not
/// folded), and tables that would be dead — and recycled by the temporaries
/// in between — before the binary runs, were the planner not keeping them.
#[test]
fn gathers_folded_into_binary_match_cpu() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Cuda, "cuda") {
        eprintln!("skip: no CUDA device");
        return;
    }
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
        let again = g.add(ga, m);
        outs.push(again);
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
        let late = g.add(late, big);
        outs.push(late);
        g.set_outputs(outs);
        g
    };
    check(
        "gathers into binary",
        graph,
        &[("x", seeded(9 * 16, 8)), ("z", seeded(5 * 16, 9))],
    );
}

/// The larger `gather_binary` fusions: an outer binary of two row windows of
/// a fused gather binary (the stacked complex product's half-sum, and with a
/// whole operand), and Gather tables that are axis-0 Concats read segment by
/// segment — negated segments, a constant segment, 1–8 segments, a plain
/// Gather of one — three-factor products, plus the cases that stay
/// materialised (nine inputs; a Concat with another reader).
#[test]
fn fused_gather_pairs_and_concat_tables_match_cpu() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Cuda, "cuda") {
        eprintln!("skip: no CUDA device");
        return;
    }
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
    );
}

/// Transposes folded into the FFTs and gather steps around them (per-element
/// offset maps): a 2-D FFT as `Fft → Transpose → Fft → Transpose`, a scaled
/// input read through a Transpose, an inverse FFT, a Transpose something
/// else also reads (kept), a fused gather writing through a Transpose, and a
/// computed source whose slot the FFT's output would take if not kept live.
#[test]
fn transposes_folded_into_ffts_and_gathers_match_cpu() {
    use rlx_ir::fft::FftNorm;
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Cuda, "cuda") {
        eprintln!("skip: no CUDA device");
        return;
    }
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
    let graph = || {
        let mut g = Graph::new("fft_folds");
        // [batch 4, rows 8, re/im 2, cols 16] as FFT rows of 2·16
        let z = g.input("z", Shape::new(&[32, 32], F));
        // scaled, read through a Transpose: rows ↔ re/im blocks reordered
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
        // a fused gather writing through a Transpose
        let t = g.add(z, z);
        let ia = index_const(&mut g, &[3, 1, 4, 1, 5, 9]);
        let ib = index_const(&mut g, &[2, 7, 1, 8, 2, 8]);
        let (ga, gb) = (g.gather_(t, ia, 0), g.gather_(t, ib, 0));
        let p = g.mul(ga, gb); // [6, 32]
        let p = g.reshape_(p, vec![6, 2, 16]);
        let pt = g.transpose_(p, vec![2, 0, 1]);
        g.set_outputs(vec![bt, inv, also, pt]);
        g
    };
    // A computed source read only through the Transpose: without the planner
    // keeping it live, the FFT's own (same-size) output takes its slot and
    // the FFT reads rows other blocks are overwriting.
    let reuse = || {
        let mut g = Graph::new("fft_fold_reuse");
        // More rows than can be resident at once, so a late block's reads
        // come after early blocks' writes.
        let z = g.input("z", Shape::new(&[16384, 64], F));
        let x = g.add(z, z);
        let x = g.reshape_(x, vec![64, 256, 2, 32]);
        let xt = g.transpose_(x, vec![1, 0, 2, 3]);
        let xt = g.reshape_(xt, vec![16384, 64]);
        let y = fft(&mut g, xt, false);
        g.set_outputs(vec![y]);
        g
    };
    let z = seeded(16384 * 64, 13);
    let want = Session::new(Device::Cpu).compile(reuse()).run(&[("z", &z)]);
    let got = Session::new(Device::Cuda)
        .compile(reuse())
        .run(&[("z", &z)]);
    let worst = got[0]
        .iter()
        .zip(&want[0])
        .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
        .fold(0f32, f32::max);
    assert!(worst <= 1e-4, "reused source: max rel |Δ| {worst}");

    let inputs = [("z", seeded(32 * 32, 11)), ("w", seeded(8 * 2 * 4, 12))];
    let feeds: Vec<(&str, &[f32])> = inputs.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let want = Session::new(Device::Cpu).compile(graph()).run(&feeds);
    let mut cuda = Session::new(Device::Cuda).compile(graph());
    for run in 0..2 {
        let got = cuda.run(&feeds);
        for (k, (a, b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(a.len(), b.len(), "output {k}: length");
            let worst = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
                .fold(0f32, f32::max);
            assert!(worst <= 1e-4, "output {k} run {run}: max rel |Δ| {worst}");
        }
    }
}

/// A 2-D MatMul read only by a `[1, 0]` Transpose writes the transposed
/// product directly (one GEMM, no transpose kernel): square, wide and tall
/// shapes, a constant right operand as in a Fourier matrix, and a MatMul
/// with a second reader (kept). Run under `RLX_CUDA_NO_CUBLAS=1` too for the
/// fallback kernel.
#[test]
fn matmul_transposed_output_matches_cpu() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Cuda, "cuda") {
        eprintln!("skip: no CUDA device");
        return;
    }
    let graph = || {
        let mut g = Graph::new("matmul_t");
        let mut outs = Vec::new();
        for (k, (m, kk, n)) in [(16usize, 128usize, 128usize), (5, 7, 33), (40, 3, 2)]
            .into_iter()
            .enumerate()
        {
            let a = g.input(format!("a{k}"), Shape::new(&[m, kk], F));
            let w = g.add_node(
                Op::Constant {
                    data: seeded(kk * n, 20 + k)
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                },
                vec![],
                Shape::new(&[kk, n], F),
            );
            let p = g.mm(a, w);
            outs.push(g.transpose_(p, vec![1, 0]));
        }
        // a MatMul also read by an Add: its Transpose stays
        let a = g.input("a3", Shape::new(&[6, 4], F));
        let b = g.input("b3", Shape::new(&[4, 9], F));
        let p = g.mm(a, b);
        outs.push(g.transpose_(p, vec![1, 0]));
        outs.push(g.add(p, p));
        g.set_outputs(outs);
        g
    };
    let feeds = [
        ("a0", seeded(16 * 128, 1)),
        ("a1", seeded(5 * 7, 2)),
        ("a2", seeded(40 * 3, 3)),
        ("a3", seeded(6 * 4, 4)),
        ("b3", seeded(4 * 9, 5)),
    ];
    let inputs: Vec<(&str, &[f32])> = feeds.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let want = Session::new(Device::Cpu).compile(graph()).run(&inputs);
    let got = Session::new(Device::Cuda).compile(graph()).run(&inputs);
    for (k, (a, b)) in got.iter().zip(&want).enumerate() {
        assert_eq!(a.len(), b.len(), "output {k}: length");
        let worst = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
            .fold(0f32, f32::max);
        assert!(worst <= 1e-4, "output {k}: max rel |Δ| {worst}");
    }
}

/// A term bucket — fused gather products reshaped to `[n, k, B]` and summed
/// by a batched MatMul with constant `[n, 1, k]` coefficients — runs as the
/// gather kernel's contraction: short and long `k` (one thread a sum, and
/// split over a block), two- and three-factor products, a single Gather of a
/// Concat table, and the result written through a Transpose.
#[test]
fn gather_contractions_match_cpu() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Cuda, "cuda") {
        eprintln!("skip: no CUDA device");
        return;
    }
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
        // a single Gather of a Concat table, written through a Transpose
        let t = g.concat_(vec![s, ns], 0);
        let (n, k) = (6, 10);
        let ia = idx(&mut g, n * k, 40);
        let ga = g.gather_(t, ia, 0);
        let r = sum(&mut g, ga, n, k, 8);
        outs.push(g.transpose_(r, vec![1, 0]));
        g.set_outputs(outs);
        g
    };
    let x = seeded(20 * 16, 14);
    let feeds: [(&str, &[f32]); 1] = [("x", &x)];
    let want = Session::new(Device::Cpu).compile(graph()).run(&feeds);
    let got = Session::new(Device::Cuda).compile(graph()).run(&feeds);
    for (k, (a, b)) in got.iter().zip(&want).enumerate() {
        assert_eq!(a.len(), b.len(), "output {k}: length");
        let worst = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
            .fold(0f32, f32::max);
        assert!(worst <= 1e-4, "output {k}: max rel |Δ| {worst}");
    }
}
