// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared `Op::Scan` host-fallback plumbing for GPU backends.
//!
//! Backends compile a scan node into a [`ScanHostDesc`] once (via
//! [`scan_host_desc_from_node`] / [`rlx_scan_host_desc`]), then at run time
//! stage arena bytes (unified memory, full D2H, or a rebated span) and call
//! [`execute_scan_host_desc`]. Short Scans are preferentially unrolled by
//! [`maybe_unroll_scans`] / [`rlx_maybe_unroll_scans`] so the body runs as
//! ordinary device ops.

use crate::thunk::{ScanBodyPlan, compile_scan_body, execute_scan_host};
use rlx_ir::{Graph, NodeId, Op};
use std::sync::Arc;

/// Compiled scan + outer-arena layout — the fields formerly duplicated as
/// `Step::ScanHost` / `Thunk::ScanHost` across Metal / CUDA / ROCm / wgpu.
#[derive(Clone)]
pub struct ScanHostDesc {
    pub plan: Arc<ScanBodyPlan>,
    pub outer_init_off: usize,
    pub outer_final_off: usize,
    pub length: u32,
    pub save_trajectory: bool,
    /// `(outer_off, per_step_bytes)` for each per-step `xs` input.
    pub xs_outer: Vec<(usize, usize)>,
    /// `(outer_off, total_bytes)` for each broadcast input.
    pub bcast_outer: Vec<(usize, usize)>,
}

impl std::fmt::Debug for ScanHostDesc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScanHostDesc")
            .field("carry_bytes", &self.plan.carry_bytes)
            .field("length", &self.length)
            .field("save_trajectory", &self.save_trajectory)
            .field("num_xs", &self.xs_outer.len())
            .field("num_bcast", &self.bcast_outer.len())
            .finish()
    }
}

/// Build a [`ScanHostDesc`] from an `Op::Scan` node. `byte_off` returns the
/// outer-arena byte offset of a [`NodeId`] (init / bcast / xs / output).
pub fn scan_host_desc_from_node(
    graph: &Graph,
    node: &rlx_ir::Node,
    mut byte_off: impl FnMut(NodeId) -> usize,
) -> ScanHostDesc {
    let (body, length, save_trajectory, num_bcast, num_xs) = match &node.op {
        Op::Scan {
            body,
            length,
            save_trajectory,
            num_bcast,
            num_xs,
            ..
        } => (
            body,
            *length,
            *save_trajectory,
            *num_bcast as usize,
            *num_xs as usize,
        ),
        _ => panic!("scan_host_desc_from_node: expected Op::Scan"),
    };
    let plan = compile_scan_body(body, num_bcast, num_xs);
    let bcast_outer: Vec<(usize, usize)> = (0..num_bcast)
        .map(|i| {
            let id = node.inputs[1 + i];
            (byte_off(id), graph.node(id).shape.size_bytes().unwrap())
        })
        .collect();
    let xs_outer: Vec<(usize, usize)> = (0..num_xs)
        .map(|i| {
            let id = node.inputs[1 + num_bcast + i];
            let total = graph.node(id).shape.size_bytes().unwrap();
            (byte_off(id), total / length as usize)
        })
        .collect();
    ScanHostDesc {
        plan: Arc::new(plan),
        outer_init_off: byte_off(node.inputs[0]),
        outer_final_off: byte_off(node.id),
        length,
        save_trajectory,
        xs_outer,
        bcast_outer,
    }
}

/// Run [`execute_scan_host`] from a [`ScanHostDesc`].
///
/// # Safety
/// `base` must span every outer offset referenced by `desc`.
pub unsafe fn execute_scan_host_desc(base: *mut u8, desc: &ScanHostDesc) {
    unsafe {
        execute_scan_host(
            base,
            &desc.plan,
            desc.outer_init_off,
            desc.outer_final_off,
            desc.length,
            desc.save_trajectory,
            &desc.xs_outer,
            &desc.bcast_outer,
        );
    }
}

/// Contiguous host span covering every region a scan touches, with offsets
/// rebased to the span start. Used by wgpu (no host-mapped arena).
#[derive(Clone)]
pub struct ScanHostSpan {
    pub lo: usize,
    pub hi: usize,
    pub desc: ScanHostDesc,
}

impl ScanHostSpan {
    pub fn from_desc(desc: ScanHostDesc) -> Self {
        let cb = desc.plan.carry_bytes;
        let out_len = if desc.save_trajectory {
            desc.length as usize * cb
        } else {
            cb
        };
        let mut lo = desc.outer_init_off.min(desc.outer_final_off);
        let mut hi = (desc.outer_init_off + cb).max(desc.outer_final_off + out_len);
        for &(o, t) in &desc.bcast_outer {
            lo = lo.min(o);
            hi = hi.max(o + t);
        }
        for &(o, ps) in &desc.xs_outer {
            lo = lo.min(o);
            hi = hi.max(o + desc.length as usize * ps);
        }
        let rebated = ScanHostDesc {
            plan: desc.plan,
            outer_init_off: desc.outer_init_off - lo,
            outer_final_off: desc.outer_final_off - lo,
            length: desc.length,
            save_trajectory: desc.save_trajectory,
            xs_outer: desc.xs_outer.iter().map(|&(o, ps)| (o - lo, ps)).collect(),
            bcast_outer: desc.bcast_outer.iter().map(|&(o, t)| (o - lo, t)).collect(),
        };
        Self {
            lo,
            hi,
            desc: rebated,
        }
    }

    pub fn len(&self) -> usize {
        self.hi - self.lo
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Evaluate a single op (including nested-body ops like `Op::ScanBackward`)
/// via a one-op CPU graph + thunk executor. Used by GPU host-fallbacks for
/// ops that are awkward to drive as raw `ScanHostDesc` layout.
pub fn eval_single_op_f32(
    op: &Op,
    out_shape: &rlx_ir::Shape,
    inputs: &[(rlx_ir::Shape, &[f32])],
) -> Vec<f32> {
    let n = out_shape
        .num_elements()
        .unwrap_or(0)
        .max(out_shape.size_bytes().unwrap_or(0).div_ceil(4));
    // Fast path: Kitten discrete wgpu packs ~1000 Binary/Activation HostOps per
    // infer. Building a mini-graph + plan_memory + compile_thunks each time was
    // the dominant cost (~17s hello). Direct kernels keep numerics identical.
    if let Some(y) = eval_elementwise_fast(op, out_shape, n, inputs) {
        return y;
    }
    // wgpu (and HostOp packed staging) store every tensor as f32-uniform,
    // including Bool masks as 0.0/1.0. Building the mini-graph with the IR's
    // native Bool/I64 dtypes makes `plan_memory` allocate 1-byte Bool slots;
    // `slice_mut` then returns `size/4` f32 lanes and
    // `arena.slice_mut(out)[..num_elements]` panics
    // (`range end index N out of range for slice of length N/4`).
    //
    // Wide dtypes (C64/C128/F64) keep their IR dtype so CPU thunks that read
    // multi-lane elements still see the right layout; lane count is
    // `size_bytes/4`.
    fn host_shape(sh: &rlx_ir::Shape) -> rlx_ir::Shape {
        match sh.dtype() {
            rlx_ir::DType::C64 | rlx_ir::DType::C128 | rlx_ir::DType::F64 => sh.clone(),
            _ => sh.clone().with_dtype(rlx_ir::DType::F32),
        }
    }
    let mut g = Graph::new("scan_eval_single_op");
    let ids: Vec<NodeId> = inputs
        .iter()
        .enumerate()
        .map(|(i, (sh, _))| {
            let sh_use = host_shape(sh);
            g.append_node(
                Op::Input {
                    name: format!("in{i}"),
                },
                vec![],
                sh_use,
                None,
            )
        })
        .collect();
    let out_use = host_shape(out_shape);
    let out = g.append_node(op.clone(), ids.clone(), out_use.clone(), None);
    g.set_outputs(vec![out]);
    let plan = rlx_opt::memory::plan_memory_aligned(&g, 16);
    let mut arena = crate::arena::Arena::from_plan(plan);
    for (i, (_, vals)) in inputs.iter().enumerate() {
        let slot = arena.slice_mut(ids[i]);
        let n = slot.len().min(vals.len());
        slot[..n].copy_from_slice(&vals[..n]);
    }
    let schedule = crate::thunk::compile_thunks(&g, &arena);
    crate::thunk::execute_thunks(&schedule, arena.raw_buf_mut());
    let n = out_use
        .size_bytes()
        .unwrap_or(0)
        .div_ceil(4)
        .max(out_use.num_elements().unwrap_or(0));
    arena.slice_mut(out)[..n].to_vec()
}

/// How element `i` of an `n`-element output reads an operand of `src_len`
/// values declared as `src`: index `(i / rep) % len`.
///
/// A plain `i % src_len` is right only when the operand is a trailing slice of
/// the output. A per-channel `[1,C,1]` against `[N,C,T]` needs the divisor, or
/// the channel walks with time — which is what wgpu's host-op replay (every
/// elementwise op on discrete NVIDIA) did to each per-channel operand. `None`
/// when no single
/// `(rep, len)` describes the broadcast; the caller then takes the
/// thunk path, which broadcasts by shape.
fn operand_index(
    out: &rlx_ir::Shape,
    src: &rlx_ir::Shape,
    src_len: usize,
    n: usize,
) -> Option<(usize, usize)> {
    if src_len == n {
        return Some((1, n));
    }
    if src_len <= 1 {
        return Some((1, 1));
    }
    if !out.is_static() || !src.is_static() {
        return None;
    }
    let (rep, len) = rlx_unfuse::simple_broadcast(out, src)?;
    (len as usize == src_len).then_some((rep as usize, len as usize))
}

fn eval_elementwise_fast(
    op: &Op,
    out_shape: &rlx_ir::Shape,
    n: usize,
    inputs: &[(rlx_ir::Shape, &[f32])],
) -> Option<Vec<f32>> {
    use crate::thunk::{apply_activation_inplace, region_binary_scalar};
    use rayon::prelude::*;
    if n == 0 {
        return Some(Vec::new());
    }
    match op {
        Op::Binary(bop) if inputs.len() == 2 => {
            let a = inputs[0].1;
            let b = inputs[1].1;
            let a_n = a.len().max(1);
            let b_n = b.len().max(1);
            let mut y = vec![0f32; n];
            if n < 4096 {
                if a_n == n && b_n == n {
                    for i in 0..n {
                        y[i] = region_binary_scalar(*bop, a[i], b[i]);
                    }
                } else if a_n == 1 && b_n == n {
                    let av = a[0];
                    for i in 0..n {
                        y[i] = region_binary_scalar(*bop, av, b[i]);
                    }
                } else if a_n == n && b_n == 1 {
                    let bv = b[0];
                    for i in 0..n {
                        y[i] = region_binary_scalar(*bop, a[i], bv);
                    }
                } else {
                    let (ar, al) = operand_index(out_shape, &inputs[0].0, a_n, n)?;
                    let (br, bl) = operand_index(out_shape, &inputs[1].0, b_n, n)?;
                    for i in 0..n {
                        y[i] = region_binary_scalar(*bop, a[(i / ar) % al], b[(i / br) % bl]);
                    }
                }
            } else if a_n == n && b_n == n {
                y.par_iter_mut().enumerate().for_each(|(i, out)| {
                    *out = region_binary_scalar(*bop, a[i], b[i]);
                });
            } else if a_n == 1 && b_n == n {
                let av = a[0];
                y.par_iter_mut().enumerate().for_each(|(i, out)| {
                    *out = region_binary_scalar(*bop, av, b[i]);
                });
            } else if a_n == n && b_n == 1 {
                let bv = b[0];
                y.par_iter_mut().enumerate().for_each(|(i, out)| {
                    *out = region_binary_scalar(*bop, a[i], bv);
                });
            } else {
                let (ar, al) = operand_index(out_shape, &inputs[0].0, a_n, n)?;
                let (br, bl) = operand_index(out_shape, &inputs[1].0, b_n, n)?;
                y.par_iter_mut().enumerate().for_each(|(i, out)| {
                    *out = region_binary_scalar(*bop, a[(i / ar) % al], b[(i / br) % bl]);
                });
            }
            Some(y)
        }
        Op::Activation(act) if inputs.len() == 1 => {
            let src = inputs[0].1;
            let mut y = if src.len() >= n {
                src[..n].to_vec()
            } else if src.len() == 1 {
                vec![src[0]; n]
            } else {
                (0..n).map(|i| src[i % src.len().max(1)]).collect()
            };
            apply_activation_inplace(&mut y, *act);
            Some(y)
        }
        Op::Where if inputs.len() == 3 => {
            let c = inputs[0].1;
            let t = inputs[1].1;
            let f = inputs[2].1;
            let (cr, cl) = operand_index(out_shape, &inputs[0].0, c.len().max(1), n)?;
            let (tr, tl) = operand_index(out_shape, &inputs[1].0, t.len().max(1), n)?;
            let (fr, fl) = operand_index(out_shape, &inputs[2].0, f.len().max(1), n)?;
            let mut y = vec![0f32; n];
            y.par_iter_mut().enumerate().for_each(|(i, out)| {
                *out = if c[(i / cr) % cl] != 0.0 {
                    t[(i / tr) % tl]
                } else {
                    f[(i / fr) % fl]
                };
            });
            Some(y)
        }
        Op::Fma if inputs.len() == 3 => {
            let a = inputs[0].1;
            let b = inputs[1].1;
            let c = inputs[2].1;
            let (ar, al) = operand_index(out_shape, &inputs[0].0, a.len().max(1), n)?;
            let (br, bl) = operand_index(out_shape, &inputs[1].0, b.len().max(1), n)?;
            let (cr, cl) = operand_index(out_shape, &inputs[2].0, c.len().max(1), n)?;
            let mut y = vec![0f32; n];
            y.par_iter_mut().enumerate().for_each(|(i, out)| {
                *out = a[(i / ar) % al].mul_add(b[(i / br) % bl], c[(i / cr) % cl]);
            });
            Some(y)
        }
        _ => None,
    }
}

/// Selectively unroll short Scans (see [`rlx_opt::control_flow::maybe_unroll_scans`]).
pub fn maybe_unroll_scans(graph: Graph, max_length: u32) -> Graph {
    rlx_opt::control_flow::maybe_unroll_scans(graph, max_length)
}

/// Run `Op::Scan` against packed f32 host buffers (value-map / CoreML /
/// OneAPI paths). Packs `[init, bcasts…, xs…]` into a contiguous byte arena,
/// executes [`execute_scan_host`], and returns the output floats.
#[allow(clippy::too_many_arguments)]
pub fn run_scan_packed_f32(
    body: &Graph,
    length: u32,
    save_trajectory: bool,
    num_bcast: usize,
    num_xs: usize,
    init: &[f32],
    bcasts: &[Vec<f32>],
    xs: &[Vec<f32>],
    out_elems: usize,
) -> Vec<f32> {
    assert_eq!(bcasts.len(), num_bcast);
    assert_eq!(xs.len(), num_xs);
    let plan = compile_scan_body(body, num_bcast, num_xs);
    // Values arrive as f32; a body input the CPU arena keeps as bytes (I8 / U8:
    // the integer matmul weights) is written as bytes, as `set_param_typed`
    // would, or its kernel reads the f32 bits.
    let input_dtypes: Vec<rlx_ir::DType> = body
        .nodes()
        .iter()
        .filter(|n| matches!(n.op, Op::Input { .. }))
        .map(|n| n.shape.dtype())
        .collect();
    let encode = |arena: &mut Vec<u8>, v: &[f32], input: usize| -> usize {
        match input_dtypes.get(input) {
            Some(rlx_ir::DType::I8) => arena.extend(v.iter().map(|&f| f as i8 as u8)),
            Some(rlx_ir::DType::U8) => arena.extend(v.iter().map(|&f| f as u8)),
            _ => {
                arena.extend(v.iter().flat_map(|f| f.to_le_bytes()));
                return v.len() * 4;
            }
        }
        v.len()
    };
    let mut arena: Vec<u8> = Vec::new();
    let init_off = arena.len();
    arena.extend(init.iter().flat_map(|f| f.to_le_bytes()));
    let mut bcast_outer: Vec<(usize, usize)> = Vec::with_capacity(num_bcast);
    for (i, v) in bcasts.iter().enumerate() {
        let off = arena.len();
        let bytes = encode(&mut arena, v, 1 + i);
        bcast_outer.push((off, bytes));
    }
    let mut xs_outer: Vec<(usize, usize)> = Vec::with_capacity(num_xs);
    for (i, v) in xs.iter().enumerate() {
        let off = arena.len();
        let total = encode(&mut arena, v, 1 + num_bcast + i);
        xs_outer.push((off, total / length as usize));
    }
    let final_off = arena.len();
    arena.resize(final_off + out_elems * 4, 0);
    let desc = ScanHostDesc {
        plan: Arc::new(plan),
        outer_init_off: init_off,
        outer_final_off: final_off,
        length,
        save_trajectory,
        xs_outer,
        bcast_outer,
    };
    unsafe {
        execute_scan_host_desc(arena.as_mut_ptr(), &desc);
    }
    arena[final_off..final_off + out_elems * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Build a [`ScanHostDesc`] from `(graph, node, |nid| byte_offset)`.
#[macro_export]
macro_rules! rlx_scan_host_desc {
    ($graph:expr, $node:expr, $byte_off:expr) => {
        $crate::thunk::scan_host_desc_from_node(&$graph, $node, $byte_off)
    };
}

/// Execute a scan against a raw byte arena from a [`ScanHostDesc`].
#[macro_export]
macro_rules! rlx_execute_scan_on_bytes {
    ($base:expr, $desc:expr) => {
        $crate::thunk::execute_scan_host_desc($base, $desc)
    };
}

/// Generic D2H → host-body → H2D staging for discrete-GPU f32 arenas.
///
/// Shared by Scan / HostOp / Spd host-fallbacks. `$on_host` receives
/// `&mut [f32]` covering the full arena (`arena_size_bytes / 4` elems).
#[macro_export]
macro_rules! rlx_arena_stage_d2h {
    (
        arena_size_bytes = $nbytes:expr,
        sync = $sync:block,
        dtoh = |$host:ident| $dtoh:block,
        on_host = |$host_mut:ident| $on_host:block,
        htod = |$host_back:ident| $htod:block $(,)?
    ) => {{
        let n_f32 = ($nbytes) / 4;
        $sync
        let mut $host = vec![0f32; n_f32];
        $dtoh
        {
            let $host_mut: &mut [f32] = &mut $host[..];
            $on_host
        }
        let $host_back = $host;
        $htod
    }};
}

/// D2H → CPU scan → H2D staging for discrete-GPU arenas.
#[macro_export]
macro_rules! rlx_scan_stage_d2h {
    (
        arena_size_bytes = $nbytes:expr,
        desc = $desc:expr,
        sync = $sync:block,
        dtoh = |$host:ident| $dtoh:block,
        htod = |$host_back:ident| $htod:block $(,)?
    ) => {
        $crate::rlx_arena_stage_d2h! {
            arena_size_bytes = $nbytes,
            sync = $sync,
            dtoh = |$host| $dtoh,
            on_host = |host_mut| {
                unsafe {
                    $crate::thunk::execute_scan_host_desc(
                        host_mut.as_mut_ptr() as *mut u8,
                        $desc,
                    );
                }
            },
            htod = |$host_back| $htod,
        }
    };
}

/// Prefer short-Scan IR unroll; leave long / checkpointed Scans intact.
#[macro_export]
macro_rules! rlx_maybe_unroll_scans {
    ($graph:expr, $max_length:expr) => {
        $crate::thunk::maybe_unroll_scans($graph, $max_length)
    };
}

#[cfg(test)]
mod tests {
    use super::eval_single_op_f32;

    /// An int8 body input given as f32 values (a GPU backend's host scan) is
    /// stored as bytes, so the body's int8 kernel reads its values.
    #[test]
    fn packed_scan_writes_int8_inputs_as_bytes() {
        use rlx_ir::infer::GraphExt;
        let f = |d: &[usize]| Shape::new(d, DType::F32);
        let mut body = rlx_ir::Graph::new("step");
        let h = body.input("h", f(&[2]));
        let w = body.input("w", Shape::new(&[2, 16], DType::I8));
        let s = body.input("s", f(&[2]));
        let x = body.input("x", f(&[16]));
        let x = body.reshape_(x, vec![1, 16]);
        let y = body.dyn_quant_matmul(x, w, s);
        let y = body.reshape_(y, vec![2]);
        let y = body.add(y, h);
        body.set_outputs(vec![y]);
        let w: Vec<f32> = (0..32).map(|i| (i as f32 * 7.0) % 255.0 - 127.0).collect();
        let x: Vec<f32> = (0..32).map(|i| (i as f32 * 0.7).sin()).collect();
        let got = super::run_scan_packed_f32(
            &body,
            2,
            false,
            2,
            1,
            &[0.0, 0.0],
            &[w.clone(), vec![0.5, 0.25]],
            std::slice::from_ref(&x),
            2,
        );
        let wq: Vec<i8> = w.iter().map(|&v| v as i8).collect();
        let mut want = [0f32; 2];
        for step in x.chunks(16) {
            let mut out = [0f32; 2];
            crate::thunk::dyn_quant_matmul(step, &wq, &[0.5, 0.25], None, &mut out, 1, 16, 2);
            want[0] += out[0];
            want[1] += out[1];
        }
        assert_eq!(got, want);
    }
    use rlx_ir::op::BinaryOp;
    use rlx_ir::{DType, Op, Shape};

    /// Broadcast by coordinates: right-align `src` under `out` and read index 0
    /// on every size-1 axis. Independent of the `(rep, len)` arithmetic.
    fn read(out: &[usize], src: &[usize], vals: &[f32], i: usize) -> f32 {
        let pad = out.len() - src.len();
        let (mut rem, mut idx, mut stride) = (i, 0, 1);
        for ax in (0..out.len()).rev() {
            let c = rem % out[ax];
            rem /= out[ax];
            if ax >= pad && src[ax - pad] != 1 {
                idx += c * stride;
                stride *= src[ax - pad];
            }
        }
        vals[idx]
    }

    fn vals(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 + 1.0) * seed).sin() * 2.0)
            .collect()
    }

    fn eval(op: Op, out: &[usize], ins: &[(&[usize], &[f32])]) -> Vec<f32> {
        let shapes: Vec<Shape> = ins.iter().map(|(d, _)| Shape::new(d, DType::F32)).collect();
        let refs: Vec<(Shape, &[f32])> = shapes
            .iter()
            .cloned()
            .zip(ins.iter().map(|(_, v)| *v))
            .collect();
        eval_single_op_f32(&op, &Shape::new(out, DType::F32), &refs)
    }

    fn assert_bits(what: &str, got: &[f32], want: impl Fn(usize) -> f32) {
        for (i, g) in got.iter().enumerate() {
            assert_eq!(
                g.to_bits(),
                want(i).to_bits(),
                "{what}: element {i}: {g} vs {}",
                want(i)
            );
        }
    }

    /// Per-channel, trailing, scalar and non-contiguous operands, below and
    /// above the 4096-element serial/parallel split.
    #[test]
    fn host_binary_broadcasts_by_shape_not_by_modulus() {
        for (out, src) in [
            (vec![2, 3, 4], vec![1, 3, 1]),
            (vec![2, 3, 4], vec![3, 1]),
            (vec![2, 3, 4], vec![3, 4]),
            (vec![2, 3, 4], vec![1]),
            (vec![2, 3, 4], vec![2, 1, 4]),
            (vec![4, 8, 3, 50], vec![1, 8, 1, 1]),
            (vec![4, 8, 3, 50], vec![4, 8, 1, 1]),
        ] {
            let n: usize = out.iter().product();
            let x = vals(n, 0.37);
            let b = vals(src.iter().product(), 1.3);
            for (swap, op) in [(false, BinaryOp::Sub), (true, BinaryOp::Div)] {
                let got = if swap {
                    eval(Op::Binary(op), &out, &[(&src, &b), (&out, &x)])
                } else {
                    eval(Op::Binary(op), &out, &[(&out, &x), (&src, &b)])
                };
                assert_bits(&format!("{op:?} {out:?} with {src:?}"), &got, |i| {
                    let (xv, bv) = (x[i], read(&out, &src, &b, i));
                    if swap { bv / xv } else { xv - bv }
                });
            }
        }
    }

    #[test]
    fn host_where_and_fma_broadcast_by_shape() {
        let out = [2usize, 3, 4];
        let ch = [1usize, 3, 1];
        let x = vals(24, 0.37);
        let y = vals(24, 0.71);
        let c = vec![1.0f32, 0.0, 1.0];
        let k = vals(3, 1.9);
        let got = eval(Op::Where, &out, &[(&ch, &c), (&out, &x), (&out, &y)]);
        assert_bits("where", &got, |i| {
            if read(&out, &ch, &c, i) != 0.0 {
                x[i]
            } else {
                y[i]
            }
        });
        let got = eval(Op::Fma, &out, &[(&out, &x), (&ch, &k), (&out, &y)]);
        assert_bits("fma", &got, |i| x[i].mul_add(read(&out, &ch, &k, i), y[i]));
    }
}
