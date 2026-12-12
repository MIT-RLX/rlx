// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Export a forward graph and its weights as a **standalone WGSL compute
//! shader**: train in RLX, then run the network inside a renderer, a browser
//! or anything else with WebGPU, with no RLX at run time.
//!
//! ```
//! use rlx_ir::{DType, Graph, Shape};
//! use rlx_shader::{ExportOptions, export_wgsl};
//!
//! let mut g = Graph::new("net");
//! let x = g.input("x", Shape::new(&[1, 3, 16, 16], DType::F32));
//! let w = g.param("w", Shape::new(&[8, 3, 3, 3], DType::F32));
//! let y = g.conv2d(x, w, [3, 3], [1, 1], [1, 1], [1, 1], 1);
//! g.set_outputs(vec![y]);
//!
//! let weights = vec![0.1f32; 8 * 3 * 3 * 3];
//! let m = export_wgsl(&g, &[("w", &weights)], &ExportOptions::default()).unwrap();
//! assert_eq!(m.passes.len(), 1);
//! assert_eq!(m.outputs[0].shape, vec![1, 8, 16, 16]);
//! ```
//!
//! # What comes out
//!
//! A [`ShaderModule`]: the WGSL source, one compute entry point per op in the
//! order to dispatch them ([`ShaderModule::passes`]), the weights as one flat
//! `f32` array, and where each input and output lives. The module binds two
//! storage buffers in group 0:
//!
//! | binding | | |
//! |---|---|---|
//! | 0 | `rlx_weights: array<f32>` | read-only; [`ShaderModule::weights`] (absent with [`WeightStorage::Inline`] or no weights) |
//! | 1 | `rlx_arena: array<f32>` | read-write, [`ShaderModule::arena_len`] floats: inputs, intermediates and outputs |
//!
//! Two bindings keep it inside the smallest WebGPU limits (four storage
//! buffers a stage on downlevel devices). Build one explicit bind group
//! layout with both and share it across every pass: an automatic layout
//! lists only what each entry point reads. The host writes each input at its
//! [`TensorSlot::offset`], dispatches every pass in order with its
//! [`Pass::workgroups`] (one compute pass is enough: WebGPU orders storage
//! writes between dispatches), and reads the outputs back from theirs.
//! [`ShaderModule::manifest_json`] says all of that as data.
//!
//! Intermediates share the arena by lifetime: a tensor's space is reused once
//! its last reader has run, so a U-Net needs a few of its activations at once,
//! not all of them.
//!
//! # Exactness
//!
//! Activations and binary ops are rendered from [`rlxsl`], the source every
//! GPU backend's kernels come from, with its correctly rounded division and
//! transcendentals, and average pooling divides by the elements a window
//! really covers, as the CPU backend does. Convolutions sum in a fixed order
//! that differs from the CPU backend's blocked kernels, so results agree to
//! rounding, not bit for bit (`tests/parity.rs` measures it).
//!
//! # Scope
//!
//! Static shapes, `f32` throughout, and the ops an image network is built
//! from: `Input`, `Param`, `Constant`, `Conv` (2-D, any stride, padding,
//! dilation and groups, optional bias input), `ConvTranspose2d`, `Pool`
//! (2-D max, mean, sum), `ResizeNearest2x`, `Activation`, `Binary` (with
//! broadcasting), `Clamp`, `Concat`, `Transpose`, `Reshape` and
//! `StopGradient`. Anything else is an [`ExportError::Unsupported`] naming
//! the node, never a silently wrong shader.
//!
//! # Size
//!
//! Shapes are baked into the code, unless [`ExportOptions::dynamic_size`]:
//! then the height and width of the graph's 4-D inputs come from a uniform
//! (binding 2, `vec2<u32>`, width then height), every image tensor's size is
//! an expression of them, and the graph as built is the largest size it
//! will be run at. One export serves every frame size up to that — a
//! renderer's whole range of resolutions. Reshapes, transposes and concats
//! along a run-time size cannot follow one and are refused.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use rlx_ir::op::{Activation, BinaryOp, ReduceOp};
use rlx_ir::{DType, Dim, Graph, Node, Op};
use rlxsl::Lang;

/// How the weights reach the shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightStorage {
    /// A read-only storage buffer at binding 0, filled from
    /// [`ShaderModule::weights`]. Any size.
    #[default]
    Buffer,
    /// Baked into the source as a `const` array: one self-contained file,
    /// for small networks (every weight is a literal the shader compiler
    /// parses, and some compilers slow down past a few thousand).
    Inline,
}

/// Options for [`export_wgsl`].
#[derive(Debug, Clone)]
pub struct ExportOptions {
    /// Where the weights live.
    pub weights: WeightStorage,
    /// Invocations a workgroup (`@workgroup_size`). 64 suits every GPU.
    pub workgroup_size: u32,
    /// Prefix of every entry point, so two exported networks can share a
    /// module.
    pub entry_prefix: String,
    /// Use the plain WGSL builtins (`/`, `exp`, `tanh`, …) instead of the
    /// correctly rounded helpers: a little faster, up to a few ULP off.
    pub fast_math: bool,
    /// Read the height and width of the graph's 4-D inputs from a uniform
    /// at run time (binding 2, `vec2<u32>`: width, height) instead of baking
    /// them in. The graph's own sizes are the largest it will be given: the
    /// arena is planned for them, and the passes are dispatched for them
    /// (invocations past the real size return at once). One export then
    /// runs at every resolution up to that.
    pub dynamic_size: bool,
    /// Run same-size convolutions (stride 1, no dilation, one group, an odd
    /// kernel up to 5, at most 64 outputs) as tiles: a workgroup loads an
    /// 8×8 tile of the input and its border into workgroup memory, eight
    /// channels at a time, and each invocation keeps every output channel of
    /// its pixel in registers — each input read once per tile instead of once
    /// per output channel and tap. Needs a `workgroup_size` of 64.
    pub tiled_conv: bool,
    /// Tiled convolutions in 16-bit floats: the input tile and each chunk's
    /// weights in workgroup memory as `f16`, products summed in `f16` over a
    /// chunk (at most 8 channels × the taps) and the chunks in `f32`. Needs
    /// the device's `shader-f16` feature; every other pass stays `f32`.
    pub f16: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            weights: WeightStorage::Buffer,
            workgroup_size: 64,
            entry_prefix: "rlx_".into(),
            fast_math: false,
            dynamic_size: false,
            tiled_conv: true,
            f16: false,
        }
    }
}

/// Why a graph could not be exported.
#[derive(Debug, Clone, PartialEq)]
pub enum ExportError {
    /// An op this exporter has no shader for.
    Unsupported { node: u32, op: String },
    /// A dynamic dimension: shapes are baked into the shader.
    DynamicShape { node: u32 },
    /// A tensor that is not `f32`.
    DType { node: u32, dtype: DType },
    /// A parameter with no values, or the wrong number of them.
    Weights {
        name: String,
        expected: usize,
        got: Option<usize>,
    },
    /// A weight that cannot be written as a WGSL literal (with
    /// [`WeightStorage::Inline`]).
    NonFinite { name: String },
    /// An op whose attributes this exporter does not cover.
    Attribute { node: u32, what: String },
}

impl std::fmt::Display for ExportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported { node, op } => write!(f, "node {node}: no shader for {op}"),
            Self::DynamicShape { node } => write!(
                f,
                "node {node}: dynamic shape (shapes are baked into the shader)"
            ),
            Self::DType { node, dtype } => {
                write!(f, "node {node}: {dtype:?} tensor (the shader is f32)")
            }
            Self::Weights {
                name,
                expected,
                got: Some(got),
            } => {
                write!(f, "parameter {name}: {got} values for {expected} elements")
            }
            Self::Weights { name, .. } => write!(f, "parameter {name}: no values given"),
            Self::NonFinite { name } => {
                write!(f, "{name}: a non-finite weight has no WGSL literal")
            }
            Self::Attribute { node, what } => write!(f, "node {node}: {what}"),
        }
    }
}

impl std::error::Error for ExportError {}

/// One compute dispatch.
#[derive(Debug, Clone, PartialEq)]
pub struct Pass {
    /// The entry point.
    pub entry: String,
    /// The graph node it computes.
    pub node: u32,
    /// What it computes, for logs.
    pub op: String,
    /// Output elements, one invocation each.
    pub invocations: u32,
    /// Workgroups to dispatch (`x × y`, spread over two axes past 65535).
    pub workgroups: [u32; 3],
}

/// Where a graph input or output lives in the arena.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorSlot {
    pub name: String,
    /// In floats from the start of `rlx_arena`.
    pub offset: usize,
    pub shape: Vec<usize>,
}

impl TensorSlot {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// An exported network. See the [crate docs](crate).
#[derive(Debug, Clone)]
pub struct ShaderModule {
    pub wgsl: String,
    pub passes: Vec<Pass>,
    /// Binding 0's contents (empty with [`WeightStorage::Inline`]).
    pub weights: Vec<f32>,
    /// Binding 1's size in floats.
    pub arena_len: usize,
    pub inputs: Vec<TensorSlot>,
    pub outputs: Vec<TensorSlot>,
    pub workgroup_size: u32,
    /// With [`ExportOptions::dynamic_size`]: the largest `[width, height]`
    /// the uniform may say. Inputs and outputs are then laid out at the real
    /// size, contiguous from their offsets.
    pub dynamic_size: Option<[usize; 2]>,
}

impl ShaderModule {
    /// The dispatch plan as JSON: bindings, passes, inputs and outputs —
    /// enough for a host in any language to run the shader.
    pub fn manifest_json(&self) -> String {
        let slot = |s: &TensorSlot| {
            format!(
                "{{\"name\":{},\"offset\":{},\"shape\":{:?}}}",
                json_str(&s.name),
                s.offset,
                s.shape
            )
        };
        let slots = |v: &[TensorSlot]| v.iter().map(slot).collect::<Vec<_>>().join(",");
        let passes = self
            .passes
            .iter()
            .map(|p| {
                format!(
                    "{{\"entry\":{},\"node\":{},\"op\":{},\"invocations\":{},\"workgroups\":{:?}}}",
                    json_str(&p.entry),
                    p.node,
                    json_str(&p.op),
                    p.invocations,
                    p.workgroups
                )
            })
            .collect::<Vec<_>>()
            .join(",\n    ");
        format!(
            "{{\n  \"format\": \"rlx-shader/1\",\n  \"workgroup_size\": {},\n  \"bindings\": {{\"weights\": {}, \"arena\": 1, \"size\": {}}},\n  \"dynamic_size\": {},\n  \"weights_len\": {},\n  \"arena_len\": {},\n  \"inputs\": [{}],\n  \"outputs\": [{}],\n  \"passes\": [\n    {}\n  ]\n}}\n",
            self.workgroup_size,
            if self.weights.is_empty() { "null" } else { "0" },
            if self.dynamic_size.is_some() {
                "2"
            } else {
                "null"
            },
            self.dynamic_size
                .map_or("null".to_string(), |[w, h]| format!(
                    "{{\"max\": [{w}, {h}]}}"
                )),
            self.weights.len(),
            self.arena_len,
            slots(&self.inputs),
            slots(&self.outputs),
            passes
        )
    }

    /// The weights as little-endian bytes, for a file or a buffer upload.
    pub fn weights_le_bytes(&self) -> Vec<u8> {
        self.weights.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
}

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// Where a tensor's values are read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Loc {
    Arena(usize),
    Weights(usize),
}

impl Loc {
    fn at(self, index: &str) -> String {
        match self {
            Loc::Arena(o) => format!("rlx_arena[{o}u + {index}]"),
            Loc::Weights(o) => format!("rlx_weights[{o}u + {index}]"),
        }
    }
}

/// First-fit allocation over the arena, by float offset.
#[derive(Default)]
struct Arena {
    free: Vec<(usize, usize)>,
    top: usize,
}

impl Arena {
    fn alloc(&mut self, len: usize) -> usize {
        let len = len.max(1);
        if let Some(k) = self.free.iter().position(|&(_, l)| l >= len) {
            let (off, l) = self.free[k];
            if l == len {
                self.free.remove(k);
            } else {
                self.free[k] = (off + len, l - len);
            }
            return off;
        }
        let off = self.top;
        self.top += len;
        off
    }

    fn release(&mut self, off: usize, len: usize) {
        self.free.push((off, len.max(1)));
        self.free.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(self.free.len());
        for &(o, l) in &self.free {
            match merged.last_mut() {
                Some((po, pl)) if *po + *pl == o => *pl += l,
                _ => merged.push((o, l)),
            }
        }
        // Space at the top goes back to the top, so the arena ends where its
        // highest live tensor does.
        if let Some(&(o, l)) = merged.last() {
            if o + l == self.top {
                self.top = o;
                merged.pop();
            }
        }
        self.free = merged;
    }
}

/// Where a convolution reads its input: a tensor, or a function of
/// `(n, channel, y, x)` (a concat it reads in place).
enum Source {
    Tensor(Loc),
    Read(String),
}

/// A convolution with its bias add, and maybe the activation after it,
/// computed in its pass (`last` is the node whose tensor it writes).
struct Fused {
    bias: u32,
    act: Option<Activation>,
    last: u32,
}

/// A node's sizes at their largest — what the arena is planned for.
fn dims(node: &Node) -> Result<Vec<usize>, ExportError> {
    if node.shape.dtype() != DType::F32 {
        return Err(ExportError::DType {
            node: node.id.0,
            dtype: node.shape.dtype(),
        });
    }
    node.shape
        .dims()
        .iter()
        .map(|d| match d {
            Dim::Static(n) => Ok(*n),
            Dim::Dynamic(_) => Err(ExportError::DynamicShape { node: node.id.0 }),
        })
        .collect()
}

// ---- sizes as WGSL `u32` expressions ----
//
// Every size the generated code uses is a string: a literal (`64u`) when it
// is fixed, or an expression over `rlx_size` when the graph's height and
// width come at run time. Literals are folded here, so a static export reads
// exactly as one written with numbers.

fn u(n: usize) -> String {
    format!("{n}u")
}

fn literal(s: &str) -> Option<usize> {
    s.strip_suffix('u').and_then(|n| n.parse().ok())
}

/// The product of `parts`, literals folded.
fn prod(parts: &[String]) -> String {
    let mut k = 1usize;
    let mut sym = Vec::new();
    for p in parts {
        match literal(p) {
            Some(n) => k *= n,
            None => sym.push(p.clone()),
        }
    }
    if sym.is_empty() {
        return u(k);
    }
    if k != 1 {
        sym.push(u(k));
    }
    format!("({})", sym.join(" * "))
}

/// `f` of a size: folded when it is a literal, `expr` of it otherwise.
fn map_size(h: &str, f: impl Fn(usize) -> usize, expr: impl Fn(&str) -> String) -> String {
    match literal(h) {
        Some(n) => u(f(n)),
        None => expr(h),
    }
}

/// The size after a window that adds `a = 2·pad − dilation·(kernel − 1)`
/// and strides by `s`: `⌊(h + a − 1) / s⌋ + 1`, written as `(h + a − 1 + s) / s`
/// — and as `h + a` at stride 1 — so that equal sizes are equal strings (a
/// padded 3×3 convolution is `h`, a 2×2 pool `h / 2`).
fn window_size(h: &str, a: isize, s: usize) -> String {
    let add = |h: &str, c: isize| match c {
        0 => h.to_string(),
        c if c > 0 => format!("({h} + {c}u)"),
        c => format!("({h} - {}u)", -c),
    };
    match literal(h) {
        Some(n) => u(((n as isize + a - 1) as usize) / s + 1),
        None if s == 1 => add(h, a),
        None => format!("({} / {s}u)", add(h, a - 1 + s as isize)),
    }
}

/// Twice a size; twice `x / 2` is `x` (pooled exactly — a run-time size
/// must divide by every pooling's stride).
fn doubled(h: &str) -> String {
    match literal(h) {
        Some(n) => u(n * 2),
        None => match h.strip_prefix('(').and_then(|r| r.strip_suffix(" / 2u)")) {
            Some(inner) => inner.to_string(),
            None => format!("({h} * 2u)"),
        },
    }
}

fn strides(d: &[String]) -> Vec<String> {
    (0..d.len()).map(|k| prod(&d[k + 1..])).collect()
}

/// `let d0 = …; let d1 = …;` — the multi-index of flat `i` in `d`.
fn unravel(d: &[String], out: &mut String) {
    let s = strides(d);
    for (k, (n, st)) in d.iter().zip(&s).enumerate() {
        if k == 0 {
            let _ = writeln!(out, "    let d0 = i / {st};");
        } else {
            let _ = writeln!(out, "    let d{k} = (i / {st}) % {n};");
        }
    }
}

/// A WGSL `f32` literal (finite values only).
fn lit(v: f32) -> String {
    let s = format!("{v:?}");
    if s.contains('.') || s.contains('e') {
        s
    } else {
        format!("{s}.0")
    }
}

fn bit_name(a: Activation) -> String {
    format!("{a:?}").to_lowercase()
}

fn at(v: &[usize], k: usize, default: usize) -> usize {
    v.get(k).copied().unwrap_or(default)
}

/// Export `graph` (forward only) with the values of its parameters.
///
/// `params` gives each `Param` node's values by name, row-major in the
/// node's shape. Constants come from the graph itself.
pub fn export_wgsl(
    graph: &Graph,
    params: &[(&str, &[f32])],
    opts: &ExportOptions,
) -> Result<ShaderModule, ExportError> {
    let wg = opts.workgroup_size.max(1);
    let by_name: HashMap<&str, &[f32]> = params.iter().copied().collect();
    let nodes = graph.nodes();
    let index: HashMap<u32, usize> = nodes.iter().enumerate().map(|(k, n)| (n.id.0, k)).collect();
    let node = |id: rlx_ir::NodeId| &nodes[index[&id.0]];

    // Aliases (reshape and the like read the same memory) resolve to the
    // tensor that owns it, and each owner lives until its last reader.
    let mut root: HashMap<u32, u32> = HashMap::new();
    for n in nodes {
        let r = match &n.op {
            Op::Reshape { .. } | Op::StopGradient => root[&n.inputs[0].0],
            _ => n.id.0,
        };
        root.insert(n.id.0, r);
    }
    let mut last_use: HashMap<u32, usize> = HashMap::new();
    for (k, n) in nodes.iter().enumerate() {
        for i in &n.inputs {
            let r = root[&i.0];
            let e = last_use.entry(r).or_insert(k);
            *e = (*e).max(k);
        }
    }
    for o in &graph.outputs {
        last_use.insert(root[&o.0], usize::MAX);
    }

    // Fusion: a convolution whose one reader adds a per-channel bias, and
    // that sum's one reader an activation, run as one pass writing the
    // activation's tensor — none of the intermediates exist, and a network
    // built of conv–bias–activation needs a third of the passes.
    let is_output: HashSet<u32> = graph.outputs.iter().map(|o| o.0).collect();
    let mut users: HashMap<u32, Vec<u32>> = HashMap::new();
    for n in nodes {
        for i in &n.inputs {
            users.entry(i.0).or_default().push(n.id.0);
        }
    }
    let only_user = |id: u32| match users.get(&id) {
        Some(v) if v.len() == 1 && !is_output.contains(&id) => Some(v[0]),
        _ => None,
    };
    let mut fused: HashMap<u32, Fused> = HashMap::new();
    let mut skip: HashSet<u32> = HashSet::new();
    for (k, n) in nodes.iter().enumerate() {
        if !matches!(n.op, Op::Conv { .. }) || n.inputs.len() != 2 || n.shape.rank() != 4 {
            continue;
        }
        let Some(add) = only_user(n.id.0) else {
            continue;
        };
        let add_node = node(rlx_ir::NodeId(add));
        if add_node.op != Op::Binary(BinaryOp::Add) {
            continue;
        }
        let other = if add_node.inputs[0].0 == n.id.0 {
            add_node.inputs[1]
        } else {
            add_node.inputs[0]
        };
        let bias = node(other);
        let channels = dims(n)?[1];
        if !matches!(bias.op, Op::Param { .. } | Op::Constant { .. })
            || index[&other.0] > k
            || dims(bias)? != [1, channels, 1, 1]
        {
            continue;
        }
        let mut f = Fused {
            bias: other.0,
            act: None,
            last: add,
        };
        skip.insert(add);
        if let Some(next) = only_user(add) {
            if let Op::Activation(act) = node(rlx_ir::NodeId(next)).op {
                f.act = Some(act);
                f.last = next;
                skip.insert(next);
            }
        }
        fused.insert(n.id.0, f);
    }
    // A channel concat read by one convolution is not built: the convolution
    // reads each channel from the tensor it is in, which stay alive until
    // then. The concat is a decoder's largest tensor.
    let mut virtual_cat: HashSet<u32> = HashSet::new();
    let mut virtual_resize: HashSet<u32> = HashSet::new();
    for n in nodes {
        let (Op::Concat { axis: 1 }, 4) = (&n.op, n.shape.rank()) else {
            continue;
        };
        let Some(reader) = only_user(n.id.0) else {
            continue;
        };
        let reader_node = node(rlx_ir::NodeId(reader));
        if !matches!(reader_node.op, Op::Conv { .. }) || reader_node.inputs[0].0 != n.id.0 {
            continue;
        }
        virtual_cat.insert(n.id.0);
        skip.insert(n.id.0);
        let at = index[&reader];
        for i in &n.inputs {
            // A 2× upsample read only here is read in place too: its input
            // at half the coordinates.
            let up = node(*i);
            let read = if up.op == Op::ResizeNearest2x && only_user(i.0) == Some(n.id.0) {
                virtual_resize.insert(i.0);
                skip.insert(i.0);
                up.inputs[0]
            } else {
                *i
            };
            let e = last_use.entry(root[&read.0]).or_insert(at);
            *e = (*e).max(at);
        }
    }

    // The largest spatial size, from the first 4-D input, when it is given at
    // run time.
    let dynamic = if opts.dynamic_size {
        let first = nodes
            .iter()
            .find(|n| matches!(n.op, Op::Input { .. }) && n.shape.rank() == 4)
            .ok_or(ExportError::Attribute {
                node: 0,
                what: "dynamic_size needs a 4-D (NCHW) input".into(),
            })?;
        let d = dims(first)?;
        Some([d[3], d[2]])
    } else {
        None
    };

    let mut weights: Vec<f32> = Vec::new();
    let mut loc: HashMap<u32, Loc> = HashMap::new();
    let mut sym: HashMap<u32, Vec<String>> = HashMap::new();
    let mut arena = Arena::default();
    let mut arena_len = 0usize;
    let mut inputs = Vec::new();
    let mut passes = Vec::new();
    let mut body = String::new();
    let mut helpers: Vec<(String, String)> = Vec::new();
    let mut helper = |name: String, src: String| {
        if !helpers.iter().any(|(n, _)| *n == name) {
            helpers.push((name.clone(), src));
        }
        name
    };
    let fixed = |d: &[usize]| d.iter().map(|&n| u(n)).collect::<Vec<_>>();
    let not_dynamic = |id: u32, what: &str| ExportError::Attribute {
        node: id,
        what: format!("{what} of a run-time size"),
    };

    for (k, n) in nodes.iter().enumerate() {
        let id = n.id.0;
        let out_d = dims(n)?;
        let total: usize = out_d.iter().product();
        let input_loc = |j: usize| loc[&n.inputs[j].0];
        let input_dims = |j: usize| dims(node(n.inputs[j]));
        let input_sym = |j: usize| sym[&n.inputs[j].0].clone();
        let is_dynamic = |s: &[String]| s.iter().any(|d| literal(d).is_none());
        if skip.contains(&id) {
            // Computed by the convolution it was fused into.
            continue;
        }

        // Tensors with no pass of their own.
        match &n.op {
            Op::Input { name } => {
                let off = arena.alloc(total);
                arena_len = arena_len.max(arena.top);
                loc.insert(id, Loc::Arena(off));
                let s = match dynamic {
                    Some([mw, mh]) if out_d.len() == 4 => {
                        // The first 4-D input's size, or a whole fraction of
                        // it (a half-resolution input beside a full one).
                        let ratio = |big: usize, small: usize| {
                            (small > 0 && big % small == 0).then(|| big / small)
                        };
                        match (ratio(mw, out_d[3]), ratio(mh, out_d[2])) {
                            (Some(kx), Some(ky)) if kx == ky => {
                                let at = |axis: &str| {
                                    if kx == 1 {
                                        format!("rlx_size.{axis}")
                                    } else {
                                        format!("(rlx_size.{axis} / {kx}u)")
                                    }
                                };
                                vec![u(out_d[0]), u(out_d[1]), at("y"), at("x")]
                            }
                            _ => {
                                return Err(ExportError::Attribute {
                                    node: id,
                                    what: "4-D inputs whose sizes are not whole fractions of the first's under dynamic_size".into(),
                                });
                            }
                        }
                    }
                    _ => fixed(&out_d),
                };
                sym.insert(id, s);
                inputs.push(TensorSlot {
                    name: name.clone(),
                    offset: off,
                    shape: out_d,
                });
                // The host writes inputs before the first pass; past its
                // last reader an input's space is free like any other (it
                // was allocated first, so nothing before can overlap it).
                continue;
            }
            Op::Param { name } => {
                let v = by_name
                    .get(name.as_str())
                    .ok_or_else(|| ExportError::Weights {
                        name: name.clone(),
                        expected: total,
                        got: None,
                    })?;
                if v.len() != total {
                    return Err(ExportError::Weights {
                        name: name.clone(),
                        expected: total,
                        got: Some(v.len()),
                    });
                }
                if opts.weights == WeightStorage::Inline && v.iter().any(|x| !x.is_finite()) {
                    return Err(ExportError::NonFinite { name: name.clone() });
                }
                loc.insert(id, Loc::Weights(weights.len()));
                sym.insert(id, fixed(&out_d));
                weights.extend_from_slice(v);
                continue;
            }
            Op::Constant { data } => {
                let v: Vec<f32> = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                if v.len() != total {
                    return Err(ExportError::Attribute {
                        node: id,
                        what: format!("constant holds {} values for {total} elements", v.len()),
                    });
                }
                if opts.weights == WeightStorage::Inline && v.iter().any(|x| !x.is_finite()) {
                    return Err(ExportError::NonFinite {
                        name: format!("constant {id}"),
                    });
                }
                loc.insert(id, Loc::Weights(weights.len()));
                sym.insert(id, fixed(&out_d));
                weights.extend_from_slice(&v);
                continue;
            }
            Op::StopGradient => {
                loc.insert(id, input_loc(0));
                sym.insert(id, input_sym(0));
                continue;
            }
            Op::Reshape { .. } => {
                if is_dynamic(&input_sym(0)) {
                    return Err(not_dynamic(id, "a reshape"));
                }
                loc.insert(id, input_loc(0));
                sym.insert(id, fixed(&out_d));
                continue;
            }
            _ => {}
        }

        let out = arena.alloc(total);
        arena_len = arena_len.max(arena.top);
        let o = Loc::Arena(out);
        let mut code = String::new();
        let op_name: String;
        let od: Vec<String>;
        // A pass that writes its own entry point (a tiled convolution), and
        // the invocations it is dispatched for at the largest size.
        let mut whole: Option<(String, usize)> = None;

        match &n.op {
            Op::Activation(act) => {
                let f = activation_helper(*act, &mut helper);
                op_name = format!("Activation({act:?})");
                od = input_sym(0);
                let _ = writeln!(code, "    {} = {f}({});", o.at("i"), input_loc(0).at("i"));
            }
            Op::Clamp { min, max } => {
                op_name = "Clamp".into();
                od = input_sym(0);
                let _ = writeln!(
                    code,
                    "    {} = min(max({}, {}), {});",
                    o.at("i"),
                    input_loc(0).at("i"),
                    lit(*min),
                    lit(*max)
                );
            }
            Op::Binary(b) => {
                let f = binary_helper(*b, &mut helper);
                op_name = format!("Binary({b:?})");
                let (am, bm) = (input_dims(0)?, input_dims(1)?);
                let (asym, bsym) = (input_sym(0), input_sym(1));
                // Each output axis takes its size from an input that is not
                // broadcast along it.
                let mut d = Vec::with_capacity(out_d.len());
                for (ax, &m) in out_d.iter().enumerate() {
                    let pick = |dm: &[usize], ds: &[String]| {
                        let lead = out_d.len() - dm.len();
                        (ax >= lead && dm[ax - lead] != 1).then(|| ds[ax - lead].clone())
                    };
                    let (pa, pb) = (pick(&am, &asym), pick(&bm, &bsym));
                    d.push(match (pa, pb) {
                        (Some(x), Some(y)) if x != y => {
                            return Err(ExportError::Attribute {
                                node: id,
                                what: format!("operands of sizes {x} and {y}"),
                            });
                        }
                        (Some(x), _) | (None, Some(x)) => x,
                        (None, None) => u(m),
                    });
                }
                od = d;
                unravel(&od, &mut code);
                let a = broadcast_index(&od, &am, &asym);
                let bi = broadcast_index(&od, &bm, &bsym);
                let _ = writeln!(
                    code,
                    "    {} = {f}({}, {});",
                    o.at("i"),
                    input_loc(0).at(&a),
                    input_loc(1).at(&bi)
                );
            }
            Op::Conv {
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
            } => {
                if kernel_size.len() != 2 || out_d.len() != 4 {
                    return Err(ExportError::Attribute {
                        node: id,
                        what: "only 2-D convolution".into(),
                    });
                }
                let plan = fused.get(&id);
                op_name = match plan {
                    Some(Fused { act: Some(a), .. }) => format!("Conv+bias+Activation({a:?})"),
                    Some(_) => "Conv+bias".into(),
                    None => "Conv".into(),
                };
                let (s0, p0, d0) = (at(stride, 0, 1), at(padding, 0, 0), at(dilation, 0, 1));
                let (s1, p1, d1) = (at(stride, 1, 1), at(padding, 1, 0), at(dilation, 1, 1));
                let x = if virtual_cat.contains(&n.inputs[0].0) {
                    let cat = node(n.inputs[0]);
                    let first = cat.inputs[0];
                    let mut d = if virtual_resize.contains(&first.0) {
                        let b = &sym[&node(first).inputs[0].0];
                        vec![b[0].clone(), b[1].clone(), doubled(&b[2]), doubled(&b[3])]
                    } else {
                        sym[&first.0].clone()
                    };
                    d[1] = u(dims(cat)?[1]);
                    d
                } else {
                    input_sym(0)
                };
                let out_size = |h: &str, p: usize, d: usize, k: usize, s: usize| {
                    window_size(h, 2 * p as isize - (d * (k - 1)) as isize, s)
                };
                od = vec![
                    x[0].clone(),
                    u(out_d[1]),
                    out_size(&x[2], p0, d0, kernel_size[0], s0),
                    out_size(&x[3], p1, d1, kernel_size[1], s1),
                ];
                let wd = input_dims(1)?;
                let bias = match plan {
                    Some(f) => Some(loc[&f.bias]),
                    None => (n.inputs.len() > 2).then(|| input_loc(2)),
                };
                let act = plan
                    .and_then(|f| f.act)
                    .map(|a| activation_helper(a, &mut helper));
                let source = if virtual_cat.contains(&n.inputs[0].0) {
                    let cat = node(n.inputs[0]);
                    let name = format!("rlx_cat_n{}", cat.id.0);
                    let mut body = format!("fn {name}(n: u32, c: u32, y: u32, x: u32) -> f32 {{\n");
                    let mut start = 0usize;
                    for (j, src) in cat.inputs.iter().enumerate() {
                        let len = dims(node(*src))?[1];
                        let read = if virtual_resize.contains(&src.0) {
                            let base = node(*src).inputs[0];
                            let sd = &sym[&base.0];
                            loc[&base.0].at(&format!(
                                "((n * {} + c - {start}u) * {} + y / 2u) * {} + x / 2u",
                                sd[1], sd[2], sd[3]
                            ))
                        } else {
                            let sd = &sym[&src.0];
                            loc[&src.0].at(&format!(
                                "((n * {} + c - {start}u) * {} + y) * {} + x",
                                sd[1], sd[2], sd[3]
                            ))
                        };
                        if j + 1 == cat.inputs.len() {
                            let _ = writeln!(body, "    return {read};");
                        } else {
                            let _ = writeln!(
                                body,
                                "    if (c < {}u) {{ return {read}; }}",
                                start + len
                            );
                        }
                        start += len;
                    }
                    body.push_str("}\n");
                    Source::Read(helper(name, body))
                } else {
                    Source::Tensor(input_loc(0))
                };
                let k0 = kernel_size[0];
                let tiled = opts.tiled_conv
                    && wg == 64
                    && (s0, s1, d0, d1, *groups) == (1, 1, 1, 1, 1)
                    && k0 == kernel_size[1]
                    && k0 % 2 == 1
                    && k0 <= 5
                    && (p0, p1) == (k0 / 2, k0 / 2)
                    && wd[0] <= 64;
                if tiled {
                    let entry = format!("{}n{id}", opts.entry_prefix);
                    whole = Some(conv_tiled(
                        &entry,
                        id,
                        o,
                        &source,
                        input_loc(1),
                        bias,
                        act.as_deref(),
                        &x,
                        &od,
                        [out_d[0], wd[0], wd[1], k0, out_d[2], out_d[3]],
                        opts.f16,
                    ));
                } else {
                    conv(
                        &mut code,
                        o,
                        &source,
                        input_loc(1),
                        bias,
                        act.as_deref(),
                        &x,
                        &wd,
                        &od,
                        kernel_size,
                        [s0, s1, p0, p1, d0, d1],
                        *groups,
                    );
                }
            }
            Op::ConvTranspose2d {
                kernel_size,
                stride,
                padding,
                dilation,
                output_padding,
                groups,
            } => {
                if out_d.len() != 4 {
                    return Err(ExportError::Attribute {
                        node: id,
                        what: "only 2-D transposed convolution".into(),
                    });
                }
                op_name = "ConvTranspose2d".into();
                let (s0, p0, d0) = (at(stride, 0, 1), at(padding, 0, 0), at(dilation, 0, 1));
                let (s1, p1, d1) = (at(stride, 1, 1), at(padding, 1, 0), at(dilation, 1, 1));
                let x = input_sym(0);
                let out_size = |h: &str, s: usize, p: usize, d: usize, k: usize, op: usize| {
                    let add = (d * (k - 1) + op + 1) as isize - 2 * p as isize;
                    map_size(
                        h,
                        |n| ((n as isize - 1) * s as isize + add) as usize,
                        |h| format!("((({h}) - 1u) * {s}u + {add}u)").replace("+ -", "- "),
                    )
                };
                od = vec![
                    x[0].clone(),
                    u(out_d[1]),
                    out_size(&x[2], s0, p0, d0, kernel_size[0], at(output_padding, 0, 0)),
                    out_size(&x[3], s1, p1, d1, kernel_size[1], at(output_padding, 1, 0)),
                ];
                let wd = input_dims(1)?;
                let bias = (n.inputs.len() > 2).then(|| input_loc(2));
                conv_transpose(
                    &mut code,
                    o,
                    input_loc(0),
                    input_loc(1),
                    bias,
                    &x,
                    &wd,
                    &od,
                    kernel_size,
                    [s0, s1, p0, p1, d0, d1],
                    *groups,
                );
            }
            Op::Pool {
                kind,
                kernel_size,
                stride,
                padding,
            } => {
                if kernel_size.len() != 2 || out_d.len() != 4 {
                    return Err(ExportError::Attribute {
                        node: id,
                        what: "only 2-D pooling".into(),
                    });
                }
                if !matches!(kind, ReduceOp::Max | ReduceOp::Mean | ReduceOp::Sum) {
                    return Err(ExportError::Attribute {
                        node: id,
                        what: format!("{kind:?} pooling"),
                    });
                }
                op_name = format!("Pool({kind:?})");
                let x = input_sym(0);
                let (s0, p0, s1, p1) = (
                    at(stride, 0, 1),
                    at(padding, 0, 0),
                    at(stride, 1, 1),
                    at(padding, 1, 0),
                );
                let out_size = |h: &str, p: usize, k: usize, s: usize| {
                    window_size(h, 2 * p as isize - (k as isize - 1), s)
                };
                od = vec![
                    x[0].clone(),
                    x[1].clone(),
                    out_size(&x[2], p0, kernel_size[0], s0),
                    out_size(&x[3], p1, kernel_size[1], s1),
                ];
                pool(
                    &mut code,
                    o,
                    input_loc(0),
                    &x,
                    &od,
                    *kind,
                    kernel_size,
                    [s0, s1, p0, p1],
                    padding.iter().all(|&p| p == 0),
                );
            }
            Op::ResizeNearest2x => {
                op_name = "ResizeNearest2x".into();
                let x = input_sym(0);
                od = vec![x[0].clone(), x[1].clone(), doubled(&x[2]), doubled(&x[3])];
                let _ = writeln!(code, "    let ox = i % {};", od[3]);
                let _ = writeln!(code, "    let oy = (i / {}) % {};", od[3], od[2]);
                let _ = writeln!(code, "    let nc = i / {};", prod(&od[2..]));
                let src = format!("(nc * {} + oy / 2u) * {} + ox / 2u", x[2], x[3]);
                let _ = writeln!(code, "    {} = {};", o.at("i"), input_loc(0).at(&src));
            }
            Op::Concat { axis } => {
                op_name = "Concat".into();
                let mut d = input_sym(0);
                if literal(&d[*axis]).is_none() {
                    return Err(not_dynamic(id, "a concat along a size"));
                }
                d[*axis] = u(out_d[*axis]);
                od = d;
                unravel(&od, &mut code);
                let mut start = 0usize;
                let last = n.inputs.len() - 1;
                for j in 0..n.inputs.len() {
                    let dj = input_dims(j)?;
                    let st = strides(&input_sym(j));
                    let idx = (0..dj.len())
                        .map(|a| {
                            if a == *axis {
                                format!("(d{a} - {start}u) * {}", st[a])
                            } else {
                                format!("d{a} * {}", st[a])
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(" + ");
                    let read = format!("{} = {};", o.at("i"), input_loc(j).at(&format!("({idx})")));
                    let end = start + dj[*axis];
                    if last == 0 {
                        let _ = writeln!(code, "    {read}");
                    } else if j == 0 {
                        let _ = writeln!(code, "    if (d{axis} < {end}u) {{ {read} }}");
                    } else if j < last {
                        let _ = writeln!(code, "    else if (d{axis} < {end}u) {{ {read} }}");
                    } else {
                        let _ = writeln!(code, "    else {{ {read} }}");
                    }
                    start = end;
                }
            }
            Op::Transpose { perm } => {
                op_name = "Transpose".into();
                if is_dynamic(&input_sym(0)) {
                    return Err(not_dynamic(id, "a transpose"));
                }
                od = fixed(&out_d);
                unravel(&od, &mut code);
                let st = strides(&input_sym(0));
                let idx = perm
                    .iter()
                    .enumerate()
                    .map(|(k, &p)| format!("d{k} * {}", st[p]))
                    .collect::<Vec<_>>()
                    .join(" + ");
                let _ = writeln!(
                    code,
                    "    {} = {};",
                    o.at("i"),
                    input_loc(0).at(&format!("({idx})"))
                );
            }
            other => {
                return Err(ExportError::Unsupported {
                    node: id,
                    op: format!("{:?}", other.kind()),
                });
            }
        }

        let entry = format!("{}n{id}", opts.entry_prefix);
        let count = prod(&od);
        let invocations = match whole {
            Some((text, threads)) => {
                let _ = writeln!(body, "// node {id}: {op_name} (tiled) -> {out_d:?}");
                body.push_str(&text);
                threads
            }
            None => {
                let _ = write!(
                    body,
                    "// node {id}: {op_name} -> {out_d:?}\n@compute @workgroup_size({wg})\n\
                     fn {entry}(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{\n\
                     \x20   let i = gid.x + gid.y * nwg.x * {wg}u;\n\
                     \x20   if (i >= {count}) {{ return; }}\n{code}}}\n\n"
                );
                total
            }
        };
        let groups = invocations.div_ceil(wg as usize).max(1) as u32;
        let (gx, gy) = (groups.min(65535), groups.div_ceil(groups.min(65535)));
        passes.push(Pass {
            entry,
            node: id,
            op: op_name,
            invocations: invocations as u32,
            workgroups: [gx, gy, 1],
        });
        if let Some(f) = fused.get(&id) {
            // The fused nodes' tensors are this one's.
            for &later in [f.last].iter().chain(users.get(&id).into_iter().flatten()) {
                loc.insert(later, o);
                sym.insert(later, od.clone());
            }
        }
        loc.insert(id, o);
        sym.insert(id, od);

        // Space whose last reader just ran goes back to the arena.
        let mut freed: Vec<u32> = n.inputs.iter().map(|i| root[&i.0]).collect();
        freed.sort_unstable();
        freed.dedup();
        for r in freed {
            if last_use.get(&r) == Some(&k) {
                if let Some(Loc::Arena(off)) = loc.get(&r) {
                    let len: usize = dims(node(rlx_ir::NodeId(r)))?.iter().product();
                    arena.release(*off, len);
                }
            }
        }
    }

    // Outputs must be in the arena to be read back; one that is a weight
    // (an output that is a parameter, reshaped) gets a copy.
    let mut outputs = Vec::new();
    for (j, oid) in graph.outputs.iter().enumerate() {
        let n = node(*oid);
        let d = dims(n)?;
        let total: usize = d.iter().product();
        let off = match loc[&oid.0] {
            Loc::Arena(off) => off,
            src @ Loc::Weights(_) => {
                let off = arena.alloc(total);
                arena_len = arena_len.max(arena.top);
                let entry = format!("{}out{j}", opts.entry_prefix);
                let groups = total.div_ceil(wg as usize).max(1) as u32;
                let (gx, gy) = (groups.min(65535), groups.div_ceil(groups.min(65535)));
                let _ = write!(
                    body,
                    "@compute @workgroup_size({wg})\n\
                     fn {entry}(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{\n\
                     \x20   let i = gid.x + gid.y * nwg.x * {wg}u;\n\
                     \x20   if (i >= {total}u) {{ return; }}\n\
                     \x20   {} = {};\n}}\n\n",
                    Loc::Arena(off).at("i"),
                    src.at("i")
                );
                passes.push(Pass {
                    entry,
                    node: oid.0,
                    op: "Copy".into(),
                    invocations: total as u32,
                    workgroups: [gx, gy, 1],
                });
                off
            }
        };
        let name = graph
            .output_name(j)
            .map(str::to_string)
            .unwrap_or_else(|| format!("output{j}"));
        outputs.push(TensorSlot {
            name,
            offset: off,
            shape: d,
        });
    }

    let mut wgsl = String::new();
    let _ = writeln!(
        wgsl,
        "{}// @generated by rlx-shader from graph `{}`: {} passes, {} weights.\n\
         // Dispatch the entry points in the order of the manifest; see rlx_shader's docs.\n",
        if opts.f16 && body.contains("array<f16") {
            "enable f16;\n"
        } else {
            ""
        },
        graph.name,
        passes.len(),
        weights.len()
    );
    let inline = opts.weights == WeightStorage::Inline;
    if !weights.is_empty() && !inline {
        wgsl.push_str("@group(0) @binding(0) var<storage, read> rlx_weights: array<f32>;\n");
    }
    wgsl.push_str("@group(0) @binding(1) var<storage, read_write> rlx_arena: array<f32>;\n");
    if dynamic.is_some() {
        wgsl.push_str("// The inputs' width and height, at most the exported size.\n");
        wgsl.push_str("@group(0) @binding(2) var<uniform> rlx_size: vec2<u32>;\n");
    }
    wgsl.push('\n');
    if !weights.is_empty() && inline {
        let _ = write!(wgsl, "const rlx_weights = array<f32, {}>(", weights.len());
        for (k, v) in weights.iter().enumerate() {
            if k % 8 == 0 {
                wgsl.push_str("\n    ");
            }
            let _ = write!(wgsl, "{}, ", lit(*v));
        }
        wgsl.push_str("\n);\n\n");
    }
    wgsl.push_str(if opts.fast_math {
        rlxsl::exact::wgsl_fast_numeric_helpers()
    } else {
        rlxsl::exact::wgsl_numeric_helpers()
    });
    wgsl.push('\n');
    for (_, src) in &helpers {
        wgsl.push_str(src);
    }
    wgsl.push('\n');
    wgsl.push_str(&body);

    Ok(ShaderModule {
        wgsl,
        passes,
        weights: if inline { Vec::new() } else { weights },
        arena_len: arena_len.max(1),
        inputs,
        outputs,
        workgroup_size: wg,
        dynamic_size: dynamic,
    })
}

fn activation_helper(act: Activation, helper: &mut impl FnMut(String, String) -> String) -> String {
    let name = format!("rlx_act_{}", bit_name(act));
    let (stmts, expr) = rlxsl::emit_activation(act, Lang::Wgsl);
    let src = format!(
        "fn {name}(x: f32) -> f32 {{ {} return {expr}; }}\n",
        stmts.join(" ")
    );
    helper(name, src)
}

fn binary_helper(op: BinaryOp, helper: &mut impl FnMut(String, String) -> String) -> String {
    let name = format!("rlx_bin_{}", format!("{op:?}").to_lowercase());
    let (stmts, expr) = rlxsl::binary::emit_binary(op, Lang::Wgsl);
    let src = format!(
        "fn {name}(a: f32, b: f32) -> f32 {{ {} return {expr}; }}\n",
        stmts.join(" ")
    );
    helper(name, src)
}

/// Flat index into an input broadcast (NumPy rules, right-aligned) to an
/// output of `out` sizes, in terms of the output's `d0, d1, …`. `max` says
/// which of the input's axes are broadcast (size 1); `sym` its sizes.
fn broadcast_index(out: &[String], max: &[usize], sym: &[String]) -> String {
    let st = strides(sym);
    let lead = out.len() - max.len();
    let terms: Vec<String> = max
        .iter()
        .enumerate()
        .filter(|&(_, &n)| n != 1)
        .map(|(a, _)| format!("d{} * {}", a + lead, st[a]))
        .collect();
    if terms.is_empty() {
        "0u".into()
    } else {
        format!("({})", terms.join(" + "))
    }
}

fn nchw(code: &mut String, d: &[String]) {
    let _ = writeln!(code, "    let ox = i % {};", d[3]);
    let _ = writeln!(code, "    let oy = (i / {}) % {};", d[3], d[2]);
    let _ = writeln!(code, "    let oc = (i / {}) % {};", prod(&d[2..]), d[1]);
    let _ = writeln!(code, "    let n = i / {};", prod(&d[1..]));
}

#[allow(clippy::too_many_arguments)]
fn conv(
    code: &mut String,
    out: Loc,
    x: &Source,
    w: Loc,
    bias: Option<Loc>,
    act: Option<&str>,
    xd: &[String],
    wd: &[usize],
    od: &[String],
    k: &[usize],
    [sh, sw, ph, pw, dh, dw]: [usize; 6],
    groups: usize,
) {
    let (c, h, wi) = (&xd[1], &xd[2], &xd[3]);
    let cg = wd[1];
    let og = wd[0] / groups.max(1);
    let (kh, kw) = (k[0], k[1]);
    nchw(code, od);
    let _ = writeln!(code, "    let g = oc / {og}u;");
    let init = bias.map_or("0.0".to_string(), |b| b.at("oc"));
    let _ = writeln!(code, "    var acc: f32 = {init};");
    let _ = writeln!(code, "    for (var c = 0u; c < {cg}u; c++) {{");
    let _ = writeln!(code, "        let ic = g * {cg}u + c;");
    let _ = writeln!(code, "        for (var ky = 0u; ky < {kh}u; ky++) {{");
    let _ = writeln!(
        code,
        "            let iy = i32(oy * {sh}u + ky * {dh}u) - {ph};"
    );
    let _ = writeln!(
        code,
        "            if (iy < 0 || iy >= i32({h})) {{ continue; }}"
    );
    let _ = writeln!(code, "            for (var kx = 0u; kx < {kw}u; kx++) {{");
    let _ = writeln!(
        code,
        "                let ix = i32(ox * {sw}u + kx * {dw}u) - {pw};"
    );
    let _ = writeln!(
        code,
        "                if (ix < 0 || ix >= i32({wi})) {{ continue; }}"
    );
    let read = match x {
        Source::Tensor(t) => t.at(&format!(
            "((n * {c} + ic) * {h} + u32(iy)) * {wi} + u32(ix)"
        )),
        Source::Read(f) => format!("{f}(n, ic, u32(iy), u32(ix))"),
    };
    let wi_ = format!("((oc * {cg}u + c) * {kh}u + ky) * {kw}u + kx");
    let _ = writeln!(
        code,
        "                acc = fma({}, {}, acc);",
        read,
        w.at(&wi_)
    );
    let _ = writeln!(code, "            }}\n        }}\n    }}");
    match act {
        Some(f) => {
            let _ = writeln!(code, "    {} = {f}(acc);", out.at("i"));
        }
        None => {
            let _ = writeln!(code, "    {} = acc;", out.at("i"));
        }
    }
}

/// Pixels an invocation of the tiled convolution computes, across and
/// down. Measured on an M4 Pro: 2×2 was twice as slow as 1×1 (register
/// pressure at 16 outputs × 4 pixels).
const TILE_BLOCK: (usize, usize) = (2, 1);

/// A same-size convolution as tiles (see [`ExportOptions::tiled_conv`]): a
/// whole entry point, and the invocations to dispatch at the largest size.
/// Workgroups walk the tiles grid-stride, so any number dispatched covers
/// every tile at whatever size the frame is.
#[allow(clippy::too_many_arguments)]
fn conv_tiled(
    entry: &str,
    id: u32,
    out: Loc,
    x: &Source,
    w: Loc,
    bias: Option<Loc>,
    act: Option<&str>,
    xd: &[String],
    od: &[String],
    [n, o, c, k, max_h, max_w]: [usize; 6],
    half: bool,
) -> (String, usize) {
    const CHUNK: usize = 8;
    if half {
        return conv_tiled_f16(
            entry,
            id,
            out,
            x,
            w,
            bias,
            act,
            xd,
            od,
            [n, o, c, k, max_h, max_w],
        );
    }
    let pad = k / 2;
    let tile = format!("rlx_tile_n{id}");
    let (h, wd) = (&od[2], &od[3]);
    let read = match x {
        Source::Tensor(src) => src.at(&format!(
            "((n * {c}u + ic) * {} + u32(iy)) * {} + u32(ix)",
            xd[2], xd[3]
        )),
        Source::Read(f) => format!("{f}(n, ic, u32(iy), u32(ix))"),
    };
    // Each invocation computes BX×BY pixels, so a weight loaded once serves
    // BX·BY products; the workgroup covers (8·BX)×(8·BY). Accumulators are
    // scalars unrolled here: an array indexed by a loop variable is stack
    // memory on some GPUs (Apple's), ten times slower.
    let (bx, by) = TILE_BLOCK;
    let (gw, gh) = (8 * bx, 8 * by);
    let (tw_, th_) = (gw + k - 1, gh + k - 1);
    let quads: Vec<(usize, usize)> = (0..by)
        .flat_map(|dy| (0..bx).map(move |dx| (dx, dy)))
        .collect();
    let mut init = String::new();
    let mut fmas = String::new();
    let mut stores = String::new();
    let mut loads = String::new();
    for (q, (dx, dy)) in quads.iter().enumerate() {
        let _ = writeln!(
            loads,
            "                        let v{q} = {tile}[(cc * {th_}u + {by}u * ly + {dy}u + ky) * {tw_}u + {bx}u * lx + {dx}u + kx];"
        );
    }
    for oc in 0..o {
        let b = bias.map_or("0.0".to_string(), |b| b.at(&format!("{oc}u")));
        for q in 0..quads.len() {
            let _ = writeln!(init, "        var a{oc}_{q}: f32 = {b};");
        }
        let wt = w.at(&format!("(({oc}u * {c}u + ic) * {k}u + ky) * {k}u + kx"));
        let _ = writeln!(fmas, "                        let w{oc} = {wt};");
        for q in 0..quads.len() {
            let _ = writeln!(
                fmas,
                "                        a{oc}_{q} = fma(v{q}, w{oc}, a{oc}_{q});"
            );
        }
        for (q, (dx, dy)) in quads.iter().enumerate() {
            let val = match act {
                Some(f) => format!("{f}(a{oc}_{q})"),
                None => format!("a{oc}_{q}"),
            };
            let dst = out.at(&format!(
                "((n * {o}u + {oc}u) * {h} + oy + {dy}u) * {wd} + ox + {dx}u"
            ));
            let _ = writeln!(
                stores,
                "        if (ox + {dx}u < {wd} && oy + {dy}u < {h}) {{ {dst} = {val}; }}"
            );
        }
    }
    let mut s = String::new();
    let _ = write!(
        s,
        "var<workgroup> {tile}: array<f32, {cells}>;\n\
         @compute @workgroup_size(64)\n\
         fn {entry}(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{\n\
         \x20   let th = ({h} + {gh1}u) / {gh}u;\n\
         \x20   let tw = ({wd} + {gw1}u) / {gw}u;\n\
         \x20   let tiles = {n}u * th * tw;\n\
         \x20   let lx = li % 8u;\n\
         \x20   let ly = li / 8u;\n\
         \x20   for (var t = wid.x + wid.y * nwg.x; t < tiles; t += nwg.x * nwg.y) {{\n\
         \x20       let n = t / (th * tw);\n\
         \x20       let r = t % (th * tw);\n\
         \x20       let x0 = (r % tw) * {gw}u;\n\
         \x20       let y0 = (r / tw) * {gh}u;\n\
         {init}\
         \x20       for (var c0 = 0u; c0 < {c}u; c0 += {CHUNK}u) {{\n\
         \x20           workgroupBarrier();\n\
         \x20           for (var e = li; e < {cells}u; e += 64u) {{\n\
         \x20               let ic = c0 + e / {tt}u;\n\
         \x20               let rem = e % {tt}u;\n\
         \x20               let iy = i32(y0 + rem / {tw_}u) - {pad};\n\
         \x20               let ix = i32(x0 + rem % {tw_}u) - {pad};\n\
         \x20               var v = 0.0;\n\
         \x20               if (ic < {c}u && iy >= 0 && iy < i32({h}) && ix >= 0 && ix < i32({wd})) {{ v = {read}; }}\n\
         \x20               {tile}[e] = v;\n\
         \x20           }}\n\
         \x20           workgroupBarrier();\n\
         \x20           for (var cc = 0u; cc < {CHUNK}u; cc++) {{\n\
         \x20               let ic = c0 + cc;\n\
         \x20               if (ic >= {c}u) {{ break; }}\n\
         \x20               for (var ky = 0u; ky < {k}u; ky++) {{\n\
         \x20                   for (var kx = 0u; kx < {k}u; kx++) {{\n\
         {loads}\
         {fmas}\
         \x20                   }}\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       let ox = x0 + {bx}u * lx;\n\
         \x20       let oy = y0 + {by}u * ly;\n\
         {stores}\
         \x20   }}\n\
         }}\n\n",
        cells = tw_ * th_ * CHUNK,
        tt = tw_ * th_,
        gh1 = gh - 1,
        gw1 = gw - 1,
    );
    (s, n * max_h.div_ceil(gh) * max_w.div_ceil(gw) * 64)
}

/// [`conv_tiled`] in 16-bit floats (see [`ExportOptions::f16`]).
#[allow(clippy::too_many_arguments)]
fn conv_tiled_f16(
    entry: &str,
    id: u32,
    out: Loc,
    x: &Source,
    w: Loc,
    bias: Option<Loc>,
    act: Option<&str>,
    xd: &[String],
    od: &[String],
    [n, o, c, k, max_h, max_w]: [usize; 6],
) -> (String, usize) {
    const CHUNK: usize = 8;
    let t = 8 + k - 1;
    let pad = k / 2;
    let tile = format!("rlx_tile_n{id}");
    let wtile = format!("rlx_wtile_n{id}");
    let (h, wd) = (&od[2], &od[3]);
    let read = match x {
        Source::Tensor(src) => src.at(&format!(
            "((n * {c}u + ic) * {} + u32(iy)) * {} + u32(ix)",
            xd[2], xd[3]
        )),
        Source::Read(f) => format!("{f}(n, ic, u32(iy), u32(ix))"),
    };
    let kk = k * k;
    let wsrc = w.at(&format!("(oc * {c}u + ic) * {kk}u + tap"));
    let (mut init, mut zero, mut fmas, mut fold, mut stores) = (
        String::new(),
        String::new(),
        String::new(),
        String::new(),
        String::new(),
    );
    for oc in 0..o {
        let b = bias.map_or("0.0".to_string(), |b| b.at(&format!("{oc}u")));
        let _ = writeln!(init, "        var a{oc}: f32 = {b};");
        let _ = writeln!(zero, "            var h{oc}: f16 = 0.0h;");
        let _ = writeln!(
            fmas,
            "                        h{oc} = fma(v, {wtile}[(({oc}u * {CHUNK}u + cc) * {kk}u) + ky * {k}u + kx], h{oc});"
        );
        let _ = writeln!(fold, "            a{oc} += f32(h{oc});");
        let val = match act {
            Some(f) => format!("{f}(a{oc})"),
            None => format!("a{oc}"),
        };
        let dst = out.at(&format!("((n * {o}u + {oc}u) * {h} + oy) * {wd} + ox"));
        let _ = writeln!(stores, "            {dst} = {val};");
    }
    let mut s = String::new();
    let _ = write!(
        s,
        "var<workgroup> {tile}: array<f16, {cells}>;\n\
         var<workgroup> {wtile}: array<f16, {wcells}>;\n\
         @compute @workgroup_size(64)\n\
         fn {entry}(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{\n\
         \x20   let th = ({h} + 7u) / 8u;\n\
         \x20   let tw = ({wd} + 7u) / 8u;\n\
         \x20   let tiles = {n}u * th * tw;\n\
         \x20   let lx = li % 8u;\n\
         \x20   let ly = li / 8u;\n\
         \x20   for (var t = wid.x + wid.y * nwg.x; t < tiles; t += nwg.x * nwg.y) {{\n\
         \x20       let n = t / (th * tw);\n\
         \x20       let r = t % (th * tw);\n\
         \x20       let x0 = (r % tw) * 8u;\n\
         \x20       let y0 = (r / tw) * 8u;\n\
         {init}\
         \x20       for (var c0 = 0u; c0 < {c}u; c0 += {CHUNK}u) {{\n\
         \x20           workgroupBarrier();\n\
         \x20           for (var e = li; e < {cells}u; e += 64u) {{\n\
         \x20               let ic = c0 + e / {tt}u;\n\
         \x20               let rem = e % {tt}u;\n\
         \x20               let iy = i32(y0 + rem / {t}u) - {pad};\n\
         \x20               let ix = i32(x0 + rem % {t}u) - {pad};\n\
         \x20               var v = 0.0;\n\
         \x20               if (ic < {c}u && iy >= 0 && iy < i32({h}) && ix >= 0 && ix < i32({wd})) {{ v = {read}; }}\n\
         \x20               {tile}[e] = f16(v);\n\
         \x20           }}\n\
         \x20           for (var e = li; e < {wcells}u; e += 64u) {{\n\
         \x20               let oc = e / ({CHUNK}u * {kk}u);\n\
         \x20               let ic = c0 + (e / {kk}u) % {CHUNK}u;\n\
         \x20               let tap = e % {kk}u;\n\
         \x20               var v = 0.0;\n\
         \x20               if (ic < {c}u) {{ v = {wsrc}; }}\n\
         \x20               {wtile}[e] = f16(v);\n\
         \x20           }}\n\
         \x20           workgroupBarrier();\n\
         {zero}\
         \x20           for (var cc = 0u; cc < {CHUNK}u; cc++) {{\n\
         \x20               for (var ky = 0u; ky < {k}u; ky++) {{\n\
         \x20                   for (var kx = 0u; kx < {k}u; kx++) {{\n\
         \x20                       let v = {tile}[(cc * {t}u + ly + ky) * {t}u + lx + kx];\n\
         {fmas}\
         \x20                   }}\n\
         \x20               }}\n\
         \x20           }}\n\
         {fold}\
         \x20       }}\n\
         \x20       let ox = x0 + lx;\n\
         \x20       let oy = y0 + ly;\n\
         \x20       if (ox < {wd} && oy < {h}) {{\n\
         {stores}\
         \x20       }}\n\
         \x20   }}\n\
         }}\n\n",
        cells = t * t * CHUNK,
        tt = t * t,
        wcells = o * CHUNK * kk,
    );
    (s, n * max_h.div_ceil(8) * max_w.div_ceil(8) * 64)
}

#[allow(clippy::too_many_arguments)]
fn conv_transpose(
    code: &mut String,
    out: Loc,
    x: Loc,
    w: Loc,
    bias: Option<Loc>,
    xd: &[String],
    wd: &[usize],
    od: &[String],
    k: &[usize],
    [sh, sw, ph, pw, dh, dw]: [usize; 6],
    groups: usize,
) {
    let (c, h, wi) = (&xd[1], &xd[2], &xd[3]);
    let og = wd[1];
    let cg = wd[0] / groups.max(1);
    let (kh, kw) = (k[0], k[1]);
    nchw(code, od);
    let _ = writeln!(code, "    let g = oc / {og}u;");
    let _ = writeln!(code, "    let oo = oc % {og}u;");
    let init = bias.map_or("0.0".to_string(), |b| b.at("oc"));
    let _ = writeln!(code, "    var acc: f32 = {init};");
    let _ = writeln!(code, "    for (var c = 0u; c < {cg}u; c++) {{");
    let _ = writeln!(code, "        let ic = g * {cg}u + c;");
    let _ = writeln!(code, "        for (var ky = 0u; ky < {kh}u; ky++) {{");
    let _ = writeln!(
        code,
        "            let ty = i32(oy) + {ph} - i32(ky * {dh}u);"
    );
    let _ = writeln!(
        code,
        "            if (ty < 0 || ty % {sh} != 0) {{ continue; }}"
    );
    let _ = writeln!(code, "            let iy = ty / {sh};");
    let _ = writeln!(code, "            if (iy >= i32({h})) {{ continue; }}");
    let _ = writeln!(code, "            for (var kx = 0u; kx < {kw}u; kx++) {{");
    let _ = writeln!(
        code,
        "                let tx = i32(ox) + {pw} - i32(kx * {dw}u);"
    );
    let _ = writeln!(
        code,
        "                if (tx < 0 || tx % {sw} != 0) {{ continue; }}"
    );
    let _ = writeln!(code, "                let ix = tx / {sw};");
    let _ = writeln!(code, "                if (ix >= i32({wi})) {{ continue; }}");
    let xi = format!("((n * {c} + ic) * {h} + u32(iy)) * {wi} + u32(ix)");
    let wi_ = format!("((ic * {og}u + oo) * {kh}u + ky) * {kw}u + kx");
    let _ = writeln!(
        code,
        "                acc = fma({}, {}, acc);",
        x.at(&xi),
        w.at(&wi_)
    );
    let _ = writeln!(code, "            }}\n        }}\n    }}");
    let _ = writeln!(code, "    {} = acc;", out.at("i"));
}

#[allow(clippy::too_many_arguments)]
fn pool(
    code: &mut String,
    out: Loc,
    x: Loc,
    xd: &[String],
    od: &[String],
    kind: ReduceOp,
    k: &[usize],
    [sh, sw, ph, pw]: [usize; 4],
    unpadded: bool,
) {
    let (h, w) = (&xd[2], &xd[3]);
    let (kh, kw) = (k[0], k[1]);
    let _ = writeln!(code, "    let ox = i % {};", od[3]);
    let _ = writeln!(code, "    let oy = (i / {}) % {};", od[3], od[2]);
    let _ = writeln!(code, "    let nc = i / {};", prod(&od[2..]));
    let init = if kind == ReduceOp::Max {
        "bitcast<f32>(0xff800000u)"
    } else {
        "0.0"
    };
    let _ = writeln!(code, "    var acc: f32 = {init};");
    let _ = writeln!(code, "    var valid = 0.0;");
    let _ = writeln!(code, "    for (var ky = 0u; ky < {kh}u; ky++) {{");
    let _ = writeln!(code, "        let iy = i32(oy * {sh}u + ky) - {ph};");
    let _ = writeln!(
        code,
        "        if (iy < 0 || iy >= i32({h})) {{ continue; }}"
    );
    let _ = writeln!(code, "        for (var kx = 0u; kx < {kw}u; kx++) {{");
    let _ = writeln!(code, "            let ix = i32(ox * {sw}u + kx) - {pw};");
    let _ = writeln!(
        code,
        "            if (ix < 0 || ix >= i32({w})) {{ continue; }}"
    );
    let v = x.at(&format!("(nc * {h} + u32(iy)) * {w} + u32(ix)"));
    if kind == ReduceOp::Max {
        let _ = writeln!(code, "            acc = max(acc, {v});");
    } else {
        let _ = writeln!(code, "            acc += {v};");
    }
    let _ = writeln!(code, "            valid += 1.0;");
    let _ = writeln!(code, "        }}\n    }}");
    if kind == ReduceOp::Mean {
        // As the CPU backend: over the elements the window covers, padding
        // not counted (ONNX's `count_include_pad = 0`); with no padding, the
        // whole window.
        if unpadded {
            let _ = writeln!(code, "    acc = rlx_div_rn(acc, {}.0);", kh * kw);
        } else {
            let _ = writeln!(code, "    acc = rlx_div_rn(acc, max(valid, 1.0));");
        }
    }
    let _ = writeln!(code, "    {} = acc;", out.at("i"));
}
