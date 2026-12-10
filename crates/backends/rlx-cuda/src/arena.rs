// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! CUDA device-memory arena.
//!
//! Mirrors rlx-wgpu's `Arena`: one big device buffer allocated at
//! compile time, per-node byte offsets carved out by the planner.
//! Activations live as f32 in the main `buffer` (Bool / I32 widen on
//! access) — same f32-uniform convention as rlx-wgpu, so we can share
//! kernel logic.
//!
//! Optional **half-precision side-buffer** (`half_buffer`, raw `u16`
//! storage) stores params (weights) as f16 or bf16. Activations stay
//! f32 — this is the standard inference setup: 2× weight memory
//! savings + Tensor Core compute via cublasGemmEx, full precision on
//! the bandwidth-sensitive softmax / norm / residual paths.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use cudarc::driver::{CudaContext, CudaSlice};
use rlx_ir::{DType, Graph, NodeId, Op};
use rlx_opt::memory::{BufferSlot, MemoryPlan};

/// Half-precision dtype tag. Bit-identical layouts (16 bits each) but
/// different exponent/mantissa splits — kernels need to know which one
/// to interpret. Stored alongside each half-arena offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HalfDtype {
    F16,
    Bf16,
}

/// One contiguous f32 device buffer + per-node offsets, plus an
/// optional u16 side-buffer for f16/bf16 params.
pub struct Arena {
    /// Underlying CUDA allocation for f32 activations + un-promoted
    /// params. Sized by the memory plan; lives as long as the executable.
    /// Returned to a process-wide pool on drop.
    pub buffer: ManuallyDrop<CudaSlice<f32>>,
    /// Per-node byte offset into `buffer`.
    pub offsets: HashMap<NodeId, usize>,
    /// Per-node byte length (data, not slot).
    pub lens: HashMap<NodeId, usize>,
    /// Total arena size in bytes.
    pub size: usize,

    /// Optional half-precision side-buffer (raw u16 bits — `f16` or
    /// `bf16` per-node tag). Allocated lazily on first
    /// `register_half_param`. Backends that consume half-precision
    /// (cublasGemmEx, matmul_wmma) read from here using the half
    /// offsets; other backends fall back to the f32 `buffer`.
    pub half_buffer: Option<CudaSlice<u16>>,
    /// Per-node `(half_offset_in_u16_elements, HalfDtype)`.
    pub half_offsets: HashMap<NodeId, (usize, HalfDtype)>,
    /// Inverse lookup keyed by the param's f32-arena offset (in f32
    /// elements). Lets the matmul dispatch ask "is this input
    /// half-stored?" given only the `*_off_f32` it has at hand.
    pub half_by_f32_off: HashMap<u32, (usize, HalfDtype)>,
    /// F16 / BF16 params stored at 2 B in their own (native-width) slot of the
    /// main buffer — see [`matmul_only_half_params`]. Uploads narrow into it.
    pub native_half: HashMap<NodeId, HalfDtype>,
    /// Total half-buffer size in u16 elements.
    pub half_size: usize,

    /// Present when this arena is backed by a CUDA virtual-memory range whose
    /// front is the device-wide shared parameter region ([`crate::vmem`]).
    /// `buffer` is then a *view* over mapped memory, not an owned allocation —
    /// `Drop` must leak the `CudaSlice` and let this unmap instead.
    pub vmem: Option<crate::vmem::VirtualArena>,
    /// Param nodes whose bytes another executable already uploaded into the
    /// shared region. `set_param` skips these — that skip IS the dedup.
    pub shared_skip_upload: HashSet<NodeId>,
}

static F32_ARENA_POOL: OnceLock<Mutex<Vec<(usize, CudaSlice<f32>)>>> = OnceLock::new();

/// Max pooled f32 buffers retained (default 2 — enough for double-buffering,
/// avoids pinning multiple 10+ GiB Orpheus arenas on 16 GiB GPUs).
fn pool_enabled() -> bool {
    rlx_ir::env::flag("RLX_CUDA_ARENA_POOL")
}

/// Whether to zero arena buffers on acquisition (default ON). An un-zeroed arena
/// lets an op read a slot's alignment padding or a not-yet-written slot and pick
/// up driver/stale garbage, which intermittently collapses CUDA *training* to
/// chance while CPU/MLX are fine. Set `RLX_CUDA_NO_ZERO_ARENA=1` to opt out
/// (reproduce the bug / benchmark the memset cost).
fn zero_arena_enabled() -> bool {
    !rlx_ir::env::flag("RLX_CUDA_NO_ZERO_ARENA")
}

fn pool_max_buffers() -> usize {
    rlx_ir::env::var("RLX_CUDA_ARENA_POOL_MAX")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2)
        .max(1)
}

/// Do not retain individual arenas larger than this in the pool (bytes).
fn pool_max_chunk_bytes() -> usize {
    rlx_ir::env::var("RLX_CUDA_ARENA_POOL_CHUNK_BYTES")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512 * 1024 * 1024)
        .max(1024 * 1024)
}

/// Drop all pooled device buffers — call between large graph compiles on
/// memory-constrained GPUs (Orpheus 3B prefill → decode handoff).
pub fn trim_f32_arena_pool() {
    let mut pool = f32_arena_pool()
        .lock()
        .expect("rlx-cuda: arena pool lock poisoned");
    pool.clear();
}

fn f32_arena_pool() -> &'static Mutex<Vec<(usize, CudaSlice<f32>)>> {
    F32_ARENA_POOL.get_or_init(|| Mutex::new(Vec::new()))
}

fn pool_acquire_f32(ctx: &Arc<CudaContext>, n_f32: usize) -> CudaSlice<f32> {
    let need = n_f32.max(4);
    if let Some(mut buf) = try_pool_take(need) {
        // A pooled buffer still holds the previous graph's data. Reusing it dirty
        // is what makes the stale-read collapse *intermittent* (each run/retry
        // grabs a different recycled buffer). Zero it so reuse matches a fresh
        // `alloc_zeros`. Async memset on the arena's own stream → ordered before
        // any kernel that later reads this buffer.
        if zero_arena_enabled() {
            let _ = ctx.default_stream().memset_zeros(&mut buf);
        }
        return buf;
    }
    match try_alloc_f32(ctx, need) {
        Ok(buf) => buf,
        Err(_) => {
            trim_f32_arena_pool();
            try_alloc_f32(ctx, need).unwrap_or_else(|_| {
                panic!(
                    "rlx-cuda: device allocation failed for {} f32 ({:.3} GiB)",
                    need,
                    (need as f64 * 4.0) / (1u64 << 30) as f64
                )
            })
        }
    }
}

fn try_pool_take(need: usize) -> Option<CudaSlice<f32>> {
    let mut pool = f32_arena_pool()
        .lock()
        .expect("rlx-cuda: arena pool lock poisoned");
    if let Some(idx) = pool.iter().position(|(cap, _)| *cap >= need) {
        let (_, buf) = pool.swap_remove(idx);
        return Some(buf);
    }
    None
}

/// Managed (unified) arena — pages migrate host↔device on demand, so the arena
/// may **oversubscribe VRAM**: a pipeline stage larger than the GPU still runs
/// (paged over PCIe). Opt in with `RLX_CUDA_UNIFIED=1` to run big models on small
/// GPUs (e.g. a 42 GB stage on a 16 GB card). Slower than resident VRAM, but it
/// runs where a plain `cudaMalloc` would OOM.
fn unified_arena_enabled() -> bool {
    rlx_ir::env::flag("RLX_CUDA_UNIFIED")
}

fn try_alloc_f32(ctx: &Arc<CudaContext>, n_f32: usize) -> Result<CudaSlice<f32>, ()> {
    // Managed/pageable path: cuMemAllocManaged, wrapped as a CudaSlice via
    // `upgrade_device_ptr` so the rest of the backend is unchanged (same type,
    // same device pointer — the pages just migrate on access).
    if unified_arena_enabled() {
        let bytes = n_f32 * std::mem::size_of::<f32>();
        let cu = unsafe {
            cudarc::driver::result::malloc_managed(
                bytes,
                cudarc::driver::sys::CUmemAttach_flags::CU_MEM_ATTACH_GLOBAL,
            )
        }
        .map_err(|_| ())?;
        // Prefer HOST for the oversubscribed arena so it does NOT greedily migrate
        // into the small VRAM. A stage far larger than the GPU (e.g. 50 GB on 16 GB)
        // would otherwise fill VRAM with resident pages, leaving no room for the
        // forward's device-only allocations (cuBLAS/cuDNN workspaces, `CudaSlice`
        // clones) → CUDA_ERROR_OUT_OF_MEMORY mid-forward. With host-preferred pages,
        // the GPU still reads them (migrated on access, then evictable back to host
        // under VRAM pressure), so device allocs always find free VRAM. Best-effort.
        unsafe {
            const CU_DEVICE_CPU: i32 = -1;
            let _ = cudarc::driver::sys::cuMemAdvise(
                cu,
                bytes,
                cudarc::driver::sys::CUmem_advise_enum::CU_MEM_ADVISE_SET_PREFERRED_LOCATION,
                CU_DEVICE_CPU,
            );
        }
        let mut slice = unsafe { ctx.default_stream().upgrade_device_ptr::<f32>(cu, n_f32) };
        // Managed memory is uninitialized — zero it (same determinism as below).
        let _ = ctx.default_stream().memset_zeros(&mut slice);
        return Ok(slice);
    }
    // Zero on allocation (default). An un-zeroed arena lets any op that reads a
    // slot's alignment padding, or a slot before its producer has written it,
    // pick up whatever garbage the driver handed back — which intermittently
    // (~1/3 of runs) collapses CUDA training to chance (loss pinned at ln k)
    // while CPU/MLX train fine. `alloc_zeros` (async memset on the stream) makes
    // every arena start deterministic. f32 is `ValidAsZeroBits`.
    if zero_arena_enabled() {
        ctx.default_stream().alloc_zeros(n_f32).map_err(|_| ())
    } else {
        unsafe { ctx.default_stream().alloc(n_f32).map_err(|_| ()) }
    }
}

fn pool_release_f32(cap_f32: usize, buffer: CudaSlice<f32>) {
    if !pool_enabled() {
        return;
    }
    let cap_bytes = cap_f32.saturating_mul(4);
    if cap_bytes > pool_max_chunk_bytes() {
        return;
    }
    let mut pool = f32_arena_pool()
        .lock()
        .expect("rlx-cuda: arena pool lock poisoned");
    while pool.len() >= pool_max_buffers() {
        pool.sort_by_key(|(cap, _)| *cap);
        pool.remove(0);
    }
    pool.push((cap_f32.max(4), buffer));
}

/// Plan memory using f32-sized slots regardless of declared IR dtype.
/// Byte size of a node's f32-arena slot. Packed GGUF params use U8/I8 shapes
/// `[bytes.len()]` — reserve byte storage, not `elems * 4` (that inflated Orpheus
/// 3B arenas ~4×). Bool is NOT byte-packed here: it is a compare/mask output
/// written as f32 (1.0/0.0) into the f32 arena, so it needs the full `elems * 4`
/// — sizing it as `elems` let the f32 compare kernel overrun its slot.
///
/// Empty tensors (`num_elements() == 0`) still get a 1-element slot so every
/// NodeId has an offset — matching rlx-wgpu. Skipping them left `arena.offset`
/// panicking on LuxTTS-sized CFM graphs (ScatterND / empty ConstantOfShape
/// consumers still lower a kernel that touches the id).
fn arena_slot_bytes(node: &rlx_ir::Node, align: usize) -> usize {
    let elems = node.shape.num_elements().unwrap_or(0).max(1);
    let bytes = match node.shape.dtype() {
        DType::U8 | DType::I8 => elems,
        // Complex simulates on f32 lanes: C64 = 2 lanes/elem (8 B), C128 = 4
        // lanes/elem (16 B, df64). Sizing these `elems * 4` (as the `_` arm did)
        // truncated the imaginary/low lanes — the same class of bug as blanket-
        // applying `size_bytes()`, which would break U8/Bool (1 native byte but
        // stored as one f32 lane). So scope the multi-lane widening to complex.
        DType::C64 => elems * 8,
        DType::C128 => elems * 16,
        _ => elems * 4,
    };
    bytes.div_ceil(align) * align
}

/// Number of f32 lanes a node occupies in the f32-uniform arena's host-readback
/// view. Complex is simulated on f32 lanes (C64 = 2 lanes/elem, C128 = 4); every
/// other dtype is one f32 lane per element (I64/Bool/… widen to a single lane).
/// Used to size + read the host staging slot so a complex output reads back ALL
/// its lanes, not just `num_elements` (which would truncate to the real parts).
pub(crate) fn arena_lane_count(shape: &rlx_ir::Shape) -> usize {
    let elems = shape.num_elements().unwrap_or(0);
    match shape.dtype() {
        DType::C64 => elems * 2,
        DType::C128 => elems * 4,
        _ => elems,
    }
}

/// Cast op ids for the shared unary kernel (`unary.cu` cases 100–106). Kept
/// in sync with rlx-rocm (same kernel) and rlx-vulkan / rlx-oneapi.
pub(crate) const CAST_F32_TO_I8: u32 = 100;
pub(crate) const CAST_F32_TO_I16: u32 = 101;
pub(crate) const CAST_F32_TO_I32: u32 = 102;
pub(crate) const CAST_F32_TO_I64: u32 = 103;
pub(crate) const CAST_F32_TO_U8: u32 = 104;
pub(crate) const CAST_F32_TO_U32: u32 = 105;
pub(crate) const CAST_TO_BOOL: u32 = 106;
/// Unpack an I8 / U8 param, held as raw bytes (`set_param_bytes`), to f32.
pub(crate) const CAST_I8_BYTES_TO_F32: u32 = 107;
pub(crate) const CAST_U8_BYTES_TO_F32: u32 = 108;

/// The unpack selector for a float cast of an I8 / U8 `Param` or `Input`. Both
/// are uploaded as raw bytes, one per element, so [`classify_cast`]'s identity
/// relabel would make the consumer read the packed bytes as f32 bits.
pub(crate) fn packed_param_cast(graph: &Graph, node: &rlx_ir::Node) -> Option<u32> {
    let Op::Cast { to } = &node.op else {
        return None;
    };
    let src = graph.node(node.inputs[0]);
    // Inputs too: an I8/U8 input's slot is byte-sized and its upload packs the
    // values back to bytes, exactly like a param's.
    if !matches!(src.op, Op::Param { .. } | Op::Input { .. }) || !to.is_float() {
        return None;
    }
    match src.shape.dtype() {
        DType::I8 => Some(CAST_I8_BYTES_TO_F32),
        DType::U8 => Some(CAST_U8_BYTES_TO_F32),
        _ => None,
    }
}

/// How an `Op::Cast` lowers on the f32-uniform arena.
pub(crate) enum CastLower {
    /// Value-preserving relabel — alias the input slot. Covers same-dtype,
    /// int→float, float→float (F16/BF16/F64 are all f32-stored here), int→int,
    /// and bool→int/float.
    Identity,
    /// A real elementwise conversion via the unary kernel with this op id
    /// (float→int trunc-saturate, or →Bool `x != 0`).
    Kernel(u32),
    /// A complex cast (real↔C64, real↔C128, C64↔C128) — pure f32-lane moves via
    /// the standalone `complex_cast` kernel. Carries the mode (0..5, see
    /// `complex_cast.cu`). Needs its own (complex-sized) slot, not an alias.
    Complex(u32),
    /// Not representable in an f32 arena (F64 has no lane storage) — reject.
    Reject,
}

/// Classify a `Cast(src → dst)` on the f32-uniform arena. float→int truncates
/// toward zero + saturates (Rust `as` / rlx-cpu); →Bool is `x != 0`. F16/BF16/
/// F64 are demoted to f32 storage so casts to/from them are identity relabels;
/// only complex (C64) conversions are rejected.
pub(crate) fn classify_cast(src: DType, dst: DType) -> CastLower {
    if src == dst {
        return CastLower::Identity; // pure relabel (also covers C64→C64 / C128→C128)
    }
    // Complex casts (real↔C64, real↔C128, C64↔C128) are pure f32-lane moves on
    // the simulated-complex arena. F64 is the one component type with no f32-lane
    // storage here, so a complex cast touching F64 (real side) is still rejected.
    if src.is_complex() || dst.is_complex() {
        if src == DType::F64 || dst == DType::F64 {
            return CastLower::Reject;
        }
        let mode = match (src, dst) {
            (s, DType::C64) if !s.is_complex() => 0,  // real → C64
            (DType::C64, d) if !d.is_complex() => 1,  // C64 → real
            (s, DType::C128) if !s.is_complex() => 2, // real → C128
            (DType::C128, d) if !d.is_complex() => 3, // C128 → real
            (DType::C64, DType::C128) => 4,
            (DType::C128, DType::C64) => 5,
            _ => return CastLower::Reject,
        };
        return CastLower::Complex(mode);
    }
    if dst == DType::Bool {
        return CastLower::Kernel(CAST_TO_BOOL);
    }
    if src.is_float() && dst.is_int() {
        return CastLower::Kernel(match dst {
            DType::I8 => CAST_F32_TO_I8,
            DType::I16 => CAST_F32_TO_I16,
            DType::I32 => CAST_F32_TO_I32,
            DType::I64 => CAST_F32_TO_I64,
            DType::U8 => CAST_F32_TO_U8,
            DType::U32 => CAST_F32_TO_U32,
            _ => unreachable!("is_int() covers all integer dtypes"),
        });
    }
    CastLower::Identity
}

/// True when a Cast node needs its own slot + a conversion kernel (float→int /
/// →Bool), or must be rejected — i.e. it is *not* an identity relabel and so
/// must NOT alias the input slot.
pub(crate) fn cast_is_kernel(graph: &Graph, node: &rlx_ir::Node) -> bool {
    match &node.op {
        Op::Cast { to } => {
            packed_param_cast(graph, node).is_some()
                || !matches!(
                    classify_cast(graph.node(node.inputs[0]).shape.dtype(), *to),
                    CastLower::Identity
                )
        }
        _ => false,
    }
}

/// Arena-**aliased**: the node shares its first input's slot instead of getting a
/// fresh one. Reshape / StopGradient always, and Cast only when it is an identity
/// relabel. float→int / →Bool casts get their own slot (see [`cast_is_kernel`]).
///
/// NOTE: aliasing is not the same as "no kernel". Reshape / StopGradient / identity
/// Cast are both aliased AND no-ops, but [`Op::KvAppend`] is aliased and still
/// encodes a `Step::KvAppend` row write — that is the whole point of the op (grow
/// the cache in place). This mirrors the shared planner's split between
/// `pure_view_offset` (aliases KvAppend) and `rlx_opt::is_pure_view` (excludes it
/// from the backend Nop predicate) in `rlx-compile/src/memory.rs`. Leaving
/// KvAppend out here silently gave its output a fresh, uninitialised slot, so the
/// one written row landed in a buffer whose other rows were garbage.
#[inline]
fn is_arena_view(graph: &Graph, node: &rlx_ir::Node) -> bool {
    match &node.op {
        Op::Reshape { .. } | Op::StopGradient | Op::KvAppend { .. } => true,
        Op::Cast { .. } => !cast_is_kernel(graph, node),
        _ => false,
    }
}

/// Byte offset of a `Narrow` that is one contiguous block of its input (every
/// dim before `axis` is 1), when it can be an offset view of the input's slot:
/// real dtype, block start a multiple of `align`, not a graph output, and not
/// fed to a `KvAppend` (which writes its input in place).
fn narrow_view_bytes(graph: &Graph, node: &rlx_ir::Node, align: usize) -> Option<usize> {
    let Op::Narrow { axis, start, .. } = &node.op else {
        return None;
    };
    if node.shape.dtype().is_complex() || graph.outputs.contains(&node.id) {
        return None;
    }
    let dims = graph.node(*node.inputs.first()?).shape.dims();
    let static_dim = |d: &rlx_ir::Dim| d.is_static().then(|| d.unwrap_static());
    if !dims[..*axis].iter().all(|d| static_dim(d) == Some(1)) {
        return None;
    }
    let inner = dims[*axis + 1..]
        .iter()
        .map(static_dim)
        .product::<Option<usize>>()?;
    let bytes = start * inner * 4;
    let writes_input = graph
        .nodes()
        .iter()
        .any(|u| matches!(u.op, Op::KvAppend { .. }) && u.inputs.first() == Some(&node.id));
    (bytes.is_multiple_of(align) && !writes_input).then_some(bytes)
}

pub(crate) use rlx_opt::gather_fold::{
    GatherFolds, GatherMode, negs_folded_into_concat, table_segments,
};

/// [`rlx_opt::gather_fold::gather_folds`] with every fold rlx-cuda runs; a
/// step does not write through a Transpose an FFT reads through. Tables are
/// not read through Transposes: the GEMM before them writes transposed
/// (`matmul_transpose_folds`).
pub(crate) fn gather_folds(graph: &Graph) -> GatherFolds {
    let (_, fft_replaced) = fft_folds(graph);
    let opts = rlx_opt::gather_fold::GatherFoldOptions {
        read_through: false,
        ..rlx_opt::gather_fold::GatherFoldOptions::ALL
    };
    rlx_opt::gather_fold::gather_folds(graph, opts, &fft_replaced)
}

pub(crate) use rlx_opt::fft_fold::{FftFold, fft_fold_maps, write_through_map};

/// [`rlx_opt::fft_fold::fft_folds`] for rlx-cuda's single-kernel radix-2 FFT.
pub(crate) fn fft_folds(graph: &Graph) -> (HashMap<NodeId, FftFold>, HashSet<NodeId>) {
    rlx_opt::fft_fold::fft_folds(graph, |n| {
        rlx_ir::fft::FftGpuPlan::new(n).is_some_and(|p| p.single_inner_only())
    })
}

/// 2-D f32 `MatMul`s whose only reader is a `[1, 0]` Transpose: the GEMM
/// writes the transposed product into that Transpose's slot directly
/// (`Step::MatmulT`), and the Transpose never runs. Not when an FFT reads
/// through that Transpose instead (see [`fft_folds`]).
pub(crate) fn matmul_transpose_folds(graph: &Graph) -> HashMap<NodeId, NodeId> {
    let mut readers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for n in graph.nodes() {
        for &i in &n.inputs {
            readers.entry(i).or_default().push(n.id);
        }
    }
    let (_, fft_replaced) = fft_folds(graph);
    let f32_2d = |id: NodeId| {
        let s = &graph.node(id).shape;
        s.dtype() == DType::F32 && s.rank() == 2
    };
    graph
        .nodes()
        .iter()
        .filter(|n| {
            matches!(n.op, Op::MatMul)
                && n.inputs.len() == 2
                && f32_2d(n.id)
                && f32_2d(n.inputs[0])
                && f32_2d(n.inputs[1])
                && !graph.outputs.contains(&n.id)
        })
        .filter_map(|n| match readers.get(&n.id).map(Vec::as_slice) {
            Some([t])
                if matches!(&graph.node(*t).op, Op::Transpose { perm } if perm == &[1, 0])
                    && !fft_replaced.contains(t) =>
            {
                Some((n.id, *t))
            }
            _ => None,
        })
        .collect()
}

/// Nodes that reach one of `roots` through a pure view chain (Reshape /
/// StopGradient / identity Cast), mapped to the root they alias.
///
/// The shared-parameter path needs this: hoisting a `Op::Param` out of the arena
/// plan also orphans every view of it, because the planner's alias pass resolves
/// views by looking their root up in `assignments`. `Op::KvAppend` is
/// deliberately NOT followed here — it aliases its input but *writes* to it, so
/// it must never be folded onto shared, read-only parameter storage.
pub fn view_alias_closure(graph: &Graph, roots: &HashSet<NodeId>) -> HashMap<NodeId, NodeId> {
    let mut root_of: HashMap<NodeId, NodeId> = HashMap::new();
    let mut out = HashMap::new();
    for node in graph.nodes() {
        let is_view = matches!(&node.op, Op::Reshape { .. } | Op::StopGradient)
            || matches!(&node.op, Op::Cast { .. } if !cast_is_kernel(graph, node));
        let r = if is_view {
            match node.inputs.first() {
                Some(in_id) => *root_of.get(in_id).unwrap_or(in_id),
                None => node.id,
            }
        } else {
            node.id
        };
        root_of.insert(node.id, r);
        if r != node.id && roots.contains(&r) {
            out.insert(node.id, r);
        }
    }
    out
}

/// Same f32-uniform layout as rlx-wgpu (every tensor is f32; Reshape/Cast/
/// StopGradient alias the input slot — a zero-copy relabel), but with
/// **liveness-aware slot reuse**: buffers whose live ranges don't overlap share
/// device memory instead of each getting a fresh offset.
///
/// The old planner gave every node a unique sequential slot, so the arena grew
/// to the *sum* of every intermediate. On an unrolled 28-layer GGUF decode graph
/// that summed to ~3.9 GiB for a 0.6B model and OOM'd the device (rlx-cuda only
/// ever reached the model on CPU/Vulkan). Reuse drops it to roughly the peak live
/// set + resident weights.
///
/// Safe for CUDA specifically: kernels dispatch in schedule order on the default
/// stream (in-order), and views — Reshape/Cast, and a `Narrow` that is one
/// contiguous block of a computed tensor (an offset into its slot, see
/// `narrow_view_bytes`; other Narrows are real copies) — have their reads
/// attributed to the alias root, so a view's consumer keeps the underlying
/// buffer alive. Set `RLX_CUDA_ARENA_NO_REUSE=1` to
/// fall back to the old unique-slot-per-node behaviour.
pub fn plan_f32_uniform(graph: &Graph, align: usize) -> MemoryPlan {
    plan_f32_uniform_excluding(graph, align, &HashSet::new())
}

/// Same planner, but `exclude`d nodes get NO slot in this arena — their storage
/// lives elsewhere. Used by the shared-parameter path ([`crate::vmem`]): params
/// are hoisted into a device-wide region mapped in front of every arena, so
/// leaving their slots here would waste exactly the bytes we set out to save.
/// The caller must supply offsets for every excluded node.
pub fn plan_f32_uniform_excluding(
    graph: &Graph,
    align: usize,
    exclude: &HashSet<NodeId>,
) -> MemoryPlan {
    plan_f32_uniform_with_half(graph, align, exclude, &HashMap::new())
}

/// F16 / BF16 `Op::Param`s whose every reader is a matmul taking them as the
/// unbatched B operand. Those can keep a native 2-B slot: the matmul step
/// widens them into an f32 scratch right before its GEMM (`Step::Matmul`'s
/// `b_half`), so no kernel ever reads them as f32 in place. Any other reader
/// (a Concat, a view, a Gather) keeps the f32-wide slot.
pub fn matmul_only_half_params(graph: &Graph) -> HashMap<NodeId, HalfDtype> {
    let mut out: HashMap<NodeId, HalfDtype> = HashMap::new();
    for node in graph.nodes() {
        if !matches!(node.op, Op::Param { .. }) {
            continue;
        }
        let dt = match node.shape.dtype() {
            DType::F16 => HalfDtype::F16,
            DType::BF16 => HalfDtype::Bf16,
            _ => continue,
        };
        if node.shape.rank() == 2 && node.shape.num_elements().is_some_and(|n| n > 0) {
            out.insert(node.id, dt);
        }
    }
    for &o in &graph.outputs {
        out.remove(&o);
    }
    for node in graph.nodes() {
        let matmul =
            matches!(node.op, Op::MatMul | Op::FusedMatMulBiasAct { .. }) && node.inputs.len() >= 2;
        for (slot, inp) in node.inputs.iter().enumerate() {
            if !out.contains_key(inp) {
                continue;
            }
            let as_b = matmul && slot == 1 && node.inputs[0] != *inp && {
                let a = &graph.node(node.inputs[0]).shape;
                a.rank() >= 2 && node.shape.rank() == a.rank()
            };
            if !as_b {
                out.remove(inp);
            }
        }
    }
    out
}

/// Packed GGUF weight params that every reader addresses through a **64-bit
/// byte offset**, so their slot may sit anywhere in the arena — including past
/// the 16 GiB (2^32 f32-element) ceiling that every *other* kernel's 32-bit
/// index cannot reach.
pub fn gguf_weight_params(graph: &Graph, min_bytes: usize) -> HashSet<NodeId> {
    let outputs: HashSet<NodeId> = graph.outputs.iter().copied().collect();
    let mut out = HashSet::new();
    for node in graph.nodes() {
        if !matches!(node.op, Op::Param { .. }) || outputs.contains(&node.id) {
            continue;
        }
        let bytes = node
            .shape
            .size_bytes()
            .unwrap_or_else(|| node.shape.num_elements().unwrap_or(0) * 4);
        if bytes < min_bytes {
            continue;
        }
        out.insert(node.id);
    }
    if out.is_empty() {
        return out;
    }
    let u64_reader = |op: &Op| {
        matches!(
            op,
            Op::DequantMatMul { scheme } | Op::DequantGroupedMatMul { scheme }
                if scheme.is_gguf()
        )
    };
    let is_view = |op: &Op| matches!(op, Op::Reshape { .. } | Op::StopGradient | Op::Cast { .. });
    let mut ok: HashSet<NodeId> = graph
        .nodes()
        .iter()
        .filter(|n| u64_reader(&n.op))
        .map(|n| n.id)
        .collect();
    loop {
        let mut grew = false;
        for node in graph.nodes() {
            if ok.contains(&node.id) || !is_view(&node.op) {
                continue;
            }
            let mut consumers = 0usize;
            let mut all_ok = true;
            for c in graph.nodes() {
                if c.inputs.contains(&node.id) {
                    consumers += 1;
                    all_ok &= ok.contains(&c.id);
                }
            }
            if consumers > 0 && all_ok {
                ok.insert(node.id);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    for node in graph.nodes() {
        for &inp in &node.inputs {
            if out.contains(&inp) && !ok.contains(&node.id) {
                out.remove(&inp);
            }
        }
    }
    out
}

/// Place `hi` params after the planned arena and scratch regions.
pub fn place_gguf_params_high(
    plan: &mut MemoryPlan,
    graph: &Graph,
    hi: &HashSet<NodeId>,
    align: usize,
) {
    let align = align.max(1);
    let mut off = plan.arena_size.div_ceil(align) * align;
    let mut ids: Vec<NodeId> = hi.iter().copied().collect();
    ids.sort_unstable();
    for id in ids {
        let size = arena_slot_bytes(graph.node(id), align).max(align);
        off = off.div_ceil(align) * align;
        plan.assignments
            .insert(id, BufferSlot { offset: off, size });
        off += size;
    }
    if !hi.is_empty() {
        plan.arena_size = off;
    }
}

/// Verify every remaining `u32`-addressed slot ends within `u32::MAX` f32 elements (16 GiB).
pub fn u32_reach_ok(
    plan: &MemoryPlan,
    graph: &Graph,
    hi: &HashSet<NodeId>,
) -> Result<(), (NodeId, usize, usize, usize)> {
    for (id, slot) in &plan.assignments {
        if hi.contains(id) {
            continue;
        }
        if (slot.offset + slot.size) / 4 > u32::MAX as usize {
            return Err((*id, slot.offset, slot.offset + slot.size, slot.size));
        }
        let _ = graph;
    }
    Ok(())
}

/// [`plan_f32_uniform_excluding`], with the `native_half` params (see
/// [`matmul_only_half_params`]) given 2-B slots instead of f32-wide ones.
pub fn plan_f32_uniform_with_half(
    graph: &Graph,
    align: usize,
    exclude: &HashSet<NodeId>,
    native_half: &HashMap<NodeId, HalfDtype>,
) -> MemoryPlan {
    let align = align.max(1);
    let nodes = graph.nodes();
    let n = nodes.len();
    let schedule: Vec<NodeId> = nodes.iter().map(|nd| nd.id).collect();

    // Resolve each node to the buffer-owning ancestor it aliases (view chains),
    // and its byte offset in that buffer (non-zero only below a Narrow view).
    let mut root_of: HashMap<NodeId, NodeId> = HashMap::with_capacity(n);
    let mut view_off: HashMap<NodeId, usize> = HashMap::new();
    for node in nodes {
        let parent = node.inputs.first().map(|i| *root_of.get(i).unwrap_or(i));
        let narrow = narrow_view_bytes(graph, node, align).filter(|_| {
            // Only into a computed buffer this plan owns: Params / Inputs /
            // Constants may live elsewhere (shared params) or be re-uploaded.
            parent.is_some_and(|r| {
                !exclude.contains(&r)
                    && !native_half.contains_key(&r)
                    && !matches!(
                        graph.node(r).op,
                        Op::Param { .. } | Op::Input { .. } | Op::Constant { .. }
                    )
            })
        });
        let root = match (parent, narrow) {
            (Some(r), Some(bytes)) => {
                let base = view_off.get(&node.inputs[0]).copied().unwrap_or(0);
                view_off.insert(node.id, base + bytes);
                r
            }
            (Some(r), None) if is_arena_view(graph, node) => {
                if let Some(&o) = view_off.get(&node.inputs[0]) {
                    view_off.insert(node.id, o);
                }
                r
            }
            _ => node.id,
        };
        root_of.insert(node.id, root);
    }
    let root = |id: NodeId| -> NodeId { root_of.get(&id).copied().unwrap_or(id) };

    let no_reuse = rlx_ir::env::flag("RLX_CUDA_ARENA_NO_REUSE");

    // Liveness per owning buffer: birth = first step it (or an alias) is produced;
    // death = last step any node reads it (reads charged to the alias root).
    let mut birth: HashMap<NodeId, usize> = HashMap::new();
    let mut death: HashMap<NodeId, usize> = HashMap::new();
    for (i, node) in nodes.iter().enumerate() {
        let r = root(node.id);
        birth.entry(r).and_modify(|b| *b = (*b).min(i)).or_insert(i);
        death.entry(r).and_modify(|d| *d = (*d).max(i)).or_insert(i);
        for &inp in &node.inputs {
            let ri = root(inp);
            death
                .entry(ri)
                .and_modify(|d| *d = (*d).max(i))
                .or_insert(i);
            birth.entry(ri).or_insert(0);
        }
    }
    // Static weight packs live to graph end.
    //
    // A `Concat`/`Cast`/`Expand` over `Param`s — the fused QKV and gate+up
    // weights the matmul-fusion passes build — is invariant across `run()`s, so
    // the backend materialises it once and skips it after (see the marking in
    // `backend/compile.rs`). That is only sound if nothing else is assigned its
    // slot, which liveness reuse will happily do: a pack dies at its consuming
    // GEMM, and the very next activation lands on top of it.
    //
    // `rlx-compile`'s planner pins these via `extend_static_weight_pack_liveness`,
    // but THIS planner is CUDA's own and never went through it — so the packs
    // were being reused, the exclusivity check correctly refused to skip them,
    // and the optimisation was silently dead on anything past one layer.
    // Measured on a 28-layer decode-shaped graph: 0 of 140 pack steps qualified
    // before this, 140 after.
    //
    // Costs the packs' bytes in arena residency, which is inherent: skipping the
    // recompute means keeping the result.
    // Conditional on the same switch that controls the skip: pinning without
    // skipping is the worst of both worlds — it pays the residency and buys
    // nothing. `RLX_STATIC_WEIGHT_PACK=0` gives back the ~940 MB (measured on a
    // 28-layer decode graph, roughly +67% arena) along with the recompute.
    if rlx_opt::memory::static_weight_pack_skip_enabled() {
        let mut memo: HashMap<NodeId, bool> = HashMap::new();
        for node in nodes {
            if matches!(
                node.op,
                Op::Param { .. } | Op::Constant { .. } | Op::Input { .. }
            ) {
                continue;
            }
            if !rlx_opt::memory::is_static_weight_tensor(graph, node.id, &mut memo) {
                continue;
            }
            let r = root(node.id);
            // Birth 0 too, as `extend_static_weight_pack_liveness` does: a buffer
            // that dies before the pack is built is written again on the next
            // run, over a pack that is not.
            birth.insert(r, 0);
            death.entry(r).and_modify(|d| *d = n).or_insert(n);
        }
    }

    // Elided broadcast (see `Step::BinaryBroadcast`): the CUDA backend folds an
    // `Op::Expand` that feeds only `Op::Binary` into a stride-aware read of the
    // Expand's *input* at the Binary. That input must therefore stay live as long
    // as the Expand's output would — otherwise its slot is recycled before the
    // Binary reads it (silent wrong values). Extend it for every Expand input;
    // over-extending a materialized Expand's input is harmless (they're small
    // broadcast tensors) and keeps this independent of the compile-time elide set.
    for node in nodes {
        if matches!(node.op, Op::Expand { .. }) {
            if let Some(&pin) = node.inputs.first() {
                let de = *death.get(&root(node.id)).unwrap_or(&n);
                let p = root(pin);
                death
                    .entry(p)
                    .and_modify(|d| *d = (*d).max(de))
                    .or_insert(de);
            }
        }
    }

    // Fused gathers (see `gather_folds`): the step reads their indices and
    // tables — through an elided Concat, its inputs — when it runs, and a
    // Transpose it writes through is live from then on.
    {
        let folds = gather_folds(graph);
        let negs = negs_folded_into_concat(graph);
        let pos: HashMap<NodeId, usize> =
            nodes.iter().enumerate().map(|(i, nd)| (nd.id, i)).collect();
        for (o, t) in &folds.write_through {
            let at = pos[o];
            birth
                .entry(root(*t))
                .and_modify(|b| *b = (*b).min(at))
                .or_insert(at);
        }
        for (&out, fold) in &folds.by_out {
            let at = *death.get(&root(out)).unwrap_or(&n);
            for &g in &fold.gathers {
                let (table, idx) = (graph.node(g).inputs[0], graph.node(g).inputs[1]);
                let srcs = table_segments(graph, table, &folds, &negs)
                    .into_iter()
                    .map(|(src, _, _)| src)
                    .chain([idx]);
                for src in srcs {
                    death
                        .entry(root(src))
                        .and_modify(|d| *d = (*d).max(at))
                        .or_insert(at);
                }
            }
        }
    }

    // GEMMs writing their transposed product (see `matmul_transpose_folds`):
    // the Transpose's slot is live from the GEMM on.
    {
        let pos: HashMap<NodeId, usize> =
            nodes.iter().enumerate().map(|(i, nd)| (nd.id, i)).collect();
        for (mm, t) in matmul_transpose_folds(graph) {
            let at = pos[&mm];
            birth
                .entry(root(t))
                .and_modify(|b| *b = (*b).min(at))
                .or_insert(at);
        }
    }

    // FFTs reading through / writing into Transposes (see `fft_folds`): the
    // source lives until the FFT, the written slot from it.
    {
        let pos: HashMap<NodeId, usize> =
            nodes.iter().enumerate().map(|(i, nd)| (nd.id, i)).collect();
        for (fft, fold) in fft_folds(graph).0 {
            let at = pos[&fft];
            if let Some((src, _)) = fold.input {
                death
                    .entry(root(src))
                    .and_modify(|d| *d = (*d).max(at))
                    .or_insert(at);
            }
            if let Some(t) = fold.output {
                birth
                    .entry(root(t))
                    .and_modify(|b| *b = (*b).min(at))
                    .or_insert(at);
            }
        }
    }

    // Folded Neg (see `negs_folded_into_concat`): its Concats read the Neg's
    // input, so that input lives as long as the Neg's output would.
    for id in negs_folded_into_concat(graph) {
        let de = *death.get(&root(id)).unwrap_or(&n);
        let p = root(graph.node(id).inputs[0]);
        death
            .entry(p)
            .and_modify(|d| *d = (*d).max(de))
            .or_insert(de);
    }

    // Params / Inputs / Constants are resident for the whole execution; graph
    // outputs must survive to the final read-back. Never let these be reused.
    for node in nodes {
        if matches!(
            node.op,
            Op::Param { .. } | Op::Input { .. } | Op::Constant { .. }
        ) {
            let r = root(node.id);
            birth.insert(r, 0);
            death.insert(r, n);
        }
    }
    for &out in &graph.outputs {
        death.insert(root(out), n);
    }

    // Buffer-owning nodes to place (alias nodes borrow their root's slot later).
    struct Buf {
        id: NodeId,
        size: usize,
        birth: usize,
        death: usize,
    }
    let mut bufs: Vec<Buf> = Vec::new();
    for node in nodes {
        if root(node.id) != node.id || exclude.contains(&node.id) {
            continue;
        }
        // A float→int / →Bool Cast writes f32 lanes via the unary kernel, so its
        // own slot must be f32-sized even when the dst dtype (I8/U8) would
        // otherwise byte-pack. A COMPLEX cast, however, produces a genuine
        // multi-lane (C64=2, C128=4) output — it must keep its complex-sized
        // slot (`arena_slot_bytes`), not the `elems * 4` single-lane sizing.
        let size = if native_half.contains_key(&node.id) {
            let elems = node.shape.num_elements().unwrap_or(0).max(1);
            (elems * 2).div_ceil(align) * align
        } else if cast_is_kernel(graph, node) && !node.shape.dtype().is_complex() {
            let elems = node.shape.num_elements().unwrap_or(0).max(1);
            (elems * 4).div_ceil(align) * align
        } else {
            arena_slot_bytes(node, align)
        };
        bufs.push(Buf {
            id: node.id,
            size,
            birth: *birth.get(&node.id).unwrap_or(&0),
            death: *death.get(&node.id).unwrap_or(&n),
        });
    }

    let plan_t0 = Instant::now();
    let mut assignments: HashMap<NodeId, BufferSlot> = HashMap::with_capacity(bufs.len());
    let mut arena_size = 0usize;

    if no_reuse {
        // Unique sequential slots (debug / parity).
        bufs.sort_by_key(|b| std::cmp::Reverse(b.size));
        for b in &bufs {
            let off = arena_size.div_ceil(align) * align;
            assignments.insert(
                b.id,
                BufferSlot {
                    offset: off,
                    size: b.size,
                },
            );
            arena_size = off + b.size;
        }
    } else {
        // O(B log B) free-list allocator. Birth-order placement with a min-heap
        // of retirements replaces the old O(B²) "scan all live placed buffers"
        // planner — fusion-disabled packed Qwen35 graphs have ~90k buffers and
        // the quadratic path dominated the ~200s CUDA compile.
        bufs.sort_by(|a, b| {
            a.birth
                .cmp(&b.birth)
                .then_with(|| b.size.cmp(&a.size))
                .then_with(|| a.id.0.cmp(&b.id.0))
        });

        // Free interval keyed by start offset → length.
        let mut free: BTreeMap<usize, usize> = BTreeMap::new();
        #[derive(Eq, PartialEq)]
        struct Retire {
            death: usize,
            offset: usize,
            size: usize,
        }
        impl Ord for Retire {
            fn cmp(&self, other: &Self) -> Ordering {
                // Min-heap on death via reverse ordering.
                other
                    .death
                    .cmp(&self.death)
                    .then_with(|| self.offset.cmp(&other.offset))
            }
        }
        impl PartialOrd for Retire {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        let mut retire: BinaryHeap<Retire> = BinaryHeap::new();

        let insert_free = |free: &mut BTreeMap<usize, usize>, mut off: usize, mut size: usize| {
            if size == 0 {
                return;
            }
            // Merge with previous interval if contiguous.
            if let Some((&po, &ps)) = free.range(..=off).next_back() {
                if po + ps == off {
                    free.remove(&po);
                    off = po;
                    size += ps;
                } else if po + ps > off {
                    // Overlap should not happen; clamp to end of prev.
                    let end = off + size;
                    let start = po + ps;
                    if end <= start {
                        return;
                    }
                    off = start;
                    size = end - start;
                }
            }
            let end = off + size;
            // Merge with next interval if contiguous.
            if let Some((&no, &ns)) = free.range(off..).next() {
                if no == end {
                    free.remove(&no);
                    size += ns;
                } else if no < end {
                    let merged_end = no + ns;
                    free.remove(&no);
                    size = merged_end.saturating_sub(off);
                }
            }
            if size > 0 {
                free.insert(off, size);
            }
        };

        for b in &bufs {
            // Release slots whose live range ended before this birth.
            while let Some(top) = retire.peek() {
                if top.death >= b.birth {
                    break;
                }
                let r = retire.pop().unwrap();
                insert_free(&mut free, r.offset, r.size);
            }

            // Best-fit among free holes (aligned).
            let mut best: Option<(usize, usize, usize)> = None; // waste, map_key, aligned_off
            for (&fo, &fs) in &free {
                let a = fo.div_ceil(align) * align;
                if a.saturating_add(b.size) <= fo.saturating_add(fs) {
                    let waste = fo.saturating_add(fs).saturating_sub(a + b.size) + (a - fo);
                    let cand = (waste, fo, a);
                    best = Some(match best {
                        None => cand,
                        Some(cur) => {
                            if cand.0 < cur.0 || (cand.0 == cur.0 && cand.2 < cur.2) {
                                cand
                            } else {
                                cur
                            }
                        }
                    });
                }
            }

            let off = if let Some((_, key, aligned)) = best {
                let fs = free.remove(&key).unwrap();
                let hole_end = key + fs;
                if aligned > key {
                    insert_free(&mut free, key, aligned - key);
                }
                let used_end = aligned + b.size;
                if used_end < hole_end {
                    insert_free(&mut free, used_end, hole_end - used_end);
                }
                aligned
            } else {
                let a = arena_size.div_ceil(align) * align;
                arena_size = a + b.size;
                a
            };

            assignments.insert(
                b.id,
                BufferSlot {
                    offset: off,
                    size: b.size,
                },
            );
            retire.push(Retire {
                death: b.death,
                offset: off,
                size: b.size,
            });
            arena_size = arena_size.max(off + b.size);
        }
    }

    if rlx_ir::env::flag("RLX_CUDA_COMPILE_TIMING") || rlx_ir::env::flag("RLX_CUDA_ARENA_DEBUG") {
        eprintln!(
            "[cuda-arena] planned {} bufs → {:.3} GiB in {:.2?}",
            bufs.len(),
            arena_size as f64 / (1u64 << 30) as f64,
            plan_t0.elapsed()
        );
    }

    if rlx_ir::env::flag("RLX_CUDA_ARENA_DEBUG") {
        let node_by_id: HashMap<NodeId, &rlx_ir::Node> =
            nodes.iter().map(|nd| (nd.id, nd)).collect();
        let (mut resident, mut transient) = (0usize, 0usize);
        for b in &bufs {
            match node_by_id.get(&b.id).map(|nd| &nd.op) {
                Some(Op::Param { .. } | Op::Input { .. } | Op::Constant { .. }) => {
                    resident += b.size
                }
                _ => transient += b.size,
            }
        }
        let gib = |x: usize| x as f64 / (1u64 << 30) as f64;
        eprintln!(
            "[cuda-arena] {} bufs: resident(param/input/const)={:.3} GiB, transient={:.3} GiB, peak={:.3} GiB",
            bufs.len(),
            gib(resident),
            gib(transient),
            gib(arena_size)
        );
        let mut by_size: Vec<&Buf> = bufs.iter().collect();
        by_size.sort_by_key(|b| std::cmp::Reverse(b.size));
        for b in by_size.iter().take(14) {
            if let Some(nd) = node_by_id.get(&b.id) {
                let label = match &nd.op {
                    Op::Param { name } => format!("Param({name})"),
                    Op::Input { name } => format!("Input({name})"),
                    Op::Constant { .. } => "Constant".to_string(),
                    other => format!("{other:?}").chars().take(40).collect(),
                };
                let dims: Vec<i64> = (0..nd.shape.rank())
                    .map(|i| {
                        let d = nd.shape.dim(i);
                        if d.is_static() {
                            d.unwrap_static() as i64
                        } else {
                            -1
                        }
                    })
                    .collect();
                eprintln!(
                    "  [{:.3} GiB] {label} dtype={:?} shape={:?} live[{}..{}]",
                    gib(b.size),
                    nd.shape.dtype(),
                    dims,
                    b.birth,
                    b.death
                );
            }
        }
    }

    // Alias nodes (Reshape/Cast/StopGradient, block Narrows) borrow their
    // root's slot, at their offset into it.
    for node in nodes {
        let r = root(node.id);
        if r != node.id
            && let Some(root_slot) = assignments.get(&r).cloned()
        {
            let slot = match view_off.get(&node.id) {
                Some(&o) => BufferSlot {
                    offset: root_slot.offset + o,
                    size: root_slot.size - o,
                },
                None => root_slot,
            };
            assignments.insert(node.id, slot);
        }
    }

    // Every NodeId must have a slot — compile lowers kernels that touch ids
    // even when the tensor is empty / an unresolved view chain. Give orphans a
    // dedicated aligned byte at the end of the arena (LuxTTS fm_decoder panic).
    let mut orphan_off = arena_size.div_ceil(align) * align;
    for node in nodes {
        if assignments.contains_key(&node.id) || exclude.contains(&node.id) {
            continue;
        }
        let size = arena_slot_bytes(node, align).max(align);
        assignments.insert(
            node.id,
            BufferSlot {
                offset: orphan_off,
                size,
            },
        );
        orphan_off += size;
    }
    arena_size = orphan_off.max(arena_size);

    MemoryPlan {
        arena_size,
        assignments,
        schedule,
    }
}

impl Arena {
    pub fn from_plan(ctx: &Arc<CudaContext>, plan: &MemoryPlan) -> Self {
        let n_f32 = plan.arena_size.div_ceil(4);
        let buffer = ManuallyDrop::new(pool_acquire_f32(ctx, n_f32));
        let mut offsets = HashMap::new();
        let mut lens = HashMap::new();
        for (id, slot) in &plan.assignments {
            offsets.insert(*id, slot.offset);
            lens.insert(*id, slot.size);
        }
        Self {
            buffer,
            offsets,
            lens,
            size: plan.arena_size,
            half_buffer: None,
            half_offsets: HashMap::new(),
            half_by_f32_off: HashMap::new(),
            native_half: HashMap::new(),
            half_size: 0,
            vmem: None,
            shared_skip_upload: HashSet::new(),
        }
    }

    /// Arena backed by a shared-parameter VMM range: the device-wide param
    /// region is mapped at the front and this executable's activations follow.
    ///
    /// `param_offsets` are byte offsets *within the region* (identical across
    /// executables); planner offsets are relative and get shifted by `act_base`.
    pub fn from_plan_vmem(
        ctx: &Arc<CudaContext>,
        plan: &MemoryPlan,
        snap: &crate::vmem::RegionSnapshot,
        param_offsets: &HashMap<NodeId, (usize, usize)>,
        skip_upload: HashSet<NodeId>,
    ) -> Result<Self, cudarc::driver::sys::CUresult> {
        let va = crate::vmem::VirtualArena::new(ctx.cu_device(), snap, plan.arena_size)?;
        let act_base = va.act_base;
        let shared_base = va.shared_base;
        let total = va.total_bytes();
        let mut buffer = unsafe {
            ctx.default_stream()
                .upgrade_device_ptr::<f32>(va.device_ptr(), total / 4)
        };
        // Zero ONLY the private activation half (`0..shared_base`). The param
        // region is shared, so zeroing it here would wipe weights another
        // executable already uploaded.
        if zero_arena_enabled() && shared_base > act_base {
            let mut acts = buffer.slice_mut(act_base / 4..shared_base / 4);
            let _ = ctx.default_stream().memset_zeros(&mut acts);
        }
        let mut offsets = HashMap::new();
        let mut lens = HashMap::new();
        for (id, slot) in &plan.assignments {
            offsets.insert(*id, act_base + slot.offset);
            lens.insert(*id, slot.size);
        }
        for (id, (off, len)) in param_offsets {
            offsets.insert(*id, shared_base + *off);
            lens.insert(*id, *len);
        }
        Ok(Self {
            buffer: ManuallyDrop::new(buffer),
            offsets,
            lens,
            size: total,
            half_buffer: None,
            half_offsets: HashMap::new(),
            half_by_f32_off: HashMap::new(),
            native_half: HashMap::new(),
            half_size: 0,
            vmem: Some(va),
            shared_skip_upload: skip_upload,
        })
    }

    /// Byte offset at which this arena's ACTIVATION space begins. Non-zero only
    /// for a shared-param arena, where the device-wide parameter region is
    /// mapped in front. Anything that computes a raw arena offset from
    /// `MemoryPlan::arena_size` (the scratch regions in `backend/compile.rs`)
    /// must add this.
    pub fn act_base(&self) -> usize {
        self.vmem.as_ref().map_or(0, |v| v.act_base)
    }

    pub fn has(&self, id: NodeId) -> bool {
        self.offsets.contains_key(&id)
    }

    #[inline]
    pub fn f32_buf(&self) -> &CudaSlice<f32> {
        &self.buffer
    }

    #[inline]
    pub fn f32_buf_mut(&mut self) -> &mut CudaSlice<f32> {
        &mut self.buffer
    }

    #[inline]
    pub fn f32_buf_and_size(&mut self) -> (&mut CudaSlice<f32>, usize) {
        let size = self.size;
        (self.f32_buf_mut(), size)
    }

    /// Byte offset of `id`'s slot in the f32 arena. NOTE: a `usize` that
    /// **routinely exceeds `u32::MAX`** — arenas are often > 4 GiB (batch-16 conv
    /// codec ~5.6 GiB, NO_REUSE graphs ~15 GiB). A `Step` field that stashes this
    /// must keep it `u64` (byte offset) or store the f32-element index `offset / 4`
    /// in `u32` — NEVER `offset as u32`, which truncates past 4 GiB and was bug #4.
    /// See the `Step` enum doc for the full convention.
    pub fn offset(&self, id: NodeId) -> usize {
        match self.offsets.get(&id) {
            Some(&off) => off,
            None => panic!(
                "rlx-cuda arena: no offset for {id:?} ({} slots). \
                 Usually a zero-size / unresolved view node was skipped by the planner.",
                self.offsets.len()
            ),
        }
    }
    pub fn len_of(&self, id: NodeId) -> usize {
        self.lens[&id]
    }
    pub fn set_actual_len(&mut self, id: NodeId, bytes: usize) {
        self.lens.insert(id, bytes);
    }

    /// Reserve a slot in the half-precision side-buffer for `id` with
    /// `n_elems` u16 elements. Returns the offset (in u16 elements).
    /// Allocates / grows the underlying CudaSlice as needed. The
    /// caller passes the param's `f32_off` (in f32 elements) so the
    /// inverse `half_by_f32_off` map is kept consistent for the
    /// matmul dispatch's "is this input half-stored?" check.
    pub fn register_half_param(
        &mut self,
        ctx: &Arc<CudaContext>,
        id: NodeId,
        f32_off: u32,
        n_elems: usize,
        dtype: HalfDtype,
    ) -> usize {
        let off = self.half_size;
        self.half_size += n_elems;
        self.half_offsets.insert(id, (off, dtype));
        self.half_by_f32_off.insert(f32_off, (off, dtype));
        // (Re)allocate a buffer that fits the new total size. Cheap
        // because params are only registered at compile / load time —
        // not on the run() hot path.
        let stream = ctx.default_stream();
        // The half side-buffer holds BF16 params (e.g. all the MoE scales of a big
        // stage → several GB). On an oversubscribed GPU it must be MANAGED like the
        // main arena, or this device alloc — plus the transient old+new during a
        // grow — OOMs the small VRAM. Managed + host-preferred keeps it off VRAM.
        let n_u16 = self.half_size.max(4);
        let mut new_buf = if unified_arena_enabled() {
            let bytes = n_u16 * std::mem::size_of::<u16>();
            let cu = unsafe {
                cudarc::driver::result::malloc_managed(
                    bytes,
                    cudarc::driver::sys::CUmemAttach_flags::CU_MEM_ATTACH_GLOBAL,
                )
            }
            .expect("rlx-cuda: managed half-arena allocation failed");
            unsafe {
                const CU_DEVICE_CPU: i32 = -1;
                let _ = cudarc::driver::sys::cuMemAdvise(
                    cu,
                    bytes,
                    cudarc::driver::sys::CUmem_advise_enum::CU_MEM_ADVISE_SET_PREFERRED_LOCATION,
                    CU_DEVICE_CPU,
                );
            }
            let mut s = unsafe { stream.upgrade_device_ptr::<u16>(cu, n_u16) };
            let _ = stream.memset_zeros(&mut s);
            s
        } else {
            stream
                .alloc_zeros::<u16>(n_u16)
                .expect("rlx-cuda: half-arena allocation failed")
        };
        if let Some(old) = self.half_buffer.take() {
            // Copy old contents into the new buffer's prefix. Best-effort. Copy INTO
            // `new_buf` directly — the old code cloned it into a throwaway temporary,
            // which both lost the copy AND allocated a second full-size buffer (a
            // 2× VRAM spike that OOMs once the half side-buffer holds many params,
            // e.g. all the BF16 MoE scales of a big oversubscribed stage).
            let n = old.len().min(new_buf.len());
            let _ = stream.memcpy_dtod(&old.slice(0..n), &mut new_buf.slice_mut(0..n));
        }
        self.half_buffer = Some(new_buf);
        off
    }

    /// True iff `id` has an entry in the half-precision side-buffer.
    pub fn is_half(&self, id: NodeId) -> bool {
        self.half_offsets.contains_key(&id)
    }

    /// `(offset_in_u16_elements, dtype)` for a half-stored node.
    pub fn half_off(&self, id: NodeId) -> Option<(usize, HalfDtype)> {
        self.half_offsets.get(&id).copied()
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        let buffer = unsafe { ManuallyDrop::take(&mut self.buffer) };
        if self.vmem.is_some() {
            // VMM-backed: `buffer` is a view over a mapped range, not an owned
            // allocation — freeing it would be wrong, and pooling it would hand
            // a stale mapping to the next graph. `leak` waits on pending work
            // and drops ownership; the `vmem` field then unmaps and frees the
            // reservation. Shared param pages survive: the region still holds
            // their handles.
            let _ = buffer.leak();
            return;
        }
        let cap_f32 = self.size.div_ceil(4).max(4);
        pool_release_f32(cap_f32, buffer);
    }
}

#[cfg(test)]
mod u64_hoist_tests {
    use super::*;
    use rlx_ir::{Dim, Shape, quant::QuantScheme};

    fn f32_shape(a: usize, b: usize) -> Shape {
        Shape::from_dims(&[Dim::Static(a), Dim::Static(b)], DType::F32)
    }

    #[test]
    fn gguf_weight_params_filters_u64_readers_and_views() {
        let mut g = Graph::new("u64_hoist");
        let x = g.input("x", f32_shape(1, 64));
        // Eligible GGUF weight (>= 4096 bytes) read through StopGradient + DequantMatMul.
        let w_gguf = g.add_node(
            Op::Param {
                name: "w_gguf".into(),
            },
            vec![],
            f32_shape(64, 64),
        );
        let w_sg = g.add_node(Op::StopGradient, vec![w_gguf], f32_shape(64, 64));
        let y_gguf = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![x, w_sg],
            f32_shape(1, 64),
        );
        // Plain F32 Param read by MatMul uses u32 indexing and must stay excluded.
        let w_f32 = g.add_node(
            Op::Param {
                name: "w_f32".into(),
            },
            vec![],
            f32_shape(64, 64),
        );
        let y_f32 = g.add_node(Op::MatMul, vec![y_gguf, w_f32], f32_shape(1, 64));
        // Tiny GGUF param below min_bytes threshold (8*8*4 = 256 B < 4096 B) must stay excluded.
        let w_small = g.add_node(
            Op::Param {
                name: "w_small".into(),
            },
            vec![],
            f32_shape(8, 8),
        );
        let _y_small = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![y_f32, w_small],
            f32_shape(1, 64),
        );

        let hoisted = gguf_weight_params(&g, 4096);
        assert!(hoisted.contains(&w_gguf));
        assert!(!hoisted.contains(&w_f32));
        assert!(!hoisted.contains(&w_small));
    }

    #[test]
    fn u32_reach_ok_allows_hoisted_past_16gib_and_rejects_unhoisted() {
        let mut g = Graph::new("u32_reach");
        let w_hi = g.add_node(
            Op::Param {
                name: "w_hi".into(),
            },
            vec![],
            f32_shape(64, 64),
        );
        let w_lo = g.add_node(
            Op::Param {
                name: "w_lo".into(),
            },
            vec![],
            f32_shape(64, 64),
        );
        let over_16gib = (u32::MAX as usize + 8) * 4;
        let mut plan = MemoryPlan {
            arena_size: over_16gib,
            assignments: HashMap::new(),
            schedule: vec![],
        };
        plan.assignments.insert(
            w_lo,
            BufferSlot {
                offset: 0,
                size: 16384,
            },
        );

        let hi: HashSet<NodeId> = [w_hi].into_iter().collect();
        place_gguf_params_high(&mut plan, &g, &hi, 16);
        let hi_slot = plan.assignments[&w_hi].clone();
        assert!(hi_slot.offset >= over_16gib);
        assert!(u32_reach_ok(&plan, &g, &hi).is_ok());

        let empty = HashSet::new();
        assert_eq!(
            u32_reach_ok(&plan, &g, &empty),
            Err((
                w_hi,
                hi_slot.offset,
                hi_slot.offset + hi_slot.size,
                hi_slot.size
            ))
        );
    }
}
