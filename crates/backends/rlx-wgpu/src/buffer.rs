// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Buffer arena for the wgpu backend. Mirrors the rlx-metal arena
//! shape: pre-plan one big storage buffer at compile time, sub-allocate
//! per-node offsets at known positions, treat I/O as `write_buffer` /
//! `read_buffer` against those offsets.
//!
//! wgpu's storage buffers are fine for both reads and writes from
//! compute shaders; there's no shared-memory requirement at the API
//! level (unlike Metal where `StorageModeShared` matters). On Apple
//! Silicon wgpu's Metal backend gives us unified memory automatically.

use rlx_ir::{Graph, NodeId};
use rlx_opt::memory::MemoryPlan;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

/// Process-wide reuse of weight buffers across prefill/decode compiles.
/// Prefill + decode each used to allocate a full ~2 GiB weight copy and OOM
/// VirtIO/DX12 (~8 GiB hostmem). Same **named** weight layout → share the GPU
/// allocation (params are re-uploaded on compile).
///
/// Disable with `RLX_WGPU_SHARE_WEIGHTS=0`. Fingerprint includes sorted
/// `(param_name, nbytes, offset)` so unrelated packages with coincidentally
/// similar byte cursors do not share buffers.
struct SharedWeightBuffers {
    /// FNV-ish fingerprint of layout + param names/sizes.
    fingerprint: u64,
    first: wgpu::Buffer,
    extras: Vec<wgpu::Buffer>,
    shard_size: usize,
    logical_bytes: usize,
}

// The browser WebGPU backend's `wgpu::Buffer` is `!Send` (holds an `Rc`), but
// wasm is single-threaded so the shared static is never actually accessed from
// another thread — assert `Send` there so it fits the `static Mutex`. On native
// `wgpu::Buffer` is already `Send` (no impl needed / would conflict).
#[cfg(target_family = "wasm")]
unsafe impl Send for SharedWeightBuffers {}

static SHARED_WEIGHTS: Mutex<Option<SharedWeightBuffers>> = Mutex::new(None);

fn weight_layout_fingerprint(
    weight_cursor: usize,
    named_slots: &[(String, usize, usize)], // (name, nbytes, offset)
) -> u64 {
    let mut fp = weight_cursor as u64;
    for (name, nbytes, off) in named_slots {
        fp = fp.wrapping_mul(0x100000001b3).wrapping_add(*nbytes as u64);
        fp = fp.wrapping_mul(0x100000001b3).wrapping_add(*off as u64);
        for b in name.as_bytes() {
            fp = fp.wrapping_mul(0x100000001b3).wrapping_add(u64::from(*b));
        }
    }
    fp
}

fn share_weights_enabled() -> bool {
    // Default on (OOM mitigation). Set RLX_WGPU_SHARE_WEIGHTS=0 to force
    // fresh allocations per compile. Prefer env registry flag when set to
    // truthy; treat explicit "0"/"false"/"off" as disable.
    match rlx_ir::env::var("RLX_WGPU_SHARE_WEIGHTS") {
        Some(v) => {
            let t = v.trim();
            !(t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off"))
        }
        None => true,
    }
}

/// Byte end (exclusive) of an f16 shadow write for a slot starting at
/// `f32_byte_offset` with `f32_byte_len` bytes of f32 payload.
/// wgpu requires `queue.write_buffer` sizes to be 4-byte aligned; odd
/// f16 element counts are zero-padded by two bytes in `write_f32`.
fn f16_shadow_write_end(f32_byte_offset: usize, f32_byte_len: usize) -> usize {
    let f16_off = f32_byte_offset / 2;
    let f16_bytes = (f32_byte_len / 4) * 2;
    let padded = (f16_bytes + 3) & !3;
    f16_off + padded
}

/// Size the f16 side buffer so every planned slot's padded upload fits.
fn f16_shadow_arena_size(plan: &MemoryPlan) -> usize {
    plan.assignments
        .values()
        .map(|a| f16_shadow_write_end(a.offset, a.size))
        .max()
        .unwrap_or(0)
        .max(1)
}

/// Bytes reserved at the end of every shard for cross-stripe staging copies.
/// Tensors are never placed here; ops that bind a shard can stage outliers into
/// this zone without clobbering live activations.
///
/// Must fit the largest tensor still staged through the arena.
/// Qwen3-0.6B tied lm_head/embedding is ~594 MiB F32; keep headroom above that
/// so NVIDIA's ~2 GiB storage-bind path can stage weight-buffer params into the
/// act window. Override with `RLX_WGPU_SHARD_STAGE_MIB` (KittenTTS defaults to
/// 64 on discrete wgpu so long-wave plans do not snap into multi-×4 GiB OOM).
pub const SHARD_STAGE_RESERVE: usize = 768 * 1024 * 1024;

/// The stage reserve on a 32-bit target (the browser). Its whole logical
/// arena must stay below 3 GiB ([`WEIGHT_BUF_TAG`]; it was 2 GiB), and 768 MiB a
/// stripe did not leave room: MindGrab's 1.29 GB plan under a 1 GiB binding
/// snapped to 4.03 GB of stripes and the compile panicked. 64 MiB is what the
/// ≤ 2 GiB-buffer adapters already get (`compile`'s scratch tail).
pub const WASM_STAGE_RESERVE: usize = 64 * 1024 * 1024;

/// Effective stage reserve (see [`SHARD_STAGE_RESERVE`], [`WASM_STAGE_RESERVE`]).
pub fn shard_stage_reserve() -> usize {
    let default = if cfg!(target_pointer_width = "32") {
        WASM_STAGE_RESERVE
    } else {
        SHARD_STAGE_RESERVE
    };
    if let Some(raw) = rlx_ir::env::var("RLX_WGPU_SHARD_STAGE_MIB") {
        if let Ok(mib) = raw.parse::<usize>() {
            return (mib.max(1) * 1024 * 1024).min(SHARD_STAGE_RESERVE);
        }
    }
    default
}

/// Device shard capacity, honouring `RLX_WGPU_SHARD_CAP_MIB`.
///
/// The real cap is the adapter's `max_buffer_size` (4 GiB on discrete Vulkan,
/// smaller on Apple). Testing the striping path therefore meant building a plan
/// larger than that — `sharded_arena.rs` asked for `shard_cap * 2`, which on a
/// 4 GiB-limit adapter snapped to three 4 GiB buffers and died with
/// `wgpu error: Out of Memory`. The test passed on Apple only because its
/// smaller `max_buffer_size` happened to fit in unified memory.
///
/// A path that can only be exercised by allocating 12 GiB is a path that does
/// not get exercised — and this one carries a standing warning that sharded
/// arenas have produced *silently wrong results*. Allowing the cap to be lowered
/// makes striping testable on any device at kilobyte scale.
///
/// Clamped to the device limit: this can only make shards SMALLER, so it can
/// never be used to exceed what the adapter actually supports.
pub fn effective_shard_cap(device: &wgpu::Device) -> usize {
    let device_cap = ((device.limits().max_buffer_size as usize) / 256) * 256;
    if let Some(raw) = rlx_ir::env::var("RLX_WGPU_SHARD_CAP_MIB")
        && let Ok(mib) = raw.parse::<usize>()
    {
        let forced = (mib.max(1) * 1024 * 1024 / 256) * 256;
        return forced.min(device_cap).max(256);
    }
    device_cap
}

/// An activation's slot in the f32-uniform arena: four bytes an element, or
/// two for a half-packed one (`unfuse::pack_half_activations`), in words.
fn act_slot_bytes(node: &rlx_ir::Node) -> usize {
    let ne = node.shape.num_elements().unwrap_or(0).max(1);
    if crate::unfuse::is_half(node) {
        (ne * 2).div_ceil(4) * 4
    } else {
        ne * 4
    }
}

/// Re-place unique buffer slots so no slot crosses a shard boundary.
/// Preserves shared offsets (true reuse); may insert padding gaps and grow
/// `arena_size`. Tail bytes past the last slot (scratch) are preserved.
///
/// Each stripe keeps `stage_reserve` free at its end for staging.
fn snap_plan_to_shards_ex(plan: &mut MemoryPlan, shard_cap: usize, stage_reserve: usize) {
    let usable = shard_cap.saturating_sub(stage_reserve).max(256);
    let mut slot_size: HashMap<usize, usize> = HashMap::new();
    let mut max_end = 0usize;
    for a in plan.assignments.values() {
        let sz = a.size.max(1);
        slot_size
            .entry(a.offset)
            .and_modify(|s| *s = (*s).max(sz))
            .or_insert(sz);
        max_end = max_end.max(a.offset.saturating_add(sz));
    }
    let tail_extra = plan.arena_size.saturating_sub(max_end);
    if rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
        let mut sizes: Vec<usize> = slot_size.values().copied().collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        eprintln!(
            "[rlx-wgpu] striping a {:.2} GiB plan: {} slots, largest {:?} GiB",
            gib(plan.arena_size),
            sizes.len(),
            sizes
                .iter()
                .take(8)
                .map(|&b| (gib(b) * 100.0).round() / 100.0)
                .collect::<Vec<_>>()
        );
    }

    // Place slots in the order they are first *used*, not in the order the
    // planner happened to lay them out.
    //
    // This is what keeps an op's operands in one stripe. A kernel binds a
    // single stripe, so when a convolution's input and output land either side
    // of a boundary the input reads as zero — silently, with a result that
    // looks real. Ordering by original offset made that likely: a 3.5 MiB graph
    // input assigned a high offset was pushed into stripe 1 while the 864 MiB
    // tensor consuming it sat in stripe 0, purely because of where the planner
    // had put them.
    //
    // First-use order groups tensors that are alive together, which is exactly
    // the set an op touches at once. It is a heuristic, not a guarantee — a
    // single op whose operands exceed one stripe cannot be satisfied by any
    // ordering — so the compile-time check in `lower.rs` still runs and still
    // refuses rather than computing something plausible.
    let mut first_use: HashMap<usize, usize> = HashMap::new();
    for (step, id) in plan.schedule.iter().enumerate() {
        if let Some(a) = plan.assignments.get(id) {
            first_use.entry(a.offset).or_insert(step);
        }
    }
    let unscheduled = plan.schedule.len();
    let mut ordered: Vec<(usize, usize)> = slot_size.into_iter().collect();
    // Ties and anything absent from the schedule fall back to offset order, so
    // the placement stays deterministic.
    ordered.sort_by_key(|(off, _)| (*first_use.get(off).unwrap_or(&unscheduled), *off));

    let mut remap: HashMap<usize, usize> = HashMap::with_capacity(ordered.len());
    let mut cursor = 0usize;
    for (old_off, size) in ordered {
        if size > shard_cap {
            panic!(
                "rlx-wgpu: tensor slot at byte {old_off} is {size} bytes \
                 ({:.2} GiB) — exceeds a whole buffer ({:.2} GiB shard cap). A \
                 single tensor cannot exceed one buffer; chunk the oversized op \
                 over its output dimension at the graph level.",
                size as f64 / (1u64 << 30) as f64,
                shard_cap as f64 / (1u64 << 30) as f64,
            );
        }
        cursor = cursor.div_ceil(16) * 16;
        let local = cursor % shard_cap;
        // A slot that fits a whole buffer but not the reserve-trimmed `usable`
        // zone (e.g. this model's ~2 GiB stacked 256-expert MoE codes, which is
        // read only via host-delegate COPY, never bound as a >usable storage
        // buffer) gets its OWN dedicated shard: start on a fresh shard boundary so
        // it can use the full buffer, and push the next slot to the following
        // shard. The stage reserve only matters for shards that hold staged ops.
        if size > usable {
            if local != 0 {
                cursor = cursor.div_ceil(shard_cap) * shard_cap;
            }
            remap.insert(old_off, cursor);
            cursor += size;
            cursor = cursor.div_ceil(shard_cap) * shard_cap;
            continue;
        }
        // Jump to next stripe when the slot would enter the stage reserve or
        // cross a hard shard boundary.
        if local + size > usable {
            cursor = cursor.div_ceil(shard_cap) * shard_cap;
        }
        remap.insert(old_off, cursor);
        cursor += size;
    }

    for a in plan.assignments.values_mut() {
        a.offset = *remap.get(&a.offset).expect("rlx-wgpu: missing slot remap");
    }

    // Preserve scratch / padding past the last assigned slot.
    //
    // Scratch MAY live in the per-stripe stage reserve (that zone exists for
    // staging copies). Do **not** open a brand-new empty shard just to host
    // tail bytes — that turned a ~3 GiB KittenTTS wave arena into 2×4 GiB
    // buffers (8 GiB) and is an easy GPU OOM on 8–16 GiB cards.
    cursor = cursor.div_ceil(16) * 16;
    if tail_extra > 0 {
        let local = cursor % shard_cap;
        // Jump only when even usable+reserve (the full stripe) can't hold it.
        if local.saturating_add(tail_extra) > shard_cap {
            cursor = cursor.div_ceil(shard_cap) * shard_cap;
        }
        cursor = cursor.saturating_add(tail_extra);
    }
    // Pad to the end of the *current* stripe when we still sit in the data
    // zone, so that stripe keeps its stage reserve. If we're already in the
    // reserve (or exactly on a boundary), keep the exact byte size — the
    // last physical buffer is allocated as `(size - begin).min(shard_cap)`.
    let local = cursor % shard_cap;
    if local > 0 && local <= usable {
        cursor = cursor.div_ceil(shard_cap) * shard_cap;
    }
    plan.arena_size = cursor.max(1);
}

fn snap_plan_to_shards(plan: &mut MemoryPlan, shard_cap: usize) {
    snap_plan_to_shards_ex(plan, shard_cap, shard_stage_reserve());
}

#[cfg(test)]
mod shard_pack_tests {
    use super::*;
    use rlx_ir::NodeId;

    #[test]
    fn snap_plan_keeps_slots_out_of_stage_reserve() {
        // Cap smaller than SHARD_STAGE_RESERVE → usable collapses to 256 bytes.
        let shard_cap = 4096usize;
        let usable = shard_cap.saturating_sub(SHARD_STAGE_RESERVE).max(256);
        assert_eq!(usable, 256);

        let mut plan = MemoryPlan {
            arena_size: 10_000,
            assignments: HashMap::from([
                (
                    NodeId(0),
                    rlx_opt::memory::BufferSlot {
                        offset: 0,
                        size: 200,
                    },
                ),
                (
                    NodeId(1),
                    rlx_opt::memory::BufferSlot {
                        offset: 200,
                        size: 200,
                    },
                ),
                (
                    NodeId(2),
                    rlx_opt::memory::BufferSlot {
                        offset: 5000,
                        size: 100,
                    },
                ),
            ]),
            schedule: Vec::new(),
        };
        snap_plan_to_shards(&mut plan, shard_cap);
        for a in plan.assignments.values() {
            let local = a.offset % shard_cap;
            assert!(
                local + a.size.max(1) <= usable,
                "slot @{}+{} invades reserve (usable={usable})",
                a.offset,
                a.size
            );
        }
        // Last stripe may be partial when scratch sits in the stage reserve.
        assert!(plan.arena_size >= usable);
    }

    #[test]
    fn snap_plan_does_not_open_empty_shard_for_scratch() {
        // Mimic KittenTTS wave: ~3 GiB of tensors + modest scratch under a
        // ~4 GiB shard. Old packing opened a second full 4 GiB stripe for the
        // tail → 8 GiB GPU alloc (OOM risk). Scratch must stay in-stripe.
        let shard_cap = 4 * 1024 * 1024 * 1024usize; // 4 GiB
        let usable = shard_cap.saturating_sub(SHARD_STAGE_RESERVE).max(256);
        let data = usable - 64 * 1024 * 1024; // leave headroom in data zone
        let scratch = 32 * 1024 * 1024usize;
        let mut plan = MemoryPlan {
            arena_size: data + scratch,
            assignments: HashMap::from([(
                NodeId(0),
                rlx_opt::memory::BufferSlot {
                    offset: 0,
                    size: data,
                },
            )]),
            schedule: Vec::new(),
        };
        snap_plan_to_shards(&mut plan, shard_cap);
        assert!(
            plan.arena_size <= shard_cap,
            "scratch opened an extra shard: arena={} > shard_cap={shard_cap} (OOM risk)",
            plan.arena_size
        );
        let a = plan.assignments.get(&NodeId(0)).unwrap();
        assert!(a.offset + a.size <= usable);
    }
}

/// One contiguous *logical* arena + per-node byte offsets. Lives for the
/// entire executable graph's lifetime.
///
/// When the planned size exceeds wgpu `max_buffer_size` (~4 GiB), the
/// logical range is striped across [`Self::extra_shards`] physical buffers
/// of [`Self::shard_size`] bytes each (`buffer` is shard 0). Bind helpers
/// map a window onto one shard and report a byte `rebase` so uniform
/// offsets stay relative to the bound range.
pub struct Arena {
    /// Shard 0 (or the only buffer when unsharded).
    pub buffer: wgpu::Buffer,
    /// Shards 1..N-1 when the logical arena exceeds `max_buffer_size`.
    pub extra_shards: Vec<wgpu::Buffer>,
    /// The staging stripe, when one was added (`RLX_WGPU_STRADDLE_STAGE`):
    /// logical `(base, bytes)` past `size`, the last of `extra_shards`. It does
    /// not count in `size`, which arena reads use to size the last stripe.
    pub staging: Option<(usize, usize)>,
    /// Bytes per shard (0 = unsharded single buffer of [`Self::size`]).
    pub shard_size: usize,
    /// Optional shadow buffer holding f16 versions of every value
    /// written via `write_f32`. Sized at half the arena byte budget
    /// (each f32 element pairs with an f16 element at the same logical
    /// index — i.e. f16_off = f32_off / 2). Created only when the
    /// device exposes the `SHADER_F16` feature; matmul kernels with
    /// f16-typed B input bind both `buffer` (for f32 activations) and
    /// `f16_buffer` (for f16 weights). Halves global memory traffic
    /// on the dominant matmul reads.
    pub f16_buffer: Option<wgpu::Buffer>,
    /// Optional PACKED-BF16 weight side-buffer (raw bf16 bits, 2 per u32
    /// word). Holds `Op::MatMul` weight params whose IR dtype is BF16 that
    /// would otherwise widen to f32 in `buffer`. A param's packed bytes sit at
    /// its own ARENA BYTE OFFSET (the planner gives a BF16 param a native
    /// 2 B/elem slot, so those ranges never overlap), and `matmul_bf16w` reads
    /// B at `b_off = arena_byte_off / 2` bf16 elements. (It used to sit at
    /// `arena_byte_off / 2`, the "bf16 element i ↔ f32 element i" layout of an
    /// f32-wide slot — with 2 B slots the second BF16 weight landed inside the
    /// first one's packed range, so any graph with two of them was wrong.) Written by
    /// [`Arena::write_bf16_packed`] (and mirrored from [`Arena::write_f32`]);
    /// the shader unpacks `bitcast<f32>(bits << 16)`. Allocated on first
    /// [`Arena::register_bf16_packed`]. Halves B read bandwidth AND avoids the
    /// host bf16→f32 widen + ne*4 arena upload for these params.
    pub bf16_weight_buffer: Option<wgpu::Buffer>,
    /// Node ids stored PACKED in `bf16_weight_buffer` (not widened into
    /// `buffer`). Lets the runtime wrapper decide, at `set_param_typed(BF16)`
    /// time, whether to pack (2 B/elem) or widen to f32.
    pub bf16_packed_nodes: HashSet<NodeId>,
    /// Per-node byte offset into the logical arena (or weight buffer).
    pub offsets: HashMap<NodeId, usize>,
    /// Per-node byte length.
    pub lens: HashMap<NodeId, usize>,
    /// Total logical arena size in bytes.
    pub size: usize,
    /// Byte offset of the tail scratch zone (also `size - scratch_bytes`).
    /// Set when callers request scratch via `from_plan_with_scratch`.
    /// Reuseable across ops since scratch is temporary — only one
    /// op writes to it at a time within a schedule.
    pub scratch_off: usize,
    /// Size in bytes of the tail scratch zone (0 when not used).
    pub scratch_bytes: usize,
    /// Separate buffer(s) holding parked params (packed quant and/or large
    /// F32). When the logical weight range exceeds `max_buffer_size`, it is
    /// striped across [`Self::weight_extra_shards`] like the act arena.
    /// Only fused GGUF GEMV binds these directly; other ops stage into the
    /// act window.
    pub weight_buffer: Option<wgpu::Buffer>,
    /// Weight shards 1..N-1 when the logical weight range exceeds one buffer.
    pub weight_extra_shards: Vec<wgpu::Buffer>,
    /// Bytes per weight shard (0 = single unsharded `weight_buffer`).
    pub weight_shard_size: usize,
    /// Per-node byte offset into the logical weight buffer (quant / parked).
    pub weight_offsets: HashMap<NodeId, usize>,
}

/// In the browser a dropped `wgpu::Buffer` keeps its GPU memory until the
/// JS garbage collector finds the `GPUBuffer`: a model run in windows, or
/// run again, piles up arenas of a GB or more each (iOS kills the tab). Free
/// the activations at once. (Weight buffers can be adopted by another
/// executable — `adopt_weights` — so they are left to the collector.)
#[cfg(target_family = "wasm")]
impl Drop for Arena {
    fn drop(&mut self) {
        self.buffer.destroy();
        for b in &self.extra_shards {
            b.destroy();
        }
        if let Some(b) = &self.f16_buffer {
            b.destroy();
        }
    }
}

/// How to bind a storage window onto an [`Arena`] (possibly sharded).
pub struct ArenaBindSpec<'a> {
    pub buffer: &'a wgpu::Buffer,
    /// Bind offset into `buffer` (256-byte aligned).
    pub local_base: u64,
    pub size: u64,
    /// Subtract from logical byte offsets before dividing by 4 for uniforms.
    pub rebase: u64,
}

/// Where offsets into [`Arena::weight_buffer`] start, as opposed to the main
/// arena buffer: a weight-buffer offset is `WEIGHT_BUF_TAG + raw`, and every
/// arena offset is below it. On 64-bit that is bit 62 (arena offsets are far
/// below it). On 32-bit wasm, where `usize` has 32 bits, it is 3 GiB
/// ([`tag32`]): the arena gets the lower 3 GiB (it used to be split at bit 31,
/// which cut browser arenas to 2 GiB when WebGPU binds 4 GiB, and halved
/// minibatches native training fits) and the weight buffer the top 1 GiB.
#[cfg(target_pointer_width = "64")]
pub const WEIGHT_BUF_TAG: usize = 1usize << 62;
/// On 32-bit targets the first weight offset is [`tag32::base`], a runtime
/// value; this is its default. Use [`weight_buf_tag`] for the current one.
#[cfg(not(target_pointer_width = "64"))]
pub const WEIGHT_BUF_TAG: usize = tag32::DEFAULT_BASE as usize;

/// The current first weight-buffer offset (see [`WEIGHT_BUF_TAG`]).
#[inline]
pub fn weight_buf_tag() -> usize {
    #[cfg(target_pointer_width = "64")]
    return WEIGHT_BUF_TAG;
    #[cfg(not(target_pointer_width = "64"))]
    (tag32::base() as usize)
}

/// The 32-bit offset split, on `u32` so the 64-bit host tests it too.
///
/// Arena offsets lie in `[0, base())`, weight-buffer offsets in
/// `[base(), 2^32)`. The split starts at 3 GiB. In the browser only packed
/// quant weights are parked in the weight buffer (f32 params stay in the
/// arena), so a process that has tagged no weight offset yet may move the
/// split up to admit a larger arena ([`admit_arena`]); after that, weight
/// offsets must fit below 2^32 - base.
pub mod tag32 {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// The default split, 3 GiB.
    pub const DEFAULT_BASE: u32 = 0xC000_0000;
    static BASE: AtomicU32 = AtomicU32::new(DEFAULT_BASE);
    static TAGGED: AtomicBool = AtomicBool::new(false);

    /// First weight-buffer offset.
    #[inline]
    pub fn base() -> u32 {
        BASE.load(Ordering::Relaxed)
    }
    #[inline]
    pub fn is_weight(off: u32) -> bool {
        off >= base()
    }
    /// The weight-buffer byte offset of a tagged offset; an untagged one is
    /// returned as is (callers ask of either kind).
    #[inline]
    pub fn raw(off: u32) -> u32 {
        let b = base();
        if off >= b { off - b } else { off }
    }
    /// Tag weight-buffer offset `w` (below `2^32 - base()`).
    #[inline]
    pub fn tag(w: u32) -> u32 {
        let b = base();
        assert!(
            w < u32::MAX - b,
            "rlx-wgpu: weight-buffer offset {w} past the {:.2} GiB a 32-bit target leaves for weights",
            (u32::MAX - b) as f64 / (1u64 << 30) as f64
        );
        TAGGED.store(true, Ordering::Relaxed);
        b + w
    }
    /// Whether an arena whose tensors end at byte `top` fits below the split,
    /// moving the split up to `top` (rounded to 16 MiB, at most 2^32 - 16 MiB)
    /// when no weight offset has been tagged yet. The split never moves down.
    pub fn admit_arena(top: u64) -> bool {
        const STEP: u64 = 16 << 20;
        if top <= base() as u64 {
            return true;
        }
        let want = top.div_ceil(STEP) * STEP;
        if TAGGED.load(Ordering::Relaxed) || want > (1u64 << 32) - STEP {
            return false;
        }
        BASE.fetch_max(want as u32, Ordering::Relaxed);
        true
    }
    #[cfg(test)]
    pub(crate) fn reset_for_tests() {
        BASE.store(DEFAULT_BASE, Ordering::Relaxed);
        TAGGED.store(false, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tag32_tests {
    use super::tag32::{DEFAULT_BASE, admit_arena, base, is_weight, raw, reset_for_tests, tag};

    // One test owns the process-wide split, so the cases run in order.
    #[test]
    fn split_defaults_to_three_gib_and_moves_up_only_before_weights() {
        reset_for_tests();
        // Every arena offset below 3 GiB reads as an arena offset, every
        // tagged one round-trips, and an arena offset passes through `raw`.
        for off in [
            0u32,
            4,
            0x7fff_fffc,
            0x8000_0000,
            0xa000_0000,
            DEFAULT_BASE - 4,
        ] {
            assert!(!is_weight(off), "{off:#x} is an arena offset");
            assert_eq!(raw(off), off);
        }
        assert_eq!(base(), 0xC000_0000);
        // An arena past 3 GiB moves the split while no weight is tagged.
        assert!(admit_arena(0xC000_0000));
        assert_eq!(base(), DEFAULT_BASE, "a fitting arena leaves the split");
        assert!(admit_arena(0xE800_0001));
        assert_eq!(base(), 0xE900_0000, "rounded up to 16 MiB");
        assert!(!is_weight(0xE800_0000));
        assert!(!admit_arena(1u64 << 32), "the weight range keeps 16 MiB");
        assert!(
            admit_arena(0xD000_0000),
            "a smaller arena fits the moved split"
        );
        assert_eq!(base(), 0xE900_0000, "the split never moves down");
        // Weights tagged under the moved split round-trip; afterwards the
        // split stays put.
        let t = tag(0x10);
        assert!(is_weight(t));
        assert_eq!(raw(t + 8), 0x18);
        assert!(!admit_arena(0xF000_0000), "no move once a weight is tagged");
        reset_for_tests();
        for w in [0u32, 16, 0x1000_0000, 0x3fff_fff0] {
            let t = tag(w);
            assert!(is_weight(t));
            assert_eq!(raw(t), w);
            assert_eq!(raw(t + 8), w + 8);
        }
        let past = std::panic::catch_unwind(|| tag(0x4000_0000));
        assert!(
            past.is_err(),
            "weight offsets past 1 GiB are refused at the default split"
        );
        reset_for_tests();
    }
}

#[inline]
pub fn is_weight_off(off: usize) -> bool {
    #[cfg(target_pointer_width = "64")]
    return off & WEIGHT_BUF_TAG != 0;
    #[cfg(not(target_pointer_width = "64"))]
    tag32::is_weight(off as u32)
}
#[inline]
pub fn raw_weight_off(off: usize) -> usize {
    #[cfg(target_pointer_width = "64")]
    return off & !WEIGHT_BUF_TAG;
    #[cfg(not(target_pointer_width = "64"))]
    (tag32::raw(off as u32) as usize)
}
/// Tag weight-buffer offset `w` (see [`WEIGHT_BUF_TAG`]).
#[inline]
pub fn tag_weight_off(w: usize) -> usize {
    #[cfg(target_pointer_width = "64")]
    return w | WEIGHT_BUF_TAG;
    #[cfg(not(target_pointer_width = "64"))]
    (tag32::tag(w as u32) as usize)
}

/// Whether this device runs Expand/Concat/Transpose/Narrow on the *host*.
///
/// Mirrors `lower::wgpu_prefer_structure_host`'s device-level conditions. Host
/// structural steps are deferred — their arena write lands at a later flush —
/// so the planner has to keep those slots reserved. Without it a subsequent GPU
/// op takes the slot and the deferred write corrupts whatever now owns it,
/// nondeterministically, and only on backends that host: Metal keeps these on
/// the GPU, which is why it presented as a family of Vulkan-only DSP/eig/pad
/// bugs rather than one allocator issue.
pub fn hosts_structural_ops() -> bool {
    if rlx_ir::env::flag("RLX_WGPU_SHARD_GPU") {
        return false;
    }
    rlx_ir::env::flag("RLX_WGPU_FORCE_HOST") || crate::device::discrete_hosts_ops()
}

/// Tell the planner about it before every plan — the device is resolved lazily,
/// so this cannot be done once at startup.
fn note_structural_hosting() {
    rlx_compile::memory::set_pin_host_structure(hosts_structural_ops());
}

/// Plan memory using f32-sized slots regardless of declared IR dtype,
/// with liveness-aware slot reuse (see `rlx_compile::memory::plan_memory_f32_uniform`).
pub fn plan_f32_uniform(graph: &Graph, align: usize) -> MemoryPlan {
    note_structural_hosting();
    // Keeps what a fused Gather step reads live until it runs (`gather_fold`, `fft_fold`).
    rlx_compile::memory::plan_memory_f32_uniform_folds(graph, align)
}

/// Native-width sibling of [`plan_f32_uniform`] — every slot at its true dtype
/// byte width (bf16/f16 = 2 B). For a uniformly low-precision graph whose kernels
/// all run native dtypes; do NOT use when bool/int activations widen to f32.
pub fn plan_native(graph: &Graph, align: usize) -> MemoryPlan {
    note_structural_hosting();
    rlx_compile::memory::plan_memory_native(graph, align)
}

/// Hybrid sibling of [`plan_f32_uniform`] — packs `Param` weights + F16/BF16
/// activations at native width, keeps everything else f32-uniform. Lets a
/// mixed-precision wgpu graph (e.g. a packed bf16 LM head + bf16 hidden states)
/// halve those slots while bool/int activations stay f32-safe.
pub fn plan_hybrid(graph: &Graph, align: usize) -> MemoryPlan {
    note_structural_hosting();
    rlx_compile::memory::plan_memory_hybrid(graph, align)
}

impl Arena {
    /// Build an arena from a memory plan with an extra tail scratch zone
    /// of `scratch_bytes` reserved past the plan's arena_size. Useful for
    /// ops that need throwaway temp storage that doesn't fit in a
    /// workgroup-shared variable.
    pub fn from_plan_with_scratch(
        device: &wgpu::Device,
        plan: &MemoryPlan,
        scratch_bytes: usize,
    ) -> Self {
        if scratch_bytes == 0 {
            return Self::from_plan(device, plan);
        }
        // Round up to 16 for storage-binding alignment. Fold scratch into the
        // planned size so sharding (when needed) covers the tail too.
        let scratch_aligned = scratch_bytes.div_ceil(16) * 16;
        let mut grown = plan.clone();
        grown.arena_size = plan.arena_size + scratch_aligned;
        let mut arena = Self::from_plan(device, &grown);
        arena.scratch_bytes = scratch_aligned;
        // After possible shard-boundary repack, scratch is the last zone.
        arena.scratch_off = arena.size.saturating_sub(scratch_aligned);
        assert!(
            cfg!(target_pointer_width = "64") || tag32::admit_arena(arena.size as u64),
            "rlx-wgpu: the scratch zone ends at {:.2} GiB; a 32-bit target addresses \
             the arena below {:.2} GiB only (offsets above are the weight buffer's)",
            arena.size as f64 / (1u64 << 30) as f64,
            weight_buf_tag() as f64 / (1u64 << 30) as f64,
        );
        arena
    }

    /// Build an arena from a memory plan. Allocates one big buffer when the
    /// plan fits `max_buffer_size`; otherwise stripes the logical range across
    /// multiple ≤4 GiB shards ([`Self::extra_shards`]).
    ///
    /// When the plan fits in one allocation but exceeds
    /// `max_storage_buffer_binding_size` (`RLX_WGPU_LARGE_BUFFERS`), snap into
    /// virtual bind-sized stripes (`shard_size > 0`, `extra_shards` empty) so
    /// staging uses per-stripe reserves instead of clobbering live params.
    /// Refuse to build a striped activation arena.
    ///
    /// This used to be a warning, and the warning said — correctly — that a
    /// striped arena produces wrong results silently. Continuing anyway means
    /// the caller gets numbers, not an error, and only finds out if they
    /// happen to check against another backend.
    ///
    /// Measured again on SynthStrip: exact at 64^3 and 128^3, and at 192^3 —
    /// the size `StripNet` pads a real head to — every one of 7,077,888 output
    /// voxels was wrong, 97.8% of full scale, while the run reported success.
    /// The straddle guard hosts the 108 ops whose operands cross a stripe and
    /// the host staging stitches per-shard reads correctly, so the mitigation
    /// is real but plainly incomplete.
    ///
    /// `RLX_WGPU_ALLOW_SHARD=1` restores the old warn-and-continue for anyone
    /// whose graph happens to survive it.
    fn refuse_or_warn_about_sharding(logical: usize, shards: usize, cap: usize) {
        use std::sync::atomic::{AtomicBool, Ordering};
        if !rlx_ir::env::flag("RLX_WGPU_ALLOW_SHARD") {
            panic!(
                "rlx-wgpu: the activation arena needs {:.2} GiB and would be striped across \
                 {shards} buffers of {:.2} GiB.\n\
                 \x20 Striped arenas produce WRONG RESULTS on this backend, silently — on \
                 SynthStrip at 192^3 every output voxel was wrong (97.8% of scale) while the \
                 run reported success.\n\
                 \x20 Keep the largest intermediate small enough to avoid striping, use \
                 another backend, or set RLX_WGPU_ALLOW_SHARD=1 to get the old \
                 warn-and-continue behaviour.",
                logical as f64 / (1u64 << 30) as f64,
                cap as f64 / (1u64 << 30) as f64,
            );
        }
        static WARNED: AtomicBool = AtomicBool::new(false);
        if WARNED.swap(true, Ordering::Relaxed) || rlx_ir::env::flag("RLX_WGPU_QUIET_SHARD") {
            return;
        }
        eprintln!(
            "rlx-wgpu warning: the activation arena needs {:.2} GiB and is being striped \
             across {shards} buffers of {:.2} GiB.\n\
             \x20 Sharded arenas have produced WRONG RESULTS on this backend, silently: a \
             3-D convolution stack whose output tensor was 864 MiB came back at correlation \
             0.17 against a reference runtime, while the same graph at 666 MiB — which fits \
             without striping — was exact. Reserve size made no difference.\n\
             \x20 Check any result from this graph against `cpu`, or keep the largest \
             intermediate small enough to avoid striping. Silence this with \
             RLX_WGPU_QUIET_SHARD=1.",
            logical as f64 / (1u64 << 30) as f64,
            cap as f64 / (1u64 << 30) as f64,
        );
    }

    pub fn from_plan(device: &wgpu::Device, plan: &MemoryPlan) -> Self {
        // On 32-bit targets an offset at or past the weight split (3 GiB by
        // default) reads as a weight-buffer offset (in the browser that
        // surfaced as "weight-tagged off without weight_buffer"), so every byte
        // of every tensor, not just its start, must lie below it. With no
        // weight tagged yet the split moves up to admit the arena
        // (`tag32::admit_arena`); browser f32 params live in the arena.
        if cfg!(not(target_pointer_width = "64")) {
            let top = plan
                .assignments
                .values()
                .map(|s| s.offset as u64 + s.size as u64)
                .max()
                .unwrap_or(0)
                .max(plan.arena_size as u64);
            assert!(
                tag32::admit_arena(top),
                "rlx-wgpu: this {:.2} GiB activation arena places tensors up to {:.2} GiB; \
                 a 32-bit target addresses the arena below {:.2} GiB only (offsets above \
                 are the weight buffer's). Use a smaller batch \
                 (`rlx_runtime::arena_budget::fit_batch` stays under it) or the CPU.",
                plan.arena_size as f64 / (1u64 << 30) as f64,
                top as f64 / (1u64 << 30) as f64,
                weight_buf_tag() as f64 / (1u64 << 30) as f64,
            );
        }
        let max_buf = device.limits().max_buffer_size as usize;
        let max_binding = device.limits().max_storage_buffer_binding_size as usize;
        // 256-byte alignment for storage-buffer bind offsets.
        let shard_cap = effective_shard_cap(device);
        let bind_shard_cap = (max_binding.min(max_buf) / 256) * 256;
        assert!(shard_cap >= 256, "rlx-wgpu: max_buffer_size too small");
        assert!(
            bind_shard_cap >= 256,
            "rlx-wgpu: max_storage_binding too small"
        );

        let mut plan = plan.clone();
        let size_hint = plan.arena_size.max(1);
        // The question throughout the sizing logic below is "does this fit in ONE
        // shard?", so it is asked against `shard_cap` rather than the raw device
        // limit. The two are identical unless `RLX_WGPU_SHARD_CAP_MIB` lowers the
        // cap — which is what makes the striping path testable without allocating
        // multiple gigabytes. `max_buf` is kept for the binding-limit maths.
        if size_hint > shard_cap {
            // Prefer shrinking the per-stripe stage reserve so a compact plan
            // that only slightly exceeds max_buf (act + modest scratch) still
            // lands in one allocation. Full 768 MiB reserves turn ~2 GiB into
            // 2×2 GiB shards and OOM VirtIO/DX12 (~4 GiB total budget).
            let compact = plan.clone();
            let default_reserve = shard_stage_reserve();
            let mut reserve = default_reserve.min(shard_cap / 2);
            let mut best_fit: Option<MemoryPlan> = None;
            let mut best_over: Option<MemoryPlan> = None;
            loop {
                let mut trial = compact.clone();
                snap_plan_to_shards_ex(&mut trial, shard_cap, reserve);
                if trial.arena_size <= shard_cap {
                    if reserve < default_reserve
                        && (rlx_ir::env::flag("RLX_WGPU_DEBUG")
                            || rlx_ir::env::flag("RLX_WGPU_SHARD_LOG"))
                    {
                        eprintln!(
                            "[rlx-wgpu] physical snap with {:.0} MiB stage reserve \
                             (default {:.0} MiB) → {:.3} GiB arena (fits max_buf)",
                            reserve as f64 / (1024.0 * 1024.0),
                            default_reserve as f64 / (1024.0 * 1024.0),
                            trial.arena_size as f64 / (1u64 << 30) as f64,
                        );
                    }
                    best_fit = Some(trial);
                    break;
                }
                best_over = Some(trial);
                if reserve <= 1024 * 1024 {
                    break;
                }
                reserve = (reserve / 2).max(1024 * 1024);
            }
            if let Some(trial) = best_fit {
                plan = trial;
            } else if let Some(trial) = best_over {
                if trial.arena_size < compact.arena_size.saturating_mul(2) {
                    plan = trial;
                } else {
                    plan = compact;
                    snap_plan_to_shards_ex(&mut plan, shard_cap, 1024 * 1024);
                }
            }
        } else if size_hint > bind_shard_cap {
            // One physical buffer, bind-sized virtual stripes. Full stage
            // reserve packing can inflate a compact plan that still fits
            // `max_buf` into multi-GiB waste (KittenTTS: 3.7 GiB → 6–8 GiB →
            // GPU OOM). Shrink the per-stripe reserve until the packed plan
            // fits in one allocation.
            let compact = plan.clone();
            let default_reserve = shard_stage_reserve();
            let mut reserve = default_reserve.min(bind_shard_cap / 2);
            loop {
                let mut trial = compact.clone();
                snap_plan_to_shards_ex(&mut trial, bind_shard_cap, reserve);
                if trial.arena_size <= shard_cap || reserve <= 1024 * 1024 {
                    if trial.arena_size <= shard_cap {
                        if reserve < default_reserve
                            && (rlx_ir::env::flag("RLX_WGPU_DEBUG")
                                || rlx_ir::env::flag("RLX_WGPU_SHARD_LOG"))
                        {
                            eprintln!(
                                "[rlx-wgpu] bind-stripe snap with {:.0} MiB stage reserve \
                                 (default {:.0} MiB) → {:.3} GiB arena (fits max_buf)",
                                reserve as f64 / (1024.0 * 1024.0),
                                default_reserve as f64 / (1024.0 * 1024.0),
                                trial.arena_size as f64 / (1u64 << 30) as f64,
                            );
                        }
                        plan = trial;
                    } else if rlx_ir::env::flag("RLX_WGPU_DEBUG")
                        || rlx_ir::env::flag("RLX_WGPU_SHARD_LOG")
                    {
                        eprintln!(
                            "[rlx-wgpu] bind-stripe snap still {:.3} GiB (> shard_cap) at \
                             {:.0} MiB reserve; keeping compact {:.3} GiB layout",
                            trial.arena_size as f64 / (1u64 << 30) as f64,
                            reserve as f64 / (1024.0 * 1024.0),
                            size_hint as f64 / (1u64 << 30) as f64,
                        );
                        plan = compact;
                    } else {
                        plan = compact;
                    }
                    break;
                }
                reserve = (reserve / 2).max(1024 * 1024);
            }
        }
        // wgpu hates zero-sized allocs, and a storage binding must be a
        // multiple of 4 bytes: a half param with an odd element count, last
        // in the plan, ends the arena on a 2-byte boundary.
        plan.arena_size = plan.arena_size.max(1).next_multiple_of(4);
        let mut size = plan.arena_size;
        // Bind-stripe snap can still leave size > max_buf when size_hint was
        // already over the cap; re-pack onto physical shard boundaries.
        // Guard: never prefer an inflated multi-shard layout when the compact
        // plan fit in one buffer (handled above).
        if size > shard_cap {
            snap_plan_to_shards(&mut plan, shard_cap);
            size = plan.arena_size.max(1);
        }

        let (buffer, extra_shards, shard_size) = if size <= shard_cap {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rlx-wgpu arena"),
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let virt = if size > bind_shard_cap {
                if rlx_ir::env::flag("RLX_WGPU_DEBUG") || rlx_ir::env::flag("RLX_WGPU_SHARD_LOG") {
                    let n = size.div_ceil(bind_shard_cap);
                    eprintln!(
                        "[rlx-wgpu] virtual-sharded arena: physical={:.3} GiB → {n} × {:.3} GiB bind stripes",
                        size as f64 / (1u64 << 30) as f64,
                        bind_shard_cap as f64 / (1u64 << 30) as f64,
                    );
                }
                bind_shard_cap
            } else {
                0usize
            };
            (buffer, Vec::new(), virt)
        } else {
            // Reject tensors that cannot fit in one shard.
            for (id, a) in &plan.assignments {
                if a.size > shard_cap {
                    panic!(
                        "rlx-wgpu: node {id:?} slot {} bytes exceeds shard cap {} \
                         (max_buffer_size); shrink max_seq or split the graph",
                        a.size, shard_cap
                    );
                }
                let end = a.offset.saturating_add(a.size.max(1));
                if a.offset / shard_cap != (end - 1) / shard_cap {
                    panic!(
                        "rlx-wgpu: node {id:?} @{}+{} spans a {}-byte shard boundary after snap",
                        a.offset, a.size, shard_cap
                    );
                }
            }
            let n_shards = size.div_ceil(shard_cap);
            // Loud by default. Striping is where this backend has been measured
            // to return wrong numbers without saying so, and a diagnostic behind
            // a flag nobody sets is no diagnostic at all.
            Self::refuse_or_warn_about_sharding(size, n_shards, shard_cap);
            if rlx_ir::env::flag("RLX_WGPU_DEBUG") || rlx_ir::env::flag("RLX_WGPU_SHARD_LOG") {
                eprintln!(
                    "[rlx-wgpu] sharded arena: logical={:.3} GiB → {n_shards} × {:.3} GiB shards",
                    size as f64 / (1u64 << 30) as f64,
                    shard_cap as f64 / (1u64 << 30) as f64,
                );
            }
            let mut shards = Vec::with_capacity(n_shards);
            for i in 0..n_shards {
                let begin = i * shard_cap;
                let this = (size - begin).min(shard_cap).max(256);
                shards.push(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rlx-wgpu arena shard"),
                    size: this as u64,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            let buffer = shards.remove(0);
            (buffer, shards, shard_cap)
        };

        // Mirror f16 shadow buffer: half the byte size since each f32
        // slot maps to an f16 slot at the same logical element index.
        // On arenas larger than one bind window, allocate a capped f16
        // buffer (≤ max_storage_buffer_binding_size) so matmul can use
        // f16_weight_bind_range instead of staging multi‑GiB weights.
        //
        // Discrete Vulkan/DX12 Kitten paths host Int8 dequant and do not need
        // a 2 GiB f16 mirror — that alone OOMs 12 GiB cards next to a sharded
        // act arena. Skip unless `RLX_WGPU_F16_WEIGHTS=1`.
        let want_f16 = device.features().contains(wgpu::Features::SHADER_F16)
            && !rlx_ir::env::flag("RLX_WGPU_NO_F16_SHADOW")
            // VirtIO / DX12 often expose only ~2 GiB buffers *and* a small
            // total GPU budget — a full-size f16 mirror OOMs next to weights.
            && max_buf > (2usize << 30)
            && (shard_size == 0
                || rlx_ir::env::flag("RLX_WGPU_F16_WEIGHTS")
                || !crate::device::coop_discrete_backend());
        let f16_buffer = if want_f16 {
            let f16_size = if size <= max_binding && shard_size == 0 {
                f16_shadow_arena_size(&plan)
            } else {
                // Sharded / huge arenas: keep a single-window f16 mirror.
                max_binding.min(shard_cap.max(max_binding))
            };
            Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rlx-wgpu arena f16"),
                size: f16_size.max(256) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        } else {
            None
        };
        let mut offsets = HashMap::with_capacity(plan.assignments.len());
        let mut lens = HashMap::with_capacity(plan.assignments.len());
        for (id, a) in &plan.assignments {
            offsets.insert(*id, a.offset);
            lens.insert(*id, a.size);
        }
        Self {
            buffer,
            extra_shards,
            staging: None,
            shard_size,
            f16_buffer,
            bf16_weight_buffer: None,
            bf16_packed_nodes: HashSet::new(),
            offsets,
            lens,
            size,
            scratch_off: 0,
            scratch_bytes: 0,
            weight_buffer: None,
            weight_extra_shards: Vec::new(),
            weight_shard_size: 0,
            weight_offsets: HashMap::new(),
        }
    }

    /// Build an arena that keeps large params in a SEPARATE `weight_buffer`
    /// so the activation arena stays under wgpu's `max_buffer_size` / bind
    /// caps. Packed U8/I8 quant always goes there; F32/F16 params larger than
    /// 512 MiB (e.g. Qwen3 tied lm_head) do too — otherwise NVIDIA's ~2 GiB
    /// storage bind virtual-shards the act arena and matmul panics. Smaller
    /// F32 params stay in the act buffer. `offset()` returns a WEIGHT_BUF_TAG-
    /// tagged offset for weight-buffer params; fused GGUF GEMV binds them
    /// directly, other ops stage into the act window.
    pub fn from_plan_split(
        device: &wgpu::Device,
        plan: &MemoryPlan,
        graph: &Graph,
        scratch_bytes: usize,
    ) -> Self {
        Self::from_plan_split_opts(device, plan, graph, scratch_bytes, true)
    }

    /// [`Self::from_plan_split`]; `global_share` lets the weight buffer be
    /// reused by any later executable whose weight layout fingerprint matches
    /// (`RLX_WGPU_SHARE_WEIGHTS`). Without it the buffer is this arena's own,
    /// and only an explicit `WgpuExecutable::share_weights_from` hands it on —
    /// a layout match alone cannot tell two checkpoints of the same shape apart.
    pub fn from_plan_split_opts(
        device: &wgpu::Device,
        plan: &MemoryPlan,
        graph: &Graph,
        scratch_bytes: usize,
        global_share: bool,
    ) -> Self {
        use rlx_ir::Op;
        let _ = plan;
        // Start from a COMPACT activations-only plan (params unassigned), then
        // place every param: packed quant weights (U8/I8) → dedicated weight
        // buffer; everything else → arena tail. Relocating from the full plan
        // does NOT shrink the arena (the planner aliases the persistent packed
        // weights onto low offsets and leaves an activation at the high offset),
        // so we re-plan without params to actually compact it.
        let mut new_plan = if crate::unfuse::half_packed() {
            rlx_compile::memory::plan_memory_hybrid_no_params(graph, 16)
        } else {
            rlx_compile::memory::plan_memory_f32_uniform_no_params(graph, 16)
        };
        let walign = 256usize; // storage-buffer offset alignment for windowed binds
        let a = 16usize;
        let mut weight_offsets: HashMap<NodeId, usize> = HashMap::new();
        let mut weight_cursor = 0usize;
        let mut tail = new_plan.arena_size;
        // If activations + all params would exceed the storage bind limit,
        // park every param in the weight buffer so the act arena stays in one
        // bind window. Otherwise NVIDIA virtual-shards (~2 GiB stripes), which
        // disables matmul param-anchor and panics on large F32 lm_heads.
        let max_bind = device.limits().max_storage_buffer_binding_size as usize;
        let bind_cap = (max_bind / 256) * 256;
        // NOTE two distinct quantities. `max_buf` is the adapter's TRUE limit and
        // drives the "is this the NVIDIA ~2 GiB storage-bind path" heuristics
        // below; `weight_shard_cap` is the (possibly test-lowered) shard size.
        // Conflating them would let `RLX_WGPU_SHARD_CAP_MIB` flip a hardware
        // heuristic, which is not what that knob is for.
        let max_buf = device.limits().max_buffer_size as usize;
        let weight_shard_cap = effective_shard_cap(device);
        let scratch_aligned = scratch_bytes.div_ceil(16) * 16;
        let mut param_bytes_est = 0usize;
        for node in graph.nodes() {
            if matches!(&node.op, Op::Param { .. }) {
                let ne = node.shape.num_elements().unwrap_or(0).max(1);
                let dt = node.shape.dtype();
                param_bytes_est = param_bytes_est.saturating_add(
                    if matches!(dt, rlx_ir::DType::U8 | rlx_ir::DType::I8) {
                        ne * dt.size_bytes()
                    } else {
                        ne * 4
                    },
                );
            }
        }
        // A generic op reads a parked f32 param through a host copy into the
        // act window; in the browser that copy would wait on a buffer map the
        // single thread can never deliver (the page spins forever). There, park
        // only packed quant — the fused GEMV binds the weight buffer in place.
        let host_staging_ok =
            !cfg!(target_family = "wasm") && !rlx_ir::env::flag("RLX_WGPU_PARAMS_IN_ARENA");
        let park_all_params = rlx_ir::env::flag("RLX_WGPU_ALL_PARAMS_WEIGHT")
            || (host_staging_ok
                && (new_plan.arena_size + param_bytes_est + scratch_aligned) > bind_cap
                // Multi-shard weight buffers (~2 GiB × N) OOM on VirtIO/WARP
                // and other adapters whose *total* GPU budget is ≈ one
                // `max_buffer_size`. Only park-all when everything fits in one
                // weight buffer.
                && param_bytes_est <= weight_shard_cap)
            // Same small-budget adapters: even when compact act + params fit
            // one bind window, parking only the >512 MiB F32 tensors leaves
            // the rest in the act arena → multi-×2 GiB act shards + weight
            // OOM. If all params fit in one weight buffer, park them all.
            || (host_staging_ok && param_bytes_est <= weight_shard_cap && max_buf <= (2usize << 30));
        // Prefer parking the largest params first so lm_head / embeddings land
        // in the weight buffer when only a subset fits. Tie-break by param
        // name (not NodeId) so prefill/decode graphs pack identically and can
        // share one GPU weight buffer.
        let mut park_candidates: Vec<(NodeId, usize, usize, rlx_ir::DType, bool, String)> =
            Vec::new();
        for node in graph.nodes() {
            if new_plan.assignments.contains_key(&node.id) {
                continue;
            }
            if rlx_compile::memory::is_pure_view(graph, node) {
                continue;
            }
            let ne = node.shape.num_elements().unwrap_or(0).max(1);
            let dt = node.shape.dtype();
            let is_param = matches!(&node.op, Op::Param { .. });
            let nbytes = if matches!(dt, rlx_ir::DType::U8 | rlx_ir::DType::I8) {
                ne * dt.size_bytes()
            } else {
                ne * 4
            };
            let name = match &node.op {
                Op::Param { name } => name.clone(),
                _ => String::new(),
            };
            park_candidates.push((node.id, ne, nbytes, dt, is_param, name));
        }
        park_candidates.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.5.cmp(&b.5))
                .then_with(|| a.0.0.cmp(&b.0.0))
        });

        const LARGE_F32_PARAM: usize = 512 * 1024 * 1024;
        // On adapters whose max_buffer_size is ≈2 GiB (VirtIO/DX12 WARP),
        // packing only >512 MiB params into the weight buffer leaves the rest
        // in the act arena → multi-shard act + weight OOMs. Fill the single
        // weight shard with any param while room remains (largest first).
        let fill_weight_shard = host_staging_ok && max_buf <= (2usize << 30);
        let mut named_weight_slots: Vec<(String, usize, usize)> = Vec::new();
        for (id, ne, nbytes, dt, is_param, name) in park_candidates {
            let packed_quant = matches!(dt, rlx_ir::DType::U8 | rlx_ir::DType::I8);
            // A generic op reaches a weight-buffer param only by staging a copy
            // into the act bind window, and that copy has to fit the scratch
            // reserve. Parking a param bigger than the reserve is therefore a
            // dead end: `arena_off_in_window_or_stage` can only panic on it.
            // Keep such a param in the act arena instead, as long as the act
            // arena still fits one bind window — that is strictly better than
            // both alternatives (a panic, or a reserve grown to hundreds of MiB
            // that every graph then pays for). Packed U8/I8 quant is exempt:
            // fused GEMV binds the weight buffer directly and never stages.
            //
            // Qwen3-0.6B F32 is the case that needs this — its 622 MiB tied
            // lm_head and embedding are far past any sane reserve, while the
            // activations are ~1.2 GiB, so both fit the act arena comfortably.
            let unstageable = !packed_quant && nbytes > scratch_aligned;
            let act_after = tail.div_ceil(a) * a + nbytes + scratch_aligned;
            let keep_in_act = unstageable && act_after <= bind_cap;
            let to_weight = is_param
                && !keep_in_act
                && (packed_quant
                    || nbytes > LARGE_F32_PARAM
                    || park_all_params
                    || fill_weight_shard);
            if to_weight {
                if nbytes > weight_shard_cap {
                    // Fall through to act arena — caller must stage per op.
                    tail = tail.div_ceil(a) * a;
                    new_plan.assignments.insert(
                        id,
                        rlx_opt::memory::BufferSlot {
                            offset: tail,
                            size: ne * 4,
                        },
                    );
                    tail += ne * 4;
                    continue;
                }
                weight_cursor = weight_cursor.div_ceil(walign) * walign;
                // Single-shard budget: spill to act once the weight buffer is full.
                if weight_cursor.saturating_add(nbytes) > weight_shard_cap {
                    tail = tail.div_ceil(a) * a;
                    new_plan.assignments.insert(
                        id,
                        rlx_opt::memory::BufferSlot {
                            offset: tail,
                            size: ne * 4,
                        },
                    );
                    tail += ne * 4;
                    continue;
                }
                named_weight_slots.push((name, nbytes, weight_cursor));
                weight_offsets.insert(id, weight_cursor);
                weight_cursor += nbytes;
            } else {
                tail = tail.div_ceil(a) * a;
                new_plan.assignments.insert(
                    id,
                    rlx_opt::memory::BufferSlot {
                        offset: tail,
                        size: ne * 4,
                    },
                );
                tail += ne * 4;
            }
        }
        // Alias pure views onto roots now that params live in `assignments`
        // (or `weight_offsets` for packed quant). Iterate to a fixed point so
        // view-of-view chains resolve after the intermediate view is placed.
        let aliases = rlx_compile::memory::collect_view_aliases(graph);
        let mut pending: Vec<NodeId> = aliases.keys().copied().collect();
        pending.sort_by_key(|id| id.0);
        let mut guard = pending.len() + 2;
        while !pending.is_empty() && guard > 0 {
            guard -= 1;
            let mut next = Vec::new();
            for id in pending {
                if new_plan.assignments.contains_key(&id) || weight_offsets.contains_key(&id) {
                    continue;
                }
                let Some(&(root, off)) = aliases.get(&id) else {
                    continue;
                };
                if let Some(&w_off) = weight_offsets.get(&root) {
                    weight_offsets.insert(id, w_off + off);
                    continue;
                }
                let Some(root_slot) = new_plan.assignments.get(&root).cloned() else {
                    next.push(id);
                    continue;
                };
                new_plan.assignments.insert(
                    id,
                    rlx_opt::memory::BufferSlot {
                        offset: root_slot.offset + off,
                        size: act_slot_bytes(graph.node(id)),
                    },
                );
            }
            pending = next;
        }
        // Any remaining unassigned node (shouldn't happen) gets a fresh slot.
        for node in graph.nodes() {
            if new_plan.assignments.contains_key(&node.id) || weight_offsets.contains_key(&node.id)
            {
                continue;
            }
            let bytes = act_slot_bytes(node);
            tail = tail.div_ceil(a) * a;
            new_plan.assignments.insert(
                node.id,
                rlx_opt::memory::BufferSlot {
                    offset: tail,
                    size: bytes,
                },
            );
            tail += bytes;
        }
        new_plan.arena_size = tail;
        if rlx_ir::env::flag("RLX_WGPU_DEBUG") {
            eprintln!(
                "[rlx-wgpu split] weight_params={} weight_buf={:.3}GiB act_arena={:.3}GiB all_params={}",
                weight_offsets.len(),
                weight_cursor as f64 / (1u64 << 30) as f64,
                new_plan.arena_size as f64 / (1u64 << 30) as f64,
                rlx_ir::env::flag("RLX_WGPU_ALL_PARAMS_WEIGHT"),
            );
        }
        let mut arena = Self::from_plan_with_scratch(device, &new_plan, scratch_bytes);
        if weight_cursor > 0 {
            let n_shards = weight_cursor.div_ceil(weight_shard_cap);
            if (rlx_ir::env::flag("RLX_WGPU_DEBUG") || rlx_ir::env::flag("RLX_WGPU_SHARD_LOG"))
                && n_shards > 1
            {
                eprintln!(
                    "[rlx-wgpu] sharded weight buffer: logical={:.3} GiB → {n_shards} × {:.3} GiB",
                    weight_cursor as f64 / (1u64 << 30) as f64,
                    weight_shard_cap as f64 / (1u64 << 30) as f64,
                );
            }
            named_weight_slots.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
            let fp = weight_layout_fingerprint(weight_cursor, &named_weight_slots);
            let shard_size = if n_shards > 1 { weight_shard_cap } else { 0 };
            let global_share = global_share && share_weights_enabled();
            let reused = if global_share {
                let guard = SHARED_WEIGHTS.lock().unwrap_or_else(|e| e.into_inner());
                match guard.as_ref() {
                    Some(shared)
                        if shared.fingerprint == fp
                            && shared.logical_bytes == weight_cursor
                            && shared.shard_size == shard_size
                            && shared.extras.len() + 1 == n_shards =>
                    {
                        if rlx_ir::env::flag("RLX_WGPU_DEBUG")
                            || rlx_ir::env::flag("RLX_WGPU_SHARD_LOG")
                        {
                            eprintln!(
                                "[rlx-wgpu] reusing shared weight buffer ({:.3} GiB)",
                                weight_cursor as f64 / (1u64 << 30) as f64,
                            );
                        }
                        Some((
                            shared.first.clone(),
                            shared.extras.clone(),
                            shared.shard_size,
                        ))
                    }
                    _ => None,
                }
            } else {
                None
            };
            if let Some((first, extras, ws)) = reused {
                arena.weight_buffer = Some(first);
                arena.weight_extra_shards = extras;
                arena.weight_shard_size = ws;
            } else {
                let mut shards = Vec::with_capacity(n_shards);
                for i in 0..n_shards {
                    let begin = i * weight_shard_cap;
                    // Rounded up: uploads pad to 4 bytes and GEMV bind windows to
                    // 16, so a 210-byte Q6_K weight needs a 224-byte buffer.
                    let this = (weight_cursor - begin)
                        .min(weight_shard_cap)
                        .max(4)
                        .div_ceil(16)
                        * 16;
                    shards.push(device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("rlx-wgpu weight buffer (packed quant)"),
                        size: this as u64,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    }));
                }
                let first = shards.remove(0);
                let extras = shards;
                if global_share {
                    if let Ok(mut guard) = SHARED_WEIGHTS.lock() {
                        *guard = Some(SharedWeightBuffers {
                            fingerprint: fp,
                            first: first.clone(),
                            extras: extras.clone(),
                            shard_size,
                            logical_bytes: weight_cursor,
                        });
                    }
                }
                arena.weight_buffer = Some(first);
                arena.weight_extra_shards = extras;
                arena.weight_shard_size = shard_size;
            }
            arena.weight_offsets = weight_offsets;
        }
        arena
    }

    pub fn has(&self, id: NodeId) -> bool {
        self.offsets.contains_key(&id) || self.weight_offsets.contains_key(&id)
    }

    /// True when the logical arena is striped across multiple GPU buffers.
    #[inline]
    pub fn is_sharded(&self) -> bool {
        self.shard_size > 0
    }

    /// Bytes per stripe, for diagnostics.
    pub fn shard_size_bytes(&self) -> usize {
        self.shard_size.max(1)
    }

    /// The whole logical arena size, for diagnostics.
    pub fn logical_size(&self) -> usize {
        self.size
    }

    /// Which stripe a logical activation offset falls in.
    ///
    /// `None` when the arena is not striped, in which case everything is in
    /// the same place and there is nothing to compare.
    pub fn shard_of(&self, off: usize) -> Option<usize> {
        (self.is_sharded() && !is_weight_off(off)).then(|| off / self.shard_size)
    }

    /// Check that every operand of an op, and its output, live in one stripe.
    ///
    /// # Why this has to be checked, and checked here
    ///
    /// A kernel binds **one** stripe. Slot placement guarantees that no single
    /// tensor straddles a boundary, which is not the same as guaranteeing that
    /// an op's *operands* share a stripe — nothing in the planner knows which
    /// tensors are used together. When they do not, the operand outside the
    /// bound stripe reads as **zero**: no error, no warning, and a result that
    /// is entirely plausible. A convolution in that state returns its bias for
    /// every voxel, which looks like a real feature map.
    ///
    /// Only the matmul path checked for this, so every other operator failed
    /// silently. This is the check for all of them, run once at compile time —
    /// before any wrong number exists — rather than per dispatch.
    ///
    /// Returns the offending offsets if the op cannot be encoded.
    ///
    /// Wired from `lower.rs::op_straddles_shards`, which runs it per op
    /// (operands + output) at compile time. When it fires, that op is routed to
    /// the host path — which reads whole tensors and is stripe-agnostic — rather
    /// than refused, so `RLX_WGPU_SHARD_GPU` stays a throughput preference and
    /// never means "return zeros". Regression: `shard_straddle_guard`, which
    /// reproduces the all-zeros result (786432/786432 outputs 0.0 instead of
    /// 18.0) with the check removed.
    pub fn straddles_shards(&self, ids: &[(usize, usize)]) -> Option<Vec<(usize, usize)>> {
        if !self.is_sharded() {
            return None;
        }
        let mut seen: Option<usize> = None;
        for &(off, _len) in ids {
            let Some(shard) = self.shard_of(off) else {
                continue;
            };
            match seen {
                None => seen = Some(shard),
                Some(first) if first != shard => {
                    return Some(ids.to_vec());
                }
                Some(_) => {}
            }
        }
        None
    }

    /// Logical byte offset of the staging reserve for the shard that contains
    /// `logical_off` (end of that stripe minus [`shard_stage_reserve`]).
    /// End of the stage reserve that [`Self::shard_stage_off`] starts: the
    /// reserve, clamped to the stripe. A reserve wider than the stripe (the
    /// default reserve against a test-lowered `RLX_WGPU_SHARD_CAP_MIB`, or a
    /// large `RLX_WGPU_SHARD_STAGE_MIB`) otherwise "contains" addresses in later
    /// stripes, and a staged copy placed there is outside the bound stripe.
    pub fn shard_stage_end(&self, logical_off: usize) -> usize {
        if !self.is_sharded() {
            return self.scratch_off + self.scratch_bytes;
        }
        let shard_end = self.stripe_bounds(logical_off).1;
        (self.shard_stage_off(logical_off) + shard_stage_reserve()).min(shard_end)
    }

    /// `[begin, end)` of the stripe holding `logical_off`: the last arena
    /// stripe ends at the arena's size; the staging stripe, past it, ends at
    /// its own end. (Clamped to `size`, the staging stripe's reserve began at
    /// its first byte, and weights staged there overwrote its first operand.)
    fn stripe_bounds(&self, logical_off: usize) -> (usize, usize) {
        let s = self.shard_size;
        let begin = (logical_off / s) * s;
        match self.staging {
            Some((b, n)) if logical_off >= b && logical_off < b + n => (b, b + n),
            _ => (begin, (begin + s).min(self.size)),
        }
    }

    pub fn shard_stage_off(&self, logical_off: usize) -> usize {
        if !self.is_sharded() {
            return self.scratch_off;
        }
        let (shard_begin, shard_end) = self.stripe_bounds(logical_off);
        shard_end
            .saturating_sub(shard_stage_reserve())
            .max(shard_begin)
    }

    /// Physical buffer + local offset for a logical activation byte address.
    /// Device-to-device copy inside the arena: `bytes` from `src_off` to
    /// `dst_off`, both logical activation offsets.
    ///
    /// Needed by the resident-KV row feed, which folds the new token's row into
    /// a device-resident handle without a host round trip. `rlx-metal` does this
    /// with a plain memcpy because its arena is unified memory; here it has to
    /// be a real GPU copy.
    ///
    /// **WebGPU forbids `copy_buffer_to_buffer` where source and destination are
    /// the same buffer** ("Source and destination cannot be the same buffer"),
    /// and the arena is one buffer — so the copy bounces through a caller-owned
    /// `staging` buffer. Two copies instead of one, on a KV row of a few KiB,
    /// once per layer per token.
    ///
    /// The arena may also be SHARDED, so a range can straddle a shard boundary
    /// and is split at it. `copy_buffer_to_buffer` requires 4-byte-aligned
    /// offsets and sizes, which arena slots satisfy (the arena is f32-uniform)
    /// — asserted rather than assumed, because a silent misalignment here
    /// corrupts a cache instead of failing.
    pub fn copy_within_device(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        staging: &wgpu::Buffer,
        src_off: usize,
        dst_off: usize,
        bytes: usize,
    ) {
        if bytes == 0 {
            return;
        }
        assert!(
            src_off.is_multiple_of(4) && dst_off.is_multiple_of(4) && bytes.is_multiple_of(4),
            "rlx-wgpu: copy_within_device needs 4-byte alignment \
             (src={src_off} dst={dst_off} bytes={bytes})"
        );
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rlx-wgpu kv row feed"),
        });
        // Walk the range in pieces that lie within one shard on BOTH sides.
        let mut done = 0usize;
        while done < bytes {
            let (src_buf, src_local) = self.resolve_act(src_off + done);
            let (dst_buf, dst_local) = self.resolve_act(dst_off + done);
            let remaining = bytes - done;
            let chunk = if self.is_sharded() && self.shard_size > 0 {
                let src_room = self.shard_size - (src_local % self.shard_size.max(1));
                let dst_room = self.shard_size - (dst_local % self.shard_size.max(1));
                remaining.min(src_room).min(dst_room)
            } else {
                remaining
            };
            // arena -> staging -> arena. A direct arena->arena copy is a
            // validation error even when the ranges do not overlap.
            enc.copy_buffer_to_buffer(src_buf, src_local as u64, staging, 0, chunk as u64);
            enc.copy_buffer_to_buffer(staging, 0, dst_buf, dst_local as u64, chunk as u64);
            done += chunk;
        }
        queue.submit(std::iter::once(enc.finish()));
    }

    /// GPU copy of `bytes` from a weight-tagged offset into the activation
    /// arena. The weight buffer is a different `wgpu::Buffer` from the arena,
    /// so a direct `copy_buffer_to_buffer` is legal — no staging bounce and,
    /// unlike the host round trip it replaces, no `poll(wait)` per copy.
    /// Split wherever either side crosses a shard. Queue-ordered against the
    /// passes submitted before and after it.
    pub fn copy_weight_to_act(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src_tagged: usize,
        dst_off: usize,
        bytes: usize,
    ) {
        if bytes == 0 {
            return;
        }
        assert!(is_weight_off(src_tagged) && !is_weight_off(dst_off));
        assert!(
            raw_weight_off(src_tagged).is_multiple_of(4)
                && dst_off.is_multiple_of(4)
                && bytes.is_multiple_of(4),
            "rlx-wgpu: copy_weight_to_act needs 4-byte alignment"
        );
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rlx-wgpu weight→arena copy"),
        });
        self.encode_weight_to_act(&mut enc, src_tagged, dst_off, bytes);
        queue.submit(std::iter::once(enc.finish()));
    }

    /// [`Self::copy_weight_to_act`] into `enc`, between compute passes: the
    /// queue orders it with the dispatches around it, so the host does not
    /// wait (in the browser, where it cannot).
    pub fn encode_weight_to_act(
        &self,
        enc: &mut wgpu::CommandEncoder,
        src_tagged: usize,
        dst_off: usize,
        bytes: usize,
    ) {
        let mut done = 0usize;
        while done < bytes {
            let (src_buf, src_local) = self.resolve_w(src_tagged + done);
            let (dst_buf, dst_local) = self.resolve_act(dst_off + done);
            let mut chunk = bytes - done;
            if self.weight_shard_size > 0 {
                chunk = chunk.min(self.weight_shard_size - src_local % self.weight_shard_size);
            }
            if self.is_sharded() && self.shard_size > 0 {
                chunk = chunk.min(self.shard_size - dst_local % self.shard_size);
            }
            enc.copy_buffer_to_buffer(
                src_buf,
                src_local as u64,
                dst_buf,
                dst_local as u64,
                chunk as u64,
            );
            done += chunk;
        }
    }

    pub fn resolve_act(&self, global_off: usize) -> (&wgpu::Buffer, usize) {
        assert!(
            !is_weight_off(global_off),
            "rlx-wgpu: resolve_act called with weight-tagged offset {global_off:#x}"
        );
        assert!(
            global_off < self.size
                || self.size == 0
                || self
                    .staging
                    .is_some_and(|(b, n)| global_off >= b && global_off < b + n),
            "rlx-wgpu: resolve_act off={global_off} past arena size={}",
            self.size
        );
        if !self.is_sharded() {
            return (&self.buffer, global_off);
        }
        // Virtual striping: one physical buffer, logical `shard_size` windows.
        if self.extra_shards.is_empty() {
            return (&self.buffer, global_off);
        }
        let idx = global_off / self.shard_size;
        let local = global_off % self.shard_size;
        if idx == 0 {
            (&self.buffer, local)
        } else {
            (
                self.extra_shards.get(idx - 1).unwrap_or_else(|| {
                    panic!(
                        "rlx-wgpu: shard {idx} out of range (off={global_off} size={} \
                             shard_size={} n_extra={})",
                        self.size,
                        self.shard_size,
                        self.extra_shards.len()
                    )
                }),
                local,
            )
        }
    }

    /// Bind spec for a set of activation nodes (same shard required when sharded).
    pub fn bind_spec_for_nodes(&self, device: &wgpu::Device, ids: &[NodeId]) -> ArenaBindSpec<'_> {
        const ALIGN: u64 = 256;
        let max_binding = device.limits().max_storage_buffer_binding_size;

        // Resolve span in *logical* addresses (skip weight-tagged nodes).
        let mut lo: u64 = u64::MAX;
        let mut hi: u64 = 0;
        for &id in ids {
            let off = self.offset(id);
            if is_weight_off(off) {
                continue;
            }
            let len = self.len_of(id) as u64;
            let o = off as u64;
            lo = lo.min(o);
            hi = hi.max(o.saturating_add(len));
        }
        if lo == u64::MAX {
            // No activation nodes — bind shard 0 / whole small buffer.
            let size = (self.buffer.size()).min(max_binding).max(256);
            return ArenaBindSpec {
                buffer: &self.buffer,
                local_base: 0,
                size,
                rebase: 0,
            };
        }

        if !self.is_sharded() {
            // Prefer whole-arena bind when it fits (absolute offsets, rebase=0).
            if (self.size as u64) <= max_binding {
                let size = (self.size as u64).min(self.buffer.size()).max(256);
                return ArenaBindSpec {
                    buffer: &self.buffer,
                    local_base: 0,
                    size,
                    rebase: 0,
                };
            }
            let span = hi.saturating_sub(lo).max(1);
            if span > max_binding {
                panic!("rlx-wgpu: op needs {span} bytes of arena span (>{max_binding})");
            }
            let mut base = (lo / ALIGN) * ALIGN;
            let mut size = span.div_ceil(ALIGN) * ALIGN;
            size = size.max(256).min(max_binding);
            if base.saturating_add(size) > self.size as u64 {
                base = (self.size as u64).saturating_sub(size);
                base = (base / ALIGN) * ALIGN;
            }
            return ArenaBindSpec {
                buffer: &self.buffer,
                local_base: base,
                size,
                rebase: base,
            };
        }

        // Sharded: entire window must live in one stripe.
        let s = self.shard_size as u64;
        let shard_lo = lo / s;
        let shard_hi = (hi.saturating_sub(1)) / s;
        if shard_lo != shard_hi {
            let mut details = String::new();
            for &id in ids.iter().take(12) {
                let off = self.offset(id);
                if is_weight_off(off) {
                    continue;
                }
                details.push_str(&format!(" {:?}@{}+{};", id, off, self.len_of(id)));
            }
            panic!(
                "rlx-wgpu: op span [{lo},{hi}) crosses shard boundary at {} \
                 (shard_size={s}). nodes:{details}",
                (shard_lo + 1) * s
            );
        }
        let shard_base = shard_lo * s;
        let span = hi.saturating_sub(lo).max(1);
        if span > max_binding {
            panic!("rlx-wgpu: op needs {span} bytes within a shard (>{max_binding})");
        }
        // Always bind the whole stripe so the per-shard stage reserve at the
        // tail stays addressable for cross-shard staging.
        if self.extra_shards.is_empty() {
            // Virtual stripes share one buffer — bind at the stripe's absolute base.
            let phys = (self.size as u64)
                .saturating_sub(shard_base)
                .min(s)
                .min(max_binding)
                .max(256);
            return ArenaBindSpec {
                buffer: &self.buffer,
                local_base: shard_base,
                size: phys,
                rebase: shard_base,
            };
        }
        let (buf, _) = self.resolve_act(lo as usize);
        let shard_bytes = buf.size().min(s).min(max_binding).max(256);
        ArenaBindSpec {
            buffer: buf,
            local_base: 0,
            size: shard_bytes,
            rebase: shard_base,
        }
    }

    pub fn offset(&self, id: NodeId) -> usize {
        if let Some(&w) = self.weight_offsets.get(&id) {
            tag_weight_off(w)
        } else {
            *self.offsets.get(&id).unwrap_or_else(|| {
                panic!("rlx-wgpu arena: no offset for node {id:?} (not in arena or weight buffer)")
            })
        }
    }
    /// Resolve a (possibly weight-tagged) byte offset to (buffer, raw offset).
    pub fn resolve_w(&self, tagged: usize) -> (&wgpu::Buffer, usize) {
        if is_weight_off(tagged) {
            let raw = raw_weight_off(tagged);
            let Some(first) = self.weight_buffer.as_ref() else {
                panic!("weight-tagged off without weight_buffer");
            };
            if self.weight_shard_size == 0 {
                return (first, raw);
            }
            let s = self.weight_shard_size;
            let idx = raw / s;
            let local = raw % s;
            if idx == 0 {
                (first, local)
            } else {
                (
                    self.weight_extra_shards.get(idx - 1).unwrap_or_else(|| {
                        panic!(
                            "rlx-wgpu: weight off {raw} → shard {idx} missing \
                                 ({} extra shards, shard_size={s})",
                            self.weight_extra_shards.len()
                        )
                    }),
                    local,
                )
            }
        } else {
            self.resolve_act(tagged)
        }
    }
    pub fn len_of(&self, id: NodeId) -> usize {
        self.lens[&id]
    }

    /// Whether this node's f16 mirror fits in the capped f16 shadow buffer.
    pub fn param_fits_f16_mirror(&self, id: NodeId) -> bool {
        let Some(f16) = &self.f16_buffer else {
            return false;
        };
        // Weight-buffer params use a separate byte space; the f16 shadow is
        // laid out against *arena* offsets, so tagged offs never fit there.
        let off = self.offset(id);
        if is_weight_off(off) {
            return false;
        }
        let f16_off = off / 2;
        let f16_bytes = self.len_of(id) / 2;
        f16_off.saturating_add(f16_bytes) <= f16.size() as usize
    }

    /// Override the actual data length (in bytes) for a node. The
    /// backend calls this after planning to record true elem*4 sizes
    /// instead of the alignment-padded slot sizes.
    pub fn set_actual_len(&mut self, id: NodeId, bytes: usize) {
        self.lens.insert(id, bytes);
    }

    /// Write f32 data into the node's slot. The queue performs an
    /// async transfer; subsequent kernel dispatches on the same queue
    /// see the new bytes. When the device supports SHADER_F16, also
    /// downcasts and writes the same data into the f16 shadow buffer
    /// at offset `f32_offset / 2` — so matmul kernels with f16 weight
    /// bindings can read directly from there at half the bandwidth.
    pub fn write_f32(&self, queue: &wgpu::Queue, id: NodeId, data: &[f32]) {
        let off = self.offset(id);
        // PACKED-BF16 params live ONLY in `bf16_weight_buffer`; do not widen
        // them into the f32 arena slot. Downcast f32→bf16 (lossless for a
        // bf16-origin value) and write packed. Safety net for any f32-path
        // upload (e.g. deferred-graph pending replay) of a packed param.
        if self.bf16_packed_nodes.contains(&id) && !is_weight_off(off) {
            self.write_bf16_packed_at(queue, off, data);
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(data);
        // Route through chunked/shard-safe writer — large uploads (params,
        // ConcatHost, cross-shard staging) used to truncate on Metal.
        self.write_bytes_range(queue, off, bytes);
        if !is_weight_off(off) {
            self.write_f16_shadow_at(queue, off, data);
        }
    }

    /// True iff `id` is stored in the packed-bf16 weight side-buffer.
    #[inline]
    pub fn is_bf16_packed(&self, id: NodeId) -> bool {
        self.bf16_packed_nodes.contains(&id)
    }

    /// Total bytes of the packed-bf16 weight side-buffer (`None` if unused).
    pub fn bf16_weight_buffer_bytes(&self) -> Option<u64> {
        self.bf16_weight_buffer.as_ref().map(|b| b.size())
    }

    /// Register `id` (a BF16 `Op::MatMul` weight Param) to live PACKED in the
    /// bf16 side-buffer, allocating that buffer on first use. Sized at half
    /// the arena byte budget — one bf16 element per f32 slot at the same
    /// logical index, mirroring the f16 shadow. Only valid for un-tagged,
    /// unsharded arena params (callers gate on [`Self::bf16_packed_eligible`]).
    pub fn register_bf16_packed(&mut self, device: &wgpu::Device, id: NodeId) {
        if self.bf16_weight_buffer.is_none() {
            // Spans the arena: packed bytes sit at the param's arena byte offset.
            let bytes = self.size.max(256).next_multiple_of(4);
            self.bf16_weight_buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rlx-wgpu arena bf16 packed weights"),
                size: bytes as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        self.bf16_packed_nodes.insert(id);
    }

    /// Whether `id` can be stored packed: unsharded main-arena param whose
    /// packed byte range fits one storage-binding window.
    pub fn bf16_packed_eligible(&self, device: &wgpu::Device, id: NodeId) -> bool {
        if self.is_sharded() {
            return false;
        }
        let Some(&off) = self.offsets.get(&id) else {
            return false;
        };
        if is_weight_off(off) {
            return false;
        }
        let max_binding = device.limits().max_storage_buffer_binding_size as usize;
        // Whole packed buffer is bound at offset 0 (global bf16 indexing), so
        // it must fit one binding.
        self.size.max(256) <= max_binding
    }

    /// Write raw bf16 weight bytes for `id` into the packed side-buffer.
    /// `data` is the native little-endian bf16 byte stream (`ne*2` bytes).
    pub fn write_bf16_packed(&self, queue: &wgpu::Queue, id: NodeId, data: &[u8]) {
        let off = self.offset(id);
        if is_weight_off(off) {
            return;
        }
        self.write_bf16_packed_bytes_at(queue, off, data);
    }

    /// Downcast host f32 → bf16 and write into the packed side-buffer at the
    /// param's arena byte offset `off`.
    fn write_bf16_packed_at(&self, queue: &wgpu::Queue, off: usize, data: &[f32]) {
        let mut bytes: Vec<u8> = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        self.write_bf16_packed_bytes_at(queue, off, &bytes);
    }

    /// Write a raw bf16 byte stream into the packed side-buffer at the param's
    /// arena byte offset `off`. Pads to a u32-word boundary so the shader's
    /// `array<u32>` view is well-formed.
    fn write_bf16_packed_bytes_at(&self, queue: &wgpu::Queue, off: usize, data: &[u8]) {
        let Some(buf) = &self.bf16_weight_buffer else {
            return;
        };
        let packed_off = off;
        // Round the write up to a multiple of 4 bytes (one u32 word) so a
        // trailing odd bf16 element still lands in a fully-written word.
        let mut owned;
        let bytes: &[u8] = if data.len().is_multiple_of(4) {
            data
        } else {
            owned = data.to_vec();
            owned.resize(data.len().div_ceil(4) * 4, 0);
            &owned
        };
        if packed_off.saturating_add(bytes.len()) > buf.size() as usize {
            return;
        }
        queue.write_buffer(buf, packed_off as u64, bytes);
    }

    /// Downcast host f32 data into the f16 shadow buffer at `id`'s slot.
    pub fn write_f16_shadow(&self, queue: &wgpu::Queue, id: NodeId, data: &[f32]) {
        self.write_f16_shadow_at(queue, self.offset(id), data);
    }

    fn write_f16_shadow_at(&self, queue: &wgpu::Queue, off: usize, data: &[f32]) {
        if let Some(f16_buf) = &self.f16_buffer {
            let f16_off = off / 2;
            let mut f16_data: Vec<half::f16> =
                data.iter().map(|&v| half::f16::from_f32(v)).collect();
            if !f16_data.len().is_multiple_of(2) {
                f16_data.push(half::f16::from_f32(0.0));
            }
            let f16_byte_len = f16_data.len() * 2;
            if f16_off.saturating_add(f16_byte_len) > f16_buf.size() as usize {
                return;
            }
            let f16_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(f16_data.as_ptr() as *const u8, f16_byte_len) };
            queue.write_buffer(f16_buf, f16_off as u64, f16_bytes);
        }
    }

    /// Read a node's bytes back to host f32. Uses a fresh staging buffer;
    /// hot paths should call [`read_f32_pooled`] with a reused [`ReadbackStaging`].
    pub fn read_f32(&self, device: &wgpu::Device, queue: &wgpu::Queue, id: NodeId) -> Vec<f32> {
        read_f32_pooled(self, device, queue, id, &mut None)
    }

    /// Read a byte range from the arena (used for packed GGUF weights).
    ///
    /// Handles sharded arenas (range may span stripes) and large transfers.
    pub fn read_bytes_range(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        byte_off: usize,
        len: usize,
    ) -> Vec<u8> {
        if len == 0 {
            return Vec::new();
        }
        // Weight buffer is contiguous per-shard — never use act-stripe splits.
        if is_weight_off(byte_off) {
            let raw = raw_weight_off(byte_off);
            let ws = self.weight_shard_size;
            if ws == 0 || (raw / ws) == ((raw + len - 1) / ws) {
                let (src, local) = self.resolve_w(byte_off);
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rlx-wgpu readback bytes"),
                    size: len as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rlx-wgpu readback bytes enc"),
                });
                enc.copy_buffer_to_buffer(src, local as u64, &staging, 0, len as u64);
                queue.submit(std::iter::once(enc.finish()));

                let slice = staging.slice(..);
                let (sender, receiver) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = sender.send(r);
                });
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                receiver.recv().unwrap().unwrap();

                let view = slice.get_mapped_range().expect("buffer slice mapped");
                let out = view.to_vec();
                drop(view);
                staging.unmap();
                return out;
            }
            // Cross weight-shard: stitch.
            let mut out = vec![0u8; len];
            let mut done = 0usize;
            while done < len {
                let g = raw + done;
                let room = ws - (g % ws);
                let n = (len - done).min(room);
                let piece = self.read_bytes_range(device, queue, byte_off + done, n);
                out[done..done + n].copy_from_slice(&piece);
                done += n;
            }
            return out;
        }
        if !self.is_sharded()
            || (byte_off / self.shard_size) == ((byte_off + len - 1) / self.shard_size)
        {
            let (src, local) = self.resolve_w(byte_off);
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rlx-wgpu readback bytes"),
                size: len as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rlx-wgpu readback bytes enc"),
            });
            enc.copy_buffer_to_buffer(src, local as u64, &staging, 0, len as u64);
            queue.submit(std::iter::once(enc.finish()));

            let slice = staging.slice(..);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = sender.send(r);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            receiver.recv().unwrap().unwrap();

            let view = slice.get_mapped_range().expect("buffer slice mapped");
            let out = view.to_vec();
            drop(view);
            staging.unmap();
            return out;
        }
        // Cross-stripe: stitch per-shard copies.
        let mut out = vec![0u8; len];
        let mut done = 0usize;
        while done < len {
            let g = byte_off + done;
            let room = self.shard_size - (g % self.shard_size);
            let n = (len - done).min(room);
            let piece = self.read_bytes_range(device, queue, g, n);
            out[done..done + n].copy_from_slice(&piece);
            done += n;
        }
        out
    }

    /// Write raw bytes into the arena at `byte_off`.
    ///
    /// Chunks large payloads (Metal `queue.write_buffer` can truncate above
    /// ~64 MiB) and splits at shard boundaries so a single call never writes
    /// past the end of a physical stripe.
    pub fn write_bytes_range(&self, queue: &wgpu::Queue, byte_off: usize, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        const CHUNK: usize = 64 * 1024 * 1024;
        // Weight-buffer uploads must not use act-shard boundary math — the
        // WEIGHT_BUF_TAG base would make `% shard_size` nonsense and truncate.
        let weight = is_weight_off(byte_off);
        let mut off = 0usize;
        while off < data.len() {
            let mut n = (data.len() - off).min(CHUNK);
            if weight && self.weight_shard_size > 0 {
                let g = raw_weight_off(byte_off) + off;
                let room = self.weight_shard_size - (g % self.weight_shard_size);
                n = n.min(room);
            } else if !weight && self.is_sharded() {
                let g = byte_off + off;
                let room = self.shard_size - (g % self.shard_size);
                n = n.min(room);
            }
            // Non-final `write_buffer` sizes must be multiples of 4.
            if off + n < data.len() {
                n &= !3;
            }
            if n == 0 {
                n = (data.len() - off).min(4);
                if weight && self.weight_shard_size > 0 {
                    let g = raw_weight_off(byte_off) + off;
                    n = n.min(self.weight_shard_size - (g % self.weight_shard_size));
                } else if !weight && self.is_sharded() {
                    let g = byte_off + off;
                    n = n.min(self.shard_size - (g % self.shard_size));
                }
            }
            if n == 0 {
                break;
            }
            let (buf, local) = self.resolve_w(byte_off + off);
            if !n.is_multiple_of(4) {
                // `write_buffer` sizes must be multiples of 4 (a packed Q6_K
                // tensor of one block is 210 bytes). Slots start 4-aligned,
                // so the bytes up to the next multiple are this slot's own
                // padding: zero-fill them.
                let mut tail = data[off..off + n].to_vec();
                tail.resize(n.next_multiple_of(4), 0);
                queue.write_buffer(buf, local as u64, &tail);
            } else {
                queue.write_buffer(buf, local as u64, &data[off..off + n]);
            }
            off += n;
        }
    }
}

/// Reusable MAP_READ staging buffer for output readback.
pub struct ReadbackStaging {
    buffer: wgpu::Buffer,
    capacity: usize,
}

/// Freed at once in the browser, like [`Arena`]'s activations.
#[cfg(target_family = "wasm")]
impl Drop for ReadbackStaging {
    fn drop(&mut self) {
        self.buffer.destroy();
    }
}

/// Fixed 256 B MAP_READ staging for scalar (≤16 B) readback — avoids
/// `map_buffer_on_submit` + full-layout decode on MoltenVK hot paths.
pub struct TinyReadbackStaging {
    buffer: wgpu::Buffer,
}

impl TinyReadbackStaging {
    const CAPACITY: u64 = 256;

    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rlx-wgpu tiny readback"),
                size: Self::CAPACITY,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
        }
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}

/// True when fused readback can use the tiny scalar fast path.
pub fn use_tiny_readback(layout: &ReadbackLayout, num_outputs: usize) -> bool {
    num_outputs == 1 && layout.total_bytes <= 16
}

/// After submit: decode one f32 vector from an already-mapped tiny staging buffer.
pub fn decode_tiny_mapped_f32(staging: &wgpu::Buffer, len: usize) -> Vec<f32> {
    let len = len.max(4);
    let slice = staging.slice(..len as u64);
    let view = slice.get_mapped_range().expect("buffer slice mapped");
    let out = bytemuck::cast_slice::<u8, f32>(&view[..len]).to_vec();
    drop(view);
    staging.unmap();
    out
}

/// After submit: map only `len` bytes and decode one f32 vector.
pub fn read_tiny_f32_after_submit(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    len: usize,
) -> Vec<f32> {
    let len = len.max(4);
    let slice = staging.slice(..len as u64);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = sender.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    receiver.recv().unwrap().unwrap();
    decode_tiny_mapped_f32(staging, len)
}

/// Readback staging bytes for `need`: the next power of two (so growth is
/// rare), but no more than the device's `max_buffer_size` allows — a 2.5 GiB
/// output rounded to 4 GiB is past WebGPU's 4 GiB - 4 limit.
fn readback_capacity(device: &wgpu::Device, need: usize) -> usize {
    let max = (device.limits().max_buffer_size as usize) / 256 * 256;
    need.next_power_of_two().max(256).min(max).max(need)
}

impl ReadbackStaging {
    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    fn ensure(&mut self, device: &wgpu::Device, min_bytes: usize) {
        let need = min_bytes.max(256);
        if self.capacity >= need {
            return;
        }
        let cap = readback_capacity(device, need);
        self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rlx-wgpu readback staging"),
            size: cap as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.capacity = cap;
    }

    /// Grow-or-create staging for at least `min_bytes`.
    pub fn prepare(device: &wgpu::Device, staging: &mut Option<Self>, min_bytes: usize) {
        match staging {
            Some(s) => s.ensure(device, min_bytes),
            None => {
                let cap = readback_capacity(device, min_bytes.max(256));
                *staging = Some(Self {
                    buffer: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("rlx-wgpu readback staging"),
                        size: cap as u64,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }),
                    capacity: cap,
                });
            }
        }
    }
}

fn align4(n: usize) -> usize {
    (n + 3) & !3
}

/// Layout for batched output readback into a staging buffer.
#[derive(Debug, Clone)]
pub struct ReadbackLayout {
    pub regions: Vec<(usize, usize)>,
    pub total_bytes: usize,
}

impl ReadbackLayout {
    pub fn for_nodes(arena: &Arena, ids: &[NodeId]) -> Self {
        if ids.is_empty() {
            return Self {
                regions: Vec::new(),
                total_bytes: 0,
            };
        }
        if ids.len() == 1 {
            let len = arena.len_of(ids[0]);
            return Self {
                regions: vec![(0, len)],
                total_bytes: len,
            };
        }
        let mut regions = Vec::with_capacity(ids.len());
        let mut total = 0usize;
        for &id in ids {
            let len = arena.len_of(id);
            let start = total;
            total = align4(start + len);
            regions.push((start, len));
        }
        Self {
            regions,
            total_bytes: total,
        }
    }
}

/// Append arena→staging copies to an encoder (no submit).
pub fn encode_readback_copies(
    enc: &mut wgpu::CommandEncoder,
    arena: &Arena,
    staging: &wgpu::Buffer,
    ids: &[NodeId],
    layout: &ReadbackLayout,
) {
    for (&id, &(dst_off, len)) in ids.iter().zip(layout.regions.iter()) {
        let (src, local) = arena.resolve_w(arena.offset(id));
        enc.copy_buffer_to_buffer(src, local as u64, staging, dst_off as u64, len as u64);
    }
}

/// Map staging after submit and decode f32 outputs (one poll).
pub fn map_readback_f32(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    layout: &ReadbackLayout,
) -> Vec<Vec<f32>> {
    map_readback_f32_after_submit(device, staging, layout)
}

/// Block until the submission that produced the readback has finished and its
/// buffer-map callback has fired, then return.
///
/// A single submission-index `Wait` replaces the old 64–256 `poll(Poll)`
/// busy-spin followed by a full `Wait`. Each `Poll` maintain pass costs tens of
/// microseconds on Metal, so the spin alone added ~3 ms of pure CPU overhead per
/// run — the dominant cost for small graphs (an MNIST CNN forward dropped from
/// ~3.4 ms to sub-millisecond). wgpu invokes the buffer-map callback as part of
/// the poll, so the mapped range is ready when this returns.
pub fn wait_readback_map(
    device: &wgpu::Device,
    submission: wgpu::SubmissionIndex,
    _map_rx: &std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    _total_bytes: usize,
) {
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: None,
    });
}

/// Schedule `map_async` on the encoder so mapping starts with submit (wgpu 29+).
pub fn schedule_readback_map(
    encoder: &mut wgpu::CommandEncoder,
    staging: &wgpu::Buffer,
    layout: &ReadbackLayout,
) -> std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>> {
    let total = layout.total_bytes;
    let (sender, receiver) = std::sync::mpsc::channel();
    encoder.map_buffer_on_submit(staging, wgpu::MapMode::Read, 0..total as u64, move |r| {
        let _ = sender.send(r);
    });
    receiver
}

fn map_readback_f32_after_submit(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    layout: &ReadbackLayout,
) -> Vec<Vec<f32>> {
    if layout.regions.is_empty() {
        return Vec::new();
    }
    let total = layout.total_bytes;
    let slice = staging.slice(..total as u64);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = sender.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    receiver.recv().unwrap().unwrap();

    let view = slice.get_mapped_range().expect("buffer slice mapped");
    let bytes = &view[..];
    let mut outs = Vec::with_capacity(layout.regions.len());
    for &(start, len) in &layout.regions {
        let chunk = &bytes[start..start + len];
        outs.push(bytemuck::cast_slice::<u8, f32>(chunk).to_vec());
    }
    drop(view);
    staging.unmap();
    outs
}

/// Decode f32 outputs after submit + map callback (used with [`schedule_readback_map`]).
pub fn decode_mapped_readback_f32(
    staging: &wgpu::Buffer,
    layout: &ReadbackLayout,
) -> Vec<Vec<f32>> {
    if layout.regions.is_empty() {
        return Vec::new();
    }
    let total = layout.total_bytes;
    let slice = staging.slice(..total as u64);
    let view = slice.get_mapped_range().expect("buffer slice mapped");
    let bytes = &view[..];
    let mut outs = Vec::with_capacity(layout.regions.len());
    for &(start, len) in &layout.regions {
        let chunk = &bytes[start..start + len];
        outs.push(bytemuck::cast_slice::<u8, f32>(chunk).to_vec());
    }
    drop(view);
    staging.unmap();
    outs
}

/// Dependency-free `map_async` await for wasm.
///
/// The browser is single-threaded and drives GPU completion via its event
/// loop, so an `Rc<RefCell<…>>` oneshot is sufficient: the `map_async`
/// callback fires from a microtask once the copy completes, stores the
/// result, and wakes the awaiting task. No `device.poll` is needed (and it
/// would be a no-op on the WebGPU backend anyway).
#[cfg(target_family = "wasm")]
pub mod wasm_async {
    use std::cell::RefCell;
    use std::future::Future;
    use std::pin::Pin;
    use std::rc::Rc;
    use std::task::{Context, Poll, Waker};

    #[derive(Default)]
    struct Shared {
        result: Option<Result<(), wgpu::BufferAsyncError>>,
        waker: Option<Waker>,
    }

    struct MapSignal(Rc<RefCell<Shared>>);

    /// Future resolving when the mapped buffer is ready.
    pub struct MapWait(Rc<RefCell<Shared>>);

    impl MapSignal {
        fn complete(self, r: Result<(), wgpu::BufferAsyncError>) {
            let mut b = self.0.borrow_mut();
            b.result = Some(r);
            if let Some(w) = b.waker.take() {
                w.wake();
            }
        }
    }

    impl Future for MapWait {
        type Output = Result<(), wgpu::BufferAsyncError>;
        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            let mut b = self.0.borrow_mut();
            match b.result.take() {
                Some(r) => Poll::Ready(r),
                None => {
                    b.waker = Some(cx.waker().clone());
                    Poll::Pending
                }
            }
        }
    }

    /// Map `buffer[..len]` for read and return a future that resolves when the
    /// GPU has finished. Call AFTER the copy into `buffer` has been submitted.
    pub fn map_read_async(buffer: &wgpu::Buffer, len: usize) -> MapWait {
        let shared = Rc::new(RefCell::new(Shared::default()));
        let signal = MapSignal(shared.clone());
        buffer
            .slice(..len as u64)
            .map_async(wgpu::MapMode::Read, move |r| signal.complete(r));
        MapWait(shared)
    }
}

/// Read one node via a reused staging buffer (one submit + one poll).
pub fn read_f32_pooled(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    id: NodeId,
    staging: &mut Option<ReadbackStaging>,
) -> Vec<f32> {
    let off = arena.offset(id);
    let len = arena.len_of(id);
    let n_elems = len / 4;
    if n_elems == 0 {
        return Vec::new();
    }
    ReadbackStaging::prepare(device, staging, len);
    let staging = staging.as_ref().expect("staging");
    let (src, local) = arena.resolve_w(off);

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("rlx-wgpu readback enc"),
    });
    enc.copy_buffer_to_buffer(src, local as u64, &staging.buffer, 0, len as u64);
    queue.submit(std::iter::once(enc.finish()));

    let slice = staging.buffer.slice(..len as u64);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = sender.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    receiver.recv().unwrap().unwrap();

    let view = slice.get_mapped_range().expect("buffer slice mapped");
    let out: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
    drop(view);
    staging.buffer.unmap();
    out
}

/// Read several nodes with one submit + one poll (contiguous staging layout).
pub fn read_f32_many_pooled(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ids: &[NodeId],
    staging: &mut Option<ReadbackStaging>,
) -> Vec<Vec<f32>> {
    if ids.is_empty() {
        return Vec::new();
    }
    let layout = ReadbackLayout::for_nodes(arena, ids);
    ReadbackStaging::prepare(device, staging, layout.total_bytes);
    let staging_buf = staging.as_ref().expect("staging").buffer().clone();

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("rlx-wgpu readback batch enc"),
    });
    encode_readback_copies(&mut enc, arena, &staging_buf, ids, &layout);
    queue.submit(std::iter::once(enc.finish()));
    map_readback_f32(device, &staging_buf, &layout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_ir::NodeId;
    use rlx_opt::memory::{BufferSlot, MemoryPlan};
    use std::collections::HashMap;

    #[test]
    fn f16_shadow_arena_accounts_for_copy_alignment_padding() {
        // Three f32 elements → six f16 bytes, padded to eight for wgpu
        // COPY_BUFFER_ALIGNMENT. The old `arena_size / 2` sizing was two
        // bytes short at this slot boundary.
        let mut assignments = HashMap::new();
        assignments.insert(
            NodeId(0),
            BufferSlot {
                offset: 32,
                size: 12,
            },
        );
        let plan = MemoryPlan {
            arena_size: 44,
            assignments,
            schedule: vec![],
        };
        assert_eq!(f16_shadow_arena_size(&plan), 24);
    }
}

/// The arena `graph` plans to on this backend — the passes `compile` runs
/// before planning, then its planner — without a device — and the scratch
/// tail every compile reserves (at least 64 MiB).
///
/// Compared with [`arena_binding_limit`], it says whether a compile would keep
/// the arena in one storage binding. Past that the arena is striped and any
/// op whose operands span two stripes runs on the host, much slower.
pub fn planned_arena_bytes(graph: Graph) -> usize {
    let (g, plan) = planned(graph);
    plan.arena_size + crate::backend::compute_scratch_bytes(&g).div_ceil(16) * 16
}

/// The largest single tensor's slot [`planned_arena_bytes`] would give it: an
/// arena past one binding is striped, and each tensor must fit a stripe.
pub fn planned_largest_tensor_bytes(graph: Graph) -> usize {
    let (g, plan) = planned(graph);
    g.nodes()
        .iter()
        .filter(|n| !matches!(n.op, rlx_ir::Op::Param { .. }))
        .filter_map(|n| plan.assignments.get(&n.id).map(|a| a.size))
        .max()
        .unwrap_or(0)
}

fn planned(graph: Graph) -> (Graph, MemoryPlan) {
    let g = crate::unfuse::unfuse(graph);
    let g = crate::unfuse::collapse_reshapes(g);
    let g = crate::unfuse::fold_expand_into_binary(g);
    let g = crate::unfuse::maybe_pack_half(g);
    let plan = if crate::unfuse::half_packed() {
        plan_hybrid(&g, 16)
    } else {
        plan_f32_uniform(&g, 16)
    };
    crate::unfuse::set_half_packed(false);
    (g, plan)
}

/// The largest arena this device holds in one storage binding: its
/// `maxStorageBufferBindingSize` (and `maxBufferSize`), and in wasm below the
/// weight split ([`weight_buf_tag`], 3 GiB unless moved). `None` before the
/// device is up.
pub fn arena_binding_limit() -> Option<u64> {
    let l = crate::device::wgpu_device()?.device.limits();
    Some(
        l.max_storage_buffer_binding_size
            .min(l.max_buffer_size)
            .min(weight_buf_tag() as u64),
    )
}
