// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! GPU arena allocator — single Metal buffer with sub-region offsets.
//!
//! Mirrors rlx-cpu's arena: one big allocation, all intermediate tensors
//! get byte offsets within it. Apple Silicon unified memory means the same
//! buffer is accessible from both CPU and GPU with zero copy.

use crate::device::metal_device;
use crate::mtl::Buffer;
use rlx_ir::bytes::AlignedCast;
use rlx_ir::{DType, Graph, NodeId};
use rlx_opt::memory::MemoryPlan;
use std::collections::HashMap;

pub struct Arena {
    pub buffer: Buffer,
    pub size_bytes: usize,
    pub offsets: HashMap<NodeId, usize>, // byte offsets per node
    pub element_counts: HashMap<NodeId, usize>, // element counts per node
    pub dtypes: HashMap<NodeId, DType>,  // per-node dtype (for f16 vs f32 dispatch)
    pub slot_bytes: HashMap<NodeId, usize>, // planned slot size (may exceed dtype width)
    /// Logical element count from the node's shape, which is NOT
    /// `element_counts` (that one is the slot capacity). Only `bytes_per_elem`
    /// needs it, and only when the two disagree.
    shape_elems: HashMap<NodeId, usize>,
}

impl Arena {
    pub fn from_plan(plan: MemoryPlan) -> Self {
        Self::from_plan_with_graph(plan, None)
    }

    /// Build arena from memory plan, recording per-node dtype from the graph.
    /// If `graph` is None, all buffers are assumed F32.
    pub fn from_plan_with_graph(plan: MemoryPlan, graph: Option<&Graph>) -> Self {
        let dev = metal_device().expect("Metal device required for rlx-metal arena");
        if rlx_ir::env::flag("RLX_METAL_ARENA_DIAG") {
            eprintln!(
                "[rlx-metal] arena: {} bytes ({:.1} MiB) over {} slots{}",
                plan.arena_size,
                plan.arena_size as f64 / (1024.0 * 1024.0),
                plan.assignments.len(),
                if plan.arena_size >= (1u64 << 32) as usize {
                    "  <-- >=4GiB: forces thunks_only_big_arena (no MPSGraph fusion)"
                } else {
                    ""
                }
            );
            // RE arena blowups: aggregate total bytes + count by (op-kind, shape).
            if let Some(g) = graph {
                let mut agg: std::collections::HashMap<String, (u64, usize)> =
                    std::collections::HashMap::new();
                for (nid, slot) in &plan.assignments {
                    let n = g.node(*nid);
                    let kind = format!("{:?}", n.op);
                    let kind = kind
                        .split(['{', '('])
                        .next()
                        .unwrap_or(&kind)
                        .trim()
                        .to_string();
                    let key = format!("{kind} {:?}", n.shape.dims());
                    let e = agg.entry(key).or_insert((0, 0));
                    e.0 += slot.size as u64;
                    e.1 += 1;
                }
                let mut rows: Vec<_> = agg.into_iter().collect();
                rows.sort_by_key(|r| std::cmp::Reverse(r.1.0));
                eprintln!("[rlx-metal] arena by (op,shape) — top 10 by total bytes:");
                for (key, (bytes, count)) in rows.iter().take(10) {
                    eprintln!(
                        "  {:>8.2} GiB  ×{:<4}  {key}",
                        *bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        count,
                    );
                }
            }
        }
        let buffer = dev.alloc_shared(plan.arena_size.max(64));

        let mut offsets = HashMap::with_capacity(plan.assignments.len());
        let mut element_counts = HashMap::with_capacity(plan.assignments.len());
        let mut dtypes = HashMap::with_capacity(plan.assignments.len());
        let mut slot_bytes = HashMap::with_capacity(plan.assignments.len());
        let mut shape_elems = HashMap::with_capacity(plan.assignments.len());
        for (node_id, slot) in &plan.assignments {
            offsets.insert(*node_id, slot.offset);
            // Element count derived from byte size and dtype
            let dt = graph
                .map(|g| g.node(*node_id).shape.dtype())
                .unwrap_or(DType::F32);
            // `element_counts` stays the SLOT CAPACITY in elements: the
            // host-delegate bind path uses it to bound reads and writes, so
            // shrinking it to the logical count truncates ops whose runtime
            // output is padded (it broke every `spd_host_parity` test).
            let elem_size = dt.size_bytes();
            element_counts.insert(*node_id, slot.size / elem_size.max(1));
            // The LOGICAL count, for `bytes_per_elem` only — a bf16 activation
            // widened to 4 B/elem must not report 2 B just because its slot is
            // twice the packed size.
            if let Some(n) = graph.and_then(|g| g.node(*node_id).shape.num_elements()) {
                shape_elems.insert(*node_id, n);
            }
            dtypes.insert(*node_id, dt);
            slot_bytes.insert(*node_id, slot.size);
        }
        Self {
            buffer,
            size_bytes: plan.arena_size,
            offsets,
            element_counts,
            dtypes,
            slot_bytes,
            shape_elems,
        }
    }

    /// Planned bytes per element for a node's slot. A low-precision tensor can
    /// be stored PACKED at its native width or WIDENED to 4 B, depending on the
    /// [`rlx_opt::memory::ArenaWidthPolicy`] the backend planned with, and a
    /// kernel has to read it at the width it was actually given.
    pub fn bytes_per_elem(&self, id: NodeId) -> usize {
        let n = self
            .shape_elems
            .get(&id)
            .copied()
            .or_else(|| self.element_counts.get(&id).copied())
            .unwrap_or(0);
        let b = self.slot_bytes.get(&id).copied().unwrap_or(0);
        b.checked_div(n).unwrap_or(0)
    }

    pub fn has_buffer(&self, id: NodeId) -> bool {
        self.offsets.contains_key(&id)
    }

    pub fn byte_offset(&self, id: NodeId) -> usize {
        *self.offsets.get(&id).expect("node not in arena")
    }

    pub fn dtype(&self, id: NodeId) -> DType {
        self.dtypes.get(&id).copied().unwrap_or(DType::F32)
    }

    /// Host pointer to `bytes` bytes starting `rel` bytes into `id`'s slot.
    ///
    /// `offsets`, `element_counts`, `dtypes` and `buffer` are public, so the
    /// unsafe accessors below cannot assume they describe a region inside the
    /// buffer. Every one of them goes through here: the range is checked
    /// against the Metal buffer's own `length()` (not the public `size_bytes`)
    /// and the start against `align`, in release builds too.
    ///
    /// # Panics
    /// If `id` has no slot, the buffer has no host mapping, the range
    /// overflows or ends past the buffer, or the start is not `align`-aligned.
    #[track_caller]
    fn region_ptr(&self, id: NodeId, rel: usize, bytes: usize, align: usize) -> *mut u8 {
        let base = self.buffer.contents() as *mut u8;
        let buf_len = usize::try_from(self.buffer.length()).unwrap_or(usize::MAX);
        let start = self.byte_offset(id).checked_add(rel);
        let end = start.and_then(|s| s.checked_add(bytes));
        match (start, end) {
            (Some(start), Some(end))
                if !base.is_null()
                    && end <= buf_len
                    && (base as usize).wrapping_add(start) % align.max(1) == 0 =>
            {
                // SAFETY: `start..end` lies inside the live host mapping.
                unsafe { base.add(start) }
            }
            _ => panic!(
                "rlx-metal arena: node {id:?} region (offset {:?} + {rel}, {bytes} bytes, \
                 align {align}) is outside the {buf_len}-byte buffer",
                self.offsets.get(&id)
            ),
        }
    }

    /// f32 lanes in `id`'s slot: `element_counts`, capped at the slot's byte
    /// size. For a non-F32 node `element_counts` is in native-width elements
    /// (2× the lanes for BF16/F16), so taking it as an f32 count overran the
    /// slot when a release build reached the f32 views below with one.
    fn f32_lanes(&self, id: NodeId) -> usize {
        let len = *self.element_counts.get(&id).unwrap_or(&0);
        match self.slot_bytes.get(&id) {
            Some(&b) => len.min(b / 4),
            None => len.min(len.saturating_mul(self.dtype(id).size_bytes()) / 4),
        }
    }

    /// Get a CPU-side mutable slice for the node's region as f32. Only valid
    /// when the node's dtype is F32 (debug-asserted).
    pub fn slice_mut(&mut self, id: NodeId) -> &mut [f32] {
        debug_assert_eq!(self.dtype(id), DType::F32);
        let len = self.f32_lanes(id);
        let bytes = len.checked_mul(4).expect("arena slice length overflow");
        let ptr = self.region_ptr(id, 0, bytes, align_of::<f32>());
        unsafe { std::slice::from_raw_parts_mut(ptr.aligned_cast::<f32>(), len) }
    }

    pub fn slice(&self, id: NodeId) -> &[f32] {
        debug_assert_eq!(self.dtype(id), DType::F32);
        let len = self.f32_lanes(id);
        let bytes = len.checked_mul(4).expect("arena slice length overflow");
        let ptr = self.region_ptr(id, 0, bytes, align_of::<f32>()) as *const u8;
        unsafe { std::slice::from_raw_parts(ptr.aligned_cast::<f32>(), len) }
    }

    /// Read the node's data as f32 regardless of native precision. Used at
    /// graph output boundary.
    ///
    /// Every dtype decodes the way [`Self::write_from_f32`] encodes it (and
    /// as the CPU backend's `read_as_f32` does): integers numerically, not
    /// their bits reinterpreted as f32. Integer activations Metal computes on
    /// are widened to F32 at compile, so a slot still typed I32/U32/I64 holds
    /// true integers. A sub-4-byte dtype stored PACKED at its native width is decoded the
    /// way [`Self::write_from_f32`] encodes it. One stored WIDENED to 4 B is
    /// read as f32 lanes, bounded by the slot: its `element_counts` is the
    /// capacity at the native width (2× the lanes for BF16), and reading that
    /// many f32 lanes ran past the slot into its neighbour.
    pub fn read_as_f32(&self, id: NodeId) -> Vec<f32> {
        let dt = self.dtype(id);
        let len = *self.element_counts.get(&id).unwrap_or(&0);
        let width = dt.size_bytes().max(1);
        let packed_narrow = width < 4 && self.bytes_per_elem(id) == width;
        // (values read, bytes per value) for the arm taken below.
        let (count, elem_bytes) = match dt {
            DType::F16 => (len, 2),
            // f32 lanes: C64 = 2, C128 = 4, F64 = 2 per element (the
            // `write_from_f32` / `output_slots` host convention).
            DType::C64 | DType::C128 | DType::F64 => (len.saturating_mul(width / 4), 4),
            DType::I32 | DType::U32 => (len, 4),
            DType::I64 => (len, 8),
            DType::BF16 | DType::I16 | DType::I8 | DType::U8 | DType::Bool if packed_narrow => {
                (len, width)
            }
            _ => (self.f32_lanes(id), 4),
        };
        let read_bytes = count
            .checked_mul(elem_bytes)
            .expect("arena read length overflow");
        let base = self.region_ptr(id, 0, read_bytes, elem_bytes) as *const u8;
        unsafe {
            match dt {
                DType::F16 => {
                    let src = std::slice::from_raw_parts(base.aligned_cast::<half::f16>(), count);
                    src.iter().map(|h| h.to_f32()).collect()
                }
                DType::BF16 if packed_narrow => {
                    let src = std::slice::from_raw_parts(base.aligned_cast::<half::bf16>(), count);
                    src.iter().map(|h| h.to_f32()).collect()
                }
                DType::I16 if packed_narrow => {
                    let src = std::slice::from_raw_parts(base.aligned_cast::<i16>(), count);
                    src.iter().map(|&v| v as f32).collect()
                }
                DType::I8 if packed_narrow => {
                    let src = std::slice::from_raw_parts(base as *const i8, count);
                    src.iter().map(|&v| v as f32).collect()
                }
                DType::I32 => {
                    let src = std::slice::from_raw_parts(base.aligned_cast::<i32>(), count);
                    src.iter().map(|&v| v as f32).collect()
                }
                DType::U32 => {
                    let src = std::slice::from_raw_parts(base.aligned_cast::<u32>(), count);
                    src.iter().map(|&v| v as f32).collect()
                }
                DType::I64 => {
                    let src = std::slice::from_raw_parts(base.aligned_cast::<i64>(), count);
                    src.iter().map(|&v| v as f32).collect()
                }
                DType::U8 | DType::Bool if packed_narrow => {
                    let src = std::slice::from_raw_parts(base, count);
                    src.iter().map(|&v| v as f32).collect()
                }
                _ => std::slice::from_raw_parts(base.aligned_cast::<f32>(), count).to_vec(),
            }
        }
    }

    /// Overwrite elements `start..start + data.len()` of an f32 node in place.
    /// False (nothing written) when the node is not f32 or the range does not
    /// fit in it.
    pub fn write_f32_at(&mut self, id: NodeId, start: usize, data: &[f32]) -> bool {
        let cap = *self.element_counts.get(&id).unwrap_or(&0);
        if self.dtype(id) != DType::F32 || start.checked_add(data.len()).is_none_or(|e| e > cap) {
            return false;
        }
        if data.is_empty() {
            return true;
        }
        let base = self.region_ptr(id, start * 4, data.len() * 4, 4);
        // SAFETY: `region_ptr` checked the range lies inside the mapping, and
        // `data` is host memory, not the arena.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), base.aligned_cast::<f32>(), data.len());
        }
        true
    }

    /// Write f32 data, converting to the node's native dtype.
    /// Used at graph input/param boundary.
    pub fn write_from_f32(&mut self, id: NodeId, data: &[f32]) {
        let dt = self.dtype(id);
        let cap = *self.element_counts.get(&id).unwrap_or(&0);
        // Destination width of one written value: complex/F64 are fed as f32
        // lanes, every other dtype as one native element per input value.
        let (lane_cap, lane_bytes) = match dt {
            DType::C64 | DType::C128 => (cap.saturating_mul((dt.size_bytes() / 4).max(1)), 4),
            DType::F64 => (cap.saturating_mul(2), 4),
            _ => (cap, dt.size_bytes().max(1)),
        };
        let write_bytes = data
            .len()
            .min(lane_cap)
            .checked_mul(lane_bytes)
            .expect("arena write length overflow");
        let base = self.region_ptr(id, 0, write_bytes, lane_bytes);
        unsafe {
            match dt {
                DType::F32 => {
                    let len = data.len().min(cap);
                    std::ptr::copy_nonoverlapping(data.as_ptr(), base.aligned_cast::<f32>(), len);
                }
                DType::F16 => {
                    let len = data.len().min(cap);
                    let dst = std::slice::from_raw_parts_mut(base.aligned_cast::<half::f16>(), len);
                    if len >= 1 << 20 {
                        use rayon::prelude::*;
                        dst.par_iter_mut()
                            .zip(&data[..len])
                            .for_each(|(d, &v)| *d = half::f16::from_f32(v));
                    } else {
                        for (i, &v) in data.iter().take(len).enumerate() {
                            dst[i] = half::f16::from_f32(v);
                        }
                    }
                }
                DType::BF16 => {
                    // Parallel f32→bf16 for large params (MXFP4 expert scales:
                    // ~20M elem/param, serial was ~190ms each = the dominant expert
                    // upload cost). Disjoint element writes into the unified-memory
                    // arena → safe + bit-identical to the serial loop.
                    let len = data.len().min(cap);
                    let dst =
                        std::slice::from_raw_parts_mut(base.aligned_cast::<half::bf16>(), len);
                    if len >= 1 << 20 {
                        use rayon::prelude::*;
                        dst.par_iter_mut()
                            .zip(&data[..len])
                            .for_each(|(d, &v)| *d = half::bf16::from_f32(v));
                    } else {
                        for (i, &v) in data.iter().take(len).enumerate() {
                            dst[i] = half::bf16::from_f32(v);
                        }
                    }
                }
                // Integer-typed inputs (token IDs, position indices) get
                // cast from f32 → int. The previous fallthrough memcpy
                // bit-pattern-reinterpreted the floats as ints, which
                // produced stable garbled-token streams from gather/take.
                DType::I32 => {
                    let len = data.len().min(cap);
                    let dst = std::slice::from_raw_parts_mut(base.aligned_cast::<i32>(), len);
                    for (i, &v) in data.iter().take(len).enumerate() {
                        dst[i] = v as i32;
                    }
                }
                DType::I64 => {
                    let len = data.len().min(cap);
                    let dst = std::slice::from_raw_parts_mut(base.aligned_cast::<i64>(), len);
                    for (i, &v) in data.iter().take(len).enumerate() {
                        dst[i] = v as i64;
                    }
                }
                DType::U32 => {
                    let len = data.len().min(cap);
                    let dst = std::slice::from_raw_parts_mut(base.aligned_cast::<u32>(), len);
                    for (i, &v) in data.iter().take(len).enumerate() {
                        dst[i] = v as u32;
                    }
                }
                DType::I16 => {
                    let len = data.len().min(cap);
                    let dst = std::slice::from_raw_parts_mut(base.aligned_cast::<i16>(), len);
                    for (i, &v) in data.iter().take(len).enumerate() {
                        dst[i] = v as i16;
                    }
                }
                DType::I8 => {
                    let len = data.len().min(cap);
                    let dst = std::slice::from_raw_parts_mut(base as *mut i8, len);
                    for (i, &v) in data.iter().take(len).enumerate() {
                        dst[i] = v as i8;
                    }
                }
                DType::U8 => {
                    let len = data.len().min(cap);
                    let dst = std::slice::from_raw_parts_mut(base, len);
                    for (i, &v) in data.iter().take(len).enumerate() {
                        dst[i] = v as u8;
                    }
                }
                DType::Bool => {
                    let len = data.len().min(cap);
                    let dst = std::slice::from_raw_parts_mut(base, len);
                    for (i, &v) in data.iter().take(len).enumerate() {
                        dst[i] = if v != 0.0 { 1 } else { 0 };
                    }
                }
                // Interleaved complex: host feeds f32 lanes (C64=2, C128=4
                // per element). `cap` is the complex-element count.
                DType::C64 | DType::C128 => {
                    let lane_cap = cap * (dt.size_bytes() / 4).max(1);
                    let len = data.len().min(lane_cap);
                    std::ptr::copy_nonoverlapping(data.as_ptr(), base.aligned_cast::<f32>(), len);
                }
                // F64: two f32 lanes per element when fed via the f32 host path.
                DType::F64 => {
                    let lane_cap = cap * 2;
                    let len = data.len().min(lane_cap);
                    std::ptr::copy_nonoverlapping(data.as_ptr(), base.aligned_cast::<f32>(), len);
                }
            }
        }
    }

    /// Copy one arena node's f32 payload into another (unified-memory memcpy).
    pub fn copy_node_f32(&self, dst: NodeId, src: NodeId) {
        let dst_len = *self.element_counts.get(&dst).unwrap_or(&0);
        let src_len = *self.element_counts.get(&src).unwrap_or(&0);
        self.copy_node_f32_prefix(dst, src, dst_len.min(src_len));
    }

    /// Copy `n` f32 from `src` (starting at element `src_elem`) into `dst`
    /// (starting at `dst_elem`), clamped to both node element counts. Used by the
    /// resident KV *row* feed to drop one new-token row (output row `upper`) into
    /// the resident `past_k_*` slot at the active row, in unified memory.
    pub fn copy_node_f32_range(
        &self,
        dst: NodeId,
        dst_elem: usize,
        src: NodeId,
        src_elem: usize,
        n: usize,
    ) {
        let dst_cap = *self.element_counts.get(&dst).unwrap_or(&0);
        let src_cap = *self.element_counts.get(&src).unwrap_or(&0);
        if n == 0 || dst_elem.saturating_add(n) > dst_cap || src_elem.saturating_add(n) > src_cap {
            return;
        }
        // Byte-width per element from the node dtype (f16=2, f32=4). The KV feed
        // copies same-dtype tensors (new K/V output row → past K/V input row), so
        // a raw byte copy is exact; sizing by the actual dtype is what makes an
        // f16 KV cache work — the old `*f32` (4-byte) offset math corrupted it.
        let elem_bytes = self.dtype(dst).size_bytes().max(1);
        debug_assert_eq!(
            self.dtype(dst),
            self.dtype(src),
            "copy_node_f32_range: src/dst dtype mismatch (raw byte copy assumes equal dtype)"
        );
        let bytes = n.saturating_mul(elem_bytes);
        let src_p =
            self.region_ptr(src, src_elem.saturating_mul(elem_bytes), bytes, 1) as *const u8;
        let dst_p = self.region_ptr(dst, dst_elem.saturating_mul(elem_bytes), bytes, 1);
        unsafe {
            if !std::ptr::eq(src_p, dst_p) {
                std::ptr::copy(src_p, dst_p, bytes);
            }
        }
    }

    /// Copy the first `elems` elements from `src` into `dst` (KV prefix after
    /// active-extent), clamped to both node element counts.
    ///
    /// `elems` is in `element_counts` units, so the copy is sized by the node
    /// dtype like [`Self::copy_node_f32_range`]: a fixed 4 B/elem copied twice
    /// an F16 slot, reading past it into the neighbouring slot.
    pub fn copy_node_f32_prefix(&self, dst: NodeId, src: NodeId, elems: usize) {
        if elems == 0 {
            return;
        }
        let dst_cap = *self.element_counts.get(&dst).unwrap_or(&0);
        let src_cap = *self.element_counts.get(&src).unwrap_or(&0);
        let len = elems.min(dst_cap).min(src_cap);
        if len == 0 {
            return;
        }
        debug_assert_eq!(
            self.dtype(dst),
            self.dtype(src),
            "copy_node_f32_prefix: src/dst dtype mismatch (raw byte copy assumes equal dtype)"
        );
        let bytes = len.saturating_mul(self.dtype(dst).size_bytes().max(1));
        let src_p = self.region_ptr(src, 0, bytes, 1) as *const u8;
        let dst_p = self.region_ptr(dst, 0, bytes, 1);
        unsafe {
            std::ptr::copy(src_p, dst_p, bytes);
        }
    }

    /// Copy raw bytes into the node's arena slot (U8/I8 packed weights).
    ///
    /// `element_counts` is in ELEMENTS; the clamp is in BYTES. Comparing the two
    /// directly truncated every wider-than-byte param to `num_elements` bytes —
    /// a quarter of an F32 tensor, half an F16 one — and the copy then succeeded
    /// silently, so `set_param_bytes("w", ..)` left most of `w` at its previous
    /// value and the model computed a wrong answer with no error anywhere.
    ///
    /// It survived because this path is overwhelmingly used for quantised U8
    /// weights, where `size_bytes() == 1` makes the two units coincide. The
    /// neighbouring `write_bytes_at` / `copy_node_bytes_from` both convert
    /// explicitly; this one did not.
    pub fn write_bytes(&mut self, id: NodeId, data: &[u8]) {
        let byte_cap = (*self.element_counts.get(&id).unwrap_or(&0))
            .saturating_mul(self.dtype(id).size_bytes().max(1));
        let len = data.len().min(byte_cap);
        let base = self.region_ptr(id, 0, len, 1);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), base, len);
        }
    }

    /// Copy raw bytes into a sub-range of the node's arena slot, starting
    /// `byte_offset` bytes into it. Used for incremental per-slot uploads of a
    /// large packed-expert residency buffer (write one changed slot instead of the
    /// whole buffer). Zero-copy on Apple unified memory — the GPU reads the same
    /// bytes. Bounded by the slot's element/byte capacity.
    pub fn write_bytes_at(&mut self, id: NodeId, byte_offset: usize, data: &[u8]) {
        // element_counts is in ELEMENTS; convert to a byte cap so this is correct
        // for U8 codes and BF16 scales alike.
        let byte_cap = (*self.element_counts.get(&id).unwrap_or(&0))
            .saturating_mul(self.dtype(id).size_bytes().max(1));
        if byte_offset >= byte_cap {
            return;
        }
        let len = data.len().min(byte_cap - byte_offset);
        let base = self.region_ptr(id, byte_offset, len, 1);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), base, len);
        }
    }

    /// Copy a node's byte payload from another arena (packed param sharing).
    pub fn copy_node_bytes_from(&self, dst: NodeId, src_arena: &Arena, src: NodeId) {
        let dst_cap = *self.element_counts.get(&dst).unwrap_or(&0);
        let src_cap = src_arena.element_counts.get(&src).copied().unwrap_or(0);
        let elems = dst_cap.min(src_cap);
        if elems == 0 {
            return;
        }
        // `element_counts` are ELEMENT counts, so scale by the dtype width to get
        // bytes — otherwise an F32 param copies only 1 of every 4 bytes (a scalar
        // scale becomes a denormal ≈0 → div-by-zero → NaN on a reused/cloned graph).
        let elem_size = self.dtype(dst).size_bytes().max(1);
        let bytes = elems.saturating_mul(elem_size);
        let src_p = src_arena.region_ptr(src, 0, bytes, 1) as *const u8;
        let dst_p = self.region_ptr(dst, 0, bytes, 1);
        unsafe {
            std::ptr::copy(src_p, dst_p, bytes);
        }
    }
}
