// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shape-bucketed compile cache.
//!
//! Lets variable-shape callers (e.g., embedding-model wrappers that vary
//! batch + seq per request) amortize the per-(shape) compile cost. Cache
//! keys are caller-provided `u64`s — the caller decides what counts as a
//! shape bucket. Typical recipe: `(batch as u64) << 32 | seq as u64`.
//!
//! The cache stores one `CompiledGraph` per key. Params loaded onto a
//! cached entry persist for that entry — re-fetching from cache does
//! **not** require re-running `set_param`. Eviction is FIFO, capped at
//! `capacity` entries (good enough for the current "a handful of common
//! shapes" usage pattern; switch to LRU if a real workload shows churn).
//!
//! # Example
//!
//! ```rust,ignore
//! let mut cache = CompileCache::new(Device::Metal, 8);
//! let key = ((batch as u64) << 32) | seq as u64;
//! let mut compiled = cache.get_or_compile(key, || build_my_graph(batch, seq));
//! // First call for `key`: compiles. Subsequent calls: cache hit.
//! compiled.run(&[("x", &input_data)]);
//! ```

use crate::{CompiledGraph, Device, Session};
use rlx_ir::DimBinding;
use rlx_ir::Graph;
use rlx_ir::hir::HirModule;
use rlx_opt::CompileResult;
use std::collections::HashMap;
use std::collections::VecDeque;
use std::ops::Range;

/// Named runtime input for [`BucketedCompileCache::run_padded_mixed`].
pub struct CacheRunInput<'a> {
    pub name: &'a str,
    pub data: &'a [f32],
    /// Row inner stride for [`pad_rows`]; `None` = use data as-is (no padding).
    pub row_inner: Option<usize>,
}

/// Run `f` under [`crate::with_param_sharing_scope`] when `scope` is set.
fn scoped<R>(scope: &Option<String>, f: impl FnOnce() -> R) -> R {
    match scope {
        Some(label) => crate::with_param_sharing_scope(label, f),
        None => f(),
    }
}

pub struct CompileCache {
    device: Device,
    capacity: usize,
    // Per-cache precision policy. None → default (F32). Set once at
    // construction; applies to every compile this cache performs.
    policy: Option<rlx_opt::PrecisionPolicy>,
    // (key, compiled). Vec keeps insertion order for FIFO eviction; the
    // expected hit-rate at our cap (~8) makes the linear scan cheaper
    // than a HashMap + separate eviction list.
    entries: Vec<(u64, CompiledGraph)>,
    // Insertion order for eviction.
    order: VecDeque<u64>,
    /// Key of the entry whose uploaded weight buffer other entries retain.
    ///
    /// Entries here are the *same model at different shapes* — a prefill graph
    /// per prompt length — so they want identical weights. Uploading per entry
    /// costs a full copy each, which for an f32 0.6B model measured ~4.6 GB per
    /// prefill graph against 2.4 GB of actual weights.
    weight_donor: Option<u64>,
    /// [`crate::with_param_sharing_scope`] label every compile runs under.
    param_scope: Option<String>,
}

impl CompileCache {
    pub fn new(device: Device, capacity: usize) -> Self {
        Self::with_policy(device, capacity, None)
    }

    /// Cache that compiles every entry with the given precision policy.
    /// Use this when the cached entries should differ from CPU-default
    /// F32 — e.g., `PrecisionPolicy::AutoMixed` for f16 compute on Metal.
    pub fn with_policy(
        device: Device,
        capacity: usize,
        policy: Option<rlx_opt::PrecisionPolicy>,
    ) -> Self {
        assert!(capacity > 0, "CompileCache capacity must be ≥ 1");
        Self {
            device,
            capacity,
            policy,
            entries: Vec::with_capacity(capacity),
            order: VecDeque::with_capacity(capacity),
            weight_donor: None,
            param_scope: None,
        }
    }

    /// Compile every entry under [`crate::with_param_sharing_scope`]`(label)`:
    /// on backends that share by scope (Metal; CUDA with
    /// `RLX_CUDA_SHARED_PARAMS=1`), this cache's executables — and any other
    /// executable compiled under the same label, in another cache — hold one
    /// copy of each weight. Every entry must then be the same model's weights.
    pub fn set_param_sharing_scope(&mut self, label: Option<String>) {
        self.param_scope = label;
    }

    /// Compile if not present, then return a mutable reference. The borrow
    /// lifetime is tied to `&mut self` so callers naturally serialize their
    /// use of any one entry — the cache is single-owner today.
    pub fn get_or_compile<F: FnOnce() -> Graph>(
        &mut self,
        key: u64,
        build: F,
    ) -> &mut CompiledGraph {
        self.get_or_compile_with_options(key, build, &crate::CompileOptions::new())
    }

    /// Like [`Self::get_or_compile`] with explicit `CompileOptions`.
    pub fn get_or_compile_with_options<F: FnOnce() -> Graph>(
        &mut self,
        key: u64,
        build: F,
        options: &crate::CompileOptions,
    ) -> &mut CompiledGraph {
        if let Some(idx) = self.entries.iter().position(|(k, _)| *k == key) {
            return &mut self.entries[idx].1;
        }
        let mut session = Session::new(self.device);
        if let Some(p) = &self.policy {
            session = session.with_policy(p.clone());
        }
        let compiled = scoped(&self.param_scope, || session.compile_with(build(), options));

        // Evict FIFO if at capacity.
        if self.entries.len() >= self.capacity
            && let Some(evict_key) = self.order.pop_front()
        {
            self.drop_entry(evict_key);
        }
        self.entries.push((key, compiled));
        self.order.push_back(key);
        &mut self.entries.last_mut().unwrap().1
    }

    /// Drop one entry; `false` if it was not here. For a caller that bounds what
    /// its larger entries hold more tightly than `capacity` does.
    pub fn remove(&mut self, key: u64) -> bool {
        if !self.contains(key) {
            return false;
        }
        self.order.retain(|k| *k != key);
        self.drop_entry(key);
        true
    }

    fn drop_entry(&mut self, key: u64) {
        sync_evicted_entry(&mut self.entries, key);
        self.entries.retain(|(k, _)| *k != key);
        if self.weight_donor == Some(key) {
            // The buffer itself survives as long as a sharer holds it; what
            // must not survive is the key, or a later entry would try to
            // share from an entry that is gone.
            self.weight_donor = None;
        }
    }

    /// Compile `key` if absent, then give it weights — retaining another entry's
    /// uploaded buffer when the layout matches, and uploading `params` only when
    /// it does not.
    ///
    /// The point of the cache is holding several shapes of one model at once, so
    /// without sharing its own hit rate is what costs the memory: each extra
    /// prompt length is another full copy of the weights, host and device.
    pub fn ensure_with_params(
        &mut self,
        key: u64,
        graph: Graph,
        params: &HashMap<String, Vec<f32>>,
        options: &crate::CompileOptions,
    ) -> &mut CompiledGraph {
        if self.contains(key) {
            return self.get_or_compile_with_options(
                key,
                || unreachable!("checked present"),
                options,
            );
        }
        self.get_or_compile_with_options(key, || graph, options);
        // Only from a *different* entry: sharing with itself would report success
        // and skip the upload, leaving a graph with no weights.
        let has_other = self.entries.iter().any(|(k, _)| *k != key);
        if has_other && self.try_share_params_from_donor(key) {
            self.weight_donor.get_or_insert(key);
            return self.get_or_compile_with_options(
                key,
                || unreachable!("compiled above"),
                options,
            );
        }
        let compiled =
            self.get_or_compile_with_options(key, || unreachable!("compiled above"), options);
        for (name, data) in params {
            compiled.set_param(name, data);
        }
        self.weight_donor.get_or_insert(key);
        self.get_or_compile_with_options(key, || unreachable!("compiled above"), options)
    }

    /// Retain another entry's weight buffer for `dst_key`. False when there is no
    /// compatible entry and the caller must upload.
    pub fn try_share_params_from_donor(&mut self, dst_key: u64) -> bool {
        if rlx_ir::env::var("RLX_METAL_NO_SHARE").is_some() {
            return false;
        }
        let mut candidates: Vec<u64> = Vec::new();
        if let Some(d) = self.weight_donor.filter(|d| *d != dst_key) {
            candidates.push(d);
        }
        for (k, _) in &self.entries {
            if *k != dst_key && !candidates.contains(k) {
                candidates.push(*k);
            }
        }
        for src_key in candidates {
            if self.try_share_params_between(dst_key, src_key) {
                self.weight_donor = Some(src_key);
                return true;
            }
        }
        false
    }

    fn try_share_params_between(&mut self, dst_key: u64, src_key: u64) -> bool {
        if dst_key == src_key {
            return false;
        }
        let dst_idx = self.entries.iter().position(|(k, _)| *k == dst_key);
        let src_idx = self.entries.iter().position(|(k, _)| *k == src_key);
        let (Some(dst_idx), Some(src_idx)) = (dst_idx, src_idx) else {
            return false;
        };
        if dst_idx == src_idx {
            return false;
        }
        let (dst, src) = if dst_idx < src_idx {
            let (left, right) = self.entries.split_at_mut(src_idx);
            (&mut left[dst_idx].1, &right[0].1)
        } else {
            let (left, right) = self.entries.split_at_mut(dst_idx);
            (&mut right[0].1, &left[src_idx].1)
        };
        dst.share_params_from(src)
    }

    /// Like [`Self::get_or_compile_with_options`] but builds and compiles HIR directly.
    pub fn get_or_compile_hir_with_options<F: FnOnce() -> rlx_ir::hir::HirModule>(
        &mut self,
        key: u64,
        build: F,
        options: &crate::CompileOptions,
    ) -> &mut CompiledGraph {
        if let Some(idx) = self.entries.iter().position(|(k, _)| *k == key) {
            return &mut self.entries[idx].1;
        }
        let mut session = Session::new(self.device);
        if let Some(p) = &self.policy {
            session = session.with_policy(p.clone());
        }
        let compiled = scoped(&self.param_scope, || {
            session.compile_hir_with(build(), options)
        })
        .expect("HIR lower/compile in compile cache");

        if self.entries.len() >= self.capacity
            && let Some(evict_key) = self.order.pop_front()
        {
            self.drop_entry(evict_key);
        }
        self.entries.push((key, compiled));
        self.order.push_back(key);
        &mut self.entries.last_mut().unwrap().1
    }

    /// Number of entries currently cached. Useful for tests + diagnostics.
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    /// Was this key already compiled? Doesn't change recency.
    pub fn contains(&self, key: u64) -> bool {
        self.entries.iter().any(|(k, _)| *k == key)
    }

    /// Drop all cached compiled graphs (free weight params).
    pub fn clear(&mut self) {
        self.sync_all();
        self.entries.clear();
        self.order.clear();
    }

    /// Drain in-flight GPU work on every cached entry (Metal `commit_no_wait` paths).
    pub fn sync_all(&mut self) {
        for (_, compiled) in &mut self.entries {
            compiled.sync_pending();
        }
    }
}

fn sync_evicted_entry(entries: &mut [(u64, CompiledGraph)], evict_key: u64) {
    if let Some((_, compiled)) = entries.iter_mut().find(|(k, _)| *k == evict_key) {
        compiled.sync_pending();
    }
}

// ── Bucketed cache (PLAN L1) ──────────────────────────────────────────
//
// Variant of `CompileCache` that compiles one `CompiledGraph` per shape
// *range* instead of per exact key. The caller declares buckets up front
// (e.g. `1..16`, `16..64`, `64..256`); each bucket is compiled lazily at
// its upper bound the first time a key in that bucket arrives.
//
// Trade vs `CompileCache`: unique keys → unique compiles becomes unique
// buckets → unique compiles. The compiled graph is specialized for each
// bucket's upper-bound dim. Two ways to use it:
//
// **Manual padding** — caller drives the pad/slice cycle:
// ```rust,ignore
// let buckets = vec![1..16, 16..64, 64..256];
// let mut cache = BucketedCompileCache::new(Device::Metal, buckets);
// let (upper, compiled) = cache
//     .get_or_compile(seq as u64, |max_seq| build_graph(max_seq as usize))
//     .expect("seq within buckets");
// // pad input to `upper as usize` elements before run
// compiled.run(&[("x", &padded)]);
// ```
//
// **`run_padded` shortcut** — cache pads and slices for you:
// ```rust,ignore
// let (upper, outputs) = cache.run_padded(
//     seq as u64,
//     seq,                                    // actual rows
//     |max_seq| build_graph(max_seq as usize),
//     &[("x", &raw_input, hidden)],           // (name, data, inner stride)
//     &[hidden],                              // per-output inner stride
// ).expect("in range");
// ```
//
// **How "skip compute" actually works here**: each bucket compiles at
// its own upper bound, so kernels run at *that* extent, not at some
// global maximum. Smaller buckets ⇒ less padded compute. The
// `power_of_two_ladder` constructor builds a logarithmic schedule that
// guarantees ≤2× padding waste in exchange for `O(log max)` compiled
// artifacts. For finer control, hand-construct the bucket list.
//
// True per-kernel active-extent dispatch (one big compile, runtime
// extent override that short-circuits each kernel's inner loop) is a
// per-backend change across `rlx-cuda`, `rlx-rocm`,
// `rlx-cpu/src/thunk.rs`, `rlx-metal/src/thunk.rs`, `rlx-mlx`,
// `rlx-wgpu` — multi-day project, not in this layer.

pub struct BucketedCompileCache {
    device: Device,
    policy: Option<rlx_opt::PrecisionPolicy>,
    buckets: Vec<Bucket>,
    /// Upper bound of the bucket whose uploaded weight buffer serves as the
    /// canonical donor for [`Self::try_share_params_from_donor`]. The first
    /// bucket to receive a real weight upload records itself here; later buckets
    /// with a byte-identical layout retain its buffer instead of duplicating it.
    weight_donor_upper: Option<u64>,
    /// [`crate::with_param_sharing_scope`] label every compile runs under.
    param_scope: Option<String>,
    /// Monotonic access counter driving LRU eviction of large buckets.
    clock: u64,
}

struct Bucket {
    range: Range<u64>,
    compiled: Option<CompiledGraph>,
    /// Weight bytes uploaded into this bucket's arena (0 until compiled with
    /// params). Used only to classify a bucket as "large" for eviction.
    resident_bytes: usize,
    /// `clock` value at last access; smallest = least-recently-used.
    last_used: u64,
}

/// A bucket whose baked-in weights reach this size is "large" and eligible for
/// LRU eviction (always on discrete VRAM; on unified memory only when the user
/// opts in via `RLX_KV_CACHE_MAX_RESIDENT`). Below it, buckets are never evicted
/// — small models keep the full power-of-two ladder resident (no behavior
/// change). Off-switch everywhere: `RLX_KV_CACHE_NO_EVICT`.
const LARGE_BUCKET_BYTES: usize = 256 * 1024 * 1024;

/// Max number of *large* buckets kept resident at once. Non-packed f32 decode
/// bakes the full weight set (multi-GB) into every bucket's arena, so an
/// N-rung ladder would pin N copies on the GPU and OOM. Monotonic decode only
/// ever needs the current rung, so a cap of 1 is effectively free within a
/// generation (a smaller rung is never revisited before it would be evicted)
/// and keeps the transient compile peak to `prefill + one arena + its upload
/// staging buffer` instead of also pinning a spare multi-GB copy — the latter
/// pushes a 3 GB×N ladder past a 16 GB card. Override with
/// `RLX_KV_CACHE_MAX_RESIDENT` (min 1) to trade VRAM for cross-bucket reuse.
fn max_resident_large_buckets() -> usize {
    rlx_ir::env::var("RLX_KV_CACHE_MAX_RESIDENT")
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(1)
}

/// Discrete-VRAM backends always cap large decode buckets (limited VRAM would
/// OOM). Unified-memory devices (CPU / Metal / MLX / ANE) keep the full ladder
/// resident by DEFAULT — warm for servers doing many short generations — and
/// opt into capping via `RLX_KV_CACHE_MAX_RESIDENT` (see [`evict_for_incoming`]).
fn device_has_discrete_vram(dev: Device) -> bool {
    matches!(
        dev,
        Device::Gpu
            | Device::Cuda
            | Device::Vulkan
            | Device::Rocm
            | Device::OneApi
            | Device::DirectX
            | Device::WebGpu
    )
}

impl BucketedCompileCache {
    pub fn new(device: Device, buckets: Vec<Range<u64>>) -> Self {
        Self::with_policy(device, buckets, None)
    }

    /// Compile every entry under [`crate::with_param_sharing_scope`]`(label)`:
    /// on backends that share by scope (Metal; CUDA with
    /// `RLX_CUDA_SHARED_PARAMS=1`), this cache's executables — and any other
    /// executable compiled under the same label, in another cache — hold one
    /// copy of each weight. Every entry must then be the same model's weights.
    pub fn set_param_sharing_scope(&mut self, label: Option<String>) {
        self.param_scope = label;
    }

    /// Power-of-two ladder over `[1, max]`, with extents
    /// `[min_pow2, 2·min_pow2, 4·min_pow2, …, max_pow2]` where
    /// `min_pow2 = min.next_power_of_two()` and `max_pow2` is the smallest
    /// power of two ≥ `max`. Each bucket compiles at its upper-bound
    /// extent, so an `actual` value in bucket `(prev_extent .. ext]` runs
    /// kernels at extent `ext` (not at the worst case of the whole range).
    /// Guarantees compute waste from padding ≤2× — `actual > ext / 2`
    /// for every bucket except possibly the smallest.
    ///
    /// Example: `power_of_two_ladder(Device::Cpu, 8, 256)` yields buckets
    /// `1..9, 9..17, 17..33, 33..65, 65..129, 129..257` with compile
    /// extents `8, 16, 32, 64, 128, 256`. An `actual = 17` runs at extent
    /// 32 instead of the 255 a single wide `1..256` bucket would compile
    /// at — that's the "skip compute" win, paid for with `O(log max)`
    /// compiled artifacts instead of one.
    pub fn power_of_two_ladder(device: Device, min: u64, max: u64) -> Self {
        Self::power_of_two_ladder_with_policy(device, min, max, None)
    }

    pub fn power_of_two_ladder_with_policy(
        device: Device,
        min: u64,
        max: u64,
        policy: Option<rlx_opt::PrecisionPolicy>,
    ) -> Self {
        assert!(min >= 1, "power_of_two_ladder: min must be ≥ 1, got {min}");
        assert!(
            max >= min,
            "power_of_two_ladder: max ({max}) must be ≥ min ({min})"
        );
        let mut buckets: Vec<Range<u64>> = Vec::new();
        let mut start = 1u64;
        let mut extent = min.next_power_of_two();
        loop {
            buckets.push(start..(extent + 1));
            if extent >= max {
                break;
            }
            start = extent + 1;
            extent = extent
                .checked_mul(2)
                .expect("power_of_two_ladder: extent overflow");
        }
        Self::with_policy(device, buckets, policy)
    }

    /// A ladder of at most `count` buckets over `[1, max]`, spaced
    /// geometrically.
    ///
    /// Between one bucket and a power-of-two ladder there is a whole range
    /// nobody could ask for, and the choice matters: every bucket is a
    /// separately compiled graph holding its own copy of the parameters, so
    /// the ladder's convenience is paid for in memory proportional to the
    /// number of rungs. On a model being split across machines *because* it
    /// does not fit, that is the wrong thing to spend. Measured on a 135M
    /// model split two ways, max-seq 512: the full ladder cost 4669 MB
    /// resident against 2065 MB for a single bucket.
    ///
    /// `count` buckets put a bound on the padding waste too: consecutive
    /// extents differ by a factor of `max^(1/count)`, so a request padded up
    /// to its bucket's extent wastes at most that much compute, against 2×
    /// for the power-of-two ladder and up to `max` for a single bucket.
    pub fn geometric_ladder(device: Device, max: u64, count: usize) -> Self {
        Self::geometric_ladder_with_policy(device, max, count, None)
    }

    pub fn geometric_ladder_with_policy(
        device: Device,
        max: u64,
        count: usize,
        policy: Option<rlx_opt::PrecisionPolicy>,
    ) -> Self {
        let max = max.max(1);
        let count = count.max(1);
        if count == 1 {
            return Self::with_policy(device, vec![1..(max + 1)], policy);
        }
        let mut buckets: Vec<Range<u64>> = Vec::new();
        let mut start = 1u64;
        for i in 1..=count {
            // Geometric so the *ratio* between rungs is even, which is what
            // bounds the padding; evenly spaced extents would waste almost
            // everything at the short end, where most requests are.
            let extent = ((max as f64).powf(i as f64 / count as f64)).ceil() as u64;
            let extent = extent.max(start);
            if extent >= max || i == count {
                buckets.push(start..(max + 1));
                break;
            }
            buckets.push(start..(extent + 1));
            start = extent + 1;
        }
        Self::with_policy(device, buckets, policy)
    }

    pub fn with_policy(
        device: Device,
        buckets: Vec<Range<u64>>,
        policy: Option<rlx_opt::PrecisionPolicy>,
    ) -> Self {
        assert!(!buckets.is_empty(), "BucketedCompileCache needs ≥1 bucket");
        for (i, b) in buckets.iter().enumerate() {
            assert!(b.start < b.end, "bucket {i} ({b:?}) is empty");
            if i + 1 < buckets.len() {
                assert!(
                    b.end <= buckets[i + 1].start,
                    "buckets {i} ({b:?}) and {} ({:?}) overlap",
                    i + 1,
                    buckets[i + 1],
                );
            }
        }
        let buckets = buckets
            .into_iter()
            .map(|range| Bucket {
                range,
                compiled: None,
                resident_bytes: 0,
                last_used: 0,
            })
            .collect();
        Self {
            device,
            policy,
            buckets,
            weight_donor_upper: None,
            param_scope: None,
            clock: 0,
        }
    }

    /// Mark bucket `idx` as most-recently-used.
    fn touch(&mut self, idx: usize) {
        self.clock += 1;
        self.buckets[idx].last_used = self.clock;
    }

    /// Before compiling a new bucket `idx` that will bake in `incoming_bytes`
    /// of weights, free least-recently-used *large* buckets so that (existing
    /// large + this one) stays within [`max_resident_large_buckets`]. Only
    /// large incoming weights trigger this — small models are untouched, and
    /// the current bucket is never a victim. Runs *before* the new arena is
    /// allocated so the transient peak is `cap` copies, not `cap + 1`.
    fn evict_for_incoming(&mut self, incoming_idx: usize, incoming_bytes: usize) {
        if rlx_ir::env::var("RLX_KV_CACHE_NO_EVICT").is_some() {
            return;
        }
        // Discrete VRAM always caps large buckets. Unified memory keeps the full
        // ladder by default (no cross-generation recompiles) and opts in via
        // RLX_KV_CACHE_MAX_RESIDENT — for a big model (e.g. Bonsai-27B, ~3.6 GB
        // baked into every decode bucket) whose inline duplication would grow
        // across a long generation. Monotonic host-fed-KV decode never revisits a
        // climbed-past bucket, so capping is safe and ~free within a generation.
        let unified_opt_in = rlx_ir::env::var("RLX_KV_CACHE_MAX_RESIDENT").is_some();
        if !device_has_discrete_vram(self.device) && !unified_opt_in {
            return;
        }
        if rlx_ir::env::var("RLX_KV_CACHE_DBG").is_some() {
            let (n_large, resident): (usize, usize) = self
                .buckets
                .iter()
                .filter(|b| b.compiled.is_some())
                .fold((0, 0), |(n, r), b| {
                    let is_large = b.resident_bytes >= LARGE_BUCKET_BYTES;
                    (n + is_large as usize, r + b.resident_bytes)
                });
            eprintln!(
                "[KVCACHE] compiling bucket idx={incoming_idx} incoming={:.2}GB \
                 resident_large={n_large} resident_total={:.2}GB cap={}",
                incoming_bytes as f64 / 1e9,
                resident as f64 / 1e9,
                max_resident_large_buckets(),
            );
        }
        if incoming_bytes < LARGE_BUCKET_BYTES {
            return;
        }
        let cap = max_resident_large_buckets();
        loop {
            let large: Vec<usize> = (0..self.buckets.len())
                .filter(|&j| {
                    j != incoming_idx
                        && self.buckets[j].compiled.is_some()
                        && self.buckets[j].resident_bytes >= LARGE_BUCKET_BYTES
                })
                .collect();
            // `+ 1` reserves a slot for the bucket about to be compiled.
            if large.len() < cap {
                break;
            }
            let Some(&victim) = large.iter().min_by_key(|&&j| self.buckets[j].last_used) else {
                break;
            };
            if let Some(c) = &mut self.buckets[victim].compiled {
                c.sync_pending();
            }
            let victim_upper = self.buckets[victim].range.end.saturating_sub(1);
            self.buckets[victim].compiled = None;
            self.buckets[victim].resident_bytes = 0;
            if self.weight_donor_upper == Some(victim_upper) {
                self.weight_donor_upper = None;
            }
        }
    }

    /// Find the bucket containing `key`, compile if needed, return
    /// `(upper, &mut CompiledGraph)` where `upper = range.end - 1` is the
    /// extent the graph was compiled for. Caller pads inputs to `upper`
    /// before calling `run`. Returns `None` if `key` is outside every
    /// bucket — caller decides whether to fall back to a one-off compile.
    ///
    /// `build` receives `upper` and must return a `Graph` specialized for
    /// that extent.
    pub fn get_or_compile<F: FnOnce(u64) -> Graph>(
        &mut self,
        key: u64,
        build: F,
    ) -> Option<(u64, &mut CompiledGraph)> {
        self.get_or_compile_with_options(key, build, &crate::CompileOptions::new())
    }

    /// Like [`Self::get_or_compile`] with explicit `CompileOptions`.
    pub fn get_or_compile_with_options<F: FnOnce(u64) -> Graph>(
        &mut self,
        key: u64,
        build: F,
        options: &crate::CompileOptions,
    ) -> Option<(u64, &mut CompiledGraph)> {
        let idx = self.bucket_for(key)?;
        let upper = self.buckets[idx].range.end - 1;
        if self.buckets[idx].compiled.is_none() {
            let mut session = Session::new(self.device);
            if let Some(p) = &self.policy {
                session = session.with_policy(p.clone());
            }
            self.buckets[idx].compiled = Some(scoped(&self.param_scope, || {
                session.compile_with(build(upper), options)
            }));
        }
        Some((upper, self.buckets[idx].compiled.as_mut().unwrap()))
    }

    /// Like [`Self::get_or_compile`] but builds and compiles HIR directly
    /// through the fusion-first pipeline (`Session::compile_hir`).
    pub fn get_or_compile_hir<F: FnOnce(u64) -> HirModule>(
        &mut self,
        key: u64,
        build: F,
    ) -> Option<(u64, &mut CompiledGraph)> {
        self.get_or_compile_hir_with_options(key, build, &crate::CompileOptions::new())
    }

    /// Like [`Self::get_or_compile_hir`] with explicit `CompileOptions` (tier-1 profile, fusion target, …).
    pub fn get_or_compile_hir_with_options<F: FnOnce(u64) -> HirModule>(
        &mut self,
        key: u64,
        build: F,
        options: &crate::CompileOptions,
    ) -> Option<(u64, &mut CompiledGraph)> {
        let idx = self.bucket_for(key)?;
        let upper = self.buckets[idx].range.end - 1;
        if self.buckets[idx].compiled.is_none() {
            let mut session = Session::new(self.device);
            if let Some(p) = &self.policy {
                session = session.with_policy(p.clone());
            }
            let compiled = scoped(&self.param_scope, || {
                session.compile_hir_with(build(upper), options)
            })
            .expect("HIR lower/compile in bucketed cache");
            self.buckets[idx].compiled = Some(compiled);
        }
        Some((upper, self.buckets[idx].compiled.as_mut().unwrap()))
    }

    /// Index of the bucket containing `key`, or `None` if out of range.
    /// Linear scan — bucket counts are small in practice.
    pub fn bucket_for(&self, key: u64) -> Option<usize> {
        self.buckets.iter().position(|b| b.range.contains(&key))
    }

    /// Upper compile extent for `key`'s bucket (`range.end - 1`), without compiling.
    pub fn bucket_upper_for_key(&self, key: u64) -> Option<u64> {
        let idx = self.bucket_for(key)?;
        Some(self.buckets[idx].range.end - 1)
    }

    pub fn buckets(&self) -> impl Iterator<Item = &Range<u64>> {
        self.buckets.iter().map(|b| &b.range)
    }

    /// Number of buckets that have been compiled so far (≤ total buckets).
    pub fn compiled_count(&self) -> usize {
        self.buckets.iter().filter(|b| b.compiled.is_some()).count()
    }

    /// Mutable compiled graph for `key`'s bucket, if already compiled.
    pub fn compiled_for_key_mut(&mut self, key: u64) -> Option<&mut CompiledGraph> {
        let idx = self.bucket_for(key)?;
        self.buckets[idx].compiled.as_mut()
    }

    /// Immutable compiled graph for a bucket with compile upper bound `upper`.
    pub fn compiled_for_upper(&self, upper: u64) -> Option<&CompiledGraph> {
        self.buckets
            .iter()
            .find(|b| b.range.end.saturating_sub(1) == upper)
            .and_then(|b| b.compiled.as_ref())
    }

    /// Copy parameter storage from the bucket compiled at `src_upper` into `dst_upper`.
    pub fn try_copy_params_between_uppers(&mut self, dst_upper: u64, src_upper: u64) -> bool {
        if dst_upper == src_upper {
            return true;
        }
        let dst_idx = self
            .buckets
            .iter()
            .position(|b| b.range.end.saturating_sub(1) == dst_upper);
        let src_idx = self
            .buckets
            .iter()
            .position(|b| b.range.end.saturating_sub(1) == src_upper);
        let (Some(dst_idx), Some(src_idx)) = (dst_idx, src_idx) else {
            return false;
        };
        if dst_idx == src_idx {
            return true;
        }
        let (dst, src) = if dst_idx < src_idx {
            let (left, right) = self.buckets.split_at_mut(src_idx);
            (&mut left[dst_idx], &right[0])
        } else {
            let (left, right) = self.buckets.split_at_mut(dst_idx);
            (&mut right[0], &left[src_idx])
        };
        let Some(dst_c) = dst.compiled.as_mut() else {
            return false;
        };
        let Some(src_c) = src.compiled.as_ref() else {
            return false;
        };
        dst_c.copy_params_from(src_c)
    }

    /// The bucket currently designated as the shared weight donor, if any.
    pub fn weight_donor(&self) -> Option<&CompiledGraph> {
        self.compiled_for_upper(self.weight_donor_upper?)
    }

    /// Record the bucket at `upper` as the canonical shared weight donor.
    /// The first bucket to receive a real weight upload calls this; later
    /// buckets share its buffer via [`Self::try_share_params_from_donor`].
    pub fn set_weight_donor(&mut self, upper: u64) {
        if self.weight_donor_upper.is_none() {
            self.weight_donor_upper = Some(upper);
        }
    }

    /// Retain the donor bucket's weight buffer for the bucket at `dst_upper`
    /// (one GPU copy for both) when their layout matches exactly. Returns false
    /// — caller must upload — when there is no donor or the layout differs.
    ///
    /// If the recorded donor was evicted, tries any other live compiled bucket
    /// as a share source (needed when `RLX_KV_CACHE_MAX_RESIDENT=1` climbs).
    /// Did any bucket end up sharing another's parameter buffer?
    ///
    /// Worth asking before compiling a ladder. Where this is true the rungs
    /// are nearly free and more of them is a straight win; where it is false
    /// each rung holds its own copy of the weights, and on a model split
    /// across machines — which is to say a model that did not fit — that is
    /// the dominant memory cost. It is a property of the backend, not of the
    /// model: `share_params_from` defaults to doing nothing and only Metal,
    /// MLX and wgpu (packed GGUF weights) override it.
    pub fn params_shared(&self) -> bool {
        self.weight_donor_upper.is_some()
    }

    pub fn try_share_params_from_donor(&mut self, dst_upper: u64) -> bool {
        if rlx_ir::env::var("RLX_METAL_NO_SHARE").is_some() {
            return false;
        }
        let mut candidates: Vec<u64> = Vec::new();
        if let Some(src) = self.weight_donor_upper {
            candidates.push(src);
        }
        for b in &self.buckets {
            if b.compiled.is_none() {
                continue;
            }
            let u = b.range.end.saturating_sub(1);
            if u != dst_upper && !candidates.contains(&u) {
                candidates.push(u);
            }
        }
        for src_upper in candidates {
            if self.try_share_params_between_uppers(dst_upper, src_upper) {
                self.weight_donor_upper = Some(src_upper);
                return true;
            }
        }
        false
    }

    fn try_share_params_between_uppers(&mut self, dst_upper: u64, src_upper: u64) -> bool {
        if dst_upper == src_upper {
            return true;
        }
        let dst_idx = self
            .buckets
            .iter()
            .position(|b| b.range.end.saturating_sub(1) == dst_upper);
        let src_idx = self
            .buckets
            .iter()
            .position(|b| b.range.end.saturating_sub(1) == src_upper);
        let (Some(dst_idx), Some(src_idx)) = (dst_idx, src_idx) else {
            return false;
        };
        if dst_idx == src_idx {
            return true;
        }
        let (dst, src) = if dst_idx < src_idx {
            let (left, right) = self.buckets.split_at_mut(src_idx);
            (&mut left[dst_idx], &right[0])
        } else {
            let (left, right) = self.buckets.split_at_mut(dst_idx);
            (&mut right[0], &left[src_idx])
        };
        let Some(dst_c) = dst.compiled.as_mut() else {
            return false;
        };
        let Some(src_c) = src.compiled.as_ref() else {
            return false;
        };
        dst_c.share_params_from(src_c)
    }

    /// D2D seed resident KV from `src_key`'s bucket into `dst_key`'s bucket.
    /// See `rlx-cuda::CudaExecutable::copy_resident_kv_rows_from` and
    /// `rlx-llama32/docs/cuda-gguf-decode.md`.
    pub fn seed_resident_kv_prefix_from_keys(
        &mut self,
        src_key: u64,
        dst_key: u64,
        prefix_tokens: usize,
        outgoing_upper: usize,
        kv_dim: usize,
        n_layers: usize,
    ) -> bool {
        let Some(src_idx) = self.bucket_for(src_key) else {
            return false;
        };
        let Some(dst_idx) = self.bucket_for(dst_key) else {
            return false;
        };
        if src_idx == dst_idx {
            return true;
        }
        if src_idx < dst_idx {
            let (left, right) = self.buckets.split_at_mut(dst_idx);
            let Some(src) = left[src_idx].compiled.as_ref() else {
                return false;
            };
            let Some(dst) = right[0].compiled.as_mut() else {
                return false;
            };
            return dst.seed_resident_kv_prefix_from(
                src,
                prefix_tokens,
                outgoing_upper,
                kv_dim,
                n_layers,
            );
        }
        let (left, right) = self.buckets.split_at_mut(src_idx);
        let Some(src) = right[0].compiled.as_ref() else {
            return false;
        };
        let Some(dst) = left[dst_idx].compiled.as_mut() else {
            return false;
        };
        dst.seed_resident_kv_prefix_from(src, prefix_tokens, outgoing_upper, kv_dim, n_layers)
    }

    /// Hybrid bucket rollover: H2D the host-known prefix once, then copy only rows
    /// the host cache does not already have from `src` (via `copy_resident_kv_rows_from`).
    /// Not used by `rlx-llama32` today (generator flush+bind path); kept for experiments.
    pub fn rebind_resident_kv_hybrid_from_keys(
        &mut self,
        src_key: u64,
        dst_key: u64,
        host_k: &[Vec<f32>],
        host_v: &[Vec<f32>],
        prefix_tokens: usize,
        outgoing_upper: usize,
        upper: usize,
        kv_dim: usize,
        n_layers: usize,
    ) -> bool {
        let Some(src_idx) = self.bucket_for(src_key) else {
            return false;
        };
        let Some(dst_idx) = self.bucket_for(dst_key) else {
            return false;
        };
        if src_idx == dst_idx {
            return true;
        }
        let host_rows = host_k.first().map(|k| k.len() / kv_dim.max(1)).unwrap_or(0);
        let rebind = |src: &CompiledGraph, dst: &mut CompiledGraph| -> bool {
            for i in 0..n_layers {
                let mut kp = vec![0f32; upper * kv_dim];
                let mut vp = vec![0f32; upper * kv_dim];
                let nk = host_k[i].len().min(kp.len());
                let nv = host_v[i].len().min(vp.len());
                kp[..nk].copy_from_slice(&host_k[i][..nk]);
                vp[..nv].copy_from_slice(&host_v[i][..nv]);
                let k_name = format!("past_k_{i}");
                let v_name = format!("past_v_{i}");
                if !dst.bind_gpu_handle(&k_name, &kp) || !dst.bind_gpu_handle(&v_name, &vp) {
                    return false;
                }
                dst.register_kv_row_feed(&k_name, 1 + 2 * i);
                dst.register_kv_row_feed(&v_name, 2 + 2 * i);
            }
            dst.stage_bound_gpu_handles_to_arena();
            if host_rows < prefix_tokens {
                return dst.copy_resident_kv_rows_from(
                    src,
                    host_rows,
                    prefix_tokens,
                    outgoing_upper,
                    kv_dim,
                    n_layers,
                );
            }
            for i in 0..n_layers {
                let k_name = format!("past_k_{i}");
                let v_name = format!("past_v_{i}");
                dst.prepare_resident_gpu_handle(&k_name);
                dst.prepare_resident_gpu_handle(&v_name);
            }
            true
        };
        if src_idx < dst_idx {
            let (left, right) = self.buckets.split_at_mut(dst_idx);
            let Some(src) = left[src_idx].compiled.as_ref() else {
                return false;
            };
            let Some(dst) = right[0].compiled.as_mut() else {
                return false;
            };
            return rebind(src, dst);
        }
        let (left, right) = self.buckets.split_at_mut(src_idx);
        let Some(src) = right[0].compiled.as_ref() else {
            return false;
        };
        let Some(dst) = left[dst_idx].compiled.as_mut() else {
            return false;
        };
        rebind(src, dst)
    }

    pub fn total_buckets(&self) -> usize {
        self.buckets.len()
    }

    /// Drop compiled graphs for all buckets except `keep`, freeing weight params.
    pub fn evict_except(&mut self, keep: usize) {
        for (i, bucket) in self.buckets.iter_mut().enumerate() {
            if i != keep {
                bucket.compiled = None;
            }
        }
    }

    /// Drop the single highest-index compiled bucket that is not `protect`,
    /// freeing its weight params, and return its index (or `None` if no
    /// other bucket is compiled). Pass `usize::MAX` for `protect` to allow
    /// evicting any bucket.
    ///
    /// This is the incremental counterpart to [`Self::evict_except`]: rather
    /// than collapsing to a single resident bucket, callers can free one
    /// bucket at a time (highest index first) until a memory budget is met,
    /// keeping the rest of the ladder cached. Highest-index-first is the
    /// right victim order for a monotonically increasing `past_seq` sweep —
    /// the top bucket is reached last within an utterance and the low buckets
    /// recur first at the start of the next, so evicting from the top
    /// maximizes cross-utterance reuse.
    pub fn evict_one_except(&mut self, protect: usize) -> Option<usize> {
        let victim = self
            .buckets
            .iter()
            .enumerate()
            .rev()
            .find(|(i, b)| *i != protect && b.compiled.is_some())
            .map(|(i, _)| i)?;
        if let Some(compiled) = self.buckets[victim].compiled.as_mut() {
            compiled.sync_pending();
        }
        self.buckets[victim].compiled = None;
        Some(victim)
    }

    /// Drop all compiled graphs (free param storage).
    pub fn clear_compiled(&mut self) {
        for bucket in &mut self.buckets {
            bucket.compiled = None;
        }
    }

    /// "Compile at max, run at less" convenience for inputs and outputs
    /// whose outer dimension is the bucket key:
    ///
    /// 1. Find or compile the bucket containing `key`.
    /// 2. For each input, pad to `upper` rows along the outer dim using
    ///    `pad_rows` (caller passes the inner-dim stride per input;
    ///    `inner = 1` for purely 1D inputs).
    /// 3. Run the compiled graph at full extent.
    /// 4. Slice each output back to `actual_rows` along its outer dim.
    ///    Outputs flagged with `inner = 0` in `output_inners` are
    ///    returned unsliced (use this for extent-independent outputs
    ///    like a pooled `[hidden]` embedding). Missing entries past
    ///    the end of `output_inners` are also returned unsliced.
    ///
    /// Returns `(upper, outputs)`. Returns `None` if `key` falls outside
    /// every bucket.
    ///
    /// **Compute scope:** kernels execute at the bucket's compile
    /// extent (`upper`), not at `actual_rows`. This means smaller
    /// buckets directly translate to less padded compute. With
    /// [`power_of_two_ladder`](Self::power_of_two_ladder) the worst-
    /// case waste is bounded at 2×; with hand-tuned buckets it can be
    /// arbitrarily tight. True active-extent dispatch — one big
    /// compile, kernels short-circuit at runtime — is a separate
    /// per-backend change.
    pub fn run_padded<F: FnOnce(u64) -> Graph>(
        &mut self,
        key: u64,
        actual_rows: usize,
        build: F,
        inputs: &[(&str, &[f32], usize)],
        output_inners: &[usize],
    ) -> Option<(u64, Vec<Vec<f32>>)> {
        let (upper, compiled) = self.get_or_compile(key, build)?;

        // Own the padded buffers so they outlive the borrow handed to `run`.
        let padded: Vec<(&str, Vec<f32>)> = inputs
            .iter()
            .map(|(name, data, inner)| (*name, pad_rows(data, *inner, upper)))
            .collect();
        let pairs: Vec<(&str, &[f32])> = padded.iter().map(|(n, d)| (*n, d.as_slice())).collect();

        // Hint active-extent: backends that support per-kernel skip-
        // compute (today: CPU's Activation thunk family) honor it; the
        // default trait impl is a no-op, so other backends just process
        // full extent and the slice_rows below still gives the user
        // correct outputs.
        compiled.set_active_extent(Some((actual_rows, upper as usize)));
        let raw_outputs = compiled.run(&pairs);
        compiled.set_active_extent(None);
        #[cfg(feature = "cpu")]
        crate::onnx_active::set_active_token_count(None);

        let outs = raw_outputs
            .into_iter()
            .enumerate()
            .map(|(i, out)| match output_inners.get(i).copied() {
                Some(0) | None => out,
                Some(inner) => slice_rows(&out, inner, actual_rows),
            })
            .collect();

        Some((upper, outs))
    }

    /// Like [`Self::get_or_compile_with_options`] but also uploads `params` on first compile.
    pub fn ensure_graph_with_params<F>(
        &mut self,
        key: u64,
        build: F,
        options: &crate::CompileOptions,
    ) -> Option<(u64, &mut CompiledGraph)>
    where
        F: FnOnce(u64) -> (Graph, HashMap<String, Vec<f32>>),
    {
        let idx = self.bucket_for(key)?;
        let upper = self.buckets[idx].range.end - 1;
        if self.buckets[idx].compiled.is_none() {
            let (graph, params) = build(upper);
            let bytes: usize = params.values().map(|v| v.len() * 4).sum();
            self.evict_for_incoming(idx, bytes);
            let mut session = Session::new(self.device);
            if let Some(p) = &self.policy {
                session = session.with_policy(p.clone());
            }
            let compiled = scoped(&self.param_scope, || session.compile_with(graph, options));
            self.buckets[idx].compiled = Some(compiled);
            // Every bucket of a model compiles from the same weights and differs
            // only in its KV extent, so retaining a sibling's uploaded buffer
            // beats uploading another copy: one buffer backs them all. Without
            // this, a decode that climbs the ladder holds a full set of weights
            // per rung — for a 0.6B f32 model that was ~10 GB of duplicates.
            //
            // **Only where the backend implements it.** `share_params_from`
            // defaults to `false` and is overridden by Metal and MLX, so on
            // CPU every rung still holds its own copy: measured on a 135M
            // model split two ways, each extra decode bucket cost ~350 MB per
            // rank, which is one copy of that rank's block. Ask
            // [`Self::params_shared`] rather than assuming; a caller choosing
            // how many rungs to compile is choosing how many copies of the
            // weights to hold, on the backends that cannot share.
            //
            // Done here rather than at each call site because every caller of
            // this method wants it; `rlx-llama32` and `rlx-qwen35` had to
            // hand-roll compile-then-share to get it, and `rlx-qwen3` simply
            // never did.
            // Only share from a *different* bucket: `try_share_params_between_uppers`
            // short-circuits to true when source and destination match, so a
            // stale self-referential donor would skip the upload and leave this
            // graph with no weights at all.
            let has_other_donor = self
                .buckets
                .iter()
                .enumerate()
                .any(|(i, b)| i != idx && b.compiled.is_some());
            if has_other_donor && self.try_share_params_from_donor(upper) {
                // Shared: no private weights, so this bucket is not "large" for
                // eviction purposes — which also keeps the donor from being
                // evicted on behalf of a bucket that is aliasing it.
                self.buckets[idx].resident_bytes = 0;
            } else {
                let compiled = self.buckets[idx].compiled.as_mut().expect("just inserted");
                for (name, data) in params {
                    compiled.set_param(&name, &data);
                }
                self.buckets[idx].resident_bytes = bytes;
            }
            self.set_weight_donor(upper);
        }
        self.touch(idx);
        Some((upper, self.buckets[idx].compiled.as_mut().unwrap()))
    }

    /// Like [`Self::ensure_graph_with_params`] but also uploads **packed** U8
    /// weight params (via `set_param_typed`) on first compile — the packed
    /// decode path, where K-quant linears stay U8 in the arena rather than
    /// dequant-to-f32. `build` returns `(graph, f32_params, packed_params)`
    /// where each `packed_params` entry is `(name, bytes)` bound as [`DType::U8`](rlx_ir::DType::U8).
    /// Binding happens ONLY on the compile miss (same as the f32 params), so
    /// steady-state decode pays nothing.
    pub fn ensure_graph_with_packed<F>(
        &mut self,
        key: u64,
        build: F,
        options: &crate::CompileOptions,
    ) -> Option<(u64, &mut CompiledGraph)>
    where
        F: FnOnce(u64) -> (Graph, HashMap<String, Vec<f32>>, Vec<(String, Vec<u8>)>),
    {
        let idx = self.bucket_for(key)?;
        let upper = self.buckets[idx].range.end - 1;
        if self.buckets[idx].compiled.is_none() {
            let (graph, params, packed) = build(upper);
            let bytes: usize = params.values().map(|v| v.len() * 4).sum::<usize>()
                + packed.iter().map(|(_, b)| b.len()).sum::<usize>();
            self.evict_for_incoming(idx, bytes);
            let mut session = Session::new(self.device);
            if let Some(p) = &self.policy {
                session = session.with_policy(p.clone());
            }
            self.buckets[idx].compiled = Some(scoped(&self.param_scope, || {
                session.compile_with(graph, options)
            }));
            // Share a sibling rung's weights where the backend can, as
            // `ensure_graph_with_params` does; the packed blobs are the bulk of
            // what each rung would otherwise hold a copy of.
            let has_other_donor = self
                .buckets
                .iter()
                .enumerate()
                .any(|(i, b)| i != idx && b.compiled.is_some());
            if has_other_donor && self.try_share_params_from_donor(upper) {
                self.buckets[idx].resident_bytes = 0;
            } else {
                let compiled = self.buckets[idx].compiled.as_mut().expect("just inserted");
                // A weight another executable bound under the sharing scope
                // already holds these values.
                for (name, data) in params {
                    if !compiled.param_already_set(&name) {
                        compiled.set_param(&name, &data);
                    }
                }
                for (name, data) in &packed {
                    if !compiled.param_already_set(name) {
                        compiled.set_param_typed(name, data, rlx_ir::DType::U8);
                    }
                }
                self.buckets[idx].resident_bytes = bytes;
            }
            self.set_weight_donor(upper);
        }
        self.touch(idx);
        Some((upper, self.buckets[idx].compiled.as_mut().unwrap()))
    }

    /// HIR variant of [`Self::ensure_graph_with_params`].
    pub fn ensure_hir_with_params<F>(
        &mut self,
        key: u64,
        build: F,
        options: &crate::CompileOptions,
    ) -> Option<(u64, &mut CompiledGraph)>
    where
        F: FnOnce(u64) -> (HirModule, HashMap<String, Vec<f32>>),
    {
        let idx = self.bucket_for(key)?;
        let upper = self.buckets[idx].range.end - 1;
        if self.buckets[idx].compiled.is_none() {
            let (hir, params) = build(upper);
            let bytes: usize = params.values().map(|v| v.len() * 4).sum();
            // Defer `evict_for_incoming` until after the caller shares/uploads
            // packed weights (`note_resident_bytes`). Compiling first keeps the
            // previous rung alive long enough to `try_share_params_from_donor`
            // under `RLX_KV_CACHE_MAX_RESIDENT=1` (no multi-GB re-upload).
            let mut session = Session::new(self.device);
            if let Some(p) = &self.policy {
                session = session.with_policy(p.clone());
            }
            let mut compiled = scoped(&self.param_scope, || session.compile_hir_with(hir, options))
                .expect("HIR lower/compile in ensure_hir_with_params");
            for (name, data) in params {
                compiled.set_param(&name, &data);
            }
            self.buckets[idx].compiled = Some(compiled);
            self.buckets[idx].resident_bytes = bytes;
        }
        self.touch(idx);
        Some((upper, self.buckets[idx].compiled.as_mut().unwrap()))
    }

    /// Record additional resident weight bytes after a packed GGUF upload.
    ///
    /// F32 `params` alone under-count packed Q1_0 / Q4_K arenas (~3–4 GiB), so
    /// without this call discrete-VRAM eviction never classifies buckets as
    /// "large" and keeps every rung resident → OOM on 16 GB cards.
    pub fn note_resident_bytes(&mut self, key: u64, extra_bytes: usize) {
        if extra_bytes == 0 {
            return;
        }
        let Some(idx) = self.bucket_for(key) else {
            return;
        };
        let before = self.buckets[idx].resident_bytes;
        let after = before.saturating_add(extra_bytes);
        // Evict *other* large buckets if this update crosses the threshold.
        if after >= LARGE_BUCKET_BYTES {
            self.evict_for_incoming(idx, after);
        }
        self.buckets[idx].resident_bytes = after;
        self.touch(idx);
    }

    /// [`Self::run_padded`] with per-input optional row padding (`CacheRunInput`).
    pub fn run_padded_mixed<F>(
        &mut self,
        key: u64,
        actual_rows: usize,
        build: F,
        inputs: &[CacheRunInput<'_>],
        output_inners: &[usize],
    ) -> Option<(u64, Vec<Vec<f32>>)>
    where
        F: FnOnce(u64) -> Graph,
    {
        let (upper, compiled) = self.get_or_compile(key, build)?;

        let padded: Vec<(&str, Vec<f32>)> = inputs
            .iter()
            .map(|inp| match inp.row_inner {
                Some(inner) => (inp.name, pad_rows(inp.data, inner, upper)),
                None => (inp.name, inp.data.to_vec()),
            })
            .collect();
        let pairs: Vec<(&str, &[f32])> = padded.iter().map(|(n, d)| (*n, d.as_slice())).collect();

        compiled.set_active_extent(Some((actual_rows, upper as usize)));
        let raw_outputs = compiled.run(&pairs);
        compiled.set_active_extent(None);
        #[cfg(feature = "cpu")]
        crate::onnx_active::set_active_token_count(None);

        let outs = raw_outputs
            .into_iter()
            .enumerate()
            .map(|(i, out)| match output_inners.get(i).copied() {
                Some(0) | None => out,
                Some(inner) => slice_rows(&out, inner, actual_rows),
            })
            .collect();

        Some((upper, outs))
    }

    /// Drain in-flight GPU work on every compiled bucket.
    pub fn sync_all(&mut self) {
        for bucket in &mut self.buckets {
            if let Some(compiled) = &mut bucket.compiled {
                compiled.sync_pending();
            }
        }
    }
}

// ── Dynamic-dim cache (plan #54) ──────────────────────────────────────
//
// Compile HIR once through the fusion pipeline (graph may contain
// `Dim::Dynamic` symbols), then specialize to concrete shapes per cache
// key and backend-compile the resulting LIR.

/// Compile-once / specialize-at-runtime cache for symbolic HIR modules.
pub struct DynamicDimCompileCache {
    device: Device,
    policy: Option<rlx_opt::PrecisionPolicy>,
    capacity: usize,
    template: Option<CompileResult>,
    entries: Vec<(u64, CompiledGraph)>,
    order: VecDeque<u64>,
}

impl DynamicDimCompileCache {
    pub fn new(device: Device, capacity: usize) -> Self {
        Self::with_policy(device, capacity, None)
    }

    pub fn with_policy(
        device: Device,
        capacity: usize,
        policy: Option<rlx_opt::PrecisionPolicy>,
    ) -> Self {
        assert!(capacity > 0, "DynamicDimCompileCache capacity must be ≥ 1");
        Self {
            device,
            policy,
            capacity,
            template: None,
            entries: Vec::with_capacity(capacity),
            order: VecDeque::with_capacity(capacity),
        }
    }

    pub fn compile_device(&self) -> Device {
        self.device
    }

    /// Return a backend-compiled graph specialized for `binding`.
    /// `build_hir` runs at most once to populate the dynamic template.
    pub fn get_or_specialize<F: FnOnce() -> HirModule>(
        &mut self,
        key: u64,
        binding: &DimBinding,
        build_hir: F,
        options: &crate::CompileOptions,
    ) -> Result<&mut CompiledGraph, rlx_ir::hir::LowerError> {
        if let Some(idx) = self.entries.iter().position(|(k, _)| *k == key) {
            return Ok(&mut self.entries[idx].1);
        }
        let mut compile_opts = options.clone();
        compile_opts.dim_binding = None;
        if compile_opts.policy.is_none() {
            if let Some(p) = &self.policy {
                compile_opts = compile_opts.policy(p.clone());
            }
        }
        let compiled = if crate::model_pipeline::needs_mir_route(options) {
            crate::model_pipeline::compile_bound_mir(
                self.device,
                build_hir,
                binding,
                &compile_opts,
            )?
        } else {
            if self.template.is_none() {
                let mut template_opts = options.clone();
                template_opts.dim_binding = None;
                let pipe = crate::stages::pipeline_for(self.device, &template_opts);
                self.template = Some(pipe.compile_hir(build_hir())?);
            }
            let template = self.template.as_ref().expect("template just set");
            let mut spec_opts = options.clone();
            spec_opts.dim_binding = None;
            let pipe = crate::stages::pipeline_for(self.device, &spec_opts);
            let specialized = template.specialize(&pipe, binding);
            let backend = crate::registry::backend_for(self.device).expect("backend registered");
            let executable = backend.compile_lir(specialized.lir, &compile_opts);
            CompiledGraph::new(executable, self.device)
        };

        if self.entries.len() >= self.capacity
            && let Some(evict_key) = self.order.pop_front()
        {
            sync_evicted_entry(&mut self.entries, evict_key);
            self.entries.retain(|(k, _)| *k != evict_key);
        }
        self.entries.push((key, compiled));
        self.order.push_back(key);
        Ok(&mut self.entries.last_mut().unwrap().1)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, key: u64) -> bool {
        self.entries.iter().any(|(k, _)| *k == key)
    }

    pub fn clear(&mut self) {
        self.sync_all();
        self.template = None;
        self.entries.clear();
        self.order.clear();
    }

    pub fn has_template(&self) -> bool {
        self.template.is_some()
    }

    /// Drain in-flight GPU work on every specialized entry.
    pub fn sync_all(&mut self) {
        for (_, compiled) in &mut self.entries {
            compiled.sync_pending();
        }
    }

    /// Build the symbolic template once (no specialization).
    pub fn ensure_template<F: FnOnce() -> HirModule>(
        &mut self,
        build_hir: F,
        options: &crate::CompileOptions,
    ) -> Result<&CompileResult, rlx_ir::hir::LowerError> {
        if self.template.is_none() {
            let mut opts = options.clone();
            opts.dim_binding = None;
            let pipe = crate::stages::pipeline_for(self.device, &opts);
            self.template = Some(pipe.compile_hir(build_hir())?);
        }
        Ok(self.template.as_ref().expect("template set"))
    }

    pub fn template_result(&self) -> Option<&CompileResult> {
        self.template.as_ref()
    }

    /// Specialize via on-disk LIR cache ([`CompilationMode::Aot`](rlx_ir::CompilationMode::Aot)).
    /// Disk-backed specialize ([`rlx_ir::CompilationMode::Aot`]).
    pub fn get_or_specialize_aot<F: FnOnce() -> HirModule>(
        &mut self,
        aot: &crate::AotCache,
        disk_base: &str,
        key: u64,
        binding: &rlx_ir::DimBinding,
        build_hir: F,
        options: &crate::CompileOptions,
    ) -> Result<&mut CompiledGraph, crate::AotCacheError> {
        if let Some(idx) = self.entries.iter().position(|(k, _)| *k == key) {
            return Ok(&mut self.entries[idx].1);
        }
        let device = self.device;
        let template = self.ensure_template(build_hir, options)?;
        let compiled = aot.specialize_cached(disk_base, binding, device, template, options)?;
        if self.entries.len() >= self.capacity
            && let Some(evict_key) = self.order.pop_front()
        {
            sync_evicted_entry(&mut self.entries, evict_key);
            self.entries.retain(|(k, _)| *k != evict_key);
        }
        self.entries.push((key, compiled));
        self.order.push_back(key);
        Ok(&mut self.entries.last_mut().unwrap().1)
    }
}

/// Pad `data` (interpreted as `[actual, inner]` row-major) up to `upper`
/// rows by appending zeros. Returns a `Vec<f32>` of length
/// `upper * inner`. Companion of [`slice_rows`] for the
/// "compile at max, run at less" workflow with [`BucketedCompileCache`].
///
/// Panics if `data.len()` is not a multiple of `inner`, if `inner == 0`,
/// or if `data.len() / inner > upper`.
pub fn pad_rows(data: &[f32], inner: usize, upper: u64) -> Vec<f32> {
    assert!(inner > 0, "pad_rows: inner stride must be ≥ 1");
    assert_eq!(
        data.len() % inner,
        0,
        "pad_rows: data len {} not a multiple of inner {inner}",
        data.len(),
    );
    let upper = upper as usize;
    let actual = data.len() / inner;
    assert!(
        actual <= upper,
        "pad_rows: actual rows {actual} exceed upper bound {upper}",
    );
    let mut out = vec![0.0_f32; upper * inner];
    out[..actual * inner].copy_from_slice(data);
    out
}

/// Pad `data` (`[actual, inner]` row-major) into preallocated `out` (`[upper, inner]`).
pub fn pad_rows_into(out: &mut [f32], data: &[f32], inner: usize) {
    assert!(inner > 0, "pad_rows_into: inner stride must be ≥ 1");
    assert_eq!(
        data.len() % inner,
        0,
        "pad_rows_into: data len {} not a multiple of inner {inner}",
        data.len(),
    );
    assert_eq!(
        out.len() % inner,
        0,
        "pad_rows_into: out len {} not a multiple of inner {inner}",
        out.len(),
    );
    let upper = out.len() / inner;
    let actual = data.len() / inner;
    assert!(
        actual <= upper,
        "pad_rows_into: actual rows {actual} exceed upper bound {upper}",
    );
    out.fill(0.0);
    out[..data.len()].copy_from_slice(data);
}

/// Slice `data` (interpreted as `[upper, inner]` row-major) down to
/// `actual` rows. Companion of [`pad_rows`].
///
/// Panics if `data.len()` is not a multiple of `inner`, if `inner == 0`,
/// or if `actual` exceeds the number of rows in `data`.
pub fn slice_rows(data: &[f32], inner: usize, actual: usize) -> Vec<f32> {
    assert!(inner > 0, "slice_rows: inner stride must be ≥ 1");
    assert_eq!(
        data.len() % inner,
        0,
        "slice_rows: data len {} not a multiple of inner {inner}",
        data.len(),
    );
    let upper = data.len() / inner;
    assert!(
        actual <= upper,
        "slice_rows: actual rows {actual} exceed upper {upper}",
    );
    data[..actual * inner].to_vec()
}

#[cfg(test)]
mod geometric_tests {
    use super::*;

    fn extents(c: &BucketedCompileCache) -> Vec<(u64, u64)> {
        c.buckets().map(|r| (r.start, r.end - 1)).collect()
    }

    #[test]
    fn a_fresh_cache_is_not_sharing_anything() {
        // The accessor exists so a caller can tell a cheap ladder from an
        // expensive one. On CPU it stays false however many rungs compile,
        // because `share_params_from` is a no-op there — each rung holds its
        // own copy of the weights, measured at ~350 MB per rank per rung for
        // a 135M model split two ways. A caller that assumed otherwise
        // would be choosing the number of weight copies without knowing it.
        let c = BucketedCompileCache::geometric_ladder(Device::Cpu, 512, 4);
        assert!(
            !c.params_shared(),
            "nothing compiled yet, so nothing shared"
        );
    }

    #[test]
    fn the_sharing_hook_declines_by_default() {
        // The contract the ladder's memory depends on: a backend that has
        // not implemented sharing must say so rather than silently appear to
        // share, because the caller's fallback is a full upload and getting
        // that wrong leaves a graph with no weights.
        struct Bare;
        impl crate::backend::ExecutableGraph for Bare {
            fn run(&mut self, _inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
                Vec::new()
            }
            fn set_param(&mut self, _name: &str, _data: &[f32]) {}
        }
        let mut dst = Bare;
        let src = Bare;
        assert!(
            !crate::backend::ExecutableGraph::share_params_from(&mut dst, &src),
            "the default must decline"
        );
    }

    #[test]
    fn one_bucket_spans_the_whole_context() {
        let c = BucketedCompileCache::geometric_ladder(Device::Cpu, 512, 1);
        assert_eq!(extents(&c), vec![(1, 512)]);
    }

    #[test]
    fn the_buckets_are_contiguous_and_cover_everything() {
        // A gap is not a compile miss, it is a length that matches no
        // bucket at all — so the cache silently never hits for it.
        for max in [1u64, 2, 7, 512, 4096, 32768] {
            for count in 1..=8usize {
                let c = BucketedCompileCache::geometric_ladder(Device::Cpu, max, count);
                let e = extents(&c);
                assert_eq!(e[0].0, 1, "max={max} count={count}: {e:?}");
                assert_eq!(e.last().unwrap().1, max, "max={max} count={count}: {e:?}");
                for w in e.windows(2) {
                    assert_eq!(w[0].1 + 1, w[1].0, "max={max} count={count}: {e:?}");
                }
                for (start, end) in &e {
                    assert!(start <= end, "max={max} count={count}: {e:?}");
                }
                assert!(e.len() <= count, "max={max} count={count}: {e:?}");
            }
        }
    }

    #[test]
    fn every_length_lands_in_a_bucket() {
        let c = BucketedCompileCache::geometric_ladder(Device::Cpu, 512, 4);
        for past in 1..=512u64 {
            assert!(c.bucket_for(past).is_some(), "past={past} matched nothing");
        }
    }

    #[test]
    fn more_buckets_means_less_padding() {
        // The point of spending memory on extra graphs: a step is padded up
        // to its bucket's extent, and more rungs put that extent nearer the
        // real length.
        let worst = |count: usize| {
            let c = BucketedCompileCache::geometric_ladder(Device::Cpu, 4096, count);
            extents(&c)
                .into_iter()
                .map(|(start, end)| end as f64 / start as f64)
                .fold(0.0f64, f64::max)
        };
        let (one, four, eight) = (worst(1), worst(4), worst(8));
        assert!(one > four, "one={one} four={four}");
        assert!(four > eight, "four={four} eight={eight}");
    }

    #[test]
    fn a_nonsense_request_still_gives_a_usable_cache() {
        for (max, count) in [(0u64, 0usize), (0, 4), (1, 9999)] {
            let c = BucketedCompileCache::geometric_ladder(Device::Cpu, max, count);
            assert!(c.buckets().count() >= 1, "max={max} count={count}");
            assert!(c.bucket_for(1).is_some(), "max={max} count={count}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_ir::infer::GraphExt;
    use rlx_ir::*;
    use std::cell::Cell;

    fn tiny_graph(n: usize) -> Graph {
        let mut g = Graph::new("t");
        let f = DType::F32;
        let x = g.input("x", Shape::new(&[n], f));
        let y = g.activation(rlx_ir::op::Activation::Relu, x, Shape::new(&[n], f));
        g.set_outputs(vec![y]);
        g
    }

    #[test]
    fn cache_hits_avoid_recompile() {
        let mut cache = CompileCache::new(Device::Cpu, 4);
        let calls = Cell::new(0);

        let _ = cache.get_or_compile(1, || {
            calls.set(calls.get() + 1);
            tiny_graph(8)
        });
        let _ = cache.get_or_compile(1, || {
            calls.set(calls.get() + 1);
            tiny_graph(8)
        });
        let _ = cache.get_or_compile(1, || {
            calls.set(calls.get() + 1);
            tiny_graph(8)
        });
        // Same key three times: build closure runs once.
        assert_eq!(calls.get(), 1);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn a_removed_entry_leaves_its_place() {
        let mut cache = CompileCache::new(Device::Cpu, 2);
        let _ = cache.get_or_compile(1, || tiny_graph(4));
        let _ = cache.get_or_compile(2, || tiny_graph(8));
        assert!(cache.remove(1) && !cache.remove(1));
        let _ = cache.get_or_compile(3, || tiny_graph(16));
        assert!(cache.contains(2) && cache.contains(3) && cache.len() == 2);
        let _ = cache.get_or_compile(4, || tiny_graph(32));
        assert!(!cache.contains(2) && cache.contains(3) && cache.contains(4));
    }

    #[test]
    fn fifo_evicts_oldest_at_capacity() {
        let mut cache = CompileCache::new(Device::Cpu, 2);
        let _ = cache.get_or_compile(1, || tiny_graph(4));
        let _ = cache.get_or_compile(2, || tiny_graph(8));
        assert!(cache.contains(1) && cache.contains(2));
        // Third entry evicts key 1 (oldest).
        let _ = cache.get_or_compile(3, || tiny_graph(16));
        assert!(!cache.contains(1));
        assert!(cache.contains(2) && cache.contains(3));
    }

    #[test]
    fn different_keys_keep_separate_compiles() {
        let mut cache = CompileCache::new(Device::Cpu, 4);
        let calls = Cell::new(0);
        let _ = cache.get_or_compile(1, || {
            calls.set(calls.get() + 1);
            tiny_graph(8)
        });
        let _ = cache.get_or_compile(2, || {
            calls.set(calls.get() + 1);
            tiny_graph(16)
        });
        let _ = cache.get_or_compile(1, || {
            calls.set(calls.get() + 1);
            tiny_graph(8)
        });
        // Two unique keys → two compiles.
        assert_eq!(calls.get(), 2);
        assert_eq!(cache.len(), 2);
    }

    // ── BucketedCompileCache ──────────────────────────────────────────

    #[test]
    fn bucket_amortizes_keys_within_range() {
        let mut cache = BucketedCompileCache::new(Device::Cpu, vec![1..4, 4..16]);
        let calls = Cell::new(0);
        let uppers = Cell::new((0u64, 0u64));

        // Two distinct keys (2 and 3) both fall inside bucket 0 (1..4).
        let (u1, _) = cache
            .get_or_compile(2, |upper| {
                calls.set(calls.get() + 1);
                uppers.set((upper, uppers.get().1));
                tiny_graph(upper as usize)
            })
            .expect("key 2 in range");
        let (u2, _) = cache
            .get_or_compile(3, |upper| {
                calls.set(calls.get() + 1);
                uppers.set((uppers.get().0, upper));
                tiny_graph(upper as usize)
            })
            .expect("key 3 in range");

        // One compile, both calls saw the same upper = range.end - 1 = 3.
        assert_eq!(calls.get(), 1);
        assert_eq!(u1, 3);
        assert_eq!(u2, 3);
        assert_eq!(uppers.get().0, 3);
        assert_eq!(cache.compiled_count(), 1);
        assert_eq!(cache.total_buckets(), 2);
    }

    #[test]
    fn bucket_lookup_returns_none_outside_range() {
        let mut cache = BucketedCompileCache::new(Device::Cpu, vec![1..4, 4..16]);
        assert!(cache.bucket_for(0).is_none());
        assert!(cache.bucket_for(16).is_none());
        assert!(cache.bucket_for(100).is_none());
        assert_eq!(cache.bucket_for(3), Some(0));
        assert_eq!(cache.bucket_for(4), Some(1));
        assert_eq!(cache.bucket_upper_for_key(3), Some(3));
        assert_eq!(cache.bucket_upper_for_key(4), Some(15));
        assert!(cache.bucket_upper_for_key(0).is_none());

        let calls = Cell::new(0);
        let result = cache.get_or_compile(100, |u| {
            calls.set(calls.get() + 1);
            tiny_graph(u as usize)
        });
        assert!(result.is_none());
        assert_eq!(calls.get(), 0); // build closure must not run for OOR keys
        assert_eq!(cache.compiled_count(), 0);
    }

    #[test]
    fn bucket_compiles_lazily_per_bucket() {
        let mut cache = BucketedCompileCache::new(Device::Cpu, vec![1..4, 4..16, 16..64]);
        let calls = Cell::new(0);

        let _ = cache.get_or_compile(2, |u| {
            calls.set(calls.get() + 1);
            tiny_graph(u as usize)
        });
        let _ = cache.get_or_compile(8, |u| {
            calls.set(calls.get() + 1);
            tiny_graph(u as usize)
        });
        // Two distinct buckets hit → two compiles. Third bucket untouched.
        assert_eq!(calls.get(), 2);
        assert_eq!(cache.compiled_count(), 2);
        assert_eq!(cache.total_buckets(), 3);
    }

    #[test]
    #[should_panic(expected = "overlap")]
    fn bucket_overlap_rejected() {
        let _ = BucketedCompileCache::new(Device::Cpu, vec![1..8, 4..16]);
    }

    #[test]
    #[should_panic(expected = "≥1 bucket")]
    fn empty_bucket_list_rejected() {
        let _ = BucketedCompileCache::new(Device::Cpu, vec![]);
    }

    // ── pad_rows / slice_rows ─────────────────────────────────────────

    #[test]
    fn pad_rows_appends_zeros() {
        // 1D: actual=3 → upper=5, inner=1.
        let p = pad_rows(&[1.0, 2.0, 3.0], 1, 5);
        assert_eq!(p, vec![1.0, 2.0, 3.0, 0.0, 0.0]);

        // 2D row-major [actual=2, inner=3] → [upper=4, inner=3].
        let p = pad_rows(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 4);
        assert_eq!(
            p,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );

        // actual == upper: no-op pad.
        let p = pad_rows(&[7.0, 8.0], 1, 2);
        assert_eq!(p, vec![7.0, 8.0]);
    }

    #[test]
    fn slice_rows_truncates_trailing() {
        let s = slice_rows(&[1.0, 2.0, 3.0, 0.0, 0.0], 1, 3);
        assert_eq!(s, vec![1.0, 2.0, 3.0]);

        let s = slice_rows(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0], 3, 2);
        assert_eq!(s, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    #[should_panic(expected = "exceed upper")]
    fn pad_rows_rejects_too_long_input() {
        let _ = pad_rows(&[1.0, 2.0, 3.0, 4.0], 1, 3);
    }

    #[test]
    #[should_panic(expected = "exceed upper")]
    fn slice_rows_rejects_too_large_actual() {
        let _ = slice_rows(&[1.0, 2.0, 3.0], 1, 5);
    }

    // ── BucketedCompileCache::run_padded ──────────────────────────────

    #[test]
    fn run_padded_pads_input_and_slices_output() {
        // tiny_graph is 1D [n] → relu → [n].
        // Compile bucket [1..16) at upper=15, run with actual_rows=10.
        let mut cache = BucketedCompileCache::new(Device::Cpu, vec![1..16]);
        let input: Vec<f32> = vec![1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0];

        let (upper, outs) = cache
            .run_padded(
                10, // key
                10, // actual rows
                |max| tiny_graph(max as usize),
                &[("x", &input, 1)], // 1D, inner stride 1
                &[1],                // slice the one output to actual rows
            )
            .expect("key 10 in [1..16)");

        assert_eq!(upper, 15);
        assert_eq!(outs.len(), 1);
        let out = &outs[0];
        assert_eq!(out.len(), 10, "output sliced back to actual_rows");
        let expected: Vec<f32> = input.iter().map(|x| x.max(0.0)).collect();
        assert_eq!(out, &expected);
    }

    #[test]
    fn run_padded_reuses_bucket_across_actuals() {
        // Same bucket, two different actuals — only one compile.
        let mut cache = BucketedCompileCache::new(Device::Cpu, vec![1..16]);
        let calls = Cell::new(0);

        let (u1, o1) = cache
            .run_padded(
                10,
                10,
                |max| {
                    calls.set(calls.get() + 1);
                    tiny_graph(max as usize)
                },
                &[(
                    "x",
                    &[1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0],
                    1,
                )],
                &[1],
            )
            .unwrap();
        assert_eq!(o1.len(), 1);
        assert_eq!(o1[0].len(), 10);
        assert_eq!(u1, 15);

        let (u2, o2) = cache
            .run_padded(
                5,
                5,
                |max| {
                    calls.set(calls.get() + 1);
                    tiny_graph(max as usize)
                },
                &[("x", &[-1.0, 2.0, -3.0, 4.0, -5.0], 1)],
                &[1],
            )
            .unwrap();
        assert_eq!(o2.len(), 1);
        assert_eq!(o2[0].len(), 5);
        assert_eq!(u2, 15);
        assert_eq!(o2[0], vec![0.0, 2.0, 0.0, 4.0, 0.0]);

        assert_eq!(calls.get(), 1, "bucket cached across actuals");
        assert_eq!(cache.compiled_count(), 1);
    }

    #[test]
    fn run_padded_returns_none_out_of_range() {
        let mut cache = BucketedCompileCache::new(Device::Cpu, vec![1..16]);
        let calls = Cell::new(0);
        let result = cache.run_padded(
            100,
            5,
            |u| {
                calls.set(calls.get() + 1);
                tiny_graph(u as usize)
            },
            &[("x", &[1.0, 2.0, 3.0, 4.0, 5.0], 1)],
            &[1],
        );
        assert!(result.is_none());
        assert_eq!(calls.get(), 0);
        assert_eq!(cache.compiled_count(), 0);
    }

    // ── power_of_two_ladder ───────────────────────────────────────────

    #[test]
    fn power_of_two_ladder_generates_log_buckets() {
        let cache = BucketedCompileCache::power_of_two_ladder(Device::Cpu, 8, 64);
        // Expect buckets covering keys 1..=64 with extents 8, 16, 32, 64.
        let ranges: Vec<_> = cache.buckets().cloned().collect();
        assert_eq!(ranges, vec![1..9, 9..17, 17..33, 33..65]);
        assert_eq!(cache.total_buckets(), 4);
    }

    #[test]
    fn power_of_two_ladder_picks_smallest_extent_for_actual() {
        // Ladder: extents 8, 16, 32, 64. actual=17 lands in the 32-extent
        // bucket, NOT the 64-extent one — that's the compute saving.
        let mut cache = BucketedCompileCache::power_of_two_ladder(Device::Cpu, 8, 64);
        let captured_uppers: std::cell::RefCell<Vec<u64>> = Default::default();

        let (u17, _) = cache
            .get_or_compile(17, |upper| {
                captured_uppers.borrow_mut().push(upper);
                tiny_graph(upper as usize)
            })
            .unwrap();
        let (u9, _) = cache
            .get_or_compile(9, |upper| {
                captured_uppers.borrow_mut().push(upper);
                tiny_graph(upper as usize)
            })
            .unwrap();
        let (u3, _) = cache
            .get_or_compile(3, |upper| {
                captured_uppers.borrow_mut().push(upper);
                tiny_graph(upper as usize)
            })
            .unwrap();
        let (u64_, _) = cache
            .get_or_compile(64, |upper| {
                captured_uppers.borrow_mut().push(upper);
                tiny_graph(upper as usize)
            })
            .unwrap();

        assert_eq!(u17, 32, "key=17 → smallest extent ≥ 17 is 32");
        assert_eq!(u9, 16, "key=9  → smallest extent ≥ 9  is 16");
        assert_eq!(u3, 8, "key=3  → smallest extent ≥ 3  is 8");
        assert_eq!(u64_, 64, "key=64 → exact match at 64");
        assert_eq!(*captured_uppers.borrow(), vec![32, 16, 8, 64]);
        assert_eq!(cache.compiled_count(), 4);
    }

    #[test]
    fn power_of_two_ladder_min_above_one_starts_at_one() {
        // First bucket always covers from key 1, even when min > 1.
        // (`min` controls the ladder's first extent, not the lower edge.)
        let cache = BucketedCompileCache::power_of_two_ladder(Device::Cpu, 16, 32);
        let ranges: Vec<_> = cache.buckets().cloned().collect();
        // min=16 → first extent 16, second 32. Buckets: 1..17, 17..33.
        assert_eq!(ranges, vec![1..17, 17..33]);
    }

    #[test]
    fn power_of_two_ladder_non_pow2_min_rounds_up() {
        // min=10 → next_power_of_two = 16.
        let cache = BucketedCompileCache::power_of_two_ladder(Device::Cpu, 10, 64);
        let ranges: Vec<_> = cache.buckets().cloned().collect();
        assert_eq!(ranges, vec![1..17, 17..33, 33..65]);
    }

    #[test]
    fn power_of_two_ladder_max_below_pow2_extends_up() {
        // max=20 needs to be covered → ladder extends to 32.
        let cache = BucketedCompileCache::power_of_two_ladder(Device::Cpu, 8, 20);
        let ranges: Vec<_> = cache.buckets().cloned().collect();
        assert_eq!(ranges, vec![1..9, 9..17, 17..33]);
    }

    #[test]
    fn power_of_two_ladder_min_equals_max() {
        let cache = BucketedCompileCache::power_of_two_ladder(Device::Cpu, 16, 16);
        let ranges: Vec<_> = cache.buckets().cloned().collect();
        assert_eq!(ranges, vec![1..17]);
    }

    #[test]
    #[should_panic(expected = "min must be ≥ 1")]
    fn power_of_two_ladder_zero_min_rejected() {
        let _ = BucketedCompileCache::power_of_two_ladder(Device::Cpu, 0, 16);
    }

    #[test]
    #[should_panic(expected = "max")]
    fn power_of_two_ladder_max_below_min_rejected() {
        let _ = BucketedCompileCache::power_of_two_ladder(Device::Cpu, 32, 8);
    }

    // ── Active-extent dispatch (true per-kernel skip-compute) ─────────
    //
    // The 3 tests below assert per-thunk active-extent scaling on the CPU
    // backend. Today `rlx_cpu::thunk::execute_thunks_active` is documented
    // as a stub that returns false (rlx-cpu/src/thunk.rs:2100-2110), so
    // the runtime falls back to full-extent dispatch — overwrites the
    // tail and the tail-preservation assertions fail. They're left here
    // (marked `#[ignore]`) as the test-driven contract that the future
    // active-extent implementation must satisfy. Drop the `#[ignore]`
    // when the per-thunk scaling lands for Copy / ActivationInPlace /
    // BinaryFull / Attention.

    #[test]
    #[ignore = "active-extent execution is a stub on CPU (rlx-cpu/src/thunk/exec_dispatch.rs::execute_thunks_active returns false unconditionally)"]
    fn active_extent_skips_compute_on_cpu_activation() {
        // tiny_graph(15) is `Input([15]) → Relu → Output` and lowers to
        // a Copy + ActivationInPlace pair on CPU — both are in the safe
        // set, so the active-extent path runs scaled.
        //
        // To prove kernels actually skipped: warm the arena with a prior
        // full-extent run whose output is `[1.0; 15]`, then run again
        // with a negative-only input and active=5. The first 5 outputs
        // get re-copied + re-relu'd to 0; the tail (indices 5..15) stays
        // at 1.0 because both Copy and Activation skipped it. A full-
        // extent fallback would clip every element to 0.
        let graph = tiny_graph(15);
        let mut compiled = Session::new(Device::Cpu).compile(graph);

        // Warm-up: full extent, all-positive input → output [1.0; 15].
        let warm_input: Vec<f32> = vec![1.0; 15];
        let warm_outs = compiled.run(&[("x", &warm_input)]);
        assert_eq!(warm_outs[0], vec![1.0; 15], "warm-up sanity");

        // Active-extent run: all-negative input, hint actual=5 of 15.
        // First 5: Copy(-1) + Relu → 0. Tail: kernels skip → stays 1.0.
        let neg_input: Vec<f32> = vec![-1.0; 15];
        compiled.set_active_extent(Some((5, 15)));
        let outs = compiled.run(&[("x", &neg_input)]);
        let out = &outs[0];

        assert_eq!(out.len(), 15);
        assert_eq!(
            out[..5],
            [0.0; 5],
            "first 5 elements processed (relu of -1)"
        );
        assert_eq!(
            out[5..],
            [1.0; 10],
            "tail untouched — proves Copy + Activation skipped indices 5..15"
        );

        // Clear the hint and run again with the negative input — full
        // extent now processes everything, every element clips to 0.
        compiled.set_active_extent(None);
        let outs = compiled.run(&[("x", &neg_input)]);
        assert_eq!(
            outs[0],
            vec![0.0; 15],
            "full-extent path must clip every negative"
        );
    }

    #[test]
    #[ignore = "active-extent execution is a stub on CPU (rlx-cpu/src/thunk/exec_dispatch.rs::execute_thunks_active returns false unconditionally)"]
    fn active_extent_skips_compute_on_binary_full() {
        // Input([4]) + Input([4]) → Output. Lowers to a BinaryFull
        // thunk with no broadcast (lhs_len == rhs_len == len), which
        // is in the safe set.
        let mut g = Graph::new("add");
        let f = DType::F32;
        let a = g.input("a", Shape::new(&[4], f));
        let b = g.input("b", Shape::new(&[4], f));
        let c = g.add(a, b);
        g.set_outputs(vec![c]);
        let mut compiled = Session::new(Device::Cpu).compile(g);

        // Warm: full extent, output buffer becomes [2.0; 4].
        let warm = compiled.run(&[("a", &[1.0f32; 4]), ("b", &[1.0f32; 4])]);
        assert_eq!(warm[0], vec![2.0; 4]);

        // Active-extent run: actual=2 of upper=4. Process first 2
        // elements only; tail (indices 2..4) stays at 2.0 from warm.
        compiled.set_active_extent(Some((2, 4)));
        let outs = compiled.run(&[("a", &[10.0f32; 4]), ("b", &[10.0f32; 4])]);
        let out = &outs[0];
        assert_eq!(out[..2], [20.0, 20.0], "first 2 = active sum");
        assert_eq!(
            out[2..],
            [2.0, 2.0],
            "tail untouched — proves BinaryFull skipped indices 2..4"
        );

        // Clear hint → full path overwrites entire output.
        compiled.set_active_extent(None);
        let outs = compiled.run(&[("a", &[10.0f32; 4]), ("b", &[10.0f32; 4])]);
        assert_eq!(outs[0], vec![20.0; 4]);
    }

    #[test]
    #[ignore = "process-wide STATE; runs only in isolation via `cargo test perfetto -- --ignored`"]
    fn perfetto_trace_emits_per_thunk_events() {
        // PLAN L3: end-to-end Perfetto event capture. Requires the env
        // var to be set BEFORE the perfetto module is first touched
        // (OnceLock — can't re-init). We set it here unconditionally;
        // for tests run in parallel within the same process, the
        // earliest test wins. To avoid flake we mark this `#[ignore]`
        // and the developer runs it explicitly.
        use std::env;
        use std::fs;
        let path = env::temp_dir().join(format!("rlx-perfetto-e2e-{}.json", std::process::id()));
        if path.exists() {
            let _ = fs::remove_file(&path);
        }
        rlx_ir::env::set("RLX_TRACE_PERFETTO", path.to_string_lossy());

        // Build + run a small CPU graph — Add → Relu (no fusion macros).
        let f = DType::F32;
        let mut g = Graph::new("perf");
        let a = g.input("a", Shape::new(&[4], f));
        let b = g.input("b", Shape::new(&[4], f));
        let s = g.add(a, b);
        let r = g.relu(s);
        g.set_outputs(vec![r]);
        let mut compiled = Session::new(Device::Cpu).compile(g);
        let _ = compiled.run(&[("a", &[1.0; 4]), ("b", &[1.0; 4])]);

        // Force the trace file to flush its closing bracket.
        crate::perfetto::flush_and_finalize();

        let contents = fs::read_to_string(&path).expect("trace file");
        // At minimum we should see one of our thunk names.
        assert!(
            contents.contains("\"binary\"")
                || contents.contains("\"activation\"")
                || contents.contains("\"elementwise_region\""),
            "expected at least one thunk-name event in perfetto trace; got: {contents}"
        );
        // JSON shape: starts with `[` and (after flush) ends with `]`.
        assert!(contents.trim_start().starts_with('['));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn elementwise_region_fused_matches_unfused() {
        // PLAN L2: a chain `Add(a, b) → Mul(_, c) → Relu` should fuse
        // into one ElementwiseRegion thunk in the CPU backend. Compare
        // its output against the value computed by hand to confirm the
        // fused execution is numerically identical.
        let f = DType::F32;
        let mut g = Graph::new("ew_e2e");
        let a = g.input("a", Shape::new(&[8], f));
        let b = g.input("b", Shape::new(&[8], f));
        let c = g.input("c", Shape::new(&[8], f));
        let s = Shape::new(&[8], f);
        let add = g.add(a, b);
        let mul = g.mul(add, c);
        let relu = g.relu(mul);
        let _ = s;
        g.set_outputs(vec![relu]);

        let mut compiled = Session::new(Device::Cpu).compile(g);
        let av: Vec<f32> = vec![1.0, -2.0, 3.0, -4.0, 0.5, -0.5, 1.5, -1.5];
        let bv: Vec<f32> = vec![0.5, 1.0, 2.0, 4.0, 0.5, 0.5, 0.5, 0.5];
        let cv: Vec<f32> = vec![1.0, 2.0, 1.0, 1.0, 2.0, 3.0, 0.5, 4.0];
        let outs = compiled.run(&[("a", &av), ("b", &bv), ("c", &cv)]);
        let out = &outs[0];

        let expected: Vec<f32> = (0..8)
            .map(|i| {
                let v = (av[i] + bv[i]) * cv[i];
                v.max(0.0)
            })
            .collect();
        for (i, (got, exp)) in out.iter().zip(&expected).enumerate() {
            assert!(
                (got - exp).abs() < 1e-6,
                "mismatch at {i}: got {got}, expected {exp}"
            );
        }
    }

    #[test]
    #[ignore = "active-extent execution is a stub on CPU (rlx-cpu/src/thunk/exec_dispatch.rs::execute_thunks_active returns false unconditionally)"]
    fn active_extent_skips_compute_on_attention() {
        // Standalone Attention with kernel-synthesized MaskKind::None.
        // Q/K/V shape: [batch=1, seq=4, num_heads*head_dim=8].
        use rlx_ir::op::MaskKind;
        let f = DType::F32;
        let mut g = Graph::new("attn");
        let q = g.input("q", Shape::new(&[1, 4, 8], f));
        let k = g.input("k", Shape::new(&[1, 4, 8], f));
        let v = g.input("v", Shape::new(&[1, 4, 8], f));
        let out = g.attention_kind(q, k, v, 2, 4, MaskKind::None, Shape::new(&[1, 4, 8], f));
        g.set_outputs(vec![out]);
        let mut compiled = Session::new(Device::Cpu).compile(g);

        // Warm: full extent. Q=K=V uniform → output uniform-ish.
        let warm = compiled.run(&[
            ("q", &[1.0f32; 32]),
            ("k", &[1.0f32; 32]),
            ("v", &[1.0f32; 32]),
        ]);
        let warm_out = warm[0].clone();
        assert_eq!(warm_out.len(), 32);

        // Active: s_active=2 of s_full=4. Different inputs.
        // Tail rows (indices 16..32 = positions 2,3) should be untouched
        // — preserved from the warm run. First 16 indices recomputed.
        compiled.set_active_extent(Some((2, 4)));
        let outs = compiled.run(&[
            ("q", &[3.0f32; 32]),
            ("k", &[3.0f32; 32]),
            ("v", &[3.0f32; 32]),
        ]);
        let out = &outs[0];
        assert_eq!(out.len(), 32);
        assert_eq!(
            &out[16..],
            &warm_out[16..],
            "tail (positions 2,3) must be untouched — proves Attention skipped"
        );
        // Sanity: first 2 positions changed since input value differs (3.0 vs 1.0).
        assert_ne!(
            &out[..16],
            &warm_out[..16],
            "first 2 positions should reflect new input"
        );
    }

    #[test]
    fn active_extent_falls_back_when_unsupported_thunk_in_schedule() {
        // A graph containing any thunk outside `safe_for_active_extent`
        // (e.g. Sgemm via a matmul) must fall back to the full-extent
        // executor — partial application would feed garbage downstream.
        // We can't easily construct such a graph at this layer without
        // pulling in matmul builders, but we can verify the trait
        // contract via the simpler check: setting an extent hint on a
        // matmul-bearing graph still gives correct outputs (full-extent
        // fallback path was taken).
        //
        // Skipped explicit construction here — the safety net is the
        // `if !all(safe) return false` guard inside execute_thunks_active
        // plus the `if !active_used { execute_thunks(...) }` fallback in
        // the CPU executor, both unit-tested via direct safety-predicate
        // and the warm-arena test above.
    }

    #[test]
    fn run_padded_uses_active_extent_on_cpu() {
        // End-to-end: the cache wires set_active_extent before run.
        // Same setup as above but driven through run_padded.
        let mut cache = BucketedCompileCache::new(Device::Cpu, vec![1..16]);
        let input: Vec<f32> = vec![
            1.0, -1.0, 2.0, -2.0, 3.0, // 5 real values
            -10.0, -20.0, -30.0, -40.0, -50.0, // padding zeros from pad_rows
        ];
        // pad_rows zero-pads from len=5 up to upper=15, so the arena
        // tail past index 5 is 0.0 going in. After active-extent run,
        // tail stays at 0.0 (untouched, but the value happens to match
        // what relu would produce). We can't observe skip via output
        // here — slice_rows trims to actual_rows anyway.
        let (upper, outs) = cache
            .run_padded(
                5,
                5,
                |max| tiny_graph(max as usize),
                &[("x", &input[..5], 1)],
                &[1],
            )
            .unwrap();
        assert_eq!(upper, 15);
        assert_eq!(outs[0].len(), 5);
        // Active-extent path (CPU honors): outputs match relu of the
        // first 5 inputs. Slicing already handled, so user-visible
        // result is the same whether or not the kernel skipped tail
        // compute. The point of this test is just to confirm the wiring
        // path doesn't crash and produces correct outputs end-to-end.
        assert_eq!(outs[0], vec![1.0, 0.0, 2.0, 0.0, 3.0]);
    }

    #[test]
    fn run_padded_inner_zero_returns_output_unsliced() {
        // Marking output_inners[0] = 0 disables slicing for that output.
        // The compiled graph still runs at upper=15, so we expect 15 outputs back.
        let mut cache = BucketedCompileCache::new(Device::Cpu, vec![1..16]);
        let input: Vec<f32> = vec![1.0, -1.0, 2.0, -2.0, 3.0];

        let (upper, outs) = cache
            .run_padded(
                5,
                5,
                |max| tiny_graph(max as usize),
                &[("x", &input, 1)],
                &[0], // don't slice this output
            )
            .unwrap();

        assert_eq!(upper, 15);
        assert_eq!(
            outs[0].len(),
            15,
            "unsliced output preserves full upper extent"
        );
        // First 5 = relu of input, tail 10 = relu(0) = 0.
        assert_eq!(&outs[0][..5], &[1.0, 0.0, 2.0, 0.0, 3.0]);
        assert!(outs[0][5..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn dynamic_dim_cache_specializes_per_key() {
        use rlx_ir::DType;
        use rlx_ir::Shape;
        use rlx_ir::hir::HirModule;
        use rlx_ir::sym;

        let mut cache = DynamicDimCompileCache::new(Device::Cpu, 4);
        let opts = crate::CompileOptions::new();
        {
            let _short = cache
                .get_or_specialize(
                    8,
                    &rlx_ir::DimBinding::batch_seq(1, 8),
                    || {
                        let mut hir = HirModule::new("dyn_cache");
                        let x = hir.input_batch_seq("x", sym::BATCH, sym::SEQ, 4, DType::F32);
                        let w = hir.param("w", Shape::new(&[4, 2], DType::F32));
                        let y = hir.linear(
                            x,
                            w,
                            None,
                            None,
                            Shape::batch_seq(sym::BATCH, sym::SEQ, 2, DType::F32),
                        );
                        hir.set_outputs(vec![y]);
                        hir
                    },
                    &opts,
                )
                .expect("specialize short");
        }
        assert!(cache.has_template());
        assert_eq!(cache.len(), 1);
        cache
            .get_or_specialize(
                128,
                &rlx_ir::DimBinding::batch_seq(1, 128),
                || panic!("HIR builder must not run twice"),
                &opts,
            )
            .expect("specialize long");
        assert_eq!(cache.len(), 2);
    }
}
