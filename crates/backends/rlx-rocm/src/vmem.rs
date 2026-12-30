// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared device-resident parameters via HIP virtual memory management (VMM).
//!
//! Mirrors `rlx-cuda::vmem`, split into two shared physical bands so that
//! models whose GGUF weights exceed 16 GiB (e.g. large quantized models on a
//! 32 GiB GPU) still keep all `u32`-indexed tensors below the 16 GiB element ceiling:
//!
//! ```text
//!   VA: [ shared_lo (<16 GiB) ][ private activations ][ shared_hi (u64 GGUF weights) ]
//!                              ^ act_base              ^ hi_base
//! ```
//!
//! Sibling executables compiled under the same scope (e.g. prefill chunk +
//! decode bucket + verify bucket) map the **same physical pages** for `shared_lo`
//! and `shared_hi` at their own VA bases and skip re-uploading weights already
//! claimed by an earlier executable. Falls back cleanly to a private arena when
//! `libamdhip64` lacks VMM symbols or a device (e.g. an APU) rejects `hipMemCreate`.

use std::collections::{HashMap, HashSet};
use std::ffi::c_int;
use std::sync::{Arc, Mutex, OnceLock};

use crate::device::RocmContext;
use crate::hip::{
    FnHipMemAddressFree, FnHipMemAddressReserve, FnHipMemCreate, FnHipMemGetAllocGranularity,
    FnHipMemMap, FnHipMemRelease, FnHipMemSetAccess, FnHipMemUnmap, HipDevice, HipDeviceptr,
    HipError, HipMemAccessDesc, HipMemAllocFlags, HipMemAllocationProp,
    HipMemGenericAllocationHandle, HipMemLocation, HipRuntime,
};

const HIP_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
const HIP_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
const HIP_MEM_GRANULARITY_RECOMMENDED: c_int = 1;
const HIP_MEM_ACCESS_PROT_READWRITE: c_int = 3;

/// Bundle of optional HIP VMM symbols resolved from `HipRuntime`.
#[derive(Clone, Copy)]
pub(crate) struct VmmFns {
    pub get_granularity: FnHipMemGetAllocGranularity,
    pub create: FnHipMemCreate,
    pub release: FnHipMemRelease,
    pub addr_reserve: FnHipMemAddressReserve,
    pub addr_free: FnHipMemAddressFree,
    pub map: FnHipMemMap,
    pub unmap: FnHipMemUnmap,
    pub set_access: FnHipMemSetAccess,
}

impl VmmFns {
    pub(crate) fn load(rt: &HipRuntime) -> Option<Self> {
        Some(Self {
            get_granularity: rt.hip_mem_get_allocation_granularity?,
            create: rt.hip_mem_create?,
            release: rt.hip_mem_release?,
            addr_reserve: rt.hip_mem_address_reserve?,
            addr_free: rt.hip_mem_address_free?,
            map: rt.hip_mem_map?,
            unmap: rt.hip_mem_unmap?,
            set_access: rt.hip_mem_set_access?,
        })
    }
}

fn alloc_prop(device: HipDevice) -> HipMemAllocationProp {
    HipMemAllocationProp {
        type_: HIP_MEM_ALLOCATION_TYPE_PINNED,
        requested_handle_types: 0,
        location: HipMemLocation {
            type_: HIP_MEM_LOCATION_TYPE_DEVICE,
            id: device,
        },
        win32_handle_metadata: std::ptr::null_mut(),
        alloc_flags: HipMemAllocFlags::default(),
    }
}

pub(crate) fn granularity(fns: &VmmFns, device: HipDevice) -> Result<usize, HipError> {
    let prop = alloc_prop(device);
    let mut gran: usize = 0;
    unsafe { (fns.get_granularity)(&mut gran, &prop, HIP_MEM_GRANULARITY_RECOMMENDED).ok()? };
    if gran == 0 {
        return Err(HipError(1));
    }
    Ok(gran)
}

#[inline]
fn round_up(v: usize, to: usize) -> usize {
    if to == 0 { v } else { v.div_ceil(to) * to }
}

struct PhysMem {
    _rt: Arc<HipRuntime>,
    release: FnHipMemRelease,
    handle: HipMemGenericAllocationHandle,
    bytes: usize,
}

unsafe impl Send for PhysMem {}
unsafe impl Sync for PhysMem {}

impl PhysMem {
    fn new(
        rt: &Arc<HipRuntime>,
        fns: &VmmFns,
        device: HipDevice,
        bytes: usize,
        gran: usize,
    ) -> Result<Self, HipError> {
        let bytes = round_up(bytes.max(1), gran);
        let prop = alloc_prop(device);
        let mut handle: HipMemGenericAllocationHandle = std::ptr::null_mut();
        unsafe { (fns.create)(&mut handle, bytes, &prop, 0).ok()? };
        Ok(Self {
            _rt: rt.clone(),
            release: fns.release,
            handle,
            bytes,
        })
    }
}

impl Drop for PhysMem {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _device = crate::device::device_lock();
            unsafe {
                let _ = (self.release)(self.handle);
            }
        }
    }
}

/// One growable, name-addressed physical block band (`lo` or `hi`).
struct ParamBand {
    rt: Arc<HipRuntime>,
    fns: VmmFns,
    device: HipDevice,
    gran: usize,
    blocks: Vec<(usize, PhysMem)>,
    committed: usize,
    layout: HashMap<(String, usize), usize>,
    cursor: usize,
}

impl ParamBand {
    fn new(rt: Arc<HipRuntime>, fns: VmmFns, device: HipDevice, gran: usize) -> Self {
        Self {
            rt,
            fns,
            device,
            gran,
            blocks: Vec::new(),
            committed: 0,
            layout: HashMap::new(),
            cursor: 0,
        }
    }

    fn ensure_capacity(&mut self, need: usize) -> Result<(), HipError> {
        const CHUNK: usize = 64 * 1024 * 1024;
        while self.committed < need {
            let want = (need - self.committed).max(CHUNK.min(need)).max(self.gran);
            let block = PhysMem::new(&self.rt, &self.fns, self.device, want, self.gran)?;
            let bytes = block.bytes;
            self.blocks.push((self.committed, block));
            self.committed += bytes;
        }
        Ok(())
    }

    fn slot(&mut self, name: &str, bytes: usize) -> Result<usize, HipError> {
        let key = (name.to_string(), bytes);
        if let Some(&off) = self.layout.get(&key) {
            return Ok(off);
        }
        SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let off = round_up(self.cursor, 256);
        self.ensure_capacity(off + bytes)?;
        self.layout.insert(key, off);
        self.cursor = off + bytes;
        Ok(off)
    }

    fn snapshot(&self) -> (Vec<(usize, HipMemGenericAllocationHandle, usize)>, usize) {
        (
            self.blocks
                .iter()
                .map(|(off, b)| (*off, b.handle, b.bytes))
                .collect(),
            self.committed,
        )
    }
}

/// Physical blocks to map into an arena (`[ lo | private act | hi ]`).
#[derive(Clone)]
pub struct RegionSnapshot {
    lo_blocks: Vec<(usize, HipMemGenericAllocationHandle, usize)>,
    pub lo_committed: usize,
    hi_blocks: Vec<(usize, HipMemGenericAllocationHandle, usize)>,
    pub hi_committed: usize,
}

unsafe impl Send for RegionSnapshot {}
unsafe impl Sync for RegionSnapshot {}

/// Growable, name-addressed parameter region shared across sibling executables
/// on one HIP device and sharing scope.
pub struct SharedParamRegion {
    lo: ParamBand,
    hi: ParamBand,
    uploaded: HashSet<(String, usize)>,
}

impl SharedParamRegion {
    fn new(ctx: &RocmContext, fns: VmmFns) -> Result<Self, HipError> {
        let gran = granularity(&fns, ctx.device)?;
        Ok(Self {
            lo: ParamBand::new(ctx.runtime.clone(), fns, ctx.device, gran),
            hi: ParamBand::new(ctx.runtime.clone(), fns, ctx.device, gran),
            uploaded: HashSet::new(),
        })
    }

    pub fn lo_slot(&mut self, name: &str, bytes: usize) -> Result<usize, HipError> {
        self.lo.slot(name, bytes)
    }

    pub fn hi_slot(&mut self, name: &str, bytes: usize) -> Result<usize, HipError> {
        self.hi.slot(name, bytes)
    }

    /// True the first time `(name, bytes)` is claimed for upload; false after.
    pub fn claim_upload(&mut self, name: &str, bytes: usize) -> bool {
        self.uploaded.insert((name.to_string(), bytes))
    }

    pub fn snapshot(&self) -> RegionSnapshot {
        let (lo_blocks, lo_committed) = self.lo.snapshot();
        let (hi_blocks, hi_committed) = self.hi.snapshot();
        RegionSnapshot {
            lo_blocks,
            lo_committed,
            hi_blocks,
            hi_committed,
        }
    }
}

type Registry = Mutex<HashMap<(HipDevice, u64), SharedParamRegion>>;
static REGIONS: OnceLock<Registry> = OnceLock::new();

pub fn with_region<R>(
    ctx: &RocmContext,
    scope: u64,
    f: impl FnOnce(&mut SharedParamRegion) -> R,
) -> Result<R, HipError> {
    let fns = VmmFns::load(&ctx.runtime).ok_or(HipError(1))?;
    let reg = REGIONS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = reg
        .lock()
        .expect("rlx-rocm: shared-param registry poisoned");
    let key = (ctx.device, scope);
    if let std::collections::hash_map::Entry::Vacant(slot) = guard.entry(key) {
        slot.insert(SharedParamRegion::new(ctx, fns)?);
    }
    Ok(f(guard.get_mut(&key).expect("just inserted")))
}

/// Caller-declared sharing scope (`0` = disabled).
static SCOPE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn set_scope(scope: u64) {
    SCOPE.store(scope, std::sync::atomic::Ordering::SeqCst);
}

pub fn scope() -> u64 {
    SCOPE.load(std::sync::atomic::Ordering::SeqCst)
}

pub fn set_scope_from_label(label: &str) {
    set_scope(scope_of(label));
}

/// Forget the shared weights of `label`'s scope on every device. Executables
/// that map them keep them until they drop; the next compile under the label
/// uploads again.
pub fn release_scope_label(label: &str) {
    let scope = scope_of(label);
    if let Some(reg) = REGIONS.get() {
        reg.lock()
            .expect("rlx-rocm: shared-param registry poisoned")
            .retain(|&(_, s), _| s != scope);
    }
}

fn scope_of(label: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in label.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h | 1
}

/// One executable's VA range: `[ shared_lo | private activations | shared_hi ]`.
pub struct VirtualArena {
    _rt: Arc<HipRuntime>,
    fns: VmmFns,
    va: HipDeviceptr,
    total: usize,
    mapped_ranges: Vec<(usize, usize)>,
    pub act_base: usize,
    pub act_bytes: usize,
    pub hi_base: usize,
}

unsafe impl Send for VirtualArena {}
unsafe impl Sync for VirtualArena {}

impl VirtualArena {
    pub fn new(
        ctx: &RocmContext,
        snap: &RegionSnapshot,
        act_plan_bytes: usize,
    ) -> Result<Self, HipError> {
        let fns = VmmFns::load(&ctx.runtime).ok_or(HipError(1))?;
        let gran = granularity(&fns, ctx.device)?;
        let act_bytes = round_up(act_plan_bytes.max(1), gran);
        let act_base = snap.lo_committed;
        let hi_base = act_base + act_bytes;
        let total = hi_base + snap.hi_committed;

        let mut va: HipDeviceptr = 0;
        unsafe { (fns.addr_reserve)(&mut va, total, gran, 0, 0).ok()? };
        let mut mapped_ranges: Vec<(usize, usize)> =
            Vec::with_capacity(snap.lo_blocks.len() + 1 + snap.hi_blocks.len());

        let unwind = |e: HipError, ranges: &[(usize, usize)]| {
            unsafe {
                for &(off, len) in ranges.iter().rev() {
                    let _ = (fns.unmap)(va + off as HipDeviceptr, len);
                }
                let _ = (fns.addr_free)(va, total);
            }
            e
        };

        for &(off, handle, bytes) in &snap.lo_blocks {
            if let Err(e) = unsafe { (fns.map)(va + off as HipDeviceptr, bytes, 0, handle, 0).ok() }
            {
                return Err(unwind(e, &mapped_ranges));
            }
            mapped_ranges.push((off, bytes));
        }

        let act = match PhysMem::new(&ctx.runtime, &fns, ctx.device, act_bytes, gran) {
            Ok(p) => p,
            Err(e) => return Err(unwind(e, &mapped_ranges)),
        };
        if let Err(e) =
            unsafe { (fns.map)(va + act_base as HipDeviceptr, act_bytes, 0, act.handle, 0).ok() }
        {
            return Err(unwind(e, &mapped_ranges));
        }
        mapped_ranges.push((act_base, act_bytes));
        drop(act);

        for &(off, handle, bytes) in &snap.hi_blocks {
            let map_off = hi_base + off;
            if let Err(e) =
                unsafe { (fns.map)(va + map_off as HipDeviceptr, bytes, 0, handle, 0).ok() }
            {
                return Err(unwind(e, &mapped_ranges));
            }
            mapped_ranges.push((map_off, bytes));
        }

        let access = HipMemAccessDesc {
            location: HipMemLocation {
                type_: HIP_MEM_LOCATION_TYPE_DEVICE,
                id: ctx.device,
            },
            flags: HIP_MEM_ACCESS_PROT_READWRITE,
        };
        if let Err(e) = unsafe { (fns.set_access)(va, total, &access, 1).ok() } {
            return Err(unwind(e, &mapped_ranges));
        }

        Ok(Self {
            _rt: ctx.runtime.clone(),
            fns,
            va,
            total,
            mapped_ranges,
            act_base,
            act_bytes,
            hi_base,
        })
    }

    #[inline]
    pub fn device_ptr(&self) -> HipDeviceptr {
        self.va
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total
    }
}

impl Drop for VirtualArena {
    fn drop(&mut self) {
        let _device = crate::device::device_lock();
        unsafe {
            for &(off, len) in self.mapped_ranges.iter().rev() {
                let _ = (self.fns.unmap)(self.va + off as HipDeviceptr, len);
            }
            let _ = (self.fns.addr_free)(self.va, self.total);
        }
    }
}

static SLOTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn slots_allocated() -> usize {
    SLOTS.load(std::sync::atomic::Ordering::Relaxed)
}

static OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn set_enabled_for_test(on: bool) {
    OVERRIDE.store(if on { 1 } else { 2 }, std::sync::atomic::Ordering::SeqCst);
}

/// True when `scope() != 0` and `RLX_ROCM_SHARED_PARAMS != "0"`.
pub fn enabled() -> bool {
    if scope() == 0 {
        return false;
    }
    match OVERRIDE.load(std::sync::atomic::Ordering::SeqCst) {
        1 => true,
        2 => false,
        _ => rlx_ir::env::var("RLX_ROCM_SHARED_PARAMS").as_deref() != Some("0"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vmm_abi_struct_sizes() {
        assert_eq!(std::mem::size_of::<HipMemLocation>(), 8);
        assert_eq!(std::mem::size_of::<HipMemAccessDesc>(), 12);
        assert_eq!(std::mem::size_of::<HipMemAllocationProp>(), 32);
    }

    #[test]
    fn scope_default_off_and_label_sets_nonzero() {
        let prev = scope();
        set_scope(0);
        assert!(!enabled());
        set_scope_from_label("rocm-vmem-test-model");
        assert_ne!(scope(), 0);
        assert!(enabled());
        set_scope(prev);
    }
}
