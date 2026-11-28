// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RCCL device-resident collectives for ROCm (`rccl` feature): the ROCm
//! counterpart of `rlx-cuda`'s NCCL seam. Register a communicator under a
//! group id ([`init_with_bootstrap`]) and the in-graph
//! `collective.all_reduce` / `collective.all_gather` of that group run
//! GPU-to-GPU on the context's default stream instead of through the host.
//!
//! `librccl` is opened at run time (it exports the `nccl*` C API), so a build
//! with the feature still loads where RCCL is not installed; [`init_with_bootstrap`]
//! then fails with a clear error.

use crate::hip::HipDeviceptr;
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::{Arc, OnceLock, RwLock};

#[repr(C)]
#[derive(Clone, Copy)]
struct UniqueId {
    internal: [c_char; 128],
}

type Comm = *mut c_void;
type FnGetUniqueId = unsafe extern "C" fn(*mut UniqueId) -> c_int;
type FnCommInitRank = unsafe extern "C" fn(*mut Comm, c_int, UniqueId, c_int) -> c_int;
type FnAllReduce = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    Comm,
    *mut c_void,
) -> c_int;
type FnAllGather =
    unsafe extern "C" fn(*const c_void, *mut c_void, usize, c_int, Comm, *mut c_void) -> c_int;
type FnCommDestroy = unsafe extern "C" fn(Comm) -> c_int;
type FnGetErrorString = unsafe extern "C" fn(c_int) -> *const c_char;

/// `ncclFloat32`.
const FLOAT32: c_int = 7;

struct Rccl {
    _lib: libloading::Library,
    get_unique_id: FnGetUniqueId,
    comm_init_rank: FnCommInitRank,
    all_reduce: FnAllReduce,
    all_gather: FnAllGather,
    comm_destroy: FnCommDestroy,
    get_error_string: FnGetErrorString,
}

fn rccl() -> Result<&'static Rccl, String> {
    static R: OnceLock<Result<Rccl, String>> = OnceLock::new();
    R.get_or_init(|| unsafe {
        let lib = ["librccl.so.1", "librccl.so", "/opt/rocm/lib/librccl.so"]
            .iter()
            .find_map(|p| libloading::Library::new(p).ok())
            .ok_or("librccl not found (install RCCL)")?;
        macro_rules! sym {
            ($name:literal, $t:ty) => {
                *lib.get::<$t>($name)
                    .map_err(|e| format!("librccl: {}: {e}", String::from_utf8_lossy($name)))?
            };
        }
        Ok(Rccl {
            get_unique_id: sym!(b"ncclGetUniqueId", FnGetUniqueId),
            comm_init_rank: sym!(b"ncclCommInitRank", FnCommInitRank),
            all_reduce: sym!(b"ncclAllReduce", FnAllReduce),
            all_gather: sym!(b"ncclAllGather", FnAllGather),
            comm_destroy: sym!(b"ncclCommDestroy", FnCommDestroy),
            get_error_string: sym!(b"ncclGetErrorString", FnGetErrorString),
            _lib: lib,
        })
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn check(r: &Rccl, code: c_int, what: &str) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe { CStr::from_ptr((r.get_error_string)(code)) }.to_string_lossy();
    Err(format!("rccl {what}: {msg} ({code})"))
}

/// A registered RCCL communicator.
pub struct RcclComm {
    comm: Comm,
    world: usize,
}

unsafe impl Send for RcclComm {}
unsafe impl Sync for RcclComm {}

impl Drop for RcclComm {
    fn drop(&mut self) {
        if let Ok(r) = rccl() {
            unsafe {
                let _ = (r.comm_destroy)(self.comm);
            }
        }
    }
}

fn comms() -> &'static RwLock<HashMap<u64, Arc<RcclComm>>> {
    static C: OnceLock<RwLock<HashMap<u64, Arc<RcclComm>>>> = OnceLock::new();
    C.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Build and register this rank's communicator for `group_id`. `share` hands
/// rank 0's 128-byte id around: rank 0 calls it with `Some(its id)`, the
/// others with `None`, and every rank gets rank 0's id back.
pub fn init_with_bootstrap(
    group_id: u64,
    rank: usize,
    world: usize,
    share: impl FnOnce(Option<[u8; 128]>) -> Result<[u8; 128], String>,
) -> Result<Arc<RcclComm>, String> {
    let r = rccl()?;
    crate::device::rocm_context().ok_or("no ROCm device")?;
    let mine = if rank == 0 {
        let mut id = UniqueId { internal: [0; 128] };
        check(r, unsafe { (r.get_unique_id)(&mut id) }, "ncclGetUniqueId")?;
        Some(id.internal.map(|c| c as u8))
    } else {
        None
    };
    let bytes = share(mine)?;
    let id = UniqueId {
        internal: bytes.map(|b| b as c_char),
    };
    let mut comm: Comm = std::ptr::null_mut();
    check(
        r,
        unsafe { (r.comm_init_rank)(&mut comm, world as c_int, id, rank as c_int) },
        "ncclCommInitRank",
    )?;
    let c = Arc::new(RcclComm { comm, world });
    comms().write().unwrap().insert(group_id, c.clone());
    Ok(c)
}

static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many collectives RCCL has run in this process (for tests and logs).
pub fn calls() -> u64 {
    CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Drop the communicator of `group_id`.
pub fn unregister(group_id: u64) {
    comms().write().unwrap().remove(&group_id);
}

fn lookup(attrs: &[u8]) -> Option<Arc<RcclComm>> {
    let gid = u64::from_le_bytes(attrs.get(..8)?.try_into().ok()?);
    comms().read().unwrap().get(&gid).cloned()
}

/// Run `collective.all_reduce` / `collective.all_gather` on the device when
/// the group has a communicator. Returns `false` when it has none (the
/// caller uses the host path). Panics on an RCCL error: every rank must take
/// the same path, so falling back on one rank alone would hang the others.
#[allow(clippy::too_many_arguments)]
pub fn try_collective(
    ctx: &crate::device::RocmContext,
    base: HipDeviceptr,
    name: &str,
    in_off: usize,
    in_len: usize,
    out_off: usize,
    out_len: usize,
    attrs: &[u8],
) -> bool {
    let Some(comm) = lookup(attrs) else {
        return false;
    };
    let Ok(r) = rccl() else {
        return false;
    };
    let at = |off: usize| (base + (off * 4) as u64) as *mut c_void;
    let stream = ctx.default_stream;
    let res = match name {
        "collective.all_reduce" | "collective.reduce_from_parallel" => {
            let op = match attrs.get(8).copied().unwrap_or(0) {
                1 => 4, // Mean → ncclAvg
                2 => 2, // ncclMax
                3 => 3, // ncclMin
                _ => 0, // ncclSum
            };
            let n = in_len.min(out_len);
            check(
                r,
                unsafe {
                    (r.all_reduce)(at(in_off), at(out_off), n, FLOAT32, op, comm.comm, stream)
                },
                "ncclAllReduce",
            )
        }
        "collective.all_gather" => {
            if out_len != comm.world * in_len {
                panic!(
                    "rlx-rocm: RCCL all_gather: output {out_len} != {} ranks × {in_len}",
                    comm.world
                );
            }
            // the send block may overlap the output: stage it
            let staged = crate::hip::HipBuffer::<f32>::alloc_zeros(&ctx.runtime, in_len.max(1))
                .unwrap_or_else(|e| panic!("rlx-rocm: RCCL all_gather staging: {e:?}"));
            unsafe {
                let _ = (ctx.runtime.hip_stream_sync)(stream);
                let _ = (ctx.runtime.hip_memcpy_dtod)(
                    staged.ptr,
                    base + (in_off * 4) as u64,
                    in_len * 4,
                );
            }
            let res = check(
                r,
                unsafe {
                    (r.all_gather)(
                        staged.ptr as *const c_void,
                        at(out_off),
                        in_len,
                        FLOAT32,
                        comm.comm,
                        stream,
                    )
                },
                "ncclAllGather",
            );
            unsafe {
                let _ = (ctx.runtime.hip_stream_sync)(stream);
            }
            res
        }
        _ => return false,
    };
    if let Err(e) = res {
        panic!("rlx-rocm: {e}");
    }
    CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    unsafe {
        let _ = (ctx.runtime.hip_stream_sync)(stream);
    }
    true
}
