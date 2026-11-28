// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! NCCL device-resident collectives for CUDA (WideEP / TP Tier 2).
//!
//! Enabled with `--features nccl`. Mirrors the MLX seam in
//! `rlx-mlx/src/distributed.rs`: register a [`NcclComm`] under a group id, then
//! `collective.all_reduce` can run on-device instead of
//! `GPU→host→TCP→host→GPU`.
//!
//! Bootstrap: rank 0 creates [`new_nccl_id`], broadcasts [`id_to_bytes`] over
//! any transport, peers reconstruct with [`id_from_bytes`], then each rank
//! calls [`init_and_register`].
//!
//! **Hardware:** needs ≥2 NVIDIA GPUs (or multi-node) with libnccl. `libnccl`
//! is opened at run time — `libnccl.so.2` first, the name NCCL's runtime
//! ships under (the `libnccl2` package, NVIDIA's `nvidia-nccl-cu12` wheel),
//! then the development symlink `libnccl.so` — so a build with the feature
//! still loads where NCCL is absent, and calls fail with a clear error.
//! (cudarc's own NCCL loader searches `libnccl.so` and `libnccl.so.<major>`
//! only, and misses a runtime-only install.)

use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut};
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::{Arc, OnceLock, RwLock};

type RawComm = *mut c_void;
type FnGetUniqueId = unsafe extern "C" fn(*mut Id) -> c_int;
type FnCommInitRank = unsafe extern "C" fn(*mut RawComm, c_int, Id, c_int) -> c_int;
type FnAllReduce = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    RawComm,
    *mut c_void,
) -> c_int;
type FnAllGather =
    unsafe extern "C" fn(*const c_void, *mut c_void, usize, c_int, RawComm, *mut c_void) -> c_int;
type FnSend =
    unsafe extern "C" fn(*const c_void, usize, c_int, c_int, RawComm, *mut c_void) -> c_int;
type FnRecv = unsafe extern "C" fn(*mut c_void, usize, c_int, c_int, RawComm, *mut c_void) -> c_int;
type FnGroup = unsafe extern "C" fn() -> c_int;
type FnCommDestroy = unsafe extern "C" fn(RawComm) -> c_int;
type FnGetErrorString = unsafe extern "C" fn(c_int) -> *const c_char;
type FnGetVersion = unsafe extern "C" fn(*mut c_int) -> c_int;

/// `ncclFloat32`.
const FLOAT32: c_int = 7;

struct Nccl {
    _lib: libloading::Library,
    get_unique_id: FnGetUniqueId,
    comm_init_rank: FnCommInitRank,
    all_reduce: FnAllReduce,
    all_gather: FnAllGather,
    send: FnSend,
    recv: FnRecv,
    group_start: FnGroup,
    group_end: FnGroup,
    comm_destroy: FnCommDestroy,
    get_error_string: FnGetErrorString,
    get_version: FnGetVersion,
}

/// The library names tried, in order.
const LIB_NAMES: [&str; 2] = ["libnccl.so.2", "libnccl.so"];

fn nccl() -> Result<&'static Nccl, String> {
    static N: OnceLock<Result<Nccl, String>> = OnceLock::new();
    N.get_or_init(|| unsafe {
        let lib = LIB_NAMES
            .iter()
            .find_map(|p| libloading::Library::new(p).ok())
            .ok_or_else(|| {
                format!(
                    "libnccl not found (tried {LIB_NAMES:?}; install NCCL or put its lib \
                     directory on LD_LIBRARY_PATH)"
                )
            })?;
        macro_rules! sym {
            ($name:literal, $t:ty) => {
                *lib.get::<$t>($name)
                    .map_err(|e| format!("libnccl: {}: {e}", String::from_utf8_lossy($name)))?
            };
        }
        Ok(Nccl {
            get_unique_id: sym!(b"ncclGetUniqueId", FnGetUniqueId),
            comm_init_rank: sym!(b"ncclCommInitRank", FnCommInitRank),
            all_reduce: sym!(b"ncclAllReduce", FnAllReduce),
            all_gather: sym!(b"ncclAllGather", FnAllGather),
            send: sym!(b"ncclSend", FnSend),
            recv: sym!(b"ncclRecv", FnRecv),
            group_start: sym!(b"ncclGroupStart", FnGroup),
            group_end: sym!(b"ncclGroupEnd", FnGroup),
            comm_destroy: sym!(b"ncclCommDestroy", FnCommDestroy),
            get_error_string: sym!(b"ncclGetErrorString", FnGetErrorString),
            get_version: sym!(b"ncclGetVersion", FnGetVersion),
            _lib: lib,
        })
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn check(n: &Nccl, code: c_int, what: &str) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe { CStr::from_ptr((n.get_error_string)(code)) }.to_string_lossy();
    Err(format!("nccl {what}: {msg} ({code})"))
}

/// The loaded NCCL's version code (e.g. `23206` for 2.32.6), or why it does
/// not load.
pub fn nccl_version() -> Result<i32, String> {
    let n = nccl()?;
    let mut v: c_int = 0;
    check(n, unsafe { (n.get_version)(&mut v) }, "ncclGetVersion")?;
    Ok(v)
}

/// An NCCL unique id (`ncclUniqueId`, 128 bytes): rank 0 makes it, every
/// rank builds its communicator from it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Id {
    internal: [c_char; 128],
}

/// A registered NCCL communicator, bound to the stream its collectives run on.
pub struct NcclComm {
    comm: RawComm,
    rank: usize,
    world: usize,
    stream: Arc<CudaStream>,
}

impl NcclComm {
    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world_size(&self) -> usize {
        self.world
    }
}

// SAFETY: NCCL communicators may be used from any thread of the process
// with external synchronization; collectives run in CUDA stream order on the
// communicator's stream, and the registry hands out `Arc` clones only.
unsafe impl Send for NcclComm {}
unsafe impl Sync for NcclComm {}

impl Drop for NcclComm {
    fn drop(&mut self) {
        if let Ok(n) = nccl() {
            unsafe {
                let _ = (n.comm_destroy)(self.comm);
            }
        }
    }
}

fn comms() -> &'static RwLock<HashMap<u64, Arc<NcclComm>>> {
    static C: OnceLock<RwLock<HashMap<u64, Arc<NcclComm>>>> = OnceLock::new();
    C.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Create a fresh NCCL unique id (rank 0 only).
pub fn new_nccl_id() -> Result<Id, String> {
    let n = nccl()?;
    let mut id = Id { internal: [0; 128] };
    check(n, unsafe { (n.get_unique_id)(&mut id) }, "ncclGetUniqueId")?;
    Ok(id)
}

/// Serialize an NCCL id for transport bootstrap (128 bytes).
pub fn id_to_bytes(id: &Id) -> [u8; 128] {
    id.internal.map(|c| c as u8)
}

/// Reconstruct an NCCL id from bootstrap bytes.
pub fn id_from_bytes(bytes: &[u8; 128]) -> Id {
    Id {
        internal: bytes.map(|b| b as c_char),
    }
}

/// Build a communicator for this rank and register it under `group_id`.
pub fn init_and_register(
    group_id: u64,
    stream: Arc<CudaStream>,
    rank: usize,
    world_size: usize,
    id: Id,
) -> Result<Arc<NcclComm>, String> {
    let n = nccl()?;
    stream
        .context()
        .bind_to_thread()
        .map_err(|e| format!("nccl: binding the CUDA context: {e:?}"))?;
    let mut comm: RawComm = std::ptr::null_mut();
    check(
        n,
        unsafe { (n.comm_init_rank)(&mut comm, world_size as c_int, id, rank as c_int) },
        "ncclCommInitRank",
    )?;
    let arc = Arc::new(NcclComm {
        comm,
        rank,
        world: world_size,
        stream,
    });
    register_nccl_comm(group_id, arc.clone());
    Ok(arc)
}

/// Build and register this rank's communicator for `group_id` on the CUDA
/// context's default stream (the one the backend's executables run on), with
/// the NCCL id handed around by `share`: rank 0 calls it with `Some(its id)`,
/// every other rank with `None`, and each gets rank 0's id back — any host
/// transport will do (e.g. a broadcast over the group's `ProcessGroup`).
pub fn init_with_bootstrap(
    group_id: u64,
    rank: usize,
    world_size: usize,
    share: impl FnOnce(Option<[u8; 128]>) -> Result<[u8; 128], String>,
) -> Result<Arc<NcclComm>, String> {
    let ctx = crate::device::cuda_context().ok_or("no CUDA device")?;
    let mine = if rank == 0 {
        Some(id_to_bytes(&new_nccl_id()?))
    } else {
        None
    };
    let bytes = share(mine)?;
    init_and_register(
        group_id,
        ctx.default_stream(),
        rank,
        world_size,
        id_from_bytes(&bytes),
    )
}

/// Publish a communicator for in-graph collectives keyed by `group_id`.
pub fn register_nccl_comm(group_id: u64, comm: Arc<NcclComm>) {
    comms().write().unwrap().insert(group_id, comm);
}

/// Drop the communicator for `group_id`.
pub fn unregister_nccl_comm(group_id: u64) {
    comms().write().unwrap().remove(&group_id);
}

/// Look up a registered communicator.
pub fn lookup_nccl_comm(group_id: u64) -> Option<Arc<NcclComm>> {
    comms().read().unwrap().get(&group_id).cloned()
}

fn group_id_from_attrs(attrs: &[u8]) -> Option<u64> {
    attrs.get(..8)?.try_into().ok().map(u64::from_le_bytes)
}

/// `ncclRedOp_t` of an rlx-collectives all_reduce (`[group_id:u64][kind:u8]…`).
fn reduce_op_from_attrs(attrs: &[u8]) -> c_int {
    match attrs.get(8).copied().unwrap_or(0) {
        1 => 4, // Mean → ncclAvg
        2 => 2, // ncclMax
        3 => 3, // ncclMin
        _ => 0, // ncclSum
    }
}

/// Device-resident in-place all-reduce on `buff[off..off+len]`.
///
/// Returns `Ok(true)` if an NCCL comm handled it, `Ok(false)` if no comm is
/// registered (caller should host-fallback), `Err` on NCCL failure.
pub fn try_all_reduce_f32(
    buffer: &mut CudaSlice<f32>,
    off: usize,
    len: usize,
    attrs: &[u8],
) -> Result<bool, String> {
    let Some(gid) = group_id_from_attrs(attrs) else {
        return Ok(false);
    };
    let Some(comm) = lookup_nccl_comm(gid) else {
        return Ok(false);
    };
    if len == 0 {
        return Ok(true);
    }
    let n = nccl()?;
    let op = reduce_op_from_attrs(attrs);
    let mut view = buffer.slice_mut(off..off + len);
    let (ptr, _sync) = view.device_ptr_mut(&comm.stream);
    check(
        n,
        unsafe {
            (n.all_reduce)(
                ptr as *const c_void,
                ptr as *mut c_void,
                len,
                FLOAT32,
                op,
                comm.comm,
                comm.stream.cu_stream() as *mut c_void,
            )
        },
        "ncclAllReduce",
    )?;
    counted();
    Ok(true)
}

/// Device-resident all-gather: every rank's `in_len` elements at `in_off`,
/// concatenated in rank order into `out_off..out_off + out_len`
/// (`out_len == world · in_len`). `attrs` = `[group_id: u64][world: u32]`.
///
/// Returns `Ok(true)` if an NCCL comm handled it, `Ok(false)` if none is
/// registered (caller should host-fallback), `Err` on NCCL failure.
pub fn try_all_gather_f32(
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    in_off: usize,
    in_len: usize,
    out_off: usize,
    out_len: usize,
    attrs: &[u8],
) -> Result<bool, String> {
    let Some(gid) = group_id_from_attrs(attrs) else {
        return Ok(false);
    };
    let Some(comm) = lookup_nccl_comm(gid) else {
        return Ok(false);
    };
    if out_len != comm.world * in_len {
        return Err(format!(
            "nccl all_gather: output {out_len} != {} ranks × {in_len}",
            comm.world
        ));
    }
    if in_len == 0 {
        return Ok(true);
    }
    let n = nccl()?;
    // the send block may overlap the output, so stage it
    let mut send = stream
        .alloc_zeros::<f32>(in_len)
        .map_err(|e| format!("nccl all_gather staging: {e:?}"))?;
    stream
        .memcpy_dtod(&buffer.slice(in_off..in_off + in_len), &mut send)
        .map_err(|e| format!("nccl all_gather staging copy: {e:?}"))?;
    let (src, _s) = send.device_ptr(&comm.stream);
    let mut out = buffer.slice_mut(out_off..out_off + out_len);
    let (dst, _d) = out.device_ptr_mut(&comm.stream);
    check(
        n,
        unsafe {
            (n.all_gather)(
                src as *const c_void,
                dst as *mut c_void,
                in_len,
                FLOAT32,
                comm.comm,
                comm.stream.cu_stream() as *mut c_void,
            )
        },
        "ncclAllGather",
    )?;
    counted();
    Ok(true)
}

/// Equal-chunk device all-to-all via NCCL send/recv (WideEP pad path).
///
/// Returns `Ok(true)` if handled, `Ok(false)` if no comm registered.
pub fn try_all_to_all_equal_f32(
    send: &CudaSlice<f32>,
    recv: &mut CudaSlice<f32>,
    attrs: &[u8],
) -> Result<bool, String> {
    let Some(gid) = group_id_from_attrs(attrs) else {
        return Ok(false);
    };
    let Some(comm) = lookup_nccl_comm(gid) else {
        return Ok(false);
    };
    let (world, rank) = (comm.world, comm.rank);
    if send.len() != recv.len() || !send.len().is_multiple_of(world) {
        return Err(format!(
            "nccl all_to_all: len {} not divisible by world {world}",
            send.len()
        ));
    }
    let chunk = send.len() / world;
    if chunk == 0 {
        return Ok(true);
    }
    let n = nccl()?;
    let stream = &comm.stream;
    stream
        .memcpy_dtod(
            &send.slice(rank * chunk..(rank + 1) * chunk),
            &mut recv.slice_mut(rank * chunk..(rank + 1) * chunk),
        )
        .map_err(|e| format!("nccl all_to_all self copy: {e:?}"))?;
    let (sp, _s) = send.device_ptr(stream);
    let (rp, _r) = recv.device_ptr_mut(stream);
    let cs = stream.cu_stream() as *mut c_void;
    let at = |base: u64, peer: usize| (base + (peer * chunk * 4) as u64) as *mut c_void;
    check(n, unsafe { (n.group_start)() }, "ncclGroupStart")?;
    let mut res = Ok(());
    for peer in (0..world).filter(|&p| p != rank) {
        res = res.and_then(|()| {
            check(
                n,
                unsafe { (n.send)(at(sp, peer), chunk, FLOAT32, peer as c_int, comm.comm, cs) },
                &format!("ncclSend→{peer}"),
            )
        });
        res = res.and_then(|()| {
            check(
                n,
                unsafe { (n.recv)(at(rp, peer), chunk, FLOAT32, peer as c_int, comm.comm, cs) },
                &format!("ncclRecv←{peer}"),
            )
        });
    }
    check(n, unsafe { (n.group_end)() }, "ncclGroupEnd")?;
    res?;
    Ok(true)
}

static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many collectives NCCL has run in this process (for tests and logs).
pub fn calls() -> u64 {
    CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

fn counted() {
    CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Whether this build includes the `nccl` cargo feature.
pub const NCCL_FEATURE: bool = true;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_bytes_roundtrip() {
        let id = match new_nccl_id() {
            Ok(id) => id,
            Err(e) => {
                eprintln!("skip id_bytes_roundtrip: {e}");
                return;
            }
        };
        let bytes = id_to_bytes(&id);
        let back = id_from_bytes(&bytes);
        assert_eq!(id_to_bytes(&back), bytes);
    }

    #[test]
    fn registry_empty_lookup() {
        assert!(lookup_nccl_comm(0xDEAD_BEEF).is_none());
        unregister_nccl_comm(0xDEAD_BEEF);
    }

    #[test]
    fn feature_flag_is_on() {
        const { assert!(NCCL_FEATURE) };
    }
}
