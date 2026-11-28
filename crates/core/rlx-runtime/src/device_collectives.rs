// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Device-resident collectives for a process group: NCCL on CUDA (`nccl`
//! feature), RCCL on ROCm (`rccl` feature). Once [`init`] succeeds, every
//! in-graph `collective.all_reduce` / `all_gather` / `all_to_all` of that
//! group id runs GPU-to-GPU instead of GPU → host → transport → host → GPU.
//!
//! All ranks call [`init`] together. They first agree (one host all-reduce)
//! that every rank runs on the same device-collective backend; a mixed group
//! (a CPU or Metal rank beside CUDA ones) keeps the host collectives, and
//! `init` returns `Ok(Backend::Host)` on every rank alike.
//!
//! Each CUDA / ROCm process drives one GPU (`CUDA_VISIBLE_DEVICES` /
//! `HIP_VISIBLE_DEVICES` per process), so a node with eight GPUs runs eight
//! ranks, as `torchrun` does.

use crate::Device;
use rlx_driver::ProcessGroup;

/// Which collectives a group ended up with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// Host collectives over the group's transport.
    Host,
    /// NCCL (CUDA).
    Nccl,
    /// RCCL (ROCm).
    Rccl,
}

fn code(device: Device) -> u32 {
    match device {
        #[cfg(feature = "nccl")]
        Device::Cuda => 1,
        #[cfg(feature = "rccl")]
        Device::Rocm => 2,
        _ => 0,
    }
}

/// Set up device collectives for the group registered as `group_id`, whose
/// transport is `group`, with this rank on `device`. Every rank must call
/// this at the same point.
pub fn init(group_id: u64, group: &ProcessGroup, device: Device) -> Result<Backend, String> {
    let world = group.world_size() as usize;
    let rank = group.rank() as usize;
    if world <= 1 {
        return Ok(Backend::Host);
    }
    // agree: every rank's backend code, summed per slot
    let mut codes = vec![0f32; world];
    codes[rank] = code(device) as f32;
    group
        .all_reduce(&mut codes, rlx_driver::ReduceKind::Sum)
        .map_err(|e| format!("device collectives: agreeing backends: {e}"))?;
    let first = codes[0] as u32;
    if first == 0 || codes.iter().any(|&c| c as u32 != first) {
        return Ok(Backend::Host);
    }
    // rank 0's 128-byte id, broadcast as one byte per f32 (exact)
    let share = |mine: Option<[u8; 128]>| -> Result<[u8; 128], String> {
        let mut buf = vec![0f32; 128];
        if let Some(b) = mine {
            for (d, s) in buf.iter_mut().zip(b) {
                *d = f32::from(s);
            }
        }
        group
            .all_reduce(&mut buf, rlx_driver::ReduceKind::Sum)
            .map_err(|e| format!("device collectives: sharing the id: {e}"))?;
        let mut out = [0u8; 128];
        for (d, s) in out.iter_mut().zip(buf) {
            *d = s as u8;
        }
        Ok(out)
    };
    let _ = &share;
    match first {
        #[cfg(feature = "nccl")]
        1 => {
            rlx_cuda::distributed::init_with_bootstrap(group_id, rank, world, share)?;
            Ok(Backend::Nccl)
        }
        #[cfg(feature = "rccl")]
        2 => {
            rlx_rocm::rccl::init_with_bootstrap(group_id, rank, world, share)?;
            Ok(Backend::Rccl)
        }
        _ => {
            let _ = group_id;
            Ok(Backend::Host)
        }
    }
}

/// Drop the device communicator of `group_id` (no-op without one).
pub fn release(group_id: u64) {
    #[cfg(feature = "nccl")]
    rlx_cuda::distributed::unregister_nccl_comm(group_id);
    #[cfg(feature = "rccl")]
    rlx_rocm::rccl::unregister(group_id);
    let _ = group_id;
}
