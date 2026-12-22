// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! rlx-nvrm — NVIDIA direct: a userspace driver over the nvidia.ko
//! resource-manager (RM) ioctls, with no `libcuda`.
//!
//! `rlx-cuda` goes through the CUDA driver library, which owns memory, queues
//! and launches and costs microseconds of host work per kernel. This crate
//! speaks to the kernel module directly — the same seam `libcuda` sits on — so
//! allocation, GPFIFO submission and QMD launch descriptors are ours. Kernels
//! are still CUDA C → PTX → SASS (NVRTC + `ptxas`, see `rlx-egpu::aot`); only
//! the driver library is removed. The kernel module stays, so `rlx-cuda` runs
//! beside this crate for parity.
//!
//! ## Stages
//!
//! | Stage | State |
//! |-------|-------|
//! | Control device, version handshake, card table, root client, GPU ids | complete — [`probe`] |
//! | `NV01_DEVICE_0` / `NV20_SUBDEVICE_0`, `/dev/nvidia<N>` register-fd | complete — `rm::Client::open_gpu` |
//! | UVM VA space, VRAM + sysmem allocation, unified CPU/GPU mappings | complete — `mem::VaSpace` |
//! | Compute channel (GPFIFO, USERD doorbell), semaphores | complete — `channel::Channel` |
//! | Cubin load + QMD launch (GA10x `C7C0`, Ada `C9C0`, …) | not started |
//! | Graph executor on `rlx-gpu-kernels` | not started |
//!
//! [`SUPPORTED_OPS`] stays empty until the executor stage: a backend that
//! cannot run a graph does not claim ops.
//!
//! ## ABI stability
//!
//! The RM ioctl interface is not a public API. [`abi`] pins every structure
//! size in tests and [`probe`] reports the module version, so a driver branch
//! that moves a layout is caught by name rather than by a corrupt reply.

pub mod abi;
#[cfg(target_os = "linux")]
pub mod channel;
#[cfg(target_os = "linux")]
pub mod mem;
#[cfg(target_os = "linux")]
pub mod rm;

/// Ops this backend can lower. Empty: there is no execution path yet.
pub const SUPPORTED_OPS: &[rlx_ir::OpKind] = &[];

/// Why an RM step could not proceed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NvrmError {
    /// No NVIDIA kernel module on this host.
    Unsupported(String),
    /// open/ioctl failed at the OS level.
    Io(String),
    /// The module rejected this RM API version.
    Version(String),
    /// RM returned a non-`NV_OK` status. `code` is the class for `alloc`, the
    /// command for `control`, the handle for `free`.
    Rm {
        call: &'static str,
        code: u32,
        status: u32,
    },
}

impl std::fmt::Display for NvrmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NvrmError::Unsupported(m) => write!(f, "nvrm unsupported here: {m}"),
            NvrmError::Io(m) => write!(f, "nvrm I/O: {m}"),
            NvrmError::Version(v) => {
                write!(f, "nvrm: kernel module {v} rejected the RM API version")
            }
            NvrmError::Rm { call, code, status } => {
                write!(f, "nvrm: RM {call} {code:#x} returned status {status:#x}")
            }
        }
    }
}

impl std::error::Error for NvrmError {}

/// One GPU as the kernel module and RM see it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    pub gpu_id: u32,
    /// `/dev/nvidia<minor>`.
    pub minor: u32,
    pub pci_domain: u32,
    pub pci_bus: u8,
    pub pci_slot: u8,
    pub pci_function: u8,
    pub vendor_id: u16,
    pub device_id: u16,
    /// BAR0 (registers).
    pub reg_address: u64,
    pub reg_size: u64,
    /// BAR1 (framebuffer aperture).
    pub fb_address: u64,
    pub fb_size: u64,
    /// Device instance for `NV01_DEVICE_0`, once attached.
    pub device_instance: Option<u32>,
    /// Marketing name, read through the subdevice.
    pub name: Option<String>,
    /// Newest compute class the device offers (see `abi::COMPUTE_CLASSES`).
    pub compute_class: Option<u32>,
}

/// What [`probe`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Probe {
    pub driver_version: String,
    pub gpus: Vec<GpuInfo>,
}

/// Open the control device, check the RM API version, list cards, allocate a
/// root client, attach the probed GPUs, then open each one (device +
/// subdevice) and read its name and compute class.
#[cfg(target_os = "linux")]
pub fn probe() -> Result<Probe, NvrmError> {
    let ctl = rm::Ctl::open()?;
    let cards = ctl.card_info()?;
    let client = ctl.client()?;
    let probed = client.probed_gpu_ids()?;
    ctl.attach_gpus(&probed)?;

    let mut gpus = Vec::with_capacity(cards.len());
    for c in &cards {
        let device_instance = if probed.contains(&c.gpu_id) {
            Some(client.id_info(c.gpu_id)?.device_instance)
        } else {
            None
        };
        let (name, compute_class) = match device_instance {
            Some(inst) => {
                let gpu = client.open_gpu(c.minor_number, inst)?;
                (Some(gpu.name()?), gpu.compute_class()?)
            }
            None => (None, None),
        };
        gpus.push(GpuInfo {
            gpu_id: c.gpu_id,
            minor: c.minor_number,
            pci_domain: c.pci_info.domain,
            pci_bus: c.pci_info.bus,
            pci_slot: c.pci_info.slot,
            pci_function: c.pci_info.function,
            vendor_id: c.pci_info.vendor_id,
            device_id: c.pci_info.device_id,
            reg_address: c.reg_address,
            reg_size: c.reg_size,
            fb_address: c.fb_address,
            fb_size: c.fb_size,
            device_instance,
            name,
            compute_class,
        });
    }
    Ok(Probe {
        driver_version: ctl.driver_version().to_owned(),
        gpus,
    })
}
