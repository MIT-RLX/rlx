// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Issuing RM ioctls on `/dev/nvidiactl`.
//!
//! [`Ctl`] owns the control-device fd and performs the version handshake on
//! open; [`Client`] is an `NV01_ROOT_CLIENT` handle freed on drop; [`Gpu`] is a
//! registered `/dev/nvidia<N>` plus the `NV01_DEVICE_0` / `NV20_SUBDEVICE_0`
//! pair under that client. Everything later stages allocate (VA spaces,
//! memory, channels) hangs off those handles through [`Ctl::alloc`] /
//! [`Ctl::control`].

use std::cell::Cell;
use std::ffi::{CStr, CString};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

use crate::NvrmError;
use crate::abi::*;

/// An open `/dev/nvidiactl` that passed the RM API version check.
pub struct Ctl {
    fd: OwnedFd,
    version: String,
}

impl Ctl {
    /// Open the control device and check the RM API version against the
    /// loaded kernel module.
    pub fn open() -> Result<Self, NvrmError> {
        let fd = open_rw(c"/dev/nvidiactl")?;
        let mut ctl = Ctl {
            fd,
            version: String::new(),
        };
        ctl.version = ctl.check_version()?;
        Ok(ctl)
    }

    /// The control fd, for interfaces (UVM) that name it as the RM owner.
    pub fn raw_fd(&self) -> i32 {
        self.fd.as_raw_fd()
    }

    /// Open `/dev/nvidia<minor>` and register it against this control fd.
    pub fn open_device_fd(&self, minor: u32) -> Result<OwnedFd, NvrmError> {
        let path = CString::new(format!("/dev/nvidia{minor}")).expect("no NUL in device path");
        let dev = open_rw(&path)?;
        let mut reg = NvRegisterFd {
            ctl_fd: self.fd.as_raw_fd(),
        };
        ioctl_fd(
            dev.as_raw_fd(),
            NV_ESC_REGISTER_FD,
            (&mut reg as *mut NvRegisterFd).cast(),
            std::mem::size_of::<NvRegisterFd>(),
        )?;
        Ok(dev)
    }

    /// `NV_ESC_RM_MAP_MEMORY`: prepare a CPU mapping of `length` bytes of
    /// `h_memory` on `dev_fd`, which the caller then `mmap`s at offset 0.
    /// `dev_fd` is a fresh fd per mapping: a registered `/dev/nvidia<N>` for
    /// VRAM, a new `/dev/nvidiactl` for system memory.
    pub fn map_memory(
        &self,
        dev_fd: i32,
        h_client: u32,
        h_device: u32,
        h_memory: u32,
        length: u64,
        flags: u32,
    ) -> Result<(), NvrmError> {
        let mut p = Nvos33WithFd {
            params: Nvos33 {
                h_client,
                h_device,
                h_memory,
                length,
                flags,
                ..Default::default()
            },
            fd: dev_fd,
        };
        self.ioctl(NV_ESC_RM_MAP_MEMORY, &mut p)?;
        rm_status("map_memory", h_memory, p.params.status)
    }

    /// The kernel module's version string (`595.112.07`, …).
    pub fn driver_version(&self) -> &str {
        &self.version
    }

    /// Query the module's version string, then hand it back as a strict check.
    /// The query reply is what the module will accept, so the strict step only
    /// fails if the module refuses this ABI outright.
    fn check_version(&self) -> Result<String, NvrmError> {
        let mut v = NvRmApiVersion {
            cmd: NV_RM_API_VERSION_CMD_QUERY,
            reply: 0,
            version_string: [0; NV_RM_API_VERSION_STRING_LENGTH],
        };
        self.ioctl(NV_ESC_CHECK_VERSION_STR, &mut v)?;
        let len = v
            .version_string
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(v.version_string.len());
        let version = String::from_utf8_lossy(&v.version_string[..len]).into_owned();

        v.cmd = NV_RM_API_VERSION_CMD_STRICT;
        v.reply = 0;
        self.ioctl(NV_ESC_CHECK_VERSION_STR, &mut v)?;
        if v.reply != NV_RM_API_VERSION_REPLY_RECOGNIZED {
            return Err(NvrmError::Version(version));
        }
        Ok(version)
    }

    /// Every GPU the module has bound, valid entries only.
    pub fn card_info(&self) -> Result<Vec<NvCardInfo>, NvrmError> {
        let mut table = [NvCardInfo::default(); NV_MAX_DEVICES];
        self.ioctl(NV_ESC_CARD_INFO, &mut table)?;
        Ok(table.into_iter().filter(|c| c.valid != 0).collect())
    }

    /// Attach GPUs to this fd. Brings a runtime-suspended GPU up, so this can
    /// take hundreds of milliseconds on a laptop dGPU.
    pub fn attach_gpus(&self, gpu_ids: &[u32]) -> Result<(), NvrmError> {
        let mut ids = gpu_ids.to_vec();
        self.ioctl_raw(
            NV_ESC_ATTACH_GPUS_TO_FD,
            ids.as_mut_ptr().cast(),
            std::mem::size_of_val(ids.as_slice()),
        )
    }

    /// Allocate a root client.
    pub fn client(&self) -> Result<Client<'_>, NvrmError> {
        let handle = self.alloc(0, 0, 0, NV01_ROOT_CLIENT, None::<&mut ()>)?;
        Ok(Client {
            ctl: self,
            handle,
            next_handle: Cell::new(FIRST_OBJECT_HANDLE),
        })
    }

    /// `NV_ESC_RM_ALLOC`. `h_new == 0` lets RM pick the handle.
    pub fn alloc<P>(
        &self,
        h_root: u32,
        h_parent: u32,
        h_new: u32,
        class: u32,
        params: Option<&mut P>,
    ) -> Result<u32, NvrmError> {
        let (ptr, size) = param_ptr(params);
        let mut p = Nvos21 {
            h_root,
            h_object_parent: h_parent,
            h_object_new: h_new,
            h_class: class,
            p_alloc_parms: ptr,
            params_size: size,
            status: 0,
        };
        self.ioctl(NV_ESC_RM_ALLOC, &mut p)?;
        rm_status("alloc", class, p.status)?;
        Ok(p.h_object_new)
    }

    /// `NV_ESC_RM_FREE`. RM answers `NV_OK` for a handle it does not know, so
    /// success does not prove the object existed.
    pub fn free(&self, h_root: u32, h_parent: u32, h_object: u32) -> Result<(), NvrmError> {
        let mut p = Nvos00 {
            h_root,
            h_object_parent: h_parent,
            h_object_old: h_object,
            status: 0,
        };
        self.ioctl(NV_ESC_RM_FREE, &mut p)?;
        rm_status("free", h_object, p.status)
    }

    /// `NV_ESC_RM_CONTROL` on `h_object`.
    pub fn control<P>(
        &self,
        h_client: u32,
        h_object: u32,
        cmd: u32,
        params: &mut P,
    ) -> Result<(), NvrmError> {
        let (ptr, size) = param_ptr(Some(params));
        let mut p = Nvos54 {
            h_client,
            h_object,
            cmd,
            flags: 0,
            params: ptr,
            params_size: size,
            status: 0,
        };
        self.ioctl(NV_ESC_RM_CONTROL, &mut p)?;
        rm_status("control", cmd, p.status)
    }

    fn ioctl<T>(&self, nr: u8, arg: &mut T) -> Result<(), NvrmError> {
        self.ioctl_raw(nr, (arg as *mut T).cast(), std::mem::size_of::<T>())
    }

    fn ioctl_raw(&self, nr: u8, arg: *mut libc::c_void, size: usize) -> Result<(), NvrmError> {
        ioctl_fd(self.fd.as_raw_fd(), nr, arg, size)
    }
}

/// First handle this crate assigns under a client. RM accepts any nonzero
/// handle that is unique within the client; the client's own handle is chosen
/// by RM, so objects below it are numbered from a range of our own.
const FIRST_OBJECT_HANDLE: u32 = 0xcf00_0000;

/// An `NV01_ROOT_CLIENT`, freed on drop.
pub struct Client<'a> {
    ctl: &'a Ctl,
    handle: u32,
    next_handle: Cell<u32>,
}

impl<'a> Client<'a> {
    pub fn handle(&self) -> u32 {
        self.handle
    }

    pub fn ctl(&self) -> &'a Ctl {
        self.ctl
    }

    /// A fresh object handle, unique within this client.
    pub fn new_handle(&self) -> u32 {
        let h = self.next_handle.get();
        self.next_handle.set(h + 1);
        h
    }

    /// Open `/dev/nvidia<minor>`, register it against the control fd, and
    /// allocate the device and subdevice objects for `device_instance`
    /// (from [`Client::id_info`]). The GPU must already be attached.
    pub fn open_gpu(&self, minor: u32, device_instance: u32) -> Result<Gpu<'_, 'a>, NvrmError> {
        let dev = self.ctl.open_device_fd(minor)?;

        let mut dp = Nv0080AllocParameters {
            device_id: device_instance,
            h_client_share: self.handle,
            va_mode: NV_DEVICE_ALLOCATION_VAMODE_MULTIPLE_VASPACES,
            ..Default::default()
        };
        let device = self.ctl.alloc(
            self.handle,
            self.handle,
            self.new_handle(),
            NV01_DEVICE_0,
            Some(&mut dp),
        )?;

        let mut sp = Nv2080AllocParameters { sub_device_id: 0 };
        let subdevice = match self.ctl.alloc(
            self.handle,
            device,
            self.new_handle(),
            NV20_SUBDEVICE_0,
            Some(&mut sp),
        ) {
            Ok(h) => h,
            Err(e) => {
                let _ = self.ctl.free(self.handle, self.handle, device);
                return Err(e);
            }
        };

        Ok(Gpu {
            client: self,
            minor,
            _dev: dev,
            device,
            subdevice,
        })
    }

    /// `NV0000_CTRL_CMD_GPU_GET_PROBED_IDS` — GPU ids the module has probed,
    /// whether or not they are attached yet.
    pub fn probed_gpu_ids(&self) -> Result<Vec<u32>, NvrmError> {
        let mut p = Nv0000GpuGetProbedIds {
            gpu_ids: [NV0000_CTRL_GPU_INVALID_ID; NV0000_CTRL_GPU_MAX_GPUS],
            excluded_gpu_ids: [NV0000_CTRL_GPU_INVALID_ID; NV0000_CTRL_GPU_MAX_GPUS],
            gpu_flags: [0; NV0000_CTRL_GPU_MAX_GPUS],
        };
        self.ctl.control(
            self.handle,
            self.handle,
            NV0000_CTRL_CMD_GPU_GET_PROBED_IDS,
            &mut p,
        )?;
        Ok(p.gpu_ids
            .into_iter()
            .filter(|&id| id != NV0000_CTRL_GPU_INVALID_ID)
            .collect())
    }

    /// `NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2` for an attached GPU — yields the
    /// device instance an `NV01_DEVICE_0` allocation needs.
    pub fn id_info(&self, gpu_id: u32) -> Result<Nv0000GpuGetIdInfoV2, NvrmError> {
        let mut p = Nv0000GpuGetIdInfoV2 {
            gpu_id,
            ..Default::default()
        };
        self.ctl.control(
            self.handle,
            self.handle,
            NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2,
            &mut p,
        )?;
        Ok(p)
    }
}

/// One GPU opened under a [`Client`]: the registered `/dev/nvidia<N>` fd and
/// the device/subdevice handles. Both objects are freed on drop.
pub struct Gpu<'c, 'a> {
    client: &'c Client<'a>,
    minor: u32,
    /// Keeps the device node open and registered for the objects' lifetime.
    _dev: OwnedFd,
    device: u32,
    subdevice: u32,
}

impl Gpu<'_, '_> {
    /// `NV01_DEVICE_0` handle.
    pub fn device(&self) -> u32 {
        self.device
    }

    /// `NV20_SUBDEVICE_0` handle.
    pub fn subdevice(&self) -> u32 {
        self.subdevice
    }

    /// The client the device and subdevice belong to.
    pub fn client(&self) -> &Client<'_> {
        self.client
    }

    /// A fresh registered `/dev/nvidia<N>` fd for this GPU. RM binds one CPU
    /// mapping to an fd at a time, so every VRAM `mmap` needs its own.
    pub fn open_device_fd(&self) -> Result<OwnedFd, NvrmError> {
        self.client.ctl.open_device_fd(self.minor)
    }

    /// `NV2080_CTRL_CMD_GPU_GET_GID_INFO` in binary form — the 16-byte UUID
    /// UVM identifies the GPU by.
    pub fn uuid(&self) -> Result<NvUuid, NvrmError> {
        let mut p = Nv2080GpuGetGidInfo {
            index: 0,
            flags: NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_BINARY,
            length: 16,
            data: [0; NV2080_GPU_MAX_GID_LENGTH],
        };
        self.client.ctl.control(
            self.client.handle,
            self.subdevice,
            NV2080_CTRL_CMD_GPU_GET_GID_INFO,
            &mut p,
        )?;
        if p.length != 16 {
            return Err(NvrmError::Io(format!(
                "GPU UUID came back {} bytes, not 16",
                p.length
            )));
        }
        let mut uuid = [0; 16];
        uuid.copy_from_slice(&p.data[..16]);
        Ok(uuid)
    }

    /// `NV2080_CTRL_CMD_GPU_GET_NAME_STRING`.
    pub fn name(&self) -> Result<String, NvrmError> {
        let mut p = Nv2080GpuGetNameString {
            gpu_name_string_flags: 0,
            ascii: [0; NV2080_GPU_MAX_NAME_STRING_LENGTH],
        };
        self.client.ctl.control(
            self.client.handle,
            self.subdevice,
            NV2080_CTRL_CMD_GPU_GET_NAME_STRING,
            &mut p,
        )?;
        let len = p
            .ascii
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(p.ascii.len());
        Ok(String::from_utf8_lossy(&p.ascii[..len]).into_owned())
    }

    /// `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2` — every class the device can
    /// allocate.
    pub fn classes(&self) -> Result<Vec<u32>, NvrmError> {
        let mut p = Nv0080GpuGetClasslistV2 {
            num_classes: 0,
            class_list: [0; NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE],
        };
        self.client.ctl.control(
            self.client.handle,
            self.device,
            NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2,
            &mut p,
        )?;
        let n = (p.num_classes as usize).min(NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE);
        Ok(p.class_list[..n].to_vec())
    }

    /// The newest compute class in [`COMPUTE_CLASSES`] this device offers.
    pub fn compute_class(&self) -> Result<Option<u32>, NvrmError> {
        let classes = self.classes()?;
        Ok(COMPUTE_CLASSES
            .iter()
            .rev()
            .copied()
            .find(|c| classes.contains(c)))
    }
}

impl Gpu<'_, '_> {
    /// Free the subdevice and device, reporting the first RM failure. `Drop`
    /// does the same but has to discard errors.
    pub fn close(mut self) -> Result<(), NvrmError> {
        self.free_objects()
    }

    fn free_objects(&mut self) -> Result<(), NvrmError> {
        let ctl = self.client.ctl;
        let h = self.client.handle;
        if self.subdevice != 0 {
            ctl.free(h, self.device, self.subdevice)?;
            self.subdevice = 0;
        }
        if self.device != 0 {
            ctl.free(h, h, self.device)?;
            self.device = 0;
        }
        Ok(())
    }
}

impl Drop for Gpu<'_, '_> {
    fn drop(&mut self) {
        let _ = self.free_objects();
    }
}

impl Drop for Client<'_> {
    fn drop(&mut self) {
        // Closing the fd frees it as well; a failure here leaks nothing.
        let _ = self.ctl.free(self.handle, self.handle, self.handle);
    }
}

pub(crate) fn open_rw(path: &CStr) -> Result<OwnedFd, NvrmError> {
    // SAFETY: `path` is NUL-terminated; the returned fd is checked before use.
    let fd = unsafe { libc::open(path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        return Err(match err.kind() {
            std::io::ErrorKind::NotFound => NvrmError::Unsupported(format!(
                "{} absent — nvidia kernel module not loaded",
                path.to_string_lossy()
            )),
            _ => NvrmError::Io(format!("open {}: {err}", path.to_string_lossy())),
        });
    }
    // SAFETY: `fd` is a freshly opened descriptor owned by nothing else.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

pub(crate) fn ioctl_fd(
    fd: i32,
    nr: u8,
    arg: *mut libc::c_void,
    size: usize,
) -> Result<(), NvrmError> {
    ioctl_fd_raw(fd, iowr(nr, size), arg)
}

/// ioctl with a ready-made request number. `arg` must point at the parameter
/// block the request expects, writable for the duration of the call.
pub(crate) fn ioctl_fd_raw(fd: i32, request: u64, arg: *mut libc::c_void) -> Result<(), NvrmError> {
    // SAFETY: callers pass a pointer to the parameter block `request` names,
    // owned by them and live for the call.
    let rc = unsafe { libc::ioctl(fd, request as _, arg) };
    if rc < 0 {
        return Err(NvrmError::Io(format!(
            "ioctl {request:#x}: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(())
}

fn param_ptr<P>(params: Option<&mut P>) -> (u64, u32) {
    match params {
        Some(p) if std::mem::size_of::<P>() > 0 => {
            ((p as *mut P) as u64, std::mem::size_of::<P>() as u32)
        }
        _ => (0, 0),
    }
}

fn rm_status(call: &'static str, code: u32, status: u32) -> Result<(), NvrmError> {
    if status == NV_OK {
        Ok(())
    } else {
        Err(NvrmError::Rm { call, code, status })
    }
}
