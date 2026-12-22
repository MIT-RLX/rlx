// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! GPU virtual memory: a UVM-owned VA space per GPU, and buffers that live at
//! the same address for the CPU and the GPU.
//!
//! RM allocates the physical memory (`NV01_MEMORY_LOCAL_USER` for VRAM,
//! `NV01_MEMORY_SYSTEM` for pinned host memory). The VA space is allocated
//! *externally owned*, so `nvidia-uvm` builds its page tables: a buffer gets a
//! UVM external range and is mapped into it. This is the path `libcuda` uses
//! on Linux.
//!
//! Every buffer first reserves its address in the process with a `PROT_NONE`
//! mapping below 2^40 (see [`reserve`]), and that same address becomes its
//! GPU VA. A CPU-visible buffer
//! then maps the memory over the reservation (VRAM through BAR1), so one
//! pointer value works on both sides; a GPU-only buffer keeps the reservation
//! so nothing else in the process can land on its address.

use std::os::fd::{AsRawFd, OwnedFd};

use crate::NvrmError;
use crate::abi::*;
use crate::rm::{Gpu, ioctl_fd_raw, open_rw};

/// First GPU VA of the space. With [`VA_SIZE`] this covers the whole 47-bit
/// x86-64 user range, so any CPU reservation is also a valid GPU VA.
const VA_BASE: u64 = 0x1000;
/// Size of the GPU VA space (just under Ampere's 49-bit limit).
const VA_SIZE: u64 = 0x1_ffff_fb00_0000;

/// VRAM is allocated in 2 MiB huge pages; mappings align to that.
const VRAM_PAGE: u64 = 2 << 20;
const SYSMEM_PAGE: u64 = 4 << 10;
/// PTE kind for plain (pitch) memory.
const PTE_KIND_GENERIC: u32 = 6;

/// Where a buffer's physical memory lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Location {
    /// Device memory. CPU access, when requested, goes through BAR1.
    Vram,
    /// Pinned host memory the GPU reads over PCIe.
    Sysmem,
}

/// An open `/dev/nvidia-uvm` VA space.
struct Uvm {
    fd: OwnedFd,
    /// Holds the process `mm` for UVM when the module wants it; `None` when it
    /// answered that it does not need one.
    _mm: Option<OwnedFd>,
}

impl Uvm {
    fn open() -> Result<Self, NvrmError> {
        let fd = open_rw(c"/dev/nvidia-uvm")?;
        let mut init = UvmInitialize::default();
        uvm_ioctl(fd.as_raw_fd(), UVM_INITIALIZE, &mut init, |p| p.rm_status)?;

        let mm = open_rw(c"/dev/nvidia-uvm")?;
        let mut mi = UvmMmInitialize {
            uvm_fd: fd.as_raw_fd(),
            rm_status: 0,
        };
        ioctl_fd_raw(
            mm.as_raw_fd(),
            UVM_MM_INITIALIZE,
            (&mut mi as *mut UvmMmInitialize).cast(),
        )?;
        let mm = match mi.rm_status {
            NV_OK => Some(mm),
            NV_WARN_NOTHING_TO_DO => None,
            status => {
                return Err(NvrmError::Rm {
                    call: "uvm",
                    code: UVM_MM_INITIALIZE as u32,
                    status,
                });
            }
        };
        Ok(Uvm { fd, _mm: mm })
    }

    fn ioctl<P>(
        &self,
        cmd: u64,
        params: &mut P,
        status: impl Fn(&P) -> u32,
    ) -> Result<(), NvrmError> {
        uvm_ioctl(self.fd.as_raw_fd(), cmd, params, status)
    }
}

/// A GPU virtual address space managed by UVM. Torn down on drop.
pub struct VaSpace<'g> {
    gpu: &'g Gpu<'g, 'g>,
    uvm: Uvm,
    uuid: NvUuid,
    gpu_registered: bool,
    /// `FERMI_VASPACE_A` handle, 0 until allocated.
    handle: u32,
    va_space_registered: bool,
}

impl<'g> VaSpace<'g> {
    /// Register `gpu` with UVM, allocate an externally owned VA space under
    /// its device, and hand that space to UVM.
    pub fn new(gpu: &'g Gpu<'g, 'g>) -> Result<Self, NvrmError> {
        let uuid = gpu.uuid()?;
        let mut space = VaSpace {
            gpu,
            uvm: Uvm::open()?,
            uuid,
            gpu_registered: false,
            handle: 0,
            va_space_registered: false,
        };
        let client = gpu.client();
        let ctl = client.ctl();

        // `rmCtrlFd` / `hClient` here only matter for MIG partitions.
        let mut rg = UvmRegisterGpu {
            gpu_uuid: uuid,
            rm_ctrl_fd: -1,
            ..Default::default()
        };
        space
            .uvm
            .ioctl(UVM_REGISTER_GPU, &mut rg, |p| p.rm_status)?;
        space.gpu_registered = true;

        let mut vp = NvVaspaceAllocationParameters {
            index: NV_VASPACE_ALLOCATION_INDEX_GPU_NEW,
            flags: NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED
                | NV_VASPACE_ALLOCATION_FLAGS_ENABLE_PAGE_FAULTING,
            va_base: VA_BASE,
            va_size: VA_SIZE,
            ..Default::default()
        };
        space.handle = ctl.alloc(
            client.handle(),
            gpu.device(),
            client.new_handle(),
            FERMI_VASPACE_A,
            Some(&mut vp),
        )?;

        let mut rv = UvmRegisterGpuVaspace {
            gpu_uuid: uuid,
            rm_ctrl_fd: ctl.raw_fd(),
            h_client: client.handle(),
            h_va_space: space.handle,
            rm_status: 0,
        };
        space
            .uvm
            .ioctl(UVM_REGISTER_GPU_VASPACE, &mut rv, |p| p.rm_status)?;
        space.va_space_registered = true;
        Ok(space)
    }

    /// `FERMI_VASPACE_A` handle — channels bind to it.
    pub fn handle(&self) -> u32 {
        self.handle
    }

    /// The GPU this space belongs to.
    pub fn gpu(&self) -> &'g Gpu<'g, 'g> {
        self.gpu
    }

    pub(crate) fn uvm_ioctl<P>(
        &self,
        cmd: u64,
        params: &mut P,
        status: impl Fn(&P) -> u32,
    ) -> Result<(), NvrmError> {
        self.uvm.ioctl(cmd, params, status)
    }

    /// The GPU UUID UVM knows this space by.
    pub fn uuid(&self) -> NvUuid {
        self.uuid
    }

    /// Allocate `size` bytes (rounded up to the page size) at `location`,
    /// map them into this VA space, and — with `cpu_access` — at the same
    /// address in the process.
    pub fn alloc(
        &self,
        size: u64,
        location: Location,
        cpu_access: bool,
    ) -> Result<Buffer<'_>, NvrmError> {
        let page = match location {
            Location::Vram => VRAM_PAGE,
            Location::Sysmem => SYSMEM_PAGE,
        };
        let size = size.max(1).next_multiple_of(page);
        let client = self.gpu.client();
        let ctl = client.ctl();

        let base_flags = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED
            | NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED
            | NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE
            | NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT;
        let (class, mut p) = match location {
            Location::Vram => (
                NV01_MEMORY_LOCAL_USER,
                NvMemoryAllocationParams {
                    type_: NVOS32_TYPE_IMAGE,
                    flags: base_flags | NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM,
                    attr: NVOS32_ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS
                        | NVOS32_ATTR_LOCATION_VIDMEM
                        | NVOS32_ATTR_PAGE_SIZE_HUGE,
                    attr2: NVOS32_ATTR2_GPU_CACHEABLE_YES | NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB,
                    ..Default::default()
                },
            ),
            Location::Sysmem => (
                NV01_MEMORY_SYSTEM,
                NvMemoryAllocationParams {
                    type_: NVOS32_TYPE_NOTIFIER,
                    flags: base_flags,
                    attr: NVOS32_ATTR_PHYSICALITY_NONCONTIGUOUS
                        | NVOS32_ATTR_LOCATION_PCI
                        | NVOS32_ATTR_COHERENCY_CACHED,
                    ..Default::default()
                },
            ),
        };
        p.owner = client.handle();
        p.format = PTE_KIND_GENERIC;
        p.size = size;
        p.alignment = page;
        let memory = ctl.alloc(
            client.handle(),
            self.gpu.device(),
            client.new_handle(),
            class,
            Some(&mut p),
        )?;

        // From here `Buffer::drop` owns the cleanup of whatever was set up.
        let mut buf = Buffer {
            space: self,
            va: 0,
            size,
            location,
            memory,
            reserved: false,
            cpu_mapped: false,
            uvm_range: false,
            _map_fd: None,
        };
        buf.va = reserve(size, page)?;
        buf.reserved = true;

        if cpu_access {
            // RM attaches a VRAM mapping (a BAR1 window) to the GPU's device
            // node, but a sysmem mapping to the control device; the fd must
            // match or RM answers NV_ERR_INVALID_ARGUMENT.
            let fd = match location {
                Location::Vram => self.gpu.open_device_fd()?,
                Location::Sysmem => open_rw(c"/dev/nvidiactl")?,
            };
            ctl.map_memory(
                fd.as_raw_fd(),
                client.handle(),
                self.gpu.device(),
                memory,
                size,
                0,
            )?;
            // SAFETY: maps over our own reservation at `buf.va`, which is
            // `size` bytes long and owned by `buf`.
            let addr = unsafe {
                libc::mmap(
                    buf.va as *mut libc::c_void,
                    size as usize,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    fd.as_raw_fd(),
                    0,
                )
            };
            if addr == libc::MAP_FAILED {
                return Err(NvrmError::Io(format!(
                    "mmap of RM memory {memory:#x}: {}",
                    std::io::Error::last_os_error()
                )));
            }
            buf._map_fd = Some(fd);
            buf.cpu_mapped = true;
        }

        let mut cr = UvmCreateExternalRange {
            base: buf.va,
            length: size,
            rm_status: 0,
        };
        self.uvm
            .ioctl(UVM_CREATE_EXTERNAL_RANGE, &mut cr, |p| p.rm_status)?;
        buf.uvm_range = true;

        let mut attrs = [UvmGpuMappingAttributes::default(); UVM_MAX_GPUS];
        attrs[0] = UvmGpuMappingAttributes {
            gpu_uuid: self.uuid,
            gpu_mapping_type: UVM_GPU_MAPPING_TYPE_READ_WRITE_ATOMIC,
            ..Default::default()
        };
        let mut mp = Box::new(UvmMapExternalAllocation {
            base: buf.va,
            length: size,
            offset: 0,
            per_gpu_attributes: attrs,
            gpu_attributes_count: 1,
            rm_ctrl_fd: ctl.raw_fd(),
            h_client: client.handle(),
            h_memory: memory,
            rm_status: 0,
        });
        self.uvm
            .ioctl(UVM_MAP_EXTERNAL_ALLOCATION, mp.as_mut(), |p| p.rm_status)?;
        Ok(buf)
    }

    /// `UVM_FREE` on `base` — exposed so tests can check a buffer's range is
    /// really gone after drop.
    pub fn uvm_free(&self, base: u64) -> Result<(), NvrmError> {
        let mut p = UvmFree { base, rm_status: 0 };
        self.uvm.ioctl(UVM_FREE, &mut p, |p| p.rm_status)
    }
}

impl Drop for VaSpace<'_> {
    fn drop(&mut self) {
        let mut un = UvmUnregisterGpu {
            gpu_uuid: self.uuid,
            rm_status: 0,
        };
        if self.va_space_registered {
            let _ = self
                .uvm
                .ioctl(UVM_UNREGISTER_GPU_VASPACE, &mut un, |p| p.rm_status);
        }
        if self.handle != 0 {
            let client = self.gpu.client();
            let _ = client
                .ctl()
                .free(client.handle(), self.gpu.device(), self.handle);
        }
        if self.gpu_registered {
            let _ = self.uvm.ioctl(UVM_UNREGISTER_GPU, &mut un, |p| p.rm_status);
        }
    }
}

/// GPU memory mapped into a [`VaSpace`]. Unmapped and freed on drop.
pub struct Buffer<'s> {
    space: &'s VaSpace<'s>,
    va: u64,
    size: u64,
    location: Location,
    memory: u32,
    reserved: bool,
    cpu_mapped: bool,
    uvm_range: bool,
    /// The fd the CPU mapping was made on.
    _map_fd: Option<OwnedFd>,
}

impl Buffer<'_> {
    /// GPU virtual address — also the CPU address when [`Buffer::is_cpu_mapped`].
    pub fn va(&self) -> u64 {
        self.va
    }

    /// Size in bytes, after rounding to the page size.
    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn location(&self) -> Location {
        self.location
    }

    /// RM memory handle.
    pub fn handle(&self) -> u32 {
        self.memory
    }

    pub fn is_cpu_mapped(&self) -> bool {
        self.cpu_mapped
    }

    /// Copy `data` into the buffer at `offset` through the CPU mapping.
    pub fn write(&self, offset: u64, data: &[u8]) -> Result<(), NvrmError> {
        let dst = self.cpu_range(offset, data.len())?;
        // SAFETY: `cpu_range` checked the mapping exists and covers the range.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len()) };
        Ok(())
    }

    /// Copy from the buffer at `offset` into `out` through the CPU mapping.
    pub fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), NvrmError> {
        let src = self.cpu_range(offset, out.len())?;
        // SAFETY: `cpu_range` checked the mapping exists and covers the range.
        unsafe { std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    fn cpu_range(&self, offset: u64, len: usize) -> Result<*mut u8, NvrmError> {
        if !self.cpu_mapped {
            return Err(NvrmError::Unsupported("buffer has no CPU mapping".into()));
        }
        match offset.checked_add(len as u64) {
            Some(end) if end <= self.size => Ok((self.va + offset) as *mut u8),
            _ => Err(NvrmError::Io(format!(
                "range {offset:#x}+{len:#x} outside buffer of {:#x}",
                self.size
            ))),
        }
    }
}

impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        if self.uvm_range {
            let _ = self.space.uvm_free(self.va);
        }
        if self.reserved {
            unreserve(self.va, self.size);
        }
        let client = self.space.gpu.client();
        let _ = client
            .ctl()
            .free(client.handle(), self.space.gpu.device(), self.memory);
    }
}

/// Lowest address handed out for buffers (64 GiB).
const LOW_VA_START: u64 = 1 << 36;
/// Exclusive upper bound: the host class carries 40-bit addresses (GPFIFO
/// entries, `SEM_ADDR_HI`), so every VA a channel may be pointed at stays
/// below 2^40. The kernel's own mmap placement is far above this (near
/// 2^47), so the range is ours in practice; `MAP_FIXED_NOREPLACE` makes any
/// collision a retry instead of a clobber.
const LOW_VA_END: u64 = 1 << 40;
/// Next address to try. Advances past each reservation and wraps once the
/// end is reached, so freed ranges are reused after a full pass.
static NEXT_VA: std::sync::Mutex<u64> = std::sync::Mutex::new(LOW_VA_START);

/// Reserve `size` bytes of process address space aligned to `align` in
/// `[LOW_VA_START, LOW_VA_END)`, with no access, and return the start.
pub(crate) fn reserve(size: u64, align: u64) -> Result<u64, NvrmError> {
    let mut next = NEXT_VA.lock().unwrap_or_else(|e| e.into_inner());
    let mut addr = next.next_multiple_of(align);
    let mut wrapped = false;
    loop {
        if addr + size > LOW_VA_END {
            if wrapped {
                return Err(NvrmError::Io(format!(
                    "no free {size:#x}-byte range below {LOW_VA_END:#x}"
                )));
            }
            wrapped = true;
            addr = LOW_VA_START.next_multiple_of(align);
            continue;
        }
        // SAFETY: anonymous PROT_NONE mapping at a fixed address that must
        // not replace anything already mapped there.
        let raw = unsafe {
            libc::mmap(
                addr as *mut libc::c_void,
                size as usize,
                libc::PROT_NONE,
                libc::MAP_PRIVATE
                    | libc::MAP_ANONYMOUS
                    | libc::MAP_NORESERVE
                    | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if raw != libc::MAP_FAILED {
            if raw as u64 != addr {
                // Pre-4.17 kernels treat the flag as a hint.
                unreserve(raw as u64, size);
                return Err(NvrmError::Unsupported(
                    "kernel ignores MAP_FIXED_NOREPLACE (needs Linux 4.17+)".into(),
                ));
            }
            *next = addr + size;
            return Ok(addr);
        }
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EEXIST) {
            return Err(NvrmError::Io(format!(
                "reserve {size:#x} at {addr:#x}: {err}"
            )));
        }
        addr = (addr + size).next_multiple_of(align);
    }
}

/// Release a range from [`reserve`] (and anything mapped over it).
pub(crate) fn unreserve(addr: u64, size: u64) {
    // SAFETY: `[addr, addr + size)` was returned by `reserve` and is owned by
    // the caller; nothing else maps there.
    unsafe { libc::munmap(addr as *mut libc::c_void, size as usize) };
}

fn uvm_ioctl<P>(
    fd: i32,
    cmd: u64,
    params: &mut P,
    status: impl Fn(&P) -> u32,
) -> Result<(), NvrmError> {
    ioctl_fd_raw(fd, cmd, (params as *mut P).cast())?;
    match status(params) {
        NV_OK => Ok(()),
        s => Err(NvrmError::Rm {
            call: "uvm",
            code: cmd as u32,
            status: s,
        }),
    }
}
