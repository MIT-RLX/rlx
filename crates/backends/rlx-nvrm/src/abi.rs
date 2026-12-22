// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The nvidia.ko ioctl ABI — escape numbers, parameter blocks, RM classes and
//! control commands.
//!
//! Layouts follow NVIDIA's open-gpu-kernel-modules headers at tag 595.112.07
//! (`nv-ioctl.h`, `nv-ioctl-numbers.h`, `nv_escape.h`, `nvos.h`, `cl0080.h`,
//! `cl2080.h`, `cl90f1.h`, `clc361.h`, `clc56f.h`, `clc7c0.h`,
//! `alloc_channel.h`, `cl2080_notification.h`, `ctrl0000gpu.h`,
//! `ctrl0080gpu.h`, `ctrl2080gpu.h`, `ctrla06c.h`, `ctrla06fgpfifo.h`,
//! `ctrlc36f.h`, `nv-unix-nvos-params-wrappers.h`) and, for the [UVM section](#nvidia-uvm),
//! the `nvidia-uvm` headers shipped in the driver's DKMS source
//! (`uvm_ioctl.h`, `uvm_linux_ioctl.h`, `uvm_types.h`). The
//! proprietary and open kernel modules share this ABI. It is not a stable
//! interface — 595 grew `GET_PROBED_IDS` by an array — so check each structure
//! against the tag matching the installed module before relying on it. Every
//! size is pinned by a test below so a layout slip fails at `cargo test`, not
//! as an RM status on the rig.
//!
//! Pure data — compiles on every host; only [`crate::rm`] issues ioctls.

/// `NV_IOCTL_MAGIC`.
pub const NV_IOCTL_MAGIC: u8 = b'F';
/// `NV_IOCTL_BASE` — first of the nv.c-handled escapes.
pub const NV_IOCTL_BASE: u8 = 200;

// nv.c escapes (`nv-ioctl-numbers.h`).
pub const NV_ESC_CARD_INFO: u8 = NV_IOCTL_BASE;
pub const NV_ESC_REGISTER_FD: u8 = NV_IOCTL_BASE + 1;
pub const NV_ESC_CHECK_VERSION_STR: u8 = NV_IOCTL_BASE + 10;
pub const NV_ESC_ATTACH_GPUS_TO_FD: u8 = NV_IOCTL_BASE + 12;

// RM escapes (`nv_escape.h`).
pub const NV_ESC_RM_FREE: u8 = 0x29;
pub const NV_ESC_RM_CONTROL: u8 = 0x2A;
pub const NV_ESC_RM_ALLOC: u8 = 0x2B;
pub const NV_ESC_RM_MAP_MEMORY: u8 = 0x4E;

/// `_IOWR(NV_IOCTL_MAGIC, nr, size)` with the Linux asm-generic encoding.
pub const fn iowr(nr: u8, size: usize) -> u64 {
    const IOC_READ_WRITE: u64 = 3;
    (IOC_READ_WRITE << 30)
        | ((size as u64 & 0x3fff) << 16)
        | ((NV_IOCTL_MAGIC as u64) << 8)
        | nr as u64
}

/// `nv_ioctl_register_fd_t` — `NV_ESC_REGISTER_FD`, issued on `/dev/nvidia<N>`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvRegisterFd {
    pub ctl_fd: i32,
}

/// `NV_MAX_DEVICES` — the card-info table size the driver fills.
pub const NV_MAX_DEVICES: usize = 32;

/// `nv_pci_info_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvPciInfo {
    pub domain: u32,
    pub bus: u8,
    pub slot: u8,
    pub function: u8,
    pub vendor_id: u16,
    pub device_id: u16,
}

/// `nv_ioctl_card_info_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvCardInfo {
    pub valid: u8,
    pub pci_info: NvPciInfo,
    pub gpu_id: u32,
    pub interrupt_line: u16,
    pub reg_address: u64,
    pub reg_size: u64,
    pub fb_address: u64,
    pub fb_size: u64,
    pub minor_number: u32,
    pub dev_name: [u8; 10],
}

pub const NV_RM_API_VERSION_STRING_LENGTH: usize = 64;
/// Exact-match check (`NV_RM_API_VERSION_CMD_STRICT`).
pub const NV_RM_API_VERSION_CMD_STRICT: u32 = 0;
/// Ask the driver for its version string (`NV_RM_API_VERSION_CMD_QUERY`).
pub const NV_RM_API_VERSION_CMD_QUERY: u32 = b'2' as u32;
pub const NV_RM_API_VERSION_REPLY_RECOGNIZED: u32 = 1;

/// `nv_ioctl_rm_api_version_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvRmApiVersion {
    pub cmd: u32,
    pub reply: u32,
    pub version_string: [u8; NV_RM_API_VERSION_STRING_LENGTH],
}

/// `NVOS21_PARAMETERS` — `NV_ESC_RM_ALLOC`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Nvos21 {
    pub h_root: u32,
    pub h_object_parent: u32,
    pub h_object_new: u32,
    pub h_class: u32,
    pub p_alloc_parms: u64,
    pub params_size: u32,
    pub status: u32,
}

/// `NVOS00_PARAMETERS` — `NV_ESC_RM_FREE`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Nvos00 {
    pub h_root: u32,
    pub h_object_parent: u32,
    pub h_object_old: u32,
    pub status: u32,
}

/// `NVOS54_PARAMETERS` — `NV_ESC_RM_CONTROL`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Nvos54 {
    pub h_client: u32,
    pub h_object: u32,
    pub cmd: u32,
    pub flags: u32,
    pub params: u64,
    pub params_size: u32,
    pub status: u32,
}

/// `NV_OK`.
pub const NV_OK: u32 = 0;
/// `NV_WARN_NOTHING_TO_DO`.
pub const NV_WARN_NOTHING_TO_DO: u32 = 0x0001_0006;

/// `NV01_ROOT_CLIENT`.
pub const NV01_ROOT_CLIENT: u32 = 0x0000_0041;

/// `NV0000_CTRL_GPU_MAX_PROBED_GPUS` / `_MAX_ATTACHED_GPUS`.
pub const NV0000_CTRL_GPU_MAX_GPUS: usize = 32;
/// `NV0000_CTRL_GPU_INVALID_ID`.
pub const NV0000_CTRL_GPU_INVALID_ID: u32 = 0xffff_ffff;

/// `NV0000_CTRL_CMD_GPU_GET_PROBED_IDS`.
pub const NV0000_CTRL_CMD_GPU_GET_PROBED_IDS: u32 = 0x0000_0214;
/// `NV0000_CTRL_GPU_GET_PROBED_IDS_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv0000GpuGetProbedIds {
    pub gpu_ids: [u32; NV0000_CTRL_GPU_MAX_GPUS],
    pub excluded_gpu_ids: [u32; NV0000_CTRL_GPU_MAX_GPUS],
    /// Added in the 595 branch; RM rejects the two-array block with
    /// `NV_ERR_INVALID_ARGUMENT`.
    pub gpu_flags: [u32; NV0000_CTRL_GPU_MAX_GPUS],
}

/// `NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2`.
pub const NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2: u32 = 0x0000_0205;
/// `NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Nv0000GpuGetIdInfoV2 {
    pub gpu_id: u32,
    pub gpu_flags: u32,
    pub device_instance: u32,
    pub sub_device_instance: u32,
    pub sli_status: u32,
    pub board_id: u32,
    pub gpu_instance: u32,
    pub numa_id: i32,
}

/// `NV01_DEVICE_0`.
pub const NV01_DEVICE_0: u32 = 0x0000_0080;
/// `NV20_SUBDEVICE_0`.
pub const NV20_SUBDEVICE_0: u32 = 0x0000_2080;

/// `NV_DEVICE_ALLOCATION_VAMODE_MULTIPLE_VASPACES` — each channel group gets
/// its own VA space instead of sharing one per device.
pub const NV_DEVICE_ALLOCATION_VAMODE_MULTIPLE_VASPACES: u32 = 2;

/// `NV0080_ALLOC_PARAMETERS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Nv0080AllocParameters {
    pub device_id: u32,
    pub h_client_share: u32,
    pub h_target_client: u32,
    pub h_target_device: u32,
    pub flags: u32,
    pub va_space_size: u64,
    pub va_start_internal: u64,
    pub va_limit_internal: u64,
    pub va_mode: u32,
}

/// `NV2080_ALLOC_PARAMETERS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Nv2080AllocParameters {
    pub sub_device_id: u32,
}

/// `NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE`.
pub const NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE: usize = 200;
/// `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2`.
pub const NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2: u32 = 0x0080_0292;
/// `NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv0080GpuGetClasslistV2 {
    pub num_classes: u32,
    pub class_list: [u32; NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE],
}

/// `NV2080_GPU_MAX_NAME_STRING_LENGTH`.
pub const NV2080_GPU_MAX_NAME_STRING_LENGTH: usize = 0x40;
/// `NV2080_CTRL_CMD_GPU_GET_NAME_STRING`.
pub const NV2080_CTRL_CMD_GPU_GET_NAME_STRING: u32 = 0x2080_0110;
/// `NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS` (ASCII arm of the union).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv2080GpuGetNameString {
    pub gpu_name_string_flags: u32,
    pub ascii: [u8; NV2080_GPU_MAX_NAME_STRING_LENGTH],
}

// Compute engine classes (`clc5c0.h` … `clcec0.h`), newest last.
pub const TURING_COMPUTE_A: u32 = 0xC5C0;
pub const AMPERE_COMPUTE_A: u32 = 0xC6C0;
pub const AMPERE_COMPUTE_B: u32 = 0xC7C0;
pub const ADA_COMPUTE_A: u32 = 0xC9C0;
pub const HOPPER_COMPUTE_A: u32 = 0xCBC0;
pub const BLACKWELL_COMPUTE_A: u32 = 0xCDC0;
pub const BLACKWELL_COMPUTE_B: u32 = 0xCEC0;
/// Every compute class this crate knows, oldest first.
pub const COMPUTE_CLASSES: &[u32] = &[
    TURING_COMPUTE_A,
    AMPERE_COMPUTE_A,
    AMPERE_COMPUTE_B,
    ADA_COMPUTE_A,
    HOPPER_COMPUTE_A,
    BLACKWELL_COMPUTE_A,
    BLACKWELL_COMPUTE_B,
];

// --- Memory ---------------------------------------------------------------

/// `NV01_MEMORY_SYSTEM` — host memory RM allocates and pins.
pub const NV01_MEMORY_SYSTEM: u32 = 0x0000_003E;
/// `NV01_MEMORY_LOCAL_USER` — video memory.
pub const NV01_MEMORY_LOCAL_USER: u32 = 0x0000_0040;
/// `FERMI_VASPACE_A` — a GPU virtual address space.
pub const FERMI_VASPACE_A: u32 = 0x0000_90F1;

/// `NV_MEMORY_ALLOCATION_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvMemoryAllocationParams {
    pub owner: u32,
    pub type_: u32,
    pub flags: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: i32,
    pub attr: u32,
    pub attr2: u32,
    pub format: u32,
    pub compr_covg: u32,
    pub zcull_covg: u32,
    pub range_lo: u64,
    pub range_hi: u64,
    pub size: u64,
    pub alignment: u64,
    pub offset: u64,
    pub limit: u64,
    pub address: u64,
    pub ctag_offset: u32,
    pub h_va_space: u32,
    pub internal_flags: u32,
    pub tag: u32,
    pub numa_node: i32,
}

pub const NVOS32_TYPE_IMAGE: u32 = 0;
pub const NVOS32_TYPE_NOTIFIER: u32 = 13;

// `NVOS32_ATTR_*` fields, already shifted into place.
pub const NVOS32_ATTR_PAGE_SIZE_HUGE: u32 = 3 << 23;
pub const NVOS32_ATTR_LOCATION_VIDMEM: u32 = 0 << 25;
pub const NVOS32_ATTR_LOCATION_PCI: u32 = 1 << 25;
pub const NVOS32_ATTR_PHYSICALITY_NONCONTIGUOUS: u32 = 1 << 27;
pub const NVOS32_ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS: u32 = 3 << 27;
pub const NVOS32_ATTR_COHERENCY_CACHED: u32 = 1 << 29;
// `NVOS32_ATTR2_*` fields, already shifted into place.
pub const NVOS32_ATTR2_GPU_CACHEABLE_YES: u32 = 1 << 2;
pub const NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB: u32 = 1 << 20;

pub const NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT: u32 = 0x0000_0001;
pub const NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE: u32 = 0x0000_0100;
pub const NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED: u32 = 0x0000_4000;
pub const NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED: u32 = 0x0000_8000;
pub const NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM: u32 = 0x0001_0000;

/// `NVOS33_PARAMETERS` — `NV_ESC_RM_MAP_MEMORY` (CPU mapping).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Nvos33 {
    pub h_client: u32,
    pub h_device: u32,
    pub h_memory: u32,
    pub offset: u64,
    pub length: u64,
    pub p_linear_address: u64,
    pub status: u32,
    pub flags: u32,
}

/// `nv_ioctl_nvos33_parameters_with_fd` — the mapping is bound to `fd`, a
/// registered `/dev/nvidia<N>` the caller then `mmap`s at offset 0.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Nvos33WithFd {
    pub params: Nvos33,
    pub fd: i32,
}

pub const NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED: u32 = 1 << 3;
pub const NV_VASPACE_ALLOCATION_FLAGS_ENABLE_PAGE_FAULTING: u32 = 1 << 6;
pub const NV_VASPACE_ALLOCATION_INDEX_GPU_NEW: u32 = 0;

/// `NV_VASPACE_ALLOCATION_PARAMETERS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvVaspaceAllocationParameters {
    pub index: u32,
    pub flags: u32,
    pub va_size: u64,
    pub va_start_internal: u64,
    pub va_limit_internal: u64,
    pub big_page_size: u32,
    pub va_base: u64,
    pub pasid: u32,
}

/// `NV2080_CTRL_CMD_GPU_GET_GID_INFO`.
pub const NV2080_CTRL_CMD_GPU_GET_GID_INFO: u32 = 0x2080_014A;
/// `NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_BINARY`.
pub const NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_BINARY: u32 = 2;
/// `NV2080_GPU_MAX_GID_LENGTH`.
pub const NV2080_GPU_MAX_GID_LENGTH: usize = 0x100;
/// `NV2080_CTRL_GPU_GET_GID_INFO_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv2080GpuGetGidInfo {
    pub index: u32,
    pub flags: u32,
    pub length: u32,
    pub data: [u8; NV2080_GPU_MAX_GID_LENGTH],
}

// --- Channels -------------------------------------------------------------

/// `KEPLER_CHANNEL_GROUP_A` — a TSG (time-slice group) of channels.
pub const KEPLER_CHANNEL_GROUP_A: u32 = 0x0000_A06C;
/// `FERMI_CONTEXT_SHARE_A` — binds a TSG's channels to a VA space.
pub const FERMI_CONTEXT_SHARE_A: u32 = 0x0000_9067;
/// `AMPERE_CHANNEL_GPFIFO_A` — the GPFIFO channel class on Ampere and Ada.
pub const AMPERE_CHANNEL_GPFIFO_A: u32 = 0x0000_C56F;
/// `TURING_USERMODE_A` / `AMPERE_USERMODE_A` — the doorbell page.
pub const TURING_USERMODE_A: u32 = 0x0000_C461;
pub const AMPERE_USERMODE_A: u32 = 0x0000_C561;
/// `NVC361_NV_USERMODE__SIZE`.
pub const USERMODE_SIZE: u64 = 0x1_0000;
/// `NVC361_NOTIFY_CHANNEL_PENDING` — write a work-submit token here.
pub const NVC361_NOTIFY_CHANNEL_PENDING: usize = 0x90;

/// `NV2080_ENGINE_TYPE_GRAPHICS` (GR0, which hosts compute).
pub const NV2080_ENGINE_TYPE_GRAPHICS: u32 = 1;

/// `NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvChannelGroupAllocationParameters {
    pub h_object_error: u32,
    pub h_object_ecc_error: u32,
    pub h_va_space: u32,
    pub engine_type: u32,
    pub b_is_calling_context_vgpu_plugin: u8,
}

/// `NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC`.
pub const NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC: u32 = 1;

/// `NV_CTXSHARE_ALLOCATION_PARAMETERS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvCtxshareAllocationParameters {
    pub h_va_space: u32,
    pub flags: u32,
    pub subctx_id: u32,
}

/// `NV_MEMORY_DESC_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvMemoryDescParams {
    pub base: u64,
    pub size: u64,
    pub address_space: u32,
    pub cache_attrib: u32,
}

/// `NV_MAX_SUBDEVICES`.
pub const NV_MAX_SUBDEVICES: usize = 8;

/// `NV_CHANNEL_ALLOC_PARAMS` (`NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvChannelAllocParams {
    pub h_object_error: u32,
    pub h_object_buffer: u32,
    pub gp_fifo_offset: u64,
    pub gp_fifo_entries: u32,
    pub flags: u32,
    pub h_context_share: u32,
    pub h_va_space: u32,
    pub h_userd_memory: [u32; NV_MAX_SUBDEVICES],
    pub userd_offset: [u64; NV_MAX_SUBDEVICES],
    pub engine_type: u32,
    pub cid: u32,
    pub sub_device_id: u32,
    pub h_object_ecc_error: u32,
    pub instance_mem: NvMemoryDescParams,
    pub userd_mem: NvMemoryDescParams,
    pub ramfc_mem: NvMemoryDescParams,
    pub mthdbuf_mem: NvMemoryDescParams,
    pub h_phys_channel_group: u32,
    pub internal_flags: u32,
    pub error_notifier_mem: NvMemoryDescParams,
    pub ecc_error_notifier_mem: NvMemoryDescParams,
    pub process_id: u32,
    pub sub_process_id: u32,
    pub encrypt_iv: [u32; 3],
    pub decrypt_iv: [u32; 3],
    pub hmac_nonce: [u32; 8],
    pub tpc_config_id: u32,
}

/// `NVA06C_CTRL_CMD_GPFIFO_SCHEDULE`.
pub const NVA06C_CTRL_CMD_GPFIFO_SCHEDULE: u32 = 0xA06C_0101;
/// `NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvGpfifoScheduleParams {
    pub b_enable: u8,
    pub b_skip_submit: u8,
    pub b_skip_enable: u8,
}

/// `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN`.
pub const NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN: u32 = 0xC36F_0108;
/// `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvGetWorkSubmitToken {
    pub work_submit_token: u32,
}

/// `Nvc56fControl` (USERD) offsets of the GPFIFO get/put words, and the size
/// of the whole block.
pub const NVC56F_USERD_GP_GET: usize = 0x88;
pub const NVC56F_USERD_GP_PUT: usize = 0x8C;
pub const NVC56F_USERD_SIZE: u64 = 0x200;

// Host (`NVC56F`) methods.
pub const NVC56F_SEM_ADDR_LO: u32 = 0x5C;
pub const NVC56F_SEM_ADDR_HI: u32 = 0x60;
pub const NVC56F_SEM_PAYLOAD_LO: u32 = 0x64;
pub const NVC56F_SEM_PAYLOAD_HI: u32 = 0x68;
pub const NVC56F_SEM_EXECUTE: u32 = 0x6C;
pub const NVC56F_SEM_EXECUTE_OPERATION_RELEASE: u32 = 1;
pub const NVC56F_SEM_EXECUTE_RELEASE_WFI_EN: u32 = 1 << 20;

/// `NVC56F_GP_ENTRY1_LEVEL_SUBROUTINE`, shifted into the 64-bit entry.
pub const GP_ENTRY_LEVEL_SUBROUTINE: u64 = 1 << 41;
/// Shift of `NVC56F_GP_ENTRY1_LENGTH` (dwords) in the 64-bit entry.
pub const GP_ENTRY_LENGTH_SHIFT: u32 = 42;

// Compute-class methods (same offsets on `C6C0`/`C7C0`/`C9C0`).
pub const NVC7C0_SET_OBJECT: u32 = 0x0000;
pub const NVC7C0_SET_REPORT_SEMAPHORE_A: u32 = 0x1B00;
pub const NVC7C0_SET_REPORT_SEMAPHORE_D_OPERATION_RELEASE: u32 = 0;
pub const NVC7C0_SET_REPORT_SEMAPHORE_D_STRUCTURE_SIZE_ONE_WORD: u32 = 1 << 28;

// --- nvidia-uvm -------------------------------------------------------------
//
// `/dev/nvidia-uvm` takes the bare command number as the ioctl request (no
// `_IOWR` size field); the module copies `sizeof(params)` for each command.

/// `NvProcessorUuid` / `NvUuid`.
pub type NvUuid = [u8; 16];

pub const UVM_INITIALIZE: u64 = 0x3000_0001;
pub const UVM_REGISTER_GPU_VASPACE: u64 = 25;
pub const UVM_UNREGISTER_GPU_VASPACE: u64 = 26;
pub const UVM_REGISTER_CHANNEL: u64 = 27;
pub const UVM_UNREGISTER_CHANNEL: u64 = 28;
pub const UVM_MAP_EXTERNAL_ALLOCATION: u64 = 33;
pub const UVM_FREE: u64 = 34;
pub const UVM_REGISTER_GPU: u64 = 37;
pub const UVM_UNREGISTER_GPU: u64 = 38;
pub const UVM_CREATE_EXTERNAL_RANGE: u64 = 73;
pub const UVM_MM_INITIALIZE: u64 = 75;

/// `UVM_MAX_GPUS` — `NV_MAX_DEVICES * UVM_PARENT_ID_MAX_SUB_PROCESSORS`.
pub const UVM_MAX_GPUS: usize = NV_MAX_DEVICES * 8;

/// `UvmGpuMappingTypeReadWriteAtomic`.
pub const UVM_GPU_MAPPING_TYPE_READ_WRITE_ATOMIC: u32 = 1;

/// `UVM_INITIALIZE_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct UvmInitialize {
    pub flags: u64,
    pub rm_status: u32,
}

/// `UVM_MM_INITIALIZE_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct UvmMmInitialize {
    pub uvm_fd: i32,
    pub rm_status: u32,
}

/// `UVM_REGISTER_GPU_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct UvmRegisterGpu {
    pub gpu_uuid: NvUuid,
    pub numa_enabled: u8,
    pub numa_node_id: i32,
    pub rm_ctrl_fd: i32,
    pub h_client: u32,
    pub h_smc_part_ref: u32,
    pub rm_status: u32,
}

/// `UVM_UNREGISTER_GPU_PARAMS` / `UVM_UNREGISTER_GPU_VASPACE_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct UvmUnregisterGpu {
    pub gpu_uuid: NvUuid,
    pub rm_status: u32,
}

/// `UVM_REGISTER_GPU_VASPACE_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct UvmRegisterGpuVaspace {
    pub gpu_uuid: NvUuid,
    pub rm_ctrl_fd: i32,
    pub h_client: u32,
    pub h_va_space: u32,
    pub rm_status: u32,
}

/// `UVM_REGISTER_CHANNEL_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct UvmRegisterChannel {
    pub gpu_uuid: NvUuid,
    pub rm_ctrl_fd: i32,
    pub h_client: u32,
    pub h_channel: u32,
    pub base: u64,
    pub length: u64,
    pub rm_status: u32,
}

/// `UVM_UNREGISTER_CHANNEL_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct UvmUnregisterChannel {
    pub h_client: u32,
    pub h_channel: u32,
    pub rm_status: u32,
}

/// `UVM_CREATE_EXTERNAL_RANGE_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct UvmCreateExternalRange {
    pub base: u64,
    pub length: u64,
    pub rm_status: u32,
}

/// `UvmGpuMappingAttributes`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct UvmGpuMappingAttributes {
    pub gpu_uuid: NvUuid,
    pub gpu_mapping_type: u32,
    pub gpu_caching_type: u32,
    pub gpu_format_type: u32,
    pub gpu_element_bits: u32,
    pub gpu_compression_type: u32,
}

/// `UVM_MAP_EXTERNAL_ALLOCATION_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct UvmMapExternalAllocation {
    pub base: u64,
    pub length: u64,
    pub offset: u64,
    pub per_gpu_attributes: [UvmGpuMappingAttributes; UVM_MAX_GPUS],
    pub gpu_attributes_count: u64,
    pub rm_ctrl_fd: i32,
    pub h_client: u32,
    pub h_memory: u32,
    pub rm_status: u32,
}

/// `UVM_FREE_PARAMS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct UvmFree {
    pub base: u64,
    pub rm_status: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn layouts_match_driver_headers() {
        assert_eq!(size_of::<NvPciInfo>(), 12);
        assert_eq!(offset_of!(NvPciInfo, vendor_id), 8);
        assert_eq!(size_of::<NvCardInfo>(), 72);
        assert_eq!(offset_of!(NvCardInfo, pci_info), 4);
        assert_eq!(offset_of!(NvCardInfo, reg_address), 24);
        assert_eq!(offset_of!(NvCardInfo, minor_number), 56);
        assert_eq!(size_of::<NvRmApiVersion>(), 72);
        assert_eq!(size_of::<Nvos21>(), 32);
        assert_eq!(offset_of!(Nvos21, p_alloc_parms), 16);
        assert_eq!(size_of::<Nvos00>(), 16);
        assert_eq!(size_of::<Nvos54>(), 32);
        assert_eq!(offset_of!(Nvos54, params), 16);
        assert_eq!(size_of::<Nv0000GpuGetProbedIds>(), 384);
        assert_eq!(size_of::<Nv0000GpuGetIdInfoV2>(), 32);
        assert_eq!(size_of::<NvRegisterFd>(), 4);
        assert_eq!(size_of::<Nv0080AllocParameters>(), 56);
        assert_eq!(offset_of!(Nv0080AllocParameters, va_space_size), 24);
        assert_eq!(offset_of!(Nv0080AllocParameters, va_mode), 48);
        assert_eq!(size_of::<Nv2080AllocParameters>(), 4);
        assert_eq!(size_of::<Nv0080GpuGetClasslistV2>(), 804);
        assert_eq!(size_of::<Nv2080GpuGetNameString>(), 68);
        assert_eq!(size_of::<NvMemoryAllocationParams>(), 128);
        assert_eq!(offset_of!(NvMemoryAllocationParams, range_lo), 48);
        assert_eq!(offset_of!(NvMemoryAllocationParams, address), 96);
        assert_eq!(offset_of!(NvMemoryAllocationParams, numa_node), 120);
        assert_eq!(size_of::<Nvos33>(), 48);
        assert_eq!(offset_of!(Nvos33, offset), 16);
        assert_eq!(offset_of!(Nvos33, status), 40);
        assert_eq!(size_of::<Nvos33WithFd>(), 56);
        assert_eq!(size_of::<NvVaspaceAllocationParameters>(), 56);
        assert_eq!(offset_of!(NvVaspaceAllocationParameters, big_page_size), 32);
        assert_eq!(offset_of!(NvVaspaceAllocationParameters, va_base), 40);
        assert_eq!(size_of::<Nv2080GpuGetGidInfo>(), 268);
        assert_eq!(size_of::<UvmInitialize>(), 16);
        assert_eq!(size_of::<UvmMmInitialize>(), 8);
        assert_eq!(size_of::<UvmRegisterGpu>(), 40);
        assert_eq!(offset_of!(UvmRegisterGpu, numa_node_id), 20);
        assert_eq!(size_of::<UvmUnregisterGpu>(), 20);
        assert_eq!(size_of::<UvmRegisterGpuVaspace>(), 32);
        assert_eq!(size_of::<UvmCreateExternalRange>(), 24);
        assert_eq!(size_of::<UvmGpuMappingAttributes>(), 36);
        assert_eq!(size_of::<UvmMapExternalAllocation>(), 9264);
        assert_eq!(
            offset_of!(UvmMapExternalAllocation, gpu_attributes_count),
            9240
        );
        assert_eq!(offset_of!(UvmMapExternalAllocation, rm_status), 9260);
        assert_eq!(size_of::<UvmFree>(), 16);
        assert_eq!(size_of::<NvChannelGroupAllocationParameters>(), 20);
        assert_eq!(size_of::<NvCtxshareAllocationParameters>(), 12);
        assert_eq!(size_of::<NvMemoryDescParams>(), 24);
        assert_eq!(size_of::<NvChannelAllocParams>(), 368);
        assert_eq!(offset_of!(NvChannelAllocParams, h_userd_memory), 32);
        assert_eq!(offset_of!(NvChannelAllocParams, userd_offset), 64);
        assert_eq!(offset_of!(NvChannelAllocParams, engine_type), 128);
        assert_eq!(offset_of!(NvChannelAllocParams, instance_mem), 144);
        assert_eq!(offset_of!(NvChannelAllocParams, h_phys_channel_group), 240);
        assert_eq!(offset_of!(NvChannelAllocParams, error_notifier_mem), 248);
        assert_eq!(offset_of!(NvChannelAllocParams, process_id), 296);
        assert_eq!(offset_of!(NvChannelAllocParams, tpc_config_id), 360);
        assert_eq!(size_of::<NvGpfifoScheduleParams>(), 3);
        assert_eq!(size_of::<NvGetWorkSubmitToken>(), 4);
        assert_eq!(size_of::<UvmRegisterChannel>(), 56);
        assert_eq!(offset_of!(UvmRegisterChannel, base), 32);
        assert_eq!(size_of::<UvmUnregisterChannel>(), 12);
    }

    #[test]
    fn iowr_encodes_like_the_c_macro() {
        // _IOWR('F', 0x2B, 32) as the C preprocessor produces it on Linux.
        assert_eq!(iowr(NV_ESC_RM_ALLOC, 32), 0xC020_462B);
        // _IOWR('F', 200, 72 * 32).
        assert_eq!(iowr(NV_ESC_CARD_INFO, 72 * NV_MAX_DEVICES), 0xC900_46C8);
    }
}
