// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A compute channel: a GPFIFO the CPU fills with pushbuffer pointers and
//! kicks through the usermode doorbell, with no driver call per submission.
//!
//! Object tree under the device: a channel group (TSG) on the graphics
//! engine, a context share binding it to the [`VaSpace`], the
//! `AMPERE_CHANNEL_GPFIFO_A` channel, and the compute object on it. The ring
//! and the USERD block (where `GPPut`/`GPGet` live) share one CPU-mapped VRAM
//! buffer; RM's error notifier gets a buffer of its own. UVM is told about the
//! channel so it can map RM's context buffers into the VA space.
//!
//! Submitting is three stores: the GPFIFO entry, `GPPut` in USERD, and the
//! channel's work-submit token to the doorbell. [`Channel::submit`] does that;
//! [`method`] builds pushbuffer headers.
//!
//! Ampere and Ada only: both use `AMPERE_CHANNEL_GPFIFO_A`. Hopper and newer
//! change the channel class and usermode allocation, and are refused.

use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::atomic::{Ordering, fence};

use crate::NvrmError;
use crate::abi::*;
use crate::mem::{Buffer, Location, VaSpace, reserve, unreserve};

/// GPFIFO ring entries.
const ENTRIES: u32 = 1024;
/// USERD follows the ring in the same buffer.
const USERD_OFFSET: u64 = ENTRIES as u64 * 8;
/// VA UVM maps the channel's RM-owned context buffers into.
const CHANNEL_VA_SIZE: u64 = 64 << 20;
/// RM's error notifier.
const NOTIFIER_SIZE: u64 = 4 << 10;

/// Incrementing-method header: `count` data dwords follow, written to
/// `method`, `method + 4`, … on `subchannel`.
pub const fn method(subchannel: u32, method: u32, count: u32) -> u32 {
    (1 << 29) | (count << 16) | (subchannel << 13) | (method >> 2)
}

/// A scheduled compute channel. Torn down on drop.
pub struct Channel<'s> {
    space: &'s VaSpace<'s>,
    compute_class: u32,
    group: u32,
    ctxshare: u32,
    gpfifo: u32,
    compute: u32,
    usermode: u32,
    /// Ring (`ENTRIES` × 8 bytes) followed by USERD.
    ring: Option<Buffer<'s>>,
    notifier: Option<Buffer<'s>>,
    /// Reserved VA handed to UVM for the channel's context buffers.
    channel_va: u64,
    uvm_registered: bool,
    doorbell: *mut u32,
    _doorbell_fd: Option<OwnedFd>,
    token: u32,
    /// GPFIFO entries submitted so far (wraps modulo `ENTRIES` in the ring).
    put: u32,
}

impl<'s> Channel<'s> {
    /// Build and schedule a compute channel in `space`.
    pub fn new(space: &'s VaSpace<'s>) -> Result<Self, NvrmError> {
        let gpu = space.gpu();
        let client = gpu.client();
        let ctl = client.ctl();
        let h = client.handle();

        let classes = gpu.classes()?;
        if !classes.contains(&AMPERE_CHANNEL_GPFIFO_A) {
            return Err(NvrmError::Unsupported(
                "GPU lacks AMPERE_CHANNEL_GPFIFO_A (rlx-nvrm drives Ampere and Ada)".into(),
            ));
        }
        let usermode_class = [AMPERE_USERMODE_A, TURING_USERMODE_A]
            .into_iter()
            .find(|c| classes.contains(c))
            .ok_or_else(|| NvrmError::Unsupported("no usermode doorbell class".into()))?;
        let compute_class = [ADA_COMPUTE_A, AMPERE_COMPUTE_B, AMPERE_COMPUTE_A]
            .into_iter()
            .find(|c| classes.contains(c))
            .ok_or_else(|| NvrmError::Unsupported("no Ampere/Ada compute class".into()))?;

        let mut ch = Channel {
            space,
            compute_class,
            group: 0,
            ctxshare: 0,
            gpfifo: 0,
            compute: 0,
            usermode: 0,
            ring: None,
            notifier: None,
            channel_va: 0,
            uvm_registered: false,
            doorbell: std::ptr::null_mut(),
            _doorbell_fd: None,
            token: 0,
            put: 0,
        };

        let mut gp = NvChannelGroupAllocationParameters {
            engine_type: NV2080_ENGINE_TYPE_GRAPHICS,
            ..Default::default()
        };
        ch.group = ctl.alloc(
            h,
            gpu.device(),
            client.new_handle(),
            KEPLER_CHANNEL_GROUP_A,
            Some(&mut gp),
        )?;

        let mut cs = NvCtxshareAllocationParameters {
            h_va_space: space.handle(),
            flags: NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC,
            subctx_id: 0,
        };
        ch.ctxshare = ctl.alloc(
            h,
            ch.group,
            client.new_handle(),
            FERMI_CONTEXT_SHARE_A,
            Some(&mut cs),
        )?;

        let ring = space.alloc(USERD_OFFSET + NVC56F_USERD_SIZE, Location::Vram, true)?;
        let notifier = space.alloc(NOTIFIER_SIZE, Location::Sysmem, false)?;
        let mut cp = NvChannelAllocParams {
            h_object_error: notifier.handle(),
            h_object_buffer: ring.handle(),
            gp_fifo_offset: ring.va(),
            gp_fifo_entries: ENTRIES,
            h_context_share: ch.ctxshare,
            ..Default::default()
        };
        cp.h_userd_memory[0] = ring.handle();
        cp.userd_offset[0] = USERD_OFFSET;
        ch.ring = Some(ring);
        ch.notifier = Some(notifier);
        ch.gpfifo = ctl.alloc(
            h,
            ch.group,
            client.new_handle(),
            AMPERE_CHANNEL_GPFIFO_A,
            Some(&mut cp),
        )?;

        ch.compute = ctl.alloc(
            h,
            ch.gpfifo,
            client.new_handle(),
            compute_class,
            None::<&mut ()>,
        )?;

        let mut tok = NvGetWorkSubmitToken {
            work_submit_token: u32::MAX,
        };
        ctl.control(
            h,
            ch.gpfifo,
            NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
            &mut tok,
        )?;
        ch.token = tok.work_submit_token;

        ch.channel_va = reserve(CHANNEL_VA_SIZE, 2 << 20)?;
        let mut rc = UvmRegisterChannel {
            gpu_uuid: space.uuid(),
            rm_ctrl_fd: ctl.raw_fd(),
            h_client: h,
            h_channel: ch.gpfifo,
            base: ch.channel_va,
            length: CHANNEL_VA_SIZE,
            rm_status: 0,
        };
        space.uvm_ioctl(UVM_REGISTER_CHANNEL, &mut rc, |p| p.rm_status)?;
        ch.uvm_registered = true;

        let mut sp = NvGpfifoScheduleParams {
            b_enable: 1,
            ..Default::default()
        };
        ctl.control(h, ch.group, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, &mut sp)?;

        ch.usermode = ctl.alloc(
            h,
            gpu.subdevice(),
            client.new_handle(),
            usermode_class,
            None::<&mut ()>,
        )?;
        let fd = gpu.open_device_fd()?;
        ctl.map_memory(
            fd.as_raw_fd(),
            h,
            gpu.device(),
            ch.usermode,
            USERMODE_SIZE,
            0,
        )?;
        // SAFETY: maps the doorbell page RM just bound to `fd`; the kernel picks
        // the address.
        let addr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                USERMODE_SIZE as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if addr == libc::MAP_FAILED {
            return Err(NvrmError::Io(format!(
                "mmap usermode doorbell: {}",
                std::io::Error::last_os_error()
            )));
        }
        ch.doorbell = addr.cast();
        ch._doorbell_fd = Some(fd);
        Ok(ch)
    }

    /// The compute class bound on this channel (`SET_OBJECT` it on a
    /// subchannel before using compute methods).
    pub fn compute_class(&self) -> u32 {
        self.compute_class
    }

    /// Queue `dwords` 32-bit words of pushbuffer at GPU VA `va` and ring the
    /// doorbell. `va` must be 4-byte aligned and below 2^40.
    pub fn submit(&mut self, va: u64, dwords: u32) -> Result<(), NvrmError> {
        if !va.is_multiple_of(4) || va >= 1 << 40 || dwords == 0 || dwords >= 1 << 21 {
            return Err(NvrmError::Io(format!(
                "pushbuffer {va:#x}+{dwords} dwords not submittable"
            )));
        }
        let pending = (self.gp_put() + ENTRIES - self.gp_get()) % ENTRIES;
        if pending == ENTRIES - 1 {
            return Err(NvrmError::Io("GPFIFO ring full".into()));
        }
        let ring = self
            .ring
            .as_ref()
            .expect("ring lives as long as the channel");
        let entry = va | GP_ENTRY_LEVEL_SUBROUTINE | (u64::from(dwords) << GP_ENTRY_LENGTH_SHIFT);
        let slot = u64::from(self.put % ENTRIES);
        let entry_ptr = (ring.va() + slot * 8) as *mut u64;
        let gp_put_ptr = (ring.va() + USERD_OFFSET + NVC56F_USERD_GP_PUT as u64) as *mut u32;
        self.put = self.put.wrapping_add(1);
        // SAFETY: `slot < ENTRIES` stays inside the ring, and the USERD words
        // sit inside the CPU-mapped buffer right after it. Volatile because the
        // GPU reads both.
        unsafe {
            std::ptr::write_volatile(entry_ptr, entry);
            fence(Ordering::SeqCst);
            std::ptr::write_volatile(gp_put_ptr, self.put % ENTRIES);
            fence(Ordering::SeqCst);
            std::ptr::write_volatile(
                self.doorbell.add(NVC361_NOTIFY_CHANNEL_PENDING / 4),
                self.token,
            );
        }
        Ok(())
    }

    /// Ring entries submitted so far, modulo the ring size.
    pub fn gp_put(&self) -> u32 {
        self.put % ENTRIES
    }

    /// The GPU's GPFIFO get pointer: entries it has fetched.
    pub fn gp_get(&self) -> u32 {
        let ring = self
            .ring
            .as_ref()
            .expect("ring lives as long as the channel");
        let gp_get_ptr = (ring.va() + USERD_OFFSET + NVC56F_USERD_GP_GET as u64) as *const u32;
        // SAFETY: the GPGet word lies inside the CPU-mapped USERD block.
        unsafe { std::ptr::read_volatile(gp_get_ptr) }
    }
}

impl Drop for Channel<'_> {
    fn drop(&mut self) {
        let gpu = self.space.gpu();
        let client = gpu.client();
        let ctl = client.ctl();
        let h = client.handle();
        if !self.doorbell.is_null() {
            // SAFETY: the doorbell mapping made in `new`.
            unsafe { libc::munmap(self.doorbell.cast(), USERMODE_SIZE as usize) };
        }
        if self.usermode != 0 {
            let _ = ctl.free(h, gpu.subdevice(), self.usermode);
        }
        if self.uvm_registered {
            let mut p = UvmUnregisterChannel {
                h_client: h,
                h_channel: self.gpfifo,
                rm_status: 0,
            };
            let _ = self
                .space
                .uvm_ioctl(UVM_UNREGISTER_CHANNEL, &mut p, |p| p.rm_status);
        }
        if self.channel_va != 0 {
            unreserve(self.channel_va, CHANNEL_VA_SIZE);
        }
        if self.compute != 0 {
            let _ = ctl.free(h, self.gpfifo, self.compute);
        }
        if self.gpfifo != 0 {
            let _ = ctl.free(h, self.group, self.gpfifo);
        }
        if self.ctxshare != 0 {
            let _ = ctl.free(h, self.group, self.ctxshare);
        }
        if self.group != 0 {
            let _ = ctl.free(h, gpu.device(), self.group);
        }
        // `ring` and `notifier` drop after this body, once nothing references them.
    }
}
