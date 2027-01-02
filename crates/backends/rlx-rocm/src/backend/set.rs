// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `set` — extracted from the `backend` module for navigability (see `mod.rs`).

#![allow(unused_imports)]

use super::elem_off_u32;
use crate::arena::{Arena, HalfDtype, plan_f32_uniform};
use crate::device::{RocmContext, rocm_blas, rocm_blas_lt, rocm_context, rocm_dnn};
use crate::hip::{HipBuffer, HipDeviceptr};
use crate::hipblas::{
    HipblasComputeType, HipblasContext, HipblasDatatype, HipblasOperation, hipblas_gemm_default,
};
use crate::hipblaslt::HipblasLtContext;
use crate::host_staging::F32HostSlot;
use crate::miopen::MiopenContext;
use rlx_ir::op::{Activation, BinaryOp, CmpOp, MaskKind, ReduceOp};
use rlx_ir::{Graph, NodeId, Op};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;

use super::*;

impl RocmExecutable {
    /// Hint the next `run` to process only the first `actual` rows
    /// along the bucket axis (out of `upper`, the compile extent).
    /// Honored when every step in the schedule is in the safe set.
    /// See PLAN L1.
    pub fn set_active_extent(&mut self, extent: Option<(usize, usize)>) {
        self.active_extent = extent;
    }

    /// Un-arm the static-weight-pack skip: a param write makes every pack that
    /// consumes it stale.
    ///
    /// Without this, `run(); set_param(w, ..); run()` keeps the FIRST run's
    /// fused QKV / gate+up pack and the consuming GEMM silently computes with
    /// the old weights — no error, just a wrong answer. That is the shape of
    /// every weight-swap workload: a training step, a LoRA merge, quantisation
    /// re-binding, a sweep harness reusing one executable across weight sets.
    fn invalidate_static_weight_packs(&mut self) {
        self.static_once_done = false;
    }

    /// Write a weight that lives as a slice of a pack param (`weight_packs`).
    /// False when `name` is not part of a pack.
    fn write_pack_part(&mut self, name: &str, data: &[f32]) -> bool {
        let Some(part) = self.pack_parts.get(name).cloned() else {
            return false;
        };
        let Some(&id) = self.param_offsets.get(&part.pack) else {
            return true;
        };
        if !self.arena.has(id) {
            return true;
        }
        let pack_base = self.arena.buffer.ptr + self.arena.offset(id) as u64;
        super::weight_packs::upload_pack_part(&self.ctx.runtime, &part, data, pack_base);
        true
    }

    /// Whether [`Self::set_param`] has somewhere to write `name`: a part of
    /// a weight pack or an arena slot. It ignores any other name.
    pub fn has_param(&self, name: &str) -> bool {
        self.pack_parts.contains_key(name)
            || self
                .param_offsets
                .get(name)
                .is_some_and(|&id| self.arena.has(id))
    }

    /// Upload every param from now on, including those resident in the
    /// shared param region, whose upload is otherwise skipped as a repeat of
    /// the bytes an earlier executable sent. For replacing weights: the
    /// bytes are new, and they land on the pages every executable of the
    /// scope maps.
    pub fn allow_param_overwrite(&mut self) {
        self.arena.shared_skip_upload.clear();
    }

    pub fn set_param(&mut self, name: &str, data: &[f32]) {
        let _device = crate::device::device_lock();
        self.invalidate_static_weight_packs();
        if self.write_pack_part(name, data) {
            return;
        }
        if let Some(&id) = self.param_offsets.get(name)
            && self.arena.has(id)
        {
            if self.arena.shared_skip_upload.contains(&id) {
                return;
            }
            let off_f32 = self.arena.offset(id) / 4;
            let bytes = data.len() * 4;
            let dst = self.arena.buffer.ptr + (off_f32 as u64) * 4;
            #[cfg(feature = "hipblaslt-lt-cache")]
            self.lt_cache.invalidate_range(dst, bytes as u64);
            unsafe {
                let _ = (self.ctx.runtime.hip_memcpy_htod)(dst, data.as_ptr() as *const _, bytes);
            }
        }
    }

    pub fn set_param_bytes(&mut self, name: &str, data: &[u8]) {
        let _device = crate::device::device_lock();
        self.invalidate_static_weight_packs();
        if self.pack_parts.contains_key(name) {
            let values = rlx_ir::bytes::decode_le::<f32>(data);
            self.write_pack_part(name, values.as_ref());
            return;
        }
        if let Some(&id) = self.param_offsets.get(name)
            && self.arena.has(id)
        {
            if self.arena.shared_skip_upload.contains(&id) {
                return;
            }
            let byte_off = self.arena.offset(id);
            #[cfg(feature = "hipblaslt-lt-cache")]
            self.lt_cache
                .invalidate_range(self.arena.buffer.ptr + byte_off as u64, data.len() as u64);
            crate::gguf_host::upload_param_bytes(&self.ctx, &mut self.arena.buffer, byte_off, data);
            return;
        }
        // Dropping a packed weight here is INVISIBLE at runtime — the arena is
        // zero-initialized, so the model simply computes zeros (Muse-Glimmer-30B
        // on MI100: every logit exactly 0.0). Surface it instead of guessing.
        if rlx_ir::env::flag("RLX_ROCM_PARAM_DIAG") {
            eprintln!(
                "[rlx-rocm] set_param_bytes DROPPED {name}: known={} arena_has={}",
                self.param_offsets.contains_key(name),
                self.param_offsets
                    .get(name)
                    .is_some_and(|&id| self.arena.has(id)),
            );
        }
    }

    pub fn set_param_half(&mut self, name: &str, dtype: HalfDtype, bits: &[u16]) {
        let _device = crate::device::device_lock();
        self.invalidate_static_weight_packs();
        let id = match self.param_offsets.get(name) {
            Some(&id) if self.arena.has(id) => id,
            _ => return,
        };
        // Never read otherwise: its f32 slot is, so there is nothing to keep.
        if !half_gemm_supported(&self.ctx, self.blas.as_ref(), dtype) {
            return;
        }
        let f32_off = elem_off_u32(self.arena.offset(id));
        let off = self
            .arena
            .register_half_param(&self.ctx, id, f32_off, bits.len(), dtype);
        if let Some(buf) = self.arena.half_buffer.as_mut() {
            let bytes = bits.len() * 2;
            let dst = buf.ptr + (off as u64) * 2;
            unsafe {
                let _ = (self.ctx.runtime.hip_memcpy_htod)(dst, bits.as_ptr() as *const _, bytes);
            }
        }
    }

    pub fn set_gpu_handle_feed(&mut self, handle_name: &str, output_index: usize) {
        self.gpu_handle_feeds
            .insert(handle_name.to_string(), output_index);
    }
}
