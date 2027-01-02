// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use rlx_metal::backend::MetalExecutable;

pub struct MetalBackend;

impl Backend for MetalBackend {
    fn supported_ops(&self) -> &'static [rlx_ir::OpKind] {
        rlx_metal::SUPPORTED_OPS
    }

    fn compile(&self, graph: Graph, options: &CompileOptions) -> Box<dyn ExecutableGraph> {
        use rlx_opt::pass::Pass as _;
        // Same If → primitive rewrite as the CPU pipeline; `Op::While`
        // runs as a host loop (the one-op host fallback).
        let graph = rlx_opt::LowerIf.run(graph);
        let dispatch = options.kernel_dispatch;
        let graph = rlx_opt::legalize_or_rewrite_for_backend_with_config(
            graph,
            rlx_metal::SUPPORTED_OPS,
            dispatch,
        )
        .unwrap_or_else(|errors| {
            panic!("{}", rlx_opt::format_legalize_error("metal", &errors));
        });
        let graph = apply_scan_device_preference(graph, options);
        let graph = crate::precompile::precompile_cleanup(graph, options);
        // Metal's binary kernels are stride-aware, so it deliberately skips
        // `LegalizeBroadcast` — but its attention kernel indexes a Custom mask
        // at a hard-coded `mask[b * S_k + k]`, so a `[1, S_k]` mask still has to
        // be widened. Just that one rewrite, not the whole pass.
        let graph = rlx_opt::legalize_custom_attention_mask(graph);

        // Hand the policy to MetalExecutable so the rewrite runs AFTER
        // its internal fusion passes (avoids breaking pattern matchers).
        let (graph, io_manifest) =
            cpu_low_precision::prepare_f32_exec_graph_keeping_half_matmul_weights(graph);
        Box::new(MetalExecutableWrapper {
            inner: MetalExecutable::compile_with_policy(
                graph,
                options.policy.clone(),
                Some(rlx_metal::SUPPORTED_OPS),
                options.rng,
            ),
            io_manifest,
        })
    }

    fn compile_lir(&self, lir: LirModule, options: &CompileOptions) -> Box<dyn ExecutableGraph> {
        use rlx_opt::pass::Pass as _;
        let mut graph = lir.into_graph();
        graph = rlx_opt::LowerIf.run(graph);
        let dispatch = options.kernel_dispatch;
        let mut graph = rlx_opt::legalize_or_rewrite_for_backend_with_config(
            graph,
            rlx_metal::SUPPORTED_OPS,
            dispatch,
        )
        .unwrap_or_else(|errors| {
            panic!("{}", rlx_opt::format_legalize_error("metal", &errors));
        });
        graph = apply_scan_device_preference(graph, options);
        graph = crate::precompile::precompile_cleanup(graph, options);
        // See `compile` — same one rewrite, for the same reason.
        graph = rlx_opt::legalize_custom_attention_mask(graph);
        let (graph, io_manifest) =
            cpu_low_precision::prepare_f32_exec_graph_keeping_half_matmul_weights(graph);
        Box::new(MetalExecutableWrapper {
            inner: MetalExecutable::compile_from_fused(
                graph,
                options.policy.clone(),
                Some(rlx_metal::SUPPORTED_OPS),
                options.rng,
                options.disable_mpsgraph,
            ),
            io_manifest,
        })
    }
}

struct MetalExecutableWrapper {
    inner: MetalExecutable,
    io_manifest: cpu_low_precision::IoDtypeManifest,
}

unsafe impl Send for MetalExecutableWrapper {}

impl ExecutableGraph for MetalExecutableWrapper {
    fn capabilities(&self) -> crate::ExecutableCapabilities {
        crate::ExecutableCapabilities {
            clone: true,
            gpu_handles: true,
            kv_resident: true,
            typed_io: true,
            async_pipeline: true,
            active_extent: true,
            ..crate::ExecutableCapabilities::NONE
        }
    }

    fn set_param(&mut self, name: &str, data: &[f32]) {
        self.inner.set_param(name, data);
    }

    fn set_param_range(&mut self, name: &str, byte_offset: usize, data: &[u8]) -> bool {
        self.inner.set_param_range(name, byte_offset, data)
    }

    fn finalize_params(&mut self) {
        self.inner.preload_qmatmul_weights();
    }

    fn run(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.inner.run(inputs)
    }
    fn run_read_outputs(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: Option<&[usize]>,
    ) -> Vec<Vec<f32>> {
        self.inner.run_read_outputs(inputs, read_indices)
    }
    fn bind_gpu_handle(&mut self, name: &str, data: &[f32]) -> bool {
        self.inner.bind_gpu_handle(name, data)
    }
    fn optimizer_step_resident(
        &mut self,
        trainable: &[(String, Vec<usize>)],
        step: &mut dyn FnMut(&str, &[usize], &mut [f32], &[f32]),
    ) -> bool {
        self.inner
            .optimizer_step_resident(trainable, |n, s, p, g| step(n, s, p, g));
        true
    }
    fn has_gpu_handle(&self, name: &str) -> bool {
        self.inner.has_gpu_handle(name)
    }
    fn update_gpu_handle_slice(&mut self, name: &str, offset_elems: usize, data: &[f32]) -> bool {
        self.inner.update_gpu_handle_slice(name, offset_elems, data)
    }
    fn set_gpu_handle_feed(&mut self, handle_name: &str, output_index: usize) -> bool {
        self.inner.set_gpu_handle_feed(handle_name, output_index);
        true
    }
    fn read_gpu_handle(&self, name: &str) -> Option<Vec<f32>> {
        self.inner.read_gpu_handle(name)
    }
    fn register_kv_row_feed(&mut self, handle_name: &str, output_index: usize) -> bool {
        self.inner.register_kv_row_feed(handle_name, output_index);
        true
    }
    fn feed_kv_row(&mut self, src_row: usize, dst_row: usize, row_elems: usize) -> bool {
        self.inner.feed_kv_row(src_row, dst_row, row_elems);
        true
    }
    fn feed_kv_batch_major(
        &mut self,
        dst_row: usize,
        batch: usize,
        seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        self.inner
            .feed_kv_batch_major(dst_row, batch, seq_cap, row_elems);
        true
    }
    fn feed_kv_batch_major_src(
        &mut self,
        src_row: usize,
        src_seq_cap: usize,
        dst_row: usize,
        batch: usize,
        dst_seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        self.inner.feed_kv_batch_major_src(
            src_row,
            src_seq_cap,
            dst_row,
            batch,
            dst_seq_cap,
            row_elems,
        );
        true
    }
    fn feed_kv_batch_major_ragged(
        &mut self,
        src_row: usize,
        src_seq_cap: usize,
        dst_rows: &[usize],
        dst_seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        self.inner.feed_kv_batch_major_ragged(
            src_row,
            src_seq_cap,
            dst_rows,
            dst_seq_cap,
            row_elems,
        );
        true
    }
    fn read_output_row(&self, out_idx: usize, row: usize, row_inner: usize) -> Option<Vec<f32>> {
        Some(self.inner.read_graph_output_row(out_idx, row, row_inner))
    }
    fn run_slots(&mut self, inputs: &[&[f32]]) -> &[(usize, usize)] {
        self.inner.run_slots(inputs)
    }
    fn arena_ptr(&self) -> *const u8 {
        self.inner.arena_ptr()
    }
    fn commit_no_wait(&mut self, inputs: &[(&str, &[f32])]) {
        self.inner.commit_no_wait(inputs);
    }
    fn sync_pending(&mut self) {
        self.inner.sync_pending();
    }
    fn run_pipelined(&mut self, input_sets: &[Vec<(&str, &[f32])>]) -> Vec<Vec<Vec<f32>>> {
        self.inner.run_pipelined(input_sets)
    }
    fn set_active_extent(&mut self, extent: Option<(usize, usize)>) {
        self.inner.set_active_extent(extent);
    }

    fn set_rng(&mut self, rng: rlx_ir::RngOptions) {
        self.inner.set_rng(rng);
    }

    fn rng(&self) -> rlx_ir::RngOptions {
        self.inner.rng()
    }

    /// Typed param upload — accepts F16/BF16 host bytes by widening
    /// to F32 first, then routing through `set_param` (which may
    /// re-narrow into an F16 arena slot under AutoMixedPrecision).
    /// U8/I8 packed weights and native integer/F64 params copy
    /// directly into the arena. F16 host bytes skip the widen only
    /// when the param's storage is already F16 (Zonos half-weights).
    fn set_param_typed(&mut self, name: &str, data: &[u8], dtype: rlx_ir::DType) {
        // Integer control params (duration carry, masks) live as F32 in the
        // Metal arena after `widen_integer_activations_to_f32`. Match
        // `run_typed`: encode values as floats. Raw i64 bytes would be read
        // as denormals (i64 3 → ~4e-45) and zero Kitten ConcatFromSequence.
        if matches!(
            dtype,
            rlx_ir::DType::I32 | rlx_ir::DType::I64 | rlx_ir::DType::U32 | rlx_ir::DType::Bool
        ) {
            let f32_buf = super::widen_bytes_to_f32(data, dtype);
            self.inner.set_param(name, &f32_buf);
            return;
        }
        if matches!(
            dtype,
            rlx_ir::DType::U8 | rlx_ir::DType::I8 | rlx_ir::DType::F64
        ) {
            self.inner.set_param_bytes(name, data);
            return;
        }
        if matches!(dtype, rlx_ir::DType::F16 | rlx_ir::DType::BF16)
            && self.inner.param_storage_dtype(name) == Some(dtype)
        {
            // Half weights into a slot of the same width: copy the bytes (no
            // f32 widen and re-narrow; keeps Metal Zonos under the 4 GiB cliff
            // and cuts a bf16 checkpoint's upload to a memcpy).
            self.inner.set_param_bytes(name, data);
            return;
        }
        if dtype == rlx_ir::DType::F32 {
            let s = rlx_ir::bytes::decode_le::<f32>(data);
            self.inner.set_param(name, s.as_ref());
        } else {
            let diag = data.len() > 1_000_000 && rlx_ir::env::var("RLX_METAL_PARAM_DIAG").is_some();
            let t0 = std::time::Instant::now();
            let f32_buf = super::widen_bytes_to_f32(data, dtype);
            let t_widen = t0.elapsed().as_secs_f64();
            let t0 = std::time::Instant::now();
            self.inner.set_param(name, &f32_buf);
            if diag {
                eprintln!(
                    "[param] {name} {}MB {dtype:?}: widen {:.0}ms + write {:.0}ms",
                    data.len() / 1_000_000,
                    t_widen * 1e3,
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
        }
    }

    /// Typed run. Integer inputs (I64 token ids, etc.) are copied
    /// directly into the unified-memory arena; F32/F16/BF16 widen
    /// through the existing host path. Outputs use native arena bytes.
    fn run_typed(
        &mut self,
        inputs: &[(&str, &[u8], rlx_ir::DType)],
    ) -> Vec<(Vec<u8>, rlx_ir::DType)> {
        self.inner.run_typed(inputs)
    }

    fn copy_params_from(&mut self, src: &dyn ExecutableGraph) -> bool {
        let Some(src_any) = src.executable_as_any() else {
            return false;
        };
        let Some(src_wrap) = src_any.downcast_ref::<MetalExecutableWrapper>() else {
            return false;
        };
        let Some(dst_any) = self.executable_as_any_mut() else {
            return false;
        };
        let Some(dst_wrap) = dst_any.downcast_mut::<MetalExecutableWrapper>() else {
            return false;
        };
        dst_wrap.inner.copy_params_from(&src_wrap.inner)
    }

    fn param_already_set(&self, name: &str) -> bool {
        self.inner.param_already_set(name)
    }

    fn has_param(&self, name: &str) -> Option<bool> {
        Some(self.inner.has_param(name))
    }

    fn memory_stats(&self) -> Option<super::MemoryStats> {
        let s = self.inner.memory_stats();
        Some(super::MemoryStats {
            arena_bytes: s.arena_bytes,
            weight_buffer_bytes: s.weight_buffer_bytes,
            weight_params: s.weight_params,
            shared_weight_params: s.shared_weight_params,
            packed_weights: s.packed_weights,
            folded_weight_transposes: s.folded_weight_transposes,
            mpsgraph: s.mpsgraph,
            mpsgraph_hybrid: s.mpsgraph_hybrid,
        })
    }

    fn share_params_from(&mut self, src: &dyn ExecutableGraph) -> bool {
        let Some(src_any) = src.executable_as_any() else {
            return false;
        };
        let Some(src_wrap) = src_any.downcast_ref::<MetalExecutableWrapper>() else {
            return false;
        };
        let Some(dst_any) = self.executable_as_any_mut() else {
            return false;
        };
        let Some(dst_wrap) = dst_any.downcast_mut::<MetalExecutableWrapper>() else {
            return false;
        };
        dst_wrap.inner.share_weights_from(&src_wrap.inner)
    }

    fn executable_as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn executable_as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    fn clone_box(&self) -> Box<dyn ExecutableGraph> {
        Box::new(MetalExecutableWrapper {
            inner: self.inner.clone_for_cache(),
            io_manifest: self.io_manifest.clone(),
        })
    }
}
