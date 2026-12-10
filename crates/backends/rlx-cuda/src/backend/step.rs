// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::elem_off_u32;
use rlx_gpu_dispatch::indexing::{KernelKind as IndexingNdKind, Prologue as IndexingPrologue};
use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::CudaContext;
use rlx_ir::Op;

/// Compiled per-op instructions for the CUDA executor.
///
/// **Arena-offset field convention — learned the hard way (bug #4).**
/// The arena is one big `cudaMalloc` that routinely exceeds 4 GiB (a batch-16 conv
/// codec is ~5.6 GiB; `RLX_CUDA_ARENA_NO_REUSE` training graphs reach ~15 GiB).
/// `arena.offset()` returns a **byte** offset (`usize`) that can be `> u32::MAX`.
/// Two storage forms appear in the fields below; mixing them up silently corrupts
/// training, so keep them straight:
///   * `*_byte_off: u64` — a raw byte offset. MUST be `u64`. An `as u32` cast wraps
///     mod 2^32 past 4 GiB, so the kernel reads/writes a stray in-arena address that
///     lands on a live gradient buffer under slot reuse → ~1e6x amplification → NaN.
///     (That *was* bug #4: `Conv2dBackward*` stored bytes as `u32`; a 4.34 GiB dx
///     offset wrapped to 1.14 GiB and clobbered a live gradient.)
///   * `*_off` / `*_off_f32: u32` — an **f32-element index** (`arena.offset()/4`).
///     Fits `u32` for arenas up to ~17 GiB, which is the kernels' addressing ceiling
///     anyway, so `u32` is fine here.
/// Rule: store `arena.offset(id) as u32` (bytes) ⇒ use `u64`; store
/// `elem_off_u32(arena.offset(id))` (f32 index) ⇒ `u32` is fine. Non-f32 buffers
/// (fp8 / packed / quant / GaussianSplat blobs) aren't 4-aligned, so they use the
/// `*_byte_off: u64` byte form. Launch/step_offsets sites then pass
/// `(*byte_off / 4) as u32` (the f32 index) to the kernel.
/// A `Step::GatherBinary` table: up to eight row segments (an axis-0 Concat
/// read in place). Segment `j` holds rows `[ends[j-1], ends[j])` (unused
/// ends: `rows`) at element offset `offs[j]`, negated when bit `j` of `neg`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GatherTable {
    pub rows: u32,
    pub ends: [u32; 7],
    pub offs: [u32; 8],
    pub neg: u32,
    pub n_seg: u32,
}

impl GatherTable {
    pub(crate) fn segments(&self) -> impl Iterator<Item = u32> + '_ {
        self.offs[..self.n_seg as usize].iter().copied()
    }
}

#[derive(Clone)]
pub(crate) enum Step {
    Matmul {
        m: u32,
        k: u32,
        n: u32,
        a_off_f32: u32,
        b_off_f32: u32,
        c_off_f32: u32,
        batch: u32,
        a_batch_stride: u32,
        b_batch_stride: u32,
        c_batch_stride: u32,
        has_bias: u32,
        bias_off_f32: u32,
        act_id: u32,
        /// `Some((byte_off, dtype))` when B is an F16/BF16 weight kept at 2 B in
        /// its own slot at `byte_off`: the step widens it into the f32 scratch at
        /// `b_off_f32` first, so every GEMM tier below still runs in f32.
        b_half: Option<(u64, crate::arena::HalfDtype)>,
    },
    /// `c = (a · b)ᵀ`, row-major a [m, k], b [k, n] → c [n, m]: a 2-D f32
    /// `MatMul` writing straight into the `[1, 0]` Transpose reading it
    /// (`arena::matmul_transpose_folds`). cuBLAS `sgemm(T, T)`; a naive
    /// kernel without cuBLAS.
    MatmulT {
        m: u32,
        k: u32,
        n: u32,
        a_off: u32,
        b_off: u32,
        c_off: u32,
    },
    /// Native FP8 tensor-core GEMM (cublasLt). TN: lhs[m,k]·rhs[n,k]ᵀ. All
    /// offsets are BYTES into the arena (codes are u8, scales/out/bias f32).
    ScaledMatMul {
        m: u32,
        k: u32,
        n: u32,
        lhs_byte_off: u64,
        rhs_byte_off: u64,
        lhs_scale_byte_off: u64,
        rhs_scale_byte_off: u64,
        out_byte_off: u64,
        has_bias: u32,
        bias_byte_off: u64,
        lhs_e5m2: u32,
        rhs_e5m2: u32,
    },
    /// Per-tensor amax → f32 scale for a tensor about to be FP8-quantized.
    ScaledQuantScale {
        x_off_f32: u32,
        scale_off_f32: u32,
        n: u32,
        max_finite: f32,
    },
    /// Encode f32 → FP8 codes (per-tensor scale). `e5m2`: 0=E4M3, 1=E5M2.
    ScaledQuantizeFp8 {
        x_off_f32: u32,
        scale_off_f32: u32,
        out_byte_off: u64,
        n: u32,
        e5m2: u32,
    },
    /// Decode-and-accumulate GEMM fallback (non-tensor-core) for block / FP4 /
    /// FP6 configs cublasLt can't do. Byte offsets for codes/scales; f32-element
    /// offsets for out/bias.
    ScaledMatMulDecode {
        m: u32,
        k: u32,
        n: u32,
        lhs_byte_off: u64,
        rhs_byte_off: u64,
        lhs_scale_byte_off: u64,
        rhs_scale_byte_off: u64,
        out_off_f32: u32,
        lhs_fmt: u32,
        rhs_fmt: u32,
        scale_mode: u32,
        block: u32,
        has_bias: u32,
        bias_off_f32: u32,
    },
    /// Native low-precision *grouped* (MoE) decode-GEMM — expert-indexed
    /// `ScaledMatMulDecode`. Weight codes `[E,N,K]`, per-expert scales/bias.
    ScaledGroupedMatMulDecode {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        input_byte_off: u64,
        weight_byte_off: u64,
        input_scale_byte_off: u64,
        weight_scale_byte_off: u64,
        idx_off_f32: u32,
        out_off_f32: u32,
        bias_off_f32: u32,
        lhs_fmt: u32,
        rhs_fmt: u32,
        scale_mode: u32,
        block: u32,
        has_bias: u32,
    },
    /// General (all-format/all-layout) scale producer.
    ScaledQuantScaleGeneral {
        x_off_f32: u32,
        scale_byte_off: u64,
        rows: u32,
        cols: u32,
        fmt: u32,
        scale_mode: u32,
        block: u32,
    },
    /// General (all-format/all-layout) quantize producer.
    ScaledQuantizeGeneral {
        x_off_f32: u32,
        scale_byte_off: u64,
        out_byte_off: u64,
        rows: u32,
        cols: u32,
        fmt: u32,
        scale_mode: u32,
        block: u32,
    },
    ScaledDequantizeGeneral {
        codes_byte_off: u64,
        scale_byte_off: u64,
        out_off_f32: u32,
        rows: u32,
        cols: u32,
        fmt: u32,
        scale_mode: u32,
        block: u32,
    },
    Binary {
        n: u32,
        a_off: u32,
        b_off: u32,
        c_off: u32,
        op: u32,
    },
    /// Broadcasting element-wise binary (folds an elided `Op::Expand`): output is
    /// contiguous `[n]`; operands read through per-axis strides packed in
    /// `meta_idx` = `[out_dims[rank], a_strides[rank], b_strides[rank]]`.
    BinaryBroadcast {
        n: u32,
        a_off: u32,
        b_off: u32,
        c_off: u32,
        op: u32,
        rank: u32,
        meta_idx: usize,
    },
    Compare {
        n: u32,
        a_off: u32,
        b_off: u32,
        c_off: u32,
        op: u32,
    },
    Unary {
        n: u32,
        in_off: u32,
        out_off: u32,
        op: u32,
    },
    Where {
        n: u32,
        cond_off: u32,
        x_off: u32,
        y_off: u32,
        out_off: u32,
    },
    /// Element-wise fused multiply-add: `out = a * b + c` (single rounding).
    Fma {
        n: u32,
        a_off: u32,
        b_off: u32,
        c_off: u32,
        out_off: u32,
    },
    Reduce {
        outer: u32,
        inner: u32,
        in_off: u32,
        out_off: u32,
        op: u32,
    },
    Softmax {
        // number of independent softmax vectors (= outer * stride, batch-scaled)
        num_rows: u32,
        // length of the softmax axis
        axis_len: u32,
        // element stride along the softmax axis (1 = contiguous last axis)
        stride: u32,
        in_off: u32,
        out_off: u32,
    },
    ReluBackward {
        n: u32,
        x_off: u32,
        dy_off: u32,
        dx_off: u32,
    },
    ActivationBackward {
        n: u32,
        x_off: u32,
        dy_off: u32,
        dx_off: u32,
        op: u32,
    },
    SoftmaxCrossEntropy {
        outer: u32,
        inner: u32,
        logits_off: u32,
        targets_off: u32,
        out_off: u32,
    },
    SoftmaxCrossEntropyWithLogits {
        outer: u32,
        inner: u32,
        logits_off: u32,
        labels_off: u32,
        out_off: u32,
    },
    SoftmaxCrossEntropyBackward {
        outer: u32,
        inner: u32,
        logits_off: u32,
        labels_off: u32,
        d_loss_off: u32,
        out_off: u32,
    },
    LayerNorm {
        outer: u32,
        inner: u32,
        in_off: u32,
        out_off: u32,
        gamma_off: u32,
        beta_off: u32,
        eps_bits: u32,
        op: u32,
    },
    FusedResidualLn {
        outer: u32,
        inner: u32,
        in_off: u32,
        residual_off: u32,
        bias_off: u32,
        gamma_off: u32,
        beta_off: u32,
        out_off: u32,
        eps_bits: u32,
        has_bias: u32,
    },
    FusedResidualRmsNorm {
        outer: u32,
        inner: u32,
        in_off: u32,
        residual_off: u32,
        bias_off: u32,
        gamma_off: u32,
        beta_off: u32,
        out_off: u32,
        eps_bits: u32,
        has_bias: u32,
    },
    AdaLayerNorm {
        outer: u32,
        inner: u32,
        in_off: u32,
        scale_off: u32,
        shift_off: u32,
        out_off: u32,
        eps_bits: u32,
        layer_norm: u32,
        meta_idx: usize,
    },
    GatedResidual {
        total: u32,
        inner: u32,
        x_off: u32,
        y_off: u32,
        gate_off: u32,
        out_off: u32,
        meta_idx: usize,
    },
    AdaLayerNormBackward {
        mod_rows: u32,
        seq_per_mod: u32,
        inner: u32,
        x_off: u32,
        scale_off: u32,
        dy_off: u32,
        out_off: u32,
        eps_bits: u32,
        layer_norm: u32,
    },
    GatedResidualBackward {
        mod_rows: u32,
        seq_per_mod: u32,
        inner: u32,
        y_off: u32,
        gate_off: u32,
        dy_off: u32,
        out_off: u32,
    },
    Gather {
        n_out: u32,
        n_idx: u32,
        dim: u32,
        vocab: u32,
        in_off: u32,
        idx_off: u32,
        out_off: u32,
    },
    GatherAxis {
        total: u32,
        outer: u32,
        axis_dim: u32,
        num_idx: u32,
        trailing: u32,
        table_off: u32,
        idx_off: u32,
        out_off: u32,
    },
    /// Leading-axis Gathers fused with what reads them
    /// (`arena::gather_folds`): `n_tab` tables and their index offsets.
    GatherBinary {
        n_out: u32,
        dim: u32,
        tabs: [GatherTable; 3],
        idx: [u32; 3],
        n_tab: u32,
        out_off: u32,
        mode: crate::arena::GatherMode,
        /// `meta_buffers` index of the per-element output offsets (a folded
        /// Transpose) when `has_out_map`, else of a one-element placeholder.
        out_map: usize,
        has_out_map: bool,
        /// `(k, coefficient offset)`: each output row sums `k` fused values
        /// with their coefficients (`GatherFold::contract`); `k = 0`: none.
        contract: (u32, u32),
    },
    Narrow {
        total: u32,
        outer: u32,
        inner: u32,
        axis_in_size: u32,
        axis_out_size: u32,
        start: u32,
        in_off: u32,
        out_off: u32,
    },
    /// In-place KV append (`Op::KvAppend`). Writes the new token's row
    /// (`src_off`, `outer * inner` elems) into the cache at sequence index
    /// `pos`. `dst_off` ALIASES input 0 — the shared memory planner maps this
    /// op's output onto its cache input (`rlx-compile/src/memory.rs`), so the
    /// write mutates the cache in place and leaves every other row alone.
    /// Mirrors rlx-metal's `Thunk::KvAppend`.
    KvAppend {
        src_off: u32,
        dst_off: u32,
        outer: u32,
        seq_cap: u32,
        pos: u32,
        inner: u32,
    },
    Argmax {
        outer: u32,
        inner: u32,
        in_off: u32,
        out_off: u32,
    },
    Transpose {
        rank: u32,
        out_total: u32,
        in_off: u32,
        out_off: u32,
        meta_idx: usize,
    },
    Expand {
        rank: u32,
        out_total: u32,
        in_off: u32,
        out_off: u32,
        meta_idx: usize,
    },
    /// Up to four consecutive inputs of an `Op::Concat`, one dispatch: they
    /// fill output-axis positions `[start, start + span)`, input `j` ending
    /// at group position `ends[j]` (unused: `span`). `total = outer · span ·
    /// inner`.
    Concat {
        total: u32,
        inner: u32,
        span: u32,
        axis_out_size: u32,
        start: u32,
        ends: [u32; 3],
        in_offs: [u32; 4],
        n_in: u32,
        out_off: u32,
        /// Bit `j`: input `j` is read negated (a folded `Neg`).
        neg_mask: u32,
    },
    Attention {
        batch: u32,
        heads: u32,
        seq_q: u32,
        seq_k: u32,
        head_dim: u32,
        q_off: u32,
        k_off: u32,
        v_off: u32,
        out_off: u32,
        mask_off: u32,
        mask_kind: u32,
        scale_bits: u32,
        softcap_bits: u32,
        window: u32,
        seq_q_stride: u32,
        seq_k_stride: u32,
        mask_batch_stride: u32,
        mask_head_stride: u32,
        q_batch_stride: u32,
        q_head_stride: u32,
        q_seq_stride: u32,
        k_batch_stride: u32,
        k_head_stride: u32,
        k_seq_stride: u32,
        v_batch_stride: u32,
        v_head_stride: u32,
        v_seq_stride: u32,
        o_batch_stride: u32,
        o_head_stride: u32,
        o_seq_stride: u32,
    },
    /// Native fused-attention core (`fused_attn_block` kernel): inline RoPE +
    /// SDPA over the packed QKV scratch `[B,S,3*inner]` → attn scratch
    /// `[B,S,inner]`. One block per (batch·head); `seq*seq` f32 of shared
    /// memory hold the score matrix. The QKV / out projections are separate
    /// `Step::Matmul`s emitted by the same `Op::FusedAttentionBlock` arm.
    FusedAttn {
        qkv_off: u32,
        mask_off: u32,
        cos_off: u32,
        sin_off: u32,
        out_off: u32,
        batch: u32,
        seq: u32,
        heads: u32,
        head_dim: u32,
        mask_kind: u32,
        scale_bits: u32,
        has_rope: u32,
    },
    AttentionBackward {
        batch: u32,
        heads: u32,
        seq_q: u32,
        seq_k: u32,
        head_dim: u32,
        q_off: u32,
        k_off: u32,
        v_off: u32,
        dy_off: u32,
        out_off: u32,
        mask_off: u32,
        mask_kind: u32,
        scale_bits: u32,
        window: u32,
        wrt: u32,
        /// f32 offset of the `(lse, δ)` row statistics scratch the tiled
        /// kernels use, or [`ATTN_BWD_NO_STATS`] when the shape takes the
        /// small shared-memory kernel. Shared by every such step, so it is in
        /// the write set and the steps serialize.
        stats_off: u32,
    },
    Rope {
        n_total: u32,
        seq: u32,
        head_dim: u32,
        half: u32,
        /// Partial rotary: half of the rotated width `n_rot` (Gemma 4 global
        /// layers use n_rot < head_dim). Equals `half` for full rotation.
        rot_half: u32,
        in_off: u32,
        cos_off: u32,
        sin_off: u32,
        out_off: u32,
        last_dim: u32,
        interleaved: u32,
    },
    Cumsum {
        outer: u32,
        inner: u32,
        in_off: u32,
        out_off: u32,
        exclusive: u32,
    },
    CumScan {
        outer: u32,
        inner: u32,
        in_off: u32,
        out_off: u32,
        exclusive: u32,
        is_max: u32,
    },
    TopK {
        outer: u32,
        inner: u32,
        k: u32,
        in_off: u32,
        out_off: u32,
        /// Split-N form (`k = 16` over a wide row): device scratch pointer, or `0`.
        scratch_ptr: u64,
    },
    GroupedMatmul {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        in_off: u32,
        w_off: u32,
        idx_off: u32,
        out_off: u32,
    },
    ScatterAddZero {
        out_off: u32,
        out_total: u32,
    },
    ScatterAddAcc {
        out_off: u32,
        upd_off: u32,
        idx_off: u32,
        num_updates: u32,
        trailing: u32,
        out_dim: u32,
    },
    DequantMatmul {
        m: u32,
        k: u32,
        n: u32,
        block_size: u32,
        scheme_id: u32,
        x_off: u32,
        w_off: u32,
        scale_off: u32,
        zp_off: u32,
        out_off: u32,
    },
    /// GGUF K-quant weights — GPU dequant scratch + cuBLAS (host fallback).
    DequantMatmulGguf {
        m: u32,
        k: u32,
        n: u32,
        scheme_id: u32,
        // u64: packed 27B arenas exceed 4 GiB — truncating byte offs to u32
        // wraps and reads the wrong slot (prompt-loop / garbage logits).
        x_byte_off: u64,
        w_byte_off: u64,
        out_byte_off: u64,
    },
    /// MLX affine / mxfp — on-device `dequant_matmul_mlx`.
    DequantMatmulMlx {
        m: u32,
        k: u32,
        n: u32,
        scheme: rlx_ir::quant::QuantScheme,
        x_byte_off: u64,
        w_byte_off: u64,
        scale_byte_off: u64,
        zp_byte_off: u64,
        out_byte_off: u64,
    },
    /// MxFp4x2 two-level residual E2M1: decode `w_q`=[plane0|plane1] +
    /// `scale`=[s0|s1] into f32 [n,k] scratch, then `matmul_bt` x·Wᵀ.
    DequantMatmulMxFp4x2 {
        m: u32,
        k: u32,
        n: u32,
        group: u32,
        x_byte_off: u64,
        w_byte_off: u64,
        scale_byte_off: u64,
        out_byte_off: u64,
    },
    DequantGroupedMatmulGguf {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        scheme_id: u32,
        x_byte_off: u64,
        w_byte_off: u64,
        idx_byte_off: u64,
        out_byte_off: u64,
    },
    /// MLX-affine MoE grouped matmul on the host (no native CUDA kernel).
    DequantGroupedMatmulMlxHost {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        scheme: rlx_ir::quant::QuantScheme,
        x_byte_off: u64,
        w_byte_off: u64,
        scale_byte_off: u64,
        zp_byte_off: u64,
        idx_byte_off: u64,
        out_byte_off: u64,
        scale_bf16: bool,
    },
    /// Native on-device MXFP4 grouped (MoE) decode-GEMM — replaces the host-delegate
    /// for the `MlxMxfp4` scheme (decodes e2m1 nibbles in registers during the GEMM,
    /// no host round-trip, no f32 weight). Scales are f32 in the arena.
    DequantGroupedMatmulMlxNative {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        group_size: u32,
        x_byte_off: u64,
        w_byte_off: u64,
        scale_byte_off: u64,
        idx_byte_off: u64,
        out_byte_off: u64,
    },
    Sample {
        outer: u32,
        inner: u32,
        in_off: u32,
        out_off: u32,
        top_k: u32,
        top_p_bits: u32,
        temp_bits: u32,
        seed_lo: u32,
        seed_hi: u32,
    },
    /// [`Op::RngNormal`] fill — dispatched on-device (Philox / Zero, which are
    /// graph-capture-safe) or via a host cold-fill (Ort / Bnns). See
    /// [`Step::graph_capture_safe`].
    RngNormal {
        dst_byte_off: u64,
        len: u32,
        mean: f32,
        scale: f32,
        key: u64,
        op_seed: Option<f32>,
    },
    /// [`Op::RngUniform`] fill — see [`Step::RngNormal`] for the dispatch /
    /// capture-safety contract.
    RngUniform {
        dst_byte_off: u64,
        len: u32,
        low: f32,
        high: f32,
        key: u64,
        op_seed: Option<f32>,
    },
    SelectiveScan {
        batch: u32,
        seq: u32,
        hidden: u32,
        state_size: u32,
        x_off: u32,
        delta_off: u32,
        a_off: u32,
        b_off: u32,
        c_off: u32,
        out_off: u32,
    },
    /// 1D FFT — native GPU (f32 pow2) or host fallback.
    Fft {
        src_byte_off: u64,
        dst_byte_off: u64,
        outer: u32,
        n_complex: u32,
        inverse: bool,
        norm_tag: u32,
        dtype_tag: u32,
        use_gpu: bool,
        /// When true, `src_byte_off` points at an `n`-wide **real** signal (row
        /// stride `n`) instead of the 2N `[re|im]` block — the native FFT kernel
        /// reads `re` from it and uses `im = 0`, fusing the real→complex
        /// `Sub`+`Concat` zero-pad away. Only set by the native-cuda-fft fusion
        /// for stockham-eligible sizes.
        real_input: bool,
    },
    /// `Op::Fft` (f32, `n` ≤ 1024) reading and writing through per-element
    /// offset maps (`meta_buffers[in_map]`, `[out_map]`): the Transposes
    /// around it folded in (`arena::fft_folds`).
    FftMapped {
        src_off: u32,
        dst_off: u32,
        in_map: usize,
        out_map: usize,
        outer: u32,
        n_complex: u32,
        inverse: bool,
        norm_tag: u32,
        /// Folded input scale (`arena::FftFold::scale`), times the norm's.
        pre_scale: f32,
    },
    /// Fixed-point 1D FFT (`Op::FftQ`) — host fallback.
    ///
    /// This arena stores integer tensors as f32 *values*, so the adapter
    /// converts f32→i32 on the way in and i32→f32 on the way out. See
    /// [`rlx_gpu_host::run_fft1d_q_valued`] for the exactness bound.
    FftQ {
        src_byte_off: u64,
        dst_byte_off: u64,
        outer: u32,
        n_complex: u32,
        inverse: bool,
        norm_tag: u32,
        scale_tag: u32,
    },
    /// Log-mel from block-layout FFT spectrum — host fallback.
    LogMelHost {
        spec_byte_off: u64,
        filt_byte_off: u64,
        dst_byte_off: u64,
        outer: u32,
        n_fft: u32,
        n_bins: u32,
        n_mels: u32,
    },
    LogMelBackwardHost {
        spec_byte_off: u64,
        filt_byte_off: u64,
        dy_byte_off: u64,
        dst_byte_off: u64,
        outer: u32,
        n_fft: u32,
        n_bins: u32,
        n_mels: u32,
    },
    /// Welch PSD top-K from block-layout spectra — host fallback.
    WelchPeaksHost {
        spec_byte_off: u64,
        dst_byte_off: u64,
        welch_batch: u32,
        n_fft: u32,
        n_segments: u32,
        k: u32,
    },
    /// Native GPU WelchPeaks (in-arena, no D2H).
    WelchPeaksGpu {
        spec_off: u32,
        dst_off: u32,
        welch_batch: u32,
        n_fft: u32,
        n_segments: u32,
        k: u32,
        n_bins: u32,
    },
    /// Ternary-pruned radix-2 butterfly stage (interleaved C64).
    FftButterflyStage {
        state_off: u32,
        out_off: u32,
        gate_off: u32,
        rev_off: u32,
        tw_re_off: u32,
        tw_im_off: u32,
        batch: u32,
        n_fft: u32,
        stage: u32,
    },
    /// NCHW im2col — GPU kernel or host fallback (dynamic batch / `RLX_CUDA_IM2COL_HOST=1`).
    Im2ColHost {
        x_byte_off: u64,
        col_byte_off: u64,
        n: u32,
        c_in: u32,
        h: u32,
        w: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw_dil: u32,
        use_gpu: bool,
    },
    /// Host-staged batch-general reverse/flip.
    ReverseHost {
        src_byte_off: u64,
        dst_byte_off: u64,
        dims: Vec<u32>,
        rev_mask: Vec<bool>,
        elem_bytes: u32,
    },
    /// Host-staged constant/reflect/replicate/circular pad. `fill` is the
    /// constant value pre-encoded in the output dtype. Non-f32 fallback for
    /// [`Step::Pad`].
    PadHost {
        src_byte_off: u64,
        dst_byte_off: u64,
        in_dims: Vec<u32>,
        before: Vec<u32>,
        after: Vec<u32>,
        mode: rlx_ir::PadMode,
        fill: Vec<u8>,
        elem_bytes: u32,
    },
    /// Native on-GPU f32 pad. `meta` = `[out_dims, in_dims, before, in_strides]`
    /// (each rank-length). `mode`: 0=const 1=reflect 2=replicate 3=circular.
    Pad {
        n: u32,
        src_off: u32,
        dst_off: u32,
        mode: u32,
        fill: f32,
        rank: u32,
        meta_idx: usize,
    },
    /// Host-staged strided slice — non-f32 fallback for [`Step::Slice`].
    SliceHost {
        src_byte_off: u64,
        dst_byte_off: u64,
        in_dims: Vec<u32>,
        axis: u32,
        start: u32,
        len: u32,
        step: i64,
        elem_bytes: u32,
    },
    /// Native on-GPU f32 strided slice. `meta` = `[out_dims, in_strides]`.
    Slice {
        n: u32,
        src_off: u32,
        dst_off: u32,
        axis: u32,
        start: i32,
        step: i32,
        rank: u32,
        meta_idx: usize,
    },
    /// ArgMax/ArgMin over the middle of [outer, reduced, inner] on the GPU
    /// (`argreduce` / `argreduce_row`, f32-encoded indices).
    ArgReduce {
        src_byte_off: u64,
        dst_byte_off: u64,
        outer: u32,
        reduced: u32,
        inner: u32,
        is_max: bool,
    },
    /// Native axial 2-D RoPE (SAM2-style).
    AxialRope2d {
        in_off: u32,
        out_off: u32,
        batch: u32,
        seq: u32,
        hidden: u32,
        end_x: u32,
        end_y: u32,
        head_dim: u32,
        num_heads: u32,
        theta: f32,
        repeat_factor: u32,
    },
    /// Gated-DeltaNet scan (qwen35 linear layers). Native CUDA by default;
    /// `use_gpu=false` forces host D2H→CPU→H2D (`RLX_CUDA_GDN_HOST=1`).
    GatedDeltaNet {
        q_byte_off: u64,
        k_byte_off: u64,
        v_byte_off: u64,
        g_byte_off: u64,
        beta_byte_off: u64,
        state_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        heads: u32,
        state_size: u32,
        use_carry: bool,
        use_gpu: bool,
        /// 1 = per-channel gate (`g` is `[b,s,h,n]`, Kimi-K3 KDA).
        gate_per_channel: bool,
    },
    /// Single-layer LSTM via host fallback (D2H → CPU → H2D).
    Lstm {
        x_byte_off: u64,
        w_ih_byte_off: u64,
        w_hh_byte_off: u64,
        bias_byte_off: u64,
        h0_byte_off: u64,
        c0_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        carry: bool,
    },
    /// Native CUDA GRU (L=1 / unidir / no-carry / hidden ≤ 1024).
    Gru {
        x_byte_off: u64,
        w_ih_byte_off: u64,
        w_hh_byte_off: u64,
        b_ih_byte_off: u64,
        b_hh_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        /// h0 (carry) byte offset; 0 = no carry (h0 = 0).
        h0_byte_off: u64,
    },
    /// Host-staged GRU fallback (hidden > 1024).
    GruHost {
        x_byte_off: u64,
        w_ih_byte_off: u64,
        w_hh_byte_off: u64,
        b_ih_byte_off: u64,
        b_hh_byte_off: u64,
        h0_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        carry: bool,
    },
    /// Native CUDA Elman RNN (any layers / dirs / carry, hidden ≤ 1024).
    Rnn {
        x_byte_off: u64,
        w_ih_byte_off: u64,
        w_hh_byte_off: u64,
        bias_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        /// h0 (carry) byte offset; 0 = no carry (h0 = 0).
        h0_byte_off: u64,
        relu: bool,
    },
    /// Host-staged Elman RNN fallback (hidden > 1024).
    RnnHost {
        x_byte_off: u64,
        w_ih_byte_off: u64,
        w_hh_byte_off: u64,
        bias_byte_off: u64,
        h0_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        carry: bool,
        relu: bool,
    },
    /// Native CUDA Mamba-2 SSD scan (`state_size ≤ 256`).
    Mamba2 {
        x_byte_off: u64,
        dt_byte_off: u64,
        a_byte_off: u64,
        b_byte_off: u64,
        c_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        heads: u32,
        head_dim: u32,
        state_size: u32,
    },
    /// Host-staged Mamba-2 fallback (`state_size > 256` or force-host).
    Mamba2Host {
        x_byte_off: u64,
        dt_byte_off: u64,
        a_byte_off: u64,
        b_byte_off: u64,
        c_byte_off: u64,
        dst_byte_off: u64,
        batch: u32,
        seq: u32,
        heads: u32,
        head_dim: u32,
        state_size: u32,
    },
    /// General `Op::Scan` recurrence (e.g. IIR biquad) via host fallback
    /// (D2H → CPU body loop → H2D). Not CUDA-Graph-capture-safe.
    ScanHost {
        desc: rlx_cpu::thunk::ScanHostDesc,
    },
    /// Nested-body AD op (`ScanBackward` / `ScanBackwardXs`) via D2H →
    /// shared [`HostOpDesc`] eval → H2D (eager; not graph-captured).
    HostOp {
        desc: rlx_cpu::thunk::HostOpDesc,
    },
    /// Native CPU ScatterNd / ScatterElements / GatherNd / GatherElements
    /// via full-arena D2H (correct for `I64` indices; no mini-graph rebuild).
    ///
    /// The fallback for shapes [`Step::IndexingNd`] declines — genuine packed
    /// I64 indices, non-f32 gathered elements, `Mul`/`Max`/`Min` reductions, and
    /// the two CPU-only ScatterElements branches.
    CpuIndexing {
        thunk: rlx_cpu::thunk::IndexingThunk,
    },
    /// Native on-device ONNX ND indexing (`indexing_nd.cu`).
    ///
    /// Replaces the `Step::CpuIndexing` round trip — D2H of data + indices +
    /// updates, a CPU pass, H2D of the result — for the shapes
    /// [`rlx_gpu_dispatch::indexing`] can plan. Unlike the host route this is
    /// CUDA-Graph-capture-safe, so it drops out of `capture_safe`'s host list
    /// and into the on-device catch-all.
    ///
    /// `meta_idx` indexes the compile-time u32 buffers; the plan carries no
    /// per-launch allocation.
    IndexingNd {
        kind: IndexingNdKind,
        /// Threads for the main kernel.
        n: u32,
        /// Arena f32 element offsets.
        data_off: u32,
        idx_off: u32,
        /// Scatter only; unused (0) for the gathers.
        upd_off: u32,
        dst_off: u32,
        dst_len: u32,
        /// Scatter prologue: seed `dst` from `data`, optionally zeroing
        /// non-finite slots. `None` for the gathers, which write every slot.
        prologue: Option<IndexingPrologue>,
        meta_idx: usize,
    },
    /// Core Riemannian / SPD-manifold op (`Op::BiMap`, `ReEig`, `LogEig`,
    /// `SpdBatchNorm`, `SpdKarcherMean`, and their backwards) via host fallback
    /// (D2H → CPU F64 reference → H2D; see [`crate::spd_host`]). The
    /// eigendecompositions have no CUDA kernel; these run the exact `rlx-cpu`
    /// thunk kernels. Not CUDA-Graph-capture-safe (forces eager + a sync).
    SpdHost {
        op: Op,
        out_off: usize,
        out_shape: rlx_ir::Shape,
        /// `(f32_offset, declared_shape)` per operand, in graph-input order.
        inputs: Vec<(usize, rlx_ir::Shape)>,
    },
    /// Native batched symmetric eigendecomposition (`Op::Eigh` / `Op::EighBatch`,
    /// `n ≤ 32`) via cuSOLVER `SsyevjBatched` — on-device, no host round-trip.
    /// `in_off` = input `A [batch·n·n]`, `out_off` = packed `[batch·(n·n+n)]`,
    /// both f32 arena offsets. See [`crate::eigh_native`]. Allocates scratch, so
    /// eager (not CUDA-Graph-capture-safe).
    EighNative {
        in_off: usize,
        out_off: usize,
        n: usize,
        batch: usize,
    },
    /// Native dense linear solve (`Op::DenseSolve`, F32) via cuSOLVER
    /// `Sgetrf`+`Sgetrs`. See [`crate::dense_solve_native`]. Eager (scratch).
    DenseSolveNative {
        a_off: usize,
        b_off: usize,
        x_off: usize,
        n: usize,
        nrhs: usize,
    },
    /// Native batched dense solve (`Op::BatchedDenseSolve`, F32) via cuBLAS
    /// `SgetrfBatched`+`SgetrsBatched`. See [`crate::dense_solve_native`].
    BatchedDenseSolveNative {
        a_off: usize,
        b_off: usize,
        x_off: usize,
        batch: usize,
        n: usize,
        nrhs: usize,
    },
    /// LLaDA2 / TIDE group-limited MoE gate (host TopK between GPU segments).
    Llada2GroupLimitedGate {
        sig_off: u32,
        route_off: u32,
        out_off: u32,
        n_elems: u32,
        attrs: [u8; 20],
    },
    /// Fused multi-scale deformable attention (host compute between GPU segments).
    MsDeformAttnHost {
        in_offs: Vec<(u32, u32)>, // (f32_off, f32_len) per input
        out_off: u32,
        out_len: u32,
        attrs: Vec<u8>,
    },
    /// Generic host-delegate for `onnx.*` (ScatterND / GatherND / Einsum / …)
    /// with an rlx-cpu reference kernel but no CUDA shader. See
    /// [`crate::onnx_custom_host`]. Not CUDA-Graph-capture-safe.
    CustomHost {
        name: String,
        /// `(f32_offset, declared_shape)` per operand.
        in_specs: Vec<(u32, rlx_ir::Shape)>,
        out_off: u32,
        out_shape: rlx_ir::Shape,
        attrs: Vec<u8>,
    },
    /// Distributed collective (`collective.*`) — host/transport op with no
    /// device kernel; delegates to the shared `rlx-cpu` kernel between GPU
    /// segments. Offsets/lengths are f32-element counts.
    CollectiveHost {
        name: String,
        in_off: u32,
        in_len: u32,
        out_off: u32,
        out_len: u32,
        attrs: Vec<u8>,
    },
    UmapKnn {
        pairwise_off: u32,
        out_off: u32,
        n: u32,
        k: u32,
    },
    /// Raw-GPU custom op (`CudaGpuKernel`): NVRTC-compiled CUDA-C launched
    /// against the arena buffer, no host roundtrip. Offsets baked at compile
    /// time; the kernel is resolved by `name` (NVRTC-compiled on first launch).
    /// `attrs` / `out_shape` feed [`CudaGpuKernel::extras`] at launch.
    CudaGpuKernel {
        name: String,
        out_off: u32,
        out_len: u32,
        in_offs: Vec<(u32, u32)>, // (f32_off, f32_len) per input, ≤ MAX_INPUTS
        attrs: Vec<u8>,
        out_shape: rlx_ir::Shape,
    },
    /// 3D Gaussian splat — host reference between GPU segments.
    GaussianSplatRender {
        positions_off: u64,
        positions_len: u32,
        scales_off: u64,
        scales_len: u32,
        rotations_off: u64,
        rotations_len: u32,
        opacities_off: u64,
        opacities_len: u32,
        colors_off: u64,
        colors_len: u32,
        sh_coeffs_off: u64,
        sh_coeffs_len: u32,
        meta_off: u64,
        dst_off: u64,
        dst_len: u32,
        width: u32,
        height: u32,
        tile_size: u32,
        radius_scale: f32,
        alpha_cutoff: f32,
        max_splat_steps: u32,
        transmittance_threshold: f32,
        max_list_entries: u32,
    },
    GaussianSplatRenderBackward {
        positions_off: u64,
        positions_len: u32,
        scales_off: u64,
        scales_len: u32,
        rotations_off: u64,
        rotations_len: u32,
        opacities_off: u64,
        opacities_len: u32,
        colors_off: u64,
        colors_len: u32,
        sh_coeffs_off: u64,
        sh_coeffs_len: u32,
        meta_off: u64,
        d_loss_off: u64,
        d_loss_len: u32,
        packed_off: u64,
        packed_len: u32,
        width: u32,
        height: u32,
        tile_size: u32,
        radius_scale: f32,
        alpha_cutoff: f32,
        max_splat_steps: u32,
        transmittance_threshold: f32,
        max_list_entries: u32,
        loss_grad_clip: f32,
        sh_band: u32,
        max_anisotropy: f32,
    },
    GaussianSplatPrepare {
        positions_off: u64,
        positions_len: u32,
        scales_off: u64,
        scales_len: u32,
        rotations_off: u64,
        rotations_len: u32,
        opacities_off: u64,
        opacities_len: u32,
        colors_off: u64,
        colors_len: u32,
        sh_coeffs_off: u64,
        sh_coeffs_len: u32,
        meta_off: u64,
        meta_len: u32,
        prep_off: u64,
        prep_len: u32,
        width: u32,
        height: u32,
        tile_size: u32,
        radius_scale: f32,
        alpha_cutoff: f32,
        max_splat_steps: u32,
        transmittance_threshold: f32,
        max_list_entries: u32,
    },
    GaussianSplatRasterize {
        prep_off: u64,
        prep_len: u32,
        meta_off: u64,
        meta_len: u32,
        dst_off: u64,
        dst_len: u32,
        count: u32,
        width: u32,
        height: u32,
        tile_size: u32,
        alpha_cutoff: f32,
        max_splat_steps: u32,
        transmittance_threshold: f32,
        max_list_entries: u32,
    },
    RmsNormBackwardInput {
        x_byte_off: u64,
        gamma_byte_off: u64,
        beta_byte_off: u64,
        dy_byte_off: u64,
        dx_byte_off: u64,
        rows: u32,
        h: u32,
        eps_bits: u32,
    },
    RmsNormBackwardGamma {
        x_byte_off: u64,
        gamma_byte_off: u64,
        beta_byte_off: u64,
        dy_byte_off: u64,
        dgamma_byte_off: u64,
        rows: u32,
        h: u32,
        eps_bits: u32,
    },
    RmsNormBackwardBeta {
        x_byte_off: u64,
        gamma_byte_off: u64,
        beta_byte_off: u64,
        dy_byte_off: u64,
        dbeta_byte_off: u64,
        rows: u32,
        h: u32,
        eps_bits: u32,
    },
    RopeBackward {
        dy_byte_off: u64,
        cos_byte_off: u64,
        sin_byte_off: u64,
        dx_byte_off: u64,
        batch: u32,
        seq: u32,
        hidden: u32,
        head_dim: u32,
        n_rot: u32,
        cos_len: u32,
        /// The cos/sin table's own last dimension — see `rlx_rope_bwd`.
        cos_row_stride: u32,
        /// GptJ pairing (adjacent lanes) rather than NeoX rotate-half. Must
        /// match the forward `Step::Rope` this is the adjoint of.
        interleaved: bool,
    },
    CumsumBackward {
        dy_byte_off: u64,
        dx_byte_off: u64,
        rows: u32,
        cols: u32,
        exclusive: bool,
    },
    GatherBackward {
        dy_byte_off: u64,
        indices_byte_off: u64,
        dst_byte_off: u64,
        outer: u32,
        axis_dim: u32,
        num_idx: u32,
        trailing: u32,
    },
    MaxPool2dBackward {
        x_byte_off: u64,
        dy_byte_off: u64,
        dx_byte_off: u64,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
    },
    Conv2dBackwardInput {
        // u64: the arena can exceed 4 GiB (e.g. batch-16 codec = 5.6 GiB); a u32
        // byte offset wraps mod 2^32 and the conv writes its dx to a stray address
        // that lands on a live gradient buffer under reuse (bug #4).
        dy_byte_off: u64,
        w_byte_off: u64,
        dx_byte_off: u64,
        n: u32,
        c_in: u32,
        h: u32,
        w_in: u32,
        c_out: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw: u32,
        groups: u32,
    },
    Conv2dBackwardWeight {
        // u64: see Conv2dBackwardInput — same >4 GiB byte-offset overflow (bug #4).
        x_byte_off: u64,
        dy_byte_off: u64,
        dw_byte_off: u64,
        n: u32,
        c_in: u32,
        h: u32,
        w: u32,
        c_out: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw_dil: u32,
        groups: u32,
    },
    MaxPool3dBackward {
        x_byte_off: u64,
        dy_byte_off: u64,
        dx_byte_off: u64,
        n: u32,
        c: u32,
        d: u32,
        h: u32,
        w: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
        kd: u32,
        kh: u32,
        kw: u32,
        sd: u32,
        sh: u32,
        sw: u32,
        pd: u32,
        ph: u32,
        pw: u32,
    },
    Conv3dBackwardInput {
        dy_byte_off: u64,
        w_byte_off: u64,
        dx_byte_off: u64,
        n: u32,
        c_in: u32,
        d: u32,
        h: u32,
        w_in: u32,
        c_out: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
        kd: u32,
        kh: u32,
        kw: u32,
        sd: u32,
        sh: u32,
        sw: u32,
        pd: u32,
        ph: u32,
        pw: u32,
        dd: u32,
        dh: u32,
        dw: u32,
        groups: u32,
    },
    Conv3dBackwardWeight {
        x_byte_off: u64,
        dy_byte_off: u64,
        dw_byte_off: u64,
        n: u32,
        c_in: u32,
        d: u32,
        h: u32,
        w: u32,
        c_out: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
        kd: u32,
        kh: u32,
        kw: u32,
        sd: u32,
        sh: u32,
        sw: u32,
        pd: u32,
        ph: u32,
        pw: u32,
        dd: u32,
        dh: u32,
        dw_dil: u32,
        groups: u32,
    },
    Pool1d {
        n: u32,
        c: u32,
        l: u32,
        l_out: u32,
        kl: u32,
        sl: u32,
        pl: u32,
        op: u32,
        in_off: u32,
        out_off: u32,
    },
    Pool2d {
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        op: u32,
        in_off: u32,
        out_off: u32,
    },
    Pool3d {
        n: u32,
        c: u32,
        d: u32,
        h: u32,
        w: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
        kd: u32,
        kh: u32,
        kw: u32,
        sd: u32,
        sh: u32,
        sw: u32,
        pd: u32,
        ph: u32,
        pw: u32,
        op: u32,
        in_off: u32,
        out_off: u32,
    },
    Conv1d {
        n: u32,
        c_in: u32,
        c_out: u32,
        l: u32,
        l_out: u32,
        kl: u32,
        sl: u32,
        pl: u32,
        dl: u32,
        groups: u32,
        in_off: u32,
        w_off: u32,
        out_off: u32,
    },
    Conv2d {
        n: u32,
        c_in: u32,
        c_out: u32,
        h: u32,
        w: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw: u32,
        groups: u32,
        in_off: u32,
        w_off: u32,
        out_off: u32,
        // Fused bias + activation epilogue (from `Op::FusedConvBiasAct`).
        // `has_bias=0` / `act_id=0xFFFF` for a plain `Op::Conv`. When set, the
        // cuDNN-friendly forward path folds them via
        // `cudnnConvolutionBiasActivationForward`; other shapes / no-libcudnn
        // apply them with the `conv_bias_act_epilogue` kernel after the direct
        // conv. `bias_off_f32` points at a rank-1 `[C_out]` bias.
        has_bias: u32,
        bias_off_f32: u32,
        act_id: u32,
        // Optional residual add before the activation (cuDNN `z`), from
        // `Op::FusedConvBiasAct { has_residual: true }` (ResNet conv+bias+add+relu).
        // `has_residual=0` for a plain conv / conv-bias-act.
        has_residual: u32,
        residual_off_f32: u32,
    },
    Conv3d {
        n: u32,
        c_in: u32,
        c_out: u32,
        d: u32,
        h: u32,
        w: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
        kd: u32,
        kh: u32,
        kw: u32,
        sd: u32,
        sh: u32,
        sw: u32,
        pd: u32,
        ph: u32,
        pw: u32,
        dd: u32,
        dh: u32,
        dw: u32,
        groups: u32,
        in_off: u32,
        w_off: u32,
        out_off: u32,
    },
    /// NCHW LayerNorm2d (SAM semantics).
    LayerNorm2d {
        src_off: u32,
        g_off: u32,
        b_off: u32,
        dst_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        eps_bits: u32,
    },
    /// NCHW ConvTranspose2d (PyTorch weight layout).
    ConvTranspose2d {
        src_off: u32,
        w_off: u32,
        dst_off: u32,
        n: u32,
        c_in: u32,
        h: u32,
        w_in: u32,
        c_out: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw: u32,
        groups: u32,
    },
    /// NCDHW ConvTranspose3d (PyTorch weight layout).
    ConvTranspose3d {
        n: u32,
        c_in: u32,
        c_out: u32,
        d: u32,
        h: u32,
        w: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
        kd: u32,
        kh: u32,
        kw: u32,
        sd: u32,
        sh: u32,
        sw: u32,
        pd: u32,
        ph: u32,
        pw: u32,
        dd: u32,
        dh: u32,
        dw: u32,
        groups: u32,
        in_off: u32,
        w_off: u32,
        out_off: u32,
    },
    /// Fused SwiGLU: `up * silu(gate)` on concatenated `[..., 2*n_half]`.
    FusedSwiGLU {
        in_off: u32,
        out_off: u32,
        n_half: u32,
        total: u32,
        gate_first: u32,
    },
    /// NCHW group norm.
    GroupNorm {
        src_off: u32,
        g_off: u32,
        b_off: u32,
        dst_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        num_groups: u32,
        eps_bits: u32,
        /// Activation applied as the norm writes (0 none, 1 ReLU, 2 LeakyReLU
        /// with `alpha_bits`, 3 SiLU); `dst_off` is then the activation's
        /// output (`rlx_opt::memory::adjacent_group_norm_activations`).
        act: u32,
        alpha_bits: u32,
        /// f32 offset of the split kernels' statistics scratch, shared by
        /// every group norm — a write, so concurrent streams order them.
        stats_off: u32,
    },
    /// NCHW GroupNorm backward w.r.t. input. Inputs `[x, gamma, beta, dy]`.
    GroupNormBackwardInput {
        x_off: u32,
        gamma_off: u32,
        dy_off: u32,
        out_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        num_groups: u32,
        eps_bits: u32,
    },
    /// NCHW GroupNorm backward w.r.t. gamma. Inputs `[x, dy]`.
    GroupNormBackwardGamma {
        x_off: u32,
        dy_off: u32,
        out_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        num_groups: u32,
        eps_bits: u32,
    },
    /// NCHW GroupNorm backward w.r.t. beta. Inputs `[x, dy]` (x unused).
    GroupNormBackwardBeta {
        dy_off: u32,
        out_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
    },
    /// Channels-last BatchNormInference (frozen μ/σ²). Inputs
    /// `[x, gamma, beta, mean, var]`.
    BatchNormInference {
        src_off: u32,
        g_off: u32,
        b_off: u32,
        mean_off: u32,
        var_off: u32,
        dst_off: u32,
        count: u32,
        channels: u32,
        eps_bits: u32,
    },
    /// Channels-last BatchNormInference dx. Inputs `[x, gamma, mean, var, dy]`
    /// (x/mean unused at runtime).
    BatchNormInferenceBackwardInput {
        gamma_off: u32,
        var_off: u32,
        dy_off: u32,
        out_off: u32,
        count: u32,
        channels: u32,
        eps_bits: u32,
    },
    /// Channels-last BatchNormInference dγ. Inputs `[x, mean, var, dy]`.
    BatchNormInferenceBackwardGamma {
        x_off: u32,
        mean_off: u32,
        var_off: u32,
        dy_off: u32,
        out_off: u32,
        count: u32,
        channels: u32,
        eps_bits: u32,
    },
    /// Channels-last BatchNormInference dβ. Input `[dy]`.
    BatchNormInferenceBackwardBeta {
        dy_off: u32,
        out_off: u32,
        count: u32,
        channels: u32,
    },
    /// Last-axis LayerNorm backward w.r.t. input. Inputs `[x, gamma, dy]`.
    LayerNormBackwardInput {
        x_off: u32,
        gamma_off: u32,
        dy_off: u32,
        out_off: u32,
        rows: u32,
        h: u32,
        eps_bits: u32,
    },
    /// Last-axis LayerNorm backward w.r.t. gamma. Inputs `[x, dy]`.
    LayerNormBackwardGamma {
        x_off: u32,
        dy_off: u32,
        out_off: u32,
        rows: u32,
        h: u32,
        eps_bits: u32,
    },
    /// Native `Op::FakeQuantize` Fixed (scale input).
    /// Also used for `Op::FakeQuantizeLSQ` (same forward).
    FakeQuantizeFixed {
        in_off: u32,
        scale_off: u32,
        out_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        q_max_bits: u32,
    },
    /// `Op::DoubleSingle` (`double_single.cu`): f64 as (hi, lo) f32 pairs.
    DoubleSingle {
        args: rlx_gpu_kernels::DfArgs,
    },
    /// Native `Op::RoundToFormat` (`round_to_format.cu`); `mode` 0 none,
    /// 1 per-tensor (`amax_off`), 2 per block.
    RoundToFormat {
        in_off: u32,
        amax_off: u32,
        out_off: u32,
        n: u32,
        last_dim: u32,
        block: u32,
        mode: u32,
        man_bits: i32,
        emin: i32,
        emax: i32,
        max_bits: u32,
    },
    /// Native `Op::FakeQuantize` PerBatch (derive scale from max abs).
    FakeQuantizePerBatch {
        in_off: u32,
        out_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        q_max_bits: u32,
    },
    /// Native `Op::FakeQuantize` EMA (running scale state, mutated in place).
    FakeQuantizeEma {
        in_off: u32,
        scale_off: u32,
        out_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        q_max_bits: u32,
        decay_bits: u32,
    },
    /// Native INT8 `Op::Quantize`. Affine table in `meta_buffers[meta_idx]`
    /// as `[scale_bits, zp_i32, …]` per channel. `q_byte_off` is an arena
    /// byte offset (I8 slot).
    QuantizeI8 {
        in_off: u32,
        q_byte_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        meta_idx: usize,
    },
    /// Native INT8 `Op::Dequantize`. Affine packing matches `QuantizeI8`.
    DequantizeI8 {
        q_byte_off: u32,
        out_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        meta_idx: usize,
    },
    /// Native real-INT8 `Op::QMatMul`. `x`/`w`/`out` are packed i8 byte
    /// offsets; `bias_off` is an f32-lane index (I32 stored as float).
    QMatMul {
        m: u32,
        k: u32,
        n: u32,
        x_byte_off: u32,
        w_byte_off: u32,
        bias_off: u32,
        out_byte_off: u32,
        x_zp: i32,
        w_zp: i32,
        out_zp: i32,
        mult_bits: u32,
    },
    /// Native real-INT8 `Op::QConv2d` (NCHW). Packed i8 x/w/out; bias is
    /// f32-lane I32 (same convention as `QMatMul`).
    QConv2d {
        n: u32,
        c_in: u32,
        c_out: u32,
        h: u32,
        w: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw: u32,
        groups: u32,
        x_byte_off: u32,
        w_byte_off: u32,
        bias_off: u32,
        out_byte_off: u32,
        x_zp: i32,
        w_zp: i32,
        out_zp: i32,
        mult_bits: u32,
    },
    /// Native `Op::FakeQuantizeLSQBackwardX` (STE-clipped).
    FakeQuantizeLsqBwdX {
        x_off: u32,
        scale_off: u32,
        dy_off: u32,
        dx_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        q_max_bits: u32,
    },
    /// Native `Op::FakeQuantizeLSQBackwardScale` (per-channel ψ reduce).
    FakeQuantizeLsqBwdScale {
        x_off: u32,
        scale_off: u32,
        dy_off: u32,
        dscale_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        q_max_bits: u32,
    },
    /// Native `Op::FakeQuantizeBackward` (PerBatch scale + STE).
    /// `ste_kind`: 0 Identity, 1 ClippedIdentity, 2 Tanh, 3 HardTanh.
    FakeQuantizeBackward {
        x_off: u32,
        dy_off: u32,
        dx_off: u32,
        n: u32,
        chan_dim: u32,
        inner: u32,
        q_max_bits: u32,
        ste_kind: u32,
    },
    /// Nearest-neighbor 2× upsample on NCHW.
    ResizeNearest2x {
        src_off: u32,
        dst_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
    },
    /// Nearest-neighbor NCDHW resample to an explicit size.
    Interpolate3d {
        src_off: u32,
        dst_off: u32,
        n: u32,
        c: u32,
        d_in: u32,
        h_in: u32,
        w_in: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
    },
    /// Standalone complex `Op::Cast` on the simulated-complex f32-lane arena
    /// (`complex_cast.cu`). `mode` picks one of six pure lane-move directions
    /// (real↔C64, real↔C128, C64↔C128); `n` is the complex-element count.
    /// Byte offsets are u64 (→ f32-element ÷4 in run.rs) so > 4 GiB arenas and
    /// the `unsigned long long` kernel params stay width-matched.
    ComplexCast {
        n: u32,
        in_byte_off: u64,
        out_byte_off: u64,
        mode: u32,
    },
    /// Element-wise C64 binary (`binary_c64.cu`): add/sub/mul/div reading BOTH
    /// `[re, im]` lanes per element, with modulo broadcast (`n_a`/`n_b` are the
    /// operands' complex-element counts). `n` is the output complex-element
    /// count; byte offsets are u64 (matching the kernel's `unsigned long long`).
    BinaryC64 {
        n: u32,
        a_byte_off: u64,
        b_byte_off: u64,
        c_byte_off: u64,
        op: u32,
        n_a: u32,
        n_b: u32,
    },
    /// `|z|² = re² + im²` (`complex_wirtinger.cu` / `complex_norm_sq`).
    /// `n` is the complex-element count; output is real F32 (one lane per elem).
    ComplexNormSq {
        n: u32,
        src_byte_off: u64,
        dst_byte_off: u64,
    },
    /// Wirtinger VJP of ComplexNormSq: `dz = g · z` (`complex_norm_sq_backward`).
    /// `z` is C64, `g` is real F32, `dz` is C64.
    ComplexNormSqBackward {
        n: u32,
        z_byte_off: u64,
        g_byte_off: u64,
        dz_byte_off: u64,
    },
    /// Element-wise C64 conjugate: `(re, -im)` (`conjugate_c64`).
    ConjugateC64 {
        n: u32,
        src_byte_off: u64,
        dst_byte_off: u64,
    },
    /// Backend-level fusion of `Binary → Unary` element-wise chains.
    /// Emitted by `fuse_elementwise_chains` when the intermediate
    /// offset has exactly one consumer in the schedule. Avoids one
    /// kernel launch + one round-trip to global memory for the
    /// intermediate result.
    FusedBinaryUnary {
        n: u32,
        a_off: u32,
        b_off: u32,
        out_off: u32,
        bin_op: u32,
        un_op: u32,
    },
    /// PLAN L2 — interpreted N-ary element-wise chain. The chain
    /// encoding (input_offs[8] + chain[64]) lives in `meta_buffers`
    /// and is indexed via `meta_idx`. One thread per output element;
    /// each thread walks the chain in registers and writes the final
    /// result to `arena[dst_off + i]`. Caps: 16 steps, 8 inputs.
    /// Emitted from `Op::ElementwiseRegion` by `MarkElementwiseRegions`
    /// (replaces the prior `UnfuseElementwiseRegions` decomposer
    /// fallback). `input_offs` mirrors what's packed in `meta` and is
    /// kept in the Step so the multi-stream scheduler can resolve
    /// producer-consumer dependencies without unpacking metadata.
    ElementwiseRegion {
        len: u32,
        num_inputs: u32,
        num_steps: u32,
        dst_off: u32,
        input_offs: [u32; 16],
        /// PLAN L2 quality fast path: per-input scalar bitfield.
        /// Bit `i` ⇒ input `i` is a single-element broadcast.
        scalar_input_mask: u32,
        /// PLAN L2 quality general broadcast: per-input element count.
        /// `0` ⇒ no broadcast (kernel reads gid); `>0` ⇒ kernel reads
        /// `arena[input_offs[i] + (gid % input_modulus[i])]`.
        input_modulus: [u32; 16],
        meta_idx: usize,
        /// When true, launch a W×H×(N·C) grid (resize prologue).
        spatial_prologue: bool,
        prologue_w: u32,
        prologue_h: u32,
        prologue_nc: u32,
    },
    /// FKL batch region: one launch over `num_batch` slices (`blockIdx.z`).
    BatchElementwiseRegion {
        slice_len: u32,
        num_batch: u32,
        num_steps: u32,
        base_dst_off: u32,
        slice_elems: u32,
        /// Host copy for schedule dependency edges.
        batch_input_offs: [u32; 64],
        batch_offs_idx: usize,
        meta_idx: usize,
        scalar_input_mask: u32,
        input_modulus: [u32; 16],
    },
}

impl Step {
    /// True when this Step variant honors active-extent dispatch (PLAN L1).
    /// Initial coverage: simple element-wise ops + reductions + softmax +
    /// LayerNorm + cumsum. Attention / GDN / GGUF dequant / shape ops are
    /// opted in for bucketed decode. `Step::Matmul` stays unsafe: marking it
    /// safe enables whole-graph `active_extent`, which blindly scales
    /// elementwise `n` (including hidden-sized vectors) by
    /// `(past_seq+1)/(upper+1)` and truncates mid-activation on custom-mask
    /// bucketed decode.
    pub fn safe_for_active_extent(&self) -> bool {
        matches!(
            self,
            Step::Binary { .. }
                | Step::BinaryBroadcast { .. }
                | Step::Compare { .. }
                | Step::Unary { .. }
                | Step::Where { .. }
                | Step::Fma { .. }
                | Step::Reduce { .. }
                | Step::Softmax { .. }
                | Step::ReluBackward { .. }
                | Step::ActivationBackward { .. }
                | Step::SoftmaxCrossEntropy { .. }
                | Step::SoftmaxCrossEntropyWithLogits { .. }
                | Step::SoftmaxCrossEntropyBackward { .. }
                | Step::LayerNorm { .. }
                | Step::BatchNormInference { .. }
                | Step::BatchNormInferenceBackwardInput { .. }
                | Step::FusedResidualLn { .. }
                | Step::FusedResidualRmsNorm { .. }
                | Step::AdaLayerNorm { .. }
                | Step::GatedResidual { .. }
                | Step::AdaLayerNormBackward { .. }
                | Step::GatedResidualBackward { .. }
                | Step::Cumsum { .. }
                | Step::CumScan { .. }
                | Step::FusedBinaryUnary { .. }
                | Step::ElementwiseRegion { .. }
                | Step::BatchElementwiseRegion { .. }
                | Step::Attention { .. }
                | Step::GatedDeltaNet { .. }
                | Step::SelectiveScan { .. }
                | Step::DequantMatmulGguf { .. }
                | Step::DequantMatmulMlx { .. }
                | Step::DequantMatmulMxFp4x2 { .. }
                | Step::DequantGroupedMatmulGguf { .. }
                | Step::DequantGroupedMatmulMlxHost { .. }
                | Step::DequantGroupedMatmulMlxNative { .. }
                | Step::Narrow { .. }
                | Step::Concat { .. }
                | Step::Gather { .. }
                | Step::GatherAxis { .. }
                | Step::Rope { .. }
                | Step::Conv1d { .. }
                | Step::Conv2d { .. }
                | Step::Transpose { .. }
                | Step::Expand { .. }
                | Step::Argmax { .. }
                | Step::TopK { .. }
        )
    }

    /// False when the step performs host-side work or stream sync during dispatch.
    pub fn graph_capture_safe(&self, rng_on_device: bool) -> bool {
        match self {
            Step::DequantGroupedMatmulGguf { m, k, scheme_id, .. } => {
                crate::gguf_gpu::gguf_grouped_small_m_supported(
                    *scheme_id,
                    *m as usize,
                    *k as usize,
                )
            }
            Step::Im2ColHost { use_gpu, .. }
            | Step::Fft { use_gpu, .. }
            | Step::GatedDeltaNet { use_gpu, .. } => *use_gpu,
            // Philox / Zero RNG fills run entirely on-device (capture-safe);
            // Ort / Bnns take a cold-path host fill, so only the on-device
            // policies may be captured. `rng_on_device` reflects the live RNG
            // policy at capture-eligibility time; `set_rng` drops any captured
            // graph on a policy change, so a captured Philox/Zero fill never
            // replays a stale seed (eager re-reads the policy every run).
            Step::RngNormal { .. } | Step::RngUniform { .. } => rng_on_device,
            Step::Llada2GroupLimitedGate { .. }
            // `MlxHost` runs on CPU.
            | Step::DequantGroupedMatmulMlxHost { .. }
            | Step::MsDeformAttnHost { .. }
            | Step::CustomHost { .. }
            | Step::CollectiveHost { .. }
            | Step::UmapKnn { .. }
            | Step::LogMelHost { .. }
            | Step::LogMelBackwardHost { .. }
            | Step::WelchPeaksHost { .. }
            | Step::ReverseHost { .. }
            | Step::PadHost { .. }
            | Step::SliceHost { .. }
            | Step::ScanHost { .. }
            | Step::Lstm { .. }
            | Step::GruHost { .. }
            | Step::RnnHost { .. }
            | Step::Mamba2Host { .. }
            | Step::HostOp { .. }
            | Step::CpuIndexing { .. }
            | Step::SpdHost { .. }
            | Step::EighNative { .. }
            | Step::DenseSolveNative { .. }
            | Step::BatchedDenseSolveNative { .. }
            | Step::GaussianSplatRender { .. }
            | Step::GaussianSplatRenderBackward { .. }
            | Step::GaussianSplatPrepare { .. } => false,
            _ => true,
        }
    }
}

pub(crate) fn schedule_graph_capture_safe(schedule: &[Step], rng_on_device: bool) -> bool {
    let safe = schedule.iter().all(|s| s.graph_capture_safe(rng_on_device));
    if !safe && rlx_ir::env::flag("RLX_CUDA_CAPTURE_DEBUG") {
        use std::collections::BTreeMap;
        let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        for s in schedule
            .iter()
            .filter(|s| !s.graph_capture_safe(rng_on_device))
        {
            *counts.entry(step_name(s)).or_insert(0) += 1;
        }
        // Report what segmented capture WOULD recover from this all-or-nothing
        // give-up: how many of the steps land in worthwhile GPU segments vs stay
        // eager. This quantifies the segmentation opportunity per real model.
        let segs = segment_schedule_for_capture(schedule, rng_on_device, SEGMENT_MIN_RUN);
        let captured: usize = segs
            .iter()
            .filter_map(|s| match s {
                CaptureSegment::Gpu { start, end } => Some(end - start),
                _ => None,
            })
            .sum();
        let gpu_segs = segs
            .iter()
            .filter(|s| matches!(s, CaptureSegment::Gpu { .. }))
            .count();
        eprintln!(
            "rlx-cuda: graph capture DISABLED; non-capture-safe steps: {} \
             | segmented capture would replay {captured}/{} steps across {gpu_segs} \
             graph(s) ({})",
            counts
                .iter()
                .map(|(k, v)| format!("{k}×{v}"))
                .collect::<Vec<_>>()
                .join(", "),
            schedule.len(),
            if segments_beat_all_or_nothing(&segs) {
                "recoverable"
            } else {
                "no worthwhile segment"
            },
        );
    }
    safe
}

/// Minimum length of a capture-safe run to be worth its own `CUgraphExec`
/// (instantiate + launch overhead beats replaying 1–2 raw kernels below this).
pub(crate) const SEGMENT_MIN_RUN: usize = 3;

/// One contiguous span of the schedule for **segmented** CUDA-graph capture.
///
/// The whole-schedule `schedule_graph_capture_safe` gate is all-or-nothing: a
/// single host step (LSTM/GRU/Scan/Mamba2/SpdHost/…) anywhere forces every step
/// — often an entire transformer — onto eager per-launch dispatch. Segmenting
/// lets each maximal run of capture-safe steps replay from its own
/// `CUgraphExec` while the host steps (and sub-threshold GPU runs) execute
/// eagerly in between.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CaptureSegment {
    /// A maximal run of capture-safe steps `[start, end)` — captured once and
    /// replayed. `end - start >= min_run`.
    Gpu { start: usize, end: usize },
    /// Steps `[start, end)` run eagerly: host steps, and any capture-safe run
    /// too short to be worth an instantiate + launch.
    Eager { start: usize, end: usize },
}

impl CaptureSegment {
    // Consumed by the segmented replay loop (pending) + the coverage test.
    #[allow(dead_code)]
    pub(crate) fn range(&self) -> std::ops::Range<usize> {
        match *self {
            CaptureSegment::Gpu { start, end } | CaptureSegment::Eager { start, end } => start..end,
        }
    }
}

/// Core segmentation over a per-step capturability mask. Factored out from
/// [`segment_schedule_for_capture`] so it is unit-testable without building
/// `Step`s. Coalesces adjacent eager spans (a sub-threshold GPU run folds into
/// the neighbouring host steps) so the result strictly alternates Gpu/Eager.
fn segment_mask(safe: &[bool], min_run: usize) -> Vec<CaptureSegment> {
    let min_run = min_run.max(1);
    let mut segs: Vec<CaptureSegment> = Vec::new();
    // Push an eager span, merging with a trailing eager segment if adjacent.
    let push_eager = |segs: &mut Vec<CaptureSegment>, start: usize, end: usize| {
        if start >= end {
            return;
        }
        if let Some(CaptureSegment::Eager { end: prev_end, .. }) = segs.last_mut() {
            if *prev_end == start {
                *prev_end = end;
                return;
            }
        }
        segs.push(CaptureSegment::Eager { start, end });
    };
    let mut i = 0;
    while i < safe.len() {
        if safe[i] {
            let start = i;
            while i < safe.len() && safe[i] {
                i += 1;
            }
            let end = i;
            if end - start >= min_run {
                segs.push(CaptureSegment::Gpu { start, end });
            } else {
                push_eager(&mut segs, start, end);
            }
        } else {
            let start = i;
            while i < safe.len() && !safe[i] {
                i += 1;
            }
            push_eager(&mut segs, start, i);
        }
    }
    segs
}

/// Partition a schedule into maximal capture-safe GPU runs (each its own CUDA
/// graph) interleaved with eager spans. Capture-safe runs shorter than
/// `min_run` stay eager — instantiating a graph for 1–2 kernels rarely beats
/// its launch overhead. A fully-safe schedule yields a single `Gpu` segment
/// (identical to the whole-schedule fast path); a fully-host one yields a
/// single `Eager` segment (no capture).
pub(crate) fn segment_schedule_for_capture(
    schedule: &[Step],
    rng_on_device: bool,
    min_run: usize,
) -> Vec<CaptureSegment> {
    let mask: Vec<bool> = schedule
        .iter()
        .map(|s| s.graph_capture_safe(rng_on_device))
        .collect();
    segment_mask(&mask, min_run)
}

/// True when segmentation would capture strictly less than the whole schedule
/// yet still find at least one worthwhile GPU segment — i.e. the case the
/// whole-schedule gate gives up on but segmented capture can still accelerate.
pub(crate) fn segments_beat_all_or_nothing(segs: &[CaptureSegment]) -> bool {
    let gpu = segs
        .iter()
        .filter(|s| matches!(s, CaptureSegment::Gpu { .. }))
        .count();
    let has_eager = segs
        .iter()
        .any(|s| matches!(s, CaptureSegment::Eager { .. }));
    gpu >= 1 && has_eager
}

pub(crate) fn step_is_tail_host(step: &Step) -> bool {
    matches!(
        step,
        Step::LogMelHost { .. } | Step::LogMelBackwardHost { .. } | Step::WelchPeaksHost { .. }
    )
}

pub(crate) fn run_tail_host_audio_ops(
    schedule: &[Step],
    stream: &Arc<cudarc::driver::CudaStream>,
    buffer: &mut cudarc::driver::CudaSlice<f32>,
    pre_sync: bool,
) {
    if !schedule.iter().any(step_is_tail_host) {
        return;
    }
    if pre_sync {
        stream
            .synchronize()
            .expect("rlx-cuda: tail host pre-sync failed");
    }
    for step in schedule {
        match step {
            Step::LogMelHost {
                spec_byte_off,
                filt_byte_off,
                dst_byte_off,
                outer,
                n_fft,
                n_bins,
                n_mels,
            } => {
                crate::log_mel_host::run_log_mel(
                    stream,
                    buffer,
                    *spec_byte_off as usize,
                    *filt_byte_off as usize,
                    *dst_byte_off as usize,
                    *outer as usize,
                    *n_fft as usize,
                    *n_bins as usize,
                    *n_mels as usize,
                    false,
                );
            }
            Step::LogMelBackwardHost {
                spec_byte_off,
                filt_byte_off,
                dy_byte_off,
                dst_byte_off,
                outer,
                n_fft,
                n_bins,
                n_mels,
            } => {
                crate::log_mel_backward_host::run_log_mel_backward(
                    stream,
                    buffer,
                    *spec_byte_off as usize,
                    *filt_byte_off as usize,
                    *dy_byte_off as usize,
                    *dst_byte_off as usize,
                    *outer as usize,
                    *n_fft as usize,
                    *n_bins as usize,
                    *n_mels as usize,
                    false,
                );
            }
            Step::WelchPeaksHost {
                spec_byte_off,
                dst_byte_off,
                welch_batch,
                n_fft,
                n_segments,
                k,
            } => {
                crate::welch_peaks_host::run_welch_peaks(
                    stream,
                    buffer,
                    *spec_byte_off as usize,
                    *dst_byte_off as usize,
                    *welch_batch as usize,
                    *n_fft as usize,
                    *n_segments as usize,
                    *k as usize,
                    false,
                );
            }
            _ => {}
        }
    }
}

pub(crate) fn step_name(step: &Step) -> &'static str {
    match step {
        Step::Matmul { .. } => "rlx::Matmul",
        Step::ScaledMatMul { .. } => "rlx::ScaledMatMul",
        Step::ScaledQuantScale { .. } => "rlx::ScaledQuantScale",
        Step::ScaledQuantizeFp8 { .. } => "rlx::ScaledQuantizeFp8",
        Step::ScaledMatMulDecode { .. } => "rlx::ScaledMatMulDecode",
        Step::ScaledGroupedMatMulDecode { .. } => "rlx::ScaledGroupedMatMulDecode",
        Step::ScaledQuantScaleGeneral { .. } => "rlx::ScaledQuantScaleGeneral",
        Step::ScaledQuantizeGeneral { .. } => "rlx::ScaledQuantizeGeneral",
        Step::ScaledDequantizeGeneral { .. } => "rlx::ScaledDequantizeGeneral",
        Step::Binary { .. } => "rlx::Binary",
        Step::BinaryBroadcast { .. } => "rlx::BinaryBroadcast",
        Step::Compare { .. } => "rlx::Compare",
        Step::Unary { .. } => "rlx::Unary",
        Step::Where { .. } => "rlx::Where",
        Step::Fma { .. } => "rlx::Fma",
        Step::Reduce { .. } => "rlx::Reduce",
        Step::Softmax { .. } => "rlx::Softmax",
        Step::ReluBackward { .. } => "rlx::ReluBackward",
        Step::ActivationBackward { .. } => "rlx::ActivationBackward",
        Step::SoftmaxCrossEntropy { .. } => "rlx::SoftmaxCrossEntropy",
        Step::SoftmaxCrossEntropyWithLogits { .. } => "rlx::SoftmaxCrossEntropyWithLogits",
        Step::SoftmaxCrossEntropyBackward { .. } => "rlx::SoftmaxCrossEntropyBackward",
        Step::LayerNorm { .. } => "rlx::LayerNorm",
        Step::FusedResidualLn { .. } => "rlx::FusedResidualLN",
        Step::FusedResidualRmsNorm { .. } => "rlx::FusedResidualRmsNorm",
        Step::AdaLayerNorm { .. } => "rlx::AdaLayerNorm",
        Step::GatedResidual { .. } => "rlx::GatedResidual",
        Step::AdaLayerNormBackward { .. } => "rlx::AdaLayerNormBackward",
        Step::GatedResidualBackward { .. } => "rlx::GatedResidualBackward",
        Step::Gather { .. } => "rlx::Gather",
        Step::GatherAxis { .. } => "rlx::GatherAxis",
        Step::Narrow { .. } => "rlx::Narrow",
        Step::KvAppend { .. } => "rlx::KvAppend",
        Step::Concat { .. } => "rlx::Concat",
        Step::GatherBinary { .. } => "rlx::GatherBinary",
        Step::Transpose { .. } => "rlx::Transpose",
        Step::Expand { .. } => "rlx::Expand",
        Step::Argmax { .. } => "rlx::Argmax",
        Step::Attention { .. } => "rlx::Attention",
        Step::FusedAttn { .. } => "rlx::FusedAttn",
        Step::AttentionBackward { .. } => "rlx::AttentionBackward",
        Step::Rope { .. } => "rlx::Rope",
        Step::Cumsum { .. } => "rlx::Cumsum",
        Step::CumScan { .. } => "rlx::CumScan",
        Step::TopK { .. } => "rlx::TopK",
        Step::GroupedMatmul { .. } => "rlx::GroupedMatmul",
        Step::ScatterAddZero { .. } => "rlx::ScatterAdd::zero",
        Step::ScatterAddAcc { .. } => "rlx::ScatterAdd::acc",
        Step::DequantMatmul { .. } => "rlx::DequantMatmul",
        Step::DequantMatmulGguf { .. } => "rlx::DequantMatmulGguf",
        Step::DequantMatmulMlx { .. } => "rlx::DequantMatmulMlx",
        Step::DequantMatmulMxFp4x2 { .. } => "rlx::DequantMatmulMxFp4x2",
        Step::DequantGroupedMatmulGguf { .. } => "rlx::DequantGroupedMatmulGguf",
        Step::DequantGroupedMatmulMlxHost { .. } => "rlx::DequantGroupedMatmulMlxHost",
        Step::DequantGroupedMatmulMlxNative { .. } => "rlx::DequantGroupedMatmulMlxNative",
        Step::Sample { .. } => "rlx::Sample",
        Step::RngNormal { .. } => "rlx::RngNormal",
        Step::RngUniform { .. } => "rlx::RngUniform",
        Step::SelectiveScan { .. } => "rlx::SelectiveScan",
        Step::Fft { .. } => "rlx::Fft",
        Step::FftMapped { .. } => "rlx::FftMapped",
        Step::MatmulT { .. } => "rlx::MatmulT",
        Step::FftQ { .. } => "rlx::FftQ",
        Step::LogMelHost { .. } => "rlx::LogMelHost",
        Step::LogMelBackwardHost { .. } => "rlx::LogMelBackwardHost",
        Step::WelchPeaksHost { .. } => "rlx::WelchPeaksHost",
        Step::WelchPeaksGpu { .. } => "rlx::WelchPeaksGpu",
        Step::FftButterflyStage { .. } => "rlx::FftButterflyStage",
        Step::Im2ColHost { .. } => "rlx::Im2ColHost",
        Step::ReverseHost { .. } => "rlx::ReverseHost",
        Step::PadHost { .. } => "rlx::PadHost",
        Step::Pad { .. } => "rlx::Pad",
        Step::SliceHost { .. } => "rlx::SliceHost",
        Step::Slice { .. } => "rlx::Slice",
        Step::ArgReduce { .. } => "rlx::ArgReduce",
        Step::AxialRope2d { .. } => "rlx::AxialRope2d",
        Step::GatedDeltaNet { .. } => "rlx::GatedDeltaNet",
        Step::Lstm { .. } => "rlx::Lstm",
        Step::Gru { .. } => "rlx::Gru",
        Step::GruHost { .. } => "rlx::GruHost",
        Step::Rnn { .. } => "rlx::Rnn",
        Step::RnnHost { .. } => "rlx::RnnHost",
        Step::Mamba2 { .. } => "rlx::Mamba2",
        Step::Mamba2Host { .. } => "rlx::Mamba2Host",
        Step::ScanHost { .. } => "rlx::ScanHost",
        Step::HostOp { .. } => "rlx::HostOp",
        Step::CpuIndexing { .. } => "rlx::CpuIndexing",
        Step::SpdHost { .. } => "rlx::SpdHost",
        Step::EighNative { .. } => "rlx::EighNative",
        Step::DenseSolveNative { .. } => "rlx::DenseSolveNative",
        Step::BatchedDenseSolveNative { .. } => "rlx::BatchedDenseSolveNative",
        Step::Llada2GroupLimitedGate { .. } => "rlx::Llada2GroupLimitedGate",
        Step::MsDeformAttnHost { .. } => "rlx::MsDeformAttnHost",
        Step::CustomHost { .. } => "rlx::CustomHost",
        Step::CollectiveHost { .. } => "rlx::CollectiveHost",
        Step::UmapKnn { .. } => "rlx::UmapKnn",
        Step::CudaGpuKernel { .. } => "rlx::CudaGpuKernel",
        Step::GaussianSplatRender { .. } => "rlx::GaussianSplatRender",
        Step::GaussianSplatRenderBackward { .. } => "rlx::GaussianSplatRenderBackward",
        Step::GaussianSplatPrepare { .. } => "rlx::GaussianSplatPrepare",
        Step::GaussianSplatRasterize { .. } => "rlx::GaussianSplatRasterize",
        Step::RmsNormBackwardInput { .. } => "rlx::RmsNormBackwardInput",
        Step::RmsNormBackwardGamma { .. } => "rlx::RmsNormBackwardGamma",
        Step::RmsNormBackwardBeta { .. } => "rlx::RmsNormBackwardBeta",
        Step::RopeBackward { .. } => "rlx::RopeBackward",
        Step::CumsumBackward { .. } => "rlx::CumsumBackward",
        Step::GatherBackward { .. } => "rlx::GatherBackward",
        Step::MaxPool2dBackward { .. } => "rlx::MaxPool2dBackward",
        Step::Conv2dBackwardInput { .. } => "rlx::Conv2dBackwardInput",
        Step::Conv2dBackwardWeight { .. } => "rlx::Conv2dBackwardWeight",
        Step::MaxPool3dBackward { .. } => "rlx::MaxPool3dBackward",
        Step::Conv3dBackwardInput { .. } => "rlx::Conv3dBackwardInput",
        Step::Conv3dBackwardWeight { .. } => "rlx::Conv3dBackwardWeight",
        Step::Pool1d { .. } => "rlx::Pool1d",
        Step::Pool2d { .. } => "rlx::Pool2d",
        Step::Pool3d { .. } => "rlx::Pool3d",
        Step::Conv1d { .. } => "rlx::Conv1d",
        Step::Conv2d { .. } => "rlx::Conv2d",
        Step::Conv3d { .. } => "rlx::Conv3d",
        Step::LayerNorm2d { .. } => "rlx::LayerNorm2d",
        Step::ConvTranspose2d { .. } => "rlx::ConvTranspose2d",
        Step::ConvTranspose3d { .. } => "rlx::ConvTranspose3d",
        Step::FusedSwiGLU { .. } => "rlx::FusedSwiGLU",
        Step::GroupNorm { .. } => "rlx::GroupNorm",
        Step::GroupNormBackwardInput { .. } => "rlx::GroupNormBackwardInput",
        Step::GroupNormBackwardGamma { .. } => "rlx::GroupNormBackwardGamma",
        Step::GroupNormBackwardBeta { .. } => "rlx::GroupNormBackwardBeta",
        Step::BatchNormInference { .. } => "rlx::BatchNormInference",
        Step::BatchNormInferenceBackwardInput { .. } => "rlx::BatchNormInferenceBackwardInput",
        Step::BatchNormInferenceBackwardGamma { .. } => "rlx::BatchNormInferenceBackwardGamma",
        Step::BatchNormInferenceBackwardBeta { .. } => "rlx::BatchNormInferenceBackwardBeta",
        Step::LayerNormBackwardInput { .. } => "rlx::LayerNormBackwardInput",
        Step::LayerNormBackwardGamma { .. } => "rlx::LayerNormBackwardGamma",
        Step::FakeQuantizeFixed { .. } => "rlx::FakeQuantizeFixed",
        Step::FakeQuantizePerBatch { .. } => "rlx::FakeQuantizePerBatch",
        Step::RoundToFormat { .. } => "rlx::RoundToFormat",
        Step::DoubleSingle { .. } => "rlx::DoubleSingle",
        Step::FakeQuantizeEma { .. } => "rlx::FakeQuantizeEma",
        Step::QuantizeI8 { .. } => "rlx::QuantizeI8",
        Step::DequantizeI8 { .. } => "rlx::DequantizeI8",
        Step::QMatMul { .. } => "rlx::QMatMul",
        Step::QConv2d { .. } => "rlx::QConv2d",
        Step::FakeQuantizeLsqBwdX { .. } => "rlx::FakeQuantizeLsqBwdX",
        Step::FakeQuantizeLsqBwdScale { .. } => "rlx::FakeQuantizeLsqBwdScale",
        Step::FakeQuantizeBackward { .. } => "rlx::FakeQuantizeBackward",
        Step::ResizeNearest2x { .. } => "rlx::ResizeNearest2x",
        Step::Interpolate3d { .. } => "rlx::Interpolate3d",
        Step::ComplexCast { .. } => "rlx::ComplexCast",
        Step::BinaryC64 { .. } => "rlx::BinaryC64",
        Step::ComplexNormSq { .. } => "rlx::ComplexNormSq",
        Step::ComplexNormSqBackward { .. } => "rlx::ComplexNormSqBackward",
        Step::ConjugateC64 { .. } => "rlx::ConjugateC64",
        Step::FusedBinaryUnary { .. } => "rlx::FusedBinaryUnary",
        Step::ElementwiseRegion { .. } => "rlx::ElementwiseRegion",
        Step::BatchElementwiseRegion { .. } => "rlx::BatchElementwiseRegion",
        Step::IndexingNd { kind, .. } => match kind {
            IndexingNdKind::GatherNd { .. } => "rlx::GatherNd",
            IndexingNdKind::GatherElements { .. } => "rlx::GatherElements",
            IndexingNdKind::ScatterElements { .. } => "rlx::ScatterElements",
            IndexingNdKind::ScatterNd { .. } => "rlx::ScatterNd",
        },
    }
}

/// Walk a freshly-built schedule and merge `Binary → Unary` element-wise
/// chains into `FusedBinaryUnary`. Conditions for fusion:
///   1. The pair has matching element count `n`.
///   2. The Unary's input offset == the Binary's output offset.
///   3. The intermediate offset has exactly one consumer in the
///      schedule (= no other Step reads it). This guarantees we can
///      drop the round-trip to global memory for the intermediate
///      without breaking any other Step's input.
pub(crate) fn fuse_elementwise_chains(schedule: Vec<Step>) -> Vec<Step> {
    // Tally consumer counts per offset: how many Steps in the schedule
    // read each offset.
    let mut consumer_counts: HashMap<u32, usize> = HashMap::new();
    for step in &schedule {
        let (reads, _) = step_offsets(step);
        for r in &reads {
            *consumer_counts.entry(*r).or_insert(0) += 1;
        }
    }

    let mut out = Vec::with_capacity(schedule.len());
    let mut i = 0;
    while i < schedule.len() {
        if i + 1 < schedule.len() {
            let pair = (&schedule[i], &schedule[i + 1]);
            if let (
                Step::Binary {
                    n,
                    a_off,
                    b_off,
                    c_off,
                    op: bin_op,
                },
                Step::Unary {
                    n: n2,
                    in_off,
                    out_off,
                    op: un_op,
                },
            ) = pair
            {
                let single_consumer = consumer_counts.get(c_off).copied() == Some(1);
                // Only fuse real activations (ids 0–16). Cast unary steps use
                // ids ≥100 which fused_binary_unary.cu does not implement — a
                // fused cast would silently drop the trunc/saturate.
                if n == n2 && c_off == in_off && single_consumer && *un_op <= 16 {
                    out.push(Step::FusedBinaryUnary {
                        n: *n,
                        a_off: *a_off,
                        b_off: *b_off,
                        out_off: *out_off,
                        bin_op: *bin_op,
                        un_op: *un_op,
                    });
                    i += 2;
                    continue;
                }
            }
        }
        out.push(schedule[i].clone());
        i += 1;
    }
    out
}

/// Where the schedule's `Concat` steps are. [`fuse_elementwise_chains`] keeps
/// each of them, in order, but moves those after a pair it merges.
pub(crate) fn concat_positions(schedule: &[Step]) -> Vec<usize> {
    let concats = schedule.iter().enumerate();
    concats
        .filter(|(_, s)| matches!(s, Step::Concat { .. }))
        .map(|(i, _)| i)
        .collect()
}

/// (read offsets, write offsets) for a Step. Used by the multi-stream
/// scheduler to decide which streams each step depends on. Offsets are
/// the leading f32-element offset of each input/output tensor — a
/// coarse approximation that's correct for our planner since each
/// node has its own slot (Reshape/Cast aliasing maps consumers to the
/// same slot, which is exactly what the dependency tracker wants).
pub(crate) fn step_offsets(step: &Step) -> (Vec<u32>, Vec<u32>) {
    match step {
        Step::ScanHost { desc } => {
            let mut reads = vec![(desc.outer_init_off / 4) as u32];
            reads.extend(desc.bcast_outer.iter().map(|&(o, _)| (o / 4) as u32));
            reads.extend(desc.xs_outer.iter().map(|&(o, _)| (o / 4) as u32));
            (reads, vec![(desc.outer_final_off / 4) as u32])
        }
        Step::HostOp { desc } => {
            let reads = desc.inputs.iter().map(|&(o, _)| (o / 4) as u32).collect();
            (reads, vec![(desc.out_byte_off / 4) as u32])
        }
        Step::CpuIndexing { thunk } => {
            let regions = rlx_cpu::thunk::indexing_thunk_regions(thunk.inner());
            let reads: Vec<u32> = regions[..regions.len().saturating_sub(1)]
                .iter()
                .map(|&(o, _)| (o / 4) as u32)
                .collect();
            let writes = regions
                .last()
                .map(|&(o, _)| vec![(o / 4) as u32])
                .unwrap_or_default();
            (reads, writes)
        }
        Step::SpdHost {
            out_off, inputs, ..
        } => {
            // Offsets already stored in f32 elements.
            let reads = inputs.iter().map(|&(o, _)| o as u32).collect();
            (reads, vec![*out_off as u32])
        }
        Step::EighNative {
            in_off, out_off, ..
        } => (vec![*in_off as u32], vec![*out_off as u32]),
        Step::DenseSolveNative {
            a_off,
            b_off,
            x_off,
            ..
        }
        | Step::BatchedDenseSolveNative {
            a_off,
            b_off,
            x_off,
            ..
        } => (vec![*a_off as u32, *b_off as u32], vec![*x_off as u32]),
        Step::Matmul {
            a_off_f32,
            b_off_f32,
            c_off_f32,
            has_bias,
            bias_off_f32,
            b_half,
            ..
        } => {
            let mut r = vec![*a_off_f32, *b_off_f32];
            if *has_bias != 0 {
                r.push(*bias_off_f32);
            }
            let mut w = vec![*c_off_f32];
            // A half B also writes the shared widen scratch, so the next step
            // that widens into it is ordered after this one's read.
            if let Some((byte_off, _)) = b_half {
                r.push((*byte_off / 4) as u32);
                w.push(*b_off_f32);
            }
            (r, w)
        }
        // Offsets here are coarse f32-element slot keys; byte offsets ÷4 land in
        // the right slot since the planner aligns each tensor's slot.
        Step::ScaledMatMul {
            lhs_byte_off,
            rhs_byte_off,
            lhs_scale_byte_off,
            rhs_scale_byte_off,
            out_byte_off,
            has_bias,
            bias_byte_off,
            ..
        } => {
            let mut r = vec![
                (*lhs_byte_off / 4) as u32,
                (*rhs_byte_off / 4) as u32,
                (*lhs_scale_byte_off / 4) as u32,
                (*rhs_scale_byte_off / 4) as u32,
            ];
            if *has_bias != 0 {
                r.push((*bias_byte_off / 4) as u32);
            }
            (r, vec![(*out_byte_off / 4) as u32])
        }
        Step::ScaledQuantScale {
            x_off_f32,
            scale_off_f32,
            ..
        } => (vec![*x_off_f32], vec![*scale_off_f32]),
        Step::ScaledQuantizeFp8 {
            x_off_f32,
            scale_off_f32,
            out_byte_off,
            ..
        } => (
            vec![*x_off_f32, *scale_off_f32],
            vec![(*out_byte_off / 4) as u32],
        ),
        Step::ScaledMatMulDecode {
            lhs_byte_off,
            rhs_byte_off,
            lhs_scale_byte_off,
            rhs_scale_byte_off,
            out_off_f32,
            has_bias,
            bias_off_f32,
            ..
        } => {
            let mut r = vec![
                (*lhs_byte_off / 4) as u32,
                (*rhs_byte_off / 4) as u32,
                (*lhs_scale_byte_off / 4) as u32,
                (*rhs_scale_byte_off / 4) as u32,
            ];
            if *has_bias != 0 {
                r.push(*bias_off_f32);
            }
            (r, vec![*out_off_f32])
        }
        Step::ScaledGroupedMatMulDecode {
            input_byte_off,
            weight_byte_off,
            input_scale_byte_off,
            weight_scale_byte_off,
            idx_off_f32,
            out_off_f32,
            has_bias,
            bias_off_f32,
            ..
        } => {
            let mut r = vec![
                (*input_byte_off / 4) as u32,
                (*weight_byte_off / 4) as u32,
                (*input_scale_byte_off / 4) as u32,
                (*weight_scale_byte_off / 4) as u32,
                *idx_off_f32,
            ];
            if *has_bias != 0 {
                r.push(*bias_off_f32);
            }
            (r, vec![*out_off_f32])
        }
        Step::ScaledQuantScaleGeneral {
            x_off_f32,
            scale_byte_off,
            ..
        } => (vec![*x_off_f32], vec![(*scale_byte_off / 4) as u32]),
        Step::ScaledQuantizeGeneral {
            x_off_f32,
            scale_byte_off,
            out_byte_off,
            ..
        } => (
            vec![*x_off_f32, (*scale_byte_off / 4) as u32],
            vec![(*out_byte_off / 4) as u32],
        ),
        Step::ScaledDequantizeGeneral {
            codes_byte_off,
            scale_byte_off,
            out_off_f32,
            ..
        } => (
            vec![(*codes_byte_off / 4) as u32, (*scale_byte_off / 4) as u32],
            vec![*out_off_f32],
        ),
        Step::Binary {
            a_off,
            b_off,
            c_off,
            ..
        }
        | Step::BinaryBroadcast {
            a_off,
            b_off,
            c_off,
            ..
        }
        | Step::Compare {
            a_off,
            b_off,
            c_off,
            ..
        } => (vec![*a_off, *b_off], vec![*c_off]),
        Step::Unary {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::Pad {
            src_off, dst_off, ..
        }
        | Step::Slice {
            src_off, dst_off, ..
        } => (vec![*src_off], vec![*dst_off]),
        Step::Where {
            cond_off,
            x_off,
            y_off,
            out_off,
            ..
        } => (vec![*cond_off, *x_off, *y_off], vec![*out_off]),
        Step::Fma {
            a_off,
            b_off,
            c_off,
            out_off,
            ..
        } => (vec![*a_off, *b_off, *c_off], vec![*out_off]),
        Step::Reduce {
            in_off, out_off, ..
        }
        | Step::Softmax {
            in_off, out_off, ..
        }
        | Step::Argmax {
            in_off, out_off, ..
        }
        | Step::Cumsum {
            in_off, out_off, ..
        }
        | Step::CumScan {
            in_off, out_off, ..
        }
        | Step::Sample {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::ReluBackward {
            x_off,
            dy_off,
            dx_off,
            ..
        }
        | Step::ActivationBackward {
            x_off,
            dy_off,
            dx_off,
            ..
        } => (vec![*x_off, *dy_off], vec![*dx_off]),
        Step::SoftmaxCrossEntropy {
            logits_off,
            targets_off,
            out_off,
            ..
        }
        | Step::SoftmaxCrossEntropyWithLogits {
            logits_off,
            labels_off: targets_off,
            out_off,
            ..
        } => (vec![*logits_off, *targets_off], vec![*out_off]),
        Step::SoftmaxCrossEntropyBackward {
            logits_off,
            labels_off,
            d_loss_off,
            out_off,
            ..
        } => (vec![*logits_off, *labels_off, *d_loss_off], vec![*out_off]),
        Step::RngNormal { dst_byte_off, .. } | Step::RngUniform { dst_byte_off, .. } => {
            (vec![], vec![(*dst_byte_off / 4) as u32])
        }
        Step::TopK {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::LayerNorm {
            in_off,
            gamma_off,
            beta_off,
            out_off,
            ..
        } => (vec![*in_off, *gamma_off, *beta_off], vec![*out_off]),
        Step::FusedResidualLn {
            in_off,
            residual_off,
            bias_off,
            gamma_off,
            beta_off,
            out_off,
            has_bias,
            ..
        } => {
            let mut r = vec![*in_off, *residual_off, *gamma_off, *beta_off];
            if *has_bias != 0 {
                r.push(*bias_off);
            }
            (r, vec![*out_off])
        }
        Step::FusedResidualRmsNorm {
            in_off,
            residual_off,
            bias_off,
            gamma_off,
            beta_off,
            out_off,
            has_bias,
            ..
        } => {
            let mut r = vec![*in_off, *residual_off, *gamma_off, *beta_off];
            if *has_bias != 0 {
                r.push(*bias_off);
            }
            (r, vec![*out_off])
        }
        Step::AdaLayerNorm {
            in_off,
            scale_off,
            shift_off,
            out_off,
            ..
        } => (vec![*in_off, *scale_off, *shift_off], vec![*out_off]),
        Step::GatedResidual {
            x_off,
            y_off,
            gate_off,
            out_off,
            ..
        } => (vec![*x_off, *y_off, *gate_off], vec![*out_off]),
        Step::AdaLayerNormBackward {
            x_off,
            scale_off,
            dy_off,
            out_off,
            ..
        } => (vec![*x_off, *scale_off, *dy_off], vec![*out_off]),
        Step::GatedResidualBackward {
            y_off,
            gate_off,
            dy_off,
            out_off,
            ..
        } => (vec![*y_off, *gate_off, *dy_off], vec![*out_off]),
        Step::Gather {
            in_off,
            idx_off,
            out_off,
            ..
        } => (vec![*in_off, *idx_off], vec![*out_off]),
        Step::GatherAxis {
            table_off,
            idx_off,
            out_off,
            ..
        } => (vec![*table_off, *idx_off], vec![*out_off]),
        Step::KvAppend {
            src_off, dst_off, ..
        } => (vec![*src_off, *dst_off], vec![*dst_off]),
        Step::Narrow {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::GatherBinary {
            tabs,
            idx,
            n_tab,
            out_off,
            ..
        } => {
            let n = *n_tab as usize;
            let reads = tabs[..n]
                .iter()
                .flat_map(GatherTable::segments)
                .chain(idx[..n].iter().copied())
                .collect();
            (reads, vec![*out_off])
        }
        Step::Concat {
            in_offs,
            n_in,
            out_off,
            ..
        } => (in_offs[..*n_in as usize].to_vec(), vec![*out_off]),
        Step::Transpose {
            in_off, out_off, ..
        }
        | Step::Expand {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::Attention {
            q_off,
            k_off,
            v_off,
            mask_off,
            mask_kind,
            out_off,
            ..
        } => {
            let mut r = vec![*q_off, *k_off, *v_off];
            if *mask_kind == 2 || *mask_kind == 4 {
                r.push(*mask_off);
            }
            (r, vec![*out_off])
        }
        Step::FusedAttn {
            qkv_off,
            mask_off,
            cos_off,
            sin_off,
            out_off,
            mask_kind,
            has_rope,
            ..
        } => {
            let mut r = vec![*qkv_off];
            if *mask_kind == 2 {
                r.push(*mask_off);
            }
            if *has_rope != 0 {
                r.push(*cos_off);
                r.push(*sin_off);
            }
            (r, vec![*out_off])
        }
        Step::AttentionBackward {
            q_off,
            k_off,
            v_off,
            dy_off,
            mask_off,
            mask_kind,
            out_off,
            stats_off,
            ..
        } => {
            let mut r = vec![*q_off, *k_off, *v_off, *dy_off];
            if *mask_kind == 2 || *mask_kind == 4 {
                r.push(*mask_off);
            }
            let mut w = vec![*out_off];
            if *stats_off != ATTN_BWD_NO_STATS {
                w.push(*stats_off);
            }
            (r, w)
        }
        Step::Rope {
            in_off,
            cos_off,
            sin_off,
            out_off,
            ..
        } => (vec![*in_off, *cos_off, *sin_off], vec![*out_off]),
        Step::GroupedMatmul {
            in_off,
            w_off,
            idx_off,
            out_off,
            ..
        } => (vec![*in_off, *w_off, *idx_off], vec![*out_off]),
        Step::ScatterAddZero { out_off, .. } => (vec![], vec![*out_off]),
        Step::ScatterAddAcc {
            upd_off,
            idx_off,
            out_off,
            ..
        } =>
        // out_off is read-modify-write — list it as both a read and
        // a write so the scheduler waits on the prior zero.
        {
            (vec![*upd_off, *idx_off, *out_off], vec![*out_off])
        }
        Step::DequantMatmul {
            x_off,
            w_off,
            scale_off,
            zp_off,
            out_off,
            scheme_id,
            ..
        } => {
            let mut r = vec![*x_off, *w_off, *scale_off];
            if *scheme_id == 1 {
                r.push(*zp_off);
            }
            (r, vec![*out_off])
        }
        Step::DequantMatmulGguf {
            x_byte_off,
            w_byte_off,
            out_byte_off,
            ..
        } => (
            vec![(*x_byte_off / 4) as u32, (*w_byte_off / 4) as u32],
            vec![(*out_byte_off / 4) as u32],
        ),
        Step::DequantMatmulMlx {
            x_byte_off,
            w_byte_off,
            scale_byte_off,
            zp_byte_off,
            out_byte_off,
            ..
        } => (
            vec![
                (*x_byte_off / 4) as u32,
                (*w_byte_off / 4) as u32,
                (*scale_byte_off / 4) as u32,
                (*zp_byte_off / 4) as u32,
            ],
            vec![(*out_byte_off / 4) as u32],
        ),
        Step::DequantMatmulMxFp4x2 {
            x_byte_off,
            w_byte_off,
            scale_byte_off,
            out_byte_off,
            ..
        } => (
            vec![
                (*x_byte_off / 4) as u32,
                (*w_byte_off / 4) as u32,
                (*scale_byte_off / 4) as u32,
            ],
            vec![(*out_byte_off / 4) as u32],
        ),
        Step::DequantGroupedMatmulGguf {
            x_byte_off,
            w_byte_off,
            idx_byte_off,
            out_byte_off,
            ..
        } => (
            vec![
                (*x_byte_off / 4) as u32,
                (*w_byte_off / 4) as u32,
                (*idx_byte_off / 4) as u32,
            ],
            vec![(*out_byte_off / 4) as u32],
        ),
        Step::DequantGroupedMatmulMlxHost {
            x_byte_off,
            w_byte_off,
            scale_byte_off,
            zp_byte_off,
            idx_byte_off,
            out_byte_off,
            ..
        } => (
            vec![
                (*x_byte_off / 4) as u32,
                (*w_byte_off / 4) as u32,
                (*scale_byte_off / 4) as u32,
                (*zp_byte_off / 4) as u32,
                (*idx_byte_off / 4) as u32,
            ],
            vec![(*out_byte_off / 4) as u32],
        ),
        Step::DequantGroupedMatmulMlxNative {
            x_byte_off,
            w_byte_off,
            scale_byte_off,
            idx_byte_off,
            out_byte_off,
            ..
        } => (
            vec![
                (*x_byte_off / 4) as u32,
                (*w_byte_off / 4) as u32,
                (*scale_byte_off / 4) as u32,
                (*idx_byte_off / 4) as u32,
            ],
            vec![(*out_byte_off / 4) as u32],
        ),
        Step::SelectiveScan {
            x_off,
            delta_off,
            a_off,
            b_off,
            c_off,
            out_off,
            ..
        } => (
            vec![*x_off, *delta_off, *a_off, *b_off, *c_off],
            vec![*out_off],
        ),
        Step::Fft {
            src_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(*src_byte_off / 4) as u32],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::FftMapped {
            src_off, dst_off, ..
        } => (vec![*src_off], vec![*dst_off]),
        Step::MatmulT {
            a_off,
            b_off,
            c_off,
            ..
        } => (vec![*a_off, *b_off], vec![*c_off]),
        Step::FftQ {
            src_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(*src_byte_off / 4) as u32],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::LogMelHost {
            spec_byte_off,
            filt_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(*spec_byte_off / 4) as u32, (*filt_byte_off / 4) as u32],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::LogMelBackwardHost {
            spec_byte_off,
            filt_byte_off,
            dy_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![
                (*spec_byte_off / 4) as u32,
                (*filt_byte_off / 4) as u32,
                (*dy_byte_off / 4) as u32,
            ],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::WelchPeaksHost {
            spec_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(*spec_byte_off / 4) as u32],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::WelchPeaksGpu {
            spec_off, dst_off, ..
        } => (vec![*spec_off], vec![*dst_off]),
        Step::FftButterflyStage {
            state_off,
            out_off,
            gate_off,
            rev_off,
            tw_re_off,
            tw_im_off,
            ..
        } => (
            vec![*state_off, *gate_off, *rev_off, *tw_re_off, *tw_im_off],
            vec![*out_off],
        ),
        Step::Im2ColHost {
            x_byte_off,
            col_byte_off,
            ..
        } => (
            vec![(*x_byte_off / 4) as u32],
            vec![(*col_byte_off / 4) as u32],
        ),
        Step::ReverseHost {
            src_byte_off,
            dst_byte_off,
            ..
        }
        | Step::PadHost {
            src_byte_off,
            dst_byte_off,
            ..
        }
        | Step::SliceHost {
            src_byte_off,
            dst_byte_off,
            ..
        }
        | Step::ArgReduce {
            src_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(*src_byte_off / 4) as u32],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::AxialRope2d {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::GatedDeltaNet {
            q_byte_off,
            k_byte_off,
            v_byte_off,
            g_byte_off,
            beta_byte_off,
            state_byte_off,
            dst_byte_off,
            use_carry,
            ..
        } => {
            let mut reads = vec![
                (*q_byte_off / 4) as u32,
                (*k_byte_off / 4) as u32,
                (*v_byte_off / 4) as u32,
                (*g_byte_off / 4) as u32,
                (*beta_byte_off / 4) as u32,
            ];
            if *use_carry {
                reads.push((*state_byte_off / 4) as u32);
            }
            let mut writes = vec![(*dst_byte_off / 4) as u32];
            if *use_carry {
                writes.push((*state_byte_off / 4) as u32);
            }
            (reads, writes)
        }
        Step::Lstm {
            x_byte_off,
            w_ih_byte_off,
            w_hh_byte_off,
            bias_byte_off,
            h0_byte_off,
            c0_byte_off,
            dst_byte_off,
            carry,
            ..
        } => {
            let mut reads = vec![
                (x_byte_off / 4) as u32,
                (w_ih_byte_off / 4) as u32,
                (w_hh_byte_off / 4) as u32,
                (bias_byte_off / 4) as u32,
            ];
            let mut writes = vec![(dst_byte_off / 4) as u32];
            if *carry {
                // h0/c0 are read and (decode) written back in place.
                reads.push((h0_byte_off / 4) as u32);
                reads.push((c0_byte_off / 4) as u32);
                writes.push((h0_byte_off / 4) as u32);
                writes.push((c0_byte_off / 4) as u32);
            }
            (reads, writes)
        }
        Step::Gru {
            x_byte_off,
            w_ih_byte_off,
            w_hh_byte_off,
            b_ih_byte_off,
            b_hh_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (w_ih_byte_off / 4) as u32,
                (w_hh_byte_off / 4) as u32,
                (b_ih_byte_off / 4) as u32,
                (b_hh_byte_off / 4) as u32,
            ],
            vec![(dst_byte_off / 4) as u32],
        ),
        Step::GruHost {
            x_byte_off,
            w_ih_byte_off,
            w_hh_byte_off,
            b_ih_byte_off,
            b_hh_byte_off,
            h0_byte_off,
            dst_byte_off,
            carry,
            ..
        } => {
            let mut reads = vec![
                (x_byte_off / 4) as u32,
                (w_ih_byte_off / 4) as u32,
                (w_hh_byte_off / 4) as u32,
                (b_ih_byte_off / 4) as u32,
                (b_hh_byte_off / 4) as u32,
            ];
            let mut writes = vec![(dst_byte_off / 4) as u32];
            if *carry {
                reads.push((h0_byte_off / 4) as u32);
                writes.push((h0_byte_off / 4) as u32);
            }
            (reads, writes)
        }
        Step::Rnn {
            x_byte_off,
            w_ih_byte_off,
            w_hh_byte_off,
            bias_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (w_ih_byte_off / 4) as u32,
                (w_hh_byte_off / 4) as u32,
                (bias_byte_off / 4) as u32,
            ],
            vec![(dst_byte_off / 4) as u32],
        ),
        Step::RnnHost {
            x_byte_off,
            w_ih_byte_off,
            w_hh_byte_off,
            bias_byte_off,
            h0_byte_off,
            dst_byte_off,
            carry,
            ..
        } => {
            let mut reads = vec![
                (x_byte_off / 4) as u32,
                (w_ih_byte_off / 4) as u32,
                (w_hh_byte_off / 4) as u32,
                (bias_byte_off / 4) as u32,
            ];
            let mut writes = vec![(dst_byte_off / 4) as u32];
            if *carry {
                reads.push((h0_byte_off / 4) as u32);
                writes.push((h0_byte_off / 4) as u32);
            }
            (reads, writes)
        }
        Step::Mamba2 {
            x_byte_off,
            dt_byte_off,
            a_byte_off,
            b_byte_off,
            c_byte_off,
            dst_byte_off,
            ..
        }
        | Step::Mamba2Host {
            x_byte_off,
            dt_byte_off,
            a_byte_off,
            b_byte_off,
            c_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (dt_byte_off / 4) as u32,
                (a_byte_off / 4) as u32,
                (b_byte_off / 4) as u32,
                (c_byte_off / 4) as u32,
            ],
            vec![(dst_byte_off / 4) as u32],
        ),
        Step::Llada2GroupLimitedGate {
            sig_off,
            route_off,
            out_off,
            ..
        } => (vec![*sig_off, *route_off], vec![*out_off]),
        Step::MsDeformAttnHost {
            in_offs, out_off, ..
        } => (in_offs.iter().map(|(o, _)| *o).collect(), vec![*out_off]),
        Step::CudaGpuKernel {
            in_offs, out_off, ..
        } => (in_offs.iter().map(|(o, _)| *o).collect(), vec![*out_off]),
        Step::CustomHost {
            in_specs, out_off, ..
        } => (in_specs.iter().map(|(o, _)| *o).collect(), vec![*out_off]),
        Step::CollectiveHost {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::UmapKnn {
            pairwise_off,
            out_off,
            ..
        } => (vec![*pairwise_off], vec![*out_off]),
        Step::GaussianSplatRender {
            positions_off,
            positions_len: _,
            scales_off,
            scales_len: _,
            rotations_off,
            rotations_len: _,
            opacities_off,
            opacities_len: _,
            colors_off,
            colors_len: _,
            sh_coeffs_off,
            sh_coeffs_len: _,
            meta_off,
            dst_off,
            ..
        } => (
            vec![
                (positions_off / 4) as u32,
                (scales_off / 4) as u32,
                (rotations_off / 4) as u32,
                (opacities_off / 4) as u32,
                (colors_off / 4) as u32,
                (sh_coeffs_off / 4) as u32,
                (meta_off / 4) as u32,
            ],
            vec![(dst_off / 4) as u32],
        ),
        Step::GaussianSplatRenderBackward {
            positions_off,
            positions_len: _,
            scales_off,
            scales_len: _,
            rotations_off,
            rotations_len: _,
            opacities_off,
            opacities_len: _,
            colors_off,
            colors_len: _,
            sh_coeffs_off,
            sh_coeffs_len: _,
            meta_off,
            d_loss_off,
            d_loss_len: _,
            packed_off,
            ..
        } => (
            vec![
                (positions_off / 4) as u32,
                (scales_off / 4) as u32,
                (rotations_off / 4) as u32,
                (opacities_off / 4) as u32,
                (colors_off / 4) as u32,
                (sh_coeffs_off / 4) as u32,
                (meta_off / 4) as u32,
                (d_loss_off / 4) as u32,
            ],
            vec![(packed_off / 4) as u32],
        ),
        Step::RmsNormBackwardInput {
            x_byte_off,
            gamma_byte_off,
            beta_byte_off,
            dy_byte_off,
            dx_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (gamma_byte_off / 4) as u32,
                (beta_byte_off / 4) as u32,
                (dy_byte_off / 4) as u32,
            ],
            vec![(dx_byte_off / 4) as u32],
        ),
        Step::RmsNormBackwardGamma {
            x_byte_off,
            gamma_byte_off,
            beta_byte_off,
            dy_byte_off,
            dgamma_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (gamma_byte_off / 4) as u32,
                (beta_byte_off / 4) as u32,
                (dy_byte_off / 4) as u32,
            ],
            vec![(dgamma_byte_off / 4) as u32],
        ),
        Step::RmsNormBackwardBeta {
            x_byte_off,
            gamma_byte_off,
            beta_byte_off,
            dy_byte_off,
            dbeta_byte_off,
            ..
        } => (
            vec![
                (x_byte_off / 4) as u32,
                (gamma_byte_off / 4) as u32,
                (beta_byte_off / 4) as u32,
                (dy_byte_off / 4) as u32,
            ],
            vec![(dbeta_byte_off / 4) as u32],
        ),
        Step::RopeBackward {
            dy_byte_off,
            cos_byte_off,
            sin_byte_off,
            dx_byte_off,
            ..
        } => (
            vec![
                (dy_byte_off / 4) as u32,
                (cos_byte_off / 4) as u32,
                (sin_byte_off / 4) as u32,
            ],
            vec![(dx_byte_off / 4) as u32],
        ),
        Step::CumsumBackward {
            dy_byte_off,
            dx_byte_off,
            ..
        } => (
            vec![(dy_byte_off / 4) as u32],
            vec![(dx_byte_off / 4) as u32],
        ),
        Step::GatherBackward {
            dy_byte_off,
            indices_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(dy_byte_off / 4) as u32, (indices_byte_off / 4) as u32],
            vec![(dst_byte_off / 4) as u32],
        ),
        Step::MaxPool2dBackward {
            x_byte_off,
            dy_byte_off,
            dx_byte_off,
            ..
        } => (
            vec![(*x_byte_off / 4) as u32, (*dy_byte_off / 4) as u32],
            vec![(*dx_byte_off / 4) as u32],
        ),
        Step::Conv2dBackwardInput {
            dy_byte_off,
            w_byte_off,
            dx_byte_off,
            ..
        } => (
            vec![(*dy_byte_off / 4) as u32, (*w_byte_off / 4) as u32],
            vec![(*dx_byte_off / 4) as u32],
        ),
        Step::Conv2dBackwardWeight {
            x_byte_off,
            dy_byte_off,
            dw_byte_off,
            ..
        } => (
            vec![(*x_byte_off / 4) as u32, (*dy_byte_off / 4) as u32],
            vec![(*dw_byte_off / 4) as u32],
        ),
        Step::MaxPool3dBackward {
            x_byte_off,
            dy_byte_off,
            dx_byte_off,
            ..
        } => (
            vec![(*x_byte_off / 4) as u32, (*dy_byte_off / 4) as u32],
            vec![(*dx_byte_off / 4) as u32],
        ),
        Step::Conv3dBackwardInput {
            dy_byte_off,
            w_byte_off,
            dx_byte_off,
            ..
        } => (
            vec![(*dy_byte_off / 4) as u32, (*w_byte_off / 4) as u32],
            vec![(*dx_byte_off / 4) as u32],
        ),
        Step::Conv3dBackwardWeight {
            x_byte_off,
            dy_byte_off,
            dw_byte_off,
            ..
        } => (
            vec![(*x_byte_off / 4) as u32, (*dy_byte_off / 4) as u32],
            vec![(*dw_byte_off / 4) as u32],
        ),
        Step::Pool1d {
            in_off, out_off, ..
        }
        | Step::Pool2d {
            in_off, out_off, ..
        }
        | Step::Pool3d {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::Conv1d {
            in_off,
            w_off,
            out_off,
            ..
        }
        | Step::Conv2d {
            in_off,
            w_off,
            out_off,
            ..
        }
        | Step::Conv3d {
            in_off,
            w_off,
            out_off,
            ..
        } => (vec![*in_off, *w_off], vec![*out_off]),
        Step::LayerNorm2d {
            src_off,
            g_off,
            b_off,
            dst_off,
            ..
        } => (vec![*src_off, *g_off, *b_off], vec![*dst_off]),
        Step::ConvTranspose2d {
            src_off,
            w_off,
            dst_off,
            ..
        } => (vec![*src_off, *w_off], vec![*dst_off]),
        Step::ConvTranspose3d {
            in_off,
            w_off,
            out_off,
            ..
        } => (vec![*in_off, *w_off], vec![*out_off]),
        Step::FusedSwiGLU {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::GroupNorm {
            src_off,
            g_off,
            b_off,
            dst_off,
            stats_off,
            ..
        } => (vec![*src_off, *g_off, *b_off], vec![*dst_off, *stats_off]),
        Step::GroupNormBackwardInput {
            x_off,
            gamma_off,
            dy_off,
            out_off,
            ..
        } => (vec![*x_off, *gamma_off, *dy_off], vec![*out_off]),
        Step::GroupNormBackwardGamma {
            x_off,
            dy_off,
            out_off,
            ..
        } => (vec![*x_off, *dy_off], vec![*out_off]),
        Step::GroupNormBackwardBeta {
            dy_off, out_off, ..
        } => (vec![*dy_off], vec![*out_off]),
        Step::BatchNormInference {
            src_off,
            g_off,
            b_off,
            mean_off,
            var_off,
            dst_off,
            ..
        } => (
            vec![*src_off, *g_off, *b_off, *mean_off, *var_off],
            vec![*dst_off],
        ),
        Step::BatchNormInferenceBackwardInput {
            gamma_off,
            var_off,
            dy_off,
            out_off,
            ..
        } => (vec![*gamma_off, *var_off, *dy_off], vec![*out_off]),
        Step::BatchNormInferenceBackwardGamma {
            x_off,
            mean_off,
            var_off,
            dy_off,
            out_off,
            ..
        } => (vec![*x_off, *mean_off, *var_off, *dy_off], vec![*out_off]),
        Step::BatchNormInferenceBackwardBeta {
            dy_off, out_off, ..
        } => (vec![*dy_off], vec![*out_off]),
        Step::LayerNormBackwardInput {
            x_off,
            gamma_off,
            dy_off,
            out_off,
            ..
        } => (vec![*x_off, *gamma_off, *dy_off], vec![*out_off]),
        Step::LayerNormBackwardGamma {
            x_off,
            dy_off,
            out_off,
            ..
        } => (vec![*x_off, *dy_off], vec![*out_off]),
        Step::FakeQuantizeFixed {
            in_off,
            scale_off,
            out_off,
            ..
        } => (vec![*in_off, *scale_off], vec![*out_off]),
        Step::FakeQuantizePerBatch {
            in_off, out_off, ..
        } => (vec![*in_off], vec![*out_off]),
        Step::DoubleSingle { args } => (vec![args.a_off, args.b_off], vec![args.out_off]),
        Step::RoundToFormat {
            in_off,
            amax_off,
            out_off,
            mode,
            ..
        } => {
            let mut r = vec![*in_off];
            if *mode == 1 {
                r.push(*amax_off);
            }
            (r, vec![*out_off])
        }
        Step::FakeQuantizeEma {
            in_off,
            scale_off,
            out_off,
            ..
        } => (vec![*in_off, *scale_off], vec![*out_off, *scale_off]),
        Step::QuantizeI8 {
            in_off, q_byte_off, ..
        } => (vec![*in_off], vec![*q_byte_off / 4]),
        Step::DequantizeI8 {
            q_byte_off,
            out_off,
            ..
        } => (vec![*q_byte_off / 4], vec![*out_off]),
        Step::QMatMul {
            x_byte_off,
            w_byte_off,
            bias_off,
            out_byte_off,
            ..
        } => (
            vec![*x_byte_off / 4, *w_byte_off / 4, *bias_off],
            vec![*out_byte_off / 4],
        ),
        Step::QConv2d {
            x_byte_off,
            w_byte_off,
            bias_off,
            out_byte_off,
            ..
        } => (
            vec![*x_byte_off / 4, *w_byte_off / 4, *bias_off],
            vec![*out_byte_off / 4],
        ),
        Step::FakeQuantizeLsqBwdX {
            x_off,
            scale_off,
            dy_off,
            dx_off,
            ..
        } => (vec![*x_off, *scale_off, *dy_off], vec![*dx_off]),
        Step::FakeQuantizeLsqBwdScale {
            x_off,
            scale_off,
            dy_off,
            dscale_off,
            ..
        } => (vec![*x_off, *scale_off, *dy_off], vec![*dscale_off]),
        Step::FakeQuantizeBackward {
            x_off,
            dy_off,
            dx_off,
            ..
        } => (vec![*x_off, *dy_off], vec![*dx_off]),
        Step::ResizeNearest2x {
            src_off, dst_off, ..
        } => (vec![*src_off], vec![*dst_off]),
        Step::Interpolate3d {
            src_off, dst_off, ..
        } => (vec![*src_off], vec![*dst_off]),
        Step::ComplexCast {
            in_byte_off,
            out_byte_off,
            ..
        } => (
            vec![(*in_byte_off / 4) as u32],
            vec![(*out_byte_off / 4) as u32],
        ),
        Step::BinaryC64 {
            a_byte_off,
            b_byte_off,
            c_byte_off,
            ..
        } => (
            vec![(*a_byte_off / 4) as u32, (*b_byte_off / 4) as u32],
            vec![(*c_byte_off / 4) as u32],
        ),
        Step::ComplexNormSq {
            src_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(*src_byte_off / 4) as u32],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::ComplexNormSqBackward {
            z_byte_off,
            g_byte_off,
            dz_byte_off,
            ..
        } => (
            vec![(*z_byte_off / 4) as u32, (*g_byte_off / 4) as u32],
            vec![(*dz_byte_off / 4) as u32],
        ),
        Step::ConjugateC64 {
            src_byte_off,
            dst_byte_off,
            ..
        } => (
            vec![(*src_byte_off / 4) as u32],
            vec![(*dst_byte_off / 4) as u32],
        ),
        Step::FusedBinaryUnary {
            a_off,
            b_off,
            out_off,
            ..
        } => (vec![*a_off, *b_off], vec![*out_off]),
        Step::ElementwiseRegion {
            dst_off,
            input_offs,
            num_inputs,
            ..
        } => {
            let n = (*num_inputs as usize).min(input_offs.len());
            (input_offs[..n].to_vec(), vec![*dst_off])
        }
        Step::BatchElementwiseRegion {
            base_dst_off,
            batch_input_offs,
            num_batch,
            ..
        } => {
            let n = (*num_batch as usize).min(64);
            (batch_input_offs[..n].to_vec(), vec![*base_dst_off])
        }
        Step::GaussianSplatPrepare {
            positions_off,
            scales_off,
            rotations_off,
            opacities_off,
            colors_off,
            sh_coeffs_off,
            meta_off,
            prep_off,
            ..
        } => (
            vec![
                (positions_off / 4) as u32,
                (scales_off / 4) as u32,
                (rotations_off / 4) as u32,
                (opacities_off / 4) as u32,
                (colors_off / 4) as u32,
                (sh_coeffs_off / 4) as u32,
                (meta_off / 4) as u32,
            ],
            vec![(prep_off / 4) as u32],
        ),
        Step::GaussianSplatRasterize {
            prep_off,
            meta_off,
            dst_off,
            ..
        } => (
            vec![(prep_off / 4) as u32, (meta_off / 4) as u32],
            vec![(dst_off / 4) as u32],
        ),
        // Offsets here are already f32-element indices, not bytes — unlike every
        // arm above, which divides. `data` is read even by the scatters, whose
        // prologue seeds `dst` from it.
        Step::IndexingNd {
            kind,
            data_off,
            idx_off,
            upd_off,
            dst_off,
            ..
        } => {
            let mut reads = vec![*data_off, *idx_off];
            if matches!(
                kind,
                IndexingNdKind::ScatterElements { .. } | IndexingNdKind::ScatterNd { .. }
            ) {
                reads.push(*upd_off);
            }
            (reads, vec![*dst_off])
        }
    }
}

/// [`Step::AttentionBackward::stats_off`] of a step that needs no statistics.
pub(crate) const ATTN_BWD_NO_STATS: u32 = u32::MAX;

/// Whether an attention backward of this shape takes the block-cooperative
/// `attention_bwd_small` kernel (the score matrix fits in shared memory). Keep
/// in sync with `SMALL_ATTN_ELEMS` / `SMALL_ATTN_STAGE` in `attention_bwd.cu`;
/// every other shape takes `attention_bwd_stats` + `attention_bwd_rows`.
pub(crate) fn attention_bwd_is_small(seq_q: usize, seq_k: usize, head_dim: usize) -> bool {
    seq_q * seq_k <= 4096 && seq_k * (head_dim + 1) <= 2560
}

#[cfg(test)]
mod graph_capture_tests {
    use super::*;

    fn rng_normal_step() -> Step {
        Step::RngNormal {
            dst_byte_off: 0,
            len: 8,
            mean: 0.0,
            scale: 1.0,
            key: 1,
            op_seed: None,
        }
    }

    fn rng_uniform_step() -> Step {
        Step::RngUniform {
            dst_byte_off: 0,
            len: 8,
            low: 0.0,
            high: 1.0,
            key: 1,
            op_seed: None,
        }
    }

    #[test]
    fn rng_steps_capture_safe_only_on_device() {
        // Philox / Zero fill entirely on-device → capturable.
        assert!(rng_normal_step().graph_capture_safe(true));
        assert!(rng_uniform_step().graph_capture_safe(true));
        // Ort / Bnns take a cold-path host fill → never capturable.
        assert!(!rng_normal_step().graph_capture_safe(false));
        assert!(!rng_uniform_step().graph_capture_safe(false));
    }

    #[test]
    fn schedule_capture_gated_by_rng_policy() {
        let sched = vec![rng_normal_step(), rng_uniform_step()];
        assert!(schedule_graph_capture_safe(&sched, true));
        assert!(!schedule_graph_capture_safe(&sched, false));
    }

    use super::{CaptureSegment, segment_mask, segments_beat_all_or_nothing};

    #[test]
    fn all_safe_is_one_gpu_segment() {
        // Matches the whole-schedule fast path exactly — no regression.
        let segs = segment_mask(&[true; 8], 2);
        assert_eq!(segs, vec![CaptureSegment::Gpu { start: 0, end: 8 }]);
        assert!(!segments_beat_all_or_nothing(&segs));
    }

    #[test]
    fn all_host_is_one_eager_segment() {
        let segs = segment_mask(&[false; 5], 2);
        assert_eq!(segs, vec![CaptureSegment::Eager { start: 0, end: 5 }]);
        assert!(!segments_beat_all_or_nothing(&segs));
    }

    #[test]
    fn one_host_step_splits_around_it() {
        // The payoff case: a big GPU run, one host op, another big GPU run.
        // Whole-schedule gate gives up entirely; segmentation keeps both runs.
        let mut mask = vec![true; 10];
        mask[5] = false;
        let segs = segment_mask(&mask, 2);
        assert_eq!(
            segs,
            vec![
                CaptureSegment::Gpu { start: 0, end: 5 },
                CaptureSegment::Eager { start: 5, end: 6 },
                CaptureSegment::Gpu { start: 6, end: 10 },
            ]
        );
        assert!(segments_beat_all_or_nothing(&segs));
    }

    #[test]
    fn subthreshold_gpu_run_folds_into_eager() {
        // GPU run of length 1 (< min_run=2) between two host steps must not be
        // captured; it coalesces into one eager span with its neighbours.
        let mask = [false, false, true, false, false];
        let segs = segment_mask(&mask, 2);
        assert_eq!(segs, vec![CaptureSegment::Eager { start: 0, end: 5 }]);
        assert!(!segments_beat_all_or_nothing(&segs));
    }

    #[test]
    fn subthreshold_run_between_captured_runs_stays_eager() {
        // [GGG] h [G] h [GGG] with min_run=2: the lone middle G is eager and
        // merges with the host steps flanking it → G, Eager, G.
        let mask = [true, true, true, false, true, false, true, true, true];
        let segs = segment_mask(&mask, 2);
        assert_eq!(
            segs,
            vec![
                CaptureSegment::Gpu { start: 0, end: 3 },
                CaptureSegment::Eager { start: 3, end: 6 },
                CaptureSegment::Gpu { start: 6, end: 9 },
            ]
        );
        assert!(segments_beat_all_or_nothing(&segs));
    }

    #[test]
    fn segments_cover_schedule_contiguously() {
        // Whatever the pattern, segment ranges must tile [0, n) with no gaps or
        // overlaps — the replay loop relies on this.
        for pattern in [
            vec![true, false, true, true, false, false, true],
            vec![false, true, true, true, true, false],
            vec![true; 6],
            vec![false; 4],
        ] {
            let n = pattern.len();
            let segs = segment_mask(&pattern, 2);
            let mut next = 0;
            for s in &segs {
                let r = s.range();
                assert_eq!(r.start, next, "gap/overlap in {pattern:?} → {segs:?}");
                next = r.end;
            }
            assert_eq!(next, n, "segments must reach the end for {pattern:?}");
        }
    }

    #[test]
    fn min_run_one_captures_singletons() {
        // With min_run=1 even lone GPU steps capture.
        let mask = [true, false, true];
        let segs = segment_mask(&mask, 1);
        assert_eq!(
            segs,
            vec![
                CaptureSegment::Gpu { start: 0, end: 1 },
                CaptureSegment::Eager { start: 1, end: 2 },
                CaptureSegment::Gpu { start: 2, end: 3 },
            ]
        );
    }

    #[test]
    fn grouped_gguf_is_not_capture_safe() {
        let step = Step::DequantGroupedMatmulGguf {
            m: 8,
            k: 2048,
            n: 512,
            num_experts: 256,
            scheme_id: 23,
            x_byte_off: 0,
            w_byte_off: 0,
            idx_byte_off: 0,
            out_byte_off: 0,
        };
        assert!(!step.graph_capture_safe(true));
        assert!(!step.graph_capture_safe(false));
    }

    #[test]
    fn wide_grouped_moe_is_capture_safe_for_every_packed_scheme() {
        let grouped = |m: u32, k: u32, scheme_id: u32| Step::DequantGroupedMatmulGguf {
            m,
            k,
            n: 1152,
            num_experts: 4,
            scheme_id,
            x_byte_off: 0,
            w_byte_off: 0,
            idx_byte_off: 0,
            out_byte_off: 0,
        };
        let k = 2304u32;
        for scheme_id in [0u32, 1, 2, 11, 20, 30, 31] {
            assert!(grouped(64, k, scheme_id).graph_capture_safe(false));
        }
        assert!(grouped(1, k, 0).graph_capture_safe(false));
        assert!(!grouped(129, k, 0).graph_capture_safe(false));
        assert!(!grouped(64, k, 24).graph_capture_safe(false));
    }

    #[test]
    fn step_wrapper_uses_capture_safety() {
        use super::segment_schedule_for_capture;
        // Two RNG steps: capture-safe iff rng_on_device. On-device → one Gpu
        // segment; host RNG → one Eager segment.
        let sched = vec![rng_normal_step(), rng_uniform_step()];
        assert_eq!(
            segment_schedule_for_capture(&sched, true, 1),
            vec![CaptureSegment::Gpu { start: 0, end: 2 }]
        );
        assert_eq!(
            segment_schedule_for_capture(&sched, false, 1),
            vec![CaptureSegment::Eager { start: 0, end: 2 }]
        );
    }
}
