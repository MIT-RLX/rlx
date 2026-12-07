// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! OpKinds this backend claims for legalization (`Backend::supported_ops`).
//!
//! Source of truth for the coverage matrix in `docs/op-coverage.md`.
//! Kept in the backend crate so adding an op is a local edit, not a change
//! to `rlx-runtime`'s mega-`backend.rs`.

pub const SUPPORTED_OPS: &[rlx_ir::OpKind] = {
    use rlx_ir::OpKind::*;
    &[
        Input,
        Param,
        Constant,
        Activation,
        Cast,
        StopGradient,
        Binary,
        Compare,
        Where,
        Fma,
        ElementwiseRegion,
        // Claimed for legalize / FK fusion; `expand::prepare_graph_for_thunks`
        // runs `DecomposeFusionRegions` before thunks (CPU has no native FKL
        // region executor beyond plain ElementwiseRegion).
        TransformRegion,
        BatchElementwiseRegion,
        MatMul,
        DotGeneral,
        DenseSolve,
        BatchedDenseSolve,
        Cholesky,
        TriangularSolve,
        Det,
        LogDet,
        Sort,
        ArgSort,
        Svd,
        Qr,
        Scan,
        ScanBackward,
        ScanBackwardXs,
        LayerNorm,
        LayerNorm2d,
        GroupNorm,
        BatchNormInference,
        RmsNorm,
        ResizeNearest2x,
        Interpolate3d,
        AxialRope2d,
        Attention,
        Rope,
        Reshape,
        Transpose,
        Narrow,
        Concat,
        KvAppend,
        DynamicUpdateSlice,
        Expand,
        Gather,
        Reverse,
        Reduce,
        Histogram,
        Softmax,
        Cumsum,
        CumProd,
        CumMax,
        ArgMax,
        ArgMin,
        TopK,
        Sample,
        RngNormal,
        RngUniform,
        Conv,
        Im2Col,
        ConvTranspose2d,
        Conv3d,
        ConvTranspose3d,
        Pool,
        GroupedMatMul,
        DequantGroupedMatMul,
        DequantGroupedMatMulMlx,
        DequantMoEWeights,
        ScatterAdd,
        ScatterNd,
        ScatterElements,
        GatherNd,
        GatherElements,
        LoraMatMul,
        DequantMatMul,
        SynthMatMul,
        SplineActivation,
        ScaledMatMul,
        ScaledGroupedMatMul,
        ScaledQuantize,
        ScaledQuantScale,
        ScaledDequantize,
        Quantize,
        Dequantize,
        QMatMul,
        QConv2d,
        DynQuantMatMul,
        SelectiveScan,
        GatedDeltaNet,
        GatedDeltaNetBackward,
        Lstm,
        Gru,
        Rnn,
        Mamba2,
        FusedSwiGLU,
        FusedMatMulBiasAct,
        FusedResidualLN,
        FusedResidualRmsNorm,
        FusedAttentionBlock,
        // Claimed then expanded by `expand::expand_cpu_nop_fused` (CPU thunk
        // catch-all would Nop these — same pattern as Metal / OneAPI).
        FusedConvBiasAct,
        FusedTransformerLayer,
        PartitionedConv,
        // Claimed; `LowerControlFlow` (fusion + CpuBackend::compile) expands
        // to Where / unrolled body replicas before thunks.
        If,
        While,
        AdaLayerNorm,
        GatedResidual,
        AdaLayerNormBackward,
        GatedResidualBackward,
        // Backward ops emitted by `rlx_opt::autodiff::grad_with_loss`.
        // Their thunks live in rlx-cpu/src/thunk.rs alongside the
        // forward kernels; without these entries the legalize step
        // below would reject any compiled gradient graph.
        ReluBackward,
        ActivationBackward,
        FakeQuantize,
        FakeQuantizeBackward,
        RoundToFormat,
        DoubleSingle,
        // LSQ (learned step size) QAT — native CPU thunks in thunk.rs.
        FakeQuantizeLSQ,
        FakeQuantizeLSQBackwardX,
        FakeQuantizeLSQBackwardScale,
        MaxPool2dBackward,
        Conv2dBackwardInput,
        Conv2dBackwardWeight,
        MaxPool3dBackward,
        Conv3dBackwardInput,
        Conv3dBackwardWeight,
        SoftmaxCrossEntropy,
        SoftmaxCrossEntropyWithLogits,
        SoftmaxCrossEntropyBackward,
        AttentionBackward,
        AttentionBackwardAll,
        LayerNormBackwardInput,
        LayerNormBackwardGamma,
        BatchNormInferenceBackwardInput,
        BatchNormInferenceBackwardGamma,
        BatchNormInferenceBackwardBeta,
        // GroupNorm backward (native thunks in rlx-cpu/training_bwd):
        GroupNormBackwardInput,
        GroupNormBackwardGamma,
        GroupNormBackwardBeta,
        RmsNormBackwardInput,
        RmsNormBackwardGamma,
        RmsNormBackwardBeta,
        RopeBackward,
        CumsumBackward,
        GatherBackward,
        // 3D Gaussian splat CPU reference render/backward (requires `rlx-cpu/splat`).
        GaussianSplatRender,
        GaussianSplatRenderBackward,
        GaussianSplatPrepare,
        GaussianSplatRasterize,
        // User-registered custom ops dispatched through
        // `rlx_cpu::op_registry`. Lowering panics with a clear
        // message if the named CPU kernel isn't registered.
        Custom,
        // User-defined sub-graph with optional override AD rules
        // (JAX-shaped custom_vjp / custom_jvp). Body is a regular
        // Graph compiled recursively in compile_thunks.
        CustomFn,
        // FFT primitive (1D last-axis, 2N real-block layout, f64
        // power-of-2 sizes). Other backends panic at lowering;
        // pin FFT-containing graphs to Device::Cpu for now.
        Fft,
        // Op::Fft with FftAlgo::PocketFft: the native pocketfft row kernel.
        FftPocketFft,
        FftQ,
        FftButterflyStage,
        LogMel,
        LogMelBackward,
        WelchPeaks,
        // C64 Wirtinger AD surface. ComplexNormSq is the canonical
        // real-valued loss for complex inputs; Conjugate is emitted
        // by the new Wirtinger VJP rules for BinaryOp::Mul/Div on
        // C64. Both have CPU thunks in rlx-cpu.
        ComplexNormSq,
        ComplexNormSqBackward,
        Conjugate,
        // Riemannian / SPD-manifold layers (SPDNet + SPD batch-norm).
        // CPU-first (F64); other backends fall through their catch-alls.
        BiMap,
        ReEig,
        LogEig,
        SpdBatchNorm,
        SpdKarcherMean,
        SpdKarcherMeanWeighted,
        SpdLogMap,
        SpdExpMap,
        SpdParallelTransport,
        SpdMatrixFnBatch,
        ReEigBackward,
        LogEigBackward,
        SpdBatchNormBackwardX,
        SpdBatchNormBackwardG,
        SpdLogMapBackward,
        SpdExpMapBackward,
        SpdParallelTransportBackward,
        SpdMatrixFnBatchBackward,
        Eigh,
        EighBackward,
        EighBatch,
        EighBatchBackward,
    ]
};
