// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! MPSGraph bridge — Apple's high-level graph compiler.
//!
//! `MPSGraph` (macOS 11+) takes a symbolic op tree, compiles it into one
//! optimized GPU executable, and runs the whole thing in one shot. This is
//! the structural answer to per-op dispatch overhead and the long path to
//! competitive Metal perf vs MLX.
//!
//! Architecture (this module is the bridge; full IR lowering is wired in
//! `backend::compile_mps_graph_subgraph`):
//!
//!   1. Walk our IR, build symbolic `MPSGraphTensor`s for each node.
//!   2. Call `[graph compileWithDevice:feeds:targetTensors:targetOps:...]`
//!      to get an `MPSGraphExecutable` — a self-contained compiled object.
//!   3. At runtime: bind input `MPSGraphTensorData` (backed by our arena
//!      buffer at the right offset), call `executable.runWithMTLCommandQueue:`,
//!      copy outputs back into our arena.
//!
//! This is parallel to our hand-rolled thunk system, not a replacement —
//! callers opt in via `RLX_USE_MPS_GRAPH=1` for now.

use crate::mtl::Buffer;
use objc::runtime::{BOOL, Class, NO, Object, YES};
use objc::{class, msg_send, sel, sel_impl};
use std::sync::OnceLock;

// MetalPerformanceShadersGraph is a separate framework from MPS itself, and the
// tvOS simulator SDK does not ship it — see `rlx_mps_graph_host` in build.rs.
// This block declares no symbol, so dropping it there costs the module nothing
// but the link directive that would otherwise fail.
#[cfg(rlx_mps_graph_host)]
#[link(name = "MetalPerformanceShadersGraph", kind = "framework")]
unsafe extern "C" {}

#[allow(non_upper_case_globals, dead_code)]
mod mps_dtype {
    pub const Float32: u32 = 0x10000000 | 32;
    pub const Float16: u32 = 0x10000000 | 16;
    // MPSDataTypeBFloat16 = MPSDataTypeAlternateEncodingBit | Float16.
    pub const BFloat16: u32 = 0x90000000 | 16;
    pub const Int32: u32 = 0x20000000 | 32; // MPSDataTypeSignedBit | 32
}

/// True iff MPSGraph is available on this macOS version.
pub fn mps_graph_supported() -> bool {
    static AVAIL: OnceLock<bool> = OnceLock::new();
    *AVAIL.get_or_init(|| objc::runtime::Class::get("MPSGraph").is_some())
}

/// What actually happened when we tried to compile synchronously.
///
/// The `waitForCompilationCompletion = YES` descriptor is a **mitigation for a
/// crash in Apple's framework** (see `docs/apple-feedback-mpsgraph-crash.md`):
/// with a nil descriptor, MPSGraph defers `GPURegionRuntime` construction onto
/// its own queue, and that deferred path faulted at a measured ~2% per
/// executable init with no rlx frames on the faulting thread.
///
/// Building it is necessarily best-effort — an OS without the class or the
/// setter has to get the old behaviour rather than a hard failure. But
/// "best-effort" and "silently back on the crashing path" are the same code
/// path, and only this enum tells them apart. `rlx-metal/tests/
/// mpsgraph_sync_compile.rs` asserts [`Applied`](Self::Applied) on this host,
/// so an OS that drops the selector is a red test rather than a return of the
/// 2%.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncCompile {
    /// The descriptor exists, the selector responded, and it was set.
    Applied,
    /// `RLX_MPSGRAPH_NO_SYNC_COMPILE=1` — the deliberate A/B arm.
    DisabledByEnv,
    /// No `MPSGraphCompilationDescriptor` class on this OS.
    ClassMissing,
    /// Class present but `setWaitForCompilationCompletion:` did not respond —
    /// the mitigation is NOT in force and the crash path is live again.
    SelectorMissing,
}

/// Build the compilation descriptor, reporting what it managed to do.
///
/// Returns a `+1`-retained descriptor (or null) that the caller must release.
/// Kept as one function so the probe below and the compile path can never
/// disagree about whether the mitigation applied.
unsafe fn compilation_descriptor() -> (*mut Object, SyncCompile) {
    unsafe {
        if rlx_ir::env::flag("RLX_MPSGRAPH_NO_SYNC_COMPILE") {
            return (std::ptr::null_mut(), SyncCompile::DisabledByEnv);
        }
        let Some(cls) = Class::get("MPSGraphCompilationDescriptor") else {
            return (std::ptr::null_mut(), SyncCompile::ClassMissing);
        };
        let d: *mut Object = msg_send![cls, new];
        let responds: bool =
            msg_send![d, respondsToSelector: sel!(setWaitForCompilationCompletion:)];
        if !responds {
            return (d, SyncCompile::SelectorMissing);
        }
        let _: () = msg_send![d, setWaitForCompilationCompletion: true];
        (d, SyncCompile::Applied)
    }
}

/// Ask whether the synchronous-compile mitigation is in force, without
/// compiling anything.
pub fn sync_compile_status() -> SyncCompile {
    unsafe {
        let (desc, status) = compilation_descriptor();
        if !desc.is_null() {
            let _: () = msg_send![desc, release];
        }
        status
    }
}

/// Compute composite activations (gelu/silu/…) in the input's low precision
/// instead of up-casting to f32. Off by default (f32 is correct); opt in with
/// `RLX_MPS_LOWP_ACT=1` for lower bandwidth at some accuracy cost.
fn lowp_activations() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        rlx_ir::env::var("RLX_MPS_LOWP_ACT").is_some_and(|v| v != "0" && !v.is_empty())
    })
}

/// Owned wrapper around an MPSGraph instance. Drop releases.
pub struct MpsGraph {
    obj: *mut Object,
}
unsafe impl Send for MpsGraph {}
unsafe impl Sync for MpsGraph {}

impl Drop for MpsGraph {
    fn drop(&mut self) {
        if !self.obj.is_null() {
            unsafe {
                let _: () = msg_send![self.obj, release];
            }
        }
    }
}

impl Default for MpsGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl MpsGraph {
    pub fn new() -> Self {
        unsafe {
            let cls = class!(MPSGraph);
            let alloc: *mut Object = msg_send![cls, alloc];
            let obj: *mut Object = msg_send![alloc, init];
            Self { obj }
        }
    }

    /// Add an input placeholder tensor of given shape and dtype.
    /// Shape is row-major; dimensions are NSNumber objects under the hood.
    pub fn placeholder(&self, shape: &[usize], dtype: u32, name: &str) -> MpsTensor {
        unsafe {
            let nsshape = ns_array_of_numbers(shape);
            let nsname = ns_string(name);
            let t: *mut Object = msg_send![self.obj,
                placeholderWithShape: nsshape
                dataType: dtype
                name: nsname];
            // placeholder returns an autoreleased reference owned by the graph.
            // The graph holds it strongly; we just hand the pointer back.
            MpsTensor {
                obj: t,
                shape: Some(shape.to_vec()),
            }
        }
    }

    /// `c = a @ b` (matrix multiplication).
    pub fn matmul(&self, a: &MpsTensor, b: &MpsTensor) -> MpsTensor {
        unsafe {
            let nsname = ns_string("matmul");
            let t: *mut Object = msg_send![self.obj,
                matrixMultiplicationWithPrimaryTensor: a.obj
                secondaryTensor: b.obj
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// `c = a + b` element-wise (broadcasts via MPSGraph rules).
    pub fn add(&self, a: &MpsTensor, b: &MpsTensor) -> MpsTensor {
        unsafe {
            let nsname = ns_string("add");
            let t: *mut Object = msg_send![self.obj,
                additionWithPrimaryTensor: a.obj
                secondaryTensor: b.obj
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Tanh-approximation GELU — matches PyTorch / `rlx_cpu::scalar_gelu_approx`:
    ///   `y = 0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715 · x³)))`
    ///
    /// Use for `Activation::GeluApprox` (ViT / Brain-JEPA MLP blocks).
    pub fn gelu_approx(&self, x: &MpsTensor) -> MpsTensor {
        self.in_f32(x, |x| {
            let half = self.constant_scalar(0.5);
            let one = self.constant_scalar(1.0);
            let three = self.constant_scalar(3.0);
            let coeff = self.constant_scalar(0.044715);
            let sqrt_2_over_pi = self.constant_scalar(0.797_884_6);

            let x3 = self.power(x, &three);
            let inner_a = self.mul(&coeff, &x3);
            let inner = self.add(x, &inner_a);
            let scaled = self.mul(&sqrt_2_over_pi, &inner);
            let t = self.tanh(&scaled);
            let one_p = self.add(&one, &t);
            let xt = self.mul(x, &one_p);
            self.mul(&half, &xt)
        })
    }

    /// Error function — matches CPU `Activation::Gelu` (erf form).
    pub fn erf(&self, x: &MpsTensor) -> MpsTensor {
        self.in_f32(x, |x| unsafe {
            let nsname = ns_string("erf");
            let t: *mut Object = msg_send![self.obj,
                erfWithTensor: x.obj
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        })
    }

    /// Erf-based GELU — matches CPU `scalar_gelu` / `Activation::Gelu`:
    ///   `y = 0.5 · x · (1 + erf(x / √2))`
    pub fn gelu(&self, x: &MpsTensor) -> MpsTensor {
        // Computed in f32 (see `in_f32`): the erf + f32-constant mix is wrong in
        // bf16/f16 on MPSGraph.
        self.in_f32(x, |x| {
            let inv_sqrt2 = self.constant_scalar(std::f32::consts::FRAC_1_SQRT_2);
            let scaled = self.mul(x, &inv_sqrt2);
            let e = self.erf(&scaled);
            let one = self.constant_scalar(1.0);
            let one_p_erf = self.add(&one, &e);
            let half = self.constant_scalar(0.5);
            let cdf = self.mul(&one_p_erf, &half);
            self.mul(x, &cdf)
        })
    }

    /// `out = x * y` element-wise.
    pub fn mul(&self, a: &MpsTensor, b: &MpsTensor) -> MpsTensor {
        unsafe {
            let nsname = ns_string("mul");
            let t: *mut Object = msg_send![self.obj,
                multiplicationWithPrimaryTensor: a.obj
                secondaryTensor: b.obj
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// `out = a^b` element-wise.
    pub fn power(&self, a: &MpsTensor, b: &MpsTensor) -> MpsTensor {
        unsafe {
            let nsname = ns_string("pow");
            let t: *mut Object = msg_send![self.obj,
                powerWithPrimaryTensor: a.obj
                secondaryTensor: b.obj
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// `tanh(x)`.
    pub fn tanh(&self, x: &MpsTensor) -> MpsTensor {
        self.in_f32(x, |x| unsafe {
            let nsname = ns_string("tanh");
            let t: *mut Object = msg_send![self.obj,
                tanhWithTensor: x.obj
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        })
    }

    /// `sigmoid(x) = 1 / (1 + exp(-x))`.
    pub fn sigmoid(&self, x: &MpsTensor) -> MpsTensor {
        self.in_f32(x, |x| unsafe {
            let nsname = ns_string("sigmoid");
            let t: *mut Object = msg_send![self.obj,
                sigmoidWithTensor: x.obj
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        })
    }

    /// SiLU / Swish activation: `silu(x) = x * sigmoid(x)`.
    /// Used in SwiGLU FFN blocks (Nomic-Vision, LLaMA-style models).
    /// Element-wise `exp(x)`.
    pub fn exp(&self, x: &MpsTensor) -> MpsTensor {
        self.in_f32(x, |x| unsafe {
            let t: *mut Object = msg_send![self.obj,
                exponentWithTensor: x.obj
                name: ns_string("exp")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        })
    }
    /// Element-wise `sin(x)`.
    pub fn sin(&self, x: &MpsTensor) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                sinWithTensor: x.obj
                name: ns_string("sin")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Element-wise `cos(x)`.
    pub fn cos(&self, x: &MpsTensor) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                cosWithTensor: x.obj
                name: ns_string("cos")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Element-wise natural log `log(x)`.
    pub fn log(&self, x: &MpsTensor) -> MpsTensor {
        self.in_f32(x, |x| unsafe {
            let t: *mut Object = msg_send![self.obj,
                logarithmWithTensor: x.obj
                name: ns_string("log")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        })
    }
    /// Element-wise `sqrt(x)`.
    pub fn sqrt(&self, x: &MpsTensor) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                squareRootWithTensor: x.obj
                name: ns_string("sqrt")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    /// Element-wise `1 / sqrt(x)`.
    pub fn rsqrt(&self, x: &MpsTensor) -> MpsTensor {
        self.in_f32(x, |x| unsafe {
            let t: *mut Object = msg_send![self.obj,
                reverseSquareRootWithTensor: x.obj
                name: ns_string("rsqrt")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        })
    }
    /// Element-wise `-x`.
    pub fn neg(&self, x: &MpsTensor) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                negativeWithTensor: x.obj
                name: ns_string("neg")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    /// Element-wise `|x|`.
    pub fn abs(&self, x: &MpsTensor) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                absoluteWithTensor: x.obj
                name: ns_string("abs")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    /// Element-wise ReLU.
    pub fn relu(&self, x: &MpsTensor) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                reLUWithTensor: x.obj
                name: ns_string("relu")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    /// Reduce-sum over the given axes (always keep dims; caller can reshape).
    pub fn reduce_sum(&self, x: &MpsTensor, axes: &[i32]) -> MpsTensor {
        unsafe {
            let nsaxes = ns_array_of_i32(axes);
            let t: *mut Object = msg_send![self.obj,
                reductionSumWithTensor: x.obj
                axes: nsaxes
                name: ns_string("redsum")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    /// Reduce-mean over the given axes (always keep dims; caller can reshape).
    pub fn reduce_mean(&self, x: &MpsTensor, axes: &[i32]) -> MpsTensor {
        unsafe {
            let nsaxes = ns_array_of_i32(axes);
            let t: *mut Object = msg_send![self.obj,
                meanOfTensor: x.obj
                axes: nsaxes
                name: ns_string("redmean")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    /// Reduce-max over the given axes (always keep dims; caller can reshape).
    pub fn reduce_max(&self, x: &MpsTensor, axes: &[i32]) -> MpsTensor {
        unsafe {
            let nsaxes = ns_array_of_i32(axes);
            let t: *mut Object = msg_send![self.obj,
                reductionMaximumWithTensor: x.obj
                axes: nsaxes
                name: ns_string("redmax")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    /// Reduce-min over the given axes (always keep dims).
    pub fn reduce_min(&self, x: &MpsTensor, axes: &[i32]) -> MpsTensor {
        unsafe {
            let nsaxes = ns_array_of_i32(axes);
            let t: *mut Object = msg_send![self.obj,
                reductionMinimumWithTensor: x.obj
                axes: nsaxes
                name: ns_string("redmin")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    /// Reduce-product over the given axes (always keep dims).
    pub fn reduce_product(&self, x: &MpsTensor, axes: &[i32]) -> MpsTensor {
        unsafe {
            let nsaxes = ns_array_of_i32(axes);
            let t: *mut Object = msg_send![self.obj,
                reductionProductWithTensor: x.obj
                axes: nsaxes
                name: ns_string("redprod")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    /// Nearest-neighbor resize on NCHW spatial dims to `[out_h, out_w]`.
    ///
    /// For an integer upscale this is `out[o] = in[floor(o / s)]`, as the CPU kernel, the
    /// native Metal kernel and ONNX (`asymmetric`, `floor`) do. MPSGraph's uncentred mapping
    /// (`o / s`, ties rounded up) would read `in[1]` for `out[1]` at 2×; centred, it samples
    /// `(o + 0.5) / s - 0.5`, which is never a tie and rounds to `floor(o / s)`.
    pub fn resize_nearest_nchw(&self, x: &MpsTensor, out_h: usize, out_w: usize) -> MpsTensor {
        unsafe {
            let size = [out_h, out_w];
            let nssize = ns_array_of_numbers(&size);
            let mode: u64 = 0; // MPSGraphResizeNearest
            let layout: u64 = 0; // MPSGraphTensorNamedDataLayoutNCHW
            let t: *mut Object = msg_send![self.obj,
                resizeTensor: x.obj
                size: nssize
                mode: mode
                centerResult: YES
                alignCorners: NO
                layout: layout
                name: ns_string("resize_nn")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    /// Arbitrary permutation transpose.
    pub fn permute(&self, x: &MpsTensor, perm: &[i32]) -> MpsTensor {
        unsafe {
            let nsperm = ns_array_of_i32(perm);
            let t: *mut Object = msg_send![self.obj,
                transposeTensor: x.obj
                permutation: nsperm
                name: ns_string("permute")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    /// Element-wise subtract `a - b`.
    pub fn sub(&self, a: &MpsTensor, b: &MpsTensor) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                subtractionWithPrimaryTensor: a.obj
                secondaryTensor: b.obj
                name: ns_string("sub")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    /// Element-wise equality `a == b` (result has F32 dtype, 0.0/1.0).
    pub fn cmp_eq(&self, a: &MpsTensor, b: &MpsTensor) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                equalWithPrimaryTensor: a.obj
                secondaryTensor: b.obj
                name: ns_string("eq")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    pub fn cmp_ne(&self, a: &MpsTensor, b: &MpsTensor) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                notEqualWithPrimaryTensor: a.obj
                secondaryTensor: b.obj
                name: ns_string("ne")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    pub fn cmp_lt(&self, a: &MpsTensor, b: &MpsTensor) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                lessThanWithPrimaryTensor: a.obj
                secondaryTensor: b.obj
                name: ns_string("lt")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    pub fn cmp_le(&self, a: &MpsTensor, b: &MpsTensor) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                lessThanOrEqualToWithPrimaryTensor: a.obj
                secondaryTensor: b.obj
                name: ns_string("le")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    pub fn cmp_gt(&self, a: &MpsTensor, b: &MpsTensor) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                greaterThanWithPrimaryTensor: a.obj
                secondaryTensor: b.obj
                name: ns_string("gt")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }
    pub fn cmp_ge(&self, a: &MpsTensor, b: &MpsTensor) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                greaterThanOrEqualToWithPrimaryTensor: a.obj
                secondaryTensor: b.obj
                name: ns_string("ge")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Element-wise divide `a / b`.
    pub fn div(&self, a: &MpsTensor, b: &MpsTensor) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                divisionWithPrimaryTensor: a.obj
                secondaryTensor: b.obj
                name: ns_string("div")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    pub fn silu(&self, x: &MpsTensor) -> MpsTensor {
        self.in_f32(x, |x| {
            let s = self.sigmoid(x);
            self.mul(x, &s)
        })
    }

    /// Scalar constant tensor (broadcasts to operands).
    pub fn constant_scalar(&self, v: f32) -> MpsTensor {
        unsafe {
            let t: *mut Object = msg_send![self.obj,
                constantWithScalar: v as f64
                dataType: mps_dtype::Float32];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Layer normalization across `axes` with learnable `gamma`, `beta`.
    ///
    /// Built from primitive ops:
    ///   `out = (x - mean) / sqrt(var + eps) * gamma + beta`
    /// We avoid `normalizationWithTensor:meanTensor:varianceTensor:gammaTensor:betaTensor:epsilon:`
    /// because (post-macOS-14) MPSGraph's optimizer can fold our
    /// hand-rolled mean/var feeds into a reduction kernel that fails
    /// at runtime with "epsilon must be a scalar" when the optimizer
    /// pattern-matches our subgraph. The primitive form has a slightly
    /// larger node count but executes correctly.
    pub fn layer_norm(
        &self,
        x: &MpsTensor,
        gamma: &MpsTensor,
        beta: &MpsTensor,
        axes: &[i32],
        eps: f32,
    ) -> MpsTensor {
        // Built from primitive ops:
        //   out = (x − mean) / √(var + eps) · γ + β
        // We avoid `normalizationWithTensor:meanTensor:variance...:epsilon:`
        // and `meanOfTensor:axes:` chained patterns because MPSGraph's
        // optimizer can fold them into a reduction kernel that fails at
        // runtime with "epsilon must be a scalar" on rank≥3 axes that
        // pattern-match its internal normalize layout. The primitive
        // form has a slightly larger node count but executes correctly.
        unsafe {
            let nsaxes = ns_array_of_i32(axes);
            let mean: *mut Object = msg_send![self.obj,
                meanOfTensor: x.obj
                axes: nsaxes
                name: ns_string("ln_mean")];
            let diff: *mut Object = msg_send![self.obj,
                subtractionWithPrimaryTensor: x.obj
                secondaryTensor: mean
                name: ns_string("ln_diff")];
            let sq: *mut Object = msg_send![self.obj,
                multiplicationWithPrimaryTensor: diff
                secondaryTensor: diff
                name: ns_string("ln_sq")];
            let var: *mut Object = msg_send![self.obj,
                meanOfTensor: sq
                axes: nsaxes
                name: ns_string("ln_var")];
            let eps_t: *mut Object = msg_send![self.obj,
                constantWithScalar: eps as f64
                dataType: mps_dtype::Float32];
            let var_eps: *mut Object = msg_send![self.obj,
                additionWithPrimaryTensor: var
                secondaryTensor: eps_t
                name: ns_string("ln_var_eps")];
            let inv_std: *mut Object = msg_send![self.obj,
                reverseSquareRootWithTensor: var_eps
                name: ns_string("ln_inv_std")];
            let x_hat: *mut Object = msg_send![self.obj,
                multiplicationWithPrimaryTensor: diff
                secondaryTensor: inv_std
                name: ns_string("ln_xhat")];
            let scaled: *mut Object = msg_send![self.obj,
                multiplicationWithPrimaryTensor: x_hat
                secondaryTensor: gamma.obj
                name: ns_string("ln_scale")];
            let out: *mut Object = msg_send![self.obj,
                additionWithPrimaryTensor: scaled
                secondaryTensor: beta.obj
                name: ns_string("ln_out")];
            MpsTensor {
                obj: out,
                shape: None,
            }
        }
    }

    /// RMS normalization: `out = (x / sqrt(mean(x², axes) + eps)) · γ + β`.
    /// Built from primitives to avoid the `normalizationWithTensor`
    /// optimizer path (see `layer_norm` for context on the runtime
    /// failure mode that motivated this).
    pub fn rms_norm(
        &self,
        x: &MpsTensor,
        gamma: &MpsTensor,
        beta: &MpsTensor,
        axes: &[i32],
        eps: f32,
    ) -> MpsTensor {
        unsafe {
            let nsaxes = ns_array_of_i32(axes);
            // x_sq = x · x
            let x_sq: *mut Object = msg_send![self.obj,
                multiplicationWithPrimaryTensor: x.obj
                secondaryTensor: x.obj
                name: ns_string("rms_sq")];
            // mean_sq = mean(x², axes)
            let mean_sq: *mut Object = msg_send![self.obj,
                meanOfTensor: x_sq
                axes: nsaxes
                name: ns_string("rms_mean")];
            let eps_t: *mut Object = msg_send![self.obj,
                constantWithScalar: eps as f64
                dataType: mps_dtype::Float32];
            let denom2: *mut Object = msg_send![self.obj,
                additionWithPrimaryTensor: mean_sq
                secondaryTensor: eps_t
                name: ns_string("rms_dn2")];
            let inv: *mut Object = msg_send![self.obj,
                reverseSquareRootWithTensor: denom2
                name: ns_string("rms_inv")];
            let normed: *mut Object = msg_send![self.obj,
                multiplicationWithPrimaryTensor: x.obj
                secondaryTensor: inv
                name: ns_string("rms_norm")];
            let scaled: *mut Object = msg_send![self.obj,
                multiplicationWithPrimaryTensor: normed
                secondaryTensor: gamma.obj
                name: ns_string("rms_scale")];
            let out: *mut Object = msg_send![self.obj,
                additionWithPrimaryTensor: scaled
                secondaryTensor: beta.obj
                name: ns_string("rms_out")];
            MpsTensor {
                obj: out,
                shape: None,
            }
        }
    }

    /// Softmax along the given axis.
    pub fn softmax(&self, x: &MpsTensor, axis: i32) -> MpsTensor {
        unsafe {
            let nsname = ns_string("softmax");
            let t: *mut Object = msg_send![self.obj,
                softMaxWithTensor: x.obj
                axis: axis as i64
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Transpose two dimensions.
    pub fn transpose(&self, x: &MpsTensor, dim_a: usize, dim_b: usize) -> MpsTensor {
        unsafe {
            let nsname = ns_string("transpose");
            let t: *mut Object = msg_send![self.obj,
                transposeTensor: x.obj
                dimension: dim_a as u64
                withDimension: dim_b as u64
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Broadcast `x` to `shape` via tile expansion.
    pub fn broadcast_to(&self, x: &MpsTensor, shape: &[usize]) -> MpsTensor {
        unsafe {
            let nsshape = ns_array_of_numbers(shape);
            let t: *mut Object = msg_send![self.obj,
                broadcastTensor: x.obj
                toShape: nsshape
                name: ns_string("broadcast")];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Reshape to the given shape (strict — total element count must match).
    pub fn reshape(&self, x: &MpsTensor, shape: &[usize]) -> MpsTensor {
        unsafe {
            let nsshape = ns_array_of_numbers(shape);
            let nsname = ns_string("reshape");
            let t: *mut Object = msg_send![self.obj,
                reshapeTensor: x.obj
                withShape: nsshape
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Gather rows of `table` indexed by `indices`. `axis` must be 0 in
    /// our usage (embedding lookup): out\[i\] = table[indices\[i\]].
    pub fn gather(&self, table: &MpsTensor, indices: &MpsTensor, axis: u64) -> MpsTensor {
        unsafe {
            let nsname = ns_string("gather");
            let t: *mut Object = msg_send![self.obj,
                gatherWithUpdatesTensor: table.obj
                indicesTensor: indices.obj
                axis: axis
                batchDimensions: 0u64
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// One-hot encode integer-valued `indices` (cast to int32) along `axis`
    /// with width `depth`; on/off = 1.0/0.0, output f32.
    pub fn one_hot(&self, indices: &MpsTensor, depth: u64, axis: u64) -> MpsTensor {
        unsafe {
            let idx_i = self.cast(indices, mps_dtype::Int32);
            let nsname = ns_string("one_hot");
            let t: *mut Object = msg_send![self.obj,
                oneHotWithIndicesTensor: idx_i.obj
                depth: depth
                axis: axis
                dataType: mps_dtype::Float32
                onValue: 1.0f64
                offValue: 0.0f64
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// The MPS dtype of a graph tensor (reads `MPSGraphTensor.dataType`).
    fn tensor_dtype(&self, x: &MpsTensor) -> u32 {
        unsafe { msg_send![x.obj, dataType] }
    }

    /// Run `body` on an f32 view of `x` and cast the result back to `x`'s dtype.
    /// Composite activations (erf/tanh/sigmoid-based) that mix in f32 constants
    /// are numerically wrong in bf16/f16 on MPSGraph, so by default they run in
    /// f32 and cast back. Set `RLX_MPS_LOWP_ACT=1` to instead compute them in the
    /// input's (low) precision — faster / lower-bandwidth, at some accuracy cost.
    fn in_f32<F: FnOnce(&MpsTensor) -> MpsTensor>(&self, x: &MpsTensor, body: F) -> MpsTensor {
        let dt = self.tensor_dtype(x);
        if dt == mps_dtype::Float32 || lowp_activations() {
            return body(x);
        }
        let xf = self.cast(x, mps_dtype::Float32);
        let out = body(&xf);
        self.cast(&out, dt)
    }

    /// Cast tensor to a new dtype.
    pub fn cast(&self, x: &MpsTensor, to_dtype: u32) -> MpsTensor {
        unsafe {
            let nsname = ns_string("cast");
            let t: *mut Object = msg_send![self.obj,
                castTensor: x.obj
                toType: to_dtype
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Slice a single contiguous range along `axis`: out = x[..., start..start+len, ...]
    pub fn slice(&self, x: &MpsTensor, axis: u64, start: i64, len: i64) -> MpsTensor {
        unsafe {
            let nsname = ns_string("slice");
            let t: *mut Object = msg_send![self.obj,
                sliceTensor: x.obj
                dimension: axis
                start: start
                length: len
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Build a constant tensor from raw bytes (caller owns the data; MPSGraph
    /// retains internally). Useful for baking small literals like masks.
    pub fn constant_from_bytes(&self, data: &[u8], shape: &[usize], dtype: u32) -> MpsTensor {
        unsafe {
            let nsshape = ns_array_of_numbers(shape);
            // Build NSData wrapping a copy of the bytes (so caller's buffer
            // can be freed after this returns).
            let cls = class!(NSData);
            let nsdata: *mut Object = msg_send![cls,
                dataWithBytes: data.as_ptr()
                length: data.len() as u64];
            let t: *mut Object = msg_send![self.obj,
                constantWithData: nsdata
                shape: nsshape
                dataType: dtype];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Multi-head scaled dot-product attention.
    ///
    /// Inputs are flat `[B, S, NH*DH]` tensors. `mask` is `[B, S]` in the
    /// HuggingFace convention (1.0 = valid, 0.0 = padding). Internally we
    /// convert it to additive form `(mask − 1) · 1e10` so masked positions
    /// receive `−1e10` and valid positions receive `0` — matching the
    /// CPU `Op::Attention` thunk's mask semantics exactly.
    ///
    /// Returns `[B, seq_q, NH*DH]`.
    ///
    /// `mask` is `[B, seq_kv]` (1.0 = valid key position). Supports decode
    /// when `seq_q != seq_kv` (e.g. one new query token over a longer KV cache).
    pub fn attention(
        &self,
        q: &MpsTensor,
        k: &MpsTensor,
        v: &MpsTensor,
        mask: &MpsTensor,
        batch: usize,
        seq_q: usize,
        seq_kv: usize,
        num_heads: usize,
        head_dim: usize,
        score_scale: f32,
    ) -> MpsTensor {
        // KNOWN BUG (PLAN: MPSGraph attention parity). When Q/K/V are
        // slice-views of a computed parent (e.g., narrows of a
        // fused-MatMul QKV output, the BERT pattern), MPSGraph's
        // 4D matmul on the reshape→transpose result returns wrong
        // values — 100% relative error scaling with input magnitude.
        // Reproducer: `rlx-runtime/tests/mps_attention_parity.rs::
        // bisect_full_qkv_to_attention` (failing) vs
        // `bisect_three_narrows_to_attention` (host-fed Q/K/V, OK).
        //
        // Bisect-determined facts:
        //   - mm+bias alone: OK (1e-7)
        //   - mm+bias+narrow: OK (1e-7)
        //   - mm+bias+3 narrows: OK (1e-8)
        //   - mm+bias+narrow+reshape: OK (1e-9)
        //   - mm+bias+3 narrows+3 reshapes: OK (1e-7)
        //   - 3 narrows of input + attention: OK (1e-7)
        //   - 3 narrows of computed + attention: 100% rel err
        //
        // Tried fixes that MPSGraph optimizes away:
        //   - mul-by-1, reshape-to-self, single-input concat,
        //     mask-magnitude tweaks, per-head loop, 3-way concat-of-
        //     per-head-slices to force fresh buffers
        //
        // Real fix paths (each multi-day):
        //   1. Schedule-split: compile attention as its own MPSGraph
        //      with Q/K/V as fresh placeholders. Bypasses the
        //      slice-of-computed optimizer pattern entirely.
        //   2. Switch to MPSGraph's `scaledDotProductAttention`
        //      builtin (macOS 14.4+; needs shim addition + version
        //      probe). Apple's implementation likely sidesteps the
        //      bug.
        //   3. Re-emit narrow as a strided-copy thunk that
        //      materializes into a separate Metal buffer before
        //      MPSGraph attention sees it. Hybrid path — adds
        //      thunk dispatch cost but unblocks attention's MPSGraph
        //      win.
        //
        // Tried + DOCUMENTED: Apple's `scaledDotProductAttention`
        // builtin (macOS 14.4+) hits the SAME bug — the issue isn't
        // in our hand-rolled matmul chain, it's in MPSGraph's
        // optimizer treating slice-views of computed tensors as
        // memory aliases. Verified by tracing
        // `RLX_MPSG_TRACE=1 RLX_USE_MPSGRAPH=1 RLX_MPSGRAPH_ATTENTION=1`:
        // the builtin IS invoked but returns the same wrong values.
        // Cast-to-self / split / per-head loop / single-input
        // concat all get optimized away.
        //
        // Real fix is schedule-splitting (fix path #1): compile
        // attention as its own MPSGraph with Q/K/V as fresh
        // placeholders. Bypasses the slice-of-computed pattern
        // entirely. Multi-day refactor — deferred.
        let r4 = |t: &MpsTensor, seq: usize| {
            let seq = t.infer_attn_seq(batch, num_heads, head_dim, seq);
            let r = self.reshape(t, &[batch, seq, num_heads, head_dim]);
            self.transpose(&r, 1, 2) // (0,1,2,3) → (0,2,1,3)
        };
        let q4 = r4(q, seq_q);
        let k4 = r4(k, seq_kv);
        let v4 = r4(v, seq_kv);

        // K^T over last two axes: [B, NH, seq_kv, DH] → [B, NH, DH, seq_kv]
        let k4_t = self.transpose(&k4, 2, 3);

        // scores = Q @ K^T → [B, NH, seq_q, seq_kv]
        let scores = self.matmul(&q4, &k4_t);

        // Scale scores: honour Op::Attention::score_scale (Gemma sets 1.0
        // after pre-scaling Q); default 1/sqrt(head_dim).
        let scale = if score_scale > 0.0 {
            score_scale
        } else {
            (head_dim as f32).sqrt().recip()
        };
        let scale = self.constant_scalar(scale);
        let scores = self.mul(&scores, &scale);

        // Additive mask: (mask - 1) * 1e9 → 0 for valid, -1e9 for pad.
        // The input mask is `[B, seq_kv]` (one value per key position). Reshape
        // it to `[B, 1, 1, seq_kv]` so MPSGraph's element-wise `add` broadcasts
        // it across the head and query axes of `scores [B, NH, seq_q, seq_kv]`.
        // (The previous code reshaped to `[B, 1, seq_q, seq_kv]` directly,
        // which is invalid: reshape requires the element count to match.)
        let mask_kv = mask.seq_axis(1, seq_kv);
        let mask_bc = self.reshape(mask, &[batch, 1, 1, mask_kv]);
        let neg_one = self.constant_scalar(-1.0);
        let large_pos = self.constant_scalar(1.0e9);
        let mask_minus = self.add(&mask_bc, &neg_one);
        let mask_additive = self.mul(&mask_minus, &large_pos);
        let scores = self.add(&scores, &mask_additive);

        // softmax along last axis
        let weights = self.softmax(&scores, 4 - 1);

        // out = weights @ V → [B, NH, seq_q, DH]
        let out4 = self.matmul(&weights, &v4);
        // Transpose back to [B, seq_q, NH, DH] then reshape to [B, seq_q, NH*DH].
        let out_perm = self.transpose(&out4, 1, 2);
        let out_seq = q.infer_attn_seq(batch, num_heads, head_dim, seq_q);
        self.reshape(&out_perm, &[batch, out_seq, num_heads * head_dim])
    }

    /// Unmasked multi-head SDPA. Supports cross-attention when `seq_kv != seq_q`.
    ///
    /// Inputs are flat `[B, S, NH·DH]` tensors. No mask tensor is read.
    /// Returns `[B, seq_q, NH·DH]`.
    pub fn attention_unmasked(
        &self,
        q: &MpsTensor,
        k: &MpsTensor,
        v: &MpsTensor,
        batch: usize,
        seq_q: usize,
        seq_kv: usize,
        num_heads: usize,
        head_dim: usize,
        score_scale: f32,
    ) -> MpsTensor {
        let r4 = |t: &MpsTensor, seq: usize| {
            let seq = t.infer_attn_seq(batch, num_heads, head_dim, seq);
            let r = self.reshape(t, &[batch, seq, num_heads, head_dim]);
            self.transpose(&r, 1, 2) // [B, S, NH, DH] → [B, NH, S, DH]
        };
        let q4 = r4(q, seq_q);
        let k4 = r4(k, seq_kv);
        let v4 = r4(v, seq_kv);

        let k4_t = self.transpose(&k4, 2, 3);
        let scores = self.matmul(&q4, &k4_t);
        let scale = if score_scale > 0.0 {
            score_scale
        } else {
            (head_dim as f32).sqrt().recip()
        };
        let scale = self.constant_scalar(scale);
        let scores = self.mul(&scores, &scale);
        let weights = self.softmax(&scores, 3);
        let out4 = self.matmul(&weights, &v4);
        let out_perm = self.transpose(&out4, 1, 2);
        let out_seq = q.infer_attn_seq(batch, num_heads, head_dim, seq_q);
        self.reshape(&out_perm, &[batch, out_seq, num_heads * head_dim])
    }

    /// Multi-head SDPA with a causal mask baked in as a graph constant.
    ///
    /// Inputs are `[B, S, NH·DH]` flat tensors (qwen3 layout — after
    /// GQA-repeat K/V already have NH heads). The causal mask is an
    /// upper-triangular additive bias: position i attends to keys
    /// 0..=i, future positions get `−∞` (here `−1e9`). Mask is built
    /// as a `[S, S]` constant inside the graph so it broadcasts across
    /// batch and head dims for free.
    ///
    /// Distinct from `attention` — that one takes a per-batch token
    /// mask and folds it into scores via `(mask−1)·1e9`. The causal
    /// variant skips the mask placeholder, which both saves one input
    /// binding and side-steps the slice-of-computed MPSGraph optimizer
    /// bug that hits the masked path on some Q/K/V layouts.
    pub fn attention_causal(
        &self,
        q: &MpsTensor,
        k: &MpsTensor,
        v: &MpsTensor,
        batch: usize,
        seq: usize,
        num_heads: usize,
        head_dim: usize,
        score_scale: f32,
    ) -> MpsTensor {
        let seq_eff = q.infer_attn_seq(batch, num_heads, head_dim, seq);
        let r4 = |t: &MpsTensor| {
            let seq = t.infer_attn_seq(batch, num_heads, head_dim, seq_eff);
            let r = self.reshape(t, &[batch, seq, num_heads, head_dim]);
            self.transpose(&r, 1, 2) // [B, S, NH, DH] → [B, NH, S, DH]
        };
        let q4 = r4(q);
        let k4 = r4(k);
        let v4 = r4(v);

        // Causal mask: additive bias of shape [1, 1, S, S] — `−∞` on
        // entries (i, j) where j > i so future positions get zeroed by
        // softmax. Built as a graph constant; broadcast over batch/head.
        let mut mask_bytes = Vec::<u8>::with_capacity(seq_eff * seq_eff * 4);
        for i in 0..seq_eff {
            for j in 0..seq_eff {
                let v: f32 = if j > i { -1.0e9 } else { 0.0 };
                mask_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mask =
            self.constant_from_bytes(&mask_bytes, &[1, 1, seq_eff, seq_eff], mps_dtype::Float32);
        let scale = if score_scale > 0.0 {
            score_scale
        } else {
            (head_dim as f32).sqrt().recip()
        };

        // Prefer Apple's fused SDPA when available (macOS 14.4+) —
        // single Metal command vs the 5-op chain otherwise. Falls back
        // to the hand-rolled chain on older OSes for parity.
        let out4 = match self.scaled_dot_product_attention(&q4, &k4, &v4, &mask, scale) {
            Some(t) => t,
            None => {
                let k4_t = self.transpose(&k4, 2, 3); // [B, NH, DH, S]
                let scores = self.matmul(&q4, &k4_t); // [B, NH, S, S]
                let scale_t = self.constant_scalar(scale);
                let scores = self.mul(&scores, &scale_t);
                let scores = self.add(&scores, &mask);
                let weights = self.softmax(&scores, 3);
                self.matmul(&weights, &v4)
            }
        };

        let out_perm = self.transpose(&out4, 1, 2);
        self.reshape(&out_perm, &[batch, seq_eff, num_heads * head_dim])
    }

    /// Apply rotary position embedding.
    ///
    /// `x`: [B, S, NH*DH] where DH must be even. `cos`, `sin`: [S, DH/2]
    /// (precomputed). When `n_rot < head_dim`, only the first `n_rot` dims
    /// per head are rotated (Qwen3.5 uses partial RoPE); the tail is copied.
    pub fn rope(
        &self,
        x: &MpsTensor,
        cos_t: &MpsTensor,
        sin_t: &MpsTensor,
        batch: usize,
        seq: usize,
        num_heads: usize,
        head_dim: usize,
        n_rot: usize,
    ) -> MpsTensor {
        let rot_half = n_rot / 2;
        let seq_eff = x.infer_attn_seq(batch, num_heads, head_dim, seq);
        let r = self.reshape(x, &[batch, seq_eff, num_heads, head_dim]);

        let cos_sliced = self.slice(cos_t, 0, 0, seq_eff as i64);
        let sin_sliced = self.slice(sin_t, 0, 0, seq_eff as i64);
        let cos_rot = self.slice(&cos_sliced, 1, 0, rot_half as i64);
        let sin_rot = self.slice(&sin_sliced, 1, 0, rot_half as i64);
        let cos_bc = self.reshape(&cos_rot, &[1, seq_eff, 1, rot_half]);
        let sin_bc = self.reshape(&sin_rot, &[1, seq_eff, 1, rot_half]);

        let (rot_block, tail) = if n_rot < head_dim {
            let rot = self.slice(&r, 3, 0, n_rot as i64);
            let tail = self.slice(&r, 3, n_rot as i64, (head_dim - n_rot) as i64);
            (rot, Some(tail))
        } else {
            (r, None)
        };
        let x1 = self.slice(&rot_block, 3, 0, rot_half as i64);
        let x2 = self.slice(&rot_block, 3, rot_half as i64, rot_half as i64);

        // rotated x1 = x1*cos - x2*sin
        let a = self.mul(&x1, &cos_bc);
        let b = self.mul(&x2, &sin_bc);
        let neg_one = self.constant_scalar(-1.0);
        let neg_b = self.mul(&b, &neg_one);
        let rx1 = self.add(&a, &neg_b);
        // rotated x2 = x1*sin + x2*cos
        let c = self.mul(&x1, &sin_bc);
        let d = self.mul(&x2, &cos_bc);
        let rx2 = self.add(&c, &d);

        let rotated = self.concat(&[&rx1, &rx2], 3);
        let cat = if let Some(tail) = tail {
            self.concat(&[&rotated, &tail], 3)
        } else {
            rotated
        };
        self.reshape(&cat, &[batch, seq_eff, num_heads * head_dim])
    }

    /// Concatenate tensors along `axis`.
    /// Split a tensor along an axis into `n` equal pieces. Returns
    /// `Some(Vec)` when the OS supports the call (macOS 12+);
    /// `None` otherwise. Unlike a chain of `slice` calls, MPSGraph
    /// treats `split` as producing N independent tensors which
    /// (per Apple's own kernel for fused-QKV BERT patterns) avoids
    /// the slice-of-computed optimizer bug that hits us in
    /// `attention()` when Q/K/V come from narrows of a fused matmul.
    pub fn split_equal(
        &self,
        x: &MpsTensor,
        num_splits: usize,
        axis: i32,
    ) -> Option<Vec<MpsTensor>> {
        unsafe {
            let nsname = ns_string("split");
            let sel = sel!(splitTensor:numSplits:axis:name:);
            let responds: bool = msg_send![self.obj, respondsToSelector: sel];
            if !responds {
                return None;
            }
            let arr: *mut Object = msg_send![self.obj,
                splitTensor: x.obj
                numSplits: num_splits as u64
                axis: axis as i64
                name: nsname];
            if arr.is_null() {
                return None;
            }
            let count: u64 = msg_send![arr, count];
            let mut out = Vec::with_capacity(count as usize);
            for i in 0..count {
                let t: *mut Object = msg_send![arr, objectAtIndex: i];
                out.push(MpsTensor {
                    obj: t,
                    shape: None,
                });
            }
            Some(out)
        }
    }

    /// Apple's MPSGraph builtin scaled-dot-product attention
    /// (`scaledDotProductAttentionWithQueryTensor:keyTensor:valueTensor:maskTensor:scale:name:`).
    /// Available macOS 14.4+ / iOS 17.4+. Q, K, V are `[..., S, DH]`
    /// (any number of leading batch dims); mask is broadcast against
    /// the per-head scores `[..., S, S]`. Output matches Q's shape.
    ///
    /// The selector returns nil on older OS — caller must probe via
    /// `mps_graph_supports_sdpa()` before calling. Apple's
    /// implementation is a single fused kernel that bypasses the
    /// optimizer pattern responsible for the parity bug in our
    /// hand-rolled `attention()` chain.
    pub fn scaled_dot_product_attention(
        &self,
        q: &MpsTensor,
        k: &MpsTensor,
        v: &MpsTensor,
        mask: &MpsTensor,
        scale: f32,
    ) -> Option<MpsTensor> {
        unsafe {
            let nsname = ns_string("sdpa");
            let sel = sel!(scaledDotProductAttentionWithQueryTensor:keyTensor:valueTensor:maskTensor:scale:name:);
            let responds: bool = msg_send![self.obj, respondsToSelector: sel];
            if !responds {
                return None;
            }
            let t: *mut Object = msg_send![self.obj,
                scaledDotProductAttentionWithQueryTensor: q.obj
                keyTensor: k.obj
                valueTensor: v.obj
                maskTensor: mask.obj
                scale: scale
                name: nsname];
            if t.is_null() {
                return None;
            }
            Some(MpsTensor {
                obj: t,
                shape: None,
            })
        }
    }

    pub fn concat(&self, tensors: &[&MpsTensor], axis: i32) -> MpsTensor {
        unsafe {
            let arr_cls = class!(NSMutableArray);
            let arr: *mut Object = msg_send![arr_cls, array];
            for t in tensors {
                let _: () = msg_send![arr, addObject: t.obj];
            }
            let nsname = ns_string("concat");
            let t: *mut Object = msg_send![self.obj,
                concatTensors: arr
                dimension: axis as i64
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// 2D convolution (NHWC). Used for ViT patch embeddings; one Conv2D
    /// dispatch replaces the many small matmuls our hand-rolled path
    /// currently generates for the patch projection.
    ///
    /// `weights` shape: [out_ch, kh, kw, in_ch] (HWIO ordering inside kernel).
    /// `stride` / `padding` are (h, w).
    pub fn conv2d(
        &self,
        source: &MpsTensor,
        weights: &MpsTensor,
        stride: (usize, usize),
        padding: (usize, usize),
    ) -> MpsTensor {
        unsafe {
            // Build MPSGraphConvolution2DOpDescriptor
            let cls = class!(MPSGraphConvolution2DOpDescriptor);
            let desc: *mut Object = msg_send![cls,
                descriptorWithStrideInX: stride.1 as u64
                strideInY: stride.0 as u64
                dilationRateInX: 1u64
                dilationRateInY: 1u64
                groups: 1u64
                paddingLeft: padding.1 as u64
                paddingRight: padding.1 as u64
                paddingTop: padding.0 as u64
                paddingBottom: padding.0 as u64
                paddingStyle: 0i64 // MPSGraphPaddingStyleExplicit
                dataLayout: 1i64    // MPSGraphTensorNamedDataLayoutNHWC = 1
                weightsLayout: 2i64 // MPSGraphTensorNamedDataLayoutOIHW = 2
            ];

            let nsname = ns_string("conv2d");
            let t: *mut Object = msg_send![self.obj,
                convolution2DWithSourceTensor: source.obj
                weightsTensor: weights.obj
                descriptor: desc
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Build an `MPSGraphConvolution2DOpDescriptor` for the NCHW / OIHW layout
    /// RLX uses (`x [N,C,H,W]`, `w [O,I,kH,kW]`). Returned `*mut Object` is an
    /// autoreleased descriptor — pass straight into a conv / conv-gradient op.
    unsafe fn conv2d_desc(
        &self,
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
    ) -> *mut Object {
        let cls = class!(MPSGraphConvolution2DOpDescriptor);
        msg_send![cls,
            descriptorWithStrideInX: stride.1 as u64
            strideInY: stride.0 as u64
            dilationRateInX: dilation.1 as u64
            dilationRateInY: dilation.0 as u64
            groups: groups as u64
            paddingLeft: padding.1 as u64
            paddingRight: padding.1 as u64
            paddingTop: padding.0 as u64
            paddingBottom: padding.0 as u64
            paddingStyle: 0i64  // MPSGraphPaddingStyleExplicit
            dataLayout: 0i64    // NCHW
            weightsLayout: 2i64 // OIHW
        ]
    }

    /// Forward 2-D convolution in NCHW/OIHW (training layout). Mirrors
    /// [`Self::conv2d`] but with the NCHW data layout the autodiff CNN uses, and
    /// exposes dilation/groups so the matching gradient descriptors agree.
    pub fn conv2d_nchw(
        &self,
        source: &MpsTensor,
        weights: &MpsTensor,
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
    ) -> MpsTensor {
        unsafe {
            let desc = self.conv2d_desc(stride, padding, dilation, groups);
            let nsname = ns_string("conv2d_nchw");
            let t: *mut Object = msg_send![self.obj,
                convolution2DWithSourceTensor: source.obj
                weightsTensor: weights.obj
                descriptor: desc
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Conv backward w.r.t. input: `dx = ∂L/∂x` given upstream `grad` (dy) and
    /// the forward `weights`. `out_shape` is `x`'s NCHW shape. Uses the same
    /// forward descriptor so MPSGraph reconstructs the transposed conv exactly.
    pub fn conv2d_data_grad(
        &self,
        grad: &MpsTensor,
        weights: &MpsTensor,
        out_shape: &[usize],
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
    ) -> MpsTensor {
        unsafe {
            let desc = self.conv2d_desc(stride, padding, dilation, groups);
            let nsshape = ns_array_of_numbers(out_shape);
            let nsname = ns_string("conv2d_data_grad");
            let t: *mut Object = msg_send![self.obj,
                convolution2DDataGradientWithIncomingGradientTensor: grad.obj
                weightsTensor: weights.obj
                outputShape: nsshape
                forwardConvolutionDescriptor: desc
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Conv backward w.r.t. weights: `dw = ∂L/∂w` given upstream `grad` (dy) and
    /// the forward `source` (x). `out_shape` is `w`'s OIHW shape.
    pub fn conv2d_weights_grad(
        &self,
        grad: &MpsTensor,
        source: &MpsTensor,
        out_shape: &[usize],
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
    ) -> MpsTensor {
        unsafe {
            let desc = self.conv2d_desc(stride, padding, dilation, groups);
            let nsshape = ns_array_of_numbers(out_shape);
            let nsname = ns_string("conv2d_weights_grad");
            let t: *mut Object = msg_send![self.obj,
                convolution2DWeightsGradientWithIncomingGradientTensor: grad.obj
                sourceTensor: source.obj
                outputShape: nsshape
                forwardConvolutionDescriptor: desc
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Build an `MPSGraphPooling2DOpDescriptor` (NCHW, explicit padding).
    unsafe fn pool2d_desc(
        &self,
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
    ) -> *mut Object {
        let cls = class!(MPSGraphPooling2DOpDescriptor);
        msg_send![cls,
            descriptorWithKernelWidth: kernel.1 as u64
            kernelHeight: kernel.0 as u64
            strideInX: stride.1 as u64
            strideInY: stride.0 as u64
            dilationRateInX: 1u64
            dilationRateInY: 1u64
            paddingLeft: padding.1 as u64
            paddingRight: padding.1 as u64
            paddingTop: padding.0 as u64
            paddingBottom: padding.0 as u64
            paddingStyle: 0i64 // Explicit
            dataLayout: 0i64   // NCHW
        ]
    }

    /// Forward 2-D max pooling, NCHW.
    pub fn maxpool2d(
        &self,
        source: &MpsTensor,
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
    ) -> MpsTensor {
        unsafe {
            let desc = self.pool2d_desc(kernel, stride, padding);
            let nsname = ns_string("maxpool2d");
            let t: *mut Object = msg_send![self.obj,
                maxPooling2DWithSourceTensor: source.obj
                descriptor: desc
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Max-pool backward: routes `grad` (dy) back to the argmax positions in
    /// `source` (x), recomputed from the descriptor. Matches RLX's
    /// `MaxPool2dBackward` (inputs `[x, dy]`).
    pub fn maxpool2d_grad(
        &self,
        grad: &MpsTensor,
        source: &MpsTensor,
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
    ) -> MpsTensor {
        unsafe {
            let desc = self.pool2d_desc(kernel, stride, padding);
            let nsname = ns_string("maxpool2d_grad");
            let t: *mut Object = msg_send![self.obj,
                maxPooling2DGradientWithGradientTensor: grad.obj
                sourceTensor: source.obj
                descriptor: desc
                name: nsname];
            MpsTensor {
                obj: t,
                shape: None,
            }
        }
    }

    /// Run the graph synchronously with `feeds` (one MPSGraphTensorData per
    /// placeholder) and read `target` outputs. Outputs are written into the
    /// caller-provided MTLBuffer slots as a side effect (zero-copy when
    /// `MPSGraphTensorData` aliases an MTLBuffer slice).
    ///
    /// This is the JIT path — MPSGraph compiles the subgraph reachable from
    /// `targets` on first call and caches internally. Compile-once / run-many
    /// is wired separately via `compile()` once we have the compiled-executable
    /// path stable.
    pub fn run_jit(
        &self,
        cmd_queue: &crate::mtl::CommandQueueRef,
        feed_tensors: &[&MpsTensor],
        feed_buffers: &[&Buffer],
        feed_offsets: &[usize],
        feed_shapes: &[Vec<usize>],
        feed_dtypes: &[u32],
        target_tensors: &[&MpsTensor],
        result_buffers: &[&Buffer],
        result_offsets: &[usize],
        result_shapes: &[Vec<usize>],
        result_dtypes: &[u32],
    ) {
        unsafe {
            let trace = rlx_ir::env::flag("RLX_MPSG_TRACE");
            if trace {
                eprintln!("[mpsg] feed dict");
            }
            let dict_cls = class!(NSMutableDictionary);
            let feeds: *mut Object = msg_send![dict_cls, dictionary];
            for (((tensor, &buf), &off), (shape, &dtype)) in feed_tensors
                .iter()
                .zip(feed_buffers)
                .zip(feed_offsets)
                .zip(feed_shapes.iter().zip(feed_dtypes))
            {
                if trace {
                    eprintln!("[mpsg] feed td shape={:?}", shape);
                }
                let td = mps_tensor_data_from_buffer(buf, off, shape, dtype);
                let _: () = msg_send![feeds, setObject: td forKey: tensor.obj];
                // `mps_tensor_data_from_buffer` hands back +1 (alloc/init) and
                // the collection takes its own reference, so ours has to go —
                // otherwise the object bottoms out at refcount 1 and is never
                // freed. Found by `leaks` on `metal_swiglu_full_parity`, which
                // reported these as the only root leaks in the backend.
                let _: () = msg_send![td, release];
            }

            if trace {
                eprintln!("[mpsg] result dict");
            }
            let results_dict: *mut Object = msg_send![dict_cls, dictionary];
            for (((tensor, &buf), &off), (shape, &dtype)) in target_tensors
                .iter()
                .zip(result_buffers)
                .zip(result_offsets)
                .zip(result_shapes.iter().zip(result_dtypes))
            {
                if trace {
                    eprintln!("[mpsg] result td shape={:?}", shape);
                }
                let td = mps_tensor_data_from_buffer(buf, off, shape, dtype);
                let _: () = msg_send![results_dict, setObject: td forKey: tensor.obj];
                let _: () = msg_send![td, release]; // dict retains; drop our +1
            }

            if trace {
                eprintln!("[mpsg] run");
            }
            let _: () = msg_send![self.obj,
                runWithMTLCommandQueue: cmd_queue
                feeds: feeds
                targetOperations: std::ptr::null::<Object>()
                resultsDictionary: results_dict];
            if trace {
                eprintln!("[mpsg] run done");
            }
        }
    }

    /// Pre-compile the graph into an `MPSGraphExecutable` keyed on the
    /// given placeholder shapes. The executable holds a frozen plan;
    /// every subsequent encode skips the JIT analysis pass and binds
    /// inputs by position rather than by dict-key NSObject lookup.
    ///
    /// `feed_tensors` are the placeholder tensors in the order that
    /// `encode_executable` will later pass the matching inputs array.
    /// Likewise `target_tensors` fixes the output order.
    ///
    /// Returns `None` on older OSes that don't expose
    /// `compileWithDevice:feeds:targetTensors:targetOperations:compilationDescriptor:`
    /// (caller falls back to `run_jit`).
    pub fn compile_executable(
        &self,
        feed_tensors: &[&MpsTensor],
        feed_shapes: &[Vec<usize>],
        feed_dtypes: &[u32],
        target_tensors: &[&MpsTensor],
    ) -> Option<MpsGraphExecutable> {
        unsafe {
            let dev = crate::device::metal_device()?;
            let sel =
                sel!(compileWithDevice:feeds:targetTensors:targetOperations:compilationDescriptor:);
            let responds: bool = msg_send![self.obj, respondsToSelector: sel];
            if !responds {
                return None;
            }

            // feeds: NSDictionary<MPSGraphTensor*, MPSGraphShapedType*>
            let dict_cls = class!(NSMutableDictionary);
            let feeds: *mut Object = msg_send![dict_cls, dictionary];
            let shaped_cls = class!(MPSGraphShapedType);
            for ((tensor, shape), &dtype) in feed_tensors.iter().zip(feed_shapes).zip(feed_dtypes) {
                let nsshape = ns_array_of_numbers(shape);
                let alloc: *mut Object = msg_send![shaped_cls, alloc];
                let shaped: *mut Object = msg_send![alloc, initWithShape: nsshape dataType: dtype];
                let _: () = msg_send![feeds, setObject: shaped forKey: tensor.obj];
                let _: () = msg_send![shaped, release];
            }

            // targets: NSArray<MPSGraphTensor*>
            let arr_cls = class!(NSMutableArray);
            let targets: *mut Object = msg_send![arr_cls, array];
            for t in target_tensors {
                let _: () = msg_send![targets, addObject: t.obj];
            }

            // MPSGraphCompilationDescriptor (nil ⇒ defaults).
            // The "device" arg is the underlying MTLDevice ObjC pointer;
            // crate::mtl::Device wraps it but msg_send needs the raw `id`.
            // MPSGraph wants an MPSGraphDevice (a thin wrapper around the
            // MTLDevice) — build via +[MPSGraphDevice deviceWithMTLDevice:].
            let dev_cls = class!(MPSGraphDevice);
            let mtl_dev_ptr: *mut Object = dev.device.as_ptr().cast();
            let mpsg_dev: *mut Object = msg_send![dev_cls,
                deviceWithMTLDevice: mtl_dev_ptr];
            // Compile synchronously (`waitForCompilationCompletion = YES`).
            //
            // With a nil descriptor MPSGraph defers building `GPURegionRuntime`
            // and its optimizer passes onto its own `MPSGraphExecutable_queue`,
            // and that deferred path faults at a measured ~2% per executable
            // init — a null global read at +0x10/+0x18 from `MPSGraphOSLog`,
            // with no rlx frames, reproducing with nothing else running (so it
            // is not contention). Keeping the work on the calling thread avoids
            // it at no measured cost: compile is ~2ms/layer either way, flat to
            // 28 layers (`examples/mpsgraph_prefill_bench.rs`).
            //
            // Best-effort — an OS without the class or setter gets nil, i.e.
            // the previous behaviour.
            // `RLX_MPSGRAPH_NO_SYNC_COMPILE=1` restores the old nil-descriptor
            // behaviour. Only useful to *prove* this mitigation is what stopped
            // the ~2% crash: zero crashes with it on bounds the rate but says
            // nothing about cause, since an OS update would look identical.
            // See scripts/mpsgraph-soak.sh.
            let (desc, _status) = compilation_descriptor();
            let exec: *mut Object = msg_send![self.obj,
                compileWithDevice: mpsg_dev
                feeds: feeds
                targetTensors: targets
                targetOperations: std::ptr::null::<Object>()
                compilationDescriptor: desc];
            if !desc.is_null() {
                let _: () = msg_send![desc, release];
            }
            if exec.is_null() {
                return None;
            }
            let _: *mut Object = msg_send![exec, retain];

            // Resolve the permutation: executable stores its own feed /
            // target ordering; recover it by reading the
            // `feedTensors` / `targetTensors` properties and matching
            // each entry back to our caller-supplied slices by ObjC
            // pointer identity (the underlying MPSGraphTensor pointers
            // are stable across compile).
            let exec_feeds: *mut Object = msg_send![exec, feedTensors];
            let exec_targets: *mut Object = msg_send![exec, targetTensors];
            let perm = |arr: *mut Object, expected: &[&MpsTensor]| -> Option<Vec<usize>> {
                if arr.is_null() {
                    // No reorder needed if the executable doesn't
                    // expose its ordering (very old OS).
                    return Some((0..expected.len()).collect());
                }
                let count: u64 = msg_send![arr, count];
                let mut out = Vec::with_capacity(count as usize);
                for i in 0..count {
                    let t: *mut Object = msg_send![arr, objectAtIndex: i];
                    let idx = expected.iter().position(|x| x.obj == t)?;
                    out.push(idx);
                }
                Some(out)
            };
            let feed_perm = perm(exec_feeds, feed_tensors)?;
            let result_perm = perm(exec_targets, target_tensors)?;

            Some(MpsGraphExecutable {
                obj: exec,
                feed_perm,
                result_perm,
                inputs_cache: std::ptr::null_mut(),
                results_cache: std::ptr::null_mut(),
            })
        }
    }
}

/// Compiled, parameter-cached MPSGraph. Drop releases the underlying
/// `MPSGraphExecutable`. The compile happens once; per-call work is
/// bounded by input + output binding + a single
/// `encodeToCommandBuffer:` dispatch.
///
/// `feed_perm[i]` is the index into the caller's compile-time
/// `feed_tensors` slice whose data should appear at executable
/// input position `i`. MPSGraphExecutable internally reorders feeds
/// (the compile `feeds:` argument is a dict, so order is not
/// preserved); we read back `executable.feedTensors` to recover the
/// expected order. Same idea for `result_perm` against the
/// compile-time `target_tensors`.
pub struct MpsGraphExecutable {
    obj: *mut Object,
    pub feed_perm: Vec<usize>,
    pub result_perm: Vec<usize>,
    /// Pre-built `NSArray<MPSGraphTensorData>` in executable feed
    /// order — populated by `bind_arena`. None ⇒ run() rebuilds per
    /// call. Retained for the lifetime of the executable.
    inputs_cache: *mut Object,
    /// Pre-built `NSArray<MPSGraphTensorData>` in executable target
    /// order — populated by `bind_arena`. Retained.
    results_cache: *mut Object,
}
unsafe impl Send for MpsGraphExecutable {}
unsafe impl Sync for MpsGraphExecutable {}

impl Drop for MpsGraphExecutable {
    fn drop(&mut self) {
        unsafe {
            if !self.inputs_cache.is_null() {
                let _: () = msg_send![self.inputs_cache, release];
            }
            if !self.results_cache.is_null() {
                let _: () = msg_send![self.results_cache, release];
            }
            if !self.obj.is_null() {
                let _: () = msg_send![self.obj, release];
            }
        }
    }
}

impl MpsGraphExecutable {
    /// Build (and retain) the input + result `NSArray<MPSGraphTensorData>`
    /// once, reusable across every subsequent run. Caller provides the
    /// same positional slices that `compile_executable` was given —
    /// the permutation captured at compile is applied here so each
    /// cached array matches what the executable expects.
    ///
    /// Safe to call after this because:
    ///   * arena buffer pointer is fixed for the lifetime of the
    ///     compiled module (allocated once, never moved),
    ///   * each input/param/output's byte offset within the arena is
    ///     computed at compile time and never changes,
    ///   * `MPSGraphTensorData` only borrows the buffer view — the
    ///     bytes underneath can be rewritten between runs without
    ///     invalidating the wrapper.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_arena(
        &mut self,
        feed_buffers: &[&Buffer],
        feed_offsets: &[usize],
        feed_shapes: &[Vec<usize>],
        feed_dtypes: &[u32],
        result_buffers: &[&Buffer],
        result_offsets: &[usize],
        result_shapes: &[Vec<usize>],
        result_dtypes: &[u32],
    ) {
        unsafe {
            // Drop any previously cached arrays — `bind_arena` is
            // re-entrant when callers rebuild the arena (rare; only
            // happens on full recompile).
            if !self.inputs_cache.is_null() {
                let _: () = msg_send![self.inputs_cache, release];
                self.inputs_cache = std::ptr::null_mut();
            }
            if !self.results_cache.is_null() {
                let _: () = msg_send![self.results_cache, release];
                self.results_cache = std::ptr::null_mut();
            }

            let arr_cls = class!(NSMutableArray);
            let inputs: *mut Object = msg_send![arr_cls, array];
            for &i in &self.feed_perm {
                let td = mps_tensor_data_from_buffer(
                    feed_buffers[i],
                    feed_offsets[i],
                    &feed_shapes[i],
                    feed_dtypes[i],
                );
                let _: () = msg_send![inputs, addObject: td];
                let _: () = msg_send![td, release]; // array retains; drop our +1
            }
            let results: *mut Object = msg_send![arr_cls, array];
            for &i in &self.result_perm {
                let td = mps_tensor_data_from_buffer(
                    result_buffers[i],
                    result_offsets[i],
                    &result_shapes[i],
                    result_dtypes[i],
                );
                let _: () = msg_send![results, addObject: td];
                let _: () = msg_send![td, release]; // array retains; drop our +1
            }
            // Retain so the arrays survive past the autorelease pool
            // boundary of this call.
            let _: *mut Object = msg_send![inputs, retain];
            let _: *mut Object = msg_send![results, retain];
            self.inputs_cache = inputs;
            self.results_cache = results;
        }
    }

    /// Cheap-dispatch run using the cached arrays bound via
    /// `bind_arena`. Per-call work is exactly one ObjC message into
    /// MPSGraphExecutable plus the GPU sync — no NSArray builds, no
    /// MPSGraphTensorData allocations.
    pub fn run_cached(&self, cmd_queue: &crate::mtl::CommandQueueRef) {
        debug_assert!(
            !self.inputs_cache.is_null() && !self.results_cache.is_null(),
            "run_cached called before bind_arena"
        );
        unsafe {
            let _: () = msg_send![self.obj,
                runWithMTLCommandQueue: cmd_queue
                inputsArray: self.inputs_cache
                resultsArray: self.results_cache
                executionDescriptor: std::ptr::null::<Object>()];
        }
    }

    /// True iff `bind_arena` has been called and the cached arrays
    /// are ready for `run_cached`.
    pub fn has_cached_binding(&self) -> bool {
        !self.inputs_cache.is_null() && !self.results_cache.is_null()
    }

    /// Encode into an existing command buffer (async — no commit/wait).
    /// Chains with MPS matmul and compute encoders on the same buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_to_command_buffer(
        &self,
        cmd_buf: &crate::mtl::CommandBufferRef,
        feed_buffers: &[&Buffer],
        feed_offsets: &[usize],
        feed_shapes: &[Vec<usize>],
        feed_dtypes: &[u32],
        result_buffers: &[&Buffer],
        result_offsets: &[usize],
        result_shapes: &[Vec<usize>],
        result_dtypes: &[u32],
    ) {
        unsafe {
            let arr_cls = class!(NSMutableArray);
            let inputs: *mut Object = msg_send![arr_cls, array];
            for &i in &self.feed_perm {
                let td = mps_tensor_data_from_buffer(
                    feed_buffers[i],
                    feed_offsets[i],
                    &feed_shapes[i],
                    feed_dtypes[i],
                );
                let _: () = msg_send![inputs, addObject: td];
                let _: () = msg_send![td, release]; // array retains; drop our +1
            }
            let results: *mut Object = msg_send![arr_cls, array];
            for &i in &self.result_perm {
                let td = mps_tensor_data_from_buffer(
                    result_buffers[i],
                    result_offsets[i],
                    &result_shapes[i],
                    result_dtypes[i],
                );
                let _: () = msg_send![results, addObject: td];
                let _: () = msg_send![td, release]; // array retains; drop our +1
            }
            let mps_cmd = crate::mps_blas::mps_command_buffer_wrap(cmd_buf);
            let _: () = msg_send![self.obj,
                encodeToCommandBuffer: mps_cmd
                inputsArray: inputs
                resultsArray: results
                executionDescriptor: std::ptr::null::<Object>()];
        }
    }

    /// Run the precompiled executable. `feed_buffers` / `feed_offsets`
    /// / `feed_shapes` / `feed_dtypes` are positional — slot `i` must
    /// match the `i`th tensor passed to `compile_executable`. Outputs
    /// land in the caller-provided MTLBuffer slots (zero-copy on
    /// Apple Silicon unified memory).
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        cmd_queue: &crate::mtl::CommandQueueRef,
        feed_buffers: &[&Buffer],
        feed_offsets: &[usize],
        feed_shapes: &[Vec<usize>],
        feed_dtypes: &[u32],
        result_buffers: &[&Buffer],
        result_offsets: &[usize],
        result_shapes: &[Vec<usize>],
        result_dtypes: &[u32],
    ) {
        unsafe {
            let arr_cls = class!(NSMutableArray);
            let inputs: *mut Object = msg_send![arr_cls, array];
            for &i in &self.feed_perm {
                let td = mps_tensor_data_from_buffer(
                    feed_buffers[i],
                    feed_offsets[i],
                    &feed_shapes[i],
                    feed_dtypes[i],
                );
                let _: () = msg_send![inputs, addObject: td];
                let _: () = msg_send![td, release]; // array retains; drop our +1
            }
            let results: *mut Object = msg_send![arr_cls, array];
            for &i in &self.result_perm {
                let td = mps_tensor_data_from_buffer(
                    result_buffers[i],
                    result_offsets[i],
                    &result_shapes[i],
                    result_dtypes[i],
                );
                let _: () = msg_send![results, addObject: td];
                let _: () = msg_send![td, release]; // array retains; drop our +1
            }

            // `runWithMTLCommandQueue:inputsArray:resultsArray:executionDescriptor:`
            // is the synchronous executable path. Equivalent to
            // `encodeToCommandBuffer:` + commit + wait but avoids the
            // command-buffer lifecycle our caller would otherwise need
            // to plumb. ExecutionDescriptor = nil ⇒ defaults.
            let _: () = msg_send![self.obj,
                runWithMTLCommandQueue: cmd_queue
                inputsArray: inputs
                resultsArray: results
                executionDescriptor: std::ptr::null::<Object>()];
        }
    }
}

/// Symbolic tensor reference owned by an MPSGraph (no Drop — graph owns it).
pub struct MpsTensor {
    pub(crate) obj: *mut Object,
    /// IR/static shape when known (bucket-padded seq may exceed logical `seq_*` args).
    pub(crate) shape: Option<Vec<usize>>,
}

impl MpsTensor {
    pub fn with_shape(mut self, shape: Vec<usize>) -> Self {
        self.shape = Some(shape);
        self
    }

    /// Rank of the underlying MPSGraph tensor as MPSGraph itself inferred it.
    /// Returns `None` when MPSGraph has no static shape (dynamic). MPSGraph
    /// left-pads lower-rank RLX tensors with leading batch dims (IR `[12,34]`
    /// → MPS `[1,12,34]`), so axis-based ops must rebase against this rank.
    pub(crate) fn mps_rank(&self) -> Option<usize> {
        unsafe {
            let shape: *mut Object = msg_send![self.obj, shape];
            if shape.is_null() {
                return None;
            }
            let count: usize = msg_send![shape, count];
            Some(count)
        }
    }

    /// Element count of the underlying MPSGraph tensor, as MPSGraph itself sees
    /// it. `None` when any axis is dynamic (MPSGraph reports `-1`).
    ///
    /// This can differ from the IR's declared count: MPSGraph left-pads rank and
    /// some lowerings hand on a tensor that still carries an axis the IR has
    /// already reduced. Deciding reshape-vs-broadcast from the IR count alone
    /// then emits an `mps.reshape` whose operands don't match, and MPSGraph
    /// answers that with `failed assertion 'original module failed verification'`
    /// — an `abort()`, which no Rust caller can catch.
    pub(crate) fn mps_elems(&self) -> Option<usize> {
        unsafe {
            let shape: *mut Object = msg_send![self.obj, shape];
            if shape.is_null() {
                return None;
            }
            let count: usize = msg_send![shape, count];
            let mut n: usize = 1;
            for i in 0..count {
                let dim: *mut Object = msg_send![shape, objectAtIndex: i];
                if dim.is_null() {
                    return None;
                }
                let v: i64 = msg_send![dim, longLongValue];
                if v < 0 {
                    return None; // dynamic axis — no static count to compare
                }
                n = n.saturating_mul(v as usize);
            }
            Some(n)
        }
    }

    /// Sequence length for `[B, S, NH·DH]` attention inputs. Prefer `fallback`
    /// when element count matches logical seq; otherwise use padded axis (KV cache).
    fn infer_attn_seq(
        &self,
        batch: usize,
        num_heads: usize,
        head_dim: usize,
        fallback: usize,
    ) -> usize {
        let Some(s) = self.shape.as_ref() else {
            return fallback;
        };
        if s.len() != 3 {
            return fallback;
        }
        let hidden = num_heads * head_dim;
        if s[2] != hidden {
            return fallback;
        }
        let unit = batch.saturating_mul(hidden);
        if unit == 0 {
            return fallback;
        }
        let numel: usize = s.iter().product();
        if numel == unit.saturating_mul(fallback) {
            return fallback;
        }
        numel
            .checked_div(unit)
            .filter(|&q| q > 0)
            .unwrap_or(fallback)
    }

    fn seq_axis(&self, axis: usize, fallback: usize) -> usize {
        self.shape
            .as_ref()
            .and_then(|s| s.get(axis).copied())
            .unwrap_or(fallback)
    }
}

// ── Helper objc constructors ───────────────────────────────────────────

unsafe fn ns_string(s: &str) -> *mut Object {
    let cls = class!(NSString);
    let bytes = s.as_bytes();
    let alloc: *mut Object = msg_send![cls, alloc];
    msg_send![alloc,
        initWithBytes: bytes.as_ptr()
        length: bytes.len()
        encoding: 4u64 /* NSUTF8StringEncoding */]
}

unsafe fn ns_number(n: usize) -> *mut Object {
    let cls = class!(NSNumber);
    msg_send![cls, numberWithUnsignedLongLong: n as u64]
}

unsafe fn ns_array_of_numbers(dims: &[usize]) -> *mut Object {
    unsafe {
        let arr_cls = class!(NSMutableArray);
        let arr: *mut Object = msg_send![arr_cls, array];
        for &d in dims {
            let n = ns_number(d);
            let _: () = msg_send![arr, addObject: n];
        }
        arr
    }
}

unsafe fn ns_number_i32(v: i32) -> *mut Object {
    let cls = class!(NSNumber);
    msg_send![cls, numberWithInt: v]
}

unsafe fn ns_array_of_i32(values: &[i32]) -> *mut Object {
    unsafe {
        let arr_cls = class!(NSMutableArray);
        let arr: *mut Object = msg_send![arr_cls, array];
        for &v in values {
            let n = ns_number_i32(v);
            let _: () = msg_send![arr, addObject: n];
        }
        arr
    }
}

unsafe fn mps_tensor_data_from_buffer(
    buf: &Buffer,
    offset: usize,
    shape: &[usize],
    dtype: u32,
) -> *mut Object {
    unsafe {
        // MPSGraphTensorData's init takes the whole MTLBuffer with no offset
        // (the deprecated +offset:rowBytes: variants don't exist on all macOS
        // versions). For non-zero offsets we wrap a sub-buffer view via
        // newBufferWithBytesNoCopy: pointing at `contents() + offset`.
        let nsshape = ns_array_of_numbers(shape);
        let cls = class!(MPSGraphTensorData);
        let alloc: *mut Object = msg_send![cls, alloc];

        if shape.contains(&0) {
            // An empty tensor (a first decode step's zero-row cache): Metal
            // returns nil for a zero-length no-copy view, and MPSGraph asserts
            // on a nil buffer. Nothing is read, but MPS still checks the
            // buffer against the shape with its zero axes counted as one.
            let dev_ref: &crate::mtl::DeviceRef =
                &crate::device::metal_device().expect("metal device").device;
            let elem = if dtype == mps_dtype::Float16 || dtype == mps_dtype::BFloat16 {
                2
            } else {
                4
            };
            let len = shape.iter().map(|&d| d.max(1)).product::<usize>() * elem;
            let empty: *mut Object = msg_send![dev_ref,
            newBufferWithLength: len.max(16) as u64
            options: 0u64];
            let td: *mut Object = msg_send![alloc,
            initWithMTLBuffer: empty
            shape: nsshape
            dataType: dtype];
            if !empty.is_null() {
                let _: () = msg_send![empty, release];
            }
            td
        } else if offset == 0 {
            let buf_ref: &crate::mtl::BufferRef = buf;
            msg_send![alloc,
            initWithMTLBuffer: buf_ref
            shape: nsshape
            dataType: dtype]
        } else {
            // Build a no-copy MTLBuffer view rooted at `contents() + offset`.
            // Apple's MTLDevice newBufferWithBytesNoCopy:length:options:deallocator:
            // takes a CPU pointer + length and treats the underlying memory as
            // GPU-shared. This works on Apple Silicon because of unified memory.
            let n_elem: usize = shape.iter().product();
            let elem_bytes = if dtype == mps_dtype::Float16 || dtype == mps_dtype::BFloat16 {
                2
            } else {
                4
            };
            let bytes = n_elem * elem_bytes;
            let raw_ptr = (buf.contents() as *mut u8).add(offset);
            let dev_ref: &crate::mtl::DeviceRef =
                &crate::device::metal_device().expect("metal device").device;
            let view: *mut Object = msg_send![dev_ref,
            newBufferWithBytesNoCopy: raw_ptr
            length: bytes as u64
            options: 0u64 // MTLResourceStorageModeShared
            deallocator: std::ptr::null::<Object>()];
            if rlx_ir::env::var_os("RLX_METAL_DEBUG").is_some() && view.is_null() {
                eprintln!(
                    "[rlx-metal] newBufferWithBytesNoCopy NIL: offset={offset} bytes={bytes} \
                     ptr_page_aligned={} len_page_aligned={}",
                    (raw_ptr as usize).is_multiple_of(16384),
                    bytes.is_multiple_of(16384),
                );
            }
            if rlx_ir::env::var_os("RLX_MPS_ALIGN_DEBUG").is_some() {
                eprintln!(
                    "[mps-align] offset={offset} bytes={bytes} ptr_align16k={} off_align16k={} over4g={} null={}",
                    (raw_ptr as usize).is_multiple_of(16384),
                    offset.is_multiple_of(16384),
                    offset >= (1usize << 32),
                    view.is_null(),
                );
            }
            let td: *mut Object = msg_send![alloc,
            initWithMTLBuffer: view
            shape: nsshape
            dataType: dtype];
            // `newBufferWithBytesNoCopy` hands back +1 and the tensor data
            // retains the view itself, so ours has to go — else the view,
            // and the pages it maps, outlive the executable.
            if !view.is_null() {
                let _: () = msg_send![view, release];
            }
            td
        }
    }
}

#[allow(dead_code)]
fn _unused_imports_silencer(_b: BOOL) {
    let _ = NO;
}
