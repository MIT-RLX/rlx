// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! hipBLASLt shim — fused matmul + bias + activation epilogue.
//!
//! AMD's hipBLASLt deliberately mirrors cuBLASLt's API. The only
//! differences worth tracking:
//!
//!   * Symbol prefix is `hipblasLt` instead of `cublasLt`.
//!   * Layout / desc / pref / handle types are opaque pointers in
//!     both — same shape.
//!   * Matmul desc attribute / matrix layout attribute / pref
//!     attribute enums use the same numeric values as cuBLASLt
//!     for binary compatibility on the call boundary.
//!   * Epilogue enum values match (DEFAULT=1, BIAS=4, RELU=8,
//!     RELU_BIAS=12, GELU=16, GELU_BIAS=20).
//!
//! Bounded scope: f32 inputs + f32 output + RELU / GELU epilogue
//! fusion. Mixed-precision GemmEx is hipblas's job (already wired).

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::Arc;

use libloading::Library;

use crate::hip::{HipBuffer, HipStream};

pub type HipblasLtHandle = *mut c_void;
pub type HipblasLtMatrixLayout = *mut c_void;
pub type HipblasLtMatmulDesc = *mut c_void;
pub type HipblasLtMatmulPref = *mut c_void;

#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HipblasLtError(pub c_int);

impl HipblasLtError {
    pub fn ok(self) -> Result<(), HipblasLtError> {
        if self.0 == 0 { Ok(()) } else { Err(self) }
    }
}

impl std::fmt::Display for HipblasLtError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "hipblasLtStatus({})", self.0)
    }
}

impl std::error::Error for HipblasLtError {}

/// hipBLASLt epilogue values (`/opt/rocm/include/hipblaslt/hipblaslt.h`).
#[repr(C)]
#[derive(Clone, Copy)]
pub enum HipblasLtEpilogue {
    Default = 1,
    Relu = 2,
    Bias = 4,
    ReluBias = 6,
    Gelu = 32,
    GeluBias = 36,
}

/// Common compute / data type / operation values (`hipblas-common.h`).
const HIPBLAS_OP_N: c_int = 111;
const HIPBLAS_OP_T: c_int = 112;
const HIPBLAS_R_32F: c_int = 0;
const HIPBLAS_R_16F: c_int = 2;
const HIPBLAS_COMPUTE_32F_FAST_TF32: c_int = 6;

/// Attribute IDs (`hipblasltMatmulDescAttributes_t`, `hipblasltMatmulPreferenceAttributes_t`,
/// `hipblasltMatrixLayoutAttribute_t` in `/opt/rocm/include/hipblaslt/hipblaslt.h`).
const ATTR_TRANSA: c_int = 0;
const ATTR_TRANSB: c_int = 1;
const ATTR_EPILOGUE: c_int = 2;
const ATTR_BIAS_POINTER: c_int = 3;
const ATTR_A_SCALE_POINTER: c_int = 5;
const ATTR_B_SCALE_POINTER: c_int = 6;
const ATTR_PREF_MAX_WORKSPACE_BYTES: c_int = 1;
/// Matrix-layout attributes for strided-batched matmul.
const LAYOUT_ATTR_BATCH_COUNT: c_int = 0;
const LAYOUT_ATTR_STRIDED_BATCH_OFFSET: c_int = 1;

const OP_T_LT: c_int = HIPBLAS_OP_T;
const OP_N_LT: c_int = HIPBLAS_OP_N;
const HIPBLAS_COMPUTE_32F: c_int = 2; // HIPBLAS_COMPUTE_32F (f32 accumulate)
/// hipDataType FP8 FNUZ — CDNA3 (MI300). CDNA4 adds OCP variants (28/29).
const HIP_R_8F_E4M3_FNUZ: c_int = 1000;
const HIP_R_8F_E5M2_FNUZ: c_int = 1001;
/// hipDataType FP8, OCP formats (E4M3FN / E5M2) — CDNA4 (MI355X), RDNA4.
const HIP_R_8F_E4M3: c_int = 28;
const HIP_R_8F_E5M2: c_int = 29;

/// The FP8 encoding a GPU's matrix cores take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8Cores {
    /// OCP E4M3FN / E5M2 — the encoding rlx's FP8 codes use (CDNA4: MI350X /
    /// MI355X `gfx950`; RDNA4 `gfx12xx`).
    Ocp,
    /// E4M3FNUZ / E5M2FNUZ (CDNA3: MI300A / MI300X / MI325X `gfx94x`). The
    /// same bits mean half the value, and OCP's -0 (`0x80`) is FNUZ's NaN.
    Fnuz,
}

/// The FP8 matrix-core encoding of `arch` (`gfx942`, `gfx950:sramecc+`, …),
/// `None` for a GPU without FP8 matrix cores.
pub fn fp8_cores(arch: &str) -> Option<Fp8Cores> {
    let base = arch.split(':').next().unwrap_or(arch);
    match base {
        "gfx950" => Some(Fp8Cores::Ocp),
        b if b.starts_with("gfx12") => Some(Fp8Cores::Ocp),
        "gfx940" | "gfx941" | "gfx942" => Some(Fp8Cores::Fnuz),
        _ => None,
    }
}

/// Whether `Op::ScaledMatMul` (per-tensor FP8) is scheduled as a native
/// hipBLASLt GEMM on this device: any FP8 matrix cores — OCP ones read rlx's
/// codes as they are, FNUZ ones (MI300) get them converted first
/// ([`crate::fp8_native`]). Every other GPU takes the exact software
/// decode-and-accumulate path (`ScaledMatMulDecode`).
pub fn native_fp8_gemm() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::hip::rocm_target_arch()
            .and_then(|a| fp8_cores(&a))
            .is_some()
    })
}

// ── Function-pointer signatures ──────────────────────────────────────

type FnHipblasLtCreate = unsafe extern "C" fn(*mut HipblasLtHandle) -> HipblasLtError;
type FnHipblasLtDestroy = unsafe extern "C" fn(HipblasLtHandle) -> HipblasLtError;

type FnHipblasLtMatrixLayoutCreate =
    unsafe extern "C" fn(*mut HipblasLtMatrixLayout, c_int, u64, u64, i64) -> HipblasLtError;
type FnHipblasLtMatrixLayoutSetAttribute =
    unsafe extern "C" fn(HipblasLtMatrixLayout, c_int, *const c_void, usize) -> HipblasLtError;
type FnHipblasLtMatrixLayoutDestroy = unsafe extern "C" fn(HipblasLtMatrixLayout) -> HipblasLtError;

type FnHipblasLtMatmulDescCreate =
    unsafe extern "C" fn(*mut HipblasLtMatmulDesc, c_int, c_int) -> HipblasLtError;
type FnHipblasLtMatmulDescSetAttribute =
    unsafe extern "C" fn(HipblasLtMatmulDesc, c_int, *const c_void, usize) -> HipblasLtError;
type FnHipblasLtMatmulDescDestroy = unsafe extern "C" fn(HipblasLtMatmulDesc) -> HipblasLtError;

type FnHipblasLtMatmulPrefCreate = unsafe extern "C" fn(*mut HipblasLtMatmulPref) -> HipblasLtError;
type FnHipblasLtMatmulPrefSetAttribute =
    unsafe extern "C" fn(HipblasLtMatmulPref, c_int, *const c_void, usize) -> HipblasLtError;
type FnHipblasLtMatmulPrefDestroy = unsafe extern "C" fn(HipblasLtMatmulPref) -> HipblasLtError;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HipblasLtMatmulHeuristicResult {
    pub algo: [u8; 24], // hipblasLtMatmulAlgo_t (uint8_t[16] + size_t max_workspace_bytes)
    pub workspace_size: usize,
    pub state: c_int,
    pub waves_count: f32,
    pub reserved: [c_int; 4],
}

type FnHipblasLtMatmulAlgoGetHeuristic = unsafe extern "C" fn(
    HipblasLtHandle,
    HipblasLtMatmulDesc,
    HipblasLtMatrixLayout,
    HipblasLtMatrixLayout,
    HipblasLtMatrixLayout,
    HipblasLtMatrixLayout,
    HipblasLtMatmulPref,
    c_int,
    *mut HipblasLtMatmulHeuristicResult,
    *mut c_int,
) -> HipblasLtError;

type FnHipblasLtMatmul = unsafe extern "C" fn(
    HipblasLtHandle,
    HipblasLtMatmulDesc,
    *const c_void,
    *const c_void,
    HipblasLtMatrixLayout,
    *const c_void,
    HipblasLtMatrixLayout,
    *const c_void,
    *const c_void,
    HipblasLtMatrixLayout,
    *mut c_void,
    HipblasLtMatrixLayout,
    *const u8, // algo blob
    *mut c_void,
    usize, // workspace
    HipStream,
) -> HipblasLtError;

pub struct HipblasLtRuntime {
    _lib: Library,
    pub create: FnHipblasLtCreate,
    pub destroy: FnHipblasLtDestroy,
    pub matrix_layout_create: FnHipblasLtMatrixLayoutCreate,
    pub matrix_layout_set_attr: FnHipblasLtMatrixLayoutSetAttribute,
    pub matrix_layout_destroy: FnHipblasLtMatrixLayoutDestroy,
    pub matmul_desc_create: FnHipblasLtMatmulDescCreate,
    pub matmul_desc_set_attr: FnHipblasLtMatmulDescSetAttribute,
    pub matmul_desc_destroy: FnHipblasLtMatmulDescDestroy,
    pub pref_create: FnHipblasLtMatmulPrefCreate,
    pub pref_set_attr: FnHipblasLtMatmulPrefSetAttribute,
    pub pref_destroy: FnHipblasLtMatmulPrefDestroy,
    pub algo_get_heuristic: FnHipblasLtMatmulAlgoGetHeuristic,
    pub matmul: FnHipblasLtMatmul,
}

unsafe impl Send for HipblasLtRuntime {}
unsafe impl Sync for HipblasLtRuntime {}

impl HipblasLtRuntime {
    pub fn load() -> Option<Arc<Self>> {
        unsafe {
            let lib = Library::new("libhipblaslt.so")
                .or_else(|_| Library::new("libhipblaslt.so.1"))
                .or_else(|_| Library::new("libhipblaslt.so.0"))
                .ok()?;
            macro_rules! sym {
                ($name:literal, $ty:ty) => {{
                    let s: libloading::Symbol<$ty> = lib.get($name).ok()?;
                    *s.into_raw()
                }};
            }
            let rt = HipblasLtRuntime {
                create: sym!(b"hipblasLtCreate", FnHipblasLtCreate),
                destroy: sym!(b"hipblasLtDestroy", FnHipblasLtDestroy),
                matrix_layout_create: sym!(
                    b"hipblasLtMatrixLayoutCreate",
                    FnHipblasLtMatrixLayoutCreate
                ),
                matrix_layout_set_attr: sym!(
                    b"hipblasLtMatrixLayoutSetAttribute",
                    FnHipblasLtMatrixLayoutSetAttribute
                ),
                matrix_layout_destroy: sym!(
                    b"hipblasLtMatrixLayoutDestroy",
                    FnHipblasLtMatrixLayoutDestroy
                ),
                matmul_desc_create: sym!(b"hipblasLtMatmulDescCreate", FnHipblasLtMatmulDescCreate),
                matmul_desc_set_attr: sym!(
                    b"hipblasLtMatmulDescSetAttribute",
                    FnHipblasLtMatmulDescSetAttribute
                ),
                matmul_desc_destroy: sym!(
                    b"hipblasLtMatmulDescDestroy",
                    FnHipblasLtMatmulDescDestroy
                ),
                pref_create: sym!(
                    b"hipblasLtMatmulPreferenceCreate",
                    FnHipblasLtMatmulPrefCreate
                ),
                pref_set_attr: sym!(
                    b"hipblasLtMatmulPreferenceSetAttribute",
                    FnHipblasLtMatmulPrefSetAttribute
                ),
                pref_destroy: sym!(
                    b"hipblasLtMatmulPreferenceDestroy",
                    FnHipblasLtMatmulPrefDestroy
                ),
                algo_get_heuristic: sym!(
                    b"hipblasLtMatmulAlgoGetHeuristic",
                    FnHipblasLtMatmulAlgoGetHeuristic
                ),
                matmul: sym!(b"hipblasLtMatmul", FnHipblasLtMatmul),
                _lib: lib,
            };
            Some(Arc::new(rt))
        }
    }
}

pub struct HipblasLtContext {
    pub runtime: Arc<HipblasLtRuntime>,
    pub handle: HipblasLtHandle,
}

unsafe impl Send for HipblasLtContext {}
unsafe impl Sync for HipblasLtContext {}

impl HipblasLtContext {
    pub fn new(runtime: &Arc<HipblasLtRuntime>) -> Option<Self> {
        unsafe {
            let mut handle: HipblasLtHandle = ptr::null_mut();
            (runtime.create)(&mut handle).ok().ok()?;
            Some(Self {
                runtime: runtime.clone(),
                handle,
            })
        }
    }
}

impl Drop for HipblasLtContext {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.runtime.destroy)(self.handle);
            }
        }
    }
}

/// Map activation id (rlx-cuda's `act_id` table) to a hipBLASLt
/// epilogue. Returns `None` for activations hipBLASLt doesn't fuse.
pub fn epilogue_for(act_id: u32, has_bias: bool) -> Option<HipblasLtEpilogue> {
    match (act_id, has_bias) {
        (0xFFFFu32, true) => Some(HipblasLtEpilogue::Bias),
        (0xFFFFu32, false) => Some(HipblasLtEpilogue::Default),
        (0, true) => Some(HipblasLtEpilogue::ReluBias),
        (0, false) => Some(HipblasLtEpilogue::Relu),
        (9 | 11, true) => Some(HipblasLtEpilogue::GeluBias),
        (9 | 11, false) => Some(HipblasLtEpilogue::Gelu),
        _ => None,
    }
}

/// True iff hipBLASLt natively fuses this activation (relu / gelu /
/// identity). Other activations need the matmul_epilogue kernel.
pub fn act_supported(act_id: u32) -> bool {
    matches!(act_id, 0xFFFFu32 | 0 | 9 | 11)
}

/// Single fused matmul + bias + relu/gelu launch via hipBLASLt.
/// Returns `Err` on any setup or runtime failure so the caller can
/// fall through to plain hipBLAS sgemm + epilogue kernel.
///
/// # Safety
///
/// `arena_dev_ptr`, `workspace_dev_ptr`, and the offsets into them
/// (`a_off_f32`, `b_off_f32`, `c_off_f32`, `bias_off_f32`) must point
/// to valid HIP device memory of the right shape and lifetime. `lt`
/// must be a live `HipblasLtContext`, and `stream` non-null and
/// bound to the same HIP context as `lt.handle`. Caller is
/// responsible for ensuring the workspace size doesn't lie about
/// the buffer's actual byte length.
#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_fused(
    lt: &HipblasLtContext,
    workspace_dev_ptr: u64,
    workspace_size: usize,
    arena_dev_ptr: u64,
    m: u32,
    k: u32,
    n: u32,
    a_off_f32: u32,
    b_off_f32: u32,
    c_off_f32: u32,
    has_bias: bool,
    bias_off_f32: u32,
    epilogue: HipblasLtEpilogue,
    batch: u32,
    a_batch_stride: u32,
    b_batch_stride: u32,
    c_batch_stride: u32,
    stream: HipStream,
) -> Result<(), HipblasLtError> {
    use core::mem;

    let rt = &lt.runtime;

    // A↔B swap so the column-major view computes our row-major matmul.
    let a_ptr = (arena_dev_ptr + (b_off_f32 as u64) * 4) as *const c_void;
    let b_ptr = (arena_dev_ptr + (a_off_f32 as u64) * 4) as *const c_void;
    let c_ptr = (arena_dev_ptr + (c_off_f32 as u64) * 4) as *const c_void;
    let d_ptr = c_ptr as *mut c_void;

    unsafe {
        let mut a_layout: HipblasLtMatrixLayout = ptr::null_mut();
        let mut b_layout: HipblasLtMatrixLayout = ptr::null_mut();
        let mut c_layout: HipblasLtMatrixLayout = ptr::null_mut();
        let mut desc: HipblasLtMatmulDesc = ptr::null_mut();
        let mut pref: HipblasLtMatmulPref = ptr::null_mut();

        (rt.matrix_layout_create)(&mut a_layout, HIPBLAS_R_32F, n as u64, k as u64, n as i64)
            .ok()?;
        (rt.matrix_layout_create)(&mut b_layout, HIPBLAS_R_32F, k as u64, m as u64, k as i64)
            .ok()?;
        (rt.matrix_layout_create)(&mut c_layout, HIPBLAS_R_32F, n as u64, m as u64, n as i64)
            .ok()?;
        (rt.matmul_desc_create)(&mut desc, HIPBLAS_COMPUTE_32F_FAST_TF32, HIPBLAS_R_32F).ok()?;

        // Strided-batch: set BATCH_COUNT + STRIDED_BATCH_OFFSET on
        // every layout. Same A↔B swap as the inner shape — the
        // strides we pass for A_lt are our B-side strides and vice
        // versa.
        if batch > 1 {
            let bc = batch as c_int;
            for &layout in &[a_layout, b_layout, c_layout] {
                (rt.matrix_layout_set_attr)(
                    layout,
                    LAYOUT_ATTR_BATCH_COUNT,
                    &bc as *const _ as *const _,
                    mem::size_of::<c_int>(),
                )
                .ok()?;
            }
            let stride_a_lt = b_batch_stride as i64;
            let stride_b_lt = a_batch_stride as i64;
            let stride_c_lt = c_batch_stride as i64;
            (rt.matrix_layout_set_attr)(
                a_layout,
                LAYOUT_ATTR_STRIDED_BATCH_OFFSET,
                &stride_a_lt as *const _ as *const _,
                mem::size_of::<i64>(),
            )
            .ok()?;
            (rt.matrix_layout_set_attr)(
                b_layout,
                LAYOUT_ATTR_STRIDED_BATCH_OFFSET,
                &stride_b_lt as *const _ as *const _,
                mem::size_of::<i64>(),
            )
            .ok()?;
            (rt.matrix_layout_set_attr)(
                c_layout,
                LAYOUT_ATTR_STRIDED_BATCH_OFFSET,
                &stride_c_lt as *const _ as *const _,
                mem::size_of::<i64>(),
            )
            .ok()?;
        }

        (rt.matmul_desc_set_attr)(
            desc,
            ATTR_EPILOGUE,
            &epilogue as *const _ as *const _,
            mem::size_of::<HipblasLtEpilogue>(),
        )
        .ok()?;
        if has_bias {
            let bias_dev = arena_dev_ptr + (bias_off_f32 as u64) * 4;
            (rt.matmul_desc_set_attr)(
                desc,
                ATTR_BIAS_POINTER,
                &bias_dev as *const _ as *const _,
                mem::size_of::<u64>(),
            )
            .ok()?;
        }

        (rt.pref_create)(&mut pref).ok()?;
        (rt.pref_set_attr)(
            pref,
            ATTR_PREF_MAX_WORKSPACE_BYTES,
            &workspace_size as *const _ as *const _,
            mem::size_of::<usize>(),
        )
        .ok()?;

        let mut heuristic = mem::MaybeUninit::<HipblasLtMatmulHeuristicResult>::uninit();
        let mut returned: c_int = 0;
        (rt.algo_get_heuristic)(
            lt.handle,
            desc,
            a_layout,
            b_layout,
            c_layout,
            c_layout,
            pref,
            1,
            heuristic.as_mut_ptr(),
            &mut returned,
        )
        .ok()?;
        if returned == 0 {
            let _ = (rt.pref_destroy)(pref);
            let _ = (rt.matmul_desc_destroy)(desc);
            let _ = (rt.matrix_layout_destroy)(c_layout);
            let _ = (rt.matrix_layout_destroy)(b_layout);
            let _ = (rt.matrix_layout_destroy)(a_layout);
            return Err(HipblasLtError(-1));
        }
        let heuristic = heuristic.assume_init();

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let workspace_ptr = workspace_dev_ptr as *mut c_void;
        let result = (rt.matmul)(
            lt.handle,
            desc,
            &alpha as *const _ as *const c_void,
            a_ptr,
            a_layout,
            b_ptr,
            b_layout,
            &beta as *const _ as *const c_void,
            c_ptr,
            c_layout,
            d_ptr,
            c_layout,
            heuristic.algo.as_ptr(),
            workspace_ptr,
            workspace_size,
            stream,
        );

        let _ = (rt.pref_destroy)(pref);
        let _ = (rt.matmul_desc_destroy)(desc);
        let _ = (rt.matrix_layout_destroy)(c_layout);
        let _ = (rt.matrix_layout_destroy)(b_layout);
        let _ = (rt.matrix_layout_destroy)(a_layout);

        result.ok()
    }
}

/// Native **FP8 (FNUZ) tensor-core GEMM** via hipBLASLt — CDNA3 (MI300). Mirror
/// of the CUDA `cublaslt_matmul_fp8` path: TN layout `D[m,n] = (lhs[m,k] ·
/// rhs[n,k]ᵀ) · lhs_scale · rhs_scale`, both operands FP8 codes, per-tensor f32
/// scale pointers, f32 accumulation. Offsets are BYTES (codes are 1 byte;
/// scales/out/bias f32). cuBLASLt mapping: A = rhs (col-major `[k,n]`, op T),
/// B = lhs (col-major `[k,m]`, op N), D col-major `[n,m]`; A_SCALE = rhs_scale.
///
/// NOTE: the fp8 datatype + compute-type + scale/transpose attribute constants
/// are best-effort and **must be verified on the MI300** (see the const block).
#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_fused_fp8(
    lt: &HipblasLtContext,
    workspace_dev_ptr: u64,
    workspace_size: usize,
    arena_dev_ptr: u64,
    m: u32,
    k: u32,
    n: u32,
    lhs_byte_off: u64,
    rhs_byte_off: u64,
    lhs_scale_byte_off: u64,
    rhs_scale_byte_off: u64,
    out_byte_off: u64,
    has_bias: bool,
    bias_byte_off: u64,
    lhs_e5m2: bool,
    rhs_e5m2: bool,
    stream: HipStream,
) -> Result<(), HipblasLtError> {
    use core::mem;
    let rt = &lt.runtime;
    // the codes are OCP; only OCP matrix cores reach here (`native_fp8_gemm`)
    let fnuz = crate::hip::rocm_target_arch()
        .and_then(|a| fp8_cores(&a))
        .is_some_and(|c| c == Fp8Cores::Fnuz);
    let fp8 = |e5m2: bool| match (fnuz, e5m2) {
        (false, false) => HIP_R_8F_E4M3,
        (false, true) => HIP_R_8F_E5M2,
        (true, false) => HIP_R_8F_E4M3_FNUZ,
        (true, true) => HIP_R_8F_E5M2_FNUZ,
    };
    let a_dt = fp8(rhs_e5m2); // A = rhs
    let b_dt = fp8(lhs_e5m2); // B = lhs

    let a_ptr = (arena_dev_ptr + rhs_byte_off) as *const c_void;
    let b_ptr = (arena_dev_ptr + lhs_byte_off) as *const c_void;
    let c_ptr = (arena_dev_ptr + out_byte_off) as *const c_void;
    let d_ptr = c_ptr as *mut c_void;

    unsafe {
        let mut a_layout: HipblasLtMatrixLayout = ptr::null_mut();
        let mut b_layout: HipblasLtMatrixLayout = ptr::null_mut();
        let mut cd_layout: HipblasLtMatrixLayout = ptr::null_mut();
        let mut desc: HipblasLtMatmulDesc = ptr::null_mut();
        let mut pref: HipblasLtMatmulPref = ptr::null_mut();

        (rt.matrix_layout_create)(&mut a_layout, a_dt, k as u64, n as u64, k as i64).ok()?;
        (rt.matrix_layout_create)(&mut b_layout, b_dt, k as u64, m as u64, k as i64).ok()?;
        (rt.matrix_layout_create)(&mut cd_layout, HIPBLAS_R_32F, n as u64, m as u64, n as i64)
            .ok()?;
        (rt.matmul_desc_create)(&mut desc, HIPBLAS_COMPUTE_32F, HIPBLAS_R_32F).ok()?;

        // FP8 requires transa = T, transb = N.
        (rt.matmul_desc_set_attr)(
            desc,
            ATTR_TRANSA,
            &OP_T_LT as *const _ as *const _,
            mem::size_of::<c_int>(),
        )
        .ok()?;
        (rt.matmul_desc_set_attr)(
            desc,
            ATTR_TRANSB,
            &OP_N_LT as *const _ as *const _,
            mem::size_of::<c_int>(),
        )
        .ok()?;

        // Per-tensor dequant scales: D = a_scale · b_scale · (A·B).
        let a_scale = arena_dev_ptr + rhs_scale_byte_off;
        let b_scale = arena_dev_ptr + lhs_scale_byte_off;
        (rt.matmul_desc_set_attr)(
            desc,
            ATTR_A_SCALE_POINTER,
            &a_scale as *const _ as *const _,
            mem::size_of::<u64>(),
        )
        .ok()?;
        (rt.matmul_desc_set_attr)(
            desc,
            ATTR_B_SCALE_POINTER,
            &b_scale as *const _ as *const _,
            mem::size_of::<u64>(),
        )
        .ok()?;

        if has_bias {
            let epi = HipblasLtEpilogue::Bias;
            (rt.matmul_desc_set_attr)(
                desc,
                ATTR_EPILOGUE,
                &epi as *const _ as *const _,
                mem::size_of::<HipblasLtEpilogue>(),
            )
            .ok()?;
            let bias_dev = arena_dev_ptr + bias_byte_off;
            (rt.matmul_desc_set_attr)(
                desc,
                ATTR_BIAS_POINTER,
                &bias_dev as *const _ as *const _,
                mem::size_of::<u64>(),
            )
            .ok()?;
        }

        (rt.pref_create)(&mut pref).ok()?;
        (rt.pref_set_attr)(
            pref,
            ATTR_PREF_MAX_WORKSPACE_BYTES,
            &workspace_size as *const _ as *const _,
            mem::size_of::<usize>(),
        )
        .ok()?;

        let mut heuristic = mem::MaybeUninit::<HipblasLtMatmulHeuristicResult>::uninit();
        let mut returned: c_int = 0;
        (rt.algo_get_heuristic)(
            lt.handle,
            desc,
            a_layout,
            b_layout,
            cd_layout,
            cd_layout,
            pref,
            1,
            heuristic.as_mut_ptr(),
            &mut returned,
        )
        .ok()?;
        if returned == 0 {
            let _ = (rt.pref_destroy)(pref);
            let _ = (rt.matmul_desc_destroy)(desc);
            let _ = (rt.matrix_layout_destroy)(cd_layout);
            let _ = (rt.matrix_layout_destroy)(b_layout);
            let _ = (rt.matrix_layout_destroy)(a_layout);
            return Err(HipblasLtError(-1));
        }
        let heuristic = heuristic.assume_init();

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let workspace_ptr = workspace_dev_ptr as *mut c_void;
        let result = (rt.matmul)(
            lt.handle,
            desc,
            &alpha as *const _ as *const c_void,
            a_ptr,
            a_layout,
            b_ptr,
            b_layout,
            &beta as *const _ as *const c_void,
            c_ptr,
            cd_layout,
            d_ptr,
            cd_layout,
            heuristic.algo.as_ptr(),
            workspace_ptr,
            workspace_size,
            stream,
        );

        let _ = (rt.pref_destroy)(pref);
        let _ = (rt.matmul_desc_destroy)(desc);
        let _ = (rt.matrix_layout_destroy)(cd_layout);
        let _ = (rt.matrix_layout_destroy)(b_layout);
        let _ = (rt.matrix_layout_destroy)(a_layout);

        result.ok()
    }
}

// ── Cached FP16 weight + top-32 heuristic cache for Q8->FP16 & w2 GEMM ────

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct LtPlanKey {
    trans_a: bool,
    m: u64,
    k: u64,
    n: u64,
    c_f16: bool,
}

#[derive(Clone, Copy)]
struct LtCachedPlan {
    op_desc: HipblasLtMatmulDesc,
    a_desc: HipblasLtMatrixLayout,
    b_desc: HipblasLtMatrixLayout,
    c_desc: HipblasLtMatrixLayout,
    algo: [u8; 24],
}

unsafe impl Send for LtCachedPlan {}
unsafe impl Sync for LtCachedPlan {}

struct LtStateInner {
    w_f16_cache: std::collections::HashMap<(u64, u64, u64), HipBuffer<u16>>,
    plans: std::collections::HashMap<LtPlanKey, Option<LtCachedPlan>>,
    ws: Option<HipBuffer<u8>>,
    lt_rt: Option<Arc<HipblasLtRuntime>>,
}

impl LtStateInner {
    fn clear_plans(&mut self) {
        if let Some(rt) = &self.lt_rt {
            for plan in self.plans.values().flatten() {
                unsafe {
                    let _ = (rt.matrix_layout_destroy)(plan.c_desc);
                    let _ = (rt.matrix_layout_destroy)(plan.b_desc);
                    let _ = (rt.matrix_layout_destroy)(plan.a_desc);
                    let _ = (rt.matmul_desc_destroy)(plan.op_desc);
                }
            }
        }
        self.plans.clear();
    }
}

impl Drop for LtStateInner {
    fn drop(&mut self) {
        let _device = crate::device::device_lock();
        self.clear_plans();
        self.w_f16_cache.clear();
        self.ws.take();
    }
}

/// Per-executable cache of converted FP16 weights and benchmark-tuned
/// hipBLASLt plans for `Q8_0 -> FP16` and `w2` (`F16 x F32->F16`).
pub struct LtGemmCache {
    inner: std::sync::Mutex<LtStateInner>,
}

impl Default for LtGemmCache {
    fn default() -> Self {
        Self::new()
    }
}

impl LtGemmCache {
    const WS_BYTES: usize = 32 * 1024 * 1024;

    pub fn new() -> Self {
        Self {
            inner: std::sync::Mutex::new(LtStateInner {
                w_f16_cache: std::collections::HashMap::new(),
                plans: std::collections::HashMap::new(),
                ws: None,
                lt_rt: None,
            }),
        }
    }

    pub fn clear(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.clear_plans();
        g.w_f16_cache.clear();
    }

    /// Invalidate cached FP16 weights overlapping `[lo, lo + len)`.
    pub fn invalidate_range(&self, lo: u64, len: u64) {
        let hi = lo.saturating_add(len);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.w_f16_cache
            .retain(|&(ptr, _, _), _| ptr < lo || ptr >= hi);
    }

    fn is_capturing(ctx: &crate::device::RocmContext, stream: HipStream) -> bool {
        let Some(f) = ctx.runtime.hip_stream_is_capturing else {
            return false;
        };
        let mut status: c_int = 0;
        unsafe { f(stream, &mut status).ok().is_err() || status != 0 }
    }

    unsafe fn ensure_ws(
        st: &mut LtStateInner,
        ctx: &crate::device::RocmContext,
        lt: &HipblasLtContext,
    ) -> Option<(u64, usize)> {
        if st.lt_rt.is_none() {
            st.lt_rt = Some(lt.runtime.clone());
        }
        if st.ws.is_none() {
            let _device = crate::device::device_lock();
            st.ws = HipBuffer::<u8>::alloc_uninit(&ctx.runtime, Self::WS_BYTES).ok();
        }
        st.ws.as_ref().map(|b| (b.ptr, b.len))
    }

    unsafe fn get_or_convert_q8_weight(
        &self,
        ctx: &Arc<crate::device::RocmContext>,
        stream: HipStream,
        dequant_k: &crate::hip::HipKernel,
        w_q8_ptr: u64,
        n: u64,
        k: u64,
    ) -> Option<u64> {
        let key = (w_q8_ptr, n, k);
        {
            let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(buf) = g.w_f16_cache.get(&key) {
                return Some(buf.ptr);
            }
        }
        if Self::is_capturing(ctx, stream) {
            return None;
        }
        let n_elems = n.checked_mul(k)? as usize;
        let _device = crate::device::device_lock();
        let buf = HipBuffer::<u16>::alloc_uninit(&ctx.runtime, n_elems).ok()?;
        let mut w_ptr = w_q8_ptr;
        let mut out_ptr = buf.ptr;
        let mut n_arg = n;
        let mut k_arg = k;
        let mut params: [*mut c_void; 4] = [
            &mut w_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
            &mut k_arg as *mut _ as *mut c_void,
        ];
        let grid = (n.div_ceil(32) as u32, (k / 64).max(1) as u32, 1);
        unsafe {
            dequant_k
                .launch_checked(stream, grid, (256, 1, 1), 0, &mut params)
                .ok()?;
        }
        let ptr = buf.ptr;
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.w_f16_cache.entry(key).or_insert(buf);
        Some(g.w_f16_cache[&key].ptr.max(ptr))
    }

    unsafe fn get_or_convert_w2_weight(
        &self,
        ctx: &Arc<crate::device::RocmContext>,
        stream: HipStream,
        f32_to_f16_k: &crate::hip::HipKernel,
        b_f32_ptr: u64,
        k: u64,
        n: u64,
    ) -> Option<u64> {
        let key = (b_f32_ptr, k, n);
        {
            let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(buf) = g.w_f16_cache.get(&key) {
                return Some(buf.ptr);
            }
        }
        if Self::is_capturing(ctx, stream) {
            return None;
        }
        let n_elems = k.checked_mul(n)? as usize;
        let _device = crate::device::device_lock();
        let buf = HipBuffer::<u16>::alloc_uninit(&ctx.runtime, n_elems).ok()?;
        let mut src_ptr = b_f32_ptr;
        let mut dst_ptr = buf.ptr;
        let mut total = n_elems;
        let mut params: [*mut c_void; 3] = [
            &mut src_ptr as *mut _ as *mut c_void,
            &mut dst_ptr as *mut _ as *mut c_void,
            &mut total as *mut _ as *mut c_void,
        ];
        let grid = (n_elems.div_ceil(256) as u32, 1, 1);
        unsafe {
            f32_to_f16_k
                .launch_checked(stream, grid, (256, 1, 1), 0, &mut params)
                .ok()?;
        }
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.w_f16_cache.entry(key).or_insert(buf);
        Some(g.w_f16_cache[&key].ptr)
    }

    unsafe fn get_or_tune_plan(
        &self,
        ctx: &crate::device::RocmContext,
        lt: &HipblasLtContext,
        stream: HipStream,
        key: LtPlanKey,
        a_lt_ptr: *const c_void,
        b_lt_ptr: *const c_void,
        c_lt_ptr: *mut c_void,
    ) -> Option<(LtCachedPlan, u64, usize)> {
        let (ws_ptr, ws_sz) = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let (ws_ptr, ws_sz) = unsafe { Self::ensure_ws(&mut g, ctx, lt)? };
            if let Some(entry) = g.plans.get(&key) {
                return entry.map(|p| (p, ws_ptr, ws_sz));
            }
            (ws_ptr, ws_sz)
        };
        if Self::is_capturing(ctx, stream) {
            return None;
        }
        let _device = crate::device::device_lock();
        let rt = &lt.runtime;
        let dt_c = if key.c_f16 {
            HIPBLAS_R_16F
        } else {
            HIPBLAS_R_32F
        };
        let (a_rows, a_cols, a_ld) = if key.trans_a {
            (key.k, key.n, key.k as i64)
        } else {
            (key.n, key.k, key.n as i64)
        };
        let op_a = if key.trans_a {
            HIPBLAS_OP_T
        } else {
            HIPBLAS_OP_N
        };
        let op_b = HIPBLAS_OP_N;

        let mut op_desc: HipblasLtMatmulDesc = ptr::null_mut();
        let mut a_desc: HipblasLtMatrixLayout = ptr::null_mut();
        let mut b_desc: HipblasLtMatrixLayout = ptr::null_mut();
        let mut c_desc: HipblasLtMatrixLayout = ptr::null_mut();
        let mut pref: HipblasLtMatmulPref = ptr::null_mut();

        let tuned = unsafe {
            let setup_ok =
                (rt.matmul_desc_create)(&mut op_desc, HIPBLAS_COMPUTE_32F, HIPBLAS_R_32F)
                    .ok()
                    .is_ok()
                    && (rt.matmul_desc_set_attr)(
                        op_desc,
                        ATTR_TRANSA,
                        &op_a as *const _ as *const c_void,
                        std::mem::size_of::<c_int>(),
                    )
                    .ok()
                    .is_ok()
                    && (rt.matmul_desc_set_attr)(
                        op_desc,
                        ATTR_TRANSB,
                        &op_b as *const _ as *const c_void,
                        std::mem::size_of::<c_int>(),
                    )
                    .ok()
                    .is_ok()
                    && (rt.matrix_layout_create)(&mut a_desc, HIPBLAS_R_16F, a_rows, a_cols, a_ld)
                        .ok()
                        .is_ok()
                    && (rt.matrix_layout_create)(
                        &mut b_desc,
                        HIPBLAS_R_16F,
                        key.k,
                        key.m,
                        key.k as i64,
                    )
                    .ok()
                    .is_ok()
                    && (rt.matrix_layout_create)(&mut c_desc, dt_c, key.n, key.m, key.n as i64)
                        .ok()
                        .is_ok()
                    && (rt.pref_create)(&mut pref).ok().is_ok()
                    && (rt.pref_set_attr)(
                        pref,
                        ATTR_PREF_MAX_WORKSPACE_BYTES,
                        &ws_sz as *const _ as *const c_void,
                        std::mem::size_of::<usize>(),
                    )
                    .ok()
                    .is_ok();

            let mut chosen: Option<LtCachedPlan> = None;
            if setup_ok {
                let mut res =
                    [std::mem::MaybeUninit::<HipblasLtMatmulHeuristicResult>::zeroed(); 32];
                let mut nres: c_int = 0;
                if (rt.algo_get_heuristic)(
                    lt.handle,
                    op_desc,
                    a_desc,
                    b_desc,
                    c_desc,
                    c_desc,
                    pref,
                    32,
                    res.as_mut_ptr() as *mut HipblasLtMatmulHeuristicResult,
                    &mut nres,
                )
                .ok()
                .is_ok()
                    && nres > 0
                {
                    let (mut e0, mut e1) = (ptr::null_mut(), ptr::null_mut());
                    if (ctx.runtime.hip_event_create)(&mut e0, 0).ok().is_ok()
                        && (ctx.runtime.hip_event_create)(&mut e1, 0).ok().is_ok()
                    {
                        let (alpha, beta) = (1.0f32, 0.0f32);
                        let mut best_ms = f32::INFINITY;
                        let mut best_algo: Option<[u8; 24]> = None;
                        for cand in res.iter().take(nres as usize) {
                            let r = cand.assume_init();
                            if r.state != 0 {
                                continue;
                            }
                            let mut ok = true;
                            for _ in 0..2 {
                                if (rt.matmul)(
                                    lt.handle,
                                    op_desc,
                                    &alpha as *const _ as *const c_void,
                                    a_lt_ptr,
                                    a_desc,
                                    b_lt_ptr,
                                    b_desc,
                                    &beta as *const _ as *const c_void,
                                    c_lt_ptr,
                                    c_desc,
                                    c_lt_ptr,
                                    c_desc,
                                    r.algo.as_ptr(),
                                    ws_ptr as *mut c_void,
                                    ws_sz,
                                    stream,
                                )
                                .ok()
                                .is_err()
                                {
                                    ok = false;
                                    break;
                                }
                            }
                            if !ok || (ctx.runtime.hip_stream_sync)(stream).ok().is_err() {
                                continue;
                            }
                            if let (Some(ev_sync), Some(ev_elapsed)) =
                                (ctx.runtime.hip_event_sync, ctx.runtime.hip_event_elapsed)
                            {
                                if (ctx.runtime.hip_event_record)(e0, stream).ok().is_err() {
                                    continue;
                                }
                                for _ in 0..4 {
                                    let _ = (rt.matmul)(
                                        lt.handle,
                                        op_desc,
                                        &alpha as *const _ as *const c_void,
                                        a_lt_ptr,
                                        a_desc,
                                        b_lt_ptr,
                                        b_desc,
                                        &beta as *const _ as *const c_void,
                                        c_lt_ptr,
                                        c_desc,
                                        c_lt_ptr,
                                        c_desc,
                                        r.algo.as_ptr(),
                                        ws_ptr as *mut c_void,
                                        ws_sz,
                                        stream,
                                    );
                                }
                                if (ctx.runtime.hip_event_record)(e1, stream).ok().is_err()
                                    || ev_sync(e1).ok().is_err()
                                {
                                    continue;
                                }
                                let mut ms = f32::INFINITY;
                                if ev_elapsed(&mut ms, e0, e1).ok().is_ok() && ms < best_ms {
                                    best_ms = ms;
                                    best_algo = Some(r.algo);
                                }
                            } else {
                                best_algo = Some(r.algo);
                                break;
                            }
                        }
                        if let Some(algo) = best_algo {
                            chosen = Some(LtCachedPlan {
                                op_desc,
                                a_desc,
                                b_desc,
                                c_desc,
                                algo,
                            });
                        }
                    }
                    if !e0.is_null() {
                        let _ = (ctx.runtime.hip_event_destroy)(e0);
                    }
                    if !e1.is_null() {
                        let _ = (ctx.runtime.hip_event_destroy)(e1);
                    }
                }
            }
            if !pref.is_null() {
                let _ = (rt.pref_destroy)(pref);
            }
            if chosen.is_none() {
                if !c_desc.is_null() {
                    let _ = (rt.matrix_layout_destroy)(c_desc);
                }
                if !b_desc.is_null() {
                    let _ = (rt.matrix_layout_destroy)(b_desc);
                }
                if !a_desc.is_null() {
                    let _ = (rt.matrix_layout_destroy)(a_desc);
                }
                if !op_desc.is_null() {
                    let _ = (rt.matmul_desc_destroy)(op_desc);
                }
            }
            chosen
        };

        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.plans.insert(key, tuned);
        tuned.map(|p| (p, ws_ptr, ws_sz))
    }

    pub unsafe fn prewarm_q8_f16(
        &self,
        ctx: &Arc<crate::device::RocmContext>,
        lt: Option<&HipblasLtContext>,
        stream: HipStream,
        dequant_k: &crate::hip::HipKernel,
        w_q8_ptr: u64,
        a_f16_ptr: u64,
        c_ptr: u64,
        n: u64,
        k: u64,
        rows: u64,
        out_f16: bool,
    ) {
        let Some(fp16_w) =
            (unsafe { self.get_or_convert_q8_weight(ctx, stream, dequant_k, w_q8_ptr, n, k) })
        else {
            return;
        };
        if let Some(lt) = lt {
            let key = LtPlanKey {
                trans_a: true,
                m: rows,
                k,
                n,
                c_f16: out_f16,
            };
            let _ = unsafe {
                self.get_or_tune_plan(
                    ctx,
                    lt,
                    stream,
                    key,
                    fp16_w as *const c_void,
                    a_f16_ptr as *const c_void,
                    c_ptr as *mut c_void,
                )
            };
        }
    }

    pub unsafe fn prewarm_w2_f16(
        &self,
        ctx: &Arc<crate::device::RocmContext>,
        lt: Option<&HipblasLtContext>,
        stream: HipStream,
        f32_to_f16_k: &crate::hip::HipKernel,
        a_f16_ptr: u64,
        b_f32_ptr: u64,
        c_f32_ptr: u64,
        m: u64,
        k: u64,
        n: u64,
    ) {
        let Some(fp16_b) =
            (unsafe { self.get_or_convert_w2_weight(ctx, stream, f32_to_f16_k, b_f32_ptr, k, n) })
        else {
            return;
        };
        if let Some(lt) = lt {
            let key = LtPlanKey {
                trans_a: false,
                m,
                k,
                n,
                c_f16: false,
            };
            let _ = unsafe {
                self.get_or_tune_plan(
                    ctx,
                    lt,
                    stream,
                    key,
                    fp16_b as *const c_void,
                    a_f16_ptr as *const c_void,
                    c_f32_ptr as *mut c_void,
                )
            };
        }
    }

    unsafe fn run_lt_plan(
        &self,
        ctx: &crate::device::RocmContext,
        lt: &HipblasLtContext,
        stream: HipStream,
        key: LtPlanKey,
        a_lt_ptr: *const c_void,
        b_lt_ptr: *const c_void,
        c_lt_ptr: *mut c_void,
    ) -> bool {
        let Some((plan, ws_ptr, ws_sz)) =
            (unsafe { self.get_or_tune_plan(ctx, lt, stream, key, a_lt_ptr, b_lt_ptr, c_lt_ptr) })
        else {
            return false;
        };
        let (alpha, beta) = (1.0f32, 0.0f32);
        unsafe {
            (lt.runtime.matmul)(
                lt.handle,
                plan.op_desc,
                &alpha as *const _ as *const c_void,
                a_lt_ptr,
                plan.a_desc,
                b_lt_ptr,
                plan.b_desc,
                &beta as *const _ as *const c_void,
                c_lt_ptr as *const c_void,
                plan.c_desc,
                c_lt_ptr,
                plan.c_desc,
                plan.algo.as_ptr(),
                ws_ptr as *mut c_void,
                ws_sz,
                stream,
            )
            .ok()
            .is_ok()
        }
    }

    pub unsafe fn try_q8_matmul(
        &self,
        ctx: &Arc<crate::device::RocmContext>,
        lt: Option<&HipblasLtContext>,
        blas: Option<&Arc<std::sync::Mutex<crate::hipblas::HipblasContext>>>,
        stream: HipStream,
        dequant_k: &crate::hip::HipKernel,
        w_q8_ptr: u64,
        a_f16_ptr: u64,
        c_ptr: u64,
        n: u64,
        k: u64,
        rows: u64,
        out_f16: bool,
    ) -> bool {
        let Some(fp16_w) =
            (unsafe { self.get_or_convert_q8_weight(ctx, stream, dequant_k, w_q8_ptr, n, k) })
        else {
            return false;
        };
        if let Some(lt) = lt
            && unsafe {
                self.run_lt_plan(
                    ctx,
                    lt,
                    stream,
                    LtPlanKey {
                        trans_a: true,
                        m: rows,
                        k,
                        n,
                        c_f16: out_f16,
                    },
                    fp16_w as *const c_void,
                    a_f16_ptr as *const c_void,
                    c_ptr as *mut c_void,
                )
            }
        {
            return true;
        }
        if let Some(blas_arc) = blas
            && let Ok(b) = blas_arc.lock()
        {
            let f = b.runtime.gemm_ex;
            unsafe {
                let _ = b.set_stream(stream);
            }
            let (alpha, beta) = (1.0f32, 0.0f32);
            let dt_out = if out_f16 {
                crate::hipblas::HipblasDatatype::R16F
            } else {
                crate::hipblas::HipblasDatatype::R32F
            };
            let rc = unsafe {
                f(
                    b.handle,
                    crate::hipblas::HipblasOperation::T,
                    crate::hipblas::HipblasOperation::N,
                    n as c_int,
                    rows as c_int,
                    k as c_int,
                    &alpha as *const _ as *const c_void,
                    fp16_w as *const c_void,
                    crate::hipblas::HipblasDatatype::R16F,
                    k as c_int,
                    a_f16_ptr as *const c_void,
                    crate::hipblas::HipblasDatatype::R16F,
                    k as c_int,
                    &beta as *const _ as *const c_void,
                    c_ptr as *mut c_void,
                    dt_out,
                    n as c_int,
                    crate::hipblas::HipblasComputeType::F32,
                    crate::hipblas::hipblas_gemm_default(),
                )
            };
            return rc.ok().is_ok();
        }
        false
    }

    pub unsafe fn try_w2_matmul(
        &self,
        ctx: &Arc<crate::device::RocmContext>,
        lt: Option<&HipblasLtContext>,
        stream: HipStream,
        f32_to_f16_k: &crate::hip::HipKernel,
        a_f16_ptr: u64,
        b_f32_ptr: u64,
        c_f32_ptr: u64,
        m: u64,
        k: u64,
        n: u64,
    ) -> bool {
        let Some(lt) = lt else {
            return false;
        };
        let Some(fp16_b) =
            (unsafe { self.get_or_convert_w2_weight(ctx, stream, f32_to_f16_k, b_f32_ptr, k, n) })
        else {
            return false;
        };
        unsafe {
            self.run_lt_plan(
                ctx,
                lt,
                stream,
                LtPlanKey {
                    trans_a: false,
                    m,
                    k,
                    n,
                    c_f16: false,
                },
                fp16_b as *const c_void,
                a_f16_ptr as *const c_void,
                c_f32_ptr as *mut c_void,
            )
        }
    }
}

#[cfg(test)]
mod fp8_arch_tests {
    use super::*;

    #[test]
    fn fp8_encoding_by_arch() {
        assert_eq!(fp8_cores("gfx950"), Some(Fp8Cores::Ocp));
        assert_eq!(fp8_cores("gfx950:sramecc+:xnack-"), Some(Fp8Cores::Ocp));
        assert_eq!(fp8_cores("gfx1201"), Some(Fp8Cores::Ocp));
        assert_eq!(fp8_cores("gfx942"), Some(Fp8Cores::Fnuz));
        assert_eq!(fp8_cores("gfx90a"), None); // MI210 / MI250X: no FP8
        assert_eq!(fp8_cores("gfx1103"), None);
        assert_eq!(fp8_cores("gfx1100"), None);
    }
}
