// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cached FP16 weights + top-32 heuristic plans for the Q8->FP16 and w2
//! hipBLASLt GEMMs. Opt-in (`hipblaslt-lt-cache` feature): the executor does
//! not route matmuls through it yet.

use super::*;
use crate::hip::HipBuffer;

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
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.w_f16_cache.entry(key).or_insert(buf);
        Some(g.w_f16_cache[&key].ptr)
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
