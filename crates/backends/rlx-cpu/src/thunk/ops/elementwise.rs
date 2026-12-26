// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(unsafe_op_in_unsafe_fn)]
use crate::thunk::*;
use rlx_ir::bytes::AlignedCast;

#[allow(unused_variables)]
pub(crate) fn compile_gather(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Gather { axis } = &node.op else {
        unreachable!()
    };
    {
        // Non-zero axis: outer × num_idx × trailing layout.
        let table_shape = &graph.node(node.inputs[0]).shape;
        let rank = table_shape.rank();
        let outer: usize = (0..*axis)
            .map(|i| table_shape.dim(i).unwrap_static())
            .product::<usize>()
            .max(1);
        let trailing: usize = (*axis + 1..rank)
            .map(|i| table_shape.dim(i).unwrap_static())
            .product::<usize>()
            .max(1);
        let axis_dim = table_shape.dim(*axis).unwrap_static();
        let idx_len = get_len(graph, node.inputs[1]);
        let idx_i64 = u8::from(graph.node(node.inputs[1]).shape.dtype() == rlx_ir::DType::I64);
        let table_bytes = graph.node(node.inputs[0]).shape.dtype().size_bytes() as u8;
        Thunk::GatherAxis {
            table: node_offset(arena, node.inputs[0]),
            idx: node_offset(arena, node.inputs[1]),
            dst: node_offset(arena, node.id),
            outer: outer as u32,
            axis_dim: axis_dim as u32,
            num_idx: idx_len as u32,
            trailing: trailing as u32,
            idx_i64,
            table_bytes,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_narrow(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Narrow { axis, start, len } = &node.op else {
        unreachable!()
    };
    {
        let in_shape = &graph.node(node.inputs[0]).shape;
        let elem_bytes = in_shape.dtype().size_bytes() as u8;
        let rank = in_shape.rank();
        let outer: usize = (0..*axis)
            .map(|i| in_shape.dim(i).unwrap_static())
            .product::<usize>()
            .max(1);
        let inner: usize = (*axis + 1..rank)
            .map(|i| in_shape.dim(i).unwrap_static())
            .product::<usize>()
            .max(1);
        let in_axis = in_shape.dim(*axis).unwrap_static();
        let src_byte_offset =
            node_offset(arena, node.inputs[0]) + start * inner * elem_bytes as usize;
        Thunk::Narrow {
            src: src_byte_offset,
            dst: node_offset(arena, node.id),
            outer: outer as u32,
            src_stride: (in_axis * inner) as u32, // elements per outer step in source
            dst_stride: (*len * inner) as u32,    // elements per outer step in dest
            inner: (*len * inner) as u32,         // elements to copy per outer step
            elem_bytes,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_reverse(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Reverse { axes } = &node.op else {
        unreachable!()
    };
    {
        let in_shape = &graph.node(node.inputs[0]).shape;
        let rank = in_shape.rank();
        let dims: Vec<u32> = (0..rank)
            .map(|i| in_shape.dim(i).unwrap_static() as u32)
            .collect();
        let mut rev_mask = vec![false; rank];
        for &a in axes {
            if a < rank {
                rev_mask[a] = true;
            }
        }
        Thunk::Reverse {
            src: node_offset(arena, node.inputs[0]),
            dst: node_offset(arena, node.id),
            dims,
            rev_mask,
            elem_bytes: in_shape.dtype().size_bytes() as u8,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_cast(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Cast { to } = &node.op else {
        unreachable!()
    };
    {
        let in_node = graph.node(node.inputs[0]);
        let in_dtype = in_node.shape.dtype();
        let out_dtype = *to;
        let len = node.shape.num_elements().unwrap();
        let src = node_offset(arena, node.inputs[0]);
        let dst = node_offset(arena, node.id);
        if in_dtype == rlx_ir::DType::F32 && out_dtype == rlx_ir::DType::I64 {
            Thunk::CastF32ToI64 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::F32 && out_dtype == rlx_ir::DType::F64 {
            Thunk::CastF32ToF64 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::F64 && out_dtype == rlx_ir::DType::F32 {
            // f64 → f32 narrowing. Input is 8 bytes/element; the generic Copy
            // below would misread the f64 buffer as 4-byte f32 lanes (two
            // garbage f32s per f64).
            Thunk::CastF64ToF32 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::F64 && out_dtype == rlx_ir::DType::I64 {
            // f64 → i64, truncating toward zero. Generic Copy bit-copies.
            Thunk::CastF64ToI64 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::F64 && out_dtype == rlx_ir::DType::I32 {
            // f64 → i32, truncating toward zero. 8-byte src → 4-byte dst.
            Thunk::CastF64ToI32 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::F64 && out_dtype == rlx_ir::DType::Bool {
            // f64 → Bool (`x != 0.0`). 8-byte src → 1-byte dst.
            Thunk::CastF64ToBool {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::I64 && out_dtype == rlx_ir::DType::I32 {
            // i64 → i32 narrowing (mirror of the CastI32ToI64 widening below).
            // 8-byte src → 4-byte dst; generic Copy keeps only low 4 bytes.
            Thunk::CastI64ToI32 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::I64 && out_dtype == rlx_ir::DType::F64 {
            // i64 → f64. Both 8 bytes; generic Copy moves 4 and bit-reinterprets.
            Thunk::CastI64ToF64 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::I32 && out_dtype == rlx_ir::DType::F64 {
            // i32 → f64 widening (4-byte src → 8-byte dst).
            Thunk::CastI32ToF64 {
                src,
                dst,
                len: len as u32,
            }
        // A half-typed **activation** is stored widened to f32 (4 B/elem);
        // only half **params** stay packed at 2 B. So route the cast by the
        // slot's real width, not by the declared dtype — packing halves into a
        // widened slot reads back as pairs of halves, which is how bf16
        // autocast produced NaN before this.
        } else if half_slot_is_widened(graph, arena, node.id)
            && matches!(out_dtype, rlx_ir::DType::BF16 | rlx_ir::DType::F16)
            && in_dtype == rlx_ir::DType::F32
        {
            Thunk::RoundHalf {
                src,
                dst,
                len: len as u32,
                bf16: out_dtype == rlx_ir::DType::BF16,
            }
        } else if matches!(in_dtype, rlx_ir::DType::BF16 | rlx_ir::DType::F16)
            && out_dtype == rlx_ir::DType::F32
            && half_slot_is_widened(graph, arena, node.inputs[0])
        {
            // Source is already f32-wide: widening is a copy.
            Thunk::Copy {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::F32 && out_dtype == rlx_ir::DType::F16 {
            // f32 → f16 narrowing (4-byte src → 2-byte f16 dst).
            Thunk::CastF32ToF16 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::F16 && out_dtype == rlx_ir::DType::F32 {
            // f16 → f32 widening (2-byte src → 4-byte dst).
            Thunk::CastF16ToF32 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::F32 && out_dtype == rlx_ir::DType::BF16 {
            // f32 → bf16 narrowing (4-byte src → 2-byte bf16 dst).
            Thunk::CastF32ToBf16 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::BF16 && out_dtype == rlx_ir::DType::F32 {
            // bf16 → f32 widening (2-byte src → 4-byte dst).
            Thunk::CastBf16ToF32 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::F32 && out_dtype == rlx_ir::DType::I32 {
            Thunk::CastF32ToI32 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::I64 && out_dtype == rlx_ir::DType::F32 {
            Thunk::CastI64ToF32 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::Bool && out_dtype == rlx_ir::DType::I32 {
            Thunk::CastBoolToI32 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::Bool && out_dtype == rlx_ir::DType::F32 {
            // Bool is 1 byte; the generic f32 Copy below would misread it as
            // 4-byte f32. VITS sequence masks are `Cast(Less(...), f32)`.
            Thunk::CastBoolToF32 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::F32 && out_dtype == rlx_ir::DType::Bool {
            // f32 → 1-byte Bool. Output is native-width Bool (1 byte); the
            // generic Copy would write 4 bytes. Used by logical And/Or.
            Thunk::CastF32ToBool {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::I32 && out_dtype == rlx_ir::DType::F32 {
            Thunk::CastI32ToF32 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::I32 && out_dtype == rlx_ir::DType::I64 {
            Thunk::CastI32ToI64 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::I32 && out_dtype == rlx_ir::DType::Bool {
            Thunk::CastI32ToBool {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::I64 && out_dtype == rlx_ir::DType::Bool {
            Thunk::CastI64ToBool {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == rlx_ir::DType::Bool && out_dtype == rlx_ir::DType::I64 {
            Thunk::CastBoolToI64 {
                src,
                dst,
                len: len as u32,
            }
        } else if in_dtype == out_dtype {
            match out_dtype {
                rlx_ir::DType::F64 => Thunk::CopyF64 {
                    src,
                    dst,
                    len: len as u32,
                },
                rlx_ir::DType::I64 => Thunk::CopyI64 {
                    src,
                    dst,
                    len: len as u32,
                },
                // C128 is 16 bytes/element; the generic `Copy` (4-byte
                // f32 lanes) would move only a quarter of each element.
                // Route through the element-wise cast kernel — a
                // C128→C128 decode/write is bit-identical.
                rlx_ir::DType::C128 => Thunk::CastGeneric {
                    src,
                    dst,
                    len: len as u32,
                    src_dtype: in_dtype,
                    dst_dtype: out_dtype,
                },
                _ => Thunk::Copy {
                    src,
                    dst,
                    len: len as u32,
                },
            }
        } else {
            // Any remaining dtype pair (exotic widths I8/I16/U8/U32, F16/BF16
            // against non-F32, and C64 real↔complex). The generic 4-byte Copy
            // that used to live here silently corrupted these (wrong element
            // width and/or a raw bit-reinterpret instead of a numeric convert);
            // route them through the correct element-by-element kernel instead.
            Thunk::CastGeneric {
                src,
                dst,
                len: len as u32,
                src_dtype: in_dtype,
                dst_dtype: out_dtype,
            }
        }
    }
}

/// Intermediate scalar for [`exec_cast_generic`]: a source element decoded into
/// a backend-neutral form, then re-encoded to the destination dtype. Floats
/// (incl. F16/BF16) decode to `F`; ints/bool to `I` (preserving full integer
/// precision — the only lossy step is `i64 → f64` when the DEST is a float);
/// complex to `C(re, im)`.
#[derive(Clone, Copy)]
enum CastScalar {
    F(f64),
    I(i64),
    C(f64, f64),
}

impl CastScalar {
    /// Real magnitude for a real (float/int) destination — complex takes the
    /// real part (numpy/torch convention).
    #[inline]
    fn real(self) -> f64 {
        match self {
            CastScalar::F(f) => f,
            CastScalar::I(i) => i as f64,
            CastScalar::C(re, _) => re,
        }
    }

    /// Truthiness for a Bool destination. Complex is nonzero if EITHER
    /// component is nonzero (numpy convention).
    #[inline]
    fn truthy(self) -> bool {
        match self {
            CastScalar::F(f) => f != 0.0,
            CastScalar::I(i) => i != 0,
            CastScalar::C(re, im) => re != 0.0 || im != 0.0,
        }
    }

    /// `(re, im)` for a C64 (f32-component) destination. Non-complex sources
    /// map to `(value, 0.0)`.
    #[inline]
    fn complex(self) -> (f32, f32) {
        match self {
            CastScalar::F(f) => (f as f32, 0.0),
            CastScalar::I(i) => (i as f32, 0.0),
            CastScalar::C(re, im) => (re as f32, im as f32),
        }
    }

    /// `(re, im)` for a C128 (f64-component) destination. Non-complex sources
    /// map to `(value, 0.0)`; C64/C128 sources keep full f64 precision (a
    /// C64→C128 widen is exact, a C128→C128 copy is bit-identical).
    #[inline]
    fn complex_f64(self) -> (f64, f64) {
        match self {
            CastScalar::F(f) => (f, 0.0),
            CastScalar::I(i) => (i as f64, 0.0),
            CastScalar::C(re, im) => (re, im),
        }
    }
}

/// Generic element-wise scalar cast for any dtype pair (see
/// [`Thunk::CastGeneric`]). Decodes each source element into a `CastScalar`,
/// then re-encodes into the destination dtype with correct numeric semantics:
///   * float dest (F16/BF16/F32/F64): value-as-f64 rounded to the target
///     (round-to-nearest for F16/BF16).
///   * int dest (I8/I16/I32/I64/U8/U32): from a float use `as` (Rust SATURATES
///     on overflow — the ONNX/torch behavior); from an int use `as`
///     (wrapping/narrowing).
///   * Bool dest: `!= 0` (int) / `!= 0.0` (float) / `re||im != 0` (complex).
///   * C64 dest: `(value as f32, 0.0)` from a scalar, `(re, im)` from complex.
///   * C128 dest: same as C64 but f64 components (C64→C128 widens exactly,
///     C128→C64 narrows f64→f32, C128→C128 is bit-identical).
///
/// Reused by the Metal backend (`rlx_cpu::thunk::exec_cast_generic`): Apple
/// Silicon's unified memory lets the GPU arena pointer be handed straight to
/// this host kernel, so every `Op::Cast` dtype pair converts with identical
/// numeric semantics on CPU and Metal — hence `pub`.
#[allow(clippy::not_unsafe_ptr_arg_deref)] // arena `base`; Metal/CPU share this host kernel
pub fn exec_cast_generic(
    src: usize,
    dst: usize,
    len: usize,
    src_dtype: rlx_ir::DType,
    dst_dtype: rlx_ir::DType,
    base: *mut u8,
) {
    use rlx_ir::DType as DT;
    if len == 0 {
        return;
    }
    // Decode all source elements into an owned buffer FIRST so the source and
    // destination arena views never alias during the write pass (they are
    // disjoint arena buffers, but this also keeps the borrow trivially sound).
    let mut vals: Vec<CastScalar> = Vec::with_capacity(len);
    unsafe {
        match src_dtype {
            DT::F32 => {
                let s = sl(src, base, len);
                for i in 0..len {
                    vals.push(CastScalar::F(s[i] as f64));
                }
            }
            DT::F64 => {
                let s = sl_f64(src, base, len);
                for i in 0..len {
                    vals.push(CastScalar::F(s[i]));
                }
            }
            DT::F16 => {
                let s = sl_f16(src, base, len);
                for i in 0..len {
                    vals.push(CastScalar::F(s[i].to_f32() as f64));
                }
            }
            DT::BF16 => {
                let s = sl_bf16(src, base, len);
                for i in 0..len {
                    vals.push(CastScalar::F(s[i].to_f32() as f64));
                }
            }
            DT::I8 => {
                let s = sl_i8(src, base, len);
                for i in 0..len {
                    vals.push(CastScalar::I(s[i] as i64));
                }
            }
            DT::I16 => {
                let s = sl_i16(src, base, len);
                for i in 0..len {
                    vals.push(CastScalar::I(s[i] as i64));
                }
            }
            DT::I32 => {
                let s = sl_i32(src, base, len);
                for i in 0..len {
                    vals.push(CastScalar::I(s[i] as i64));
                }
            }
            DT::I64 => {
                let s = sl_i64(src, base, len);
                for i in 0..len {
                    vals.push(CastScalar::I(s[i]));
                }
            }
            DT::U8 => {
                let s = sl_u8(src, base, len);
                for i in 0..len {
                    vals.push(CastScalar::I(s[i] as i64));
                }
            }
            DT::U32 => {
                let s = sl_u32(src, base, len);
                for i in 0..len {
                    vals.push(CastScalar::I(s[i] as i64));
                }
            }
            DT::Bool => {
                let s = sl_u8(src, base, len);
                for i in 0..len {
                    vals.push(CastScalar::I(i64::from(s[i] != 0)));
                }
            }
            DT::C64 => {
                // Interleaved [re, im] f32 pairs → 2·len f32 lanes.
                let s = sl(src, base, 2 * len);
                for i in 0..len {
                    vals.push(CastScalar::C(s[2 * i] as f64, s[2 * i + 1] as f64));
                }
            }
            DT::C128 => {
                // Interleaved [re, im] f64 pairs → 2·len f64 lanes.
                let s = sl_f64(src, base, 2 * len);
                for i in 0..len {
                    vals.push(CastScalar::C(s[2 * i], s[2 * i + 1]));
                }
            }
        }

        // Int destinations: from a float source `as` SATURATES (ONNX/torch);
        // from an int source `as` wraps/narrows. Complex takes the real part.
        macro_rules! write_int {
            ($accessor:ident, $t:ty) => {{
                let o = $accessor(dst, base, len);
                for i in 0..len {
                    o[i] = match vals[i] {
                        CastScalar::I(n) => n as $t,
                        CastScalar::F(f) => f as $t,
                        CastScalar::C(re, _) => re as $t,
                    };
                }
            }};
        }
        match dst_dtype {
            DT::F32 => {
                let o = sl_mut(dst, base, len);
                for i in 0..len {
                    o[i] = vals[i].real() as f32;
                }
            }
            DT::F64 => {
                let o = sl_mut_f64(dst, base, len);
                for i in 0..len {
                    o[i] = vals[i].real();
                }
            }
            DT::F16 => {
                let o = sl_mut_f16(dst, base, len);
                for i in 0..len {
                    o[i] = half::f16::from_f32(vals[i].real() as f32);
                }
            }
            DT::BF16 => {
                let o = sl_mut_bf16(dst, base, len);
                for i in 0..len {
                    o[i] = half::bf16::from_f32(vals[i].real() as f32);
                }
            }
            DT::I8 => write_int!(sl_mut_i8, i8),
            DT::I16 => write_int!(sl_mut_i16, i16),
            DT::I32 => write_int!(sl_mut_i32, i32),
            DT::I64 => write_int!(sl_mut_i64, i64),
            DT::U8 => write_int!(sl_mut_u8, u8),
            DT::U32 => write_int!(sl_mut_u32, u32),
            DT::Bool => {
                let o = sl_mut_u8(dst, base, len);
                for i in 0..len {
                    o[i] = u8::from(vals[i].truthy());
                }
            }
            DT::C64 => {
                // Interleaved [re, im] f32 pairs → 2·len f32 lanes.
                let o = sl_mut(dst, base, 2 * len);
                for i in 0..len {
                    let (re, im) = vals[i].complex();
                    o[2 * i] = re;
                    o[2 * i + 1] = im;
                }
            }
            DT::C128 => {
                // Interleaved [re, im] f64 pairs → 2·len f64 lanes.
                let o = sl_mut_f64(dst, base, 2 * len);
                for i in 0..len {
                    let (re, im) = vals[i].complex_f64();
                    o[2 * i] = re;
                    o[2 * i + 1] = im;
                }
            }
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_expand(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Expand { .. } = &node.op else {
        unreachable!()
    };
    {
        // Broadcast: build per-output-dim strides where any input dim
        // of size 1 has stride 0 (read the same element repeatedly).
        // Reuses the Thunk::Transpose runtime — N-D walk with strides
        // is identical; only the strides differ.
        let in_shape = &graph.node(node.inputs[0]).shape;
        let out_shape = &node.shape;
        let in_rank = in_shape.rank();
        let out_rank = out_shape.rank();
        // Implicit leading 1s if input has lower rank.
        let pad = out_rank.saturating_sub(in_rank);
        let in_dims: Vec<usize> = (0..out_rank)
            .map(|i| {
                if i < pad {
                    1
                } else {
                    in_shape.dim(i - pad).unwrap_static()
                }
            })
            .collect();
        // Row-major input strides (over the padded shape).
        let mut in_strides_full = vec![1usize; out_rank];
        for d in (0..out_rank.saturating_sub(1)).rev() {
            in_strides_full[d] = in_strides_full[d + 1] * in_dims[d + 1];
        }
        let out_dims: Vec<u32> = (0..out_rank)
            .map(|i| out_shape.dim(i).unwrap_static() as u32)
            .collect();
        // Stride is 0 for broadcast dims (in_dim == 1 && out_dim > 1).
        let in_strides: Vec<u32> = (0..out_rank)
            .map(|i| {
                if in_dims[i] == 1 && (out_dims[i] as usize) > 1 {
                    0
                } else {
                    in_strides_full[i] as u32
                }
            })
            .collect();
        let in_total = in_dims.iter().product::<usize>() as u32;
        let src = node_offset(arena, node.inputs[0]);
        let dst = node_offset(arena, node.id);
        let elem_bytes = node.shape.dtype().size_bytes() as u8;
        match node.shape.dtype() {
            rlx_ir::DType::F64 => Thunk::TransposeF64 {
                src,
                dst,
                in_total,
                out_dims,
                in_strides,
            },
            _ => Thunk::Transpose {
                src,
                dst,
                in_total,
                out_dims,
                in_strides,
                elem_bytes,
            },
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_transpose(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Transpose { perm } = &node.op else {
        unreachable!()
    };
    {
        // Pre-compute (out_dims, in_strides_for_each_out_dim) so the
        // runtime loop is just an N-D index walk + scatter.
        let in_shape = &graph.node(node.inputs[0]).shape;
        let in_rank = in_shape.rank();
        if perm.iter().any(|&p| p >= in_rank) {
            Thunk::Nop
        } else {
            let in_dims: Vec<usize> = (0..in_rank)
                .map(|i| in_shape.dim(i).unwrap_static())
                .collect();
            // Row-major input strides: stride[d] = product of dims[d+1..].
            let mut in_strides_full = vec![1usize; in_rank];
            for d in (0..in_rank.saturating_sub(1)).rev() {
                in_strides_full[d] = in_strides_full[d + 1] * in_dims[d + 1];
            }
            let out_dims: Vec<u32> = perm.iter().map(|&p| in_dims[p] as u32).collect();
            let in_strides: Vec<u32> = perm.iter().map(|&p| in_strides_full[p] as u32).collect();
            let in_total = in_dims.iter().product::<usize>() as u32;
            let src = node_offset(arena, node.inputs[0]);
            let dst = node_offset(arena, node.id);
            let elem_bytes = node.shape.dtype().size_bytes() as u8;
            match node.shape.dtype() {
                rlx_ir::DType::F64 => Thunk::TransposeF64 {
                    src,
                    dst,
                    in_total,
                    out_dims,
                    in_strides,
                },
                _ => Thunk::Transpose {
                    src,
                    dst,
                    in_total,
                    out_dims,
                    in_strides,
                    elem_bytes,
                },
            }
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_scatter_add(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::ScatterAdd { axis } = &node.op else {
        unreachable!()
    };
    // Kernels implement the axis-0 form only. `rlx_fusion::LowerScatterAddAxis`
    // rewrites every other axis to transpose/scatter/transpose before a backend
    // sees it, so reaching here with axis != 0 means that pass did not run —
    // which would otherwise scatter along the wrong dimension in silence.
    assert_eq!(
        *axis, 0,
        "rlx-cpu: ScatterAdd axis {axis} reached the backend; run LowerScatterAddAxis first"
    );
    {
        // updates: [num_updates, ...trailing], indices: [num_updates],
        // output: [out_dim, ...trailing]
        let upd_shape = &graph.node(node.inputs[0]).shape;
        let out_shape = &node.shape;
        let num_updates = upd_shape.dim(0).unwrap_static();
        let out_dim = out_shape.dim(0).unwrap_static();
        let trailing: usize = (1..out_shape.rank())
            .map(|i| out_shape.dim(i).unwrap_static())
            .product::<usize>()
            .max(1);
        Thunk::ScatterAdd {
            updates: node_offset(arena, node.inputs[0]),
            indices: node_offset(arena, node.inputs[1]),
            dst: node_offset(arena, node.id),
            num_updates: num_updates as u32,
            out_dim: out_dim as u32,
            trailing: trailing as u32,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_scatter_nd(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::ScatterNd { reduction } = &node.op else {
        unreachable!()
    };
    let data_shape = &graph.node(node.inputs[0]).shape;
    let indices_shape = &graph.node(node.inputs[1]).shape;
    let updates_shape = &graph.node(node.inputs[2]).shape;
    let data_len = data_shape.num_elements().unwrap_or(0);
    let updates_len = updates_shape.num_elements().unwrap_or(0);
    let indices_len = indices_shape.num_elements().unwrap_or(0);
    let indices_i64 = u8::from(indices_shape.dtype() == rlx_ir::DType::I64);
    Thunk::ScatterNd {
        data: node_offset(arena, node.inputs[0]),
        indices: node_offset(arena, node.inputs[1]),
        updates: node_offset(arena, node.inputs[2]),
        dst: node_offset(arena, node.id),
        data_shape: (0..data_shape.rank())
            .map(|i| data_shape.dim(i).unwrap_static() as u32)
            .collect(),
        indices_shape: (0..indices_shape.rank())
            .map(|i| indices_shape.dim(i).unwrap_static() as u32)
            .collect(),
        data_len: data_len as u32,
        updates_len: updates_len as u32,
        indices_len: indices_len as u32,
        indices_i64,
        reduction: *reduction,
    }
}

fn shape_u32s(shape: &rlx_ir::Shape) -> Vec<u32> {
    (0..shape.rank())
        .map(|i| shape.dim(i).unwrap_static() as u32)
        .collect()
}

#[allow(unused_variables)]
pub(crate) fn compile_scatter_elements(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::ScatterElements { axis, reduction } = &node.op else {
        unreachable!()
    };
    let data_shape = &graph.node(node.inputs[0]).shape;
    let indices_shape = &graph.node(node.inputs[1]).shape;
    let updates_shape = &graph.node(node.inputs[2]).shape;
    Thunk::ScatterElements {
        data: node_offset(arena, node.inputs[0]),
        indices: node_offset(arena, node.inputs[1]),
        updates: node_offset(arena, node.inputs[2]),
        dst: node_offset(arena, node.id),
        data_shape: shape_u32s(data_shape),
        indices_shape: shape_u32s(indices_shape),
        data_len: data_shape.num_elements().unwrap_or(0) as u32,
        updates_len: updates_shape.num_elements().unwrap_or(0) as u32,
        indices_len: indices_shape.num_elements().unwrap_or(0) as u32,
        indices_i64: u8::from(indices_shape.dtype() == rlx_ir::DType::I64),
        axis: *axis,
        reduction: *reduction,
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_gather_nd(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::GatherNd { batch_dims } = &node.op else {
        unreachable!()
    };
    let data_shape = &graph.node(node.inputs[0]).shape;
    let indices_shape = &graph.node(node.inputs[1]).shape;
    Thunk::GatherNd {
        data: node_offset(arena, node.inputs[0]),
        indices: node_offset(arena, node.inputs[1]),
        dst: node_offset(arena, node.id),
        data_shape: shape_u32s(data_shape),
        indices_shape: shape_u32s(indices_shape),
        data_len: data_shape.num_elements().unwrap_or(0) as u32,
        indices_len: indices_shape.num_elements().unwrap_or(0) as u32,
        out_len: node.shape.num_elements().unwrap_or(0) as u32,
        indices_i64: u8::from(indices_shape.dtype() == rlx_ir::DType::I64),
        batch_dims: *batch_dims,
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_gather_elements(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::GatherElements { axis } = &node.op else {
        unreachable!()
    };
    let data_shape = &graph.node(node.inputs[0]).shape;
    let indices_shape = &graph.node(node.inputs[1]).shape;
    Thunk::GatherElements {
        data: node_offset(arena, node.inputs[0]),
        indices: node_offset(arena, node.inputs[1]),
        dst: node_offset(arena, node.id),
        data_shape: shape_u32s(data_shape),
        indices_shape: shape_u32s(indices_shape),
        data_len: data_shape.num_elements().unwrap_or(0) as u32,
        indices_len: indices_shape.num_elements().unwrap_or(0) as u32,
        out_len: node.shape.num_elements().unwrap_or(0) as u32,
        indices_i64: u8::from(indices_shape.dtype() == rlx_ir::DType::I64),
        data_elem_bytes: data_shape.dtype().size_bytes() as u8,
        axis: *axis,
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_compare(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Compare(cmp) = &node.op else {
        unreachable!()
    };
    {
        let len = node.shape.num_elements().unwrap();
        let lhs_n = graph.node(node.inputs[0]).shape.num_elements().unwrap();
        let rhs_n = graph.node(node.inputs[1]).shape.num_elements().unwrap();
        let lhs_scalar = lhs_n == 1 && len > 1;
        let rhs_scalar = rhs_n == 1 && len > 1;
        let in_dtype = graph.node(node.inputs[0]).shape.dtype();
        let inputs_i64 = u8::from(in_dtype == rlx_ir::DType::I64);
        // A *partial* broadcast operand (numel neither 1 nor `len`) — e.g. rhs
        // `[.,L,1]` against `[.,L,L]` — cannot be indexed by the flat fast path,
        // which would read `len` elements from a shorter operand (past its end,
        // into adjacent arena memory → wrong mask). Emit shape-aware broadcast
        // strides for BOTH operands so exec indexes via row-major coords, just
        // like `BinaryFull`. Needs static dims; a dynamic shape falls back to
        // the fast path (behavior unchanged there).
        let lhs_partial = lhs_n != len && lhs_n != 1;
        let rhs_partial = rhs_n != len && rhs_n != 1;
        let out_dims_s = get_static_dims(graph, node.id);
        let lhs_dims_s = get_static_dims(graph, node.inputs[0]);
        let rhs_dims_s = get_static_dims(graph, node.inputs[1]);
        let (out_dims_bcast, bcast_lhs_strides, bcast_rhs_strides) = if (lhs_partial || rhs_partial)
            && !out_dims_s.is_empty()
            && !lhs_dims_s.is_empty()
            && !rhs_dims_s.is_empty()
        {
            // `broadcast_strides` asserts rank-in <= rank-out with no idea which node it is
            // compiling, which makes an inconsistent graph very hard to localize. Broadcasting
            // can never *reduce* rank, so name the node here instead.
            assert!(
                lhs_dims_s.len() <= out_dims_s.len() && rhs_dims_s.len() <= out_dims_s.len(),
                "Compare {:?} at {}: operand rank exceeds output rank \
                 (lhs {lhs_dims_s:?}, rhs {rhs_dims_s:?}, out {out_dims_s:?}) — \
                 broadcasting cannot reduce rank, so the graph's shape metadata is inconsistent",
                cmp,
                node.name.as_deref().unwrap_or("<unnamed>"),
            );
            (
                out_dims_s.iter().map(|&d| d as u32).collect::<Vec<u32>>(),
                broadcast_strides(&lhs_dims_s, &out_dims_s),
                broadcast_strides(&rhs_dims_s, &out_dims_s),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        Thunk::Compare {
            lhs: node_offset(arena, node.inputs[0]),
            rhs: node_offset(arena, node.inputs[1]),
            dst: node_offset(arena, node.id),
            len: len as u32,
            op: *cmp,
            inputs_i64,
            inputs_elem_bytes: in_dtype.size_bytes() as u8,
            dst_elem_bytes: node.shape.dtype().size_bytes() as u8,
            lhs_scalar,
            rhs_scalar,
            lhs_len: lhs_n as u32,
            rhs_len: rhs_n as u32,
            out_dims_bcast,
            bcast_lhs_strides,
            bcast_rhs_strides,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_where(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Where = &node.op else { unreachable!() };
    {
        let len = node.shape.num_elements().unwrap();
        let cn = graph.node(node.inputs[0]).shape.num_elements().unwrap();
        let tn = graph.node(node.inputs[1]).shape.num_elements().unwrap();
        let fn_ = graph.node(node.inputs[2]).shape.num_elements().unwrap();
        let cond_scalar = cn == 1 && len > 1;
        let true_scalar = tn == 1 && len > 1;
        let false_scalar = fn_ == 1 && len > 1;
        let elem_bytes = node.shape.dtype().size_bytes() as u8;
        let cond_elem_bytes = graph.node(node.inputs[0]).shape.dtype().size_bytes() as u8;
        Thunk::Where {
            cond: node_offset(arena, node.inputs[0]),
            on_true: node_offset(arena, node.inputs[1]),
            on_false: node_offset(arena, node.inputs[2]),
            dst: node_offset(arena, node.id),
            len: len as u32,
            elem_bytes,
            cond_elem_bytes,
            cond_scalar,
            true_scalar,
            false_scalar,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_fma(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Fma = &node.op else { unreachable!() };
    {
        let len = node.shape.num_elements().unwrap();
        Thunk::Fma {
            a: node_offset(arena, node.inputs[0]),
            b: node_offset(arena, node.inputs[1]),
            c: node_offset(arena, node.inputs[2]),
            dst: node_offset(arena, node.id),
            len: len as u32,
            elem_bytes: node.shape.dtype().size_bytes() as u8,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_relu_backward(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::ReluBackward = &node.op else {
        unreachable!()
    };
    {
        let len: usize = (0..node.shape.rank())
            .map(|i| node.shape.dim(i).unwrap_static())
            .product();
        let x = node_offset(arena, node.inputs[0]);
        let dy = node_offset(arena, node.inputs[1]);
        let dx = node_offset(arena, node.id);
        match node.shape.dtype() {
            rlx_ir::DType::F64 => Thunk::ReluBackwardF64 {
                x,
                dy,
                dx,
                len: len as u32,
            },
            _ => Thunk::ReluBackward {
                x,
                dy,
                dx,
                len: len as u32,
            },
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_activation_backward(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::ActivationBackward { kind } = &node.op else {
        unreachable!()
    };
    {
        let len: usize = (0..node.shape.rank())
            .map(|i| node.shape.dim(i).unwrap_static())
            .product();
        let x = node_offset(arena, node.inputs[0]);
        let dy = node_offset(arena, node.inputs[1]);
        let dx = node_offset(arena, node.id);
        match node.shape.dtype() {
            rlx_ir::DType::F64 => Thunk::ActivationBackwardF64 {
                x,
                dy,
                dx,
                len: len as u32,
                kind: *kind,
            },
            _ => Thunk::ActivationBackward {
                x,
                dy,
                dx,
                len: len as u32,
                kind: *kind,
            },
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_gather_backward(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::GatherBackward { .. } = &node.op else {
        unreachable!()
    };
    {
        let dy_shape = &graph.node(node.inputs[0]).shape;
        let idx_shape = &graph.node(node.inputs[1]).shape;
        let out_shape = &node.shape;
        let rank = out_shape.rank();
        let axis = match &node.op {
            Op::GatherBackward { axis } => *axis,
            _ => 0,
        };
        let axis_u = if axis < 0 {
            (rank as i32 + axis) as usize
        } else {
            axis as usize
        };
        let outer: usize = (0..axis_u)
            .map(|i| dy_shape.dim(i).unwrap_static())
            .product::<usize>()
            .max(1);
        let num_idx = idx_shape.gather_index_count(axis_u);
        let trailing: usize = (axis_u + 1..dy_shape.rank())
            .map(|i| dy_shape.dim(i).unwrap_static())
            .product::<usize>()
            .max(1);
        let axis_dim = out_shape.dim(axis_u).unwrap_static();
        Thunk::GatherBackward {
            dy: node_offset(arena, node.inputs[0]),
            indices: node_offset(arena, node.inputs[1]),
            dst: node_offset(arena, node.id),
            outer: outer as u32,
            axis_dim: axis_dim as u32,
            num_idx: num_idx as u32,
            trailing: trailing as u32,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_concat(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Concat { axis } = &node.op else {
        unreachable!()
    };
    {
        // Compute outer/inner from the OUTPUT shape: all inputs share
        // the same shape except along `axis`. The output's leading
        // and trailing dims match.
        let out_shape = &node.shape;
        let rank = out_shape.rank();
        let outer: usize = (0..*axis)
            .map(|i| out_shape.dim(i).unwrap_static())
            .product::<usize>()
            .max(1);
        let inner: usize = (*axis + 1..rank)
            .map(|i| out_shape.dim(i).unwrap_static())
            .product::<usize>()
            .max(1);
        let total_axis = out_shape.dim(*axis).unwrap_static();
        let inputs: Vec<(usize, u32, u32)> = node
            .inputs
            .iter()
            .map(|&in_id| {
                let in_shape = &graph.node(in_id).shape;
                let in_axis = concat_axis_extent(in_shape, *axis, rank);
                let in_numel = in_shape.num_elements().unwrap_or(0) as u32;
                (node_offset(arena, in_id), in_axis as u32, in_numel)
            })
            .collect();
        let dst = node_offset(arena, node.id);
        // Half tensors live packed (2 B) or widened (4 B) depending on the slot,
        // not the dtype (params stay packed, activations are widened). Any packed
        // side needs the widen → assemble → round path; the byte copies below
        // would split each 4-byte word across two halves.
        let kind = |id: NodeId| {
            let d = graph.node(id).shape.dtype();
            let packed = matches!(d, rlx_ir::DType::BF16 | rlx_ir::DType::F16)
                && arena.has_buffer(id)
                && !half_slot_is_widened(graph, arena, id);
            match d {
                rlx_ir::DType::BF16 if packed => HalfKind::Bf16,
                rlx_ir::DType::F16 if packed => HalfKind::F16,
                _ => HalfKind::F32,
            }
        };
        let dst_kind = kind(node.id);
        let kinds: Vec<HalfKind> = node.inputs.iter().map(|&i| kind(i)).collect();
        if dst_kind.packed() || kinds.iter().any(|k| k.packed()) {
            return Thunk::ConcatHalf {
                dst,
                dst_kind,
                outer: outer as u32,
                inner: inner as u32,
                total_axis: total_axis as u32,
                inputs: inputs
                    .into_iter()
                    .zip(kinds)
                    .map(|((o, a, n), k)| (o, a, n, k))
                    .collect(),
            };
        }
        // The `Concat` thunk copies 4-byte (f32-sized) elements; `ConcatF64`
        // copies 8-byte elements. Route by element SIZE, not just F64 — an I64
        // tensor (8-byte) sent through the 4-byte path reads/writes half the
        // bytes per element, so it copies only the first half of each input and
        // leaves the tail zero (e.g. `Tile([9..0], 3)` on i64 rel-shift indices
        // → `[9,8,7,6,5]×3 + zeros`). The 8-byte copy is a pure byte move, so
        // reinterpreting i64 as f64 for the copy is bit-preserving.
        // 1- and 2-byte types stored at their own width (ints, bools, and any
        // non-half 16-bit type) are a raw byte move of that width.
        let width = |id: NodeId| {
            let n = graph.node(id).shape.num_elements().unwrap_or(0).max(1);
            arena.byte_size(id) / n
        };
        let es = out_shape.dtype().size_bytes();
        if (es == 1 || es == 2)
            && width(node.id) == es
            && node
                .inputs
                .iter()
                .all(|&i| width(i) == es || !arena.has_buffer(i))
        {
            return Thunk::ConcatBytes {
                dst,
                elem_bytes: es as u8,
                outer: outer as u32,
                inner: inner as u32,
                total_axis: total_axis as u32,
                inputs,
            };
        }
        match out_shape.dtype().size_bytes() {
            8 => Thunk::ConcatF64 {
                dst,
                outer: outer as u32,
                inner: inner as u32,
                total_axis: total_axis as u32,
                inputs,
            },
            _ => Thunk::Concat {
                dst,
                outer: outer as u32,
                inner: inner as u32,
                total_axis: total_axis as u32,
                inputs,
            },
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_elementwise_region(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::ElementwiseRegion {
        chain,
        scalar_input_mask,
        input_modulus,
        prologue,
        ..
    } = &node.op
    else {
        unreachable!()
    };
    {
        // The scalar interpreter handles plain chains; prologue (resize)
        // regions are GPU-only and never reach here on the CPU path
        // (the graphfused fusion options disable prologue/FK fusion).
        if *prologue != rlx_ir::op::RegionPrologue::None {
            Thunk::Nop
        } else {
            let input_offs: Vec<usize> = node
                .inputs
                .iter()
                .map(|&id| node_offset(arena, id))
                .collect();
            // Resolve each operand's storage lane from the width the memory
            // plan gave it. Without this the region reads and writes 4-byte
            // f32 lanes unconditionally, so a packed F16 tensor is misread
            // (and a half result is silently kept at full f32 precision).
            let lane_of = |id: NodeId| {
                let n = graph.node(id).shape.num_elements().unwrap_or(0);
                let bytes = arena.byte_size(id);
                let elem = bytes.checked_div(n).unwrap_or(4);
                crate::thunk::types::LaneKind::resolve(graph.node(id).shape.dtype(), elem)
            };
            let in_lanes: Vec<crate::thunk::types::LaneKind> =
                node.inputs.iter().map(|&id| lane_of(id)).collect();
            Thunk::ElementwiseRegion {
                dst: node_offset(arena, node.id),
                len: node.shape.num_elements().unwrap_or(0) as u32,
                input_offs,
                chain: chain.clone(),
                scalar_input_mask: *scalar_input_mask,
                input_modulus: *input_modulus,
                in_lanes,
                out_lane: lane_of(node.id),
            }
        }
    }
}

pub(crate) fn get_len(graph: &Graph, id: NodeId) -> usize {
    graph.node(id).shape.num_elements().unwrap_or(0)
}

/// Static `usize` dims of a node's shape, or empty if any dim is dynamic.
pub(crate) fn get_static_dims(graph: &Graph, id: NodeId) -> Vec<usize> {
    let dims = graph.node(id).shape.dims();
    let mut out = Vec::with_capacity(dims.len());
    for d in dims {
        if let Some(s) = match d {
            rlx_ir::Dim::Static(s) => Some(*s),
            _ => None,
        } {
            out.push(s);
        } else {
            return Vec::new();
        }
    }
    out
}

/// Extent along `axis` for a concat input, treating leading implicit 1s when
/// `input.rank() < output.rank()` (ONNX / numpy concat broadcast rules).
pub(crate) fn concat_axis_extent(input: &rlx_ir::Shape, axis: usize, out_rank: usize) -> usize {
    let in_rank = input.rank();
    if axis >= out_rank {
        return 1;
    }
    if axis < in_rank {
        input.dim(axis).unwrap_static()
    } else {
        1
    }
}

pub(crate) fn broadcast_src_index(src_idx: usize, in_len: usize) -> usize {
    if in_len == 0 { 0 } else { src_idx % in_len }
}

/// Copy `inp` into row-strided `out` for a Concat input, with outer-dim
/// broadcasting. The body is dtype-agnostic (only `Copy` + slice ops), so the
/// f32/f64 variants are generated from one template rather than copy-pasted.
macro_rules! concat_copy_rows {
    ($name:ident, $t:ty) => {
        pub(crate) fn $name(
            out: &mut [$t],
            inp: &[$t],
            outer: usize,
            copy_per_row: usize,
            row_stride: usize,
            dst_col_off: usize,
            in_numel: usize,
        ) {
            let need = outer.saturating_mul(copy_per_row.max(1));
            let broadcast_outer = in_numel < need;
            let out_ptr = out.as_mut_ptr() as usize;
            let inp_ptr = inp.as_ptr() as usize;
            let inp_len = inp.len();
            let run = |o0: usize, o1: usize| {
                let out = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut $t, out.len()) };
                let inp = unsafe { std::slice::from_raw_parts(inp_ptr as *const $t, inp_len) };
                for o in o0..o1 {
                    let dst_row_start = o * row_stride + dst_col_off;
                    if broadcast_outer {
                        if in_numel == 1 {
                            if copy_per_row == 1 {
                                out[dst_row_start] = inp[0];
                            } else {
                                out[dst_row_start..dst_row_start + copy_per_row].fill(inp[0]);
                            }
                        } else if copy_per_row <= inp.len() {
                            out[dst_row_start..dst_row_start + copy_per_row]
                                .copy_from_slice(&inp[..copy_per_row]);
                        } else if !inp.is_empty() {
                            out[dst_row_start..dst_row_start + copy_per_row].fill(inp[0]);
                        }
                    } else {
                        let src_row_start = o * copy_per_row;
                        out[dst_row_start..dst_row_start + copy_per_row]
                            .copy_from_slice(&inp[src_row_start..src_row_start + copy_per_row]);
                    }
                }
            };
            // F5 DiT concatenates large mel/text streams — parallelize outer rows.
            if outer >= 8
                && copy_per_row >= 16
                && crate::pool::num_threads() > 1
                && crate::pool::should_parallelize(outer.saturating_mul(copy_per_row))
            {
                crate::pool::par_for(outer, 1, &|off, cnt| run(off, off + cnt));
            } else {
                run(0, outer);
            }
        }
    };
}

concat_copy_rows!(concat_copy_rows_f32, f32);
concat_copy_rows!(concat_copy_rows_f64, f64);
concat_copy_rows!(concat_copy_rows_u16, u16);
concat_copy_rows!(concat_copy_rows_u8, u8);

/// NumPy-style broadcast strides for one operand into the flat output
/// buffer. Returns a length-`out_dims.len()` `Vec<u32>` where entry
/// `d` is `0` if the input is size-1 (broadcast) at output dim `d`
/// (after left-padding with size-1 to match ranks), otherwise the
/// natural row-major stride into the *input* buffer.
///
/// Caller iterates output flat index `i` → output coords (row-major)
/// → input flat index = dot(coords, strides). The result is correct
/// for any broadcast pattern (scalar, last-axis, middle-axis,
/// bidirectional).
/// True when `rhs_dims` describes a *trailing* broadcast of `out_dims`
/// — i.e. every rhs dim either equals the corresponding output dim
/// (counting from the right) or rhs is shorter (left-padded with 1s).
/// Mid-shape singletons (e.g. rhs `[a, b, 1, d]` into out `[a, b, c, d]`
/// where `c > 1`) are NOT trailing broadcasts and require the
/// shape-aware `BinaryFull` slow path — `BiasAdd`'s linear bias-replicated
/// kernel silently miscomputes them.
pub(crate) fn is_trailing_bias_broadcast(
    rhs_dims: &[rlx_ir::Dim],
    out_dims: &[rlx_ir::Dim],
) -> bool {
    if rhs_dims.len() > out_dims.len() {
        return false;
    }
    let off = out_dims.len() - rhs_dims.len();
    for i in 0..rhs_dims.len() {
        let r = match rhs_dims[i] {
            rlx_ir::Dim::Static(n) => n,
            _ => return false,
        };
        let o = match out_dims[off + i] {
            rlx_ir::Dim::Static(n) => n,
            _ => return false,
        };
        if r != o {
            return false;
        }
    }
    true
}

pub(crate) fn broadcast_strides(in_dims: &[usize], out_dims: &[usize]) -> Vec<u32> {
    let r_out = out_dims.len();
    let r_in = in_dims.len();
    assert!(
        r_in <= r_out,
        "broadcast: input rank {r_in} > output rank {r_out}"
    );
    let pad = r_out - r_in;
    let mut strides = vec![0u32; r_out];
    let mut acc: usize = 1;
    for d in (0..r_out).rev() {
        let in_size = if d < pad { 1 } else { in_dims[d - pad] };
        if in_size == 1 {
            strides[d] = 0;
        } else {
            assert_eq!(
                in_size, out_dims[d],
                "broadcast: input dim {in_size} doesn't match output dim {} at axis {d}",
                out_dims[d]
            );
            strides[d] = acc as u32;
            acc *= in_size;
        }
    }
    strides
}

#[inline(always)]
pub(crate) fn exec_elementwise_region(t: &Thunk, base: *mut u8) {
    let Thunk::ElementwiseRegion {
        dst,
        len,
        input_offs,
        chain,
        scalar_input_mask,
        input_modulus,
        in_lanes,
        out_lane,
    } = t
    else {
        unreachable!()
    };
    {
        let len = *len as usize;
        if !chain.is_empty() && len > 0 {
            let base_addr = base as usize;
            let dst = *dst;
            let scalar_mask = *scalar_input_mask;
            // Each output element is independent → fan over the range.
            let out_lane = *out_lane;
            let eval = |gid: usize| {
                let v = region_eval_elem(
                    gid,
                    base_addr as *const u8,
                    input_offs,
                    in_lanes,
                    chain,
                    scalar_mask,
                    input_modulus,
                );
                // Narrow back into the destination's real lane width: an
                // f32 store into a packed F16 slot would write two lanes.
                unsafe {
                    out_lane.store(base_addr as *mut u8, dst, gid, v);
                }
            };
            if fast_conv_enabled() && crate::pool::should_parallelize(len) {
                crate::pool::par_for(len, crate::pool::chunk_floor(len), &|off, cnt| {
                    for gid in off..off + cnt {
                        eval(gid);
                    }
                });
            } else {
                for gid in 0..len {
                    eval(gid);
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_transpose_f64(t: &Thunk, base: *mut u8) {
    let Thunk::TransposeF64 {
        src,
        dst,
        in_total,
        out_dims,
        in_strides,
    } = t
    else {
        unreachable!()
    };
    unsafe {
        let inp = sl_f64(*src, base, *in_total as usize);
        let out_total: usize = out_dims.iter().map(|d| *d as usize).product();
        let out = sl_mut_f64(*dst, base, out_total);
        transpose_walk_f64(inp, out, out_dims, in_strides);
    }
}

#[inline(always)]
pub(crate) fn exec_activation_f64(t: &Thunk, base: *mut u8) {
    let Thunk::ActivationF64 {
        src,
        dst,
        len,
        kind,
    } = t
    else {
        unreachable!()
    };
    {
        let len = *len as usize;
        unsafe {
            let inp = sl_f64(*src, base, len);
            let out = sl_mut_f64(*dst, base, len);
            if crate::pool::should_parallelize(len) {
                use rayon::prelude::*;
                let n = crate::pool::chunk_floor(len).max(1);
                out.par_chunks_mut(n)
                    .zip(inp.par_chunks(n))
                    .for_each(|(o, i)| apply_activation_f64(i, o, *kind));
            } else {
                apply_activation_f64(inp, out, *kind);
            }
        }
    }
}

/// `d[i] = f(l[i], r[i])`.
#[inline(always)]
fn binary_f64_same(d: &mut [f64], l: &[f64], r: &[f64], f: impl Fn(f64, f64) -> f64 + Sync) {
    let len = d.len();
    if crate::pool::should_parallelize(len) {
        use rayon::prelude::*;
        let n = crate::pool::chunk_floor(len).max(1);
        d.par_chunks_mut(n)
            .zip(l.par_chunks(n))
            .zip(r.par_chunks(n))
            .for_each(|((o, a), b)| {
                for ((o, a), b) in o.iter_mut().zip(a).zip(b) {
                    *o = f(*a, *b);
                }
            });
    } else {
        for ((o, a), b) in d.iter_mut().zip(l).zip(r) {
            *o = f(*a, *b);
        }
    }
}

/// The offset into a strided operand of output row `row`, the last axis
/// excluded: each output row is one walk along that axis.
#[inline(always)]
fn row_offset(mut row: usize, dims: &[u32], strides: &[u32]) -> usize {
    let mut off = 0;
    for ax in (0..dims.len() - 1).rev() {
        let sz = dims[ax] as usize;
        off += (row % sz) * strides[ax] as usize;
        row /= sz;
    }
    off
}

/// `f` over a NumPy-style broadcast: row by row, so the index arithmetic is
/// per row and the common last-axis strides (0 or 1) run as plain loops.
#[inline(always)]
pub(crate) fn binary_f64_broadcast(
    d: &mut [f64],
    l: &[f64],
    r: &[f64],
    dims: &[u32],
    ls: &[u32],
    rs: &[u32],
    f: impl Fn(f64, f64) -> f64 + Sync,
) {
    let len = d.len();
    let rank = dims.len();
    let inner = dims[rank - 1] as usize;
    if len == 0 || inner == 0 {
        return;
    }
    let (sl, sr) = (ls[rank - 1] as usize, rs[rank - 1] as usize);
    let one_row = |k: usize, o: &mut [f64]| {
        let (lb, rb) = (row_offset(k, dims, ls), row_offset(k, dims, rs));
        match (sl, sr) {
            (1, 1) => {
                for ((o, a), b) in o.iter_mut().zip(&l[lb..]).zip(&r[rb..]) {
                    *o = f(*a, *b);
                }
            }
            (0, 1) => {
                let a = l[lb];
                for (o, b) in o.iter_mut().zip(&r[rb..]) {
                    *o = f(a, *b);
                }
            }
            (1, 0) => {
                let b = r[rb];
                for (o, a) in o.iter_mut().zip(&l[lb..]) {
                    *o = f(*a, b);
                }
            }
            _ => {
                for (i, o) in o.iter_mut().enumerate() {
                    *o = f(l[lb + i * sl], r[rb + i * sr]);
                }
            }
        }
    };
    if crate::pool::should_parallelize(len) {
        use rayon::prelude::*;
        d.par_chunks_mut(inner)
            .with_min_len((crate::pool::chunk_floor(len) / inner).max(1))
            .enumerate()
            .for_each(|(k, o)| one_row(k, o));
    } else {
        for (k, o) in d.chunks_mut(inner).enumerate() {
            one_row(k, o);
        }
    }
}

#[inline(always)]
pub(crate) fn exec_binary_full_f64(t: &Thunk, base: *mut u8) {
    let Thunk::BinaryFullF64 {
        lhs,
        rhs,
        dst,
        len,
        lhs_len,
        rhs_len,
        op,
        out_dims_bcast,
        bcast_lhs_strides,
        bcast_rhs_strides,
    } = t
    else {
        unreachable!()
    };
    {
        let len = *len as usize;
        let lhs_len = *lhs_len as usize;
        let rhs_len = *rhs_len as usize;
        unsafe {
            let l = sl_f64(*lhs, base, lhs_len);
            let r = sl_f64(*rhs, base, rhs_len);
            let d = sl_mut_f64(*dst, base, len);
            // the operator chosen once, not per element
            macro_rules! with_op {
                ($run:ident) => {
                    match *op {
                        BinaryOp::Add => $run!(|a: f64, b: f64| a + b),
                        BinaryOp::Sub => $run!(|a: f64, b: f64| a - b),
                        BinaryOp::Mul => $run!(|a: f64, b: f64| a * b),
                        BinaryOp::Div => $run!(|a: f64, b: f64| a / b),
                        other => $run!(|a: f64, b: f64| binary_op_f64(other, a, b)),
                    }
                };
            }
            if lhs_len == len && rhs_len == len {
                macro_rules! run {
                    ($f:expr) => {
                        binary_f64_same(d, l, r, $f)
                    };
                }
                with_op!(run);
            } else if !out_dims_bcast.is_empty() {
                // Shape-aware broadcast path: correct for
                // arbitrary NumPy-style broadcasts including
                // bidirectional `[N,1] op [1,S]`.
                macro_rules! run {
                    ($f:expr) => {
                        binary_f64_broadcast(
                            d,
                            l,
                            r,
                            out_dims_bcast,
                            bcast_lhs_strides,
                            bcast_rhs_strides,
                            $f,
                        )
                    };
                }
                with_op!(run);
            } else {
                // Fallback: legacy modulo path (preserved for
                // dynamic-shape graphs where strides can't be
                // precomputed). Only correct for scalar /
                // last-axis broadcast.
                for i in 0..len {
                    d[i] = binary_op_f64(*op, l[i % lhs_len], r[i % rhs_len]);
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_binary_full_c64(t: &Thunk, base: *mut u8) {
    let Thunk::BinaryFullC64 {
        lhs,
        rhs,
        dst,
        len,
        lhs_len,
        rhs_len,
        op,
        out_dims_bcast,
        bcast_lhs_strides,
        bcast_rhs_strides,
    } = t
    else {
        unreachable!()
    };
    {
        // Complex element layout: [re_0, im_0, re_1, im_1, ...]
        // Underlying f32 buffer length is 2·N (N = complex
        // element count). All offsets are byte offsets; the
        // `sl` helper reads as f32 starting at the byte
        // offset, so f32-length = 2·complex-len.
        let n_out = *len as usize;
        let n_l = *lhs_len as usize;
        let n_r = *rhs_len as usize;
        unsafe {
            let l = sl(*lhs, base, 2 * n_l);
            let r = sl(*rhs, base, 2 * n_r);
            let d = sl_mut(*dst, base, 2 * n_out);
            let do_c64 = |a_re: f32, a_im: f32, b_re: f32, b_im: f32| -> (f32, f32) {
                match op {
                    BinaryOp::Add => (a_re + b_re, a_im + b_im),
                    BinaryOp::Sub => (a_re - b_re, a_im - b_im),
                    BinaryOp::Mul => (a_re * b_re - a_im * b_im, a_re * b_im + a_im * b_re),
                    BinaryOp::Div => {
                        let denom = b_re * b_re + b_im * b_im;
                        (
                            (a_re * b_re + a_im * b_im) / denom,
                            (a_im * b_re - a_re * b_im) / denom,
                        )
                    }
                    BinaryOp::Max
                    | BinaryOp::Min
                    | BinaryOp::Pow
                    | BinaryOp::Mod
                    | BinaryOp::BitAnd
                    | BinaryOp::BitOr
                    | BinaryOp::BitXor
                    | BinaryOp::Shl
                    | BinaryOp::Shr
                    | BinaryOp::Atan2 => {
                        unreachable!("C64 max/min/pow/mod/bitwise/atan2 rejected at lowering")
                    }
                }
            };
            if n_l == n_out && n_r == n_out {
                for i in 0..n_out {
                    let (re, im) = do_c64(l[2 * i], l[2 * i + 1], r[2 * i], r[2 * i + 1]);
                    d[2 * i] = re;
                    d[2 * i + 1] = im;
                }
            } else if !out_dims_bcast.is_empty() {
                // Strided complex broadcast: strides are in
                // *complex element* units; multiply by 2 when
                // indexing into the f32 buffer.
                let rank = out_dims_bcast.len();
                let mut coords = vec![0u32; rank];
                for i in 0..n_out {
                    let mut rem = i;
                    for ax in (0..rank).rev() {
                        let sz = out_dims_bcast[ax] as usize;
                        coords[ax] = (rem % sz) as u32;
                        rem /= sz;
                    }
                    let mut li: usize = 0;
                    let mut ri: usize = 0;
                    for ax in 0..rank {
                        li += coords[ax] as usize * bcast_lhs_strides[ax] as usize;
                        ri += coords[ax] as usize * bcast_rhs_strides[ax] as usize;
                    }
                    let (re, im) = do_c64(l[2 * li], l[2 * li + 1], r[2 * ri], r[2 * ri + 1]);
                    d[2 * i] = re;
                    d[2 * i + 1] = im;
                }
            } else {
                // Modulo fallback (scalar / last-axis broadcast).
                for i in 0..n_out {
                    let li = if n_l == 1 { 0 } else { i % n_l };
                    let ri = if n_r == 1 { 0 } else { i % n_r };
                    let (re, im) = do_c64(l[2 * li], l[2 * li + 1], r[2 * ri], r[2 * ri + 1]);
                    d[2 * i] = re;
                    d[2 * i + 1] = im;
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_activation_c64(t: &Thunk, base: *mut u8) {
    let Thunk::ActivationC64 {
        src,
        dst,
        len,
        kind,
    } = t
    else {
        unreachable!()
    };
    {
        let n = *len as usize;
        unsafe {
            let s = sl(*src, base, 2 * n);
            let d = sl_mut(*dst, base, 2 * n);
            for i in 0..n {
                let a = s[2 * i];
                let b = s[2 * i + 1];
                let (re, im) = match kind {
                    Activation::Neg => (-a, -b),
                    Activation::Exp => {
                        // exp(a + bi) = e^a · (cos b + i·sin b)
                        let ea = a.exp();
                        (ea * b.cos(), ea * b.sin())
                    }
                    Activation::Log => {
                        // log(z) = log|z| + i·arg(z), principal branch
                        let r = (a * a + b * b).sqrt();
                        (r.ln(), b.atan2(a))
                    }
                    Activation::Sqrt => {
                        // sqrt(a+bi) = sqrt((|z|+a)/2) + sign(b)·i·sqrt((|z|-a)/2)
                        // Principal branch; for b == 0 and a < 0 returns +i·sqrt(|a|).
                        let r = (a * a + b * b).sqrt();
                        let re = ((r + a) * 0.5).max(0.0).sqrt();
                        let im_mag = ((r - a) * 0.5).max(0.0).sqrt();
                        let im = if b >= 0.0 { im_mag } else { -im_mag };
                        (re, im)
                    }
                    _ => unreachable!("non-C64 activation kind survived lowering"),
                };
                d[2 * i] = re;
                d[2 * i + 1] = im;
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_gather(t: &Thunk, base: *mut u8) {
    let Thunk::Gather {
        table,
        table_len,
        idx,
        dst,
        num_idx,
        trailing,
        idx_i64,
        table_bytes,
        table_half,
    } = t
    else {
        unreachable!()
    };
    {
        let (ni, tr) = (*num_idx as usize, *trailing as usize);
        let rows = *table_len as usize / tr.max(1);
        unsafe {
            if *table_half != 0 {
                // A packed half table: each row widened as it is copied.
                let tab = sl_typed::<u16>(*table, base, *table_len as usize);
                let out = sl_mut(*dst, base, ni * tr);
                let bf16 = *table_half == 2;
                let row_of = |i: usize| -> usize {
                    if *idx_i64 != 0 {
                        sl_i64(*idx, base, ni)[i].max(0) as usize
                    } else {
                        sl(*idx, base, ni)[i] as usize
                    }
                };
                for i in 0..ni {
                    let row = row_of(i);
                    if row < rows {
                        let src = &tab[row * tr..(row + 1) * tr];
                        let dst = &mut out[i * tr..(i + 1) * tr];
                        for (d, &h) in dst.iter_mut().zip(src) {
                            *d = if bf16 {
                                half::bf16::from_bits(h).to_f32()
                            } else {
                                half::f16::from_bits(h).to_f32()
                            };
                        }
                    }
                }
                return;
            }
            // Out-of-range rows leave the output untouched; negative
            // indices clamp to row 0.
            let id_f32 = sl(*idx, base, ni);
            let id_i64 = (*idx_i64 != 0).then(|| sl_i64(*idx, base, ni));
            let row_of = |i: usize| match id_i64 {
                Some(ids) => ids[i].max(0) as usize,
                None => id_f32[i] as usize,
            };
            if *table_bytes == 8 {
                let tab = sl_i64(*table, base, *table_len as usize);
                let out = sl_mut_i64(*dst, base, ni * tr);
                gather_rows(tab, out, ni, tr, row_of);
            } else {
                let tab = sl(*table, base, *table_len as usize);
                let out = sl_mut(*dst, base, ni * tr);
                gather_rows(tab, out, ni, tr, row_of);
            }
        }
    }
}

/// `out[i] = tab[row_of(i)]` over rows of `tr` elements. Short rows copy as
/// fixed-size arrays: a `memcpy` call per 32–64 B row costs more than the
/// copy (bispectrum gathers: 4096 rows of 16 floats).
#[inline(always)]
fn gather_rows<T: Copy>(
    tab: &[T],
    out: &mut [T],
    ni: usize,
    tr: usize,
    row_of: impl Fn(usize) -> usize,
) {
    fn fixed<T: Copy, const N: usize>(
        tab: &[T],
        out: &mut [T],
        ni: usize,
        row_of: impl Fn(usize) -> usize,
    ) {
        let tab = tab.as_chunks::<N>().0;
        for (i, o) in out.as_chunks_mut::<N>().0[..ni].iter_mut().enumerate() {
            if let Some(src) = tab.get(row_of(i)) {
                *o = *src;
            }
        }
    }
    match tr {
        1 => fixed::<T, 1>(tab, out, ni, row_of),
        2 => fixed::<T, 2>(tab, out, ni, row_of),
        4 => fixed::<T, 4>(tab, out, ni, row_of),
        8 => fixed::<T, 8>(tab, out, ni, row_of),
        16 => fixed::<T, 16>(tab, out, ni, row_of),
        32 => fixed::<T, 32>(tab, out, ni, row_of),
        _ => {
            let rows = tab.len() / tr.max(1);
            for i in 0..ni {
                let row = row_of(i);
                if row < rows {
                    out[i * tr..(i + 1) * tr].copy_from_slice(&tab[row * tr..(row + 1) * tr]);
                }
            }
        }
    }
}

/// Elements below which a one-instruction activation stays on one thread.
const CHEAP_ELEMENTWISE_PAR_FLOOR: usize = 1 << 20;

#[inline(always)]
fn relu_f32(x: f32) -> f32 {
    x.max(0.0)
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + crate::vmath::exp_poly(-x))
}

fn elu_f32(x: f32) -> f32 {
    if x > 0.0 {
        x
    } else {
        crate::vmath::exp_poly(x) - 1.0
    }
}

/// The per-element function `ActivationInPlace` applies for `act`, for a kernel that applies it
/// in its own store (the same function, so the fused result is bit-identical). `None` for the
/// activations computed by whole-slice kernels.
pub(crate) fn activation_epilogue(act: Activation) -> Option<fn(f32) -> f32> {
    match act {
        Activation::Relu => Some(relu_f32),
        Activation::Sigmoid => Some(sigmoid_f32),
        Activation::Elu => Some(elu_f32),
        _ => None,
    }
}

pub(crate) fn exec_activation_in_place(t: &Thunk, base: *mut u8) {
    let Thunk::ActivationInPlace { data, len, act } = t else {
        unreachable!()
    };
    {
        let len = *len as usize;
        unsafe {
            let d = sl_mut(*data, base, len);
            // Serial scalar transcendentals were a per-op cost for models heavy in
            // tanh/sigmoid/exp (LSTM/GRU gates, vocoders). Apply elementwise in
            // parallel for large tensors (bit-exact — elements independent), mirroring
            // the already-parallel Gelu/Silu kernels. `should_parallelize` guards the
            // small case so tiny activations stay serial (no dispatch overhead).
            // One-instruction ops (ReLU, negate, abs) are a pure memory pass:
            // a 32×4096 FFN activation is ~20 µs on one core, where waking
            // the pool cost ~200 µs on a loaded machine. They split only
            // past 1 M elements; everything else keeps `should_parallelize`.
            let cheap = matches!(act, Activation::Relu | Activation::Neg | Activation::Abs);
            let par = if cheap {
                len >= CHEAP_ELEMENTWISE_PAR_FLOOR && crate::pool::num_threads() > 1
            } else {
                crate::pool::should_parallelize(len)
            };
            macro_rules! apply {
                ($f:expr) => {{
                    let f = $f;
                    if par {
                        // One chunk per worker, not rayon's per-element split.
                        use rayon::prelude::*;
                        d.par_chunks_mut(crate::pool::chunk_floor(len))
                            .for_each(|c| c.iter_mut().for_each(|v| *v = f(*v)));
                    } else {
                        for v in d.iter_mut() {
                            *v = f(*v);
                        }
                    }
                }};
            }
            match act {
                Activation::Gelu => crate::kernels::par_gelu_inplace(d),
                Activation::GeluApprox => crate::kernels::par_gelu_approx_inplace(d),
                Activation::Silu => crate::kernels::par_silu_inplace(d),
                Activation::Relu => apply!(relu_f32),
                // These five used a libm call per element while their siblings
                // (Tanh/Exp above, Gelu/Silu via `kernels`) all run polynomial
                // arms unconditionally. Matching them removes the call and lets
                // the loop vectorize on every arch.
                Activation::Sigmoid => apply!(sigmoid_f32),
                Activation::Tanh => crate::vmath::vvtanhf_hot_inplace(d),
                Activation::Exp => crate::vmath::vvexpf_hot_inplace(d),
                Activation::Log => crate::vmath::vvlogf_inplace(d),
                Activation::Sqrt => crate::vmath::vvsqrtf_inplace(d),
                Activation::Rsqrt => crate::vmath::vvrsqrtf_inplace(d),
                Activation::Neg => apply!(|x: f32| -x),
                Activation::Abs => apply!(|x: f32| x.abs()),
                Activation::Round => apply!(|x: f32| x.round_ties_even()),
                // Range-guarded fast arms: they fall back to libm for
                // arguments too large to reduce in f32, so defaulting them on
                // cannot trade accuracy for speed behind the caller's back.
                Activation::Sin => crate::vmath::vvsinf_fast_inplace(d),
                Activation::Cos => crate::vmath::vvcosf_fast_inplace(d),
                Activation::Tan => crate::vmath::vvtanf_fast_inplace(d),
                Activation::Atan => crate::vmath::vvatanf_fast_inplace(d),
                Activation::Recip => crate::vmath::vvrecf_inplace(d),
                Activation::Floor => apply!(|x: f32| x.floor()),
                Activation::Trunc => apply!(|x: f32| x.trunc()),
                Activation::Ceil => apply!(|x: f32| x.ceil()),
                Activation::Sign => {
                    apply!(|x: f32| if x > 0.0 {
                        1.0
                    } else if x < 0.0 {
                        -1.0
                    } else {
                        0.0
                    })
                }
                Activation::Softplus => apply!(crate::vmath::softplus_poly),
                Activation::Elu => apply!(elu_f32),
                Activation::Erf => apply!(|x: f32| erf_f32(x)),
                Activation::HardSwish => apply!(|x: f32| x * (x + 3.0).clamp(0.0, 6.0) / 6.0),
                Activation::HardSigmoid => apply!(|x: f32| (x / 6.0 + 0.5).clamp(0.0, 1.0)),
                Activation::Mish => {
                    apply!(|x: f32| x * crate::vmath::tanh_poly(crate::vmath::softplus_poly(x)))
                }
                Activation::Softsign => apply!(|x: f32| x / (1.0 + x.abs())),
                Activation::LogSigmoid => {
                    apply!(|x: f32| x.min(0.0)
                        - crate::vmath::ln_1p_poly(crate::vmath::exp_poly(-x.abs())))
                }
            }
        }
    }
}

#[inline(always)]
/// In-place KV-cache append — one row write, independent of context length.
///
/// The output aliases `dst` (the planner gives it the cache's slot), so there
/// is nothing to copy but the row itself. `outer == 1` is the common
/// `[1, seq, heads*dim]` cache, which reduces to a single `copy_from_slice`.
pub(crate) fn exec_kv_append(t: &Thunk, base: *mut u8) {
    let Thunk::KvAppend {
        src,
        dst,
        outer,
        seq_cap,
        pos,
        inner_bytes,
    } = t
    else {
        unreachable!()
    };
    let (outer, seq_cap, pos, inner_bytes) = (
        *outer as usize,
        *seq_cap as usize,
        *pos as usize,
        *inner_bytes as usize,
    );
    if inner_bytes == 0 || outer == 0 || pos >= seq_cap {
        // `pos >= seq_cap` would write past the cache. Refuse rather than
        // corrupt a neighbouring tensor: the row is dropped and the model
        // degrades visibly, instead of silently scribbling on the arena.
        return;
    }
    unsafe {
        let row = base.add(*src);
        let cache = base.add(*dst);
        if outer == 1 {
            // The common `[1, seq, heads*dim]` cache: one contiguous memcpy.
            std::ptr::copy_nonoverlapping(row, cache.add(pos * inner_bytes), inner_bytes);
        } else {
            let stride = seq_cap * inner_bytes;
            for o in 0..outer {
                std::ptr::copy_nonoverlapping(
                    row.add(o * inner_bytes),
                    cache.add(o * stride + pos * inner_bytes),
                    inner_bytes,
                );
            }
        }
    }
}

/// [`Thunk::DynamicUpdateSlice`]: the rows at the runtime `start`, in place.
pub(crate) fn exec_dynamic_update_slice(t: &Thunk, base: *mut u8) {
    let Thunk::DynamicUpdateSlice {
        src,
        dst,
        start,
        start_dtype,
        outer,
        extent,
        rows,
        row_bytes,
    } = t
    else {
        unreachable!()
    };
    let (outer, extent, rows, row_bytes) = (
        *outer as usize,
        *extent as usize,
        *rows as usize,
        *row_bytes as usize,
    );
    if rows == 0 || row_bytes == 0 || rows > extent {
        return;
    }
    let at = unsafe {
        let p = base.add(*start);
        match start_dtype {
            rlx_ir::DType::F32 => (p as *const f32).read_unaligned() as i64,
            rlx_ir::DType::F64 => (p as *const f64).read_unaligned() as i64,
            rlx_ir::DType::I32 => i64::from((p as *const i32).read_unaligned()),
            rlx_ir::DType::U32 => i64::from((p as *const u32).read_unaligned()),
            rlx_ir::DType::I64 => (p as *const i64).read_unaligned(),
            other => panic!("dynamic_update_slice: start of dtype {other:?}"),
        }
    };
    // Clamped, as JAX clamps: the rows always land inside the operand.
    let at = at.clamp(0, (extent - rows) as i64) as usize;
    let span = rows * row_bytes;
    unsafe {
        let from = base.add(*src);
        let to = base.add(*dst);
        for o in 0..outer {
            std::ptr::copy(
                from.add(o * span),
                to.add(o * extent * row_bytes + at * row_bytes),
                span,
            );
        }
    }
}

pub(crate) fn exec_concat(t: &Thunk, base: *mut u8) {
    let Thunk::Concat {
        dst,
        outer,
        inner,
        total_axis,
        inputs,
    } = t
    else {
        unreachable!()
    };
    {
        let outer = *outer as usize;
        let inner = *inner as usize;
        let total_axis = *total_axis as usize;
        let row_stride = total_axis * inner;
        let out_total = outer * row_stride;
        unsafe {
            let out = sl_mut(*dst, base, out_total);
            let mut cum: usize = 0;
            for (src_off, in_axis, in_numel) in inputs {
                // an empty operand (a cache before its first row) adds nothing,
                // and its arena offset is not a real slot: reading it overflowed
                if *in_axis == 0 || *in_numel == 0 {
                    continue;
                }
                let in_axis = *in_axis as usize;
                let copy_per_row = in_axis * inner;
                let dst_col_off = cum * inner;
                let numel = (*in_numel as usize).max(1);
                // An input whose arena slot overlaps the destination has to be
                // staged first.
                //
                // Concat's destination is *wider* than its source, so the write
                // cursor advances by `row_stride` while the read cursor advances
                // by `copy_per_row`. Writing row 0 therefore lands on top of the
                // bytes a later row still has to read, and the result is a
                // contiguous band of corrupted rows across every column. Arena
                // slot reuse makes the overlap routine — a concat whose operand
                // died at the concat itself is free to be given the concat's own
                // output slot — and it is deterministic per plan, so it looks
                // like a planner bug until you notice it moves with the arena
                // assignment rather than with thread scheduling.
                let d0 = *dst;
                let d1 = d0 + out_total * 4;
                let s0 = *src_off;
                let s1 = s0 + numel * 4;
                let staged: Option<Vec<f32>> =
                    (s0 < d1 && d0 < s1).then(|| sl(*src_off, base, numel).to_vec());
                let inp = match &staged {
                    Some(v) => v.as_slice(),
                    None => sl(*src_off, base, numel),
                };
                concat_copy_rows_f32(
                    out,
                    inp,
                    outer,
                    copy_per_row,
                    row_stride,
                    dst_col_off,
                    *in_numel as usize,
                );
                cum += in_axis;
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_concat_f64(t: &Thunk, base: *mut u8) {
    let Thunk::ConcatF64 {
        dst,
        outer,
        inner,
        total_axis,
        inputs,
    } = t
    else {
        unreachable!()
    };
    {
        let outer = *outer as usize;
        let inner = *inner as usize;
        let total_axis = *total_axis as usize;
        let row_stride = total_axis * inner;
        let out_total = outer * row_stride;
        unsafe {
            let out = sl_mut_f64(*dst, base, out_total);
            let mut cum: usize = 0;
            for (src_off, in_axis, in_numel) in inputs {
                // an empty operand (a cache before its first row) adds nothing,
                // and its arena offset is not a real slot: reading it overflowed
                if *in_axis == 0 || *in_numel == 0 {
                    continue;
                }
                let in_axis = *in_axis as usize;
                let copy_per_row = in_axis * inner;
                let dst_col_off = cum * inner;
                let inp = sl_f64(*src_off, base, (*in_numel as usize).max(1));
                concat_copy_rows_f64(
                    out,
                    inp,
                    outer,
                    copy_per_row,
                    row_stride,
                    dst_col_off,
                    *in_numel as usize,
                );
                cum += in_axis;
            }
        }
    }
}

/// Execute [`Thunk::ConcatBytes`].
pub(crate) fn exec_concat_bytes(t: &Thunk, base: *mut u8) {
    let Thunk::ConcatBytes {
        dst,
        elem_bytes,
        outer,
        inner,
        total_axis,
        inputs,
    } = t
    else {
        unreachable!()
    };
    let (outer, inner, total_axis) = (*outer as usize, *inner as usize, *total_axis as usize);
    let row_stride = total_axis * inner;
    let out_total = outer * row_stride;
    macro_rules! go {
        ($t:ty, $copy:ident) => {{
            // Assemble in scratch so an input sharing the destination slot is safe.
            let mut tmp = vec![<$t>::default(); out_total];
            let mut cum = 0usize;
            unsafe {
                for (src_off, in_axis, in_numel) in inputs {
                    if *in_axis == 0 || *in_numel == 0 {
                        continue; // an empty operand adds nothing
                    }
                    let in_axis = *in_axis as usize;
                    let inp = sl_typed::<$t>(*src_off, base, (*in_numel as usize).max(1));
                    $copy(
                        &mut tmp,
                        inp,
                        outer,
                        in_axis * inner,
                        row_stride,
                        cum * inner,
                        *in_numel as usize,
                    );
                    cum += in_axis;
                }
                sl_mut_typed::<$t>(*dst, base, out_total).copy_from_slice(&tmp);
            }
        }};
    }
    match *elem_bytes {
        1 => go!(u8, concat_copy_rows_u8),
        _ => go!(u16, concat_copy_rows_u16),
    }
}

/// Execute [`Thunk::ConcatHalf`].
pub(crate) fn exec_concat_half(t: &Thunk, base: *mut u8) {
    let Thunk::ConcatHalf {
        dst,
        dst_kind,
        outer,
        inner,
        total_axis,
        inputs,
    } = t
    else {
        unreachable!()
    };
    let (outer, inner, total_axis) = (*outer as usize, *inner as usize, *total_axis as usize);
    let row_stride = total_axis * inner;
    let out_total = outer * row_stride;
    // Assemble in a scratch buffer: every input is read before the destination
    // is written, so an input sharing the destination's slot is safe.
    let mut tmp = vec![0f32; out_total];
    let mut cum = 0usize;
    unsafe {
        for (src_off, in_axis, in_numel, kind) in inputs {
            if *in_axis == 0 || *in_numel == 0 {
                continue; // an empty operand adds nothing
            }
            let in_axis = *in_axis as usize;
            let numel = (*in_numel as usize).max(1);
            let widened;
            let inp: &[f32] = if kind.packed() {
                widened = crate::blas::widen_half_vec(
                    sl_typed::<u16>(*src_off, base, numel),
                    *kind == HalfKind::Bf16,
                );
                &widened
            } else {
                sl(*src_off, base, numel)
            };
            concat_copy_rows_f32(
                &mut tmp,
                inp,
                outer,
                in_axis * inner,
                row_stride,
                cum * inner,
                *in_numel as usize,
            );
            cum += in_axis;
        }
        if dst_kind.packed() {
            crate::blas::round_half_into(
                &tmp,
                sl_mut_typed::<u16>(*dst, base, out_total),
                *dst_kind == HalfKind::Bf16,
            );
        } else {
            sl_mut(*dst, base, out_total).copy_from_slice(&tmp);
        }
    }
}

#[inline(always)]
pub(crate) fn exec_scatter_add(t: &Thunk, base: *mut u8) {
    let Thunk::ScatterAdd {
        updates,
        indices,
        dst,
        num_updates,
        out_dim,
        trailing,
    } = t
    else {
        unreachable!()
    };
    {
        let num_updates = *num_updates as usize;
        let out_dim = *out_dim as usize;
        let trailing = *trailing as usize;
        unsafe {
            let upd = sl(*updates, base, num_updates * trailing);
            let ids = sl(*indices, base, num_updates);
            let out = sl_mut(*dst, base, out_dim * trailing);
            // Zero the output first — semantics are accumulate-into-zeros.
            for v in out.iter_mut() {
                *v = 0.0;
            }
            for i in 0..num_updates {
                let row = ids[i] as usize;
                debug_assert!(row < out_dim, "ScatterAdd index out of range");
                let src_off = i * trailing;
                let dst_off = row * trailing;
                for j in 0..trailing {
                    out[dst_off + j] += upd[src_off + j];
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_scatter_nd(t: &Thunk, base: *mut u8) {
    let Thunk::ScatterNd {
        data,
        indices,
        updates,
        dst,
        data_shape,
        indices_shape,
        data_len,
        updates_len,
        indices_len,
        indices_i64,
        reduction,
    } = t
    else {
        unreachable!()
    };
    let data_shape: Vec<usize> = data_shape.iter().map(|&d| d as usize).collect();
    let indices_shape: Vec<usize> = indices_shape.iter().map(|&d| d as usize).collect();
    let data_len = *data_len as usize;
    let updates_len = *updates_len as usize;
    let indices_len = *indices_len as usize;
    unsafe {
        let data_s = sl(*data, base, data_len);
        let updates_s = sl(*updates, base, updates_len);
        let out = sl_mut(*dst, base, data_len);
        let idx_i64: Vec<i64> = if *indices_i64 != 0 {
            let ptr = base.add(*indices).aligned_cast::<i64>();
            std::slice::from_raw_parts(ptr, indices_len).to_vec()
        } else {
            sl(*indices, base, indices_len)
                .iter()
                .map(|&x| x as i64)
                .collect()
        };
        let (offsets, slice) =
            crate::onnx_indexing::scatter_nd_dst_offsets(&data_shape, &idx_i64, &indices_shape);
        crate::onnx_indexing::scatter_nd_into_f32(
            data_s, updates_s, out, &offsets, slice, *reduction,
        );
    }
}

fn load_indices_i64(base: *mut u8, off: usize, len: usize, as_i64: u8) -> Vec<i64> {
    unsafe {
        if as_i64 != 0 {
            let ptr = base.add(off).aligned_cast::<i64>();
            std::slice::from_raw_parts(ptr, len).to_vec()
        } else {
            sl(off, base, len).iter().map(|&x| x as i64).collect()
        }
    }
}

#[inline(always)]
pub(crate) fn exec_scatter_elements(t: &Thunk, base: *mut u8) {
    let Thunk::ScatterElements {
        data,
        indices,
        updates,
        dst,
        data_shape,
        indices_shape,
        data_len,
        updates_len,
        indices_len,
        indices_i64,
        axis,
        reduction,
    } = t
    else {
        unreachable!()
    };
    let data_shape: Vec<usize> = data_shape.iter().map(|&d| d as usize).collect();
    let idx_shape: Vec<usize> = indices_shape.iter().map(|&d| d as usize).collect();
    unsafe {
        let data_s = sl(*data, base, *data_len as usize);
        let updates_s = sl(*updates, base, *updates_len as usize);
        let out = sl_mut(*dst, base, *data_len as usize);
        let idx = load_indices_i64(base, *indices, *indices_len as usize, *indices_i64);
        crate::onnx_indexing::scatter_elements_f32(
            data_s,
            updates_s,
            &idx,
            out,
            &data_shape,
            &idx_shape,
            *axis,
            *reduction,
        );
    }
}

#[inline(always)]
pub(crate) fn exec_gather_nd(t: &Thunk, base: *mut u8) {
    let Thunk::GatherNd {
        data,
        indices,
        dst,
        data_shape,
        indices_shape,
        data_len,
        indices_len,
        out_len,
        indices_i64,
        batch_dims,
    } = t
    else {
        unreachable!()
    };
    let data_shape: Vec<usize> = data_shape.iter().map(|&d| d as usize).collect();
    let indices_shape: Vec<usize> = indices_shape.iter().map(|&d| d as usize).collect();
    unsafe {
        let data_s = sl(*data, base, *data_len as usize);
        let out = sl_mut(*dst, base, *out_len as usize);
        let idx = load_indices_i64(base, *indices, *indices_len as usize, *indices_i64);
        let (offsets, slice) = crate::onnx_indexing::gather_nd_src_offsets(
            &data_shape,
            &idx,
            &indices_shape,
            (*batch_dims).max(0) as usize,
        );
        for (t, &off) in offsets.iter().enumerate() {
            let d0 = t * slice;
            for j in 0..slice {
                if let (Some(&s), Some(d)) = (data_s.get(off + j), out.get_mut(d0 + j)) {
                    *d = s;
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_gather_elements(t: &Thunk, base: *mut u8) {
    let Thunk::GatherElements {
        data,
        indices,
        dst,
        data_shape,
        indices_shape,
        data_len,
        indices_len,
        out_len,
        indices_i64,
        data_elem_bytes,
        axis,
    } = t
    else {
        unreachable!()
    };
    let data_shape: Vec<usize> = data_shape.iter().map(|&d| d as usize).collect();
    let indices_shape: Vec<usize> = indices_shape.iter().map(|&d| d as usize).collect();
    let elem_bytes = (*data_elem_bytes as usize).max(1);
    unsafe {
        let idx = load_indices_i64(base, *indices, *indices_len as usize, *indices_i64);
        if elem_bytes == 4 {
            // Fast path preserves the (well-tested) f32 element copy.
            let data_s = sl(*data, base, *data_len as usize);
            let out = sl_mut(*dst, base, *out_len as usize);
            crate::onnx_indexing::gather_elements_f32(
                data_s,
                &idx,
                out,
                &data_shape,
                &indices_shape,
                *axis,
            );
        } else {
            // Dtype-agnostic byte copy for I64/I8/… data (e.g. int64 token ids).
            let data_b =
                std::slice::from_raw_parts(base.add(*data), *data_len as usize * elem_bytes);
            let out_b =
                std::slice::from_raw_parts_mut(base.add(*dst), *out_len as usize * elem_bytes);
            crate::onnx_indexing::gather_elements_bytes(
                data_b,
                &idx,
                out_b,
                &data_shape,
                &indices_shape,
                *axis,
                elem_bytes,
            );
        }
    }
}

#[inline(always)]
pub(crate) fn exec_relu_backward(t: &Thunk, base: *mut u8) {
    let Thunk::ReluBackward { x, dy, dx, len } = t else {
        unreachable!()
    };
    {
        let len = *len as usize;
        unsafe {
            let xs = sl(*x, base, len);
            let dys = sl(*dy, base, len);
            let out = sl_mut(*dx, base, len);
            if fast_conv_enabled() && crate::pool::should_parallelize(len) {
                let oa = out.as_mut_ptr() as usize;
                crate::pool::par_for(len, crate::pool::chunk_floor(len), &|off, cnt| {
                    for i in off..off + cnt {
                        *((oa as *mut f32).add(i)) = if xs[i] > 0.0 { dys[i] } else { 0.0 };
                    }
                });
            } else {
                for i in 0..len {
                    out[i] = if xs[i] > 0.0 { dys[i] } else { 0.0 };
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_relu_backward_f64(t: &Thunk, base: *mut u8) {
    let Thunk::ReluBackwardF64 { x, dy, dx, len } = t else {
        unreachable!()
    };
    {
        let len = *len as usize;
        unsafe {
            let xs = sl_f64(*x, base, len);
            let dys = sl_f64(*dy, base, len);
            let out = sl_mut_f64(*dx, base, len);
            for i in 0..len {
                out[i] = if xs[i] > 0.0 { dys[i] } else { 0.0 };
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_activation_backward(t: &Thunk, base: *mut u8) {
    let Thunk::ActivationBackward {
        x,
        dy,
        dx,
        len,
        kind,
    } = t
    else {
        unreachable!()
    };
    {
        let len = *len as usize;
        unsafe {
            let xs = sl(*x, base, len);
            let dys = sl(*dy, base, len);
            let out = sl_mut(*dx, base, len);
            activation_backward_kernel(*kind, xs, dys, out);
        }
    }
}

#[inline(always)]
pub(crate) fn exec_activation_backward_f64(t: &Thunk, base: *mut u8) {
    let Thunk::ActivationBackwardF64 {
        x,
        dy,
        dx,
        len,
        kind,
    } = t
    else {
        unreachable!()
    };
    {
        let len = *len as usize;
        unsafe {
            let xs = sl_f64(*x, base, len);
            let dys = sl_f64(*dy, base, len);
            let out = sl_mut_f64(*dx, base, len);
            activation_backward_kernel_f64(*kind, xs, dys, out);
        }
    }
}

#[inline(always)]
pub(crate) fn exec_gather_backward(t: &Thunk, base: *mut u8) {
    let Thunk::GatherBackward {
        dy,
        indices,
        dst,
        outer,
        axis_dim,
        num_idx,
        trailing,
    } = t
    else {
        unreachable!()
    };
    {
        let (outer, axis_dim, num_idx, trailing) = (
            *outer as usize,
            *axis_dim as usize,
            *num_idx as usize,
            *trailing as usize,
        );
        unsafe {
            let dys = sl(*dy, base, outer * num_idx * trailing);
            let ids = sl(*indices, base, num_idx);
            let out = sl_mut(*dst, base, outer * axis_dim * trailing);
            for v in out.iter_mut() {
                *v = 0.0;
            }
            crate::training_bwd::gather_axis_backward(
                dys, ids, out, outer, axis_dim, num_idx, trailing,
            );
        }
    }
}

#[inline(always)]
pub(crate) fn exec_gather_axis(t: &Thunk, base: *mut u8) {
    let Thunk::GatherAxis {
        table,
        idx,
        dst,
        outer,
        axis_dim,
        num_idx,
        trailing,
        idx_i64,
        table_bytes,
    } = t
    else {
        unreachable!()
    };
    {
        let outer = *outer as usize;
        let axis_dim = *axis_dim as usize;
        let num_idx = *num_idx as usize;
        let trailing = *trailing as usize;
        unsafe {
            if *table_bytes == 8 {
                let tab = sl_i64(*table, base, outer * axis_dim * trailing);
                let out = sl_mut_i64(*dst, base, outer * num_idx * trailing);
                for o in 0..outer {
                    let tab_outer = o * axis_dim * trailing;
                    let out_outer = o * num_idx * trailing;
                    if *idx_i64 != 0 {
                        let ids = sl_i64(*idx, base, num_idx);
                        for k in 0..num_idx {
                            let row = ids[k].max(0) as usize;
                            if row < axis_dim {
                                let tab_row = tab_outer + row * trailing;
                                let out_row = out_outer + k * trailing;
                                out[out_row..out_row + trailing]
                                    .copy_from_slice(&tab[tab_row..tab_row + trailing]);
                            }
                        }
                    } else {
                        let ids = sl(*idx, base, num_idx);
                        for k in 0..num_idx {
                            let row = ids[k] as usize;
                            if row < axis_dim {
                                let tab_row = tab_outer + row * trailing;
                                let out_row = out_outer + k * trailing;
                                out[out_row..out_row + trailing]
                                    .copy_from_slice(&tab[tab_row..tab_row + trailing]);
                            }
                        }
                    }
                }
            } else {
                let tab = sl(*table, base, outer * axis_dim * trailing);
                let out = sl_mut(*dst, base, outer * num_idx * trailing);
                for o in 0..outer {
                    let tab_outer = o * axis_dim * trailing;
                    let out_outer = o * num_idx * trailing;
                    if *idx_i64 != 0 {
                        let ids = sl_i64(*idx, base, num_idx);
                        for k in 0..num_idx {
                            let row = ids[k].max(0) as usize;
                            if row < axis_dim {
                                let tab_row = tab_outer + row * trailing;
                                let out_row = out_outer + k * trailing;
                                out[out_row..out_row + trailing]
                                    .copy_from_slice(&tab[tab_row..tab_row + trailing]);
                            }
                        }
                    } else {
                        let ids = sl(*idx, base, num_idx);
                        for k in 0..num_idx {
                            let row = ids[k] as usize;
                            if row < axis_dim {
                                let tab_row = tab_outer + row * trailing;
                                let out_row = out_outer + k * trailing;
                                out[out_row..out_row + trailing]
                                    .copy_from_slice(&tab[tab_row..tab_row + trailing]);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_reverse(t: &Thunk, base: *mut u8) {
    let Thunk::Reverse {
        src,
        dst,
        dims,
        rev_mask,
        elem_bytes,
    } = t
    else {
        unreachable!()
    };
    {
        let eb = *elem_bytes as usize;
        let rank = dims.len();
        let total: usize = dims.iter().map(|&d| d as usize).product::<usize>().max(1);
        let mut strides = vec![1usize; rank];
        for i in (0..rank.saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * dims[i + 1] as usize;
        }
        unsafe {
            let src_base = base.add(*src);
            let dst_base = base.add(*dst);
            for o in 0..total {
                let mut rem = o;
                let mut in_flat = 0usize;
                for ax in 0..rank {
                    let idx = rem / strides[ax];
                    rem %= strides[ax];
                    let in_idx = if rev_mask[ax] {
                        dims[ax] as usize - 1 - idx
                    } else {
                        idx
                    };
                    in_flat += in_idx * strides[ax];
                }
                std::ptr::copy_nonoverlapping(src_base.add(in_flat * eb), dst_base.add(o * eb), eb);
            }
        }
    }
}

/// Host-fallback entry for `Op::GatedDeltaNet` (Metal / unified memory).
/// When `state == 0`, uses a zero-initialized scratch state per batch item.
/// Batch-general reverse/flip (dtype-agnostic, byte-copy). Shared by the CPU
/// `Thunk::Reverse` arm and the Metal/WGPU host paths. `dims` is the row-major
/// input shape; `rev_mask[a]` flips axis `a`. `src`/`dst` are byte offsets.
pub unsafe fn execute_reverse(
    src: usize,
    dst: usize,
    dims: &[u32],
    rev_mask: &[bool],
    elem_bytes: usize,
    base: *mut u8,
) {
    let rank = dims.len();
    let total: usize = dims.iter().map(|&d| d as usize).product::<usize>().max(1);
    let mut strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * dims[i + 1] as usize;
    }
    unsafe {
        let src_base = base.add(src);
        let dst_base = base.add(dst);
        for o in 0..total {
            let mut rem = o;
            let mut in_flat = 0usize;
            for ax in 0..rank {
                let idx = rem / strides[ax];
                rem %= strides[ax];
                let in_idx = if rev_mask[ax] {
                    dims[ax] as usize - 1 - idx
                } else {
                    idx
                };
                in_flat += in_idx * strides[ax];
            }
            std::ptr::copy_nonoverlapping(
                src_base.add(in_flat * elem_bytes),
                dst_base.add(o * elem_bytes),
                elem_bytes,
            );
        }
    }
}

/// Output-indexed pad over the shared arena (mirrors [`execute_reverse`]).
/// Every mode is a gather from `src` to `dst`; only `Constant` positions —
/// where some axis coordinate falls outside the input — write `fill` (the
/// constant value pre-encoded in the output dtype, `elem_bytes` long).
///
/// `before[i]`/`after[i]` are the pad widths on axis `i`; the output extent is
/// `in_dims[i] + before[i] + after[i]`. Byte-generic like `execute_reverse`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn execute_pad(
    src: usize,
    dst: usize,
    in_dims: &[u32],
    before: &[u32],
    after: &[u32],
    mode: rlx_ir::PadMode,
    fill: &[u8],
    elem_bytes: usize,
    base: *mut u8,
) {
    use rlx_ir::PadMode;
    let rank = in_dims.len();
    let in_dims: Vec<usize> = in_dims.iter().map(|&d| d as usize).collect();
    let out_dims: Vec<usize> = (0..rank)
        .map(|i| in_dims[i] + before[i] as usize + after[i] as usize)
        .collect();
    let total: usize = out_dims.iter().product::<usize>().max(1);
    let mut in_strides = vec![1usize; rank];
    let mut out_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        in_strides[i] = in_strides[i + 1] * in_dims[i + 1];
        out_strides[i] = out_strides[i + 1] * out_dims[i + 1];
    }
    unsafe {
        let src_base = base.add(src);
        let dst_base = base.add(dst);
        for o in 0..total {
            let mut rem = o;
            let mut in_flat = 0usize;
            let mut is_fill = false;
            for ax in 0..rank {
                let oc = (rem / out_strides[ax]) as isize;
                rem %= out_strides[ax];
                // Unpadded axis: identity (also avoids the reflect period=0 case).
                if before[ax] == 0 && after[ax] == 0 {
                    in_flat += oc as usize * in_strides[ax];
                    continue;
                }
                let n = in_dims[ax] as isize;
                let p = oc - before[ax] as isize;
                let ic: isize = match mode {
                    PadMode::Constant(_) => {
                        if p < 0 || p >= n {
                            is_fill = true;
                            break;
                        }
                        p
                    }
                    PadMode::Replicate => p.clamp(0, n - 1),
                    PadMode::Circular => ((p % n) + n) % n,
                    PadMode::Reflect => {
                        let period = 2 * (n - 1);
                        let mut i = ((p % period) + period) % period;
                        if i >= n {
                            i = period - i;
                        }
                        i
                    }
                };
                in_flat += ic as usize * in_strides[ax];
            }
            let dptr = dst_base.add(o * elem_bytes);
            if is_fill {
                std::ptr::copy_nonoverlapping(fill.as_ptr(), dptr, elem_bytes);
            } else {
                std::ptr::copy_nonoverlapping(src_base.add(in_flat * elem_bytes), dptr, elem_bytes);
            }
        }
    }
}

/// Output-indexed strided slice over the shared arena (mirrors
/// [`execute_reverse`]). `out[..,j,..] = in[.., start + j*step, ..]` along
/// `axis` (`step` may be negative). Byte-generic.
#[allow(clippy::too_many_arguments)]
pub unsafe fn execute_slice(
    src: usize,
    dst: usize,
    in_dims: &[u32],
    axis: usize,
    start: usize,
    len: usize,
    step: i64,
    elem_bytes: usize,
    base: *mut u8,
) {
    let rank = in_dims.len();
    let in_dims: Vec<usize> = in_dims.iter().map(|&d| d as usize).collect();
    let mut out_dims = in_dims.clone();
    out_dims[axis] = len;
    let total: usize = out_dims.iter().product::<usize>().max(1);
    let mut in_strides = vec![1usize; rank];
    let mut out_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        in_strides[i] = in_strides[i + 1] * in_dims[i + 1];
        out_strides[i] = out_strides[i + 1] * out_dims[i + 1];
    }
    unsafe {
        let src_base = base.add(src);
        let dst_base = base.add(dst);
        for o in 0..total {
            let mut rem = o;
            let mut in_flat = 0usize;
            for ax in 0..rank {
                let oc = rem / out_strides[ax];
                rem %= out_strides[ax];
                let ic = if ax == axis {
                    (start as i64 + oc as i64 * step) as usize
                } else {
                    oc
                };
                in_flat += ic * in_strides[ax];
            }
            std::ptr::copy_nonoverlapping(
                src_base.add(in_flat * elem_bytes),
                dst_base.add(o * elem_bytes),
                elem_bytes,
            );
        }
    }
}

pub unsafe fn execute_gather_backward_f32(
    dy: usize,
    indices: usize,
    dst: usize,
    outer: u32,
    axis_dim: u32,
    num_idx: u32,
    trailing: u32,
    base: *mut u8,
) {
    let (outer, axis_dim, num_idx, trailing) = (
        outer as usize,
        axis_dim as usize,
        num_idx as usize,
        trailing as usize,
    );
    let out = sl_mut(dst, base, outer * axis_dim * trailing);
    out.fill(0.0);
    crate::training_bwd::gather_axis_backward(
        sl(dy, base, outer * num_idx * trailing),
        sl(indices, base, num_idx),
        out,
        outer,
        axis_dim,
        num_idx,
        trailing,
    );
}

/// Scalar activation for the fused-region interpreter. Matches the GPU region
/// kernel's math (e.g. tanh-approx GELU) so CPU/GPU region results agree.
#[inline]
pub(crate) fn region_activation_scalar(act: rlx_ir::op::Activation, x: f32) -> f32 {
    use rlx_ir::op::Activation as A;
    const GC: f32 = 0.797_884_6; // sqrt(2/pi)
    match act {
        A::Relu => x.max(0.0),
        A::Gelu | A::GeluApprox => 0.5 * x * (1.0 + (GC * (x + 0.044715 * x * x * x)).tanh()),
        A::Silu => x / (1.0 + (-x).exp()),
        A::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        A::Tanh => x.tanh(),
        A::Exp => x.exp(),
        A::Log => x.ln(),
        A::Sqrt => x.sqrt(),
        A::Rsqrt => 1.0 / x.sqrt(),
        A::Neg => -x,
        A::Abs => x.abs(),
        A::Sin => x.sin(),
        A::Cos => x.cos(),
        A::Tan => x.tan(),
        A::Atan => x.atan(),
        A::Recip => 1.0 / x,
        A::Round => x.round_ties_even(),
        A::Floor => x.floor(),
        A::Trunc => x.trunc(),
        A::Ceil => x.ceil(),
        A::Sign => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        A::Softplus => x.max(0.0) + (-(x.abs())).exp().ln_1p(),
        A::Elu => {
            if x > 0.0 {
                x
            } else {
                x.exp() - 1.0
            }
        }
        A::Erf => erf_f32(x),
        A::HardSwish => x * (x + 3.0).clamp(0.0, 6.0) / 6.0,
        A::HardSigmoid => (x / 6.0 + 0.5).clamp(0.0, 1.0),
        A::Mish => x * (x.max(0.0) + (-(x.abs())).exp().ln_1p()).tanh(),
        A::Softsign => x / (1.0 + x.abs()),
        A::LogSigmoid => x.min(0.0) - (-(x.abs())).exp().ln_1p(),
    }
}

#[inline]
pub(crate) fn region_binary_scalar(op: rlx_ir::op::BinaryOp, l: f32, r: f32) -> f32 {
    use rlx_ir::op::BinaryOp as B;
    match op {
        B::Add => l + r,
        B::Sub => l - r,
        B::Mul => l * r,
        B::Div => l / r,
        B::Max => l.max(r),
        B::Min => l.min(r),
        B::Pow => l.powf(r),
        B::Mod => l % r,
        B::Atan2 => l.atan2(r),
        B::BitAnd => ((l as i64) & (r as i64)) as f32,
        B::BitOr => ((l as i64) | (r as i64)) as f32,
        B::BitXor => ((l as i64) ^ (r as i64)) as f32,
        B::Shl => (l as i64).wrapping_shl(r as u32) as f32,
        B::Shr => (l as i64).wrapping_shr(r as u32) as f32,
    }
}

/// Value semantics of a fused `ChainStep::Cast` on the f32-uniform region
/// arena.
///
/// A fused chain carries every intermediate as `f32`, so a cast inside one
/// cannot change storage width — but it must still change the *value*, or
/// `Cast(F16)` silently keeps f32 precision and `Cast(I32)` silently keeps
/// the fraction. Rules mirror [`exec_cast_generic`]'s destination table so a
/// cast means the same thing fused and unfused: floats round to the target
/// (`F64` widens exactly from f32, so it is the identity here), int targets
/// truncate toward zero and saturate, `Bool` is `!= 0`, and complex targets
/// keep the real part (the chain has no imaginary lane).
pub(crate) fn region_cast_scalar(to: rlx_ir::DType, v: f32) -> f32 {
    use rlx_ir::DType as DT;
    match to {
        DT::F32 | DT::F64 | DT::C64 | DT::C128 => v,
        DT::F16 => half::f16::from_f32(v).to_f32(),
        DT::BF16 => half::bf16::from_f32(v).to_f32(),
        DT::I8 => v as i8 as f32,
        DT::I16 => v as i16 as f32,
        DT::I32 => v as i32 as f32,
        DT::I64 => v as i64 as f32,
        DT::U8 => v as u8 as f32,
        DT::U32 => v as u32 as f32,
        DT::Bool => f32::from(u8::from(v != 0.0)),
    }
}

#[inline]
pub(crate) fn region_compare_scalar(op: rlx_ir::op::CmpOp, l: f32, r: f32) -> bool {
    use rlx_ir::op::CmpOp as C;
    match op {
        C::Eq => l == r,
        C::Ne => l != r,
        C::Lt => l < r,
        C::Le => l <= r,
        C::Gt => l > r,
        C::Ge => l >= r,
    }
}

/// Resolve one chain operand for output element `gid`: a previous step result
/// (`scratch[s]`) or an external input read with broadcast (`input[gid % mod]`,
/// scalar inputs read element 0). `base` is the arena byte base.
#[inline]
pub(crate) fn region_resolve_operand(
    op: &rlx_ir::op::ChainOperand,
    gid: usize,
    base: *const u8,
    input_offs: &[usize],
    in_lanes: &[crate::thunk::types::LaneKind],
    scalar_mask: u32,
    modulus: &[u32; 16],
    scratch: &[f32; 32],
) -> f32 {
    use rlx_ir::op::ChainOperand as O;
    match op {
        O::Step(s) => scratch[*s as usize],
        O::Input(i) => {
            let i = *i as usize;
            let row = if (scalar_mask >> i) & 1 == 1 {
                0
            } else if modulus[i] != 0 {
                gid % modulus[i] as usize
            } else {
                gid
            };
            // Lane-aware: a packed F16/BF16 operand is 2 bytes wide and an
            // F64 one is 8, so a fixed f32 stride would read the wrong bytes.
            let lane = in_lanes
                .get(i)
                .copied()
                .unwrap_or(crate::thunk::types::LaneKind::F32);
            unsafe { lane.load(base, input_offs[i], row) }
        }
    }
}

/// Evaluate a fused element-wise chain for output element `gid`, returning the
/// final step's value (what gets written to `dst[gid]`).
#[inline]
pub(crate) fn region_eval_elem(
    gid: usize,
    base: *const u8,
    input_offs: &[usize],
    in_lanes: &[crate::thunk::types::LaneKind],
    chain: &[rlx_ir::op::ChainStep],
    scalar_mask: u32,
    modulus: &[u32; 16],
) -> f32 {
    use rlx_ir::op::ChainStep as S;
    let mut scratch = [0f32; 32];
    let r = |o: &rlx_ir::op::ChainOperand, sc: &[f32; 32]| {
        region_resolve_operand(o, gid, base, input_offs, in_lanes, scalar_mask, modulus, sc)
    };
    for (k, step) in chain.iter().enumerate() {
        scratch[k] = match step {
            S::Activation(a, x) => region_activation_scalar(*a, r(x, &scratch)),
            S::Cast(to, x) => region_cast_scalar(*to, r(x, &scratch)),
            S::Binary(op, l, rr) => region_binary_scalar(*op, r(l, &scratch), r(rr, &scratch)),
            S::Compare(op, l, rr) => {
                if region_compare_scalar(*op, r(l, &scratch), r(rr, &scratch)) {
                    1.0
                } else {
                    0.0
                }
            }
            S::Where(c, t, f) => {
                if r(c, &scratch) != 0.0 {
                    r(t, &scratch)
                } else {
                    r(f, &scratch)
                }
            }
        };
    }
    scratch[chain.len() - 1]
}

// Unsafe helpers to create slices from arena base + offset
/// In-place per-element activation. Mirrors the dispatch in
/// `Thunk::ActivationInPlace`. Used by `Thunk::FusedMmBiasAct` to
/// apply the activation after `bias_add` for all non-Gelu cases.
#[inline(always)]
pub(crate) fn apply_activation_inplace(d: &mut [f32], act: rlx_ir::op::Activation) {
    use rlx_ir::op::Activation;
    match act {
        Activation::Gelu => crate::kernels::par_gelu_inplace(d),
        Activation::GeluApprox => crate::kernels::par_gelu_approx_inplace(d),
        Activation::Silu => crate::kernels::par_silu_inplace(d),
        Activation::Relu => {
            for v in d.iter_mut() {
                *v = v.max(0.0);
            }
        }
        Activation::Sigmoid => {
            let x = d.to_vec();
            crate::vmath::vvsigmoidf(d, &x);
        }
        Activation::Tanh => crate::vmath::vvtanhf_hot_inplace(d),
        Activation::Exp => crate::vmath::vvexpf_hot_inplace(d),
        Activation::Log => crate::vmath::vvlogf_inplace(d),
        Activation::Sqrt => crate::vmath::vvsqrtf_inplace(d),
        Activation::Rsqrt => crate::vmath::vvrsqrtf_inplace(d),
        Activation::Neg => {
            for v in d.iter_mut() {
                *v = -*v;
            }
        }
        Activation::Abs => {
            for v in d.iter_mut() {
                *v = v.abs();
            }
        }
        Activation::Round => {
            for v in d.iter_mut() {
                *v = v.round_ties_even();
            }
        }
        Activation::Sin => {
            for v in d.iter_mut() {
                *v = v.sin();
            }
        }
        Activation::Cos => {
            for v in d.iter_mut() {
                *v = v.cos();
            }
        }
        Activation::Tan => {
            for v in d.iter_mut() {
                *v = v.tan();
            }
        }
        Activation::Atan => {
            for v in d.iter_mut() {
                *v = v.atan();
            }
        }
        Activation::Recip => crate::vmath::vvrecf_inplace(d),
        Activation::Floor => {
            for v in d.iter_mut() {
                *v = v.floor();
            }
        }
        Activation::Trunc => {
            for v in d.iter_mut() {
                *v = v.trunc();
            }
        }
        Activation::Ceil => {
            for v in d.iter_mut() {
                *v = v.ceil();
            }
        }
        Activation::Sign => {
            for v in d.iter_mut() {
                *v = if *v > 0.0 {
                    1.0
                } else if *v < 0.0 {
                    -1.0
                } else {
                    0.0
                };
            }
        }
        Activation::Softplus => {
            for v in d.iter_mut() {
                *v = v.max(0.0) + (-(v.abs())).exp().ln_1p();
            }
        }
        Activation::Elu => {
            for v in d.iter_mut() {
                *v = if *v > 0.0 { *v } else { v.exp() - 1.0 };
            }
        }
        Activation::Erf => {
            for v in d.iter_mut() {
                *v = erf_f32(*v);
            }
        }
        Activation::HardSwish => {
            for v in d.iter_mut() {
                let x = *v;
                *v = x * (x + 3.0).clamp(0.0, 6.0) / 6.0;
            }
        }
        Activation::HardSigmoid => {
            for v in d.iter_mut() {
                *v = (*v / 6.0 + 0.5).clamp(0.0, 1.0);
            }
        }
        Activation::Mish => {
            for v in d.iter_mut() {
                let x = *v;
                *v = x * (x.max(0.0) + (-(x.abs())).exp().ln_1p()).tanh();
            }
        }
        Activation::Softsign => {
            for v in d.iter_mut() {
                let x = *v;
                *v = x / (1.0 + x.abs());
            }
        }
        Activation::LogSigmoid => {
            for v in d.iter_mut() {
                let x = *v;
                *v = x.min(0.0) - (-(x.abs())).exp().ln_1p();
            }
        }
    }
}

pub(crate) fn activation_backward_kernel(
    act: rlx_ir::op::Activation,
    xs: &[f32],
    dys: &[f32],
    out: &mut [f32],
) {
    use rlx_ir::op::Activation;
    let n = xs.len();
    debug_assert_eq!(dys.len(), n);
    debug_assert_eq!(out.len(), n);
    match act {
        Activation::Relu => {
            for i in 0..n {
                out[i] = if xs[i] > 0.0 { dys[i] } else { 0.0 };
            }
        }
        Activation::Sigmoid => {
            for i in 0..n {
                let s = 1.0 / (1.0 + (-xs[i]).exp());
                out[i] = s * (1.0 - s) * dys[i];
            }
        }
        Activation::Tanh => {
            for i in 0..n {
                let t = xs[i].tanh();
                out[i] = (1.0 - t * t) * dys[i];
            }
        }
        Activation::Silu => {
            // y = x * σ(x);  dy/dx = σ(x) * (1 + x * (1 - σ(x))).
            for i in 0..n {
                let s = 1.0 / (1.0 + (-xs[i]).exp());
                out[i] = s * (1.0 + xs[i] * (1.0 - s)) * dys[i];
            }
        }
        Activation::Gelu => {
            // Exact erf-based GELU:  y = 0.5 x (1 + erf(x / √2)).
            //   dy/dx = 0.5 (1 + erf(x/√2)) + (x / √(2π)) · exp(-x²/2)
            const INV_SQRT2: f32 = 0.707_106_77;
            const INV_SQRT_2PI: f32 = 0.398_942_3;
            for i in 0..n {
                let x = xs[i];
                let phi = 0.5 * (1.0 + erf_f32(x * INV_SQRT2));
                let pdf = INV_SQRT_2PI * (-(x * x) * 0.5).exp();
                out[i] = (phi + x * pdf) * dys[i];
            }
        }
        Activation::GeluApprox => {
            // Tanh-approximation:
            //   y = 0.5 x (1 + tanh(c · (x + 0.044715 x³))) where c = √(2/π).
            const C: f32 = 0.797_884_6; // √(2/π)
            const A: f32 = 0.044_715;
            for i in 0..n {
                let x = xs[i];
                let inner = C * (x + A * x * x * x);
                let t = inner.tanh();
                let dinner = C * (1.0 + 3.0 * A * x * x);
                let d = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * dinner;
                out[i] = d * dys[i];
            }
        }
        Activation::Exp => {
            for i in 0..n {
                out[i] = xs[i].exp() * dys[i];
            }
        }
        Activation::Log => {
            for i in 0..n {
                out[i] = dys[i] / xs[i];
            }
        }
        Activation::Sqrt => {
            // d/dx √x = 0.5 / √x — undefined at x=0; clamp to 0.
            for i in 0..n {
                let s = xs[i].sqrt();
                out[i] = if s > 0.0 { 0.5 * dys[i] / s } else { 0.0 };
            }
        }
        Activation::Rsqrt => {
            // d/dx (1/√x) = -0.5 · x^(-3/2).
            for i in 0..n {
                let s = xs[i].sqrt();
                out[i] = if s > 0.0 {
                    -0.5 * dys[i] / (xs[i] * s)
                } else {
                    0.0
                };
            }
        }
        Activation::Neg => {
            for i in 0..n {
                out[i] = -dys[i];
            }
        }
        Activation::Abs => {
            // sign(x); 0 at x=0.
            for i in 0..n {
                let x = xs[i];
                let s = if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                out[i] = s * dys[i];
            }
        }
        Activation::Round => {
            // STE: pretend the round was identity in the backward
            // pass. The round step has zero gradient almost
            // everywhere, so without this trick the optimizer can't
            // learn through it.
            out.copy_from_slice(dys);
        }
        Activation::Sin => {
            // d/dx sin(x) = cos(x).
            for i in 0..n {
                out[i] = xs[i].cos() * dys[i];
            }
        }
        Activation::Cos => {
            for i in 0..n {
                out[i] = -xs[i].sin() * dys[i];
            }
        }
        Activation::Tan => {
            // d/dx tan(x) = sec²(x) = 1 + tan²(x)
            for i in 0..n {
                let t = xs[i].tan();
                out[i] = (1.0 + t * t) * dys[i];
            }
        }
        Activation::Atan => {
            // d/dx atan(x) = 1 / (1 + x²)
            for i in 0..n {
                let x = xs[i];
                out[i] = dys[i] / (1.0 + x * x);
            }
        }
        Activation::Recip => {
            for i in 0..n {
                out[i] = -dys[i] / (xs[i] * xs[i]);
            }
        }
        // Piecewise-constant: zero gradient.
        Activation::Floor | Activation::Ceil | Activation::Sign | Activation::Trunc => {
            for o in out.iter_mut() {
                *o = 0.0;
            }
        }
        Activation::Softplus => {
            for i in 0..n {
                out[i] = dys[i] / (1.0 + (-xs[i]).exp());
            }
        }
        Activation::Elu => {
            for i in 0..n {
                out[i] = if xs[i] > 0.0 {
                    dys[i]
                } else {
                    dys[i] * xs[i].exp()
                };
            }
        }
        // Decomposed at the AD level (vjp_activation) — never reach this kernel.
        Activation::Erf
        | Activation::HardSwish
        | Activation::HardSigmoid
        | Activation::Mish
        | Activation::Softsign
        | Activation::LogSigmoid => {
            panic!("activation_backward_kernel: {act:?} is decomposed at the AD level")
        }
    }
}

/// f64 sibling of `activation_backward_kernel`. Same math, twice the
/// precision — used by f64 graphs where the f32 kernel reading bytes
/// as `&[f32]` would silently discard half of every f64 value.
pub(crate) fn activation_backward_kernel_f64(
    act: rlx_ir::op::Activation,
    xs: &[f64],
    dys: &[f64],
    out: &mut [f64],
) {
    use rlx_ir::op::Activation;
    let n = xs.len();
    debug_assert_eq!(dys.len(), n);
    debug_assert_eq!(out.len(), n);
    match act {
        Activation::Relu => {
            for i in 0..n {
                out[i] = if xs[i] > 0.0 { dys[i] } else { 0.0 };
            }
        }
        Activation::Sigmoid => {
            for i in 0..n {
                let s = 1.0 / (1.0 + (-xs[i]).exp());
                out[i] = s * (1.0 - s) * dys[i];
            }
        }
        Activation::Tanh => {
            for i in 0..n {
                let t = xs[i].tanh();
                out[i] = (1.0 - t * t) * dys[i];
            }
        }
        Activation::Silu => {
            for i in 0..n {
                let s = 1.0 / (1.0 + (-xs[i]).exp());
                out[i] = s * (1.0 + xs[i] * (1.0 - s)) * dys[i];
            }
        }
        Activation::Gelu | Activation::GeluApprox => {
            // Both rare on f64 paths; use the high-quality libm erf.
            const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;
            const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
            for i in 0..n {
                let x = xs[i];
                let phi = 0.5 * (1.0 + erf_f64(x * INV_SQRT2));
                let pdf = INV_SQRT_2PI * (-(x * x) * 0.5).exp();
                out[i] = (phi + x * pdf) * dys[i];
            }
        }
        Activation::Exp => {
            for i in 0..n {
                out[i] = xs[i].exp() * dys[i];
            }
        }
        Activation::Log => {
            for i in 0..n {
                out[i] = dys[i] / xs[i];
            }
        }
        Activation::Sqrt => {
            for i in 0..n {
                let s = xs[i].sqrt();
                out[i] = if s > 0.0 { 0.5 * dys[i] / s } else { 0.0 };
            }
        }
        Activation::Rsqrt => {
            for i in 0..n {
                let s = xs[i].sqrt();
                out[i] = if s > 0.0 {
                    -0.5 * dys[i] / (xs[i] * s)
                } else {
                    0.0
                };
            }
        }
        Activation::Neg => {
            for i in 0..n {
                out[i] = -dys[i];
            }
        }
        Activation::Abs => {
            for i in 0..n {
                let x = xs[i];
                let s = if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                out[i] = s * dys[i];
            }
        }
        Activation::Round => {
            out.copy_from_slice(dys);
        }
        Activation::Sin => {
            for i in 0..n {
                out[i] = xs[i].cos() * dys[i];
            }
        }
        Activation::Cos => {
            for i in 0..n {
                out[i] = -xs[i].sin() * dys[i];
            }
        }
        Activation::Tan => {
            for i in 0..n {
                let t = xs[i].tan();
                out[i] = (1.0 + t * t) * dys[i];
            }
        }
        Activation::Atan => {
            for i in 0..n {
                let x = xs[i];
                out[i] = dys[i] / (1.0 + x * x);
            }
        }
        Activation::Recip => {
            for i in 0..n {
                out[i] = -dys[i] / (xs[i] * xs[i]);
            }
        }
        // Piecewise-constant: zero gradient.
        Activation::Floor | Activation::Ceil | Activation::Sign | Activation::Trunc => {
            for o in out.iter_mut() {
                *o = 0.0;
            }
        }
        Activation::Softplus => {
            for i in 0..n {
                out[i] = dys[i] / (1.0 + (-xs[i]).exp());
            }
        }
        Activation::Elu => {
            for i in 0..n {
                out[i] = if xs[i] > 0.0 {
                    dys[i]
                } else {
                    dys[i] * xs[i].exp()
                };
            }
        }
        // Decomposed at the AD level (vjp_activation) — never reach this kernel.
        Activation::Erf
        | Activation::HardSwish
        | Activation::HardSigmoid
        | Activation::Mish
        | Activation::Softsign
        | Activation::LogSigmoid => {
            panic!("activation_backward_kernel: {act:?} is decomposed at the AD level")
        }
    }
}

/// f64 erf, within an ulp (rlx-libm's glibc port). The f32 kernels use
/// the A&S polynomial in [`erf_f32`]; at f64 its 1.5e-7 error would be the
/// largest one in the graph.
#[inline(always)]
pub(crate) fn erf_f64(x: f64) -> f64 {
    rlx_libm::erf(x)
}

/// Cheap erf approximation (Abramowitz & Stegun 7.1.26, max error ~1.5e-7
/// over all of ℝ — plenty for f32 gradient kernels).
#[inline(always)]
pub(crate) fn erf_f32(x: f32) -> f32 {
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t
            * crate::vmath::exp_poly(-x * x);
    s * y
}

pub(crate) fn narrow_thunk_closure(
    src: usize,
    dst: usize,
    outer: u32,
    src_stride: u32,
    dst_stride: u32,
    inner: u32,
    elem_bytes: u8,
) -> Arc<dyn Fn(*mut u8) + Send + Sync> {
    let (outer, ss, ds, inner, eb) = (
        outer as usize,
        src_stride as usize,
        dst_stride as usize,
        inner as usize,
        elem_bytes as usize,
    );
    let row_bytes = inner.saturating_mul(eb);
    let src_row_stride = ss.saturating_mul(eb);
    let dst_row_stride = ds.saturating_mul(eb);
    Arc::new(move |base: *mut u8| unsafe {
        if row_bytes == 0 || src == dst {
            return;
        }
        // Compiled-fn path has no arena length; skip if offsets look bogus.
        let arena_len = usize::MAX;
        for o in 0..outer {
            let s_off = src + o * src_row_stride;
            let d_off = dst + o * dst_row_stride;
            if s_off == d_off {
                continue;
            }
            if s_off.saturating_add(row_bytes) > arena_len
                || d_off.saturating_add(row_bytes) > arena_len
            {
                break;
            }
            std::ptr::copy_nonoverlapping(base.add(s_off), base.add(d_off), row_bytes);
        }
    })
}

/// f64 N-D index walk used by Transpose and Expand. `out_dims` gives
/// the output shape; `in_strides` gives the source stride for each
/// output dim (broadcast axes have stride 0).
pub(crate) fn transpose_walk_f64(
    inp: &[f64],
    out: &mut [f64],
    out_dims: &[u32],
    in_strides: &[u32],
) {
    let rank = out_dims.len();
    let len = out.len();
    if len == 0 {
        return;
    }
    if rank == 0 {
        out[0] = inp[broadcast_src_index(0, inp.len())];
        return;
    }
    let inner = out_dims[rank - 1] as usize;
    let stride = in_strides[rank - 1] as usize;
    let one_row = |k: usize, o: &mut [f64]| {
        let base = row_offset(k, out_dims, in_strides);
        if base + (inner - 1) * stride >= inp.len() {
            // past the source's end: wrapped, element by element
            for (i, o) in o.iter_mut().enumerate() {
                *o = inp[broadcast_src_index(base + i * stride, inp.len())];
            }
        } else if stride == 0 {
            o.fill(inp[base]);
        } else if stride == 1 {
            o.copy_from_slice(&inp[base..base + inner]);
        } else {
            for (i, o) in o.iter_mut().enumerate() {
                *o = inp[base + i * stride];
            }
        }
    };
    if crate::pool::should_parallelize(len) {
        use rayon::prelude::*;
        out.par_chunks_mut(inner)
            .with_min_len((crate::pool::chunk_floor(len) / inner).max(1))
            .enumerate()
            .for_each(|(k, o)| one_row(k, o));
    } else {
        for (k, o) in out.chunks_mut(inner).enumerate() {
            one_row(k, o);
        }
    }
}

/// f64 elementwise activation. Reads `inp`, writes `out`. Covers every
/// [`Activation`], so a graph promoted to F64 runs its activations in f64.
pub(crate) fn apply_activation_f64(inp: &[f64], out: &mut [f64], kind: Activation) {
    match kind {
        Activation::Neg => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = -v;
            }
        }
        Activation::Exp => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.exp();
            }
        }
        Activation::Log => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.ln();
            }
        }
        Activation::Sqrt => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.sqrt();
            }
        }
        Activation::Rsqrt => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = 1.0 / v.sqrt();
            }
        }
        Activation::Abs => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.abs();
            }
        }
        Activation::Tanh => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.tanh();
            }
        }
        Activation::Sigmoid => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = 1.0 / (1.0 + (-v).exp());
            }
        }
        Activation::Relu => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.max(0.0);
            }
        }
        Activation::Round => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.round_ties_even();
            }
        }
        Activation::Sin => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.sin();
            }
        }
        Activation::Cos => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.cos();
            }
        }
        Activation::Tan => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.tan();
            }
        }
        Activation::Atan => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.atan();
            }
        }
        Activation::Recip => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = 1.0 / v;
            }
        }
        Activation::Floor => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.floor();
            }
        }
        Activation::Trunc => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.trunc();
            }
        }
        Activation::Ceil => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.ceil();
            }
        }
        Activation::Sign => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = if v > 0.0 {
                    1.0
                } else if v < 0.0 {
                    -1.0
                } else {
                    0.0
                };
            }
        }
        Activation::Softplus => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.max(0.0) + (-(v.abs())).exp().ln_1p();
            }
        }
        Activation::Elu => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = if v > 0.0 { v } else { v.exp() - 1.0 };
            }
        }
        Activation::Erf => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = erf_f64(v);
            }
        }
        Activation::HardSwish => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v * (v + 3.0).clamp(0.0, 6.0) / 6.0;
            }
        }
        Activation::HardSigmoid => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = (v / 6.0 + 0.5).clamp(0.0, 1.0);
            }
        }
        Activation::Mish => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v * (v.max(0.0) + (-(v.abs())).exp().ln_1p()).tanh();
            }
        }
        Activation::Softsign => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v / (1.0 + v.abs());
            }
        }
        Activation::LogSigmoid => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v.min(0.0) - (-(v.abs())).exp().ln_1p();
            }
        }
        Activation::Silu => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = v / (1.0 + (-v).exp());
            }
        }
        Activation::Gelu => {
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = 0.5 * v * (1.0 + erf_f64(v * std::f64::consts::FRAC_1_SQRT_2));
            }
        }
        Activation::GeluApprox => {
            let c = (2.0 / std::f64::consts::PI).sqrt();
            for (o, &v) in out.iter_mut().zip(inp) {
                *o = 0.5 * v * (1.0 + (c * (v + 0.044715 * v * v * v)).tanh());
            }
        }
    }
}

#[inline]
pub(crate) fn binary_op_f64(op: BinaryOp, a: f64, b: f64) -> f64 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Max => a.max(b),
        BinaryOp::Min => a.min(b),
        BinaryOp::Pow => a.powf(b),
        BinaryOp::Mod => a % b,
        BinaryOp::Atan2 => a.atan2(b),
        BinaryOp::BitAnd => ((a as i64) & (b as i64)) as f64,
        BinaryOp::BitOr => ((a as i64) | (b as i64)) as f64,
        BinaryOp::BitXor => ((a as i64) ^ (b as i64)) as f64,
        BinaryOp::Shl => ((a as i64) << (b as i64)) as f64,
        BinaryOp::Shr => ((a as i64) >> (b as i64)) as f64,
    }
}

/// Whether a half-typed node's arena slot is the **widened** 4-byte form.
///
/// `plan_memory_native_in_order` widens half *activations* (the thunks compute
/// in f32) and leaves half *params* packed at 2 B. Asking the arena for the
/// slot's real element width is the only reliable way to tell them apart —
/// the declared dtype says nothing about the layout.
pub(crate) fn half_slot_is_widened(
    graph: &Graph,
    arena: &crate::arena::Arena,
    id: rlx_ir::NodeId,
) -> bool {
    let node = graph.node(id);
    if !matches!(node.shape.dtype(), rlx_ir::DType::BF16 | rlx_ir::DType::F16) {
        return false;
    }
    if matches!(node.op, rlx_ir::Op::Param { .. }) {
        return false;
    }
    let n = node.shape.num_elements().unwrap_or(0);
    if n == 0 || !arena.has_buffer(id) {
        return false;
    }
    arena.byte_size(id) / n >= 4
}
