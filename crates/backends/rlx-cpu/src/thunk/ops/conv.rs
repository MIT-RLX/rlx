// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(unsafe_op_in_unsafe_fn)]
use crate::thunk::*;

/// NCL `[N,C,L]` or NCHW `[N,C,H,W]` → `(n, c, h, w)` for 2D conv/norm thunks.
pub(crate) fn conv_nchw_dims(shape: &Shape) -> (u32, u32, u32, u32) {
    match shape.rank() {
        3 => (
            shape.dim(0).unwrap_static() as u32,
            shape.dim(1).unwrap_static() as u32,
            1,
            shape.dim(2).unwrap_static() as u32,
        ),
        4 => (
            shape.dim(0).unwrap_static() as u32,
            shape.dim(1).unwrap_static() as u32,
            shape.dim(2).unwrap_static() as u32,
            shape.dim(3).unwrap_static() as u32,
        ),
        r => panic!(
            "conv_nchw_dims: expected rank 3 or 4, got {r} dims={:?}",
            shape.dims()
        ),
    }
}

/// `[N, C, ...]` of any rank >= 2 → `(n, c, 1, prod(rest))`, for kernels
/// (GroupNorm) whose only spatial notion is "everything after the channel".
pub(crate) fn norm_nc_rest_dims(shape: &Shape) -> (u32, u32, u32, u32) {
    let dims: Vec<usize> = shape.dims().iter().map(|d| d.unwrap_static()).collect();
    assert!(
        dims.len() >= 2,
        "norm_nc_rest_dims: expected rank >= 2, got {}",
        dims.len()
    );
    let rest: usize = dims[2..].iter().product();
    (dims[0] as u32, dims[1] as u32, 1, rest as u32)
}

/// (N, C, D, H, W) for a rank-5 NCDHW conv tensor.
pub(crate) fn conv_ncdhw_dims(shape: &Shape) -> (u32, u32, u32, u32, u32) {
    assert_eq!(
        shape.rank(),
        5,
        "conv_ncdhw_dims: expected rank 5, got {}",
        shape.rank()
    );
    (
        shape.dim(0).unwrap_static() as u32,
        shape.dim(1).unwrap_static() as u32,
        shape.dim(2).unwrap_static() as u32,
        shape.dim(3).unwrap_static() as u32,
        shape.dim(4).unwrap_static() as u32,
    )
}

#[allow(unused_variables)]
pub(crate) fn compile_conv_transpose2d(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::ConvTranspose2d {
        kernel_size,
        stride,
        padding,
        dilation,
        output_padding: _,
        groups,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let in_shape = &graph.node(node.inputs[0]).shape;
        let out_shape = &node.shape;
        let (n, c_in, h, w_in) = conv_nchw_dims(in_shape);
        let (_, c_out, h_out, w_out) = conv_nchw_dims(out_shape);
        Thunk::ConvTranspose2d {
            src: node_offset(arena, node.inputs[0]),
            weight: node_offset(arena, node.inputs[1]),
            dst: node_offset(arena, node.id),
            n,
            c_in,
            h,
            w_in,
            c_out,
            h_out,
            w_out,
            kh: kernel_size[0] as u32,
            kw: kernel_size[1] as u32,
            sh: stride.first().copied().unwrap_or(1) as u32,
            sw: stride.get(1).copied().unwrap_or(1) as u32,
            ph: padding.first().copied().unwrap_or(0) as u32,
            pw: padding.get(1).copied().unwrap_or(0) as u32,
            dh: dilation.first().copied().unwrap_or(1) as u32,
            dw: dilation.get(1).copied().unwrap_or(1) as u32,
            groups: *groups as u32,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_resize_nearest2x(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::ResizeNearest2x = &node.op else {
        unreachable!()
    };
    {
        let in_shape = &graph.node(node.inputs[0]).shape;
        let (n, c, h, w) = conv_nchw_dims(in_shape);
        Thunk::ResizeNearest2x {
            src: node_offset(arena, node.inputs[0]),
            dst: node_offset(arena, node.id),
            n,
            c,
            h,
            w,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_interpolate3d(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Interpolate3d { size } = &node.op else {
        unreachable!()
    };
    let in_shape = &graph.node(node.inputs[0]).shape;
    let _ = &node.shape;
    Thunk::Interpolate3d {
        src: node_offset(arena, node.inputs[0]),
        dst: node_offset(arena, node.id),
        n: in_shape.dim(0).unwrap_static() as u32,
        c: in_shape.dim(1).unwrap_static() as u32,
        d_in: in_shape.dim(2).unwrap_static() as u32,
        h_in: in_shape.dim(3).unwrap_static() as u32,
        w_in: in_shape.dim(4).unwrap_static() as u32,
        d_out: size[0] as u32,
        h_out: size[1] as u32,
        w_out: size[2] as u32,
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_conv(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Conv {
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let in_shape = &graph.node(node.inputs[0]).shape;
        let w_shape = &graph.node(node.inputs[1]).shape;
        let out_shape = &node.shape;
        // 1×1 fast path (plan #26): kH=kW=1, stride=1,
        // padding=0, dilation=1, groups=1. Emits a single
        // Conv2D1x1 thunk that BLAS-dispatches per batch.
        let is_1x1_simple = kernel_size.len() == 2
            && kernel_size[0] == 1
            && kernel_size[1] == 1
            && stride.iter().all(|&s| s == 1)
            && padding.iter().all(|&p| p == 0)
            && dilation.iter().all(|&d| d == 1)
            && *groups == 1;
        if is_1x1_simple && in_shape.rank() >= 3 && out_shape.rank() >= 3 && w_shape.rank() >= 2 {
            let (n, c_in, h, w) = conv_nchw_dims(in_shape);
            let (_, c_out, _, _) = conv_nchw_dims(out_shape);
            Thunk::Conv2D1x1 {
                src: node_offset(arena, node.inputs[0]),
                weight: node_offset(arena, node.inputs[1]),
                dst: node_offset(arena, node.id),
                n,
                c_in,
                c_out,
                hw: h.saturating_mul(w),
            }
        } else if kernel_size.len() == 2
            && in_shape.rank() >= 3
            && w_shape.rank() >= 2
            && out_shape.rank() >= 3
        {
            let (n, c_in, h, w_in) = conv_nchw_dims(in_shape);
            let (_, c_out, h_out, w_out) = conv_nchw_dims(out_shape);
            // A plain NCHW conv: `kernel_size[i]` etc. apply to spatial axis i.
            // (The legacy 1-D layout — `[N,C,1,L]` with a `[k,1]` kernel — is
            // migrated when such a graph is loaded; see `rlx_ir::conv_layout`.)
            let (kh, kw) = (kernel_size[0] as u32, kernel_size[1] as u32);
            let (sh, sw) = (
                stride.first().copied().unwrap_or(1) as u32,
                stride.get(1).copied().unwrap_or(1) as u32,
            );
            let (ph, pw) = (
                padding.first().copied().unwrap_or(0) as u32,
                padding.get(1).copied().unwrap_or(0) as u32,
            );
            let (dh, dw) = (
                dilation.first().copied().unwrap_or(1) as u32,
                dilation.get(1).copied().unwrap_or(1) as u32,
            );
            // A 1-D conv along W (`[N,C,1,L]`, kernel `[1,k]`, no H padding) is the
            // same arithmetic as `[k,1]` along H over `[N,C,L,1]` (same bytes); run it
            // as that, the layout the 1-D conv loops are fastest on.
            let (h, w_in, h_out, w_out, kh, kw, sh, sw, ph, pw, dh, dw) =
                if h == 1 && w_in > 1 && kh == 1 && kw > 1 && ph == 0 {
                    (w_in, 1, w_out, 1, kw, 1, sw, 1, pw, 0, dw, 1)
                } else {
                    (h, w_in, h_out, w_out, kh, kw, sh, sw, ph, pw, dh, dw)
                };
            Thunk::Conv2D {
                src: node_offset(arena, node.inputs[0]),
                weight: node_offset(arena, node.inputs[1]),
                dst: node_offset(arena, node.id),
                n,
                c_in,
                h,
                w: w_in,
                c_out,
                h_out,
                w_out,
                kh,
                kw,
                sh,
                sw,
                ph,
                pw,
                dh,
                dw,
                groups: *groups as u32,
            }
        } else {
            Thunk::Nop
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_conv3d(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Conv3d {
        stride,
        padding,
        dilation,
        groups,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let in_shape = &graph.node(node.inputs[0]).shape;
        let w_shape = &graph.node(node.inputs[1]).shape;
        let out_shape = &node.shape;
        if in_shape.rank() == 5 && w_shape.rank() == 5 && out_shape.rank() == 5 {
            let (n, c_in, d, h, w) = conv_ncdhw_dims(in_shape);
            let (_, c_out, d_out, h_out, w_out) = conv_ncdhw_dims(out_shape);
            // Kernel extent from the weight [C_out, C_in/g, kD, kH, kW].
            let kd = w_shape.dim(2).unwrap_static() as u32;
            let kh = w_shape.dim(3).unwrap_static() as u32;
            let kw = w_shape.dim(4).unwrap_static() as u32;
            Thunk::Conv3d {
                src: node_offset(arena, node.inputs[0]),
                weight: node_offset(arena, node.inputs[1]),
                dst: node_offset(arena, node.id),
                bias: node.inputs.get(2).map(|&b| node_offset(arena, b)),
                act: None,
                scale: None,
                shift: None,
                leaky: None,
                n,
                c_in,
                d,
                h,
                w,
                c_out,
                d_out,
                h_out,
                w_out,
                kd,
                kh,
                kw,
                sd: stride[0] as u32,
                sh: stride[1] as u32,
                sw: stride[2] as u32,
                pd: padding[0] as u32,
                ph: padding[1] as u32,
                pw: padding[2] as u32,
                dd: dilation[0] as u32,
                dh: dilation[1] as u32,
                dw: dilation[2] as u32,
                groups: *groups as u32,
            }
        } else {
            Thunk::Nop
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_conv_transpose3d(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::ConvTranspose3d {
        stride,
        padding,
        dilation,
        output_padding: _,
        groups,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let in_shape = &graph.node(node.inputs[0]).shape;
        let w_shape = &graph.node(node.inputs[1]).shape;
        let out_shape = &node.shape;
        if in_shape.rank() == 5 && w_shape.rank() == 5 && out_shape.rank() == 5 {
            let (n, c_in, d, h, w_in) = conv_ncdhw_dims(in_shape);
            let (_, c_out, d_out, h_out, w_out) = conv_ncdhw_dims(out_shape);
            // Kernel extent from the weight [C_in, C_out/g, kD, kH, kW].
            let kd = w_shape.dim(2).unwrap_static() as u32;
            let kh = w_shape.dim(3).unwrap_static() as u32;
            let kw = w_shape.dim(4).unwrap_static() as u32;
            Thunk::ConvTranspose3d {
                src: node_offset(arena, node.inputs[0]),
                weight: node_offset(arena, node.inputs[1]),
                dst: node_offset(arena, node.id),
                n,
                c_in,
                d,
                h,
                w_in,
                c_out,
                d_out,
                h_out,
                w_out,
                kd,
                kh,
                kw,
                sd: stride[0] as u32,
                sh: stride[1] as u32,
                sw: stride[2] as u32,
                pd: padding[0] as u32,
                ph: padding[1] as u32,
                pw: padding[2] as u32,
                dd: dilation[0] as u32,
                dh: dilation[1] as u32,
                dw: dilation[2] as u32,
                groups: *groups as u32,
            }
        } else {
            Thunk::Nop
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_pool(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Pool {
        kind,
        kernel_size,
        stride,
        padding,
    } = &node.op
    else {
        unreachable!()
    };
    {
        // 2D pooling on rank-4 NCHW; 3D pooling on rank-5 NCDHW.
        let in_shape = &graph.node(node.inputs[0]).shape;
        let out_shape = &node.shape;
        if kernel_size.len() == 2 && in_shape.rank() == 4 && out_shape.rank() == 4 {
            Thunk::Pool2D {
                src: node_offset(arena, node.inputs[0]),
                dst: node_offset(arena, node.id),
                n: in_shape.dim(0).unwrap_static() as u32,
                c: in_shape.dim(1).unwrap_static() as u32,
                h: in_shape.dim(2).unwrap_static() as u32,
                w: in_shape.dim(3).unwrap_static() as u32,
                h_out: out_shape.dim(2).unwrap_static() as u32,
                w_out: out_shape.dim(3).unwrap_static() as u32,
                kh: kernel_size[0] as u32,
                kw: kernel_size[1] as u32,
                sh: stride.first().copied().unwrap_or(1) as u32,
                sw: stride.get(1).copied().unwrap_or(1) as u32,
                ph: padding.first().copied().unwrap_or(0) as u32,
                pw: padding.get(1).copied().unwrap_or(0) as u32,
                kind: *kind,
            }
        } else if kernel_size.len() == 3 && in_shape.rank() == 5 && out_shape.rank() == 5 {
            Thunk::Pool3D {
                src: node_offset(arena, node.inputs[0]),
                dst: node_offset(arena, node.id),
                n: in_shape.dim(0).unwrap_static() as u32,
                c: in_shape.dim(1).unwrap_static() as u32,
                d: in_shape.dim(2).unwrap_static() as u32,
                h: in_shape.dim(3).unwrap_static() as u32,
                w: in_shape.dim(4).unwrap_static() as u32,
                d_out: out_shape.dim(2).unwrap_static() as u32,
                h_out: out_shape.dim(3).unwrap_static() as u32,
                w_out: out_shape.dim(4).unwrap_static() as u32,
                kd: kernel_size[0] as u32,
                kh: kernel_size[1] as u32,
                kw: kernel_size[2] as u32,
                sd: stride.first().copied().unwrap_or(1) as u32,
                sh: stride.get(1).copied().unwrap_or(1) as u32,
                sw: stride.get(2).copied().unwrap_or(1) as u32,
                pd: padding.first().copied().unwrap_or(0) as u32,
                ph: padding.get(1).copied().unwrap_or(0) as u32,
                pw: padding.get(2).copied().unwrap_or(0) as u32,
                kind: *kind,
            }
        } else {
            Thunk::Nop
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_max_pool2d_backward(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::MaxPool2dBackward {
        kernel_size,
        stride,
        padding,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let x_shape = &graph.node(node.inputs[0]).shape;
        let dy_shape = &graph.node(node.inputs[1]).shape;
        if kernel_size.len() == 2 && x_shape.rank() == 4 && dy_shape.rank() == 4 {
            Thunk::MaxPool2dBackward {
                x: node_offset(arena, node.inputs[0]),
                dy: node_offset(arena, node.inputs[1]),
                dx: node_offset(arena, node.id),
                n: x_shape.dim(0).unwrap_static() as u32,
                c: x_shape.dim(1).unwrap_static() as u32,
                h: x_shape.dim(2).unwrap_static() as u32,
                w: x_shape.dim(3).unwrap_static() as u32,
                h_out: dy_shape.dim(2).unwrap_static() as u32,
                w_out: dy_shape.dim(3).unwrap_static() as u32,
                kh: kernel_size[0] as u32,
                kw: kernel_size[1] as u32,
                sh: stride.first().copied().unwrap_or(1) as u32,
                sw: stride.get(1).copied().unwrap_or(1) as u32,
                ph: padding.first().copied().unwrap_or(0) as u32,
                pw: padding.get(1).copied().unwrap_or(0) as u32,
            }
        } else {
            Thunk::Nop
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_conv2d_backward_input(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Conv2dBackwardInput {
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let dy_shape = &graph.node(node.inputs[0]).shape;
        let w_shape = &graph.node(node.inputs[1]).shape;
        let out_shape = &node.shape;
        if kernel_size.len() == 2
            && dy_shape.rank() == 4
            && w_shape.rank() == 4
            && out_shape.rank() == 4
        {
            Thunk::Conv2dBackwardInput {
                dy: node_offset(arena, node.inputs[0]),
                w: node_offset(arena, node.inputs[1]),
                dx: node_offset(arena, node.id),
                n: out_shape.dim(0).unwrap_static() as u32,
                c_in: out_shape.dim(1).unwrap_static() as u32,
                h: out_shape.dim(2).unwrap_static() as u32,
                w_in: out_shape.dim(3).unwrap_static() as u32,
                c_out: dy_shape.dim(1).unwrap_static() as u32,
                h_out: dy_shape.dim(2).unwrap_static() as u32,
                w_out: dy_shape.dim(3).unwrap_static() as u32,
                kh: kernel_size[0] as u32,
                kw: kernel_size[1] as u32,
                sh: stride.first().copied().unwrap_or(1) as u32,
                sw: stride.get(1).copied().unwrap_or(1) as u32,
                ph: padding.first().copied().unwrap_or(0) as u32,
                pw: padding.get(1).copied().unwrap_or(0) as u32,
                dh: dilation.first().copied().unwrap_or(1) as u32,
                dw: dilation.get(1).copied().unwrap_or(1) as u32,
                groups: *groups as u32,
            }
        } else {
            Thunk::Nop
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_conv2d_backward_weight(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Conv2dBackwardWeight {
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let x_shape = &graph.node(node.inputs[0]).shape;
        let dy_shape = &graph.node(node.inputs[1]).shape;
        let dw_shape = &node.shape;
        if kernel_size.len() == 2
            && x_shape.rank() == 4
            && dy_shape.rank() == 4
            && dw_shape.rank() == 4
        {
            Thunk::Conv2dBackwardWeight {
                x: node_offset(arena, node.inputs[0]),
                dy: node_offset(arena, node.inputs[1]),
                dw: node_offset(arena, node.id),
                n: x_shape.dim(0).unwrap_static() as u32,
                c_in: x_shape.dim(1).unwrap_static() as u32,
                h: x_shape.dim(2).unwrap_static() as u32,
                w: x_shape.dim(3).unwrap_static() as u32,
                c_out: dy_shape.dim(1).unwrap_static() as u32,
                h_out: dy_shape.dim(2).unwrap_static() as u32,
                w_out: dy_shape.dim(3).unwrap_static() as u32,
                kh: kernel_size[0] as u32,
                kw: kernel_size[1] as u32,
                sh: stride.first().copied().unwrap_or(1) as u32,
                sw: stride.get(1).copied().unwrap_or(1) as u32,
                ph: padding.first().copied().unwrap_or(0) as u32,
                pw: padding.get(1).copied().unwrap_or(0) as u32,
                dh: dilation.first().copied().unwrap_or(1) as u32,
                dw_dil: dilation.get(1).copied().unwrap_or(1) as u32,
                groups: *groups as u32,
            }
        } else {
            Thunk::Nop
        }
    }
}

pub(crate) fn compile_max_pool3d_backward(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    _matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    _rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    _rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::MaxPool3dBackward {
        kernel_size,
        stride,
        padding,
    } = &node.op
    else {
        unreachable!()
    };
    let x_shape = &graph.node(node.inputs[0]).shape;
    let dy_shape = &graph.node(node.inputs[1]).shape;
    Thunk::MaxPool3dBackward {
        x: node_offset(arena, node.inputs[0]),
        dy: node_offset(arena, node.inputs[1]),
        dx: node_offset(arena, node.id),
        n: x_shape.dim(0).unwrap_static() as u32,
        c: x_shape.dim(1).unwrap_static() as u32,
        d: x_shape.dim(2).unwrap_static() as u32,
        h: x_shape.dim(3).unwrap_static() as u32,
        w: x_shape.dim(4).unwrap_static() as u32,
        d_out: dy_shape.dim(2).unwrap_static() as u32,
        h_out: dy_shape.dim(3).unwrap_static() as u32,
        w_out: dy_shape.dim(4).unwrap_static() as u32,
        kd: kernel_size[0] as u32,
        kh: kernel_size[1] as u32,
        kw: kernel_size[2] as u32,
        sd: stride[0] as u32,
        sh: stride[1] as u32,
        sw: stride[2] as u32,
        pd: padding[0] as u32,
        ph: padding[1] as u32,
        pw: padding[2] as u32,
    }
}

pub(crate) fn compile_conv3d_backward_input(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    _matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    _rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    _rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Conv3dBackwardInput {
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
    } = &node.op
    else {
        unreachable!()
    };
    let dy_shape = &graph.node(node.inputs[0]).shape;
    let out_shape = &node.shape;
    Thunk::Conv3dBackwardInput {
        dy: node_offset(arena, node.inputs[0]),
        w: node_offset(arena, node.inputs[1]),
        dx: node_offset(arena, node.id),
        n: out_shape.dim(0).unwrap_static() as u32,
        c_in: out_shape.dim(1).unwrap_static() as u32,
        d: out_shape.dim(2).unwrap_static() as u32,
        h: out_shape.dim(3).unwrap_static() as u32,
        w_in: out_shape.dim(4).unwrap_static() as u32,
        c_out: dy_shape.dim(1).unwrap_static() as u32,
        d_out: dy_shape.dim(2).unwrap_static() as u32,
        h_out: dy_shape.dim(3).unwrap_static() as u32,
        w_out: dy_shape.dim(4).unwrap_static() as u32,
        kd: kernel_size[0] as u32,
        kh: kernel_size[1] as u32,
        kw: kernel_size[2] as u32,
        sd: stride[0] as u32,
        sh: stride[1] as u32,
        sw: stride[2] as u32,
        pd: padding[0] as u32,
        ph: padding[1] as u32,
        pw: padding[2] as u32,
        dd: dilation[0] as u32,
        dh: dilation[1] as u32,
        dw: dilation[2] as u32,
        groups: *groups as u32,
    }
}

pub(crate) fn compile_conv3d_backward_weight(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    _matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    _rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    _rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Conv3dBackwardWeight {
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
    } = &node.op
    else {
        unreachable!()
    };
    let x_shape = &graph.node(node.inputs[0]).shape;
    let dy_shape = &graph.node(node.inputs[1]).shape;
    Thunk::Conv3dBackwardWeight {
        x: node_offset(arena, node.inputs[0]),
        dy: node_offset(arena, node.inputs[1]),
        dw: node_offset(arena, node.id),
        n: x_shape.dim(0).unwrap_static() as u32,
        c_in: x_shape.dim(1).unwrap_static() as u32,
        d: x_shape.dim(2).unwrap_static() as u32,
        h: x_shape.dim(3).unwrap_static() as u32,
        w: x_shape.dim(4).unwrap_static() as u32,
        c_out: dy_shape.dim(1).unwrap_static() as u32,
        d_out: dy_shape.dim(2).unwrap_static() as u32,
        h_out: dy_shape.dim(3).unwrap_static() as u32,
        w_out: dy_shape.dim(4).unwrap_static() as u32,
        kd: kernel_size[0] as u32,
        kh: kernel_size[1] as u32,
        kw: kernel_size[2] as u32,
        sd: stride[0] as u32,
        sh: stride[1] as u32,
        sw: stride[2] as u32,
        pd: padding[0] as u32,
        ph: padding[1] as u32,
        pw: padding[2] as u32,
        dd: dilation[0] as u32,
        dh: dilation[1] as u32,
        dw_dil: dilation[2] as u32,
        groups: *groups as u32,
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_im2_col(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Im2Col {
        kernel_size,
        stride,
        padding,
        dilation,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let x_shape = &graph.node(node.inputs[0]).shape;
        let out_shape = &node.shape;
        if kernel_size.len() == 2 && x_shape.rank() == 4 && out_shape.rank() == 2 {
            let n = match x_shape.dim(0) {
                rlx_ir::shape::Dim::Static(v) => v as u32,
                _ => 0,
            };
            let c_in = x_shape.dim(1).unwrap_static() as u32;
            let h = x_shape.dim(2).unwrap_static() as u32;
            let w = x_shape.dim(3).unwrap_static() as u32;
            let kh = kernel_size[0] as u32;
            let kw = kernel_size[1] as u32;
            let sh = stride.first().copied().unwrap_or(1) as u32;
            let sw = stride.get(1).copied().unwrap_or(1) as u32;
            let ph = padding.first().copied().unwrap_or(0) as u32;
            let pw = padding.get(1).copied().unwrap_or(0) as u32;
            let dh = dilation.first().copied().unwrap_or(1) as u32;
            let dw_dil = dilation.get(1).copied().unwrap_or(1) as u32;
            let h_out = rlx_ir::shape::conv2d_spatial_output(
                h as usize,
                kh as usize,
                sh as usize,
                ph as usize,
                dh as usize,
            ) as u32;
            let w_out = rlx_ir::shape::conv2d_spatial_output(
                w as usize,
                kw as usize,
                sw as usize,
                pw as usize,
                dw_dil as usize,
            ) as u32;
            Thunk::Im2Col {
                x: node_offset(arena, node.inputs[0]),
                col: node_offset(arena, node.id),
                n,
                c_in,
                h,
                w,
                h_out,
                w_out,
                kh,
                kw,
                sh,
                sw,
                ph,
                pw,
                dh,
                dw_dil,
            }
        } else {
            Thunk::Nop
        }
    }
}

#[inline(always)]
pub(crate) fn exec_conv_transpose2d(t: &Thunk, base: *mut u8) {
    let Thunk::ConvTranspose2d {
        src,
        weight,
        dst,
        n,
        c_in,
        h,
        w_in,
        c_out,
        h_out,
        w_out,
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
        dh,
        dw,
        groups,
    } = t
    else {
        unreachable!()
    };
    {
        let n = *n as usize;
        let c_in = *c_in as usize;
        let h = *h as usize;
        let w_in = *w_in as usize;
        let c_out = *c_out as usize;
        let h_out = *h_out as usize;
        let w_out = *w_out as usize;
        let groups = *groups as usize;
        let c_out_per_g = c_out.checked_div(groups).unwrap_or(c_out);
        unsafe {
            let inp = sl(*src, base, n * c_in * h * w_in);
            let wt = sl(
                *weight,
                base,
                c_in * c_out_per_g * (*kh as usize) * (*kw as usize),
            );
            let out = sl_mut(*dst, base, n * c_out * h_out * w_out);
            // Transposed conv forward is `col2im(Wᵀ @ input)` — the same GEMM +
            // col2im as `Conv2dBackwardInput`. The fast path dispatches vectorized
            // (optionally threaded) BLAS + a scatter, orders of magnitude faster than
            // the naive scalar scatter kept below as the parity reference.
            if fast_conv_enabled() && groups != 0 && c_in >= groups {
                conv_transpose2d_forward_gemm(
                    inp,
                    wt,
                    out,
                    n,
                    c_in,
                    h,
                    w_in,
                    c_out,
                    h_out,
                    w_out,
                    *kh as usize,
                    *kw as usize,
                    *sh as usize,
                    *sw as usize,
                    *ph as usize,
                    *pw as usize,
                    *dh as usize,
                    *dw as usize,
                    groups,
                );
            } else {
                crate::kernels::conv_transpose2d_nchw(
                    inp,
                    wt,
                    out,
                    n,
                    c_in,
                    h,
                    w_in,
                    c_out,
                    h_out,
                    w_out,
                    *kh as usize,
                    *kw as usize,
                    *sh as usize,
                    *sw as usize,
                    *ph as usize,
                    *pw as usize,
                    *dh as usize,
                    *dw as usize,
                    groups,
                );
            }
        }
    }
}

/// Fast NCHW `ConvTranspose2d` forward via per-(batch,group) GEMM + `col2im`.
///
/// Structurally identical to [`exec_conv2d_backward_input`] (transposed conv is the
/// gradient-w.r.t.-input of a forward conv):
///
/// ```text
///   col_n_g  = weight_gᵀ @ input_n_g          (sgemm, [c_out_per_g·kH·kW, h·w_in])
///   out_n_g  = col2im(col_n_g)                (scatter into [c_out_per_g, h_out, w_out])
/// ```
///
/// Weight layout is `[c_in, c_out/g, kH, kW]` (row `ic_off`, col `oc_off·kH·kW+kY·kW+kX`),
/// so with `trans_a` the GEMM contracts over `c_in_per_g`. Each `(ni, g)` writes a disjoint
/// output window, so the batch loop fans out over the pool; single-utterance (n=1) convs
/// still win from the vectorized BLAS GEMM vs. the scalar scatter.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_transpose2d_forward_gemm(
    inp: &[f32],
    wt: &[f32],
    out: &mut [f32],
    n: usize,
    c_in: usize,
    h: usize,
    w_in: usize,
    c_out: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
    groups: usize,
) {
    for v in out.iter_mut() {
        *v = 0.0;
    }
    let c_in_per_g = c_in / groups;
    let c_out_per_g = c_out / groups;
    // GEMM: [M, N] = [c_out_per_g·kH·kW, h·w_in], contracting K = c_in_per_g.
    let m_dim = c_out_per_g * kh * kw;
    let n_dim = h * w_in;
    let k_dim = c_in_per_g;
    if m_dim == 0 || n_dim == 0 || k_dim == 0 {
        return;
    }
    let in_stride_n = c_in * h * w_in;
    let in_stride_g = c_in_per_g * h * w_in;
    let w_stride_g = c_in_per_g * c_out_per_g * kh * kw;
    let out_stride_n = c_out * h_out * w_out;
    let out_stride_g = c_out_per_g * h_out * w_out;

    let run_unit = |ni: usize, g: usize, col: &mut [f32], out_ptr: usize| unsafe {
        let w_g_off = g * w_stride_g;
        let in_n_g_off = ni * in_stride_n + g * in_stride_g;
        let out_n_g_off = ni * out_stride_n + g * out_stride_g;
        // col = weight_gᵀ @ input_n_g.  weight_g stored [k_dim, m_dim] row-major → trans_a.
        crate::blas::sgemm_general(
            wt.as_ptr().add(w_g_off),
            inp.as_ptr().add(in_n_g_off),
            col.as_mut_ptr(),
            m_dim,
            n_dim,
            k_dim,
            1.0,
            0.0,
            /*lda=*/ m_dim,
            /*ldb=*/ n_dim,
            /*ldc=*/ n_dim,
            /*trans_a=*/ true,
            /*trans_b=*/ false,
        );
        // out_n_g += col2im(col): image dims are the (larger) output spatial; the
        // im2col "positions" (h_out/w_out params) are the input spatial h·w_in.
        let out_g =
            std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(out_n_g_off), out_stride_g);
        col2im(
            col,
            out_g,
            c_out_per_g,
            h_out,
            w_out,
            h,
            w_in,
            kh,
            kw,
            sh,
            sw,
            ph,
            pw,
            dh,
            dw,
        );
    };

    let out_addr = out.as_mut_ptr() as usize;
    if crate::pool::num_threads() > 1 && n * groups > 1 {
        // work-aware grain: a small item (EEG trials) is cheaper than a wake-up
        let grain = crate::pool::grain_for(groups * m_dim * n_dim * k_dim);
        crate::pool::par_for(n, grain, &|off, cnt| {
            let mut col = vec![0f32; m_dim * n_dim];
            for ni in off..off + cnt {
                for g in 0..groups {
                    run_unit(ni, g, &mut col, out_addr);
                }
            }
        });
    } else {
        let mut col = vec![0f32; m_dim * n_dim];
        for ni in 0..n {
            for g in 0..groups {
                run_unit(ni, g, &mut col, out_addr);
            }
        }
    }
}

pub(crate) fn exec_conv3d(t: &Thunk, base: *mut u8) {
    let Thunk::Conv3d {
        src,
        weight,
        dst,
        bias,
        act,
        scale,
        shift,
        leaky,
        n,
        c_in,
        d,
        h,
        w,
        c_out,
        d_out,
        h_out,
        w_out,
        kd,
        kh,
        kw,
        sd,
        sh,
        sw,
        pd,
        ph,
        pw,
        dd,
        dh,
        dw,
        groups,
    } = t
    else {
        unreachable!()
    };
    unsafe {
        execute_conv3d_forward_f32(
            *src,
            *weight,
            *dst,
            *n,
            *c_in,
            *d,
            *h,
            *w,
            *c_out,
            *d_out,
            *h_out,
            *w_out,
            *kd,
            *kh,
            *kw,
            *sd,
            *sh,
            *sw,
            *pd,
            *ph,
            *pw,
            *dd,
            *dh,
            *dw,
            *groups,
            base,
            *bias,
            act.and_then(super::elementwise::activation_epilogue),
            *leaky,
            scale.zip(*shift),
        );
    }
}

pub(crate) fn exec_conv_transpose3d(t: &Thunk, base: *mut u8) {
    let Thunk::ConvTranspose3d {
        src,
        weight,
        dst,
        n,
        c_in,
        d,
        h,
        w_in,
        c_out,
        d_out,
        h_out,
        w_out,
        kd,
        kh,
        kw,
        sd,
        sh,
        sw,
        pd,
        ph,
        pw,
        dd,
        dh,
        dw,
        groups,
    } = t
    else {
        unreachable!()
    };
    unsafe {
        execute_conv_transpose3d_ncdhw_f32(
            *src, *weight, *dst, *n, *c_in, *d, *h, *w_in, *c_out, *d_out, *h_out, *w_out, *kd,
            *kh, *kw, *sd, *sh, *sw, *pd, *ph, *pw, *dd, *dh, *dw, *groups, base,
        );
    }
}

#[inline(always)]
pub(crate) fn exec_resize_nearest2x(t: &Thunk, base: *mut u8) {
    let Thunk::ResizeNearest2x {
        src,
        dst,
        n,
        c,
        h,
        w,
    } = t
    else {
        unreachable!()
    };
    {
        let (n, c, h, w) = (*n as usize, *c as usize, *h as usize, *w as usize);
        let in_plane = c * h * w;
        let out_plane = c * h * 2 * w * 2;
        // `base` is a byte pointer; batch planes are f32 elements, so
        // advance by `plane * size_of::<f32>()`. (Was `base.add(ni *
        // plane)` — a 4× under-advance; only n=1 was ever tested.)
        let fsz = std::mem::size_of::<f32>();
        unsafe {
            for ni in 0..n {
                let input = sl(*src, base.add(ni * in_plane * fsz), in_plane);
                let output = sl_mut(*dst, base.add(ni * out_plane * fsz), out_plane);
                crate::kernels::resize_nearest_2x_nchw(input, output, c, h, w);
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_interpolate3d(t: &Thunk, base: *mut u8) {
    let Thunk::Interpolate3d {
        src,
        dst,
        n,
        c,
        d_in,
        h_in,
        w_in,
        d_out,
        h_out,
        w_out,
    } = t
    else {
        unreachable!()
    };
    let (n, c, d_in, h_in, w_in, d_out, h_out, w_out) = (
        *n as usize,
        *c as usize,
        *d_in as usize,
        *h_in as usize,
        *w_in as usize,
        *d_out as usize,
        *h_out as usize,
        *w_out as usize,
    );
    let in_elems = n * c * d_in * h_in * w_in;
    let out_elems = n * c * d_out * h_out * w_out;
    unsafe {
        let input = sl(*src, base, in_elems);
        let output = sl_mut(*dst, base, out_elems);
        crate::kernels::interpolate3d_ncdhw(
            input, output, n, c, d_in, h_in, w_in, d_out, h_out, w_out,
        );
    }
}

#[inline(always)]
pub(crate) fn exec_conv2_d1x1(t: &Thunk, base: *mut u8) {
    let Thunk::Conv2D1x1 {
        src,
        weight,
        dst,
        n,
        c_in,
        c_out,
        hw,
    } = t
    else {
        unreachable!()
    };
    {
        let n = *n as usize;
        let c_in = *c_in as usize;
        let c_out = *c_out as usize;
        let hw = *hw as usize;
        unsafe {
            let inp = sl(*src, base, n * c_in * hw);
            let wt = sl(*weight, base, c_out * c_in);
            let out = sl_mut(*dst, base, n * c_out * hw);
            // Per-batch sgemm: weight [c_out, c_in] @ input
            // [c_in, hw] = output [c_out, hw]. The weight is
            // shared across batches, so we get to dispatch
            // BLAS once per N (typically 1).
            for ni in 0..n {
                let in_off = ni * c_in * hw;
                let out_off = ni * c_out * hw;
                crate::blas::sgemm(
                    wt,
                    &inp[in_off..in_off + c_in * hw],
                    &mut out[out_off..out_off + c_out * hw],
                    c_out,
                    c_in,
                    hw,
                );
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_conv2_d(t: &Thunk, base: *mut u8) {
    let Thunk::Conv2D {
        src,
        weight,
        dst,
        n,
        c_in,
        h,
        w,
        c_out,
        h_out,
        w_out,
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
        dh,
        dw,
        groups,
    } = t
    else {
        unreachable!()
    };
    {
        let n = *n as usize;
        let c_in = *c_in as usize;
        let h = *h as usize;
        let w = *w as usize;
        let c_out = *c_out as usize;
        let h_out = *h_out as usize;
        let w_out = *w_out as usize;
        let kh = *kh as usize;
        let kw = *kw as usize;
        let sh = *sh as usize;
        let sw = *sw as usize;
        let ph = *ph as usize;
        let pw = *pw as usize;
        let dh = *dh as usize;
        let dw = *dw as usize;
        let groups = *groups as usize;
        let c_in_per_g = c_in / groups;
        unsafe {
            let inp = sl(*src, base, n * c_in * h * w);
            let wt = sl(*weight, base, c_out * c_in_per_g * kh * kw);
            let out = sl_mut(*dst, base, n * c_out * h_out * w_out);
            // Forward conv kernels (im2col+BLAS by default via `fast_conv_enabled`):
            //   * im2col + BLAS sgemm — measured CPU optimum for TinyConv /
            //     MNIST CNN shapes; mirrors Conv2D1x1 / Conv2dBackwardWeight.
            //   * Winograd / direct — opt-in (`RLX_WINOGRAD` / `RLX_DIRECT_CONV`);
            //     win only at higher channel counts.
            //   * reference scalar nested loop — `RLX_FAST_CONV=0`.
            // Eligibility for Winograd/direct: stride-1, no pad, dilation-1.
            let s1_nopad = sh == 1 && sw == 1 && ph == 0 && pw == 0 && dh == 1 && dw == 1;
            let winograd_ok = s1_nopad && kh == 3 && kw == 3 && groups == 1;
            // im2col materializes a `[c_in_per_g·kh·kw, h_out·w_out]` patch matrix.
            // For a large output (a 512x512 image decoder: 288·9·512² = 680 M) or a
            // large kernel (an ISTFT-as-conv vocoder head: c_in·1024·36k ≈ 38 billion)
            // that is gigabytes. Those go through it in tiles of output positions: the
            // 3-D kernel does that, and this is its case of one depth slice. Its loop
            // for unit strides is as fast from 256 MB on; the other one gathers a slice
            // on one thread, so it only takes what would need over 2 GB.
            let unit = sh == 1 && sw == 1 && dh == 1 && dw == 1 && groups == 1;
            let max_col_elems = if unit { 64 << 20 } else { 512 << 20 };
            let col_elems = (c_in_per_g * kh * kw).saturating_mul(h_out * w_out);
            if fast_conv_enabled() && groups == c_in && c_out == c_in && kh * kw > 1 {
                // Depthwise (MobileNet / YuNet blocks): im2col would build a patch matrix and
                // run one single-row GEMM per channel; a direct per-plane pass needs neither.
                conv2d_forward_depthwise(
                    inp, wt, out, n, c_in, h, w, h_out, w_out, kh, kw, sh, sw, ph, pw, dh, dw,
                );
            } else if fast_conv_enabled() && winograd_enabled() && winograd_ok {
                conv2d_forward_winograd(inp, wt, out, n, c_in, h, w, c_out, h_out, w_out);
            } else if fast_conv_enabled()
                && (direct_conv_enabled() || im2col_gemm_is_degenerate(c_out, groups, kh, kw))
                && s1_nopad
            {
                conv2d_forward_direct(
                    inp, wt, out, n, c_in, h, w, c_out, h_out, w_out, kh, kw, groups,
                );
            } else if fast_conv_enabled() && col_elems <= max_col_elems {
                conv2d_forward_im2col(
                    inp, wt, out, n, c_in, h, w, c_out, h_out, w_out, kh, kw, sh, sw, ph, pw, dh,
                    dw, groups,
                );
            } else if fast_conv_enabled() {
                crate::conv_fwd::conv3d_forward_ncdhw_f32(
                    inp, wt, out, n, c_in, 1, h, w, c_out, 1, h_out, w_out, 1, kh, kw, 1, sh, sw,
                    0, ph, pw, 1, dh, dw, groups, None,
                );
            } else {
                conv2d_forward_naive(
                    inp, wt, out, n, c_in, h, w, c_out, h_out, w_out, kh, kw, sh, sw, ph, pw, dh,
                    dw, groups,
                );
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_max_pool2d_backward(t: &Thunk, base: *mut u8) {
    let Thunk::MaxPool2dBackward {
        x,
        dy,
        dx,
        n,
        c,
        h,
        w,
        h_out,
        w_out,
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
    } = t
    else {
        unreachable!()
    };
    unsafe {
        execute_maxpool2d_backward_f32(
            *x, *dy, *dx, *n, *c, *h, *w, *h_out, *w_out, *kh, *kw, *sh, *sw, *ph, *pw, base,
        );
    }
}

#[inline(always)]
pub(crate) fn exec_max_pool3d_backward(t: &Thunk, base: *mut u8) {
    let Thunk::MaxPool3dBackward {
        x,
        dy,
        dx,
        n,
        c,
        d,
        h,
        w,
        d_out,
        h_out,
        w_out,
        kd,
        kh,
        kw,
        sd,
        sh,
        sw,
        pd,
        ph,
        pw,
    } = t
    else {
        unreachable!()
    };
    unsafe {
        let n = *n as usize;
        let c = *c as usize;
        let d = *d as usize;
        let h = *h as usize;
        let w = *w as usize;
        let d_out = *d_out as usize;
        let h_out = *h_out as usize;
        let w_out = *w_out as usize;
        let xs = sl(*x, base, n * c * d * h * w);
        let dys = sl(*dy, base, n * c * d_out * h_out * w_out);
        let dxs = sl_mut(*dx, base, n * c * d * h * w);
        crate::conv3d_bwd::maxpool3d_backward_ncdhw(
            xs,
            dys,
            dxs,
            n,
            c,
            d,
            h,
            w,
            d_out,
            h_out,
            w_out,
            *kd as usize,
            *kh as usize,
            *kw as usize,
            *sd as usize,
            *sh as usize,
            *sw as usize,
            *pd as usize,
            *ph as usize,
            *pw as usize,
        );
    }
}

#[inline(always)]
pub(crate) fn exec_conv3d_backward_input(t: &Thunk, base: *mut u8) {
    let Thunk::Conv3dBackwardInput {
        dy,
        w,
        dx,
        n,
        c_in,
        d,
        h,
        w_in,
        c_out,
        d_out,
        h_out,
        w_out,
        kd,
        kh,
        kw,
        sd,
        sh,
        sw,
        pd,
        ph,
        pw,
        dd,
        dh,
        dw,
        groups,
    } = t
    else {
        unreachable!()
    };
    unsafe {
        let n = *n as usize;
        let c_in = *c_in as usize;
        let c_out = *c_out as usize;
        let d = *d as usize;
        let h = *h as usize;
        let w_in = *w_in as usize;
        let d_out = *d_out as usize;
        let h_out = *h_out as usize;
        let w_out = *w_out as usize;
        let groups = (*groups).max(1) as usize;
        let c_in_per_g = c_in / groups;
        let dys = sl(*dy, base, n * c_out * d_out * h_out * w_out);
        let ws = sl(
            *w,
            base,
            c_out * c_in_per_g * *kd as usize * *kh as usize * *kw as usize,
        );
        let dxs = sl_mut(*dx, base, n * c_in * d * h * w_in);
        crate::conv3d_bwd::conv3d_backward_input_ncdhw(
            dys,
            ws,
            dxs,
            n,
            c_in,
            c_out,
            d,
            h,
            w_in,
            d_out,
            h_out,
            w_out,
            *kd as usize,
            *kh as usize,
            *kw as usize,
            *sd as usize,
            *sh as usize,
            *sw as usize,
            *pd as usize,
            *ph as usize,
            *pw as usize,
            *dd as usize,
            *dh as usize,
            *dw as usize,
            groups,
        );
    }
}

#[inline(always)]
pub(crate) fn exec_conv3d_backward_weight(t: &Thunk, base: *mut u8) {
    let Thunk::Conv3dBackwardWeight {
        x,
        dy,
        dw,
        n,
        c_in,
        d,
        h,
        w,
        c_out,
        d_out,
        h_out,
        w_out,
        kd,
        kh,
        kw,
        sd,
        sh,
        sw,
        pd,
        ph,
        pw,
        dd,
        dh,
        dw_dil,
        groups,
    } = t
    else {
        unreachable!()
    };
    unsafe {
        let n = *n as usize;
        let c_in = *c_in as usize;
        let c_out = *c_out as usize;
        let d = *d as usize;
        let h = *h as usize;
        let w = *w as usize;
        let d_out = *d_out as usize;
        let h_out = *h_out as usize;
        let w_out = *w_out as usize;
        let groups = (*groups).max(1) as usize;
        let c_in_per_g = c_in / groups;
        let xs = sl(*x, base, n * c_in * d * h * w);
        let dys = sl(*dy, base, n * c_out * d_out * h_out * w_out);
        let dws = sl_mut(
            *dw,
            base,
            c_out * c_in_per_g * *kd as usize * *kh as usize * *kw as usize,
        );
        crate::conv3d_bwd::conv3d_backward_weight_ncdhw(
            xs,
            dys,
            dws,
            n,
            c_in,
            c_out,
            d,
            h,
            w,
            d_out,
            h_out,
            w_out,
            *kd as usize,
            *kh as usize,
            *kw as usize,
            *sd as usize,
            *sh as usize,
            *sw as usize,
            *pd as usize,
            *ph as usize,
            *pw as usize,
            *dd as usize,
            *dh as usize,
            *dw_dil as usize,
            groups,
        );
    }
}

#[inline(always)]
pub(crate) fn exec_conv2d_backward_input(t: &Thunk, base: *mut u8) {
    let Thunk::Conv2dBackwardInput {
        dy,
        w,
        dx,
        n,
        c_in,
        h,
        w_in,
        c_out,
        h_out,
        w_out,
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
        dh,
        dw,
        groups,
    } = t
    else {
        unreachable!()
    };
    {
        // Per-group GEMM + col2im. Two orders of magnitude faster
        // than the naive 6-deep nested loop on training shapes.
        //
        //   dcol_n_g = w_g^T  @  dy_n_g            (sgemm)
        //   dx_n_g  += col2im(dcol_n_g)            (scatter-add)
        //
        // Layouts (all row-major):
        //   w_g       [c_out_per_g, c_in_per_g · kh · kw]
        //   dy_n_g    [c_out_per_g, h_out · w_out]
        //   dcol_n_g  [c_in_per_g · kh · kw, h_out · w_out]
        //   dx_n_g    [c_in_per_g, h · w_in]
        let n = *n as usize;
        let c_in = *c_in as usize;
        let h = *h as usize;
        let w_in = *w_in as usize;
        let c_out = *c_out as usize;
        let h_out = *h_out as usize;
        let w_out = *w_out as usize;
        let kh = *kh as usize;
        let kw = *kw as usize;
        let sh = *sh as usize;
        let sw = *sw as usize;
        let ph = *ph as usize;
        let pw = *pw as usize;
        let dh = *dh as usize;
        let dw = *dw as usize;
        let groups = *groups as usize;
        let c_in_per_g = c_in / groups;
        let c_out_per_g = c_out / groups;

        let m_dim = c_in_per_g * kh * kw;
        let n_dim = h_out * w_out;
        let k_dim = c_out_per_g;

        let dy_stride_n = c_out * h_out * w_out;
        let dy_stride_g = c_out_per_g * h_out * w_out;
        let w_stride_g = c_out_per_g * c_in_per_g * kh * kw;
        let dx_stride_n = c_in * h * w_in;
        let dx_stride_g = c_in_per_g * h * w_in;

        unsafe {
            let dys = sl(*dy, base, n * c_out * h_out * w_out);
            let ws = sl(*w, base, c_out * c_in_per_g * kh * kw);
            let dxs = sl_mut(*dx, base, n * c_in * h * w_in);
            for v in dxs.iter_mut() {
                *v = 0.0;
            }

            // Each (ni, g) writes a disjoint dx_n_g region (col2im
            // scatter-adds into the freshly-zeroed slice), so the batch
            // loop fans out over the pool when RLX_FAST_CONV is set —
            // each worker owns a `dcol` scratch and a raw pointer it
            // offsets into its own dx window.
            if fast_conv_enabled() {
                let dx_addr = dxs.as_mut_ptr() as usize;
                let grain = crate::pool::grain_for(groups * m_dim * n_dim * k_dim);
                crate::pool::par_for(n, grain, &|off, cnt| {
                    let mut dcol = vec![0f32; m_dim * n_dim];
                    for ni in off..off + cnt {
                        for g in 0..groups {
                            let w_g_off = g * w_stride_g;
                            let dy_n_g_off = ni * dy_stride_n + g * dy_stride_g;
                            let dx_n_g_off = ni * dx_stride_n + g * dx_stride_g;
                            crate::blas::sgemm_general(
                                ws.as_ptr().add(w_g_off),
                                dys.as_ptr().add(dy_n_g_off),
                                dcol.as_mut_ptr(),
                                m_dim,
                                n_dim,
                                k_dim,
                                1.0,
                                0.0,
                                m_dim,
                                n_dim,
                                n_dim,
                                true,
                                false,
                            );
                            let dx_g = std::slice::from_raw_parts_mut(
                                (dx_addr as *mut f32).add(dx_n_g_off),
                                dx_stride_g,
                            );
                            col2im(
                                &dcol, dx_g, c_in_per_g, h, w_in, h_out, w_out, kh, kw, sh, sw, ph,
                                pw, dh, dw,
                            );
                        }
                    }
                });
            } else {
                // Reused scratch buffer for the [m_dim, n_dim] dcol.
                let mut dcol = vec![0f32; m_dim * n_dim];
                for ni in 0..n {
                    for g in 0..groups {
                        let w_g_off = g * w_stride_g;
                        let dy_n_g_off = ni * dy_stride_n + g * dy_stride_g;
                        let dx_n_g_off = ni * dx_stride_n + g * dx_stride_g;

                        // dcol = w_g^T @ dy_n_g
                        // w_g  is stored as [k_dim rows, m_dim cols] row-major
                        // (i.e. K×M storage with lda = M = m_dim — exactly what
                        // sgemm_general wants for trans_a=true).
                        crate::blas::sgemm_general(
                            ws.as_ptr().add(w_g_off),
                            dys.as_ptr().add(dy_n_g_off),
                            dcol.as_mut_ptr(),
                            m_dim,
                            n_dim,
                            k_dim,
                            1.0,
                            0.0,
                            /*lda=*/ m_dim,
                            /*ldb=*/ n_dim,
                            /*ldc=*/ n_dim,
                            /*trans_a=*/ true,
                            /*trans_b=*/ false,
                        );

                        // dx_n_g += col2im(dcol)
                        col2im(
                            &dcol,
                            &mut dxs[dx_n_g_off..dx_n_g_off + dx_stride_g],
                            c_in_per_g,
                            h,
                            w_in,
                            h_out,
                            w_out,
                            kh,
                            kw,
                            sh,
                            sw,
                            ph,
                            pw,
                            dh,
                            dw,
                        );
                    }
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_conv2d_backward_weight(t: &Thunk, base: *mut u8) {
    let Thunk::Conv2dBackwardWeight {
        x,
        dy,
        dw,
        n,
        c_in,
        h,
        w,
        c_out,
        h_out,
        w_out,
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
        dh,
        dw_dil,
        groups,
    } = t
    else {
        unreachable!()
    };
    {
        let n = *n as usize;
        let c_in = *c_in as usize;
        let h = *h as usize;
        let w = *w as usize;
        // Per-group im2col + GEMM, summed across batch.
        //
        //   col_n_g  = im2col(x_n_g)               (gather)
        //   dw_g    += dy_n_g  @  col_n_g^T        (sgemm, β=1)
        //
        // Layouts:
        //   x_n_g     [c_in_per_g, h · w]
        //   col_n_g   [c_in_per_g · kh · kw, h_out · w_out]
        //   dy_n_g    [c_out_per_g, h_out · w_out]
        //   dw_g      [c_out_per_g, c_in_per_g · kh · kw]
        let c_out = *c_out as usize;
        let h_out = *h_out as usize;
        let w_out = *w_out as usize;
        let kh = *kh as usize;
        let kw = *kw as usize;
        let sh = *sh as usize;
        let sw = *sw as usize;
        let ph = *ph as usize;
        let pw = *pw as usize;
        let dh = *dh as usize;
        let dw_dil = *dw_dil as usize;
        let groups = *groups as usize;
        let c_in_per_g = c_in / groups;
        let c_out_per_g = c_out / groups;

        let m_dim = c_out_per_g;
        let n_dim = c_in_per_g * kh * kw;
        let k_dim = h_out * w_out;

        let x_stride_n = c_in * h * w;
        let x_stride_g = c_in_per_g * h * w;
        let dy_stride_n = c_out * h_out * w_out;
        let dy_stride_g = c_out_per_g * h_out * w_out;
        let dw_stride_g = c_out_per_g * c_in_per_g * kh * kw;

        unsafe {
            let xs = sl(*x, base, n * c_in * h * w);
            let dys = sl(*dy, base, n * c_out * h_out * w_out);
            let dws = sl_mut(*dw, base, c_out * c_in_per_g * kh * kw);
            for v in dws.iter_mut() {
                *v = 0.0;
            }

            // dw is a cross-batch reduction (β=1 accumulate), so the
            // parallel path gives each chunk of the batch a private `local`
            // dw and adds the chunks into `dws` IN CHUNK ORDER afterwards.
            // (It used to add them under a lock in finishing order, so the
            // f32 sum — and the trained weights — varied from run to run.)
            // Deterministic for a given thread count. RLX_FAST_CONV gates it.
            if fast_conv_enabled() {
                let dw_len = dws.len();
                let parts = std::sync::Mutex::new(Vec::<(usize, Vec<f32>)>::new());
                let grain = crate::pool::grain_for(groups * m_dim * n_dim * k_dim);
                crate::pool::par_for(n, grain, &|off, cnt| {
                    let mut col = vec![0f32; n_dim * k_dim];
                    let mut local = vec![0f32; dw_len];
                    for ni in off..off + cnt {
                        for g in 0..groups {
                            let x_n_g_off = ni * x_stride_n + g * x_stride_g;
                            let dy_n_g_off = ni * dy_stride_n + g * dy_stride_g;
                            let dw_g_off = g * dw_stride_g;
                            // Rows-layout im2col: col is [P, K] row-major, so
                            // the GEMM dy[c_out,P] @ col[P,K] reads col
                            // contiguously (trans_b=false) instead of the
                            // strided transposed read the [K,P] layout forced.
                            crate::im2col::im2col_rows_layout(
                                &xs[x_n_g_off..x_n_g_off + x_stride_g],
                                &mut col,
                                1,
                                c_in_per_g,
                                h,
                                w,
                                h_out,
                                w_out,
                                kh,
                                kw,
                                sh,
                                sw,
                                ph,
                                pw,
                                dh,
                                dw_dil,
                            );
                            crate::blas::sgemm_general(
                                dys.as_ptr().add(dy_n_g_off),
                                col.as_ptr(),
                                local.as_mut_ptr().add(dw_g_off),
                                m_dim,
                                n_dim,
                                k_dim,
                                1.0,
                                1.0,
                                k_dim,
                                n_dim,
                                n_dim,
                                false,
                                false,
                            );
                        }
                    }
                    parts
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push((off, local));
                });
                let mut parts = parts.into_inner().unwrap_or_else(|e| e.into_inner());
                parts.sort_unstable_by_key(|p| p.0);
                for (_, local) in parts {
                    for (d, l) in dws.iter_mut().zip(local.iter()) {
                        *d += *l;
                    }
                }
            } else {
                let mut col = vec![0f32; n_dim * k_dim];
                for ni in 0..n {
                    for g in 0..groups {
                        let x_n_g_off = ni * x_stride_n + g * x_stride_g;
                        im2col(
                            &xs[x_n_g_off..x_n_g_off + x_stride_g],
                            &mut col,
                            c_in_per_g,
                            h,
                            w,
                            h_out,
                            w_out,
                            kh,
                            kw,
                            sh,
                            sw,
                            ph,
                            pw,
                            dh,
                            dw_dil,
                        );

                        let dy_n_g_off = ni * dy_stride_n + g * dy_stride_g;
                        let dw_g_off = g * dw_stride_g;

                        // dw_g += dy_n_g @ col^T
                        //
                        // Output shape m × n_out = c_out_per_g × (c_in_per_g·kh·kw).
                        // dy_n_g is stored M×K row-major (lda = K = k_dim).
                        // col is stored as N×K row-major; with trans_b=true,
                        // sgemm_general uses ldb = K = k_dim and treats it as
                        // transposed. β=1 accumulates across the batch loop.
                        crate::blas::sgemm_general(
                            dys.as_ptr().add(dy_n_g_off),
                            col.as_ptr(),
                            dws.as_mut_ptr().add(dw_g_off),
                            m_dim,
                            n_dim,
                            k_dim,
                            1.0,
                            1.0,
                            /*lda=*/ k_dim,
                            /*ldb=*/ k_dim,
                            /*ldc=*/ n_dim,
                            /*trans_a=*/ false,
                            /*trans_b=*/ true,
                        );
                    }
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_im2_col(t: &Thunk, base: *mut u8) {
    let Thunk::Im2Col {
        x,
        col,
        n,
        c_in,
        h,
        w,
        h_out,
        w_out,
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
        dh,
        dw_dil,
    } = t
    else {
        unreachable!()
    };
    {
        let c_in = *c_in as usize;
        let h = *h as usize;
        let w = *w as usize;
        let h_out = *h_out as usize;
        let w_out = *w_out as usize;
        let kh = *kh as usize;
        let kw = *kw as usize;
        let sh = *sh as usize;
        let sw = *sw as usize;
        let ph = *ph as usize;
        let pw = *pw as usize;
        let dh = *dh as usize;
        let dw_dil = *dw_dil as usize;
        let per_batch = c_in * h * w;
        unsafe {
            let n_eff = if *n == 0 { 0usize } else { *n as usize };
            let x_floats = if n_eff == 0 {
                per_batch.max(1)
            } else {
                n_eff * per_batch
            };
            let xs = sl(*x, base, x_floats);
            let n = if *n == 0 {
                xs.len() / per_batch.max(1)
            } else {
                n_eff
            };
            let m = n * h_out * w_out;
            let k = c_in * kh * kw;
            let cols = sl_mut(*col, base, m * k);
            crate::im2col::im2col_rows_layout(
                xs, cols, n, c_in, h, w, h_out, w_out, kh, kw, sh, sw, ph, pw, dh, dw_dil,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn execute_conv2d_forward_f32(
    src: usize,
    weight: usize,
    dst: usize,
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
    dw: u32,
    groups: u32,
    base: *mut u8,
) {
    let n = n as usize;
    let c_in = c_in as usize;
    let h = h as usize;
    let w = w as usize;
    let c_out = c_out as usize;
    let h_out = h_out as usize;
    let w_out = w_out as usize;
    let kh = kh as usize;
    let kw = kw as usize;
    let sh = sh as usize;
    let sw = sw as usize;
    let ph = ph as usize;
    let pw = pw as usize;
    let dh = dh as usize;
    let dw = dw as usize;
    let groups = groups as usize;
    let c_in_per_g = c_in / groups;
    let inp = sl(src, base, n * c_in * h * w);
    let wt = sl(weight, base, c_out * c_in_per_g * kh * kw);
    let out = sl_mut(dst, base, n * c_out * h_out * w_out);
    crate::conv_fwd::conv2d_forward_nchw_f32(
        inp, wt, out, n, c_in, h, w, c_out, h_out, w_out, kh, kw, sh, sw, ph, pw, dh, dw, groups,
    );
}

/// Host / interpreter kernel for NCDHW `Thunk::Conv3d`. Slices `src`/`weight`
/// out of the arena and runs the naive 3-D forward conv. Mirrors
/// [`execute_conv2d_forward_f32`] with a depth axis.
#[allow(clippy::too_many_arguments)]
pub unsafe fn execute_conv3d_forward_f32(
    src: usize,
    weight: usize,
    dst: usize,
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
    dw: u32,
    groups: u32,
    base: *mut u8,
    bias: Option<usize>,
    act: Option<fn(f32) -> f32>,
    leaky: Option<usize>,
    affine: Option<(usize, usize)>,
) {
    let n = n as usize;
    let c_in = c_in as usize;
    let d = d as usize;
    let h = h as usize;
    let w = w as usize;
    let c_out = c_out as usize;
    let d_out = d_out as usize;
    let h_out = h_out as usize;
    let w_out = w_out as usize;
    let kd = kd as usize;
    let kh = kh as usize;
    let kw = kw as usize;
    let sd = sd as usize;
    let sh = sh as usize;
    let sw = sw as usize;
    let pd = pd as usize;
    let ph = ph as usize;
    let pw = pw as usize;
    let dd = dd as usize;
    let dh = dh as usize;
    let dw = dw as usize;
    let groups = groups as usize;
    let c_in_per_g = c_in / groups;
    let inp = sl(src, base, n * c_in * d * h * w);
    let wt = sl(weight, base, c_out * c_in_per_g * kd * kh * kw);
    let out = sl_mut(dst, base, n * c_out * d_out * h_out * w_out);
    let bias = bias.map(|b| sl(b, base, c_out));
    let epi = crate::conv_fwd::Epilogue {
        act,
        leaky: leaky.map(|a| sl(a, base, 1)[0]),
        affine: affine.map(|(s, t)| (sl(s, base, c_out), sl(t, base, c_out))),
    };
    crate::conv_fwd::conv3d_forward_ncdhw_f32_fused(
        inp, wt, out, n, c_in, d, h, w, c_out, d_out, h_out, w_out, kd, kh, kw, sd, sh, sw, pd, ph,
        pw, dd, dh, dw, groups, bias, epi,
    );
}

/// Host / interpreter kernel for NCDHW `Thunk::ConvTranspose3d`. Mirrors
/// [`execute_conv_transpose2d_nchw_f32`] with a depth axis.
#[allow(clippy::too_many_arguments)]
pub unsafe fn execute_conv_transpose3d_ncdhw_f32(
    src: usize,
    weight: usize,
    dst: usize,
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
    base: *mut u8,
) {
    let n = n as usize;
    let c_in = c_in as usize;
    let d = d as usize;
    let h = h as usize;
    let w_in = w_in as usize;
    let c_out = c_out as usize;
    let d_out = d_out as usize;
    let h_out = h_out as usize;
    let w_out = w_out as usize;
    let kd = kd as usize;
    let kh = kh as usize;
    let kw = kw as usize;
    let sd = sd as usize;
    let sh = sh as usize;
    let sw = sw as usize;
    let pd = pd as usize;
    let ph = ph as usize;
    let pw = pw as usize;
    let dd = dd as usize;
    let dh = dh as usize;
    let dw = dw as usize;
    let groups = groups as usize;
    let in_elems = n * c_in * d * h * w_in;
    let w_elems = c_in * (c_out / groups) * kd * kh * kw;
    let out_elems = n * c_out * d_out * h_out * w_out;
    let input = sl(src, base, in_elems);
    let wt = sl(weight, base, w_elems);
    let output = sl_mut(dst, base, out_elems);
    crate::kernels::conv_transpose3d_ncdhw(
        input, wt, output, n, c_in, d, h, w_in, c_out, d_out, h_out, w_out, kd, kh, kw, sd, sh, sw,
        pd, ph, pw, dd, dh, dw, groups,
    );
}

pub unsafe fn execute_maxpool2d_backward_f32(
    x: usize,
    dy: usize,
    dx: usize,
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
    base: *mut u8,
) {
    let (n, c, h, w) = (n as usize, c as usize, h as usize, w as usize);
    let (h_out, w_out) = (h_out as usize, w_out as usize);
    let (kh, kw) = (kh as usize, kw as usize);
    let (sh, sw) = (sh as usize, sw as usize);
    let (ph, pw) = (ph as usize, pw as usize);
    let xs = sl(x, base, n * c * h * w);
    let dys = sl(dy, base, n * c * h_out * w_out);
    let dxs = sl_mut(dx, base, n * c * h * w);
    // Each (n, c) plane is independent — under RLX_FAST_CONV, fan the existing
    // per-plane kernel out over the channel-batch (disjoint dx windows).
    if fast_conv_enabled() && crate::pool::should_parallelize(n * c * h * w) {
        let (in_plane, out_plane) = (h * w, h_out * w_out);
        let x_addr = xs.as_ptr() as usize;
        let dy_addr = dys.as_ptr() as usize;
        let dx_addr = dxs.as_mut_ptr() as usize;
        crate::pool::par_for(n * c, crate::pool::outer_chunk(n * c), &|off, cnt| {
            for nc in off..off + cnt {
                let xp =
                    std::slice::from_raw_parts((x_addr as *const f32).add(nc * in_plane), in_plane);
                let dyp = std::slice::from_raw_parts(
                    (dy_addr as *const f32).add(nc * out_plane),
                    out_plane,
                );
                let dxp = std::slice::from_raw_parts_mut(
                    (dx_addr as *mut f32).add(nc * in_plane),
                    in_plane,
                );
                crate::training_bwd::maxpool2d_backward_nchw(
                    xp, dyp, dxp, 1, 1, h, w, h_out, w_out, kh, kw, sh, sw, ph, pw,
                );
            }
        });
    } else {
        crate::training_bwd::maxpool2d_backward_nchw(
            xs, dys, dxs, n, c, h, w, h_out, w_out, kh, kw, sh, sw, ph, pw,
        );
    }
}

/// Host fallback for NCHW ConvTranspose2d.
pub unsafe fn execute_conv_transpose2d_nchw_f32(
    src: usize,
    weight: usize,
    dst: usize,
    n: usize,
    c_in: usize,
    h: usize,
    w_in: usize,
    c_out: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
    groups: usize,
    base: *mut u8,
) {
    let in_elems = n * c_in * h * w_in;
    let w_elems = c_in * (c_out / groups) * kh * kw;
    let out_elems = n * c_out * h_out * w_out;
    unsafe {
        let input = sl(src, base, in_elems);
        let wt = sl(weight, base, w_elems);
        let output = sl_mut(dst, base, out_elems);
        crate::kernels::conv_transpose2d_nchw(
            input, wt, output, n, c_in, h, w_in, c_out, h_out, w_out, kh, kw, sh, sw, ph, pw, dh,
            dw, groups,
        );
    }
}

/// Host fallback for nearest 2× upsample on NCHW.
pub unsafe fn execute_resize_nearest_2x_f32(
    src: usize,
    dst: usize,
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    base: *mut u8,
) {
    let in_plane = c * h * w;
    let out_plane = c * h * 2 * w * 2;
    for ni in 0..n {
        let input = unsafe {
            sl(
                src + ni * in_plane * std::mem::size_of::<f32>(),
                base,
                in_plane,
            )
        };
        let output = unsafe {
            sl_mut(
                dst + ni * out_plane * std::mem::size_of::<f32>(),
                base,
                out_plane,
            )
        };
        crate::kernels::resize_nearest_2x_nchw(input, output, c, h, w);
    }
}

/// im2col for one image (single batch + group slice).
///
/// Source `x` is `[c_in, H, W]` row-major. Destination `col` is
/// `[c_in · kH · kW, H_out · W_out]` row-major. Out-of-bounds positions
/// (in the padded region) are written as 0.
///
/// `col[(ci · kH · kW + ki · kW + kj) · n_dim + ho · W_out + wo] =
///    x[ci, ho·sh + ki·dh − ph, wo·sw + kj·dw_dil − pw]`
#[allow(clippy::too_many_arguments)]
/// Is the optimized CPU path enabled (im2col+BLAS forward conv, rayon fans
/// for pool / elementwise / bwd)? **On by default.** Set `RLX_FAST_CONV=0`
/// (or `off`/`false`/`no`) for the reference scalar kernels — used by the
/// cortexm trainer's unfused `rlx` bench bar. Process-global (`OnceLock`) so
/// a run is either fused or reference, never mixed mid-process.
pub(crate) fn fast_conv_enabled() -> bool {
    use std::sync::OnceLock;
    static FAST_CONV: OnceLock<bool> = OnceLock::new();
    *FAST_CONV.get_or_init(|| {
        let on = match rlx_ir::env::var("RLX_FAST_CONV").as_deref() {
            Some("0") | Some("off") | Some("false") | Some("no") => false,
            // unset, empty, 1/on/true/yes, or any other value → fast path
            _ => true,
        };
        if on {
            // Rayon fans + multi-threaded OpenBLAS would nest N×N workers.
            crate::blas::limit_inner_threads();
        }
        on
    })
}

/// Depthwise forward convolution (`groups == c_in == c_out`): each output plane is its input
/// plane convolved with its own `kh × kw` kernel. Per kernel tap, the output rows are walked
/// over the columns whose input lies inside the image (padding clips the range instead of
/// branching per element, so the stride-1 inner loop vectorizes); no scratch. Planes are
/// independent, so they fan out over the pool when the layer is large enough.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d_forward_depthwise(
    inp: &[f32],
    wt: &[f32],
    out: &mut [f32],
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
) {
    let work = n * c * h_out * w_out * kh * kw;
    // A 1-D layer along H (one column) is the same bytes as one along W (one row),
    // which the row loop below runs a vector at a time instead of one value per row.
    let one_column = w == 1 && w_out == 1 && kw == 1 && pw == 0;
    let (h, w, h_out, w_out, kh, kw, sh, sw, ph, pw, dh, dw) = if one_column {
        (w, h, w_out, h_out, kw, kh, sw, sh, pw, ph, dw, dh)
    } else {
        (h, w, h_out, w_out, kh, kw, sh, sw, ph, pw, dh, dw)
    };
    depthwise_planes(
        inp,
        wt,
        out,
        n,
        c,
        h,
        w,
        h_out,
        w_out,
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
        dh,
        dw,
        work >= DEPTHWISE_PAR_WORK,
    );
}

/// Multiply-adds below which a depthwise layer runs on the calling thread. A depthwise layer is
/// memory-bound and short (YuNet's largest, 16×96×160, is ~0.2 ms on one core); a fan-out
/// costs more than it saves until layers are far bigger, more so on a loaded machine.
const DEPTHWISE_PAR_WORK: usize = 1 << 24;

#[allow(clippy::too_many_arguments)]
fn depthwise_planes(
    inp: &[f32],
    wt: &[f32],
    out: &mut [f32],
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
    parallel: bool,
) {
    let (in_plane, out_plane, k_plane) = (h * w, h_out * w_out, kh * kw);
    // Per kernel column: the output columns whose input column `wo·sw + kj·dw - pw` is in
    // [0, w), and the first such input column (padding clips the range, no per-element test).
    let cols: Vec<(usize, usize, usize)> = (0..kw)
        .map(|kj| {
            let off = kj * dw;
            let wo0 = pw.saturating_sub(off).div_ceil(sw);
            let wo1 = if w + pw > off {
                (w + pw - off).div_ceil(sw).min(w_out)
            } else {
                0
            };
            (wo0, wo1.max(wo0), (wo0 * sw + off).saturating_sub(pw))
        })
        .collect();
    // One output row at a time: every tap accumulates into a row-sized buffer (L1-resident,
    // as are the few input rows it reads), written out once. Accumulating tap by tap over
    // the whole plane instead streams the output through memory `kh·kw` times, which is
    // what limits a depthwise layer on a small core.
    let plane = |nc: usize, o: &mut [f32]| {
        let x = &inp[nc * in_plane..(nc + 1) * in_plane];
        let k = &wt[(nc % c) * k_plane..(nc % c + 1) * k_plane];
        let mut acc = vec![0f32; w_out];
        for (ho, orow) in o.chunks_exact_mut(w_out).enumerate() {
            acc.fill(0.0);
            for ki in 0..kh {
                let hi = ho * sh + ki * dh;
                if hi < ph || hi - ph >= h {
                    continue;
                }
                let row = &x[(hi - ph) * w..(hi - ph + 1) * w];
                for (kj, &(wo0, wo1, wi0)) in cols.iter().enumerate() {
                    if wo0 >= wo1 {
                        continue;
                    }
                    let wv = k[ki * kw + kj];
                    let dst = &mut acc[wo0..wo1];
                    if sw == 1 {
                        for (a, i) in dst.iter_mut().zip(&row[wi0..wi0 + (wo1 - wo0)]) {
                            *a += wv * i;
                        }
                    } else {
                        for (j, a) in dst.iter_mut().enumerate() {
                            *a += wv * row[wi0 + j * sw];
                        }
                    }
                }
            }
            orow.copy_from_slice(&acc);
        }
    };
    let planes = n * c;
    if parallel && crate::pool::num_threads() > 1 && planes > 1 {
        let out_addr = out.as_mut_ptr() as usize;
        crate::pool::par_for(planes, crate::pool::outer_chunk(planes), &|off, cnt| {
            for nc in off..off + cnt {
                // SAFETY: each `nc` owns the disjoint `out_plane` block at `nc * out_plane`.
                let o = unsafe {
                    std::slice::from_raw_parts_mut(
                        (out_addr as *mut f32).add(nc * out_plane),
                        out_plane,
                    )
                };
                plane(nc, o);
            }
        });
    } else {
        for (nc, o) in out.chunks_exact_mut(out_plane).enumerate().take(planes) {
            plane(nc, o);
        }
    }
}

/// Reference forward convolution: a direct scalar nested loop. Correct and
/// dependency-free, but scalar / single-threaded with a bounds-check branch
/// in the hot loop — orders of magnitude slower on training shapes. Kept as
/// the parity oracle for `conv2d_forward_im2col` and for `RLX_FAST_CONV=0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d_forward_naive(
    inp: &[f32],
    wt: &[f32],
    out: &mut [f32],
    n: usize,
    c_in: usize,
    h: usize,
    w: usize,
    c_out: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
    groups: usize,
) {
    let c_in_per_g = c_in / groups;
    let c_out_per_g = c_out / groups;
    for ni in 0..n {
        for co in 0..c_out {
            let g = co / c_out_per_g;
            let ci_start = g * c_in_per_g;
            for ho in 0..h_out {
                for wo in 0..w_out {
                    let mut acc = 0f32;
                    for ci_off in 0..c_in_per_g {
                        let ci = ci_start + ci_off;
                        let in_chan = ((ni * c_in) + ci) * h * w;
                        let wt_chan = ((co * c_in_per_g) + ci_off) * kh * kw;
                        for ki in 0..kh {
                            for kj in 0..kw {
                                let hi = ho * sh + ki * dh;
                                let wi = wo * sw + kj * dw;
                                if hi < ph || wi < pw {
                                    continue;
                                }
                                let hi = hi - ph;
                                let wi = wi - pw;
                                if hi >= h || wi >= w {
                                    continue;
                                }
                                acc += inp[in_chan + hi * w + wi] * wt[wt_chan + ki * kw + kj];
                            }
                        }
                    }
                    out[((ni * c_out) + co) * h_out * w_out + ho * w_out + wo] = acc;
                }
            }
        }
    }
}

/// Winograd F(2×2,3×3) enabled? Read once from `RLX_WINOGRAD`. Applies only to
/// 3×3 stride-1 no-dilation groups-1 convs (the conv-net hot case).
pub(crate) fn winograd_enabled() -> bool {
    use std::sync::OnceLock;
    static W: OnceLock<bool> = OnceLock::new();
    *W.get_or_init(|| {
        matches!(
            rlx_ir::env::var("RLX_WINOGRAD").as_deref(),
            Some("1") | Some("on") | Some("true") | Some("yes")
        )
    })
}

/// Direct (no-im2col) forward conv enabled? `RLX_DIRECT_CONV`. Off by default —
/// im2col+BLAS is faster for low-channel convs; this wins only at high channels.
/// Whether im2col + GEMM is a poor fit for this convolution's shape.
///
/// im2col pays for itself by turning a convolution into a GEMM that has data
/// reuse. That reuse lives in the M dimension — `c_out` per group — because
/// every output channel re-reads the same patch matrix. When `c_out` is tiny
/// the GEMM degenerates toward a matrix-*vector* product: no blocking, no
/// register tiling, AMX idle. Meanwhile im2col still materialises a
/// `[c_in_per_g·kh·kw] x [h_out·w_out]` buffer, expanding the input by
/// `kh·kw`.
///
/// Single-channel image filtering is the pathological case. A 1280x720 7x7
/// convolution with `c_in = c_out = 1` expands a 3.7 MB image into a 181 MB
/// patch matrix in order to run a `[1x49] @ [49x921600]` matvec — pure memory
/// bandwidth, no arithmetic intensity. Measured on an M-series Mac (3 planes,
/// padded 720p):
///
/// ```text
///        im2col    direct
/// 3x3   11.60ms    1.17ms    9.9x
/// 7x7   61.75ms    4.49ms   13.8x
/// ```
///
/// The direct kernel needs zero scratch and keeps the input in cache, so it
/// wins by an order of magnitude whenever the GEMM would be this thin. This
/// only redirects shapes the GEMM path handles badly; wide-channel ML
/// convolutions still take im2col, which remains the measured optimum there.
#[inline]
pub(crate) fn im2col_gemm_is_degenerate(c_out: usize, groups: usize, kh: usize, kw: usize) -> bool {
    let gemm_m = c_out / groups.max(1);
    // Thresholds: a GEMM with M <= 4 has essentially no reuse to amortise the
    // patch matrix, and an expansion factor below 9 (a 3x3 kernel) is too
    // small for the scratch to hurt.
    gemm_m <= 4 && kh.saturating_mul(kw) >= 9
}

pub(crate) fn direct_conv_enabled() -> bool {
    use std::sync::OnceLock;
    static D: OnceLock<bool> = OnceLock::new();
    *D.get_or_init(|| {
        matches!(
            rlx_ir::env::var("RLX_DIRECT_CONV").as_deref(),
            Some("1") | Some("on") | Some("true") | Some("yes")
        )
    })
}

/// Filter transform U = G·g·Gᵀ for one 3×3 filter → 4×4 (row-major).
#[inline]
pub(crate) fn winograd_filter_transform(g: &[f32]) -> [f32; 16] {
    let mut tmp = [0f32; 12]; // 4×3 = G·g
    for j in 0..3 {
        let (g0, g1, g2) = (g[j], g[3 + j], g[6 + j]);
        tmp[j] = g0;
        tmp[3 + j] = 0.5 * (g0 + g1 + g2);
        tmp[6 + j] = 0.5 * (g0 - g1 + g2);
        tmp[9 + j] = g2;
    }
    let mut u = [0f32; 16];
    for i in 0..4 {
        let (t0, t1, t2) = (tmp[i * 3], tmp[i * 3 + 1], tmp[i * 3 + 2]);
        u[i * 4] = t0;
        u[i * 4 + 1] = 0.5 * (t0 + t1 + t2);
        u[i * 4 + 2] = 0.5 * (t0 - t1 + t2);
        u[i * 4 + 3] = t2;
    }
    u
}

/// Input transform V = Bᵀ·d·B for one 4×4 tile → 4×4 (row-major).
#[inline]
pub(crate) fn winograd_input_transform(d: &[f32; 16]) -> [f32; 16] {
    let mut t = [0f32; 16];
    for j in 0..4 {
        let (d0, d1, d2, d3) = (d[j], d[4 + j], d[8 + j], d[12 + j]);
        t[j] = d0 - d2;
        t[4 + j] = d1 + d2;
        t[8 + j] = d2 - d1;
        t[12 + j] = d1 - d3;
    }
    let mut v = [0f32; 16];
    for i in 0..4 {
        let (a0, a1, a2, a3) = (t[i * 4], t[i * 4 + 1], t[i * 4 + 2], t[i * 4 + 3]);
        v[i * 4] = a0 - a2;
        v[i * 4 + 1] = a1 + a2;
        v[i * 4 + 2] = a2 - a1;
        v[i * 4 + 3] = a1 - a3;
    }
    v
}

/// Output transform Y = Aᵀ·m·A for one 4×4 accumulator → 2×2 (row-major).
#[inline]
pub(crate) fn winograd_output_transform(m: &[f32; 16]) -> [f32; 4] {
    let mut s = [0f32; 8];
    for j in 0..4 {
        let (m0, m1, m2, m3) = (m[j], m[4 + j], m[8 + j], m[12 + j]);
        s[j] = m0 + m1 + m2;
        s[4 + j] = m1 - m2 - m3;
    }
    let mut y = [0f32; 4];
    for i in 0..2 {
        let (a0, a1, a2, a3) = (s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]);
        y[i * 2] = a0 + a1 + a2;
        y[i * 2 + 1] = a1 - a2 - a3;
    }
    y
}

/// Winograd F(2×2,3×3) forward convolution (3×3, stride 1, no dilation, groups
/// 1, valid). ~2.25× fewer multiplies than im2col by working on 4×4 tiles:
/// transform filter (G·g·Gᵀ) and input (Bᵀ·d·B), 16 channel-GEMMs (one per
/// tile position), then output transform (Aᵀ·m·A). Boundary tiles zero-pad the
/// input read and skip out-of-range output writes (handles odd H_out/W_out).
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d_forward_winograd(
    inp: &[f32],
    wt: &[f32],
    out: &mut [f32],
    n: usize,
    c_in: usize,
    h: usize,
    w: usize,
    c_out: usize,
    h_out: usize,
    w_out: usize,
) {
    let th = h_out.div_ceil(2);
    let tw = w_out.div_ceil(2);
    let tiles_per = th * tw;
    let nt = n * tiles_per;
    if nt == 0 {
        return;
    }

    // Filter transform U[p][co][ci]  (p = 0..16).
    let mut u = vec![0f32; 16 * c_out * c_in];
    for co in 0..c_out {
        for ci in 0..c_in {
            let uu = winograd_filter_transform(&wt[(co * c_in + ci) * 9..(co * c_in + ci) * 9 + 9]);
            for (p, &val) in uu.iter().enumerate() {
                u[p * c_out * c_in + co * c_in + ci] = val;
            }
        }
    }

    // Input transform V[p][ci][tile].
    let mut v = vec![0f32; 16 * c_in * nt];
    let v_addr = v.as_mut_ptr() as usize;
    let in_xform = |tile: usize| {
        let ni = tile / tiles_per;
        let rem = tile % tiles_per;
        let (h0, w0) = (2 * (rem / tw), 2 * (rem % tw));
        for ci in 0..c_in {
            let mut d = [0f32; 16];
            for di in 0..4 {
                let hh = h0 + di;
                if hh >= h {
                    continue;
                }
                let base = ((ni * c_in + ci) * h + hh) * w;
                for dj in 0..4 {
                    let ww = w0 + dj;
                    if ww < w {
                        d[di * 4 + dj] = inp[base + ww];
                    }
                }
            }
            let vv = winograd_input_transform(&d);
            for (p, &val) in vv.iter().enumerate() {
                unsafe {
                    *((v_addr as *mut f32).add(p * c_in * nt + ci * nt + tile)) = val;
                }
            }
        }
    };
    if fast_conv_enabled() && crate::pool::should_parallelize(nt * c_in * 16) {
        crate::pool::par_for(nt, crate::pool::outer_chunk(nt), &|off, cnt| {
            for t in off..off + cnt {
                in_xform(t);
            }
        });
    } else {
        for t in 0..nt {
            in_xform(t);
        }
    }

    // 16 channel-GEMMs: M[p] = U[p]·V[p]  → [c_out, nt].
    let mut m = vec![0f32; 16 * c_out * nt];
    for p in 0..16 {
        crate::blas::sgemm(
            &u[p * c_out * c_in..(p + 1) * c_out * c_in],
            &v[p * c_in * nt..(p + 1) * c_in * nt],
            &mut m[p * c_out * nt..(p + 1) * c_out * nt],
            c_out,
            c_in,
            nt,
        );
    }

    // Output transform + scatter.
    let out_addr = out.as_mut_ptr() as usize;
    let out_xform = |tile: usize| {
        let ni = tile / tiles_per;
        let rem = tile % tiles_per;
        let (ho0, wo0) = (2 * (rem / tw), 2 * (rem % tw));
        for co in 0..c_out {
            let mut mm = [0f32; 16];
            for (p, slot) in mm.iter_mut().enumerate() {
                *slot = m[p * c_out * nt + co * nt + tile];
            }
            let y = winograd_output_transform(&mm);
            for yi in 0..2 {
                let oh = ho0 + yi;
                if oh >= h_out {
                    continue;
                }
                for yj in 0..2 {
                    let ow = wo0 + yj;
                    if ow < w_out {
                        unsafe {
                            *((out_addr as *mut f32)
                                .add(((ni * c_out + co) * h_out + oh) * w_out + ow)) =
                                y[yi * 2 + yj];
                        }
                    }
                }
            }
        }
    };
    if fast_conv_enabled() && crate::pool::should_parallelize(nt * c_out * 16) {
        crate::pool::par_for(nt, crate::pool::outer_chunk(nt), &|off, cnt| {
            for t in off..off + cnt {
                out_xform(t);
            }
        });
    } else {
        for t in 0..nt {
            out_xform(t);
        }
    }
}

/// Direct forward convolution for the stride-1, no-padding, dilation-1 case
/// (the conv-net hot path). Unlike im2col it never materialises the 9×-expanded
/// patch buffer — each output plane stays L1-resident while we accumulate over
/// (c_in, kh, kw), and the innermost loop is a contiguous SAXPY over the output
/// row (`out[wo] += w * in[wo+kj]`) that autovectorizes. Compute-bound, not
/// bandwidth-bound — the win over im2col for low-channel convs. Parallel over
/// (batch × c_out); caller guarantees stride/pad/dilation eligibility.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d_forward_direct(
    inp: &[f32],
    wt: &[f32],
    out: &mut [f32],
    n: usize,
    c_in: usize,
    h: usize,
    w: usize,
    c_out: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    groups: usize,
) {
    let c_in_per_g = c_in / groups;
    let c_out_per_g = c_out / groups;
    let out_plane = h_out * w_out;
    let in_plane = h * w;
    let out_addr = out.as_mut_ptr() as usize;
    let compute = |nco: usize| {
        let ni = nco / c_out;
        let co = nco % c_out;
        let ci_start = (co / c_out_per_g) * c_in_per_g;
        let out_base = (ni * c_out + co) * out_plane;
        let op = unsafe {
            std::slice::from_raw_parts_mut((out_addr as *mut f32).add(out_base), out_plane)
        };
        for v in op.iter_mut() {
            *v = 0.0;
        }
        for ci_off in 0..c_in_per_g {
            let in_base = (ni * c_in + ci_start + ci_off) * in_plane;
            let wt_base = (co * c_in_per_g + ci_off) * kh * kw;
            for ki in 0..kh {
                for kj in 0..kw {
                    let wv = wt[wt_base + ki * kw + kj];
                    for ho in 0..h_out {
                        let in_row = in_base + (ho + ki) * w + kj;
                        let dst = &mut op[ho * w_out..ho * w_out + w_out];
                        let src = &inp[in_row..in_row + w_out];
                        for wo in 0..w_out {
                            dst[wo] += wv * src[wo];
                        }
                    }
                }
            }
        }
    };
    if fast_conv_enabled() && crate::pool::should_parallelize(n * c_out * out_plane) {
        crate::pool::par_for(
            n * c_out,
            crate::pool::outer_chunk(n * c_out),
            &|off, cnt| {
                for nco in off..off + cnt {
                    compute(nco);
                }
            },
        );
    } else {
        for nco in 0..n * c_out {
            compute(nco);
        }
    }
}

/// im2col + BLAS forward convolution. For each (batch, group) we gather the
/// receptive-field patches into a `[c_in_per_g·kH·kW, H_out·W_out]` column
/// matrix and dispatch a single `sgemm`:
///
/// ```text
///   out_n_g [c_out_per_g, P]  =  weight_g [c_out_per_g, K]  @  col [K, P]
/// ```
///
/// The result lands in NCHW directly (matching `Conv2D1x1`). The batch loop
/// is embarrassingly parallel — each image writes a disjoint output region —
/// so it fans out over the thread pool, each worker owning a `col` scratch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d_forward_im2col(
    inp: &[f32],
    wt: &[f32],
    out: &mut [f32],
    n: usize,
    c_in: usize,
    h: usize,
    w: usize,
    c_out: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
    groups: usize,
) {
    let c_in_per_g = c_in / groups;
    let c_out_per_g = c_out / groups;
    let k_dim = c_in_per_g * kh * kw; // im2col rows (contraction dim)
    let p_dim = h_out * w_out; // spatial positions
    let x_stride_n = c_in * h * w;
    let x_stride_g = c_in_per_g * h * w;
    let out_stride_n = c_out * h_out * w_out;
    let out_stride_g = c_out_per_g * p_dim;
    let w_stride_g = c_out_per_g * k_dim;

    // When the batch (`n·groups`) is too small to fill the cores — the common
    // single-utterance generative case (n=1, groups=1), e.g. a HiFi-GAN vocoder
    // whose per-conv im2col over a long sequence dominates — batch-parallelism
    // leaves every core but one idle. Fall back to parallelizing the *im2col
    // fill* over `c_in` (each `ci` owns a disjoint block of col rows) and let
    // BLAS thread the GEMM. Bit-identical to the serial path (independent
    // writes / same reduction order).
    if n * groups < crate::pool::num_threads() {
        let mut col = vec![0f32; k_dim * p_dim];
        for ni in 0..n {
            for g in 0..groups {
                let x_off = ni * x_stride_n + g * x_stride_g;
                im2col_par(
                    &inp[x_off..x_off + x_stride_g],
                    &mut col,
                    c_in_per_g,
                    h,
                    w,
                    h_out,
                    w_out,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    dh,
                    dw,
                );
                let w_off = g * w_stride_g;
                let o_off = ni * out_stride_n + g * out_stride_g;
                let out_g = &mut out[o_off..o_off + out_stride_g];
                // sgemm_auto: single-batch vocoder/DiT convs were stuck on
                // 1-thread BLAS while im2col alone used the pool.
                crate::blas::sgemm_auto(
                    &wt[w_off..w_off + w_stride_g],
                    &col,
                    out_g,
                    c_out_per_g,
                    k_dim,
                    p_dim,
                );
            }
        }
        return;
    }

    // Hand each worker the output base as a raw address: every (ni, g) writes
    // a disjoint `[out_stride_g]` window, so the aliasing is provably safe.
    let out_addr = out.as_mut_ptr() as usize;
    // work-aware grain: a small item (EEG trials) is cheaper than a wake-up
    let grain = crate::pool::grain_for(groups * c_out_per_g * k_dim * p_dim);
    crate::pool::par_for(n, grain, &|off, cnt| {
        let mut col = vec![0f32; k_dim * p_dim];
        for ni in off..off + cnt {
            for g in 0..groups {
                let x_off = ni * x_stride_n + g * x_stride_g;
                im2col(
                    &inp[x_off..x_off + x_stride_g],
                    &mut col,
                    c_in_per_g,
                    h,
                    w,
                    h_out,
                    w_out,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    dh,
                    dw,
                );
                let w_off = g * w_stride_g;
                let o_off = ni * out_stride_n + g * out_stride_g;
                let out_g = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut f32).add(o_off), out_stride_g)
                };
                crate::blas::sgemm(
                    &wt[w_off..w_off + w_stride_g],
                    &col,
                    out_g,
                    c_out_per_g,
                    k_dim,
                    p_dim,
                );
            }
        }
    });
}

/// `im2col` with the patch gather parallelized over input channels. Each `ci`
/// owns the disjoint col-row block `[ci·kH·kW, (ci+1)·kH·kW)`, so the concurrent
/// writes never overlap. Used for small-batch convs where the outer
/// batch-parallel loop can't keep the cores busy.
#[allow(clippy::too_many_arguments)]
pub(crate) fn im2col_par(
    x: &[f32],
    col: &mut [f32],
    c_in: usize,
    h: usize,
    w: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw_dil: usize,
) {
    let n_dim = h_out * w_out;
    debug_assert_eq!(col.len(), c_in * kh * kw * n_dim);
    debug_assert_eq!(x.len(), c_in * h * w);
    if c_in < 2 || !crate::pool::should_parallelize(c_in * kh * kw * n_dim) {
        im2col(
            x, col, c_in, h, w, h_out, w_out, kh, kw, sh, sw, ph, pw, dh, dw_dil,
        );
        return;
    }
    let col_addr = col.as_mut_ptr() as usize;
    crate::pool::par_for(c_in, 1, &|off, cnt| {
        for ci in off..off + cnt {
            for ki in 0..kh {
                for kj in 0..kw {
                    let row = ((ci * kh) + ki) * kw + kj;
                    let row_off = row * n_dim;
                    // SAFETY: disjoint per (ci, ki, kj) — no two workers touch
                    // the same row window.
                    let col_row = unsafe {
                        std::slice::from_raw_parts_mut((col_addr as *mut f32).add(row_off), n_dim)
                    };
                    fill_col_row(
                        x, col_row, ci, ki, kj, h, w, w_out, sh, sw, ph, pw, dh, dw_dil,
                    );
                }
            }
        }
    });
}

pub(crate) fn im2col(
    x: &[f32],
    col: &mut [f32],
    c_in: usize,
    h: usize,
    w: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw_dil: usize,
) {
    let n_dim = h_out * w_out;
    debug_assert_eq!(col.len(), c_in * kh * kw * n_dim);
    debug_assert_eq!(x.len(), c_in * h * w);
    for ci in 0..c_in {
        for ki in 0..kh {
            for kj in 0..kw {
                let row = ((ci * kh) + ki) * kw + kj;
                let col_row = &mut col[row * n_dim..(row + 1) * n_dim];
                fill_col_row(
                    x, col_row, ci, ki, kj, h, w, w_out, sh, sw, ph, pw, dh, dw_dil,
                );
            }
        }
    }
}

/// One im2col row: kernel tap `(ki, kj)` of input channel `ci` at every output
/// position, `[h_out · w_out]`. The in-bounds positions `wo` of an output row
/// are one range `lo..hi` (it depends on `kj` alone): zero the padding on
/// either side, copy the range (one slice at stride 1).
#[allow(clippy::too_many_arguments)]
#[inline]
fn fill_col_row(
    x: &[f32],
    col_row: &mut [f32],
    ci: usize,
    ki: usize,
    kj: usize,
    h: usize,
    w: usize,
    w_out: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw_dil: usize,
) {
    if w_out == 0 {
        return;
    }
    let (lo, hi, base) = wo_range(kj, dw_dil, pw, sw, w, w_out);
    for (ho, out) in col_row.chunks_exact_mut(w_out).enumerate() {
        let hr = (ho * sh + ki * dh) as isize - ph as isize;
        if hr < 0 || hr >= h as isize || lo == hi {
            out.fill(0.0);
            continue;
        }
        let xrow = &x[(ci * h + hr as usize) * w..][..w];
        out[..lo].fill(0.0);
        out[hi..].fill(0.0);
        let first = (lo as isize * sw as isize + base) as usize;
        if sw == 1 {
            out[lo..hi].copy_from_slice(&xrow[first..first + (hi - lo)]);
        } else {
            for (j, v) in out[lo..hi].iter_mut().enumerate() {
                *v = xrow[first + j * sw];
            }
        }
    }
}

/// The output columns `wo` (as `lo..hi`) whose input column
/// `wo·sw + kj·dw − pw` lies in `0..w`, and that offset `kj·dw − pw`. It
/// depends on the kernel column alone, so im2col and col2im work it out once
/// per tap instead of testing every position.
fn wo_range(
    kj: usize,
    dw_dil: usize,
    pw: usize,
    sw: usize,
    w: usize,
    w_out: usize,
) -> (usize, usize, isize) {
    let base = (kj * dw_dil) as isize - pw as isize;
    let (sw, w) = (sw as isize, w as isize);
    let lo = if base >= 0 {
        0
    } else {
        ((-base + sw - 1) / sw) as usize
    }
    .min(w_out);
    let hi = if base >= w {
        0
    } else {
        ((w - base + sw - 1) / sw) as usize
    }
    .clamp(lo, w_out);
    (lo, hi, base)
}

/// col2im — inverse of `im2col` with scatter-accumulation. The caller
/// is responsible for zeroing `x` if it doesn't already start zero
/// (the conv-input-grad path zeros once before the batch loop).
///
/// `x[ci, hi, wi] += col[(ci · kH · kW + ki · kW + kj) · n_dim + ho · W_out + wo]`
/// for all `(ki, kj, ho, wo)` whose `(hi, wi)` lands in `[0, H) × [0, W)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn col2im(
    col: &[f32],
    x: &mut [f32],
    c_in: usize,
    h: usize,
    w: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw_dil: usize,
) {
    let n_dim = h_out * w_out;
    debug_assert_eq!(col.len(), c_in * kh * kw * n_dim);
    debug_assert_eq!(x.len(), c_in * h * w);
    // Each input element receives the same additions in the same order as a
    // per-position loop with a bounds test; the in-bounds outputs of a row are
    // just one range (`wo_range`), added as one slice at stride 1.
    for ci in 0..c_in {
        for ki in 0..kh {
            for kj in 0..kw {
                let row_off = (((ci * kh) + ki) * kw + kj) * n_dim;
                let (lo, hi_wo, base) = wo_range(kj, dw_dil, pw, sw, w, w_out);
                if lo == hi_wo {
                    continue;
                }
                for ho in 0..h_out {
                    let hi = (ho * sh + ki * dh) as isize - ph as isize;
                    if hi < 0 || hi >= h as isize {
                        continue;
                    }
                    let xrow = &mut x[(ci * h + hi as usize) * w..][..w];
                    let src = &col[row_off + ho * w_out + lo..row_off + ho * w_out + hi_wo];
                    let first = (lo as isize * sw as isize + base) as usize;
                    if sw == 1 {
                        for (xv, cv) in xrow[first..first + src.len()].iter_mut().zip(src) {
                            *xv += *cv;
                        }
                    } else {
                        for (j, cv) in src.iter().enumerate() {
                            xrow[first + j * sw] += *cv;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The depthwise kernel against the reference loop, over strides, padding, dilation and
    /// kernel shapes (including padding wider than the kernel reach and 1-wide images).
    #[test]
    fn depthwise_matches_the_reference() {
        let cases = [
            // n, c, h, w, kh, kw, sh, sw, ph, pw, dh, dw
            (1, 16, 12, 20, 3, 3, 1, 1, 1, 1, 1, 1),
            (2, 5, 9, 7, 3, 3, 2, 2, 1, 1, 1, 1),
            (1, 4, 6, 10, 5, 5, 1, 1, 2, 2, 1, 1),
            (1, 3, 8, 8, 3, 3, 1, 1, 2, 2, 2, 2),
            (1, 6, 5, 1, 3, 1, 1, 1, 1, 0, 1, 1),
            (2, 3, 40, 1, 9, 1, 2, 1, 4, 0, 1, 1),
            (1, 4, 33, 1, 3, 1, 1, 1, 6, 0, 5, 1),
            (1, 2, 9, 1, 3, 1, 1, 1, 1, 1, 1, 1),
            (1, 2, 4, 4, 1, 1, 1, 1, 0, 0, 1, 1),
            (1, 3, 7, 9, 3, 5, 2, 1, 0, 3, 1, 1),
            (1, 64, 24, 40, 3, 3, 1, 1, 1, 1, 1, 1),
        ];
        for (n, c, h, w, kh, kw, sh, sw, ph, pw, dh, dw) in cases {
            let h_out = (h + 2 * ph - dh * (kh - 1) - 1) / sh + 1;
            let w_out = (w + 2 * pw - dw * (kw - 1) - 1) / sw + 1;
            let x: Vec<f32> = (0..n * c * h * w)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
                .collect();
            let k: Vec<f32> = (0..c * kh * kw)
                .map(|i| ((i * 13 % 29) as f32 - 14.0) / 7.0)
                .collect();
            let mut got = vec![f32::NAN; n * c * h_out * w_out];
            let mut want = vec![0f32; got.len()];
            conv2d_forward_depthwise(
                &x, &k, &mut got, n, c, h, w, h_out, w_out, kh, kw, sh, sw, ph, pw, dh, dw,
            );
            conv2d_forward_naive(
                &x, &k, &mut want, n, c, h, w, c, h_out, w_out, kh, kw, sh, sw, ph, pw, dh, dw, c,
            );
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-4 * (1.0 + b.abs()),
                    "case {:?} at {i}: {a} vs {b}",
                    (n, c, h, w, kh, kw, sh, sw, ph, pw, dh, dw)
                );
            }
        }
    }

    /// Timing, not correctness: depthwise 3×3 (YuNet / MobileNet shapes), the direct kernel
    /// against im2col + GEMM.
    #[test]
    #[ignore]
    fn depthwise_timing() {
        for (c, h, w) in [(16, 96, 160), (64, 24, 40), (64, 12, 20), (64, 6, 10)] {
            let x: Vec<f32> = (0..c * h * w).map(|i| (i % 17) as f32).collect();
            let k: Vec<f32> = (0..c * 9).map(|i| (i % 5) as f32).collect();
            let mut o = vec![0f32; c * h * w];
            let reps = (20_000_000 / (c * h * w * 9)).max(5);
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                conv2d_forward_im2col(
                    &x, &k, &mut o, 1, c, h, w, c, h, w, 3, 3, 1, 1, 1, 1, 1, 1, c,
                );
            }
            let im2col = t0.elapsed().as_secs_f64() / reps as f64;
            let mut t = [0.0; 2];
            for (i, par) in [false, true].into_iter().enumerate() {
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    depthwise_planes(
                        &x, &k, &mut o, 1, c, h, w, h, w, 3, 3, 1, 1, 1, 1, 1, 1, par,
                    );
                }
                t[i] = t0.elapsed().as_secs_f64() / reps as f64;
            }
            println!(
                "depthwise {c}x{h}x{w}: im2col {:.1} µs, direct {:.1} µs serial / {:.1} µs threaded",
                im2col * 1e6,
                t[0] * 1e6,
                t[1] * 1e6
            );
        }
    }

    /// Timing, not correctness: a 1-D depthwise layer along H (Conformer, codec
    /// decoders), one value per row against one row.
    #[test]
    #[ignore]
    fn depthwise_one_column_timing() {
        for (c, h, k) in [(256, 500, 31), (512, 4000, 7)] {
            let x: Vec<f32> = (0..c * h).map(|i| (i % 17) as f32).collect();
            let w: Vec<f32> = (0..c * k).map(|i| (i % 5) as f32).collect();
            let (mut by_row, mut swapped) = (vec![0f32; c * h], vec![0f32; c * h]);
            let p = k / 2;
            let time = |f: &mut dyn FnMut()| {
                (0..7)
                    .map(|_| {
                        let t = std::time::Instant::now();
                        f();
                        t.elapsed().as_secs_f64() * 1e3
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            let old = time(&mut || {
                depthwise_planes(
                    &x,
                    &w,
                    &mut by_row,
                    1,
                    c,
                    h,
                    1,
                    h,
                    1,
                    k,
                    1,
                    1,
                    1,
                    p,
                    0,
                    1,
                    1,
                    false,
                )
            });
            let new = time(&mut || {
                conv2d_forward_depthwise(
                    &x,
                    &w,
                    &mut swapped,
                    1,
                    c,
                    h,
                    1,
                    h,
                    1,
                    k,
                    1,
                    1,
                    1,
                    p,
                    0,
                    1,
                    1,
                )
            });
            assert_eq!(by_row, swapped);
            println!("depthwise {c}x{h}, kernel {k}: by row {old:.2} ms, as one row {new:.2} ms");
        }
    }

    /// The per-element loop `fill_col_row` replaced, as the definition.
    #[allow(clippy::too_many_arguments)]
    fn im2col_reference(
        x: &[f32],
        col: &mut [f32],
        c_in: usize,
        h: usize,
        w: usize,
        h_out: usize,
        w_out: usize,
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        ph: usize,
        pw: usize,
        dh: usize,
        dw_dil: usize,
    ) {
        let n_dim = h_out * w_out;
        for ci in 0..c_in {
            for ki in 0..kh {
                for kj in 0..kw {
                    let row_off = (((ci * kh) + ki) * kw + kj) * n_dim;
                    for ho in 0..h_out {
                        for wo in 0..w_out {
                            let hi = (ho * sh + ki * dh) as isize - ph as isize;
                            let wi = (wo * sw + kj * dw_dil) as isize - pw as isize;
                            col[row_off + ho * w_out + wo] =
                                if hi < 0 || hi >= h as isize || wi < 0 || wi >= w as isize {
                                    0.0
                                } else {
                                    x[(ci * h + hi as usize) * w + wi as usize]
                                };
                        }
                    }
                }
            }
        }
    }

    /// Timing, not correctness: `im2col` against the per-element loop on EEG
    /// decoder conv shapes, alternating which runs first.
    #[test]
    #[ignore]
    fn forward_gather_timing() {
        let shapes = [
            ("eegnet temporal", 1, 8, 256, 1, 64, 32),
            ("eegnet spatial", 16, 8, 256, 8, 1, 0),
            ("shallow temporal", 1, 22, 512, 1, 25, 0),
            ("pointwise", 16, 1, 256, 1, 1, 0),
            ("short rows", 16, 8, 6, 3, 3, 1),
        ];
        for (name, c_in, h, w, kh, kw, pw) in shapes {
            let h_out = h - kh + 1;
            let w_out = w + 2 * pw - kw + 1;
            let x: Vec<f32> = (0..c_in * h * w).map(|i| i as f32).collect();
            let mut col = vec![0f32; c_in * kh * kw * h_out * w_out];
            let reps = (2_000_000 / col.len()).max(3);
            let mut t = [0f64; 2];
            for round in 0..6 {
                for which in [round % 2, 1 - round % 2] {
                    let t0 = std::time::Instant::now();
                    for _ in 0..reps {
                        if which == 0 {
                            im2col_reference(
                                &x, &mut col, c_in, h, w, h_out, w_out, kh, kw, 1, 1, 0, pw, 1, 1,
                            );
                        } else {
                            im2col(
                                &x, &mut col, c_in, h, w, h_out, w_out, kh, kw, 1, 1, 0, pw, 1, 1,
                            );
                        }
                        std::hint::black_box(&col);
                    }
                    t[which] += t0.elapsed().as_secs_f64();
                }
            }
            println!(
                "im2col {name:18}: old {:.3}s  new {:.3}s  new/old {:.2}",
                t[0],
                t[1],
                t[1] / t[0]
            );
            let mut xg = vec![0f32; c_in * h * w];
            let mut t = [0f64; 2];
            for round in 0..6 {
                for which in [round % 2, 1 - round % 2] {
                    let t0 = std::time::Instant::now();
                    for _ in 0..reps {
                        if which == 0 {
                            col2im_reference(
                                &col, &mut xg, c_in, h, w, h_out, w_out, kh, kw, 1, 1, 0, pw, 1, 1,
                            );
                        } else {
                            col2im(
                                &col, &mut xg, c_in, h, w, h_out, w_out, kh, kw, 1, 1, 0, pw, 1, 1,
                            );
                        }
                        std::hint::black_box(&xg);
                    }
                    t[which] += t0.elapsed().as_secs_f64();
                }
            }
            println!(
                "col2im {name:18}: old {:.3}s  new {:.3}s  new/old {:.2}",
                t[0],
                t[1],
                t[1] / t[0]
            );
        }
    }

    /// The original `col2im`, a bounds test per position, as the definition.
    #[allow(clippy::too_many_arguments)]
    fn col2im_reference(
        col: &[f32],
        x: &mut [f32],
        c_in: usize,
        h: usize,
        w: usize,
        h_out: usize,
        w_out: usize,
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        ph: usize,
        pw: usize,
        dh: usize,
        dw_dil: usize,
    ) {
        let n_dim = h_out * w_out;
        for ci in 0..c_in {
            for ki in 0..kh {
                for kj in 0..kw {
                    let row_off = (((ci * kh) + ki) * kw + kj) * n_dim;
                    for ho in 0..h_out {
                        let hi = (ho * sh + ki * dh) as isize - ph as isize;
                        if hi < 0 || hi >= h as isize {
                            continue;
                        }
                        let in_row_off = (ci * h + hi as usize) * w;
                        for wo in 0..w_out {
                            let wi = (wo * sw + kj * dw_dil) as isize - pw as isize;
                            if wi < 0 || wi >= w as isize {
                                continue;
                            }
                            x[in_row_off + wi as usize] += col[row_off + ho * w_out + wo];
                        }
                    }
                }
            }
        }
    }

    /// `col2im` bit for bit against the original over the same shapes as the
    /// im2col test, accumulating into a non-zero `x` (the order of additions
    /// into each element is what has to match).
    #[test]
    fn col2im_matches_the_per_element_loop() {
        let mut cases = 0;
        for &(c_in, h, w) in &[
            (3usize, 1usize, 1usize),
            (3, 1, 7),
            (2, 3, 5),
            (3, 4, 9),
            (2, 2, 16),
            (2, 3, 40),
        ] {
            for &(kh, kw) in &[(1usize, 1usize), (1, 3), (2, 2), (1, 9), (3, 4)] {
                for &(sh, sw) in &[(1usize, 1usize), (2, 3), (1, 2)] {
                    for &(ph, pw) in &[(0usize, 0usize), (1, 2), (0, 5), (2, 9)] {
                        for &(dh, dw) in &[(1usize, 1usize), (2, 3), (1, 2)] {
                            let (reach_h, reach_w) = ((kh - 1) * dh + 1, (kw - 1) * dw + 1);
                            if h + 2 * ph < reach_h || w + 2 * pw < reach_w {
                                continue;
                            }
                            let h_out = (h + 2 * ph - reach_h) / sh + 1;
                            let w_out = (w + 2 * pw - reach_w) / sw + 1;
                            let col: Vec<f32> = (0..c_in * kh * kw * h_out * w_out)
                                .map(|i| ((i * 37) % 101) as f32 * 0.013 - 0.6)
                                .collect();
                            let x0: Vec<f32> =
                                (0..c_in * h * w).map(|i| 1.0 / (i as f32 + 3.0)).collect();
                            let (mut got, mut want) = (x0.clone(), x0);
                            col2im(
                                &col, &mut got, c_in, h, w, h_out, w_out, kh, kw, sh, sw, ph, pw,
                                dh, dw,
                            );
                            col2im_reference(
                                &col, &mut want, c_in, h, w, h_out, w_out, kh, kw, sh, sw, ph, pw,
                                dh, dw,
                            );
                            assert!(
                                got.iter()
                                    .zip(&want)
                                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                                "c{c_in} h{h} w{w} k{kh}x{kw} s{sh},{sw} p{ph},{pw} d{dh},{dw}"
                            );
                            cases += 1;
                        }
                    }
                }
            }
        }
        assert!(cases > 600, "{cases} cases");
    }

    /// `im2col` and `im2col_par` bit for bit against the per-element loop over
    /// strides, padding (wider than the kernel's reach too), dilation and
    /// kernels wider than the input; the last size is large enough for
    /// `im2col_par` to take its parallel path.
    #[test]
    fn im2col_matches_the_per_element_loop() {
        let mut cases = 0;
        let mut shapes: Vec<(usize, usize, usize)> =
            vec![(3, 1, 1), (3, 1, 7), (2, 3, 5), (3, 4, 9), (2, 2, 16)];
        shapes.push((16, 8, 512)); // parallel path
        for &(c_in, h, w) in &shapes {
            for &(kh, kw) in &[(1usize, 1usize), (1, 3), (2, 2), (1, 9), (3, 4)] {
                for &(sh, sw) in &[(1usize, 1usize), (2, 3), (1, 2)] {
                    for &(ph, pw) in &[(0usize, 0usize), (1, 2), (0, 5), (2, 9)] {
                        for &(dh, dw) in &[(1usize, 1usize), (2, 3), (1, 2)] {
                            let (reach_h, reach_w) = ((kh - 1) * dh + 1, (kw - 1) * dw + 1);
                            if h + 2 * ph < reach_h || w + 2 * pw < reach_w {
                                continue;
                            }
                            let h_out = (h + 2 * ph - reach_h) / sh + 1;
                            let w_out = (w + 2 * pw - reach_w) / sw + 1;
                            let x: Vec<f32> =
                                (0..c_in * h * w).map(|i| i as f32 * 0.25 - 3.0).collect();
                            let len = c_in * kh * kw * h_out * w_out;
                            let mut want = vec![f32::NAN; len];
                            im2col_reference(
                                &x, &mut want, c_in, h, w, h_out, w_out, kh, kw, sh, sw, ph, pw,
                                dh, dw,
                            );
                            let what = format!(
                                "c{c_in} h{h} w{w} k{kh}x{kw} s{sh},{sw} p{ph},{pw} d{dh},{dw}"
                            );
                            let mut got = vec![f32::NAN; len];
                            im2col(
                                &x, &mut got, c_in, h, w, h_out, w_out, kh, kw, sh, sw, ph, pw, dh,
                                dw,
                            );
                            assert!(
                                got.iter()
                                    .zip(&want)
                                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                                "im2col {what}"
                            );
                            let mut got = vec![f32::NAN; len];
                            im2col_par(
                                &x, &mut got, c_in, h, w, h_out, w_out, kh, kw, sh, sw, ph, pw, dh,
                                dw,
                            );
                            assert!(
                                got.iter()
                                    .zip(&want)
                                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                                "im2col_par {what}"
                            );
                            cases += 1;
                        }
                    }
                }
            }
        }
        assert!(cases > 600, "{cases} cases");
    }
}
