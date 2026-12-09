// SPDX-License-Identifier: MIT OR Apache-2.0
//! ONNX ops lowered as compositions of existing HIR primitives: `Selu`,
//! variadic `Sum`, `LogSoftmax` and 4-D bilinear `GridSample`.

use super::*;
use rlx_ir::op::{CmpOp, ReduceOp};

/// ONNX `Selu(x) = gamma * (x > 0 ? x : alpha * (exp(x) - 1))`.
pub(super) fn lower_selu(
    m: &mut HirMut<'_>,
    ctx: &mut LowerCtx<'_>,
    node: &BundleNode,
) -> Result<bool> {
    let x = ctx.tensor(&node.inputs[0])?;
    let alpha = node
        .attrs
        .get("alpha")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.673_263_192_176_818_8) as f32;
    let gamma = node
        .attrs
        .get("gamma")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.050_701_022_148_132_3) as f32;
    let s = unary_out_shape(ctx, node, m, x);
    let name = &node.name;
    let pos = m.add_node(Op::Activation(Activation::Relu), vec![x], s.clone());
    // min(x, 0) = -relu(-x)
    let negx = m.add_node(Op::Activation(Activation::Neg), vec![x], s.clone());
    let relu_negx = m.add_node(Op::Activation(Activation::Relu), vec![negx], s.clone());
    let min_x0 = m.add_node(Op::Activation(Activation::Neg), vec![relu_negx], s.clone());
    let ex = m.add_node(Op::Activation(Activation::Exp), vec![min_x0], s.clone());
    let one = ctx.f32_scalar_param(m, &format!("__selu_one__/{name}"), 1.0);
    let exm1 = m.add_node(Op::Binary(BinaryOp::Sub), vec![ex, one], s.clone());
    let a = ctx.f32_scalar_param(m, &format!("__selu_alpha__/{name}"), alpha);
    let neg_part = m.add_node(Op::Binary(BinaryOp::Mul), vec![exm1, a], s.clone());
    let elu = m.add_node(Op::Binary(BinaryOp::Add), vec![pos, neg_part], s.clone());
    let g = ctx.f32_scalar_param(m, &format!("__selu_gamma__/{name}"), gamma);
    let id = m.add_node(Op::Binary(BinaryOp::Mul), vec![elu, g], s);
    ctx.env.insert(node.outputs[0].clone(), id);
    Ok(true)
}

/// ONNX variadic `Sum(x0, x1, ...)` with NumPy broadcasting.
pub(super) fn lower_sum(
    m: &mut HirMut<'_>,
    ctx: &mut LowerCtx<'_>,
    node: &BundleNode,
) -> Result<bool> {
    let mut acc = ctx.tensor(&node.inputs[0])?;
    for input in &node.inputs[1..] {
        if input.is_empty() {
            continue;
        }
        let b = ctx.tensor(input)?;
        let a_al = align_binary_operand(m, acc, b);
        let b_al = align_binary_operand(m, b, acc);
        acc = binary_infer(m, BinaryOp::Add, a_al, b_al, &node.name);
    }
    ctx.env.insert(node.outputs[0].clone(), acc);
    Ok(true)
}

/// ONNX `LogSoftmax(x, axis)` (opset >= 13 semantics) as
/// `x - max - log(sum(exp(x - max)))`, which stays finite where
/// `log(softmax(x))` would underflow to `-inf`.
pub(super) fn lower_log_softmax(
    m: &mut HirMut<'_>,
    ctx: &mut LowerCtx<'_>,
    node: &BundleNode,
) -> Result<bool> {
    let x = ctx.tensor(&node.inputs[0])?;
    let xs = m.shape(x).clone();
    let rank = xs.rank().max(1);
    let axis = normalize_axis(
        node.attrs
            .get("axis")
            .and_then(|v| v.as_i64())
            .unwrap_or(-1),
        rank,
    );
    let red_s = rlx_ir::shape::reduce_shape(&xs, &[axis], true)
        .map_err(|e| anyhow!("LogSoftmax {}: {e}", node.name))?;
    let mx = m.add_node(
        Op::Reduce {
            op: ReduceOp::Max,
            axes: vec![axis],
            keep_dim: true,
        },
        vec![x],
        red_s,
    );
    let shifted = binary_infer(m, BinaryOp::Sub, x, mx, &node.name);
    let ss = m.shape(shifted).clone();
    let ex = m.add_node(Op::Activation(Activation::Exp), vec![shifted], ss);
    let summed = m.sum(ex, vec![axis], true);
    let sum_s = m.shape(summed).clone();
    let lse = m.add_node(Op::Activation(Activation::Log), vec![summed], sum_s);
    let id = binary_infer(m, BinaryOp::Sub, shifted, lse, &node.name);
    ctx.env.insert(node.outputs[0].clone(), id);
    Ok(true)
}

/// ONNX `GridSample(X[N=1,C,H,W], grid[1,Ho,Wo,2])`, bilinear, zeros or
/// border padding, either `align_corners`. `H`, `W` and `C` must be static;
/// `Ho`/`Wo` may be dynamic (at most one of them).
///
/// The map is transposed to `[H*W, C]` and each of the four bilinear corners
/// is fetched with one row `Gather` by pixel index (exact in f32 below 2^24
/// pixels). Out-of-range corners get zero weight (zeros padding) or are
/// clamped (border padding). Validity masks are computed arithmetically,
/// `1 - min(|x - clamp(x)|, 1)` on integer coordinates, because the CPU
/// `Compare` kernel does not broadcast.
pub(super) fn lower_grid_sample(
    m: &mut HirMut<'_>,
    ctx: &mut LowerCtx<'_>,
    node: &BundleNode,
) -> Result<bool> {
    let x = ctx.tensor(&node.inputs[0])?;
    let grid = ctx.tensor(&node.inputs[1])?;
    let mode = node
        .attrs
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("bilinear");
    if mode != "bilinear" && mode != "linear" {
        bail!(
            "GridSample {}: mode `{mode}` is not supported (bilinear only)",
            node.name
        );
    }
    let padding = node
        .attrs
        .get("padding_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("zeros")
        .to_string();
    if padding != "zeros" && padding != "border" {
        bail!(
            "GridSample {}: padding_mode `{padding}` is not supported",
            node.name
        );
    }
    let align = node
        .attrs
        .get("align_corners")
        .and_then(|v| v.as_i64())
        .unwrap_or(0)
        != 0;
    let xs = m.shape(x).clone();
    let gs = m.shape(grid).clone();
    if xs.rank() != 4 || gs.rank() != 4 {
        bail!("GridSample {}: only 4-D inputs are supported", node.name);
    }
    let stat = |d: Dim, what: &str| -> Result<usize> {
        if d.is_static() {
            Ok(d.unwrap_static())
        } else {
            bail!("GridSample {}: {what} must be static", node.name)
        }
    };
    let n = stat(xs.dim(0), "batch")?;
    if n != 1 {
        bail!(
            "GridSample {}: batch size {n} is not supported (only 1)",
            node.name
        );
    }
    let c = stat(xs.dim(1), "channels")?;
    let h = stat(xs.dim(2), "height")?;
    let w = stat(xs.dim(3), "width")?;
    let (ho, wo) = (gs.dim(1), gs.dim(2));
    let name = node.name.clone();
    let p = |ctx: &mut LowerCtx<'_>, m: &mut HirMut<'_>, tag: &str, v: f32| {
        ctx.f32_scalar_param(m, &format!("__gridsample_{tag}__/{name}"), v)
    };

    // Pixel coordinates of the samples, each [1, Ho, Wo, 1].
    let gx = m.narrow_(grid, 3, 0, 1);
    let gy = m.narrow_(grid, 3, 1, 1);
    let to_pixel = |m: &mut HirMut<'_>,
                    ctx: &mut LowerCtx<'_>,
                    g: HirNodeId,
                    size: usize,
                    tag: &str|
     -> HirNodeId {
        let one = p(ctx, m, "one", 1.0);
        let gp1 = binary_infer(m, BinaryOp::Add, g, one, &name);
        if align {
            // ((g + 1) / 2) * (size - 1)
            let k = p(ctx, m, &format!("ac_{tag}"), 0.5 * (size as f32 - 1.0));
            binary_infer(m, BinaryOp::Mul, gp1, k, &name)
        } else {
            // ((g + 1) * size - 1) / 2
            let k = p(ctx, m, &format!("sz_{tag}"), 0.5 * size as f32);
            let scaled = binary_infer(m, BinaryOp::Mul, gp1, k, &name);
            let half = p(ctx, m, "half", 0.5);
            binary_infer(m, BinaryOp::Sub, scaled, half, &name)
        }
    };
    let px = to_pixel(m, ctx, gx, w, "x");
    let py = to_pixel(m, ctx, gy, h, "y");
    let floor = |m: &mut HirMut<'_>, v: HirNodeId| -> HirNodeId {
        let s = m.shape(v).clone();
        let r = m.add_node(Op::Activation(Activation::Round), vec![v], s.clone());
        let gt = m.add_node(
            Op::Compare(CmpOp::Gt),
            vec![r, v],
            s.clone().with_dtype(DType::Bool),
        );
        let gtf = m.add_node(Op::Cast { to: DType::F32 }, vec![gt], s.clone());
        m.add_node(Op::Binary(BinaryOp::Sub), vec![r, gtf], s)
    };
    let x0 = floor(m, px);
    let y0 = floor(m, py);
    let one = p(ctx, m, "one", 1.0);
    let x1 = binary_infer(m, BinaryOp::Add, x0, one, &name);
    let y1 = binary_infer(m, BinaryOp::Add, y0, one, &name);
    // Bilinear weights.
    let wx1 = binary_infer(m, BinaryOp::Sub, px, x0, &name);
    let wy1 = binary_infer(m, BinaryOp::Sub, py, y0, &name);
    let wx0 = binary_infer(m, BinaryOp::Sub, one, wx1, &name);
    let wy0 = binary_infer(m, BinaryOp::Sub, one, wy1, &name);

    // [H*W, C] table.
    let flat = m.reshape_(x, vec![c as i64, (h * w) as i64]);
    let table = m.transpose_(flat, vec![1, 0]);

    let zero = p(ctx, m, "zero", 0.0);
    let wmax = p(ctx, m, "wmax", w as f32 - 1.0);
    let hmax = p(ctx, m, "hmax", h as f32 - 1.0);
    let wf = p(ctx, m, "w", w as f32);
    let clamp = |m: &mut HirMut<'_>, v: HirNodeId, hi: HirNodeId| -> HirNodeId {
        let lo = binary_infer(m, BinaryOp::Max, v, zero, &name);
        binary_infer(m, BinaryOp::Min, lo, hi, &name)
    };
    // 1 - min(|v - clamp(v)|, 1): 1 inside the image, 0 outside.
    let inside = |m: &mut HirMut<'_>, v: HirNodeId, vc: HirNodeId| -> HirNodeId {
        let d = binary_infer(m, BinaryOp::Sub, v, vc, &name);
        let ds = m.shape(d).clone();
        let ad = m.add_node(Op::Activation(Activation::Abs), vec![d], ds);
        let cap = binary_infer(m, BinaryOp::Min, ad, one, &name);
        binary_infer(m, BinaryOp::Sub, one, cap, &name)
    };

    let mut acc: Option<HirNodeId> = None;
    for (xi, yi, wxi, wyi) in [
        (x0, y0, wx0, wy0),
        (x1, y0, wx1, wy0),
        (x0, y1, wx0, wy1),
        (x1, y1, wx1, wy1),
    ] {
        let xc = clamp(m, xi, wmax);
        let yc = clamp(m, yi, hmax);
        let mut weight = binary_infer(m, BinaryOp::Mul, wxi, wyi, &name);
        if padding == "zeros" {
            let vx = inside(m, xi, xc);
            let vy = inside(m, yi, yc);
            let v = binary_infer(m, BinaryOp::Mul, vx, vy, &name);
            weight = binary_infer(m, BinaryOp::Mul, weight, v, &name);
        }
        // Pixel index y * W + x, flattened to [K].
        let row = binary_infer(m, BinaryOp::Mul, yc, wf, &name);
        let idx = binary_infer(m, BinaryOp::Add, row, xc, &name);
        let idx = m.reshape_(idx, vec![-1]);
        let gshape = rlx_ir::shape::gather_shape(m.shape(table), m.shape(idx), 0)
            .map_err(|e| anyhow!("GridSample {}: {e}", node.name))?;
        let vals = m.add_node(Op::Gather { axis: 0 }, vec![table, idx], gshape); // [K, C]
        let wcol = m.reshape_(weight, vec![-1, 1]); // [K, 1]
        let term = binary_infer(m, BinaryOp::Mul, vals, wcol, &name);
        acc = Some(match acc {
            None => term,
            Some(a) => binary_infer(m, BinaryOp::Add, a, term, &name),
        });
    }
    // [K, C] -> [C, K] -> [1, C, Ho, Wo].
    let kc = acc.expect("four corners");
    let ck = m.transpose_(kc, vec![1, 0]);
    let out_dims: Vec<i64> = match (ho.is_static(), wo.is_static()) {
        (true, _) => vec![1, c as i64, ho.unwrap_static() as i64, -1],
        (false, true) => vec![1, c as i64, -1, wo.unwrap_static() as i64],
        (false, false) => bail!(
            "GridSample {}: grid height and width are both dynamic",
            node.name
        ),
    };
    let id = m.reshape_(ck, out_dims);
    ctx.env.insert(node.outputs[0].clone(), id);
    Ok(true)
}
