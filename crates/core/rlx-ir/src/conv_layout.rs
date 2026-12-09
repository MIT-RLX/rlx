// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The legacy 1-D conv layout, and its migration to a plain [`Op::Conv`].
//!
//! [`Op::Conv`] is an NCHW convolution: `kernel_size[i]`, `stride[i]`,
//! `padding[i]` and `dilation[i]` apply to spatial axis `i` (H, then W), and
//! no backend reads it any other way (opset 2 of [`crate::rlxmodel`]).
//!
//! Before that, rlx's ONNX importer lowered a 1-D conv as an input with the
//! length in **W**, `[N, C, 1, L]`, but a kernel `[k, 1]` with the length's
//! stride / padding / dilation at index 0 — the H axis — and a weight
//! `[C_out, C_in/g, k, 1]`. rlx-cpu, Metal and MLX recognized that shape and
//! convolved the length; the other backends convolved the size-1 H axis, as
//! written. Shape alone cannot tell it from a genuine 2-D conv on a one-row
//! input (a 3×1 kernel over `[N, C, 1, T]`, which convolves H), so the guess
//! made those wrong instead.
//!
//! Graphs serialized before opset 2 are migrated on load with
//! [`migrate_legacy_conv1d`](crate::conv_layout::migrate_legacy_conv1d): every
//! conv the old guess would have reinterpreted is rewritten to the plain conv
//! that computes the same —
//! kernel `[1, k]`, stride `[1, s]`, padding `[0, p]`, dilation `[1, d]`, the
//! weight relabelled `[C_out, C_in/g, 1, k]` (the same bytes). Such files thus
//! compute what rlx-cpu computed for them before, now on every backend.

#[cfg(not(feature = "std"))]
use alloc::{format, string::String, vec, vec::Vec};

use crate::shape::Dim;
use crate::{Graph, Node, Op, Shape};

fn fixed(d: Dim) -> Option<usize> {
    match d {
        Dim::Static(n) => Some(n),
        Dim::Dynamic(_) => None,
    }
}

/// Whether `node` is a conv in the legacy 1-D layout: input `[N, C, 1, W]`
/// with `W > 1`, kernel `[k, 1]` with `k > 1` — the condition rlx-cpu, Metal
/// and MLX once reinterpreted.
pub fn is_legacy_conv1d(graph: &Graph, node: &Node) -> bool {
    let Op::Conv { kernel_size, .. } = &node.op else {
        return false;
    };
    let Some(&x) = node.inputs.first() else {
        return false;
    };
    let s = graph.shape(x);
    if s.rank() != 4 || kernel_size.len() != 2 {
        return false;
    }
    let (Some(h), Some(w)) = (fixed(s.dim(2)), fixed(s.dim(3))) else {
        return false;
    };
    h == 1 && w > 1 && kernel_size[0] > 1 && kernel_size[1] == 1
}

/// Convs in the legacy layout in `graph` and its subgraphs.
pub fn count_legacy_conv1d(graph: &Graph) -> usize {
    graph
        .nodes()
        .iter()
        .map(|n| {
            usize::from(is_legacy_conv1d(graph, n))
                + n.op
                    .subgraphs()
                    .into_iter()
                    .map(count_legacy_conv1d)
                    .sum::<usize>()
        })
        .sum()
}

/// Rewrite every legacy-layout conv in `graph` (and its subgraphs) to the
/// plain conv that computes what the legacy reading did; see the module
/// docs. Returns how many were rewritten; a graph with none is unchanged.
pub fn migrate_legacy_conv1d(graph: &mut Graph) -> Result<usize, String> {
    let mut count = 0;
    for node in graph.nodes_mut() {
        for sub in node.op.subgraphs_mut() {
            count += migrate_legacy_conv1d(sub)?;
        }
    }
    let here = graph
        .nodes()
        .iter()
        .filter(|n| is_legacy_conv1d(graph, n))
        .count();
    if here == 0 {
        return Ok(count);
    }
    let names = graph.output_names().to_vec();
    let mut rebuilt = crate::stateful::rebuild(graph, |g, _attrs, node, inputs| {
        if !is_legacy_conv1d(graph, node) {
            return Ok(None);
        }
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
        let at = |v: &[usize], d: usize| v.first().copied().unwrap_or(d);
        let w = inputs[1];
        let ws = g.shape(w).clone();
        let wd: Vec<usize> = (0..ws.rank())
            .map(|i| {
                fixed(ws.dim(i))
                    .ok_or_else(|| format!("{}: conv weight with a symbolic dim", node.id))
            })
            .collect::<Result<_, _>>()?;
        if wd.len() != 4 || wd[2] != kernel_size[0] || wd[3] != 1 {
            return Err(format!(
                "{}: legacy 1-D conv with weight {wd:?} for kernel {kernel_size:?}",
                node.id
            ));
        }
        let w2 = g.push(
            Op::Reshape {
                new_shape: vec![wd[0] as i64, wd[1] as i64, 1, wd[2] as i64],
            },
            vec![w],
            Shape::new(&[wd[0], wd[1], 1, wd[2]], ws.dtype()),
            None,
        );
        let mut new_inputs = inputs.to_vec();
        new_inputs[1] = w2;
        let id = g.push_ext(
            Op::Conv {
                kernel_size: vec![1, kernel_size[0]],
                stride: vec![1, at(stride, 1)],
                padding: vec![0, at(padding, 0)],
                dilation: vec![1, at(dilation, 1)],
                groups: *groups,
            },
            new_inputs,
            node.shape.clone(),
            node.name.clone(),
            node.origin.clone(),
        );
        Ok(Some(id))
    })?;
    rebuilt.set_output_names(names);
    *graph = rebuilt;
    Ok(count + here)
}

/// `graph` and its subgraphs' legacy convs migrated, for a reader of files
/// written before opset 2 that has no error path for it: a malformed legacy
/// conv is left as it is.
pub fn migrate_legacy_conv1d_lenient(graph: &mut Graph) -> usize {
    migrate_legacy_conv1d(graph).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, GraphExt};

    fn legacy(l: usize, k: usize, stride: usize, pad: usize, dil: usize) -> Graph {
        let mut g = Graph::new("legacy");
        let x = g.input("x", Shape::new(&[1, 2, 1, l], DType::F32));
        let w = g.param("w".to_string(), Shape::new(&[3, 2, k, 1], DType::F32));
        let lo = (l + 2 * pad - dil * (k - 1) - 1) / stride + 1;
        let y = g.add_node(
            Op::Conv {
                kernel_size: vec![k, 1],
                stride: vec![stride, 1],
                padding: vec![pad, 0],
                dilation: vec![dil, 1],
                groups: 1,
            },
            vec![x, w],
            Shape::new(&[1, 3, 1, lo], DType::F32),
        );
        let z = g.relu(y);
        g.set_outputs(vec![z]);
        g.name_output(0, "out");
        g
    }

    #[test]
    fn rewrites_to_a_plain_conv_along_w() {
        let mut g = legacy(50, 5, 2, 2, 3);
        assert_eq!(count_legacy_conv1d(&g), 1);
        assert_eq!(migrate_legacy_conv1d(&mut g).unwrap(), 1);
        assert_eq!(count_legacy_conv1d(&g), 0);
        let conv = g
            .nodes()
            .iter()
            .find(|n| matches!(n.op, Op::Conv { .. }))
            .unwrap();
        let Op::Conv {
            kernel_size,
            stride,
            padding,
            dilation,
            ..
        } = &conv.op
        else {
            unreachable!()
        };
        assert_eq!(
            (kernel_size, stride, padding, dilation),
            (&vec![1, 5], &vec![1, 2], &vec![0, 2], &vec![1, 3])
        );
        assert_eq!(g.shape(conv.inputs[1]).dims().len(), 4);
        assert_eq!(fixed(g.shape(conv.inputs[1]).dim(2)), Some(1));
        assert_eq!(fixed(g.shape(conv.inputs[1]).dim(3)), Some(5));
        // The output shape, the consumers and the output name are kept.
        assert_eq!(conv.shape, Shape::new(&[1, 3, 1, 21], DType::F32));
        assert_eq!(g.output_names(), &[(0, "out".to_string())]);
        assert!(matches!(g.node(g.outputs[0]).op, Op::Activation(_)));
    }

    #[test]
    fn leaves_genuine_convs_alone() {
        // Length in H (`[N, C, T, 1]`, kernel `[k, 1]`): already plain.
        let mut g = Graph::new("h");
        let x = g.input("x", Shape::new(&[1, 2, 40, 1], DType::F32));
        let w = g.param("w".to_string(), Shape::new(&[3, 2, 5, 1], DType::F32));
        let y = g.conv2d(x, w, [5, 1], [1, 1], [2, 0], [1, 1], 1);
        g.set_outputs(vec![y]);
        // A `[1, k]` kernel over a one-row input: plain too.
        let x2 = g.input("x2", Shape::new(&[1, 2, 1, 40], DType::F32));
        let w2 = g.param("w2".to_string(), Shape::new(&[3, 2, 1, 5], DType::F32));
        let y2 = g.conv2d(x2, w2, [1, 5], [1, 1], [0, 2], [1, 1], 1);
        g.set_outputs(vec![y, y2]);
        let before = g.nodes().len();
        assert_eq!(migrate_legacy_conv1d(&mut g).unwrap(), 0);
        assert_eq!(g.nodes().len(), before);
    }
}
