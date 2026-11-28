// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! LDLQ / GPTQ error feedback for any GGUF code.
//!
//! With `H = E[x xᵀ]` the Hessian of a weight's output error in its input
//! (the columns of the quantization layout), quantizing a block of columns
//! and pushing its error onto the columns not yet quantized —
//! `W_rest −= (W_b − Q_b) · U_bb⁻¹ · U_b,rest`, `U` the upper Cholesky
//! factor of `H⁻¹` — minimizes `tr(ΔW H ΔWᵀ)` column block by column block
//! (Frantar et al., GPTQ; Chee et al., LDLQ). A block is the code's own block
//! width, so it is coded jointly and the bytes are a plain GGUF tensor:
//! [`quantize`] returns both the values and those bytes.
//!
//! [`HessianTap`] collects `H` like [`crate::imatrix::ImatrixTap`] collects
//! its diagonal.

use std::cell::RefCell;
use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};
use rlx_cpu::blas::{dgemm, dpotrf, dtrsm_lower_or_upper};
use rlx_ir::{DType, Dim, Graph, NodeId, Op};
use rlx_runtime::taps::GraphTap;

use crate::code::Code;

/// Columns of one block quantized at once for `code`: its block width (at
/// least 128 values, so the error feedback has a few BLAS-sized steps).
pub fn block_width(code: Code, cols: usize) -> Option<usize> {
    let qk = [32usize, 64, 128, 256]
        .into_iter()
        .find(|&q| rlx_gguf::bytes_for_public(code.ggml(), q).is_some())?;
    let b = qk.max(128.min(cols));
    (cols.is_multiple_of(b))
        .then_some(b)
        .or(cols.is_multiple_of(qk).then_some(qk))
}

/// `w` (`rows × cols`, row-major, blocks along `cols`) at `code` with error
/// feedback through `h` (`cols × cols`, the mean of `x xᵀ`). `qw`
/// (importance per column) goes to the encoder. `damp` is added to the
/// diagonal as a fraction of its mean (GPTQ uses 0.01). Returns the decoded
/// values and the GGUF bytes, row-major.
pub fn quantize(
    w: &[f32],
    rows: usize,
    cols: usize,
    h: &[f64],
    code: Code,
    qw: Option<&[f32]>,
    damp: f64,
) -> Result<(Vec<f32>, Vec<u8>)> {
    ensure!(
        w.len() == rows * cols && h.len() == cols * cols,
        "ldlq: shapes"
    );
    let b = block_width(code, cols)
        .with_context(|| format!("ldlq: {code} does not divide rows of {cols}"))?;
    let row_bytes = rlx_gguf::bytes_for_public(code.ggml(), cols).context("ldlq: row bytes")?;
    let blk_bytes = rlx_gguf::bytes_for_public(code.ggml(), b).context("ldlq: block bytes")?;

    // Damped Hessian; a column no input reaches is dropped (GPTQ).
    let mut h = h.to_vec();
    let mut wd: Vec<f64> = w.iter().map(|&v| v as f64).collect();
    let mean_diag = (0..cols).map(|i| h[i * cols + i]).sum::<f64>() / cols as f64;
    for i in 0..cols {
        if h[i * cols + i] <= 0.0 {
            h[i * cols + i] = 1.0;
            for r in 0..rows {
                wd[r * cols + i] = 0.0;
            }
        }
    }
    let d = damp * mean_diag.max(f64::MIN_POSITIVE);
    for i in 0..cols {
        h[i * cols + i] += d;
    }
    // U: upper Cholesky factor of H⁻¹ (H = L Lᵀ, H⁻¹ = L⁻ᵀ L⁻¹).
    if dpotrf(&mut h, cols, true) != 0 {
        bail!("ldlq: Hessian not positive definite after damping");
    }
    let mut linv = vec![0f64; cols * cols];
    for i in 0..cols {
        linv[i * cols + i] = 1.0;
    }
    dtrsm_lower_or_upper(&h, &mut linv, cols, cols, true, false);
    let mut hinv = vec![0f64; cols * cols];
    let mut linv_t = vec![0f64; cols * cols];
    for i in 0..cols {
        for j in 0..cols {
            linv_t[j * cols + i] = linv[i * cols + j];
        }
    }
    dgemm(&linv_t, &linv, &mut hinv, cols, cols, cols);
    if dpotrf(&mut hinv, cols, false) != 0 {
        bail!("ldlq: inverse Hessian not positive definite");
    }
    let u = hinv;

    let mut q = vec![0f32; rows * cols];
    let mut bytes = vec![0u8; rows * row_bytes];
    for j0 in (0..cols).step_by(b) {
        // This block, quantized jointly.
        let mut blk = vec![0f32; rows * b];
        for r in 0..rows {
            for c in 0..b {
                blk[r * b + c] = wd[r * cols + j0 + c] as f32;
            }
        }
        let enc = code.encode_weighted(&blk, b, qw.map(|q| &q[j0..j0 + b]))?;
        let dec = code.decode(&enc, rows * b)?;
        let nb = blk_bytes;
        for r in 0..rows {
            q[r * cols + j0..r * cols + j0 + b].copy_from_slice(&dec[r * b..(r + 1) * b]);
            let at = r * row_bytes + (j0 / b) * nb;
            bytes[at..at + nb].copy_from_slice(&enc[r * nb..(r + 1) * nb]);
        }
        let rest = cols - j0 - b;
        if rest == 0 {
            break;
        }
        // Tᵀ = U_bb⁻ᵀ Eᵀ (E = W_b − Q_b), then W_rest −= T · U_b,rest.
        let mut ubb = vec![0f64; b * b];
        for i in 0..b {
            ubb[i * b..(i + 1) * b]
                .copy_from_slice(&u[(j0 + i) * cols + j0..(j0 + i) * cols + j0 + b]);
        }
        let mut et = vec![0f64; b * rows];
        for r in 0..rows {
            for c in 0..b {
                et[c * rows + r] = wd[r * cols + j0 + c] - dec[r * b + c] as f64;
            }
        }
        dtrsm_lower_or_upper(&ubb, &mut et, b, rows, false, true);
        let mut t = vec![0f64; rows * b];
        for c in 0..b {
            for r in 0..rows {
                t[r * b + c] = et[c * rows + r];
            }
        }
        let mut ubr = vec![0f64; b * rest];
        for i in 0..b {
            ubr[i * rest..(i + 1) * rest]
                .copy_from_slice(&u[(j0 + i) * cols + j0 + b..(j0 + i + 1) * cols]);
        }
        let mut delta = vec![0f64; rows * rest];
        dgemm(&t, &ubr, &mut delta, rows, b, rest);
        for r in 0..rows {
            for c in 0..rest {
                wd[r * cols + j0 + b + c] -= delta[r * rest + c];
            }
        }
    }
    Ok((q, bytes))
}

/// `tr((W − Q) H (W − Q)ᵀ)`: the output error `H` weighs.
pub fn weighted_error(w: &[f32], q: &[f32], rows: usize, cols: usize, h: &[f64]) -> f64 {
    let mut e = 0f64;
    for r in 0..rows {
        let d: Vec<f64> = (0..cols)
            .map(|c| w[r * cols + c] as f64 - q[r * cols + c] as f64)
            .collect();
        for i in 0..cols {
            let mut s = 0f64;
            for j in 0..cols {
                s += h[i * cols + j] * d[j];
            }
            e += d[i] * s;
        }
    }
    e
}

struct Probe {
    param: String,
    cols: usize,
}

/// Collects `E[x xᵀ]` for the input of every (non-grouped) `MatMul` /
/// `DequantMatMul` reading a weight param with at most `max_cols` columns,
/// over the graphs compiled and run in its scope.
pub struct HessianTap {
    max_cols: usize,
    probes: RefCell<Vec<Probe>>,
    sums: RefCell<HashMap<String, (Vec<f64>, u64)>>,
}

impl HessianTap {
    pub fn new(max_cols: usize) -> Self {
        Self {
            max_cols,
            probes: RefCell::new(Vec::new()),
            sums: RefCell::new(HashMap::new()),
        }
    }

    /// The mean `x xᵀ` (row-major `cols × cols`) per weight param.
    pub fn hessians(&self) -> HashMap<String, Vec<f64>> {
        self.sums
            .borrow()
            .iter()
            .map(|(k, (s, n))| {
                (
                    k.clone(),
                    s.iter().map(|v| v / (*n).max(1) as f64).collect(),
                )
            })
            .collect()
    }
}

impl GraphTap for HessianTap {
    fn on_compile(&self, mut graph: Graph) -> (Graph, usize) {
        let mut probes = Vec::new();
        let mut extra = Vec::new();
        let nodes: Vec<(Op, Vec<NodeId>)> = graph
            .nodes()
            .iter()
            .map(|n| (n.op.clone(), n.inputs.clone()))
            .collect();
        for (op, inputs) in nodes {
            if !matches!(op, Op::MatMul | Op::DequantMatMul { .. }) || inputs.len() < 2 {
                continue;
            }
            let Op::Param { name } = &graph.node(inputs[1]).op else {
                continue;
            };
            let name = name.clone();
            let Some(Dim::Static(cols)) = graph.shape(inputs[0]).dims().last().copied() else {
                continue;
            };
            if cols > self.max_cols || graph.shape(inputs[0]).dtype() != DType::F32 {
                continue;
            }
            extra.push(inputs[0]);
            probes.push(Probe { param: name, cols });
        }
        let n = extra.len();
        let mut outs = graph.outputs.clone();
        outs.extend(extra);
        graph.set_outputs(outs);
        *self.probes.borrow_mut() = probes;
        (graph, n)
    }

    fn on_outputs(&self, extra: Vec<(Vec<u8>, DType)>) {
        let probes = self.probes.borrow();
        let mut sums = self.sums.borrow_mut();
        for (p, (bytes, dt)) in probes.iter().zip(extra) {
            let x = rlx_runtime::taps::to_f32(&bytes, dt);
            let n = x.len() / p.cols;
            let xd: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let mut xt = vec![0f64; p.cols * n];
            for r in 0..n {
                for c in 0..p.cols {
                    xt[c * n + r] = xd[r * p.cols + c];
                }
            }
            let mut g = vec![0f64; p.cols * p.cols];
            dgemm(&xt, &xd, &mut g, p.cols, n, p.cols);
            let e = sums
                .entry(p.param.clone())
                .or_insert_with(|| (vec![0f64; p.cols * p.cols], 0));
            for (a, b) in e.0.iter_mut().zip(&g) {
                *a += b;
            }
            e.1 += n as u64;
        }
    }
}
