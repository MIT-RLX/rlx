// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Distillation after the build: fine-tune a plan's quantized weights toward
//! the original's output distribution (LookAtMyQuant's last step).
//!
//! Every plan item keeps an f32 latent copy. A step quantizes each latent at
//! its plan code, runs the model with those values, and back-propagates
//! `KL(teacher ‖ student)` — the teacher's probabilities are inputs, computed
//! once — to the quantized values; the gradient updates the latent
//! (straight-through) with Adam. The result is the latents quantized at
//! their codes. Model-agnostic: any graph whose output is logits over the
//! last axis, through `rlx_autodiff::grad_with_loss`.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use rlx_ir::{DType, Graph, GraphExt, Op, Shape};
use rlx_runtime::Session;

use crate::item::Item;
use crate::measure::{Batch, log_softmax_rows};
use crate::plan::Plan;

/// Adam on the latents.
#[derive(Clone, Debug)]
pub struct DistillConfig {
    pub steps: usize,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            steps: 100,
            lr: 1e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }
}

/// `graph` (output `output` = logits over the last axis) with the loss
/// `−Σ p_teacher · log softmax(logits) / positions` as its only output; the
/// teacher's probabilities are the input `teacher_p`.
pub fn loss_graph(graph: &Graph, output: usize) -> Result<Graph> {
    let mut g = graph.clone();
    let Some(&logits) = g.outputs.get(output) else {
        bail!("graph has no output {output}");
    };
    let shape = g.shape(logits).clone();
    let dims = shape.dims().len();
    let positions: usize = shape
        .dims()
        .iter()
        .take(dims - 1)
        .map(|d| d.unwrap_static())
        .product();
    let p = g.input("teacher_p", Shape::from_dims(shape.dims(), DType::F32));
    let e = g.exp(logits);
    let s = g.sum(e, vec![dims - 1], true);
    let lse = g.log(s);
    let lp = g.sub(logits, lse);
    let pl = g.mul(p, lp);
    let total = g.sum(pl, (0..dims).collect(), false);
    let scale = g.constant(-1.0 / positions as f64, DType::F32);
    let loss = g.mul(total, scale);
    g.set_outputs(vec![loss]);
    Ok(g)
}

/// The params after distilling `plan` on `batches` from the original
/// `params`. `progress` sees each step's loss (the mean KL plus the
/// teacher's entropy).
#[allow(clippy::too_many_arguments)]
pub fn distill(
    session: &Session,
    graph: &Graph,
    output: usize,
    params: &HashMap<String, Vec<f32>>,
    plan: &Plan,
    batches: &[Batch],
    cfg: &DistillConfig,
    mut progress: impl FnMut(usize, f32),
) -> Result<HashMap<String, Vec<f32>>> {
    if batches.is_empty() {
        bail!("distill: no batches");
    }
    // The teacher's probabilities, once.
    let vocab = match graph.shape(graph.outputs[output]).dims().last() {
        Some(d) => d.unwrap_static(),
        None => bail!("distill: scalar output"),
    };
    let mut teacher = session.compile(graph.clone());
    for (n, d) in params {
        teacher.set_param(n, d);
    }
    let teacher_p: Vec<Vec<f32>> = batches
        .iter()
        .map(|b| {
            let inputs: Vec<(&str, &[f32])> =
                b.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
            let mut l = teacher.run(&inputs).swap_remove(output);
            log_softmax_rows(&mut l, vocab);
            l.iter_mut().for_each(|v| *v = v.exp());
            l
        })
        .collect();
    drop(teacher);

    // Gradients w.r.t. every param an item writes.
    let fwd = loss_graph(graph, output)?;
    let items: Vec<&Item> = plan.choices.iter().map(|c| &c.item).collect();
    let mut names: Vec<String> = items
        .iter()
        .flat_map(|i| i.params().map(str::to_string))
        .collect();
    names.sort();
    names.dedup();
    let wrt: Vec<_> = names
        .iter()
        .map(|n| {
            fwd.nodes()
                .iter()
                .find(|x| matches!(&x.op, Op::Param { name } if name == n))
                .map(|x| x.id)
                .with_context(|| format!("distill: no param {n}"))
        })
        .collect::<Result<_>>()?;
    let bwd = rlx_autodiff::grad_with_loss(&fwd, &wrt);
    let mut exec = session.compile(bwd);
    for (n, d) in params {
        if fwd
            .nodes()
            .iter()
            .any(|x| matches!(&x.op, Op::Param { name } if name == n))
        {
            exec.set_param(n, d);
        }
    }

    let mut latent: Vec<Vec<f32>> = items.iter().map(|i| i.gather(&params[&i.param])).collect();
    let mut m: Vec<Vec<f32>> = latent.iter().map(|l| vec![0.0; l.len()]).collect();
    let mut v = m.clone();
    let mut current = params.clone();
    let quantize = |latent: &[Vec<f32>], current: &mut HashMap<String, Vec<f32>>| -> Result<()> {
        for (c, l) in plan.choices.iter().zip(latent) {
            let q = c.code.round_trip(l)?;
            let w = current.get_mut(&c.item.param).expect("plan params exist");
            c.item.scatter(&q, w);
            c.item.scatter_tied(&q, current)?;
        }
        Ok(())
    };
    for step in 0..cfg.steps {
        quantize(&latent, &mut current)?;
        for n in &names {
            exec.set_param(n, &current[n]);
        }
        let b = &batches[step % batches.len()];
        let mut inputs: Vec<(&str, &[f32])> =
            b.iter().map(|(n, x)| (n.as_str(), x.as_slice())).collect();
        inputs.push(("teacher_p", &teacher_p[step % batches.len()]));
        let one = [1.0f32];
        inputs.push(("d_output", &one));
        let outs = exec.run(&inputs);
        progress(step, outs[0].first().copied().unwrap_or(f32::NAN));
        let grads: HashMap<&str, &Vec<f32>> = names
            .iter()
            .map(String::as_str)
            .zip(outs[1..].iter())
            .collect();
        let t = (step + 1) as i32;
        let (bc1, bc2) = (1.0 - cfg.beta1.powi(t), 1.0 - cfg.beta2.powi(t));
        for (k, it) in items.iter().enumerate() {
            let mut g = it.gather(grads[it.param.as_str()]);
            for tp in &it.tied {
                let view = Item {
                    param: tp.param.clone(),
                    shape: tp.shape,
                    layout: tp.layout,
                    tied: Vec::new(),
                    ..(*it).clone()
                };
                for (a, b) in g.iter_mut().zip(view.gather(grads[tp.param.as_str()])) {
                    *a += b;
                }
            }
            for (j, gj) in g.iter().enumerate() {
                m[k][j] = cfg.beta1 * m[k][j] + (1.0 - cfg.beta1) * gj;
                v[k][j] = cfg.beta2 * v[k][j] + (1.0 - cfg.beta2) * gj * gj;
                let step = cfg.lr * (m[k][j] / bc1) / ((v[k][j] / bc2).sqrt() + cfg.eps);
                latent[k][j] -= step;
            }
        }
    }
    quantize(&latent, &mut current)?;
    Ok(current)
}
