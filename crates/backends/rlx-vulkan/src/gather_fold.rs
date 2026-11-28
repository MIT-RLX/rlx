// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fused leading-axis Gathers (`rlx_opt::gather_fold`) as one
//! `gather_fused.comp` dispatch each: the binary (or three-factor product, or
//! half-sum) of the Gathers, the term bucket's batched MatMul summed in, and
//! axis-0 Concat tables read in place. The kernel's parameters are a
//! [`META_WORDS`]-word block in a reserved tail of the activation arena.

use rlx_ir::{Graph, NodeId};
use rlx_opt::gather_fold::{FOLD_WORDS, GatherFold, GatherFoldOptions, GatherFolds, fold_params};

use crate::buffer::Arena;

/// Words of one step's parameter block (layout in `gather_fused.comp`).
pub(crate) const META_WORDS: usize = FOLD_WORDS;

/// The gather folds rlx-vulkan runs: all of them; a step writes through a
/// Transpose unless a mapped FFT already reads through it.
pub(crate) fn folds(graph: &Graph) -> GatherFolds {
    let (_, fft_replaced) = fft_folds(graph);
    rlx_opt::gather_fold::gather_folds(graph, GatherFoldOptions::ALL, &fft_replaced)
}

/// One fused step: its parameter block, the tensors it reads, and its launch
/// (workgroups of 256).
pub(crate) struct FusedStep {
    pub meta: [u32; META_WORDS],
    pub reads: Vec<NodeId>,
    pub groups: (u32, u32, u32),
    /// The Transpose written through, whose write map the caller places
    /// (word 67 of `meta`).
    pub through: Option<NodeId>,
}

/// Lower `fold`, whose value is node `out`'s.
pub(crate) fn lower(
    graph: &Graph,
    arena: &Arena,
    folds: &GatherFolds,
    fold: &GatherFold,
    out: NodeId,
) -> FusedStep {
    let p = fold_params(graph, folds, fold, out, |id| arena.elem_offset(id));
    let groups = if p.split > 1 {
        (p.n_out / p.dim, 1, 1)
    } else {
        (p.n_out.div_ceil(256).max(1), 1, 1)
    };
    FusedStep {
        meta: p.words,
        reads: p.reads,
        groups,
        through: p.through,
    }
}

/// The f32 FFTs rlx-vulkan runs through their Transposes (`fft_mapped.comp`,
/// the `fft.comp` lengths: powers of two up to 1024).
pub(crate) fn fft_folds(
    graph: &Graph,
) -> (
    std::collections::HashMap<NodeId, rlx_opt::fft_fold::FftFold>,
    std::collections::HashSet<NodeId>,
) {
    rlx_opt::fft_fold::fft_folds(graph, |n| n <= 1024)
}

/// Every fold rlx-vulkan applies to `graph`, and the nodes left with nothing
/// to do (`rlx_opt::gather_fold::fold_skips`).
pub(crate) struct Folds {
    pub gathers: GatherFolds,
    pub ffts: std::collections::HashMap<NodeId, rlx_opt::fft_fold::FftFold>,
    pub skip: std::collections::HashSet<NodeId>,
}

pub(crate) fn plan(graph: &Graph) -> Folds {
    let gathers = folds(graph);
    let (ffts, replaced) = fft_folds(graph);
    let skip = rlx_opt::gather_fold::fold_skips(graph, &gathers, &ffts, &replaced);
    Folds {
        gathers,
        ffts,
        skip,
    }
}

/// u32 words the folds need in the arena tail: a parameter block per fused
/// Gather step, an offset map per folded FFT side.
pub(crate) fn tail_words(graph: &Graph, f: &Folds) -> usize {
    let maps: usize = f
        .ffts
        .iter()
        .map(|(&fft, fold)| {
            let n = graph.node(fft).shape.num_elements().unwrap_or(0);
            n * (usize::from(fold.input.is_some()) + usize::from(fold.output.is_some()))
        })
        .sum();
    let through: usize = f
        .gathers
        .write_through
        .values()
        .map(|&t| graph.node(t).shape.num_elements().unwrap_or(0))
        .sum();
    f.gathers.by_out.len() * META_WORDS + maps + through
}
