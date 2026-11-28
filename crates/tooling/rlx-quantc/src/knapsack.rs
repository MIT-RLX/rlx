// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Multiple-choice knapsack: one option per group, least summed loss within a
//! cost budget.

use anyhow::{Result, bail};

/// Default resolution of the cost axis.
pub const DEFAULT_CELLS: usize = 100_000;

/// `groups[i]` lists item `i`'s options as `(cost, loss)`. Returns one option
/// index per group with the least summed loss whose summed cost is at most
/// `budget`.
///
/// Dynamic programming over the cost, in `cells` steps of what the cheapest
/// plan leaves room for. Costs are rounded *up* to a step, so the plan never
/// exceeds the budget; at worst it leaves one step per item unused.
pub fn solve(groups: &[Vec<(f64, f64)>], budget: f64, cells: usize) -> Result<Vec<usize>> {
    if groups
        .iter()
        .any(|g| g.is_empty() || g.len() > u16::MAX as usize)
    {
        bail!("every item needs between 1 and {} options", u16::MAX);
    }
    let lo: Vec<f64> = groups
        .iter()
        .map(|g| g.iter().map(|&(c, _)| c).fold(f64::INFINITY, f64::min))
        .collect();
    let room = budget - lo.iter().sum::<f64>();
    if room < 0.0 {
        bail!("the budget is {:.6} below the cheapest plan", -room);
    }
    let cells = cells.max(1);
    let unit = if room > 0.0 { room / cells as f64 } else { 1.0 };
    let steps: Vec<Vec<usize>> = groups
        .iter()
        .zip(&lo)
        .map(|(g, &m)| {
            g.iter()
                .map(|&(c, _)| ((c - m) / unit - 1e-9).ceil().max(0.0) as usize)
                .collect()
        })
        .collect();

    let width = cells + 1;
    let mut dp = vec![0.0f64; width];
    let mut pick = vec![0u16; groups.len() * width];
    let mut next = vec![0.0f64; width];
    for (i, g) in groups.iter().enumerate() {
        next.fill(f64::INFINITY);
        let arg = &mut pick[i * width..(i + 1) * width];
        for (o, (&(_, v), &w)) in g.iter().zip(&steps[i]).enumerate() {
            if w > cells {
                continue;
            }
            for c in w..width {
                let cand = dp[c - w] + v;
                if cand < next[c] {
                    next[c] = cand;
                    arg[c] = o as u16;
                }
            }
        }
        std::mem::swap(&mut dp, &mut next);
    }
    let mut c = cells;
    let mut choice = vec![0usize; groups.len()];
    for i in (0..groups.len()).rev() {
        let o = pick[i * width + c] as usize;
        choice[i] = o;
        c -= steps[i][o];
    }
    Ok(choice)
}
