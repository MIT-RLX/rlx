// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Random-projection trees (PyNNDescent / rinnd).
//!
//! Each node splits its points by the hyperplane halfway between two random
//! members (angular data: between their directions), recursing until a node
//! holds at most `leaf_size` points. Points sharing a leaf are probably
//! close, so a forest's leaves seed NN-Descent, and a single tree's leaf
//! gives a query its search entry points.

use rayon::prelude::*;

use crate::distance::dot;

/// splitmix64 — deterministic, dependency-free.
#[inline]
pub fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A small deterministic generator.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(mix(seed ^ 0x5DEE_CE66_D1CE_4E5B))
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix(self.0)
    }

    /// Uniform in `0..n`.
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        (((self.next_u64() >> 32) * n as u64) >> 32) as usize
    }
}

/// A flattened RP tree. Internal nodes hold a hyperplane; leaves a range of
/// `points`.
#[derive(Clone, Debug, Default)]
pub struct FlatTree {
    dim: usize,
    /// Per node: `(left, right)` children for internal nodes, or
    /// `(start, end)` into `points` for leaves (`leaf` set).
    children: Vec<(u32, u32)>,
    leaf: Vec<bool>,
    /// Per node: offset into `planes` (`dim` floats) and the plane offset.
    plane: Vec<u32>,
    offsets: Vec<f32>,
    planes: Vec<f32>,
    /// Points, grouped by leaf.
    points: Vec<u32>,
}

enum Node {
    Split {
        normal: Vec<f32>,
        offset: f32,
        left: Box<Node>,
        right: Box<Node>,
    },
    Leaf(Vec<u32>),
}

/// Rows below this many points are split on the calling thread.
const PARALLEL_SPLIT: usize = 8192;

impl FlatTree {
    /// Build over `rows` of `data` (row-major, `dim` wide).
    pub fn build(
        data: &[f32],
        dim: usize,
        rows: Vec<u32>,
        leaf_size: usize,
        angular: bool,
        seed: u64,
    ) -> Self {
        let root = split(data, dim, rows, leaf_size.max(1), angular, seed, 0);
        let mut t = FlatTree {
            dim,
            ..Default::default()
        };
        t.flatten(root);
        t
    }

    fn flatten(&mut self, node: Node) -> u32 {
        let id = self.children.len() as u32;
        self.children.push((0, 0));
        self.leaf.push(false);
        self.plane.push(0);
        self.offsets.push(0.0);
        match node {
            Node::Leaf(pts) => {
                let start = self.points.len() as u32;
                self.points.extend_from_slice(&pts);
                self.children[id as usize] = (start, self.points.len() as u32);
                self.leaf[id as usize] = true;
            }
            Node::Split {
                normal,
                offset,
                left,
                right,
            } => {
                self.plane[id as usize] = self.planes.len() as u32;
                self.planes.extend_from_slice(&normal);
                self.offsets[id as usize] = offset;
                let l = self.flatten(*left);
                let r = self.flatten(*right);
                self.children[id as usize] = (l, r);
            }
        }
        id
    }

    /// Every leaf's points.
    pub fn leaves(&self) -> impl Iterator<Item = &[u32]> + '_ {
        (0..self.children.len()).filter(|&n| self.leaf[n]).map(|n| {
            let (s, e) = self.children[n];
            &self.points[s as usize..e as usize]
        })
    }

    /// The leaf `query` falls into.
    pub fn leaf_of(&self, query: &[f32]) -> &[u32] {
        if self.children.is_empty() {
            return &[];
        }
        let mut node = 0usize;
        while !self.leaf[node] {
            let p = self.plane[node] as usize;
            let side = dot(&self.planes[p..p + self.dim], query) + self.offsets[node];
            let (l, r) = self.children[node];
            node = if side > 0.0 { r } else { l } as usize;
        }
        let (s, e) = self.children[node];
        &self.points[s as usize..e as usize]
    }

    /// Renumber points through `new_of_old`.
    pub fn renumber(&mut self, new_of_old: &[u32]) {
        for p in &mut self.points {
            *p = new_of_old[*p as usize];
        }
    }
}

fn split(
    data: &[f32],
    dim: usize,
    rows: Vec<u32>,
    leaf_size: usize,
    angular: bool,
    seed: u64,
    depth: u32,
) -> Node {
    if rows.len() <= leaf_size || depth >= 200 {
        return Node::Leaf(rows);
    }
    let mut rng = Rng::new(seed ^ mix(depth as u64) ^ mix(rows.len() as u64 ^ rows[0] as u64));
    let a = rows[rng.below(rows.len())] as usize;
    let mut b = rows[rng.below(rows.len())] as usize;
    for _ in 0..8 {
        if b != a {
            break;
        }
        b = rows[rng.below(rows.len())] as usize;
    }
    let (xa, xb) = (&data[a * dim..(a + 1) * dim], &data[b * dim..(b + 1) * dim]);
    let (normal, offset) = if angular {
        let na = dot(xa, xa).sqrt().max(1e-30);
        let nb = dot(xb, xb).sqrt().max(1e-30);
        let normal: Vec<f32> = xa.iter().zip(xb).map(|(x, y)| x / na - y / nb).collect();
        (normal, 0.0)
    } else {
        let normal: Vec<f32> = xa.iter().zip(xb).map(|(x, y)| x - y).collect();
        let mid: Vec<f32> = xa.iter().zip(xb).map(|(x, y)| 0.5 * (x + y)).collect();
        let offset = -dot(&normal, &mid);
        (normal, offset)
    };
    let side = |p: u32, rng: &mut Rng| {
        let m = dot(&normal, &data[p as usize * dim..(p as usize + 1) * dim]) + offset;
        if m.abs() < 1e-8 {
            rng.next_u64() & 1 == 1
        } else {
            m > 0.0
        }
    };
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for &p in &rows {
        if side(p, &mut rng) {
            right.push(p)
        } else {
            left.push(p)
        }
    }
    if left.is_empty() || right.is_empty() {
        // Degenerate split (duplicates): halve at random.
        left.clear();
        right.clear();
        for &p in &rows {
            if rng.next_u64() & 1 == 1 {
                right.push(p)
            } else {
                left.push(p)
            }
        }
        if left.is_empty() || right.is_empty() {
            return Node::Leaf(rows);
        }
    }
    drop(rows);
    let (sl, sr) = (mix(seed ^ 1), mix(seed ^ 2));
    let (l, r) = if left.len() + right.len() > PARALLEL_SPLIT {
        rayon::join(
            || split(data, dim, left, leaf_size, angular, sl, depth + 1),
            || split(data, dim, right, leaf_size, angular, sr, depth + 1),
        )
    } else {
        (
            split(data, dim, left, leaf_size, angular, sl, depth + 1),
            split(data, dim, right, leaf_size, angular, sr, depth + 1),
        )
    };
    Node::Split {
        normal,
        offset,
        left: Box::new(l),
        right: Box::new(r),
    }
}

/// Leaves of `n_trees` trees over all `n` rows, built in parallel.
pub fn forest_leaves(
    data: &[f32],
    n: usize,
    dim: usize,
    n_trees: usize,
    leaf_size: usize,
    angular: bool,
    seed: u64,
) -> Vec<Vec<u32>> {
    (0..n_trees)
        .into_par_iter()
        .map(|t| {
            let tree = FlatTree::build(
                data,
                dim,
                (0..n as u32).collect(),
                leaf_size,
                angular,
                mix(seed ^ (t as u64 + 1)),
            );
            tree.leaves().map(<[u32]>::to_vec).collect::<Vec<_>>()
        })
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_partitions_points_and_routes_members_home() {
        let dim = 8;
        let n = 3000;
        let data: Vec<f32> = (0..n * dim)
            .map(|i| ((mix(i as u64) >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
            .collect();
        let tree = FlatTree::build(&data, dim, (0..n as u32).collect(), 32, false, 7);
        let mut seen = vec![0u32; n];
        for leaf in tree.leaves() {
            assert!(leaf.len() <= 32);
            for &p in leaf {
                seen[p as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&c| c == 1));
        let home = tree.leaf_of(&data[5 * dim..6 * dim]);
        assert!(home.contains(&5));
    }
}
