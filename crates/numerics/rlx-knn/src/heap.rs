// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fixed-capacity heaps.
//!
//! [`NeighborHeap`] holds every row's `k` nearest candidates during
//! NN-Descent (flat arrays, one max-heap per row, with a "new" flag per
//! entry). [`TopK`] is a single bounded max-heap for searches and exact k-NN.
//! Ties are broken by index everywhere, so results do not depend on push
//! order.

/// `(distance, index)` order: smaller distance first, then smaller index.
#[inline(always)]
pub(crate) fn before(d0: f32, i0: u32, d1: f32, i1: u32) -> bool {
    d0 < d1 || (d0 == d1 && i0 < i1)
}

/// Empty slot marker.
pub const EMPTY: u32 = u32::MAX;

/// `n` max-heaps of `k` `(distance, index, new)` entries in flat arrays.
#[derive(Clone, Debug)]
pub struct NeighborHeap {
    pub n: usize,
    pub k: usize,
    pub indices: Vec<u32>,
    pub distances: Vec<f32>,
    pub flags: Vec<u8>,
}

impl NeighborHeap {
    pub fn new(n: usize, k: usize) -> Self {
        NeighborHeap {
            n,
            k,
            indices: vec![EMPTY; n * k],
            distances: vec![f32::INFINITY; n * k],
            flags: vec![0; n * k],
        }
    }

    /// Worst (largest) distance in `row`; infinity while the row has room.
    #[inline]
    pub fn worst(&self, row: usize) -> f32 {
        self.distances[row * self.k]
    }

    /// Push into `row` unless it is no better than the worst entry or already
    /// present. Returns whether the heap changed.
    #[inline]
    pub fn push(&mut self, row: usize, d: f32, idx: u32, new: bool) -> bool {
        let k = self.k;
        let base = row * k;
        push_row(
            &mut self.distances[base..base + k],
            &mut self.indices[base..base + k],
            &mut self.flags[base..base + k],
            d,
            idx,
            new,
        )
    }

    /// Sort every row ascending by `(distance, index)`.
    pub fn sort_rows(&mut self) {
        use rayon::prelude::*;
        let k = self.k;
        self.distances
            .par_chunks_mut(k)
            .zip(self.indices.par_chunks_mut(k))
            .zip(self.flags.par_chunks_mut(k))
            .for_each(|((d, i), f)| sort_row(d, i, f));
    }
}

/// [`NeighborHeap::push`] on one row's slices.
#[inline]
pub fn push_row(
    dist: &mut [f32],
    idx: &mut [u32],
    flags: &mut [u8],
    d: f32,
    i: u32,
    new: bool,
) -> bool {
    if !before(d, i, dist[0], idx[0]) {
        return false;
    }
    if idx.contains(&i) {
        return false;
    }
    // Replace the root and sift down.
    let k = dist.len();
    let mut pos = 0;
    loop {
        let l = 2 * pos + 1;
        if l >= k {
            break;
        }
        let r = l + 1;
        let child = if r < k && before(dist[l], idx[l], dist[r], idx[r]) {
            r
        } else {
            l
        };
        if before(dist[child], idx[child], d, i) {
            break;
        }
        dist[pos] = dist[child];
        idx[pos] = idx[child];
        flags[pos] = flags[child];
        pos = child;
    }
    dist[pos] = d;
    idx[pos] = i;
    flags[pos] = new as u8;
    true
}

fn sort_row(d: &mut [f32], i: &mut [u32], f: &mut [u8]) {
    let mut entries: Vec<(f32, u32, u8)> = (0..d.len()).map(|j| (d[j], i[j], f[j])).collect();
    entries.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    for (j, (dd, ii, ff)) in entries.into_iter().enumerate() {
        d[j] = dd;
        i[j] = ii;
        f[j] = ff;
    }
}

/// A bounded max-heap keeping the `k` smallest `(distance, index)` pairs.
#[derive(Clone, Debug, Default)]
pub struct TopK {
    k: usize,
    heap: Vec<(f32, u32)>,
}

impl TopK {
    pub fn new(k: usize) -> Self {
        TopK {
            k,
            heap: Vec::with_capacity(k),
        }
    }

    /// Empty the heap and set its capacity.
    pub fn reset(&mut self, k: usize) {
        self.k = k;
        self.heap.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.heap.len() >= self.k
    }

    /// The largest kept distance, or infinity while not full.
    #[inline]
    pub fn bound(&self) -> f32 {
        if self.is_full() {
            self.heap[0].0
        } else {
            f32::INFINITY
        }
    }

    /// Offer a pair; returns whether it was kept. Does not check duplicates.
    #[inline]
    pub fn push(&mut self, d: f32, i: u32) -> bool {
        if self.k == 0 {
            return false;
        }
        if self.heap.len() < self.k {
            self.heap.push((d, i));
            let mut pos = self.heap.len() - 1;
            while pos > 0 {
                let parent = (pos - 1) / 2;
                let (pd, pi) = self.heap[parent];
                if before(pd, pi, d, i) {
                    self.heap[pos] = self.heap[parent];
                    pos = parent;
                } else {
                    break;
                }
            }
            self.heap[pos] = (d, i);
            return true;
        }
        let (rd, ri) = self.heap[0];
        if !before(d, i, rd, ri) {
            return false;
        }
        let k = self.heap.len();
        let mut pos = 0;
        loop {
            let l = 2 * pos + 1;
            if l >= k {
                break;
            }
            let r = l + 1;
            let child = if r < k
                && before(
                    self.heap[l].0,
                    self.heap[l].1,
                    self.heap[r].0,
                    self.heap[r].1,
                ) {
                r
            } else {
                l
            };
            let (cd, ci) = self.heap[child];
            if before(cd, ci, d, i) {
                break;
            }
            self.heap[pos] = self.heap[child];
            pos = child;
        }
        self.heap[pos] = (d, i);
        true
    }

    /// The kept pairs, ascending by `(distance, index)`.
    pub fn sorted(&self) -> Vec<(f32, u32)> {
        let mut v = self.heap.clone();
        v.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        v
    }

    /// The kept pairs, unordered.
    pub fn as_slice(&self) -> &[(f32, u32)] {
        &self.heap
    }
}

/// A min-heap of `(distance, index)` — the search frontier.
#[derive(Clone, Debug, Default)]
pub struct MinHeap {
    heap: Vec<(f32, u32)>,
}

impl MinHeap {
    #[inline]
    pub fn clear(&mut self) {
        self.heap.clear();
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    #[inline]
    pub fn push(&mut self, d: f32, i: u32) {
        self.heap.push((d, i));
        let mut pos = self.heap.len() - 1;
        while pos > 0 {
            let parent = (pos - 1) / 2;
            let (pd, pi) = self.heap[parent];
            if before(d, i, pd, pi) {
                self.heap[pos] = self.heap[parent];
                pos = parent;
            } else {
                break;
            }
        }
        self.heap[pos] = (d, i);
    }

    #[inline]
    pub fn pop(&mut self) -> Option<(f32, u32)> {
        let top = *self.heap.first()?;
        let last = self.heap.pop().unwrap();
        let k = self.heap.len();
        if k > 0 {
            let (d, i) = last;
            let mut pos = 0;
            loop {
                let l = 2 * pos + 1;
                if l >= k {
                    break;
                }
                let r = l + 1;
                let child = if r < k
                    && before(
                        self.heap[r].0,
                        self.heap[r].1,
                        self.heap[l].0,
                        self.heap[l].1,
                    ) {
                    r
                } else {
                    l
                };
                let (cd, ci) = self.heap[child];
                if before(d, i, cd, ci) {
                    break;
                }
                self.heap[pos] = self.heap[child];
                pos = child;
            }
            self.heap[pos] = (d, i);
        }
        Some(top)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbor_heap_keeps_k_smallest_without_duplicates() {
        let mut h = NeighborHeap::new(1, 3);
        for (d, i) in [
            (5.0, 1),
            (3.0, 2),
            (4.0, 3),
            (1.0, 4),
            (3.0, 2),
            (2.0, 5),
            (9.0, 6),
        ] {
            h.push(0, d, i, true);
        }
        h.sort_rows();
        assert_eq!(h.indices, vec![4, 5, 2]);
        assert_eq!(h.distances, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn topk_and_minheap_order() {
        let mut t = TopK::new(3);
        let mut m = MinHeap::default();
        for (d, i) in [(5.0, 1), (3.0, 2), (4.0, 3), (1.0, 4), (2.0, 5), (2.0, 0)] {
            t.push(d, i);
            m.push(d, i);
        }
        assert_eq!(t.sorted(), vec![(1.0, 4), (2.0, 0), (2.0, 5)]);
        let popped: Vec<u32> = std::iter::from_fn(|| m.pop()).map(|(_, i)| i).collect();
        assert_eq!(popped, vec![4, 0, 5, 2, 3, 1]);
    }
}
