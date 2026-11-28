// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Which stream a step runs on under `ExecMode::MultiStream`, and which others
//! it waits for.
//!
//! The steps are in an order that is right on one stream. Two of them may swap
//! only if neither writes bytes the other touches, and with slots reused those
//! bytes may belong to different tensors. Steps that may share state besides the
//! arena (handles, scratch, the host) run on the default stream, after everything
//! before them and before everything after.

use std::collections::HashMap;

/// One access since the last barrier, in f32 elements.
struct Access {
    lo: u32,
    hi: u32,
    write: bool,
    stream: usize,
}

/// The order over `pool` streams and the default one, whose index is `pool`.
pub(crate) struct StreamOrder {
    pool: usize,
    /// `(lo, hi)` of every slot of the arena.
    slots: Vec<(u32, u32)>,
    extents: HashMap<u32, (u32, u32)>,
    accesses: Vec<Access>,
    next: usize,
}

impl StreamOrder {
    pub(crate) fn new(pool: usize, slots: Vec<(u32, u32)>) -> Self {
        Self {
            pool,
            slots,
            extents: HashMap::new(),
            accesses: Vec::new(),
            next: 0,
        }
    }

    /// Everything the slots around `at` span; all of the arena if it is in none.
    fn extent(&mut self, at: u32) -> (u32, u32) {
        let slots = &self.slots;
        *self.extents.entry(at).or_insert_with(|| {
            slots
                .iter()
                .filter(|(lo, hi)| (*lo..*hi).contains(&at))
                .copied()
                .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
                .unwrap_or((0, u32::MAX))
        })
    }

    /// A step that touches only these tensors: its stream, and those it must
    /// wait for first.
    pub(crate) fn step(&mut self, reads: &[u32], writes: &[u32]) -> (usize, Vec<usize>) {
        let mut touched = Vec::with_capacity(reads.len() + writes.len());
        for (offsets, write) in [(reads, false), (writes, true)] {
            for &at in offsets {
                let (lo, hi) = self.extent(at);
                touched.push((lo, hi, write));
            }
        }
        let mut after: Vec<usize> = Vec::new();
        for a in self.accesses.iter().rev() {
            let conflict = touched
                .iter()
                .any(|&(lo, hi, write)| (write || a.write) && lo < a.hi && a.lo < hi);
            if conflict && !after.contains(&a.stream) {
                after.push(a.stream);
            }
        }
        // Behind the latest step it depends on, else the next in turn.
        let stream = match after.iter().find(|&&s| s != self.pool) {
            Some(&s) => s,
            None => {
                self.next += 1;
                (self.next - 1) % self.pool
            }
        };
        after.retain(|&s| s != stream);
        for (lo, hi, write) in touched {
            self.accesses.push(Access {
                lo,
                hi,
                write,
                stream,
            });
        }
        (stream, after)
    }

    /// A step that may touch anything: on the default stream, after the streams
    /// this returns, and before all that follows.
    pub(crate) fn barrier(&mut self) -> (usize, Vec<usize>) {
        let mut after: Vec<usize> = Vec::new();
        for a in &self.accesses {
            if a.stream != self.pool && !after.contains(&a.stream) {
                after.push(a.stream);
            }
        }
        self.accesses.clear();
        self.accesses.push(Access {
            lo: 0,
            hi: u32::MAX,
            write: true,
            stream: self.pool,
        });
        (self.pool, after)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order() -> StreamOrder {
        // Two tensors, and a smaller one that reuses part of the second.
        StreamOrder::new(2, vec![(0, 8), (8, 16), (12, 16), (16, 24), (24, 32)])
    }

    #[test]
    fn independent_steps_spread_and_reads_follow_writes() {
        let mut o = order();
        assert_eq!(o.step(&[], &[0]), (0, vec![]));
        assert_eq!(o.step(&[], &[8]), (1, vec![]));
        assert_eq!(o.step(&[0], &[16]), (0, vec![]));
        // Reads both: behind the later one, after the other.
        assert_eq!(o.step(&[8, 16], &[24]), (0, vec![1]));
    }

    #[test]
    fn a_write_follows_the_reads_and_writes_of_its_bytes() {
        let mut o = order();
        assert_eq!(o.step(&[8], &[0]), (0, vec![]));
        // Overlaps the tensor just read, from another offset.
        assert_eq!(o.step(&[], &[12]), (0, vec![]));
        let mut o = order();
        assert_eq!(o.step(&[], &[0]), (0, vec![]));
        assert_eq!(o.step(&[], &[16]), (1, vec![]));
        assert_eq!(o.step(&[], &[0, 16]), (1, vec![0]));
    }

    #[test]
    fn every_write_to_a_slot_is_waited_for() {
        let mut o = order();
        // Two pieces of one concat land behind one another.
        let (a, _) = o.step(&[0], &[16]);
        let (b, _) = o.step(&[8], &[16]);
        assert_eq!(a, b);
        // Two streams read a tensor; a write to it follows both.
        let mut o = order();
        assert_eq!(o.step(&[0], &[16]).0, 0);
        assert_eq!(o.step(&[0], &[24]).0, 1);
        assert_eq!(o.step(&[], &[0]), (1, vec![0]));
    }

    #[test]
    fn a_barrier_stands_between() {
        let mut o = order();
        o.step(&[], &[0]);
        o.step(&[], &[16]);
        assert_eq!(o.barrier(), (2, vec![0, 1]));
        assert_eq!(o.barrier(), (2, vec![]));
        // Behind it, whatever it touches.
        assert_eq!(o.step(&[0], &[24]).1, vec![2]);
        // An offset in no slot may be anywhere.
        let mut o = order();
        assert_eq!(o.step(&[], &[0]).0, 0);
        assert_eq!(o.step(&[99], &[24]), (0, vec![]));
    }
}
