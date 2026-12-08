// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Epoch-stamped visited set (rinnd's `VisitedSet`): clearing bumps an epoch
//! instead of touching memory, so a search pays for what it visits only.

#[derive(Clone, Debug, Default)]
pub struct Visited {
    epochs: Vec<u16>,
    epoch: u16,
}

impl Visited {
    pub fn new(n: usize) -> Self {
        Visited {
            epochs: vec![0; n],
            epoch: 1,
        }
    }

    /// Start an empty set over `n` elements (grows if needed).
    #[inline]
    pub fn reset(&mut self, n: usize) {
        if self.epochs.len() < n {
            self.epochs.resize(n, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epochs.fill(0);
            self.epoch = 1;
        }
    }

    /// Mark `i`; returns whether it was already marked.
    #[inline]
    pub fn check_and_mark(&mut self, i: u32) -> bool {
        let e = &mut self.epochs[i as usize];
        let seen = *e == self.epoch;
        *e = self.epoch;
        seen
    }

    #[inline]
    pub fn contains(&self, i: u32) -> bool {
        self.epochs[i as usize] == self.epoch
    }
}
