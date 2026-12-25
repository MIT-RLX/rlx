// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Keeps Rayon's workers awake between parallel regions on hosts where waking
//! them is slow.
//!
//! Rayon parks idle workers. On bare metal waking them costs a few
//! microseconds, which the kernels' parallel cutovers assume. In a VM an idle
//! vCPU is descheduled and each wake goes through the hypervisor: an empty
//! 12-way `par_for` measured 780 µs under Docker Desktop on a Mac, so every
//! small parallel step of a graph cost about a millisecond whatever it
//! computed.
//!
//! The first fan-out times the pool's wake-up. Only when that is
//! pathological (over [`SLOW_WAKE_NS`]) do workers then stay awake for a
//! *linger* after each region — twice what a wake costs, so spinning never
//! costs much more than the wake it avoids — by running [`keeper`], a Rayon
//! task that keeps polling for work. On such a host a graph also runs on the
//! calling thread rather than a pool worker, and GEMMs are split differently
//! (`blas::split_workers`, `blas::claims_tiles`), which can change their last
//! bits. `RLX_CPU_KEEP_WARM=0` / `1` overrides the measurement.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::*};
use std::time::Instant;

/// A fan-out slower than this marks the host as slow to wake.
const SLOW_WAKE_NS: u64 = 150_000;
/// Bounds on the linger, whatever was measured.
const LINGER_NS: (u64, u64) = (500_000, 4_000_000);
/// A keeper exits after this many lingers even while regions keep coming, so a
/// worker that picked one up inside a join not marked [`Busy`] gets back to its
/// own work; the next region starts new keepers.
const KEEPER_LIFE: u64 = 8;

const UNKNOWN: u8 = 0;
const MEASURING: u8 = 1;
const OFF: u8 = 2;
const ON: u8 = 3;

static STATE: AtomicU8 = AtomicU8::new(UNKNOWN);
static LINGER: AtomicU64 = AtomicU64::new(0);
/// Workers stay awake until this time ([`now`]).
static UNTIL: AtomicU64 = AtomicU64::new(0);
/// Keepers started and not yet finished.
static KEEPERS: AtomicUsize = AtomicUsize::new(0);
/// When keepers were last started ([`now`]).
static STARTED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Whether the worker is running a keeper.
    static KEEPING: Cell<bool> = const { Cell::new(false) };
    /// How many [`Busy`] guards the thread holds.
    static BUSY: Cell<usize> = const { Cell::new(0) };
}

/// Marks the thread as running part of a region or a whole graph. A thread
/// that waits for a nested region runs other Rayon tasks meanwhile; without
/// the mark it could pick up a [`keeper`] and sit in it with its own work done.
pub(crate) struct Busy(());

impl Busy {
    #[inline]
    pub(crate) fn enter() -> Self {
        BUSY.with(|b| b.set(b.get() + 1));
        Busy(())
    }
}

impl Drop for Busy {
    #[inline]
    fn drop(&mut self) {
        BUSY.with(|b| b.set(b.get() - 1));
    }
}

fn now() -> u64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// Whether the current thread is already inside a parallel region: a pool
/// worker, or the caller running its share of a fan-out.
#[inline]
pub fn in_parallel() -> bool {
    rayon::current_thread_index().is_some() || BUSY.with(|b| b.get() > 0)
}

/// Whether the pool measured slow to wake. False until that is known.
#[inline]
pub(crate) fn slow_host() -> bool {
    STATE.load(Acquire) == ON
}

/// Whether regions started from this thread should go through [`fan_out`].
/// The first call from outside the pool measures the wake-up.
#[inline]
pub(crate) fn enabled() -> bool {
    match STATE.load(Acquire) {
        ON => !in_parallel(),
        UNKNOWN if !in_parallel() => measure(),
        _ => false,
    }
}

/// Time the wake-up and settle [`STATE`]. Not under a lock: a second caller
/// meanwhile takes the plain path. Timed on a pool of its own: another
/// thread's jobs on the shared one would be counted as waking up.
#[cold]
fn measure() -> bool {
    if STATE
        .compare_exchange(UNKNOWN, MEASURING, AcqRel, Acquire)
        .is_err()
    {
        return false;
    }
    let n = rayon::current_num_threads();
    let forced = rlx_ir::env::var("RLX_CPU_KEEP_WARM")
        .map(|_| rlx_ir::env::flag_or("RLX_CPU_KEEP_WARM", true));
    if n <= 1 || forced == Some(false) {
        STATE.store(OFF, Release);
        return false;
    }
    let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(n).build() else {
        STATE.store(OFF, Release);
        return false;
    };
    // Each sample after a pause long enough for the workers to park. A broadcast
    // has to run on every worker; of plain empty tasks, one worker still awake
    // runs them all before the rest are up. The median, so that neither a
    // preempted sample marks a fast host slow (the first also starts the
    // threads) nor a lucky one a slow host fast, which would leave every region
    // of the process paying the wake-up.
    let mut wakes = [0u64; 5];
    for w in &mut wakes {
        std::thread::sleep(std::time::Duration::from_micros(100));
        let t = Instant::now();
        pool.broadcast(|_| {});
        *w = t.elapsed().as_nanos() as u64;
    }
    wakes.sort_unstable();
    let wake = wakes[2];
    let on = forced.unwrap_or(wake > SLOW_WAKE_NS);
    LINGER.store((2 * wake).clamp(LINGER_NS.0, LINGER_NS.1), Relaxed);
    if rlx_ir::env::flag("RLX_VERBOSE") {
        eprintln!(
            "[rlx] pool: waking {n} workers takes {} us — {}",
            wake / 1000,
            if on {
                "keeping them warm between regions"
            } else {
                "parking them when idle"
            }
        );
    }
    STATE.store(if on { ON } else { OFF }, Release);
    on
}

/// Runs on each worker until the linger passes with no new region: polls
/// Rayon for work instead of letting the worker park.
fn keeper(life: u64) {
    struct Leave(bool);
    impl Drop for Leave {
        fn drop(&mut self) {
            KEEPING.set(self.0);
            KEEPERS.fetch_sub(1, AcqRel);
        }
    }
    let leave = Leave(KEEPING.replace(true));
    if leave.0 || BUSY.with(|b| b.get() > 0) {
        return;
    }
    let end = now() + life;
    loop {
        let t = now();
        if t >= UNTIL.load(Relaxed) || t >= end {
            break;
        }
        if rayon::yield_now() != Some(rayon::Yield::Executed) {
            for _ in 0..16 {
                std::hint::spin_loop();
            }
        }
    }
}

/// Extend the linger and make sure keepers are running. No-op unless this
/// host is slow to wake.
#[inline]
pub(crate) fn touch() {
    if STATE.load(Acquire) != ON {
        return;
    }
    let linger = LINGER.load(Relaxed);
    let life = KEEPER_LIFE * linger;
    let t = now();
    UNTIL.fetch_max(t + linger, Relaxed);
    // None left, or some held up behind a long job another thread gave the
    // pool: start them again. A worker that still has one drops the second.
    let started = STARTED.load(Relaxed);
    if (KEEPERS.load(Relaxed) == 0 || t > started + life)
        && STARTED
            .compare_exchange(started, t, AcqRel, Relaxed)
            .is_ok()
    {
        KEEPERS.fetch_add(rayon::current_num_threads(), AcqRel);
        rayon::spawn_broadcast(move |_| keeper(life));
    }
}

/// Run `f(0..n)`, one Rayon task per index, with the caller taking index 0
/// and spinning (at most a linger) for the rest instead of parking. Call only
/// when [`enabled`].
pub(crate) fn fan_out(n: usize, f: &(dyn Fn(usize) + Sync)) {
    /// Counts a task as finished even if it panicked, so the caller's spin ends.
    struct Done<'a>(&'a AtomicUsize);
    impl Drop for Done<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Release);
        }
    }
    touch();
    let done = AtomicUsize::new(0);
    rayon::in_place_scope(|s| {
        for t in 1..n {
            let done = &done;
            s.spawn(move |_| {
                let _done = Done(done);
                let _busy = Busy::enter();
                f(t);
            });
        }
        {
            let _busy = Busy::enter();
            f(0);
        }
        let give_up = now() + LINGER.load(Relaxed);
        while done.load(Acquire) < n - 1 && now() < give_up {
            std::hint::spin_loop();
        }
    });
    touch();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both the plain and the keep-warm path run every index once, nest, and
    /// pass a chunk's panic on instead of hanging.
    #[test]
    fn fan_out_runs_each_index_once_nests_and_propagates_panics() {
        LINGER.store(LINGER_NS.0, Relaxed);
        let was = STATE.swap(ON, AcqRel);
        for _ in 0..200 {
            let hits: Vec<AtomicUsize> = (0..9).map(|_| AtomicUsize::new(0)).collect();
            fan_out(hits.len(), &|i| {
                assert!(in_parallel());
                crate::pool::par_for(64, 1, &|_, c| {
                    hits[i].fetch_add(c, Relaxed);
                });
            });
            assert!(hits.iter().all(|h| h.load(Relaxed) == 64));
        }
        assert!(!in_parallel());
        for bad in [0, 5] {
            let r = std::panic::catch_unwind(|| fan_out(8, &|i| assert_ne!(i, bad)));
            assert!(r.is_err(), "panic in chunk {bad} was swallowed");
            assert!(!in_parallel());
        }
        STATE.store(was, Release);
    }
}
