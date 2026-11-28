// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A spinning worker pool for small graphs (feature `spin-pool`, opt-in).
//!
//! Rayon parks its workers between parallel regions, and waking one costs a
//! few microseconds: a schedule of 2–20 µs steps (a bispectrum, a decode
//! step) loses more to the hand-off than a split saves, so those steps run
//! on one thread. Here a run [`engage`]s the pool once — the workers wake,
//! then spin on a job slot for as long as the run lasts — and each split step
//! ([`par_chunks`]) costs a store, the workers' atomic chunk grabs and a spin
//! barrier. When the run ends ([`Engaged`] drops) they park again.
//!
//! Spinning keeps those cores busy for the length of the run, which is why
//! this is opt-in. `RLX_CPU_SPIN_POOL=0` turns it off at run time;
//! `RLX_CPU_SPIN_WORKERS` sets the worker count (default: half the logical
//! CPUs, at most 6 — roughly the performance cores of a hybrid part);
//! `RLX_CPU_SPIN_LINGER_US` how long idle workers spin after a run before
//! parking (default 200 µs).
//!
//! Only one run engages the pool at a time; a concurrent run, a nested split
//! (from inside a chunk) and a run with the pool off all take the caller's
//! fallback, so results never depend on whether it engaged: callers split
//! work into chunks that touch disjoint memory.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::thread::{self, Thread};

/// Runs whose arena is at most this many bytes engage the pool: small graphs,
/// whose steps are too short for rayon's hand-off. Larger runs keep rayon,
/// which spinning workers would compete with for cores.
pub const SMALL_ARENA_BYTES: usize = 64 << 20;

/// Fewest elements (or comparable units of work) a step splits over the
/// engaged pool; below it the split costs more than it saves.
pub const SPLIT_MIN_WORK: usize = 4096;

/// The job slot is a seqlock: `generation` is odd while the publisher
/// rewrites the fields (after every worker has left the previous job,
/// `busy == 0`) and even once a job is ready. A worker counts itself in
/// (`busy`), then re-reads `generation` around the fields and backs off if it
/// moved, so it never runs one job's chunks with another's closure.
struct Pool {
    workers: Vec<Thread>,
    generation: AtomicU64,
    job_ptr: AtomicUsize,
    job_meta: AtomicUsize,
    job_n: AtomicUsize,
    next: AtomicUsize,
    done: AtomicUsize,
    busy: AtomicUsize,
    /// Workers spin while set, park otherwise.
    active: AtomicBool,
    /// Held by the engaged run.
    owner: Mutex<()>,
}

thread_local! {
    /// Set on pool workers and on the engaged caller while it runs chunks:
    /// a split from inside a chunk runs inline.
    static IN_CHUNK: Cell<bool> = const { Cell::new(false) };
    /// Set on the thread that holds the engaged pool.
    static ENGAGED_HERE: Cell<bool> = const { Cell::new(false) };
}

fn workers_wanted() -> usize {
    if let Some(n) = rlx_ir::env::var("RLX_CPU_SPIN_WORKERS").and_then(|v| v.parse().ok()) {
        return n;
    }
    let logical = thread::available_parallelism().map_or(1, |n| n.get());
    (logical / 2).clamp(1, 6)
}

/// How long idle workers keep spinning after a run ends
/// (`RLX_CPU_SPIN_LINGER_US`, default 200 µs; 0 parks at once).
fn linger() -> std::time::Duration {
    static D: OnceLock<std::time::Duration> = OnceLock::new();
    *D.get_or_init(|| {
        let us = rlx_ir::env::var("RLX_CPU_SPIN_LINGER_US")
            .and_then(|v| v.parse().ok())
            .unwrap_or(200);
        std::time::Duration::from_micros(us)
    })
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = workers_wanted().saturating_sub(1); // the caller is one more
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            workers: Vec::new(),
            generation: AtomicU64::new(0),
            job_ptr: AtomicUsize::new(0),
            job_meta: AtomicUsize::new(0),
            job_n: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            busy: AtomicUsize::new(0),
            active: AtomicBool::new(false),
            owner: Mutex::new(()),
        }));
        let handles: Vec<Thread> = (0..n)
            .map(|i| {
                thread::Builder::new()
                    .name(format!("rlx-spin-{i}"))
                    .spawn(move || worker(pool))
                    .expect("rlx-cpu: spawn spin-pool worker")
                    .thread()
                    .clone()
            })
            .collect();
        // SAFETY: the pool is leaked and workers never read `workers`.
        unsafe { (*(pool as *const Pool as *mut Pool)).workers = handles };
        pool
    })
}

fn worker(pool: &'static Pool) {
    IN_CHUNK.with(|c| c.set(true));
    let mut seen = 0u64;
    loop {
        if !pool.active.load(SeqCst) {
            // Linger before parking: back-to-back runs (a serving loop, a
            // benchmark) then skip the wake-up.
            let t0 = std::time::Instant::now();
            while !pool.active.load(SeqCst) && t0.elapsed() < linger() {
                std::hint::spin_loop();
            }
            if !pool.active.load(SeqCst) {
                thread::park();
            }
            continue;
        }
        let g = pool.generation.load(SeqCst);
        if g == seen || g % 2 == 1 {
            std::hint::spin_loop();
            continue;
        }
        pool.busy.fetch_add(1, SeqCst);
        if pool.generation.load(SeqCst) != g {
            pool.busy.fetch_sub(1, SeqCst);
            continue;
        }
        let (ptr, meta, n) = (
            pool.job_ptr.load(SeqCst),
            pool.job_meta.load(SeqCst),
            pool.job_n.load(SeqCst),
        );
        if pool.generation.load(SeqCst) != g {
            pool.busy.fetch_sub(1, SeqCst);
            continue;
        }
        seen = g;
        run_chunks(pool, ptr, meta, n);
        pool.busy.fetch_sub(1, SeqCst);
    }
}

/// Claim and run chunks of the job `(ptr, meta)` (`n` chunks) until none are
/// left.
fn run_chunks(pool: &Pool, ptr: usize, meta: usize, n: usize) {
    if ptr == 0 {
        return;
    }
    // SAFETY: (ptr, meta) is the fat pointer `par_chunks` published for this
    // generation; its closure lives until `done == n`, and no chunk index
    // below `n` is claimed after that.
    let f: &(dyn Fn(usize) + Sync) = unsafe {
        &*std::mem::transmute::<(usize, usize), *const (dyn Fn(usize) + Sync)>((ptr, meta))
    };
    loop {
        let i = pool.next.fetch_add(1, SeqCst);
        if i >= n {
            break;
        }
        f(i);
        pool.done.fetch_add(1, SeqCst);
    }
}

/// The pool held for one run; workers spin until it drops.
pub struct Engaged {
    _guard: MutexGuard<'static, ()>,
}

impl Drop for Engaged {
    fn drop(&mut self) {
        pool().active.store(false, SeqCst);
        ENGAGED_HERE.with(|e| e.set(false));
    }
}

/// Engage the pool for the caller's run, or `None` when it is off, has one
/// worker, or another run holds it.
pub fn engage() -> Option<Engaged> {
    if !rlx_ir::env::flag_or("RLX_CPU_SPIN_POOL", true) || IN_CHUNK.with(Cell::get) {
        return None;
    }
    let p = pool();
    if p.workers.is_empty() {
        return None;
    }
    let guard = p.owner.try_lock().ok()?;
    p.active.store(true, SeqCst);
    for w in &p.workers {
        w.unpark();
    }
    ENGAGED_HERE.with(|e| e.set(true));
    Some(Engaged { _guard: guard })
}

/// Threads a split runs on (workers plus the caller), when the calling run
/// has the pool engaged; else `None`.
pub fn threads() -> Option<usize> {
    (ENGAGED_HERE.with(Cell::get) && !IN_CHUNK.with(Cell::get)).then(|| pool().workers.len() + 1)
}

/// Run `f(0..n)` on the engaged pool (the caller takes chunks too) and
/// return once every chunk has run; `false` without running anything when
/// the pool is not engaged here. Chunks must touch disjoint memory.
pub fn par_chunks(n: usize, f: &(dyn Fn(usize) + Sync)) -> bool {
    if threads().is_none() {
        return false;
    }
    let p = pool();
    // SAFETY: the fat pointer is dereferenced only until `done == n`, below.
    let (ptr, meta): (usize, usize) =
        unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync), (usize, usize)>(f) };
    let g = p.generation.load(SeqCst);
    p.generation.store(g + 1, SeqCst); // odd: rewriting
    while p.busy.load(SeqCst) != 0 {
        std::hint::spin_loop();
    }
    p.job_ptr.store(ptr, SeqCst);
    p.job_meta.store(meta, SeqCst);
    p.job_n.store(n, SeqCst);
    p.next.store(0, SeqCst);
    p.done.store(0, SeqCst);
    p.generation.store(g + 2, SeqCst); // even: ready
    IN_CHUNK.with(|c| c.set(true));
    run_chunks(p, ptr, meta, n);
    IN_CHUNK.with(|c| c.set(false));
    while p.done.load(SeqCst) < n {
        std::hint::spin_loop();
    }
    true
}

/// Split `0..units` into one range per thread and run `f(start, end)` on the
/// engaged pool; `false` (nothing run) when the pool is not engaged here or
/// `work` is under [`SPLIT_MIN_WORK`].
pub fn split(units: usize, work: usize, f: &(dyn Fn(usize, usize) + Sync)) -> bool {
    if units < 2 || work < SPLIT_MIN_WORK {
        return false;
    }
    let Some(t) = threads() else { return false };
    let per = units.div_ceil(t.min(units));
    par_chunks(units.div_ceil(per), &|c| {
        let a = c * per;
        f(a, (a + per).min(units));
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    /// Every chunk runs exactly once, nested splits run inline, and a split
    /// without an engaged pool reports `false`.
    #[test]
    fn chunks_run_once_and_nest_inline() {
        let counts: Vec<AtomicUsize> = (0..1000).map(|_| AtomicUsize::new(0)).collect();
        assert!(!par_chunks(4, &|_| {}), "not engaged: no split");
        let Some(_e) = engage() else { return }; // one CPU: nothing to test
        for _ in 0..50 {
            assert!(par_chunks(counts.len(), &|i| {
                counts[i].fetch_add(1, Ordering::Relaxed);
                assert!(!par_chunks(2, &|_| {}), "nested split must run inline");
            }));
        }
        assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == 50));
    }

    /// Cost of one split (publish, the workers' grabs, the barrier) with a
    /// chunk per thread doing nothing. `cargo test -p rlx-cpu --features
    /// spin-pool --release spin_pool -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn split_overhead() {
        let Some(_e) = engage() else { return };
        let t = threads().unwrap();
        for _ in 0..1000 {
            par_chunks(t, &|_| {});
        }
        let start = std::time::Instant::now();
        let reps = 100_000;
        for _ in 0..reps {
            par_chunks(t, &|_| {});
        }
        let ns = start.elapsed().as_nanos() as f64 / reps as f64;
        eprintln!("spin pool: {t} threads, {ns:.0} ns per split");
        let start = std::time::Instant::now();
        let reps = 2000;
        for _ in 0..reps {
            rayon::scope(|s| {
                for _ in 0..t {
                    s.spawn(|_| {});
                }
            });
        }
        let ns_r = start.elapsed().as_nanos() as f64 / reps as f64;
        eprintln!("rayon scope: {t} tasks, {ns_r:.0} ns per split");
    }
}
