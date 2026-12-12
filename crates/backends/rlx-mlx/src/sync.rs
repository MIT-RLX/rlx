// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Serialize access to the MLX C++ runtime.
//!
//! MLX's device context, allocator/refcount tables, and `mlx::compile`
//! trace builder are not safe under concurrent use from multiple Rust
//! threads **or processes**. Integration tests run in parallel by default
//! (`cargo test -jN` launches multiple test binaries at once); without
//! this lock, compiled-mode conv repro / autodiff conv parity tests can
//! exit with SIGTRAP and result arrays freed on one thread
//! (`Array::drop` → `rlx_mlx_array_free`) can SIGSEGV against another
//! thread's in-flight `eval()`.
//!
//! The lock is **reentrant** on purpose: `Array::drop` takes it, and
//! intermediate arrays are dropped constantly *inside* an already-guarded
//! `run_*` call on the same thread — a non-reentrant `Mutex` would
//! self-deadlock there. Nested acquisitions on the owning thread only
//! bump a depth counter. Single-threaded inference (the hot path) only
//! ever sees the uncontended-or-reentrant case.
//!
//! On Unix the outer acquisition also takes an advisory `flock` so
//! concurrent `cargo test` binaries (separate processes sharing one GPU)
//! serialize the same way.
//!
//! Opt-in cached lock fd (`RLX_MLX_CACHE_LOCK_FD=1`): the lock file is
//! opened once and the `File` kept in a static `Mutex<Option<File>>`; the
//! mutex guard is held for the whole outer acquisition and only the
//! `flock`/`LOCK_UN` syscalls are paid per op instead of
//! open/flock/unlock/close. Holding the cached mutex across the guard is
//! required for correctness: flock state belongs to the open file
//! description, so two threads flocking one shared fd could otherwise
//! unlock each other's lock. Default (unset or `0`): open/flock/close per
//! acquisition, as before.

use std::cell::Cell;
use std::fs::File;
use std::sync::{Mutex, MutexGuard, OnceLock};

static MLX_RUNTIME_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

thread_local! {
    /// Reentrancy depth for *this* thread. >0 means we already hold the
    /// cross-thread `Mutex`, so a nested `runtime_guard()` must not re-lock
    /// (that would self-deadlock); it just bumps the count.
    static DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Reentrant guard over [`MLX_RUNTIME_LOCK`] (+ process flock on Unix).
/// The outermost acquisition on a thread owns the real `MutexGuard` and
/// optional process lock; nested ones hold `None` and only manage the
/// depth counter. Dropping decrements the depth and, at zero, releases
/// the mutex / flock (the `_outer` / `_process` fields drop after this
/// `Drop` body runs).
pub(crate) struct RuntimeGuard {
    // Drop order is reverse declaration: release mutex before flock so
    // acquisition (flock → mutex) and release (mutex → flock) nest cleanly.
    _process: Option<ProcessLock>,
    _outer: Option<MutexGuard<'static, ()>>,
}

impl Drop for RuntimeGuard {
    fn drop(&mut self) {
        DEPTH.with(|d| d.set(d.get() - 1));
    }
}

/// Hold for the duration of any MLX FFI that builds, executes, or frees
/// graphs/arrays. Reentrant: safe to take while already held on this thread
/// (e.g. `Array::drop` firing inside a guarded `run_*`).
pub(crate) fn runtime_guard() -> RuntimeGuard {
    let depth = DEPTH.with(|d| {
        let v = d.get();
        d.set(v + 1);
        v
    });
    if depth == 0 {
        // Process lock first so two cargo-test binaries can't both pass
        // the in-process mutex and race on Metal.
        let process = ProcessLock::acquire();
        let outer = MLX_RUNTIME_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .expect("mlx runtime lock poisoned");
        RuntimeGuard {
            _process: process,
            _outer: Some(outer),
        }
    } else {
        RuntimeGuard {
            _process: None,
            _outer: None,
        }
    }
}

/// Advisory flock held for the lifetime of an outer [`RuntimeGuard`].
/// Closing the fd (owned variant) or unlocking it (cached variant)
/// releases the lock.
struct ProcessLock(ProcessLockInner);

enum ProcessLockInner {
    /// Freshly opened per acquisition; closing releases the flock.
    Owned(File),
    /// The cached-fd static's guard, held for the whole acquisition so no
    /// other thread in this process touches the shared fd meanwhile.
    Cached(std::sync::MutexGuard<'static, Option<File>>),
}

static CACHED_LOCK_FILE: OnceLock<Mutex<Option<File>>> = OnceLock::new();
static CACHE_LOCK_FD: OnceLock<bool> = OnceLock::new();
static NO_PROCESS_LOCK: OnceLock<bool> = OnceLock::new();

/// Opt-in (`RLX_MLX_NO_PROCESS_LOCK` truthy): skip the cross-process
/// `flock` completely (keeping the in-process `MLX_RUNTIME_LOCK` mutex). Safe
/// when only one process uses MLX on this machine; eliminates all lock syscalls.
fn no_process_lock() -> bool {
    *NO_PROCESS_LOCK.get_or_init(|| rlx_ir::env::flag("RLX_MLX_NO_PROCESS_LOCK"))
}

/// Opt-in (`RLX_MLX_CACHE_LOCK_FD` truthy): reuse one lock fd
/// for the process lifetime instead of open/flock/close per acquisition.
fn cache_lock_fd() -> bool {
    *CACHE_LOCK_FD.get_or_init(|| rlx_ir::env::flag("RLX_MLX_CACHE_LOCK_FD"))
}

#[cfg(unix)]
fn flock_ex(fd: std::os::unix::io::RawFd) -> bool {
    loop {
        let rc = unsafe { libc::flock(fd, libc::LOCK_EX) };
        if rc == 0 {
            return true;
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        eprintln!("rlx-mlx: warning: flock failed: {err}");
        return false;
    }
}

impl ProcessLock {
    fn acquire() -> Option<Self> {
        #[cfg(unix)]
        {
            if no_process_lock() {
                return None;
            }
            use std::os::unix::io::AsRawFd;
            let path = std::env::temp_dir().join("rlx-mlx-runtime.lock");
            if cache_lock_fd() {
                let mutex = CACHED_LOCK_FILE.get_or_init(|| Mutex::new(None));
                let mut guard = match mutex.lock() {
                    Ok(g) => g,
                    Err(e) => {
                        eprintln!("rlx-mlx: warning: cached lock mutex poisoned: {e}");
                        return None;
                    }
                };
                if guard.is_none() {
                    // No truncate: other processes may hold the flock via
                    // their own fds; we only need one stable fd to flock.
                    match std::fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .create(true)
                        .truncate(false)
                        .open(&path)
                    {
                        Ok(f) => *guard = Some(f),
                        Err(e) => {
                            eprintln!(
                                "rlx-mlx: warning: could not open process lock {path:?}: {e}"
                            );
                            return None;
                        }
                    }
                }
                let fd = match &*guard {
                    Some(f) => f.as_raw_fd(),
                    None => unreachable!("cached lock file just opened"),
                };
                if !flock_ex(fd) {
                    return None;
                }
                return Some(ProcessLock(ProcessLockInner::Cached(guard)));
            }
            let file = match File::create(&path) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("rlx-mlx: warning: could not create process lock {path:?}: {e}");
                    return None;
                }
            };
            if !flock_ex(file.as_raw_fd()) {
                return None;
            }
            Some(ProcessLock(ProcessLockInner::Owned(file)))
        }
        #[cfg(not(unix))]
        {
            None
        }
    }
}

impl Drop for ProcessLock {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            // Unlock before the cached guard (if any) drops and releases
            // the mutex, so the fd lock and mutex nest like acquire.
            let fd = match &self.0 {
                ProcessLockInner::Owned(f) => f.as_raw_fd(),
                ProcessLockInner::Cached(g) => match &**g {
                    Some(f) => f.as_raw_fd(),
                    None => return,
                },
            };
            unsafe {
                libc::flock(fd, libc::LOCK_UN);
            }
        }
    }
}
