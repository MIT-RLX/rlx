// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! An opt-in global allocator that gives large freed blocks back to the OS.
//!
//! macOS malloc keeps freed large blocks dirty in a cache for the life of the
//! process. Nothing in-process flushes it (`malloc_zone_pressure_relief` frees
//! nothing; `MallocLargeCache=0` is read at launch), so the f32 weights decoded
//! while a model loads stay in its footprint: 0.9 GB for Inkling-2-Mini, half of it in blocks this maps.
//!
//! ```ignore
//! #[global_allocator]
//! static ALLOC: rlx_runtime::LargeUnmapAlloc = rlx_runtime::LargeUnmapAlloc;
//! ```

use std::alloc::{GlobalAlloc, Layout, System};

/// [`System`], except that on macOS a block of at least
/// [`LargeUnmapAlloc::MIN`] bytes is its own mapping, unmapped when freed.
pub struct LargeUnmapAlloc;

impl LargeUnmapAlloc {
    /// Smaller blocks (a step's logits and masks) stay with malloc, so a decode
    /// loop does not map and fault pages every token: from 1 MiB a step was
    /// 0.5-2 ms slower, from 16 MiB it is not measurably so.
    pub const MIN: usize = 16 << 20;

    /// A layout alone decides, so a block is freed the way it was made.
    #[cfg(target_os = "macos")]
    fn mapped(layout: Layout) -> bool {
        // Mappings are page-aligned (16 KiB on Apple silicon, 4 KiB on Intel).
        layout.size() >= Self::MIN && layout.align() <= 4096
    }
}

#[cfg(target_os = "macos")]
mod sys {
    use std::ffi::c_void;
    unsafe extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            off: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
    pub const PROT_RW: i32 = 0x1 | 0x2;
    pub const MAP_PRIVATE_ANON: i32 = 0x0002 | 0x1000;

    pub fn map(len: usize) -> *mut u8 {
        // SAFETY: a fresh anonymous mapping at an address the kernel picks.
        let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_RW, MAP_PRIVATE_ANON, -1, 0) };
        if p as isize == -1 {
            std::ptr::null_mut()
        } else {
            p.cast()
        }
    }
}

// SAFETY: every block comes from `System` or is a whole private mapping of
// `layout.size()` bytes, and is freed by the same rule. `realloc` is the
// trait's alloc + copy + dealloc when either side is mapped.
unsafe impl GlobalAlloc for LargeUnmapAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        #[cfg(target_os = "macos")]
        if Self::mapped(layout) {
            return sys::map(layout.size());
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // Anonymous pages start zeroed.
        #[cfg(target_os = "macos")]
        if Self::mapped(layout) {
            return sys::map(layout.size());
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        #[cfg(target_os = "macos")]
        if Self::mapped(layout) {
            unsafe { sys::munmap(ptr.cast(), layout.size()) };
            return;
        }
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        #[cfg(target_os = "macos")]
        {
            let new = unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
            if Self::mapped(layout) || Self::mapped(new) {
                let to = unsafe { self.alloc(new) };
                if !to.is_null() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(ptr, to, layout.size().min(new_size));
                        self.dealloc(ptr, layout);
                    }
                }
                return to;
            }
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}
