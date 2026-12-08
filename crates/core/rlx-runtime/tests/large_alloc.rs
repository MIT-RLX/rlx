// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `LargeUnmapAlloc` as this binary's allocator: values survive growth and
//! shrinking across its threshold, zeroed blocks are zero, and freed large
//! blocks leave the process footprint.

#[global_allocator]
static ALLOC: rlx_runtime::LargeUnmapAlloc = rlx_runtime::LargeUnmapAlloc;

/// The footprint test reads the whole process, so the tests take turns.
static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

const MIN: usize = rlx_runtime::LargeUnmapAlloc::MIN;

#[test]
fn values_survive_resizing_across_the_threshold() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut v: Vec<u32> = Vec::new();
    for i in 0..(3 * MIN / 4) as u32 {
        v.push(i); // realloc: malloc → malloc → mapped → mapped
    }
    assert!(v.iter().enumerate().all(|(i, &x)| x == i as u32));
    v.truncate(100);
    v.shrink_to_fit(); // mapped → malloc
    assert!(v.iter().enumerate().all(|(i, &x)| x == i as u32));
}

#[test]
fn zeroed_blocks_are_zero_after_reuse() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    for _ in 0..4 {
        let mut z = vec![0u8; 2 * MIN];
        assert!(z.iter().all(|&b| b == 0));
        z.fill(0xAB);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn freed_large_blocks_leave_the_footprint() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    fn footprint() -> u64 {
        unsafe extern "C" {
            static mach_task_self_: u32;
            fn task_info(task: u32, flavor: i32, info: *mut i32, count: *mut u32) -> i32;
        }
        let mut info = [0i32; 128];
        let mut count = info.len() as u32;
        // SAFETY: a buffer of `count` naturals for TASK_VM_INFO (22);
        // `phys_footprint` is the 19th u64.
        unsafe {
            assert_eq!(
                task_info(mach_task_self_, 22, info.as_mut_ptr(), &mut count),
                0
            );
        }
        let b = rlx_ir::bytes::as_bytes(&info);
        u64::from_ne_bytes(b[18 * 8..19 * 8].try_into().unwrap())
    }
    let before = footprint();
    let blocks: Vec<Vec<u8>> = (0..16).map(|_| vec![1u8; MIN]).collect();
    let held = footprint() - before;
    drop(blocks);
    let left = footprint().saturating_sub(before);
    assert!(held > 200 << 20, "held only {held} B");
    assert!(left < 32 << 20, "{left} B of {held} B still charged");
}
