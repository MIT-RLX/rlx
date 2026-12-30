// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(target_os = "macos")]
#![forbid(unsafe_code)]

//! `Arena`'s slot maps are public, so its safe accessors must not turn an
//! out-of-range offset or count into a host read/write past the Metal buffer
//! (GitHub issue #29). Each case panics instead of touching a wild address.

use rlx_ir::{DType, Graph, NodeId, Shape};
use rlx_metal::arena::Arena;
use rlx_opt::memory::{BufferSlot, MemoryPlan};
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

fn arena(slots: &[(u32, usize, usize)]) -> Option<Arena> {
    if rlx_ir::env::skip_unless_device("metal", true, rlx_metal::is_available()) {
        return None;
    }
    let assignments = slots
        .iter()
        .map(|&(id, offset, size)| (NodeId(id), BufferSlot { offset, size }))
        .collect::<HashMap<_, _>>();
    let plan = MemoryPlan {
        arena_size: 64,
        assignments,
        schedule: Vec::new(),
    };
    Some(Arena::from_plan(plan))
}

fn panics(f: impl FnOnce()) -> bool {
    catch_unwind(AssertUnwindSafe(f)).is_err()
}

/// The reporter's reproducer: a 2^44 byte offset on a 64-byte arena.
#[test]
fn write_from_f32_rejects_wild_offset() {
    let Some(mut a) = arena(&[]) else { return };
    let id = NodeId(0);
    a.offsets.insert(id, 1usize << 44);
    a.element_counts.insert(id, 4);
    a.dtypes.insert(id, DType::F32);
    assert!(panics(|| a.write_from_f32(id, &[1.0])));
}

#[test]
fn every_accessor_rejects_a_slot_past_the_buffer() {
    let Some(mut a) = arena(&[(1, 0, 64)]) else {
        return;
    };
    let bad = NodeId(0);
    let good = NodeId(1);
    // In range at the start, but the element count runs past the 64-byte end.
    a.offsets.insert(bad, 32);
    a.element_counts.insert(bad, 1 << 20);
    a.dtypes.insert(bad, DType::F32);

    assert!(panics(|| {
        a.slice(bad);
    }));
    assert!(panics(|| {
        a.read_as_f32(bad);
    }));
    assert!(panics(|| a.copy_node_f32(bad, bad)));
    assert!(panics(|| a.copy_node_f32_range(good, 0, bad, 100, 4)));
    let other = arena(&[(1, 0, 64)]).unwrap();
    assert!(panics(|| a.copy_node_bytes_from(bad, &other, good)));
    assert!(panics(|| {
        a.slice_mut(bad);
    }));
    assert!(panics(|| a.write_from_f32(bad, &[0.0; 64])));
    assert!(panics(|| a.write_bytes(bad, &[0u8; 256])));
    assert!(panics(|| a.write_bytes_at(bad, 64, &[0u8; 4])));
}

#[test]
fn misaligned_typed_offset_is_rejected() {
    let Some(mut a) = arena(&[]) else { return };
    let id = NodeId(0);
    a.offsets.insert(id, 1);
    a.element_counts.insert(id, 4);
    a.dtypes.insert(id, DType::F32);
    assert!(panics(|| {
        a.slice(id);
    }));
}

/// Planner-built slots keep working, including writes clamped to capacity.
#[test]
fn planned_slots_still_round_trip() {
    let Some(mut a) = arena(&[(0, 0, 32), (1, 32, 32)]) else {
        return;
    };
    let (x, y) = (NodeId(0), NodeId(1));
    let data: Vec<f32> = (0..8).map(|i| i as f32).collect();
    a.write_from_f32(x, &data);
    assert_eq!(a.read_as_f32(x), data);
    a.copy_node_f32(y, x);
    assert_eq!(a.slice(y), &data[..]);
    // Longer input than the slot: clamped, not overrun into the neighbour.
    a.write_from_f32(x, &[9.0; 100]);
    assert_eq!(a.read_as_f32(y), data);
    a.write_bytes_at(y, 4, &2.5f32.to_le_bytes());
    assert_eq!(a.read_as_f32(y)[1], 2.5);
}

/// Arena over `nodes` graph inputs laid out back to back, each slot sized
/// `bytes_per_elem` × its logical element count (2 = packed BF16/F16,
/// 4 = widened). The last slot ends exactly at the end of the buffer.
fn graph_arena(nodes: &[(usize, DType)], bytes_per_elem: usize) -> Option<(Arena, Vec<NodeId>)> {
    if rlx_ir::env::skip_unless_device("metal", true, rlx_metal::is_available()) {
        return None;
    }
    let mut g = Graph::new("arena_edges");
    let mut assignments = HashMap::new();
    let mut ids = Vec::new();
    let mut offset = 0;
    for (i, &(n, dt)) in nodes.iter().enumerate() {
        let id = g.input(format!("x{i}"), Shape::new(&[n], dt));
        let size = n * bytes_per_elem;
        assignments.insert(id, BufferSlot { offset, size });
        offset += size.next_multiple_of(16);
        ids.push(id);
    }
    let plan = MemoryPlan {
        arena_size: offset.max(64),
        assignments,
        schedule: Vec::new(),
    };
    Some((Arena::from_plan_with_graph(plan, Some(&g)), ids))
}

/// A widened BF16 slot (4 B/elem) has `element_counts` = 2× its lanes. The
/// read used to take that many f32 lanes — past the slot, and past the
/// buffer when the slot is last. It now stops at the slot.
#[test]
fn widened_bf16_read_stays_inside_its_slot() {
    let Some((a, ids)) = graph_arena(&[(16, DType::BF16)], 4) else {
        return;
    };
    assert_eq!(a.bytes_per_elem(ids[0]), 4);
    assert_eq!(a.read_as_f32(ids[0]).len(), 16);
}

/// Every dtype reads back what `write_from_f32` wrote, at its native width:
/// integers numerically (as the CPU backend does), not their bits taken as
/// f32. F64/C64/C128 are f32 lanes and covered by `f64_reads_both_lanes`.
#[test]
fn every_dtype_round_trips_through_write_and_read() {
    for (dt, width) in [
        (DType::F32, 4),
        (DType::F16, 2),
        (DType::BF16, 2),
        (DType::I64, 8),
        (DType::I32, 4),
        (DType::U32, 4),
        (DType::I16, 2),
        (DType::I8, 1),
        (DType::U8, 1),
        (DType::Bool, 1),
    ] {
        let Some((mut a, ids)) = graph_arena(&[(16, dt)], width) else {
            return;
        };
        let data: Vec<f32> = match dt {
            DType::Bool => (0..16).map(|i| (i % 2) as f32).collect(),
            DType::F32 | DType::F16 | DType::BF16 => {
                (0..16).map(|i| i as f32 * 0.5 - 4.0).collect()
            }
            DType::I64 | DType::I32 | DType::I16 | DType::I8 => {
                (0..16).map(|i| i as f32 - 8.0).collect()
            }
            _ => (0..16).map(|i| i as f32 * 3.0).collect(),
        };
        a.write_from_f32(ids[0], &data);
        assert_eq!(a.read_as_f32(ids[0]), data, "{dt:?}");
    }
}

/// F64 is fed as 2 f32 lanes per element (`output_slots` sizes it the same
/// way); the read used to return only the first half.
#[test]
fn f64_reads_both_lanes() {
    let Some((mut a, ids)) = graph_arena(&[(4, DType::F64)], 8) else {
        return;
    };
    let lanes: Vec<f32> = (0..8).map(|i| i as f32).collect();
    a.write_from_f32(ids[0], &lanes);
    assert_eq!(a.read_as_f32(ids[0]), lanes);
}

/// The prefix copy is sized by dtype: an F16 copy used to move 4 B/elem —
/// twice the slot — clobbering the slot after `dst`.
#[test]
fn f16_prefix_copy_does_not_overrun() {
    let Some((mut a, ids)) = graph_arena(&[(8, DType::F16), (8, DType::F16), (8, DType::F16)], 2)
    else {
        return;
    };
    let (src, dst, after) = (ids[0], ids[1], ids[2]);
    let s: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let tail = vec![7.0f32; 8];
    a.write_from_f32(src, &s);
    a.write_from_f32(after, &tail);
    // Slots are 16 B apart, so a 4 B/elem copy into `dst` reaches `after`.
    a.copy_node_f32(dst, src);
    assert_eq!(a.read_as_f32(dst), s);
    assert_eq!(a.read_as_f32(after), tail);
}
