// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Proportional tensor-parallel shards: the split covers every unit once,
//! follows the shares, gives every rank at least one unit, and is the same on
//! every rank once the shares are agreed.

use rlx_collectives::tp::{TpError, TpGroup, run_local_ranks};

#[test]
fn even_without_shares() {
    let parts = run_local_ranks(3, |tp: TpGroup| (tp.shard(96).unwrap(), tp.local(10)));
    assert_eq!(parts[0].0, 0..32);
    assert_eq!(parts[2].0, 64..96);
    assert!(matches!(parts[1].1, Err(TpError::Uneven { .. })));
}

#[test]
fn agreed_shares_split_proportionally() {
    // rank r measures speed r + 1: shares 1 : 2 : 3
    let parts = run_local_ranks(3, |tp: TpGroup| {
        let all = tp.agree_shares(f64::from(tp.rank() + 1)).unwrap();
        let heads = tp.shard(96).unwrap();
        let odd = tp.split(7).unwrap();
        tp.release();
        (all, heads, odd)
    });
    for (r, (all, _, odd)) in parts.iter().enumerate() {
        assert_eq!(all, &vec![1.0, 2.0, 3.0], "rank {r} shares");
        assert_eq!(odd, &parts[0].2, "rank {r} sees a different split");
        assert_eq!(odd.iter().map(|x| x.len()).sum::<usize>(), 7);
        assert!(odd.iter().all(|x| !x.is_empty()));
    }
    // 96 heads by 1:2:3
    let lens: Vec<usize> = parts.iter().map(|p| p.1.len()).collect();
    assert_eq!(lens, vec![16, 32, 48]);
    assert_eq!(parts[1].1.start, 16);
    assert_eq!(parts[2].1.end, 96);
}

#[test]
fn bad_shares_rejected() {
    run_local_ranks(2, |tp: TpGroup| {
        assert!(tp.set_shares(&[1.0]).is_err());
        assert!(tp.set_shares(&[1.0, 0.0]).is_err());
        tp.set_shares(&[1.0, 3.0]).unwrap();
        assert!(matches!(tp.split(1), Err(TpError::TooFewUnits { .. })));
        assert_eq!(tp.max_local(8).unwrap(), 6);
        // 1:3 over 2 units would leave rank 0 empty: it gets one anyway
        assert_eq!(tp.split(2).unwrap(), vec![0..1, 1..2]);
        tp.release();
    });
}

/// A bf16 wire halves the all-reduce bytes; the sum is the f32 one to bf16
/// precision on every rank, and identical across ranks.
#[test]
fn bf16_wire_all_reduce() {
    let outs = run_local_ranks(3, |tp: TpGroup| {
        tp.set_wire(rlx_ir::DType::BF16);
        let mine: Vec<f32> = (0..1000)
            .map(|i| (i as f32 * 0.37 + tp.rank() as f32).sin())
            .collect();
        let mut g = rlx_ir::Graph::new("ar");
        let x = g.input("x", rlx_ir::Shape::new(&[1000], rlx_ir::DType::F32));
        let y = rlx_collectives::all_reduce(&mut g, x, tp.group_id());
        g.set_outputs(vec![y]);
        let out = rlx_runtime::Session::new(rlx_runtime::Device::Cpu)
            .compile(g)
            .run(&[("x", mine.as_slice())])
            .remove(0);
        tp.release();
        out
    });
    let want: Vec<f32> = (0..1000)
        .map(|i| (0..3).map(|r| (i as f32 * 0.37 + r as f32).sin()).sum())
        .collect();
    for (r, o) in outs.iter().enumerate() {
        assert_eq!(o, &outs[0], "rank {r} differs from rank 0");
        let worst = o
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 0.04, "rank {r}: bf16 sum off by {worst}");
        assert!(worst > 0.0, "the wire did not change precision: still f32?");
    }
}

/// A rank that panics fails the group: the others, blocked in a collective,
/// get an error instead of waiting forever, and the panic names the rank.
#[test]
fn a_panicking_rank_fails_the_group() {
    let r = std::panic::catch_unwind(|| {
        run_local_ranks(3, |tp: TpGroup| {
            if tp.rank() == 1 {
                panic!("device not available");
            }
            let mut x = vec![1.0f32; 4];
            tp.all_reduce_host(&mut x).expect("peer failed");
        })
    });
    let msg = r.expect_err("the group should fail");
    let msg = msg.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(
        msg.contains("rank 1") && msg.contains("device not available"),
        "{msg}"
    );
}

/// Row collectives at uneven shares, and with no shares over rows that do
/// not divide by the group: each rank gets the sum of its rows, and gathering
/// those rows back gives every rank the whole sum.
#[test]
fn row_reduce_scatter_and_all_gather() {
    let (rows, width) = (7usize, 3usize);
    for shares in [Some(vec![1.0, 2.0, 3.0]), None] {
        let outs = run_local_ranks(3, move |tp| {
            if let Some(s) = &shares {
                tp.set_shares(s).unwrap();
            }
            let r = tp.rank() as f32;
            let full: Vec<f32> = (0..rows * width).map(|i| i as f32 + 100.0 * r).collect();
            let mine = tp.reduce_scatter_rows_host(&full, width).unwrap();
            let back = tp.all_gather_rows_host(&mine, rows, width).unwrap();
            (tp.rows(rows).unwrap(), mine, back)
        });
        let sum: Vec<f32> = (0..rows * width).map(|i| 3.0 * i as f32 + 300.0).collect();
        for (rows_of, mine, back) in outs {
            assert!(!rows_of.is_empty());
            assert_eq!(
                mine,
                sum[rows_of.start * width..rows_of.end * width].to_vec()
            );
            assert_eq!(back, sum);
        }
    }
}
