// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::table::*;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{Activation, BinaryOp};
use rlx_ir::{DType, Dim, Graph, NodeId, Op, Shape};

/// What [`insert`] added.
pub struct Inserted {
    /// `[batch, vocab]`: forced where the circuit fires, else the input logits.
    pub logits: NodeId,
    /// `[batch, 1]`, 1 where the circuit fires.
    pub fire: NodeId,
    /// Parameters to set on the compiled graph.
    pub params: Vec<(String, Vec<f32>)>,
}

/// Logit of every token but the forced one, whose logit is 0. Fits f16.
const SUPPRESSED: f32 = -1.0e4;

/// Append the circuit to `g`. `ids` is `[batch, spec.window()]` (see
/// [`TokenTable::window`]) and `logits` is `[batch, vocab]`. Existing nodes and
/// outputs are left as they are; the caller decides where the new logits go.
/// Parameter names start with `prefix`.
pub fn insert(
    g: &mut Graph,
    ids: NodeId,
    logits: NodeId,
    spec: &Spec,
    table: &TokenTable,
    prefix: &str,
) -> Result<Inserted, String> {
    let ids_shape = g.shape(ids).clone();
    let out_shape = g.shape(logits).clone();
    let w = spec.window();
    let [batch, Dim::Static(width)] = ids_shape.dims() else {
        return Err(format!("ids must be [batch, {w}], got {ids_shape}"));
    };
    let batch = *batch;
    if *width != w {
        return Err(format!("ids must be [batch, {w}], got {ids_shape}"));
    }
    if out_shape.dims() != [batch, Dim::Static(table.vocab)] {
        return Err(format!(
            "logits must be [{batch}, {}], got {out_shape}",
            table.vocab
        ));
    }
    let table_name = format!("{prefix}.tokens");
    let chunk_name = format!("{prefix}.chunks");
    let all_name = format!("{prefix}.all_ids");
    let tokens = g.param(
        &table_name,
        Shape::new(&[table.vocab + 1, FEATURES], DType::F32),
    );
    let chunks = g.param(&chunk_name, Shape::new(&[MAX_CHUNK * 1000, 1], DType::F32));
    let all = g.param(&all_name, Shape::new(&[1, table.vocab], DType::F32));

    let mut c = Builder { g };
    let feats = c.g.gather_(tokens, ids, 0); // [b, w, F]
    let ids = c.g.cast(ids, DType::F32);

    // ── Lex ─────────────────────────────────────────────────
    let trail = c.feature(feats, F_TRAIL, w);
    let lead = c.feature(feats, F_LEAD, w);
    let prev_trail = c.linear(trail, w, w, |i, o| i + 1 == o);
    let spaced = c.or(lead, prev_trail);
    let equals = c.feature(feats, F_EQUALS, w);
    // `=` signs at or after each position, and strictly after it.
    let from = c.linear(equals, w, w, |i, o| i >= o);
    let past = c.linear(equals, w, w, |i, o| i > o);
    let before = c.gt(past, 0.5);
    let after = c.lt(from, 0.5);
    let has_equals = c.total(equals, w);
    let has_equals = c.gt(has_equals, 0.5);
    let after = c.mul(after, has_equals);
    let equals_after = c.eq(past, 0.0);
    let last_equals = c.mul(equals, equals_after);
    let equals_spaced = c.dot(last_equals, spaced, w);

    let space = c.feature(feats, F_SPACE, w);
    let unspaced = c.not(spaced);
    let skipped = c.mul(space, unspaced);
    let kept = c.not(skipped);
    let kept = c.mul(kept, before);

    // ── Pack expression tokens, nearest first ───────────────
    let r = spec.expr_tokens();
    let rank = c.linear(kept, w, w, |i, o| i >= o);
    let pick = c.select(rank, kept, w, r); // [b, r, w]
    let spaced_col = c.reshape(spaced, &[w, 1]);
    let feats = c.g.concat_(vec![feats, spaced_col], 2);
    let packed = c.g.mm(pick, feats); // [b, r, F + 1]
    let spaced = c.feature(packed, FEATURES, r);
    let plus = c.feature(packed, F_PLUS, r);
    let minus = c.feature(packed, F_MINUS, r);
    let times = c.feature(packed, F_TIMES, r);
    let word = c.feature(packed, F_WORD, r);
    let absent = c.feature(packed, F_ABSENT, r);
    let equals = c.feature(packed, F_EQUALS, r);
    let starts = c.or(absent, equals);
    let operator = c.or(plus, minus);
    let operator = c.or(operator, times);
    let joint = c.feature(packed, F_JOINT, r);
    let plain = c.not(joint);
    let lone_minus = c.mul(minus, plain);
    // A line break starts an expression unless the line before it goes on.
    let line = c.feature(packed, F_LINE, r);
    let number = c.feature(packed, F_DIGITS, r);
    let ended = c.or(starts, word);
    let ended = c.or(ended, line);
    let ended = c.or(ended, number);
    let ended = c.linear(ended, r, r, |i, o| i == o + 1);
    let line = c.mul(line, ended);
    let word = c.or(word, line);

    // ── Parse ───────────────────────────────────────────────
    let zero = c.fill(1, 0.0);
    let b = c.operand(packed, spaced, zero, spec);
    let minus_at = c.at(lone_minus, b.end, r);
    let next = c.shift(b.end, 1.0);
    let op_next = c.at(operator, next, r);
    let separate = c.mul(minus_at, op_next);
    let op_at = c.add(b.end, separate);
    let joint_at = c.at(joint, op_at, r);
    let twice = c.mul(separate, joint_at);
    let once = c.not(twice);
    let negative_b = c.or(separate, joint_at);
    let valid_op = c.at(operator, op_at, r);
    let is_times = c.at(times, op_at, r);
    let is_minus = c.at(minus, op_at, r);
    let a_from = c.shift(op_at, 1.0);
    let a = c.operand(packed, spaced, a_from, spec);

    // A unary minus touches its number.
    let gap = c.mul(negative_b, b.left_spaced);
    let sign_touches = c.not(gap);

    let negative_a = c.at(lone_minus, a.end, r);
    let prev = c.shift(a.end, 1.0);
    let start_here = c.at(starts, a.end, r);
    let word_here = c.at(word, a.end, r);
    let word_here = c.mul(word_here, a.left_spaced);
    let plain_start = c.or(start_here, word_here);
    let start_prev = c.at(starts, prev, r);
    let word_prev = c.at(word, prev, r);
    let allowed_prev = c.or(start_prev, word_prev);
    let minus_spaced = c.at(spaced, a.end, r);
    let equals_prev = c.at(equals, prev, r);
    let minus_free = c.or(minus_spaced, equals_prev);
    let touching = c.not(a.left_spaced);
    let signed_start = c.mul(allowed_prev, minus_free);
    let signed_start = c.mul(signed_start, touching);
    let signed_start = c.mul(signed_start, negative_a);
    let not_signed = c.not(negative_a);
    let plain_start = c.mul(plain_start, not_signed);
    let start = c.add(signed_start, plain_start);

    let mut valid = has_equals;
    for v in [a.valid, b.valid, valid_op, once, sign_touches, start] {
        valid = c.mul(valid, v);
    }

    // ── Compute signed digit columns ────────────────────────
    let d = spec.digits;
    let l = spec.result_digits();
    let sign = |c: &mut Builder, negative: NodeId| {
        let t = c.scale(negative, -2.0);
        c.shift(t, 1.0)
    };
    let sign_a = sign(&mut c, negative_a);
    let sign_b = sign(&mut c, negative_b);
    let flip = sign(&mut c, is_minus);
    let sign_b_sum = c.mul(sign_b, flip);
    let sa = c.mul(a.digits, sign_a);
    let sb = c.mul(b.digits, sign_b_sum);
    let sum = c.add(sa, sb);
    let sum = c.linear(sum, d, l, |i, o| i == o);
    let col_a = c.reshape(a.digits, &[d, 1]);
    let row_b = c.reshape(b.digits, &[1, d]);
    let outer = c.g.mm(col_a, row_b);
    let outer = c.reshape(outer, &[(d * d)]);
    let product = c.linear(outer, d * d, l, |i, o| i / d + i % d == o);
    let sign_product = c.mul(sign_a, sign_b);
    let product = c.mul(product, sign_product);
    let product = c.mul(product, is_times);
    let not_times = c.not(is_times);
    let sum = c.mul(sum, not_times);
    let cols = c.add(product, sum);

    // The top non-zero column decides the sign.
    let up = c.gt(cols, 0.5);
    let down = c.lt(cols, -0.5);
    let signs = c.sub(up, down);
    let order = c.weighted(signs, l, 1, |i, _| (1u32 << i) as f32);
    let negative = c.lt(order, -0.5);
    let orient = sign(&mut c, negative);
    let mut x = c.mul(cols, orient);
    // Each round moves every carry one column; large columns need a few more.
    for _ in 0..l + 3 {
        // Off every integer by 1/20, so the inexact 0.1 cannot cross one.
        let t = c.shift(x, 0.5);
        let t = c.scale(t, 0.1);
        let carry = c.floor(t);
        let moved = c.weighted(carry, l, l, |i, o| {
            if o == i {
                -10.0
            } else if o == i + 1 {
                1.0
            } else {
                0.0
            }
        });
        x = c.add(x, moved);
    }

    // ── Build the answer's token sequence ───────────────────
    let nonzero = c.gt(x, 0.5);
    let at_or_above = c.linear(nonzero, l, l, |i, o| i >= o);
    let at_or_above = c.gt(at_or_above, 0.5);
    let count = c.total(at_or_above, l);
    let one = c.fill(1, 1.0);
    let count = c.max(count, one);
    let m = table.chunk;
    let groups = l.div_ceil(m);
    let offsets: Vec<f32> = (0..groups).map(|j| (m * j) as f32).collect();
    let offsets = c.konst(&[1, groups], &offsets);
    let len = c.sub(count, offsets);
    let no_digits = c.fill(groups, 0.0);
    let full = c.fill(groups, m as f32);
    let len = c.max(len, no_digits);
    let len = c.min(len, full);
    let used = c.gt(len, 0.5);
    let group_count = c.total(used, groups);
    let value = match spec.grouping {
        Grouping::Right => c.weighted(x, l, groups, |i, o| {
            if i / m == o {
                10f32.powi((i % m) as i32)
            } else {
                0.0
            }
        }),
        Grouping::Left => {
            // Most significant digit first, then drop the missing places.
            let idx: Vec<f32> = (0..l).map(|i| (i + 1) as f32).collect();
            let idx = c.konst(&[1, l], &idx);
            let place = c.sub(count, idx);
            let pick = c.one_hot(place, l, l);
            let col = c.reshape(x, &[l, 1]);
            let left = c.g.mm(pick, col);
            let left = c.reshape(left, &[l]);
            let padded = c.weighted(left, l, groups, |i, o| {
                if i / m == o {
                    10f32.powi((m - 1 - i % m) as i32)
                } else {
                    0.0
                }
            });
            let mut value = c.fill(groups, 0.0);
            for n in 1..=m {
                let here = c.eq(len, n as f32);
                let v = c.scale(padded, 0.1f32.powi((m - n) as i32));
                let v = c.shift(v, 0.5 / 10f32.powi(m as i32));
                let v = c.floor(v);
                let v = c.mul(v, here);
                value = c.add(value, v);
            }
            value
        }
    };
    let row = c.shift(len, -1.0);
    let row = c.scale(row, 1000.0);
    let row = c.add(row, value);
    let row = c.mul(row, used);
    let chunk_ids = c.g.gather_(chunks, row, 0);
    let chunk_ids = c.reshape(chunk_ids, &[groups]);
    let chunk_ids = c.mul(chunk_ids, used);

    // Tokens written after `=`, in order.
    let k = spec.answer_tokens();
    let order = c.linear(after, w, w, |i, o| i <= o);
    let pick = c.select(order, after, w, k);
    let col = c.reshape(ids, &[w, 1]);
    let written = c.g.mm(pick, col);
    let written = c.reshape(written, &[k]);
    let written_count = c.total(after, w);

    let none = c.lt(written_count, 0.5);
    let some = c.not(none);
    let first = c.column(written, 0);
    let wrote_space = c.eq(first, table.space as f32);
    let wrote_space = c.mul(wrote_space, some);
    let inherit = c.mul(none, equals_spaced);
    let mut spaced = c.or(wrote_space, inherit);
    let joint = if let Some(id) = table.space_minus {
        let wrote_joint = c.eq(first, id as f32);
        let wrote_joint = c.mul(wrote_joint, some);
        spaced = c.or(spaced, wrote_joint);
        let t = c.not(wrote_space);
        let t = c.mul(t, spaced);
        c.mul(t, negative)
    } else {
        c.fill(1, 0.0)
    };
    let separate = c.not(joint);
    let has_space = c.mul(spaced, separate);
    let has_minus = c.mul(negative, separate);
    let prefix_len = c.add(has_space, has_minus);
    let prefix_len = c.add(prefix_len, joint);

    // chunk j (or its mirror, right-aligned) sits at prefix + j.
    let idx: Vec<f32> = (0..groups).map(|j| j as f32).collect();
    let idx = c.konst(&[1, groups], &idx);
    let place = match spec.grouping {
        Grouping::Left => c.add(prefix_len, idx),
        Grouping::Right => {
            let t = c.add(prefix_len, group_count);
            let t = c.shift(t, -1.0);
            c.sub(t, idx)
        }
    };
    let hot = c.one_hot(place, groups, k);
    let row = c.reshape(chunk_ids, &[1, groups]);
    let seq = c.g.mm(row, hot);
    let mut seq = c.reshape(seq, &[k]);
    let mut place_token = |c: &mut Builder, on: NodeId, at: NodeId, id: u32| {
        let hot = c.one_hot(at, 1, k);
        let hot = c.reshape(hot, &[k]);
        let t = c.mul(hot, on);
        let t = c.scale(t, id as f32);
        seq = c.add(seq, t);
    };
    place_token(&mut c, has_space, zero, table.space);
    place_token(&mut c, has_minus, has_space, table.minus);
    if let Some(id) = table.space_minus {
        place_token(&mut c, joint, zero, id);
    }
    let seq_len = c.add(prefix_len, group_count);

    // ── Fire if what is written is a proper prefix ──────────
    let same = c.sub(seq, written);
    let same = c.eq(same, 0.0);
    let differs = c.not(same);
    let idx: Vec<f32> = (0..k).map(|j| j as f32).collect();
    let idx = c.konst(&[1, k], &idx);
    let is_written = c.less(idx, written_count);
    let wrong = c.dot(differs, is_written, k);
    let matches = c.lt(wrong, 0.5);
    let unfinished = c.less(written_count, seq_len);
    let agrees = c.mul(valid, matches);
    let fire = c.mul(agrees, unfinished);
    let next = c.at(seq, written_count, k);

    // ── Choose ──────────────────────────────────────────────
    let distance = c.sub(all, next);
    let hit = c.eq(distance, 0.0);
    let hit = c.mul(hit, fire);
    let forced = c.shift(hit, -1.0);
    let forced = c.scale(forced, -SUPPRESSED);
    let forced = if out_shape.dtype() == DType::F32 {
        forced
    } else {
        c.g.cast(forced, out_shape.dtype())
    };
    let wide = c.scale(all, 0.0);
    let mut params = vec![
        (table_name, table.features.clone()),
        (chunk_name, table.chunk_ids.clone()),
        (all_name, (0..table.vocab).map(|i| i as f32).collect()),
    ];
    let mut cond = c.add(wide, fire);
    if spec.closing || spec.whole {
        let name = format!("{prefix}.digits");
        let digits = c.g.param(&name, Shape::new(&[1, table.vocab], DType::F32));
        let left = c.sub(seq_len, written_count);
        let complete = c.eq(left, 0.0);
        let mut close = if spec.closing {
            c.mul(agrees, complete)
        } else {
            c.fill(1, 0.0)
        };
        if spec.whole {
            // One token too many, a point: the one place they differ.
            let over = c.eq(left, -1.0);
            let held = c.lt(written_count, k as f32 + 0.5);
            let one_wrong = c.eq(wrong, 1.0);
            let last = c.at(written, seq_len, k);
            let mut point = c.fill(1, 0.0);
            for id in table.points.into_iter().flatten() {
                let is = c.eq(last, id as f32);
                point = c.or(point, is);
            }
            let mut pointed = valid;
            for v in [over, held, one_wrong, point] {
                pointed = c.mul(pointed, v);
            }
            close = c.or(close, pointed);
        }
        let closed = c.mul(digits, close);
        cond = c.add(cond, closed);
        params.push((name, table.digit_mask()));
    }
    let half = c.konst(&[1, 1], &[0.5]);
    let cond = c.g.lt(half, cond);
    let logits =
        c.g.add_node(Op::Where, vec![cond, forced, logits], out_shape);

    Ok(Inserted {
        logits,
        fire,
        params,
    })
}

struct Operand {
    /// `[b, digits]`, least significant first.
    digits: NodeId,
    /// Rank of the token left of the run.
    end: NodeId,
    /// Whether whitespace precedes the run's leftmost token.
    left_spaced: NodeId,
    valid: NodeId,
}

/// f32 helpers over `[batch, n]` tensors. Truth values are 0 and 1.
struct Builder<'a> {
    g: &'a mut Graph,
}

impl Builder<'_> {
    fn konst(&mut self, dims: &[usize], data: &[f32]) -> NodeId {
        let data = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.g
            .add_node(Op::Constant { data }, vec![], Shape::new(dims, DType::F32))
    }
    /// `[1, n]`, broadcast over the batch.
    fn fill(&mut self, n: usize, v: f32) -> NodeId {
        self.konst(&[1, n], &vec![v; n])
    }
    /// `x` with its leading (batch) dim kept and the others `dims`.
    fn reshape(&mut self, x: NodeId, dims: &[usize]) -> NodeId {
        let s = self.g.shape(x);
        let (batch, dtype) = (s.dim(0), s.dtype());
        let rest = dims.iter().map(|&d| Dim::Static(d));
        let out: Vec<Dim> = std::iter::once(batch).chain(rest).collect();
        let target = out
            .iter()
            .map(|d| match d {
                Dim::Static(n) => *n as i64,
                Dim::Dynamic(_) => -1,
            })
            .collect();
        self.g.reshape(x, target, Shape::from_dims(&out, dtype))
    }
    fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.g.add(a, b)
    }
    fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.g.sub(a, b)
    }
    fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.g.mul(a, b)
    }
    fn pairwise(&mut self, op: BinaryOp, a: NodeId, b: NodeId) -> NodeId {
        let s = rlx_ir::shape::broadcast(self.g.shape(a), self.g.shape(b)).expect("broadcast");
        self.g.binary(op, a, b, s)
    }
    fn max(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.pairwise(BinaryOp::Max, a, b)
    }
    fn min(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.pairwise(BinaryOp::Min, a, b)
    }
    fn floor(&mut self, a: NodeId) -> NodeId {
        let s = self.g.shape(a).clone();
        self.g.activation(Activation::Floor, a, s)
    }
    fn shift(&mut self, a: NodeId, v: f32) -> NodeId {
        let k = self.konst(&[1, 1], &[v]);
        self.g.add(a, k)
    }
    fn scale(&mut self, a: NodeId, v: f32) -> NodeId {
        let k = self.konst(&[1, 1], &[v]);
        self.g.mul(a, k)
    }
    fn not(&mut self, a: NodeId) -> NodeId {
        let k = self.konst(&[1, 1], &[1.0]);
        self.g.sub(k, a)
    }
    fn or(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.max(a, b)
    }
    /// `a < b` with broadcasting, as `a - b < 0`: not every backend broadcasts
    /// `Compare` beyond a scalar operand.
    fn less(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let d = self.g.sub(a, b);
        let rank = self.g.shape(d).rank();
        let zero = self.konst(&vec![1; rank], &[0.0]);
        let t = self.g.lt(d, zero);
        self.g.cast(t, DType::F32)
    }
    fn lt(&mut self, a: NodeId, v: f32) -> NodeId {
        let k = self.konst(&[1, 1], &[v]);
        self.less(a, k)
    }
    fn gt(&mut self, a: NodeId, v: f32) -> NodeId {
        let k = self.konst(&[1, 1], &[v]);
        self.less(k, a)
    }
    /// Equality of integers: |a - v| < 1/2.
    fn eq(&mut self, a: NodeId, v: f32) -> NodeId {
        let d = self.shift(a, -v);
        let d = self.g.abs(d);
        self.lt(d, 0.5)
    }
    fn weighted(
        &mut self,
        x: NodeId,
        n: usize,
        m: usize,
        f: impl Fn(usize, usize) -> f32,
    ) -> NodeId {
        let data: Vec<f32> = (0..n * m).map(|i| f(i / m, i % m)).collect();
        let k = self.konst(&[n, m], &data);
        self.g.mm(x, k)
    }
    /// `out[o]` = sum of `x[i]` over the `i` that `f(i, o)` selects.
    fn linear(
        &mut self,
        x: NodeId,
        n: usize,
        m: usize,
        f: impl Fn(usize, usize) -> bool,
    ) -> NodeId {
        self.weighted(x, n, m, |i, o| f32::from(u8::from(f(i, o))))
    }
    fn total(&mut self, x: NodeId, n: usize) -> NodeId {
        self.linear(x, n, 1, |_, _| true)
    }
    fn dot(&mut self, a: NodeId, b: NodeId, n: usize) -> NodeId {
        let t = self.mul(a, b);
        self.total(t, n)
    }
    fn feature(&mut self, x: NodeId, f: usize, n: usize) -> NodeId {
        let t = self.g.narrow_(x, 2, f, 1);
        self.reshape(t, &[n])
    }
    fn column(&mut self, x: NodeId, i: usize) -> NodeId {
        self.g.narrow_(x, 1, i, 1)
    }
    /// `[b, n]` integers to `[b, n, m]` indicators of their value.
    fn one_hot(&mut self, x: NodeId, n: usize, m: usize) -> NodeId {
        let x = self.reshape(x, &[n, 1]);
        let idx: Vec<f32> = (0..m).map(|i| i as f32).collect();
        let idx = self.konst(&[1, 1, m], &idx);
        let d = self.g.sub(x, idx);
        let d = self.g.abs(d);
        let half = self.konst(&[1, 1, 1], &[0.5]);
        let t = self.g.lt(d, half);
        self.g.cast(t, DType::F32)
    }
    /// `[b, m, n]` matrix moving the token of rank `j + 1` to row `j`.
    fn select(&mut self, rank: NodeId, on: NodeId, n: usize, m: usize) -> NodeId {
        let rank = self.shift(rank, -1.0);
        let rank = self.reshape(rank, &[1, n]);
        let idx: Vec<f32> = (0..m).map(|i| i as f32).collect();
        let idx = self.konst(&[1, m, 1], &idx);
        let d = self.g.sub(rank, idx);
        let d = self.g.abs(d);
        let half = self.konst(&[1, 1, 1], &[0.5]);
        let t = self.g.lt(d, half);
        let t = self.g.cast(t, DType::F32);
        let on = self.reshape(on, &[1, n]);
        self.g.mul(t, on)
    }
    /// `x[index]` per batch row, 0 outside.
    fn at(&mut self, x: NodeId, index: NodeId, n: usize) -> NodeId {
        let hot = self.one_hot(index, 1, n);
        let hot = self.reshape(hot, &[n]);
        self.dot(x, hot, n)
    }

    /// The digit run that starts at rank `from`.
    fn operand(&mut self, packed: NodeId, spaced: NodeId, from: NodeId, spec: &Spec) -> Operand {
        let (r, d) = (spec.expr_tokens(), spec.digits);
        let is_digits = self.feature(packed, F_DIGITS, r);
        let idx: Vec<f32> = (0..r).map(|i| i as f32 + 0.5).collect();
        let idx = self.konst(&[1, r], &idx);
        let inside = self.less(from, idx);
        let other = self.not(is_digits);
        let other = self.mul(other, inside);
        let stops = self.linear(other, r, r, |i, o| i <= o);
        let open = self.lt(stops, 0.5);
        let run = self.mul(open, inside);
        let length = self.total(run, r);
        let end = self.add(from, length);
        let last = self.shift(end, -1.0);
        let left_spaced = self.at(spaced, last, r);
        // Whitespace inside the run: at any token but the leftmost.
        let gaps = self.dot(run, spaced, r);
        let gaps = self.sub(gaps, left_spaced);
        let joined = self.lt(gaps, 0.5);

        let counts = self.feature(packed, F_COUNT, r);
        let counts = self.mul(counts, run);
        let count = self.total(counts, r);
        let offset = self.linear(counts, r, r, |i, o| i < o);
        let mut digits = None;
        for c in 0..MAX_CHUNK {
            let value = self.feature(packed, F_VALUE + c, r);
            let value = self.mul(value, run);
            let place = self.shift(offset, c as f32);
            let hot = self.one_hot(place, r, d);
            let value = self.reshape(value, &[1, r]);
            let t = self.g.mm(value, hot);
            let t = self.reshape(t, &[d]);
            digits = Some(match digits {
                None => t,
                Some(s) => self.add(s, t),
            });
        }
        let digits = digits.expect("MAX_CHUNK > 0");
        let some = self.gt(count, 0.5);
        let fits = self.lt(count, d as f32 + 0.5);
        let top = self.shift(count, -1.0);
        let top = self.at(digits, top, d);
        let top = self.gt(top, 0.5);
        let single = self.eq(count, 1.0);
        let no_zero = self.or(top, single);
        let valid = self.mul(some, fits);
        let valid = self.mul(valid, joined);
        let valid = self.mul(valid, no_zero);
        Operand {
            digits,
            end,
            left_spaced,
            valid,
        }
    }
}
