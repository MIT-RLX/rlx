// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The host reference against i64 arithmetic, and the lowering against the
//! host reference on every available backend.

use rlx_circuit::{Decision, Grouping, Spec, TokenTable, decide, insert, next_token};
use rlx_ir::{DType, Graph, Shape};
use rlx_runtime::{Device, Session};

const TEXT: &[&str] = &[
    " ", "-", "+", "*", "=", " -", " +", " *", " =", "/", " /", "$", "(", " (", ")", ".", ",", ":",
    "\n", "x", " x", " is", "The", "--", "==", " 7", "×", "%", "**", "  ", "\\", "times", " times",
    "cdot", " of", " :", "\n\n", "+-", "*-", " --", " +-", " *-",
];

struct Vocab {
    strings: Vec<Option<String>>,
    table: TokenTable,
}

impl Vocab {
    fn new(chunk: usize) -> Self {
        let mut digits: Vec<Option<String>> = Vec::new();
        for len in 1..=chunk {
            digits.extend((0..10usize.pow(len as u32)).map(|v| Some(format!("{v:0len$}"))));
        }
        let mut strings: Vec<Option<String>> = vec![None];
        strings.extend(TEXT.iter().map(|s| Some((*s).to_string())));
        // Id 0 a digit in one vocabulary, a special token in the others.
        if chunk == 1 {
            digits.append(&mut strings);
            strings = digits;
        } else {
            strings.append(&mut digits);
        }
        let table = TokenTable::from_strings(&strings).unwrap();
        assert_eq!(table.chunk(), chunk);
        Self { strings, table }
    }
    fn id(&self, s: &str) -> u32 {
        self.strings
            .iter()
            .position(|t| t.as_deref() == Some(s))
            .unwrap_or_else(|| panic!("no token {s:?}")) as u32
    }
    /// Greedy longest match; digit runs are cut per `grouping`.
    fn encode(&self, text: &str, grouping: Grouping) -> Vec<u32> {
        let (mut out, mut rest) = (Vec::new(), text);
        while !rest.is_empty() {
            let run = rest.bytes().take_while(u8::is_ascii_digit).count();
            let m = self.table.chunk();
            let len = if run > 0 {
                match grouping {
                    Grouping::Right => (run - 1) % m + 1,
                    Grouping::Left => run.min(m),
                }
            } else {
                (1..=rest.len())
                    .rev()
                    .find(|&n| {
                        rest.is_char_boundary(n)
                            && TEXT.contains(&&rest[..n])
                            && !rest[..n].ends_with(|c: char| c.is_ascii_digit())
                    })
                    .unwrap_or_else(|| panic!("cannot encode {rest:?}"))
            };
            out.push(self.id(&rest[..len]));
            rest = &rest[len..];
        }
        out
    }
    /// Run the reference to completion: the forced text and each step's ids.
    fn solve(&self, spec: &Spec, text: &str) -> (String, Vec<Vec<u32>>) {
        let mut ids = self.encode(text, spec.grouping);
        let (mut out, mut steps) = (String::new(), vec![ids.clone()]);
        while let Some(t) = next_token(spec, &self.table, &ids) {
            out += self.strings[t as usize].as_deref().unwrap();
            ids.push(t);
            steps.push(ids.clone());
            assert!(steps.len() < 40, "no end: {text:?} {out:?}");
        }
        (out, steps)
    }
}

/// Deterministic operands (splitmix64).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn operand(&mut self) -> i64 {
        let digits = 1 + self.next() % 6;
        let v = (self.next() % 10u64.pow(digits as u32)) as i64;
        if self.next().is_multiple_of(2) { v } else { -v }
    }
}

fn exact(a: i64, op: char, b: i64) -> i64 {
    match op {
        '+' => a + b,
        '-' => a - b,
        _ => a * b,
    }
}

const ABSTAIN: &[&str] = &[
    "1 + 2 + 3 =",
    "1+2+3=",
    "8 / 2 + 3 =",
    "(1 + 2 =",
    "$5 + 3 =",
    "1.5 + 2 =",
    "2 + 1.5 =",
    "1,000 + 5 =",
    "x - 5 + 3 =",
    "x-5+3=",
    "x5 + 3 =",
    "x 5 + 3 =",
    "4 *\n125 - 2 =",
    "4 times\n125 - 2 =",
    "4 /\n125 - 2 =",
    "x\n5 + 3 =",
    "4 \\\n125 - 2 =",
    "4 +\n-125 - 2 =",
    "5 +- 3 =",
    "5 -- 3 =",
    "5 - --3 =",
    "5 +--3 =",
    "--5 + 3 =",
    "x: --5 + 3 =",
    "x: +-5 + 3 =",
    "4 * 5--3 =",
    "The 5 + 3 =",
    "4 \\times 125 - 2 =",
    "4 times 125 - 2 =",
    "4 \\times\\, 125 - 2 =",
    "4 \\cdot 125 - 2 =",
    "x of 10 + 4 =",
    "4 : 5 + 3 =",
    "5 + 3",
    "5 + 3 = 8 is",
    "007 + 1 =",
    "1 + 01 =",
    "1234567 + 1 =",
    "1 + 1234567 =",
    "5 % 3 =",
    "2 ** 3 =",
    "5 == 3 =",
    "= 5",
    "5 =",
    "+ 5 =",
    "5 + =",
    "5 + 3 = 9",
    "5 + 3 = 80",
    "999999 + 1 = 2",
    "999999 + 1 =2",
    "7 - 9 = 2",
    "7-9=2",
    "999999 * 999999 = -",
    "999999 * 999999 = 998",
    "5  + 3 =",
    "12 3 + 4 =",
    "5 + - 3 =",
    "5 + 3 =  ",
    "",
    "The x is",
    "- 5 + 3 =",
    "2 * 3 + 4 =",
    "5 + 3 \n=",
    "$ 5 + 3 =",
];

const FIRE: &[(&str, &str)] = &[
    ("5 + 3 =", " 8"),
    ("5+3=", "8"),
    ("5 + 3 = ", "8"),
    ("5 + 3 =8", ""),
    ("The x is 12 * 12 =", " 144"),
    ("x:\n7 - 9 =", " -2"),
    ("7 - 9 = ", "-2"),
    ("7-9=", "-2"),
    ("7 -9 =", " -2"),
    ("-7+-9=", "-16"),
    ("x: -7 * -9 =", " 63"),
    ("5 - -3 =", " 8"),
    ("0 * -5 =", " 0"),
    ("-5 + 5 =", " 0"),
    ("x = 5 + 3 =", " 8"),
    ("x=5+3=", "8"),
    ("5 + 3 = 8 - 2 =", " 6"),
    ("999999 * 999999 =", " 999998000001"),
    ("999999 + 1 =", " 1000000"),
    ("-999999 * 999999 =", " -999998000001"),
    ("1000 - 1 =", " 999"),
    ("100000 * 100000 =", " 10000000000"),
    ("3×4=", "12"),
    ("5--3=", "8"),
    ("5+-3=", "2"),
    ("5*-3=", "-15"),
    ("5 --3 =", " 8"),
    ("-5--3=", "-2"),
    ("x:\n5 + 3 =", " 8"),
    ("5 + 3 = 8\n7 - 2 =", " 5"),
    ("x\n\n7 - 2 =", " 5"),
    ("5\n\n-7 - 2 =", " -9"),
    ("12\n-7 - 2 =", " -9"),
    ("\n7 - 2 =", " 5"),
];

#[test]
fn reference_is_exact_and_abstains() {
    for chunk in [1, 2, 3] {
        for grouping in [Grouping::Right, Grouping::Left] {
            let v = Vocab::new(chunk);
            let spec = Spec::new(6, grouping).unwrap();
            for (text, want) in FIRE {
                assert_eq!(v.solve(&spec, text).0, *want, "{text:?} chunk {chunk}");
            }
            for text in ABSTAIN {
                assert_eq!(v.solve(&spec, text).0, "", "{text:?} chunk {chunk}");
            }
            for a in -99..=99i64 {
                for b in -99..=99i64 {
                    for op in ['+', '-', '*'] {
                        let want = format!(" {}", exact(a, op, b));
                        let text = format!("{a} {op} {b} =");
                        assert_eq!(v.solve(&spec, &text).0, want, "{text:?}");
                    }
                }
            }
            let mut rng = Rng(7);
            for _ in 0..2000 {
                let (a, b) = (rng.operand(), rng.operand());
                let op = ['+', '-', '*'][(rng.next() % 3) as usize];
                let text = format!("{a}{op}{b}=");
                let text = text
                    .replace("--", "- -")
                    .replace("+-", "+ -")
                    .replace("*-", "* -");
                let want = exact(a, op, b).to_string();
                assert_eq!(v.solve(&spec, &text).0, want, "{text:?}");
            }
        }
    }
}

fn devices() -> Vec<Device> {
    [
        Device::Cpu,
        Device::Metal,
        Device::Mlx,
        Device::Gpu,
        Device::Vulkan,
        Device::Cuda,
        Device::Rocm,
    ]
    .into_iter()
    .filter(|&d| rlx_runtime::is_available(d))
    .collect()
}

#[test]
fn lowering_matches_reference() {
    const BATCH: usize = 64;
    for device in devices() {
        for (chunk, grouping, closing, whole) in [
            (1, Grouping::Right, false, false),
            (3, Grouping::Right, false, false),
            (3, Grouping::Left, false, false),
            (1, Grouping::Right, true, false),
            (3, Grouping::Right, true, false),
            (1, Grouping::Right, true, true),
            (3, Grouping::Left, true, true),
            (1, Grouping::Right, false, true),
        ] {
            let v = Vocab::new(chunk);
            let spec = Spec::new(6, grouping)
                .unwrap()
                .closing(closing)
                .whole(whole);
            let mut cases: Vec<Vec<u32>> = Vec::new();
            for text in ABSTAIN {
                cases.push(v.encode(text, grouping));
            }
            for (text, _) in FIRE {
                cases.extend(v.solve(&spec, text).1);
            }
            let mut rng = Rng(11);
            for _ in 0..120 {
                let (a, b) = (rng.operand(), rng.operand());
                let op = ['+', '-', '*'][(rng.next() % 3) as usize];
                cases.extend(v.solve(&spec, &format!("The x is {a} {op} {b} =")).1);
            }
            // Each answer, right or not quite, with a point after it.
            for i in 0..cases.len() {
                for point in [",", ".", " +"] {
                    let mut c = cases[i].clone();
                    c.push(v.id(point));
                    if i % 3 == 0 {
                        cases.push(c.clone());
                    }
                    c.push(v.id("5"));
                    if i % 7 == 0 {
                        cases.push(c);
                    }
                }
            }
            // Token soup: mostly abstains, in ways nobody listed.
            for _ in 0..600 {
                let n = 1 + rng.next() % 70;
                let pool = TEXT.len() as u64 + 11;
                cases.push((0..n).map(|_| (rng.next() % pool) as u32).collect());
            }
            while !cases.len().is_multiple_of(BATCH) {
                cases.push(vec![0]);
            }

            let (n, w) = (v.table.vocab(), spec.window());
            let mut g = Graph::new("circuit");
            let ids = g.input("ids", Shape::new(&[BATCH, w], DType::F32));
            let logits = g.input("logits", Shape::new(&[BATCH, n], DType::F32));
            let out = insert(&mut g, ids, logits, &spec, &v.table, "alu").unwrap();
            g.set_outputs(vec![out.logits, out.fire]);
            let mut compiled = Session::new(device).compile(g);
            for (name, data) in &out.params {
                compiled.set_param(name, data);
            }
            let model: Vec<f32> = (0..BATCH * n)
                .map(|i| (i as f32 * 0.37).sin() * 9.0)
                .collect();

            let (mut fired, mut idle, mut closed) = (0, 0, 0);
            for group in cases.chunks(BATCH) {
                let feed: Vec<f32> = group
                    .iter()
                    .flat_map(|c| v.table.window(&spec, c))
                    .map(|i| i as f32)
                    .collect();
                let got = compiled.run(&[("ids", &feed), ("logits", &model)]);
                for (i, case) in group.iter().enumerate() {
                    let want = decide(&spec, &v.table, case);
                    let row = &got[0][i * n..(i + 1) * n];
                    let text: String = case
                        .iter()
                        .map(|&t| v.strings[t as usize].as_deref().unwrap_or("<s>"))
                        .collect();
                    let at = format!("{device:?} chunk {chunk} {grouping:?} {text:?}");
                    let force = matches!(want, Decision::Force(_));
                    assert_eq!(got[1][i] > 0.5, force, "fire: {at}");
                    if let Decision::Force(t) = want {
                        fired += 1;
                        let best = (0..n).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
                        assert_eq!(best as u32, t, "{at}");
                    } else {
                        idle += 1;
                        closed += usize::from(want == Decision::Close);
                        let close = want == Decision::Close;
                        let same =
                            row.iter()
                                .zip(&model[i * n..])
                                .enumerate()
                                .all(|(t, (a, b))| {
                                    if close && v.table.is_digits(t as u32) {
                                        *a < -9.0e3
                                    } else {
                                        a.to_bits() == b.to_bits()
                                    }
                                });
                        assert!(same, "logits changed: {at}");
                    }
                }
            }
            println!(
                "{device:?} chunk {chunk} {grouping:?}: {fired} fired, {idle} not, {closed} closed"
            );
            assert!(fired > 400 && idle > 400);
            assert_eq!(closed > 20, closing || whole, "{closed} closed");
        }
    }
}

#[test]
fn a_whole_answer_takes_no_digits_after_a_point() {
    let v = Vocab::new(1);
    let spec = Spec::new(6, Grouping::Right).unwrap();
    let close = |spec: &Spec, text: &str| {
        decide(spec, &v.table, &v.encode(text, Grouping::Right)) == Decision::Close
    };
    let whole = spec.whole(true);
    for text in ["517-617=-100,", "3 + 5 = 8.", "999999*999999=999998000001,"] {
        assert!(close(&whole, text), "{text:?}");
        assert!(!close(&spec, text) && !close(&spec.closing(true), text));
    }
    // Not the answer, not a point, or more than the point: as it was.
    for text in ["3+5=9,", "3+5=8+", "3+5=8,5", "3+5=8", "3+5=,", "3/5=8,"] {
        assert!(!close(&whole, text), "{text:?}");
    }
    assert!(close(&whole.closing(true), "3+5=8"));
}
