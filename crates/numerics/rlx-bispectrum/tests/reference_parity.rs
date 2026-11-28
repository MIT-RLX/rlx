// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host f64 evaluation vs the `bispectrum` PyTorch library (float64), every
//! ported module, same coefficient order.

mod common;

#[test]
fn host_eval_matches_pytorch_reference() {
    let cases = common::reference_cases();
    assert_eq!(cases.len(), 23);
    let mut worst = (0.0f64, String::new());
    for c in &cases {
        assert_eq!(
            c.output.len() / 2,
            c.module.output_len(),
            "{}: output width",
            c.label
        );
        let got = c.module.eval(&c.input);
        let n = c.module.output_len();
        for (row, (g, r)) in got.chunks(n).zip(c.output.chunks(n)).enumerate() {
            let e = common::rel_err(g, r);
            if e > worst.0 {
                worst = (e, format!("{} row {row}", c.label));
            }
            assert!(e < 1e-9, "{} row {row}: rel err {e:.3e}", c.label);
        }
    }
    eprintln!("worst rel err {:.3e} ({})", worst.0, worst.1);
}
