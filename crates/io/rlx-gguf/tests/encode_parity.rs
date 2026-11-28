// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Every GGUF encoder against llama.cpp, byte for byte.
//!
//! `tests/fixtures/quant_ref/x.f32` holds 64 rows of 256 values (Gaussian
//! rows at four scales, then an all-zero row, a single outlier, a constant
//! row and a row of 1e-6 noise). `<TYPE>.bin` is llama.cpp's
//! `quantize_<type>` of it with unit importance weights (the imatrix path),
//! `<TYPE>.noimatrix.bin` without (llama.cpp refuses IQ2_XXS, IQ2_XS and
//! IQ1_S without one). ggml-quants.c at llama.cpp 1c2adc75f, built with
//! `-ffp-contract=off` (the rounding Rust uses); generator `quantref.c`.

use rlx_gguf::{GgmlType, dequant_typed, quantize, quantize_weighted};

fn fixture(name: &str) -> Vec<u8> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/quant_ref")
        .join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn input() -> Vec<f32> {
    let bytes = fixture("x.f32");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// `(type, has a no-imatrix path in llama.cpp)`.
const TYPES: [(&str, bool); 24] = [
    ("Q2_K", true),
    ("Q3_K", true),
    ("Q4_K", true),
    ("Q5_K", true),
    ("Q6_K", true),
    ("Q2_0", true),
    ("Q4_0", true),
    ("Q4_1", true),
    ("Q5_0", true),
    ("Q5_1", true),
    ("Q8_0", true),
    ("MXFP4", true),
    ("NVFP4", true),
    ("TQ1_0", true),
    ("TQ2_0", true),
    ("IQ4_NL", true),
    ("IQ4_XS", true),
    ("IQ2_XXS", false),
    ("IQ2_XS", false),
    ("IQ2_S", true),
    ("IQ3_XXS", true),
    ("IQ3_S", true),
    ("IQ1_S", false),
    ("IQ1_M", true),
];

/// Rows (of 64) whose bytes differ.
fn bad_rows(got: &[u8], want: &[u8]) -> Vec<usize> {
    assert_eq!(got.len(), want.len());
    let rb = want.len() / 64;
    (0..64)
        .filter(|&r| got[r * rb..(r + 1) * rb] != want[r * rb..(r + 1) * rb])
        .collect()
}

#[test]
fn encoders_with_importance_match_llama_cpp_bytes() {
    let x = input();
    let ones = vec![1.0f32; 256];
    for (name, _) in TYPES {
        let t = GgmlType::from_name(name).unwrap();
        let got = quantize_weighted(&x, t, 256, &ones).unwrap();
        let bad = bad_rows(&got, &fixture(&format!("{name}.bin")));
        assert!(bad.is_empty(), "{name}: rows {bad:?} differ from llama.cpp");
    }
}

#[test]
fn encoders_without_importance_match_llama_cpp_bytes() {
    let x = input();
    for (name, plain) in TYPES {
        if !plain {
            continue;
        }
        let t = GgmlType::from_name(name).unwrap();
        let got = quantize(&x, t).unwrap();
        let bad = bad_rows(&got, &fixture(&format!("{name}.noimatrix.bin")));
        assert!(
            bad.is_empty(),
            "{name}: rows {bad:?} differ from llama.cpp without weights"
        );
    }
}

#[test]
fn importance_changes_the_encoding_where_llama_cpp_uses_it() {
    // Non-uniform weights must reach the encoder: the weighted bytes differ
    // from the unit-weight ones for every type whose llama.cpp encoder takes
    // weights, and equal `quantize` for those that ignore them.
    let x = input();
    let qw: Vec<f32> = (0..256)
        .map(|j| if j % 7 == 0 { 20.0 } else { 0.5 })
        .collect();
    let ones = vec![1.0f32; 256];
    for (name, _) in TYPES {
        let t = GgmlType::from_name(name).unwrap();
        let weighted = quantize_weighted(&x, t, 256, &qw).unwrap();
        let unit = quantize_weighted(&x, t, 256, &ones).unwrap();
        let ignores = matches!(
            name,
            "Q2_0" | "Q8_0" | "MXFP4" | "NVFP4" | "TQ1_0" | "TQ2_0"
        );
        if ignores {
            assert_eq!(weighted, quantize(&x, t).unwrap(), "{name}");
        } else {
            assert_ne!(weighted, unit, "{name}: weights had no effect");
        }
    }
}

#[test]
fn round_trip_error_is_llama_cpps() {
    // Relative MSE of `quantize` on the Gaussian rows equals llama.cpp's own
    // encoding's (no-imatrix where llama.cpp has one).
    let x = input();
    let n = 60 * 256;
    let rel = |q: &[f32]| {
        let (mut e, mut s) = (0f64, 0f64);
        for (a, b) in x[..n].iter().zip(&q[..n]) {
            e += ((a - b) as f64).powi(2);
            s += (*a as f64).powi(2);
        }
        e / s
    };
    for (name, plain) in TYPES {
        let t = GgmlType::from_name(name).unwrap();
        let file = if plain {
            format!("{name}.noimatrix.bin")
        } else {
            format!("{name}.bin")
        };
        let q = if plain {
            quantize(&x, t).unwrap()
        } else {
            quantize_weighted(&x, t, 256, &[1.0; 256]).unwrap()
        };
        let e = rel(&dequant_typed(t, &q, x.len(), name).unwrap());
        let r = rel(&dequant_typed(t, &fixture(&file), x.len(), name).unwrap());
        assert!(
            e <= r * (1.0 + 1e-9),
            "{name}: relative MSE {e} (llama.cpp {r})"
        );
    }
}
