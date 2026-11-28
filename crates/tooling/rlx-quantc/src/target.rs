// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A hardware target prices an option. The same model gets a different plan
//! per target.

use serde::{Deserialize, Serialize};

use crate::code::Code;

/// Bits read per decoded token:
/// `(stored bits + decode_price · decode ops · weights) / batch` for a
/// weight, `context · cache bits per token` for a KV-cache site.
///
/// `batch` is how many sequences share each weight read; `decode_price` is
/// bits charged per decode operation (0 when only the file size matters);
/// `context` is the tokens of cache each decoded token reads (0 when the
/// cache is not priced).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Target {
    pub name: String,
    pub batch: f64,
    pub decode_price: f64,
    #[serde(default)]
    pub context: f64,
}

impl Target {
    /// File size only: the price is the stored bits.
    pub fn disk() -> Self {
        Self {
            name: "disk".into(),
            batch: 1.0,
            decode_price: 0.0,
            context: 0.0,
        }
    }

    /// One sequence of 2,048 tokens: the weights and the cache are read once
    /// per decoded token.
    pub fn laptop() -> Self {
        Self {
            name: "laptop".into(),
            batch: 1.0,
            decode_price: 0.0,
            context: 2048.0,
        }
    }

    /// 32 sequences of 16,384 tokens share each weight read; each reads its
    /// own cache.
    pub fn server() -> Self {
        Self {
            name: "server".into(),
            batch: 32.0,
            decode_price: 0.0,
            context: 16384.0,
        }
    }

    /// Decode is compute-bound: 2 bits per decode operation, batch 1, 2,048
    /// tokens of context. Steers away from codebook codes.
    pub fn npu() -> Self {
        Self {
            name: "npu".into(),
            batch: 1.0,
            decode_price: 2.0,
            context: 2048.0,
        }
    }

    /// `"disk"`, `"laptop"`, `"server"` or `"npu"`.
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "disk" => Some(Self::disk()),
            "laptop" => Some(Self::laptop()),
            "server" => Some(Self::server()),
            "npu" => Some(Self::npu()),
            _ => None,
        }
    }

    /// The cost of storing `weights` weights at `code` in `bits` bits.
    pub fn price(&self, code: Code, bits: u64, weights: u64) -> f64 {
        (bits as f64 + self.decode_price * code.decode_ops() * weights as f64) / self.batch
    }

    /// The cost of a cache site holding `bits_per_token` bits per token.
    pub fn price_cache(&self, bits_per_token: u64) -> f64 {
        self.context * bits_per_token as f64
    }
}
