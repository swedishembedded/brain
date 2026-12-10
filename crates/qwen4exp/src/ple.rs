// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for hashed N-gram embedding tables that must match a released checkpoint
// exactly for its clients. If your team needs expertise in model porting and inference engineering then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The three integer buffers of a per-layer-embedding (PLE) layer, derived from the configuration.
//!
//! The release stores them next to the N-gram table as `I64` tensors: the multiplier of each position of an N-gram
//! hash, the first row of each head in the one fused table, and the number of rows (a prime) of each head. They are
//! functions of the configuration and the layer's place among the PLE layers, so the importer derives them and
//! asserts the stored copies equal the derivation instead of trusting either side.
//!
//! - Head sizes: head `h` of PLE layer `k` is the `(k * heads + h + 1)`-th prime at or above `ngram_vocab_size_base`.
//! - Offsets: the running sum of the head sizes.
//! - Multipliers: `2 * (splitmix64(base + GAMMA * (i + 1)) % half_bound) + 1` for position `i`, where
//!   `base = salt + 10007 * k` and `half_bound = max(1, (i64::MAX / vocab_size) / 2)`, so a hashed id times a
//!   multiplier stays inside `i64` for any token id.

use crate::config::PleConfig;

/// The salt the release's tables were built with (the reference implementation's default; the release's
/// `config.json` does not carry one). A different salt is a different table.
pub const RELEASE_HASH_SALT: u64 = 1234;

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const LAYER_SALT_PRIME: u64 = 10_007;

/// The integer buffers of one PLE layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleBuffers {
    /// One per N-gram position (`ngram_size`).
    pub layer_multipliers: Vec<i64>,
    /// First row of each head in the fused table (`(ngram_size - 1) * heads_per_ngram` heads).
    pub head_offsets: Vec<i64>,
    /// Rows of each head.
    pub head_vocab_sizes: Vec<i64>,
}

impl PleBuffers {
    /// Rows of the fused table: the head sizes summed and rounded up to a multiple of `divisible_by`.
    pub fn padded_rows(&self, divisible_by: usize) -> u64 {
        let total: i64 = self.head_vocab_sizes.iter().sum();
        (total as u64).div_ceil(divisible_by as u64) * divisible_by as u64
    }
}

fn splitmix64(value: u64) -> u64 {
    let value = value.wrapping_add(SPLITMIX_GAMMA);
    let value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    let value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

fn is_prime(n: u64) -> bool {
    match n {
        0 | 1 => false,
        2 => true,
        _ if n.is_multiple_of(2) => false,
        _ => (3..).step_by(2).take_while(|d| d * d <= n).all(|d| !n.is_multiple_of(d)),
    }
}

/// The first `count` primes at or above `start`.
fn primes_from(start: u64, count: usize) -> Vec<u64> {
    (start..).filter(|&n| is_prime(n)).take(count).collect()
}

/// The buffers of the `ple_index`-th PLE layer (counted among the PLE layers, not the decoder layers) of a model with
/// `vocab_size` tokens.
pub fn derive(ple: &PleConfig, vocab_size: usize, ple_index: usize, salt: u64) -> PleBuffers {
    let heads = (ple.ngram_size - 1) * ple.heads_per_ngram;
    let head_vocab_sizes: Vec<i64> =
        primes_from(ple.ngram_vocab_size_base as u64, (ple_index + 1) * heads).split_off(ple_index * heads).into_iter().map(|p| p as i64).collect();
    let head_offsets = head_vocab_sizes
        .iter()
        .scan(0i64, |next, &size| {
            let offset = *next;
            *next += size;
            Some(offset)
        })
        .collect();

    let half_bound = ((i64::MAX as u64 / vocab_size.max(1) as u64) / 2).max(1);
    let base = salt.wrapping_add(LAYER_SALT_PRIME.wrapping_mul(ple_index as u64));
    let layer_multipliers = (0..ple.ngram_size as u64)
        .map(|i| {
            let value = base.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(i + 1));
            (2 * (splitmix64(value) % half_bound) + 1) as i64
        })
        .collect();
    PleBuffers { layer_multipliers, head_offsets, head_vocab_sizes }
}
