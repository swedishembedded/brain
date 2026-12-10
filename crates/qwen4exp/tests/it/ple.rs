// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The PLE buffers derived from the configuration equal the ones the real release stores.

use qwen4exp::ple::{self, RELEASE_HASH_SALT};
use serde_json::Value;

use crate::manifest::real_config;

const STORED: &str = include_str!("../fixtures/ple-buffers.json");

pub fn stored(key: &str) -> Vec<i64> {
    let v: Value = serde_json::from_str(STORED).unwrap();
    v[key].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()
}

#[brain_testutil::test]
fn the_derived_buffers_are_the_stored_ones() {
    let cfg = real_config();
    let derived = ple::derive(&cfg.text.ple, cfg.text.vocab_size, 0, RELEASE_HASH_SALT);
    assert_eq!(derived.layer_multipliers, stored("layer_multipliers"));
    assert_eq!(derived.head_offsets, stored("ngram_heads_offsets"));
    assert_eq!(derived.head_vocab_sizes, stored("ngram_heads_vocab_sizes"));
    assert_eq!(derived.padded_rows(cfg.text.ple.make_ngram_vocab_size_divisible_by), 128 * 1_250_028);
}

#[brain_testutil::test]
fn a_later_ple_layer_continues_the_primes_and_changes_the_multipliers() {
    let cfg = real_config();
    let (first, second) = (ple::derive(&cfg.text.ple, cfg.text.vocab_size, 0, RELEASE_HASH_SALT), ple::derive(&cfg.text.ple, cfg.text.vocab_size, 1, RELEASE_HASH_SALT));
    assert!(second.head_vocab_sizes[0] > *first.head_vocab_sizes.last().unwrap());
    assert_ne!(first.layer_multipliers, second.layer_multipliers);
    assert!(second.layer_multipliers.iter().all(|m| m % 2 == 1), "a multiplier is odd");
}
