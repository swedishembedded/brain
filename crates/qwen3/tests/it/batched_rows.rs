// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training language models on several records at once without one
// record leaking into another, for its clients. If your team needs expertise in exact batched fine-tuning then you
// can procure our services by sending an email to info@swedishembedded.com.

//! Spec of a training batch of several records, one per row (`Qwen::new(cfg, rows, t, ..)`): the rows are
//! independent. A record's log-probabilities are what it gets alone, whichever other records share its batch and
//! whatever fills the padding after it, so a micro-batch of records trains each as if it were alone.

use qwen3::{Qwen, QwenConfig};

const T: usize = 6;

fn config() -> QwenConfig {
    QwenConfig { block_size: T as u32, max_position_embeddings: T as u32, ..QwenConfig::tiny() }
}

/// The per-position log-probabilities of the batch `rows` (each `T` tokens) with `targets`, laid out row after row.
fn logprobs(rows: &[[u32; T]], targets: &[[u32; T]]) -> Vec<f32> {
    let cfg = config();
    let init = qwen3::init_weights(&cfg, 11);
    let m = Qwen::new(cfg, rows.len() as u32, T as u32, &init);
    m.set_batch(&rows.concat(), &targets.concat());
    m.forward();
    m.batch_token_logprobs()
}

/// The next-token targets of `tokens`, the first `real` positions supervised.
fn targets_of(tokens: &[u32; T], real: usize) -> [u32; T] {
    std::array::from_fn(|i| if i < real { tokens[(i + 1) % T] } else { qwen3::IGNORE })
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

#[brain_testutil::test]
fn a_record_gets_the_same_log_probabilities_whichever_record_shares_its_batch() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    let first = [1, 5, 9, 2, 7, 3];
    let (other, another) = ([11, 4, 8, 6, 10, 2], [3, 3, 12, 1, 5, 9]);
    let (alone, with_other, with_another) = (
        logprobs(&[first], &[targets_of(&first, T)]),
        logprobs(&[first, other], &[targets_of(&first, T), targets_of(&other, T)]),
        logprobs(&[first, another], &[targets_of(&first, T), targets_of(&another, T)]),
    );
    // The fp32 sums may be taken in another order in a bigger batch; nothing else may differ.
    assert!(max_diff(&with_other[..T], &alone) < 1e-5, "{:?} vs {:?}", &with_other[..T], alone);
    assert_eq!(with_other[..T], with_another[..T], "the first row's log-probabilities depend on the second row's tokens");
    assert!(max_diff(&with_other[T..], &with_another[T..]) > 1e-3, "the second rows are different records and must score differently");
}

#[brain_testutil::test]
fn the_padding_after_a_record_changes_nothing_before_it() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    // A record of four tokens in a row of six, then two padding tokens that are not the same in both batches.
    let real = 4;
    let short = [1, 5, 9, 2, 0, 0];
    let padded_otherwise = [1, 5, 9, 2, 11, 7];
    let other = [11, 4, 8, 6, 10, 2];
    let (a, b) = (
        logprobs(&[short, other], &[targets_of(&short, real - 1), targets_of(&other, T)]),
        logprobs(&[padded_otherwise, other], &[targets_of(&padded_otherwise, real - 1), targets_of(&other, T)]),
    );
    assert!(max_diff(&a[..real - 1], &b[..real - 1]) < 1e-6, "{:?} vs {:?}", &a[..real - 1], &b[..real - 1]);
    assert!(max_diff(&a[T..], &b[T..]) < 1e-6, "the other record's log-probabilities depend on the padding of its neighbour");
}
