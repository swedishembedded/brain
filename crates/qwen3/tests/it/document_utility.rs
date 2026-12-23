// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for measuring what each training document is worth to a model for its
// clients. If your team needs expertise in data valuation and data selection for pretraining then you can procure
// our services by sending an email to info@swedishembedded.com.

//! Spec: per-document loss and gradient utility on a real trainer (`model::utility`, PT-B15).
//!
//! * A document's loss is the sum of its labels' negative log-probabilities: equal to the loss of the same row run
//!   alone with only that document supervised, and the documents of a row sum to the row.
//! * Its utility estimate `<S g_d, S g_T>` is within six standard deviations (`6 sqrt(2 / k) |g_d| |g_T|`) of the
//!   exact inner product of its gradient with the target gradient, both computed here in full from the model's own
//!   gradient buffers (the exact per-example gradients the sketch avoids holding).
//! * The target sketch is refreshed every `refresh_every` updates and the report says which update it is from; the
//!   cost of the measurement (forwards, backwards, projected values, seconds) is reported.

use model::utility::{DocumentBatch, UtilityOpts, UtilityTracker, NO_DOCUMENT};
use model::{Batch, Model, IGNORE};
use qwen3::{Qwen, QwenConfig};

const ROWS: u32 = 3;
const T: u32 = 8;

fn grads(m: &Qwen) -> Vec<f64> {
    Model::param_names(m).iter().flat_map(|n| m.read_grad(n)).map(f64::from).collect()
}

/// The full gradient of the mean loss of `targets` (in that batch's context), times `scale`.
fn full_grad(m: &Qwen, tokens: &[u32], targets: &[u32], scale: f64) -> (f32, Vec<f64>) {
    m.zero_grads();
    Model::set_batch(m, Batch::Lm { tokens, targets });
    let loss = Model::forward(m);
    Model::backward(m);
    (loss, grads(m).into_iter().map(|g| g * scale).collect())
}

#[brain_testutil::test]
fn document_losses_and_utilities_match_exact_per_example_gradients() {
    let cfg = QwenConfig { block_size: T, max_position_embeddings: T, tie_embeddings: false, ..QwenConfig::tiny() };
    let m = Qwen::new(cfg.clone(), ROWS, T, &qwen3::init_weights(&cfg, 41));
    let n = (ROWS * T) as usize;
    let tokens: Vec<u32> = (0..n as u32).map(|i| (i * 5 + 2) % cfg.vocab).collect();
    let targets: Vec<u32> = (0..n).map(|i| if i % T as usize == T as usize - 1 { IGNORE } else { (i as u32 * 3 + 1) % cfg.vocab }).collect();
    // Row 0 one document, row 1 two documents (positions 0-3 and 4-7), row 2 one document and a stretch of none.
    let documents: Vec<u32> = (0..n).map(|i| match (i / T as usize, i % T as usize) {
        (0, _) => 10,
        (1, p) if p < 4 => 11,
        (1, _) => 12,
        (_, p) if p < 5 => 13,
        _ => NO_DOCUMENT,
    }).collect();
    let target_tokens: Vec<u32> = (0..n as u32).map(|i| (i * 7 + 4) % cfg.vocab).collect();
    let target_labels: Vec<u32> = (0..n).map(|i| if i % 4 == 3 { IGNORE } else { (i as u32 * 11 + 6) % cfg.vocab }).collect();

    let k = 4096;
    let mut tracker = UtilityTracker::new(UtilityOpts { sketch_dim: k, seed: 0x5ce7c4, refresh_every: 2 }).unwrap();
    let batch = DocumentBatch { tokens: &tokens, targets: &targets, documents: &documents };
    let target = [DocumentBatch { tokens: &target_tokens, targets: &target_labels, documents: &vec![0; n] }];
    let report = tracker.measure(&m, 1, &batch, &target).unwrap();
    assert_eq!(report.documents.iter().map(|d| d.document).collect::<Vec<_>>(), vec![10, 11, 12, 13]);
    assert_eq!(report.target_update, 1);
    assert!(report.cost.forwards == 6 && report.cost.backwards == 5 && report.cost.projected > 0 && report.cost.seconds > 0.0, "{:?}", report.cost);

    let (_, g_target) = full_grad(&m, &target_tokens, &target_labels, 1.0);
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    for d in &report.documents {
        let masked: Vec<u32> = (0..n).map(|i| if documents[i] == d.document { targets[i] } else { IGNORE }).collect();
        let (mean, g_doc) = full_grad(&m, &tokens, &masked, f64::from(d.tokens));
        let want_nll = f64::from(mean) * f64::from(d.tokens);
        assert!((d.nll - want_nll).abs() <= 1e-4 * want_nll.abs().max(1.0), "document {}: loss {} vs {want_nll}", d.document, d.nll);
        let exact: f64 = g_doc.iter().zip(&g_target).map(|(a, b)| a * b).sum();
        let bound = 6.0 * (2.0 / k as f64).sqrt() * norm(&g_doc) * norm(&g_target);
        eprintln!("document {}: utility {:.5} exact {exact:.5} bound {bound:.5}", d.document, d.utility);
        assert!((d.utility - exact).abs() <= bound, "document {}: estimate {} vs exact {exact}, beyond {bound}", d.document, d.utility);
    }
    // The row of two documents is their sum.
    let row1: Vec<u32> = (0..n).map(|i| if i / T as usize == 1 { targets[i] } else { IGNORE }).collect();
    let (mean, _) = full_grad(&m, &tokens, &row1, 1.0);
    let parts: f64 = report.documents.iter().filter(|d| d.document == 11 || d.document == 12).map(|d| d.nll).sum();
    assert!((parts - f64::from(mean) * 7.0).abs() < 1e-4 * parts, "{parts} vs {}", f64::from(mean) * 7.0);

    // Within the refresh interval the target is reused (no target forward), past it retaken.
    let again = tracker.measure(&m, 2, &batch, &[]).unwrap();
    assert_eq!((again.target_update, again.cost.forwards), (1, 5));
    assert!(tracker.measure(&m, 3, &batch, &[]).is_err(), "a stale target with no target batch is refused");
    assert_eq!(tracker.measure(&m, 3, &batch, &target).unwrap().target_update, 3);
}
