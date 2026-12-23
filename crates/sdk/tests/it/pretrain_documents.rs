// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining language models on document boundaries, with no context
// leaking between documents, for its clients. If your team needs expertise in exact foundation-model training then
// you can procure our services by sending an email to info@swedishembedded.com.

#![cfg(feature = "study")]

//! Pretraining trains on document boundaries: the batch a token corpus lays out ([`data::loader::TokenDataset::
//! from_corpus`], what `brain::Pretrain` trains) computes, on qwen3 and on ouro, exactly the loss and gradient of each
//! document trained in a run of its own, weighted by its supervised tokens. The document-blind stream it replaced,
//! whose window runs from one document into the next, does not.

use data::loader::{BatchConfig, TokenDataset, IGNORE};
use data::token_shard::{source_digest, CorpusSpec, CorpusWriter, TokenCorpus};
use model::{Batch, Model};

const TOKENIZER: &str = "sha256:4444444444444444444444444444444444444444444444444444444444444444";
const T: usize = 6;

/// The rows of a corpus holding `docs`, every window a row, as `(tokens, targets, supervised positions)`.
fn corpus_rows(docs: &[&[u32]], vocab: u32) -> (Vec<u32>, Vec<u32>, usize, usize) {
    let root = brain_testutil::Scratch::dir("pretrain-documents");
    let spec = CorpusSpec { tokenizer: TOKENIZER.to_string(), vocab_size: u64::from(vocab), domains: vec!["text".to_string()], shard_tokens: 1 << 10 };
    let mut w = CorpusWriter::create(&root.join("c"), spec).unwrap();
    for (i, doc) in docs.iter().enumerate() {
        w.push_document(source_digest(&i.to_le_bytes()), "text", doc).unwrap();
    }
    w.finish().unwrap();
    let corpus = TokenCorpus::open(&root.join("c"), TOKENIZER).unwrap();
    let probe = BatchConfig { batch_size: 1, block_size: T, ..Default::default() };
    let rows = TokenDataset::from_corpus(std::sync::Arc::new(TokenCorpus::open(&root.join("c"), TOKENIZER).unwrap()), 0, &probe).example_count().unwrap();
    let cfg = BatchConfig { batch_size: rows, block_size: T, ..Default::default() };
    let (x, y) = TokenDataset::from_corpus(std::sync::Arc::new(corpus), 0, &cfg).example_rows(&cfg, 0).unwrap();
    let supervised = y.iter().filter(|&&t| t != IGNORE).count();
    (x, model::train::targets_to_u32(&y), rows, supervised)
}

/// The loss and every gradient of one forward and backward of `rows` rows.
fn loss_and_grads<M: Model>(m: &M, x: &[u32], y: &[u32]) -> (f64, Vec<Vec<f32>>) {
    m.set_batch(Batch::Lm { tokens: x, targets: y });
    let loss = f64::from(m.forward());
    m.backward();
    (loss, m.param_names().iter().map(|n| m.read_grad(n)).collect())
}

/// `sum_i n_i * g_i` against `n * g`, elementwise, relative to the largest gradient entry.
fn assert_weighted_equal(arch: &str, together: (f64, &[Vec<f32>], usize), alone: &[(f64, Vec<Vec<f32>>, usize)]) {
    let n = together.2 as f64;
    let loss: f64 = alone.iter().map(|(l, _, k)| l * *k as f64).sum();
    assert!((together.0 * n - loss).abs() <= 1e-4 * loss.abs().max(1.0), "{arch}: the documents trained together have loss {} x {n}, alone {loss}", together.0);
    let scale = together.1.iter().flatten().fold(0.0f32, |m, g| m.max(g.abs())) as f64 * n;
    for (p, g) in together.1.iter().enumerate() {
        for (i, &v) in g.iter().enumerate() {
            let sum: f64 = alone.iter().map(|(_, gs, k)| f64::from(gs[p][i]) * *k as f64).sum();
            assert!((f64::from(v) * n - sum).abs() <= 1e-4 * scale.max(1e-6), "{arch}: gradient {p}[{i}] trained together {} and alone {sum}", f64::from(v) * n);
        }
    }
}

fn documents_train_as_if_alone<M: Model>(arch: &str, vocab: u32, build: impl Fn(u32) -> M) {
    let a: &[u32] = &[1, 5, 9, 2, 7];
    let b: &[u32] = &[11, 4, 8, 6, 10, 2, 3, 3, 12];
    let (x, y, rows, n) = corpus_rows(&[a, b], vocab);
    assert_eq!(rows, 3, "{arch}: one window for the short document, two for the long one");
    let (loss, grads) = loss_and_grads(&build(rows as u32), &x, &y);
    let alone: Vec<(f64, Vec<Vec<f32>>, usize)> = [a, b]
        .iter()
        .map(|doc| {
            let (x, y, rows, n) = corpus_rows(&[doc], vocab);
            let (l, g) = loss_and_grads(&build(rows as u32), &x, &y);
            (l, g, n)
        })
        .collect();
    assert_eq!(alone.iter().map(|d| d.2).sum::<usize>(), n, "{arch}: the same tokens are trained");
    assert_weighted_equal(arch, (loss, &grads, n), &alone);

    // The document-blind stream: a window over the two documents joined. Its token `b[0]` sees the first document
    // and sits at position 5, so the target `b[1]` scores otherwise than in the second document alone.
    let ignored = model::train::IGNORE;
    let stream: Vec<u32> = a.iter().chain(b).copied().collect();
    let mut y_blind = vec![ignored; T];
    y_blind[T - 1] = stream[T];
    let (blind, _) = loss_and_grads(&build(1), &stream[..T], &y_blind);
    let mut y_own = vec![ignored; T];
    y_own[0] = b[1];
    let (own, _) = loss_and_grads(&build(1), &b[..T], &y_own);
    assert!((blind - own).abs() > 1e-4, "{arch}: a window across documents must read the other document (control: {blind} vs {own})");
}

#[brain_testutil::test]
fn qwen3_and_ouro_train_each_document_as_a_run_of_its_own() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    let qcfg = qwen3::QwenConfig { block_size: T as u32, max_position_embeddings: T as u32, ..qwen3::QwenConfig::tiny() };
    let qinit = qwen3::init_weights(&qcfg, 11);
    documents_train_as_if_alone("qwen3", qcfg.vocab, |rows| qwen3::Qwen::new(qcfg.clone(), rows, T as u32, &qinit));
    let ocfg = ouro::OuroConfig { block_size: T as u32, ..ouro::OuroConfig::tiny() };
    let oinit = ouro::init::init_weights(&ocfg, 11);
    documents_train_as_if_alone("ouro", ocfg.vocab, |rows| ouro::model::Ouro::new_train(ocfg.clone(), rows, T as u32, &oinit));
}
