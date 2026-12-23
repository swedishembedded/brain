// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for attention that spends compute only where a sequence needs it, inside
// a real trainer, for its clients. If your team needs expertise in sparse and conditional attention then you can
// procure our services by sending an email to info@swedishembedded.com.

//! Spec: Nestor attention in gpt2's trainer (`Gpt::enable_nestor`, `model::nestor`, PT-B26).
//!
//! * Dense equivalence: with a routing that keeps every block, Nestor's host attention is dense causal attention, so
//!   three AdamW steps through it train as the dense device kernels do: every loss and gradient within the binary32
//!   agreement bound of the step's longest reduction (`brain_testutil::training`), against the dense path as the
//!   independent reference.
//! * A sparse routing executes fewer attention dot products than dense causal attention, routing included, and
//!   reports what it executed (`Gpt::nestor_cost`); the backward differentiates exactly the pairs the forward
//!   attended; the model still trains.
//! * Refusals by name: a build that recomputes its layers, the cached decode and the dense full forward of a Nestor
//!   build. (A device other than the CPU is refused too; this CPU-only suite cannot build one.)

use brain_testutil::training::{assert_same_training, step_bound, Trace};
use gpt2::model::{Gpt, GptConfig};
use gpt2::nestor::NestorRouting;
use model::saved::SavedPolicy;

const B: u32 = 2;
const T: u32 = 16;

fn cfg() -> GptConfig {
    GptConfig { vocab: 23, block_size: T, n_layers: 2, d_model: 16, n_heads: 2, d_ff: 32 }
}

fn batch() -> (Vec<u32>, Vec<u32>) {
    let x = (0..B * T).map(|i| (i * 5 + 1) % 23).collect();
    let y = (0..B * T).map(|i| (i * 7 + 2) % 23).collect();
    (x, y)
}

/// Every block kept: two fine blocks of four per group, more groups and blocks kept than there are.
const KEEP_ALL: NestorRouting = NestorRouting { fine: 4, coarse: 2, keep_coarse: 8, keep_fine: 8 };
/// One earlier group of two kept, one of its blocks.
const SPARSE: NestorRouting = NestorRouting { fine: 2, coarse: 2, keep_coarse: 1, keep_fine: 1 };

fn build(routing: Option<NestorRouting>) -> Gpt {
    // seed: one fixed problem every path starts from
    let mut m = Gpt::new(cfg(), B, T, &gpt2::init_weights(&cfg(), 0x4e5));
    if let Some(r) = routing {
        m.enable_nestor(r).expect("the CPU device runs the host attention");
    }
    let (x, y) = batch();
    m.set_batch(&x, &y);
    m
}

fn train(m: &Gpt, steps: u32) -> Trace {
    let mut trace = Trace::default();
    for step in 1..=steps {
        m.zero_grads();
        trace.losses.push(m.forward());
        m.backward();
        trace.grads.push(model::Model::param_names(m).into_iter().map(|n| (n.clone(), model::Model::read_grad(m, &n))).collect());
        m.adamw_step(step, 1e-2, 0.0, model::Adam::default(), Some(1.0), 1.0);
    }
    trace
}

#[brain_testutil::test]
fn a_routing_that_keeps_everything_trains_as_dense_causal_attention() {
    let dense = train(&build(None), 3);
    let nestor = build(Some(KEEP_ALL));
    let got = train(&nestor, 3);
    // The longest reduction of a step: a weight gradient summed over every position of the batch.
    assert_same_training(&dense, &got, step_bound((B * T) as usize), "nestor keeping every block");
    let cost = nestor.nestor_cost().unwrap();
    let dense_pairs = u64::from(B * cfg().n_heads * cfg().n_layers) * u64::from(T * (T + 1) / 2);
    assert_eq!((cost.dense, cost.forward_attention, cost.backward_attention), (dense_pairs, dense_pairs, dense_pairs), "every causal pair attended");
}

#[brain_testutil::test]
fn a_sparse_routing_executes_less_than_dense_reports_it_and_trains() {
    let m = build(Some(SPARSE));
    let trace = train(&m, 30);
    let cost = m.nestor_cost().unwrap();
    assert!(cost.routing > 0, "the routing scored summaries");
    assert_eq!(cost.backward_attention, cost.forward_attention, "the backward differentiates the pairs the forward attended");
    assert!(cost.routing + cost.forward_attention < cost.dense, "executed {cost:?} against dense {}", cost.dense);
    let first_dense = train(&build(None), 1).losses[0];
    assert_ne!(trace.losses[0], first_dense, "the sparse attention is not dense attention");
    assert!(trace.losses[29] < 0.5 * trace.losses[0], "it trains: {} -> {}", trace.losses[0], trace.losses[29]);
}

#[brain_testutil::test]
fn the_paths_that_attend_densely_or_recompute_refuse_nestor_by_name() {
    let mut recomputing = Gpt::new(cfg(), B, T, &gpt2::init_weights(&cfg(), 1));
    model::Model::set_saved_policy(&mut recomputing, SavedPolicy::Recompute).unwrap();
    assert!(recomputing.enable_nestor(KEEP_ALL).unwrap_err().contains("nestor"));
    let mut m = Gpt::new(cfg(), 1, T, &gpt2::init_weights(&cfg(), 1));
    m.enable_nestor(KEEP_ALL).unwrap();
    assert!(model::Model::set_saved_policy(&mut m, SavedPolicy::Recompute).unwrap_err().contains("nestor"));
    for (what, run) in [("cached decode", Box::new(|| drop(m.step(1))) as Box<dyn Fn()>), ("logits_all", Box::new(|| drop(m.logits_all(&[1, 2, 3]))))] {
        let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).expect_err("refused");
        let msg = e.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| e.downcast_ref::<String>().cloned()).unwrap_or_default();
        assert!(msg.contains("nestor"), "{what}: {msg}");
    }
}
