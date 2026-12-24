// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Gradient-check gate for Ouro's looped training graph, on whichever backend
//! `BRAIN_DEVICE` selects (run it under both `cpu` and the GPU).
//!
//! The shared stack is visited `total_ut_steps` times per token and every
//! pass's loss is weighted by its exit probability; finite differences of the
//! same forward are the only evidence that the one parameter set accumulated
//! all of those uses.

use gradcheck::{check_ouro, check_ouro_exit_entropy, check_ouro_forced, check_ouro_memory, check_ouro_mirrored, check_ouro_transitions, elementwise_check, Report};

const ATOL: f32 = 4e-3;
const RTOL: f32 = 8.0e-2;

fn gate(report: Report, what: &str) {
    report.print();
    let fails = report.failures(ATOL, RTOL);
    assert!(
        fails.is_empty(),
        "{what}: gradient check failed for {:?}",
        fails.iter().map(|c| (&c.param, c.abs_err, c.rel_err)).collect::<Vec<_>>()
    );
    let dead = report.dead_gradients();
    assert!(
        dead.is_empty(),
        "{what}: silently-dead gradients {:?}",
        dead.iter().map(|c| (&c.param, c.analytic, c.numeric)).collect::<Vec<_>>()
    );
}

#[brain_testutil::test]
fn ouro_shared_stack_accumulates_every_pass() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    for seed in [3u64, 11] {
        gate(check_ouro(seed), &format!("tiny ouro, seed {seed}"));
    }
}

/// The entropy-regularised objective (the exit distribution's entropy weighed in on the supervised rows): the gate
/// gradient carries the entropy term's derivative, at the reference's weights and a strong one.
#[brain_testutil::test]
fn ouro_exit_entropy_reaches_the_gates() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    for (seed, beta) in [(3u64, 0.1f32), (11, 0.05), (5, 1.0)] {
        gate(check_ouro_exit_entropy(seed, beta), &format!("tiny ouro, seed {seed}, exit entropy {beta}"));
    }
}

/// A mirrored (U-shaped) core: the shared layers run in reverse on odd passes and every use still accumulates.
#[brain_testutil::test]
fn ouro_mirrored_core_accumulates_every_pass() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    for seed in [3u64, 11] {
        gate(check_ouro_mirrored(seed), &format!("tiny mirrored ouro, seed {seed}"));
    }
}

/// Loop forcing: a build forced to fewer passes than the plan trains the objective over the passes it runs, and every
/// one of their uses of the shared stack accumulates.
#[brain_testutil::test]
fn ouro_forced_passes_accumulate_the_passes_they_run() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    for passes in [1u32, 2] {
        gate(check_ouro_forced(7, passes), &format!("tiny ouro forced to {passes} passes"));
    }
}

/// Cross-loop KV memory: every later pass's attention over a layer's earlier keys and values sends its gradient back
/// into those passes' `dk`/`dv`. The directional check covers every tensor; the key and value projections, which
/// collect that gradient, are also checked entry by entry (a shared parameter, testing rule 2), unforced and forced to
/// two passes.
#[brain_testutil::test]
fn ouro_cross_loop_memory_sends_gradient_to_the_earlier_passes() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    for forced in [None, Some(2u32)] {
        gate(check_ouro_memory(5, forced), &format!("tiny ouro with cross-loop memory, forced {forced:?}"));
    }
    let cfg = ouro::OuroConfig { loop_memory: model::looped::LoopMemory::SameLayer, ..ouro::OuroConfig::tiny() };
    let mut init = ouro::init::init_weights(&cfg, 5);
    // Sharpened queries and keys: at the drawn scale the attention is nearly uniform and a key's gradient is too small
    // for the tolerance to tell a missing pass's share from rounding (a backward that dropped the remembered keys'
    // gradient passed the unsharpened check).
    for (_, w) in init.iter_mut().filter(|(n, _)| n.ends_with("attn.wq.weight") || n.ends_with("attn.wk.weight")) {
        w.iter_mut().for_each(|x| *x *= 12.0);
    }
    let m = ouro::model::Ouro::new_train(cfg, 2, 4, &init);
    let x: Vec<u32> = (0..8).map(|i| (i * 7 + 1) % 29).collect();
    let y: Vec<u32> = (0..8).map(|i| (i * 7 + 2) % 29).collect();
    model::Model::set_batch(&m, model::Batch::Lm { tokens: &x, targets: &y });
    // The entries are compared at 4e-4 absolute, a tenth of the directional gate: an f32 loss differenced at a 1e-3 step
    // resolves about 1.2e-4 (the correct backward's worst entry measured 1.4e-4), and a backward that drops the
    // remembered keys' gradient misses by 1.4e-3 and more.
    for name in ["blocks.0.attn.wk.weight", "blocks.1.attn.wk.weight", "blocks.1.attn.wv.weight"] {
        let report = elementwise_check(&m, name, 1e-3);
        report.print();
        let fails = report.failures(4e-4, 8e-2);
        assert!(fails.is_empty(), "{name}: {:?}", fails.iter().map(|c| (&c.param, c.abs_err, c.rel_err)).collect::<Vec<_>>());
    }
}

/// HelixLoop loop transition blocks at every pass's exit (PT-B19, B-017): the whole graph directionally, then every
/// block weight of the first and the last pass entry by entry (the first pass's block reaches the loss through two
/// more passes and its own readouts, the last through the head alone) on encoder weights sharpened tenfold, at a
/// 1e-2 step and 6e-5 absolute: at the drawn scale the entries' gradients sit at the f32 loss's resolution. Sharpened,
/// they run to 4e-3 and the correct backward's worst entry measured 1.6e-5 (the loss resolves 1.2e-5 at that step).
#[brain_testutil::test]
fn ouro_transition_blocks_match_finite_differences() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    gate(check_ouro_transitions(7), "tiny ouro with loop transition blocks");
    let cfg = ouro::OuroConfig { loop_transition_rank: Some(3), ..ouro::OuroConfig::tiny() };
    let m = gradcheck::ouro::transition_model(cfg, 7, 10.0);
    for pass in [0, 2] {
        for t in ["w_s", "w_d", "w_q", "w_k", "w_v", "w_b", "r_g", "r_u"] {
            let name = format!("transitions.{pass}.{t}.weight");
            let report = elementwise_check(&m, &name, 1e-2);
            report.print();
            let fails = report.failures(6e-5, RTOL);
            assert!(fails.is_empty(), "{name}: {:?}", fails.iter().map(|c| (&c.param, c.abs_err, c.rel_err)).collect::<Vec<_>>());
        }
    }
}
