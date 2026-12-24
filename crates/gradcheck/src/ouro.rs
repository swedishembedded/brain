// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements gradient-correctness gates for models whose
// weights are used more than once per step, for its clients. If your team needs
// expertise in proving that a looped transformer's shared parameters accumulate
// every use's gradient then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Gradient check for Ouro's training graph.
//!
//! The one thing this gate exists for: the same 2-layer stack is visited
//! `total_ut_steps` times per token, and the analytic gradient must be the sum
//! of all those uses. The batch is deliberately non-uniform in its exit
//! weights (the gate is trained, so `p_t` differs per row), which means a
//! backward that dropped one pass's contribution, or one that assigned instead
//! of accumulating into a shared parameter's gradient buffer, shows up as a
//! mismatch here rather than as slightly worse training weeks later.

use crate::{directional_check, Report};

/// Build the tiny Ouro, set a fixed causal-LM batch, and gradient-check every
/// parameter. Returns the report.
pub fn check_ouro(seed: u64) -> Report {
    check_ouro_exit_entropy(seed, 0.0)
}

/// [`check_ouro`] with the exit-entropy term at weight `beta` ([`model::Model::set_exit_entropy`]) and a third of
/// the positions unsupervised, so the term counts only the rows the task loss counts.
pub fn check_ouro_exit_entropy(seed: u64, beta: f32) -> Report {
    check_ouro_config(ouro::OuroConfig::tiny(), seed, beta)
}

/// [`check_ouro`] with the core mirrored ([`model::looped::Arrangement::Mirror`]): odd passes visit the layers in
/// reverse, so each layer's gradient sums uses at different depths in a different order.
pub fn check_ouro_mirrored(seed: u64) -> Report {
    check_ouro_config(ouro::OuroConfig { loop_arrangement: model::looped::Arrangement::Mirror, ..ouro::OuroConfig::tiny() }, seed, 0.0)
}

/// [`check_ouro`] on a build forced to `passes` loops ([`ouro::model::Ouro::new_train_forced`]): the exit distribution
/// is over the passes it runs, the last taking the remaining mass, and the shared stack accumulates only their uses.
pub fn check_ouro_forced(seed: u64, passes: u32) -> Report {
    check_ouro_built(ouro::OuroConfig::tiny(), seed, 0.0, Some(passes))
}

/// [`check_ouro`] with cross-loop KV memory ([`model::looped::LoopMemory::SameLayer`]): a layer's later passes attend
/// over its earlier passes' keys and values, so those passes' key and value projections collect gradient from every
/// later pass that remembers them. `forced` cuts the plan to that many passes as well.
pub fn check_ouro_memory(seed: u64, forced: Option<u32>) -> Report {
    check_ouro_built(ouro::OuroConfig { loop_memory: model::looped::LoopMemory::SameLayer, ..ouro::OuroConfig::tiny() }, seed, 0.0, forced)
}

/// [`check_ouro`] with HelixLoop loop transition blocks of encoder width 3 at every pass's exit
/// ([`ouro::OuroConfig::loop_transition_rank`]), their readouts drawn non-zero (as drawn they are zero, which leaves
/// every other block weight without gradient): each block's eight weights, the stream it reads and the stream it ends
/// on all take gradient through the next pass and the readouts.
pub fn check_ouro_transitions(seed: u64) -> Report {
    let cfg = ouro::OuroConfig { loop_transition_rank: Some(3), ..ouro::OuroConfig::tiny() };
    let model = transition_model(cfg, seed, 1.0);
    directional_check(&model, 1e-3, 8, seed ^ 0x0_0A0)
}

/// The tiny Ouro with transition blocks of [`check_ouro_transitions`], its readouts drawn non-zero and the fixed batch
/// set, for an entry-by-entry check of the blocks' weights. `sharpen` scales the blocks' encoder weights up from their
/// drawn 0.02: at the drawn scale a block weight's gradient is about 1e-4, the resolution of an f32 loss differenced
/// at a 1e-3 step, so an entry-by-entry check could not tell a wrong backward from rounding.
pub fn transition_model(cfg: ouro::OuroConfig, seed: u64, sharpen: f32) -> ouro::model::Ouro {
    let mut init = ouro::init::init_weights(&cfg, seed);
    for (i, (name, w)) in init.iter_mut().filter(|(n, _)| n.starts_with("transitions.")).enumerate() {
        if model::helix::is_readout(name) {
            *w = data::rng::Lcg::new(seed ^ (0x5eed + i as u64)).vec(w.len()).into_iter().map(|x| x * 0.3).collect();
        } else {
            w.iter_mut().for_each(|x| *x *= sharpen);
        }
    }
    let model = ouro::model::Ouro::new_train(cfg, 2, 4, &init);
    let x: Vec<u32> = (0..8).map(|i| (i * 7 + 1) % 29).collect();
    let y: Vec<u32> = (0..8).map(|i| (i * 7 + 2) % 29).collect();
    model::Model::set_batch(&model, model::Batch::Lm { tokens: &x, targets: &y });
    model
}

fn check_ouro_config(cfg: ouro::OuroConfig, seed: u64, beta: f32) -> Report {
    check_ouro_built(cfg, seed, beta, None)
}

fn check_ouro_built(cfg: ouro::OuroConfig, seed: u64, beta: f32, forced: Option<u32>) -> Report {
    use ouro::model::Ouro;

    let init = ouro::init::init_weights(&cfg, seed);
    let mut model = match forced {
        None => Ouro::new_train(cfg, 2, 4, &init),
        Some(passes) => Ouro::new_train_forced(cfg, 2, 4, &init, passes).expect("a forced count inside the plan"),
    };
    model::Model::set_exit_entropy(&mut model, beta).expect("ouro takes an exit-entropy weight");
    // Causal-LM targets: next token in the row, last position masked. The two
    // rows use different residues so no row is a copy of the other.
    let x: Vec<u32> = (0..8).map(|i| (i * 7 + 1) % 29).collect();
    let y: Vec<u32> = (0..8).map(|i| if beta > 0.0 && i % 3 == 1 { ouro::model::IGNORE } else { (i * 7 + 2) % 29 }).collect();
    model::Model::set_batch(&model, model::Batch::Lm { tokens: &x, targets: &y });
    directional_check(&model, 1e-3, 8, seed ^ 0x0_0A0)
}
