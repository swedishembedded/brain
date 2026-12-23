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

fn check_ouro_config(cfg: ouro::OuroConfig, seed: u64, beta: f32) -> Report {
    use ouro::model::Ouro;

    let init = ouro::init::init_weights(&cfg, seed);
    let mut model = Ouro::new_train(cfg, 2, 4, &init);
    model::Model::set_exit_entropy(&mut model, beta).expect("ouro takes an exit-entropy weight");
    // Causal-LM targets: next token in the row, last position masked. The two
    // rows use different residues so no row is a copy of the other.
    let x: Vec<u32> = (0..8).map(|i| (i * 7 + 1) % 29).collect();
    let y: Vec<u32> = (0..8).map(|i| if beta > 0.0 && i % 3 == 1 { ouro::model::IGNORE } else { (i * 7 + 2) % 29 }).collect();
    model::Model::set_batch(&model, model::Batch::Lm { tokens: &x, targets: &y });
    directional_check(&model, 1e-3, 8, seed ^ 0x0_0A0)
}
