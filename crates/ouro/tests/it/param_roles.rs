// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining looped language models with shape-aware optimizers for its
// clients. If your team needs expertise in per-tensor optimizer policies then you can procure our services by sending
// an email to info@swedishembedded.com.

//! Spec (PT-B11): Ouro declares its parameter roles, so a matrix rule trains it: the roles cover exactly what it
//! trains (`model::conformance_roles`), its projections are hidden matrices, its exit gate row and norm gains vectors,
//! and Muon on the matrices with AdamW on the rest lowers the loss.

use model::roles::ParamRole;
use model::{Batch, Model as _};
use ouro::model::Ouro;
use ouro::OuroConfig;

#[test]
fn ouro_declares_its_roles_and_trains_with_a_matrix_rule() {
    let cfg = OuroConfig::tiny();
    // seed: the weights the loss is measured from
    let init = ouro::init::init_weights(&cfg, 3);
    let v = cfg.vocab;
    let x: Vec<u32> = (0..8).map(|i| (i * 5 + 2) % v).collect();
    let y: Vec<u32> = (0..8).map(|i| (i * 5 + 3) % v).collect();
    let m = Ouro::new_train(cfg.clone(), 2, 4, &init);
    let step = |m: &Ouro| {
        m.zero_grads();
        m.set_batch(Batch::Lm { tokens: &x, targets: &y });
        let loss = m.forward();
        m.backward();
        m.poll_wait();
        loss
    };
    let roles = model::conformance_roles::check_param_roles("ouro", &m, step, 5, 1e-2).unwrap();
    let role = |name: &str| roles.iter().find(|p| p.name == name).map(|p| p.role);
    assert_eq!(role("blocks.0.attn.wq.weight"), Some(ParamRole::HiddenMatrix));
    assert_eq!(role("blocks.0.mlp.down.weight"), Some(ParamRole::HiddenMatrix));
    assert_eq!(role("gate.weight"), Some(ParamRole::Vector));
    assert_eq!(role("gate.bias"), Some(ParamRole::Bias));
    assert_eq!(role("tok.weight"), Some(if cfg.tie_embeddings { ParamRole::Tied } else { ParamRole::Embedding }));
}

/// Loop transition blocks (`loop_transition_rank`) declare their eight projections per pass as hidden matrices, and a
/// matrix rule trains the model with them.
#[test]
fn transition_blocks_declare_their_roles_and_train_with_a_matrix_rule() {
    let cfg = OuroConfig { loop_transition_rank: Some(3), ..OuroConfig::tiny() };
    let init = ouro::init::init_weights(&cfg, 3);
    let v = cfg.vocab;
    let x: Vec<u32> = (0..8).map(|i| (i * 5 + 2) % v).collect();
    let y: Vec<u32> = (0..8).map(|i| (i * 5 + 3) % v).collect();
    let m = Ouro::new_train(cfg.clone(), 2, 4, &init);
    let step = |m: &Ouro| {
        m.zero_grads();
        m.set_batch(Batch::Lm { tokens: &x, targets: &y });
        let loss = m.forward();
        m.backward();
        m.poll_wait();
        loss
    };
    let roles = model::conformance_roles::check_param_roles("ouro", &m, step, 5, 1e-2).unwrap();
    for name in ["transitions.0.w_s.weight", "transitions.2.w_b.weight", "transitions.1.r_u.weight"] {
        assert_eq!(roles.iter().find(|p| p.name == name).map(|p| p.role), Some(ParamRole::HiddenMatrix), "{name}");
    }
}
