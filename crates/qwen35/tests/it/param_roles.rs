// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining hybrid linear-attention language models with shape-aware
// optimizers for its clients. If your team needs expertise in per-tensor optimizer policies then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec (PT-B11): the hybrid Qwen3.5 decoder declares its parameter roles, so a matrix rule trains it: the roles cover
//! exactly what it trains (`model::conformance_roles`), every linear of its manifest (gated delta-net and attention
//! projections, MLP) is a hidden matrix, its other tensors (gains, convolution taps, decay parameters) are
//! element-wise, and Muon on the matrices with AdamW on the rest lowers the loss.

use model::roles::ParamRole;
use qwen35::config::Qwen35Config;
use qwen35::model::{pipelines, Qwen35};

#[brain_testutil::test]
fn qwen35_declares_its_roles_and_trains_with_a_matrix_rule() {
    let cfg = Qwen35Config::tiny();
    let t = cfg.block_size;
    // seed: the weights the loss is measured from
    let init = qwen35::init::init_weights(&cfg, 7);
    let x: Vec<u32> = (0..t).map(|i| (i * 3 + 1) % cfg.vocab).collect();
    let y: Vec<u32> = (0..t).map(|i| (i * 3 + 2) % cfg.vocab).collect();
    let m = Qwen35::new_train_on(gpu_core::testgpu::dev(pipelines()), cfg.clone(), 1, t, &init);
    let step = |m: &Qwen35| {
        m.zero_grads();
        m.set_batch(&x, &y);
        let loss = m.forward();
        m.backward();
        m.poll_wait();
        loss
    };
    let roles = model::conformance_roles::check_param_roles("qwen35", &m, step, 5, 1e-2).unwrap();
    let linears = cfg.linears();
    assert!(!linears.is_empty());
    for (name, _, _) in &linears {
        assert_eq!(roles.iter().find(|p| &p.name == name).map(|p| p.role), Some(ParamRole::HiddenMatrix), "{name}");
    }
    let elementwise = roles.iter().filter(|p| p.role == ParamRole::Vector && !p.name.ends_with("ln1.weight") && !p.name.ends_with("ln2.weight") && p.name != "norm.weight").count();
    assert!(elementwise > 0, "the gated delta-net's own tensors are element-wise");
}
