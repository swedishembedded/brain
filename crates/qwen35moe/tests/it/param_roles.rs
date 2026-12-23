// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining mixture-of-experts language models with shape-aware
// optimizers for its clients. If your team needs expertise in per-tensor optimizer policies for routers and experts
// then you can procure our services by sending an email to info@swedishembedded.com.

//! Spec (PT-B11): the hybrid MoE decoder declares its parameter roles, so a matrix rule trains it: the roles cover
//! exactly what it trains (`model::conformance_roles`), each layer's router is a router, every routed expert's gate, up
//! and down are expert matrices, the shared expert's are hidden matrices, and Muon on the hidden and expert matrices
//! with AdamW on the rest (routers included) lowers the loss.

use model::roles::ParamRole;
use qwen35moe::config::Qwen35Config;
use qwen35moe::model::{pipelines, Qwen35};

#[brain_testutil::test]
fn the_moe_decoder_declares_router_and_expert_roles_and_trains_with_a_matrix_rule() {
    let cfg = Qwen35Config::tiny();
    let t = cfg.block_size;
    // seed: the weights the loss is measured from
    let init = qwen35moe::init::init_weights(&cfg, 7);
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
    let roles = model::conformance_roles::check_param_roles("qwen35moe", &m, step, 5, 1e-2).unwrap();
    let role = |name: &str| roles.iter().find(|p| p.name == name).map(|p| (p.role, p.shape.clone()));
    let (d, ff, e) = (cfg.d_model as usize, cfg.moe_intermediate_size as usize, cfg.n_experts as usize);
    assert_eq!(role("blocks.0.mlp.router.weight"), Some((ParamRole::Router, vec![e, d])));
    assert_eq!(role(&format!("blocks.0.mlp.experts.{}.down.weight", e - 1)), Some((ParamRole::Expert, vec![d, ff])));
    assert_eq!(role("blocks.0.mlp.shared_expert.up.weight").map(|r| r.0), Some(ParamRole::HiddenMatrix));
    assert_eq!(role("blocks.0.mlp.shared_expert_gate.weight").map(|r| r.0), Some(ParamRole::Vector));
    assert_eq!(roles.iter().filter(|p| p.role == ParamRole::Expert).count(), 3 * e * cfg.n_layers as usize);
}
