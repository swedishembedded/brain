// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Deterministic fresh-weight init for tests and cold starts: the Qwen3.5 family's one rule
//! ([`model::gdn_mixer::init_params`]) over this decoder's parameter list. RMSNorm gains start at `1.0`, the
//! applied multiplier (the checkpoint's `1 + w` convention is an import-time fold, `crate::import`).

use std::collections::HashMap;

use model::init_spec::{InitDecls, InitManifest, InitSpec, ParamDecl, SharedParam};

use crate::config::Qwen35Config;

/// Every parameter of `cfg` with its initialization role ([`model::gdn_mixer::init_role`]: experts and the shared
/// expert like a dense MLP, the router a router), in declared order, and the tied head.
pub fn init_decls(cfg: &Qwen35Config) -> InitDecls {
    let params = cfg
        .param_list()
        .into_iter()
        .map(|(name, numel)| {
            let role = model::gdn_mixer::init_role(&name);
            ParamDecl::new(name, numel, role)
        })
        .collect();
    let shared = if cfg.tie_embeddings { vec![SharedParam { name: "tok.weight".to_string(), serves: vec!["lm_head.weight".to_string()] }] } else { Vec::new() };
    InitDecls { params, shared, layers: cfg.n_layers as usize }
}

/// A from-scratch model's weights: every parameter of `cfg` drawn by `spec` at `seed`, and the manifest of the draw.
/// [`init_weights`] stays the test filler (uniform draws from [`data::rng::Lcg`]).
pub fn init_weights_spec(cfg: &Qwen35Config, spec: &InitSpec, seed: u64) -> Result<(HashMap<String, Vec<f32>>, InitManifest), String> {
    spec.initialize(&init_decls(cfg), seed, &|_| true)
}

/// Every tensor of `cfg`'s parameter list, fresh ([`model::gdn_mixer::init_params`], the family's one init).
pub fn init_weights(cfg: &Qwen35Config, seed: u64) -> HashMap<String, Vec<f32>> {
    model::gdn_mixer::init_params(cfg.param_list(), seed)
}

/// Like [`init_weights`] but ONLY the `.lora_a`/`.lora_b` adapter tensors, every base tensor skipped
/// ([`model::adapter::device::init_adapters`]): a real-weight LoRA run merges real weights into this map, so a
/// second full-size random base copy is never allocated.
pub fn init_lora_only(cfg: &Qwen35Config, seed: u64) -> HashMap<String, Vec<f32>> {
    model::adapter::device::init_adapters(cfg.param_list(), seed, 0.02)
}
