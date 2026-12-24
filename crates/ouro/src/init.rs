// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements deterministic initialization for recurrent-depth
// transformer training for its clients. If your team needs expertise in
// reproducing a looped model's initialization or gradient behaviour then you
// can procure our services by sending an email to info@swedishembedded.com.

//! Deterministic weight initialization for from-scratch configs and the gradient check, through the shared
//! [`model::init_spec::InitSpec`]. Under the default spec norm gains are 1, the gate bias is 0 (so every pass
//! starts with exit probability 1/2), residual-output projections are scaled by `1/sqrt(2L)`, a loop transition
//! block's readouts are zero (it starts as the identity), and everything else is `Normal(0, 0.02)` - the same recipe
//! the other decoders use.

use std::collections::HashMap;

use model::init_spec::{InitDecls, InitManifest, InitSpec, ParamDecl, InitRole, SharedParam};

use crate::config::OuroConfig;

fn is_norm_gain(name: &str) -> bool {
    name == "norm.weight"
        || name.ends_with("ln1.weight")
        || name.ends_with("ln1_2.weight")
        || name.ends_with("ln2.weight")
        || name.ends_with("ln2_2.weight")
}

fn is_residual_proj(name: &str) -> bool {
    name.ends_with("attn.wo.weight") || name.ends_with("mlp.down.weight")
}

/// Every parameter of `cfg` with its initialization role, in the model's declared order, and the tied head.
pub fn init_decls(cfg: &OuroConfig) -> InitDecls {
    let params = cfg
        .param_list()
        .into_iter()
        .map(|(name, numel)| {
            let role = match () {
                _ if is_norm_gain(&name) => InitRole::Ones,
                _ if name == "gate.bias" => InitRole::Zeros,
                // A loop transition block's readouts start at zero, so the block starts as the identity.
                _ if name.starts_with("transitions.") && model::helix::is_readout(&name) => InitRole::Zeros,
                _ if is_residual_proj(&name) => InitRole::ResidualOut,
                _ if name == "tok.weight" => InitRole::Embedding,
                _ if name == "lm_head.weight" => InitRole::Head,
                _ => InitRole::Hidden,
            };
            ParamDecl::new(name, numel, role)
        })
        .collect();
    let shared = if cfg.tie_embeddings { vec![SharedParam { name: "tok.weight".to_string(), serves: vec!["lm_head.weight".to_string()] }] } else { Vec::new() };
    InitDecls { params, shared, layers: cfg.n_layers as usize }
}

pub fn init_weights(cfg: &OuroConfig, seed: u64) -> HashMap<String, Vec<f32>> {
    InitSpec::default().initialize(&init_decls(cfg), seed, &|_| true).expect("the default spec is valid").0
}

/// Every parameter of `cfg` drawn by `spec` at `seed`, and the manifest of the draw.
pub fn init_weights_spec(cfg: &OuroConfig, spec: &InitSpec, seed: u64) -> Result<(HashMap<String, Vec<f32>>, InitManifest), String> {
    spec.initialize(&init_decls(cfg), seed, &|_| true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initialization_is_deterministic_and_complete() {
        let cfg = OuroConfig::tiny();
        let a = init_weights(&cfg, 7);
        let b = init_weights(&cfg, 7);
        assert_eq!(a, b);
        assert_eq!(a.len(), cfg.param_list().len());
        assert!(a["norm.weight"].iter().all(|v| *v == 1.0));
        assert_eq!(a["gate.bias"], vec![0.0]);
    }
}
