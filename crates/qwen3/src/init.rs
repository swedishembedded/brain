// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Qwen weight initialization, through the shared [`model::init_spec::InitSpec`] (deterministic for a fixed seed).
//! The default spec is this family's historical recipe, value for value:
//! - RMSNorm gains (`*.weight` ending in `norm`/`ln`, HiRes read and write norms): 1.0
//! - residual projections (`attn.wo.weight`, `mlp.down.weight`, a HiRes `write.weight`): Normal(0, 0.02/sqrt(2*L))
//! - other linear weights, biases and the embedding: Normal(0, 0.02)
//! - LoRA `A`: Normal(0, 0.02); LoRA `B`: 0 (adapter starts as a no-op).

use model::adapter::device::init_of;
use model::adapter::ParamInit;
use model::init_spec::{InitDecls, InitManifest, InitSpec, ParamDecl, InitRole, SharedParam};
use std::collections::HashMap;

use data::rng::Rng;

use crate::config::QwenConfig;

/// True for an RMSNorm gain tensor (initialised to 1.0).
fn is_norm_gain(name: &str) -> bool {
    name == "norm.weight"
        || name.ends_with("ln1.weight")
        || name.ends_with("ln2.weight")
        || name.ends_with("q_norm.weight")
        || name.ends_with("k_norm.weight")
        || name.ends_with("read_norm.weight")
        || name.ends_with("write_norm.weight")
}

/// True for a residual-output projection (GPT-2 scaled init).
fn is_residual_proj(name: &str) -> bool {
    // A HiRes write projection adds the sublayer's output to the (wider) stream.
    name.ends_with("attn.wo.weight") || name.ends_with("mlp.down.weight") || name.ends_with("write.weight")
}

/// Every parameter of `cfg` with its initialization role, in the model's declared order, and the tied head.
pub fn init_decls(cfg: &QwenConfig) -> InitDecls {
    let params = cfg
        .param_list()
        .into_iter()
        .map(|(name, numel)| {
            let role = match () {
                _ if is_norm_gain(&name) => InitRole::Ones,
                _ if init_of(&name) == Some(ParamInit::Zeros) => InitRole::Zeros,
                _ if init_of(&name) == Some(ParamInit::Drawn) => InitRole::Adapter,
                _ if is_residual_proj(&name) => InitRole::ResidualOut,
                _ if name == "tok.weight" => InitRole::Embedding,
                _ if name == "lm_head.weight" => InitRole::Head,
                _ if name.ends_with(".bias") => InitRole::Bias,
                _ => InitRole::Hidden,
            };
            ParamDecl::new(name, numel, role)
        })
        .collect();
    let shared = if cfg.tie_embeddings { vec![SharedParam { name: "tok.weight".to_string(), serves: vec!["lm_head.weight".to_string()] }] } else { Vec::new() };
    InitDecls { params, shared, layers: cfg.n_layers as usize }
}

pub fn init_weights(cfg: &QwenConfig, seed: u64) -> HashMap<String, Vec<f32>> {
    init_weights_where(cfg, seed, &|_| true)
}

/// [`init_weights`] of only the parameters `drawn` selects, in the same
/// order: a caller that supplies the rest (a base checkpoint's tensors) does
/// not draw values it would overwrite, which for a large model is most of a
/// build's host time. A selected parameter's values depend on which ones are
/// selected before it, so they equal [`init_weights`]'s only when every
/// parameter is selected.
pub fn init_weights_where(cfg: &QwenConfig, seed: u64, drawn: &dyn Fn(&str) -> bool) -> HashMap<String, Vec<f32>> {
    InitSpec::default().initialize(&init_decls(cfg), seed, drawn).expect("the default spec is valid").0
}

/// Every parameter of `cfg` drawn by `spec` at `seed`, and the manifest of the draw.
pub fn init_weights_spec(cfg: &QwenConfig, spec: &InitSpec, seed: u64) -> Result<(HashMap<String, Vec<f32>>, InitManifest), String> {
    spec.initialize(&init_decls(cfg), seed, &|_| true)
}

/// The LoRA factors of `cfg` alone - what a fine-tune of an existing base
/// needs, without drawing (and holding) random numbers for every base
/// weight it is about to overwrite: `A` Normal(0, 0.02), `B` zero, so the
/// adapter starts as a no-op. Deterministic for a fixed seed.
pub fn init_adapter_weights(cfg: &QwenConfig, seed: u64) -> HashMap<String, Vec<f32>> {
    let mut rng = Rng::new(seed);
    cfg.param_list()
        .into_iter()
        .filter_map(|(name, numel)| {
            let v = if init_of(&name) == Some(ParamInit::Zeros) {
                vec![0.0; numel]
            } else if init_of(&name) == Some(ParamInit::Drawn) {
                (0..numel).map(|_| (rng.next_gaussian() as f32) * 0.02).collect()
            } else {
                return None;
            };
            Some((name, v))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LoraCfg;

    #[test]
    fn adapter_init_is_the_adapters_alone_and_a_no_op() {
        let cfg = QwenConfig { lora: Some(LoraCfg::attn(2, 4.0)), ..QwenConfig::tiny() };
        let w = init_adapter_weights(&cfg, 5);
        let adapters: Vec<String> = cfg.param_list().into_iter().map(|(n, _)| n).filter(|n| n.contains(".lora_")).collect();
        assert!(!adapters.is_empty());
        let mut names: Vec<&String> = w.keys().collect();
        names.sort();
        let mut want: Vec<&String> = adapters.iter().collect();
        want.sort();
        assert_eq!(names, want, "exactly the adapter tensors, no base weight");
        for (name, v) in &w {
            if name.ends_with(".lora_b") {
                assert!(v.iter().all(|x| *x == 0.0), "{name}: B starts at zero");
            } else {
                assert!(v.iter().any(|x| *x != 0.0), "{name}: A is random");
            }
        }
        assert_eq!(w, init_adapter_weights(&cfg, 5), "deterministic for a seed");
        assert_ne!(w, init_adapter_weights(&cfg, 6), "and different for another");
    }

    /// The default spec draws what this family always drew: one Gaussian per drawn element in declared order,
    /// Normal(0, 0.02) except residual projections at 0.02 / sqrt(2 L), norms one, LoRA B zero.
    #[test]
    fn the_default_spec_is_the_historical_recipe_value_for_value() {
        let cfg = QwenConfig { lora: Some(LoraCfg::attn(2, 4.0)), attn_bias: true, ..QwenConfig::tiny() };
        let mut rng = Rng::new(9);
        let proj = 0.02f32 / ((2.0 * cfg.n_layers as f32).sqrt());
        let w = init_weights(&cfg, 9);
        for (name, numel) in cfg.param_list() {
            let want: Vec<f32> = if is_norm_gain(&name) {
                vec![1.0; numel]
            } else if name.ends_with(".lora_b") {
                vec![0.0; numel]
            } else {
                let s = if is_residual_proj(&name) { proj } else { 0.02 };
                (0..numel).map(|_| (rng.next_gaussian() as f32) * s).collect()
            };
            assert_eq!(w[&name], want, "{name}");
        }
    }
}
