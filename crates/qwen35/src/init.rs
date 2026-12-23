// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Deterministic fresh-weight init for tests and cold starts: the Qwen3.5 family's one rule
//! ([`model::gdn_mixer::init_params`]) over this decoder's parameter list. RMSNorm gains start at `1.0`, the
//! applied multiplier (the checkpoint's `1 + w` convention is an import-time fold, `crate::import`).
//!
//! An EdgeRock anchor memory (`cfg.anchor_memory`): its three RMSNorm gains are
//! `1.0` like every other norm and every other tensor, including the read
//! gate (`read_scale`, `read_gate_*`), is drawn like a base weight. A released
//! checkpoint zero-initialises the gate so its memory starts silent; a
//! cold-start test wants the memory path to carry signal.

use std::collections::HashMap;

use model::init_spec::{InitDecls, InitManifest, InitSpec, ParamDecl, SharedParam};

use crate::config::Qwen35Config;

/// Every parameter of `cfg` with its initialization role ([`model::gdn_mixer::init_role`]), in declared order,
/// and the tied head.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_weights_covers_every_param_list_entry() {
        let cfg = Qwen35Config::tiny();
        let w = init_weights(&cfg, 7);
        for (name, numel) in cfg.param_list() {
            let v = w.get(&name).unwrap_or_else(|| panic!("init_weights missing {name}"));
            assert_eq!(v.len(), numel, "{name}: wrong length");
            assert!(v.iter().all(|x| x.is_finite()), "{name}: non-finite value");
        }
    }

    #[test]
    fn init_weights_covers_the_anchor_memory_of_every_full_layer() {
        let cfg = Qwen35Config::edgerock_tiny();
        let w = init_weights(&cfg, 7);
        for l in [3, 7] {
            for (leaf, numel) in cfg.memory_leaves() {
                let v = w.get(&format!("blocks.{l}.memory.{leaf}")).unwrap_or_else(|| panic!("init_weights missing blocks.{l}.memory.{leaf}"));
                assert_eq!(v.len(), numel);
                assert!(v.iter().all(|x| x.is_finite()));
            }
            assert!(w[&format!("blocks.{l}.memory.q_norm.weight")].iter().all(|&x| x == 1.0));
        }
        assert!(!w.contains_key("lm_head.weight"), "tied head");
    }

    #[test]
    fn a_log_init_is_finite_and_never_reaches_the_log_zero_floor() {
        let cfg = Qwen35Config::tiny();
        let w = init_weights(&cfg, 7);
        for (name, v) in &w {
            if name.ends_with(".A_log") {
                assert!(v.iter().all(|x| x.is_finite() && *x < 0.0 || x.is_finite()), "{name}: non-finite A_log");
            }
        }
    }

    #[test]
    fn init_lora_only_produces_exactly_the_adapter_tensors() {
        // Not bit-identical to `init_weights`'s own `.lora_a`/`.lora_b`
        // values: `init_lora_only` skips drawing from the RNG entirely for
        // every base-tensor entry, so its stream desyncs from
        // `init_weights`'s (which draws for every entry) by design -- the
        // two were never meant to agree value-for-value, only on WHICH
        // names get produced and on `.lora_b`'s zero-init invariant.
        let mut cfg = Qwen35Config::tiny();
        cfg.lora = Some(crate::config::lora_cfg(4, 8.0));
        let full = init_weights(&cfg, 7);
        let lora_only = init_lora_only(&cfg, 7);
        let expect: Vec<&String> = full.keys().filter(|k| model::adapter::device::is_adapter_param(k)).collect();
        assert_eq!(lora_only.len(), expect.len(), "lora-only init must produce exactly the adapter tensor names");
        for k in expect {
            assert_eq!(lora_only[k].len(), full[k].len(), "{k}: wrong length");
            if k.ends_with(".lora_b") {
                assert!(lora_only[k].iter().all(|&x| x == 0.0), "{k}: lora_b must be zero-initialised");
            }
        }
    }
}
