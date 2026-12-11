// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for proving training code on configurations small enough to differentiate
// numerically for its clients. If your team needs expertise in gradient checks of large models then you can procure
// our services by sending an email to info@swedishembedded.com.

//! A Qwen4 text decoder small enough for an `f64` finite-difference check of every parameter, with every part of the
//! real one: a PLE layer, Gated DeltaNet layers, a QSA layer whose indexer selects (a budget of two groups of two
//! tokens, so every query past the sixth token reads a strict subset), and the MoE with its shared expert. Weights are
//! drawn from a seed; the N-gram table is a function of the row id, read row by row like the release's.

use std::collections::BTreeMap;

use data::rng::Lcg;
use serde_json::json;

use super::params::{held_params, Params};
use crate::config::Qwen4Config;
use crate::weights::Weights;

/// The configuration: hidden size 16, two streams, layers GDN (with PLE), QSA, GDN; vocabulary 32.
pub fn config() -> Qwen4Config {
    config_with_streams(2)
}

/// [`config`] with `hc` residual streams (the release carries four).
pub fn config_with_streams(hc: usize) -> Qwen4Config {
    Qwen4Config::from_json_checked(&config_file(hc).to_string()).unwrap_or_else(|e| panic!("the synthetic qwen4exp configuration: {e}"))
}

/// The `config.json` of [`config_with_streams`].
pub fn config_file(hc: usize) -> serde_json::Value {
    let text = json!({
        "hidden_size": 16, "num_hidden_layers": 3,
        "layer_types": ["linear_attention", "full_attention", "linear_attention"],
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8, "partial_rotary_factor": 0.5,
        "rope_parameters": {"rope_theta": 10000.0, "mrope_section": [1, 1, 0], "mrope_interleaved": true},
        "linear_num_key_heads": 1, "linear_num_value_heads": 2, "linear_key_head_dim": 4, "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 8, "shared_expert_intermediate_size": 8,
        "hc_count": hc, "hc_lowrank": 4,
        "indexer_budget": 4, "indexer_compress_ratio": 2, "indexer_head_dim": 8, "indexer_kv_heads": 1, "indexer_n_heads": 2,
        "ple_layer_ids": [1], "ple_embed_dim": 8, "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 2,
        "ngram_vocab_size_base": 50, "make_ngram_vocab_size_divisible_by": 8, "split_ngram_parts": 2,
        "mtp": {"hybrid": true, "layer_types": [], "num_hidden_layers": 0, "rope_theta": 10000.0},
        "mtp_use_dedicated_embeddings": false, "output_gate_type": "sigmoid",
        "vocab_size": 32, "eos_token_id": 31, "rms_norm_eps": 1e-6, "max_position_embeddings": 64,
        "tie_word_embeddings": false
    });
    json!({"model_type": "qwen4_moe", "text_config": text})
}

/// Every parameter the trainer holds, drawn from `seed`: matrices uniform in `+-1/sqrt(in)` (times two, so the gates
/// and the routing are not all near their midpoints), zero-centred norm gains and the GDN norm near their identity,
/// `A_log` and `dt_bias` in the reference's ranges.
pub fn params(cfg: &Qwen4Config, seed: u64) -> Params<f32> {
    let mut rng = Lcg::new(seed);
    let mut out = BTreeMap::new();
    for (name, shape, zero_centred) in held_params(cfg).unwrap_or_else(|e| panic!("{e}")) {
        let n: usize = shape.iter().product();
        let v = if zero_centred {
            rng.vec_scaled(n, 0.2)
        } else if name.ends_with("linear_attn.norm.weight") {
            (0..n).map(|_| 1.0 + rng.scaled(0.2)).collect()
        } else if name.ends_with("A_log") {
            (0..n).map(|_| rng.scaled(1.0)).collect()
        } else if name.ends_with("dt_bias") || name.ends_with("conv1d.weight") || name.contains(".ple.norm_") {
            rng.vec_scaled(n, 0.5)
        } else {
            let inn = *shape.last().unwrap_or(&1);
            rng.vec_scaled(n, 2.0 / (inn as f32).sqrt())
        };
        out.insert(name, v);
    }
    Params::new(out)
}

/// The N-gram table of every PLE layer: row `r` of layer `l` a fixed function of `(l, r)`, never stored.
pub struct Table {
    pub row_len: usize,
}

impl Table {
    pub fn of(cfg: &Qwen4Config) -> Table {
        let p = &cfg.text.ple;
        Table { row_len: p.embed_dim / ((p.ngram_size - 1) * p.heads_per_ngram) }
    }
}

impl Weights for Table {
    fn numel(&self, name: &str) -> Result<u64, String> {
        Err(format!("{name}: the synthetic table serves rows only"))
    }

    fn read(&self, name: &str, _start: u64, _len: u64) -> Result<Vec<f32>, String> {
        Err(format!("{name}: the synthetic table serves rows only"))
    }

    fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
        let mut out = Vec::with_capacity(rows.len() * self.row_len);
        for &r in rows {
            let mut rng = Lcg::new(r.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ layer as u64);
            out.extend(rng.vec(self.row_len));
        }
        Ok(out)
    }
}
