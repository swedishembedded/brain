// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Qwen35 implements the generic [`model::Shardable`] seam so the shared
//! [`model::Pipeline`] can pipeline-parallel it across GPUs. All the heavy
//! lifting - the layer-range parameterisation of the forward/backward graph
//! and the cross-stage residual/gradient boundary buffers - lives in
//! [`crate::model`]; this file just wires those onto the trait. Mirrors
//! `qwen35moe::shard`'s shape exactly (see that file for the reasoning
//! behind each method).
//!
//! `tok.weight`/`lm_head.weight` are **untied** for this model
//! (`Qwen35Config::tie_embeddings` is `false` in both [`Qwen35Config::tiny`]
//! and the real [`Qwen35Config::qwen38_27b`] shape), so
//! [`Shardable::replicated_params`] reports nothing to sum. `cfg.mtp`
//! requires a whole shard (`Qwen35::new_impl_on`'s own assert) - the MTP
//! head needs `res[n_layers]` and the shared `lm_head`, both only valid on a
//! whole shard; pipeline-sharding a model with MTP enabled panics loudly at
//! construction rather than silently producing a wrong MTP loss.

use model::{Shard, ShardCost, Shardable};

use crate::config::{LayerType, Qwen35Config};
use crate::model::Qwen35;

impl Shardable for Qwen35 {
    fn shard_cost(cfg: &Qwen35Config, b: u32, t: u32) -> ShardCost {
        let d = cfg.d_model as f64;
        let vocab = cfg.vocab as f64;

        // Dense SwiGLU MLP: identical on every layer regardless of mixer
        // type (`Qwen35Config::param_list`'s own doc) - no MoE experts/
        // router here, unlike qwen35moe.
        let ff = cfg.intermediate_size as f64;
        let cost_mlp = 3.0 * ff * d; // gate + up + down
        let cost_ln = 2.0 * d; // ln1 + ln2, both layer types

        // `plan_balanced`'s cost model is a single scalar per layer (its DP
        // treats every layer as identical cost), so the alternating GDN/GQA
        // mixer cost is folded into one frequency-weighted average.
        let types = cfg.layer_types();
        let count = |ty: LayerType| types.iter().filter(|t| **t == ty).count();
        let mixer_avg = model::gdn_mixer::mean_mixer_params(&cfg.gdn_widths(), &cfg.gqa_widths(), count(LayerType::Linear), count(LayerType::Full));
        let per_layer = mixer_avg + cost_mlp + cost_ln;

        // tok.weight / lm_head.weight: untied (see this module's own doc),
        // so each is its own vocab*d tensor.
        ShardCost {
            n_layers: cfg.n_layers as usize,
            per_layer,
            embed: vocab * d,
            head: vocab * d,
            boundary_words: (b * t) as usize * cfg.d_model as usize,
        }
    }

    fn new_shard(cfg: Qwen35Config, b: u32, t: u32, init: &std::collections::HashMap<String, Vec<f32>>, shard: Shard) -> Qwen35 {
        Qwen35::new_shard(cfg, b, t, init, shard)
    }

    fn replicated_params(&self) -> Vec<String> {
        if self.cfg.head_weight() == "tok.weight" {
            vec!["tok.weight".to_string()]
        } else {
            Vec::new()
        }
    }

    fn run_forward_stage(&self) -> Option<f32> {
        if self.shard.head {
            Some(self.forward())
        } else {
            self.run_forward();
            None
        }
    }
    fn run_backward_stage(&self) {
        self.backward();
    }
    fn read_out_res(&self) -> Vec<f32> {
        Qwen35::read_out_res(self)
    }
    fn write_in_res(&self, data: &[f32]) {
        Qwen35::write_in_res(self, data)
    }
    fn read_in_dres(&self) -> Vec<f32> {
        Qwen35::read_in_dres(self)
    }
    fn write_out_dres(&self, data: &[f32]) {
        Qwen35::write_out_dres(self, data)
    }
}
