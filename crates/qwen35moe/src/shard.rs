// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Qwen35 implements the generic [`model::Shardable`] seam so the shared
//! [`model::Pipeline`] can pipeline-parallel it across GPUs. All the heavy
//! lifting — the layer-range parameterisation of the forward/backward graph
//! and the cross-stage residual/gradient boundary buffers — lives in
//! [`crate::model`]; this file just wires those onto the trait. Mirrors
//! `qwen3::shard`'s shape exactly (see that file for the reasoning behind
//! each method).
//!
//! `tok.weight`/`lm_head.weight` are **untied** for this model
//! (`Qwen35Config::tie_embeddings` is `false` in both [`Qwen35Config::tiny`]
//! and the real [`Qwen35Config::qwen35_35b_a3b`] shape — confirmed by
//! reading `Qwen35Config::head_weight`, which only returns `"tok.weight"`
//! when `tie_embeddings` is set), so [`Shardable::replicated_params`]
//! reports nothing to sum — the same untied branch `qwen3::Qwen`'s own impl
//! takes when its head weight isn't the tied embedding.

use model::{Shard, ShardCost, Shardable};

use crate::config::{LayerType, Qwen35Config};
use crate::model::Qwen35;

impl Shardable for Qwen35 {
    fn shard_cost(cfg: &Qwen35Config, b: u32, t: u32) -> ShardCost {
        let d = cfg.d_model as f64;
        let vocab = cfg.vocab as f64;

        // MoE sublayer: identical on every layer regardless of mixer type
        // (`Qwen35Config::param_list`'s own doc: "MoE: every layer, both
        // mixer types") — and, at 256 experts, the dominant cost by a wide
        // margin over either mixer, so this is what `plan_balanced`'s
        // memory-balancing actually has to get right.
        let n_experts = cfg.n_experts as f64;
        let ff = cfg.moe_intermediate_size as f64;
        let sff = cfg.shared_expert_intermediate_size as f64;
        let cost_moe = n_experts * d          // router
            + n_experts * 3.0 * ff * d         // experts (gate+up+down)
            + 3.0 * sff * d                     // shared expert (gate+up+down)
            + d; // shared_expert_gate
        let cost_ln = 2.0 * d; // ln1 + ln2, both layer types

        // `plan_balanced`'s cost model is a single scalar per layer (its DP
        // treats every layer as identical cost — see `model::shard::ShardCost`'s
        // own doc), so the alternating GDN/GQA mixer cost is folded into one
        // frequency-weighted average; the (layer-uniform) MoE cost dominates
        // regardless of how that average comes out.
        let types = cfg.layer_types();
        let count = |ty: LayerType| types.iter().filter(|t| **t == ty).count();
        let mixer_avg = model::gdn_mixer::mean_mixer_params(&cfg.gdn_widths(), &cfg.gqa_widths(), count(LayerType::Linear), count(LayerType::Full));
        let per_layer = mixer_avg + cost_moe + cost_ln;

        // tok.weight / lm_head.weight: untied (see this module's own doc), so
        // each is its own vocab*d tensor — mirrors `qwen3::shard`'s own
        // "both endpoints carry ~vocab*d" sizing regardless of tie state.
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
