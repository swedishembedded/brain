// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for growing and carving trained
// hybrid decoders without leaving their own checkpoint layout for its clients.
// If your team needs expertise in model growth and mixture-of-experts surgery
// then you can procure our services by sending an email to
// info@swedishembedded.com.

//! What the Qwen3.5 MoE decoder declares for weight surgery and growth ([`model::surgery::SurgeryGraph`]), over its
//! brain-format checkpoint (the names of [`Qwen35Config::param_list`], the keys of [`Qwen35Config::to_json`]): per
//! layer the routed experts with their router rows (`num_experts`), each expert's hidden channels
//! (`moe_intermediate_size`), the shared expert's (`shared_expert_intermediate_size`), and the text vocabulary. Like
//! the dense decoder it declares no layer stack (a layer's mixer follows from its index). A LoRA configuration is
//! refused.

use model::surgery::{Axis, ChannelDim, ConfigWidth, Lines, RoutedExperts, SurgeryGraph, Vocabulary};

use crate::config::Qwen35Config;

/// A SwiGLU block named `name` whose three linears are `{base}{gate,up,down}.weight`.
fn swiglu(name: String, base: &str, width: usize, key: &str) -> ChannelDim {
    let t = |s: &str| format!("{base}{s}.weight");
    ChannelDim {
        name,
        width,
        keys: vec![ConfigWidth::new(key, 1)],
        lines: vec![Lines::new(t("gate"), Axis::Rows, 1), Lines::new(t("up"), Axis::Rows, 1), Lines::new(t("down"), Axis::Cols, 1)],
        masks: vec![t("down")],
    }
}

/// The graph of a checkpoint of `cfg`.
pub fn graph(cfg: &Qwen35Config) -> Result<SurgeryGraph, String> {
    if cfg.lora.is_some() {
        return Err("qwen35moe surgery: a LoRA configuration declares no surgery graph (fold the adapter first)".into());
    }
    let (ff, sff) = (cfg.moe_intermediate_size as usize, cfg.shared_expert_intermediate_size as usize);
    let (mut dims, mut experts) = (Vec::new(), Vec::new());
    for l in 0..cfg.n_layers {
        for e in 0..cfg.n_experts {
            dims.push(swiglu(format!("blocks.{l}.mlp.experts.{e}"), &format!("blocks.{l}.mlp.experts.{e}."), ff, "moe_intermediate_size"));
        }
        dims.push(swiglu(format!("blocks.{l}.mlp.shared_expert"), &format!("blocks.{l}.mlp.shared_expert."), sff, "shared_expert_intermediate_size"));
        experts.push(RoutedExperts {
            name: format!("blocks.{l}.mlp"),
            experts: cfg.n_experts as usize,
            key: "num_experts".into(),
            router: format!("blocks.{l}.mlp.router.weight"),
            tensors: ["gate", "up", "down"].iter().map(|s| format!("blocks.{l}.mlp.experts.{{e}}.{s}.weight")).collect(),
        });
    }
    let mut tables = vec!["tok.weight".to_string()];
    if !cfg.tie_embeddings {
        tables.push("lm_head.weight".into());
    }
    let vocab = Vocabulary { name: "text".into(), size: cfg.vocab as usize, key: "vocab_size".into(), tables, ids: Vec::new() };
    Ok(SurgeryGraph { dims, vocabularies: vec![vocab], experts, ..SurgeryGraph::default() })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every tensor the graph names is a parameter of the configuration, holding whole channels of its dimension.
    #[test]
    fn the_graph_names_the_configurations_own_tensors() {
        let cfg = Qwen35Config::tiny();
        let params: std::collections::HashMap<String, usize> = cfg.param_list().into_iter().collect();
        let g = graph(&cfg).unwrap();
        assert!(!g.dims.is_empty() && !g.vocabularies.is_empty());
        for d in &g.dims {
            for l in &d.lines {
                let numel = params.get(&l.tensor).unwrap_or_else(|| panic!("{}: {} is not a parameter", d.name, l.tensor));
                assert!(numel.is_multiple_of(d.width * l.block), "{}: {} does not hold {} channels of {}", d.name, l.tensor, d.width, l.block);
            }
        }
        for v in &g.vocabularies {
            assert!(v.tables.iter().all(|t| params[t].is_multiple_of(v.size)), "{}", v.name);
        }
        for e in &g.experts {
            assert!(params[&e.router].is_multiple_of(e.experts));
            assert!((0..e.experts).all(|x| e.tensors.iter().all(|t| params.contains_key(&t.replace("{e}", &x.to_string())))));
        }
        for s in &g.stacks {
            assert!(params.keys().any(|n| n.starts_with(&format!("{}{}.", s.prefix, s.count - 1))));
        }
    }
}
