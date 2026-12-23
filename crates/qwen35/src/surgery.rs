// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for growing and carving trained
// hybrid decoders without leaving their own checkpoint layout for its clients.
// If your team needs expertise in model growth and mixture-of-experts surgery
// then you can procure our services by sending an email to
// info@swedishembedded.com.

//! What the Qwen3.5 dense decoder declares for weight surgery and growth ([`model::surgery::SurgeryGraph`]), over its
//! brain-format checkpoint (the names of [`Qwen35Config::param_list`], the keys of [`Qwen35Config::to_json`]): every
//! MLP's hidden channels, the multi-token head's included (one `intermediate_size` for all of them), and the text
//! vocabulary. It declares no layer stack: a layer's mixer (Gated DeltaNet or full attention) follows from its index
//! and `full_attention_interval`, so inserting or removing a layer would change the kind of every layer after it. A
//! LoRA configuration is refused.

use model::surgery::{Axis, ChannelDim, ConfigWidth, Lines, SurgeryGraph, Vocabulary};

use crate::config::Qwen35Config;

/// The SwiGLU MLP under `prefix` (`blocks.3.`), `width` hidden channels counted by config `key`.
fn mlp_dim(prefix: &str, width: usize, key: &str) -> ChannelDim {
    let p = |s: &str| format!("{prefix}{s}");
    ChannelDim {
        name: p("mlp"),
        width,
        keys: vec![ConfigWidth::new(key, 1)],
        lines: vec![Lines::new(p("mlp.gate.weight"), Axis::Rows, 1), Lines::new(p("mlp.up.weight"), Axis::Rows, 1), Lines::new(p("mlp.down.weight"), Axis::Cols, 1)],
        masks: vec![p("mlp.down.weight")],
    }
}

/// The graph of a checkpoint of `cfg`.
pub fn graph(cfg: &Qwen35Config) -> Result<SurgeryGraph, String> {
    if cfg.lora.is_some() {
        return Err("qwen35 surgery: a LoRA configuration declares no surgery graph (fold the adapter first)".into());
    }
    let ff = cfg.intermediate_size as usize;
    let mut dims: Vec<ChannelDim> = (0..cfg.n_layers).map(|l| mlp_dim(&format!("blocks.{l}."), ff, "intermediate_size")).collect();
    if cfg.mtp {
        dims.push(mlp_dim("mtp.layers.0.", ff, "intermediate_size"));
    }
    let mut tables = vec!["tok.weight".to_string()];
    if !cfg.tie_embeddings {
        tables.push("lm_head.weight".into());
    }
    let vocab = Vocabulary { name: "text".into(), size: cfg.vocab as usize, key: "vocab_size".into(), tables, ids: Vec::new() };
    Ok(SurgeryGraph { dims, vocabularies: vec![vocab], ..SurgeryGraph::default() })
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
