// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for growing and carving trained
// decoders without leaving their own checkpoint layout for its clients. If
// your team needs expertise in model growth and structural compression then
// you can procure our services by sending an email to info@swedishembedded.com.

//! What qwen3 declares for weight surgery and growth ([`model::surgery::SurgeryGraph`]), over its brain-format
//! checkpoint (the names and config keys of [`QwenConfig::param_list`] and [`QwenConfig::to_json`], what the trainer
//! saves): per layer the MLP's hidden channels (`d_ff`) and the attention's KV groups with their query heads
//! (`n_kv_heads`, `n_heads`), the layer stack (`n_layers`, a layer writing the stream through `attn.wo` and
//! `mlp.down`) and the text vocabulary (`vocab_size`: the embedding and an untied head). A LoRA configuration is
//! refused: its frozen base and factors are an adapter's, not a checkpoint's to reshape.

use model::surgery::{Axis, ChannelDim, ConfigWidth, LayerStack, Lines, SurgeryGraph, Vocabulary};

use crate::config::QwenConfig;

/// The graph of a checkpoint of `cfg`.
pub fn graph(cfg: &QwenConfig) -> Result<SurgeryGraph, String> {
    if cfg.lora.is_some() {
        return Err("qwen3 surgery: a LoRA configuration declares no surgery graph (fold the adapter first)".into());
    }
    let (hd, per_group) = (cfg.head_dim as usize, (cfg.n_heads / cfg.n_kv_heads) as usize);
    let mut dims = Vec::new();
    for l in 0..cfg.n_layers as usize {
        let p = |s: &str| format!("blocks.{l}.{s}");
        dims.push(ChannelDim {
            name: p("mlp"),
            width: cfg.d_ff as usize,
            keys: vec![ConfigWidth::new("d_ff", 1)],
            lines: vec![Lines::new(p("mlp.gate.weight"), Axis::Rows, 1), Lines::new(p("mlp.up.weight"), Axis::Rows, 1), Lines::new(p("mlp.down.weight"), Axis::Cols, 1)],
            masks: vec![p("mlp.down.weight")],
        });
        let mut lines = vec![Lines::new(p("attn.wq.weight"), Axis::Rows, per_group * hd), Lines::new(p("attn.wk.weight"), Axis::Rows, hd), Lines::new(p("attn.wv.weight"), Axis::Rows, hd)];
        if cfg.attn_bias {
            lines.extend([Lines::new(p("attn.wq.bias"), Axis::Rows, per_group * hd), Lines::new(p("attn.wk.bias"), Axis::Rows, hd), Lines::new(p("attn.wv.bias"), Axis::Rows, hd)]);
        }
        lines.push(Lines::new(p("attn.wo.weight"), Axis::Cols, per_group * hd));
        dims.push(ChannelDim {
            name: p("attn"),
            width: cfg.n_kv_heads as usize,
            keys: vec![ConfigWidth::new("n_kv_heads", 1), ConfigWidth::new("n_heads", per_group)],
            lines,
            masks: vec![p("attn.wo.weight")],
        });
    }
    let stack = LayerStack { name: "layers".into(), prefix: "blocks.".into(), count: cfg.n_layers as usize, key: "n_layers".into(), outputs: vec!["attn.wo.weight".into(), "mlp.down.weight".into()], lists: Vec::new() };
    let mut tables = vec!["tok.weight".to_string()];
    if !cfg.tie_embeddings {
        tables.push("lm_head.weight".into());
    }
    let vocab = Vocabulary { name: "text".into(), size: cfg.vocab as usize, key: "vocab_size".into(), tables, ids: Vec::new() };
    Ok(SurgeryGraph { dims, stacks: vec![stack], vocabularies: vec![vocab], ..SurgeryGraph::default() })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every tensor the graph names is a parameter of the configuration, holding whole channels of its dimension.
    #[test]
    fn the_graph_names_the_configurations_own_tensors() {
        let cfg = QwenConfig { tie_embeddings: false, attn_bias: true, ..QwenConfig::tiny() };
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
