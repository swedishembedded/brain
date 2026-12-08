// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The adapter sites of a Qwen3.5 mixture-of-experts config: the nine linears
//! a LoRA may correct (`crate::config::lora_targets`). A Gated-DeltaNet layer
//! has `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a` and `out_proj`; a
//! full-attention layer has `q_proj`, `k_proj`, `v_proj` and `o_proj`. The
//! router, the routed experts and the shared expert are not adapter sites
//! (hundreds of tiny linears per layer, and a router whose logits an adapter
//! would have to leave alone). The dimensions are the ones
//! `Qwen35Config::param_list` gives an adapter's `.lora_a`/`.lora_b`.
//!
//! Swedish Embedded AB implements solutions for loading and serving adapters
//! across model families without a loader per architecture, for its clients.
//! If your team needs expertise in parameter-efficient fine-tuning
//! infrastructure you can procure our services by sending an email to
//! info@swedishembedded.com.

use model::adapter::sites::LoraSites;
use model::adapter::{LinearSite, TargetSpec};
use model::gdn_mixer::GdnProj;
use model::gqa_mixer::GqaProj;

use crate::config::{LayerType, Qwen35Config};

impl LoraSites for Qwen35Config {
    fn lora_sites(&self) -> Vec<LinearSite> {
        let site = |leaf: &'static str, tail: &'static str, (out, inp): (u32, u32)| (leaf, tail, out as usize, inp as usize);
        let (gdn_widths, gqa_widths) = (self.gdn_widths(), self.gqa_widths());
        let gdn = GdnProj::ALL.map(|p| site(p.leaf(), p.tensor(), p.dims(&gdn_widths)));
        let gqa = GqaProj::ALL.map(|p| site(p.leaf(), p.tensor(), p.dims(&gqa_widths)));
        let mut sites = Vec::new();
        for (layer, ty) in self.layer_types().into_iter().enumerate() {
            let mixer: &[(&'static str, &str, usize, usize)] = match ty {
                LayerType::Linear => &gdn,
                LayerType::Full => &gqa,
            };
            for &(leaf, tail, out, inn) in mixer {
                sites.push(LinearSite { name: format!("blocks.{layer}.{tail}"), leaf, layer: Some(layer), spec: TargetSpec::whole(out, inn), save_name: None });
            }
        }
        sites
    }
}

#[cfg(test)]
mod tests {
    use model::adapter::sites::{tensor_names, tensor_shapes};

    use super::*;
    use crate::config::lora_cfg;

    /// The sites are exactly the adapters the config's own parameter list
    /// allocates: same names, same element counts, none missing, none extra.
    #[test]
    fn the_sites_are_the_adapters_param_list_allocates() {
        let cfg = Qwen35Config { lora: Some(lora_cfg(3, 3.0)), ..Qwen35Config::tiny() };
        let params: std::collections::HashMap<String, usize> = cfg.param_list().into_iter().collect();
        let sites = cfg.lora_sites();
        let (gdn_layers, full_layers) = cfg.layer_types().iter().fold((0, 0), |(g, f), t| if *t == LayerType::Linear { (g + 1, f) } else { (g, f + 1) });
        assert_eq!(sites.len(), 5 * gdn_layers + 4 * full_layers);
        for site in &sites {
            let (name_a, name_b) = tensor_names(site);
            let (a, b) = tensor_shapes(site, 3);
            assert_eq!(params.get(&name_a), Some(&(a[0] * a[1])), "{name_a}");
            assert_eq!(params.get(&name_b), Some(&(b[0] * b[1])), "{name_b}");
            assert!(params.contains_key(&site.name), "{} is a base weight", site.name);
        }
        assert_eq!(params.keys().filter(|n| n.ends_with(".lora_a")).count(), sites.len(), "no adapter outside the sites");
    }
}
