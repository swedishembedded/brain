// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for parameter-efficient fine-tuning of sparse mixture-of-experts models for
// its clients. If your team needs expertise in low-rank adapters and their delivery to serving then you can procure
// our services by sending an email to info@swedishembedded.com.

//! LoRA for the Qwen4 text decoder over the shared host adapter (`model::adapter::AdapterSet` of `model::lora::LoraPair`):
//! the effective weight of every site is `W + (alpha / rank) B A`, the trainer differentiates the loss with respect to
//! the effective weights and the adapter projects that onto `(dA, dB)`; the base never moves.
//!
//! Sites ([`sites`]), each a canonical base tensor, so the adapter's tensors are named by `model::adapter`
//! (`<base stem>.lora_a [rank, in]`, `<base stem>.lora_b [out, rank]`):
//!
//! - QSA `q_proj`, `k_proj`, `v_proj`, `o_proj` (the doubled `q_proj` whole: its query and gate rows interleave per
//!   head, so one pair corrects both);
//! - GDN `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj` (`qwen35moe`'s mixer set);
//! - the shared expert's `gate`, `up`, `down`;
//! - opt-in ([`LoraTargets`]): the routed experts, one pair per expert and projection (an expert no token routes to
//!   gets no gradient: `model::moe::expert_lora`'s rule), and `lm_head`.
//!
//! The router, the indexer, the gated residual mixers, the norms and the PLE are never adapted.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use model::adapter::sites::LoraSites;
use model::adapter::{AdapterSet, BaseStorage, KeyStyle, LinearSite, TargetHp, TargetSpec};
use model::lora::{HostLoraCfg, LoraGrads, LoraPair};
use model::saved::SavedPolicy;

use super::net::{Example, Net};
use super::params::Params;
use crate::config::{LayerType, TextConfig};
use crate::weights::Weights;

/// Which optional sites an adapter covers beside the default set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoraTargets {
    /// Every routed expert's `gate`, `up` and `down`.
    pub experts: bool,
    /// The output head.
    pub head: bool,
}

/// The adapter sites of `text` under `targets`, in block order.
pub fn sites(text: &TextConfig, targets: LoraTargets) -> Vec<LinearSite> {
    let d = text.hidden_size;
    let g = &text.gdn;
    let (kd, vd) = (g.num_key_heads * g.key_head_dim, g.num_value_heads * g.value_head_dim);
    let (hd, heads, kv) = (text.head_dim, text.num_attention_heads, text.num_key_value_heads);
    let (ff, sff) = (text.moe.moe_intermediate_size, text.moe.shared_expert_intermediate_size);
    let site = |name: String, leaf: &'static str, layer: Option<usize>, out: usize, inn: usize| LinearSite { name, leaf, layer, spec: TargetSpec::whole(out, inn), save_name: None };
    let mut out = Vec::new();
    for (l, ty) in text.layer_types.iter().enumerate() {
        let mixer: Vec<(&'static str, usize, usize)> = match ty {
            LayerType::LinearAttention => vec![("in_proj_qkv", 2 * kd + vd, d), ("in_proj_z", vd, d), ("in_proj_b", g.num_value_heads, d), ("in_proj_a", g.num_value_heads, d), ("out_proj", d, vd)],
            LayerType::FullAttention => vec![("q_proj", 2 * heads * hd, d), ("k_proj", kv * hd, d), ("v_proj", kv * hd, d), ("o_proj", d, heads * hd)],
        };
        let scope = match ty {
            LayerType::LinearAttention => "linear_attn",
            LayerType::FullAttention => "self_attn",
        };
        for (leaf, o, i) in mixer {
            out.push(site(format!("blocks.{l}.{scope}.{leaf}.weight"), leaf, Some(l), o, i));
        }
        if targets.experts {
            for e in 0..text.moe.num_experts {
                for (proj, leaf, o, i) in [("gate", "expert_gate", ff, d), ("up", "expert_up", ff, d), ("down", "expert_down", d, ff)] {
                    out.push(site(format!("blocks.{l}.mlp.experts.{e}.{proj}.weight"), leaf, Some(l), o, i));
                }
            }
        }
        for (proj, leaf, o, i) in [("gate", "shared_gate", sff, d), ("up", "shared_up", sff, d), ("down", "shared_down", d, sff)] {
            out.push(site(format!("blocks.{l}.mlp.shared_expert.{proj}.weight"), leaf, Some(l), o, i));
        }
    }
    if targets.head {
        let head = if text.tie_word_embeddings { "tok.weight" } else { "lm_head.weight" };
        out.push(site(head.into(), "lm_head", None, text.vocab_size, d));
    }
    out
}

impl LoraSites for TextConfig {
    fn lora_sites(&self) -> Vec<LinearSite> {
        sites(self, LoraTargets::default())
    }
}

/// The `(A, B)` factor names of the site stored as `site` (`model::adapter`'s brain spelling).
fn factor_names(site: &str) -> (String, String) {
    model::adapter::device::lora_names(site.strip_suffix(".weight").unwrap_or(site))
}

/// A LoRA adapter over the decoder.
pub struct Adapter {
    set: AdapterSet<LoraPair>,
}

impl Adapter {
    /// A fresh adapter over `targets`' sites: `B = 0` (the effective weights equal the base), `A` drawn from `cfg.seed`.
    pub fn new(text: &TextConfig, targets: LoraTargets, cfg: HostLoraCfg) -> Adapter {
        let mut seed = cfg.seed;
        let mut init = move || (model::lora::randn(&mut seed) * 0.02) as f32;
        Adapter { set: AdapterSet::build(sites(text, targets), TargetHp::from(cfg), KeyStyle::Brain, &mut init) }
    }

    /// An adapter read back from its tensors ([`Self::to_tensors`]), over `targets`' sites.
    pub fn from_tensors(text: &TextConfig, targets: LoraTargets, cfg: HostLoraCfg, tensors: &HashMap<String, (Vec<usize>, Vec<f32>)>) -> Result<Adapter, String> {
        Ok(Adapter { set: AdapterSet::from_tensors(sites(text, targets), TargetHp::from(cfg), KeyStyle::Brain, tensors)? })
    }

    /// The base tensors the adapter corrects.
    pub fn site_names(&self) -> BTreeSet<String> {
        self.set.iter().map(|(s, _)| s.name.clone()).collect()
    }

    /// The effective weights `W + scale B A` of every site, over `base`.
    pub fn effective(&self, base: &Params<f32>) -> Result<Params<f32>, String> {
        let mut out = BTreeMap::new();
        for (site, k) in self.set.iter() {
            let mut w = base.get(&site.name)?.to_vec();
            model::adapter::AdapterExecution::delta_into(k, 1.0, &mut w);
            out.insert(site.name.clone(), w);
        }
        Ok(Params::new(out))
    }

    /// One AdamW step of the factors from the gradient with respect to the effective weights.
    pub fn step(&mut self, grads: &Params<f32>, lr: f32) -> Result<(), String> {
        let projected: Vec<LoraGrads> = self.set.iter().map(|(site, k)| Ok(model::adapter::AdapterExecution::project(k, grads.get(&site.name)?))).collect::<Result<_, String>>()?;
        self.set.step_projected(&projected, lr);
        Ok(())
    }

    /// The adapter's tensors, named by `model::adapter` (`<base stem>.lora_a` / `.lora_b`).
    pub fn to_tensors(&self) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        self.set.to_tensors()
    }

    /// The names of the factors, two per site in site order (`A` then `B`), as [`Self::to_tensors`] names them.
    pub fn factor_names(&self) -> Vec<String> {
        self.set.iter().flat_map(|(site, _)| <[String; 2]>::from(factor_names(&site.name))).collect()
    }

    /// The factor `name` (`[rank, in]` for `A`, `[out, rank]` for `B`).
    pub fn factor(&self, name: &str) -> Option<&[f32]> {
        self.set.iter().find_map(|(site, k)| {
            let (a, b) = factor_names(&site.name);
            let pair = k.pair();
            (a == name).then_some(&pair.a[..]).or_else(|| (b == name).then_some(&pair.b[..]))
        })
    }

    /// The factor `name`, mutably.
    pub fn factor_mut(&mut self, name: &str) -> Option<&mut Vec<f32>> {
        self.set.iter_mut().find_map(|(site, k)| {
            let (a, b) = factor_names(&site.name);
            let pair = k.pair_mut();
            if a == name {
                Some(&mut pair.a)
            } else if b == name {
                Some(&mut pair.b)
            } else {
                None
            }
        })
    }

    /// Each factor's gradient from the gradient with respect to the effective weights (`grads`, by site), named like
    /// the factors: what an optimizer outside the adapter steps them with.
    pub fn factor_grads(&self, grads: &Params<f32>) -> Result<Vec<(String, Vec<f32>)>, String> {
        let mut out = Vec::with_capacity(2 * self.set.len());
        for (site, k) in self.set.iter() {
            let g = model::adapter::AdapterExecution::project(k, grads.get(&site.name)?);
            let (a, b) = factor_names(&site.name);
            out.push((a, g.da));
            out.push((b, g.db));
        }
        Ok(out)
    }

    /// `base` with the adapter folded in at `strength` (`AdapterSet::fold_into` over a dense f32 base): the parameter
    /// set the serving forward runs ([`super::ServedWeights`]).
    pub fn fold(&self, base: &Params<f32>, strength: f32) -> Result<Params<f32>, String> {
        let mut dst: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        for (site, _) in self.set.iter() {
            dst.insert(site.name.clone(), (vec![site.spec.out, site.spec.inn], base.get(&site.name)?.to_vec()));
        }
        self.set.fold_into(&mut dst, BaseStorage::Dense, strength)?;
        let mut merged = base.clone();
        for (name, (_, v)) in dst {
            *merged.get_mut(&name)? = v;
        }
        Ok(merged)
    }
}

/// LoRA training over a frozen base: each step runs the batch on the effective weights, differentiates the sites
/// only, and steps the adapter.
pub struct LoraTrainer<'a> {
    text: &'a TextConfig,
    base: &'a Params<f32>,
    table: &'a dyn Weights,
    pub adapter: Adapter,
    pub lr: f32,
    pub saved: SavedPolicy,
}

impl<'a> LoraTrainer<'a> {
    pub fn new(text: &'a TextConfig, base: &'a Params<f32>, table: &'a dyn Weights, adapter: Adapter, lr: f32) -> LoraTrainer<'a> {
        LoraTrainer { text, base, table, adapter, lr, saved: SavedPolicy::Keep }
    }

    /// One step on `batch`; returns the loss before the step.
    pub fn step(&mut self, batch: &[Example]) -> Result<f64, String> {
        let effective = self.adapter.effective(self.base)?;
        let net = Net::new(self.text, self.base, Some(&effective), self.table);
        let r = net.step(batch, &self.adapter.site_names(), None, self.saved)?;
        self.adapter.step(&r.grads, self.lr)?;
        Ok(r.loss)
    }

    /// The batch's loss under the current adapter.
    pub fn loss(&self, batch: &[Example]) -> Result<f64, String> {
        let effective = self.adapter.effective(self.base)?;
        Net::new(self.text, self.base, Some(&effective), self.table).loss(batch, None)
    }
}
