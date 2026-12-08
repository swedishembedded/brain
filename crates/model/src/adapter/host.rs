// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for fine-tuning diffusion and video
// models with one adapter implementation shared by every architecture, for its
// clients. If your team needs expertise in parameter-efficient fine-tuning
// infrastructure then you can procure our services by sending an email to
// info@swedishembedded.com.

//! A host-side LoRA adapter over a model whose trainer holds its weights and
//! gradients as its own structs (the diffusion and video DiTs).
//!
//! What such a model owns is genuinely its own: which linears are targeted
//! (its [`LinearSite`] list) and where each one lives in its weight and
//! gradient structs (a field accessor). Everything else is here, once: the
//! seeded initial draw, `W_eff = W + scale B A` over the model's weights, the
//! projection of `dL/dW_eff` onto every pair and the Adam step, the fold into
//! an inference tensor map, and the saved file ([`super::pair_file`], tagged
//! with the model's family).

use std::collections::HashMap;

use super::pair_file::{self, PairAdapterFile};
use super::{AdapterExecution, AdapterSet, BaseStorage, KeyStyle, LinearSite, TargetHp};
use crate::lora::{LoraGrads, LoraPair};

/// The initial draw of a fresh adapter's `A` factors most host adapters use: a
/// standard normal ([`crate::lora::randn`] over `seed`) times 0.02. `B` starts
/// at zero, so a fresh adapter is an exact no-op whatever `A` is.
pub fn gaussian_init(seed: u64) -> impl FnMut() -> f32 {
    let mut state = seed;
    move || (crate::lora::randn(&mut state) * 0.02) as f32
}

/// One LoRA pair per site, with the hyper-parameters every pair shares.
pub struct HostAdapter {
    set: AdapterSet<LoraPair>,
    hp: TargetHp,
}

impl HostAdapter {
    /// A fresh adapter over `sites`, each `A` drawn from `init` in site order.
    pub fn new(sites: Vec<LinearSite>, hp: TargetHp, key_style: KeyStyle, init: &mut dyn FnMut() -> f32) -> HostAdapter {
        HostAdapter { set: AdapterSet::build(sites, hp, key_style, init), hp }
    }

    /// An adapter over `sites` with its factors read from `tensors` (the shapes
    /// checked, so an A/B swap is refused); optimiser state starts afresh.
    pub fn from_tensors(sites: Vec<LinearSite>, hp: TargetHp, key_style: KeyStyle, tensors: &HashMap<String, (Vec<usize>, Vec<f32>)>) -> Result<HostAdapter, String> {
        Ok(HostAdapter { set: AdapterSet::from_tensors(sites, hp, key_style, tensors)?, hp })
    }

    pub fn rank(&self) -> usize {
        self.hp.rank
    }

    pub fn alpha(&self) -> f32 {
        self.hp.alpha
    }

    /// The delta scale every pair's `B A` is multiplied by.
    pub fn scale(&self) -> f32 {
        self.hp.scale()
    }

    pub fn hp(&self) -> TargetHp {
        self.hp
    }

    pub fn set(&self) -> &AdapterSet<LoraPair> {
        &self.set
    }

    pub fn set_mut(&mut self) -> &mut AdapterSet<LoraPair> {
        &mut self.set
    }

    /// `(name, shape, values)` of every factor, in the key style the adapter was built with.
    pub fn to_tensors(&self) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        self.set.to_tensors()
    }

    /// Add every pair's `scale B A` into the weight `field` finds for its site in `w`, in site order. `w` must be
    /// the pristine base: the deltas are additive.
    pub fn apply_into<W>(&self, w: &mut W, field: impl for<'w> Fn(&'w mut W, &LinearSite) -> &'w mut Vec<f32>) {
        for (site, k) in self.set.iter() {
            k.delta_into(1.0, field(w, site));
        }
    }

    /// Every pair's `(dA, dB)` from the base-weight gradient `field` finds for its site in `g`, in site order.
    pub fn project<G>(&self, g: &G, field: impl for<'g> Fn(&'g G, &LinearSite) -> &'g Vec<f32>) -> Vec<LoraGrads> {
        self.set.iter().map(|(site, k)| k.project(field(g, site))).collect()
    }

    /// One optimisation step: [`Self::project`] `dL/dW_eff` (from a forward on [`Self::apply_into`]'s weights) and
    /// Adam-update every pair.
    pub fn step<G>(&mut self, g: &G, field: impl for<'g> Fn(&'g G, &LinearSite) -> &'g Vec<f32>, lr: f32) {
        let projected = self.project(g, field);
        self.set.step_projected(&projected, lr);
    }

    /// Fold the adapter into a name-keyed inference tensor map ([`AdapterSet::fold_into`]: refused for a quantized
    /// base, every target checked before any is written).
    pub fn fold_into(&self, ts: &mut HashMap<String, (Vec<usize>, Vec<f32>)>, storage: BaseStorage, strength: f32) -> Result<(), String> {
        self.set.fold_into(ts, storage, strength)
    }

    /// Save to the host-pair adapter file: its config is `{"model": family, "rank", "alpha"}` followed by `extra`'s
    /// fields (a family's own: a step counter, training flags).
    pub fn save(&self, path: &str, family: &str, extra: serde_json::Value) -> Result<(), String> {
        let mut config = serde_json::json!({"model": family, "rank": self.rank(), "alpha": self.alpha()});
        if let (Some(dst), serde_json::Value::Object(src)) = (config.as_object_mut(), extra) {
            dst.extend(src);
        }
        pair_file::write(path, config, &self.to_tensors())
    }

    /// Load a file [`Self::save`] wrote for `family` (another family's is refused by name) over `sites`. The
    /// hyper-parameters are the file's `rank` and `alpha`, with rsLoRA, LoRA+'s ratio and LoRA-FA from its `rs`,
    /// `lr_ratio` and `freeze_a` when it records them (plain LoRA when not), and the optimiser step counter from its
    /// `steps`; the Adam moments are not saved and start afresh. Returns the file's config beside the adapter.
    pub fn load(path: &str, family: &str, sites: Vec<LinearSite>, key_style: KeyStyle) -> Result<(HostAdapter, serde_json::Value), String> {
        let f: PairAdapterFile = pair_file::read(path, family)?;
        let hp = TargetHp {
            rank_stabilized: f.config["rs"].as_bool().unwrap_or(false),
            lr_ratio: f.config["lr_ratio"].as_f64().unwrap_or(1.0) as f32,
            freeze_a: f.config["freeze_a"].as_bool().unwrap_or(false),
            ..TargetHp::new(f.rank, f.alpha)
        };
        let mut adapter = HostAdapter::from_tensors(sites, hp, key_style, &f.map())?;
        adapter.set.set_steps(f.config["steps"].as_u64().unwrap_or(0));
        Ok((adapter, f.config))
    }
}
