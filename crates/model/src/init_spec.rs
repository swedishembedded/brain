// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for starting language-model
// pretraining from a declared, reproducible initialization for its clients.
// If your team needs expertise in initialization schemes and width transfer
// for foundation models then you can procure our services by sending an
// email to info@swedishembedded.com.

//! The initialization of a model trained from scratch, as data: an [`InitSpec`] (distribution, standard
//! deviation, depth-dependent residual scaling, embedding scale and muP width multipliers) applied by one
//! function ([`InitSpec::initialize`]) to the parameters a family declares with a [`InitRole`] each, answering
//! the tensors and an [`InitManifest`] that records exactly what was drawn: the algorithm, the generator and seed,
//! every parameter with its role, distribution, standard deviation, bound and learning-rate scale, which
//! parameters serve as others (a tied head) and which depend on the vocabulary.
//!
//! The draw order is the declared parameter order and the generator is [`data::rng::Rng`] (SplitMix64, the cosine
//! half of Box-Muller): the same spec, declarations and seed give the same bytes. The default spec is the recipe
//! the dense decoders always used (Normal(0, 0.02), residual output projections at `0.02 / sqrt(2 L)`), value for
//! value.
//!
//! **muP** ([`Mup`], Tensor Programs V, the Adam table): with width multiplier `m = width / base_width`, hidden
//! matrices are drawn at `std / sqrt(m)`, the head at `std / m` (the readout multiplier `1/m` folded into its
//! initialization), the embedding at its own scale; the manifest's `lr_scale` is `1/m` for hidden matrices,
//! residual projections, routers and the head and `1` for everything else, for the optimizer to apply. The
//! attention logit scale `1/d` of muP is not a draw: [`InitSpec::attention_scale`] names it ([`AttentionScale`]) for
//! the family's configuration, whose forward applies it; a family whose forward does not refuses a muP spec
//! ([`InitSpec::refuse_mup_attention`]) rather than train half of muP.

use std::collections::HashMap;

use data::rng::Rng;
use serde::{Deserialize, Serialize};

/// The manifest's format.
pub const INIT_FORMAT: &str = "brain.init/v1";
/// The algorithm [`InitSpec::initialize`] implements.
pub const INIT_ALGORITHM: &str = "brain.init-spec/v1";
/// The generator every draw comes from ([`data::rng::Rng`]).
pub const INIT_RNG: &str = "splitmix64/box-muller-cos";
/// The file a from-scratch checkpoint records its [`InitManifest`] in.
pub const INIT_FILE: &str = "init.json";

/// How a drawn parameter's values are distributed, each with mean 0 and the standard deviation its role is given.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Distribution {
    Normal,
    /// A normal conditioned on `|x| <= cutoff * sigma`, `sigma` chosen so the drawn values have the declared
    /// standard deviation (`sigma = std / sqrt(truncated_variance(cutoff))`); redrawn until inside.
    TruncatedNormal { cutoff: f32 },
    /// Uniform on `[-sqrt(3) std, sqrt(3) std)`.
    Uniform,
}

/// muP width transfer: the model is `width` wide and its hyper-parameters were tuned at `base_width`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mup {
    pub base_width: u32,
    pub width: u32,
}

/// The scale of an attention logit `q . k` over a head of `head_dim` channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionScale {
    /// `1 / sqrt(head_dim)`, the standard transformer scale.
    #[default]
    InvSqrtHeadDim,
    /// `1 / head_dim`, muP's (Tensor Programs V): at muP's initialization `q` and `k` become correlated as training
    /// goes on, so their dot product grows like `head_dim`, not its square root.
    InvHeadDim,
}

impl AttentionScale {
    /// The factor a forward multiplies the (rotated) queries by so that attention kernels scaling by
    /// `1 / sqrt(head_dim)` compute this scale: `None` for the standard scale (nothing to apply),
    /// `1 / sqrt(head_dim)` for muP's.
    pub fn query_factor(self, head_dim: u32) -> Option<f32> {
        match self {
            AttentionScale::InvSqrtHeadDim => None,
            AttentionScale::InvHeadDim => Some(1.0 / (head_dim as f32).sqrt()),
        }
    }

    /// The logit scale itself, `1 / sqrt(head_dim)` or `1 / head_dim`.
    pub fn logit_scale(self, head_dim: u32) -> f64 {
        match self {
            AttentionScale::InvSqrtHeadDim => 1.0 / (head_dim as f64).sqrt(),
            AttentionScale::InvHeadDim => 1.0 / head_dim as f64,
        }
    }
}

/// What a from-scratch initialization draws. Every field has the dense decoders' default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct InitSpec {
    pub distribution: Distribution,
    /// The standard deviation of hidden matrices at the base width.
    pub std: f32,
    /// Residual output projections are drawn at `std / sqrt(factor * layers)`; `None` draws them at `std`.
    pub residual_depth_factor: Option<f32>,
    /// The token embedding's standard deviation; `None` is `std`.
    pub embedding_std: Option<f32>,
    pub mup: Option<Mup>,
}

impl Default for InitSpec {
    fn default() -> Self {
        InitSpec { distribution: Distribution::Normal, std: 0.02, residual_depth_factor: Some(2.0), embedding_std: None, mup: None }
    }
}

/// What a parameter is, for its initialization. A family declares one per tensor. Distinct from
/// [`crate::roles::ParamRole`], the optimizer's grouping: a residual projection and a norm gain draw differently but
/// may share an optimizer group.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum InitRole {
    /// The token embedding table (vocabulary-dependent).
    Embedding,
    /// The output projection to the vocabulary (vocabulary-dependent).
    Head,
    /// A matrix inside the network that does not write the residual stream.
    Hidden,
    /// A matrix whose output is added to the residual stream (attention output, MLP down projection).
    ResidualOut,
    /// A mixture-of-experts router.
    Router,
    /// A bias drawn at the base standard deviation (never width- or depth-scaled).
    Bias,
    /// A LoRA `A` factor, drawn at the base standard deviation (never scaled).
    Adapter,
    /// Constant one (a norm gain).
    Ones,
    /// Constant zero (a LoRA `B` factor, a gate bias).
    Zeros,
    /// `ln(A)` with `A ~ Uniform(lo, hi)`, `0 < lo < hi` (a state-space decay).
    LogUniform { lo: f32, hi: f32 },
}

impl InitRole {
    /// Whether the role's size follows the vocabulary.
    pub fn vocab_dependent(self) -> bool {
        matches!(self, InitRole::Embedding | InitRole::Head)
    }
}

/// One parameter a family declares, in its declared order.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamDecl {
    pub name: String,
    pub numel: usize,
    pub role: InitRole,
}

impl ParamDecl {
    pub fn new(name: impl Into<String>, numel: usize, role: InitRole) -> ParamDecl {
        ParamDecl { name: name.into(), numel, role }
    }
}

/// A stored parameter that also serves as others the model does not store (a tied head is the embedding).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SharedParam {
    pub name: String,
    pub serves: Vec<String>,
}

/// What a family declares for its initialization: its parameters with roles, its shared parameters and its depth.
#[derive(Clone, Debug, PartialEq)]
pub struct InitDecls {
    pub params: Vec<ParamDecl>,
    pub shared: Vec<SharedParam>,
    /// The layer count residual scaling divides by.
    pub layers: usize,
}

/// How one parameter was initialized.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamRecord {
    pub name: String,
    pub numel: usize,
    pub role: InitRole,
    /// `None` for a constant or log-uniform role.
    pub distribution: Option<Distribution>,
    /// The standard deviation of the drawn values (0 for a constant).
    pub std: f32,
    /// The largest magnitude a drawn value can take, when bounded.
    pub bound: Option<f32>,
    /// The learning-rate multiplier muP asks of the optimizer for this parameter (1 without muP).
    pub lr_scale: f32,
    pub vocab_dependent: bool,
}

/// The record a from-scratch checkpoint carries ([`INIT_FILE`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitManifest {
    pub format: String,
    pub algorithm: String,
    pub rng: String,
    pub seed: u64,
    pub layers: usize,
    pub spec: InitSpec,
    pub parameters: Vec<ParamRecord>,
    pub shared: Vec<SharedParam>,
}

impl InitManifest {
    /// The parameters whose size follows the vocabulary: what a tokenizer change re-initializes.
    pub fn vocab_dependent(&self) -> Vec<&str> {
        self.parameters.iter().filter(|p| p.vocab_dependent).map(|p| p.name.as_str()).collect()
    }
}

/// The variance of a standard normal truncated to `[-a, a]`: `1 - 2 a phi(a) / (2 Phi(a) - 1)`, with
/// `2 Phi(a) - 1 = 2 * integral_0^a phi` by composite Simpson's rule (exact to f64 rounding at 4096 panels).
pub fn truncated_variance(a: f64) -> f64 {
    let phi = |x: f64| (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let n = 4096;
    let h = a / n as f64;
    let simpson: f64 = (0..=n).map(|i| phi(i as f64 * h) * if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 }).sum::<f64>() * h / 3.0;
    1.0 - 2.0 * a * phi(a) / (2.0 * simpson)
}

/// The scale and generator settings of one role, before any value is drawn.
struct Draw {
    distribution: Option<Distribution>,
    std: f32,
    lr_scale: f32,
}

impl InitSpec {
    /// Refuses a spec no initialization can draw, naming the field.
    pub fn validate(&self) -> Result<(), String> {
        let positive = |what: &str, v: f32| if v.is_finite() && v > 0.0 { Ok(()) } else { Err(format!("init: {what} must be a positive finite number, not {v}")) };
        positive("std", self.std)?;
        if let Some(f) = self.residual_depth_factor {
            positive("residual_depth_factor", f)?;
        }
        if let Some(s) = self.embedding_std {
            positive("embedding_std", s)?;
        }
        if let Distribution::TruncatedNormal { cutoff } = self.distribution {
            if !(cutoff.is_finite() && (0.5..=10.0).contains(&cutoff)) {
                return Err(format!("init: truncated_normal cutoff must be 0.5 to 10 standard deviations, not {cutoff}"));
            }
        }
        if let Some(m) = self.mup {
            if m.base_width == 0 || m.width == 0 {
                return Err("init: mup widths must be positive".to_string());
            }
        }
        Ok(())
    }

    /// The attention logit scale a model drawn by this spec trains with: muP's `1 / head_dim` when the spec selects
    /// muP, the standard `1 / sqrt(head_dim)` otherwise. The family records it in its configuration.
    pub fn attention_scale(&self) -> AttentionScale {
        if self.mup.is_some() {
            AttentionScale::InvHeadDim
        } else {
            AttentionScale::InvSqrtHeadDim
        }
    }

    /// Refuses a muP spec for a `family` whose forward has no muP attention scale, naming both: initializing at
    /// muP's widths while attending at `1 / sqrt(head_dim)` is not muP, and no learning rate would transfer.
    pub fn refuse_mup_attention(&self, family: &str) -> Result<(), String> {
        match self.mup {
            Some(_) => Err(format!("init: muP needs the 1/head_dim attention scale, which the {family} forward does not apply; initialize {family} without `mup`")),
            None => Ok(()),
        }
    }

    /// `width / base_width` under muP, else 1.
    pub fn width_multiplier(&self) -> f32 {
        self.mup.map_or(1.0, |m| m.width as f32 / m.base_width as f32)
    }

    fn draw_of(&self, role: InitRole, layers: usize) -> Draw {
        let m = self.width_multiplier();
        let mup = self.mup.is_some();
        let drawn = |std: f32, lr_scale: f32| Draw { distribution: Some(self.distribution), std, lr_scale };
        // Unscaled at m = 1, so the default spec draws the recipe's exact values.
        let hidden = if mup { self.std / m.sqrt() } else { self.std };
        match role {
            InitRole::Embedding => drawn(self.embedding_std.unwrap_or(self.std), 1.0),
            InitRole::Head => drawn(if mup { self.std / m } else { self.std }, 1.0 / m),
            InitRole::Hidden | InitRole::Router => drawn(hidden, 1.0 / m),
            InitRole::ResidualOut => drawn(self.residual_depth_factor.map_or(hidden, |f| hidden / (f * layers as f32).sqrt()), 1.0 / m),
            InitRole::Bias | InitRole::Adapter => drawn(self.std, 1.0),
            InitRole::Ones | InitRole::Zeros | InitRole::LogUniform { .. } => Draw { distribution: None, std: 0.0, lr_scale: 1.0 },
        }
    }

    /// Every declared parameter `drawn` selects, in declared order, and the manifest of what was drawn. A selected
    /// parameter's values depend on which ones are selected before it, so they equal the whole draw's only when
    /// every parameter is selected.
    pub fn initialize(&self, decls: &InitDecls, seed: u64, drawn: &dyn Fn(&str) -> bool) -> Result<(HashMap<String, Vec<f32>>, InitManifest), String> {
        self.validate()?;
        let mut rng = Rng::new(seed);
        let mut values = HashMap::new();
        let mut parameters = Vec::new();
        for p in decls.params.iter().filter(|p| drawn(&p.name)) {
            let d = self.draw_of(p.role, decls.layers);
            let (v, bound) = match (p.role, d.distribution) {
                (InitRole::Ones, _) => (vec![1.0; p.numel], Some(1.0)),
                (InitRole::Zeros, _) => (vec![0.0; p.numel], Some(0.0)),
                (InitRole::LogUniform { lo, hi }, _) => ((0..p.numel).map(|_| (lo + (hi - lo) * rng.next_f32()).ln()).collect(), None),
                (_, Some(dist)) => sample(dist, d.std, p.numel, &mut rng),
                (_, None) => unreachable!("every drawn role has a distribution"),
            };
            values.insert(p.name.clone(), v);
            parameters.push(ParamRecord { name: p.name.clone(), numel: p.numel, role: p.role, distribution: d.distribution, std: d.std, bound, lr_scale: d.lr_scale, vocab_dependent: p.role.vocab_dependent() });
        }
        let manifest = InitManifest {
            format: INIT_FORMAT.to_string(),
            algorithm: INIT_ALGORITHM.to_string(),
            rng: INIT_RNG.to_string(),
            seed,
            layers: decls.layers,
            spec: self.clone(),
            parameters,
            shared: decls.shared.clone(),
        };
        Ok((values, manifest))
    }
}

/// `n` values of `dist` with standard deviation `std`, and the bound of a bounded distribution.
fn sample(dist: Distribution, std: f32, n: usize, rng: &mut Rng) -> (Vec<f32>, Option<f32>) {
    match dist {
        // The recipe's exact expression, so the default spec reproduces the families' historical values.
        Distribution::Normal => ((0..n).map(|_| (rng.next_gaussian() as f32) * std).collect(), None),
        Distribution::TruncatedNormal { cutoff } => {
            let sigma = std as f64 / truncated_variance(cutoff as f64).sqrt();
            let limit = cutoff as f64;
            let v = (0..n)
                .map(|_| loop {
                    let z = rng.next_gaussian();
                    if z.abs() <= limit {
                        break (z * sigma) as f32;
                    }
                })
                .collect();
            (v, Some((limit * sigma) as f32))
        }
        Distribution::Uniform => {
            let a = 3f32.sqrt() * std;
            ((0..n).map(|_| (2.0 * rng.next_f32() - 1.0) * a).collect(), Some(a))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decls() -> InitDecls {
        InitDecls {
            params: vec![
                ParamDecl::new("tok", 64 * 512, InitRole::Embedding),
                ParamDecl::new("ln", 64, InitRole::Ones),
                ParamDecl::new("up", 128 * 64, InitRole::Hidden),
                ParamDecl::new("down", 64 * 128, InitRole::ResidualOut),
                ParamDecl::new("head", 64 * 512, InitRole::Head),
            ],
            shared: Vec::new(),
            layers: 8,
        }
    }

    fn std_of(v: &[f32]) -> f64 {
        let n = v.len() as f64;
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
        (v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n).sqrt()
    }

    /// The variance of a standard normal cut at two standard deviations, 0.773741 (the tabulated value).
    #[test]
    fn the_truncated_variance_is_the_tabulated_one() {
        assert!((truncated_variance(2.0) - 0.773_741).abs() < 1e-6, "{}", truncated_variance(2.0));
        assert!((truncated_variance(8.0) - 1.0).abs() < 1e-9);
    }

    /// Each drawn tensor's sample standard deviation is within five standard errors of the declared one
    /// (the standard error of a sample std of n values is about `std * sqrt((kurtosis - 1) / (4 n))`, below
    /// `std / sqrt(n)` for all three distributions), bounded draws stay inside their bound, and the same seed
    /// draws the same values.
    #[test]
    fn each_tensor_has_its_declared_std_and_the_seed_fixes_every_value() {
        for distribution in [Distribution::Normal, Distribution::TruncatedNormal { cutoff: 2.0 }, Distribution::Uniform] {
            for mup in [None, Some(Mup { base_width: 16, width: 64 })] {
                let spec = InitSpec { distribution, mup, embedding_std: Some(0.05), ..InitSpec::default() };
                let (w, man) = spec.initialize(&decls(), 11, &|_| true).unwrap();
                let m = spec.width_multiplier();
                let hidden = if mup.is_some() { 0.02 / m.sqrt() } else { 0.02 };
                let want = [("tok", 0.05), ("up", hidden), ("down", hidden / 16f32.sqrt()), ("head", if mup.is_some() { 0.02 / m } else { 0.02 })];
                for (name, std) in want {
                    let rec = man.parameters.iter().find(|p| p.name == name).unwrap();
                    assert!((rec.std - std).abs() < 1e-7, "{name}: recorded {} for {std}", rec.std);
                    let v = &w[name];
                    let err = (std_of(v) - std as f64).abs() / std as f64;
                    assert!(err < 5.0 / (v.len() as f64).sqrt(), "{distribution:?} {name}: std {} for {std}", std_of(v));
                    if let Some(b) = rec.bound {
                        assert!(v.iter().all(|x| x.abs() <= b), "{name}: a value past {b}");
                    }
                }
                assert!(w["ln"].iter().all(|&x| x == 1.0));
                let (again, again_man) = spec.initialize(&decls(), 11, &|_| true).unwrap();
                assert_eq!((&w, &man), (&again, &again_man), "the same seed draws the same values");
                assert_ne!(w["up"], spec.initialize(&decls(), 12, &|_| true).unwrap().0["up"]);
                assert_eq!(man.vocab_dependent(), ["tok", "head"]);
                let lr = |n: &str| man.parameters.iter().find(|p| p.name == n).unwrap().lr_scale;
                assert_eq!((lr("tok"), lr("up"), lr("head")), (1.0, 1.0 / m, 1.0 / m));
            }
        }
    }

    #[test]
    fn a_spec_that_cannot_be_drawn_is_refused_by_field() {
        let e = |s: InitSpec| s.validate().unwrap_err();
        assert!(e(InitSpec { std: 0.0, ..InitSpec::default() }).contains("std"));
        assert!(e(InitSpec { distribution: Distribution::TruncatedNormal { cutoff: 0.1 }, ..InitSpec::default() }).contains("cutoff"));
        assert!(e(InitSpec { mup: Some(Mup { base_width: 0, width: 4 }), ..InitSpec::default() }).contains("mup"));
        assert!(e(InitSpec { residual_depth_factor: Some(f32::NAN), ..InitSpec::default() }).contains("residual_depth_factor"));
        let parsed: InitSpec = serde_json::from_str(r#"{"distribution": {"kind": "truncated_normal", "cutoff": 2.0}, "mup": {"base_width": 256, "width": 1024}}"#).unwrap();
        assert_eq!(parsed.std, 0.02);
        assert!(serde_json::from_str::<InitSpec>(r#"{"sdt": 0.02}"#).is_err(), "unknown fields are refused");
    }

    /// muP selects the `1 / head_dim` logit scale; the default keeps `1 / sqrt(head_dim)` and asks the forward for
    /// nothing; a family without the scale refuses muP by name.
    #[test]
    fn mup_selects_the_inverse_head_dim_attention_scale() {
        let mup = InitSpec { mup: Some(Mup { base_width: 16, width: 64 }), ..InitSpec::default() };
        assert_eq!(InitSpec::default().attention_scale(), AttentionScale::InvSqrtHeadDim);
        assert_eq!(mup.attention_scale(), AttentionScale::InvHeadDim);
        assert_eq!(AttentionScale::InvSqrtHeadDim.query_factor(64), None);
        assert_eq!(AttentionScale::InvHeadDim.query_factor(64), Some(0.125));
        // The kernels' 1/sqrt(d) times the query factor is muP's 1/d.
        assert_eq!(AttentionScale::InvHeadDim.logit_scale(64), 0.125 * 0.125);
        assert_eq!(AttentionScale::InvSqrtHeadDim.logit_scale(64), 0.125);
        assert!(InitSpec::default().refuse_mup_attention("ouro").is_ok());
        let e = mup.refuse_mup_attention("ouro").unwrap_err();
        assert!(e.contains("ouro") && e.contains("muP"), "{e}");
    }
}
