// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Generic PEFT/adapter substrate: one `AdapterKind` trait both LoRA
//! families in this tree (host-side [`crate::lora::Pair`] and the
//! device-side `.lora_a`/`.lora_b` `ParamStore` tensors) dispatch through,
//! so a new parameterization (DoRA, LoKr, LoHa, OFT, ...) is written once
//! instead of once per model crate.
//!
//! Swedish Embedded AB implements from-scratch training engines where a new
//! fine-tuning method is composed from one shared adapter seam instead of
//! forked into every model crate that wants it. If your team needs
//! expertise in parameter-efficient fine-tuning infrastructure, you can
//! procure our services by sending an email to info@swedishembedded.com.

pub mod bank;
pub mod delta;
pub mod device;
pub mod exec;
pub mod fold;
pub mod host;
pub mod file;
pub mod kind;
pub mod merged;
pub mod pair_file;
pub mod saved_bank;
pub mod peft;
pub mod plan;
pub mod select;
pub mod sites;

/// The suffix a base tensor an adapter carries in full is stored under in the adapter file (`<name>.saved`), and
/// the one name the card's `modules_to_save` lists it by (`<name>`).
pub const SAVED_SUFFIX: &str = ".saved";

pub use kind::{AdapterDefinition, AdapterExecution, AdapterGroups, AdapterOptimization, DeviceKind, ParamGroup, ParamInit, ParamSpec};

use std::collections::HashMap;

/// One LoRA adapter a generation applies: a file and its strength.
///
/// `scale` is ComfyUI's `strength_model`, multiplying the whole delta; 1.0 is
/// the reference default. A file's own alpha applies on top: a third-party
/// file's per-target `.alpha` or header `alpha` (`crate::lora::read_external_adapter`),
/// brain's own adapters' recorded `alpha/rank`.
#[derive(Clone, Debug, PartialEq)]
pub struct AdapterSpec {
    pub path: String,
    pub scale: f32,
}

impl AdapterSpec {
    /// An adapter at the reference default strength.
    pub fn new(path: impl Into<String>) -> AdapterSpec {
        AdapterSpec { path: path.into(), scale: 1.0 }
    }

    /// The adapters a served `adapter` param names, in the order they fold
    /// in: comma-separated `path` or `path@scale` entries, an entry without a
    /// scale taking `default_scale` (the `lora_scale` param). Empty entries
    /// are skipped; a scale that is not a finite number is refused, naming
    /// the entry.
    pub fn parse_list(list: &str, default_scale: f32) -> Result<Vec<AdapterSpec>, String> {
        list.split(',')
            .map(str::trim)
            .filter(|e| !e.is_empty())
            .map(|entry| match entry.rsplit_once('@') {
                Some((path, scale)) => match scale.trim().parse::<f32>() {
                    Ok(s) if s.is_finite() => Ok(AdapterSpec { path: path.trim().to_string(), scale: s }),
                    _ => Err(format!("adapter '{entry}': '{scale}' after '@' is not a strength")),
                },
                None => Ok(AdapterSpec { path: entry.to_string(), scale: default_scale }),
            })
            .collect()
    }
}

/// The help text of a served `adapter` param, shared so every model spells
/// the list the same way.
pub const ADAPTER_LIST_HELP: &str = "server-side LoRA adapter(s) to apply, in order: comma-separated `path` or `path@strength` entries; an entry without a strength takes lora_scale";

/// Where one adapter's delta lands inside a (possibly FUSED) base tensor.
/// The whole-tensor case is `row0=0, row_stride=inn, col0=0`, which is
/// exactly what [`crate::lora::Pair::delta`] already does; a row slice of a
/// fused tensor (e.g. flux2's separate `wq`/`wk`/`wv` inside one packed
/// `qkv` weight) sets `row0`/`row_stride`; a column slice (flux2's `wo`
/// sharing a row with the MLP's `w2`) sets `col0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetSpec {
    pub out: usize,
    pub inn: usize,
    pub row0: usize,
    pub row_stride: usize,
    pub col0: usize,
}

impl TargetSpec {
    pub const fn whole(out: usize, inn: usize) -> TargetSpec {
        TargetSpec { out, inn, row0: 0, row_stride: inn, col0: 0 }
    }

    pub const fn row_slice(out: usize, inn: usize, row0: usize, row_stride: usize) -> TargetSpec {
        TargetSpec { out, inn, row0, row_stride, col0: 0 }
    }

    pub const fn col_slice(out: usize, inn: usize, row_stride: usize, col0: usize) -> TargetSpec {
        TargetSpec { out, inn, row0: 0, row_stride, col0 }
    }

    /// Minimum destination buffer length this spec writes into - what a
    /// fold must validate BEFORE writing anything into any target, so a
    /// short tensor never gets a partial adapter applied.
    pub fn dest_len(&self) -> usize {
        (self.row0 + self.out) * self.row_stride
    }
}

/// Per-target hyperparameters. The ONE place the delta scale is computed -
/// every [`AdapterKind`] impl calls [`TargetHp::scale`] rather than
/// re-deriving `alpha/rank` (or `alpha/sqrt(rank)`) itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetHp {
    pub rank: usize,
    pub alpha: f32,
    /// rsLoRA: `scale = alpha/sqrt(r)` instead of `alpha/r` - keeps the
    /// update from being increasingly suppressed as rank grows.
    pub rank_stabilized: bool,
    /// LoRA dropout probability on the adapter's input (0.0 = off).
    pub dropout: f32,
    /// LoRA+: `B`'s effective lr is `lr_ratio * lr`. 1.0 = plain LoRA.
    pub lr_ratio: f32,
    /// LoRA-FA: `A` stays at its init; only `B` trains.
    pub freeze_a: bool,
}

impl TargetHp {
    pub fn new(rank: usize, alpha: f32) -> TargetHp {
        TargetHp { rank, alpha, rank_stabilized: false, dropout: 0.0, lr_ratio: 1.0, freeze_a: false }
    }

    pub fn scale(&self) -> f32 {
        if self.rank_stabilized {
            self.alpha / (self.rank as f32).sqrt()
        } else {
            self.alpha / self.rank as f32
        }
    }
}

impl From<crate::lora::HostLoraCfg> for TargetHp {
    fn from(cfg: crate::lora::HostLoraCfg) -> TargetHp {
        TargetHp::new(cfg.rank, cfg.alpha)
    }
}

/// One adaptable linear a model offers to a [`select::TargetSelector`].
/// `out`/`inn` live inside `spec`, as DATA - so a selector (and an
/// [`AdapterKind`] constructor) never has to re-derive a model's own
/// dimensions the way a hard-coded leaf table does.
#[derive(Clone, Debug)]
pub struct LinearSite {
    /// Full base tensor name a fold writes into (e.g.
    /// `"double_blocks.0.img.attn.wq.weight"`).
    pub name: String,
    /// The leaf name used for exact/suffix matching (e.g. `"wq"`).
    pub leaf: &'static str,
    /// The transformer layer/block index, if any - selectors filter on
    /// this field directly rather than parsing it back out of `name`.
    pub layer: Option<usize>,
    pub spec: TargetSpec,
    /// The serialization key stem, when it differs from `name`. `None`
    /// means "use `name`" - true for every crate with one adapter per base
    /// tensor. It must differ when several sites share ONE fold
    /// destination (flux2's `wq`/`wk`/`wv` all target the same fused
    /// `qkv.weight` at different `spec.row0` offsets): those sites cannot
    /// all serialize under `name`, or [`AdapterSet::to_tensors`] would
    /// collide three adapters onto one `.lora_a`/`.lora_b` pair.
    pub save_name: Option<String>,
}

impl LinearSite {
    fn ser_name(&self) -> &str {
        self.save_name.as_deref().unwrap_or(&self.name)
    }
}

/// A model that can enumerate the linears a [`select::TargetSelector`] may
/// target. This is the manifest-driven enumeration style
/// (`crates/supir/src/lora.rs`'s today) generalized to every model.
pub trait AdaptableLinears {
    fn linear_sites(&self) -> Vec<LinearSite>;
}

/// The on-disk key spelling for one adapter tensor pair. `Brain` is this
/// repo's own writer convention (`<name>.lora_a`/`.lora_b`); the other three
/// are the third-party spellings `read_external_adapter`'s
/// (now-superseded) `EXTERNAL_SUFFIXES` table recognized on read, plus
/// ltxv's own ComfyUI-style writer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyStyle {
    Brain,
    Peft { prefix: &'static str },
    DownUp,
    DotDownUp,
}

impl KeyStyle {
    /// Map a canonical suffix (as returned by [`AdapterKind::to_tensors`],
    /// e.g. `".lora_a"`) to this style's on-disk spelling. A suffix this
    /// style has no special spelling for passes through unchanged.
    pub fn suffix(&self, canonical: &str) -> String {
        match (self, canonical) {
            (KeyStyle::Peft { .. }, kind::LORA_A) => ".lora_A.weight".to_string(),
            (KeyStyle::Peft { .. }, kind::LORA_B) => ".lora_B.weight".to_string(),
            (KeyStyle::DownUp, kind::LORA_A) => ".lora_down.weight".to_string(),
            (KeyStyle::DownUp, kind::LORA_B) => ".lora_up.weight".to_string(),
            (KeyStyle::DotDownUp, kind::LORA_A) => ".lora.down.weight".to_string(),
            (KeyStyle::DotDownUp, kind::LORA_B) => ".lora.up.weight".to_string(),
            (_, s) => s.to_string(),
        }
    }

    pub fn prefix(&self) -> &'static str {
        match self {
            KeyStyle::Peft { prefix } => prefix,
            _ => "",
        }
    }

    /// `base_name` is the exact key a caller's base-weight map uses (so
    /// `fold_into`'s lookups can use [`LinearSite::name`] directly); every
    /// known adapter naming convention in this tree - brain's own,
    /// ComfyUI's, PEFT's - names the adapter tensor against the STEM, so a
    /// trailing `.weight` is stripped before the suffix is appended.
    pub fn format(&self, base_name: &str, canonical_suffix: &str) -> String {
        let stem = base_name.strip_suffix(".weight").unwrap_or(base_name);
        format!("{}{}{}", self.prefix(), stem, self.suffix(canonical_suffix))
    }
}

/// One parameter-efficient adapter parameterization for a single linear:
/// the conjunction of its [`AdapterDefinition`] (schema), [`AdapterExecution`]
/// (what it does to a linear) and [`AdapterOptimization`] (how it trains),
/// plus the instance lifecycle. Implementors: [`crate::lora::LoraPair`] (LoRA,
/// wrapping [`crate::lora::Pair`] unchanged) today; DoRA/LoKr/IA3 later.
///
/// `Grads` (on [`AdapterExecution`]) is an associated type, NOT `dw: &[f32]`,
/// because the device trainers in this tree (flux2's
/// `LoraAdapter::step_projected`, wan's `project`/`step_projected` split)
/// compute an adapter's gradient directly from low-rank device intermediates
/// and never materialize a dense `dL/dW_eff` to project - a
/// `step(&mut self, dw: &[f32])` signature would exclude exactly those (the
/// *default*, not exceptional) training paths.
pub trait AdapterKind: AdapterDefinition + AdapterExecution + AdapterOptimization + Sized + Send {
    /// Fresh adapter for one target. `init` is the CALLER's distribution,
    /// drawn in the same order [`crate::lora::Pair::new`] always has, so
    /// every existing seed keeps reproducing bit-identical adapters.
    fn new(spec: TargetSpec, hp: TargetHp, init: &mut dyn FnMut() -> f32) -> Self;

    fn spec(&self) -> TargetSpec;
    fn hp(&self) -> &TargetHp;

    fn to_tensors(&self) -> Vec<(&'static str, Vec<usize>, Vec<f32>)>;

    /// `get(canonical_suffix)` returns the tensor this adapter should load
    /// for that suffix, if present in the source file.
    fn load_tensors(&mut self, get: &dyn Fn(&str) -> Option<TensorShapeAndData>) -> Result<(), String>;
}

/// One target's low-rank correction, borrowed from the adapter that owns it:
/// `Δy = scale·B·(A·x)` with `A [rank, inn]` and `B [out, rank]`, both
/// row-major. `scale` is the kind's own `α/r` already multiplied by the
/// caller's strength.
#[derive(Clone, Copy, Debug)]
pub struct LowRank<'a> {
    pub a: &'a [f32],
    pub b: &'a [f32],
    pub rank: usize,
    pub scale: f32,
}

/// The precision a model will STORE the base weights at - the one fact that
/// decides whether an adapter may be folded into them.
///
/// This exists because the two halves of the decision used to live in
/// different files that did not know about each other: a pipeline folded the
/// delta into a host tensor map, and a builder several calls later quantized
/// that map. INT8 has 256 levels and a trained LoRA delta is typically a
/// fraction of one, so `round((w + δ)/s)` returned the BASE code for most
/// weights and the adapter was discarded - silently, on a run that reported
/// the adapter as loaded (`crates/flux2/tests/it/lora_requant_int8.rs` and
/// `crates/wan/tests/it/lora_int8_delivery.rs` measure it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaseStorage {
    /// The base weights reach the device as the floats they already are
    /// (f32/f16). The fold adds the delta to the f32 host weights, so it is
    /// exact for an f32 device copy; a 16-bit device copy rounds the folded
    /// weight as it rounds any weight, to its own spacing, not to a quantizer
    /// grid.
    Dense,
    /// The base weights are re-quantized on the way to the device (INT8,
    /// INT4, ...). A fold would put the delta on the weight grid, so there
    /// is no safe fold and [`AdapterSet::delivery`] does not offer one.
    Quantized,
}

/// The fold half of a [`Delivery`]: an adapter bound to a base storage that
/// can absorb its delta exactly.
///
/// [`AdapterSet::delivery`] is its ONLY constructor and hands one out only for
/// [`BaseStorage::Dense`], so the fold-then-quantize path is not merely
/// discouraged - a quantized build has no value of this type to call
/// [`Folder::into_tensors`] with. Same shape as `flux2::pipeline`'s `Anchored`
/// newtype: the guarantee is the type, not a comment asking callers to
/// remember.
pub struct Folder<'a, K: AdapterKind> {
    set: &'a AdapterSet<K>,
    strength: f32,
}

impl<K: AdapterKind> Folder<'_, K> {
    /// Add every target's delta into `dst`, validating that each destination
    /// exists and is long enough BEFORE writing any of them - so a rejected
    /// adapter leaves the map exactly as it was rather than half folded.
    ///
    /// An absent or short target is an error naming the tensor, never a skip:
    /// a fold that quietly drops a target returns base-model output from a run
    /// the user believes is adapted.
    pub fn into_tensors(self, dst: &mut HashMap<String, (Vec<usize>, Vec<f32>)>) -> Result<(), String> {
        for (site, _) in &self.set.entries {
            let (_, data) = dst.get(&site.name).ok_or_else(|| format!("adapter fold: missing base tensor {:?}", site.name))?;
            if data.len() < site.spec.dest_len() {
                return Err(format!("adapter fold: {:?} has {} elements, need at least {}", site.name, data.len(), site.spec.dest_len()));
            }
        }
        for (site, k) in &self.set.entries {
            let (_, data) = dst.get_mut(&site.name).expect("validated above");
            k.delta_into(self.strength, data);
        }
        Ok(())
    }

    /// How many targets this fold covers - what a caller logs to say how much
    /// of the model an adapted run actually changed.
    pub fn targets(&self) -> usize {
        self.set.entries.len()
    }
}

/// How an adapter reaches inference, decided once by the base storage.
///
/// Both arms must be handled - that is the point of returning an enum rather
/// than a `fold_into` a caller can reach unconditionally. A model that has no
/// runtime path yet must say so at the `Runtime` arm, loudly, instead of
/// falling through to a fold the quantizer then erases.
pub enum Delivery<'a, K: AdapterKind> {
    /// Dense base: fold the delta into the weights. Exact, and free at
    /// inference.
    Fold(Folder<'a, K>),
    /// Quantized base: leave the weights exactly as the checkpoint says (the
    /// same bit-exact tensors the no-adapter path uses) and apply these
    /// corrections to the activations at runtime.
    ///
    /// [`crate::lora::RuntimeLora`] is the shared carrier `flux2` already
    /// builds and `model::dispatch::lora_rows_off` already dispatches, so a
    /// model reaching this arm gets the same upload, the same
    /// `lora_delta.wgsl` epilogue, and the same "every rectangle must be
    /// claimed by some linear" check as every other model - not a second
    /// mechanism shaped like the first.
    Runtime(crate::lora::RuntimeLora),
}

/// A tensor's shape alongside its flat row-major data, exactly what
/// [`AdapterKind::load_tensors`]'s lookup closure hands back per suffix.
pub type TensorShapeAndData = (Vec<usize>, Vec<f32>);

/// The canonical-order engine every per-model `LoraAdapter`-shaped struct
/// hand-writes today: a `Vec<(LinearSite, K)>` in caller-declared order,
/// with the shared step/serialize/fold operations implemented once.
pub struct AdapterSet<K: AdapterKind> {
    entries: Vec<(LinearSite, K)>,
    key_style: KeyStyle,
    t: u64,
}

impl<K: AdapterKind> AdapterSet<K> {
    pub fn build(sites: Vec<LinearSite>, hp: TargetHp, key_style: KeyStyle, init: &mut dyn FnMut() -> f32) -> Self {
        let planned = sites.into_iter().map(|site| (site, hp)).collect();
        Self::build_planned(planned, key_style, init)
    }

    /// [`Self::build`], with a per-site [`TargetHp`] instead of one shared
    /// for every target - what a per-layer rank/alpha plan resolves to
    /// (see `super::plan::AdapterPlan::resolve`). `build` is the uniform
    /// special case, `planned.iter().map(|s| (s, hp))`.
    pub fn build_planned(planned: Vec<(LinearSite, TargetHp)>, key_style: KeyStyle, init: &mut dyn FnMut() -> f32) -> Self {
        let entries = planned.into_iter().map(|(site, hp)| {
            let k = K::new(site.spec, hp, init);
            (site, k)
        }).collect();
        AdapterSet { entries, key_style, t: 0 }
    }

    pub fn from_tensors(
        sites: Vec<LinearSite>,
        hp: TargetHp,
        key_style: KeyStyle,
        src: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    ) -> Result<Self, String> {
        Self::from_tensors_planned(sites.into_iter().map(|site| (site, hp)).collect(), key_style, src)
    }

    /// [`Self::from_tensors`], with a per-site [`TargetHp`] - see
    /// [`Self::build_planned`]. Each target's rank is still re-derived from
    /// its own tensor SHAPE where the source provides one
    /// ([`AdapterKind::load_tensors`]'s shape check) - `hp.rank` here only
    /// sizes the fresh adapter `load_tensors` then overwrites, and a
    /// mismatch between the two is a hard error from that check, never a
    /// silently wrong geometry.
    pub fn from_tensors_planned(
        planned: Vec<(LinearSite, TargetHp)>,
        key_style: KeyStyle,
        src: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    ) -> Result<Self, String> {
        let mut zero = || 0.0f32;
        let mut entries = Vec::with_capacity(planned.len());
        for (site, hp) in planned {
            let mut k = K::new(site.spec, hp, &mut zero);
            let name = site.ser_name().to_string();
            let get = |suffix: &str| -> Option<(Vec<usize>, Vec<f32>)> {
                src.get(&key_style.format(&name, suffix)).cloned()
            };
            k.load_tensors(&get).map_err(|e| format!("{name}: {e}"))?;
            entries.push((site, k));
        }
        Ok(AdapterSet { entries, key_style, t: 0 })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &(LinearSite, K)> {
        self.entries.iter()
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut (LinearSite, K)> {
        self.entries.iter_mut()
    }

    /// Random-access slice view, for a caller (e.g. a device trainer) that
    /// indexes directly into a known sub-range of the canonical order rather
    /// than walking every entry.
    pub fn as_slice(&self) -> &[(LinearSite, K)] {
        &self.entries
    }

    pub fn as_mut_slice(&mut self) -> &mut [(LinearSite, K)] {
        &mut self.entries
    }

    /// Optimiser steps already applied - see flux2's `steps_done`/
    /// `set_steps_done` for why this is worth persisting across a resume.
    pub fn steps(&self) -> u64 {
        self.t
    }

    pub fn set_steps(&mut self, t: u64) {
        self.t = t;
    }

    /// Chunk length 1, matching flux2's `step_projected` - documented there
    /// as bit-identical to a serial walk, which this must not disturb.
    pub fn step_projected(&mut self, grads: &[K::Grads], lr: f32) {
        self.t += 1;
        let t = self.t;
        backend_cpu::par::chunks_mut(&mut self.entries, 1, |i, chunk| {
            chunk[0].1.step(&grads[i], lr, t);
        });
    }

    /// **How this adapter must reach inference**, given the precision its
    /// base weights will be stored at. The single decision point for the
    /// fold-vs-runtime question in this workspace.
    ///
    /// * [`BaseStorage::Dense`] -> [`Delivery::Fold`], carrying the only
    ///   [`Folder`] that exists. Nothing re-rounds a dense sum, so folding is
    ///   exact and costs nothing at inference.
    /// * [`BaseStorage::Quantized`] -> [`Delivery::Runtime`], one
    ///   `RuntimeDelta` per target, in this set's canonical order. The base
    ///   weights stay untouched and quantize bit-exactly, exactly as they do
    ///   with no adapter at all.
    ///
    /// The error case is a kind with no `AdapterKind::low_rank` form against
    /// a quantized base: there is then neither a safe fold nor a runtime
    /// correction, and saying so is the only honest answer.
    pub fn delivery(&self, storage: BaseStorage, strength: f32) -> Result<Delivery<'_, K>, String> {
        match storage {
            BaseStorage::Dense => Ok(Delivery::Fold(Folder { set: self, strength })),
            BaseStorage::Quantized => {
                let mut out = Vec::with_capacity(self.entries.len());
                for (site, k) in &self.entries {
                    let lr = k.low_rank().ok_or_else(|| {
                        format!(
                            "adapter: {} has no low-rank runtime form, and folding it into a quantized base would round the delta onto the weight grid ({:?})",
                            K::kind_name(),
                            site.name
                        )
                    })?;
                    let s = lr.scale * strength;
                    out.push(crate::lora::RuntimeDelta {
                        key: site.name.clone(),
                        row0: site.spec.row0,
                        row_stride: site.spec.row_stride,
                        col0: site.spec.col0,
                        elems: site.spec.dest_len(),
                        // `B` carries the scale, exactly as `RuntimeDelta`
                        // defines it, so the upload and a late fold cannot
                        // disagree about it.
                        pair: crate::lora::Pair::from_ab(
                            site.spec.out,
                            site.spec.inn,
                            lr.rank,
                            lr.a.to_vec(),
                            lr.b.iter().map(|v| v * s).collect(),
                        ),
                    });
                }
                Ok(Delivery::Runtime(crate::lora::RuntimeLora::new(out)))
            }
        }
    }

    /// [`Self::delivery`] for a caller that only ever folds: the one-liner for
    /// a model whose base weights are consumed as the floats they are.
    ///
    /// `storage` is not decoration. Pass [`BaseStorage::Quantized`] and this
    /// refuses by name instead of folding, because a delta folded into weights
    /// that are then re-quantized is rounded onto the base weight's own grid
    /// and largely discarded. A caller that reaches that refusal wants
    /// [`Self::delivery`] and the [`Delivery::Runtime`] arm.
    pub fn fold_into(&self, dst: &mut HashMap<String, (Vec<usize>, Vec<f32>)>, storage: BaseStorage, strength: f32) -> Result<(), String> {
        match self.delivery(storage, strength)? {
            Delivery::Fold(f) => f.into_tensors(dst),
            Delivery::Runtime(_) => Err(format!(
                "adapter: a {storage:?} base has no safe fold - {} targets must be delivered as a runtime correction beside the quantized weights (AdapterSet::delivery)",
                self.entries.len()
            )),
        }
    }

    pub fn to_tensors(&self) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let mut out = Vec::new();
        for (site, k) in &self.entries {
            for (suffix, shape, data) in k.to_tensors() {
                out.push((self.key_style.format(site.ser_name(), suffix), shape, data));
            }
        }
        out
    }
}

#[cfg(test)]
mod list_tests {
    use super::AdapterSpec;

    /// Entries fold in the order given, an entry's own strength wins over the
    /// default, and a strength that is not a number is refused.
    #[test]
    fn an_adapter_list_keeps_order_and_per_entry_strength() {
        let l = AdapterSpec::parse_list("a.safetensors@0.6, b.brain ,,c@1.5", 0.8).unwrap();
        let got: Vec<(&str, f32)> = l.iter().map(|a| (a.path.as_str(), a.scale)).collect();
        assert_eq!(got, [("a.safetensors", 0.6), ("b.brain", 0.8), ("c", 1.5)]);
        assert!(AdapterSpec::parse_list("a@x", 1.0).unwrap_err().contains("not a strength"));
        assert!(AdapterSpec::parse_list("", 1.0).unwrap().is_empty());
    }
}
