// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for loading, folding and serving
// fine-tuned adapters of any method across model families, for its clients. If
// your team needs expertise in parameter-efficient fine-tuning infrastructure
// then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The device adapter file: what a model's `.lora_a`/`.lora_b` (or DoRA, IA3,
//! LoKr) parameters are saved as, read back and folded, for every family.
//!
//! [`AdapterFile`] is the one reader. It checks what every kind shares (the
//! card, its adapter descriptor, the kind, rank and alpha, the linears'
//! recorded dimensions) and holds the kind's tensors; [`AdapterFile::into_low_rank`]
//! is the LoRA view every low-rank consumer takes ([`DeviceAdapter`]: the
//! pairs, the stacked expert pairs, the full tensors the adapter carries and
//! the leaves its sites answer to, each checked against the card), and
//! [`AdapterFile::fold_into`] adds any kind into a host base. The writers are
//! [`save_lora_with_lineage`] and [`save_pairs`]; [`FoldedSource`] folds a LoRA
//! file into a base streamed tensor by tensor.

mod folded;
mod write;

pub use folded::FoldedSource;
pub use write::{save_adapter, save_adapter_with_lineage, save_lora_with_lineage, save_model_adapter, save_pairs, AdapterFamily, PairToSave};

use std::collections::{BTreeMap, BTreeSet, HashMap};

use checkpoint::st::ModelCard;

use super::delta;
use super::device::param_name;
use super::kind::{lokr_factors, DeviceKind, DORA_A, DORA_B, DORA_M, IA3_D, LOKR_W1, LOKR_W2, LORA_A, LORA_B};
use super::SAVED_SUFFIX;


/// One linear's low-rank pair as an adapter file stores it: `A [r, in]`
/// and `B [out, r]`, row-major, UNSCALED - the adapter's `alpha/rank`
/// lives once on [`DeviceAdapter`], not multiplied into either factor.
#[derive(Clone)]
pub struct AdapterSite {
    /// The base weight this pair corrects (e.g. `blocks.0.attn.wq.weight`).
    pub base: String,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl AdapterSite {
    /// `(out, in)` of the base weight this pair corrects, for a rank-`r`
    /// adapter.
    pub fn dims(&self, r: u32) -> (usize, usize) {
        (self.b.len() / r as usize, self.a.len() / r as usize)
    }
}

/// An adapter written by [`save_adapter`], read into host memory and
/// validated, with no base model involved. Both dispositions of an
/// adapter start here: [`fold_adapter_into`] adds its delta into a host
/// base, and a model that applies it at runtime uploads the pairs beside
/// an unmodified resident base.
#[derive(Clone)]
pub struct DeviceAdapter {
    pub rank: u32,
    pub alpha: f32,
    /// Every targeted linear, sorted by base name.
    pub sites: Vec<AdapterSite>,
    /// Base tensors the adapter carries in full (PEFT's `modules_to_save`), sorted by name: each REPLACES the
    /// base's tensor of that name wherever the adapter applies. Empty for an adapter of factors only.
    pub saved: Vec<SavedTensor>,
    /// Stacked expert pairs (per-expert factors over an `[experts, out, in]` bank), sorted by base name. Only the
    /// readers that take them fill it ([`read_adapter_with_experts`], [`parse_adapter_with_experts`]); the linear
    /// readers refuse a file that holds one, so a consumer that knows only [`Self::sites`] never drops one.
    pub experts: Vec<ExpertPair>,
    /// The leaf of the site each pair corrects as the model that saved it declares the site, by pair base name,
    /// when the file records it ([`LEAVES_KEY`]); empty for a file that records none. Read it through
    /// [`DeviceAdapter::leaf`].
    pub leaves: BTreeMap<String, String>,
}

/// One stacked expert pair as an adapter file stores it: `A [experts, r, in]` and `B [experts, out, r]`,
/// row-major, UNSCALED (the adapter's `alpha / rank` applies, as for [`AdapterSite`]). Expert `e`'s pair corrects
/// expert `e`'s `[out, in]` matrix of the bank `base` names.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertPair {
    /// The expert bank this pair corrects (e.g. `layers.20.mlp.experts.w13`).
    pub base: String,
    /// Experts in the bank.
    pub experts: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl ExpertPair {
    /// `(out, in)` of each expert's matrix, for a rank-`r` adapter.
    pub fn dims(&self, r: u32) -> (usize, usize) {
        let per = self.experts * r as usize;
        (self.b.len() / per, self.a.len() / per)
    }

    /// Expert `e`'s `(A [r, in], B [out, r])`.
    pub fn expert(&self, e: usize, r: u32) -> (&[f32], &[f32]) {
        let (out, inn) = self.dims(r);
        let r = r as usize;
        (&self.a[e * r * inn..(e + 1) * r * inn], &self.b[e * out * r..(e + 1) * out * r])
    }
}

/// A base tensor an adapter carries in full: `data` is the whole tensor, in the base's own layout.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedTensor {
    /// The base tensor's name (a norm gain, a gate scalar, a linear).
    pub base: String,
    pub data: Vec<f32>,
}

impl DeviceAdapter {
    /// The factor the low-rank product is scaled by: `alpha / rank`.
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    /// The leaf of the site the pair over `base` corrects (the unit a card's `targets` and a bank's targets name):
    /// the recorded one ([`Self::leaves`]), else the base name's last component without `.weight`.
    pub fn leaf<'a>(&'a self, base: &'a str) -> &'a str {
        self.leaves.get(base).map_or_else(|| leaf_of(base), String::as_str)
    }
}


fn invalid(path: &str, what: String) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{path}: {what}"))
}

/// A saved device adapter of any kind: card fields, per-linear dimensions and tensors, checked for what every kind
/// shares. See the module doc.
#[derive(Clone)]
pub struct AdapterFile {
    pub kind: DeviceKind,
    pub rank: u32,
    pub alpha: f32,
    pub targets: Vec<String>,
    /// `(out, in)` of every linear the file adapts, when it records them.
    pub dims: HashMap<String, (usize, usize)>,
    pub tensors: HashMap<String, Vec<f32>>,
    /// The file's card, adapter descriptor included.
    pub card: ModelCard,
    /// Every tensor's shape as the header records it.
    shapes: HashMap<String, Vec<usize>>,
    /// The file's `brain.config` text, which records the sites' leaves ([`LEAVES_KEY`]).
    config: Option<String>,
    /// What names the file in an error.
    origin: String,
}

impl AdapterFile {
    pub fn read(path: &str) -> std::io::Result<AdapterFile> {
        AdapterFile::from_model(checkpoint::st::load_safetensors(path)?, path)
    }

    /// [`Self::read`] over bytes the caller already holds; `origin` only names them in an error.
    pub fn parse(bytes: &[u8], origin: &str) -> std::io::Result<AdapterFile> {
        AdapterFile::from_model(checkpoint::st::parse_safetensors(bytes).map_err(|e| invalid(origin, e))?, origin)
    }

    fn from_model(st: checkpoint::st::StModel, origin: &str) -> std::io::Result<AdapterFile> {
        let card = st.card().ok_or_else(|| invalid(origin, "has no ModelCard".into()))?;
        let a = card.adapter.as_ref().ok_or_else(|| invalid(origin, "its card has no adapter descriptor".into()))?;
        let names: Vec<&str> = DeviceKind::ALL.iter().map(|k| k.name()).collect();
        let kind = DeviceKind::from_name(&a.kind).ok_or_else(|| invalid(origin, format!("adapter kind {:?} is not one of {}", a.kind, names.join(", "))))?;
        if a.per_target.is_some() {
            return Err(invalid(origin, "declares per-target rank/alpha, which device adapters do not carry".into()));
        }
        let rank = a.rank.ok_or_else(|| invalid(origin, "adapter has no rank".into()))?;
        if rank == 0 {
            return Err(invalid(origin, "adapter rank is 0".into()));
        }
        // Only a LoRA pair has a stacked form (one pair per expert of a bank); another kind's factor shaped so would
        // also fill a matrix with its flat data, so it is refused by its shape rather than misread.
        if kind != DeviceKind::Lora {
            let mut stacked: Vec<&String> = st.shapes.iter().filter(|(_, shape)| shape.len() > 2).map(|(n, _)| n).collect();
            stacked.sort();
            if let Some(name) = stacked.first() {
                return Err(invalid(origin, format!("{name} is a stacked factor {:?}; a {} adapter adapts linears only", st.shapes[*name], kind.name())));
            }
        }
        let dims = st
            .config()
            .get("sites")
            .and_then(|s| s.as_object())
            .map(|o| o.iter().filter_map(|(k, v)| Some((k.clone(), (v.get(0)?.as_u64()? as usize, v.get(1)?.as_u64()? as usize)))).collect())
            .unwrap_or_default();
        let (alpha, targets) = (a.alpha.unwrap_or(rank as f32), a.targets.clone().unwrap_or_default());
        let config = st.metadata.get(checkpoint::st::CONFIG_KEY).cloned();
        Ok(AdapterFile { kind, rank, alpha, targets, dims, tensors: st.tensors, card, shapes: st.shapes, config, origin: origin.to_string() })
    }

    /// The factor the kind's product is scaled by: `alpha / rank`.
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    /// The base weights the file adapts, sorted.
    pub fn bases(&self) -> Vec<String> {
        let first = self.kind.suffixes()[0];
        let mut bases: Vec<String> = self.tensors.keys().filter_map(|n| n.strip_suffix(first)).map(str::to_string).collect();
        bases.sort();
        bases
    }

    fn tensor(&self, base: &str, suffix: &str) -> Result<&Vec<f32>, String> {
        self.tensors.get(&param_name(base, suffix)).ok_or_else(|| format!("{base}: the adapter has no {suffix} tensor"))
    }

    /// The LoRA view every low-rank consumer takes: the pairs, checked.
    ///
    /// Everything the file claims is checked before a caller sees it: the card must describe a `"lora"` adapter,
    /// every `.lora_a` needs its `.lora_b` (and the reverse), both factors must be whole multiples of the rank, the
    /// card's targets must be the leaves the pairs correct, and the full tensors it carries must be exactly the
    /// ones the card lists in `modules_to_save`. A stacked expert pair (rank-3 factors, [`ExpertPair`]) is taken only
    /// with `take_experts`; otherwise it is refused by name, since the consumer applies linear pairs only. The
    /// factors move out of the file rather than being copied.
    pub fn into_low_rank(mut self, take_experts: bool) -> std::io::Result<DeviceAdapter> {
        let adapter_path = self.origin.as_str();
        let a = self.card.adapter.as_ref().expect("checked when read");
        // `Adapter.kind` is load-bearing: the math below IS the lora product, and a DoRA/LoKr file applied through
        // it would be silently wrong.
        if self.kind != DeviceKind::Lora {
            return Err(invalid(adapter_path, format!("a {:?} adapter has no low-rank form, so the low-rank serving paths cannot take it (fold it with adapter::file::AdapterFile::fold_into, or attach it as a runtime overlay)", a.kind)));
        }
        let (rank, alpha) = (self.rank, self.alpha);
        let st_tensors = &mut self.tensors;
        if let Some(orphan) = st_tensors.keys().filter_map(|n| n.strip_suffix(LORA_B)).find(|base| !st_tensors.contains_key(&format!("{base}{LORA_A}"))) {
            return Err(invalid(adapter_path, format!("{orphan}{LORA_B} has no matching {LORA_A}")));
        }
        let mut names: Vec<String> = st_tensors.keys().filter_map(|n| n.strip_suffix(LORA_A)).map(str::to_string).collect();
        names.sort();
        let r = rank as usize;
        let mut sites = Vec::with_capacity(names.len());
        let mut experts = Vec::new();
        for base in names {
            let (an, bn) = (format!("{base}{LORA_A}"), format!("{base}{LORA_B}"));
            let a = st_tensors.remove(&an).expect("listed above");
            let b = st_tensors.remove(&bn).ok_or_else(|| invalid(adapter_path, format!("missing {base}{LORA_B}")))?;
            let shape_of = |name: &str| self.shapes.get(name).cloned().ok_or_else(|| invalid(adapter_path, format!("{name} has no shape in the file's header")));
            let (a_shape, b_shape) = (shape_of(&an)?, shape_of(&bn)?);
            match pair_shape(&base, r, &a_shape, &b_shape).map_err(|why| invalid(adapter_path, why))? {
                PairShape::Linear => {
                    if a.is_empty() || b.is_empty() || !a.len().is_multiple_of(r) || b.len() % r != 0 {
                        return Err(invalid(adapter_path, format!("{base}: factor sizes {} / {} are not whole rank-{rank} matrices", a.len(), b.len())));
                    }
                    sites.push(AdapterSite { base, a, b });
                }
                PairShape::Stacked { experts: e, out, inn } => {
                    if !take_experts {
                        return Err(invalid(
                            adapter_path,
                            format!("{base}: a stacked expert pair (A {a_shape:?}, B {b_shape:?}); this reader applies linear pairs only - read it with read_adapter_with_experts and serve it through an adapter bank that targets expert sites"),
                        ));
                    }
                    debug_assert_eq!((a.len(), b.len()), (e * r * inn, e * out * r), "the header shapes describe the data");
                    experts.push(ExpertPair { base, experts: e, a, b });
                }
            }
        }
        if sites.is_empty() && experts.is_empty() {
            return Err(invalid(adapter_path, "contains no adapter pairs".into()));
        }
        let bases: Vec<&str> = sites.iter().map(|s| s.base.as_str()).chain(experts.iter().map(|p| p.base.as_str())).collect();
        let leaves = recorded_leaves(self.config.as_deref(), &bases).map_err(|why| invalid(adapter_path, why))?;
        if let Some(declared) = a.targets.as_deref() {
            check_declared_targets(declared, bases.iter().map(|b| leaves.get(*b).map_or_else(|| leaf_of(b), String::as_str))).map_err(|why| invalid(adapter_path, why))?;
        }
        // The full tensors: the card lists them, the file holds each as `<name>.saved`; a listed one the file lacks,
        // or one the card does not list, is a file that disagrees with its card.
        let mut listed = a.modules_to_save.clone().unwrap_or_default();
        listed.sort();
        listed.dedup();
        let mut saved = Vec::with_capacity(listed.len());
        for base in listed {
            let data = st_tensors.remove(&format!("{base}{SAVED_SUFFIX}")).ok_or_else(|| invalid(adapter_path, format!("its card lists {base} in modules_to_save but the file holds no {base}{SAVED_SUFFIX}")))?;
            saved.push(SavedTensor { base, data });
        }
        if let Some(unlisted) = st_tensors.keys().find(|n| n.ends_with(SAVED_SUFFIX)) {
            return Err(invalid(adapter_path, format!("{unlisted} is a saved tensor its card does not list in modules_to_save")));
        }
        Ok(DeviceAdapter { rank, alpha, sites, saved, experts, leaves })
    }


    /// Fold the adapter into `base` (name -> row-major data), in place, whatever its kind. Every target is checked
    /// against `base` before any weight is written, so a refused adapter leaves `base` untouched.
    ///
    /// A LoRA file folds through its low-rank view ([`Self::into_low_rank`]): each pair adds `(alpha / rank) B A`,
    /// a stacked expert pair ([`ExpertPair`]) folds into an f32 expert bank held as one tensor `[experts, out, in]`
    /// under its base name, expert by expert, and a full tensor the adapter carries replaces the base's. (A bank kept
    /// in its quantized encoding has no fold: the delta would have to be re-quantized onto the bank's grid; such an
    /// adapter is served beside the bank, [`crate::adapter::bank::AdapterBank::correct_experts`].) DoRA rescales
    /// each row of `W + scale B A` to `(1 + m) |W|`, IA3 scales each row by `1 + d`, LoKr adds the Kronecker
    /// product of its factors element by element, never as a dense temporary.
    pub fn fold_into(&self, base: &mut HashMap<String, Vec<f32>>) -> std::io::Result<()> {
        if self.kind == DeviceKind::Lora {
            return fold_low_rank(base, self.clone().into_low_rank(true)?, &self.origin);
        }
        self.fold_other(base).map_err(|why| invalid(&self.origin, why))
    }

    /// [`Self::fold_into`] for the kinds without a low-rank form.
    fn fold_other(&self, base: &mut HashMap<String, Vec<f32>>) -> Result<(), String> {
        let bases = self.bases();
        if bases.is_empty() {
            return Err("the adapter holds no tensors of its kind".into());
        }
        let scale = self.scale();
        let mut plan: Vec<(String, Fold)> = Vec::new();
        for name in &bases {
            let w = base.get(name).ok_or_else(|| format!("base has no weight named {name}"))?;
            let fold = match self.kind {
                DeviceKind::Lora => unreachable!("a LoRA file folds through its low-rank view"),
                DeviceKind::Ia3 => {
                    let d = self.tensor(name, IA3_D)?;
                    if d.is_empty() || w.len() % d.len() != 0 {
                        return Err(format!("{name}: {} channel scales do not divide the base weight's {} values", d.len(), w.len()));
                    }
                    Fold::Ia3
                }
                DeviceKind::Dora => {
                    let (a, b, mu) = (self.tensor(name, DORA_A)?, self.tensor(name, DORA_B)?, self.tensor(name, DORA_M)?);
                    let r = self.rank as usize;
                    let (inn, out) = (a.len() / r, b.len() / r);
                    if out * inn != w.len() || mu.len() != out {
                        return Err(format!("{name}: adapter is [{out}, {inn}] but the base weight holds {} values", w.len()));
                    }
                    Fold::Dora
                }
                DeviceKind::Lokr => {
                    let (w1, w2) = (self.tensor(name, LOKR_W1)?, self.tensor(name, LOKR_W2)?);
                    let (out, inn) = *self.dims.get(name).ok_or_else(|| format!("{name}: the file does not record this linear's dimensions"))?;
                    let (a, c, b, d) = lokr_factors(out, inn);
                    if out * inn != w.len() || w1.len() != a * b || w2.len() != c * d {
                        return Err(format!("{name}: LoKr factors {} and {} do not fit a [{out}, {inn}] weight", w1.len(), w2.len()));
                    }
                    Fold::Lokr { out, inn }
                }
            };
            plan.push((name.clone(), fold));
        }
        for (name, fold) in plan {
            let w = base.get_mut(&name).expect("validated above");
            match fold {
                Fold::Dora => {
                    let (a, b, mu) = (self.tensor(&name, DORA_A)?, self.tensor(&name, DORA_B)?, self.tensor(&name, DORA_M)?);
                    let r = self.rank as usize;
                    let (inn, out) = (a.len() / r, b.len() / r);
                    // Row o of the folded weight is (1 + mu_o) |W_o| times the unit
                    // direction of W_o + scale (B A)_o.
                    let mut row = vec![0.0f32; inn];
                    for o in 0..out {
                        let wo = &mut w[o * inn..(o + 1) * inn];
                        row.copy_from_slice(wo);
                        delta::low_rank(&mut row, a, &b[o * r..(o + 1) * r], r, scale);
                        let nw = wo.iter().map(|v| v * v).sum::<f32>().sqrt();
                        let nv = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-15);
                        let g = (1.0 + mu[o]) * nw / nv;
                        for i in 0..inn {
                            wo[i] = g * row[i];
                        }
                    }
                }
                Fold::Ia3 => {
                    let d = self.tensor(&name, IA3_D)?;
                    let inn = w.len() / d.len();
                    for (o, row) in w.chunks_mut(inn).enumerate() {
                        let g = 1.0 + d[o];
                        row.iter_mut().for_each(|v| *v *= g);
                    }
                }
                Fold::Lokr { out, inn } => {
                    let (w1, w2) = (self.tensor(&name, LOKR_W1)?, self.tensor(&name, LOKR_W2)?);
                    let (a, c, b, d) = lokr_factors(out, inn);
                    delta::kronecker(w, w1, (a, b), w2, (c, d), scale);
                }
            }
        }
        Ok(())
    }
}

enum Fold {
    Dora,
    Ia3,
    Lokr { out: usize, inn: usize },
}

/// Read and validate a LoRA adapter file written by [`save_adapter`]: [`AdapterFile::read`] and its
/// [`AdapterFile::into_low_rank`] view. A stacked expert pair is refused by name: this reader's consumers apply
/// linear pairs only. [`read_adapter_with_experts`] takes both.
pub fn read_adapter(adapter_path: &str) -> std::io::Result<DeviceAdapter> {
    AdapterFile::read(adapter_path)?.into_low_rank(false)
}

/// [`read_adapter`] for a consumer that also applies stacked expert pairs: they land in [`DeviceAdapter::experts`],
/// each checked to be `A [experts, rank, in]` and `B [experts, out, rank]` at the card's rank.
pub fn read_adapter_with_experts(adapter_path: &str) -> std::io::Result<DeviceAdapter> {
    AdapterFile::read(adapter_path)?.into_low_rank(true)
}

/// [`read_adapter`] over bytes the caller already holds, so the bytes a caller hashed or verified are the very bytes
/// the factors come from - there is no second read of the file for it to change under. Returns the file's card too,
/// parsed from the same bytes, for a caller that checks what the card says (its base, its family). `origin` only
/// names the bytes in an error.
pub fn parse_adapter(bytes: &[u8], origin: &str) -> std::io::Result<(DeviceAdapter, ModelCard)> {
    let file = AdapterFile::parse(bytes, origin)?;
    let card = file.card.clone();
    Ok((file.into_low_rank(false)?, card))
}

/// [`parse_adapter`] taking stacked expert pairs too, as [`read_adapter_with_experts`].
pub fn parse_adapter_with_experts(bytes: &[u8], origin: &str) -> std::io::Result<(DeviceAdapter, ModelCard)> {
    let file = AdapterFile::parse(bytes, origin)?;
    let card = file.card.clone();
    Ok((file.into_low_rank(true)?, card))
}

/// Fold the adapter file at `adapter_path`, of any kind, into a base model's host tensor map (name -> row-major
/// data), in place ([`AdapterFile::fold_into`]). Returns the adapter's `(rank, alpha)` from its card - the fold
/// needs no `targets` (only the tensors the file holds), so callers build their own crate-local configuration from
/// this plus whatever `targets` they already know.
pub fn fold_adapter_into(base: &mut HashMap<String, Vec<f32>>, adapter_path: &str) -> std::io::Result<(u32, f32)> {
    let file = AdapterFile::read(adapter_path)?;
    file.fold_into(base)?;
    Ok((file.rank, file.alpha))
}

/// Add a LoRA adapter's pairs, stacked pairs and full tensors into `base`, every target checked first.
fn fold_low_rank(base: &mut HashMap<String, Vec<f32>>, adapter: DeviceAdapter, adapter_path: &str) -> std::io::Result<()> {
    for pair in &adapter.experts {
        let (out, inn) = pair.dims(adapter.rank);
        let w = base.get(&pair.base).ok_or_else(|| invalid(adapter_path, format!("base has no expert bank named {}", pair.base)))?;
        if w.len() != pair.experts * out * inn {
            return Err(invalid(adapter_path, format!("{}: adapter is {} x [{out}, {inn}] but the base bank holds {} values", pair.base, pair.experts, w.len())));
        }
    }
    for site in &adapter.sites {
        let (out, inn) = site.dims(adapter.rank);
        let w = base.get(&site.base).ok_or_else(|| invalid(adapter_path, format!("base has no weight named {}", site.base)))?;
        if w.len() != out * inn {
            return Err(invalid(adapter_path, format!("{}: adapter is [{out}, {inn}] but the base weight holds {} values", site.base, w.len())));
        }
    }
    for saved in &adapter.saved {
        let w = base.get(&saved.base).ok_or_else(|| invalid(adapter_path, format!("base has no tensor named {} for the adapter to replace", saved.base)))?;
        if w.len() != saved.data.len() {
            return Err(invalid(adapter_path, format!("{}: the adapter carries {} values but the base tensor holds {}", saved.base, saved.data.len(), w.len())));
        }
    }
    let scale = adapter.scale();
    for site in &adapter.sites {
        let w = base.get_mut(&site.base).expect("checked above");
        delta::low_rank(w, &site.a, &site.b, adapter.rank as usize, scale);
    }
    for pair in &adapter.experts {
        let (out, inn) = pair.dims(adapter.rank);
        let w = base.get_mut(&pair.base).expect("checked above");
        for (e, w_e) in w.chunks_exact_mut(out * inn).enumerate() {
            let (a, b) = pair.expert(e, adapter.rank);
            delta::low_rank(w_e, a, b, adapter.rank as usize, scale);
        }
    }
    for saved in adapter.saved {
        base.insert(saved.base, saved.data);
    }
    Ok(())
}

/// How a pair's two factors are shaped in the file: a linear pair (`A [r, in]`, `B [out, r]`, or the flat `[len]`
/// earlier writers used) or a stacked expert pair with its expert count.
enum PairShape {
    Linear,
    Stacked { experts: usize, out: usize, inn: usize },
}

/// The shape of `base`'s pair at rank `r`, from the header shapes of its factors; anything but a linear pair (1-D or
/// 2-D factors) or a stacked pair (`A [E, r, in]`, `B [E, out, r]`, the same `E`) is refused naming both shapes.
fn pair_shape(base: &str, r: usize, a: &[usize], b: &[usize]) -> Result<PairShape, String> {
    match (a, b) {
        (&[ea, ra, inn], &[eb, out, rb]) => {
            if ea == 0 || ea != eb || ra != r || rb != r || inn == 0 || out == 0 {
                return Err(format!("{base}: a stacked expert pair needs A [experts, {r}, in] and B [experts, out, {r}] over one expert count, the file holds A {a:?} and B {b:?}"));
            }
            Ok(PairShape::Stacked { experts: ea, out, inn })
        }
        _ if a.len() <= 2 && b.len() <= 2 => Ok(PairShape::Linear),
        _ => Err(format!("{base}: factors shaped A {a:?} and B {b:?} are neither a linear pair (A [rank, in], B [out, rank]) nor a stacked expert pair (A [experts, rank, in], B [experts, out, rank])")),
    }
}

/// The key of the adapter config's map from each pair's base name to the leaf of the site it corrects, as the model
/// that saved it declares the site ([`crate::adapter::LinearSite::leaf`], [`crate::adapter::sites::ExpertSite::leaf`]).
pub const LEAVES_KEY: &str = "leaves";

/// The base-to-leaf map a writer recorded ([`LEAVES_KEY`]) for the pairs over `bases`, empty for a file written
/// before writers recorded it. A config that does not parse, a map that is not an object of strings, one that names
/// a tensor the file holds no pair for, or one that misses a pair, is refused.
fn recorded_leaves(config: Option<&str>, bases: &[&str]) -> Result<BTreeMap<String, String>, String> {
    let Some(text) = config else { return Ok(Default::default()) };
    let config: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("its config does not parse: {e}"))?;
    let Some(map) = config.get(LEAVES_KEY) else { return Ok(Default::default()) };
    let map: BTreeMap<String, String> = serde_json::from_value(map.clone()).map_err(|e| format!("its config's {LEAVES_KEY:?} is not a map of tensor names to leaf names: {e}"))?;
    if let Some(extra) = map.keys().find(|k| !bases.contains(&k.as_str())) {
        return Err(format!("its config records the leaf of {extra}, which the file holds no pair for"));
    }
    if let Some(missing) = bases.iter().find(|b| !map.contains_key(**b)) {
        return Err(format!("its config records no leaf for {missing}"));
    }
    Ok(map)
}

/// The leaf a site corrects when the file records none: its base weight's last name component
/// (`blocks.0.attn.wq.weight` is `wq`).
fn leaf_of(base: &str) -> &str {
    let name = base.strip_suffix(".weight").unwrap_or(base);
    name.rsplit('.').next().unwrap_or(name)
}

/// The card's declared `targets` must be exactly the leaves its tensors
/// correct (`found`, one per pair). A card claiming attention over MLP tensors (or the reverse)
/// would be bound and served as something it is not; the message names
/// both sets so the mismatch is visible without opening the file.
fn check_declared_targets<'a>(declared: &[String], found: impl Iterator<Item = &'a str>) -> Result<(), String> {
    let found: BTreeSet<&str> = found.collect();
    let declared: BTreeSet<&str> = declared.iter().map(String::as_str).collect();
    if declared == found {
        return Ok(());
    }
    let list = |set: &BTreeSet<&str>| set.iter().copied().collect::<Vec<_>>().join(", ");
    Err(format!(
        "its card declares targets [{}] but its tensors correct [{}]; the card and the tensors must name the same linears",
        list(&declared),
        list(&found)
    ))
}
