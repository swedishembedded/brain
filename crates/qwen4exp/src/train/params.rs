// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for fine-tuning checkpoints whose largest tables never leave storage for
// its clients. If your team needs expertise in training hybrid sparse decoders then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The trainer's parameters: every text-model tensor it reads, by canonical name ([`crate::manifest`]), held in the
//! release's stored convention (a zero-centred norm gain as its `w`, applied as `1 + w`), so a trained tensor is
//! written back exactly as the release stores it.
//!
//! Not held: the PLE N-gram tables (row-addressed: a forward asks its [`Weights`] for the rows its tokens hash to and
//! no gradient ever densifies them), the derived integer buffers, the MTP head and the vision tower.
//!
//! [`ServedWeights`] goes the other way: a parameter set (a full fine-tune, or a base with an adapter folded in) served
//! as [`Weights`], so the serving forward ([`crate::Qwen4Model`]) runs what the trainer trained.

use std::collections::{BTreeMap, BTreeSet};

use model::hostmath::scalar::Fp;

use crate::config::Qwen4Config;
use crate::manifest::{Entry, Layout, Manifest, Role, Site, Trainability};
use crate::weights::Weights;

/// Named tensors in the stored convention.
#[derive(Clone, Debug, PartialEq)]
pub struct Params<T> {
    tensors: BTreeMap<String, Vec<T>>,
}

impl<T: Fp> Params<T> {
    pub fn new(tensors: BTreeMap<String, Vec<T>>) -> Params<T> {
        Params { tensors }
    }

    /// The tensor `name`.
    pub fn get(&self, name: &str) -> Result<&[T], String> {
        self.tensors.get(name).map(Vec::as_slice).ok_or_else(|| format!("qwen4exp train: no parameter {name}"))
    }

    pub fn get_mut(&mut self, name: &str) -> Result<&mut Vec<T>, String> {
        self.tensors.get_mut(name).ok_or_else(|| format!("qwen4exp train: no parameter {name}"))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &[T])> {
        self.tensors.iter().map(|(k, v)| (k.as_str(), v.as_slice()))
    }

    /// The same tensors in another float type.
    pub fn cast<U: Fp>(&self) -> Params<U> {
        Params { tensors: self.tensors.iter().map(|(k, v)| (k.clone(), super::math::cast(v))).collect() }
    }

    /// Every tensor, mutably.
    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut Vec<T>> {
        self.tensors.values_mut()
    }

    pub(crate) fn slot(&mut self, name: &str) -> Option<&mut [T]> {
        self.tensors.get_mut(name).map(Vec::as_mut_slice)
    }
}

/// The manifest of `cfg`'s release (its canonical names do not depend on the stored layout).
fn manifest(cfg: &Qwen4Config) -> Result<Manifest, String> {
    Manifest::from_config(cfg, Layout::Bf16)
}

/// The entries the trainer holds: the text model's, minus the row-addressed tables and the integer buffers.
fn held_entries(manifest: &Manifest) -> impl Iterator<Item = &Entry> {
    manifest
        .entries()
        .iter()
        .filter(|e| matches!(e.site, Site::Global | Site::Layer(_)) && !matches!(e.trainability, Trainability::Table | Trainability::Buffer))
}

/// Every tensor the trainer holds: canonical name, shape and whether it is a zero-centred gain.
pub fn held_params(cfg: &Qwen4Config) -> Result<Vec<(String, Vec<usize>, bool)>, String> {
    Ok(held_entries(&manifest(cfg)?).map(|e| (e.canonical.clone(), e.shape.iter().map(|&s| s as usize).collect(), e.zero_centered)).collect())
}

/// Every tensor the trainer reads, from `weights` (any encoding the source stores, decoded to f32), in the stored
/// convention.
pub fn load(cfg: &Qwen4Config, weights: &dyn Weights) -> Result<Params<f32>, String> {
    let manifest = manifest(cfg)?;
    let mut tensors = BTreeMap::new();
    for e in held_entries(&manifest) {
        let mut v = weights.tensor(&e.canonical)?;
        if e.zero_centered {
            v.iter_mut().for_each(|g| *g -= 1.0);
        }
        tensors.insert(e.canonical.clone(), v);
    }
    Ok(Params { tensors })
}

/// What a full fine-tune trains beyond the default set. The default trains every held tensor except the QSA indexer
/// (its selection is a discrete ranking: no loss gradient reaches it) and the PLE projections, norms and convolution
/// (the PLE tables are frozen and never densified; their projections stay frozen with them unless asked for).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FullTargets {
    /// Also train the PLE key/value projections, norms and convolution.
    pub ple: bool,
}

/// The names a full fine-tune of `cfg`'s text model trains under `targets`.
pub fn full_trainable(cfg: &Qwen4Config, targets: FullTargets) -> Result<BTreeSet<String>, String> {
    let manifest = manifest(cfg)?;
    let names = held_entries(&manifest).filter(|e| e.role != Role::Indexer && (targets.ple || e.role != Role::Ple)).map(|e| e.canonical.clone()).collect();
    Ok(names)
}

/// A parameter set served as [`Weights`]: the tensors of `params` (stored convention, applied gains served as
/// `1 + w`), the PLE rows from `table`.
pub struct ServedWeights<'a> {
    params: &'a Params<f32>,
    zero_centred: BTreeSet<String>,
    table: &'a dyn Weights,
}

impl<'a> ServedWeights<'a> {
    pub fn new(cfg: &Qwen4Config, params: &'a Params<f32>, table: &'a dyn Weights) -> Result<ServedWeights<'a>, String> {
        let manifest = manifest(cfg)?;
        let zero_centred = held_entries(&manifest).filter(|e| e.zero_centered).map(|e| e.canonical.clone()).collect();
        Ok(ServedWeights { params, zero_centred, table })
    }
}

impl Weights for ServedWeights<'_> {
    fn numel(&self, name: &str) -> Result<u64, String> {
        Ok(self.params.get(name)?.len() as u64)
    }

    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
        let v = self.params.get(name)?;
        let part = v.get(start as usize..(start + len) as usize).ok_or_else(|| format!("{name}: {start}+{len} is out of range"))?;
        let add = if self.zero_centred.contains(name) { 1.0 } else { 0.0 };
        Ok(part.iter().map(|v| v + add).collect())
    }

    fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
        self.table.ple_rows(layer, rows)
    }
}
