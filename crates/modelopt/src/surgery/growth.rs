// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for growing a trained model into a
// larger one without starting pretraining over for its clients. If your team
// needs expertise in model growth, upcycling and progressive training then you
// can procure our services by sending an email to info@swedishembedded.com.

//! Model growth: a checkpoint made larger along the dimensions its model declares
//! ([`model::surgery::SurgeryGraph`]), each edit answering a [`Growth`] for the run's [`Lineage`]: what changed, which
//! source tensor every new tensor came from, how optimizer state migrates, and whether the edit preserves the function
//! by construction.
//!
//! * [`grow_depth`]: a new layer stack from the old one, each new layer kept, copied from a layer, or inserted as a
//!   copy whose output leaves are zero, so it adds nothing to the residual stream: the identity, which computes what
//!   the stack without it computes.
//! * [`grow_channels`]: channels appended to declared dimensions (an MLP's hidden channels for width, an attention
//!   layer's KV groups with their query heads for heads), each a copy of a source channel; the readers' lines of a
//!   copied channel and its copies split its weight evenly (Net2Net), so their sum is the source's contribution.
//! * [`grow_experts`]: experts appended to declared banks ([`RoutedExperts`]), each a copy of a source expert and its router row.
//! * [`upcycle_to_moe`]: a dense model's MLPs made banks of identical experts under a drawn router (sparse
//!   upcycling); in a family that renormalizes its top-k weights the experts' mixture is the dense MLP.
//! * [`reinit_vocabulary`]: a new vocabulary's tables, rows of tokens carried over by a declared map, every other row
//!   drawn afresh: the tokenizer transition of a curriculum (procedural warm-up, then natural text).
//!
//! **What is claimed.** [`Growth::function_preserving`] is set only by an edit whose construction computes the
//! parent's function in exact arithmetic (identity insertion, channel splitting, upcycling under renormalized
//! top-k); `modelopt` `it::growth` proves it on tiny CPU models by equal logits within a stated tolerance, and
//! [`deviation`] measures what any growth changed.
//! Layer copies and vocabulary re-initialization change the function and say so.
//!
//! **Optimizer state** ([`OptimizerMigration`]): a tensor whose values and shape are unchanged carries its moments
//! under its new name; every new or reshaped tensor starts from zero moments, the step count unchanged.
//! [`OptimizerMigration::apply`] moves a parent's moments onto the grown model by that rule, and
//! [`OptimizerMigration::migrate_file`] does it from a saved training state to the file a grown run starts from.

use std::collections::BTreeMap;

use model::surgery::{Axis, ChannelDim, LayerStack, RoutedExperts, Vocabulary};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{line_count, Change, Checkpoint, Tensor};

/// The lineage manifest's format.
pub const LINEAGE_FORMAT: &str = "brain.lineage/v1";

/// Where a layer of a grown stack comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerSource {
    /// The old layer, unchanged.
    Keep(usize),
    /// A copy of the old layer (changes the function).
    Copy(usize),
    /// A copy of the old layer with its output leaves zeroed: the identity.
    Identity(usize),
}

/// How optimizer state follows a growth edit.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptimizerMigration {
    /// `new tensor -> old tensor` whose moments it carries (same shape, same values).
    pub carried: BTreeMap<String, String>,
    /// Tensors that start from zero moments.
    pub reset: Vec<String>,
}

/// Reads a parent tensor's AdamW `(m, v)` moments, `None` when it has none ([`model::Model::read_moments`]).
pub type ReadMoments<'a> = &'a dyn Fn(&str) -> Option<(Vec<f32>, Vec<f32>)>;
/// Writes a grown tensor's moments ([`model::Model::write_moments`]).
pub type WriteMoments<'a> = &'a mut dyn FnMut(&str, &[f32], &[f32]) -> Result<(), String>;

impl OptimizerMigration {
    /// Move a parent's AdamW moments onto the grown model: every tensor of `grown` (name, element count) receives the
    /// moments `read_parent` gives for the tensor it carries from, or zero moments when it is reset. Refused, before
    /// anything is written: a grown tensor the migration names neither carried nor reset, a carried tensor whose
    /// parent has no moments or whose moments are another size.
    pub fn apply(&self, grown: &[(String, usize)], read_parent: ReadMoments<'_>, write: WriteMoments<'_>) -> Result<(), String> {
        let mut moved = Vec::with_capacity(grown.len());
        for (name, numel) in grown {
            let (m, v) = match self.carried.get(name) {
                Some(from) => {
                    let (m, v) = read_parent(from).ok_or_else(|| format!("migration: the parent has no moments for {from}"))?;
                    if m.len() != *numel || v.len() != *numel {
                        return Err(format!("migration: {from} has {} moments, {name} {numel} values", m.len()));
                    }
                    (m, v)
                }
                None if self.reset.contains(name) => (vec![0.0; *numel], vec![0.0; *numel]),
                None => return Err(format!("migration: {name} is neither carried nor reset")),
            };
            moved.push((name, m, v));
        }
        for (name, m, v) in moved {
            write(name, &m, &v)?;
        }
        Ok(())
    }

    /// [`Self::apply`] on disk: the parent's moments from its saved training state (or a moments file) at `parent`,
    /// the grown model's written to `out` as the file a fresh run of the grown model starts from
    /// ([`model::FitOpts::initial_moments`]).
    pub fn migrate_file(&self, parent: &std::path::Path, grown: &[(String, usize)], out: &std::path::Path) -> Result<(), String> {
        let saved = model::train::read_moments_file(parent).map_err(|e| e.to_string())?;
        let mut moved = model::train::Moments::new();
        self.apply(grown, &|n| saved.get(n).cloned(), &mut |n, m, v| {
            moved.insert(n.to_string(), (m.to_vec(), v.to_vec()));
            Ok(())
        })?;
        model::train::write_moments_file(out, &moved).map_err(|e| format!("{}: {e}", out.display()))
    }
}

/// One growth edit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Growth {
    /// The shapes, config values and parameter counts it changed.
    pub change: Change,
    /// `new tensor -> the old tensor its values came from` for every tensor it created or rewrote.
    pub mapping: BTreeMap<String, String>,
    pub optimizer: OptimizerMigration,
    /// The edit computes the parent's function in exact arithmetic (see the module doc for what proves it).
    pub function_preserving: bool,
    /// `[old id, new id]` of every token row a vocabulary re-initialization carried over.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub token_map: Vec<[usize; 2]>,
}

/// How far a grown model's predictions are from its parent's on the same inputs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Deviation {
    pub positions: usize,
    /// The largest absolute difference of any logit.
    pub max_abs_logit: f64,
    /// The mean over positions of `KL(parent || child)` of the softmax, in nats.
    pub mean_kl: f64,
}

/// The record of a grown model: its parent, its new architecture, every growth edit in order and the measured
/// deviation of its initial output from the parent's.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lineage {
    pub format: String,
    /// The parent checkpoint's content digest.
    pub parent: String,
    /// The grown model's config.
    pub architecture: Value,
    pub growth: Vec<Growth>,
    pub deviation: Option<Deviation>,
}

impl Lineage {
    pub fn new(parent: impl Into<String>, grown: &Checkpoint, growth: Vec<Growth>, deviation: Option<Deviation>) -> Lineage {
        Lineage { format: LINEAGE_FORMAT.to_string(), parent: parent.into(), architecture: grown.config.clone(), growth, deviation }
    }

    /// Every edit preserves the function by construction.
    pub fn function_preserving(&self) -> bool {
        self.growth.iter().all(|g| g.function_preserving)
    }
}

/// [`Deviation`] of `child` logits from `parent` logits, both `[positions, vocab]` row major.
pub fn deviation(parent: &[f32], child: &[f32], vocab: usize) -> Result<Deviation, String> {
    if vocab == 0 || parent.len() != child.len() || !parent.len().is_multiple_of(vocab) {
        return Err(format!("deviation: {} and {} logits are not two [positions, {vocab}] tables", parent.len(), child.len()));
    }
    let log_softmax = |row: &[f32]| -> Vec<f64> {
        let max = row.iter().fold(f64::NEG_INFINITY, |m, &x| m.max(x as f64));
        let lse = max + row.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln();
        row.iter().map(|&x| x as f64 - lse).collect()
    };
    let positions = parent.len() / vocab;
    let (mut max_abs, mut kl) = (0f64, 0f64);
    for (p, c) in parent.chunks(vocab).zip(child.chunks(vocab)) {
        max_abs = p.iter().zip(c).map(|(&a, &b)| (a as f64 - b as f64).abs()).fold(max_abs, f64::max);
        let (lp, lc) = (log_softmax(p), log_softmax(c));
        kl += lp.iter().zip(&lc).map(|(a, b)| a.exp() * (a - b)).sum::<f64>();
    }
    Ok(Deviation { positions, max_abs_logit: max_abs, mean_kl: kl / positions as f64 })
}

/// The layer a tensor of `stack` belongs to and its leaf.
fn layer_of<'a>(stack: &LayerStack, name: &'a str) -> Option<(usize, &'a str)> {
    let (i, leaf) = name.strip_prefix(stack.prefix.as_str())?.split_once('.')?;
    Some((i.parse().ok()?, leaf))
}

/// Grow `stack` to `plan.len()` layers, layer `i` of the new stack coming from `plan[i]`. Every old layer is kept
/// exactly once, in order; a per-layer config list (`stack.lists`) takes each new layer's source entry. Refused,
/// touching nothing: a source past the stack, an old layer not kept once in order, and a plan that adds nothing.
pub fn grow_depth(ck: &mut Checkpoint, stack: &LayerStack, plan: &[LayerSource]) -> Result<Growth, String> {
    let source = |s: &LayerSource| match *s {
        LayerSource::Keep(i) | LayerSource::Copy(i) | LayerSource::Identity(i) => i,
    };
    if let Some(bad) = plan.iter().map(source).find(|&i| i >= stack.count) {
        return Err(format!("{}: layer {bad} is past its {} layers", stack.name, stack.count));
    }
    let kept: Vec<usize> = plan.iter().filter_map(|s| if let LayerSource::Keep(i) = s { Some(*i) } else { None }).collect();
    if kept != (0..stack.count).collect::<Vec<_>>() {
        return Err(format!("{}: every old layer must be kept exactly once and in order (kept {kept:?})", stack.name));
    }
    if plan.len() == stack.count {
        return Err(format!("{}: the plan adds no layer", stack.name));
    }
    let mut lists = Vec::new();
    for key in &stack.lists {
        let list = super::lookup(&ck.config, key)?.as_array().ok_or_else(|| format!("{}: config key {key} is not a list", stack.name))?.clone();
        if list.len() != stack.count {
            return Err(format!("{}: config key {key} holds {} entries for {} layers", stack.name, list.len(), stack.count));
        }
        lists.push((key, plan.iter().map(|s| list[source(s)].clone()).collect::<Vec<_>>()));
    }
    let (mut change, before) = Change::begin("grow_depth", ck);
    let (mut mapping, mut optimizer) = (BTreeMap::new(), OptimizerMigration::default());
    let old = std::mem::take(&mut ck.tensors);
    let mut grown: BTreeMap<String, Tensor> = old.iter().filter(|(n, _)| layer_of(stack, n).is_none()).map(|(n, t)| (n.clone(), t.clone())).collect();
    for n in grown.keys() {
        optimizer.carried.insert(n.clone(), n.clone());
    }
    for (new, s) in plan.iter().enumerate() {
        let from = source(s);
        for (name, t) in old.iter().filter(|(n, _)| layer_of(stack, n).is_some_and(|(i, _)| i == from)) {
            let leaf = layer_of(stack, name).expect("filtered").1;
            let target = format!("{}{new}.{leaf}", stack.prefix);
            let mut t = t.clone();
            match s {
                LayerSource::Keep(_) => {
                    optimizer.carried.insert(target.clone(), name.clone());
                }
                LayerSource::Copy(_) | LayerSource::Identity(_) => {
                    if matches!(s, LayerSource::Identity(_)) && stack.outputs.iter().any(|o| o == leaf) {
                        t.data.fill(0.0);
                    }
                    optimizer.reset.push(target.clone());
                }
            }
            if target != *name {
                mapping.insert(target.clone(), name.clone());
            }
            grown.insert(target, t);
        }
    }
    ck.tensors = grown;
    change.targets.push(stack.name.clone());
    change.kept.insert(stack.name.clone(), plan.iter().map(source).collect());
    change.set(ck, &stack.key, plan.len().into())?;
    for (key, list) in lists {
        change.set(ck, key, list.into())?;
    }
    let function_preserving = plan.iter().all(|s| !matches!(s, LayerSource::Copy(_)));
    Ok(Growth { change: change.finish(ck, before), mapping, optimizer, function_preserving, token_map: Vec::new() })
}

/// Lines `c * block .. (c + 1) * block` of `t` along `axis`, scaled by `scale`, as `[lines along axis, other]`.
fn lines(t: &Tensor, axis: Axis, c: usize, block: usize, scale: f32) -> Vec<Vec<f32>> {
    let (rows, cols) = t.rows_cols();
    (c * block..(c + 1) * block)
        .map(|l| match axis {
            Axis::Rows => t.data[l * cols..(l + 1) * cols].iter().map(|x| x * scale).collect(),
            Axis::Cols => (0..rows).map(|r| t.data[r * cols + l] * scale).collect(),
        })
        .collect()
}

/// The tensor made of `lines` along `axis` (each line `other` long).
fn from_lines(lines: &[Vec<f32>], axis: Axis, shape_of_rows: &[usize]) -> Tensor {
    let n = lines.len();
    let other = lines.first().map_or(0, Vec::len);
    match axis {
        Axis::Rows => {
            let mut shape = shape_of_rows.to_vec();
            if shape.is_empty() {
                shape.push(n);
            } else {
                shape[0] = n;
            }
            Tensor { shape, data: lines.concat() }
        }
        Axis::Cols => Tensor { shape: vec![other, n], data: (0..other).flat_map(|r| lines.iter().map(move |l| l[r])).collect() },
    }
}

/// Append channels to dimensions `dims[i]`, the `j`-th new one a copy of channel `added[i][j]`: every tensor that
/// indexes the dimension gets the source's lines, and in its readers (`ChannelDim::masks`) the source's lines and
/// those of all its copies become the source's divided by the number of them, so the readers sum what the source
/// alone contributed. Dimensions sharing a config key must grow to one width. Refused, touching nothing: a source
/// past the width, a tensor that is not the declared width, dimensions sharing a key that grow differently.
pub fn grow_channels(ck: &mut Checkpoint, dims: &[&ChannelDim], added: &[Vec<usize>]) -> Result<Growth, String> {
    if dims.len() != added.len() || dims.is_empty() {
        return Err(format!("{} dimensions and {} added sets", dims.len(), added.len()));
    }
    let mut keys: BTreeMap<String, usize> = BTreeMap::new();
    for (d, a) in dims.iter().zip(added) {
        if a.is_empty() {
            return Err(format!("{}: no channel added", d.name));
        }
        if let Some(&bad) = a.iter().find(|&&c| c >= d.width) {
            return Err(format!("{}: source channel {bad} is past its {} channels", d.name, d.width));
        }
        for l in &d.lines {
            let t = ck.get(&l.tensor)?;
            if line_count(t, l.axis) != d.width * l.block {
                return Err(format!("{}: {} has {} lines along {:?}, the dimension declares {} x {}", d.name, l.tensor, line_count(t, l.axis), l.axis, d.width, l.block));
            }
        }
        for w in &d.keys {
            let value = w.per_channel * (d.width + a.len());
            if keys.get(&w.key).is_some_and(|&v| v != value) {
                return Err(format!("{}: grows {} to {value}, but another dimension sized by it grows it differently", d.name, w.key));
            }
            keys.insert(w.key.clone(), value);
        }
    }
    let (mut change, before) = Change::begin("grow_channels", ck);
    let mut grown = BTreeMap::new();
    for (d, a) in dims.iter().zip(added) {
        // How many channels carry each source's contribution once grown: itself and its copies.
        let mut copies = vec![1usize; d.width];
        a.iter().for_each(|&s| copies[s] += 1);
        let order: Vec<usize> = (0..d.width).chain(a.iter().copied()).collect();
        for l in &d.lines {
            if grown.contains_key(&l.tensor) {
                return Err(format!("{}: {} is indexed by two grown dimensions", d.name, l.tensor));
            }
            let t = ck.get(&l.tensor)?;
            let reader = d.masks.contains(&l.tensor);
            let all: Vec<Vec<f32>> = order.iter().flat_map(|&c| lines(t, l.axis, c, l.block, if reader { 1.0 / copies[c] as f32 } else { 1.0 })).collect();
            grown.insert(l.tensor.clone(), from_lines(&all, l.axis, &t.shape));
        }
        change.targets.push(d.name.clone());
        change.kept.insert(d.name.clone(), order);
    }
    let mut mapping = BTreeMap::new();
    let mut optimizer = OptimizerMigration::default();
    for (name, t) in grown {
        mapping.insert(name.clone(), name.clone());
        optimizer.reset.push(name.clone());
        *ck.get_mut(&name)? = t;
    }
    for n in ck.tensors.keys().filter(|n| !mapping.contains_key(*n)) {
        optimizer.carried.insert(n.clone(), n.clone());
    }
    for (key, value) in keys {
        change.set(ck, &key, value.into())?;
    }
    Ok(Growth { change: change.finish(ck, before), mapping, optimizer, function_preserving: true, token_map: Vec::new() })
}

/// Re-initialize `vocab` for a new tokenizer of `size` tokens: in every table, row `new` of each `[old, new]` of
/// `token_map` is the old row `old`, every other row is drawn from Normal(0, `std`) at `seed` (table by table, row by
/// row, [`data::rng::Rng`]); the size key becomes `size` and every token-id config key is mapped through
/// `token_map`. Everything outside the tables is carried over unchanged. Refused, touching nothing: a table that is
/// not the vocabulary's size, a map entry past either vocabulary or naming a token twice, a config id the map does
/// not carry, and a standard deviation that is not positive and finite.
pub fn reinit_vocabulary(ck: &mut Checkpoint, vocab: &Vocabulary, size: usize, token_map: &[[usize; 2]], std: f32, seed: u64) -> Result<Growth, String> {
    let what = |e: String| format!("{}: {e}", vocab.name);
    if size == 0 || !(std.is_finite() && std > 0.0) {
        return Err(what(format!("a vocabulary of {size} tokens drawn at std {std} cannot be made")));
    }
    let mut by_new: BTreeMap<usize, usize> = BTreeMap::new();
    let mut seen_old = std::collections::BTreeSet::new();
    for &[old, new] in token_map {
        if old >= vocab.size || new >= size {
            return Err(what(format!("token map entry [{old}, {new}] is past the {} old or {size} new tokens", vocab.size)));
        }
        if by_new.insert(new, old).is_some() || !seen_old.insert(old) {
            return Err(what(format!("token map entry [{old}, {new}] names a token twice")));
        }
    }
    let mut ids = Vec::new();
    for key in &vocab.ids {
        let old = ck.config_u64(key).map_err(what)? as usize;
        let new = token_map.iter().find(|m| m[0] == old).map(|m| m[1]).ok_or_else(|| what(format!("{key} is token {old}, which the token map does not carry")))?;
        ids.push((key, new));
    }
    let mut rng = data::rng::Rng::new(seed);
    let mut tables = Vec::new();
    for name in &vocab.tables {
        let t = ck.get(name).map_err(what)?;
        let (rows, cols) = t.rows_cols();
        if rows != vocab.size {
            return Err(what(format!("{name} has {rows} rows, the vocabulary {}", vocab.size)));
        }
        let data: Vec<f32> = (0..size)
            .flat_map(|r| match by_new.get(&r) {
                Some(&old) => t.data[old * cols..(old + 1) * cols].to_vec(),
                None => (0..cols).map(|_| (rng.next_gaussian() as f32) * std).collect(),
            })
            .collect();
        let mut shape = t.shape.clone();
        shape[0] = size;
        tables.push((name.clone(), Tensor { shape, data }));
    }
    let (mut change, before) = Change::begin("reinit_vocabulary", ck);
    let mut optimizer = OptimizerMigration::default();
    let mut mapping = BTreeMap::new();
    for (name, t) in tables {
        *ck.get_mut(&name)? = t;
        mapping.insert(name.clone(), name.clone());
        optimizer.reset.push(name);
    }
    for n in ck.tensors.keys().filter(|n| !mapping.contains_key(*n)) {
        optimizer.carried.insert(n.clone(), n.clone());
    }
    change.set(ck, &vocab.key, size.into())?;
    for (key, new) in ids {
        change.set(ck, key, new.into())?;
    }
    change.targets.push(vocab.name.clone());
    let mut token_map = token_map.to_vec();
    token_map.sort_by_key(|m| m[1]);
    Ok(Growth { change: change.finish(ck, before), mapping, optimizer, function_preserving: false, token_map })
}

/// One dense MLP of a [`Upcycle`]: its tensors and the names its experts take.
#[derive(Clone, Debug, PartialEq)]
pub struct UpcycleLayer {
    /// The dense MLP's tensors (the first is `[hidden, width]`: it reads the residual stream).
    pub dense: Vec<String>,
    /// Per dense tensor, the expert tensor it becomes, `{e}` standing for the expert index.
    pub experts: Vec<String>,
    /// The router, `[experts, width]`.
    pub router: String,
    /// Tensors the MoE layer adds beside its experts and router, with their shapes (a shared expert and its gate).
    pub extra: Vec<(String, Vec<usize>)>,
    /// Of `extra`, those that start at zero: what makes the added paths contribute nothing (a shared expert's down
    /// projection).
    pub zeroed: Vec<String>,
}

/// A dense model turned into a mixture of experts (sparse upcycling): every expert of a layer a copy of its dense
/// MLP, the router and every non-zeroed extra drawn from Normal(0, `std`) at `seed`, the config replaced by `config`
/// (the MoE family's).
#[derive(Clone, Debug, PartialEq)]
pub struct Upcycle {
    pub layers: Vec<UpcycleLayer>,
    pub experts: usize,
    pub std: f32,
    pub seed: u64,
    pub config: Value,
    /// The MoE family renormalizes the selected experts' weights to sum to one: then identical experts compute the
    /// dense MLP whatever the router says, and (with the extras' output zeroed) the upcycled model computes the
    /// dense one.
    pub renormalized_top_k: bool,
}

/// Upcycle a dense checkpoint ([`Upcycle`]). Refused, touching nothing: a dense tensor missing or not 2-D first, an
/// expert template without `{e}`, templates not matching the dense tensors, a zeroed tensor that is not an extra,
/// no experts, and a standard deviation that is not positive and finite.
pub fn upcycle_to_moe(ck: &mut Checkpoint, up: &Upcycle) -> Result<Growth, String> {
    if up.experts == 0 || !(up.std.is_finite() && up.std > 0.0) {
        return Err(format!("upcycle: {} experts drawn at std {} cannot be made", up.experts, up.std));
    }
    let mut rng = data::rng::Rng::new(up.seed);
    let mut draw = |shape: &[usize]| Tensor { shape: shape.to_vec(), data: (0..shape.iter().product::<usize>()).map(|_| (rng.next_gaussian() as f32) * up.std).collect() };
    let mut made: Vec<(String, Tensor, Option<String>)> = Vec::new();
    for l in &up.layers {
        if l.dense.is_empty() || l.dense.len() != l.experts.len() || l.experts.iter().any(|t| !t.contains("{e}")) {
            return Err(format!("upcycle: {:?} -> {:?}: one expert template with {{e}} per dense tensor", l.dense, l.experts));
        }
        if let Some(z) = l.zeroed.iter().find(|z| !l.extra.iter().any(|(n, _)| n == *z)) {
            return Err(format!("upcycle: {z} is zeroed but not an extra tensor"));
        }
        let first = ck.get(&l.dense[0])?;
        if first.shape.len() != 2 {
            return Err(format!("upcycle: {} is {:?}, not [hidden, width]", l.dense[0], first.shape));
        }
        let width = first.shape[1];
        for (dense, template) in l.dense.iter().zip(&l.experts) {
            let t = ck.get(dense)?;
            for e in 0..up.experts {
                made.push((template.replace("{e}", &e.to_string()), t.clone(), Some(dense.clone())));
            }
        }
        made.push((l.router.clone(), draw(&[up.experts, width]), None));
        for (name, shape) in &l.extra {
            let t = if l.zeroed.contains(name) { Tensor { shape: shape.clone(), data: vec![0.0; shape.iter().product()] } } else { draw(shape) };
            made.push((name.clone(), t, None));
        }
    }
    let (mut change, before) = Change::begin("upcycle_to_moe", ck);
    let (mut mapping, mut optimizer) = (BTreeMap::new(), OptimizerMigration::default());
    for l in &up.layers {
        for d in &l.dense {
            ck.tensors.remove(d);
        }
    }
    for n in ck.tensors.keys() {
        optimizer.carried.insert(n.clone(), n.clone());
    }
    for (name, t, from) in made {
        if let Some(from) = from {
            mapping.insert(name.clone(), from);
        }
        optimizer.reset.push(name.clone());
        ck.tensors.insert(name, t);
    }
    change.targets.extend(up.layers.iter().map(|l| l.router.clone()));
    for (key, value) in up.config.as_object().ok_or("upcycle: the MoE config is not a JSON object")? {
        if ck.config.get(key) != Some(value) {
            change.config.insert(key.clone(), [ck.config.get(key).cloned().unwrap_or(Value::Null), value.clone()]);
        }
    }
    ck.config = up.config.clone();
    Ok(Growth { change: change.finish(ck, before), mapping, optimizer, function_preserving: up.renormalized_top_k, token_map: Vec::new() })
}

/// Append experts to banks `banks[i]`, the `j`-th new one a copy of expert `added[i][j]` with a copy of its router
/// row. A copy shares its source's router logit, so top-k routing selects both where it selected the source alone
/// and moves weight off the expert that was last selected: the function changes (reported, not claimed). Banks
/// sharing a config key must grow to one count. Refused, touching nothing: a source past the bank, a router that is
/// not `experts` rows, a missing expert tensor.
pub fn grow_experts(ck: &mut Checkpoint, banks: &[&RoutedExperts], added: &[Vec<usize>]) -> Result<Growth, String> {
    if banks.len() != added.len() || banks.is_empty() {
        return Err(format!("{} expert banks and {} added sets", banks.len(), added.len()));
    }
    let mut keys: BTreeMap<String, usize> = BTreeMap::new();
    let mut made: Vec<(String, Tensor, String)> = Vec::new();
    let mut routers = Vec::new();
    for (b, a) in banks.iter().zip(added) {
        if a.is_empty() {
            return Err(format!("{}: no expert added", b.name));
        }
        if let Some(&bad) = a.iter().find(|&&e| e >= b.experts) {
            return Err(format!("{}: source expert {bad} is past its {} experts", b.name, b.experts));
        }
        let count = b.experts + a.len();
        if keys.insert(b.key.clone(), count).is_some_and(|c| c != count) {
            return Err(format!("{}: grows {} to {count}, but another bank sized by it grows it differently", b.name, b.key));
        }
        let router = ck.get(&b.router)?;
        if router.rows_cols().0 != b.experts {
            return Err(format!("{}: {} has {} rows for {} experts", b.name, b.router, router.rows_cols().0, b.experts));
        }
        let order: Vec<usize> = (0..b.experts).chain(a.iter().copied()).collect();
        routers.push((b.router.clone(), keep_rows(router, &order)));
        for (j, &src) in a.iter().enumerate() {
            for template in &b.tensors {
                let from = template.replace("{e}", &src.to_string());
                made.push((template.replace("{e}", &(b.experts + j).to_string()), ck.get(&from)?.clone(), from));
            }
        }
    }
    let (mut change, before) = Change::begin("grow_experts", ck);
    let (mut mapping, mut optimizer) = (BTreeMap::new(), OptimizerMigration::default());
    for (name, t) in routers {
        *ck.get_mut(&name)? = t;
        mapping.insert(name.clone(), name.clone());
        optimizer.reset.push(name);
    }
    for n in ck.tensors.keys().filter(|n| !mapping.contains_key(*n)) {
        optimizer.carried.insert(n.clone(), n.clone());
    }
    for (name, t, from) in made {
        mapping.insert(name.clone(), from);
        optimizer.reset.push(name.clone());
        ck.tensors.insert(name, t);
    }
    for (b, a) in banks.iter().zip(added) {
        change.targets.push(b.name.clone());
        change.kept.insert(b.name.clone(), (0..b.experts).chain(a.iter().copied()).collect());
    }
    for (key, value) in keys {
        change.set(ck, &key, value.into())?;
    }
    Ok(Growth { change: change.finish(ck, before), mapping, optimizer, function_preserving: false, token_map: Vec::new() })
}

/// The rows `order` of `t`, in that order (repeats allowed).
fn keep_rows(t: &Tensor, order: &[usize]) -> Tensor {
    let (_, cols) = t.rows_cols();
    let mut shape = t.shape.clone();
    shape[0] = order.len();
    Tensor { shape, data: order.iter().flat_map(|&r| t.data[r * cols..(r + 1) * cols].iter().copied()).collect() }
}
