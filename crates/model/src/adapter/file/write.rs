// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for saving trained adapters so that every serving path reads them back exactly for its clients. If your team needs expertise in
// parameter-efficient fine-tuning infrastructure then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The device adapter file's writers: a model's adapter tensors ([`save_lora_with_lineage`]) or factors computed
//! without a model ([`save_pairs`]), with the card and config every reader of [`super`] checks.

use checkpoint::st::{Adapter, ModelCard};

use super::LEAVES_KEY;
use crate::adapter::kind::{LORA_A, LORA_B};
use crate::adapter::device::LoraCfg;
use crate::adapter::SAVED_SUFFIX;
use crate::Model;

/// A model family whose configuration carries the device adapter it was built with, and the family tag its saved
/// adapters' cards record. Implementing it is all a family does to save adapters ([`save_model_adapter`]).
pub trait AdapterFamily {
    /// The `ModelCard` architecture tag of a saved adapter (`"qwen"`, `"qwen35"`, `"qwen35moe"`, `"deepseekv2"`).
    const FAMILY: &'static str;

    /// The adapter the model was built with; `None` for a model without one.
    fn adapter(&self) -> Option<&LoraCfg>;
}

/// Write only `model`'s adapter tensors (never the frozen base) to `path` ([`save_lora_with_lineage`]), with a card
/// naming the family ([`AdapterFamily::FAMILY`]), `base_id`, the dataset and, when given, the training run. A model
/// built without an adapter is refused.
pub fn save_model_adapter<M: Model>(path: &str, model: &M, card_id: &str, base_id: &str, dataset_id: Option<&str>, training: Option<checkpoint::st::TrainingProvenance>) -> std::io::Result<()>
where
    M::Config: AdapterFamily,
{
    let family = <M::Config as AdapterFamily>::FAMILY;
    let lora = model.config().adapter().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("save_adapter: the {family} model was not built with an adapter")))?;
    save_lora_with_lineage(path, model, lora, card_id, base_id, family, dataset_id, training)
}

/// Write only `model`'s adapter tensors - never the frozen base - to
/// `path`, carrying a `ModelCard` with `variant_of: base_id` and an
/// `Adapter` descriptor, so the adapter is discoverable and reloadable
/// without the base's shape being re-derived by guesswork. `family` is the
/// `ModelCard`'s architecture tag (e.g. `"qwen"`, `"qwen35"`,
/// `"deepseekv2"`).
pub fn save_adapter<M: Model>(
    path: &str,
    model: &M,
    rank: u32,
    alpha: f32,
    targets: &[String],
    card_id: &str,
    base_id: &str,
    family: &str,
    dataset_id: Option<&str>,
) -> std::io::Result<()> {
    save_adapter_with_lineage(path, model, rank, alpha, targets, card_id, base_id, family, dataset_id, None)
}

/// [`save_adapter`], with the training run that produced the adapter
/// recorded on its card (`ModelCard::training`) in the same write.
pub fn save_adapter_with_lineage<M: Model>(
    path: &str,
    model: &M,
    rank: u32,
    alpha: f32,
    targets: &[String],
    card_id: &str,
    base_id: &str,
    family: &str,
    dataset_id: Option<&str>,
    training: Option<checkpoint::st::TrainingProvenance>,
) -> std::io::Result<()> {
    let lora = crate::adapter::device::LoraCfg::new(rank, alpha, targets.to_vec());
    save_lora_with_lineage(path, model, &lora, card_id, base_id, family, dataset_id, training)
}

/// Pad one site's factors to `rank_to` and fold its scale into `B`, so a
/// file whose targets differ in rank and alpha reads as one uniform
/// adapter (rank `rank_to`, scale 1) in every consumer: the extra rank
/// rows of `A` and columns of `B` are zero, which adds nothing to the
/// product.
fn normalized_pair(a: &[f32], b: &[f32], rank: usize, scale: f32, rank_to: usize) -> (Vec<f32>, Vec<f32>) {
    let (inn, out) = (a.len() / rank, b.len() / rank);
    let mut a2 = a.to_vec();
    a2.resize(rank_to * inn, 0.0);
    let mut b2 = vec![0.0f32; out * rank_to];
    for o in 0..out {
        for k in 0..rank {
            b2[o * rank_to + k] = b[o * rank + k] * scale;
        }
    }
    (a2, b2)
}

/// [`save_adapter_with_lineage`] for a model built from a `LoraCfg`:
/// the file carries the scale each target trained with (an rsLoRA scale
/// in the card's alpha; targets with their own rank or alpha padded to
/// the widest rank with their scale folded into `B`).
pub fn save_lora_with_lineage<M: Model>(
    path: &str,
    model: &M,
    lora: &crate::adapter::device::LoraCfg,
    card_id: &str,
    base_id: &str,
    family: &str,
    dataset_id: Option<&str>,
    training: Option<checkpoint::st::TrainingProvenance>,
) -> std::io::Result<()> {
    use crate::adapter::device::{is_adapter_param, shape_of};
    use crate::adapter::kind::{lokr_factors, DeviceKind, LOKR_W1, LOKR_W2};
    let kind = lora.kind;
    let uniform = lora.is_uniform();
    if !uniform && kind != DeviceKind::Lora {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("per-target rank and alpha are LoRA's; a {} adapter takes one setting", kind.name())));
    }
    let (rank, alpha) = if uniform { (lora.rank, lora.card_alpha()) } else { (lora.max_rank(), lora.max_rank() as f32) };
    let r = rank as usize;
    let targets = &lora.targets;
    let dims: std::collections::HashMap<String, (usize, usize)> = model.adapter_sites().into_iter().map(|site| (site.name, (site.spec.out, site.spec.inn))).collect();
    // Stacked expert pairs are written with their real rank-3 shapes, `A [E, r, in]` and `B [E, out, r]`.
    let expert_dims: std::collections::HashMap<String, (usize, usize, usize)> = model.adapter_expert_sites().into_iter().map(|site| (site.name, (site.experts, site.out, site.inn))).collect();
    if !expert_dims.is_empty() && kind != DeviceKind::Lora {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("stacked expert sites take LoRA pairs; a {} adapter has none", kind.name())));
    }
    // The adapter is every adapter tensor the model holds, not only the
    // optimised ones: LoRA-FA's `A` is frozen (it has no
    // gradient, so `param_names` omits it) yet the adapter is not
    // complete, or foldable, without it.
    let names: Vec<String> = model.param_names().into_iter().chain(model.frozen_adapter_param_names()).filter(|n| is_adapter_param(n)).collect();
    assert!(!names.is_empty(), "save_adapter: no adapter tensors in the param store");
    // The base tensors this adapter trains in full: written whole, beside the factors.
    let mut saved_names: Vec<String> = model.param_names().into_iter().filter(|n| !is_adapter_param(n) && lora.saves(n)).collect();
    saved_names.sort();
    let saved_tensors: Vec<(String, Vec<u64>, Vec<f32>)> = saved_names.iter().map(|n| { let data = model.read_weight(n); (format!("{n}{SAVED_SUFFIX}"), vec![data.len() as u64], data) }).collect();
    let mut data: std::collections::HashMap<String, Vec<f32>> = names.iter().map(|n| (n.clone(), model.read_weight(n))).collect();
    if !uniform {
        for base in names.iter().filter_map(|n| n.strip_suffix(LORA_A)).map(str::to_string).collect::<Vec<_>>() {
            let hp = lora.hp_for(&base);
            let (an, bn) = (format!("{base}{LORA_A}"), format!("{base}{LORA_B}"));
            let (a, b) = (data.remove(&an).expect("listed"), data.remove(&bn).unwrap_or_else(|| panic!("save_adapter: {bn} is missing")));
            // A stacked pair is normalized expert by expert.
            let experts = expert_dims.get(&base).map_or(1, |d| d.0);
            let (mut a2, mut b2) = (Vec::new(), Vec::new());
            for (a_e, b_e) in a.chunks(a.len() / experts).zip(b.chunks(b.len() / experts)) {
                let (a_n, b_n) = normalized_pair(a_e, b_e, hp.rank, hp.scale(), r);
                a2.extend(a_n);
                b2.extend(b_n);
            }
            data.insert(an, a2);
            data.insert(bn, b2);
        }
    }
    let stacked_shape = |name: &str, len: usize| -> Option<std::io::Result<Vec<usize>>> {
        let (base, a) = match (name.strip_suffix(LORA_A), name.strip_suffix(LORA_B)) {
            (Some(base), _) => (base, true),
            (_, Some(base)) => (base, false),
            _ => return None,
        };
        let &(e, out, inn) = expert_dims.get(base)?;
        let shape = if a { vec![e, r, inn] } else { vec![e, out, r] };
        Some(if shape.iter().product::<usize>() == len {
            Ok(shape)
        } else {
            Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("save_adapter: {name} holds {len} values, not the {shape:?} of a rank-{r} pair over {e} experts of [{out}, {inn}]")))
        })
    };
    let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = names
        .into_iter()
        .map(|name| {
            let values = data.remove(&name).expect("every listed name has data");
            if let Some(shape) = stacked_shape(&name, values.len()) {
                return shape.map(|shape| (name, shape.into_iter().map(|d| d as u64).collect(), values));
            }
            // Real 2-D shape, not the flattened `[len]` this used to
            // write - recovered by the kind's own definition from the
            // length and rank (LoRA, IA3), or from the linear's recorded
            // dimensions (a Kronecker factor has no other source).
            let shape: Vec<usize> = if let Some(base) = name.strip_suffix(LOKR_W1).or_else(|| name.strip_suffix(LOKR_W2)) {
                let (out, inn) = *dims.get(base).unwrap_or_else(|| panic!("save_adapter: the model does not list {base} as an adapter site"));
                let (a, c, b, d) = lokr_factors(out, inn);
                if name.ends_with(LOKR_W1) { vec![a, b] } else { vec![c, d] }
            } else {
                shape_of(&name, r, values.len()).unwrap_or_else(|| panic!("save_adapter: {name} holds {} elements, not a whole rank-{r} matrix", values.len()))
            };
            Ok((name, shape.into_iter().map(|d| d as u64).collect(), values))
        })
        .collect::<std::io::Result<_>>()?;

    // The leaf each pair's site answers to, as the model names it: a card's `targets` are leaves, and a site's leaf
    // is the model's to say (`attn_res.attn_queries.0` is an `attn_queries` site), not its name's last segment.
    let paired: std::collections::BTreeSet<&str> = tensors.iter().filter_map(|(n, _, _)| n.strip_suffix(LORA_A)).collect();
    // A pair is named against its site's stem, so a site stored as `<stem>.weight` is found by either spelling.
    let site_leaves: std::collections::BTreeMap<String, &str> = model
        .adapter_sites()
        .into_iter()
        .map(|s| (s.name, s.leaf))
        .chain(model.adapter_expert_sites().into_iter().map(|s| (s.name, s.leaf)))
        .filter_map(|(name, leaf)| [name.as_str(), name.strip_suffix(".weight").unwrap_or(&name)].into_iter().find(|n| paired.contains(n)).map(|n| (n.to_string(), leaf)))
        .collect();
    // A configuration that names no targets (a snapshot taken by the training loop, which builds no adapter of its
    // own) writes the leaves the model's pairs answer to, so the card names exactly the linears its tensors correct.
    let targets: Vec<String> = if targets.is_empty() { site_leaves.values().map(|leaf| leaf.to_string()).collect::<std::collections::BTreeSet<_>>().into_iter().collect() } else { targets.to_vec() };
    let mut card = ModelCard::new(card_id, family);
    card.variant_of = Some(base_id.to_string());
    card.adapter = Some(Adapter {
        kind: kind.name().to_string(),
        rank: Some(rank),
        base: Some(base_id.to_string()),
        alpha: Some(alpha),
        targets: Some(targets.clone()),
        dataset_id: dataset_id.map(str::to_string),
        per_target: None,
        modules_to_save: (!saved_names.is_empty()).then(|| saved_names.clone()),
    });
    card.training = training;

    let mut config = serde_json::json!({ "rank": rank, "alpha": alpha, "targets": targets });
    if !dims.is_empty() {
        config["sites"] = dims.iter().map(|(k, (o, i))| (k.clone(), serde_json::json!([o, i]))).collect::<serde_json::Map<_, _>>().into();
    }
    if !site_leaves.is_empty() {
        config[LEAVES_KEY] = serde_json::to_value(&site_leaves).expect("a map of strings serializes");
    }
    let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = tensors.into_iter().chain(saved_tensors).collect();
    checkpoint::st::save_safetensors(path, &tensors, &config, Some(&card))
}

/// One linear's factors to write with [`save_pairs`]: the base weight it
/// corrects, the leaf of that weight's site (what a card's `targets` name),
/// `(out, in)`, and `A [rank, in]` and `B [out, rank]` at scale 1.
pub struct PairToSave<'a> {
    pub base: &'a str,
    pub leaf: &'a str,
    pub dims: (usize, usize),
    pub a: &'a [f32],
    pub b: &'a [f32],
}

/// Write factors computed without a model build (a direct edit's update)
/// as a LoRA adapter file every reader of [`save_adapter`]'s files takes:
/// one rank for every pair, alpha equal to it (scale 1), the card naming
/// `base_id` and the pairs' leaves, and the sites' dimensions recorded.
#[allow(clippy::too_many_arguments)]
pub fn save_pairs(path: &str, rank: u32, pairs: &[PairToSave<'_>], card_id: &str, base_id: &str, family: &str, training: Option<checkpoint::st::TrainingProvenance>) -> std::io::Result<()> {
    let invalid = |why: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, why);
    if pairs.is_empty() || rank == 0 {
        return Err(invalid("save_pairs: an adapter needs at least one pair of a positive rank".into()));
    }
    let r = rank as usize;
    let mut tensors = Vec::with_capacity(pairs.len() * 2);
    let mut sites = serde_json::Map::new();
    let mut leaves = std::collections::BTreeMap::new();
    for p in pairs {
        let (out, inn) = p.dims;
        if p.a.len() != r * inn || p.b.len() != out * r {
            return Err(invalid(format!("save_pairs: {} holds A of {} and B of {} values, not rank {r} over [{out}, {inn}]", p.base, p.a.len(), p.b.len())));
        }
        tensors.push((format!("{}{LORA_A}", p.base), vec![rank as u64, inn as u64], p.a.to_vec()));
        tensors.push((format!("{}{LORA_B}", p.base), vec![out as u64, rank as u64], p.b.to_vec()));
        sites.insert(p.base.to_string(), serde_json::json!([out, inn]));
        leaves.insert(p.base.to_string(), p.leaf);
    }
    let targets: Vec<String> = leaves.values().map(|l| l.to_string()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    let alpha = rank as f32;
    let mut card = ModelCard::new(card_id, family);
    card.variant_of = Some(base_id.to_string());
    card.adapter = Some(Adapter {
        kind: "lora".to_string(),
        rank: Some(rank),
        base: Some(base_id.to_string()),
        alpha: Some(alpha),
        targets: Some(targets.clone()),
        dataset_id: None,
        per_target: None,
        modules_to_save: None,
    });
    card.training = training;
    let mut config = serde_json::json!({ "rank": rank, "alpha": alpha, "targets": targets, "sites": sites });
    config[LEAVES_KEY] = serde_json::to_value(&leaves).expect("a map of strings serializes");
    checkpoint::st::save_safetensors(path, &tensors, &config, Some(&card))
}
