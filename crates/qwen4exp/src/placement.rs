// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for fitting large sparse models onto the GPUs you already own, split by
// layer range across cards, for its clients. If your team needs expertise in memory planning and multi-GPU serving
// then you can procure our services by sending an email to info@swedishembedded.com.

//! Where the text decoder's layers go: the device bytes of every layer from the tensor manifest and the tier each
//! tensor is held at ([`crate::device`]'s rules), the per-sequence state each layer keeps, and `model::shard`'s
//! capacity planner over the cards.
//!
//! What a layer costs on its card: its weights at their held tiers (a linear at [`model::ops::Weight::bytes_for`], an
//! expert bank at [`bank_bytes`], a vector as f32) and every resident sequence's state in it (Gated DeltaNet recurrent
//! state and window, the QSA cache at the context, the PLE window). The first stage also holds the token embedding,
//! the last the model-level mixer and the head, and, when the MTP head is served, the head's block, fusion and mixer
//! with every resident sequence's head cache (the head follows the last layer's card). The N-gram table never comes to a card (a PLE layer reads its rows
//! from the file per call), so it costs nothing here. Every card also keeps one forward call's activations free
//! ([`crate::serve::activation_bytes`]).
//!
//! The only value that crosses a cut is the four-stream residual, `hc * hidden` f32 words a row (32 KiB a token at the
//! release's 4 x 2048), carried through the host between the two cards' calls (`model::shard::carry`).

use gpu_core::select::Dtype;
use model::shard::{LayerBytes, Placement};

use crate::config::TextConfig;
use crate::manifest::{Manifest, Site, Trainability};

/// Device bytes of a bank of `experts` routed-expert matrices of `[n, k]` held at `tier`: what
/// [`crate::device::Qwen4Device::held_bytes`] reports for it. An FP8 bank keeps an f32 scale per 32 x 32 tile; every
/// other tier is its weights' own layout, expert after expert.
#[must_use]
pub fn bank_bytes(tier: Dtype, experts: usize, n: usize, k: usize) -> u64 {
    let tile = model::moe::stored::FP8_TILE as u64;
    match tier {
        Dtype::F8E4M3 => experts as u64 * (n as u64 * k as u64 + 4 * (n as u64 / tile) * (k as u64 / tile)),
        _ => experts as u64 * model::ops::Weight::bytes_for(tier, n, k),
    }
}

/// How a serving engine is sized, as the placement charges it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateShape {
    /// Tokens of the longest sequence (the QSA caches grow to it).
    pub max_seq_len: u32,
    /// Sequence states held at once: the resident sequences and the cached prompts.
    pub sequences: u32,
    /// Whether the MTP head is served: its weights and each sequence's head cache on the last card.
    pub mtp: bool,
}

/// The device bytes of every layer, the embedding and the head, with the states `shape` holds: the cost
/// `model::shard`'s planner places. `tier_of` names the tier each canonical tensor is held at (`Weights::stored_tier`
/// for a release; a header fixture's encodings for a plan made without the file).
pub fn layer_bytes(text: &TextConfig, manifest: &Manifest, tier_of: &dyn Fn(&str) -> Result<Dtype, String>, shape: StateShape) -> Result<LayerBytes, String> {
    let layers = text.num_hidden_layers;
    let mut per_layer = vec![0u64; layers];
    let (mut embed, mut head) = (0u64, 0u64);
    let m = &text.moe;
    for e in manifest.entries() {
        let head_site = matches!(e.site, Site::Mtp | Site::MtpLayer(_));
        if matches!(e.trainability, Trainability::Buffer | Trainability::Table) || !(matches!(e.site, Site::Global | Site::Layer(_)) || head_site && shape.mtp) {
            continue;
        }
        let bytes = match (e.trainability, &e.shape[..]) {
            // A bank is charged once, at its first expert, for every expert of its projection.
            (Trainability::Expert, &[n, k]) if e.canonical.contains(".experts.0.") => bank_bytes(tier_of(&e.canonical)?, m.num_experts, n as usize, k as usize),
            (Trainability::Expert, _) => continue,
            (Trainability::Vector, _) => 4 * e.numel(),
            (_, &[n, k]) => model::ops::Weight::bytes_for(tier_of(&e.canonical)?, n as usize, k as usize),
            _ => 4 * e.numel(),
        };
        match e.site {
            Site::Layer(l) => *per_layer.get_mut(l as usize).ok_or_else(|| format!("qwen4exp: {} sits on layer {l} of {layers}", e.canonical))? += bytes,
            Site::Global if e.canonical == "tok.weight" => embed += bytes,
            Site::Global | Site::Mtp | Site::MtpLayer(_) => head += bytes,
            _ => {}
        }
    }
    for (l, bytes) in per_layer.iter_mut().enumerate() {
        *bytes += u64::from(shape.sequences) * crate::device::layer_state_bytes(text, l, shape.max_seq_len as usize);
    }
    if shape.mtp {
        head += u64::from(shape.sequences) * crate::device::mtp_state_bytes(text, shape.max_seq_len as usize);
    }
    if text.tie_word_embeddings {
        // The tied head is the embedding: a split holds it again on the last card.
        head += embed;
    }
    Ok(LayerBytes { per_layer, embed, head })
}

/// The fewest leading `cards` (`(index, usable bytes)`) that hold `cost` with `workspace` bytes kept free on each, as
/// contiguous layer ranges (`model::shard::plan_fewest_devices`), or why not, naming what does not fit.
pub fn place(cost: &LayerBytes, cards: &[(usize, u64)], workspace: u64) -> Result<Vec<Placement>, String> {
    let usable: Vec<(usize, u64)> = cards.iter().map(|&(i, c)| (i, c.saturating_sub(workspace))).collect();
    model::shard::plan_fewest_devices(cost, &usable).ok_or_else(|| format!("qwen4exp: {} (each card also keeps {} MiB free for a forward call's activations)", model::shard::infeasibility(cost, &usable), workspace >> 20))
}
