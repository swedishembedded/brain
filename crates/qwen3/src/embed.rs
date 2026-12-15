// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements batched text-embedding services for
// retrieval and search for its clients. If your team needs expertise in
// serving embedding models at throughput then you can procure our services
// by sending an email to info@swedishembedded.com.

//! Text embedding with a Qwen3-Embedding checkpoint: the tokens an input is embedded from ([`embed_ids`]), the reply
//! an embedding is answered with ([`embed_outcome`]), and [`BatchEmbedder`], which embeds several inputs of different
//! lengths in one batched forward.
//!
//! The decoder is causal, so a sequence right-padded to the batch's length computes the same hidden states at its
//! own positions as it does alone: no position attends to a later one. The last real token's final-norm state is
//! therefore exact under padding, and an embedding does not depend on what shares its batch.

use capability::{Blob, Invocation, Media, Outcome};
use data::qwen_tokenizer::QwenBpe;
use data::tokenizer::Tokenizer;
use gpu_core::select::Dtype;
use serde_json::json;

use crate::model::{Qwen, Shard};

/// The text `inv` asks to embed: its `text` param, else its `text` blob (a long document).
pub fn embed_text(inv: &Invocation) -> Result<String, String> {
    if let Some(t) = inv.get_str("text").filter(|t| !t.is_empty()) {
        return Ok(t);
    }
    if let Some(b) = inv.blobs.get("text") {
        return String::from_utf8(b.bytes.clone()).map_err(|e| format!("qwen embed: text blob is not UTF-8: {e}"));
    }
    Err("qwen embed: provide the 'text' param or a 'text' input blob".to_string())
}

/// The token ids an input is embedded from: the Qwen3-Embedding query convention (`Instruct: ...\nQuery: ...`) when an
/// `instruction` is given (a query; a passage takes none), the first `max_tokens` of them when non-zero, then the
/// end-of-text token whose position the checkpoint was trained to summarize the input into.
pub fn embed_ids(tok: &QwenBpe, text: &str, instruction: Option<&str>, max_tokens: usize) -> Vec<u32> {
    let content = match instruction {
        Some(instruction) => format!("Instruct: {instruction}\nQuery: {text}"),
        None => text.to_string(),
    };
    let mut ids = tok.encode(&content);
    if max_tokens > 0 {
        ids.truncate(max_tokens);
    }
    if let Some(eos) = tok.special_id("<|endoftext|>") {
        ids.push(eos);
    }
    ids
}

/// An embedding's reply: `hidden` (the pooled state) L2-normalised, as the `mean` output and an `embeddings` blob of
/// little-endian f32, with the `tokens` it was computed from and its `dim`.
pub fn embed_outcome(mut hidden: Vec<f32>, tokens: usize) -> Outcome {
    l2_normalize(&mut hidden);
    let d = hidden.len();
    let bytes: Vec<u8> = hidden.iter().flat_map(|f| f.to_le_bytes()).collect();
    let blob = Blob::new(Media::Bytes, bytes).with_meta(json!({"shape": [d], "dtype": "f32le"}));
    Outcome::new().set("tokens", json!(tokens)).set("dim", json!(d)).set("mean", json!(hidden)).blob("embeddings", blob)
}

/// L2-normalise in place; a zero vector (a degenerate input) is left as it is rather than divided by zero.
fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x = (f64::from(*x) / norm) as f32;
        }
    }
}

/// A batched (not decode-only) build that embeds up to `slots` inputs of at most `len` tokens each per forward.
pub struct BatchEmbedder {
    model: Qwen,
    slots: usize,
    len: usize,
    d_model: usize,
}

impl BatchEmbedder {
    /// Build `slots` rows of `len` tokens over the checkpoint at `weights`, fp32, on the current device: the caller
    /// places it (the residency executor sizes it with [`crate::footprint::estimate_vram_bytes`] first).
    pub fn open(weights: &str, slots: u32, len: u32) -> Result<BatchEmbedder, String> {
        let (cfg, src) = crate::open_checkpoint(weights).map_err(|e| format!("qwen embed: {e}"))?;
        if slots == 0 || len == 0 || len > cfg.block_size {
            return Err(format!("qwen embed: a batch of {slots} x {len} tokens does not fit this checkpoint's context of {}", cfg.block_size));
        }
        let shard = Shard::whole(cfg.n_layers as usize);
        let d_model = cfg.d_model as usize;
        let mut model = Qwen::new_shard_dt(cfg, slots, len, &*src, shard, Dtype::F32);
        model.enable_external_head();
        // Each forward computes only the rows its inputs fill (and no further than the longest of them), so a request
        // that runs alone costs one row rather than the build's `slots`.
        model.enable_batch_trimming();
        Ok(BatchEmbedder { model, slots: slots as usize, len: len as usize, d_model })
    }

    /// Inputs per forward.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// The longest input, in tokens.
    pub fn max_len(&self) -> usize {
        self.len
    }

    /// The final-norm hidden state of the last token of each of `inputs` (at most [`Self::slots`], each 1 to
    /// [`Self::max_len`] tokens), in order: one forward over as many rows as there are inputs, each right-padded to
    /// the longest (both rounded up as [`Qwen::enable_batch_trimming`] rounds them).
    pub fn last_states(&self, inputs: &[&[u32]]) -> Result<Vec<Vec<f32>>, String> {
        if inputs.len() > self.slots {
            return Err(format!("qwen embed: {} inputs for a batch of {}", inputs.len(), self.slots));
        }
        if let Some(bad) = inputs.iter().find(|ids| ids.is_empty() || ids.len() > self.len) {
            return Err(format!("qwen embed: an input of {} tokens for rows of 1 to {}", bad.len(), self.len));
        }
        // Rows past the inputs and positions past each input hold token 0: causal attention keeps them out of every
        // state read here. The target at each input's last token only marks the position read, which trims the
        // forward to the rows and length the inputs reach; the head that would score it is not run.
        let mut tokens = vec![0u32; self.slots * self.len];
        let mut marks = vec![model::IGNORE; tokens.len()];
        for ((row, mark), ids) in tokens.chunks_mut(self.len).zip(marks.chunks_mut(self.len)).zip(inputs) {
            row[..ids.len()].copy_from_slice(ids);
            mark[ids.len() - 1] = 0;
        }
        self.model.set_batch(&tokens, &marks);
        let hidden = self.model.forward_hidden();
        let d = self.d_model;
        Ok(inputs
            .iter()
            .enumerate()
            .map(|(row, ids)| {
                let at = row * self.len + ids.len() - 1;
                hidden[at * d..(at + 1) * d].to_vec()
            })
            .collect())
    }
}
