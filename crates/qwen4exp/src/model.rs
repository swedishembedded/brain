// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for running new model architectures on edge hardware for its clients. If
// your team needs expertise in model porting and inference engineering then you can procure our services by sending
// an email to info@swedishembedded.com.

//! The Qwen4 text decoder (`Qwen4MoeForCausalLM`): token ids in, next-token logits out, for a prefill chunk or a
//! single decoded token from one per-sequence [`Qwen4State`].
//!
//! ```text
//! e      = embed_tokens(tokens)                          [rows, hidden]
//! x      = e repeated into hc streams                    [rows, hc * hidden]
//! x      = layer_l(x) for every decoder layer            (crate::layer)
//! h      = hyper_connection_mixer.read(x)                the read-only gated residual; there is no final norm
//! logits = lm_head(h)                                    [rows, vocab]
//! ```
//!
//! Parameters come from a [`Weights`] per use (the importer's release keeps them in their stored encoding): the
//! embedding reads only its tokens' rows and the head is read in row blocks, so a call never holds the model in f32.
//! Projections, norms and the gated residuals run as host math; the GDN chunked recurrence, the MoE experts, the
//! router and the PLE gate and convolution are kernels on the model's device.

use gpu_core::Gpu;
use model::gated_residual::Shape;
use model::hostmath::linear_rows;
use model::rope_table::RopeTable;

use crate::config::{Qwen4Config, TextConfig};
use crate::gdn_layer::GdnGeometry;
use crate::import::Qwen4Source;
use crate::layer::{LayerState, Layers, ResidualWeights};
use crate::moe_layer::MoeGeometry;
use crate::qsa_layer::QsaGeometry;
use crate::trace::Trace;
use crate::weights::{Run, Weights};

/// Vocabulary rows of the head read and multiplied at once.
const HEAD_ROWS: usize = 4096;

/// The kernels a [`Qwen4Model`]'s device must hold.
#[must_use]
pub fn pipelines() -> Vec<(&'static str, &'static str)> {
    let mut list = crate::ple_layer::pipelines();
    model::ops::extend_kernel_list(&mut list, model::gdn_mixer::FORWARD_KERNELS);
    model::ops::extend_kernel_list(&mut list, crate::moe_layer::KERNELS);
    list
}

/// One sequence's state in every layer, and how many tokens it has seen.
pub struct Qwen4State {
    pub(crate) layers: Vec<LayerState>,
    pub(crate) len: usize,
}

impl Qwen4State {
    /// Tokens the sequence has seen.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Decoder layer `layer`'s state.
    pub fn layer(&self, layer: usize) -> &LayerState {
        &self.layers[layer]
    }
}

/// A Qwen4 text decoder over its weights, running on one device.
pub struct Qwen4Model<W: Weights> {
    weights: W,
    pub(crate) gpu: Gpu,
    pub(crate) layers: Layers,
}

/// What a forward call produced.
pub struct Forward {
    /// `[rows, vocab]`.
    pub logits: Vec<f32>,
    /// `[rows, hc * hidden]`: the streams after the last decoder layer, before the final mixer (what the MTP head
    /// reads, llama.cpp's `h_nextn`).
    pub hidden: Vec<f32>,
}

impl Qwen4Model<Qwen4Source> {
    /// The decoder of an opened release.
    pub fn from_release(gpu: Gpu, cfg: &Qwen4Config, source: Qwen4Source) -> Result<Self, String> {
        Self::new(gpu, cfg.text.clone(), source)
    }
}

impl<W: Weights> Qwen4Model<W> {
    /// The decoder `text` describes over `weights`, on `gpu`, whose pipeline list must hold [`pipelines`].
    pub fn new(gpu: Gpu, text: TextConfig, weights: W) -> Result<Self, String> {
        if let Some((name, _)) = pipelines().into_iter().find(|(name, _)| gpu.kernel_index(name).is_none()) {
            return Err(format!("qwen4exp: kernel {name} is not in the device's pipeline list"));
        }
        let residual = Shape { hc: text.hc.count, d: text.hidden_size, rank: text.hc.lowrank, eps: text.rms_norm_eps };
        let layers = Layers { residual, gdn: GdnGeometry::new(&text, &gpu), qsa: QsaGeometry::new(&text)?, moe: MoeGeometry::new(&text, &gpu), text };
        Ok(Qwen4Model { weights, gpu, layers })
    }

    pub fn text(&self) -> &TextConfig {
        &self.layers.text
    }

    /// The weights the model reads.
    pub fn weights(&self) -> &W {
        &self.weights
    }

    /// The state of a sequence that has seen nothing.
    pub fn fresh_state(&self) -> Qwen4State {
        Qwen4State { layers: (0..self.text().num_hidden_layers).map(|l| self.layers.fresh_state(&self.gpu, l)).collect(), len: 0 }
    }

    /// GDN layer `layer`'s recurrent state `[value_heads, key_head_dim, value_head_dim]` and convolution window
    /// `[conv_dim, kernel - 1]` in `state`; `None` for a QSA layer.
    pub fn gdn_state(&self, state: &Qwen4State, layer: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        match state.layer(layer) {
            LayerState::Gdn { gdn, .. } => Some(self.layers.gdn.read_state(&self.gpu, gdn)),
            LayerState::Qsa { .. } => None,
        }
    }

    /// The logits `[rows, vocab]` of the next `tokens` of the sequence `state` holds (a prompt chunk, or one decoded
    /// token), advancing `state`; every stage recorded in `trace` when it is on.
    pub fn forward(&self, state: &mut Qwen4State, tokens: &[u32], trace: &mut Trace) -> Result<Vec<f32>, String> {
        let embedded = self.embed(tokens)?;
        self.forward_embedded(state, tokens, embedded, None, trace)
    }

    /// [`Self::forward`], with the streams after the last decoder layer as well as the logits.
    pub fn forward_hidden(&self, state: &mut Qwen4State, tokens: &[u32], trace: &mut Trace) -> Result<Forward, String> {
        let embedded = self.embed(tokens)?;
        self.run(state, tokens, embedded, None, trace)
    }

    /// The embedding rows `[tokens.len(), hidden]` of `tokens`, read from the table.
    pub fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let (d, vocab) = (self.text().hidden_size, self.text().vocab_size);
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(format!("qwen4exp: token id {t} is outside the {vocab}-token vocabulary"));
        }
        let mut embedded = Vec::with_capacity(tokens.len() * d);
        for &t in tokens {
            embedded.extend(self.weights.read("tok.weight", t as u64 * d as u64, d as u64)?);
        }
        Ok(embedded)
    }

    /// [`Self::forward`] over `embedded` rows `[tokens.len(), hidden]` in place of the embedding of `tokens`, which still
    /// feed the per-layer embedding's hash: the rows of an image or a video replace the embedding of its placeholder
    /// tokens, as the reference's `inputs_embeds` with `ple_input_ids`. `rope` holds the rotary row of every token when
    /// the positions are not the plain continuation of the sequence (three-axis positions: [`crate::vision`]).
    pub fn forward_embedded(&self, state: &mut Qwen4State, tokens: &[u32], embedded: Vec<f32>, rope: Option<&RopeTable>, trace: &mut Trace) -> Result<Vec<f32>, String> {
        self.run(state, tokens, embedded, rope, trace).map(|out| out.logits)
    }

    fn run(&self, state: &mut Qwen4State, tokens: &[u32], embedded: Vec<f32>, rope: Option<&RopeTable>, trace: &mut Trace) -> Result<Forward, String> {
        let text = self.text();
        let (d, hc, vocab) = (text.hidden_size, text.hc.count, text.vocab_size);
        if tokens.is_empty() {
            return Err("qwen4exp: no tokens to run".into());
        }
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(format!("qwen4exp: token id {t} is outside the {vocab}-token vocabulary"));
        }
        if embedded.len() != tokens.len() * d {
            return Err(format!("qwen4exp: {} embedding values for {} tokens of width {d}", embedded.len(), tokens.len()));
        }
        if let Some(rope) = rope.filter(|r| r.t != tokens.len() || r.half != text.rotary_dim() / 2) {
            return Err(format!("qwen4exp: a rotary table of {} rows and half width {} for {} tokens", rope.t, rope.half, tokens.len()));
        }
        if state.layers.len() != text.num_hidden_layers {
            return Err(format!("qwen4exp: a state of {} layers for a {}-layer model", state.layers.len(), text.num_hidden_layers));
        }
        let w: &dyn Weights = &self.weights;
        trace.put(|| "tokens".into(), &tokens.iter().map(|&t| t as f32).collect::<Vec<_>>());

        trace.put(|| "embed_tokens.out".into(), &embedded);
        let mut x: Vec<f32> = embedded.chunks_exact(d).flat_map(|row| row.iter().cycle().take(hc * d)).copied().collect();

        let run = Run { g: &self.gpu, w };
        for (layer, layer_state) in state.layers.iter_mut().enumerate() {
            self.layers.forward(run, layer, layer_state, tokens, &mut x, rope, trace)?;
        }
        state.len += tokens.len();

        let mixer = ResidualWeights::read(w, "hyper_connection_mixer", false)?;
        let read = mixer.mixer(self.layers.residual)?.forward(&x, tokens.len())?;
        trace.put(|| "hyper_connection_mixer.in".into(), &x);
        trace.put(|| "hyper_connection_mixer.hc_norm.out".into(), &read.saved.normed);
        trace.put(|| "hyper_connection_mixer.read".into(), &read.read);
        let logits = lm_head(w, text, &read.read)?;
        trace.put(|| "logits".into(), &logits);
        Ok(Forward { logits, hidden: x })
    }
}

/// `lm_head(h)` of `text` for `h [rows, hidden]`, reading the head from `w` `HEAD_ROWS` vocabulary rows at a time.
pub(crate) fn lm_head(w: &dyn Weights, text: &TextConfig, h: &[f32]) -> Result<Vec<f32>, String> {
    let (d, vocab) = (text.hidden_size, text.vocab_size);
    let rows = h.len() / d;
    let name = if text.tie_word_embeddings { "tok.weight" } else { "lm_head.weight" };
    let mut logits = vec![0f32; rows * vocab];
    for start in (0..vocab).step_by(HEAD_ROWS) {
        let n = HEAD_ROWS.min(vocab - start);
        let block = linear_rows(h, &w.read(name, (start * d) as u64, (n * d) as u64)?, rows, d, n);
        for (r, part) in block.chunks_exact(n).enumerate() {
            logits[r * vocab + start..][..n].copy_from_slice(part);
        }
    }
    Ok(logits)
}
