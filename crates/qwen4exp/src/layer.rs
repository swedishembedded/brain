// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for hybrid recurrent and sparse-attention decoders served token by token
// for its clients. If your team needs expertise in model porting and inference engineering then you can procure our
// services by sending an email to info@swedishembedded.com.

//! One Qwen4 decoder layer (`Qwen4MoeTextDecoderLayer`) over the four residual streams `x [rows, hc * hidden]`:
//!
//! ```text
//! x = x + ple(x, tokens)                                 PLE layers only, the same contribution to every stream
//! x = write(x, mixer(read_attn(x)), inject_attn(x))      GDN or QSA through the attention gated residual
//! x = write(x, moe(read_mlp(x)), inject_mlp(x))          the MoE block through the MLP gated residual
//! ```
//!
//! There is no pre-norm: each gated residual's `hc_norm` is the sublayer's only normalisation.

use gpu_core::Gpu;
use model::gated_residual::{self, Mixer, Shape};
use model::qsa::QsaCache;
use model::rope_table::RopeTable;

use crate::config::{LayerType, TextConfig};
use crate::gdn_layer::{GdnGeometry, GdnState};
use crate::moe_layer::MoeGeometry;
use crate::ple_layer::{LayerRows, PleLayer, PleState, PleWeights};
use crate::qsa_layer::QsaGeometry;
use crate::trace::Trace;
use crate::weights::{stored_gain, Run, Weights};

/// What one sequence carries in one layer from call to call.
pub enum LayerState {
    /// A Gated DeltaNet layer: its recurrent state and convolution window.
    Gdn { gdn: GdnState, ple: Option<PleState> },
    /// A QSA layer: its key/value and indexer cache.
    Qsa { cache: QsaCache, ple: Option<PleState> },
}

impl LayerState {
    /// The layer's PLE state, if it is a PLE layer.
    pub fn ple(&self) -> Option<&PleState> {
        match self {
            LayerState::Gdn { ple, .. } | LayerState::Qsa { ple, .. } => ple.as_ref(),
        }
    }

    /// The QSA cache, if it is a QSA layer.
    pub fn qsa(&self) -> Option<&QsaCache> {
        match self {
            LayerState::Qsa { cache, .. } => Some(cache),
            LayerState::Gdn { .. } => None,
        }
    }
}

/// Everything the layers share: the configuration, each sublayer's geometry and the kernel slots on the device.
pub(crate) struct Layers {
    pub(crate) text: TextConfig,
    pub(crate) residual: Shape,
    pub(crate) gdn: GdnGeometry,
    pub(crate) qsa: QsaGeometry,
    pub(crate) moe: MoeGeometry,
}

/// A gated residual's weights, read from `w` under `prefix` (`blocks.3.attn_hyper_connection`).
pub(crate) struct ResidualWeights {
    gain: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Option<Vec<f32>>,
}

impl ResidualWeights {
    pub(crate) fn read(w: &dyn Weights, prefix: &str, with_inject: bool) -> Result<ResidualWeights, String> {
        let get = |leaf: &str| w.tensor(&format!("{prefix}.{leaf}.weight"));
        let inject = if with_inject { Some(get("block_inject_weight")?) } else { None };
        Ok(ResidualWeights { gain: stored_gain(get("hc_norm")?), down: get("input_mix_weight_down")?, up: get("input_mix_weight_up")?, inject })
    }

    pub(crate) fn mixer(&self, shape: Shape) -> Result<Mixer<'_, f32>, String> {
        Mixer::new(shape, gated_residual::Weights { norm_gain: &self.gain, down: &self.down, up: &self.up, inject: self.inject.as_deref() })
    }
}

impl Layers {
    /// The state of a fresh sequence in decoder layer `layer`.
    pub(crate) fn fresh_state(&self, g: &Gpu, layer: usize) -> LayerState {
        let ple = self.ple_index(layer).map(|_| PleState::new(&self.text));
        match self.text.layer_types[layer] {
            LayerType::LinearAttention => LayerState::Gdn { gdn: self.gdn.fresh_state(g), ple },
            LayerType::FullAttention => LayerState::Qsa { cache: QsaCache::new(), ple },
        }
    }

    /// The position of decoder layer `layer` among the PLE layers, if it is one.
    fn ple_index(&self, layer: usize) -> Option<usize> {
        self.text.ple.layers.iter().position(|&l| l == layer)
    }

    /// Decoder layer `layer` over the streams `x [rows, hc * hidden]` of `tokens`, in place, advancing `state`. `rope`
    /// holds each row's rotary position when those are not the plain continuation of the sequence.
    pub(crate) fn forward(&self, run: Run, layer: usize, state: &mut LayerState, tokens: &[u32], x: &mut Vec<f32>, rope: Option<&RopeTable>, trace: &mut Trace) -> Result<(), String> {
        let (g, w) = (run.g, run.w);
        let tap = |leaf: &'static str| move || format!("layers.{layer}.{leaf}");
        trace.put(tap("in"), x);

        let ple_state = match state {
            LayerState::Gdn { ple, .. } | LayerState::Qsa { ple, .. } => ple.as_mut(),
        };
        if let (Some(ple_index), Some(ple_state)) = (self.ple_index(layer), ple_state) {
            let ple = PleLayer::new(&self.text, ple_index, PleWeights::from_weights(w, layer)?)?;
            let out = ple.forward(g, &LayerRows { weights: w, layer }, ple_state, tokens, x)?;
            trace.put(tap("ple.hashed_ids"), &out.ids.iter().map(|&id| id as f32).collect::<Vec<_>>());
            for (leaf, v) in [("rows", &out.rows), ("embedding.out", &out.rows), ("key_proj.out", &out.key), ("value_proj.out", &out.value), ("gate", &out.gate), ("norm_conv.out", &out.normed), ("conv.out", &out.branch), ("out", &out.contribution)] {
                trace.put(|| format!("layers.{layer}.ple.{leaf}"), v);
            }
            x.iter_mut().zip(&out.contribution).for_each(|(x, c)| *x += c);
        }

        let attn = ResidualWeights::read(w, &format!("blocks.{layer}.attn_hyper_connection"), true)?;
        let mixed = self.sublayer(&attn, &format!("layers.{layer}.attn_hyper_connection"), x, trace, |read, trace| match state {
            LayerState::Gdn { gdn, .. } => self.gdn.forward(run, layer, gdn, read, trace),
            LayerState::Qsa { cache, .. } => self.qsa.forward(w, layer, cache, read, rope, trace),
        })?;
        trace.put(tap("attn_hyper_connection.write"), &mixed);
        *x = mixed;

        let mlp = ResidualWeights::read(w, &format!("blocks.{layer}.mlp_hyper_connection"), true)?;
        *x = self.sublayer(&mlp, &format!("layers.{layer}.mlp_hyper_connection"), x, trace, |read, trace| self.moe.forward(run, layer, read, trace))?;
        trace.put(tap("out"), x);
        Ok(())
    }

    /// One sublayer through its gated residual (traced under `prefix`): read the streams into the sublayer's input,
    /// run it, write its output back into every stream.
    fn sublayer(&self, weights: &ResidualWeights, prefix: &str, x: &[f32], trace: &mut Trace, block: impl FnOnce(&[f32], &mut Trace) -> Result<Vec<f32>, String>) -> Result<Vec<f32>, String> {
        let rows = x.len() / self.residual.width();
        let f = weights.mixer(self.residual)?.forward(x, rows)?;
        trace.put(|| format!("{prefix}.in"), x);
        trace.put(|| format!("{prefix}.hc_norm.out"), &f.saved.normed);
        trace.put(|| format!("{prefix}.read"), &f.read);
        trace.put(|| format!("{prefix}.inject"), &f.inject);
        let out = block(&f.read, trace)?;
        gated_residual::write(x, &out, &f.inject, self.residual, rows)
    }
}
