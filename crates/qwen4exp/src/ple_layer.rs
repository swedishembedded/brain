// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for hashed N-gram memories that inject lexical context into a language
// model's residual streams, served from tables far larger than memory, for its clients. If your team needs expertise
// in model porting and inference engineering then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The per-layer embedding (PLE) of Qwen4: what one PLE layer adds to the residual streams, for a prefill chunk or
//! one decoded token.
//!
//! Per token, over the shared primitives of `model`:
//!
//! 1. **Hash** ([`NgramHashLayout`], [`NgramHistory`]): raw token ids, no vocabulary compression. The pad id is the
//!    end-of-sequence id and no look-back crosses one, which is the engram hash with end-of-sequence as the dead
//!    position and the dead position's own look-backs kept live. `(ngram_size - 1) * heads_per_ngram` row ids.
//! 2. **Gather** ([`NgramRows`]): one row per head from the fused table, concatenated into the `embed_dim` embedding.
//!    The full table has millions of rows and is never materialised: only the rows a token asks for are read.
//! 3. **Project**: `key_proj` gives one key per residual stream, `value_proj` one value shared by the streams.
//! 4. **Gate** (`model::engram::engram_gate_fwd`): per stream, the dot of the RMS-normalised stream and key,
//!    `sigmoid(sign(dot) sqrt(max(|dot|, 1e-6)))`, times the value. The kernel's `x + gate * value` output is not
//!    used: the gated value on its own is the branch's input, taken from the kernel's gate.
//! 5. **Branch**: the gated value, grouped-RMS-normalised, goes through a depthwise convolution of `conv_kernel_size`
//!    taps `ngram_size` rows apart and a SiLU (`model::short_conv`, dilated).
//!
//! The contribution is `gated + branch`; the caller adds it to every stream. The state a decode step continues from
//! is the hash history (the last `ngram_size - 1` tokens) and the convolution's input window (`(taps - 1) *
//! dilation` rows).

use gpu_core::Gpu;
use model::engram::{engram_gate_fwd, EngramGateShape, EngramIds, NgramHashLayout, NgramHistory, ENGRAM_KERNELS};
use model::hostmath;
use model::short_conv::{self, conv_state_tail_step, short_conv_fwd, BaseLayout, ShortConvIds, ShortConvShape};

use crate::config::TextConfig;
use crate::ple::{self, PleBuffers};
use crate::weights::Weights;

/// The floor under `|dot|` before the gate's square root.
pub(crate) const GATE_CLAMP: f32 = 1e-6;

/// The kernels a PLE layer runs, for a caller to register on its `Gpu`.
#[must_use]
pub fn pipelines() -> Vec<(&'static str, &'static str)> {
    let mut list = ENGRAM_KERNELS.to_vec();
    model::ops::extend_kernel_list(&mut list, &short_conv::pipelines());
    list
}

/// Rows of one layer's fused N-gram table, fetched on demand.
pub trait NgramRows {
    /// Rows `rows`, concatenated in the order asked, decoded to f32. A row outside the table is an error.
    fn rows(&self, rows: &[u64]) -> Result<Vec<f32>, String>;
}

/// Decoder layer `layer`'s N-gram table, served from its [`Weights`].
pub struct LayerRows<'a> {
    pub weights: &'a dyn Weights,
    pub layer: usize,
}

impl NgramRows for LayerRows<'_> {
    fn rows(&self, rows: &[u64]) -> Result<Vec<f32>, String> {
        self.weights.ple_rows(self.layer, rows)
    }
}

/// The learned tensors of one PLE layer, f32, with every norm gain as applied (`1 + w`: the release stores them
/// zero-centred).
#[derive(Clone, Debug)]
pub struct PleWeights {
    /// `[hc * hidden, embed_dim]`.
    pub key_proj: Vec<f32>,
    /// `[hidden, embed_dim]`.
    pub value_proj: Vec<f32>,
    /// `[hc * hidden]`, applied per stream group.
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// `[hc * hidden, taps]`: a depthwise `Conv1d` weight `[c, 1, taps]` as published, last tap on the current row.
    pub conv: Vec<f32>,
}

impl PleWeights {
    /// The tensors of decoder layer `layer`, decoded to f32.
    pub fn from_weights(weights: &dyn Weights, layer: usize) -> Result<PleWeights, String> {
        let read = |leaf: &str| weights.tensor(&format!("blocks.{layer}.ple.{leaf}"));
        Ok(PleWeights {
            key_proj: read("key_proj.weight")?,
            value_proj: read("value_proj.weight")?,
            norm_key: read("norm_key.weight")?,
            norm_query: read("norm_query.weight")?,
            norm_conv: read("norm_conv.weight")?,
            conv: read("conv1d.weight")?,
        })
    }
}

/// What a sequence carries from one call to the next.
#[derive(Clone, Debug)]
pub struct PleState {
    history: NgramHistory,
    /// `[hc * hidden, (taps - 1) * dilation]`, oldest input first: the convolution's last inputs.
    window: Vec<f32>,
}

impl PleState {
    /// The state of a sequence that has seen nothing, for a PLE layer of `text`.
    pub fn new(text: &TextConfig) -> PleState {
        let window = text.hc.count * text.hidden_size * (text.ple.conv_kernel_size - 1) * text.ple.ngram_size;
        PleState { history: NgramHistory::new(), window: vec![0.0; window] }
    }

    /// The convolution's input window, `[hc * hidden, (taps - 1) * dilation]`.
    pub fn window(&self) -> &[f32] {
        &self.window
    }

    /// The last `ngram_size - 1` token ids the sequence has seen, oldest first, padded in front with `pad` (the
    /// end-of-sequence id): the reference's cached context.
    pub fn context(&self, ngram_size: usize, pad: i64) -> Vec<i64> {
        let tail = self.history.tail();
        let mut ids = vec![pad; (ngram_size - 1).saturating_sub(tail.len())];
        ids.extend(tail.iter().map(|t| t.unwrap_or(pad)));
        ids
    }
}

/// Everything one call computes, for the caller to use (`contribution`) and a test to compare stage by stage.
#[derive(Clone, Debug)]
pub struct PleOutput {
    /// `[n, heads]` fused-table row ids.
    pub ids: Vec<i64>,
    /// `[n, heads, row_len]` the gathered rows.
    pub rows: Vec<f32>,
    /// `[n, hc * hidden]` and `[n, hidden]`: the projections of the concatenated rows.
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    /// `[n, hc]` the gate before its sigmoid: `sign(dot) sqrt(max(|dot|, clamp))`.
    pub gate: Vec<f32>,
    /// `[n, hc * hidden]` the convolution's input: the gated value, normalised.
    pub normed: Vec<f32>,
    /// `[n, hc * hidden]` the branch: the convolution of `normed`, through SiLU.
    pub branch: Vec<f32>,
    /// `[n, hc * hidden]` what the layer adds to the streams: the gated value plus the branch.
    pub contribution: Vec<f32>,
}

/// One PLE layer: its hash, geometry and weights.
pub struct PleLayer {
    layout: NgramHashLayout,
    weights: PleWeights,
    /// Residual streams and the width of each.
    hc: usize,
    hidden: usize,
    embed_dim: usize,
    taps: usize,
    dilation: usize,
    eps: f32,
}

impl PleLayer {
    /// The `ple_index`-th PLE layer (counted among the PLE layers) of a model with configuration `text`.
    pub fn new(text: &TextConfig, ple_index: usize, weights: PleWeights) -> Result<PleLayer, String> {
        let cfg = &text.ple;
        let layout = hash_layout(text, ple_index)?;
        let c = text.hc.count * text.hidden_size;
        let checks = [
            ("key_proj", weights.key_proj.len(), c * cfg.embed_dim),
            ("value_proj", weights.value_proj.len(), text.hidden_size * cfg.embed_dim),
            ("norm_key", weights.norm_key.len(), c),
            ("norm_query", weights.norm_query.len(), c),
            ("norm_conv", weights.norm_conv.len(), c),
            ("conv1d", weights.conv.len(), c * cfg.conv_kernel_size),
        ];
        if let Some((name, got, want)) = checks.into_iter().find(|(_, got, want)| got != want) {
            return Err(format!("ple {name} has {got} values, expected {want}"));
        }
        Ok(PleLayer {
            layout,
            weights,
            hc: text.hc.count,
            hidden: text.hidden_size,
            embed_dim: cfg.embed_dim,
            taps: cfg.conv_kernel_size,
            dilation: cfg.ngram_size,
            eps: text.rms_norm_eps as f32,
        })
    }

    /// The state of a sequence that has seen nothing.
    pub fn fresh_state(&self) -> PleState {
        PleState { history: NgramHistory::new(), window: vec![0.0; self.channels() * self.state_len()] }
    }

    /// The last `ngram_size - 1` token ids a sequence has seen, oldest first, padded in front with the
    /// end-of-sequence id: the reference's cached context.
    pub fn context(&self, state: &PleState) -> Vec<i64> {
        state.context(self.layout.max_ngram, self.layout.pad_id)
    }

    fn channels(&self) -> usize {
        self.hc * self.hidden
    }

    fn state_len(&self) -> usize {
        (self.taps - 1) * self.dilation
    }

    /// The layer's contribution for the next `tokens` of a sequence, whose input to the layer is `hidden`
    /// (`[n, hc * hidden]`); advances `state`. A prefill chunk and a single decoded token are the same call.
    pub fn forward(&self, gpu: &Gpu, table: &dyn NgramRows, state: &mut PleState, tokens: &[u32], hidden: &[f32]) -> Result<PleOutput, String> {
        let n = tokens.len();
        let (c, d, hc) = (self.channels(), self.hidden, self.hc);
        if n == 0 || hidden.len() != n * c {
            return Err(format!("ple: {n} tokens need {} hidden values, got {}", n * c, hidden.len()));
        }
        let ids = self.hash(state, tokens);

        let row_ids: Vec<u64> = ids.iter().map(|&id| id as u64).collect();
        let rows = table.rows(&row_ids)?;
        let w = &self.weights;
        let key = hostmath::linear_rows(&rows, &w.key_proj, n, self.embed_dim, c);
        let value = hostmath::linear_rows(&rows, &w.value_proj, n, self.embed_dim, d);

        let (gate, probability) = self.gate(gpu, hidden, &key, &value, n);
        let gated: Vec<f32> = probability.iter().enumerate().flat_map(|(i, &p)| value[i / hc * d..][..d].iter().map(move |&v| p * v)).collect();
        let normed = grouped_rms_norm(&gated, &w.norm_conv, d, self.eps);
        let branch = self.convolve(gpu, state, &normed, n);
        let contribution = gated.iter().zip(&branch).map(|(g, b)| g + b).collect();
        Ok(PleOutput { ids, rows, key, value, gate, normed, branch, contribution })
    }

    /// The fused-table row ids of `tokens`, `[n, heads]`, advancing the hash history.
    fn hash(&self, state: &mut PleState, tokens: &[u32]) -> Vec<i64> {
        hash_with(&self.layout, &mut state.history, tokens)
    }

    /// `(sign(dot) sqrt(max(|dot|, clamp)), sigmoid of that)` per token and stream, `[n, hc]` each, by the engram gate
    /// kernel over the raw stream and key with the gain of both norms as its weight.
    fn gate(&self, g: &Gpu, hidden: &[f32], key: &[f32], value: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
        let (c, d, hc) = (self.channels(), self.hidden, self.hc);
        let w = &self.weights;
        let kv: Vec<f32> = (0..n).flat_map(|t| key[t * c..][..c].iter().chain(&value[t * d..][..d]).copied()).collect();
        let weight: Vec<f32> = w.norm_query.iter().zip(&w.norm_key).map(|(q, k)| q * k).collect();
        let (x, kv, weight, mask) = (g.storage_init("ple_x", hidden), g.storage_init("ple_kv", &kv), g.storage_init("ple_w", &weight), g.storage_init("ple_mask", &vec![1.0; n]));
        let (y, stat) = (g.storage((n * c) as u64), g.storage((n * hc * 2) as u64));
        let shape = EngramGateShape::new(n as u32, hc as u32, d as u32, self.eps, GATE_CLAMP);
        let ids = EngramIds::by_name(g).unwrap_or_else(|e| panic!("{e}"));
        g.submit(&[], &[engram_gate_fwd(g, &ids, &shape, &x, &kv, &weight, &mask, &y, &stat)]);
        let stat = g.read(&stat, n * hc * 2);
        let pairs = stat.as_chunks::<2>().0;
        (pairs.iter().map(|[dot, _]| dot.signum() * dot.abs().max(GATE_CLAMP).sqrt()).collect(), pairs.iter().map(|[_, probability]| *probability).collect())
    }

    /// The branch for `n` rows of `normed`, continuing the window in `state`: dilated depthwise convolution, SiLU.
    fn convolve(&self, g: &Gpu, state: &mut PleState, normed: &[f32], n: usize) -> Vec<f32> {
        let c = self.channels();
        let shape = ShortConvShape::static_taps(n as u32, c as u32, self.taps as u32, BaseLayout::ChannelMajor).dilated(self.dilation as u32).with_history();
        let ids = ShortConvIds::resolve(g);
        let (x, base, hist) = (g.storage_init("ple_conv_x", normed), g.storage_init("ple_conv_w", &self.weights.conv), g.storage_init("ple_conv_hist", &state.window));
        let (y, next) = (g.storage((n * c) as u64), g.storage((c * self.state_len()) as u64));
        g.submit(&[], &[short_conv_fwd(g, &ids, &shape, &x, None, &base, None, Some(&hist), &y), conv_state_tail_step(g, &ids, &shape, &x, &hist, &next)]);
        state.window = g.read(&next, c * self.state_len());
        hostmath::silu_slice(&g.read(&y, n * c))
    }
}

/// The hash of the `ple_index`-th PLE layer of a model with configuration `text`.
fn hash_layout(text: &TextConfig, ple_index: usize) -> Result<NgramHashLayout, String> {
    let cfg = &text.ple;
    let heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    if !cfg.embed_dim.is_multiple_of(heads) {
        return Err(format!("ple_embed_dim {} is not a multiple of the {heads} N-gram heads", cfg.embed_dim));
    }
    let PleBuffers { layer_multipliers, head_offsets, head_vocab_sizes } = ple::derive(cfg, text.vocab_size, ple_index, ple::RELEASE_HASH_SALT);
    let primes: Vec<Vec<i64>> = head_vocab_sizes.chunks(cfg.heads_per_ngram).map(<[i64]>::to_vec).collect();
    let layout = NgramHashLayout::new(cfg.ngram_size, cfg.heads_per_ngram, text.eos_token_id as i64, &[layer_multipliers], &[primes])?.with_live_own_hash();
    debug_assert_eq!(layout.layers[0].offsets, head_offsets);
    Ok(layout)
}

/// The fused-table row ids of `tokens` under `layout`, `[n, heads]`, advancing `history`.
fn hash_with(layout: &NgramHashLayout, history: &mut NgramHistory, tokens: &[u32]) -> Vec<i64> {
    let eos = layout.pad_id;
    let live: Vec<Option<i64>> = tokens.iter().map(|&t| Some(i64::from(t)).filter(|&t| t != eos)).collect();
    history.hash(layout, &live)
}

/// The fused-table row ids `[n, heads]` of a whole sequence `tokens` in the `ple_index`-th PLE layer of a model with
/// configuration `text`, hashed from a fresh history (what a training forward over one sequence reads).
pub fn sequence_row_ids(text: &TextConfig, ple_index: usize, tokens: &[u32]) -> Result<Vec<i64>, String> {
    Ok(hash_with(&hash_layout(text, ple_index)?, &mut NgramHistory::new(), tokens))
}

/// `x * rsqrt(mean(x^2) + eps) * gain` over groups of `group` consecutive values, the gain per element.
fn grouped_rms_norm(x: &[f32], gain: &[f32], group: usize, eps: f32) -> Vec<f32> {
    let normed = hostmath::rmsnorm_nogain_rows(x, x.len() / group, group, eps);
    let width = gain.len();
    normed.iter().enumerate().map(|(i, v)| v * gain[i % width]).collect()
}
