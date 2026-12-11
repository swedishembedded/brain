// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for hashed N-gram memories that inject lexical context into a language
// model's residual streams, served from tables far larger than memory, for its clients. If your team needs expertise
// in model porting and GPU inference engineering then you can procure our services by sending an email to
// info@swedishembedded.com.

//! A per-layer embedding (PLE) layer on the device: [`crate::ple_layer`]'s forward with its projections, norm and
//! gated value as kernels and its convolution window resident.
//!
//! The N-gram hash runs on the host over the token ids (integer arithmetic over the call's tokens and the last
//! `ngram_size - 1` of them, no activation involved), and the table rows it names are read from the [`Weights`] and
//! uploaded: the table has millions of rows and is never resident. Then, on the device: the key and value
//! projections as one stacked linear (`[key | value]`, the row layout `engram_gate` reads), the gate, the gated value
//! per stream (`engram_gated_value`), its grouped norm (`rmsnorm_streams`), the dilated depthwise convolution
//! continuing the window, SiLU, and the contribution `gated + branch`.
//!
//! In a batch each sequence hashes its own tokens against its own history and runs its own convolution window over its
//! rows; the table rows of the whole batch go up as one buffer and every other stage runs once over the stacked rows.

use gpu_core::DeviceBuffer;
use model::engram::{engram_gate_fwd, EngramGateShape, EngramIds, NgramHashLayout, NgramHistory};
use model::short_conv::{conv_state_tail_step, short_conv_fwd, BaseLayout, ShortConvIds, ShortConvShape};

use model::ops::Weight;

use super::{Ctx, Linear, Span, Upload};
use crate::config::TextConfig;
use crate::ple::{self, PleBuffers};
use crate::weights::Weights;

/// The floor under `|dot|` before the gate's square root: `crate::ple_layer`'s.
const GATE_CLAMP: f32 = 1e-6;

/// What a sequence carries in one PLE layer: the hash history (host) and the convolution's input window (device,
/// `[hc * hidden, (taps - 1) * dilation]`, oldest first).
pub struct PleState {
    history: NgramHistory,
    window: DeviceBuffer,
}

/// One PLE layer's hash, weights on the device and geometry.
pub(crate) struct PleLayer {
    layer: usize,
    layout: NgramHashLayout,
    /// The key and value projections, outputs side by side (`[hc * hidden | hidden]`).
    kv: Linear,
    gate_weight: DeviceBuffer,
    norm_conv: DeviceBuffer,
    conv: DeviceBuffer,
    hc: u32,
    hidden: u32,
    taps: u32,
    dilation: u32,
    eps: f32,
    engram: EngramIds,
    short_conv: ShortConvIds,
    gated_value: usize,
}

impl PleLayer {
    /// Decoder layer `layer`, the `ple_index`-th PLE layer of `text`.
    pub(crate) fn upload(up: &Upload, text: &TextConfig, layer: usize, ple_index: usize) -> Result<PleLayer, String> {
        let cfg = &text.ple;
        let PleBuffers { layer_multipliers, head_vocab_sizes, .. } = ple::derive(cfg, text.vocab_size, ple_index, ple::RELEASE_HASH_SALT);
        let primes: Vec<Vec<i64>> = head_vocab_sizes.chunks(cfg.heads_per_ngram).map(<[i64]>::to_vec).collect();
        let layout = NgramHashLayout::new(cfg.ngram_size, cfg.heads_per_ngram, text.eos_token_id as i64, &[layer_multipliers], &[primes])?.with_live_own_hash();
        let name = |leaf: &str| format!("blocks.{layer}.ple.{leaf}.weight");
        let (hc, d) = (text.hc.count, text.hidden_size);
        let (norm_query, norm_key) = (up.w.tensor(&name("norm_query"))?, up.w.tensor(&name("norm_key"))?);
        let gate_weight: Vec<f32> = norm_query.iter().zip(&norm_key).map(|(q, k)| q * k).collect();
        Ok(PleLayer {
            layer,
            layout,
            kv: up.linear_rows(&[&name("key_proj"), &name("value_proj")], &[hc * d, d], cfg.embed_dim)?,
            gate_weight: up.g.storage_init("ple_gate_w", &gate_weight),
            norm_conv: up.tensor(&name("norm_conv"))?,
            conv: up.tensor(&name("conv1d"))?,
            hc: hc as u32,
            hidden: d as u32,
            taps: cfg.conv_kernel_size as u32,
            dilation: cfg.ngram_size as u32,
            eps: text.rms_norm_eps as f32,
            engram: EngramIds::by_name(up.g)?,
            short_conv: ShortConvIds::resolve(up.g),
            gated_value: model::block::kernel_slot(up.g, "engram_gated_value"),
        })
    }

    /// The key and value projections.
    pub(crate) fn weights(&self) -> &[Weight] {
        self.kv.weights()
    }

    fn channels(&self) -> u32 {
        self.hc * self.hidden
    }

    fn window_len(&self) -> u32 {
        (self.taps - 1) * self.dilation
    }

    pub(crate) fn fresh_state(&self, c: &Ctx) -> PleState {
        PleState { history: NgramHistory::new(), window: c.g.storage_init("ple_window", &vec![0.0; (self.channels() * self.window_len()) as usize]) }
    }

    /// A copy of `s`, its window on the device.
    pub(crate) fn fork_state(&self, c: &Ctx, s: &PleState) -> PleState {
        let len = self.channels() * self.window_len();
        let window = c.g.storage(u64::from(len));
        c.g.submit(&[], &[c.copy_rows(&s.window, &window, 1, len, (len, 0), (len, 0))]);
        PleState { history: s.history.clone(), window }
    }

    /// The convolution window and the last `ngram_size - 1` token ids (oldest first, padded in front with the
    /// end-of-sequence id), as the host model's `PleState` reports them.
    pub(crate) fn read_state(&self, c: &Ctx, s: &PleState) -> (Vec<f32>, Vec<i64>) {
        let pad = self.layout.pad_id;
        let tail = s.history.tail();
        let mut ids = vec![pad; (self.layout.max_ngram - 1).saturating_sub(tail.len())];
        ids.extend(tail.iter().map(|t| t.unwrap_or(pad)));
        (c.g.read(&s.window, (self.channels() * self.window_len()) as usize), ids)
    }

    /// The layer's contribution `[rows, hc * hidden]` for the stacked rows of the sequences `spans`: `tokens[i]` the
    /// next tokens of sequence `i`, whose state is `states[i]`; `x` the streams entering the layer. Advances every state.
    ///
    /// With `after_rows` (a speculative verify), `after_rows[i]` receives sequence `i`'s state after each of its rows but
    /// the last (the last is the state the call leaves): the hash history continued over the first `k` tokens and the
    /// convolution window continued over the first `k` rows, so a rejected tail is undone by taking one of them.
    pub(crate) fn forward(&self, c: &Ctx, w: &dyn Weights, states: &mut [&mut PleState], tokens: &[&[u32]], spans: &[Span], x: &DeviceBuffer, mut after_rows: Option<&mut [Vec<PleState>]>) -> Result<DeviceBuffer, String> {
        let g = &c.g;
        let n: u32 = spans.iter().map(|s| s.rows).sum();
        let (ch, hc, d) = (self.channels(), self.hc, self.hidden);
        let eos = self.layout.pad_id;
        let mut ids: Vec<u64> = Vec::with_capacity(n as usize);
        let mut histories: Vec<Vec<NgramHistory>> = Vec::with_capacity(states.len());
        for (s, tokens) in states.iter_mut().zip(tokens) {
            let live: Vec<Option<i64>> = tokens.iter().map(|&t| Some(i64::from(t)).filter(|&t| t != eos)).collect();
            if after_rows.is_some() {
                // The history after each prefix of the call's tokens: hashing continues it token by token.
                let mut each = Vec::with_capacity(live.len().saturating_sub(1));
                let mut h = s.history.clone();
                for t in &live[..live.len().saturating_sub(1)] {
                    h.hash(&self.layout, std::slice::from_ref(t));
                    each.push(h.clone());
                }
                histories.push(each);
            }
            ids.extend(s.history.hash(&self.layout, &live).into_iter().map(|id| id as u64));
        }
        let rows = g.storage_init("ple_rows", &w.ple_rows(self.layer, &ids)?);

        let mut steps = Vec::new();
        let kv = c.linear_any(&mut steps, &self.kv, &rows, n);
        let mask = g.storage_init("ple_mask", &vec![1.0; n as usize]);
        let (gated_x, stat) = (g.storage(u64::from(n * ch)), g.storage(u64::from(n * hc * 2)));
        let shape = EngramGateShape::new(n, hc, d, self.eps, GATE_CLAMP);
        steps.push(engram_gate_fwd(g, &self.engram, &shape, x, &kv, &self.gate_weight, &mask, &gated_x, &stat));
        let gated = g.storage(u64::from(n * ch));
        steps.push(g.step(self.gated_value, &[&kv, &stat, &gated], &[n, hc, d], n * ch));
        let (normed, step) = c.rmsnorm_streams(&gated, &self.norm_conv, n, hc, d);
        steps.push(step);
        g.submit(&[], &steps);

        // Each sequence's rows through its own convolution window.
        let branch = g.storage(u64::from(n * ch));
        for (i, (span, s)) in spans.iter().zip(states.iter_mut()).enumerate() {
            let input = c.span_rows(&normed, ch, *span, n);
            let conv = ShortConvShape::static_taps(span.rows, ch, self.taps, BaseLayout::ChannelMajor).dilated(self.dilation).with_history();
            let part = if spans.len() == 1 { branch.clone() } else { g.storage(u64::from(span.rows * ch)) };
            let next = g.storage(u64::from(ch * self.window_len()));
            g.submit(&[], &[short_conv_fwd(g, &self.short_conv, &conv, &input, None, &self.conv, None, Some(&s.window), &part), conv_state_tail_step(g, &self.short_conv, &conv, &input, &s.window, &next)]);
            c.put_span_rows(&part, &branch, ch, *span);
            if let Some(after) = after_rows.as_deref_mut() {
                // The window after the first `k` rows: the same tail step over those rows alone.
                for (k, history) in (1..span.rows).zip(std::mem::take(&mut histories[i])) {
                    let head = c.span_rows(&input, ch, Span { start: 0, rows: k }, span.rows);
                    let shape = ShortConvShape::static_taps(k, ch, self.taps, BaseLayout::ChannelMajor).dilated(self.dilation).with_history();
                    let window = g.storage(u64::from(ch * self.window_len()));
                    g.submit(&[], &[conv_state_tail_step(g, &self.short_conv, &shape, &head, &s.window, &window)]);
                    after[i].push(PleState { history, window });
                }
            }
            s.window = next;
        }
        let mut steps = Vec::new();
        let (activated, step) = c.silu(&branch, n * ch);
        steps.push(step);
        let (contribution, step) = c.add(&gated, &activated, n * ch);
        steps.push(step);
        g.submit(&[], &steps);
        Ok(contribution)
    }
}
