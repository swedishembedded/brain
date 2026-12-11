// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for speculative decoding with a model's own multi-token-prediction head
// for its clients. If your team needs expertise in model porting and GPU inference engineering then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The MTP head on the device: [`crate::mtp::head`]'s forward with every stage a kernel, held on the card of the last
//! decoder layer (where the streams it reads leave the target) beside the target's head.
//!
//! ```text
//! e      = rmsnorm_streams(embed(x), pre_fc_norm_embedding)             one d-wide row, the target's embedding
//! n      = rmsnorm_streams(h, pre_fc_norm_hidden)                       one hc * d wide row
//! s_k    = fc_embedding(e) + fc_hidden(n_k)                              or eh_proj([e ; n_k]) as stored in a GGUF
//! s      = the decoder layer code over the block, run as layer `num_hidden_layers`
//! logits = lm_head(mixer.read(s))                                      the target's head
//! ```
//!
//! The block is the decoder's own device layer ([`super::Layer`]: the attention gated residual, QSA with its indexer,
//! the MLP gated residual, the routed experts and shared expert), uploaded through [`crate::mtp::head::BlockView`], so
//! every tensor keeps its stored encoding and nothing of the layer code is duplicated. A sequence's state in the head
//! is the block's QSA cache ([`HeadState`]), one row per position the target holds.

use gpu_core::{DeviceBuffer, Step};
use model::ops::Weight;

use super::{moe, qsa, Ctx, Layer, LayerState, Mixer, Qwen4Device, Residual, Span, Upload};
use crate::mtp::head::{check_layout, BlockView};
use crate::mtp::EH_PROJ;
use crate::trace::Trace;
use crate::weights::Weights;

/// The fusion of the normalized embedding and streams into the block's input streams.
enum Fusion {
    /// `fc_embedding(e) + fc_hidden(n_k)`, two `[hidden, hidden]` linears.
    Split { embedding: Weight, hidden: Weight },
    /// `eh_proj([e ; n_k])`, one `[hidden, 2 * hidden]` linear as stored.
    Joined(Weight),
}

/// The head's weights on the last stage's card.
pub(crate) struct MtpBlock {
    norm_embedding: DeviceBuffer,
    norm_hidden: DeviceBuffer,
    fusion: Fusion,
    layer: Layer,
    mixer: Residual,
}

impl MtpBlock {
    pub(crate) fn weights(&self) -> Vec<&Weight> {
        let mut out: Vec<&Weight> = match &self.fusion {
            Fusion::Split { embedding, hidden } => vec![embedding, hidden],
            Fusion::Joined(w) => vec![w],
        };
        out.extend(self.layer.attn.weights().chain(self.layer.mlp.weights()).chain(self.mixer.weights()));
        if let Mixer::Qsa(q) = &self.layer.mixer {
            out.extend(q.weights());
        }
        out
    }

    /// The routed experts' banks by the tier each is held at.
    pub(crate) fn held(&self) -> Vec<(gpu_core::select::Dtype, u64)> {
        self.layer.moe.held()
    }
}

/// One sequence's state in the device head: the block's QSA cache.
pub struct HeadState {
    block: LayerState,
}

impl HeadState {
    fn cache(&self) -> &qsa::QsaCache {
        match &self.block {
            LayerState::Qsa { cache, .. } => cache,
            LayerState::Gdn { .. } => unreachable!("the MTP block is a QSA layer"),
        }
    }

    /// Positions the head has run.
    pub fn len(&self) -> usize {
        self.cache().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Forget every position from `len` on (the rows a draft ran past what the target keeps).
    pub fn truncate(&mut self, len: usize) {
        match &mut self.block {
            LayerState::Qsa { cache, .. } => cache.truncate(len),
            LayerState::Gdn { .. } => unreachable!("the MTP block is a QSA layer"),
        }
    }
}

/// What one call of the device head produced.
pub struct HeadStep {
    /// Per sequence `[rows, vocab]` when the call asked for logits.
    pub logits: Option<Vec<Vec<f32>>>,
    /// `[rows, hc * hidden]` stacked: the block's output streams, the `h` of the next chained draft step.
    pub streams: DeviceBuffer,
}

impl<W: Weights> Qwen4Device<W> {
    /// Upload the MTP head from `w` (its `mtp.*` tensors; a GGUF MTP file may serve the fusion joined as [`EH_PROJ`])
    /// onto the card of the last decoder layer, each tensor at the tier of its stored encoding. Refuses a head
    /// llama.cpp's graph does not describe.
    pub fn attach_mtp(&mut self, w: &dyn Weights) -> Result<(), String> {
        let text = self.text().clone();
        check_layout(&text)?;
        let (d, block) = (text.hidden_size, text.num_hidden_layers);
        let last = self.stages.len() - 1;
        let c = &self.stages[last];
        let view = BlockView::new(w, block);
        let (head, banks) = {
            let up = Upload::new(&c.g, &c.ops, &view);
            let name = |leaf: &str| format!("blocks.{block}.{leaf}");
            let mtp = |leaf: &str| format!("mtp.{leaf}.weight");
            let fusion = if w.numel(EH_PROJ).is_ok() {
                Fusion::Joined(up.linear(EH_PROJ, d, 2 * d)?)
            } else {
                Fusion::Split { embedding: up.linear(&mtp("fc_embedding"), d, d)?, hidden: up.linear(&mtp("fc_hidden"), d, d)? }
            };
            let layer = Layer {
                ple: None,
                attn: Residual::upload(&up, &text, &name("attn_hyper_connection"), true)?,
                mixer: Mixer::Qsa(Box::new(qsa::QsaLayer::upload(&up, &text, block)?)),
                mlp: Residual::upload(&up, &text, &name("mlp_hyper_connection"), true)?,
                moe: moe::MoeLayer::upload(&up, &text, block)?,
            };
            let head = MtpBlock {
                norm_embedding: up.tensor(&mtp("pre_fc_norm_embedding"))?,
                norm_hidden: up.tensor(&mtp("pre_fc_norm_hidden"))?,
                fusion,
                layer,
                mixer: Residual::upload(&up, &text, "mtp.hyper_connection_mixer", false)?,
            };
            (head, up.stored_banks.into_inner())
        };
        if let Some(banks) = banks {
            // The stored-bank products' context is one per card: the layers' when they made one, else the head's.
            let _ = self.stages[last].stored_banks.set(banks);
        }
        self.mtp = Some(head);
        Ok(())
    }

    /// Whether an MTP head is attached.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// The head's state of a sequence it has seen nothing of, on the head's card.
    pub fn mtp_fresh_state(&self) -> HeadState {
        HeadState { block: LayerState::Qsa { cache: qsa::QsaCache::new(self.head_ctx()), ple: None } }
    }

    /// A copy of `state` on the device.
    pub fn mtp_fork_state(&self, state: &HeadState) -> HeadState {
        HeadState { block: LayerState::Qsa { cache: state.cache().fork(self.head_ctx()), ple: None } }
    }

    /// The card that holds the head (and the target's head): the last stage's.
    fn head_ctx(&self) -> &Ctx {
        &self.stages[self.stages.len() - 1]
    }

    /// The card that holds the MTP head and the streams it reads.
    pub fn head_gpu(&self) -> &gpu_core::Gpu {
        &self.head_ctx().g
    }

    /// Device bytes the head's state of one sequence holds after `tokens` tokens.
    pub fn mtp_state_bytes(&self, tokens: usize) -> u64 {
        qsa::QsaCache::bytes(self.text(), tokens)
    }

    /// The head over several sequences in one call: `tokens[i]` (`x_p` for consecutive positions from `states[i].len()`)
    /// paired with the stacked `hidden [rows, hc * hidden]` (`h_{p-1}` of each row, on the head's card), every state
    /// advanced. The logits of every row are read back when `logits` is set (a draft step), not for a catch-up.
    pub fn mtp_forward(&self, states: &mut [&mut HeadState], tokens: &[&[u32]], hidden: &DeviceBuffer, logits: bool, mut trace: Option<&mut Trace>) -> Result<HeadStep, String> {
        let head = self.mtp.as_ref().ok_or("qwen4exp: no MTP head is attached")?;
        if states.len() != tokens.len() {
            return Err(format!("qwen4exp mtp: {} states for {} token lists", states.len(), tokens.len()));
        }
        let (all, spans) = self.stack_tokens(tokens)?;
        let last = self.stages.len() - 1;
        let c = &self.stages[last];
        let (d, hc, vocab) = (c.text.hidden_size as u32, c.text.hc.count as u32, c.text.vocab_size);
        let rows = all.len() as u32;
        if let Some(trace) = trace.as_deref_mut() {
            trace.put(|| "mtp.tokens".into(), &all.iter().map(|&t| t as f32).collect::<Vec<_>>());
            trace.put(|| "mtp.hidden".into(), &c.g.read(hidden, (rows * hc * d) as usize));
        }
        let embedded = self.embed(&all, last, &mut None);
        let mut s: Vec<Step> = Vec::new();
        let (e, step) = c.rmsnorm_streams(&embedded, &head.norm_embedding, rows, 1, d);
        s.push(step);
        let (n, step) = c.rmsnorm_streams(hidden, &head.norm_hidden, rows, 1, hc * d);
        s.push(step);
        let x = match &head.fusion {
            Fusion::Split { embedding, hidden } => {
                let from_embedding = c.linear(&mut s, embedding, &e, rows);
                let from_hidden = c.linear(&mut s, hidden, &n, rows * hc);
                let repeated = c.g.storage(u64::from(rows * hc * d));
                s.push(c.g.step(c.slots.kv_expand, &[&from_embedding, &repeated], &[rows, hc, hc, d, d, hc * d, 0], rows * hc * d));
                let (x, step) = c.add(&from_hidden, &repeated, rows * hc * d);
                s.push(step);
                x
            }
            Fusion::Joined(eh) => {
                // Each stream's row of the joined input is `[e ; n_k]`.
                let joined = c.g.storage(u64::from(rows * hc * 2 * d));
                for k in 0..hc {
                    s.push(c.copy_rows(&e, &joined, rows, d, (d, 0), (hc * 2 * d, k * 2 * d)));
                }
                s.push(c.copy_rows(&n, &joined, rows * hc, d, (d, 0), (2 * d, d)));
                c.linear(&mut s, eh, &joined, rows * hc)
            }
        };
        c.g.submit(&[], &s);
        c.tap(&mut trace, || "mtp.pre_fc_norm_embedding.out".into(), &e, (rows * d) as usize);
        c.tap(&mut trace, || "mtp.pre_fc_norm_hidden.out".into(), &n, (rows * hc * d) as usize);
        c.tap(&mut trace, || "mtp.fc.out".into(), &x, (rows * hc * d) as usize);

        let mut block_states: Vec<&mut LayerState> = states.iter_mut().map(|s| &mut s.block).collect();
        let x = self.layer(c, c.text.num_hidden_layers, &head.layer, &mut block_states, tokens, &spans, &x, &mut trace, None)?;
        let logits = if logits || trace.is_some() {
            let read = head.mixer.read(c, &x, rows, "mtp.hyper_connection_mixer", &mut trace);
            let mut s = Vec::new();
            let out = c.linear(&mut s, &self.head, &read.read, rows);
            c.g.submit(&[], &s);
            let values = c.g.read(&out, rows as usize * vocab);
            if let Some(trace) = trace.as_deref_mut() {
                trace.put(|| "mtp.logits".into(), &values);
            }
            Some(spans.iter().map(|span: &Span| values[span.start as usize * vocab..(span.start + span.rows) as usize * vocab].to_vec()).collect())
        } else {
            None
        };
        Ok(HeadStep { logits, streams: x })
    }
}

/// One sequence the engine keeps in the head: its state and the target's streams at the last position the target ran
/// (`h_{p-1}` of the next position; zeros before the first). `streams` is replaced, never written in place, so a copy of
/// the handle is a copy of the value.
pub struct HeadSeq {
    pub state: HeadState,
    pub streams: DeviceBuffer,
}

impl<W: Weights> Qwen4Device<W> {
    /// A sequence the head has seen nothing of: an empty cache and zero streams.
    pub fn mtp_fresh_seq(&self) -> HeadSeq {
        let c = self.head_ctx();
        let width = c.text.hc.count * c.text.hidden_size;
        HeadSeq { state: self.mtp_fresh_state(), streams: c.g.storage_init("mtp_streams", &vec![0.0; width]) }
    }

    /// A copy of `seq` (its cache on the device; the streams shared, being immutable).
    pub fn mtp_fork_seq(&self, seq: &HeadSeq) -> HeadSeq {
        HeadSeq { state: self.mtp_fork_state(&seq.state), streams: seq.streams.clone() }
    }

    /// Catch the head up over what the target just ran: sequence `i` consumed `tokens[i]` at the rows of `streams`
    /// (`[rows, hc * hidden]`, the target's streams entering its model-level mixer, on the head's card) from row
    /// `starts[i]`. Position `p` of them is paired with the target's streams at `p - 1` (the sequence's held streams
    /// for the first), and the last row's streams become the held ones. One head call for every sequence.
    pub fn mtp_catch_up(&self, seqs: &mut [&mut HeadSeq], tokens: &[&[u32]], streams: &DeviceBuffer, starts: &[u32]) -> Result<(), String> {
        if seqs.is_empty() {
            return Ok(());
        }
        if seqs.len() != tokens.len() || seqs.len() != starts.len() {
            return Err(format!("qwen4exp mtp: {} sequences, {} token lists and {} starts", seqs.len(), tokens.len(), starts.len()));
        }
        let c = self.head_ctx();
        let width = (c.text.hc.count * c.text.hidden_size) as u32;
        let rows: u32 = tokens.iter().map(|t| t.len() as u32).sum();
        let paired = c.g.storage(u64::from(rows * width));
        let mut s = Vec::new();
        let mut at = 0u32;
        let mut held = Vec::with_capacity(seqs.len());
        for ((seq, t), &start) in seqs.iter().zip(tokens).zip(starts) {
            let n = t.len() as u32;
            s.push(c.copy_rows(&seq.streams, &paired, 1, width, (width, 0), (width, at * width)));
            if n > 1 {
                s.push(c.copy_rows(streams, &paired, n - 1, width, (width, start * width), (width, (at + 1) * width)));
            }
            let last = c.g.storage(u64::from(width));
            s.push(c.copy_rows(streams, &last, 1, width, (width, (start + n - 1) * width), (width, 0)));
            held.push(last);
            at += n;
        }
        c.g.submit(&[], &s);
        let mut states: Vec<&mut HeadState> = seqs.iter_mut().map(|q| &mut q.state).collect();
        self.mtp_forward(&mut states, tokens, &paired, false, None)?;
        for (seq, last) in seqs.iter_mut().zip(held) {
            seq.streams = last;
        }
        Ok(())
    }

    /// Up to `ks[i]` greedy drafts after `next[i]` for each sequence, chained (llama.cpp's `draft-mtp`): the first step
    /// pairs `next[i]` with the held streams, each later one the previous draft with the head's own output streams. The
    /// head's caches are cut back to where they were, so a sequence is unchanged; one head call per draft depth over
    /// every sequence that drafts that deep.
    pub fn mtp_draft(&self, seqs: &mut [&mut HeadSeq], next: &[u32], ks: &[usize]) -> Result<Vec<Vec<u32>>, String> {
        if seqs.len() != next.len() || seqs.len() != ks.len() {
            return Err(format!("qwen4exp mtp: {} sequences, {} next tokens and {} windows", seqs.len(), next.len(), ks.len()));
        }
        let c = self.head_ctx();
        let width = (c.text.hc.count * c.text.hidden_size) as u32;
        let lens: Vec<usize> = seqs.iter().map(|q| q.state.len()).collect();
        let mut drafts: Vec<Vec<u32>> = vec![Vec::new(); seqs.len()];
        // Per drafting sequence: the token and the streams (buffer, row) its next step pairs.
        let mut inputs: Vec<(u32, DeviceBuffer, u32)> = seqs.iter().zip(next).map(|(q, &t)| (t, q.streams.clone(), 0)).collect();
        let deepest = ks.iter().copied().max().unwrap_or(0);
        for depth in 0..deepest {
            let live: Vec<usize> = (0..seqs.len()).filter(|&i| ks[i] > depth).collect();
            let n = live.len() as u32;
            let hidden = c.g.storage(u64::from(n * width));
            let gather: Vec<Step> = live.iter().enumerate().map(|(j, &i)| c.copy_rows(&inputs[i].1, &hidden, 1, width, (width, inputs[i].2 * width), (width, j as u32 * width))).collect();
            c.g.submit(&[], &gather);
            let tokens: Vec<[u32; 1]> = live.iter().map(|&i| [inputs[i].0]).collect();
            let token_refs: Vec<&[u32]> = tokens.iter().map(|t| &t[..]).collect();
            let mut states: Vec<&mut HeadState> = Vec::with_capacity(live.len());
            let mut rest: &mut [&mut HeadSeq] = seqs;
            let mut base = 0;
            for &i in &live {
                let (_, tail) = rest.split_at_mut(i - base);
                let (one, after) = tail.split_first_mut().expect("a live sequence");
                states.push(&mut one.state);
                rest = after;
                base = i + 1;
            }
            let step = self.mtp_forward(&mut states, &token_refs, &hidden, true, None)?;
            let logits = step.logits.expect("a draft step reads its logits");
            for (j, &i) in live.iter().enumerate() {
                let token = model::hostmath::argmax_row(&logits[j]);
                drafts[i].push(token);
                inputs[i] = (token, step.streams.clone(), j as u32);
            }
        }
        for (seq, len) in seqs.iter_mut().zip(lens) {
            seq.state.truncate(len);
        }
        Ok(drafts)
    }
}
