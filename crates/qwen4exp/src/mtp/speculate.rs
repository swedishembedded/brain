// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements speculative decoding - drafters, verifiers and the state rollback a recurrent stack
// needs - for clients serving large models on modest hardware. If your team needs expertise in LLM serving throughput
// then you can procure our services by sending an email to info@swedishembedded.com.

//! Speculative decoding of one sequence with the MTP head as the drafter (llama.cpp's `draft-mtp` driver).
//!
//! A step drafts `k` tokens by chaining the head ([`Speculative::draft`]: the target's last streams and the next input
//! token, then the head's own output streams and its own greedy pick), runs the next input and the drafts through the
//! target in one forward, and keeps the longest prefix the target agrees with ([`model::serve::verify_proposals`],
//! the shared rule: greedy match, or rejection sampling that keeps the target's distribution), followed by the
//! target's own token at the first disagreement or after the last draft.
//!
//! Rollback. The target's state absorbs every verified row: the GDN recurrent states and convolution windows, the QSA
//! caches and the PLE windows all move past a rejected draft. A step therefore checkpoints the state before the verify
//! forward and, when a draft is rejected, restores it and re-runs the kept rows, so the state
//! is exactly that of the kept tokens. The head drafts on a copy of its cache and is then caught up over
//! the kept rows only, so its cache holds one row per position the target holds and never a rejected one. Greedy
//! output is the plain greedy decode's token for token, whatever the head proposes; a verified row differs from a
//! plain step's only by the order of floating-point sums in a longer chunk.
//!
//! This is the host path. A device verify keeps the GDN state after every verified row instead of replaying
//! (`model::gdn_verify`).

use data::rng::Rng;
use model::hostmath::argmax_row;
use model::qsa::QsaCache;
use model::serve::{verify_proposals, SampleParams};

use super::head::{MtpHead, MtpState};
use crate::layer::LayerState;
use crate::model::Qwen4Model;
use crate::ple_layer::PleState;
use crate::trace::Trace;
use crate::weights::Weights;
use crate::Qwen4State;

/// One sequence decoded speculatively: the target's state, the head's, and where the next step starts.
pub struct MtpSequence {
    target: Qwen4State,
    head: MtpState,
    /// `[hc * hidden]`: the target's streams at its last position, the `h` the next draft starts from.
    pending: Vec<f32>,
    /// The token the next step runs first: drawn from the target, not yet run through it.
    next: u32,
}

impl MtpSequence {
    /// The token the next step runs first (the last one emitted).
    pub fn next(&self) -> u32 {
        self.next
    }

    /// The target's state: every token run so far.
    pub fn target(&self) -> &Qwen4State {
        &self.target
    }

    /// The head's state: one cache row per position the target holds.
    pub fn head(&self) -> &MtpState {
        &self.head
    }
}

/// What one speculative step did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepOutcome {
    /// The tokens the step emits: the accepted proposals, then the target's own token.
    pub tokens: Vec<u32>,
    /// Proposals verified.
    pub proposed: usize,
    /// Proposals the target accepted.
    pub accepted: usize,
}

/// A target model and its MTP head, decoding sequences speculatively.
pub struct Speculative<'a, W: Weights> {
    model: &'a Qwen4Model<W>,
    head: &'a MtpHead,
}

/// A copy of a sequence's target state to return to: each GDN layer's recurrent state and window read back from the
/// device, each QSA cache and PLE window cloned. The host path's price for a rejection is this copy and the replay
/// of the kept rows; it is O(sequence length) per step through the QSA caches.
struct Checkpoint {
    layers: Vec<LayerCopy>,
    len: usize,
}

enum LayerCopy {
    Gdn { state: Vec<f32>, hist: Vec<f32>, ple: Option<PleState> },
    Qsa { cache: QsaCache, ple: Option<PleState> },
}

impl Checkpoint {
    fn take<W: Weights>(model: &Qwen4Model<W>, s: &Qwen4State) -> Checkpoint {
        let layers = s
            .layers
            .iter()
            .map(|layer| match layer {
                LayerState::Gdn { gdn, ple } => {
                    let (state, hist) = model.layers.gdn.read_state(&model.gpu, gdn);
                    LayerCopy::Gdn { state, hist, ple: ple.clone() }
                }
                LayerState::Qsa { cache, ple } => LayerCopy::Qsa { cache: cache.clone(), ple: ple.clone() },
            })
            .collect();
        Checkpoint { layers, len: s.len }
    }

    fn restore<W: Weights>(&self, model: &Qwen4Model<W>, s: &mut Qwen4State) {
        for (layer, copy) in s.layers.iter_mut().zip(&self.layers) {
            match (layer, copy) {
                (LayerState::Gdn { gdn, ple }, LayerCopy::Gdn { state, hist, ple: saved }) => {
                    model.gpu.write_f32(&gdn.state, state);
                    model.gpu.write_f32(&gdn.hist, hist);
                    ple.clone_from(saved);
                }
                (LayerState::Qsa { cache, ple }, LayerCopy::Qsa { cache: saved_cache, ple: saved }) => {
                    cache.clone_from(saved_cache);
                    ple.clone_from(saved);
                }
                _ => unreachable!("a checkpoint is restored into the state it was taken from"),
            }
        }
        s.len = self.len;
    }
}

/// The candidate list `verify_proposals` scores a row by: the argmax for a greedy draw, the whole row best first for
/// a sampled one (exact under any top-k, nucleus or min-p cut).
fn candidates(row: &[f32], params: SampleParams) -> Vec<(u32, f32)> {
    if params.is_greedy() {
        let best = argmax_row(row);
        return vec![(best, row[best as usize])];
    }
    let mut list: Vec<(u32, f32)> = row.iter().enumerate().map(|(t, &v)| (t as u32, v)).collect();
    list.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    list
}

impl<'a, W: Weights> Speculative<'a, W> {
    /// `head` drafting for `model`; both must describe the same text configuration.
    pub fn new(model: &'a Qwen4Model<W>, head: &'a MtpHead) -> Result<Self, String> {
        if model.text() != head.text() {
            return Err("qwen4exp mtp: the head and the target describe different models".into());
        }
        Ok(Speculative { model, head })
    }

    fn width(&self) -> usize {
        self.model.text().hc.count * self.model.text().hidden_size
    }

    /// Run `prompt` through the target and the head, and draw the first token.
    pub fn prefill(&self, prompt: &[u32], params: SampleParams, rng: &mut Rng) -> Result<MtpSequence, String> {
        let (vocab, width) = (self.model.text().vocab_size, self.width());
        let mut target = self.model.fresh_state();
        let out = self.model.forward_hidden(&mut target, prompt, &mut Trace::off())?;
        // The head pairs position p with the target's streams at p - 1, and the first position with zeros.
        let mut paired = vec![0f32; width];
        paired.extend_from_slice(&out.hidden[..(prompt.len() - 1) * width]);
        let mut head = self.head.fresh_state();
        self.head.forward(self.model.weights(), &mut head, prompt, &paired, &mut Trace::off())?;
        let last = &out.logits[(prompt.len() - 1) * vocab..];
        let next = verify_proposals(&[], &[candidates(last, params)], params, rng).next;
        Ok(MtpSequence { target, head, pending: out.hidden[(prompt.len() - 1) * width..].to_vec(), next })
    }

    /// `k` greedy drafts after `seq`'s next token, from a copy of the head's cache (the sequence is unchanged).
    pub fn draft(&self, seq: &MtpSequence, k: usize) -> Result<Vec<u32>, String> {
        let mut scratch = seq.head.clone();
        let (mut token, mut hidden) = (seq.next, seq.pending.clone());
        let mut drafts = Vec::with_capacity(k);
        for _ in 0..k {
            let step = self.head.forward(self.model.weights(), &mut scratch, &[token], &hidden, &mut Trace::off())?;
            token = argmax_row(&step.logits);
            drafts.push(token);
            hidden = step.hidden;
        }
        Ok(drafts)
    }

    /// Verify `proposals` (the tokens after `seq`'s next one) with the target, keep the agreeing prefix and the
    /// target's own token after it, and leave `seq` exactly as if those tokens had been decoded one by one.
    pub fn verify(&self, seq: &mut MtpSequence, proposals: &[u32], params: SampleParams, rng: &mut Rng) -> Result<StepOutcome, String> {
        let (vocab, width) = (self.model.text().vocab_size, self.width());
        let mut input = Vec::with_capacity(proposals.len() + 1);
        input.push(seq.next);
        input.extend_from_slice(proposals);

        let saved = Checkpoint::take(self.model, &seq.target);
        let verified = self.model.forward_hidden(&mut seq.target, &input, &mut Trace::off())?;
        let rows: Vec<Vec<(u32, f32)>> = verified.logits.chunks_exact(vocab).map(|row| candidates(row, params)).collect();
        let verdict = verify_proposals(proposals, &rows, params, rng);
        let kept = verdict.accepted + 1;
        let hidden = if kept < input.len() {
            saved.restore(self.model, &mut seq.target);
            self.model.forward_hidden(&mut seq.target, &input[..kept], &mut Trace::off())?.hidden
        } else {
            verified.hidden
        };

        // Catch the head up over the kept rows: position p of them paired with the target's streams at p - 1.
        let mut paired = std::mem::take(&mut seq.pending);
        paired.extend_from_slice(&hidden[..(kept - 1) * width]);
        self.head.forward(self.model.weights(), &mut seq.head, &input[..kept], &paired, &mut Trace::off())?;
        seq.pending = hidden[(kept - 1) * width..kept * width].to_vec();
        seq.next = verdict.next;

        let mut tokens = proposals[..verdict.accepted].to_vec();
        tokens.push(verdict.next);
        Ok(StepOutcome { tokens, proposed: proposals.len(), accepted: verdict.accepted })
    }

    /// One speculative step: [`Self::draft`] `k` tokens and [`Self::verify`] them.
    pub fn step(&self, seq: &mut MtpSequence, k: usize, params: SampleParams, rng: &mut Rng) -> Result<StepOutcome, String> {
        let proposals = self.draft(seq, k)?;
        self.verify(seq, &proposals, params, rng)
    }
}
