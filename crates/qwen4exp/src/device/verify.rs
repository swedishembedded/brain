// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements speculative decoding - drafters, verifiers and the state rollback a recurrent stack
// needs - for clients serving large models on modest hardware. If your team needs expertise in verifying several
// tokens per sequence through a hybrid recurrent decoder then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The speculative verify of the device forward: several rows per sequence (its next input and the proposals after it)
//! in one batched forward, and the rollback of whatever a rejected tail left behind.
//!
//! Every row-wise stage runs once over the stacked rows as in any batch. What holds a sequence's state is undone per
//! kind, without copying a cache:
//!
//! - **Gated DeltaNet**: the rows are taken one at a time (row `r` of every sequence that has one, as one batched decode
//!   step: the kernels and order of a plain decode step, so a verified row is the plain step's), and each sequence's
//!   recurrent state and window is forked after every row but its last. A rejection takes the fork of its last kept
//!   row; accepting everything keeps the live state. The forks are `O(layers x rows)` fixed-size copies: the recurrent
//!   state does not grow with the context.
//! - **QSA**: the rows are a chunk (every row attends to its own prefix, as in a chunked prefill); a rejection cuts the
//!   cache back to the kept length ([`super::qsa::QsaCache::truncate`]).
//! - **PLE**: the rows are a chunk; the convolution window and the N-gram history are also continued over each prefix
//!   of the rows (`super::ple::PleLayer::forward`'s `after_rows`), and a rejection takes the kept prefix's.
//!
//! `model::gdn_verify`'s fused verify kernels keep the same per-row states in one launch, but they serve the SiLU output
//! gate only (`GdnMixerShape::native_gate`); Qwen4's gate is a sigmoid, so its rows go through the portable decode step.

use gpu_core::DeviceBuffer;

use super::gdn::{GdnLayer, GdnState};
use super::ple::PleState;
use super::{Ctx, DeviceState, LayerState, Span};

/// One layer's states after every verified row but each sequence's last, indexed `[sequence][row]`.
#[derive(Default)]
pub(crate) struct LayerSnaps {
    pub(crate) gdn: Vec<Vec<GdnState>>,
    pub(crate) ple: Vec<Vec<PleState>>,
}

/// What a verify pass keeps to settle from ([`super::Qwen4Device::commit_verify`]): each sequence's length before the
/// pass, its rows, and every layer's per-row states.
pub struct VerifyTape {
    before: Vec<usize>,
    counts: Vec<usize>,
    /// `[layer]`.
    layers: Vec<LayerSnaps>,
}

impl VerifyTape {
    pub(crate) fn new(before: Vec<usize>, counts: Vec<usize>, layers: usize) -> VerifyTape {
        let seqs = counts.len();
        let empty = || LayerSnaps { gdn: (0..seqs).map(|_| Vec::new()).collect(), ple: (0..seqs).map(|_| Vec::new()).collect() };
        VerifyTape { before, counts, layers: (0..layers).map(|_| empty()).collect() }
    }

    /// Rows each sequence verified, in the pass's order.
    pub fn counts(&self) -> &[usize] {
        &self.counts
    }

    pub(crate) fn layer(&mut self, l: usize) -> &mut LayerSnaps {
        &mut self.layers[l]
    }

    /// Return sequence `i` of `states` to the state after its first `keep[i]` rows (module documentation).
    pub(crate) fn commit(mut self, states: &mut [&mut DeviceState], keep: &[usize]) -> Result<(), String> {
        if states.len() != self.counts.len() || keep.len() != self.counts.len() {
            return Err(format!("qwen4exp verify: {} states and {} keeps for a verify of {} sequences", states.len(), keep.len(), self.counts.len()));
        }
        for (i, st) in states.iter_mut().enumerate() {
            let (k, count, before) = (keep[i], self.counts[i], self.before[i]);
            if !(1..=count).contains(&k) {
                return Err(format!("qwen4exp verify: sequence {i} keeps {k} of its {count} rows"));
            }
            if st.len != before + count {
                return Err(format!("qwen4exp verify: sequence {i} is at {} tokens, the verify left it at {}", st.len, before + count));
            }
            if k == count {
                continue;
            }
            for (layer, snaps) in st.layers.iter_mut().zip(&mut self.layers) {
                let ple = match layer {
                    LayerState::Gdn { gdn, ple } => {
                        *gdn = snaps.gdn[i].swap_remove(k - 1);
                        ple
                    }
                    LayerState::Qsa { cache, ple } => {
                        cache.truncate(before + k);
                        ple
                    }
                };
                if let Some(ple) = ple {
                    *ple = snaps.ple[i].swap_remove(k - 1);
                }
            }
            st.len = before + k;
        }
        Ok(())
    }
}

/// The Gated DeltaNet mixer output `[rows, hidden]` of decoder layer `l` for the stacked verify rows `x [rows, hidden]`
/// of the sequences `spans` (module documentation): row `r` of every sequence that has one as one decode step, each
/// sequence's state forked into `snaps.gdn` after every row but its last.
pub(crate) fn gdn_rows(c: &Ctx, l: usize, gdn: &GdnLayer, states: &[&GdnState], x: &DeviceBuffer, spans: &[Span], snaps: &mut [Vec<GdnState>]) -> DeviceBuffer {
    let d = c.text.hidden_size as u32;
    let rows: u32 = spans.iter().map(|s| s.rows).sum();
    let out = c.g.storage(u64::from(rows * d));
    let deepest = spans.iter().map(|s| s.rows).max().unwrap_or(0);
    for r in 0..deepest {
        let live: Vec<usize> = (0..spans.len()).filter(|&i| spans[i].rows > r).collect();
        let n = live.len() as u32;
        let step_in = c.g.storage(u64::from(n * d));
        let gather: Vec<_> = live.iter().enumerate().map(|(j, &i)| c.copy_rows(x, &step_in, 1, d, (d, (spans[i].start + r) * d), (d, j as u32 * d))).collect();
        c.g.submit(&[], &gather);
        let sub: Vec<&GdnState> = live.iter().map(|&i| states[i]).collect();
        let step_out = gdn.forward(c, l, &sub, &step_in, &Span::stacked(std::iter::repeat_n(1, live.len())), &mut None);
        let scatter: Vec<_> = live.iter().enumerate().map(|(j, &i)| c.copy_rows(&step_out, &out, 1, d, (d, j as u32 * d), (d, (spans[i].start + r) * d))).collect();
        c.g.submit(&[], &scatter);
        for &i in &live {
            if r + 1 < spans[i].rows {
                snaps[i].push(gdn.fork_state(c, states[i]));
            }
        }
    }
    out
}
