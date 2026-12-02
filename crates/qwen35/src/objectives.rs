// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Per-token objectives for the Qwen3.5 decoder: the
//! `model::training::TokenObjectives` capability that DPO, GRPO and
//! distillation stand on, over the chunked LM head the training build already
//! has.
//!
//! * **Weighted loss.** The head's recorded backward scales each token's
//!   logit gradient by a per-token weight (`model::head_ce::RowWeights`), so
//!   the weighted loss costs one `[b*t]` weight row and one `[rows, vocab]`
//!   scratch, nothing per layer.
//! * **Log-probability readout.** The forward leaves every token's
//!   cross-entropy in `ce_buf`; `batch_token_logprobs` is its negation.
//! * **Logit scale.** One device scalar the head multiplies the logits by
//!   after the head GEMM (`HeadCe::set_scale_buffer`), so the loss, its
//!   gradient and the readout all see `scale * logits`; the CE gradient's
//!   `1/count` carries the extra factor (`LogitScale::grad_factor`). This
//!   model records no tape, so a new scale takes effect on the next call.
//!
//! * **Extra targets.** Up to K `(id, weight)` pairs per position beside the label
//!   (`model::head_ce::SparseTargets`): the head reads their log-probabilities in
//!   the forward and adds their gradient in the same backward pass.
//!
//! The capability exists on a training build with the chunked head: not on an
//! inference build, a pipeline stage without the head, or a build with the
//! multi-token-prediction head (its loss has a second term no weight reaches).
//!
//! Swedish Embedded AB implements solutions for reward-driven and preference
//! fine-tuning of hybrid linear-attention language models on a single GPU for
//! its clients. If your team needs expertise in DPO, GRPO or distillation
//! over Gated-DeltaNet decoders then you can procure our services by sending
//! an email to info@swedishembedded.com.

use gpu_core::{DeviceBuffer, Gpu};
use model::head_ce::{RowWeights, SparseTargets};
use model::logitscale::LogitScale;
use model::training::TokenObjectives;

use super::Qwen35;

/// What a model has opted into; the default is plain unweighted, unscaled
/// training, which pays for neither.
#[derive(Default)]
pub(super) struct State {
    weighted: Option<Weighted>,
    scale: Option<LogitScale>,
    argmax: Option<Argmax>,
    sparse: Option<SparseTargets>,
}

/// The per-row argmax readout's buffers: `[b*t]` token ids (as the reduction's
/// own f32 output) and the `[rows_per_chunk * ARGMAX_CHUNKS * 2]` scratch.
struct Argmax {
    ids: DeviceBuffer,
    scratch: DeviceBuffer,
}

/// The per-token weight row (`[b*t]`, padded positions included) and the
/// scratch the head writes the weighted logit gradient to.
struct Weighted {
    weights: DeviceBuffer,
    scratch: DeviceBuffer,
}

impl State {
    /// The head backward's row weights, when weighted loss is enabled.
    /// Whether per-position loss weights are enabled (they are laid out at the full row length).
    pub(super) fn is_weighted(&self) -> bool {
        self.weighted.is_some()
    }

    pub(super) fn row_weights(&self) -> Option<RowWeights<'_>> {
        self.weighted.as_ref().map(|w| RowWeights { weights: &w.weights, scratch: &w.scratch })
    }

    /// The CE gradient's scalar factor for a batch of `count` supervised tokens.
    pub(super) fn grad_factor(&self, count: f32) -> f32 {
        self.scale.as_ref().map_or(1.0 / count, |s| s.grad_factor(count))
    }

    /// The scalar the weighted gradient differentiates, `sum_i w_i * nll_i / count`;
    /// the plain mean when weighted loss is not enabled.
    pub(super) fn loss(&self, gpu: &Gpu, nll: &[f32], count: f32) -> f32 {
        match &self.weighted {
            Some(w) => {
                let weights = gpu.read(&w.weights, nll.len());
                nll.iter().zip(&weights).map(|(l, w)| l * w).sum::<f32>() / count
            }
            None => nll.iter().sum::<f32>() / count,
        }
    }

    /// The extra targets of the head, when the model opted into them.
    pub(super) fn sparse(&self) -> Option<&SparseTargets> {
        self.sparse.as_ref()
    }

    /// The argmax readout buffers, when the model opted into it.
    pub(super) fn argmax_out(&self) -> Option<model::head_ce::ArgmaxOut<'_>> {
        self.argmax.as_ref().map(|a| model::head_ce::ArgmaxOut { ids: &a.ids, scratch: &a.scratch })
    }
}

impl Qwen35 {
    /// Whether this build can serve [`TokenObjectives`].
    pub(super) fn offers_token_objectives(&self) -> bool {
        self.head_ce.is_some()
    }

    /// Every sequence's first `t_user` positions of a per-position buffer
    /// that is padded to `t` per sequence.
    fn unpad<T: Copy>(&self, padded: &[T]) -> Vec<T> {
        self.unpad_wide(padded, 1)
    }

    /// A batch buffer read back over the computed run only (`b` rows of [`Self::run_len`] positions, `width` values
    /// each, packed one after another) laid out at the build's full block, the positions past each row's run filled
    /// with `fill`: the padded layout [`Self::unpad_wide`] reads. A trimmed run packs its rows at the run's stride, so
    /// widening the buffer as a whole would put every row after the first at the wrong offset.
    fn widen_run<T: Copy>(&self, computed: &[T], fill: T, width: usize) -> Vec<T> {
        let (run, block) = (self.run_len() as usize * width, self.t as usize * width);
        computed.chunks(run).flat_map(|row| row.iter().copied().chain(std::iter::repeat_n(fill, block - run))).collect()
    }

    /// [`Self::unpad`] of a buffer with `width` values per position.
    fn unpad_wide<T: Copy>(&self, padded: &[T], width: usize) -> Vec<T> {
        let (tu, tp) = (self.t_user as usize * width, self.t as usize * width);
        (0..self.b as usize).flat_map(|s| padded[s * tp..s * tp + tu].iter().copied()).collect()
    }

    /// The inverse of [`Self::unpad`], filling padded positions with `fill`.
    fn pad<T: Copy>(&self, values: &[T], fill: T) -> Vec<T> {
        self.pad_wide(values, fill, 1)
    }

    /// [`Self::pad`] of `width` values per position.
    fn pad_wide<T: Copy>(&self, values: &[T], fill: T, width: usize) -> Vec<T> {
        let (tu, tp, b) = (self.t_user as usize * width, self.t as usize * width, self.b as usize);
        assert_eq!(values.len(), b * tu, "qwen35: {} per-position values for {b} sequences of {} x {width}", values.len(), self.t_user);
        let mut padded = vec![fill; b * tp];
        for s in 0..b {
            padded[s * tp..s * tp + tu].copy_from_slice(&values[s * tu..(s + 1) * tu]);
        }
        padded
    }

    /// Mark every extra-target slot unused: what each new batch starts with.
    pub(super) fn clear_sparse_targets(&self) {
        if let Some(t) = &self.objectives.sparse {
            t.clear(&self.gpu);
        }
    }

    /// Give every supervised position weight 1 (a [`model::Batch::Lm`] on a
    /// weighted-loss model must reproduce the unweighted gradient).
    pub(super) fn reset_loss_weights(&self) {
        if let Some(w) = &self.objectives.weighted {
            self.gpu.write_f32(&w.weights, &vec![1.0; (self.b * self.t) as usize]);
        }
    }

    /// Write per-position weights for the batch already set (`[b*t_user]`).
    pub(super) fn write_loss_weights(&self, weights: &[f32]) {
        let w = self.objectives.weighted.as_ref().expect("qwen35: set_loss_weights requires enable_weighted_loss() first");
        self.gpu.write_f32(&w.weights, &self.pad(weights, 0.0));
    }

    /// Turn on the per-token argmax readout ([`Self::batch_token_argmax`]): from
    /// the next forward on, each chunk's argmax row is reduced on the device
    /// before the chunk's logits are reused.
    ///
    /// Refused - not silently ignored - on a build that cannot produce it: an
    /// inference build (no chunked head) or a device whose kernel set does not
    /// register the reduction. Off by default because it costs two small
    /// dispatches per head chunk that ordinary training never reads.
    pub fn enable_token_argmax(&mut self) -> Result<(), String> {
        if self.objectives.argmax.is_some() {
            return Ok(());
        }
        let head = self.head_ce.as_ref().ok_or("qwen35: the per-token argmax readout needs the chunked head of a training build")?;
        if !head.argmax_supported() {
            return Err("qwen35: this device's kernel set does not register 'argmax_part'/'argmax_final', so the per-token argmax readout is unavailable".to_string());
        }
        let ids = self.gpu.storage((self.b * self.t) as u64);
        let scratch = head.argmax_scratch(&self.gpu);
        self.objectives.argmax = Some(Argmax { ids, scratch });
        Ok(())
    }

    /// Per-position argmax token id of the batch most recently forwarded, length
    /// `b*t_user` (padded positions dropped, matching
    /// [`model::training::TokenObjectives::batch_token_logprobs`]); `None` when
    /// the readout is off.
    ///
    /// The ids are the ones the chunked head itself reduced, so on a device that
    /// breaks ties toward the lowest index they agree with
    /// [`Self::logits_all`]'s argmax exactly - the property the readout exists
    /// to be checked by.
    pub fn batch_token_argmax(&self) -> Option<Vec<u32>> {
        let a = self.objectives.argmax.as_ref()?;
        // Same layout as `batch_token_logprobs`: only the computed prefix holds
        // fresh ids, and the rest of the row was never forwarded.
        let ids: Vec<u32> = self.gpu.read(&a.ids, (self.b * self.run_len()) as usize).into_iter().map(|v| v as u32).collect();
        Some(self.unpad(&self.widen_run(&ids, 0, 1)))
    }
}

impl TokenObjectives for Qwen35 {
    fn head_chunk_rows(&self) -> Option<u32> {
        self.head_ce.as_ref().map(model::head_ce::HeadCe::rows_per_chunk)
    }

    fn enable_weighted_loss(&mut self) {
        if self.objectives.weighted.is_some() {
            return;
        }
        let head = self.head_ce.as_ref().expect("qwen35: weighted loss needs the chunked head of a training build without MTP");
        let weighted = Weighted { weights: self.gpu.storage((self.b * self.t) as u64), scratch: head.row_weight_scratch(&self.gpu) };
        self.objectives.weighted = Some(weighted);
        self.reset_loss_weights();
    }

    fn batch_token_logprobs(&self) -> Vec<f32> {
        // Only the batch's computed prefix holds fresh values; the rest of the row is unsupervised.
        let nll = self.gpu.read(&self.ce_buf, (self.b * self.run_len()) as usize);
        self.unpad(&self.widen_run(&nll, 0.0, 1)).into_iter().map(|l| -l).collect()
    }

    fn set_loss_weights(&self, weights: &[f32]) {
        self.write_loss_weights(weights);
    }

    fn set_loss_denominator(&self, tokens: f32) {
        assert!(tokens > 0.0, "the loss denominator must be positive, got {tokens}");
        self.count.set(tokens);
    }

    fn set_kv_roundtrip(&mut self, element: Option<model::kv_tier::KvElement>) -> Result<(), String> {
        Qwen35::set_kv_roundtrip(self, element)
    }

    fn enable_sparse_targets(&mut self, k: u32) -> Result<(), String> {
        let weighted = self.objectives.is_weighted();
        SparseTargets::enable(&mut self.objectives.sparse, &self.gpu, self.head_ce.as_ref(), weighted, self.b * self.t, k, "qwen35")
    }

    fn set_sparse_target_ids(&self, ids: &[u32]) -> Result<(), String> {
        let t = self.objectives.sparse.as_ref().ok_or("qwen35: set_sparse_target_ids needs enable_sparse_targets first")?;
        let valid = self.head_ce.as_ref().map_or(self.cfg.vocab, |h| h.head_transform().served_vocab(self.cfg.vocab as usize) as u32);
        if ids.len() != (self.b * self.t_user * t.k()) as usize {
            return Err(format!("qwen35: {} extra-target ids for {} positions of {}", ids.len(), self.b * self.t_user, t.k()));
        }
        t.write_ids_checked(&self.gpu, &self.pad_wide(ids, model::IGNORE, t.k() as usize), valid)
    }

    fn set_sparse_target_weights(&self, coefs: &[f32]) -> Result<(), String> {
        let t = self.objectives.sparse.as_ref().ok_or("qwen35: set_sparse_target_weights needs enable_sparse_targets first")?;
        if coefs.len() != (self.b * self.t_user * t.k()) as usize {
            return Err(format!("qwen35: {} extra-target coefficients for {} positions of {}", coefs.len(), self.b * self.t_user, t.k()));
        }
        t.write_coefs_checked(&self.gpu, &self.pad_wide(coefs, 0.0, t.k() as usize))
    }

    fn batch_sparse_target_logprobs(&self) -> Option<Vec<f32>> {
        let t = self.objectives.sparse.as_ref()?;
        let k = t.k() as usize;
        let lps = t.read_logprobs(&self.gpu, self.b * self.run_len());
        Some(self.unpad_wide(&self.widen_run(&lps, 0.0, k), k))
    }

    fn set_logit_scale(&mut self, scale: f32) {
        assert!(scale.is_finite() && scale > 0.0, "the logit scale must be finite and positive, got {scale}");
        if self.objectives.scale.is_none() {
            if scale == 1.0 {
                return;
            }
            let state = LogitScale::new(&self.gpu);
            let buf = state.buffer().clone();
            self.head_ce.as_mut().expect("qwen35: a logit scale needs the chunked head of a training build without MTP").set_scale_buffer(Some(buf));
            self.objectives.scale = Some(state);
        }
        self.objectives.scale.as_ref().expect("created above").set(&self.gpu, scale);
    }
}
