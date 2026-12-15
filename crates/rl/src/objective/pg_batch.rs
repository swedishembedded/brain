// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for reward-driven training that reduces to one gradient-checked weighted
// cross-entropy kernel, for its clients. If your team needs expertise in policy-gradient fine-tuning of quantized
// language models then you can procure our services by sending an email to info@swedishembedded.com.

//! One batch of the clipped policy-gradient objective: the single implementation both [`super::grpo::Grpo`] (rows it
//! sampled itself) and [`super::external::ExternalPolicyGradient`] (rows collected elsewhere) train through.
//!
//! The caller has set a batch on the model and run [`model::Model::forward`]. [`backward_weighted`] then reads the
//! forward's per-token log-probabilities, turns them into per-token weights with [`super::grpo_term::token_term_banded`]
//! (the clipped surrogate and the k3 KL, one function), installs the weights and runs the backward. A token whose
//! advantage is NaN has none: it is an imitation token, trained with the plain cross-entropy weight `1.0` and no KL
//! (what a supervised record in a mixed dataset is), or, when it carries the champion's log-probability
//! ([`Rehearsal`]), by the KL-to-champion term of [`model::kl`], the one supervised fine-tuning trains rehearsal
//! tokens with.
//!
//! The policy term is one of two estimators ([`PgEstimator`]), whatever produced the rows: the clipped surrogate of
//! PPO/GRPO, or the score-centred estimator of [`super::score_centring`], which also weighs the sampler's top-K ids of
//! each token as extra targets of the same backward ([`model::head_ce::SparseTargets`]). The KL term, the importance
//! correction and the imitation tokens are the same under both.
//!
//! A position whose record carries the support its cut sampler drew it from ([`SamplerSupport`]) is trained on its
//! log-probability renormalised over that support, TRL's support replay: the support's ids are the position's extra
//! targets, the forward reads the trainer's whole-row log-probabilities at them, and
//! [`model::head_ce::renormalise_over_support`] gives `log pi_S`; the ratio is `pi_S / mu_S` against the sampler's own
//! figure, the score-centred estimator centres over the support (its tail is the rest of the support), and the
//! coefficients of [`model::head_ce::support_coefficients`] make the one backward the renormalised loss's gradient.
//! The KL term stays on the whole row.

use model::{adapter, training};
use model::{Model, IGNORE};

use super::grpo_term::{k3_kl, token_term_weighted, ClipBand};
use super::score_centring::{centred_term, CentringBand};

/// The estimator of the policy term of a token with an advantage.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum PgEstimator {
    /// `-min(r A, clip(r) A)` over the spec's clip band (and its dual clip): PPO's and GRPO's surrogate.
    #[default]
    ClippedSurrogate,
    /// `-A (f(r_a) log pi(a) - sum_j residual_j log pi(v_j))` over the sampler's top-K ([`super::score_centring`]).
    /// Needs the batch's [`SamplerTop`] and a model with [`model::training::Capability::SparseTargets`]; the clip band
    /// takes no part.
    ScoreCentred(CentringBand),
}

impl PgEstimator {
    /// Whether the estimator reads the sampler's top-K.
    pub fn needs_sampler_top(self) -> bool {
        matches!(self, PgEstimator::ScoreCentred(_))
    }
}

/// The objective's knobs besides the data: the estimator, its clip band and the weight of the KL term.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PgSpec {
    pub band: ClipBand,
    /// k3 KL-to-reference coefficient; `0.0` puts no KL term in the loss.
    pub kl_beta: f32,
    pub estimator: PgEstimator,
}

impl PgSpec {
    /// The clipped surrogate over `band` with the KL weight `kl_beta`.
    pub const fn clipped(band: ClipBand, kl_beta: f32) -> PgSpec {
        PgSpec { band, kl_beta, estimator: PgEstimator::ClippedSurrogate }
    }
}

/// The sampler's top-K of every position of a batch, `[b * t * k]` row-major: the ids ([`IGNORE`] where none) and
/// their log-probabilities under the distribution that drew the token (NaN where none).
#[derive(Clone, Copy, Debug)]
pub struct SamplerTop<'a> {
    pub k: usize,
    pub ids: &'a [u32],
    pub logprobs: &'a [f32],
}

/// The support a cut sampler drew each position's target from, `[b * t * k]` ids padded with [`IGNORE`] (an empty
/// row where the position has none), and the sampler's log-probability of the target within it, `[b * t]` (NaN where
/// the position has none).
#[derive(Clone, Copy, Debug)]
pub struct SamplerSupport<'a> {
    pub k: usize,
    pub ids: &'a [u32],
    pub logprobs: &'a [f32],
}

impl<'a> SamplerSupport<'a> {
    /// Position `i`'s support ids (padded), when it has one.
    fn at(self, i: usize) -> Option<&'a [u32]> {
        (!self.logprobs[i].is_nan()).then(|| &self.ids[i * self.k..(i + 1) * self.k])
    }
}

/// The per-position CE-gradient weights of one batch: one per position at its target and, under the score-centred
/// estimator or a batch with supports, `k` extra-target coefficients per position at its slots ([`slot_width`]).
#[derive(Clone, Debug, PartialEq)]
pub struct TokenWeights {
    pub label: Vec<f32>,
    pub extra: Option<Vec<f32>>,
}

/// The per-position inputs of one batch, flat over the batch's `b * t` positions.
#[derive(Clone, Copy, Debug)]
pub struct PgBatch<'a> {
    /// The target at each position, [`IGNORE`] where nothing is supervised.
    pub targets: &'a [u32],
    /// The behaviour policy's log-probability of each target.
    pub old_lp: &'a [f32],
    /// The reference policy's log-probability of each target, when one was measured.
    pub ref_lp: Option<&'a [f32]>,
    /// The advantage of each position's sequence; NaN marks an imitation position.
    pub advantage: &'a [f32],
    /// The importance-sampling weight each position's policy term is scaled by (`None`: one everywhere), a constant
    /// the parameters do not move: the engine-versus-trainer correction of [`super::external::ImportanceCorrection`].
    pub is_weight: Option<&'a [f32]>,
    /// The sampler's top-K at each position, which the score-centred estimator needs.
    pub top: Option<SamplerTop<'a>>,
    /// The support each position's target was drawn from, when its record carries one ([`SamplerSupport`]).
    pub support: Option<SamplerSupport<'a>>,
    /// The factor each position's whole term (policy, KL and imitation alike), its weight and its slot coefficients are
    /// scaled by (`None`: one everywhere), a constant the parameters do not move: a per-sequence mean over rows that
    /// share a micro-batch puts `1 / n` on the `n` supervised positions of each sequence.
    pub scale: Option<&'a [f32]>,
    /// The champion's log-probability at each position (NaN off the rehearsal tokens) and the term's weight, when the
    /// batch holds rehearsal records ([`Rehearsal`]).
    pub champion: Option<Rehearsal<'a>>,
}

/// The rehearsal tokens of a batch: imitation positions the champion (the released model the run must not regress
/// from) produced, with its log-probability of each, trained by the KL-to-champion term ([`model::kl`]) at weight
/// `beta` instead of cross-entropy. A position with an advantage never carries one (the record contract refuses
/// champion scores on a rollout).
#[derive(Clone, Copy, Debug)]
pub struct Rehearsal<'a> {
    /// One per position of the batch, NaN where the position is not a rehearsal token.
    pub logprobs: &'a [f32],
    pub beta: f32,
}

/// The [`PgBatch::scale`] of a per-sequence mean ([`super::grpo::LossAgg::SeqMean`]) over a batch whose rows are `block`
/// positions: every supervised position of a row takes one over the row's count of them, and a row with none is
/// not a sequence. Returns the scale and the number of sequences.
pub fn sequence_mean_scale(targets: &[u32], block: usize) -> (Vec<f32>, usize) {
    let mut scale = vec![0.0f32; targets.len()];
    let mut sequences = 0;
    for (row, chunk) in targets.chunks(block).zip(scale.chunks_mut(block)) {
        let n = row.iter().filter(|&&t| t != IGNORE).count();
        if n > 0 {
            sequences += 1;
            chunk.iter_mut().zip(row).filter(|(_, &t)| t != IGNORE).for_each(|(s, _)| *s = 1.0 / n as f32);
        }
    }
    (scale, sequences)
}

/// The extra-target slots per position a batch takes under `spec`: the sampler's top-K under the score-centred
/// estimator, the widest support where the batch carries supports (a position's slots are its support's ids when it
/// has one, its top-K ids otherwise); `0` when it takes none.
pub fn slot_width(batch: &PgBatch<'_>, spec: &PgSpec) -> usize {
    let top = if spec.estimator.needs_sampler_top() { batch.top.map_or(0, |t| t.k) } else { 0 };
    top.max(batch.support.map_or(0, |s| s.k))
}

/// The extra-target ids of every position at [`slot_width`] slots: a position's support where it has one, else its
/// sampler top-K under the score-centred estimator, padded with [`IGNORE`]; `None` when the batch takes none.
pub fn slot_ids(batch: &PgBatch<'_>, spec: &PgSpec) -> Option<Vec<u32>> {
    let width = slot_width(batch, spec);
    if width == 0 {
        return None;
    }
    let top = batch.top.filter(|_| spec.estimator.needs_sampler_top());
    let mut ids = vec![IGNORE; batch.targets.len() * width];
    for i in 0..batch.targets.len() {
        let row = &mut ids[i * width..(i + 1) * width];
        match (batch.support.and_then(|s| s.at(i)), top) {
            (Some(support), _) => row[..support.len()].copy_from_slice(support),
            (None, Some(top)) => row[..top.k].copy_from_slice(&top.ids[i * top.k..(i + 1) * top.k]),
            (None, None) => {}
        }
    }
    Some(ids)
}

/// What one batch measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchTerms {
    /// The sum of the token losses (the negative surrogate, plus the KL term, plus the cross-entropy of imitation
    /// tokens).
    pub loss: f32,
    /// [`Self::loss`] before a per-sequence mean ([`PgBatch::scale`]) weighed each position: the plain sum of the token
    /// losses, whose mean per supervised token is what a step reports.
    pub unscaled_loss: f32,
    pub supervised: usize,
    /// Tokens trained by the policy-gradient term (those with an advantage).
    pub policy_tokens: usize,
    /// Of those, the tokens with a non-zero advantage whose ratio sat outside the clip band on the side the advantage
    /// pushes toward, so they carry no gradient.
    pub clipped: usize,
    /// Of [`Self::clipped`], those pushed up (a positive advantage whose ratio passed the upper edge) and those
    /// pushed down (a negative advantage whose ratio fell under the lower edge): the two edges of an asymmetric band
    /// are tuned separately, so they are read separately.
    pub clipped_high: usize,
    pub clipped_low: usize,
    /// Tokens with a negative advantage whose ratio ran past the band's dual clip, bounded at `c*A` with no gradient
    /// ([`super::grpo_term::ClipBand::dual`]); not among [`Self::clipped`].
    pub dual_clipped: usize,
    /// Tokens with a non-zero advantage (what [`Self::clipped`] is a fraction of).
    pub signed_tokens: usize,
    /// Policy tokens whose importance-sampling weight is zero (dropped by the mismatch mask) and those it is below
    /// one for (truncated at the cap), and the sum of the weights over the policy tokens.
    pub weight_masked: usize,
    pub weight_truncated: usize,
    pub weight_sum: f64,
    /// The sum of `-new_lp` over the policy tokens: over tokens the current policy sampled, its mean estimates the
    /// policy's entropy (`E[-log p(y)] = H`), an estimate only while the rollouts are on-policy.
    pub nll_sum: f64,
    pub imitation_tokens: usize,
    /// Imitation tokens trained by the KL-to-champion term instead ([`Rehearsal`]; not among
    /// [`Self::imitation_tokens`]), and the sum of their terms (before any per-sequence scale).
    pub rehearsal_tokens: usize,
    pub champion_kl_sum: f64,
    /// The sum of the importance-weighted k3 KL to the reference over the policy tokens (`ratio * k3`, whose mean over
    /// tokens the behaviour policy drew estimates `KL(pi || ref)` however far the policy has moved; on-policy the weight
    /// is one), and how many tokens it covers.
    pub kl_sum: f32,
    pub kl_tokens: usize,
    /// The importance ratio `exp(new - old)` over the policy tokens: its sum, smallest and largest value.
    pub ratio_sum: f64,
    pub ratio_min: f32,
    pub ratio_max: f32,
    /// The largest `|ratio - 1|` over the policy tokens.
    pub max_ratio_dev: f32,
    /// Score-centred estimator: the policy tokens whose ratio left the centring band (no score of their own), those
    /// whose unlisted mass was centred as a bucket, and the sum of the sampler's listed mass `sum_j q_j`.
    pub centred_masked: usize,
    pub centred_tail: usize,
    pub sampler_mass_sum: f64,
    /// Every log-probability, weight and loss was finite.
    pub finite: bool,
}

impl BatchTerms {
    /// The batch's loss divided as its gradient is: by `denominator` when one was set, by the batch's own supervised
    /// count otherwise (at least one).
    pub fn normalised_loss(&self, denominator: Option<f32>) -> f32 {
        self.loss / denominator.unwrap_or(self.supervised.max(1) as f32)
    }
}

impl Default for BatchTerms {
    fn default() -> BatchTerms {
        BatchTerms {
            loss: 0.0,
            unscaled_loss: 0.0,
            supervised: 0,
            policy_tokens: 0,
            clipped: 0,
            clipped_high: 0,
            dual_clipped: 0,
            clipped_low: 0,
            signed_tokens: 0,
            weight_masked: 0,
            weight_truncated: 0,
            weight_sum: 0.0,
            nll_sum: 0.0,
            imitation_tokens: 0,
            rehearsal_tokens: 0,
            champion_kl_sum: 0.0,
            kl_sum: 0.0,
            kl_tokens: 0,
            ratio_sum: 0.0,
            ratio_min: f32::INFINITY,
            ratio_max: f32::NEG_INFINITY,
            max_ratio_dev: 0.0,
            centred_masked: 0,
            centred_tail: 0,
            sampler_mass_sum: 0.0,
            finite: true,
        }
    }
}

/// The per-position CE-gradient weights for `new_lp` (the forward's whole-row log-probabilities) and `new_slots` (the
/// forward's whole-row log-probabilities at every position's [`slot_ids`], `[positions * slot_width]`), and what they
/// measured.
///
/// # Panics
/// A batch that takes extra targets (the score-centred estimator, supports) without `new_slots`, or the score-centred
/// estimator without the batch's [`SamplerTop`].
pub fn weigh(new_lp: &[f32], new_slots: Option<&[f32]>, batch: &PgBatch<'_>, spec: &PgSpec) -> (TokenWeights, BatchTerms) {
    let mut weights = vec![0f32; new_lp.len()];
    let width = slot_width(batch, spec);
    let slots = (width > 0).then(|| new_slots.expect("a batch with extra targets needs the trainer's log-probabilities at its slots"));
    if let Some(slots) = slots {
        assert_eq!(slots.len(), new_lp.len() * width, "the slots cover {} of {} positions x {width}", slots.len(), new_lp.len());
    }
    let centring = match spec.estimator {
        PgEstimator::ScoreCentred(band) => {
            let top = batch.top.expect("the score-centred estimator needs the batch's sampler top-K");
            assert!(top.ids.len() == new_lp.len() * top.k && top.logprobs.len() == top.ids.len(), "the sampler top-K covers {} of {} positions x {}", top.ids.len(), new_lp.len(), top.k);
            Some((band, top))
        }
        PgEstimator::ClippedSurrogate => None,
    };
    let mut extra = slots.map(|_| vec![0f32; new_lp.len() * width]);
    let mut terms = BatchTerms::default();
    for i in (0..new_lp.len()).filter(|&i| batch.targets[i] != IGNORE) {
        terms.supervised += 1;
        terms.finite &= new_lp[i].is_finite();
        let advantage = batch.advantage[i];
        let scale = batch.scale.map(|s| s[i]);
        let rehearsal = batch.champion.map(|r| (r.logprobs[i], r.beta)).filter(|(c, _)| !c.is_nan());
        if advantage.is_nan() {
            let scale = scale.unwrap_or(1.0);
            match rehearsal {
                Some((champion_lp, beta)) => {
                    let term = model::kl::champion_term(new_lp[i], champion_lp, beta);
                    weights[i] = scale * term.weight as f32;
                    terms.loss += scale * term.loss as f32;
                    terms.unscaled_loss += term.loss as f32;
                    terms.champion_kl_sum += term.loss;
                    terms.rehearsal_tokens += 1;
                }
                None => {
                    weights[i] = scale;
                    terms.loss -= scale * new_lp[i];
                    terms.unscaled_loss -= new_lp[i];
                    terms.imitation_tokens += 1;
                }
            }
            continue;
        }
        assert!(rehearsal.is_none(), "position {i} has an advantage and a champion log-probability; a rehearsal token is an imitation token");
        let loss_before = terms.loss;
        let ref_lp = batch.ref_lp.map(|r| r[i]);
        let is_weight = batch.is_weight.map_or(1.0, |w| w[i]);
        let kl = ref_lp.filter(|_| spec.kl_beta > 0.0);
        let row = i * width..(i + 1) * width;
        // The policy term's log-probabilities: renormalised over the position's support when it has one.
        let support = batch.support.and_then(|s| s.at(i).map(|ids| (ids, s.logprobs[i])));
        let norm = support.map(|(ids, _)| {
            let slots = &slots.expect("checked above")[row.start..row.start + ids.len()];
            model::head_ce::renormalise_over_support(new_lp[i], slots, ids).expect("a support holds at least the sampled token")
        });
        let (old, new) = match (&norm, support) {
            (Some(norm), Some((_, mu))) => (mu, norm.label as f32),
            _ => (batch.old_lp[i], new_lp[i]),
        };
        // The KL term is the clipped path's with no advantage, on the whole row: the same k3 under either estimator. A
        // clipped position without a support takes it in its own term, as it always did.
        let separate_kl = centring.is_some() || norm.is_some();
        let kl_term = separate_kl.then(|| token_term_weighted(batch.old_lp[i], new_lp[i], 0.0, spec.band, kl, spec.kl_beta, 1.0));
        // The policy term's CE weights over the policy's own log-probabilities: at the label, and at the slots.
        let mut slot_weights = vec![0f64; width];
        let label_weight = match centring {
            Some((band, top)) => {
                let (sampler, trainer) = centring_rows(i, top, support, norm.as_ref(), batch.old_lp[i], slots.map(|s| &s[row.clone()]));
                let mut coefs = vec![0f32; sampler.len()];
                let term = centred_term(old, new, advantage * is_weight, band, &sampler, &trainer, &mut coefs);
                terms.finite &= trainer.iter().zip(&sampler).all(|(t, s)| s.is_nan() || t.is_finite());
                slot_weights[..coefs.len()].iter_mut().zip(&coefs).for_each(|(w, c)| *w = f64::from(*c));
                terms.loss += term.loss;
                terms.centred_masked += usize::from(term.masked);
                terms.centred_tail += usize::from(term.tail);
                terms.sampler_mass_sum += f64::from(term.sampler_mass);
                f64::from(term.weight)
            }
            None => {
                let (kl, kl_beta) = if separate_kl { (None, 0.0) } else { (kl, spec.kl_beta) };
                let term = token_term_weighted(old, new, advantage, spec.band, kl, kl_beta, is_weight);
                terms.loss += term.loss;
                terms.clipped += usize::from(term.clipped);
                terms.clipped_high += usize::from(term.clipped && advantage > 0.0);
                terms.dual_clipped += usize::from(term.dual_clipped);
                terms.clipped_low += usize::from(term.clipped && advantage < 0.0);
                f64::from(term.weight)
            }
        };
        terms.loss += kl_term.map_or(0.0, |t| t.loss);
        weights[i] = match kl_term {
            Some(t) => (label_weight + f64::from(t.weight)) as f32,
            None => label_weight as f32,
        };
        if let Some(extra) = extra.as_mut() {
            let coefs = match &norm {
                // `-log pi_S(x) = -log p(x) + log Z`: the label's and the slots' weights become the label weight and
                // the slot coefficients of one backward of the whole-row cross-entropy.
                Some(norm) => model::head_ce::support_coefficients(norm, label_weight, &slot_weights[..norm.pi.len()]),
                None => slot_weights.iter().map(|&w| w as f32).collect(),
            };
            extra[row.start..row.start + coefs.len()].copy_from_slice(&coefs);
        }
        terms.unscaled_loss += terms.loss - loss_before;
        if let Some(scale) = scale {
            weights[i] *= scale;
            terms.loss = loss_before + scale * (terms.loss - loss_before);
            if let Some(extra) = extra.as_mut() {
                extra[row].iter_mut().for_each(|c| *c *= scale);
            }
        }
        terms.policy_tokens += 1;
        terms.signed_tokens += usize::from(advantage != 0.0);
        terms.weight_masked += usize::from(is_weight == 0.0);
        terms.weight_truncated += usize::from(is_weight > 0.0 && is_weight < 1.0);
        terms.weight_sum += f64::from(is_weight);
        terms.nll_sum -= f64::from(new);
        let ratio = (new - old).exp();
        if let Some(r) = ref_lp {
            // The behaviour policy drew this token, so k3 is weighted by the ratio: `E_old[ratio * k3] = KL(pi || ref)`.
            // Unweighted, a token the policy has pushed down reads `ref / pi` (1e7 for a token moved 16 nats) where
            // its share of the divergence is at most one.
            terms.kl_sum += (new_lp[i] - batch.old_lp[i]).exp() * k3_kl(r, new_lp[i]);
            terms.kl_tokens += 1;
        }
        terms.ratio_sum += f64::from(ratio);
        terms.ratio_min = terms.ratio_min.min(ratio);
        terms.ratio_max = terms.ratio_max.max(ratio);
        terms.max_ratio_dev = terms.max_ratio_dev.max((ratio - 1.0).abs());
    }
    terms.finite &= terms.loss.is_finite() && weights.iter().chain(extra.iter().flatten()).all(|w| w.is_finite());
    (TokenWeights { label: weights, extra }, terms)
}

/// The sampler's and the trainer's log-probabilities the score-centred term of position `i` centres over: its top-K
/// against the whole row; over its support, the support's ids with the trainer's figures renormalised over it and the
/// sampler's top-K figures renormalised by the support's mass, `log mu_S(v) = log mu(v) - (log mu(a) - log mu_S(a))`
/// for a listed id inside the support (NaN for one the top-K does not list: part of the support's tail; TRL drops a
/// listed id outside the support, whose `q` is 0 there).
fn centring_rows(i: usize, top: SamplerTop<'_>, support: Option<(&[u32], f32)>, norm: Option<&model::head_ce::SupportNorm>, whole_old: f32, slots: Option<&[f32]>) -> (Vec<f32>, Vec<f32>) {
    let listed = (&top.ids[i * top.k..(i + 1) * top.k], &top.logprobs[i * top.k..(i + 1) * top.k]);
    let slots = slots.expect("the score-centred estimator reads the trainer at its slots");
    match (support, norm) {
        (Some((ids, mu)), Some(norm)) => {
            let log_mass = f64::from(whole_old) - f64::from(mu);
            let sampler = ids.iter().map(|&id| if id == IGNORE { f32::NAN } else { listed.0.iter().position(|&t| t == id).map_or(f32::NAN, |j| (f64::from(listed.1[j]) - log_mass) as f32) }).collect();
            let trainer = ids.iter().enumerate().map(|(j, &id)| if id == IGNORE { 0.0 } else { (f64::from(slots[j]) - norm.log_z) as f32 }).collect();
            (sampler, trainer)
        }
        _ => (listed.1.to_vec(), slots[..top.k].to_vec()),
    }
}

/// Install the batch's [`slot_ids`] (the supports, the sampler's top-K) as the model's extra targets, so the forward
/// reads the trainer's log-probability at them; nothing for a batch that takes none. Call after `set_batch`, before
/// the forward.
///
/// # Errors
/// The score-centred estimator without the batch's top-K, or the model refuses the ids (an id past its vocabulary,
/// extra targets not enabled or of another width).
pub fn install_sampler_ids<M: Model>(model: &M, batch: &PgBatch<'_>, spec: &PgSpec) -> Result<(), String> {
    if spec.estimator.needs_sampler_top() && batch.top.is_none() {
        return Err("the score-centred estimator needs the batch's sampler top-K".to_string());
    }
    match slot_ids(batch, spec) {
        Some(ids) => training::objectives(model).set_sparse_target_ids(&ids),
        None => Ok(()),
    }
}

/// Backward the objective of the batch just forwarded. `denominator` replaces the batch's own supervised-token count
/// as the divisor of loss and gradient ([`training::TokenObjectives::set_loss_denominator`]); `None` keeps the
/// per-batch mean. A batch with a non-finite log-probability, weight or loss is not differentiated (`finite` is
/// `false`) and leaves the gradients as they were.
pub fn backward_weighted<M: Model>(model: &M, batch: &PgBatch<'_>, spec: &PgSpec, denominator: Option<f32>) -> BatchTerms {
    backward_weighted_lp(model, batch, spec, denominator).0
}

/// [`backward_weighted`], also returning the forward's per-position log-probabilities it differentiated (the numerics
/// gate reads them against the behaviour log-probabilities without a second readback).
pub fn backward_weighted_lp<M: Model>(model: &M, batch: &PgBatch<'_>, spec: &PgSpec, denominator: Option<f32>) -> (BatchTerms, Vec<f32>) {
    let (terms, new_lp) = install_weights(model, batch, spec, denominator);
    if terms.finite {
        model.backward();
    }
    (terms, new_lp)
}

/// Everything [`backward_weighted_lp`] does before its backward: the denominator set, the forward's log-probabilities
/// read, the weights computed and (when finite) installed. A finite-difference gate calls it as its loss, so the
/// objective it checks is the one a run differentiates; [`BatchTerms::normalised_loss`] is the scalar the installed
/// weights are the gradient of.
pub fn install_weights<M: Model>(model: &M, batch: &PgBatch<'_>, spec: &PgSpec, denominator: Option<f32>) -> (BatchTerms, Vec<f32>) {
    let objectives = training::objectives(model);
    if let Some(d) = denominator {
        objectives.set_loss_denominator(d);
    }
    let new_lp = objectives.batch_token_logprobs();
    let new_slots = (slot_width(batch, spec) > 0).then(|| objectives.batch_sparse_target_logprobs().expect("prepare enabled the model's extra targets for the batch's slots"));
    let (weights, terms) = weigh(&new_lp, new_slots.as_deref(), batch, spec);
    if terms.finite {
        objectives.set_loss_weights(&weights.label);
        if let Some(extra) = &weights.extra {
            objectives.set_sparse_target_weights(extra).expect("the coefficients are one per sampler id and finite");
        }
    }
    (terms, new_lp)
}

/// The adapter tensors a fresh adapter starts at zero (LoRA's `B`): zeroed, the adapter is an exact no-op.
fn zero_started_names<M: Model>(model: &M) -> Vec<String> {
    model.param_names().into_iter().filter(|n| adapter::device::init_of(n) == Some(adapter::ParamInit::Zeros)).collect()
}

/// Whether the model carries adapters and every tensor they start at zero is still zero, so that the policy is the frozen base.
pub fn adapters_are_zero<M: Model>(model: &M) -> bool {
    let names = zero_started_names(model);
    !names.is_empty() && names.iter().all(|n| model.read_weight(n).iter().all(|&w| w == 0.0))
}

/// Run `read` with every adapter disabled (the tensors it starts at zero zeroed, which makes the adapter an exact no-op) and
/// restore the adapters before returning; `None` for a model without adapters. The reference policy "the base".
pub fn with_adapters_disabled<M: Model, R>(model: &M, read: impl FnOnce() -> R) -> Option<R> {
    let names = zero_started_names(model);
    if names.is_empty() {
        return None;
    }
    let saved: Vec<Vec<f32>> = names.iter().map(|n| model.read_weight(n)).collect();
    for (n, w) in names.iter().zip(&saved) {
        model.write_weight(n, &vec![0.0; w.len()]);
    }
    let out = read();
    for (n, w) in names.iter().zip(&saved) {
        model.write_weight(n, w);
    }
    model.poll_wait();
    Some(out)
}

/// Whether the model has adapter tensors at all: a run over a model without them trains the base's own weights, and no
/// earlier policy of it can be read back once a step has moved them.
pub fn has_adapters<M: Model>(model: &M) -> bool {
    model.param_names().iter().any(|n| adapter::device::init_of(n).is_some())
}

/// Whether the model carries adapters that [`with_adapters_disabled`] can switch off.
pub fn adapters_can_be_disabled<M: Model>(model: &M) -> bool {
    !zero_started_names(model).is_empty()
}

/// The policy a run starts from, which the behaviour proxy, the reference and the teacher are measured under when they
/// name it, for as long as the run lasts.
pub enum StartPolicy {
    /// A fresh adapter: the policy is the base, exactly the adapters switched off.
    Base,
    /// A continued adapter: a frozen copy of its tensors, put back into the model while scoring once it has moved.
    Frozen(AdapterState),
}

impl StartPolicy {
    /// The policy `model` starts from now.
    pub fn of<M: Model>(model: &M) -> StartPolicy {
        if adapters_are_zero(model) {
            StartPolicy::Base
        } else {
            StartPolicy::Frozen(AdapterState::capture(model))
        }
    }
}

/// Every adapter tensor of a model as it was when captured: the policy a run started from, kept as a frozen copy so
/// that it can be scored after the live adapter has moved on.
pub struct AdapterState {
    tensors: Vec<(String, Vec<f32>)>,
}

impl AdapterState {
    pub fn capture<M: Model>(model: &M) -> AdapterState {
        let names = model.param_names().into_iter().filter(|n| adapter::device::init_of(n).is_some());
        AdapterState { tensors: names.map(|n| { let w = model.read_weight(&n); (n, w) }).collect() }
    }

    /// Whether the model had no adapter tensors to capture.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Host bytes the copy holds.
    pub fn bytes(&self) -> usize {
        self.tensors.iter().map(|(_, w)| 4 * w.len()).sum()
    }

    /// Run `read` with this state in the model's adapters, then put the adapters back as they were.
    pub fn with_applied<M: Model, R>(&self, model: &M, read: impl FnOnce() -> R) -> R {
        let live = AdapterState::capture(model);
        for (n, w) in &self.tensors {
            model.write_weight(n, w);
        }
        let out = read();
        for (n, w) in &live.tensors {
            model.write_weight(n, w);
        }
        model.poll_wait();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEC: PgSpec = PgSpec::clipped(ClipBand::new(0.2, 0.2), 0.0);

    fn batch<'a>(targets: &'a [u32], old: &'a [f32], advantage: &'a [f32]) -> PgBatch<'a> {
        PgBatch { targets, old_lp: old, ref_lp: None, advantage, is_weight: None, top: None, support: None, scale: None, champion: None }
    }

    fn weigh_clipped(new_lp: &[f32], batch: &PgBatch<'_>, spec: &PgSpec) -> (Vec<f32>, BatchTerms) {
        let (w, t) = weigh(new_lp, None, batch, spec);
        (w.label, t)
    }

    /// A rehearsal token (an imitation position that carries the champion's log-probability) is trained by the
    /// KL-to-champion term of `model::kl` at the batch's beta instead of cross-entropy, under the same per-sequence
    /// scale as any position; a token the policy already gives what the champion gives weighs nothing.
    #[test]
    fn a_rehearsal_token_is_trained_by_the_kl_to_champion_term() {
        let (targets, new) = ([3, 4, 5, IGNORE], [-0.7f32, -2.0, -0.3, -1.0]);
        let (old, advantage, scale) = ([0.0; 4], [f32::NAN; 4], [0.5f32; 4]);
        let champion = [f32::NAN, -0.5, -0.3, -0.2];
        let b = PgBatch { champion: Some(Rehearsal { logprobs: &champion, beta: 0.4 }), scale: Some(&scale), ..batch(&targets, &old, &advantage) };
        let (w, t) = weigh_clipped(&new, &b, &SPEC);
        let below = model::kl::champion_term(-2.0, -0.5, 0.4);
        assert!(below.weight > 0.0);
        assert_eq!(w[0], 0.5, "plain imitation");
        assert!((w[1] - 0.5 * below.weight as f32).abs() < 1e-7, "{w:?}");
        assert_eq!((w[2], w[3]), (0.0, 0.0), "agreement weighs nothing; an unsupervised position nothing either");
        assert!((t.loss - 0.5 * (0.7 + below.loss as f32)).abs() < 1e-6, "{t:?}");
        assert!((t.unscaled_loss - (0.7 + below.loss as f32)).abs() < 1e-6, "{t:?}");
        assert_eq!((t.imitation_tokens, t.rehearsal_tokens, t.supervised), (1, 2, 3), "{t:?}");
        assert!((t.champion_kl_sum - below.loss).abs() < 1e-9, "{t:?}");
    }

    /// An imitation token weighs 1 and costs its cross-entropy, whatever its old log-probability.
    #[test]
    fn a_token_without_an_advantage_is_plain_cross_entropy() {
        let (w, t) = weigh_clipped(&[-0.7, -1.2], &batch(&[3, IGNORE], &[0.0, 0.0], &[f32::NAN, f32::NAN]), &SPEC);
        assert_eq!(w, [1.0, 0.0]);
        assert!((t.loss - 0.7).abs() < 1e-6 && t.imitation_tokens == 1 && t.policy_tokens == 0 && t.supervised == 1, "{t:?}");
    }

    /// The statistics count clipping only where an advantage was clipped.
    #[test]
    fn clip_fraction_counts_signed_tokens_outside_the_band_on_their_side() {
        let (new, old) = ([1.5f32.ln(), 1.5f32.ln(), 0.0, 0.0], [0.0; 4]);
        // Positive advantage past the upper edge: clipped. Negative advantage there: not. Zero advantage: unsigned.
        let (w, t) = weigh_clipped(&new, &batch(&[1, 1, 1, 1], &old, &[1.0, -1.0, 0.0, 1.0]), &SPEC);
        assert_eq!((t.signed_tokens, t.clipped), (3, 1), "{t:?}");
        assert_eq!(w[0], 0.0);
        assert!((w[1] + 1.5).abs() < 1e-5);
        assert!((t.ratio_max - 1.5).abs() < 1e-5 && (t.ratio_min - 1.0).abs() < 1e-6, "{t:?}");
    }

    /// The tokens of a step were drawn by the behaviour policy, not by the policy being trained, so the k3 estimator is
    /// weighted by the importance ratio: `E_old[(pi/old) k3] = KL(pi || ref)`, whatever the policy has become. Here a
    /// token the behaviour drew with probability 0.099 has been pushed down 17.5 nats (a ratio of 2.8e-8, the shape of
    /// a policy-gradient run whose smallest token ratio reads 1e-8); the unweighted mean of k3 would read 3.6e6, the
    /// divergence is 0.104.
    #[test]
    fn the_reported_kl_estimates_the_policys_divergence_from_its_reference_off_policy_too() {
        // 1000 positions drawn from the behaviour policy (700, 200, 99 and 1 of the four tokens); the reference is it.
        let old = [0.7f64, 0.2, 0.099, 0.001];
        let mut new = [0.7f64, 0.2, 0.099 * (-17.5f64).exp(), 0.001];
        let total: f64 = new.iter().sum();
        new.iter_mut().for_each(|p| *p /= total);
        let kl_exact: f64 = new.iter().zip(&old).map(|(p, r)| p * (p / r).ln()).sum();
        let counts = [700usize, 200, 99, 1];
        let token: Vec<usize> = counts.iter().enumerate().flat_map(|(t, &n)| std::iter::repeat_n(t, n)).collect();
        let lp = |dist: &[f64; 4]| token.iter().map(|&t| dist[t].ln() as f32).collect::<Vec<f32>>();
        let (old_lp, new_lp) = (lp(&old), lp(&new));
        let targets = vec![1u32; token.len()];
        let advantage = vec![0.0f32; token.len()];
        let b = PgBatch { targets: &targets, old_lp: &old_lp, ref_lp: Some(&old_lp), advantage: &advantage, is_weight: None, top: None, support: None, scale: None, champion: None };
        let (_, t) = weigh_clipped(&new_lp, &b, &SPEC);
        let reported = f64::from(t.kl_sum) / t.kl_tokens as f64;
        assert!((reported - kl_exact).abs() < 1e-3 * kl_exact, "reported {reported}, KL(pi || ref) {kl_exact}");
        assert!(t.ratio_min < 3e-8, "the fixture moved a drawn token by 17.5 nats: {t:?}");
        // On-policy (nothing moved) the weight is one and the estimate is the plain k3, zero against itself.
        let (_, t) = weigh_clipped(&old_lp, &b, &SPEC);
        assert_eq!(t.kl_sum, 0.0);
    }

    /// One token's loss written from the definition in f64, independently of `token_term`: the negated clipped
    /// surrogate scaled by the importance weight, plus `kl_beta` times the ratio-weighted k3 against the reference.
    fn oracle(new: f64, old: f64, advantage: f64, band: ClipBand, ref_lp: Option<f64>, kl_beta: f64, is_weight: f64) -> f64 {
        let r = (new - old).exp();
        let mut loss = 0.0;
        if advantage != 0.0 {
            loss -= is_weight * (r * advantage).min(r.clamp(1.0 - f64::from(band.low), 1.0 + f64::from(band.high)) * advantage);
        }
        if let Some(reference) = ref_lp {
            let u = reference - new;
            loss += kl_beta * r * (u.exp() - u - 1.0);
        }
        loss
    }

    /// L1 of every policy-gradient regime: each token's weight is minus the derivative of its loss in its own
    /// log-probability (the cross-entropy's sign), checked against central differences of the f64 oracle, inside the
    /// clip band, past either edge on the side the advantage pushes toward (where it is exactly zero) and on the
    /// other side (where it is not), with and without the KL term and an importance weight, for an asymmetric band;
    /// and the batch's normalised loss divides by what the regime's aggregation says.
    #[test]
    fn every_tokens_weight_is_minus_the_derivative_of_its_loss_inside_and_past_the_clip() {
        let band = ClipBand::new(0.2, 0.28);
        // (log ratio, advantage, importance weight): inside, past the upper edge with A > 0 (clipped) and A < 0
        // (not), under the lower edge with A < 0 (clipped) and A > 0 (not), and a zero advantage (KL only).
        let tokens = [(0.05f64, 1.3f64, 1.0f64), (0.5, 0.7, 1.0), (0.5, -0.7, 0.6), (-0.6, -1.1, 1.0), (-0.6, 0.9, 1.0), (0.1, 0.0, 1.0), (-0.1, -0.4, 0.0)];
        for kl_beta in [0.0f32, 0.3] {
            let spec = PgSpec::clipped(band, kl_beta);
            let new_lp: Vec<f32> = (0..tokens.len()).map(|i| -0.9 - 0.2 * i as f32).collect();
            let old_lp: Vec<f32> = tokens.iter().zip(&new_lp).map(|(&(lr, _, _), &n)| (f64::from(n) - lr) as f32).collect();
            let ref_lp: Vec<f32> = new_lp.iter().map(|n| n - 0.3).collect();
            let advantage: Vec<f32> = tokens.iter().map(|&(_, a, _)| a as f32).collect();
            let is_weight: Vec<f32> = tokens.iter().map(|&(_, _, w)| w as f32).collect();
            let targets = vec![1u32; tokens.len()];
            let b = PgBatch { targets: &targets, old_lp: &old_lp, ref_lp: Some(&ref_lp), advantage: &advantage, is_weight: Some(&is_weight), top: None, support: None, scale: None, champion: None };
            let (weights, terms) = weigh_clipped(&new_lp, &b, &spec);
            let mut total = 0.0f64;
            for i in 0..tokens.len() {
                let at = |x: f64| oracle(x, f64::from(old_lp[i]), f64::from(advantage[i]), band, Some(f64::from(ref_lp[i])), f64::from(kl_beta), f64::from(is_weight[i]));
                let h = 1e-6;
                let derivative = (at(f64::from(new_lp[i]) + h) - at(f64::from(new_lp[i]) - h)) / (2.0 * h);
                assert!((f64::from(weights[i]) + derivative).abs() <= 1e-5 * derivative.abs().max(1.0), "kl {kl_beta} token {i}: weight {} vs -dL/dlogp {}", weights[i], -derivative);
                total += at(f64::from(new_lp[i]));
            }
            if kl_beta == 0.0 {
                assert_eq!((weights[1], weights[3]), (0.0, 0.0), "past the edge an advantage pushes toward, a token carries no gradient");
            }
            assert!((f64::from(terms.loss) - total).abs() < 1e-5 * total.abs().max(1.0), "{} vs {total}", terms.loss);
            assert_eq!(terms.normalised_loss(Some(24.0)), terms.loss / 24.0);
            assert_eq!(terms.normalised_loss(None), terms.loss / tokens.len() as f32);
        }
    }

    #[test]
    fn a_non_finite_loss_is_reported_not_hidden() {
        let (_, t) = weigh_clipped(&[f32::NAN], &batch(&[1], &[0.0], &[1.0]), &SPEC);
        assert!(!t.finite);
    }
}
