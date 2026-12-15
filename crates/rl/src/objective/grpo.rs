// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! GRPO: group-relative, clipped-importance-ratio policy-gradient training,
//! with an optional k3 KL-to-a-frozen-reference term - and plain
//! rejection-sampling/STaR training as the SAME weight formula's degenerate
//! (single-completion) case, not a parallel implementation next to it.
//!
//! Swedish Embedded AB builds the training-regime machinery that turns a
//! verifiable-reward environment into a trained model - GRPO, rejection
//! sampling, and everything in between reduce to one gradient-checked
//! weighted cross-entropy kernel here. If your team needs RL-from-verifiable-
//! rewards on top of a from-scratch training stack, you can procure our
//! services by sending an email to info@swedishembedded.com.
//!
//! ## The reduction to a per-token weight
//!
//! See [`super::grpo_term`]: one ordinary forward reads the current policy's
//! per-token log-probabilities, the host computes each token's clipped
//! surrogate weight, [`model::training::TokenObjectives::set_loss_weights`]
//! installs them, and one ordinary backward differentiates the objective.
//!
//! ## One optimiser step
//!
//! [`Objective::micro_steps`] is one optimiser step's worth of rows. It gathers
//! `k` rows with a non-zero advantage, drawing further groups while it is short
//! (dynamic sampling, bounded by [`GrpoOptions::resample_factor`]), trains them
//! with one shared loss denominator ([`LossAgg`]), and rules through
//! [`Objective::step_verdict`] whether the step may be taken: never on zero
//! rows, never on a non-finite loss or gradient.
//!
//! ## The distribution that is trained is the one that sampled
//!
//! A sampler at temperature `T` draws from `softmax(logits / T)`.
//! [`Objective::prepare`] sets the model's logit scale to `1/T`, so the
//! trainer's log-probabilities are under that same distribution; the model's
//! own rollout then samples at temperature 1 over the already scaled logits.
//! The behaviour log-probability of every row is recomputed by the training
//! forward when the row is packed, so a different kernel or device in the
//! sampler never enters the ratio; the sampler's own value is kept only to log
//! how far it was from the trainer's ([`GrpoStats::max_sampler_gap`]).

use data::rng::Rng;
use std::sync::Arc;

use model::rollout::{Completion, ModelRollout, Rollout, RolloutParams, StopReason};
use model::routing::{RoutingRecord, RoutingReplay};
use model::training::{self, Capability, Unsupported};
use model::{Batch, Model, ModelConfig, Objective, StepVerdict, IGNORE};

pub use super::advantage::{group_advantages_with, AdvantageNorm};
pub use super::grpo_stats::{BehaviourRefusal, CycleLog, GrpoStats, NonFiniteSteps, RowRefusal, MAX_CONSECUTIVE_NONFINITE};
pub use super::grpo_term::{k3_kl, near_clip_boundary, token_term, token_term_banded, ClipBand, TokenTerm, MAX_LOG_RATIO};
use super::numerics::NumericsAccumulator;
use super::pg_batch::{backward_weighted, with_adapters_disabled, PgBatch};
use super::pg_loss::{GuardVerdict, PgLoss, StepGuard};
use crate::env::{Environment, Task, Verifier};

/// How a row's per-token loss terms are normalised.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LossAgg {
    /// Each row's terms are divided by that row's own supervised-token count
    /// (the legacy behaviour): a token in a long completion weighs less than
    /// one in a short completion, so length is rewarded or punished by the
    /// normalisation alone.
    SeqMean,
    /// Every token of the optimiser step is divided by the step's mean
    /// supervised-token count per micro-step: all tokens weigh the same
    /// whatever the length of the row they sit in.
    #[default]
    TokenSum,
    /// Every row's terms are summed and divided by the same constant, `n`
    /// tokens (Dr. GRPO: the generation budget), then averaged over the step's
    /// rows. No count of the step's own tokens enters, so neither a row's
    /// length nor the other rows of its step rescale a token's gradient.
    ConstantLength(u32),
}

impl LossAgg {
    /// The aggregation's name on the wire and the CLI: `seq-mean`, `token-sum` or `constant-length` (whose constant
    /// is its own setting; [`std::fmt::Display`] writes it as `constant-length:N`).
    pub fn name(self) -> &'static str {
        match self {
            LossAgg::SeqMean => "seq-mean",
            LossAgg::TokenSum => "token-sum",
            LossAgg::ConstantLength(_) => "constant-length",
        }
    }

    /// The divisor of one micro-batch of `rows` rows holding `supervised` tokens of a step of `micro_batches`
    /// micro-batches that hold `step_supervised` tokens in all; the loop then divides the step's accumulated gradient
    /// by `micro_batches`. `None`: each row by its own count (`SeqMean`, a batch of one row).
    pub fn denominator(self, rows: usize, step_supervised: usize, micro_batches: usize) -> Option<f32> {
        match self {
            LossAgg::SeqMean => None,
            LossAgg::TokenSum if step_supervised > 0 => Some(step_supervised as f32 / micro_batches.max(1) as f32),
            LossAgg::TokenSum => None,
            LossAgg::ConstantLength(n) => Some(rows.max(1) as f32 * n as f32),
        }
    }

    /// The aggregation a run names over the configuration's own (`current`, a named algorithm's or the default), where
    /// the aggregation and its constant are two settings, as on the served action and the CLI: `named` is
    /// [`Self::name`]'s form (or [`std::fmt::Display`]'s), `length` the constant of `constant-length`, `fallback_length`
    /// what an unnamed constant is (the run's longest row). A configuration that is already a constant length (Dr.
    /// GRPO) takes the constant alone. `names` are the surface's own names for the aggregation, its constant and the
    /// fallback, which the refusals use.
    ///
    /// # Errors
    /// A constant without `constant-length`, `constant-length` with no constant to divide by, or an unknown name.
    pub fn resolve(named: Option<&str>, length: Option<u32>, fallback_length: Option<u32>, current: LossAgg, names: (&str, &str, &str)) -> Result<LossAgg, String> {
        let (agg, constant, fallback) = names;
        match (named, length) {
            (Some("constant-length"), length) => length.or(fallback_length).map(LossAgg::ConstantLength).ok_or_else(|| format!("{agg} constant-length divides by a constant; give {constant} N or {fallback} N")),
            (None, Some(n)) if matches!(current, LossAgg::ConstantLength(_)) => Ok(LossAgg::ConstantLength(n)),
            (_, Some(_)) => Err(format!("{constant} is the constant of {agg} constant-length; name that aggregation")),
            (Some(v), None) => v.parse().map_err(|e| format!("{agg}: {e}")),
            (None, None) => Ok(current),
        }
    }

    /// Refuse an aggregation that has no meaning: a constant length of zero.
    pub fn validate(self) -> Result<(), String> {
        match self {
            LossAgg::ConstantLength(0) => Err("loss_agg constant-length needs a length of at least one token".to_string()),
            _ => Ok(()),
        }
    }
}

impl std::fmt::Display for LossAgg {
    /// The form [`std::str::FromStr`] reads.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LossAgg::ConstantLength(n) => write!(f, "constant-length:{n}"),
            other => f.write_str(other.name()),
        }
    }
}

impl std::str::FromStr for LossAgg {
    type Err = String;
    /// `seq-mean`, `token-sum` or `constant-length:N` (a positive token count).
    fn from_str(s: &str) -> Result<LossAgg, String> {
        match s.split_once(':') {
            None if s == "seq-mean" => Ok(LossAgg::SeqMean),
            None if s == "token-sum" => Ok(LossAgg::TokenSum),
            Some(("constant-length", n)) => match n.parse::<u32>() {
                Ok(n) if n > 0 => Ok(LossAgg::ConstantLength(n)),
                _ => Err(format!("constant-length:{n}: the length is a positive whole number of tokens")),
            },
            _ => Err(format!("{s:?} is not a loss aggregation (seq-mean, token-sum or constant-length:N)")),
        }
    }
}

/// Which distribution the importance ratio is taken in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RatioBasis {
    /// The trained distribution is the sampled one: the model's logit scale is
    /// `1/T` and the behaviour log-probabilities are recomputed by the
    /// training forward.
    #[default]
    Trainer,
    /// The legacy basis, for ablations only: the trainer scores the untempered
    /// softmax while the sampler drew at temperature `T`, and the behaviour
    /// log-probability is the sampler's own. At `T != 1` every on-policy ratio
    /// starts away from 1 (see [`GrpoStats::max_onpolicy_ratio_dev`]), and a confident
    /// token with a positive advantage starts clipped.
    Sampler,
}

/// The knobs of online sampling beyond the loss. [`Default`] is the recommended configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrpoOptions {
    /// Dynamic sampling: a step may draw up to this many times the groups it
    /// nominally needs (`ceil(grad_accum / group_size)`) while it holds fewer
    /// than `grad_accum` non-zero-advantage rows.
    pub resample_factor: usize,
    /// A queued row whose behaviour policy is more than this many optimiser
    /// steps older than the current policy is refused instead of trained.
    pub staleness_bound: u32,
    /// The distribution of the importance ratio; leave at [`RatioBasis::Trainer`].
    pub ratio_basis: RatioBasis,
    /// Train every row whose completion carries the routing its rollout recorded
    /// ([`model::rollout::Completion::routing`]) with that routing forced in each MoE call, and score its behaviour
    /// log-probabilities the same way, so a near-tie the engine and the trainer break differently no longer moves the
    /// ratio. A model that cannot replay is refused by name when the run is prepared; a row without a record routes
    /// itself ([`GrpoStats::rows_routing_replayed`] counts the ones that did not).
    pub routing_replay: bool,
}

impl Default for GrpoOptions {
    fn default() -> GrpoOptions {
        GrpoOptions { resample_factor: 3, staleness_bound: 1, ratio_basis: RatioBasis::Trainer, routing_replay: false }
    }
}

/// GRPO's (and RFT/STaR's) hyperparameters. `seq_len` is the packed row's
/// length - MUST match the `t` the model was constructed with; `b` is `1`
/// (rollouts go through [`Model::logits_all`], a single-sequence oracle).
/// Drive a whole group's worth of rows through ONE optimiser step by setting
/// [`model::FitOpts::grad_accum`] to the number of rows a step should hold.
#[derive(Clone, Copy, Debug)]
pub struct GrpoConfig {
    /// Completions sampled per prompt. `1` selects the RFT/STaR degenerate
    /// path; `>= 2` is ordinary GRPO.
    pub group_size: usize,
    /// The policy-gradient loss, the one the recorded-rollout objective trains too: the clip band
    /// `clip(r, 1 - eps, 1 + eps_high)` with its optional dual clip, the k3 KL term, the aggregation, the advantages
    /// and the step guards ([`PgLoss::ONLINE`] is the recommended one; the legacy behaviour is `advantage_norm:
    /// ZScore`, `loss_agg: SeqMean` and `clip_eps_high` equal to `clip_eps`).
    pub loss: PgLoss,
    /// Packed row length (`t`): prompt length + completion, at least.
    pub seq_len: usize,
    /// Sampling policy + stopping conditions for every rollout. A sampler that
    /// truncates or reshapes the distribution (top-k, top-p, min-p, penalties, a
    /// thinking budget) is refused on the trainer's ratio basis
    /// ([`GrpoConfig::validate`]); the legacy [`RatioBasis::Sampler`] trains on the
    /// sampler's own likelihood and counts such rows
    /// ([`GrpoStats::truncated_sampling_rows`]).
    pub rollout: RolloutParams,
    /// `group_size == 1` (RFT/STaR) only: how many completions to sample per
    /// prompt before giving up on a verified-correct one.
    pub max_attempts: usize,
    /// See [`GrpoOptions`].
    pub options: GrpoOptions,
}

impl model::training_plan::PlanCheck for GrpoConfig {
    fn plan_name(&self) -> &'static str {
        "grpo"
    }

    fn check(&self, opts: &model::FitOpts) -> Result<(), String> {
        self.validate().map_err(|refusal| refusal.to_string())?;
        if self.seq_len != opts.block_size as usize {
            return Err(format!("rows are packed at seq_len {} but the model is built for the block size {}", self.seq_len, opts.block_size));
        }
        Ok(())
    }
}

impl GrpoConfig {
    /// Refuse a configuration whose importance ratio would not be taken against the
    /// distribution the tokens were sampled from. On the trainer's basis the behaviour
    /// likelihood is the tempered softmax, so any sampler that truncates or reshapes it
    /// (top-k, top-p, min-p, repetition or presence/frequency penalties, DRY, no-repeat,
    /// a thinking budget) would make `pi_new / pi_old` a ratio against a distribution that
    /// never produced the samples. Exact truncated likelihoods are not implemented, so it is
    /// refused rather than approximated.
    pub fn validate(&self) -> Result<(), BehaviourRefusal> {
        let sample = self.rollout.sample;
        if self.group_size < 1 {
            return Err(BehaviourRefusal::InvalidCount { field: "group_size", got: self.group_size, least: 1 });
        }
        self.loss.validate().map_err(|refusal| match refusal.field {
            "loss_agg" => BehaviourRefusal::InvalidCount { field: "loss_agg constant-length", got: 0, least: 1 },
            field => BehaviourRefusal::InvalidNumeric { field, value: refusal.value, why: refusal.why },
        })?;
        if self.loss.estimator != super::pg_loss::Estimator::ClippedSurrogate {
            // The in-process rollout records the sampled token's log-probability, not the sampler's top-K.
            return Err(BehaviourRefusal::InvalidNumeric { field: "estimator", value: 0.0, why: format!("estimator {:?} needs the sampler's top-K per token, which online GRPO's rollouts do not record; train it on recorded rollouts (policy_gradient) or use estimator \"clipped\"", self.loss.estimator.name()) });
        }
        if !(sample.temp.is_finite() && sample.temp >= 0.0) {
            return Err(BehaviourRefusal::InvalidNumeric { field: "temp", value: sample.temp, why: format!("temp must be finite and not negative, got {}", sample.temp) });
        }
        if sample.is_greedy() || self.options.ratio_basis != RatioBasis::Trainer {
            return Ok(());
        }
        let mut shaped = Vec::new();
        if sample.top_k > 0 {
            shaped.push(format!("top_k {}", sample.top_k));
        }
        if sample.top_p > 0.0 && sample.top_p < 1.0 {
            shaped.push(format!("top_p {}", sample.top_p));
        }
        if sample.min_p > 0.0 {
            shaped.push(format!("min_p {}", sample.min_p));
        }
        if sample.has_processors() {
            shaped.push("logit penalties or a no-repeat filter".to_string());
        }
        if sample.thinking.is_some() {
            shaped.push("a thinking budget".to_string());
        }
        if shaped.is_empty() {
            Ok(())
        } else {
            Err(BehaviourRefusal::ShapedSampling { what: shaped.join(", ") })
        }
    }
}

/// The frozen-reference logprob source the k3 KL term reads: `(task, sampled
/// completion) -> per-completion-token reference logprob`.
type RefLogprobFn = Box<dyn Fn(&Task, &Completion) -> Vec<f32>>;

/// One already-sampled, scored and packed training row. Saved with a run's resume state
/// ([`Objective::cursor`]) while it waits in the queue; its floats travel as their bits, so a
/// resumed run trains exactly the row the interrupted one sampled.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PackedRow {
    tokens: Vec<u32>,
    targets: Vec<u32>,
    /// Behaviour log-probabilities, recomputed by the training forward.
    #[serde(with = "f32_bits")]
    old_lp: Vec<f32>,
    /// Reference log-probabilities; meaningful only when `has_ref`.
    #[serde(with = "f32_bits")]
    ref_lp: Vec<f32>,
    has_ref: bool,
    #[serde(with = "f32_bits")]
    advantage: Vec<f32>,
    /// The completion span as verified and trained (no stop token).
    completion: Vec<u32>,
    /// Optimiser steps taken when this row's behaviour policy was current.
    version: u64,
    supervised: usize,
    /// The routing the rollout recorded for the row's tokens (position `p` of the row is position `p` of the record),
    /// kept when the run replays it ([`GrpoOptions::routing_replay`]).
    #[serde(default)]
    routing: Option<model::routing::RoutingRecord>,
}

/// A float vector as the bits of each value: exact, and NaN-safe where JSON numbers are not.
mod f32_bits {
    pub fn serialize<S: serde::Serializer>(values: &[f32], s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(values.iter().map(|v| v.to_bits()))
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<f32>, D::Error> {
        let bits: Vec<u32> = serde::Deserialize::deserialize(d)?;
        Ok(bits.into_iter().map(f32::from_bits).collect())
    }
}

/// The sampling policy copy [`Grpo::with_rollout`] installs.
struct External {
    rollout: Box<dyn model::rollout::SyncRollout>,
    sync_every: usize,
    groups: usize,
    /// The optimiser step whose policy the engine last received.
    synced_version: Option<u64>,
}

/// One drawn group, before it is queued.
struct Drawn {
    rows: Vec<PackedRow>,
    /// The verified spans, in sample order, and their rewards.
    spans: Vec<Vec<u32>>,
    rewards: Vec<f32>,
    attempts: usize,
    zero_variance: bool,
    truncated: usize,
    eos_targets: usize,
    truncated_sampling_rows: usize,
    sampler_gap: f32,
    /// Per measured row: the sampler's log-probabilities of its trained tokens, the trainer's, and the trainer's
    /// with the recorded routing replayed (where there was a record the model could replay).
    gaps: Vec<SequenceGap>,
    /// Set when the group cannot be trained on; its rows are dropped.
    refusal: Option<BehaviourRefusal>,
}

/// One row's serve-vs-train comparison ([`GrpoStats::serve_gap`]).
struct SequenceGap {
    sampler: Vec<f32>,
    trainer: Vec<f32>,
    replayed: Option<Vec<f32>>,
}

impl Drawn {
    /// A group that cannot be trained on, with the reason.
    fn refused(refusal: BehaviourRefusal) -> Drawn {
        Drawn { rows: Vec::new(), spans: Vec::new(), rewards: Vec::new(), attempts: 0, zero_variance: false, truncated: 0, eos_targets: 0, truncated_sampling_rows: 0, sampler_gap: 0.0, gaps: Vec::new(), refusal: Some(refusal) }
    }
}

/// One GRPO (or, with `cfg.group_size == 1`, RFT/STaR) training objective over
/// environment `E`'s tasks, scored by verifier `V`, for any `M: Model` that
/// provides [`training::TokenObjectives`].
pub struct Grpo<E: Environment, V: Verifier> {
    env: E,
    verifier: V,
    cfg: GrpoConfig,
    ref_logprobs: Option<RefLogprobFn>,
    pending: std::collections::VecDeque<PackedRow>,
    external: Option<External>,
    last_mean_reward: f32,
    last_kept_frac: f32,
    log: CycleLog,
    stats: GrpoStats,
    /// Optimiser steps taken so far (counted when [`Objective::step_verdict`] applies one).
    version: u64,
    verdict: Option<StepVerdict>,
    consecutive_nonfinite: u32,
    guard: StepGuard,
    /// Why the next step must abort instead of training what was sampled.
    refusal: Option<BehaviourRefusal>,
    /// The model's vocabulary, known once [`Objective::check_data`] ran: ids past it are refused.
    vocab: Option<u32>,
    /// The serve-vs-train gap of the rows sampled so far, without and with routing replay ([`GrpoStats::serve_gap`]).
    serve_gap: NumericsAccumulator,
    serve_gap_replayed: NumericsAccumulator,
}

impl<E: Environment, V: Verifier> Grpo<E, V> {
    /// The objective for `cfg`, or why `cfg` would train against a likelihood that is not the
    /// sampled one ([`GrpoConfig::validate`]).
    pub fn try_new(env: E, verifier: V, cfg: GrpoConfig) -> Result<Grpo<E, V>, BehaviourRefusal> {
        cfg.validate()?;
        Ok(Grpo {
            env,
            verifier,
            cfg,
            ref_logprobs: None,
            pending: std::collections::VecDeque::new(),
            external: None,
            last_mean_reward: 0.0,
            last_kept_frac: 0.0,
            log: CycleLog::default(),
            stats: GrpoStats::default(),
            version: 0,
            verdict: None,
            consecutive_nonfinite: 0,
            guard: StepGuard::default(),
            refusal: None,
            vocab: None,
            serve_gap: NumericsAccumulator::default(),
            serve_gap_replayed: NumericsAccumulator::default(),
        })
    }

    /// Attach the frozen-reference logprob source the k3 KL term reads. Called
    /// once per sampled completion, immediately after it is drawn. Without it
    /// the reference is the model with its adapters disabled.
    pub fn with_reference<F>(mut self, f: F) -> Grpo<E, V>
    where
        F: Fn(&Task, &Completion) -> Vec<f32> + 'static,
    {
        self.ref_logprobs = Some(Box::new(f));
        self
    }

    /// Sample through `rollout` (a serving engine holding its own copy of the
    /// policy, possibly on another device) instead of the trained model. The
    /// rollout is synced with the model's trainable tensors before the first
    /// group and then every `sync_every` groups. The trainer recomputes every
    /// sampled token's behaviour logprob on its own model when the group is
    /// packed: a different device or kernel never enters the probability ratio.
    pub fn with_rollout(mut self, rollout: Box<dyn model::rollout::SyncRollout>, sync_every: usize) -> Grpo<E, V> {
        assert!(sync_every >= 1, "Grpo: sync_every must be >= 1");
        self.external = Some(External { rollout, sync_every, groups: 0, synced_version: None });
        self
    }

    /// Attach an external [`CycleLog`] so a caller can observe what this
    /// objective sampled and trained on after it has been consumed.
    pub fn with_log(mut self, log: CycleLog) -> Grpo<E, V> {
        self.log = log;
        self
    }

    /// What the objective has done so far.
    pub fn stats(&self) -> &GrpoStats {
        &self.stats
    }

    /// The logit scale the trained distribution uses: `1/T` for a sampler at
    /// temperature `T`, `1` for greedy.
    fn logit_scale(&self) -> f32 {
        let sample = self.cfg.rollout.sample;
        if sample.is_greedy() || self.cfg.options.ratio_basis == RatioBasis::Sampler {
            1.0
        } else {
            1.0 / sample.temp
        }
    }

    fn truncating_sampler(&self) -> bool {
        let s = self.cfg.rollout.sample;
        !s.is_greedy() && (s.top_k > 0 || (s.top_p > 0.0 && s.top_p < 1.0))
    }

    /// Rollout parameters for the model's own rollout: its logits already
    /// carry the `1/T` scale, so it samples at temperature 1; a completion
    /// never exceeds the span the packed row can hold.
    fn own_params(&self, fit: usize) -> RolloutParams {
        let mut p = self.cfg.rollout;
        // The logits already carry the 1/T scale on the trainer basis.
        if !p.sample.is_greedy() && self.cfg.options.ratio_basis == RatioBasis::Trainer {
            p.sample.temp = 1.0;
        }
        p.max_new = p.max_new.min(fit);
        p
    }

    /// Draw and score one group (or one RFT attempt series) of `task`, and
    /// pack its informative rows. Reads `self` only: the loss probe uses it
    /// without touching the queue, the log or the counters.
    fn draw_group<M: Model>(&self, model: &M, task: &Task, roll: &mut dyn Rollout, own: bool, rng: &mut Rng) -> Drawn {
        let plen = task.prompt.len();
        if !(plen > 0 && plen < self.cfg.seq_len) {
            return Drawn::refused(BehaviourRefusal::PromptLength { len: plen, seq_len: self.cfg.seq_len });
        }
        if let Some(refusal) = self.out_of_vocabulary(&task.prompt) {
            return Drawn::refused(refusal);
        }
        let fit = self.cfg.seq_len - plen;
        let params = if own { self.own_params(fit) } else { self.cfg.rollout };
        let eos = self.cfg.rollout.eos;

        // Sample, cut every completion to the span the row can hold, and score that span.
        let mut kept: Vec<Completion> = Vec::new();
        let mut spans: Vec<Vec<u32>> = Vec::new();
        let mut rewards: Vec<f32> = Vec::new();
        let mut truncated = 0usize;
        let mut attempts = 0usize;
        let mut score = |c: Completion| {
            let cut = c.tokens.len() > fit;
            let c = if cut { Completion { tokens: c.tokens[..fit].to_vec(), logprobs: c.logprobs[..fit].to_vec(), stop: StopReason::MaxNew, eos_logprob: None, ..c } } else { c };
            let reward = self.verifier.verify(task, &[], &c.tokens).value;
            spans.push(c.tokens.clone());
            rewards.push(reward);
            kept.push(c);
            truncated += cut as usize;
            reward
        };
        let star = self.cfg.group_size == 1;
        if star {
            // RFT/STaR: bounded rejection sampling for one verified-correct completion.
            for _ in 0..self.cfg.max_attempts.max(1) {
                attempts += 1;
                let c = roll.sample_n(&task.prompt, 1, &params, rng).pop().expect("sample_n(1) returns exactly one completion");
                if score(c) > 0.0 {
                    break;
                }
            }
        } else {
            attempts = 1;
            for c in roll.sample_n(&task.prompt, self.cfg.group_size, &params, rng) {
                score(c);
            }
        }
        // Nothing is scored or packed from a group the model cannot take or no advantage can be computed from.
        if let Some(refusal) = self
            .out_of_vocabulary(spans.iter().flatten())
            .or_else(|| rewards.iter().copied().find(|r| !r.is_finite()).map(|value| BehaviourRefusal::NonFiniteReward { value }))
        {
            return Drawn::refused(refusal);
        }
        let advs: Vec<f32> = if star {
            let mut advs = vec![0.0; kept.len()];
            if rewards.last().is_some_and(|&r| r > 0.0) {
                *advs.last_mut().expect("one attempt was made") = 1.0;
            }
            advs
        } else {
            let rewards: Vec<f64> = rewards.iter().map(|&r| f64::from(r)).collect();
            self.cfg.loss.advantage_floor.apply(group_advantages_with(self.cfg.loss.advantage_norm, &rewards)).into_iter().map(|a| a as f32).collect()
        };
        let zero_variance = advs.iter().all(|&a| a == 0.0);

        // Pack the informative rows; the stop token is a target when it fits.
        let mut rows = Vec::new();
        let mut eos_targets = 0usize;
        let mut sampler_lps: Vec<Vec<f32>> = Vec::new();
        let mut row_completions: Vec<&Completion> = Vec::new();
        for (c, &a) in kept.iter().zip(&advs).filter(|(_, &a)| a != 0.0) {
            let stop_target = eos.filter(|_| c.stop == StopReason::Eos && c.tokens.len() < fit);
            let mut trained = c.tokens.clone();
            let mut lps = c.logprobs.clone();
            if let Some(e) = stop_target {
                trained.push(e);
                lps.push(c.eos_logprob.unwrap_or(0.0));
                eos_targets += 1;
            }
            if trained.is_empty() {
                continue;
            }
            rows.push(self.pack(&task.prompt, c, &trained, &lps, a));
            sampler_lps.push(lps);
            row_completions.push(c);
        }
        // The behaviour policy is the training forward's: record how far the sampler was from it, with the trainer
        // routing every MoE call itself and, where the completion recorded its routing, replaying that routing.
        let truncated_sampling = own && self.truncating_sampler();
        let comparable = !self.cfg.rollout.sample.is_greedy() && if own { !truncated_sampling } else { self.cfg.rollout.sample.draws_from_whole_distribution() };
        let replay_calls = training::objectives(model).routing_calls();
        let mut sampler_gap = 0.0f32;
        let mut gaps = Vec::new();
        for ((row, sampler), c) in rows.iter_mut().zip(&sampler_lps).zip(row_completions) {
            let trainer = trainer_logprobs(model, row);
            let record = match (&c.routing, &replay_calls) {
                (Some(record), Some(calls)) => match record.validate(calls, Some(c.policy_version)) {
                    Ok(()) => Some(record),
                    Err(e) => return Drawn::refused(BehaviourRefusal::RoutingRecord { why: e.to_string() }),
                },
                _ => None,
            };
            let replayed = record.map(|r| replayed_logprobs(model, row, r));
            let positions: Vec<usize> = (0..row.targets.len()).filter(|&i| row.targets[i] != IGNORE).collect();
            for (&i, &s) in positions.iter().zip(sampler) {
                if own && !truncated_sampling && !self.cfg.rollout.sample.is_greedy() {
                    sampler_gap = sampler_gap.max((trainer[i] - s).abs());
                }
            }
            if comparable && trainer.iter().chain(replayed.iter().flatten()).all(|v| v.is_finite()) {
                let pick = |lp: &[f32]| positions.iter().take(sampler.len()).map(|&i| lp[i]).collect::<Vec<f32>>();
                gaps.push(SequenceGap { sampler: sampler[..positions.len().min(sampler.len())].to_vec(), trainer: pick(&trainer), replayed: replayed.as_deref().map(pick) });
            }
            if self.cfg.options.routing_replay {
                row.routing = record.cloned();
            }
            if self.cfg.options.ratio_basis == RatioBasis::Trainer {
                row.old_lp = match (self.cfg.options.routing_replay, replayed) {
                    (true, Some(replayed)) => replayed,
                    _ => trainer,
                };
            }
        }
        let refusal = self.attach_references(model, task, &kept, &advs, &mut rows).err();
        let truncated_sampling_rows = if truncated_sampling { rows.len() } else { 0 };
        Drawn { rows, spans, rewards, attempts, zero_variance, truncated, eos_targets, truncated_sampling_rows, sampler_gap, gaps, refusal }
    }

    /// The first token id of `ids` the model has no embedding row for, once the model's vocabulary is known.
    fn out_of_vocabulary<'a>(&self, ids: impl IntoIterator<Item = &'a u32>) -> Option<BehaviourRefusal> {
        let vocab = self.vocab?;
        ids.into_iter().copied().find(|&id| id >= vocab).map(|id| BehaviourRefusal::TokenOutOfRange { id, vocab })
    }

    /// Pack one completion (`trained` = its span plus the stop token when that
    /// is a target) into a row, at the alignment [`Completion::logprobs`]
    /// uses: position `prompt.len() - 1 + i` predicts `trained[i]`.
    fn pack(&self, prompt: &[u32], c: &Completion, trained: &[u32], logprobs: &[f32], adv: f32) -> PackedRow {
        let n = self.cfg.seq_len;
        let mut row = PackedRow {
            tokens: vec![0; n],
            targets: vec![IGNORE; n],
            old_lp: vec![0.0; n],
            ref_lp: vec![0.0; n],
            has_ref: false,
            advantage: vec![0.0; n],
            completion: c.tokens.clone(),
            version: self.version,
            supervised: 0,
            routing: None,
        };
        pack_row(&mut row.tokens, &mut row.targets, &mut row.old_lp, &mut row.advantage, n, prompt, trained, logprobs, adv);
        row.supervised = row.targets.iter().filter(|&&t| t != IGNORE).count();
        row
    }

    /// Fill the rows' reference log-probabilities: from the caller's source,
    /// else from the model with its adapters disabled. A no-op when no KL is
    /// trained or logged. A source that returns fewer values than a completion
    /// has supervised tokens is refused, never padded: the one position that
    /// legitimately has no value is the stop token (a reference scores the
    /// sampled text, not the stop the trainer learns), which takes its own
    /// behaviour log-probability.
    fn attach_references<M: Model>(&self, model: &M, task: &Task, kept: &[Completion], advs: &[f32], rows: &mut [PackedRow]) -> Result<(), BehaviourRefusal> {
        let wanted = self.cfg.loss.wants_reference();
        if !wanted || rows.is_empty() {
            return Ok(());
        }
        if let Some(f) = &self.ref_logprobs {
            let completions = kept.iter().zip(advs).filter(|(_, &a)| a != 0.0).map(|(c, _)| c);
            for (row, c) in rows.iter_mut().zip(completions) {
                let lps = f(task, c);
                let positions: Vec<usize> = (0..row.targets.len()).filter(|&i| row.targets[i] != IGNORE).collect();
                let sampled = positions.len().min(c.tokens.len());
                if lps.len() < sampled || lps.len() > positions.len() {
                    return Err(BehaviourRefusal::IncompleteReference { expected: sampled, got: lps.len() });
                }
                for (j, &i) in positions.iter().enumerate() {
                    row.ref_lp[i] = lps.get(j).copied().unwrap_or(row.old_lp[i]);
                }
                row.has_ref = true;
            }
            return Ok(());
        }
        match adapter_off_logprobs(model, rows) {
            Some(all) => {
                for (row, lp) in rows.iter_mut().zip(all) {
                    row.ref_lp = lp;
                    row.has_ref = true;
                }
            }
            None => assert!(self.cfg.loss.kl_beta <= 0.0, "Grpo: kl_beta > 0.0 requires with_reference() or a model with LoRA adapters to disable"),
        }
        Ok(())
    }

    /// Sample one group from the real task stream and queue its rows.
    fn refill<M: Model>(&mut self, model: &M, rng: &mut Rng) {
        let task = self.env.tasks(rng.next_u64()).into_iter().next().expect("Grpo: Environment::tasks produced no task");
        let mut external = self.external.take();
        let drawn = match &mut external {
            Some(ext) => {
                if ext.groups % ext.sync_every == 0 {
                    let names = model.optimized_params().unwrap_or_else(|| model.param_names());
                    let trained: std::collections::HashMap<String, Vec<f32>> = names.into_iter().map(|n| (n.clone(), model.read_weight(&n))).collect();
                    ext.rollout.sync(&trained).unwrap_or_else(|e| panic!("Grpo: syncing the rollout failed: {e}"));
                    ext.synced_version = Some(self.version);
                }
                ext.groups += 1;
                // The trainer scores the behaviour likelihood itself on this basis, which is only the
                // sampled policy's while the engine holds the policy of the current step.
                let stale = ext.synced_version.filter(|&v| v != self.version);
                let declared = ext.rollout.sampling().filter(|declared| *declared != self.cfg.rollout.sample);
                let refusal = match (stale, declared) {
                    (Some(engine_version), _) if self.cfg.options.ratio_basis == RatioBasis::Trainer => Some(BehaviourRefusal::StaleEngine { engine_version, trainer_version: self.version }),
                    (_, Some(declared)) => Some(BehaviourRefusal::SamplingMismatch { declared: format!("{declared:?}"), expected: format!("{:?}", self.cfg.rollout.sample) }),
                    _ => None,
                };
                if let Some(refusal) = refusal {
                    self.refusal = Some(refusal);
                    self.external = external;
                    return;
                }
                self.draw_group(model, &task, &mut *ext.rollout, false, rng)
            }
            None => self.draw_group(model, &task, &mut ModelRollout::new(model), true, rng),
        };
        self.external = external;
        if let Some(refusal) = drawn.refusal {
            self.refusal = Some(refusal);
            return;
        }
        for s in &drawn.spans {
            self.log.push_sampled(s.clone());
        }
        for &r in &drawn.rewards {
            self.log.push_reward(r);
        }
        self.last_mean_reward = drawn.rewards.iter().sum::<f32>() / drawn.rewards.len().max(1) as f32;
        self.last_kept_frac = if drawn.zero_variance { 0.0 } else { 1.0 };
        self.stats.record_group(drawn.attempts, drawn.zero_variance, drawn.truncated, drawn.eos_targets, drawn.truncated_sampling_rows, drawn.sampler_gap);
        let band = self.cfg.loss.band();
        for g in &drawn.gaps {
            self.serve_gap.add_sequence(&g.sampler, &g.trainer, band);
            if let Some(replayed) = &g.replayed {
                self.serve_gap_replayed.add_sequence(&g.sampler, replayed, band);
            }
        }
        self.stats.serve_gap = self.serve_gap.gap_report();
        self.stats.serve_gap_replayed = self.serve_gap_replayed.gap_report();
        self.pending.extend(drawn.rows);
    }

    /// Refuse queued rows whose behaviour policy is too old.
    fn refuse_stale(&mut self) {
        let (version, bound) = (self.version, self.cfg.options.staleness_bound);
        let stats = &mut self.stats;
        self.pending.retain(|row| {
            let age = version - row.version;
            let fresh = age <= u64::from(bound);
            if !fresh {
                stats.refuse(RowRefusal::Stale { age, bound });
            }
            fresh
        });
    }

    /// Up to `k` rows for one optimiser step, drawing groups while short.
    fn gather_rows<M: Model>(&mut self, model: &M, rng: &mut Rng, k: usize) -> Vec<PackedRow> {
        self.refuse_stale();
        let nominal = k.div_ceil(self.cfg.group_size);
        let budget = nominal * self.cfg.options.resample_factor.max(1);
        let mut drawn = 0;
        while self.pending.len() < k && drawn < budget {
            self.refill(model, rng);
            drawn += 1;
        }
        self.stats.resamples += drawn.saturating_sub(nominal);
        let take = k.min(self.pending.len());
        self.pending.drain(..take).collect()
    }

    /// Train `rows` as one optimiser step of `k` slots; leaves the verdict.
    fn train_rows<M: Model>(&mut self, model: &M, rows: Vec<PackedRow>, k: usize) -> f32 {
        self.stats.record_step(rows.len(), k);
        if let Some(refusal) = self.refusal.take() {
            self.verdict = Some(StepVerdict::Abort(std::io::Error::new(std::io::ErrorKind::InvalidData, refusal)));
            return 0.0;
        }
        if rows.is_empty() {
            self.consecutive_nonfinite = 0;
            self.verdict = Some(StepVerdict::Skip("no row with a non-zero advantage after resampling".into()));
            self.log.set_stats(&self.stats);
            return 0.0;
        }
        let total_tokens: usize = rows.iter().map(|r| r.supervised).sum();
        // Each micro-step (one row) is divided by this, then by the loop's k: under TokenSum a mean over all the
        // step's tokens, under ConstantLength a mean over the rows of each row's sum over the constant.
        let denominator = self.cfg.loss.loss_agg.denominator(1, total_tokens, k);
        let mut loss = 0.0;
        let mut finite = true;
        let (mut kl_sum, mut kl_tokens) = (0.0f64, 0usize);
        for row in &rows {
            self.log.push_trained(row.completion.clone());
            let (l, ok, kl) = self.train_row(model, row, denominator);
            loss += l;
            finite &= ok;
            if let Some((sum, tokens)) = kl {
                kl_sum += f64::from(sum);
                kl_tokens += tokens;
            }
        }
        finite &= model.gradients_finite().unwrap_or(true);
        // The step's mean KL to the reference over the tokens it measured, and the norm of the step's gradient
        // (averaged over its k micro-steps, as the loop applies it), read only when a guard bounds it.
        let kl = (kl_tokens > 0).then(|| (kl_sum / kl_tokens as f64) as f32);
        let grad_norm = self.cfg.loss.max_step_grad_norm.map(|_| (super::pg_loss::gradient_scan(model).1.sqrt() / k.max(1) as f64) as f32);
        self.verdict = Some(self.rule(finite, kl, grad_norm));
        self.log.set_stats(&self.stats);
        loss
    }

    /// The verdict on the step just trained: a non-finite loss or gradient skips it (the run aborts after
    /// [`MAX_CONSECUTIVE_NONFINITE`] in a row), and so does a KL or gradient norm over the loss's step guard, logged
    /// with the values and counted ([`GrpoStats::steps_skipped_guard`]; the run aborts after
    /// [`super::pg_loss::MAX_CONSECUTIVE_GUARD_SKIPS`] in a row).
    fn rule(&mut self, finite: bool, kl: Option<f32>, grad_norm: Option<f32>) -> StepVerdict {
        if !finite {
            self.guard.reset();
            self.consecutive_nonfinite += 1;
            self.stats.steps_skipped_nonfinite += 1;
            return if self.consecutive_nonfinite >= MAX_CONSECUTIVE_NONFINITE {
                StepVerdict::Abort(std::io::Error::new(std::io::ErrorKind::InvalidData, NonFiniteSteps { consecutive: self.consecutive_nonfinite }))
            } else {
                StepVerdict::Skip(format!("non-finite loss or gradient ({} in a row)", self.consecutive_nonfinite))
            };
        }
        self.consecutive_nonfinite = 0;
        match self.guard.judge(&self.cfg.loss, kl, grad_norm) {
            GuardVerdict::Pass => StepVerdict::Apply,
            GuardVerdict::Skip(why) => {
                self.stats.steps_skipped_guard += 1;
                StepVerdict::Skip(why)
            }
            GuardVerdict::Abort { error, .. } => {
                self.stats.steps_skipped_guard += 1;
                StepVerdict::Abort(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
            }
        }
    }

    /// One row: forward, token weights, backward. Returns the row's share of
    /// the loss, whether everything it computed was finite (a row with a
    /// non-finite log-probability is not differentiated), and its KL sum and
    /// supervised tokens when it was measured against a reference.
    fn train_row<M: Model>(&mut self, model: &M, row: &PackedRow, denominator: Option<f32>) -> (f32, bool, Option<(f32, usize)>) {
        let replay = row.routing.as_ref().filter(|_| self.cfg.options.routing_replay);
        if let Some(record) = replay {
            set_replay(model, Some(row_replay(record, row.tokens.len())));
            self.stats.rows_routing_replayed += 1;
        }
        model.set_batch(Batch::Lm { tokens: &row.tokens, targets: &row.targets });
        let _ = model.forward();
        let batch = PgBatch { targets: &row.targets, old_lp: &row.old_lp, ref_lp: row.has_ref.then_some(&row.ref_lp[..]), advantage: &row.advantage, is_weight: None, top: None, support: None, scale: None, champion: None };
        let spec = self.cfg.loss.spec();
        let terms = backward_weighted(model, &batch, &spec, denominator);
        if replay.is_some() {
            set_replay(model, None);
        }
        let ratio_dev = if row.version == self.version { terms.max_ratio_dev } else { 0.0 };
        let kl = row.has_ref.then_some((terms.kl_sum, row.supervised));
        self.stats.record_row(ratio_dev, kl);
        self.stats.record_clipping(&terms);
        (terms.normalised_loss(denominator), terms.finite, kl)
    }
}

/// Place a completion in a row: `tokens` holds the prompt then the completion,
/// `targets[plen - 1 + i]` is `trained[i]`, and `old_lp`/`advantage` are set at
/// those positions. A completion that overruns `seq_len` is cut (callers cut
/// before scoring, so nothing is trained that was not rewarded).
#[allow(clippy::too_many_arguments)]
fn pack_row(tokens: &mut [u32], targets: &mut [u32], old_lp: &mut [f32], advantage: &mut [f32], seq_len: usize, prompt: &[u32], trained: &[u32], logprobs: &[f32], adv: f32) {
    let plen = prompt.len();
    if plen == 0 {
        return;
    }
    for (i, &t) in prompt.iter().chain(trained.iter()).take(seq_len).enumerate() {
        tokens[i] = t;
    }
    for (i, &t) in trained.iter().enumerate() {
        let idx = plen + i;
        if idx >= seq_len {
            break;
        }
        targets[idx - 1] = t;
        old_lp[idx - 1] = logprobs.get(i).copied().unwrap_or(0.0);
        advantage[idx - 1] = adv;
    }
}

/// The trained model's per-position log-probabilities of `row`.
fn trainer_logprobs<M: Model>(model: &M, row: &PackedRow) -> Vec<f32> {
    model.set_batch(Batch::Lm { tokens: &row.tokens, targets: &row.targets });
    let _ = model.forward();
    training::objectives(model).batch_token_logprobs()
}

/// The replay of `record` over a one-row batch of `len` positions, the row's position `p` the record's position `p`
/// (record positions past the row, of a completion cut to fit it, are not read; row positions past the record, the
/// padding, route themselves).
fn row_replay(record: &RoutingRecord, len: usize) -> Arc<RoutingReplay> {
    Arc::new(RoutingReplay { batch: 1, seq: len as u32, rows: vec![Some((Arc::new(record.clone()), 0))] })
}

/// Force (`Some`) or release (`None`) the model's routing. A model that declares [`training::TokenObjectives::routing_calls`]
/// takes a replay that validated against them; refusing one then is a broken contract.
fn set_replay<M: Model>(model: &M, replay: Option<Arc<RoutingReplay>>) {
    training::objectives(model).set_routing_replay(replay).unwrap_or_else(|why| panic!("Grpo: the model declared its MoE calls but refused their replay: {why}"));
}

/// [`trainer_logprobs`] with `record`'s routing replayed.
fn replayed_logprobs<M: Model>(model: &M, row: &PackedRow, record: &RoutingRecord) -> Vec<f32> {
    set_replay(model, Some(row_replay(record, row.tokens.len())));
    let lp = trainer_logprobs(model, row);
    set_replay(model, None);
    lp
}

/// The rows' per-position log-probabilities with every LoRA adapter disabled, or `None` for a model without adapters.
fn adapter_off_logprobs<M: Model>(model: &M, rows: &[PackedRow]) -> Option<Vec<Vec<f32>>> {
    with_adapters_disabled(model, || rows.iter().map(|r| trainer_logprobs(model, r)).collect())
}

impl<M: Model, E: Environment, V: Verifier> Objective<M> for Grpo<E, V> {
    fn regime(&self) -> &'static str {
        "grpo"
    }

    fn check_data(&mut self, model: &M) -> Result<(), std::io::Error> {
        self.vocab = Some(model.config().vocab());
        Ok(())
    }

    fn prepare(&mut self, model: &mut M) -> Result<(), Unsupported> {
        let objectives = training::require_token_objectives(model)?;
        if self.cfg.options.routing_replay && objectives.routing_calls().is_none() {
            return Err(Unsupported::of::<M>(Capability::RoutingReplay));
        }
        objectives.enable_weighted_loss();
        objectives.set_logit_scale(self.logit_scale());
        Ok(())
    }

    fn micro_step(&mut self, model: &M, rng: &mut Rng) -> f32 {
        let rows = self.gather_rows(model, rng, 1);
        self.train_rows(model, rows, 1)
    }

    fn micro_steps(&mut self, model: &M, rng: &mut Rng, k: u32) -> f32 {
        let k = k.max(1) as usize;
        let rows = self.gather_rows(model, rng, k);
        self.train_rows(model, rows, k)
    }

    fn step_verdict(&mut self) -> StepVerdict {
        self.verdict.take().unwrap_or(StepVerdict::Apply)
    }

    /// The policy version is the number of updates the weights absorbed. The shared loop's update
    /// gate can skip a step this objective allowed, so counting its own `Apply` verdicts would let
    /// the trainer's version run ahead of the weights (a spurious stale-engine refusal) and be
    /// wrong after a resume.
    fn updates_applied(&mut self, applied: u32) {
        self.version = u64::from(applied);
        self.stats.steps_applied = applied as usize;
    }

    /// Rows a group sampled that no step has trained yet: a stop inside a group would otherwise
    /// drop them, and the resumed run would sample anew where the uninterrupted one trains them.
    /// The rest of the stream is the loop's generator, which the resume state carries. The counters
    /// come along, so a resumed run reports the whole run.
    fn cursor(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({ "pending": self.pending, "stats": self.stats, "serve_gap": self.serve_gap, "serve_gap_replayed": self.serve_gap_replayed }))
    }

    fn restore_cursor(&mut self, cursor: &serde_json::Value) -> Result<(), std::io::Error> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Queue {
            pending: std::collections::VecDeque<PackedRow>,
            stats: GrpoStats,
            #[serde(default)]
            serve_gap: NumericsAccumulator,
            #[serde(default)]
            serve_gap_replayed: NumericsAccumulator,
        }
        let queue: Queue = serde_json::from_value(cursor.clone()).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("the GRPO queue of the saved state: {e}")))?;
        let n = self.cfg.seq_len;
        if let Some(bad) = queue.pending.iter().find(|r| [r.tokens.len(), r.targets.len(), r.old_lp.len(), r.ref_lp.len(), r.advantage.len()].iter().any(|&len| len != n)) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("the GRPO queue of the saved state holds a row of {} positions; this run packs rows of {n}", bad.tokens.len())));
        }
        self.pending = queue.pending;
        self.stats = queue.stats;
        self.serve_gap = queue.serve_gap;
        self.serve_gap_replayed = queue.serve_gap_replayed;
        Ok(())
    }

    /// The loss of a freshly drawn group, forward only. The queue, the log and
    /// the counters are untouched: a probe is not training.
    fn loss_probe(&mut self, model: &M, rng: &mut Rng) -> f32 {
        let task = self.env.tasks(rng.next_u64()).into_iter().next().expect("Grpo: Environment::tasks produced no task");
        let drawn = self.draw_group(model, &task, &mut ModelRollout::new(model), true, rng);
        let (mut total, mut count) = (0.0f32, 0usize);
        for row in &drawn.rows {
            let lp = trainer_logprobs(model, row);
            for i in (0..row.tokens.len()).filter(|&i| row.targets[i] != IGNORE) {
                total += token_term_banded(row.old_lp[i], lp[i], row.advantage[i], self.cfg.loss.band(), None, 0.0).loss;
                count += 1;
            }
        }
        if count > 0 {
            total / count as f32
        } else {
            0.0
        }
    }

    fn metrics(&self) -> Vec<(&'static str, f32)> {
        let mut m = vec![("grpo_mean_reward", self.last_mean_reward), ("grpo_kept_group_frac", self.last_kept_frac)];
        m.extend(self.stats.metrics());
        m
    }
}

#[cfg(test)]
mod tests {
    /// L1 of the aggregations: a step of `k` micro-batches of `rows` rows is divided by the denominator, then by `k`.
    /// Constant length makes it the mean over the step's sequences of each sequence's sum over `n` whatever the
    /// sequences' lengths; token-sum the mean over the step's tokens; sequence-mean leaves each row its own count.
    #[test]
    fn each_aggregation_divides_a_step_as_its_definition_says() {
        // Two micro-batches of two rows; the four sequences hold 3, 7, 1 and 9 supervised tokens.
        let (k, rows, lengths) = (2usize, 2usize, [3usize, 7, 1, 9]);
        let total: usize = lengths.iter().sum();
        let per_token = |agg: LossAgg| f64::from(agg.denominator(rows, total, k).unwrap()) * k as f64;
        assert_eq!(per_token(LossAgg::ConstantLength(16)), (k * rows * 16) as f64, "each sequence's sum over 16, averaged over the 4 sequences");
        assert_eq!(per_token(LossAgg::TokenSum), total as f64, "the mean over the step's 20 tokens");
        assert_eq!(LossAgg::SeqMean.denominator(1, total, k), None, "each row by its own count");
        assert_eq!(LossAgg::TokenSum.denominator(1, 0, k), None, "a step with no token keeps the batch's own count");
        assert!(LossAgg::ConstantLength(0).validate().is_err() && LossAgg::ConstantLength(1).validate().is_ok());
    }

    use super::*;

    #[test]
    fn pack_row_aligns_targets_and_old_logprobs_to_the_completion_span() {
        let n = 8;
        let (mut tokens, mut targets, mut old_lp, mut adv) = (vec![0u32; n], vec![IGNORE; n], vec![0f32; n], vec![0f32; n]);
        pack_row(&mut tokens, &mut targets, &mut old_lp, &mut adv, n, &[1, 2, 3], &[4, 5, 6], &[-0.1, -0.2, -0.3], 1.5);
        assert_eq!(tokens, vec![1, 2, 3, 4, 5, 6, 0, 0]);
        // Position 2 (prompt.len()-1) predicts the first completion token.
        assert_eq!(targets, vec![IGNORE, IGNORE, 4, 5, 6, IGNORE, IGNORE, IGNORE]);
        assert_eq!(old_lp[2..5], [-0.1, -0.2, -0.3]);
        assert_eq!(adv[2..5], [1.5, 1.5, 1.5]);
        assert_eq!(adv[0], 0.0);
    }

    #[test]
    fn pack_row_cuts_a_completion_that_overruns_seq_len() {
        let n = 4;
        let (mut tokens, mut targets, mut old_lp, mut adv) = (vec![0u32; n], vec![IGNORE; n], vec![0f32; n], vec![0f32; n]);
        pack_row(&mut tokens, &mut targets, &mut old_lp, &mut adv, n, &[1, 2], &[3, 4, 5, 6], &[-0.1; 4], 1.0);
        assert_eq!(tokens, vec![1, 2, 3, 4]);
        assert_eq!(targets, vec![IGNORE, 3, 4, IGNORE]);
    }

    /// The recommended online loss is the one online GRPO trained before it shared the recorded-rollout objective's
    /// loss: mean-centred advantages, token-sum, clip-higher 0.28, the KL logged; the dual clip, the advantage floor
    /// and the step guards it gained are off.
    #[test]
    fn the_defaults_are_the_recommended_configuration() {
        let o = GrpoOptions::default();
        assert_eq!((o.resample_factor, o.staleness_bound), (3, 1));
        let l = PgLoss::ONLINE;
        assert_eq!((l.advantage_norm, l.loss_agg, l.clip_eps_high, l.log_kl), (AdvantageNorm::MeanCentered, LossAgg::TokenSum, Some(0.28), true));
        assert_eq!((l.dual_clip, l.advantage_floor, l.max_step_kl, l.max_step_grad_norm), (None, crate::objective::advantage::AdvantageFloor::None, None, None));
    }
}
