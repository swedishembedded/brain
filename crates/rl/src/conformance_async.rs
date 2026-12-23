// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for verifying that every model of a training stack trains online while it
// serves, the same way, for its clients. If your team needs expertise in asynchronous policy-gradient training across
// model architectures then you can procure our services by sending an email to info@swedishembedded.com.

//! The asynchronous policy-gradient half of the conformance suite (A49): what the streaming job
//! ([`crate::objective::stream_pg`]) relies on, checked on a registered model at toy size on the CPU. Every
//! architecture whose trainer declares the policy gradient runs it; what one cannot do it must refuse, by name, and the
//! refusal is part of what is checked.
//!
//! * **online policy gradient:** groups fed to a [`RolloutFeed`] while the run goes on train (each step's update is
//!   applied, the adapter moves), and a run resumed from its saved state trains no group twice: the groups it had
//!   committed are duplicates when they are offered again, the rest train once.
//! * **score centring:** the score-centred estimator's weights, installed as the label weight and the extra targets of
//!   one backward, give the gradient of the sum of label-equivalent weighted backwards (an extra target `(v, c)` adds
//!   what the label `v` at weight `c` adds); a model whose head takes no extra targets refuses the estimator.
//! * **support replay:** a position trained over the support its cut sampler drew it from reads the trainer's
//!   log-probability renormalised over that support (one forward with the support's ids as extra targets, equal to a
//!   softmax over the support's logits of the model's own `logits_all`), and the weights the estimator installs for it
//!   are one backward equal to the sum of their label equivalents; a model whose head takes no extra targets refuses it.
//! * **merged sessions:** an append-only agent session merged into one sample (every sampled answer supervised, the
//!   shared context once) trains, under the token sum, exactly the gradient of its records of one call each: the
//!   equivalence a session-merged record ([`data::chat_rollout`]) rests on, which holds only if the architecture's
//!   forward is causal and a row's padding reaches none of its positions.
//! * **policy publication:** the adapter the run hands to its publisher every step is a file the architecture's own
//!   serving bank takes (the check is the caller's, [`Publication::check`]: the bank lives above this crate).
//!
//! Every check runs over either parameterisation of the policy ([`Parameters`]): the LoRA adapter of a frozen base, or
//! the base's own weights. The objective and the feed are the same; what differs is the set of tensors a step moves,
//! and that a full-weight run cannot publish an adapter and cannot freeze a reference policy without a second copy of
//! the weights (it refuses a reference by name). [`direct_weights_match_a_full_rank_adapter`] ties the two together.
//!
//! [`run_async`] answers, per capability, whether it held or how the model refused it ([`AsyncReport`]); the caller
//! asserts the answer it expects, so a declaration that drifts from what the model does fails either way.

use std::path::Path;
use std::sync::{Arc, Mutex};

use model::conformance::{build, build_exact, build_exact_from, Subject, BATCH, RANK, SEQ};
use model::training::{require_token_objectives, Capability};
use model::{AdapterSnapshots, Published, Batch, FitControl, FitOpts, Model, ModelConfig, Objective, StepReport, StepVerdict, Supply, IGNORE};
use serde_json::Value;

use crate::objective::external::{PolicyGradientConfig, ReferencePolicy};
use crate::objective::grpo::LossAgg;
use crate::objective::pg_batch::{weigh, PgBatch, SamplerSupport, SamplerTop};
use crate::objective::pg_loss::{Estimator, PgLoss};
use crate::objective::stream_pg::{RolloutFeed, StreamExample, StreamGroup, StreamSettings, StreamedPolicyGradient};

/// The tensors a streamed run trains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parameters {
    /// A LoRA adapter over a frozen base.
    Adapter,
    /// The base's own weights.
    DirectWeights,
}

impl Parameters {
    fn rank(self) -> Option<u32> {
        (self == Parameters::Adapter).then_some(RANK)
    }

    fn build<M: Model>(self, subject: &Subject<M>, rows: u32, seed: u64) -> M {
        build(subject, self.rank(), rows, seed).0
    }

    /// [`Self::build`] at the exact fp32 arithmetic ([`build_exact`]).
    fn build_exact<M: Model>(self, subject: &Subject<M>, rows: u32, seed: u64) -> M {
        let m = build_exact(subject, self.rank(), rows, seed).0;
        self.arm(&m, seed);
        m
    }

    /// Give the tensors a step moves a non-degenerate starting point: an adapter starts as a no-op (its `B` is zero,
    /// so every gradient but its own `B`'s vanishes); a base's weights are drawn already.
    fn arm<M: Model>(self, m: &M, seed: u64) {
        if self == Parameters::Adapter {
            model::conformance_grad::randomize_adapters(m, seed);
        }
    }

    /// The tensors a step of this run moves.
    fn trained<M: Model>(self, m: &M) -> Vec<String> {
        let names = m.param_names();
        match self {
            Parameters::Adapter => names.into_iter().filter(|n| model::adapter::device::is_adapter_param(n)).collect(),
            Parameters::DirectWeights => names,
        }
    }
}

/// What an architecture declares about the asynchronous path. `score_centring` is the policy gradient's and the
/// head's extra targets' together ([`model::conformance::Declares::sparse_targets`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsyncDeclares {
    /// The trainer declares the policy-gradient objective (`ChatTrainer::POLICY_GRADIENT`).
    pub online_policy_gradient: bool,
    /// The architecture serves adapters (a serving bank takes the versions a stream publishes). Always false for
    /// [`Parameters::DirectWeights`]: a full-weight version is not an adapter.
    pub policy_publication: bool,
    /// The tensors the checks train.
    pub parameters: Parameters,
}

/// How the adapters a run publishes are written and checked: the card they carry and the architecture's serving bank's
/// verdict on a file.
pub struct Publication<'a> {
    pub card_id: &'a str,
    pub base_id: &'a str,
    /// The card family the bank serves (`qwen`, `qwen35`, `ricursive`, ...).
    pub family: &'a str,
    /// Whether the serving bank takes the file; the reason when it does not.
    pub check: &'a dyn Fn(&Path) -> Result<(), String>,
}

/// One capability's answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Holds,
    /// Not offered, and the reason the model or its declaration gives.
    Refused(String),
}

/// Every capability's answer for one architecture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsyncReport {
    pub online_policy_gradient: Verdict,
    pub score_centring: Verdict,
    /// Support replay ([`support_replay`]): held exactly where score centring is (both are the head's extra targets).
    pub support_replay: Verdict,
    pub policy_publication: Verdict,
}

/// The policy tokens of one group: two rows of [`SEQ`] tokens with four supervised.
const GROUP_TOKENS: usize = 8;
const GROUPS: usize = 4;

/// A configuration a stream trains with: every token weighed alike, no reference (the checks are of the stream).
fn config(estimator: Estimator) -> PolicyGradientConfig {
    let loss = PgLoss { loss_agg: LossAgg::TokenSum, kl_beta: 0.0, log_kl: false, estimator, ..PolicyGradientConfig::default().loss };
    PolicyGradientConfig { loss, ..PolicyGradientConfig::default() }
}

/// The toy task's groups: two rollouts each, rewarded apart (advantages +1 and -1), behaviour log-probabilities of a
/// near-uniform sampler over `vocab`.
fn groups(vocab: u32) -> Vec<StreamGroup> {
    (0..GROUPS)
        .map(|g| {
            let examples = [1.0f32, -1.0]
                .iter()
                .enumerate()
                .map(|(i, &advantage)| {
                    let ids: Vec<u32> = (0..SEQ).map(|t| (g as u32 * 7 + i as u32 * 3 + t * 5 + 1) % vocab).collect();
                    let mask: Vec<bool> = (0..SEQ as usize).map(|t| t >= 2).collect();
                    StreamExample { ids, mask, behavior: vec![-(vocab as f32).ln(); SEQ as usize], advantage, policy_version: None, top: None, support: None }
                })
                .collect();
            StreamGroup { key: format!("g{g}"), examples }
        })
        .collect()
}

fn opts(seed: u64) -> FitOpts {
    FitOpts { steps: 1000, batch_size: BATCH, block_size: SEQ, lr: 1e-2, min_lr: 1e-2, warmup: 1, decay_iters: 1000, grad_accum: 1, eval_interval: 0, initial_probe_batches: 0, seed, ..FitOpts::default() }
}

/// The groups' keys a report's `applied` frames name, in order.
fn applied(events: &[Value]) -> Vec<String> {
    events.iter().filter(|e| e["type"] == "applied" && e.get("skipped").is_none()).flat_map(|e| e["groups"].as_array().cloned().unwrap_or_default()).filter_map(|g| g.as_str().map(str::to_string)).collect()
}

/// A run over a feed the groups are offered to by another thread once the run takes them (a resumed run first restores
/// what it consumed), finished after; stopped after `stop_after` steps when given. The feed's reports and the model.
#[allow(clippy::too_many_arguments)]
fn streamed<M: Model>(subject: &Subject<M>, parameters: Parameters, seed: u64, state: &Path, stop_after: Option<u32>, publication: Option<&Publication<'_>>, dir: &Path, published: &Mutex<Vec<Result<(), String>>>) -> Result<(Vec<Value>, Vec<String>, M), String> {
    let m = parameters.build(subject, BATCH, seed);
    let vocab = ModelConfig::vocab(m.config());
    let settings = StreamSettings { step_tokens: GROUP_TOKENS, queue_tokens: GROUPS * GROUP_TOKENS, max_staleness: None, block: SEQ as usize, top_k: None, support: None };
    let feed = RolloutFeed::new(settings, || true, Default::default())?;
    if !state.exists() {
        feed.open();
    }
    let duplicates: Arc<Mutex<Vec<String>>> = Arc::default();
    let offer = {
        let (feed, duplicates) = (Arc::clone(&feed), Arc::clone(&duplicates));
        std::thread::spawn(move || -> Result<(), String> {
            if !feed.wait_open(std::time::Duration::from_secs(600)) {
                return Err("the run never took records".to_string());
            }
            let admission = feed.offer(groups(vocab)).map_err(|e| format!("{e:?}"))?;
            duplicates.lock().unwrap_or_else(|e| e.into_inner()).extend(admission.duplicates);
            feed.finish();
            Ok(())
        })
    };
    let mut objective = StreamedPolicyGradient::new(Arc::clone(&feed), config(Estimator::ClippedSurrogate), BATCH as usize)?;
    let mut on_step = |s: &StepReport| stop_after.is_none_or(|n| s.step < n);
    let mut publish = |_step: u32, path: &Path| -> std::io::Result<()> {
        let verdict = publication.map_or(Ok(()), |p| (p.check)(path));
        published.lock().unwrap_or_else(|e| e.into_inner()).push(verdict);
        Ok(())
    };
    let snapshots = publication.map(|p| AdapterSnapshots { dir, card_id: p.card_id, base_id: p.base_id, family: p.family, lora: model::adapter::device::LoraCfg::new(RANK, RANK as f32, Vec::new()) });
    let control = FitControl { on_step: Some(&mut on_step), state: Some(state), state_every: 0, identity: serde_json::json!({"conformance": subject.name}), publish: snapshots.map(|snapshots| model::Publication { every: 1, at: &[], initial: false, content: Published::Adapter { snapshots, provenance: None }, publish: &mut publish }), ..FitControl::default() };
    let fitted = model::fit_controlled(m, &mut objective, &opts(seed), None, control).map_err(|e| format!("{}: the streamed run: {e}", subject.name));
    // A stopped run leaves the offer waiting for a finish nobody sends: the feed is told so it ends.
    feed.finish();
    let offered = offer.join().map_err(|_| "the offering thread panicked".to_string())?;
    let (_, m) = fitted?;
    offered?;
    let duplicates = duplicates.lock().unwrap_or_else(|e| e.into_inner()).clone();
    Ok((feed.drain_events(), duplicates, m))
}

/// The online policy gradient on `subject`: groups train, the trained tensors move, a resumed run trains no group twice and ends where the uninterrupted run does; the
/// published versions' verdicts collected in `published`.
fn online<M: Model>(subject: &Subject<M>, parameters: Parameters, seed: u64, publication: Option<&Publication<'_>>, dir: &Path, published: &Mutex<Vec<Result<(), String>>>) -> Result<(), String> {
    let name = subject.name;
    let fresh = parameters.build(subject, BATCH, seed);
    let trained_names = parameters.trained(&fresh);
    if trained_names.is_empty() {
        return Err(format!("{name}: no {parameters:?} tensors to train"));
    }
    let before: Vec<Vec<f32>> = trained_names.iter().map(|n| fresh.read_weight(n)).collect();
    drop(fresh);

    // A straight run: every group trains once, in order, and the adapter moves.
    let straight = dir.join("straight.state");
    let (events, _, trained) = streamed(subject, parameters, seed, &straight, None, publication, dir, published)?;
    let keys = applied(&events);
    let all: Vec<String> = (0..GROUPS).map(|g| format!("g{g}")).collect();
    if keys != all {
        return Err(format!("{name}: the streamed run applied {keys:?}; every group once, in order, was {all:?}"));
    }
    if trained_names.iter().zip(&before).all(|(n, w)| &trained.read_weight(n) == w) {
        return Err(format!("{name}: four applied steps left every {parameters:?} tensor where it started"));
    }

    // Stopped after two steps (its state written), then resumed: the committed groups are duplicates, the rest train once.
    let state = dir.join("resumed.state");
    let (first, _, _) = streamed(subject, parameters, seed, &state, Some(2), None, dir, published)?;
    let (second, duplicates, resumed) = streamed(subject, parameters, seed, &state, None, None, dir, published)?;
    let (before_stop, after) = (applied(&first), applied(&second));
    let mut both = before_stop.clone();
    both.extend(after.iter().cloned());
    both.sort();
    if both != all || duplicates != before_stop {
        return Err(format!("{name}: a resumed stream applied {before_stop:?} then {after:?} (duplicates {duplicates:?}); every group exactly once, the committed ones duplicates"));
    }
    // The resumed run is the straight run: the same tensors, bit for bit (the state carries the weights, the moments and
    // the step count, and what the straight run trained in one go the resumed one trained in two).
    if let Some(n) = trained_names.iter().find(|n| resumed.read_weight(n) != trained.read_weight(n)) {
        return Err(format!("{name}: a stream stopped after two steps and resumed holds a different {n} than the run that was not stopped"));
    }
    Ok(())
}

/// The gradients of every trainable tensor after one backward of the batch set on `m`.
fn gradients<M: Model>(m: &M) -> Vec<(String, Vec<f32>)> {
    m.zero_grads();
    m.forward();
    m.backward();
    m.poll_wait();
    m.param_names().into_iter().map(|n| {
        let g = m.read_grad(&n);
        (n, g)
    }).collect()
}

/// The score-centred estimator's weights, as one backward with extra targets, against the sum of their label
/// equivalents: an identity exact in real arithmetic, so both models are built at the exact fp32 arithmetic
/// ([`build_exact`]) on every device.
fn score_centring<M: Model>(subject: &Subject<M>, parameters: Parameters, seed: u64) -> Result<Verdict, String> {
    const K: usize = 2;
    let name = subject.name;
    let mut m = parameters.build_exact(subject, BATCH, seed);
    let objectives = require_token_objectives(&mut m).map_err(|e| e.to_string())?;
    objectives.enable_weighted_loss();
    if let Err(e) = objectives.enable_sparse_targets(K as u32) {
        return Ok(Verdict::Refused(format!("its LM head takes no extra targets: {e}")));
    }
    let vocab = ModelConfig::vocab(m.config());
    let (tokens, targets) = model::conformance::batch(vocab);
    let n = tokens.len();
    let supervised = |i: usize| targets[i] != IGNORE;
    // The sampler's top-2 at each supervised position: the label and its neighbour, at a sampler that liked them.
    let ids: Vec<u32> = (0..n).flat_map(|i| if supervised(i) { [targets[i], (targets[i] + 1) % vocab] } else { [IGNORE, IGNORE] }).collect();
    let sampler: Vec<f32> = (0..n).flat_map(|i| if supervised(i) { [0.3f32.ln(), 0.2f32.ln()] } else { [f32::NAN, f32::NAN] }).collect();
    let old_lp: Vec<f32> = (0..n).map(|i| if supervised(i) { 0.3f32.ln() } else { 0.0 }).collect();
    let advantage: Vec<f32> = (0..n).map(|i| if supervised(i) { if i % 2 == 0 { 1.0 } else { -0.5 } } else { f32::NAN }).collect();
    // A band the toy policy's token and listed ids sit inside (their ratios to the sampler are about 0.1 over a
    // vocabulary of a few dozen) and the unlisted mass's ratio (about 1.9) outside, so no listed id's coefficient is
    // cancelled by the tail's.
    let loss = PgLoss { centring_low: 1e-6, centring_high: 1.5, ..config(Estimator::ScoreCentred).loss };
    let spec = loss.spec();
    let batch = PgBatch { targets: &targets, old_lp: &old_lp, ref_lp: None, advantage: &advantage, is_weight: None, top: Some(SamplerTop { k: K, ids: &ids, logprobs: &sampler }), support: None, scale: None, champion: None };
    let denominator = 7.0f32;

    m.set_batch(Batch::Lm { tokens: &tokens, targets: &targets });
    let o = m.token_objectives().expect("checked above");
    o.set_sparse_target_ids(&ids)?;
    m.forward();
    let o = m.token_objectives().expect("checked above");
    let new_lp = o.batch_token_logprobs();
    let new_top = o.batch_sparse_target_logprobs().ok_or_else(|| format!("{name}: no extra-target log-probabilities after a forward"))?;
    let (weights, terms) = weigh(&new_lp, Some(&new_top), &batch, &spec);
    let extra = weights.extra.clone().ok_or_else(|| format!("{name}: the score-centred estimator wrote no extra-target coefficients"))?;
    if !terms.finite || extra.iter().all(|&c| c == 0.0) {
        return Err(format!("{name}: the score-centred weights are not finite, or centre nothing"));
    }
    let with_extra = |m: &M| -> Result<Vec<(String, Vec<f32>)>, String> {
        m.set_batch(Batch::LmWeighted { tokens: &tokens, targets: &targets, weights: &weights.label });
        let o = m.token_objectives().expect("checked above");
        o.set_loss_denominator(denominator);
        o.set_sparse_target_ids(&ids)?;
        o.set_sparse_target_weights(&extra)?;
        Ok(gradients(m))
    };
    let got = with_extra(&m)?;
    // The label equivalents on a model that takes no extra targets: the labels at their weights, then each slot's ids as
    // labels at its coefficients.
    let mut plain = parameters.build_exact(subject, BATCH, seed);
    require_token_objectives(&mut plain).map_err(|e| e.to_string())?.enable_weighted_loss();
    let weighted = |labels: &[u32], w: &[f32]| {
        plain.set_batch(Batch::LmWeighted { tokens: &tokens, targets: labels, weights: w });
        plain.token_objectives().expect("checked above").set_loss_denominator(denominator);
        gradients(&plain)
    };
    let mut want = weighted(&targets, &weights.label);
    for j in 0..K {
        let labels: Vec<u32> = (0..n).map(|i| ids[i * K + j]).collect();
        let coefs: Vec<f32> = (0..n).map(|i| extra[i * K + j]).collect();
        for ((_, total), (_, g)) in want.iter_mut().zip(weighted(&labels, &coefs)) {
            total.iter_mut().zip(&g).for_each(|(t, g)| *t += g);
        }
    }
    let largest = want.iter().flat_map(|(_, w)| w.iter()).fold(0.0f32, |a, &b| a.max(b.abs())).max(1e-12);
    for ((tensor, g), (_, w)) in got.iter().zip(&want) {
        let off = g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        if off > 1e-4 * largest {
            return Err(format!("{name}: {tensor}: the score-centred backward is {off:e} from the sum of its label equivalents (largest gradient {largest:e})"));
        }
    }
    Ok(Verdict::Holds)
}

/// The extra-target weights of `batch` (forwarded on `m` with `ids` as its slots), installed as one backward, against the
/// sum of their label equivalents on a second model built the same way: an extra target `(v, c)` adds what the label `v`
/// at weight `c` adds.
#[allow(clippy::too_many_arguments)]
fn one_backward_is_its_label_equivalents<M: Model>(subject: &Subject<M>, parameters: Parameters, seed: u64, m: &M, tokens: &[u32], targets: &[u32], ids: &[u32], k: usize, weights: &crate::objective::pg_batch::TokenWeights, what: &str) -> Result<(), String> {
    let name = subject.name;
    let extra = weights.extra.clone().ok_or_else(|| format!("{name}: {what} wrote no extra-target coefficients"))?;
    let denominator = 7.0f32;
    m.set_batch(Batch::LmWeighted { tokens, targets, weights: &weights.label });
    let o = m.token_objectives().expect("checked above");
    o.set_loss_denominator(denominator);
    o.set_sparse_target_ids(ids)?;
    o.set_sparse_target_weights(&extra)?;
    let got = gradients(m);
    let mut plain = parameters.build_exact(subject, BATCH, seed);
    require_token_objectives(&mut plain).map_err(|e| e.to_string())?.enable_weighted_loss();
    let weighted = |labels: &[u32], w: &[f32]| {
        plain.set_batch(Batch::LmWeighted { tokens, targets: labels, weights: w });
        plain.token_objectives().expect("checked above").set_loss_denominator(denominator);
        gradients(&plain)
    };
    let n = targets.len();
    let mut want = weighted(targets, &weights.label);
    for j in 0..k {
        let labels: Vec<u32> = (0..n).map(|i| ids[i * k + j]).collect();
        let coefs: Vec<f32> = (0..n).map(|i| extra[i * k + j]).collect();
        for ((_, total), (_, g)) in want.iter_mut().zip(weighted(&labels, &coefs)) {
            total.iter_mut().zip(&g).for_each(|(t, g)| *t += g);
        }
    }
    let largest = want.iter().flat_map(|(_, w)| w.iter()).fold(0.0f32, |a, &b| a.max(b.abs())).max(1e-12);
    for ((tensor, g), (_, w)) in got.iter().zip(&want) {
        let off = g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        if off > 1e-4 * largest {
            return Err(format!("{name}: {tensor}: the {what} backward is {off:e} from the sum of its label equivalents (largest gradient {largest:e})"));
        }
    }
    Ok(())
}

/// Support replay: the trainer's log-probability renormalised over a support of three ids (the label and two others)
/// against an f64 softmax over the same ids of the model's own `logits_all`, and the clipped surrogate's weights over the
/// support as one backward against their label equivalents. Built at the exact fp32 arithmetic ([`build_exact`]).
fn support_replay<M: Model>(subject: &Subject<M>, parameters: Parameters, seed: u64) -> Result<Verdict, String> {
    const K: usize = 3;
    let name = subject.name;
    let mut m = parameters.build_exact(subject, BATCH, seed);
    let objectives = require_token_objectives(&mut m).map_err(|e| e.to_string())?;
    objectives.enable_weighted_loss();
    if let Err(e) = objectives.enable_sparse_targets(K as u32) {
        return Ok(Verdict::Refused(format!("its LM head takes no extra targets: {e}")));
    }
    let vocab = ModelConfig::vocab(m.config());
    let (tokens, targets) = model::conformance::batch(vocab);
    let n = tokens.len();
    let supervised = |i: usize| targets[i] != IGNORE;
    let ids: Vec<u32> = (0..n).flat_map(|i| if supervised(i) { [targets[i], (targets[i] + 1) % vocab, (targets[i] + 5) % vocab] } else { [IGNORE; K] }).collect();
    m.set_batch(Batch::Lm { tokens: &tokens, targets: &targets });
    m.token_objectives().expect("checked above").set_sparse_target_ids(&ids)?;
    m.forward();
    let o = m.token_objectives().expect("checked above");
    let (new_lp, new_slots) = (o.batch_token_logprobs(), o.batch_sparse_target_logprobs().ok_or_else(|| format!("{name}: no extra-target log-probabilities after a forward"))?);
    // The renormalised figure against the model's own logits, row by row, read on the same model built for one row (the
    // same weights and adapters: `logits_all` scores a single sequence).
    let seq = n / BATCH as usize;
    let one = parameters.build_exact(subject, 1, seed);
    for r in 0..BATCH as usize {
        let logits = one.logits_all(&tokens[r * seq..(r + 1) * seq]).ok_or_else(|| format!("{name}: no logits_all to check the support against"))?;
        for t in (0..seq).filter(|&t| supervised(r * seq + t)) {
            let i = r * seq + t;
            let row = &logits[t * vocab as usize..(t + 1) * vocab as usize];
            let at: Vec<f64> = ids[i * K..(i + 1) * K].iter().map(|&id| f64::from(row[id as usize])).collect();
            let max = at.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let want = at[0] - (max + at.iter().map(|z| (z - max).exp()).sum::<f64>().ln());
            let got = model::head_ce::renormalise_over_support(new_lp[i], &new_slots[i * K..(i + 1) * K], &ids[i * K..(i + 1) * K]).ok_or_else(|| format!("{name}: position {i} has no support"))?.label;
            if (got - want).abs() > 1e-3 * want.abs().max(1.0) {
                return Err(format!("{name}: position {i}: the trainer's log-probability over the support is {got}, the softmax of its logits over the support {want}"));
            }
        }
    }
    // The sampler's figure within the support, a little off the trainer's so the ratios are not one.
    let sampler: Vec<f32> = (0..n).map(|i| if supervised(i) { model::head_ce::renormalise_over_support(new_lp[i], &new_slots[i * K..(i + 1) * K], &ids[i * K..(i + 1) * K]).expect("a support").label as f32 - 0.05 * (i % 3) as f32 } else { f32::NAN }).collect();
    let old_lp: Vec<f32> = (0..n).map(|i| if supervised(i) { new_lp[i] - 0.1 } else { 0.0 }).collect();
    let advantage: Vec<f32> = (0..n).map(|i| if supervised(i) { if i % 2 == 0 { 1.0 } else { -0.5 } } else { f32::NAN }).collect();
    let spec = config(Estimator::ClippedSurrogate).loss.spec();
    let batch = PgBatch { targets: &targets, old_lp: &old_lp, ref_lp: None, advantage: &advantage, is_weight: None, top: None, support: Some(SamplerSupport { k: K, ids: &ids, logprobs: &sampler }), scale: None, champion: None };
    let (weights, terms) = weigh(&new_lp, Some(&new_slots), &batch, &spec);
    if !terms.finite || weights.extra.as_ref().is_none_or(|e| e.iter().all(|&c| c == 0.0)) {
        return Err(format!("{name}: the weights over the supports are not finite, or renormalise nothing"));
    }
    one_backward_is_its_label_equivalents(subject, parameters, seed, &m, &tokens, &targets, &ids, K, &weights, "support-normalised")?;
    Ok(Verdict::Holds)
}

/// The trained tensors' gradient of one streamed step over `examples` (one group), on `m` as it is; `seed` is the run's.
pub fn step_gradient<M: Model>(m: &mut M, parameters: Parameters, examples: Vec<StreamExample>, seed: u64) -> Result<Vec<(String, Vec<f32>)>, String> {
    let group = StreamGroup { key: "session".to_string(), examples };
    let tokens = group.policy_tokens();
    let settings = StreamSettings { step_tokens: tokens, queue_tokens: tokens, max_staleness: None, block: SEQ as usize, top_k: None, support: None };
    let feed = RolloutFeed::new(settings, || true, Default::default())?;
    feed.open();
    let mut objective = StreamedPolicyGradient::new(Arc::clone(&feed), config(Estimator::ClippedSurrogate), BATCH as usize)?;
    Objective::<M>::prepare(&mut objective, m).map_err(|e| e.to_string())?;
    Objective::<M>::begin(&mut objective, seed, 0);
    feed.offer(vec![group]).map_err(|e| format!("{e:?}"))?;
    if !matches!(Objective::<M>::supply(&mut objective), Supply::Ready) {
        return Err("the step's group was not supplied".to_string());
    }
    m.zero_grads();
    Objective::<M>::micro_steps(&mut objective, m, &mut data::rng::Rng::new(seed), 1);
    m.poll_wait();
    if !matches!(Objective::<M>::step_verdict(&mut objective), StepVerdict::Apply) {
        return Err("the step was not finite".to_string());
    }
    Ok(parameters.trained(m).into_iter().map(|n| {
        let g = m.read_grad(&n);
        (n, g)
    }).collect())
}

/// Merged sessions on `subject`: two append-only sessions of a group (three calls and two, rewarded apart) as records
/// of one call each, and each merged into one sample; under the token sum the two steps' gradients agree. Built at
/// the exact fp32 arithmetic, so what differs is the order of a sum.
fn merged_sessions<M: Model>(subject: &Subject<M>, parameters: Parameters, seed: u64) -> Result<(), String> {
    let name = subject.name;
    let mut m = parameters.build_exact(subject, BATCH, seed);
    let vocab = ModelConfig::vocab(m.config());
    // Session tokens: a context token, then (answer, observation) per call; the last call's observation never sent.
    let sessions: [(&[u32], f32); 2] = [(&[1, 2, 3, 4, 5, 6], 1.0), (&[7, 8, 9, 10], -1.0)];
    let behavior = |at: usize| -1.0 - 0.1 * (at % 5) as f32;
    let (mut per_call, mut merged) = (Vec::new(), Vec::new());
    for (ids, advantage) in sessions {
        let ids: Vec<u32> = ids.iter().map(|t| t % vocab).collect();
        // Answers sit at the odd positions: call k's request is everything before its answer.
        let answers: Vec<usize> = (1..ids.len()).step_by(2).collect();
        let at_answers = |len: usize, supervised: &dyn Fn(usize) -> bool| {
            let mask: Vec<bool> = (0..len).map(supervised).collect();
            let behavior = (0..len).map(|t| if mask[t] { behavior(t) } else { f32::NAN }).collect();
            StreamExample { ids: ids[..len].to_vec(), mask, behavior, advantage, policy_version: None, top: None, support: None }
        };
        for &a in &answers {
            per_call.push(at_answers(a + 1, &|t| t == a));
        }
        merged.push(at_answers(ids.len(), &|t| answers.contains(&t)));
    }
    let want = step_gradient(&mut m, parameters, per_call, seed)?;
    let got = step_gradient(&mut m, parameters, merged, seed)?;
    let largest = want.iter().flat_map(|(_, w)| w.iter()).fold(0.0f32, |a, &b| a.max(b.abs()));
    if largest == 0.0 {
        return Err(format!("{name}: the per-call step moved no {parameters:?} tensor"));
    }
    for ((tensor, g), (_, w)) in got.iter().zip(&want) {
        let off = g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        if off > 1e-4 * largest {
            return Err(format!("{name}: {tensor}: a merged session's gradient is {off:e} from its per-call records' (largest gradient {largest:e}); the forward is not causal, or a row's padding reaches it"));
        }
    }
    Ok(())
}

/// A reference policy is the policy the run started from, read after the weights have moved: a LoRA adapter freezes it
/// by switching itself off, a full-weight run would need a second copy of every weight. A full-weight run that asks for
/// a reference (`kl_beta > 0`) is refused by name when it is prepared, never scored under the live weights.
fn full_weights_refuse_a_reference<M: Model>(subject: &Subject<M>, seed: u64) -> Result<(), String> {
    let name = subject.name;
    for reference in ReferencePolicy::ALL {
        let mut m = Parameters::DirectWeights.build(subject, BATCH, seed);
        let loss = PgLoss { kl_beta: 0.05, ..config(Estimator::ClippedSurrogate).loss };
        let settings = StreamSettings { step_tokens: GROUP_TOKENS, queue_tokens: GROUPS * GROUP_TOKENS, max_staleness: None, block: SEQ as usize, top_k: None, support: None };
        let feed = RolloutFeed::new(settings, || true, Default::default())?;
        let mut objective = StreamedPolicyGradient::new(feed, PolicyGradientConfig { loss, reference, ..config(Estimator::ClippedSurrogate) }, BATCH as usize)?;
        match Objective::<M>::prepare(&mut objective, &mut m) {
            Err(e) if e.capability == Capability::FrozenReference => {}
            Err(e) => return Err(format!("{name}: a full-weight run asking for the {} reference was refused as \"{e}\", not as a missing frozen reference", reference.name())),
            Ok(()) => return Err(format!("{name}: a full-weight run asking for the {} reference (kl_beta > 0) was accepted, and would score it under the weights it is training", reference.name())),
        }
    }
    Ok(())
}

/// One streamed step of one group on `m` (its first optimiser update at learning rate `lr`, no decay, no clip): the
/// gradients of the tensors named by `parameters` before the update, and `m` after it.
fn one_update<M: Model>(m: &mut M, parameters: Parameters, seed: u64, lr: f32) -> Result<Vec<(String, Vec<f32>)>, String> {
    let examples = groups(ModelConfig::vocab(m.config())).swap_remove(0).examples;
    let grads = step_gradient(m, parameters, examples, seed)?;
    m.adamw_step(1, lr, 0.0, model::Adam { beta1: 0.9, beta2: 0.999, eps: 1e-8 }, None, 1.0);
    m.poll_wait();
    Ok(grads)
}

/// The suffix of an adapter tensor and the adapter site it belongs to.
fn site_of(adapter_tensor: &str, suffix: &str) -> Option<String> {
    adapter_tensor.strip_suffix(suffix).map(str::to_string)
}

/// The one-step equivalence of the two parameterisations: a full-weight policy-gradient step moves each linear by what a
/// step of a full-rank adapter moves it by, when the adapter is the identity.
///
/// The adapter `W + B A` has `A = [I 0]` (rank at least the widest input, so the identity fits at every site) and
/// `B = 0`: its gradient on `B` is the weight gradient `G` with zero columns, `A` has none (`dA = B^T G = 0`), and
/// AdamW without decay moves `B` exactly as it moves a directly trained `W` on `G`, so `B A` after the step is the
/// full-weight step's change of `W`. The check holds the gradients to each other and the updated weights to each other,
/// on a model built at the exact fp32 arithmetic with the same base weights. Only linears with an adapter are compared:
/// the full build moves the rest of the model too, which a step of an adapter cannot.
///
/// # Errors
/// The first site where the two disagree, or a model whose adapters are not plain LoRA pairs at unit scale.
pub fn direct_weights_match_a_full_rank_adapter<M: Model>(subject: &Subject<M>, seed: u64) -> Result<(), String> {
    use model::adapter::kind::{LORA_A, LORA_B};
    const LR: f32 = 1e-2;
    let name = subject.name;
    // The widest input of an adapter site is the rank: a rank-1 build names every site's width by its `A`.
    let probe = build(subject, Some(1), BATCH, seed).0;
    let sites: Vec<(String, usize, usize)> = probe
        .param_names()
        .into_iter()
        .filter_map(|n| site_of(&n, LORA_A).map(|site| (site, probe.read_weight(&n).len())))
        .map(|(site, k)| {
            let n = probe.read_weight(&format!("{site}{LORA_B}")).len();
            (site, n, k)
        })
        .collect();
    drop(probe);
    let rank = sites.iter().map(|&(_, _, k)| k).max().ok_or_else(|| format!("{name}: no adapter site to compare"))? as u32;

    // One base in both builds: the adapter build starts from the full build's initial weights wherever it has the tensor
    // (the family's initialiser may draw the two configurations differently).
    let mut full = Parameters::DirectWeights.build_exact(subject, BATCH, seed);
    let mut init = M::init_weights(&(subject.config)(Some(rank)), seed);
    for (tensor, w) in M::init_weights(&(subject.config)(None), seed) {
        if let Some(slot) = init.get_mut(&tensor) {
            *slot = w;
        }
    }
    let mut adapter = build_exact_from(subject, Some(rank), BATCH, &init);
    for (site, _, k) in &sites {
        let a: Vec<f32> = (0..rank as usize * k).map(|i| if i / k == i % k { 1.0 } else { 0.0 }).collect();
        adapter.write_weight(&format!("{site}{LORA_A}"), &a);
    }
    let start: Vec<(String, Vec<f32>)> = sites.iter().map(|(site, ..)| (site.clone(), full.read_weight(site))).collect();

    let want = one_update(&mut full, Parameters::DirectWeights, seed, LR)?;
    let got = one_update(&mut adapter, Parameters::Adapter, seed, LR)?;
    let largest = |tensors: &[(String, Vec<f32>)]| tensors.iter().flat_map(|(_, g)| g.iter()).fold(0.0f32, |a, &b| a.max(b.abs())).max(1e-12);
    let scale = largest(&want);
    for (site, n, k) in &sites {
        let g = &want.iter().find(|(t, _)| t == site).ok_or_else(|| format!("{name}: {site} has no gradient in the full-weight step"))?.1;
        let gb = &got.iter().find(|(t, _)| *t == format!("{site}{LORA_B}")).ok_or_else(|| format!("{name}: {site} has no adapter gradient"))?.1;
        let (before, w, b) = (&start.iter().find(|(t, _)| t == site).expect("read above").1, full.read_weight(site), adapter.read_weight(&format!("{site}{LORA_B}")));
        let r = rank as usize;
        for i in 0..*n {
            for j in 0..*k {
                let (gw, gadapter) = (g[i * k + j], gb[i * r + j]);
                if (gw - gadapter).abs() > 1e-4 * scale {
                    return Err(format!("{name}: {site}[{i},{j}]: the full-weight gradient is {gw:e}, the identity adapter's is {gadapter:e} (largest gradient {scale:e})"));
                }
                // An entry whose gradient is within rounding of zero has a sign AdamW's first step takes at face value.
                if gw.abs() < 1e-3 * scale {
                    continue;
                }
                let (moved, moved_by_adapter) = (w[i * k + j] - before[i * k + j], b[i * r + j]);
                if (moved - moved_by_adapter).abs() > 1e-3 * LR {
                    return Err(format!("{name}: {site}[{i},{j}]: one full-weight step moves the weight by {moved:e}, one identity-adapter step by {moved_by_adapter:e}"));
                }
            }
        }
    }
    Ok(())
}

/// Run A49 for `subject` as `declares` says it should behave, publishing through `publication` when the architecture
/// serves adapters; `dir` holds the run's state and published files. `seed` draws the weights.
pub fn run_async<M: Model>(subject: &Subject<M>, declares: AsyncDeclares, publication: Option<&Publication<'_>>, dir: &Path, seed: u64) -> Result<AsyncReport, String> {
    let name = subject.name;
    if !declares.online_policy_gradient {
        let why = Verdict::Refused("its trainer declares no policy gradient (ChatTrainer::POLICY_GRADIENT)".to_string());
        return Ok(AsyncReport { online_policy_gradient: why.clone(), score_centring: why.clone(), support_replay: why.clone(), policy_publication: why });
    }
    let parameters = declares.parameters;
    if !subject.declares.token_objectives || (parameters == Parameters::Adapter && !subject.declares.adapters) {
        return Err(format!("{name}: declares the policy gradient but no token objectives {}to train it with", if parameters == Parameters::Adapter { "and adapters " } else { "" }));
    }
    if parameters == Parameters::DirectWeights && (declares.policy_publication || publication.is_some()) {
        return Err(format!("{name}: a full-weight run publishes no adapter: the suite was given a serving bank"));
    }
    match (declares.policy_publication, publication.is_some()) {
        (true, false) => return Err(format!("{name}: declares adapter serving but the suite was given no serving bank to publish to")),
        (false, true) => return Err(format!("{name}: declares no adapter serving but the suite was given a serving bank")),
        _ => {}
    }
    let published = Mutex::new(Vec::new());
    online(subject, parameters, seed, publication, dir, &published)?;
    merged_sessions(subject, parameters, seed)?;
    if parameters == Parameters::DirectWeights {
        full_weights_refuse_a_reference(subject, seed)?;
    }
    let policy_publication = match publication {
        None if parameters == Parameters::DirectWeights => Verdict::Refused("a full-weight version is not an adapter: no bank takes it".to_string()),
        None => Verdict::Refused("it serves no adapters: no bank takes a published version".to_string()),
        Some(_) => {
            let verdicts = published.into_inner().unwrap_or_else(|e| e.into_inner());
            if verdicts.len() != GROUPS {
                return Err(format!("{name}: {} versions were published over {GROUPS} steps", verdicts.len()));
            }
            if let Some(Err(why)) = verdicts.into_iter().find(Result::is_err) {
                return Err(format!("{name}: the serving bank refused a published version: {why}"));
            }
            Verdict::Holds
        }
    };
    let score_centring = score_centring(subject, parameters, seed)?;
    if (score_centring == Verdict::Holds) != subject.declares.sparse_targets {
        return Err(format!("{name}: declares sparse_targets={} and the score-centred check answered {score_centring:?}", subject.declares.sparse_targets));
    }
    let support_replay = support_replay(subject, parameters, seed)?;
    if (support_replay == Verdict::Holds) != subject.declares.sparse_targets {
        return Err(format!("{name}: declares sparse_targets={} and the support-replay check answered {support_replay:?}", subject.declares.sparse_targets));
    }
    Ok(AsyncReport { online_policy_gradient: Verdict::Holds, score_centring, support_replay, policy_publication })
}
