// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for fine-tuning open-weight language
// models of any architecture through one training stack, for its clients. If
// your team needs expertise in wiring a new model family into full-parameter
// and preference training then you can procure our services by sending an
// email to info@swedishembedded.com.

//! The monomorphised entry points of the generic chat fine-tuners.
//!
//! [`ChatFullFineTune`](crate::ChatFullFineTune) and
//! [`PreferenceFineTune`](crate::PreferenceFineTune) are written once; what
//! differs per architecture is `model::finetune::ChatTrainer`. A table row
//! cannot be generic, so [`ChatEntry::of`] instantiates the generic functions
//! below for one trainer and keeps them as function pointers, the way
//! [`crate::study::ArchEntry`] already does for studies. Nothing here names an
//! architecture.

use std::path::{Path, PathBuf};

use data::preference::EncodedTurn;
use gpu_core::select::Dtype;
use model::ops::TierPolicy;
use modelopt::{Budget, EditFit, MeasureFit, ReadLinearsFit, ScoreFit, Progress, PruneFit, PruneReport, PruneWidth, Report, SearchFit, Timing};
use rl::fit::{DistillFit, TeacherFit};
use rl::objective::distill::{DistillConfig, DistillExample};
use model::finetune::{AdapterLineage, CausalLmFit, ChatTrainer, LoraRequest, ModelFit, OptimizerState, PreferenceMargins, ScoredFit};
use model::{FitControl, FitOpts, FitReport};
use rl::fit::{DpoFit, FeedbackFit, PolicyGradientFit};
use rl::objective::feedback::{FeedbackConfig, PackedFeedback};
use rl::objective::dpo::{DpoConfig, PackedPair};
use rl::objective::external::{PolicyGradientConfig, PolicyGradientStats};

/// One preference fine-tune of a LoRA adapter, as the generic trainer takes it.
pub(crate) struct PreferenceJob<'a> {
    pub base: &'a Path,
    pub lora: LoraRequest<'a>,
    pub opts: &'a FitOpts,
    pub dpo: DpoConfig,
    pub pairs: Vec<PackedPair>,
    /// Where the trained adapter is written (unless the run is interrupted).
    pub adapter: &'a Path,
    pub lineage: AdapterLineage<'a>,
    /// Pair sets to score on the resident model, before the first step (their
    /// reference is the starting policy) and after the last; empty when the
    /// family scores the exported adapter instead.
    pub score_sets: Vec<Vec<PackedPair>>,
}

/// One feedback (KTO) fine-tune of a LoRA adapter, as the generic trainer takes it.
pub(crate) struct FeedbackJob<'a> {
    pub base: &'a Path,
    pub lora: LoraRequest<'a>,
    pub opts: &'a FitOpts,
    pub cfg: FeedbackConfig,
    pub examples: Vec<PackedFeedback>,
    /// Where the trained adapter is written (unless the run is interrupted).
    pub adapter: &'a Path,
    pub lineage: AdapterLineage<'a>,
}

/// What a preference run measured on the resident model: one margin list per
/// [`PreferenceJob::score_sets`] entry.
pub(crate) type ResidentMargins = Vec<Vec<f64>>;

/// One supervised or policy-gradient LoRA run on a prepared dataset, with optional held-out scoring around it.
pub(crate) struct LoraJob<'a> {
    pub base: &'a Path,
    pub lora: LoraRequest<'a>,
    pub opts: &'a FitOpts,
    /// The prepared dataset ([`data::chat::prepare_chat_samples`]).
    pub dir: &'a Path,
    /// Train the clipped policy-gradient objective on rollout records instead of the supervised loss.
    pub policy_gradient: Option<PolicyGradientConfig>,
    /// The policy gradient's records arrive while the run goes on, from this feed, instead of from `dir`.
    pub stream: Option<std::sync::Arc<rl::objective::stream_pg::RolloutFeed>>,
    /// Prepared held-out sets scored on the resident model before the first step and after the last.
    pub held_out: &'a [&'a Path],
}

/// One full-parameter run of a family's trainer: the supervised loss on a prepared dataset, or the clipped policy
/// gradient on rollout records (from that dataset or from a feed), over the base's own weights.
pub(crate) struct FullJob<'a> {
    pub base: &'a Path,
    /// The prepared dataset ([`data::chat::prepare_chat_samples`]).
    pub dir: &'a Path,
    pub opts: &'a FitOpts,
    /// Where the trained model is written (unless the run is interrupted).
    pub out: &'a Path,
    pub state: OptimizerState,
    /// Train the clipped policy-gradient objective on rollout records instead of the supervised loss.
    pub policy_gradient: Option<PolicyGradientConfig>,
    /// The policy gradient's records arrive while the run goes on, from this feed, instead of from `dir`.
    pub stream: Option<std::sync::Arc<rl::objective::stream_pg::RolloutFeed>>,
    /// Run the PipeTempo experiment arm's driver over the pipelined build instead of the shared fit loop
    /// ([`model::pipetempo::TempoFit`]).
    pub tempo: Option<model::pipetempo::TempoSpec>,
}

/// What [`FullJob`] produced.
pub(crate) struct FullOutcome {
    pub report: FitReport,
    /// What the policy-gradient objective measured; `None` for a supervised run.
    pub policy_gradient: Option<PolicyGradientStats>,
}

/// Writes the adapter a run trained (consuming it), once the caller knows the lineage to record.
pub(crate) type SaveAdapter = Box<dyn FnOnce(&Path, &AdapterLineage<'_>) -> std::io::Result<()>>;

/// What [`LoraJob`] produced.
pub(crate) struct LoraOutcome {
    pub report: FitReport,
    /// One score per held-out set, in the order given.
    pub scored: Vec<model::ScoredSet>,
    /// What the policy-gradient objective measured; `None` for a supervised run.
    pub policy_gradient: Option<PolicyGradientStats>,
    pub save: SaveAdapter,
}

type LoraFn = for<'j, 'c> fn(LoraJob<'j>, FitControl<'c>) -> std::io::Result<LoraOutcome>;
/// [`ChatTrainer::export_checkpoint`]: the trained file, the tokenizer directory, the checkpoint directory, the adapter to fold in, and the keep-going callback.
type ExportFn = fn(&Path, &Path, &Path, Option<&Path>, &mut dyn FnMut() -> bool) -> Result<(), String>;
type FullFn = for<'j, 'c> fn(FullJob<'j>, FitControl<'c>) -> std::io::Result<FullOutcome>;
type PreferenceFn = for<'j, 'c> fn(PreferenceJob<'j>, FitControl<'c>) -> std::io::Result<(FitReport, ResidentMargins)>;
/// The run's report and, after a completed run, each training example's log-ratio against the starting policy (`None`
/// for an example the run never drew).
type FeedbackFn = for<'j, 'c> fn(FeedbackJob<'j>, FitControl<'c>) -> std::io::Result<(FitReport, Vec<Option<f32>>)>;
type MarginsFn = fn(&Path, Option<&Path>, &Path, &[(EncodedTurn, EncodedTurn)], u32, gpu_core::select::Dtype) -> Option<PreferenceMargins>;
type SearchFn = for<'j> fn(SearchJob<'j>, &mut dyn FnMut(Progress)) -> std::io::Result<Report>;

/// One weight precision search of a base, on a prepared dataset.
pub(crate) struct SearchJob<'a> {
    pub base: &'a Path,
    /// The prepared dataset: its train split calibrates, its validation split measures.
    pub dir: &'a Path,
    pub opts: &'a FitOpts,
    pub tiers: &'a [Dtype],
    pub budget: Budget,
    pub timing: Option<Timing<'a>>,
    pub frontier_points: usize,
}
/// An adapter to apply: its file, rank and alpha.
pub(crate) type AdapterArg<'a> = Option<(&'a Path, u32, f32)>;
type MeasureFn = fn(&Path, &Path, &FitOpts, &TierPolicy, AdapterArg<'_>) -> std::io::Result<f64>;
type ServedFn = fn(&Path, &TierPolicy, Option<&Path>, &Path, &FitOpts) -> Option<std::io::Result<f64>>;
type PruneFn = for<'j> fn(PruneJob<'j>, &mut dyn FnMut(Progress)) -> std::io::Result<PruneReport>;

/// One structured pruning of a base, on a prepared dataset, the narrower
/// model written to `out`.
pub(crate) struct PruneJob<'a> {
    pub base: &'a Path,
    pub dir: &'a Path,
    pub opts: &'a FitOpts,
    pub width: PruneWidth,
    pub out: &'a Path,
}

type TeacherFn = fn(&Path, &Path, &FitOpts, usize) -> std::io::Result<Vec<DistillExample>>;
/// Each document's loss and gradient utility against a target ([`crate::DocumentUtility`]) on the full-parameter build.
type UtilityFn = fn(&Path, &FitOpts, crate::utility_fit::UtilityJob) -> std::io::Result<crate::utility_fit::DocumentUtilityReport>;
/// The per-token log-probabilities of batches of `(tokens, targets)` rows ([`crate::TextScoring`]) on the full-parameter
/// build, one vector per batch.
type ScoreTextsFn = fn(&Path, &FitOpts, &[(Vec<u32>, Vec<u32>)]) -> std::io::Result<Vec<Vec<f32>>>;
/// A mechanistic probe pass ([`crate::MechanisticProbing`]) of a set on the full-parameter build, CKA against a
/// reference sketch when one is given.
type ProbeFn = fn(&Path, &FitOpts, &model::probes::ProbeSet, model::probes::ProbeOpts, Option<&model::probes::RepresentationSketch>) -> std::io::Result<(model::probes::ProbeReport, model::probes::RepresentationSketch)>;
/// The top-K distributions the base with an adapter applied (its file, rank and alpha) gives a prepared dataset's
/// train split, over a frozen base at a tier policy.
type AdapterTeacherFn = fn(&Path, &Path, &FitOpts, usize, (&Path, u32, f32), &TierPolicy) -> std::io::Result<Vec<DistillExample>>;
type DistillFn = for<'j, 'c> fn(DistillJob<'j>, FitControl<'c>) -> std::io::Result<FitReport>;

/// One direct edit of a base: the request, and the batch shape (`opts`) the model is built for.
pub(crate) struct EditJob<'a> {
    pub base: &'a Path,
    /// How the frozen base is held: fp32, or a narrower tier with the edited projections at fp32 (which the edit
    /// reads and writes in place).
    pub held: &'a TierPolicy,
    pub opts: &'a FitOpts,
    pub request: modelopt::edit::EditRequest<'a>,
}
/// The edit, and the most device memory its build held ([`modelopt::fit::EditFit::peak_bytes`]).
type EditFn = for<'j> fn(EditJob<'j>, &mut dyn FnMut(modelopt::edit::Progress)) -> std::io::Result<(modelopt::edit::Edited, Option<u64>)>;
/// How a checkpoint scores associations, on the LoRA build over its frozen base held as the policy says: `(base,
/// held, opts, associations, shape, erase_prob)`.
type ScoreFn = fn(&Path, &TierPolicy, &FitOpts, &[modelopt::edit::Association], modelopt::edit::batch::Shape, f64) -> std::io::Result<modelopt::edit::ScoreReport>;
/// Every adapter site's weight of a checkpoint, in the architecture's own names.
type ReadLinearsFn = fn(&Path, &FitOpts) -> std::io::Result<Vec<(model::adapter::LinearSite, Vec<f32>)>>;
/// One distillation of a LoRA adapter over a frozen base held at `lora.base`.
pub(crate) struct DistillJob<'a> {
    pub base: &'a Path,
    pub lora: LoraRequest<'a>,
    /// Rows of one example each, `block_size` the longest example.
    pub opts: &'a FitOpts,
    pub examples: Vec<DistillExample>,
    /// Where the trained adapter is written (unless the run is interrupted).
    pub adapter: &'a Path,
    pub lineage: AdapterLineage<'a>,
}

/// [`ChatTrainer::base_shape`]: `(parameters, layers, width)` of a base, or `None` when the trainer declares none.
pub(crate) type BaseShapeFn = fn(&Path) -> Result<Option<(u64, u64, u64)>, String>;

/// [`ChatTrainer::lora_demands`]: a family's own plan of a LoRA run on a card, or `None` when it declares none.
pub(crate) type LoraDemandsFn = fn(&Path, u32, u32, u64) -> Result<Option<(Vec<model::memplan::Demand>, String)>, String>;

/// What the SDK's full-parameter and preference fine-tuners need of one
/// architecture, resolved once per table row.
#[derive(Clone, Copy)]
pub(crate) struct ChatEntry {
    /// The architecture the trainer names itself by in its refusals.
    pub model: &'static str,
    pub checkpoint_path: fn(&Path, &Path) -> PathBuf,
    pub vocab: fn(&Path) -> Result<usize, String>,
    /// `(parameters, layers, width)` of a base, for the automatic base-tier choice; `None` when the trainer declares
    /// none ([`ChatTrainer::base_shape`]).
    pub base_shape: BaseShapeFn,
    /// The family's own plan of a LoRA run on a card ([`ChatTrainer::lora_demands`]).
    pub lora_demands: LoraDemandsFn,
    pub full: FullFn,
    pub export: ExportFn,
    pub preference: PreferenceFn,
    pub feedback: FeedbackFn,
    pub margins: MarginsFn,
    /// The frozen-base formats the family's LoRA trainer holds.
    pub lora_bases: model::policy::TrainBases,
    /// The family scores the exported adapter ([`Self::margins`]) rather than the resident model.
    pub scores_exported_pairs: bool,
    /// The family runs the policy-gradient objective ([`ChatTrainer::POLICY_GRADIENT`]).
    pub policy_gradient: bool,
    /// The family trains and saves base tensors beside the adapter ([`ChatTrainer::MODULES_TO_SAVE`]).
    pub modules_to_save: bool,
    /// A supervised or policy-gradient LoRA run, with held-out scoring around it.
    pub lora: LoraFn,
    /// The parameter count of a validated config, for a from-scratch initialization ([`ChatTrainer::init_params`]).
    pub init_params: fn(&serde_json::Value) -> Result<u64, String>,
    /// A randomly initialised checkpoint of a config, written into a directory ([`ChatTrainer::init_checkpoint`]).
    pub init_checkpoint: fn(&serde_json::Value, &model::init_spec::InitSpec, u64, &Path) -> Result<model::init_spec::InitManifest, String>,
    /// The family declares from-scratch initialization.
    pub declares_init: bool,
    /// The weight formats the family's serving engine holds per linear.
    pub served_weights: &'static [Dtype],
    /// The family's trainer cuts its model into the stage count a run asks for (`FitOpts::stages`).
    pub pipelined: bool,
    /// The family's model trains with native sparse attention on request (`FitOpts::native_sparse`).
    pub native_sparse: bool,
    /// The family's model chooses its depth by exit gates and takes an exit-entropy weight ([`ChatTrainer::EXIT_GATES`]).
    pub exit_gates: bool,
    /// The family's trainer forces a looped model to fewer passes on request ([`ChatTrainer::LOOP_FORCING`]).
    pub loop_forcing: bool,
    /// The family's model skips LM-head chunks without a supervised token on request ([`ChatTrainer::HEAD_SKIPPING`]).
    pub head_skipping: bool,
    /// The family's model splits its routed experts over an expert group on request ([`ChatTrainer::EXPERT_PARALLEL`]).
    pub expert_parallel: bool,
    /// The research options a checkpoint builds into the model, by configuration name ([`ChatTrainer::build_options`]).
    pub build_options: fn(&Path) -> Result<serde_json::Value, String>,
    /// What the family's full fine-tune runs of a train precision ([`ChatTrainer::TRAIN_PRECISION`]): checked before
    /// a run is queued as well as when its trainer starts.
    pub train_precision: model::TrainPrecisionSupport,
    /// The weight precision search over the trainable build of a base, on a prepared dataset.
    pub search: SearchFn,
    /// The held-out loss of a base built with its linears at a tier policy, on the deployed kernels, with an
    /// adapter applied when one is given.
    pub measure: MeasureFn,
    /// The held-out loss of a base at a tier policy through the family's serving engine, where it has one.
    pub served: ServedFn,
    /// Structured pruning of the base's prunable dimensions, the narrower model saved.
    pub prune: PruneFn,
    /// The top-K distributions the base (fp32, trainable build) gives a prepared dataset's train split.
    pub teacher: TeacherFn,
    /// [`crate::DocumentUtility`]: every family with a full-parameter trainer runs it.
    pub utility: UtilityFn,
    /// [`crate::TextScoring`]: every family with a full-parameter trainer that reads out per-token log-probabilities.
    pub score_texts: ScoreTextsFn,
    /// [`crate::MechanisticProbing`]: every family with a full-parameter trainer whose model offers probe seams.
    pub probe: ProbeFn,
    /// The same, with an adapter applied to the base: the teacher of a distillation from a trained policy.
    pub adapter_teacher: AdapterTeacherFn,
    /// A LoRA adapter distilled from teacher examples over a frozen base at a tier policy.
    pub distill: DistillFn,
    /// A direct edit of the base's weights (associations written by a constrained solve), on its trainable build.
    pub edit: EditFn,
    /// Every adapter site's weight of a checkpoint, read on the LoRA build over its fp32 frozen base.
    pub read_linears: ReadLinearsFn,
    /// How a checkpoint scores associations, nothing changed.
    pub score: ScoreFn,
}

impl ChatEntry {
    pub(crate) const fn of<T: ChatTrainer + 'static>() -> ChatEntry where T::Trained: 'static {
        ChatEntry {
            model: T::LORA_BASES.model,
            checkpoint_path: T::checkpoint_path,
            vocab: T::vocab,
            base_shape: T::base_shape,
            lora_demands: T::lora_demands,
            full: full::<T>,
            export: T::export_checkpoint,
            preference: preference::<T>,
            feedback: feedback::<T>,
            margins: T::preference_margins,
            lora_bases: T::LORA_BASES,
            scores_exported_pairs: T::SCORES_EXPORTED_PAIRS,
            policy_gradient: T::POLICY_GRADIENT,
            modules_to_save: T::MODULES_TO_SAVE,
            lora: lora::<T>,
            init_params: T::init_params,
            init_checkpoint: T::init_checkpoint,
            declares_init: T::FROM_SCRATCH,
            served_weights: T::SERVED_WEIGHTS,
            pipelined: T::PIPELINED,
            native_sparse: T::NATIVE_SPARSE,
            exit_gates: T::EXIT_GATES,
            loop_forcing: T::LOOP_FORCING,
            head_skipping: T::HEAD_SKIPPING,
            expert_parallel: T::EXPERT_PARALLEL,
            build_options: T::build_options,
            train_precision: T::TRAIN_PRECISION,
            search: search::<T>,
            measure: measure::<T>,
            served: model::finetune::served_loss::<T>,
            prune: prune::<T>,
            teacher: teacher::<T>,
            utility: utility::<T>,
            score_texts: score_texts::<T>,
            probe: probe::<T>,
            adapter_teacher: adapter_teacher::<T>,
            distill: distill::<T>,
            edit: edit::<T>,
            read_linears: read_linears::<T>,
            score: score::<T>,
        }
    }
}

/// The supervised loss or the clipped policy gradient over the family's full-parameter build. A policy gradient the
/// family does not declare ([`ChatTrainer::POLICY_GRADIENT`]) is refused by name before the base is opened.
fn full<T: ChatTrainer>(job: FullJob<'_>, control: FitControl<'_>) -> std::io::Result<FullOutcome> {
    let FullJob { base, dir, opts, out, state, policy_gradient, stream, tempo } = job;
    if let Some(spec) = tempo {
        if policy_gradient.is_some() || stream.is_some() {
            return Err(unsupported::<T>("the PipeTempo arm over rollout records"));
        }
        let mut fit = model::pipetempo::TempoFit { dir, opts, spec, out: Some(out), control: Some(control) };
        let (report, _) = model::finetune::fit_full_with::<T>(base, opts, state, out, &mut fit)?;
        return Ok(FullOutcome { report, policy_gradient: None });
    }
    let Some(config) = policy_gradient else {
        let report = model::finetune::fit_full::<T>(base, dir, opts, out, state, control)?;
        return Ok(FullOutcome { report, policy_gradient: None });
    };
    if !T::POLICY_GRADIENT {
        return Err(unsupported::<T>("policy-gradient training on rollouts"));
    }
    let source = match &stream {
        Some(feed) => rl::fit::RolloutSource::Stream(std::sync::Arc::clone(feed)),
        None => rl::fit::RolloutSource::Prepared(dir),
    };
    let mut fit = PolicyGradientFit::over(source, config, opts, control).saving_to(out);
    let (report, _) = model::finetune::fit_full_with::<T>(base, opts, state, out, &mut fit)?;
    Ok(FullOutcome { report, policy_gradient: Some(fit.into_stats().unwrap_or_default()) })
}

fn unsupported<T: ChatTrainer>(what: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::Unsupported, format!("{}: {what} is not wired for this architecture's trainer", T::LORA_BASES.model))
}

/// The supervised loss or the clipped policy gradient over the family's LoRA build, scored on `job.held_out` around
/// it. A request the family does not declare ([`ChatTrainer::POLICY_GRADIENT`], [`ChatTrainer::SCORES_HELD_OUT`]) is
/// refused by name before the base is opened.
fn lora<T: ChatTrainer + 'static>(job: LoraJob<'_>, control: FitControl<'_>) -> std::io::Result<LoraOutcome> {
    if job.policy_gradient.is_some() && !T::POLICY_GRADIENT {
        return Err(unsupported::<T>("policy-gradient training on rollouts"));
    }
    if !job.lora.modules_to_save.is_empty() && !T::MODULES_TO_SAVE {
        return Err(unsupported::<T>("training base tensors in full beside the adapter (modules_to_save)"));
    }
    if !job.held_out.is_empty() && !T::SCORES_HELD_OUT {
        return Err(unsupported::<T>("scoring held-out sets before and after the run"));
    }
    let continuing = job.lora.continue_from.is_some();
    // The group the run reduces over, when it is a rank of one: the held-out sets are scored once and shared.
    let sync = control.grad_sync;
    fn run<T: ChatTrainer + 'static, F: ModelFit>(job: &LoraJob<'_>, inner: &mut F, continuing: bool, sync: Option<model::GradSync<'_>>) -> std::io::Result<(FitReport, Vec<model::ScoredSet>, SaveAdapter)> {
        let mut scored = ScoredFit::new(inner, job.held_out, job.opts, continuing, sync);
        let (report, trained) = T::train_lora(job.base, &job.lora, job.opts, &mut scored)?;
        let sets = scored.into_scored();
        let save: SaveAdapter = Box::new(move |path, lineage| T::save_adapter(&trained, path, lineage));
        Ok((report, sets, save))
    }
    match job.policy_gradient {
        Some(config) => {
            let source = match &job.stream {
                Some(feed) => rl::fit::RolloutSource::Stream(std::sync::Arc::clone(feed)),
                None => rl::fit::RolloutSource::Prepared(job.dir),
            };
            let mut fit = PolicyGradientFit::over(source, config, job.opts, control);
            let (report, scored, save) = run::<T, _>(&job, &mut fit, continuing, sync)?;
            Ok(LoraOutcome { report, scored, policy_gradient: Some(fit.into_stats().unwrap_or_default()), save })
        }
        None => {
            let mut fit = CausalLmFit { dir: job.dir, opts: job.opts, out: None, control: Some(control) };
            let (report, scored, save) = run::<T, _>(&job, &mut fit, continuing, sync)?;
            Ok(LoraOutcome { report, scored, policy_gradient: None, save })
        }
    }
}

fn preference<T: ChatTrainer>(job: PreferenceJob<'_>, control: FitControl<'_>) -> std::io::Result<(FitReport, ResidentMargins)> {
    let mut fit = DpoFit::new(job.dpo, job.pairs, job.score_sets, job.opts, control);
    let (report, trained) = T::train_lora(job.base, &job.lora, job.opts, &mut fit)?;
    if !report.interrupted {
        T::save_adapter(&trained, job.adapter, &job.lineage).map_err(|e| std::io::Error::new(e.kind(), format!("{}: saving the adapter: {e}", job.adapter.display())))?;
    }
    Ok((report, fit.into_margins()))
}

fn feedback<T: ChatTrainer>(job: FeedbackJob<'_>, control: FitControl<'_>) -> std::io::Result<(FitReport, Vec<Option<f32>>)> {
    let mut fit = FeedbackFit::new(job.cfg, job.examples, job.opts, control);
    let (report, trained) = T::train_lora(job.base, &job.lora, job.opts, &mut fit)?;
    if !report.interrupted {
        T::save_adapter(&trained, job.adapter, &job.lineage).map_err(|e| std::io::Error::new(e.kind(), format!("{}: saving the adapter: {e}", job.adapter.display())))?;
    }
    Ok((report, fit.into_logratios()))
}

/// The search runs on the full-parameter build (the estimate needs every
/// linear's gradient), with the optimizer state on the host since no step is
/// taken.
fn search<T: ChatTrainer>(job: SearchJob<'_>, on_progress: &mut dyn FnMut(Progress)) -> std::io::Result<Report> {
    let SearchJob { base, dir, opts, tiers, budget, timing, frontier_points } = job;
    let mut fit = SearchFit { dir, opts, tiers, budget, on_progress, timing, frontier_points, report: None };
    T::train_full(base, opts, OptimizerState::HostOffload, &mut fit)?;
    fit.report.ok_or_else(|| std::io::Error::other("the weight search did not run"))
}

/// The base built as a LoRA trainer over a frozen base at `tiers`: the family's
/// own per-leaf build on its deployed kernels. A fresh adapter is a zero delta,
/// so the loss measured is the base's at those tiers; `adapter` continues a
/// trained one instead, so the loss is the base's with it.
fn measure<T: ChatTrainer>(base: &Path, dir: &Path, opts: &FitOpts, tiers: &TierPolicy, adapter: AdapterArg<'_>) -> std::io::Result<f64> {
    let mut fit = MeasureFit { dir, opts, loss: None };
    let (continue_from, rank, alpha) = adapter.map_or((None, 1, 1.0), |(path, rank, alpha)| (Some(path), rank, alpha));
    T::train_lora(base, &LoraRequest { rank, alpha, continue_from, base: tiers, modules_to_save: &[] }, opts, &mut fit)?;
    fit.loss.ok_or_else(|| std::io::Error::other("the measurement did not run"))
}

/// Pruning ranks channels by gradients, so it runs on the full-parameter
/// build; no step is taken, so its optimizer state stays on the host.
fn prune<T: ChatTrainer>(job: PruneJob<'_>, on_progress: &mut dyn FnMut(Progress)) -> std::io::Result<PruneReport> {
    let PruneJob { base, dir, opts, width, out } = job;
    let mut fit = PruneFit { dir, opts, width, out, on_progress, report: None };
    T::train_full(base, opts, OptimizerState::HostOffload, &mut fit)?;
    fit.report.ok_or_else(|| std::io::Error::other("the pruning did not run"))
}

/// The teacher is the base itself, built trainable in fp32 (the build every
/// family offers); no step is taken, so its optimizer state stays on the host.
fn teacher<T: ChatTrainer>(base: &Path, dir: &Path, opts: &FitOpts, k: usize) -> std::io::Result<Vec<DistillExample>> {
    let mut fit = TeacherFit { dir, opts, k, examples: Vec::new() };
    T::train_full(base, opts, OptimizerState::HostOffload, &mut fit)?;
    Ok(fit.examples)
}

/// The measurement runs on the full-parameter build, which every family offers; no step is taken, so its optimizer
/// state stays on the host.
fn utility<T: ChatTrainer>(base: &Path, opts: &FitOpts, job: crate::utility_fit::UtilityJob) -> std::io::Result<crate::utility_fit::DocumentUtilityReport> {
    let mut fit = crate::utility_fit::UtilityFit { job, report: None };
    T::train_full(base, opts, OptimizerState::HostOffload, &mut fit)?;
    fit.report.ok_or_else(|| std::io::Error::other("the measurement did not run"))
}

fn score_texts<T: ChatTrainer>(base: &Path, opts: &FitOpts, batches: &[(Vec<u32>, Vec<u32>)]) -> std::io::Result<Vec<Vec<f32>>> {
    let mut fit = crate::score_fit::ScoreFit { batches, logprobs: Vec::new() };
    T::train_full(base, opts, OptimizerState::HostOffload, &mut fit)?;
    Ok(fit.logprobs)
}

fn probe<T: ChatTrainer>(base: &Path, opts: &FitOpts, set: &model::probes::ProbeSet, probe_opts: model::probes::ProbeOpts, reference: Option<&model::probes::RepresentationSketch>) -> std::io::Result<(model::probes::ProbeReport, model::probes::RepresentationSketch)> {
    let mut fit = crate::probe_fit::ProbeFit { set, opts: probe_opts, reference, measured: None };
    T::train_full(base, opts, OptimizerState::HostOffload, &mut fit)?;
    fit.measured.ok_or_else(|| std::io::Error::other("the probe pass did not run"))
}

/// The teacher is the base with the adapter applied, the LoRA build over a frozen base at `tiers`; no step is taken.
fn adapter_teacher<T: ChatTrainer>(base: &Path, dir: &Path, opts: &FitOpts, k: usize, adapter: (&Path, u32, f32), tiers: &TierPolicy) -> std::io::Result<Vec<DistillExample>> {
    let mut fit = TeacherFit { dir, opts, k, examples: Vec::new() };
    let (path, rank, alpha) = adapter;
    T::train_lora(base, &LoraRequest { rank, alpha, continue_from: Some(path), base: tiers, modules_to_save: &[] }, opts, &mut fit)?;
    Ok(fit.examples)
}

/// An edit needs the gradient of the residual stream through the layers above the edited ones, never a weight's: it
/// runs on the LoRA build over a frozen base (no weight gradient held) with a rank-1 adapter that stays zero, the
/// edited projections held at fp32 so they are written in place.
fn edit<T: ChatTrainer>(job: EditJob<'_>, on_progress: &mut dyn FnMut(modelopt::edit::Progress)) -> std::io::Result<(modelopt::edit::Edited, Option<u64>)> {
    let EditJob { base, held, opts, request } = job;
    let mut fit = EditFit { request, on_progress, edited: None, peak_bytes: None };
    T::train_lora(base, &LoraRequest { rank: 1, alpha: 1.0, continue_from: None, base: held, modules_to_save: &[] }, opts, &mut fit)?;
    let edited = fit.edited.ok_or_else(|| std::io::Error::other("the edit did not run"))?;
    Ok((edited, fit.peak_bytes))
}

/// The checkpoint `base` held as a frozen base (a rank-1 adapter that stays zero), scored on `associations`.
fn score<T: ChatTrainer>(base: &Path, held: &TierPolicy, opts: &FitOpts, associations: &[modelopt::edit::Association], shape: modelopt::edit::batch::Shape, erase_prob: f64) -> std::io::Result<modelopt::edit::ScoreReport> {
    let mut fit = ScoreFit { associations, shape, erase_prob, scored: None };
    T::train_lora(base, &LoraRequest { rank: 1, alpha: 1.0, continue_from: None, base: held, modules_to_save: &[] }, opts, &mut fit)?;
    fit.scored.ok_or_else(|| std::io::Error::other("the scoring did not run"))
}

/// The checkpoint `base` held as an fp32 frozen base (a rank-1 adapter that stays zero), its linears read out.
fn read_linears<T: ChatTrainer>(base: &Path, opts: &FitOpts) -> std::io::Result<Vec<(model::adapter::LinearSite, Vec<f32>)>> {
    let mut fit = ReadLinearsFit::default();
    let fp32 = TierPolicy::uniform(Dtype::F32);
    T::train_lora(base, &LoraRequest { rank: 1, alpha: 1.0, continue_from: None, base: &fp32, modules_to_save: &[] }, opts, &mut fit)?;
    Ok(fit.linears)
}

fn distill<T: ChatTrainer>(job: DistillJob<'_>, control: FitControl<'_>) -> std::io::Result<FitReport> {
    let mut fit = DistillFit::new(DistillConfig { seq_len: job.opts.block_size as usize }, job.examples, job.opts, control);
    let (report, trained) = T::train_lora(job.base, &job.lora, job.opts, &mut fit)?;
    if !report.interrupted {
        T::save_adapter(&trained, job.adapter, &job.lineage).map_err(|e| std::io::Error::new(e.kind(), format!("{}: saving the adapter: {e}", job.adapter.display())))?;
    }
    Ok(report)
}
