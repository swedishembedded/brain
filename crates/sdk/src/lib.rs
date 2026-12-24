// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `brain` -- the public, embeddable SDK facade over brain's model backends.
//!
//! One pipeline per capability (image, text, vision, audio, video, forecast,
//! and the rest listed under Features below). Each resolves its model through
//! `crates/loader` (the same resolver the per-model programs use, never a
//! parallel path) and builds a real, resident pipeline, with no CLI binary,
//! no capability-dispatch machinery, and no environment variable required in
//! the loop. [`ImagePipeline`] is the example:
//!
//! ```no_run
//! let mut pipe = brain::ImagePipeline::from_pretrained("black-forest-labs/FLUX.2-klein-9B")?;
//! pipe.generate("a lighthouse at dusk")?.save("out.png")?;
//! # Ok::<(), brain::Error>(())
//! ```
//!
//! `use brain::ImagePipeline;` is the whole point of this crate's name --
//! see `Cargo.toml` for why `brain` (not `brain-sdk`) is this workspace's
//! one deliberate exception to its `brain-<short>` package-naming
//! convention.
//!
//! ## Features
//!
//! This crate is the workspace's feature vocabulary. Name the **surfaces** you
//! use and you get their dependencies and nothing else:
//!
//! ```toml
//! brain = { version = "1", features = ["image"] }
//! ```
//!
//! | feature | what it adds |
//! |---|---|
//! | `image` | [`ImagePipeline`], [`Image`] -- text-to-image and image editing; [`UpscalePipeline`] -- super-resolution; [`RestorePipeline`] -- blind face restoration |
//! | `creature` | [`Creature`], [`View`] -- a connectome running a body, and a window onto it |
//! | `forecast` | [`ForecastPipeline`] -- time-series forecasting (kronos, timesfm3) |
//! | `text` | [`TextGenerationPipeline`] -- text generation (Qwen3, Ripple, Qwen3.5 and Qwen3.5-MoE, from a local checkpoint path or a hub id); [`ChatPipeline`] -- multi-turn chat with tool calling, streaming and cancellation on the same model, optionally with a LoRA adapter; [`EmbeddingPipeline`]'s Qwen3/LFM2.5-Encoder backends (long-context text embedding); [`EmbeddingTrainer`] -- contrastive training of a frozen-backbone projection head; [`EncoderFineTuner`] -- full-encoder contrastive fine-tuning (LFM2.5-Encoder only, via its seeded backward pass) |
//! | `text-only` | everything `text` adds except the Qwen3.5 and Qwen3.5-MoE generation backends, whose crates carry the Qwen3-VL vision stack; a Qwen3.5 checkpoint is refused by name |
//! | `study` | [`ChatFineTune`], [`score_chat`] -- LoRA fine-tuning of a Qwen3 chat model (fresh or continuing an adapter, with replay, progress, cancellation and exact resume) and its held-out score; [`ChatFullFineTune`], [`merge_adapter`] -- full-parameter fine-tuning of the same models into a checkpoint directory that is a base like any other, and folding an adapter into the weights it targets; [`PreferenceFineTune`], [`score_preference`] -- DPO (preference) LoRA fine-tuning of the same models on `generic-preference-v1` chosen/rejected pairs against a frozen reference, with the same guarantees, and its preference score; [`FeedbackFineTune`] -- KTO on `generic-feedback-v1` desirable and undesirable completions; [`DistillFineTune`] -- an adapter distilled from the same base's top-K distributions, on its own or with an adapter; [`DocumentStudy`] -- teaching a model documents behind a gate; [`GgufExport`] -- a checkpoint written as a quantized GGUF |
//! | `vision` | [`EmbeddingPipeline`] -- text embedding (CLIP); [`DetectionPipeline`] -- object detection (YOLOv8, YOLOv5); [`SegmentPipeline`] -- promptable segmentation (SAM 2.1); [`DepthPipeline`] -- monocular depth (ZipDepth); [`GroundingPipeline`] -- open-vocabulary visual grounding (Florence-2); [`PerceptionPipeline`] -- structured perception, describe and form extraction (Mirage); named for the `brain_arch::Domain` they resolve under, not the capability, since there is no `Embedding`/`Detection`/`Segmentation`/`Depth`/`Grounding` domain |
//! | `audio` | [`TranscribePipeline`] -- speech-to-text (qwen3-asr, offline); [`TtsPipeline`] -- text-to-speech (Qwen3-TTS: speak/clone_voice/design; CosyVoice: clone_voice); [`MusicPipeline`] -- lyrics+caption-to-song (MiniMax Music 3) |
//! | `video` | [`VideoPipeline`] -- text-to-video (Wan2.1 T2V) |
//! | `multimodal` | [`VisionLanguagePipeline`] -- vision-language (Qwen3-VL: 1-8 images + text in, text out) |
//! | `three-d` | [`Reconstruction`] -- photographs of a static scene to a 3D Gaussian Splatting scene and the camera of every photograph (structure from motion, then the fit; no weights) |
//! | `full` | every surface; this is `default` |
//!
//! `device` and `resolve` are infrastructure tiers that a surface selects for
//! you ([`Device`], [`DType`]); name a surface, not a tier. Features select
//! code and never carry values -- per-instance configuration is a builder
//! argument ([`ImagePipelineBuilder`]), never a feature name.
//!
//! ## Resource safety
//!
//! This crate is an in-process library, not a server: unlike
//! `crates/apiserve`/`crates/dbus`, it has no admission control, request
//! queue, or concurrency limit of its own -- the "resource safety &
//! backpressure" discipline those network-facing surfaces are held to does
//! not apply the same way to an in-process call. Each
//! `ImagePipeline` you build holds real, multi-gigabyte GPU/host memory for
//! as long as it lives; building several concurrently (or handing untrusted
//! callers direct control over how many get built, or over
//! [`ImageGenerationOptions`]'s `steps`/size, which are NOT range-checked
//! here -- see that type's own doc) is entirely this crate's caller's
//! responsibility to bound, exactly as it is a caller's responsibility to
//! bound any other in-process allocation. A service built ON TOP of this
//! crate that accepts requests from an untrusted network needs its own
//! admission/backpressure layer in front of it -- this crate does not, and
//! is not meant to, provide one.
//!
//! Swedish Embedded AB implements client-embeddable model inference for its
//! clients -- turning an internal research pipeline into a small, stable
//! library surface a product can link directly, with no CLI process and no
//! capability-dispatch server in the loop. If your team needs an SDK facade
//! over its own model stack, you can procure our services by sending an
//! email to info@swedishembedded.com.

/// Command-line option groups every application built on brain can compose -
/// see [`options`]. The mechanism and the hardware selection are shared with
/// the `brain` binary itself, so `--device` means one thing everywhere.
pub mod build;
pub mod options;

/// The seed of a run whose caller gave none: random, and printed so the run
/// can be reproduced. Every default seed in brain draws from here.
pub use seed::random_seed;

/// A window and a canvas for a sample application - see [`viewport`]. Not a
/// model surface: it is how a run SHOWS what it is doing, on a desk or as a
/// PNG from a machine with no display.
#[cfg(feature = "viewport")]
pub use viewport;

#[cfg(feature = "audio")]
mod asr;
#[cfg(feature = "auto")]
mod auto;
#[cfg(feature = "creature")]
mod creature;
#[cfg(feature = "vision")]
mod depth;
#[cfg(feature = "vision")]
mod detect;
#[cfg(feature = "device")]
mod device;
#[cfg(feature = "device")]
pub use device::{gpu_memory, select_backend, GpuMemory};
mod error;
#[cfg(any(feature = "vision", feature = "text-only"))]
mod embedding;
#[cfg(feature = "text-only")]
mod embed_train;
#[cfg(feature = "text-only")]
mod embed_finetune;
#[cfg(feature = "forecast")]
mod forecast;
#[cfg(feature = "vision")]
mod ground;
#[cfg(feature = "imagetype")]
mod image;
#[cfg(feature = "vision")]
mod perception;
#[cfg(feature = "image")]
mod pipeline;
#[cfg(feature = "audio")]
mod music;
/// `brain::DecisionPipeline` - calibrated probabilities over options supplied
/// per request. Its own surface because its output space lives in the CALL,
/// which no generative pipeline's shape can express.
/// `brain::TimelineModel` - risk over time from irregular records (horizon).
#[cfg(feature = "timeline")]
pub mod timeline;
#[cfg(feature = "timeline")]
pub use timeline::{
    NextEvent as TimelineNextEvent, Prediction as TimelinePrediction, TimelineModel, TimelineReport,
    TimelineSpec, TimelineEnsemble,
};
/// Survival estimation and time-to-event evaluation arithmetic.
#[cfg(feature = "timeline")]
pub use survival;
#[cfg(feature = "decision")]
pub mod decision;
#[cfg(feature = "decision")]
pub use decision::{Choice, ChoiceCase, DecisionPipeline, DecisionPipelineBuilder, TrainSpec, DEFAULT_TRAIN_BATCH};
/// Training a decision head on outcome-labelled examples and writing a
/// checkpoint with its lineage: the run behind `brain decide train`.
#[cfg(feature = "decision")]
pub mod decision_run;
/// The decision-model lifecycle (`train`, `eval`, `promote`, `rollback`,
/// `inspect`) as the served actions of `brain/decision`.
#[cfg(feature = "decision")]
pub mod decision_actions;

/// Learning to reach a known goal state by retracing random walks away from
/// it - a policy rolled out with one forward pass per action and no search.
///
/// Re-exported whole rather than wrapped: a caller supplies its own
/// `StateSpace`, so there is no pipeline here to hide behind a facade, and a
/// partial re-export would just mean the sample importing half a crate.
#[cfg(feature = "decision")]
pub use solve;

/// Teaching a model a batch of documents, and gating whether it learned them.
/// Its own surface because the unit is a STUDY - train, score against a
/// pre-registered bar, run a null-gate control beside it, publish only on a
/// promote - which no inference pipeline's shape can express.
#[cfg(feature = "study")]
pub mod chat_dataset;
#[cfg(feature = "study")]
pub mod study;
#[cfg(feature = "study")]
mod chat_trainer;
#[cfg(feature = "study")]
mod data_parallel;
#[cfg(feature = "study")]
mod finetune;
#[cfg(feature = "study")]
mod micro_batch;
#[cfg(feature = "study")]
mod rollout_stream;
#[cfg(feature = "study")]
pub use rollout_stream::{RolloutStream, RolloutStreamSpec, StreamRefusal, MAX_STREAM_RECORDS, OPEN_ENDED_STREAM_STEPS, STREAM_MAX_WARMUP};
#[cfg(feature = "study")]
pub use rl::objective::stream_pg::{check_streamable, Admission as StreamAdmission, StreamSettings, MAX_SUPPORT as MAX_STREAM_SUPPORT, MAX_TOP_K as MAX_STREAM_TOP_K};
#[cfg(feature = "study")]
mod example_length;
#[cfg(feature = "study")]
pub use example_length::ExampleMeter;
#[cfg(feature = "study")]
/// The target that masks a position out of [`score_tokens`] (it scores `0.0`).
pub use model::IGNORE as IGNORE_TARGET;
#[cfg(feature = "study")]
pub use model::TrainPrecision;
/// The plan every rank of a distributed job shares, and the secret that proves a rank belongs to it ([`JobRanks`]).
#[cfg(feature = "study")]
pub use model::{JobPlan, JobSecret};
#[cfg(feature = "study")]
/// Native sparse attention training for a fine-tune: [`NativeSparse`] and the [`LsaConfig`] it carries.
pub use model::lsa::LsaConfig;
#[cfg(feature = "study")]
pub use model::NativeSparse;
#[cfg(feature = "study")]
/// What one optimizer step of a run measured: its phases' seconds and its
/// token accounting (see [`ChatFineTuneOutcome::step_work`] and [`FineTuneProgress::work`]).
pub use model::StepWork;
#[cfg(feature = "study")]
/// The order a pipelined model's stages run a step's micro-batches in ([`Pretrain::pipeline_schedule`]), what one
/// pipelined step measured ([`FineTuneProgress::pipeline`]) and each stage's share of it.
pub use model::{PipelineSchedule, PipelineStepReport, StageStepReport};
pub use model::pipetempo::{StageLr, TempoSegmentReport, TempoSpec, TempoStageReport};
/// Auxiliary objective terms of a training run ([`Pretrain::objectives`]) and what each reported.
pub use model::objectives::{ObjectiveSpec, TermReport};
pub use model::{Budget, BudgetStop, ControlUpdate, LedgerScope, RunClock, RunControl, RunLedger, Spent};
#[cfg(feature = "study")]
/// The update rule of every tensor of a run and its parameter groups ([`Pretrain::optimizer`]), and one rule.
pub use model::optimizer::{OptimizerSpec, RuleChoice};
#[cfg(feature = "study")]
/// The learning-rate and weight-decay schedule of a run ([`Pretrain::schedule`]).
pub use model::schedule::Schedule;
#[cfg(feature = "study")]
/// Where a training loop's wall time has gone so far: optimizer steps, evaluation, checkpoints, waiting for records
/// ([`FineTuneProgress::time`]).
pub use model::LoopTime;
/// The settings and statistics of [`ChatFineTune::policy_gradient`]: reinforcement learning from rollouts collected
/// outside brain.
#[cfg(feature = "study")]
pub use rl::objective::external::{BehaviourSource, ImportanceCorrection, PolicyGradientConfig, PolicyGradientStats, PolicyGradientStep, PolicyGradientAlgorithm, ReferencePolicy, TruncatedRollouts};
/// The policy-gradient loss both policy-gradient objectives train ([`PolicyGradientConfig::loss`]): the clip band with
/// its dual clip, the KL term, the aggregation, the advantages and the step guards.
#[cfg(feature = "study")]
pub use rl::objective::pg_loss::{Estimator, PgLoss, DEFAULT_DUAL_CLIP, MAX_CONSECUTIVE_GUARD_SKIPS};
/// The policy-gradient settings declared once ([`PolicyGradientConfig`]'s table): what the served action, the CLI, the
/// run identity and the reported settings are generated from.
#[cfg(feature = "study")]
pub use rl::objective::pg_settings as policy_gradient_settings;
/// The KV-cache encodings a trainer can round-trip its attention through ([`PolicyGradientConfig::kv_roundtrip`]); the
/// same names the serving `--kv-cache` flag takes, via [`KvTier::parse`].
#[cfg(feature = "study")]
pub use model::kv_tier::{KvElement, KvTier};
/// The numerics gate's bounds and report ([`PolicyGradientConfig::numerics`]).
#[cfg(feature = "study")]
pub use rl::objective::numerics::{NumericsBounds, NumericsReport};
#[cfg(feature = "study")]
pub use rl::objective::grpo::LossAgg;
/// How a policy-gradient run turns each group's rewards into advantages ([`PgLoss::advantage_norm`]).
#[cfg(feature = "study")]
pub use rl::objective::advantage::{AdvantageFloor, AdvantageNorm};
/// On-policy distillation from a teacher model ([`ChatFineTune::distill_teacher`]): which estimator a teacher's
/// tokenizer admits, and why token-level distillation is refused.
#[cfg(feature = "study")]
pub use rl::objective::onpolicy_distill::{DistillEstimator, DistillRefusal};
/// Whether two checkpoints share one tokenizer: the check that decides the on-policy distillation estimator.
#[cfg(feature = "study")]
pub use data::tokenizer_identity::{TokenizerDifferences, TokenizerIdentity, TokenizerSize};
#[cfg(feature = "study")]
pub use rl::objective::dpo::{PairLoss, DEFAULT_SIMPO_GAMMA};
/// What a data-parallel group shards across its ranks ([`DataParallel::sharded`], [`ChatFullFineTune::sharding_plan`]).
#[cfg(feature = "study")]
pub use model::zero::Sharding;
#[cfg(feature = "study")]
pub use data_parallel::{DataParallel, GroupBreaker, JobRanks, ParallelReport, RankDevice, RankGuard};
#[cfg(feature = "study")]
pub use finetune::{DEFAULT_CHAMPION_BETA, DEFAULT_LORA_LR, DEFAULT_LORA_RANK, LORA_WEIGHT_DECAY, Publisher, emit_held_out_records, score_chat, score_tokens, score_tokens_qwen35, HeldOutRecords, ChatFineTune, ChatFineTuneOutcome, FineTuneProgress, TrainFootprint, FineTuneStatus, HeldOutScore, MonitorPoint, PolicyGradientOutcome, RecordReadout, Selection, TokenReadout, TokenScore};
#[cfg(feature = "study")]
mod full_finetune;
#[cfg(feature = "study")]
pub use full_finetune::{merge_adapter, merge_adapter_from, ChatFullFineTune, ChatFullFineTuneOutcome, ChatFullFineTunePlan, MergedCheckpoint, ShardingPlan, FINE_TUNE_EXIT_ENTROPY};
#[cfg(feature = "study")]
pub mod export;
#[cfg(feature = "study")]
pub use export::{GgufExport, GgufExported, QuantTier};
#[cfg(feature = "study")]
pub mod from_scratch;
#[cfg(feature = "study")]
mod text_corpus;
#[cfg(feature = "study")]
mod work_ledger;
#[cfg(feature = "study")]
pub use data::batch_source::Exhaustion;
#[cfg(feature = "study")]
pub use from_scratch::{CheckpointAt, MilestoneCheckpoint, ModelInit, ModelInitOutcome, Pretrain, PretrainOutcome, PretrainPlan, MAX_MILESTONES};
/// How [`ModelInit`] draws the weights and the record of the draw it writes into the checkpoint.
#[cfg(feature = "study")]
pub use model::init_spec::{Distribution as InitDistribution, InitManifest, InitSpec, Mup, InitRole};
#[cfg(feature = "study")]
pub mod document_utility;
#[cfg(feature = "study")]
mod utility_fit;
#[cfg(feature = "study")]
pub mod tokenize_corpus;
#[cfg(feature = "study")]
pub use tokenize_corpus::{DomainCount, TokenizeCorpus, TokenizedCorpus};
#[cfg(feature = "study")]
mod score_fit;
#[cfg(feature = "study")]
mod probe_fit;
#[cfg(feature = "study")]
pub mod mechanistic;
#[cfg(feature = "study")]
pub use mechanistic::{MechanisticProbing, MechanisticReport};
#[cfg(feature = "study")]
pub mod score_text;
#[cfg(feature = "study")]
pub use score_text::{DomainTotals, ScoredText, TextScores, TextScoring};
#[cfg(feature = "study")]
pub use document_utility::{DocumentScore, DocumentUtility, DocumentUtilityReport};
#[cfg(feature = "study")]
mod optimize;
#[cfg(feature = "study")]
pub use optimize::{DeployedLoss, ExcludedTier, ModelOptimizer, ModelOptimizerOutcome, OptimizerProgress, Recovery};
#[cfg(feature = "study")]
pub mod donor;
#[cfg(feature = "study")]
pub use donor::{DonorPatch, DonorPatchOutcome, PatchReport, PatchSite};
#[cfg(feature = "study")]
mod base_text;
#[cfg(feature = "study")]
pub mod edit;
#[cfg(feature = "study")]
pub use edit::{BaseHold, EditorProgress, ModelEditor, ModelEditorOutcome, ScoreOutcome, StoredEdit};
#[cfg(feature = "study")]
mod prune;
#[cfg(feature = "study")]
pub use prune::{ModelPruner, ModelPrunerOutcome};
#[cfg(all(feature = "study", feature = "audio"))]
mod speech_surgery;
#[cfg(all(feature = "study", feature = "audio"))]
pub use speech_surgery::{read_calibration, EditCost, MeasuredLoss, SpeechSurgery, SpeechSurgeryOutcome};
/// The edits a [`SpeechSurgery`] plan is made of.
#[cfg(all(feature = "study", feature = "audio"))]
pub mod surgery {
    pub use modelopt::surgery::plan::{Edit, LayerScore};
    pub use modelopt::surgery::scores::Score;
    pub use modelopt::surgery::BasisKind;
}
/// The model optimizer's report types, for a caller of [`ModelOptimizer`].
#[cfg(feature = "study")]
pub use modelopt::{Baseline as OptimizerBaseline, Progress as OptimizerSearchProgress, PruneReport, Report as OptimizerReport, SiteReport as OptimizerSiteReport};
/// The toy chat checkpoint writer (it lives with the model it writes).
#[cfg(feature = "study")]
pub use qwen3::toy;
#[cfg(feature = "study")]
mod distill;
#[cfg(feature = "study")]
pub use distill::{DistillFineTune, DistillFineTuneOutcome, DistillTeacher, DEFAULT_DISTILL_TOP_K};
#[cfg(feature = "study")]
mod feedback;
#[cfg(feature = "study")]
pub use feedback::{FeedbackFineTune, FeedbackFineTuneOutcome, DEFAULT_KTO_BETA, DEFAULT_KTO_DESIRABLE_WEIGHT, DEFAULT_KTO_UNDESIRABLE_WEIGHT};
#[cfg(feature = "study")]
mod preference;
#[cfg(feature = "study")]
pub mod preference_dataset;
#[cfg(feature = "study")]
pub mod dataset_report;
#[cfg(feature = "study")]
pub use preference::{score_preference, PreferenceFineTune, PreferenceFineTuneOutcome, PreferenceScore, DEFAULT_DPO_BETA, DEFAULT_DPO_KEEP_REASONING, DEFAULT_DPO_NLL_WEIGHT, PAIR_ROWS};
#[cfg(feature = "study")]
pub use preference_dataset::{validate_preference_dataset, validate_preference_dataset_for, PreferenceDatasetSummary};

#[cfg(feature = "reader")]
pub mod reader;
#[cfg(feature = "reader")]
pub use audit::acceptance::LedgerFacts;
#[cfg(feature = "reader")]
pub use reader::{BatteryScore, BatteryTask, ContinualReader, ReadOutcome, MIN_EPISODE_CHARS};
#[cfg(feature = "study")]
pub use chat_dataset::{validate_chat_dataset, validate_chat_dataset_for, ChatDatasetSummary};
#[cfg(feature = "study")]
pub use study::{
    from_scratch_architectures, Cause, CycleOutcome, DatasetSummary, Decision, DocumentStudy, Environment, Improve, ImproveOptions, ImproveOutcome, Reward, Step, StepOutcome, StudyOutcome, Task, Verifier,
};
#[cfg(feature = "decision")]
pub mod control;
#[cfg(feature = "decision")]
pub use control::{
    Agreement, Candidates, ControlPipeline, ControlPipelineBuilder, ControlSpec,
    Counterfactual, Demonstration, Env, Rollout, Situation, Spend, ValueFit,
};
#[cfg(feature = "decision")]
pub mod conversion;
#[cfg(feature = "decision")]
pub use conversion::{
    sales_conversations, ConversionPipeline, ConversionPipelineBuilder, ConversionSpec,
    RoutingDecision, SalesConversation, SalesMessage, Verdict,
};

/// `brain::search` - the discovery runtime, re-exported unchanged.
///
/// A sample or a downstream consumer may depend only on this facade, so the
/// search half of `SEARCH -> VERIFY -> SELECT -> COMPRESS` has to be reachable
/// through it. Re-exported rather than wrapped: `brain-search` is a leaf that
/// knows nothing of models or devices, and anything this file added around it
/// would be a second spelling of an archive.
#[cfg(feature = "decision")]
pub use search;

/// `brain::promote` - the promote/reject decision, re-exported unchanged.
///
/// The SELECT half of `SEARCH -> VERIFY -> SELECT -> COMPRESS`, and the half
/// a loop that trains itself cannot do without: a generation that produces a
/// worse policy than the one before has to be REFUSED, or the loop has no
/// ratchet and wanders. `brain-promote` is a leaf in the training-substrate
/// layer that knows nothing of models - a paired sign test and four bars over
/// already-scored episodes - so it is re-exported rather than wrapped, for
/// the same reason `search` is. Exported by `study` as well as `decision`:
/// a caller that only fine-tunes still has to gate what it trained.
#[cfg(any(feature = "study", feature = "decision"))]
pub use promote;

/// `brain::RlcdPipeline` - training a decision model directly against exact
/// oracle posteriors (a soft target distribution, not a single gold index),
/// and auditing it on calibration AND cost-sensitive decision regret. Its
/// own surface because its training signal - a full distribution per
/// example - is what no other pipeline here takes.
#[cfg(feature = "decision")]
pub mod rlcd;
#[cfg(feature = "decision")]
pub use rlcd::{
    ada_ece, bayes_action, bayes_risk, check_information_refinement, classwise_ece, confidence,
    coverage_accuracy, decision_loss, decision_loss_soft, ece, failure_auroc, regret,
    reliability_bins, voi, witness_search, Answer, BayesAction, CostMatrix, DecisionContract,
    Distribution, Features, Learner, LossConfig, Observation, OracleKind, Opt, Question,
    ReliabilityBin, RlcdExample, RlcdPipeline, RlcdPipelineBuilder, RlcdSpec, WitnessFamily, World,
};

/// The stage chain every pipeline shares: `train`, `evaluate`, `save`, `ask`,
/// `tui`, `report`, `finish`. Written once, adapted per architecture through
/// [`flow::Stages`].
pub mod flow;
pub use flow::{EvalReport, Flow, Stages, TrainReport};

#[cfg(feature = "text-only")]
pub mod artifact;
/// `brain::ChatPipeline` - multi-turn chat with tool calling, streaming and
/// cancellation, over the model a [`TextGenerationPipeline`] loads. The
/// request, message, tool and response types live here; the ones every
/// caller names are also re-exported at the top level.
#[cfg(feature = "text-only")]
pub mod chat;
/// Token ids of a chat prompt, and back: what a loop that trains on ids needs.
#[cfg(feature = "text-only")]
pub mod chat_tokens;
#[cfg(feature = "resolve")]
mod resolve_policy;
#[cfg(feature = "image")]
mod restore;
#[cfg(feature = "vision")]
mod segment;
#[cfg(feature = "text-only")]
mod text;
#[cfg(feature = "text-only")]
mod text_ricursive;
#[cfg(feature = "text-only")]
mod text_served;
#[cfg(feature = "three-d")]
mod three_d;
#[cfg(feature = "text-only")]
pub mod qa;
#[cfg(feature = "audio")]
mod tts;
#[cfg(all(feature = "audio", feature = "study"))]
mod speech_ingress;
#[cfg(feature = "image")]
mod upscale;
#[cfg(feature = "video")]
mod video;
#[cfg(feature = "creature")]
mod view;
#[cfg(feature = "multimodal")]
mod vlm;

pub use error::{Error, ForecastFailure};

/// The release manifest `brain serve --adapter-manifest` follows, and the
/// examination reference a version 2 manifest carries. Re-exported, not
/// reinvented: the SAME types the server reads, so a release step that writes
/// one with [`AdapterManifest::write_atomically`] cannot drift from it.
pub use brain_modelstore::adapter_manifest::{AdapterManifest, ReleaseEvaluation};

/// The model store `brain pull` fills and `brain serve` scans when no
/// directory is named: the same answer the CLI gives, so an application that
/// looks for a pulled checkpoint looks where brain put it. `None` only when
/// this user has no home directory.
#[must_use]
pub fn default_models_dir() -> Option<std::path::PathBuf> {
    brain_modelstore::default_root()
}

/// A device/backend selection. Re-exported, not reinvented: the SAME type
/// `--device` parses into (`gpu_core::devices::DeviceSpec`). An empty
/// [`Device::default`] is the existing "auto" concept -- schedule on
/// whatever hardware the machine actually has.
#[cfg(feature = "device")]
pub use gpu_core::devices::DeviceSpec as Device;
#[cfg(feature = "study")]
pub use gpu_core::provider::library::GemmPrecision;
/// A numeric tier. Re-exported, not reinvented: the SAME type flux2's own
/// `Pipeline::build_sized` takes (`model::dispatch::Precision`).
#[cfg(feature = "resolve")]
pub use model::dispatch::Precision as DType;
/// How a pipeline builder may use the network to resolve a `model_id`.
/// Re-exported, not reinvented: the SAME type `loader::supply::
/// ensure_default_weights` already takes. See
/// [`ImagePipelineBuilder::download_policy`] for the one builder that
/// exposes it as a knob today.
#[cfg(feature = "resolve")]
pub use loader::DownloadPolicy;

#[cfg(all(feature = "audio", feature = "study"))]
pub use speech_ingress::{IngressHyper, SpeechExample, SpeechIngress, SpeechIngressOptions, SpeechProjector};
#[cfg(feature = "audio")]
pub use asr::{AudioFeatures, Transcript, TranscribePipeline, TranscribePipelineBuilder};
/// Word error rate, the measure a speech round trip is judged by: re-exported
/// so a caller scores transcripts exactly as brain's own gates do.
#[cfg(feature = "audio")]
pub mod wer {
    pub use eval::asr::{corpus_wer, normalize, word_edits, word_error_rate};
}
#[cfg(feature = "auto")]
pub use auto::{AutoPipeline, AutoPipelineBuilder};
#[cfg(feature = "creature")]
pub use creature::{Arena, Beat, Creature, CreatureBuilder, MotorMap, WingWiring};
#[cfg(feature = "vision")]
pub use depth::{DepthMap, DepthOptions, DepthPipeline, DepthPipelineBuilder};
#[cfg(feature = "three-d")]
pub use three_d::{Reconstruction, ReconstructionBuilder};
#[cfg(feature = "vision")]
pub use detect::{DetectOptions, Detection, DetectionPipeline, DetectionPipelineBuilder};
#[cfg(any(feature = "vision", feature = "text-only"))]
pub use embedding::{Embedding, EmbeddingOptions, EmbeddingPipeline, EmbeddingPipelineBuilder};
#[cfg(feature = "text-only")]
pub use embed_train::EmbeddingTrainer;
#[cfg(feature = "text-only")]
pub use embed_finetune::EncoderFineTuner;
#[cfg(feature = "forecast")]
pub use forecast::{ForecastPipeline, ForecastPipelineBuilder};
#[cfg(feature = "vision")]
pub use ground::{GroundedBox, GroundingOptions, GroundingPipeline, GroundingPipelineBuilder};
#[cfg(feature = "vision")]
pub use perception::{DetectedObject, Description, Extraction, MaskFormat, PerceptionOptions, PerceptionPipeline, PerceptionPipelineBuilder, ReadLine, Usage};
/// The forecasting domain types [`ForecastPipeline::forecast_with`] needs
/// for anything past the simple `.forecast(series, horizon)` call --
/// re-exported from `brain-forecast`, not reinvented (that crate IS the
/// model-agnostic seam; wrapping it again here would be a second,
/// competing representation of the same domain).
#[cfg(feature = "forecast")]
pub use ::forecast::{Block, Capabilities, Forecast, ForecastSpec, Item, Panel, Representation, TargetForecast, Variate};
#[cfg(feature = "imagetype")]
pub use image::Image;
#[cfg(feature = "image")]
pub use pipeline::{ImageGenerationOptions, ImagePipeline, ImagePipelineBuilder};
#[cfg(feature = "image")]
pub use restore::{RestoreOptions, RestorePipeline, RestorePipelineBuilder};
#[cfg(feature = "vision")]
pub use segment::{Mask, Prompt, SegmentOptions, SegmentPipeline, SegmentPipelineBuilder};
#[cfg(feature = "text-only")]
pub use text::{chat_footprint_bytes, GeneratedText, TextGenerationOptions, TextGenerationPipeline, TextGenerationPipelineBuilder};
#[cfg(feature = "text-only")]
pub use chat::{ChatMessage, ChatPipeline, ChatRequest, ChatResponse};
#[cfg(feature = "text-only")]
pub use chat_tokens::ChatTokenizer;
/// Cooperative cancellation for a streaming call such as
/// [`ChatPipeline::generate_stream`]. Re-exported, not reinvented: the SAME
/// token every served invocation carries. Make one with
/// `CancelToken::armed()` - a `default()` token is unarmed and never fires.
/// [`ChatFineTune::run_with`] and the resident synthesizer's streaming calls take the same token.
#[cfg(any(feature = "text-only", feature = "study", feature = "audio", feature = "video"))]
pub use capability::CancelToken;
#[cfg(feature = "audio")]
pub use tts::{Audio, PolicyOptions, PolicyStats, PolicyUpdate, ResidentTts, Take, TtsOptions, TtsPipeline, TtsPipelineBuilder, TtsPolicy};
#[cfg(feature = "audio")]
pub use music::{MusicOptions, MusicPipeline, MusicPipelineBuilder, Song};
#[cfg(feature = "image")]
pub use upscale::{UpscaleOptions, UpscalePipeline, UpscalePipelineBuilder};
#[cfg(feature = "video")]
pub use video::{Video, VideoOptions, VideoPipeline, VideoPipelineBuilder};
#[cfg(feature = "creature")]
pub use view::{Steering, View};
#[cfg(feature = "multimodal")]
pub use vlm::{VisionLanguagePipeline, VisionLanguagePipelineBuilder, VlmOptions};

/// This crate's one `Result` alias -- every fallible public entry point
/// returns it.
pub type Result<T> = std::result::Result<T, Error>;
