// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! One generic training/eval/sample loop over any [`Model`]
//! (ADR §3). [`fit`] is `gpt2::train::train` lifted to `M: Model` - same control
//! flow (cosine-with-warmup LR, grad accumulation with averaging, periodic eval,
//! resumable atomic checkpointing); [`generate`] is `gpt2::sample::generate`
//! lifted to any token-head model.

use data::rng::Rng;

use crate::objective::{Objective, StepVerdict};
use crate::{Model, ModelConfig};
use crate::{Batch, Split};
use std::collections::HashMap;
use std::path::Path;
use data::binio::{self, Meta};
use data::batch_source::{Exhaustion, Mixture, MixtureDomain, RankPartitioned, RecordSource, SourceError, SourceState};
use data::loader::{BatchConfig, TokenDataset};
use data::packing::RowPacker;

use crate::exposure::ExposureTracker;

/// The order `examples` are trained in during `epoch` ([`data::batch_source::epoch_order`]).
pub use data::batch_source::epoch_order;

pub use crate::IGNORE;

/// Native sparse attention training (N-LSA) for a run: each query of a global-attention layer reads only its selection
/// of `cfg` (window, sinks and the clusters the index finds), exactly as dense attention restricted to those keys.
/// `long_range: false` keeps only the window and sinks, the baseline under the same machinery. A model that declares
/// support ([`crate::Model::enable_native_sparse_attention`]) takes it; every other refuses it by name.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativeSparse {
    pub cfg: crate::lsa::LsaConfig,
    pub long_range: bool,
}

/// Training-loop options (the CLI-facing hyperparameters), independent of any
/// particular architecture. This is `gpt2::train::TrainOpts` lifted to the model
/// crate.
#[derive(Clone, Debug)]
pub struct FitOpts {
    pub steps: u32,
    pub batch_size: u32,
    pub block_size: u32,
    pub lr: f32,
    pub min_lr: f32,
    pub warmup: u32,
    pub decay_iters: u32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub grad_accum: u32,
    /// Evaluate on the held-out split every this many steps (`0`: never). A
    /// run that selects on held-out loss ([`Self::patience`]) also evaluates
    /// at its last step, so the budget's end is a candidate too.
    pub eval_interval: u32,
    /// Batches drawn from the held-out split per evaluation. `0` scores every
    /// example of an example-indexed split exactly once, in order: the same
    /// loss for the same parameters, which a drawn sample is not (a token
    /// stream without example boundaries draws one batch).
    pub eval_batches: u32,
    /// Seed of the initial weights and the batch order. [`Default`] draws a
    /// random one; the run's record carries the value it used.
    pub seed: u64,
    /// Wall-clock checkpoint cadence: once this many seconds have elapsed since
    /// the last save, the NEXT completed step writes a checkpoint (then the timer
    /// restarts). Decoupled from `eval_interval` so a slow big-model step never
    /// pays a 2.4 GB write every eval. `0` disables periodic saves (only the
    /// final one runs). Default 600 seconds.
    pub checkpoint_secs: u64,
    /// Mask loss up to & including this char (e.g. `'='` for calculator).
    pub mask_before: Option<char>,
    pub mask_per_line: bool,
    pub align_to_lines: bool,
    /// Stop when the HELD-OUT loss has not improved for this many
    /// consecutive evaluations, and keep the checkpoint that achieved the
    /// best one.
    ///
    /// `0` never stops early and saves the LAST model, which is what every
    /// caller got before this existed. Any other value changes what `out`
    /// holds: the point of stopping early is to keep the model from before
    /// it started memorising, and saving the last one afterwards would
    /// throw away the thing the stop was for.
    ///
    /// Needs `eval_interval > 0` and a validation split; without either
    /// there is no held-out loss to watch and this is inert. A patience the
    /// run cannot reach (`u32::MAX`) keeps the best evaluation's parameters
    /// and still runs every step.
    pub patience: u32,
    /// Steps a run that runs out of [`Self::patience`] spends bringing its
    /// rate down to [`Self::min_lr`] before it stops, evaluating as it goes
    /// and still keeping the best evaluation. A schedule planned over
    /// [`Self::decay_iters`] steps never reaches its end when the run stops
    /// at a plateau, and the adapter it keeps would be the one trained at a
    /// high rate; the cooldown is the anneal such a run does not otherwise
    /// get. The most remaining steps of the run's budget are used; `0`
    /// stops where the patience ran out.
    pub cooldown_steps: u32,
    /// AdamW's β1, β2 and ε for every step of the run.
    pub adam: crate::Adam,
    /// Arithmetic of the frozen-weight GEMMs on a device with tensor cores (a model that runs them
    /// through [`crate::ops::Ops`] honours it). The default, `Auto`, takes tensor cores where the
    /// device has them (bf16 for bf16 bases, TF32 for fp32 bases); `Fp32Reference` pins the exact fp32 kernels.
    pub gemm_precision: gpu_core::provider::library::GemmPrecision,
    /// Most floats of trainable parameters a run that selects on held-out loss keeps in host
    /// memory as its best-so-far copy. A larger set is written to disk instead (see
    /// [`FitControl::state`] and the `out` path of [`fit_controlled`]) and is never dropped.
    pub best_hold_floats: usize,
    /// What a FULL fine-tune stores each trainable parameter as (value, gradient, optimizer state, master) and
    /// whether the memory planner may narrow its optimizer state to fit. fp32 everywhere by default; a trainer that
    /// does not run a choice refuses it by name ([`crate::TrainPrecision::resolve`]). Part of the identity a saved
    /// training state is resumed under when it departs from the default.
    pub precision: crate::TrainPrecision,
    /// Pipeline stages the model is cut into: `0` lets the trainer choose from the device selection and the memory
    /// plan (one stage when one holds the model), `n` asks for exactly `n` stages. A trainer that cannot cut its
    /// model refuses a request above one by name. Not part of a run's identity: a cut changes where the work runs,
    /// not what it computes.
    pub stages: u32,
    /// The order a pipelined model's stages run each step's micro-batches in ([`Model::set_pipeline_schedule`]):
    /// GPipe (the default) or 1F1B, which compute the same gradients. A model that is not a pipeline of stages refuses
    /// any schedule but the default by name. Not part of a run's identity, for the same reason as [`Self::stages`].
    pub pipeline_schedule: crate::pipesched::PipelineSchedule,
    /// Train the global-attention layers with native sparse attention ([`NativeSparse`]); `None`: dense attention.
    pub native_sparse: Option<NativeSparse>,
    /// Abort on the first non-finite loss or gradient instead of skipping the step and aborting after
    /// [`crate::stepgate::MAX_CONSECUTIVE_NONFINITE`] in a row. Does not change what a healthy run computes,
    /// so it is not part of a run's identity.
    pub strict_updates: bool,
    /// What a data-parallel run shards across its ranks ([`crate::zero`]): the default replicates everything; the
    /// sharded stages need a [`FitControl::grad_sync`] group and a model whose parameters a sharded optimizer reaches
    /// ([`Model::device_params`]), and are refused otherwise. Part of a run's identity: a state saved sharded is
    /// resumed sharded.
    pub sharding: crate::zero::Sharding,
    /// The group a parameter-sharded resident build ([`crate::zero::Sharding::Parameters`]) shards over: what a
    /// trainer that builds the model for such a run hands its resident state ([`Self::resident_config`]). Not part of
    /// a run's identity beyond [`Self::sharding`].
    pub parameter_group: Option<crate::zero::ShardGroup>,
    /// The expert group a model with routed experts trains them over ([`Model::set_expert_parallel`]): rank `i` of it
    /// computes expert shard `i` for every rank's tokens. `None` (the default) keeps every expert on every rank. The
    /// group is the run's data-parallel group or a part of it ([`check_expert_parallel`]); the dense tensors reduce over
    /// the data-parallel group as before. Its degree changes the order the expert GEMMs sum in, so a caller records it
    /// in the run's identity.
    pub expert_parallel: Option<crate::moe::ep::ExpertParallel>,
    /// Batches the loss estimate taken before the first step averages ([`FitReport::initial_loss`]); `0` takes the
    /// first step's own loss instead, measured before its update by the forward the step runs anyway, so a run
    /// pays no extra forward for it (what a long run on a slow device wants: five probe forwards of 1024-token rows
    /// were a third of a CPU step). Not part of the arithmetic of any step.
    pub initial_probe_batches: u32,
    /// The weight of the exit-distribution entropy in the objective of a model with exit gates
    /// ([`crate::Model::set_exit_entropy`]); `0` (the default) is the plain objective, and any other weight is refused
    /// by a model without gates. Part of a run's arithmetic.
    pub exit_entropy: f32,
    /// Auxiliary objective terms beside the next-token loss ([`crate::objectives`], [`crate::Model::set_objectives`]):
    /// empty (the default) trains the plain objective, a model whose trainer cannot run a term refuses it by name.
    /// Part of a run's arithmetic.
    pub objectives: crate::objectives::ObjectiveSpec,
    /// The checkpoint a `distill` or `hidden_align` term reads its teacher from (of the model's family); `None`
    /// without such a term. Part of a run's identity through the caller's digest of it.
    pub teacher: Option<std::path::PathBuf>,
    /// Further teachers of a `distill` term beside [`Self::teacher`]: the term distils the mean of every teacher's
    /// distribution ([`crate::Model::set_objective_ensemble`]). Empty (the default) distils from one teacher. Part of a
    /// run's identity through the caller's digests of them.
    pub teacher_ensemble: Vec<std::path::PathBuf>,
    /// Measure each candidate document's loss and gradient utility against a target ([`crate::utility`]) every
    /// [`crate::utility::UtilityProbe::every`] steps of the run, the first before the first step and the last on the
    /// final weights when the cadence lands on the end; the measurements are in [`FitReport::utility`]. `None` (the
    /// default) measures nothing. Not part of a run's arithmetic: a measurement leaves the weights, the optimizer and
    /// the batch stream as they were.
    pub utility: Option<std::sync::Arc<crate::utility::UtilityProbe>>,
    /// Take a mechanistic probe pass ([`crate::probes::measure`]) every [`crate::probes::ProbeSchedule::every`] steps of
    /// the run, the first before the first step and the last on the final weights when the cadence lands on the end;
    /// the reports, each with its cost, are in [`FitReport::probes`]. `None` (the default) probes nothing. Not part of a
    /// run's arithmetic: a probe pass leaves the weights, the optimizer and the batch stream as they were.
    pub probes: Option<std::sync::Arc<crate::probes::ProbeSchedule>>,
    /// The weight `beta` of the KL-to-champion term on the dataset's rehearsal tokens (`<split>.champion.bin`,
    /// [`crate::kl`]); [`crate::kl::DEFAULT_CHAMPION_BETA`] by default. A value that is not a finite number of at least
    /// 0 is refused when the dataset is loaded. Part of a run's arithmetic when the dataset rehearses; inert otherwise.
    pub champion_beta: f32,
    /// The update rule of every trainable tensor and its parameter groups ([`crate::optimizer::OptimizerSpec`]),
    /// run on the host by [`crate::optimizer::HostOptimizer`]. `None` (the default) is the model's own AdamW step
    /// with [`Self::adam`] and [`Self::weight_decay`]. Under [`crate::zero::Sharding::Optimizer`] each tensor's state
    /// lives on the one rank that owns it whole ([`crate::optimizer::TensorOwnership`]); gradient and parameter
    /// sharding refuse a selected rule by name. Part of a run's identity when set.
    pub optimizer: Option<crate::optimizer::OptimizerSpec>,
    /// The learning-rate and weight-decay schedule ([`crate::schedule::Schedule`]), as factors of [`Self::lr`] and
    /// [`Self::weight_decay`]. `None` (the default) is [`LrSchedule`] from [`Self::lr`], [`Self::min_lr`],
    /// [`Self::warmup`] and [`Self::decay_iters`] at a constant weight decay. Part of a run's identity when set.
    pub schedule: Option<crate::schedule::Schedule>,
    /// A fresh run starts its AdamW moments from this file ([`MOMENTS_FORMAT`], [`write_moments_file`]) instead of
    /// from zero: what a grown model continues a parent's optimizer state from (`modelopt::surgery::growth`). Every
    /// optimised parameter must be in it at its size and nothing else may be. A resumed run takes its moments from its
    /// own state and ignores it; a run whose optimizer state lives off the model (the host optimizer of
    /// [`Self::optimizer`], ZeRO sharding) refuses it.
    pub initial_moments: Option<std::path::PathBuf>,
    /// How much work the run may do before it stops at a step boundary, completed ([`crate::runctl::Budget`]):
    /// unlimited by default. Not part of a run's arithmetic: a resumed run may be given another budget.
    pub budget: crate::runctl::Budget,
    /// The clock the run's seconds ([`crate::runctl::RunLedger::seconds`], [`Self::budget`]'s `max_seconds`) are
    /// counted by; `None` is the system's monotonic clock. A test hands the run a clock it owns. Not part of a run's
    /// arithmetic.
    pub clock: Option<std::sync::Arc<dyn crate::runctl::RunClock>>,
    /// The live control handle of the run ([`crate::runctl::RunControl`]): learning-rate scale, a checkpoint now, a
    /// step to stop after and domain weights, applied at step boundaries and recorded in the resume state. `None`:
    /// the run is not steered.
    pub control: Option<crate::runctl::RunControl>,
    /// The domain mixture a causal-LM run over a token corpus draws its records from instead of shuffled epochs
    /// ([`causal_lm_mixture`]): `None` (the default) trains every record once an epoch. Part of a run's identity when
    /// set.
    pub mixture: Option<DomainMixture>,
    /// Skip the LM-head chunks holding no supervised token in the forward and the backward
    /// ([`Model::enable_head_skipping`]); a model that cannot is refused by name before the first step. Off by
    /// default, which dispatches exactly what a run always did. Part of a run's identity when on: the head's weight
    /// gradient sums fewer chunks, so its bits may differ from the unskipped sum's.
    pub head_skipping: bool,
    /// Train a looped model's first `passes` loops only (loop forcing: the exit distribution over them, the last taking
    /// the remaining mass); the trainer builds the model so, and a model whose build runs another count (one without
    /// loops, [`Model::loop_passes`]) is refused by name before the first step. `None` (the default) trains every loop
    /// the configuration declares. Part of a run's identity when set.
    pub loop_passes: Option<u32>,
}

/// [`FitOpts::mixture`]: corpus domains with their requested weights, and what a domain that has delivered every
/// record once does ([`Exhaustion`]).
#[derive(Clone, Debug, PartialEq)]
pub struct DomainMixture {
    pub weights: Vec<(String, f64)>,
    pub exhaustion: Exhaustion,
}

impl FitOpts {
    /// The resident full fine-tune this run's precision asks for ([`crate::TrainPrecision::resident_config`]), seeded
    /// by the run's seed, sharded over [`Self::parameter_group`] when the run shards its parameters.
    pub fn resident_config(&self) -> Result<Option<crate::resident_ft::ResidentFtConfig>, String> {
        let resident = self.precision.resident_config(Some(self.seed))?;
        if let (Some(_), Some(spec)) = (&resident, &self.optimizer) {
            // The resident build updates its linears in its own streamed state and its remaining tensors with the
            // device AdamW; a selected rule would reach only part of the model.
            return Err(format!("optimizer {}: a resident full fine-tune (weights=) trains with AdamW; the selected rule is not run there", spec.rule.version()));
        }
        let resident = resident.map(|mut r| {
            if self.sharding == crate::zero::Sharding::Parameters {
                r.shard = self.parameter_group.clone();
            }
            r
        });
        Ok(resident)
    }

    /// Refuse numeric configuration no run can honour, naming the field: a zero batch or
    /// accumulation (which the loop would otherwise quietly raise to one), a rate or decay that is
    /// negative or not finite, a floor above the peak rate, AdamW betas outside `[0, 1)` or an
    /// epsilon that is not positive, and contradictory schedules (a warmup longer than the decay, a cooldown
    /// longer than the run, a patience with nothing evaluated). Called by the shared fit loop, so every trainer
    /// passes it, and by [`crate::training_plan::ValidatedTrainingPlan`] before any resource is allocated.
    pub fn validate(&self) -> Result<(), String> {
        let finite_non_negative = |name: &str, value: f32| {
            if value.is_finite() && value >= 0.0 {
                Ok(())
            } else {
                Err(format!("{name} must be finite and not negative, got {value}"))
            }
        };
        for (name, value) in [("batch_size", self.batch_size), ("block_size", self.block_size), ("grad_accum", self.grad_accum)] {
            if value == 0 {
                return Err(format!("{name} must be at least 1"));
            }
        }
        // A layer-streamed build (`crate::streamed`, `crate::resident_ft::LayerWindow`) takes each layer's gradient and
        // updates the layer before its slot is reused, so no gradient survives into a second micro-batch.
        if self.grad_accum > 1 && self.precision.resident.is_some_and(|r| r.window.is_some()) {
            return Err(format!(
                "grad_accum {}: a layer-streamed full fine-tune (train_precision window=N) updates each layer as its gradient completes and keeps none for a second micro-batch, so every micro-batch is its own step; use grad_accum 1, or drop the window when the whole model fits",
                self.grad_accum
            ));
        }
        finite_non_negative("lr", self.lr)?;
        finite_non_negative("min_lr", self.min_lr)?;
        finite_non_negative("weight_decay", self.weight_decay)?;
        finite_non_negative("grad_clip", self.grad_clip)?;
        if self.min_lr > self.lr {
            return Err(format!("min_lr {} is above lr {}: the schedule would rise at the end instead of decaying", self.min_lr, self.lr));
        }
        if self.decay_iters > 0 && self.warmup > self.decay_iters {
            return Err(format!("warmup {} is longer than decay_iters {}: the schedule would reach its floor before it finished warming up", self.warmup, self.decay_iters));
        }
        if self.cooldown_steps > self.steps {
            return Err(format!("cooldown_steps {} is more than the run's {} steps", self.cooldown_steps, self.steps));
        }
        if self.patience > 0 && self.eval_interval == 0 {
            return Err(format!("patience {} selects on held-out loss, but eval_interval is 0 so nothing is ever evaluated", self.patience));
        }
        let crate::Adam { beta1, beta2, eps } = self.adam;
        for (name, beta) in [("adam beta1", beta1), ("adam beta2", beta2)] {
            if !(0.0..1.0).contains(&beta) {
                return Err(format!("{name} must be in [0, 1), got {beta}"));
            }
        }
        if !(eps.is_finite() && eps > 0.0) {
            return Err(format!("adam eps must be finite and positive, got {eps}"));
        }
        self.budget.validate()
    }
}

impl Default for FitOpts {
    fn default() -> Self {
        FitOpts {
            steps: 2000,
            batch_size: 32,
            block_size: 64,
            lr: 3e-4,
            min_lr: 3e-5,
            warmup: 100,
            decay_iters: 2000,
            weight_decay: 0.1,
            grad_clip: 1.0,
            grad_accum: 1,
            eval_interval: 250,
            eval_batches: 20,
            seed: data::rng::random_seed(),
            checkpoint_secs: 600,
            mask_before: None,
            mask_per_line: false,
            align_to_lines: false,
            // Off: unchanged behaviour for every caller that has not asked
            // to stop early.
            patience: 0,
            cooldown_steps: 0,
            adam: crate::Adam::default(),
            gemm_precision: gpu_core::provider::library::GemmPrecision::Auto,
            best_hold_floats: BEST_IN_MEMORY_FLOATS,
            precision: crate::TrainPrecision::default(),
            stages: 0,
            pipeline_schedule: crate::pipesched::PipelineSchedule::GPipe,
            native_sparse: None,
            strict_updates: false,
            sharding: crate::zero::Sharding::Replicated,
            parameter_group: None,
            expert_parallel: None,
            initial_probe_batches: 5,
            exit_entropy: 0.0,
            objectives: crate::objectives::ObjectiveSpec::default(),
            teacher: None,
            teacher_ensemble: Vec::new(),
            utility: None,
            probes: None,
            champion_beta: crate::kl::DEFAULT_CHAMPION_BETA,
            optimizer: None,
            schedule: None,
            initial_moments: None,
            budget: crate::runctl::Budget::default(),
            clock: None,
            control: None,
            mixture: None,
            head_skipping: false,
            loop_passes: None,
        }
    }
}

/// A learning rate as a function of the step number: linear warmup to `peak`,
/// `hold` steps at `peak`, then cosine decay to `floor` by `decay_iters`,
/// holding `floor` after that. nanogpt's `get_lr` (which is the `hold == 0`
/// case) - this tree already computed that curve inside [`cosine_lr`] and,
/// separately spelled, inside `lfm2::train`, so it is named here as its own
/// value a trainer that does not go through [`fit`]'s `FitOpts` can hold.
///
/// **Why a run decays at all.** Adam at a CONSTANT rate does not converge to a
/// minimum on a stochastic objective; it converges to a ball around one whose
/// radius is set by the step size times the gradient noise. The visible
/// signature is a fast initial descent and then a flat line at a loss ABOVE
/// what the same trajectory reaches once the rate comes down.
///
/// **Why `hold` exists, rather than cosine from step 0.** The constant-then-cooldown study
/// (arXiv:2405.18392) measures constant-rate training followed by a short
/// COOLDOWN against a full cosine and find the two scale "predictably and
/// reliably" alike, with the cooldown's benefit saturating at roughly 20% of  perf-number: published figure, arXiv:2405.18392
/// the run. That shape has a property a full cosine does not: the rate for
/// most of the run does not depend on the step budget, so a run that is later
/// extended has not already annealed itself on the strength of a total it was
/// going to beat. Cosine from step 0 bakes the budget into every step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LrSchedule {
    /// The rate the warmup ramps up to, is held at, and the decay starts from.
    pub peak: f32,
    /// The rate held from `decay_iters` on. Never 0 by default: a rate that
    /// reaches exactly zero stops training some steps before the run ends.
    pub floor: f32,
    /// Steps of linear ramp `peak/warmup .. peak`. `0` starts at `peak`.
    pub warmup: u32,
    /// Steps held AT `peak` after the warmup and before the cooldown starts.
    /// `0` is the plain warmup-then-cosine curve.
    pub hold: u32,
    /// The step by which the decay has reached `floor` - normally the run's
    /// total step count, so the LAST trained step is the slowest one.
    pub decay_iters: u32,
}

impl LrSchedule {
    /// The rate `lr` at every step - no warmup, no decay.
    pub fn constant(lr: f32) -> LrSchedule {
        LrSchedule { peak: lr, floor: lr, warmup: 0, hold: 0, decay_iters: 0 }
    }

    /// The step the cooldown starts at.
    pub fn decay_start(&self) -> u32 {
        self.warmup + self.hold
    }

    /// The rate at `step` (0-based, and GLOBAL: a resumed run passes the step
    /// it is actually on, so it continues the curve instead of warming up a
    /// second time).
    pub fn at(&self, step: u32) -> f32 {
        if step < self.warmup {
            return self.peak * (step + 1) as f32 / self.warmup.max(1) as f32;
        }
        let start = self.decay_start();
        if step < start {
            return self.peak;
        }
        if step >= self.decay_iters {
            return self.floor;
        }
        let ratio = (step - start) as f32 / (self.decay_iters - start).max(1) as f32;
        let coeff = 0.5 * (1.0 + (std::f32::consts::PI * ratio).cos());
        self.floor + coeff * (self.peak - self.floor)
    }
}

impl From<&FitOpts> for LrSchedule {
    fn from(o: &FitOpts) -> LrSchedule {
        LrSchedule { peak: o.lr, floor: o.min_lr, warmup: o.warmup, hold: 0, decay_iters: o.decay_iters }
    }
}

/// Cosine LR schedule with linear warmup (nanogpt's `get_lr`) - [`LrSchedule`]
/// built from a [`FitOpts`], kept as a free function for the callers (and the
/// `gpt2::train::cosine_lr` re-export) that already spell it this way.
pub fn cosine_lr(it: u32, opts: &FitOpts) -> f32 {
    LrSchedule::from(opts).at(it)
}

/// A loaded char/BPE dataset: train/val token splits + optional vocab metadata.
struct Loaded {
    train: TokenDataset,
    val: TokenDataset,
    vocab: u32,
    batch_cfg: BatchConfig,
    /// Char-tokenizer vocab (when the dataset has `meta.json`), embedded into the
    /// checkpoint so inference needs no dataset reference.
    itos: Option<Vec<char>>,
}

/// Public masked-dataset loader for callers running their own training loop
/// (e.g. the full-vs-LoRA finetune comparison). Returns `(train, val, batch_cfg,
/// vocab)` — the token-level `train.mask.bin` (chat/tool-call) is honoured.
pub fn load_dataset(
    dir: &Path,
    opts: &FitOpts,
) -> std::io::Result<(TokenDataset, TokenDataset, data::loader::BatchConfig, u32)> {
    let (train, val, batch_cfg, vocab, _itos) = load_dataset_with_itos(dir, opts)?;
    Ok((train, val, batch_cfg, vocab))
}

/// Like [`load_dataset`] but additionally returns the char-tokenizer vocab
/// (`itos`) when the dataset carries one - for callers (`crates/rl`'s
/// `fit_weighted`) that must carry it into their own checkpoints, the way
/// [`fit`] already does via [`Model::save_with_itos`].
#[allow(clippy::type_complexity)]
pub fn load_dataset_with_itos(
    dir: &Path,
    opts: &FitOpts,
) -> std::io::Result<(TokenDataset, TokenDataset, data::loader::BatchConfig, u32, Option<Vec<char>>)> {
    refuse_images(dir)?;
    refuse_rollouts(dir)?;
    let l = load(dir, opts)?;
    Ok((l.train, l.val, l.batch_cfg, l.vocab, l.itos))
}

/// [`load_dataset_with_itos`] for a trainer that reads the dataset's images ([`data::chat_media`]) through the
/// model ([`Batch::LmExamples`]). The other loaders refuse a dataset with images: trained as text, a conversation
/// about a picture would teach the model to answer without looking at one.
#[allow(clippy::type_complexity)]
pub fn load_dataset_with_images(
    dir: &Path,
    opts: &FitOpts,
) -> std::io::Result<(TokenDataset, TokenDataset, data::loader::BatchConfig, u32, Option<Vec<char>>)> {
    refuse_rollouts(dir)?;
    let l = load(dir, opts)?;
    Ok((l.train, l.val, l.batch_cfg, l.vocab, l.itos))
}

/// [`load_dataset_with_images`] for a trainer that reads the rewards of rollouts ([`data::chat_rollout`]): the
/// supervised loaders refuse such a dataset, because imitating every record would ignore the reward.
#[allow(clippy::type_complexity)]
pub fn load_rollout_dataset(
    dir: &Path,
    opts: &FitOpts,
) -> std::io::Result<(TokenDataset, TokenDataset, data::loader::BatchConfig, u32, Option<Vec<char>>)> {
    let l = load(dir, opts)?;
    Ok((l.train, l.val, l.batch_cfg, l.vocab, l.itos))
}

/// Refuse a dataset directory whose records are rollouts: a supervised trainer would imitate them all.
fn refuse_rollouts(dir: &Path) -> std::io::Result<()> {
    match ["train", "val"].into_iter().find(|split| data::chat_rollout::holds_rollouts(dir, split)) {
        Some(split) => Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            format!("{}: the {split} split carries rollouts (rewards), and a supervised trainer would imitate every record; train it with a policy-gradient objective (ChatFineTune::policy_gradient)", dir.display()),
        )),
        None => Ok(()),
    }
}

/// Refuse a dataset directory that holds images: the caller's trainer would train on its text alone.
fn refuse_images(dir: &Path) -> std::io::Result<()> {
    let split = ["train", "val"].into_iter().find(|split| dir.join(format!("{split}.img.bin")).exists());
    match split {
        Some(split) => Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            format!("{}: the {split} split holds images, and this trainer reads text only; train it with a model that reads images (the qwen35 LoRA fine-tune of a checkpoint with a vision tower)", dir.display()),
        )),
        None => Ok(()),
    }
}

/// Where each example of `split` starts: its `<split>.ex.bin` index when the
/// dataset has one, checked against the stream it indexes. A dataset written
/// before examples were indexed closed each one with
/// [`data::chat::LEGACY_EXAMPLE_SEPARATOR`] in band; its examples are found
/// there when the stream holds that id and the vocabulary covers it. `None`:
/// a token stream without example boundaries, sampled in windows.
fn example_starts(dir: &Path, split: &str, tok: &[u32], vocab: u32) -> std::io::Result<Option<Vec<usize>>> {
    let index = dir.join(format!("{split}.ex.bin"));
    if index.exists() {
        let starts: Vec<usize> = binio::read_u64_bin(&index)?.into_iter().map(|s| s as usize).collect();
        let ascending = starts.first().is_none_or(|&s| s == 0) && starts.windows(2).all(|w| w[0] < w[1]) && starts.last().is_none_or(|&s| s < tok.len());
        if !ascending || (starts.is_empty() && !tok.is_empty()) {
            return Err(std::io::Error::other(format!("{}: not an index of {} tokens (starts must ascend from 0 within the stream)", index.display(), tok.len())));
        }
        return Ok(Some(starts));
    }
    let sep = data::chat::LEGACY_EXAMPLE_SEPARATOR;
    Ok((sep < vocab && tok.contains(&sep)).then(|| TokenDataset::separator_starts(tok, sep)))
}

/// The supervision mask of `split`: `None` when the dataset declares none (no
/// `<split>.mask.bin`), the mask when it has one. A mask that exists but cannot
/// be read, or does not cover exactly the `tokens` of the split, is an error:
/// training would otherwise run unmasked and supervise prompt tokens.
fn read_supervision_mask(dir: &Path, split: &str, tokens: usize) -> std::io::Result<Option<Vec<bool>>> {
    let path = dir.join(format!("{split}.mask.bin"));
    if !path.exists() {
        return Ok(None);
    }
    let mask = binio::read_mask_bin(&path).map_err(|e| std::io::Error::other(format!("{}: unreadable supervision mask: {e}", path.display())))?;
    if mask.len() != tokens {
        return Err(std::io::Error::other(format!("{}: supervision mask has {} entries for {tokens} tokens of the {split} split", path.display(), mask.len())));
    }
    Ok(Some(mask))
}

/// A prepared dataset whose training split is a token corpus (`train.corpus.json`, [`data::token_shard`]): the corpus
/// trains as windows that never cross a document ([`TokenDataset::from_corpus`]), read from its shards on demand. The
/// held-out split is a corpus too, or a token stream (empty: no held-out scoring). Refused: a split that is both a
/// corpus and a token stream, per-token side files beside a corpus (masks, example indexes, weights, rehearsal
/// tokens: a corpus trains every token of its documents), a dataset without `meta.json`, and a corpus whose
/// vocabulary is larger than the dataset's. `None` when the training split is not a corpus.
fn load_corpora(dir: &Path, opts: &FitOpts) -> std::io::Result<Option<Loaded>> {
    let Some(train) = data::token_shard::open_split_corpus(dir, "train")? else { return Ok(None) };
    let refuse = |why: String| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {why}", dir.display()));
    let meta = std::fs::read_to_string(dir.join("meta.json")).map_err(|e| refuse(format!("meta.json: {e}; a corpus dataset declares its vocabulary there")))?;
    let vocab = Meta::from_json(&meta).map_err(|e| refuse(format!("meta.json: {e}")))?.vocab_size as u32;
    let batch_cfg = BatchConfig { batch_size: opts.batch_size as usize, block_size: opts.block_size as usize, ..BatchConfig::default() };
    let open = |split: &str, corpus: Option<data::token_shard::TokenCorpus>| -> std::io::Result<Option<TokenDataset>> {
        for side in ["u32.bin", "bin", "mask.bin", "ex.bin", "weight.bin", "champion.bin"] {
            let file = dir.join(format!("{split}.{side}"));
            if corpus.is_some() && file.exists() {
                return Err(refuse(format!("the {split} split is a token corpus and {} is beside it; a corpus split carries nothing else", file.display())));
            }
        }
        let Some(corpus) = corpus else { return Ok(None) };
        if corpus.manifest().vocab_size > u64::from(vocab) {
            return Err(refuse(format!("the {split} corpus has a vocabulary of {} and the dataset {vocab}", corpus.manifest().vocab_size)));
        }
        Ok(Some(TokenDataset::from_corpus(std::sync::Arc::new(corpus), 0, &batch_cfg)))
    };
    let train = open("train", Some(train))?.expect("a corpus split opens");
    let val = match open("val", data::token_shard::open_split_corpus(dir, "val")?)? {
        Some(val) => val,
        None => {
            let tok = binio::read_tokens_u32(&dir.join("val"))?;
            if !tok.is_empty() && tok.len() <= batch_cfg.block_size {
                return Err(refuse(format!("the validation split has {} tokens, too few for block_size {}", tok.len(), batch_cfg.block_size)));
            }
            TokenDataset::new(tok, &batch_cfg)
        }
    };
    Ok(Some(Loaded { train, val, vocab, batch_cfg, itos: None }))
}

fn load(dir: &Path, opts: &FitOpts) -> std::io::Result<Loaded> {
    if let Some(loaded) = load_corpora(dir, opts)? {
        return Ok(loaded);
    }
    // Width-detecting read: `train.u32.bin` (large-vocab, e.g. Qwen) wins over
    // `train.bin` (u16, char/GPT-2), both surfaced as `u32`.
    let train_tok = binio::read_tokens_u32(&dir.join("train"))?;
    let val_tok = binio::read_tokens_u32(&dir.join("val"))?;

    // Vocab + mask/newline ids come from meta.json. Char datasets carry the full
    // id->char table (`itos`); large-vocab datasets carry only `vocab_size`. BPE
    // datasets without meta infer vocab from the max observed id.
    let (vocab, mask_id, newline_id, itos) = match std::fs::read_to_string(dir.join("meta.json")) {
        Ok(s) => {
            let meta = Meta::from_json(&s).map_err(std::io::Error::other)?;
            let stoi = meta.stoi();
            let mask_id = opts.mask_before.and_then(|c| stoi.get(&c).copied());
            let newline_id = stoi.get(&'\n').copied();
            let itos = if meta.itos.is_empty() { None } else { Some(meta.itos) };
            (meta.vocab_size as u32, mask_id, newline_id, itos)
        }
        Err(_) => {
            let maxid = train_tok.iter().chain(val_tok.iter()).copied().max().unwrap_or(0);
            (maxid + 1, None, None, None)
        }
    };

    // Chat / tool-call fine-tuning: a `train.mask.bin` (u8, from `data::chat`)
    // supervises only the assistant span at the TOKEN level, and
    // `train.ex.bin` indexes where each example starts. When present the mask
    // takes precedence over the char-boundary `mask_before_token`.
    let train_mask = read_supervision_mask(dir, "train", train_tok.len())?;
    let val_mask = read_supervision_mask(dir, "val", val_tok.len())?;
    // An empty validation split is the deliberate skip-eval signal and needs no mask.
    if train_mask.is_some() != val_mask.is_some() && !val_tok.is_empty() {
        return Err(std::io::Error::other(format!(
            "{}: the train split is {} and the validation split is {}; both must declare supervision the same way",
            dir.display(),
            if train_mask.is_some() { "masked" } else { "unmasked" },
            if val_mask.is_some() { "masked" } else { "unmasked" },
        )));
    }
    let has_token_mask = train_mask.is_some();
    let train_starts = example_starts(dir, "train", &train_tok, vocab)?;
    let val_starts = example_starts(dir, "val", &val_tok, vocab)?;

    let batch_cfg = BatchConfig {
        batch_size: opts.batch_size as usize,
        block_size: opts.block_size as usize,
        mask_before_token: if has_token_mask { None } else { mask_id },
        mask_per_line: opts.mask_per_line,
        // A token-masked chat dataset is sampled one example per row instead
        // (see below), which supersedes aligning a long window to an example
        // start: the window used to START at an example and then run on
        // through two dozen more.
        align_to_lines: opts.align_to_lines && !has_token_mask,
        newline_token: if has_token_mask { None } else { newline_id },
    };
    // A split shorter than `block_size` has no valid sampling window at all
    // (`TokenDataset::sample_start`'s `data.len() - block_size - 1` requires
    // `data.len() > block_size`) -- validated HERE, at the point this data
    // enters the training loop, rather than left to surface as a
    // `data.len() - block_size` integer underflow deep in a later batch draw
    // (AGENTS.md: validate everything crossing into brain from outside, at
    // the point of entry). An EMPTY split (0 samples, e.g. no
    // `validation.jsonl`) is a deliberate, supported "skip this split"
    // signal elsewhere in the codebase and is not an error here.
    let too_short = |label: &str, tok: &[u32]| -> std::io::Result<()> {
        if !tok.is_empty() && tok.len() <= batch_cfg.block_size {
            return Err(std::io::Error::other(format!(
                "{label} split has {} token(s), too few for block_size {} (need more than block_size); \
                 reduce --block or add more {label} data",
                tok.len(),
                batch_cfg.block_size
            )));
        }
        Ok(())
    };

    // A chat/tool-call dataset carries a token mask AND an example index, so
    // its examples can be told apart and each given a row of its own. Packing them into a shared window instead lets one
    // example attend to its neighbours' answers - which, for short
    // instruction-tuning examples, is most of the row - so the model can
    // drive both training and held-out loss down by copying rather than
    // learning, and neither number then says anything about how it will do on
    // a single question at serving time.
    let mk = |label: &str, tok: Vec<u32>, mask: Option<Vec<bool>>, starts: Option<Vec<usize>>| -> std::io::Result<TokenDataset> {
        let (tok, mask) = match (mask, starts) {
            // One example per row needs no window at all, so it is the one
            // path that does not care how long the split is. Padding is id 0:
            // any id the vocabulary holds, since a pad position is never a
            // target and nothing before it attends to it.
            (Some(m), Some(starts)) if m.len() == tok.len() && has_token_mask && !tok.is_empty() => {
                match TokenDataset::new_examples(tok, m, &starts, 0, &batch_cfg) {
                    Ok(d) => return Ok(d),
                    // An example longer than a row is refused, never windowed:
                    // a window across examples lets a supervised token attend
                    // to, and be trained on, another example's context.
                    Err(e) => return Err(std::io::Error::other(format!("{label}: {e}"))),
                }
            }
            (other, _) => (tok, other),
        };
        // Every remaining path draws windows, which needs a split longer than
        // one of them.
        too_short(label, &tok)?;
        Ok(match mask {
            Some(m) if m.len() == tok.len() => TokenDataset::new_with_mask(tok, m, &batch_cfg),
            _ => TokenDataset::new(tok, &batch_cfg),
        })
    };
    // Per-token loss weights (`<split>.weight.bin`, [`data::loader::split_weights_path`]): a split without the file
    // weighs every position 1.0, and a dataset with neither trains the plain loss.
    let weighed = |ds: TokenDataset, weights: Option<Vec<f32>>| match weights {
        Some(w) => ds.with_weights(w),
        None => ds,
    };
    let train_weights = data::loader::read_split_weights(dir, "train", train_tok.len())?;
    let val_weights = data::loader::read_split_weights(dir, "val", val_tok.len())?;
    // Rehearsal tokens (`<split>.champion.bin`, [`data::loader::split_champion_path`]): trained by the KL-to-champion
    // term instead of cross-entropy. Only an example dataset lays them out, one example per row.
    let train_champion = data::loader::read_split_champion(dir, "train", train_tok.len(), train_mask.as_deref())?;
    let val_champion = data::loader::read_split_champion(dir, "val", val_tok.len(), val_mask.as_deref())?;
    let beta = crate::kl::check_champion_beta(opts.champion_beta).map_err(|why| std::io::Error::new(std::io::ErrorKind::InvalidInput, why))?;
    let rehearsing = |ds: TokenDataset, champion: Option<Vec<f32>>, split: &str| match champion {
        Some(_) if ds.example_count().is_none() => Err(std::io::Error::other(format!("{}: the {split} split carries champion log-probabilities but no example index; rehearsal tokens are laid out one example per row", dir.display()))),
        Some(c) => Ok(ds.with_champion(c, beta)),
        None => Ok(ds),
    };
    Ok(Loaded {
        train: rehearsing(weighed(mk("train", train_tok, train_mask, train_starts)?, train_weights), train_champion, "train")?,
        val: rehearsing(weighed(mk("validation", val_tok, val_mask, val_starts)?, val_weights), val_champion, "validation")?,
        vocab,
        batch_cfg,
        itos,
    })
}

/// i32 targets from the loader (`-1` = ignore) reinterpreted as the model's
/// `u32` IGNORE sentinel.
pub fn targets_to_u32(y: &[i32]) -> Vec<u32> {
    y.iter().map(|&v| if v < 0 { IGNORE } else { v as u32 }).collect()
}

/// How a run's weights were obtained. The three ways of not starting from scratch are different
/// promises, each with its own entry point:
///
/// - **exact resume** ([`FitControl::state`]): weights, AdamW moments, schedule position, data order and
///   generator continue, so the run computes the updates an uninterrupted one would have;
/// - **weight warm start** ([`build_or_warm_start`], [`fit_from`]): only the weights are taken over, from a
///   checkpoint or from tensors the caller supplies; the moments, schedule, data order and generator start
///   fresh, so it is a new run that begins at those weights;
/// - **adapter continuation** (the SDK's `continue_from`): a new adapter that records the digest of the one it
///   continues as its parent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StartKind {
    /// Randomly initialised from the run's seed.
    Fresh,
    /// The weights of the checkpoint at this path; nothing else of the run that wrote it.
    WarmStart { checkpoint: std::path::PathBuf },
}

impl std::fmt::Display for StartKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StartKind::Fresh => write!(f, "fresh initialisation"),
            StartKind::WarmStart { checkpoint } => write!(f, "weight warm start from {} (weights only: optimizer moments, schedule position, data order and generator restart; an exact resume is FitControl::state)", checkpoint.display()),
        }
    }
}

/// Build a fresh model from `cfg` (finalized against `dataset_vocab`/`opts.block_size`), or WARM-START
/// it from the checkpoint already at `out`: the starting-point block shared by [`fit`] and `crates/rl`'s
/// `fit_weighted`. A warm start takes the checkpoint's weights and its own architecture (which must match
/// `opts.block_size` and `dataset_vocab`) and nothing else of the run that wrote it - AdamW's moments, the
/// learning-rate schedule's position, the data order and the generator all begin again. It is announced
/// as a warm start and returned as [`StartKind::WarmStart`]; continuing a run exactly is
/// [`FitControl::state`].
pub fn build_or_warm_start<M: Model>(cfg: M::Config, opts: &FitOpts, out: Option<&Path>, dataset_vocab: u32) -> (M, StartKind) {
    let warm = out.filter(|p| p.exists());
    let (cfg, init) = if let Some(p) = warm {
        let c = checkpoint::load(p.to_str().expect("utf-8 path"));
        let rcfg = M::Config::from_json(&c.header["config"]);
        assert_eq!(
            rcfg.block_size(),
            opts.block_size,
            "checkpoint block_size {} != --block {} - warm-start with the same --block",
            rcfg.block_size(),
            opts.block_size
        );
        assert_eq!(rcfg.vocab(), dataset_vocab, "checkpoint vocab != dataset vocab - wrong dataset for this checkpoint");
        let init = c.by_role("");
        (rcfg, init)
    } else {
        let cfg = cfg.finalize_for_dataset(dataset_vocab, opts.block_size);
        let init = M::init_weights(&cfg, opts.seed);
        (cfg, init)
    };
    let start = warm.map_or(StartKind::Fresh, |p| StartKind::WarmStart { checkpoint: p.to_path_buf() });
    eprintln!("start: {start}");
    (build_for::<M>(cfg, opts, &init).unwrap_or_else(|e| panic!("{e}")), start)
}

/// Build `M` sized for `opts`: with its layers streaming from the start when the run asks for f32 layers through a
/// window (`weights=f32`, [`Model::new_resident`]), so a model larger than the device is built for training at all;
/// a plain build at the run's GEMM arithmetic otherwise ([`Model::new_with_gemm`]), the run's other precision applied
/// by the fit loop.
pub fn build_for<M: Model>(cfg: M::Config, opts: &FitOpts, init: &std::collections::HashMap<String, Vec<f32>>) -> std::io::Result<M> {
    match opts.resident_config().map_err(std::io::Error::other)? {
        Some(resident) if resident.value == crate::resident_ft::ResidentValue::F32 => {
            M::new_resident(cfg, opts.batch_size, opts.block_size, init, &resident).map_err(std::io::Error::other)
        }
        _ => Ok(M::new_with_gemm(cfg, opts.batch_size, opts.block_size, init, opts.gemm_precision)),
    }
}

/// Ordinary causal-LM SFT - [`fit`]'s [`Objective`]. One micro-step draws an
/// unweighted `Batch::Lm` batch from the train split, forwards, and
/// backwards; eval samples the held-out val split the same way, forward-only.
/// This is exactly the step body `fit` used to run inline, unchanged, now
/// behind the [`Objective`] seam so it is not the fourth copy-paste of it.
///
/// A dataset that carries per-token loss weights (either split's
/// `<split>.weight.bin`) trains and evaluates the weighted loss instead:
/// every batch is a [`Batch::LmWeighted`] (or [`Batch::LmExamples`] followed
/// by its weights), whose loss is `sum(w_t * CE_t)` over the supervised
/// positions divided by their count - the denominator plain SFT uses, so a
/// weight scales its position's share of the gradient and nothing else. The
/// model must provide [`crate::training::TokenObjectives`]; one that does not
/// is refused in [`Objective::prepare`]. A dataset without weights takes the
/// unweighted path unchanged.
pub(crate) struct CausalLm {
    train: TokenDataset,
    val: TokenDataset,
    batch_cfg: BatchConfig,
    itos: Option<Vec<char>>,
    /// The order the training examples are drawn in, once the run has begun, partitioned to this rank (the whole
    /// stream on one rank): epochs of every example once ([`RecordSource::shuffled_epoch`]), or the run's domain
    /// mixture. `None` before [`Objective::begin`] and for a plain token stream, which is sampled in windows.
    order: Option<RankPartitioned>,
    /// The domain mixture the run draws from instead of shuffled epochs ([`causal_lm_mixture`]).
    mixture: Option<Mixture>,
    /// A mixture's saved position, restored from the cursor and applied in [`Objective::begin`].
    saved_source: Option<SourceState>,
    /// The order could not give a record under its exhaustion policy: the step drew padding and is aborted.
    exhausted: Option<SourceError>,
    /// What the run has shown the model ([`crate::exposure`]).
    exposure: ExposureTracker,
    /// The ledger came back from the resumed state's cursor.
    ledger_restored: bool,
    /// This rank's part of the deterministic training stream, `(rank, world)`:
    /// record `n` belongs to rank `n % world` and the rank drops the rest.
    /// `None` trains on the whole stream.
    shard: Option<(usize, usize)>,
    /// How many records of the whole stream have been consumed, used and
    /// dropped alike. Every rank advances it in the same steps, so record `n`
    /// is the same record on every rank. A plain token stream has no record
    /// boundaries, so there one drawn batch is one record.
    drawn_records: u64,
    /// What the micro-steps since the last [`Objective::step_work`] measured.
    work: Option<StepWork>,
    /// Send each batch as [`Batch::LmExamples`], naming the example in every row, instead of [`Batch::Lm`].
    tag_examples: bool,
    /// The dataset carries per-token loss weights: every batch is uploaded with its weights.
    weighted: bool,
    /// Pack several whole examples into each row and send [`Batch::LmPacked`] ([`causal_lm_packed`]); the packer
    /// holds the example that did not fit the last row.
    packer: Option<RowPacker>,
    /// The weight of the KL-to-champion term ([`crate::kl`]) when the dataset carries rehearsal tokens
    /// (`<split>.champion.bin`): each batch's rehearsal positions train by that term instead of cross-entropy. The run's
    /// [`FitOpts::champion_beta`], which the loaded dataset carries.
    rehearsal: Option<f32>,
    /// The KL-to-champion term summed over the micro-batches since the last [`Objective::step_work`], and their count.
    champion_kl: (f64, u32),
    /// The last completed step's mean KL-to-champion term per micro-batch, reported beside its tokens per second.
    step_champion_kl: Option<f32>,
}

/// One drawn training batch: its rows, their targets, and how many of the rows'
/// tokens are real record tokens. A row is laid out in a `block_size` row and
/// holds its example's tokens followed by padding, which is not useful.
pub(crate) struct Drawn {
    pub(crate) x: Vec<u32>,
    pub(crate) y: Vec<i32>,
    pub(crate) useful_tokens: u64,
    /// The example laid out in each row; `None` for a row of padding or of a stream that has no examples.
    picks: Vec<Option<usize>>,
    /// The loss weight of each position, aligned with `y`, when the run trains a weighted loss.
    weights: Option<Vec<f32>>,
    /// The champion log-probability of each position, aligned with `y` (NaN off the rehearsal tokens), when the run
    /// rehearses.
    champion: Option<Vec<f32>>,
    /// Each token's document id when the rows are packed ([`Batch::LmPacked`]).
    segments: Option<Vec<u32>>,
    /// The training examples the batch holds, for the exposure ledger (empty for a plain token stream).
    examples: Vec<usize>,
}

/// An example's length in tokens, of a dataset a packed run already checked holds examples.
fn example_len(ds: &TokenDataset, example: usize) -> usize {
    ds.example_len(example).unwrap_or_else(|| panic!("example {example} is not in the dataset the packer draws from"))
}

/// The packed batch of `rows` (examples the packer laid out, so they fit).
fn packed_drawn(ds: &TokenDataset, cfg: &BatchConfig, rows: &[Vec<usize>]) -> Drawn {
    let batch = ds.packed_batch(cfg, rows).unwrap_or_else(|e| panic!("the packer laid out rows the dataset refuses: {e}"));
    let examples = rows.iter().flatten().copied().collect();
    Drawn { x: batch.tokens, y: batch.targets, useful_tokens: batch.useful_tokens, picks: vec![None; rows.len()], weights: None, champion: None, segments: Some(batch.segments), examples }
}

/// The positions of `targets` that carry a target: what a batch's cross-entropy is divided by (at least 1).
fn supervised_count(targets: &[u32]) -> f32 {
    targets.iter().filter(|&&t| t != IGNORE).count().max(1) as f32
}

/// The token half of a micro-step's [`StepWork`]: what the drawn batch holds.
fn work_of(drawn: &Drawn, targets: &[u32]) -> StepWork {
    StepWork { useful_tokens: drawn.useful_tokens, supervised_positions: targets.iter().filter(|&&t| t != IGNORE).count() as u64, ..StepWork::default() }
}

/// Build the ordinary causal-LM [`Objective`] any [`Model`] can plug into
/// [`fit_with`] - the same objective [`fit`] itself uses, exposed so callers
/// with their own resume/offload/LoRA setup around model construction (e.g.
/// `qwen3::finetune`, `qwen3tts::sft`, `qwen35::finetune`) can still run the
/// one shared loop instead of copy-pasting it a fourth time. Takes exactly
/// the four fields [`load_dataset_with_itos`] returns.
pub fn causal_lm<M: Model>(
    train: TokenDataset,
    val: TokenDataset,
    batch_cfg: BatchConfig,
    itos: Option<Vec<char>>,
) -> impl Objective<M> {
    CausalLm::new(train, val, batch_cfg, itos)
}

/// [`causal_lm`] whose batches name the dataset example in every row ([`Batch::LmExamples`]), for a model that
/// reads inputs of its own per example (the images of a vision-language record).
pub fn causal_lm_examples<M: Model>(
    train: TokenDataset,
    val: TokenDataset,
    batch_cfg: BatchConfig,
    itos: Option<Vec<char>>,
) -> impl Objective<M> {
    CausalLm { tag_examples: true, ..CausalLm::new(train, val, batch_cfg, itos) }
}

/// [`causal_lm`] over PACKED rows: each row lays out several whole examples one after another (greedily, in the
/// epoch order, never splitting or dropping one: [`data::packing::RowPacker`]), each a document, and is sent as
/// [`Batch::LmPacked`] with every token's document id; no target crosses a document boundary. Held-out batches are
/// packed the same way. The model must read packed rows ([`Model::reads_packed_rows`]), or the run is refused before
/// its first step ([`crate::training::Capability::PackedRows`]). Refused for a plain token stream (it has no
/// documents) and for a dataset with per-token loss weights; a packed run cannot be sharded yet.
pub fn causal_lm_packed<M: Model>(train: TokenDataset, val: TokenDataset, batch_cfg: BatchConfig, itos: Option<Vec<char>>) -> std::io::Result<impl Objective<M>> {
    if train.example_count().is_none() || val.example_count().is_none() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, data::packing::PackingError::NoExamples.to_string()));
    }
    if train.has_weights() || val.has_weights() {
        return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "packed rows do not carry per-token loss weights yet; train this weighted dataset unpacked"));
    }
    if train.has_champion() || val.has_champion() {
        return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "packed rows do not carry rehearsal tokens yet; train this dataset unpacked"));
    }
    Ok(CausalLm { packer: Some(RowPacker::new()), ..CausalLm::new(train, val, batch_cfg, itos) })
}

/// [`causal_lm`] over a token corpus ([`TokenDataset::from_corpus`]) drawing its records from a domain mixture
/// instead of shuffled epochs: `weights` names corpus domains and their requested shares (a domain left out is not
/// trained), and `exhaustion` says what happens when a domain has delivered every record once
/// ([`data::batch_source::Mixture`]). Refused: a dataset that is not a corpus, a domain the corpus does not declare, a
/// weight that is not finite or below 0, all weights 0, and a weighted domain with nothing to train.
pub fn causal_lm_mixture<M: Model>(train: TokenDataset, val: TokenDataset, batch_cfg: BatchConfig, itos: Option<Vec<char>>, weights: &[(String, f64)], exhaustion: Exhaustion) -> std::io::Result<impl Objective<M>> {
    CausalLm::mixture(train, val, batch_cfg, itos, weights, exhaustion)
}

impl CausalLm {
    /// [`causal_lm_mixture`]'s objective.
    fn mixture(train: TokenDataset, val: TokenDataset, batch_cfg: BatchConfig, itos: Option<Vec<char>>, weights: &[(String, f64)], exhaustion: Exhaustion) -> std::io::Result<CausalLm> {
        let refuse = |why: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("mixture: {why}"));
        let corpus = train.corpus().ok_or_else(|| refuse("the training split is not a token corpus, so it has no domains to mix".to_string()))?;
        let names = corpus.manifest().domains.clone();
        let mut records: Vec<Vec<usize>> = vec![Vec::new(); names.len()];
        for e in 0..train.example_count().unwrap_or(0) {
            let doc = train.example_document(e).expect("an example of the dataset");
            records[corpus.documents()[doc].domain as usize].push(e);
        }
        let mut domains = Vec::with_capacity(weights.len());
        for (name, weight) in weights {
            let at = names.iter().position(|n| n == name).ok_or_else(|| refuse(format!("domain {name:?} is not one of the corpus's {names:?}")))?;
            if *weight > 0.0 && records[at].is_empty() {
                return Err(refuse(format!("domain {name:?} has weight {weight} and no document long enough to train")));
            }
            domains.push(MixtureDomain { name: name.clone(), records: std::mem::take(&mut records[at]), weight: *weight });
        }
        let mixture = Mixture { domains, exhaustion };
        // Checked here, before a step: the run's seed only reorders what this accepts.
        RecordSource::weighted(0, mixture.clone()).map_err(refuse)?;
        let total: f64 = mixture.domains.iter().map(|d| d.weight).sum();
        let mut obj = CausalLm::new(train, val, batch_cfg, itos);
        obj.exposure.set_requested(names.iter().map(|n| mixture.domains.iter().find(|d| &d.name == n).map_or(0.0, |d| d.weight / total)).collect());
        obj.mixture = Some(mixture);
        Ok(obj)
    }
}

impl<M: Model> Objective<M> for CausalLm {
    fn regime(&self) -> &'static str {
        "causal_lm"
    }

    /// A weighted dataset needs the model's per-token weighted loss; a model without it is refused here, before a
    /// step, rather than trained on the plain loss.
    fn prepare(&mut self, model: &mut M) -> Result<(), crate::training::Unsupported> {
        if self.packer.is_some() && !model.reads_packed_rows() {
            return Err(crate::training::Unsupported::of::<M>(crate::training::Capability::PackedRows));
        }
        if self.weighted {
            crate::training::require_token_objectives(model)?.enable_weighted_loss();
        }
        Ok(())
    }

    fn begin(&mut self, seed: u64, draws_done: u64) {
        // A sharded stream consumes every rank's records, so the loop's count of this rank's draws is not its
        // position. A resume restores the exact count from the cursor; without one (a state saved before the cursor
        // existed) the count is rebuilt from the step, `world` records for each of this rank's.
        let world = self.shard.map_or(1, |(_, world)| world as u64);
        // A packed run counts the examples it drew (a row holds a varying number), restored from its cursor.
        if self.drawn_records == 0 && self.packer.is_none() {
            self.drawn_records = draws_done * world;
        }
        if draws_done > 0 && !self.ledger_restored {
            self.exposure.mark_incomplete();
        }
        let (rank, world) = self.shard.unwrap_or((0, 1));
        let source = match &self.mixture {
            Some(mixture) => {
                let mut source = RecordSource::weighted(seed, mixture.clone()).expect("the mixture was checked when the objective was built");
                if let Some(saved) = self.saved_source.take() {
                    // A position that does not fit this mixture was refused by `restore_cursor`.
                    source.restore(&saved).expect("a mixture position checked on restore");
                }
                Some(source)
            }
            None => self.train.example_count().filter(|&n| n > 0).map(|n| RecordSource::shuffled_epoch(seed, n).positioned(self.drawn_records).expect("a shuffled epoch is positioned by its draw count")),
        };
        self.order = source.map(|source| RankPartitioned::new(source, rank, world).expect("the shard was checked by `shard`"));
    }

    /// A sharded stream's position, the records consumed: a token stream draws a batch for every record, kept or
    /// not, so only the exact count resumes it on the uninterrupted run's batches. An unsharded stream is positioned
    /// by the loop's step count and keeps none.
    /// A packed stream's position is the examples drawn from the epoch order and the example the packer holds.
    /// A run over a token corpus or a mixture keeps its position and its exposure ledger in the cursor too, so a
    /// resumed run continues both.
    fn cursor(&self) -> Option<serde_json::Value> {
        let ledger = self.train.corpus().is_some() || self.mixture.is_some();
        if self.packer.is_none() && self.shard.is_none() && !ledger {
            return None;
        }
        let mut cursor = serde_json::json!({ "drawn_records": self.drawn_records });
        if let Some(packer) = &self.packer {
            cursor["pending"] = serde_json::json!(packer.pending());
        }
        if ledger {
            cursor["exposure"] = self.exposure.save();
        }
        if let Some((_, world)) = self.shard {
            cursor["world"] = serde_json::json!(world);
        }
        if let (Some(_), Some(order)) = (&self.mixture, &self.order) {
            cursor["source"] = serde_json::to_value(order.source().state()).expect("a source state serializes");
        }
        Some(cursor)
    }

    fn restore_cursor(&mut self, cursor: &serde_json::Value) -> std::io::Result<()> {
        let records = cursor.get("drawn_records").and_then(serde_json::Value::as_u64).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "the stream position names no drawn_records"))?;
        let world = self.shard.map_or(1, |(_, world)| world as u64);
        if let Some(saved) = cursor.get("world").and_then(serde_json::Value::as_u64).filter(|&saved| saved != world) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("the stream position was saved by a world of {saved} ranks; this run has {world}")));
        }
        if let Some(saved) = cursor.get("exposure") {
            self.exposure.restore(saved)?;
            self.ledger_restored = true;
        }
        match (&self.mixture, cursor.get("source")) {
            (Some(mixture), Some(saved)) => {
                let saved: SourceState = serde_json::from_value(saved.clone()).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("the mixture's saved position: {e}")))?;
                RecordSource::weighted(0, mixture.clone()).map_err(std::io::Error::other)?.restore(&saved).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("the mixture's saved position: {e}")))?;
                self.saved_source = Some(saved);
            }
            (Some(_), None) => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "a mixture run's stream position names no mixture position")),
            (None, Some(_)) => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "a mixture run's stream position cannot resume a run without a mixture")),
            (None, None) => {}
        }
        if let Some(packer) = self.packer.as_mut() {
            let pending = match cursor.get("pending") {
                Some(serde_json::Value::Null) => None,
                Some(v) => Some(v.as_u64().and_then(|p| usize::try_from(p).ok()).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("a packed stream position holds pending example {v}, not an index")))?),
                None => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "a packed run's stream position names no pending example")),
            };
            *packer = RowPacker::resuming(pending);
            self.drawn_records = records;
            return Ok(());
        }
        if self.shard.is_none() && !self.ledger_restored && self.saved_source.is_none() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "a sharded run's stream position cannot resume an unsharded run"));
        }
        self.drawn_records = records;
        Ok(())
    }

    /// Shard the training-record stream. The stream itself is fixed by the
    /// run's seed: [`EpochOrder`] is a pure function of the seed and the draw
    /// count, and a token stream advances from the run's seeded generator, so
    /// record `n` is the same record on every rank. Rank `r` trains on record
    /// `n` exactly when `n % world == r`, which splits the stream into `world`
    /// disjoint shards whose interleaving is the unsharded stream. Every rank
    /// still consumes every record (and drops its peers'), so their generators
    /// and epoch orders stay on the same stream.
    ///
    /// On a dataset with example boundaries (the prepared JSONL a fine-tune
    /// trains on) a record is one example. A plain token stream has no record
    /// boundaries, so there one drawn batch is one record.
    ///
    /// Held-out records are deliberately NOT sharded: [`Self::eval`] scores the
    /// whole validation split, and a distributed run has rank 0 score it once
    /// and broadcast the result, so every replica selects on the same held-out
    /// loss.
    /// A mixture run's domains drawn by `weights` (one per mixture domain, in the order the mixture named them) from the
    /// next draw on ([`RecordSource::reweight`]); the exposure ledger's requested shares follow. The weights in force
    /// ride the source's state in the cursor, so a resumed run draws by them.
    fn set_domain_weights(&mut self, weights: &[f32]) -> Result<(), String> {
        let (Some(mixture), Some(order)) = (self.mixture.as_mut(), self.order.as_mut()) else {
            return Err("this run draws from no domain mixture (it shuffles every record once an epoch)".to_string());
        };
        let wide: Vec<f64> = weights.iter().map(|&w| f64::from(w)).collect();
        order.source_mut().reweight(&wide)?;
        for (d, &w) in mixture.domains.iter_mut().zip(&wide) {
            d.weight = w;
        }
        let total: f64 = wide.iter().sum();
        if let Some(corpus) = self.train.corpus() {
            let names = corpus.manifest().domains.clone();
            self.exposure.set_requested(names.iter().map(|n| mixture.domains.iter().find(|d| &d.name == n).map_or(0.0, |d| d.weight / total)).collect());
        }
        Ok(())
    }

    fn shard(&mut self, rank: usize, world: usize) -> std::io::Result<()> {
        if world == 0 || rank >= world {
            return Err(std::io::Error::other(format!("rank {rank} is not one of a world of {world}")));
        }
        if self.packer.is_some() && world > 1 {
            return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "packed rows cannot be sharded yet: each rank would pack a different number of records per step"));
        }
        self.shard = Some((rank, world));
        Ok(())
    }

    fn micro_step(&mut self, model: &M, rng: &mut Rng) -> f32 {
        let clock = std::time::Instant::now();
        let drawn = self.draw(rng);
        let targets = targets_to_u32(&drawn.y);
        self.upload(model, Split::Train, &drawn, &targets);
        let mut work = work_of(&drawn, &targets);
        work.prepare_secs = clock.elapsed().as_secs_f64();
        let pass = std::time::Instant::now();
        let loss = model.forward() + self.champion_term(model, &drawn, supervised_count(&targets));
        work.forward_secs = pass.elapsed().as_secs_f64();
        work.computed_tokens = model.computed_tokens().unwrap_or(drawn.x.len() as u64);
        let pass = std::time::Instant::now();
        model.backward();
        work.backward_secs = pass.elapsed().as_secs_f64();
        work.eliminated = model.eliminated_work().unwrap_or_default();
        self.exposure.record(&self.train, &self.batch_cfg, work.computed_tokens, work.supervised_positions, &drawn.examples);
        self.work = Some(work);
        loss
    }

    /// The `k` batches are drawn up front, in the order one at a time would
    /// draw them, so a model that overlaps them trains on the same data. A
    /// model that takes a loss denominator gets the step's mean count of
    /// supervised positions, so the step's gradient is the mean over its
    /// supervised tokens - each token weighs the same whichever record it is
    /// in - and the loss it reports is that per-token mean, the quantity a
    /// held-out evaluation measures.
    fn micro_steps(&mut self, model: &M, rng: &mut Rng, k: u32) -> f32 {
        // Data preparation is the draws and the uploads; the forward and
        // backward passes are measured around each call.
        let clock = std::time::Instant::now();
        let drawn: Vec<Drawn> = (0..k).map(|_| self.draw(rng)).collect();
        let drawn = self.regrouped_by_length(drawn);
        let targets: Vec<Vec<u32>> = drawn.iter().map(|d| targets_to_u32(&d.y)).collect();
        let mut work = StepWork { useful_tokens: drawn.iter().map(|d| d.useful_tokens).sum(), supervised_positions: targets.iter().flatten().filter(|&&t| t != IGNORE).count() as u64, ..StepWork::default() };
        let mean_supervised = work.supervised_positions as f32 / k.max(1) as f32;
        let denominator = (mean_supervised > 0.0 && model.token_objectives().is_some()).then_some(mean_supervised);
        // A rehearsing batch sets its backward's weights from its own forward, so the passes are not overlapped.
        if k > 1 && !self.tag_examples && self.packer.is_none() && self.rehearsal.is_none() {
            let batches: Vec<Batch> = drawn
                .iter()
                .zip(&targets)
                .map(|(d, y)| match &d.weights {
                    Some(weights) => Batch::LmWeighted { tokens: &d.x, targets: y, weights },
                    None => Batch::Lm { tokens: &d.x, targets: y },
                })
                .collect();
            let drew = clock.elapsed().as_secs_f64();
            let pass = std::time::Instant::now();
            if let Some(total) = model.accumulate_overlapped(&batches, denominator) {
                // An overlapped pass runs the micro-steps' forwards and
                // backwards together, so its whole time is the backward's.
                work.prepare_secs = drew;
                work.backward_secs = pass.elapsed().as_secs_f64();
                work.computed_tokens = drawn.iter().map(|d| d.x.len() as u64).sum();
                let examples: Vec<usize> = drawn.iter().flat_map(|d| d.examples.iter().copied()).collect();
                self.exposure.record(&self.train, &self.batch_cfg, work.computed_tokens, work.supervised_positions, &examples);
                self.work = Some(work);
                return total;
            }
        }
        work.prepare_secs = clock.elapsed().as_secs_f64();
        let mut total = 0.0;
        for (drawn, targets) in drawn.iter().zip(&targets) {
            let pass = std::time::Instant::now();
            self.upload(model, Split::Train, drawn, targets);
            if let (Some(tokens), Some(objectives)) = (denominator, model.token_objectives()) {
                objectives.set_loss_denominator(tokens);
            }
            work.prepare_secs += pass.elapsed().as_secs_f64();
            let pass = std::time::Instant::now();
            total += model.forward() + self.champion_term(model, drawn, denominator.unwrap_or_else(|| supervised_count(targets)));
            work.forward_secs += pass.elapsed().as_secs_f64();
            work.computed_tokens += model.computed_tokens().unwrap_or(drawn.x.len() as u64);
            let pass = std::time::Instant::now();
            model.backward();
            work.backward_secs += pass.elapsed().as_secs_f64();
            work.eliminated += model.eliminated_work().unwrap_or_default();
        }
        let examples: Vec<usize> = drawn.iter().flat_map(|d| d.examples.iter().copied()).collect();
        self.exposure.record(&self.train, &self.batch_cfg, work.computed_tokens, work.supervised_positions, &examples);
        self.work = Some(work);
        total
    }

    /// A step whose order ran out under its exhaustion policy drew padding; it is not applied, and the run stops
    /// naming the domain.
    fn step_verdict(&mut self) -> StepVerdict {
        match self.exhausted.take() {
            Some(why) => StepVerdict::Abort(std::io::Error::other(why.to_string())),
            None => StepVerdict::Apply,
        }
    }

    fn updates_applied(&mut self, applied: u32) {
        self.exposure.updates_applied(applied);
    }

    fn exposure(&self) -> Option<crate::exposure::Exposure> {
        Some(self.exposure.totals())
    }

    fn exposure_ledger(&self) -> Option<crate::exposure::ExposureLedger> {
        Some(self.exposure.ledger())
    }

    fn step_work(&mut self) -> Option<StepWork> {
        if self.rehearsal.is_some() {
            let (sum, batches) = std::mem::take(&mut self.champion_kl);
            self.step_champion_kl = (batches > 0).then(|| (sum / f64::from(batches)) as f32);
        }
        self.work.take()
    }

    /// A rehearsing run's KL-to-champion term, per micro-batch over the step's supervised positions.
    fn step_log(&self) -> Option<String> {
        self.step_champion_kl.map(|kl| format!("champion_kl {kl:.4}"))
    }

    fn metrics(&self) -> Vec<(&'static str, f32)> {
        self.step_champion_kl.map(|kl| vec![("champion_kl", kl)]).unwrap_or_default()
    }

    fn loss_probe(&mut self, model: &M, rng: &mut Rng) -> f32 {
        let drawn = self.sample(Split::Train, rng);
        let targets = targets_to_u32(&drawn.y);
        self.upload(model, Split::Train, &drawn, &targets);
        model.forward() + self.held_out_champion_term(model, &drawn, supervised_count(&targets))
    }

    /// Held-out records are intentionally not sharded: the whole validation
    /// split is scored as one held-out loss. A distributed run has rank 0 do
    /// the scoring and shares the value, so early stopping decides the same
    /// thing on every replica.
    fn eval(&mut self, model: &M, rng: &mut Rng, batches: u32) -> Option<f32> {
        if batches == 0 {
            if let Some(count) = self.val.example_count() {
                return self.eval_every_example(model, count);
            }
        }
        let mut total = 0.0;
        for _ in 0..batches.max(1) {
            let drawn = self.sample(Split::Val, rng);
            let targets = targets_to_u32(&drawn.y);
            self.upload(model, Split::Val, &drawn, &targets);
            total += model.forward() + self.held_out_champion_term(model, &drawn, supervised_count(&targets));
        }
        Some(total / batches.max(1) as f32)
    }

    fn itos(&self) -> Option<&[char]> {
        self.itos.as_deref()
    }
}

impl CausalLm {
    pub(crate) fn new(train: TokenDataset, val: TokenDataset, batch_cfg: BatchConfig, itos: Option<Vec<char>>) -> CausalLm {
        let rehearsal = train.champion_beta().or(val.champion_beta());
        // Rehearsal tokens leave the cross-entropy through the batch's weights, so a rehearsing run is a weighted one.
        let weighted = train.has_weights() || val.has_weights() || rehearsal.is_some();
        let exposure = ExposureTracker::new(&train, &batch_cfg);
        CausalLm {
            train,
            val,
            batch_cfg,
            itos,
            order: None,
            mixture: None,
            saved_source: None,
            exhausted: None,
            exposure,
            ledger_restored: false,
            shard: None,
            drawn_records: 0,
            work: None,
            tag_examples: false,
            weighted,
            packer: None,
            rehearsal,
            champion_kl: (0.0, 0),
            step_champion_kl: None,
        }
    }

    /// After the forward of `drawn` (uploaded by [`Self::upload`]): the KL-to-champion term of its rehearsal tokens
    /// over `denominator`, the count the forward's cross-entropy is divided by, with the backward's weights set for
    /// it ([`crate::kl::apply_champion_kl`]); counted toward the step's report. 0 for a batch of a run that does not
    /// rehearse.
    fn champion_term<M: Model>(&mut self, model: &M, drawn: &Drawn, denominator: f32) -> f32 {
        let term = self.held_out_champion_term(model, drawn, denominator);
        if drawn.champion.is_some() {
            self.champion_kl.0 += f64::from(term);
            self.champion_kl.1 += 1;
        }
        term
    }

    /// [`Self::champion_term`] of a batch that is not trained on (a held-out or probe batch): not counted.
    fn held_out_champion_term<M: Model>(&self, model: &M, drawn: &Drawn, denominator: f32) -> f32 {
        let (Some(champion), Some(weights), Some(beta)) = (drawn.champion.as_deref(), drawn.weights.as_deref(), self.rehearsal) else { return 0.0 };
        crate::kl::apply_champion_kl(crate::training::objectives(model), weights, champion, beta, denominator) as f32
    }

    /// The champion log-probabilities of the example batch `picks` names, when the run rehearses.
    fn run_champion(&self, ds: &TokenDataset, picks: &[Option<usize>]) -> Option<Vec<f32>> {
        self.rehearsal?;
        Some(ds.example_champion(&self.batch_cfg, picks).unwrap_or_else(|| vec![f32::NAN; picks.len() * self.batch_cfg.block_size]))
    }

    /// The weights a batch is uploaded with: `None` for an unweighted run, else the batch's own (1.0 everywhere for
    /// a split that carries none, while the other split does).
    fn run_weights(&self, weights: Option<Vec<f32>>, positions: usize) -> Option<Vec<f32>> {
        self.weighted.then(|| weights.unwrap_or_else(|| vec![1.0; positions]))
    }

    /// This rank's next training batch: `batch_size` records of the stream that
    /// belong to its shard, or the next whole batch when the run is not
    /// sharded.
    pub(crate) fn draw(&mut self, rng: &mut Rng) -> Drawn {
        if self.packer.is_some() {
            // A packed run is never sharded across more than one rank (`shard` refuses it).
            return self.draw_packed(rng);
        }
        let Some((rank, world)) = self.shard else {
            return self.draw_next(rng);
        };
        if self.order.is_some() {
            // Record granularity: `batch_size` records whose stream index belongs to this rank
            // ([`RankPartitioned::take`]). Every rank consumes the same records and ends on a whole round of `world`,
            // so every rank stands at the same stream position between steps, the position a resumed run starts from.
            return self.draw_ordered();
        }
        // A plain token stream has no record boundaries: its drawn batch is the
        // record, so the rank keeps one batch out of every `world`, and draws
        // the whole round so every rank's generator stands at the same place.
        let mut kept = None;
        for _ in 0..world {
            let index = self.drawn_records;
            self.drawn_records += 1;
            let batch = self.draw_next(rng);
            if index % world as u64 == rank as u64 {
                kept = Some(batch);
            }
        }
        kept.expect("one record of every round of `world` belongs to each rank")
    }

    /// Load a drawn batch into `model`: as [`Batch::LmPacked`] when its rows are packed, as [`Batch::LmExamples`] when
    /// the run names the examples, else [`Batch::Lm`], or [`Batch::LmWeighted`] when it carries weights (a named batch
    /// takes them after it is set).
    fn upload<M: Model>(&self, model: &M, split: Split, drawn: &Drawn, targets: &[u32]) {
        let (tokens, picks) = (&drawn.x[..], &drawn.picks[..]);
        if let Some(segments) = &drawn.segments {
            model.set_batch(Batch::LmPacked { tokens, targets, segments });
            return;
        }
        // Rehearsal positions leave the forward's cross-entropy; their term is added after it ([`Self::champion_term`]).
        let forward_weights = drawn.champion.as_deref().zip(drawn.weights.as_deref()).map(|(champion, weights)| crate::kl::forward_weights(weights, champion));
        match (self.tag_examples, forward_weights.as_deref().or(drawn.weights.as_deref())) {
            (true, weights) => {
                model.set_batch(Batch::LmExamples { split, tokens, targets, examples: picks });
                if let Some(weights) = weights {
                    crate::training::objectives(model).set_loss_weights(weights);
                }
            }
            (false, Some(weights)) => model.set_batch(Batch::LmWeighted { tokens, targets, weights }),
            (false, None) => model.set_batch(Batch::Lm { tokens, targets }),
        }
    }

    /// A random batch of `split` (the loss probe's and a sampled evaluation's): random windows or examples with the
    /// run's weights, or for a packed run rows packed with randomly drawn examples.
    fn sample(&self, split: Split, rng: &mut Rng) -> Drawn {
        let ds = match split {
            Split::Train => &self.train,
            Split::Val => &self.val,
        };
        if self.packer.is_some() {
            let count = ds.example_count().expect("a packed run holds examples") as i64;
            let rows = RowPacker::new().fill(self.batch_cfg.batch_size, self.batch_cfg.block_size, |e| example_len(ds, e), || Some(rng.gen_range_inclusive(0, count - 1) as usize));
            return packed_drawn(ds, &self.batch_cfg, &rows);
        }
        let (x, y, picks, weights) = ds.get_batch_examples_weighted(&self.batch_cfg, rng);
        let weights = self.run_weights(weights, x.len());
        let champion = self.run_champion(ds, &picks);
        Drawn { useful_tokens: x.len() as u64, x, y, picks, weights, champion, segments: None, examples: Vec::new() }
    }

    /// The next packed batch of the epoch order (a random one before the run has begun).
    fn draw_packed(&mut self, rng: &mut Rng) -> Drawn {
        let (Some(order), Some(packer)) = (self.order.as_mut(), self.packer.as_mut()) else {
            return self.sample(Split::Train, rng);
        };
        let train = &self.train;
        let mut drawn = 0u64;
        let mut exhausted = None;
        let rows = packer.fill(self.batch_cfg.batch_size, self.batch_cfg.block_size, |e| example_len(train, e), || match order.source_mut().next_record() {
            Ok(pick) => {
                drawn += 1;
                Some(pick)
            }
            Err(why) => {
                exhausted.get_or_insert(why);
                None
            }
        });
        self.drawn_records += drawn;
        if let Some(why) = exhausted {
            self.exhausted.get_or_insert(why);
        }
        packed_drawn(train, &self.batch_cfg, &rows)
    }

    /// This rank's next `batch_size` records of the order, laid out one a row. An order that runs out under its
    /// exhaustion policy gives a batch of padding (no target, so no gradient) and the step is aborted
    /// ([`Objective::step_verdict`]): nothing is drawn in its place.
    fn draw_ordered(&mut self) -> Drawn {
        let order = self.order.as_mut().expect("drawn in order only once the order is built");
        let picks: Vec<Option<usize>> = match order.take(self.batch_cfg.batch_size) {
            Ok(records) => records.into_iter().map(Some).collect(),
            Err(why) => {
                self.exhausted.get_or_insert(why);
                vec![None; self.batch_cfg.batch_size]
            }
        };
        self.drawn_records = order.source().drawn();
        self.draw_examples(&picks).expect("a stream with an order has example rows")
    }

    /// The next batch of the whole (unsharded) stream: the next examples of
    /// the epoch order, else (before the run has begun, or for a stream of
    /// tokens) a random draw.
    fn draw_next(&mut self, rng: &mut Rng) -> Drawn {
        if self.order.is_some() {
            return self.draw_ordered();
        }
        let (x, y, picks, weights) = self.train.get_batch_examples_weighted(&self.batch_cfg, rng);
        let weights = self.run_weights(weights, x.len());
        let champion = self.run_champion(&self.train, &picks);
        // A window drawn from a token stream is all real tokens: the stream has
        // no record boundary to pad at.
        Drawn { useful_tokens: x.len() as u64, x, y, picks, weights, champion, segments: None, examples: Vec::new() }
    }

    /// The step's examples laid out again in micro-batches of similar length ([`data::packing::group_by_length`]): a
    /// micro-batch of several rows is computed to its longest row, so records of one length share one. The examples
    /// are the step's, drawn in the order they always were; only which of them share a micro-batch changes. A step
    /// that is one micro-batch, a batch of one row, packed rows and a plain token stream (which has no examples to
    /// regroup) are left as drawn.
    fn regrouped_by_length(&self, drawn: Vec<Drawn>) -> Vec<Drawn> {
        let rows = self.batch_cfg.batch_size;
        if drawn.len() < 2 || rows < 2 || self.packer.is_some() {
            return drawn;
        }
        let picks: Vec<Option<usize>> = drawn.iter().flat_map(|d| d.picks.iter().copied()).collect();
        let Some(lengths) = self.train.example_lengths(&picks).filter(|_| picks.iter().all(Option::is_some)) else {
            return drawn;
        };
        let at: Vec<usize> = (0..picks.len()).collect();
        data::packing::group_by_length(&at, |i| lengths[i], rows)
            .into_iter()
            .map(|group| {
                let picks: Vec<Option<usize>> = group.iter().map(|&i| picks[i]).collect();
                self.draw_examples(&picks).expect("the examples of a drawn batch index the dataset they were drawn from")
            })
            .collect()
    }

    /// The example batch `picks` names, with the number of its rows' own tokens.
    /// `None` for a plain token stream, which has no examples.
    fn draw_examples(&self, picks: &[Option<usize>]) -> Option<Drawn> {
        let (x, y) = self.train.example_batch(&self.batch_cfg, picks)?;
        let useful_tokens = self.train.example_lengths(picks)?.iter().sum::<usize>() as u64;
        let weights = self.run_weights(self.train.example_weights(&self.batch_cfg, picks), x.len());
        let champion = self.run_champion(&self.train, picks);
        let examples = picks.iter().flatten().copied().collect();
        Some(Drawn { x, y, useful_tokens, picks: picks.to_vec(), weights, champion, segments: None, examples })
    }

    /// The mean per-position loss over every supervised position of the
    /// validation split's `count` examples, each a row once, in order:
    /// [`Model::forward`] returns a batch's mean over its supervised
    /// positions, so each batch is weighted back by them. `None` when no
    /// position is supervised.
    fn eval_every_example<M: Model>(&self, model: &M, count: usize) -> Option<f32> {
        let rows = self.batch_cfg.batch_size.max(1);
        let (mut sum, mut positions) = (0.0f64, 0usize);
        if self.packer.is_some() {
            // Every example once, in order, packed as the training rows are.
            let (mut packer, mut order) = (RowPacker::new(), 0..count);
            loop {
                let picked = packer.fill(rows, self.batch_cfg.block_size, |e| example_len(&self.val, e), || order.next());
                if picked.iter().all(Vec::is_empty) {
                    break;
                }
                let drawn = packed_drawn(&self.val, &self.batch_cfg, &picked);
                let supervised = drawn.y.iter().filter(|&&t| t != data::loader::IGNORE).count();
                if supervised > 0 {
                    let targets = targets_to_u32(&drawn.y);
                    self.upload(model, Split::Val, &drawn, &targets);
                    sum += f64::from(model.forward()) * supervised as f64;
                    positions += supervised;
                }
            }
            return (positions > 0).then(|| (sum / positions as f64) as f32);
        }
        let mut first = 0;
        while first < count {
            let (x, y) = self.val.example_rows(&self.batch_cfg, first)?;
            let supervised = y.iter().filter(|&&t| t != data::loader::IGNORE).count();
            if supervised > 0 {
                let targets = targets_to_u32(&y);
                let picks: Vec<Option<usize>> = (first..first + rows).map(Some).collect();
                let weights = self.run_weights(self.val.example_weights(&self.batch_cfg, &picks), x.len());
                let champion = self.run_champion(&self.val, &picks);
                let drawn = Drawn { useful_tokens: 0, x, y, picks, weights, champion, segments: None, examples: Vec::new() };
                self.upload(model, Split::Val, &drawn, &targets);
                sum += f64::from(model.forward() + self.held_out_champion_term(model, &drawn, supervised as f32)) * supervised as f64;
                positions += supervised;
            }
            first += rows;
        }
        (positions > 0).then(|| (sum / positions as f64) as f32)
    }
}

/// How much of the trainable set the best-checkpoint keeper will hold in host
/// memory by default before writing it to disk instead.
///
/// A full finetune's trainable set IS the model, and a second host-side copy
/// of it is not free. A LoRA run's is the adapter alone - about 5M floats
/// where the checkpoint it would otherwise rewrite is 600M - so the case that
/// pays for this fits with room to spare. A 27B model's rank-16 adapter is not
/// that case (117M floats): past the budget the best copy goes to disk
/// (see `spill_path`), never away.
const BEST_IN_MEMORY_FLOATS: usize = 64 << 20;

/// The trainable parameters, if they fit `budget` floats.
///
/// `None` means "too large to hold": the caller falls back to writing the
/// checkpoint, which is what this replaces. Reading stops as soon as the
/// budget is passed, so an oversized model is not fully copied just to
/// discover it does not fit.
fn hold_trainable<M: Model>(model: &M, budget: usize) -> Option<HashMap<String, Vec<f32>>> {
    let mut held = HashMap::new();
    let mut floats = 0usize;
    for name in model.param_names() {
        let w = model.read_weight(&name);
        floats += w.len();
        if floats > budget {
            return None;
        }
        held.insert(name, w);
    }
    Some(held)
}

/// The file the best parameters of a run are spilled to when they are too large to hold in
/// memory and the run has no checkpoint path: beside its training state, so it survives the
/// process exactly as the state does.
fn spill_path(state: &Path) -> std::path::PathBuf {
    state.with_extension("best")
}

/// Write the trainable parameters to `path`, atomically (a crash leaves the previous best).
fn write_spill<M: Model>(model: &M, path: &Path) -> std::io::Result<()> {
    let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = model
        .param_names()
        .into_iter()
        .map(|name| {
            let w = model.read_weight(&name);
            (name, vec![w.len() as u64], w)
        })
        .collect();
    let path_str = path.to_str().ok_or_else(|| std::io::Error::other(format!("{}: not a UTF-8 path", path.display())))?;
    checkpoint::st::save_safetensors(path_str, &tensors, &serde_json::json!({"format": "brain-best-parameters-v1"}), None)
}

/// The parameters [`write_spill`] wrote.
fn read_spill(path: &Path) -> std::io::Result<HashMap<String, Vec<f32>>> {
    let path_str = path.to_str().ok_or_else(|| std::io::Error::other(format!("{}: not a UTF-8 path", path.display())))?;
    Ok(checkpoint::st::load_safetensors(path_str)?.tensors)
}

/// What to do after one held-out evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Watch {
    /// The best held-out loss so far. Keep this checkpoint.
    Improved,
    /// Worse than the best, but not for long enough to stop.
    Wait,
    /// It has not improved for `patience` evaluations. Stop, and keep the
    /// checkpoint from the best one.
    Stop,
}

/// Watches the held-out loss and decides when training has stopped learning
/// the task and started learning the rows.
///
/// The signal is the DIVERGENCE: training loss falling while held-out loss
/// rises. Watching the training loss alone cannot see it - that curve looks
/// healthy all the way into memorisation, and on a small dataset it reaches
/// ~0 while the model gets worse at everything it was not shown.
///
/// Separate from [`fit_with`] so the policy can be tested against a sequence
/// of losses rather than against a GPU.
#[derive(Clone, Debug)]
pub struct EarlyStop {
    patience: u32,
    best: f32,
    since_improved: u32,
}

impl EarlyStop {
    /// `patience` evaluations without improvement before stopping. `0`
    /// disarms it: nothing is watched and nothing stops.
    pub fn new(patience: u32) -> EarlyStop {
        EarlyStop { patience, best: f32::INFINITY, since_improved: 0 }
    }

    /// [`Self::new`] as it stood after `since_improved` evaluations past a
    /// best of `best`: a watch continued from a saved state.
    pub fn resumed(patience: u32, best: f32, since_improved: u32) -> EarlyStop {
        EarlyStop { best, since_improved, ..EarlyStop::new(patience) }
    }

    pub fn armed(&self) -> bool {
        self.patience > 0
    }

    /// The best held-out loss seen. `f32::INFINITY` before the first one.
    pub fn best(&self) -> f32 {
        self.best
    }

    /// Evaluations since the best one.
    pub fn since_improved(&self) -> u32 {
        self.since_improved
    }

    /// Record one held-out loss and say what to do about it.
    ///
    /// A NaN is treated as no improvement rather than as a new best: a
    /// diverged step must not be allowed to claim the checkpoint.
    pub fn observe(&mut self, eval: f32) -> Watch {
        if !self.armed() {
            return Watch::Wait;
        }
        if eval < self.best {
            self.best = eval;
            self.since_improved = 0;
            return Watch::Improved;
        }
        self.since_improved += 1;
        if self.since_improved >= self.patience {
            Watch::Stop
        } else {
            Watch::Wait
        }
    }
}

/// One periodic held-out evaluation of a [`fit_controlled`] run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evaluation {
    /// Steps completed when it was taken.
    pub step: u32,
    /// The mean training loss of the steps since the previous evaluation
    /// (since the start, for the first): the training side of the curve,
    /// measured over the same stretch as the held-out side.
    pub train_loss: f32,
    /// The held-out loss [`Objective::eval`] measured.
    pub eval_loss: f32,
}

/// The evaluation whose parameters a run that selects on held-out loss
/// kept.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeptBest {
    pub step: u32,
    pub eval_loss: f32,
}

/// What a run that selects on held-out loss carries between evaluations:
/// the watch, the best parameters, and the curve so far. Saved with the
/// exact-resume state, so a run continued from one resumes its selection
/// where it stood.
struct Selection {
    watch: EarlyStop,
    /// The best parameters, held rather than written (see `hold_trainable`).
    held: Option<HashMap<String, Vec<f32>>>,
    /// The best parameters are in the spill file beside the training state (see `spill_path`):
    /// a set too large to hold, and with no checkpoint path to write it to.
    spilled: bool,
    best_step: Option<u32>,
    evaluations: Vec<Evaluation>,
    /// The training losses since the last evaluation.
    interval_sum: f32,
    interval_count: u32,
    /// The cooldown the run is in, once its patience has run out.
    cooldown: Option<Cooldown>,
}

/// A cooldown in progress: the rate falls linearly from where the run stood
/// to its floor over `steps`, the first of which is `first_step`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cooldown {
    first_step: u32,
    steps: u32,
    from_lr: f32,
}

impl Cooldown {
    /// The rate at `step` (0-based): the last step of the cooldown is at the floor.
    fn lr(&self, step: u32, floor: f32) -> f32 {
        let done = (step + 1 - self.first_step).min(self.steps) as f32 / self.steps as f32;
        self.from_lr + (floor - self.from_lr) * done
    }

    /// Whether `step` is the last of the cooldown.
    fn ends_at(&self, step: u32) -> bool {
        step + 1 >= self.first_step + self.steps
    }
}

impl Selection {
    fn new(opts: &FitOpts) -> Selection {
        Selection { watch: EarlyStop::new(opts.patience), held: None, spilled: false, best_step: None, evaluations: Vec::new(), interval_sum: 0.0, interval_count: 0, cooldown: None }
    }

    /// Whether the run keeps its best evaluation's parameters.
    fn selecting(&self) -> bool {
        self.watch.armed()
    }

    fn step_trained(&mut self, loss: f32) {
        self.interval_sum += loss;
        self.interval_count += 1;
    }

    /// Close the interval since the last evaluation with its mean training loss.
    fn take_interval(&mut self) -> f32 {
        let mean = if self.interval_count == 0 { f32::NAN } else { self.interval_sum / self.interval_count as f32 };
        self.interval_sum = 0.0;
        self.interval_count = 0;
        mean
    }

    /// The selection as the state file records it; floats as their bits.
    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "best_bits": self.watch.best().to_bits(),
            "since_improved": self.watch.since_improved(),
            "best_step": self.best_step,
            "held": self.held.is_some(),
            "spilled": self.spilled,
            "interval_sum_bits": self.interval_sum.to_bits(),
            "interval_count": self.interval_count,
            "cooldown": self.cooldown.map(|c| serde_json::json!([c.first_step, c.steps, c.from_lr.to_bits()])),
            "evaluations": self.evaluations.iter().map(|e| serde_json::json!([e.step, e.train_loss.to_bits(), e.eval_loss.to_bits()])).collect::<Vec<_>>(),
        })
    }

    /// The selection a state file recorded, its held parameters read from
    /// `tensors` by their `best:` names. `None` when the record is not one
    /// [`Self::to_json`] wrote.
    fn from_json(opts: &FitOpts, value: &serde_json::Value, tensors: &HashMap<String, Vec<f32>>) -> Option<Selection> {
        let bits = |v: &serde_json::Value| v.as_u64().and_then(|b| u32::try_from(b).ok()).map(f32::from_bits);
        let count = |v: &serde_json::Value| v.as_u64().and_then(|b| u32::try_from(b).ok());
        let evaluations = value["evaluations"]
            .as_array()?
            .iter()
            .map(|e| Some(Evaluation { step: count(&e[0])?, train_loss: bits(&e[1])?, eval_loss: bits(&e[2])? }))
            .collect::<Option<Vec<_>>>()?;
        let held = value["held"].as_bool()?.then(|| {
            tensors.iter().filter_map(|(name, w)| name.strip_prefix("best:").map(|n| (n.to_string(), w.clone()))).collect::<HashMap<_, _>>()
        });
        Some(Selection {
            watch: EarlyStop::resumed(opts.patience, bits(&value["best_bits"])?, count(&value["since_improved"])?),
            held,
            spilled: value["spilled"].as_bool().unwrap_or(false),
            best_step: match &value["best_step"] {
                serde_json::Value::Null => None,
                step => Some(count(step)?),
            },
            evaluations,
            interval_sum: bits(&value["interval_sum_bits"])?,
            interval_count: count(&value["interval_count"])?,
            cooldown: match &value["cooldown"] {
                serde_json::Value::Null => None,
                c => Some(Cooldown { first_step: count(&c[0])?, steps: count(&c[1])?, from_lr: bits(&c[2])? }),
            },
        })
    }
}

/// The one training/eval/checkpoint loop, generic over any [`Objective`].
/// Owns everything that must NOT vary per objective: cosine-with-warmup LR,
/// grad accumulation and its averaging scale, global-norm clipping, AdamW,
/// wall-clock checkpointing, eval cadence, and the final save. Always calls
/// [`Model::save_with_itos`] (asking `obj` for its [`Objective::itos`]) -
/// never [`Model::save`] - so no objective can silently drop the char vocab
/// the way `rl::fit_weighted` used to.
///
/// The initial (pre-training) loss estimate runs 5 [`Objective::micro_step`]s
/// on a throwaway clone of the rng stream, exactly mirroring the original
/// inline loops' 5-batch train-split sample: it uses the same batches
/// `micro_step`'s own accumulation loop draws (train split, whatever
/// per-position weighting the objective applies), just discarded (via the
/// following [`Model::zero_grads`]) before the first real optimizer step.
///
/// [`fit_controlled`] with no caller in the loop: every step runs, and the
/// run starts from whatever `model` holds. Returns `(initial_loss,
/// final_loss)`.
pub fn fit_with<M: Model, O: Objective<M>>(model: M, obj: O, opts: &FitOpts, out: Option<&Path>) -> std::io::Result<(f32, f32)> {
    let (report, _) = fit_controlled(model, obj, opts, out, FitControl::default())?;
    Ok((report.initial_loss, report.final_loss.unwrap_or(report.initial_loss)))
}

/// What one completed optimizer step did, measured: the seconds each phase of
/// the step took and the tokens it accounted for.
///
/// The four phases partition the step's wall time - the objective measures the
/// batches it prepares and the forward and backward passes it runs, and
/// [`fit_controlled`] measures the optimizer, gradients reduction included. A
/// phase an objective does not measure is `0`; the periodic evaluation, when a
/// step is due one, is not part of any phase. The loss estimate a run takes
/// before its first step is not a step and is not counted either.
///
/// `useful_tokens` against `computed_tokens` is what makes padding
/// measurable: a record padded up to a longer row's length is paid for in the
/// second and not in the first, and [`Self::padded_tokens`] is the
/// difference.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepWork {
    /// Seconds drawing the step's batches from the dataset and uploading them.
    pub prepare_secs: f64,
    /// Seconds in the step's forward passes.
    pub forward_secs: f64,
    /// Seconds in the step's backward passes.
    pub backward_secs: f64,
    /// Seconds in the optimizer: zeroing gradients, reducing them across
    /// ranks, AdamW, and waiting for the device to finish the step.
    pub optimizer_secs: f64,
    /// Tokens of the records this step trained on, row padding excluded.
    pub useful_tokens: u64,
    /// Tokens the model actually computed: the run length of every row the
    /// step's forward saw ([`Model::computed_tokens`]), so row padding and
    /// the rounding to whole GDN chunks appear here.
    pub computed_tokens: u64,
    /// Positions carrying a supervised target (the loss denominator).
    pub supervised_positions: u64,
    /// The device memory after the step, with the peak of live bytes over the step: read from the model's device
    /// ([`Model::optimizer_parts`]) where its backend accounts for its allocations.
    pub device_memory: Option<gpu_core::MemoryUsage>,
    /// Work the model's passes did not dispatch because it could not change the result
    /// ([`Model::eliminated_work`], summed over the step's micro-batches): zero where the model eliminates nothing.
    pub eliminated: EliminatedWork,
}

/// Work a model's passes left out because it could not change the loss or any gradient, priced from what was not
/// dispatched (the skipped GEMMs' shapes), never inferred from how many positions were supervised. Today: the chunks of
/// a chunked LM head whose rows all carry IGNORE ([`crate::head_ce::LiveChunks`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EliminatedWork {
    /// Rows of the LM head computed in neither pass.
    pub head_rows: u64,
    /// FLOPs of the skipped forward GEMMs (`2 m n k` each).
    pub forward_flops: u64,
    /// FLOPs of the skipped backward GEMMs.
    pub backward_flops: u64,
}

impl std::ops::AddAssign for EliminatedWork {
    fn add_assign(&mut self, o: EliminatedWork) {
        self.head_rows += o.head_rows;
        self.forward_flops += o.forward_flops;
        self.backward_flops += o.backward_flops;
    }
}

impl StepWork {
    /// Tokens computed that carried no record token: the padded work the step
    /// paid for.
    pub fn padded_tokens(&self) -> u64 {
        self.computed_tokens.saturating_sub(self.useful_tokens)
    }

    /// The step's measured wall time: its four phases.
    pub fn step_secs(&self) -> f64 {
        self.prepare_secs + self.forward_secs + self.backward_secs + self.optimizer_secs
    }

    /// Record tokens per second of step time.
    pub fn useful_tokens_per_s(&self) -> f64 {
        rate(self.useful_tokens, self.step_secs())
    }

    /// Tokens computed per second of step time.
    pub fn computed_tokens_per_s(&self) -> f64 {
        rate(self.computed_tokens, self.step_secs())
    }
}

fn rate(tokens: u64, secs: f64) -> f64 {
    if secs > 0.0 {
        tokens as f64 / secs
    } else {
        0.0
    }
}

/// Where a training loop's wall time has gone since it started, as of a [`StepReport`]: cumulative, so a reader
/// takes a phase's share from one report. The loop starts once the model and the data are prepared, so a caller that
/// times its run from before the build sees that preparation as the difference between its own wall time and
/// [`Self::elapsed_secs`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LoopTime {
    /// Seconds since the loop started.
    pub elapsed_secs: f64,
    /// Seconds inside optimizer steps ([`StepWork::step_secs`] summed): drawing batches, forward, backward, optimizer.
    pub steps_secs: f64,
    /// Seconds scoring the held-out or monitoring set, with the evaluation snapshots and the best parameters it keeps.
    pub evaluation_secs: f64,
    /// Seconds writing checkpoints, the training state and published versions.
    pub checkpoint_secs: f64,
    /// Seconds waiting for the objective's next records (a run fed while it goes on).
    pub waiting_for_records_secs: f64,
    /// Record tokens the steps trained on ([`StepWork::useful_tokens`] summed).
    pub useful_tokens: u64,
}

impl LoopTime {
    /// Record tokens per second inside optimizer steps.
    pub fn step_tokens_per_s(&self) -> f64 {
        rate(self.useful_tokens, self.steps_secs)
    }
}

/// One completed optimizer step, as [`fit_controlled`] hands it to
/// [`FitControl::on_step`].
#[derive(Clone, Debug, PartialEq)]
pub struct StepReport {
    /// Steps completed so far in the whole run, this one included (1-based,
    /// and global: a resumed run continues the count).
    pub step: u32,
    /// The run's total, [`FitOpts::steps`].
    pub steps: u32,
    /// This step's training loss, averaged over its accumulation micro-steps.
    pub loss: f32,
    /// The learning rate this step ran at.
    pub lr: f32,
    /// The global gradient norm the step's clip measured, when the model reports it
    /// ([`Model::last_grad_norm`]).
    pub grad_norm: Option<f32>,
    /// What the step measured: its phases' seconds, its token accounting and its device memory.
    pub work: StepWork,
    /// The held-out loss measured right after this step, when an evaluation was due ([`FitOpts::eval_interval`]).
    pub eval_loss: Option<f32>,
    /// What the objective measured in the step, by name ([`Objective::metrics`]): the policy-gradient
    /// objective's clip fraction, KL and importance ratio, for example. Empty for an objective with none.
    pub metrics: Vec<(&'static str, f32)>,
    /// Where the loop's wall time has gone so far, this step and its evaluation included.
    pub time: LoopTime,
    /// What the run has shown the model so far, cumulated over its steps ([`crate::exposure`]); `None` for an
    /// objective that keeps no ledger ([`Objective::exposure`]).
    pub exposure: Option<crate::exposure::Exposure>,
    /// Each auxiliary objective term's loss, weight, contribution, valid tokens and interval for this step
    /// ([`FitOpts::objectives`]); empty without terms.
    pub terms: Vec<crate::objectives::TermReport>,
    /// The optimizer's diagnostics, on a step [`crate::optimizer::OptimizerSpec::diagnostics_every`] made due; their
    /// cost is part of [`StepWork::optimizer_secs`].
    pub optimizer: Option<crate::optimizer::OptimizerDiagnostics>,
    /// What the run has done in total as of this step: steps attempted, applied and skipped, tokens forwarded.
    pub ledger: crate::runctl::RunLedger,
    /// What a pipelined model's stages measured in this step ([`Model::take_pipeline_step`]); `None` for a model that
    /// is not a pipeline, or a step whose micro-batches did not run through the stages together.
    pub pipeline: Option<crate::PipelineStepReport>,
    /// What the PipeTempo experiment arm's segment did, when the run is driven by it (the arm's own driver, `TempoFit`):
    /// a segment of stage-local updates, never a synchronous step. `None` for every step of [`fit_controlled`].
    pub tempo: Option<crate::pipesched::TempoSegmentReport>,
}

/// What a caller controls about a [`fit_controlled`] run beyond [`FitOpts`].
#[derive(Default)]
pub struct FitControl<'a> {
    /// Called after every optimizer step. Returning `false` stops the run at
    /// that step boundary - after writing the resume state when [`Self::state`]
    /// is set, so the run can be continued exactly.
    pub on_step: Option<&'a mut dyn FnMut(&StepReport) -> bool>,
    /// Exact resume: the file this run's training state is written to, and
    /// read back from when it already exists. The state is the optimised
    /// weights, their AdamW moments, the completed step count, the applied
    /// update count (which fixes the learning-rate schedule's position and
    /// AdamW's bias correction; a step the update gate refused is completed
    /// but not applied) and the batch generator's position - everything a step depends on besides the
    /// frozen weights and the data, so a run continued from it computes the
    /// same updates an uninterrupted run would. The model must expose its
    /// optimizer state ([`Model::optimized_params`]).
    pub state: Option<&'a Path>,
    /// Also write [`Self::state`] after every this-many steps (`0`: only when
    /// [`Self::on_step`] stops the run), so a crash loses at most this many.
    pub state_every: u32,
    /// What else must be the same for a saved state to be continued: the
    /// caller's description of its data and starting point (digests, ids).
    /// Compared as JSON after a round trip through the state file, so a
    /// float belongs in it as its bits.
    /// A state whose identity or [`FitOpts`] differ is refused, never
    /// continued into a different run.
    pub identity: serde_json::Value,
    /// Write the adapter every held-out evaluation measured, so the one a
    /// run exports is not the only one a caller can choose from. Needs
    /// [`FitOpts::eval_interval`]; a model with no adapter parameters is
    /// refused.
    pub snapshots: Option<AdapterSnapshots<'a>>,
    /// Write the policy every this-many completed steps and hand each file to a callback (a server offering it as the
    /// policy's next version): the adapter, or the model's own weights ([`Published`]). An adapter publication of a
    /// model with no adapter parameters is refused.
    pub publish: Option<Publication<'a>>,
    /// A distributed run: every step's gradients are averaged over this
    /// group, and each rank trains on its own shard of the training-record
    /// stream ([`Objective::shard`]), derived from the group's rank and world
    /// size. `None` is a single-process run.
    ///
    /// This is a request, never a hint: an objective that cannot shard its
    /// stream fails with its own error, and a model that cannot write reduced
    /// gradients fails with [`Model::write_grad`]'s. There is no silent
    /// fallback to one process.
    pub grad_sync: Option<GradSync<'a>>,
    /// A restart of a distributed run at another world size than the run it continues ([`crate::jobfault::Reshard`]):
    /// when this run has no generation of its own yet, it resumes from the previous run's newest one, its weights,
    /// optimizer state and stream position read as one logical state and resharded, the identity checked with the
    /// previous world in it. `None`: a state saved by another world is refused.
    pub reshard: Option<crate::jobfault::Reshard<'a>>,
}

/// Where and as what [`FitControl::snapshots`] are written: one adapter file
/// per evaluation, `step-<N>.safetensors` in [`Self::dir`], N the number of
/// steps trained when it was taken.
pub struct AdapterSnapshots<'a> {
    /// The directory the files go to; it exists.
    pub dir: &'a Path,
    /// The card id each file is written under.
    pub card_id: &'a str,
    /// The base checkpoint each adapter is an adapter of.
    pub base_id: &'a str,
    /// The architecture family tag of the card (`"qwen"`).
    pub family: &'a str,
    /// The adapter's configuration (rank, alpha, projections, per-target
    /// overrides, hyper-parameters): whoever builds the model fills it in.
    pub lora: crate::adapter::device::LoraCfg,
}

impl AdapterSnapshots<'_> {
    /// The file the adapter after `step` steps is written to.
    pub fn path(&self, step: u32) -> std::path::PathBuf {
        self.dir.join(format!("step-{step}.safetensors"))
    }
}

/// [`FitControl::publish`]: the policy after every [`Self::every`] completed steps and after each step count [`Self::at`]
/// names, written as [`Self::content`] says and handed to [`Self::publish`] with the step count. The callback owns the
/// file from then on; an error it returns ends the run.
pub struct Publication<'a> {
    pub every: u32,
    /// Step counts after which the policy is also handed over (milestones), ascending; empty for none.
    pub at: &'a [u32],
    /// Also hand over the policy the run starts from, before it waits for its first input: a run whose input is
    /// drawn from the policy it serves has nothing served to draw from otherwise.
    pub initial: bool,
    pub content: Published<'a>,
    pub publish: &'a mut dyn FnMut(u32, &Path) -> std::io::Result<()>,
}

/// What a [`Publication`] writes.
pub enum Published<'a> {
    /// The adapter, as a snapshot would be ([`AdapterSnapshots::path`]).
    Adapter {
        snapshots: AdapterSnapshots<'a>,
        /// The training provenance the card of the adapter after the given step count records, for a caller that
        /// names the run every version belongs to (`TrainingProvenance::run`); `None` writes the card without
        /// provenance.
        provenance: Option<&'a dyn Fn(u32) -> checkpoint::st::TrainingProvenance>,
    },
    /// Every weight the run trains, as the model saves them (the file the run's own output is): `step-<N>.weights`
    /// in `dir`, N the number of steps trained when it was taken.
    Weights { dir: &'a Path },
}

impl Publication<'_> {
    /// Whether the policy after `completed` steps is due.
    fn due(&self, completed: u32) -> bool {
        (self.every > 0 && completed.is_multiple_of(self.every)) || self.at.binary_search(&completed).is_ok()
    }

    /// Write the policy after `completed` steps and hand it to the callback.
    fn offer<M: Model>(&mut self, model: &M, completed: u32) -> std::io::Result<()> {
        let path = match &self.content {
            Published::Adapter { snapshots, provenance } => {
                let path = snapshots.path(completed);
                crate::adapter::file::save_lora_with_lineage(path.to_str().expect("utf-8 path"), model, &snapshots.lora, snapshots.card_id, snapshots.base_id, snapshots.family, None, provenance.map(|of| of(completed)))?;
                path
            }
            Published::Weights { dir } => {
                let path = dir.join(format!("step-{completed}.weights"));
                model.save(path.to_str().expect("utf-8 path"));
                path
            }
        };
        (self.publish)(completed, &path)
    }
}

/// How a [`fit_controlled`] run went.
#[derive(Clone, Debug, PartialEq)]
pub struct FitReport {
    /// The loss estimate taken before this call's first step.
    pub initial_loss: f32,
    /// The last step's training loss; `None` when this call ran no step.
    pub final_loss: Option<f32>,
    /// Steps completed in the whole run, including any before a resume.
    pub steps_completed: u32,
    /// The step count a saved state resumed this call at, if it did.
    pub resumed_at: Option<u32>,
    /// True when [`FitControl::on_step`] stopped the run before
    /// [`FitOpts::steps`].
    pub interrupted: bool,
    /// Every held-out evaluation of the whole run, in order, those before a
    /// resume included.
    pub evaluations: Vec<Evaluation>,
    /// The evaluation whose parameters the run kept - what the model handed
    /// back holds, and `out` when given - when it selected on held-out loss
    /// ([`FitOpts::patience`]) and evaluated at least once; `None` when they
    /// are the last step's.
    pub kept_best: Option<KeptBest>,
    /// True when the held-out loss had not improved for
    /// [`FitOpts::patience`] evaluations and the run stopped there.
    pub stopped_early: bool,
    /// Optimiser steps that were applied in the whole run, resumed ones included. A step the
    /// objective skipped (nothing to learn from, non-finite values) is a completed step but not
    /// an applied one: it changed no weights and no moments.
    pub applied_steps: u32,
    /// The run's exposure ledger at its end, per document included ([`Objective::exposure_ledger`]); `None` for an
    /// objective that keeps none.
    pub exposure: Option<crate::exposure::ExposureLedger>,
    /// What the run did in total: steps attempted, applied and skipped for non-finite values, tokens forwarded and
    /// supervised, seconds in the loop ([`crate::runctl::RunLedger`]).
    pub ledger: crate::runctl::RunLedger,
    /// The utility measurements of this call ([`FitOpts::utility`]): the steps completed when each was taken, and what
    /// it found and cost.
    pub utility: Vec<(u32, crate::utility::UtilityReport)>,
    /// The probe passes of this call ([`FitOpts::probes`]): the steps completed when each was taken, and its report.
    pub probes: Vec<(u32, crate::probes::ProbeReport)>,
    /// Each linear's emulated low-precision GEMM numerics the run trained with ([`crate::Model::emulated_gemm_report`],
    /// every line says "emulated"); `None` when every GEMM ran in f32.
    pub emulated_gemm: Option<String>,
    /// The parameter groups a selected optimizer ([`FitOpts::optimizer`]) resolved over the model's tensors, as
    /// [`crate::optimizer::resolved_json`] states them (per group its rule, scale, tensors and parameters); `None` for a
    /// run on the model's own AdamW, which resolves no groups.
    pub optimizer_groups: Option<serde_json::Value>,
}

/// The format tag of an exact-resume state file.
const TRAIN_STATE_FORMAT: &str = "brain-train-state/1";
/// The format of a moments file ([`FitOpts::initial_moments`]): `m:<name>` and `v:<name>` per parameter.
pub const MOMENTS_FORMAT: &str = "brain-moments/1";

/// AdamW `(m, v)` moments by parameter name.
pub type Moments = std::collections::BTreeMap<String, (Vec<f32>, Vec<f32>)>;

/// Write `moments` as a [`MOMENTS_FORMAT`] file at `path`.
pub fn write_moments_file(path: &Path, moments: &Moments) -> std::io::Result<()> {
    let name = path.to_str().ok_or_else(|| std::io::Error::other(format!("{}: not a UTF-8 path", path.display())))?;
    let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = moments.iter().flat_map(|(n, (m, v))| [(format!("m:{n}"), vec![m.len() as u64], m.clone()), (format!("v:{n}"), vec![v.len() as u64], v.clone())]).collect();
    checkpoint::st::save_safetensors(name, &tensors, &serde_json::json!({ "format": MOMENTS_FORMAT }), None)
}

/// The moments held by the file at `path`: a [`MOMENTS_FORMAT`] file, or a run's saved training state (its
/// `m:`/`v:` tensors). A name with one moment and not the other is refused.
pub fn read_moments_file(path: &Path) -> std::io::Result<Moments> {
    let invalid = |why: String| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {why}", path.display()));
    let st = checkpoint::st::load_safetensors(path.to_str().ok_or_else(|| invalid("not a UTF-8 path".into()))?)?;
    let format = st.config().get("format").and_then(|f| f.as_str()).map(str::to_string);
    if format.as_deref() != Some(MOMENTS_FORMAT) && format.as_deref() != Some(TRAIN_STATE_FORMAT) {
        return Err(invalid(format!("neither a {MOMENTS_FORMAT} file nor a {TRAIN_STATE_FORMAT} training state")));
    }
    let mut out = Moments::new();
    for (key, m) in st.tensors.iter().filter_map(|(k, t)| k.strip_prefix("m:").map(|n| (n, t))) {
        let v = st.tensors.get(&format!("v:{key}")).ok_or_else(|| invalid(format!("{key} has a first moment and no second")))?;
        out.insert(key.to_string(), (m.clone(), v.clone()));
    }
    if let Some(orphan) = st.tensors.keys().filter_map(|k| k.strip_prefix("v:")).find(|n| !out.contains_key(*n)) {
        return Err(invalid(format!("{orphan} has a second moment and no first")));
    }
    Ok(out)
}

/// Put the moments of the file at `path` into `model`: every optimised parameter at its size, no other name.
fn load_initial_moments<M: Model>(model: &M, path: &Path) -> std::io::Result<()> {
    let invalid = |why: String| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {why}", path.display()));
    let moments = read_moments_file(path)?;
    // Every parameter the model's optimizer holds moments for, the offloaded ones included: a store whose moments
    // live on the host must not take a file it never reads.
    let names = model.moment_params().ok_or_else(|| std::io::Error::other("initial moments: this model does not expose its optimizer state"))?;
    if let Some(extra) = moments.keys().find(|n| !names.contains(n)) {
        return Err(invalid(format!("holds moments for {extra}, which this model does not optimise")));
    }
    for name in &names {
        let (m, v) = moments.get(name).ok_or_else(|| invalid(format!("holds no moments for {name}")))?;
        let len = model.read_weight(name).len();
        if m.len() != len || v.len() != len {
            return Err(invalid(format!("{name}: {} moments for {len} values", m.len())));
        }
        model.write_moments(name, m, v).map_err(|e| invalid(format!("{name}: {e}")))?;
    }
    Ok(())
}

/// Everything in [`FitOpts`] a step's arithmetic or batch depends on - what a
/// saved state must agree with to be continued. Rates are compared by their
/// bits: a decimal round trip through JSON is not guaranteed to give the
/// same `f32` back, and "the same rate" here means the same bits.
pub(crate) fn schedule_fingerprint(opts: &FitOpts) -> serde_json::Value {
    let mut fingerprint = serde_json::json!({
        "steps": opts.steps,
        "batch_size": opts.batch_size,
        "block_size": opts.block_size,
        "lr_bits": opts.lr.to_bits(),
        "min_lr_bits": opts.min_lr.to_bits(),
        "warmup": opts.warmup,
        "decay_iters": opts.decay_iters,
        "weight_decay_bits": opts.weight_decay.to_bits(),
        "grad_clip_bits": opts.grad_clip.to_bits(),
        "grad_accum": opts.grad_accum,
        "seed": opts.seed,
        "mask_before": opts.mask_before.map(String::from),
        "mask_per_line": opts.mask_per_line,
        "align_to_lines": opts.align_to_lines,
        "eval_interval": opts.eval_interval,
        "eval_batches": opts.eval_batches,
        "patience": opts.patience,
        "cooldown_steps": opts.cooldown_steps,
    });
    // A state saved under another precision cannot be continued; the key is absent for the default so states
    // written before the field existed still resume.
    if !opts.precision.is_default() {
        fingerprint["precision"] = serde_json::Value::String(format!("{:?}", opts.precision));
    }
    // The same rule for the rest of the arithmetic: AdamW's constants (by bits), the GEMM precision and
    // native sparse attention are recorded only when they depart from the default, so a state saved
    // before they were recorded still resumes under the defaults it was written with, and a change in
    // either direction is refused.
    if opts.adam != crate::Adam::default() {
        fingerprint["adam_bits"] = serde_json::json!([opts.adam.beta1.to_bits(), opts.adam.beta2.to_bits(), opts.adam.eps.to_bits()]);
    }
    // Auxiliary objective terms change the gradient: absent when there are none, so a plain run's state is unchanged.
    if !opts.objectives.terms.is_empty() {
        fingerprint["objectives"] = serde_json::json!(opts.objectives);
    }
    if opts.gemm_precision != gpu_core::provider::library::GemmPrecision::default() {
        fingerprint["gemm_precision"] = serde_json::Value::String(format!("{:?}", opts.gemm_precision));
    }
    if let Some(sparse) = &opts.native_sparse {
        fingerprint["native_sparse"] = serde_json::Value::String(format!("{sparse:?}"));
    }
    if !opts.sharding.is_replicated() {
        fingerprint["sharding"] = serde_json::json!(opts.sharding);
    }
    // Absent at the defaults, so a state saved before either existed still resumes.
    if let Some(optimizer) = &opts.optimizer {
        fingerprint["optimizer"] = optimizer.to_json();
    }
    if let Some(schedule) = &opts.schedule {
        fingerprint["schedule"] = schedule.to_json();
    }
    // Absent at the defaults, so a state saved before either existed still resumes, and a change either way is refused.
    if opts.head_skipping {
        fingerprint["head_skipping"] = serde_json::json!(true);
    }
    if let Some(passes) = opts.loop_passes {
        fingerprint["loop_passes"] = serde_json::json!(passes);
    }
    if let Some(mixture) = &opts.mixture {
        fingerprint["mixture"] = serde_json::json!({"weights": mixture.weights.iter().map(|(d, w)| (d.clone(), w.to_bits())).collect::<Vec<_>>(), "exhaustion": format!("{:?}", mixture.exhaustion)});
    }
    fingerprint
}

/// A model's parameters as the host optimizer reads and writes them.
struct ModelParams<'a, M: Model>(&'a M);

impl<M: Model> crate::optimizer::HostParams for ModelParams<'_, M> {
    fn read_weight(&self, name: &str) -> Vec<f32> {
        self.0.read_weight(name)
    }
    fn write_weight(&self, name: &str, data: &[f32]) {
        self.0.write_weight(name, data)
    }
    fn read_grad(&self, name: &str) -> Vec<f32> {
        self.0.read_grad(name)
    }
}

/// Where the state of a run's [`crate::optimizer::HostOptimizer`] is committed for the resume file at `path`.
fn host_optimizer_path(path: &Path) -> std::path::PathBuf {
    path.with_extension("hostopt")
}

/// The host optimizer of a run with a [`FitOpts::optimizer`], over the model's trainable tensors as its manifest
/// declares their roles. Under optimizer-state sharding ([`crate::zero::Sharding::Optimizer`]) it is built over the
/// group with whole-tensor ownership ([`crate::optimizer::TensorOwnership`]): each tensor updated on the one rank that
/// owns it, then broadcast. Refused by name where the update must run elsewhere: gradient or parameter sharding (their
/// flat slices cut a matrix that a shape-aware rule needs whole), a build that keeps its state off the device, an
/// optimizer-state precision other than f32. A build whose AdamW moments are offloaded to the host keeps its weights
/// and gradients where the model reads them, and is trained like any other.
fn host_optimizer<M: Model>(model: &M, opts: &FitOpts, grad_sync: Option<&GradSync<'_>>) -> std::io::Result<Option<crate::optimizer::HostOptimizer>> {
    let Some(spec) = &opts.optimizer else { return Ok(None) };
    let refuse = |why: String| std::io::Error::new(std::io::ErrorKind::Unsupported, format!("optimizer {}: {why}", spec.rule.version()));
    let owned = match opts.sharding {
        crate::zero::Sharding::Replicated => None,
        crate::zero::Sharding::Optimizer => {
            let sync = grad_sync.ok_or_else(|| refuse("optimizer-state sharding shards over a data-parallel group, and this run has none".into()))?;
            Some((sync.collective.world_size(), sync.rank))
        }
        other => {
            return Err(refuse(format!(
                "{other:?} sharding reduce-scatters flat slices that cut a tensor across ranks, and the selected rule updates each tensor whole; shard the optimizer state alone (sharding optimizer), which gives each tensor to one rank"
            )))
        }
    };
    if model.off_device_state().is_some() {
        return Err(refuse("this build keeps its master copies and optimizer state in a layer-streamed state of its own, which runs AdamW".into()));
    }
    if !opts.precision.is_default() {
        return Err(refuse(format!("the host optimizer keeps f32 values and state; the training precision {:?} is not run with it", opts.precision)));
    }
    let names = model.param_names();
    let params = match (model.param_roles(), spec.needs_roles()) {
        (Ok(roles), _) => {
            let declared: std::collections::BTreeSet<&str> = roles.iter().map(|p| p.name.as_str()).collect();
            let trained: std::collections::BTreeSet<&str> = names.iter().map(String::as_str).collect();
            if declared != trained {
                let missing: Vec<&&str> = trained.difference(&declared).collect();
                let extra: Vec<&&str> = declared.difference(&trained).collect();
                return Err(refuse(format!("the model's roles do not cover its trainable tensors (undeclared {missing:?}, not trained {extra:?})")));
            }
            spec.resolve(&roles)
        }
        (Err(why), true) => Err(format!("this model declares no parameter roles ({why})")),
        (Err(_), false) => spec.resolve_unroled(&names.iter().map(|n| (n.clone(), model.read_weight(n).len())).collect::<Vec<_>>()),
    }
    .map_err(refuse)?;
    match owned {
        Some((world, rank)) => crate::optimizer::HostOptimizer::new_owned(spec.clone(), params, opts.seed, world, rank),
        None => crate::optimizer::HostOptimizer::new(spec.clone(), params, opts.seed),
    }
    .map(Some)
    .map_err(refuse)
}

/// Refuse, naming it, an expert-parallel layout ([`FitOpts::expert_parallel`]) the fit loop does not run, given the
/// run's data-parallel group as `(rank, world)`: expert parallelism without a group, an expert group of another size
/// than one dividing the group, or one combined with a sharded state, a utility probe or a mechanistic probe pass (each
/// reads or reduces gradients outside the step's weighted reduction, which brings the expert gradients the ranks
/// computed for each other to scale). Nothing without an expert group.
pub fn check_expert_parallel(opts: &FitOpts, group: Option<(usize, usize)>) -> Result<(), String> {
    let Some(ep) = &opts.expert_parallel else { return Ok(()) };
    let ranks = ep.ranks();
    let Some((_, world)) = group else {
        return Err(format!("expert parallelism over {ranks} ranks: it splits the experts over the ranks of a data-parallel group, and this run has none"));
    };
    if ranks < 2 || !world.is_multiple_of(ranks) || ep.rank >= ranks {
        return Err(format!("expert parallelism: rank {} of an expert group of {ranks} does not fit a data-parallel group of {world} ranks (the expert group holds two or more ranks and divides the group)", ep.rank));
    }
    if !opts.sharding.is_replicated() {
        return Err(format!("expert parallelism with {:?} sharding is not run: the sharded step reduces slices of the gradients, and an expert-parallel rank's expert gradients sum every rank's rows; train the experts expert-parallel with a replicated state", opts.sharding));
    }
    if opts.utility.is_some() || opts.probes.is_some() {
        return Err("expert parallelism with a utility probe or a mechanistic probe pass is not run: a probe's forwards and gradients are one rank's, and an expert-parallel forward runs on every rank of the group at once".to_string());
    }
    Ok(())
}

/// The sharded optimizer a run with [`FitOpts::sharding`] trains through, built over `grad_sync`'s group: every
/// rank's moments leave the device, since the sharded optimizer holds this rank's slice of them instead. `None` for
/// a replicated run. Refused, with what is missing, without a group, for a model whose parameters a sharded optimizer
/// cannot reach, and for an optimizer-state precision other than the default.
fn sharded_optimizer<M: Model>(model: &mut M, opts: &FitOpts, grad_sync: Option<&GradSync<'_>>) -> std::io::Result<Option<crate::zero::ZeroOptimizer>> {
    let sharding = opts.sharding;
    if sharding.is_replicated() {
        return Ok(None);
    }
    let refuse = |why: String| std::io::Error::new(std::io::ErrorKind::Unsupported, format!("sharded training ({sharding:?}): {why}"));
    let sync = grad_sync.ok_or_else(|| refuse("it shards over a data-parallel group, and this run has none".into()))?;
    if sharding != crate::zero::Sharding::Parameters && opts.optimizer.is_some() {
        // A selected rule shards its state by whole tensors in the host optimizer instead, which refuses gradient
        // sharding by name ([`host_optimizer`]): nothing sharded is built for it here.
        return Ok(None);
    }
    if sharding == crate::zero::Sharding::Parameters {
        // The model gathers, reduces and updates its own units: it must have been built over this group.
        let group = model.parameter_shards().ok_or_else(|| refuse("this model was not built with its parameters sharded (a layer-streamed bf16 resident full fine-tune over the run's group)".into()))?;
        let (world, rank) = (sync.collective.world_size(), sync.rank);
        if group.collective.world_size() != world || group.rank != rank {
            return Err(refuse(format!("the model shards over rank {} of {}, the run is rank {rank} of {world}", group.rank, group.collective.world_size())));
        }
        return Ok(None);
    }
    // What the backward keeps of the forward is the model's business; how parameters and their state are held is the
    // sharded optimizer's, and it holds f32 AdamW state.
    // (`moments=host` places the sharded state in host memory instead of on the card.)
    let tier = if opts.precision.host_moments { crate::zero::StateTier::Host } else { crate::zero::StateTier::Device };
    sharding.admits(&opts.precision).map_err(refuse)?;
    if model.off_device_state().is_some() {
        return Err(refuse("this model keeps its master copies and optimizer state in a state of its own, which is not sharded".into()));
    }
    let params = model.device_params().map_err(|why| refuse(format!("its parameters are not where a sharded optimizer reaches them: {why}")))?;
    let zero = crate::zero::ZeroOptimizer::new(params, sharding, tier, sync.collective, sync.rank, crate::zero::DEFAULT_UNIT_ELEMS).map_err(refuse)?;
    crate::trainprec::release_device_moments(model);
    Ok(Some(zero))
}

/// Where a model's [`crate::OffDeviceState`] is committed for the resume file at `path`.
fn off_device_dir(path: &Path) -> std::path::PathBuf {
    path.with_extension("offdevice")
}

/// The trained tensors `model`'s own optimizer does not hold on the device (`device` are those it does): what a run
/// whose host optimizer updates every trained tensor saves the values of beside the device-held ones.
fn host_only_params<M: Model>(model: &M, device: &[String]) -> Vec<String> {
    model.param_names().into_iter().filter(|n| !device.contains(n)).collect()
}

/// Write the exact-resume state of a run that has completed `step` steps,
/// atomically: a crash mid-write leaves the previous state, never half of
/// this one. A run selecting on held-out loss saves its selection with it:
/// the watch, the curve and the best parameters so far. `writing` is told once
/// the optimizer state beside the resume file is written and the resume file
/// is not yet (the fault harness kills a rank there,
/// [`crate::jobfault::StepPhase::StateWriting`]).
#[allow(clippy::too_many_arguments)] // the run's position, as `load_train_state` reads it back
fn save_train_state<M: Model>(
    model: &M,
    path: &Path,
    step: u32,
    applied: u32,
    rng: &Rng,
    opts: &FitOpts,
    identity: &serde_json::Value,
    selection: Option<&Selection>,
    cursor: Option<serde_json::Value>,
    zero: Option<&crate::zero::ZeroOptimizer>,
    host: Option<&mut crate::optimizer::HostOptimizer>,
    ledger: &crate::runctl::RunLedger,
    writing: Option<&dyn Fn()>,
) -> std::io::Result<()> {
    let names = model.optimized_params().ok_or_else(|| std::io::Error::other("exact resume: this model does not expose its optimizer state"))?;
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::with_capacity(names.len() * 4);
    for name in &names {
        let (m, v) = model.read_moments(name).ok_or_else(|| std::io::Error::other(format!("exact resume: {name} has no optimizer moments to save")))?;
        let w = model.read_weight(name);
        tensors.push((format!("w:{name}"), vec![w.len() as u64], w));
        tensors.push((format!("m:{name}"), vec![m.len() as u64], m));
        tensors.push((format!("v:{name}"), vec![v.len() as u64], v));
    }
    // A host optimizer updates tensors the model's own optimizer may hold off the device (an offloaded store that
    // optimizer never steps): their values are saved here, their state in the host optimizer's own file.
    if host.is_some() {
        for name in host_only_params(model, &names) {
            let w = model.read_weight(&name);
            tensors.push((format!("w:{name}"), vec![w.len() as u64], w));
        }
    }
    if let Some(held) = selection.and_then(|s| s.held.as_ref()) {
        for (name, w) in held {
            tensors.push((format!("best:{name}"), vec![w.len() as u64], w.clone()));
        }
    }
    // The auxiliary objective heads, which live outside the model's parameters ([`Model::objective_state`]).
    for (name, values) in model.objective_state() {
        tensors.push((format!("aux:{name}"), vec![values.len() as u64], values));
    }
    let header = serde_json::json!({
        "format": TRAIN_STATE_FORMAT,
        "step": step,
        // Steps that reached AdamW; differs from `step` once any was skipped.
        "applied": applied,
        // A string: the generator's state is a full u64, and a JSON reader
        // that goes through f64 would round it.
        "rng": rng.state().to_string(),
        "opts": schedule_fingerprint(opts),
        "identity": identity,
        "selection": selection.map(Selection::to_json),
        // The objective's own position in a data stream it walks itself (absent: it keeps none).
        "objective_cursor": cursor,
        // What the run has done in total (absent from a state written before it was recorded).
        "ledger": ledger.to_state(),
    });
    // The off-device generation first: the resume file below names `applied`, so a crash between the two leaves
    // the previous resume file and a generation it does not use, never a file naming a state that is missing.
    // A host optimizer's state is the run's optimizer state: the store's offload optimizer never stepped.
    let host_owned = host.is_some();
    if let Some(host) = host {
        host.save(&host_optimizer_path(path), applied)?;
    }
    if let Some(zero) = zero {
        // This rank's shard of the sharded optimizer state, beside its resume file; the weights every rank holds.
        let dir = off_device_dir(path);
        zero.save(&dir, serde_json::json!({ "rng": rng.state().to_string(), "step": step }))?;
        zero.prune(&dir, 2)?;
    } else if let Some(off) = model.off_device_state() {
        off.commit(&off_device_dir(path), applied)?;
    } else if let Some(host) = model.optimizer_parts().filter(|p| !host_owned && !p.store.offload.is_empty()) {
        // The moments of an offloaded store live in its host optimizer: committed beside the resume file the same way.
        host.optim.host_commit(host.gpu, host.store, &optim::checkpoint::CheckpointDir::new(off_device_dir(path))?, applied)?;
    }
    if let Some(writing) = writing {
        writing();
    }
    // save_safetensors writes a per-process temporary, syncs it and renames it
    // into place durably, so a crash or a power loss leaves the previous state.
    let path_str = path.to_str().ok_or_else(|| std::io::Error::other(format!("{}: not a UTF-8 path", path.display())))?;
    checkpoint::st::save_safetensors(path_str, &tensors, &header, None)
}

/// The seed the run that wrote the exact-resume state at `path` trained with,
/// `None` when no state is there. A run resumed without a seed of its own
/// takes this one, because the state only resumes under the options it was
/// saved with.
pub fn saved_seed(path: &Path) -> std::io::Result<Option<u64>> {
    if !path.exists() {
        return Ok(None);
    }
    let invalid = |why: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {why}", path.display()));
    let path_str = path.to_str().ok_or_else(|| invalid("not a UTF-8 path"))?;
    let st = checkpoint::st::load_safetensors(path_str)?;
    st.config().get("opts").and_then(|o| o.get("seed")).and_then(|s| s.as_u64()).map(Some).ok_or_else(|| invalid("no training seed in the saved options"))
}

/// What a saved training state holds besides the weights and moments [`load_train_state`] put back.
struct SavedState {
    /// Completed steps.
    step: u32,
    /// AdamW's applied-update count.
    applied: u32,
    /// The batch generator to continue with.
    rng: Rng,
    /// The selection the run had made so far, when it was selecting.
    selection: Option<Selection>,
    /// The objective's own stream position ([`Objective::cursor`]), when it had one.
    cursor: Option<serde_json::Value>,
    /// What the run had done in total.
    ledger: crate::runctl::RunLedger,
}

/// Restore the state [`save_train_state`] wrote into `model` and describe the rest of it.
/// The settings in which a saved training-options fingerprint differs from this run's, as `name saved X, this run Y`.
fn differences(saved: Option<&serde_json::Value>, now: &serde_json::Value) -> String {
    let empty = serde_json::Map::new();
    let saved = saved.and_then(serde_json::Value::as_object).unwrap_or(&empty);
    let now = now.as_object().unwrap_or(&empty);
    let mut names: Vec<&String> = saved.keys().chain(now.keys()).collect();
    names.sort();
    names.dedup();
    let null = serde_json::Value::Null;
    let differing: Vec<String> = names.into_iter().filter(|n| saved.get(*n) != now.get(*n)).map(|n| format!("{n} saved {}, this run {}", saved.get(n).unwrap_or(&null), now.get(n).unwrap_or(&null))).collect();
    if differing.is_empty() {
        "the saved options cannot be read".to_string()
    } else {
        differing.join("; ")
    }
}

/// Restore the state at `path`. A resharded resume names in `zero_dirs` every previous rank's off-device state of the
/// generation, which a sharded optimizer reads as one logical state; otherwise it reads this state's own.
fn load_train_state<M: Model>(model: &M, path: &Path, opts: &FitOpts, identity: &serde_json::Value, zero: Option<(&mut crate::zero::ZeroOptimizer, &dyn crate::Collective)>, zero_dirs: &[std::path::PathBuf], host: Option<&mut crate::optimizer::HostOptimizer>) -> std::io::Result<SavedState> {
    let invalid = |why: String| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {why}", path.display()));
    let path_str = path.to_str().ok_or_else(|| invalid("not a UTF-8 path".to_string()))?;
    let st = checkpoint::st::load_safetensors(path_str)?;
    let header = st.config();
    if header.get("format").and_then(|f| f.as_str()) != Some(TRAIN_STATE_FORMAT) {
        return Err(invalid(format!("not a {TRAIN_STATE_FORMAT} training state")));
    }
    // Compared as read back from text (`checkpoint::st::as_stored`): the header went through a print and a parse.
    let fingerprint = checkpoint::st::as_stored(&schedule_fingerprint(opts));
    let identity = &checkpoint::st::as_stored(identity);
    if header.get("opts") != Some(&fingerprint) {
        return Err(invalid(format!("saved by a run with different training options ({}); resuming it would not continue that run", differences(header.get("opts"), &fingerprint))));
    }
    if header.get("identity") != Some(identity) {
        let world = |v: Option<&serde_json::Value>| v.and_then(|v| v.get("world_size")).cloned().unwrap_or(serde_json::Value::Null);
        let (saved, now) = (world(header.get("identity")), world(Some(identity)));
        if saved != now {
            return Err(invalid(format!("saved by a data-parallel group of {saved} rank(s), and this run's group has {now}: a state resumes only on the layout it was saved by")));
        }
        // A caller records an expert-parallel degree above one ([`FitOpts::expert_parallel`]); absent, it is one.
        let experts = |v: Option<&serde_json::Value>| v.and_then(|v| v.get("expert_parallel")).cloned().unwrap_or(serde_json::json!(1));
        let (saved, now) = (experts(header.get("identity")), experts(Some(identity)));
        if saved != now {
            return Err(invalid(format!("saved with its routed experts split over {saved} rank(s), and this run splits them over {now}: a state resumes only on the expert layout it was saved by")));
        }
        return Err(invalid("saved by a run over different data or a different starting point; resuming it would not continue that run".to_string()));
    }
    let step = header.get("step").and_then(|s| s.as_u64()).and_then(|s| u32::try_from(s).ok()).ok_or_else(|| invalid("no step count".to_string()))?;
    if step > opts.steps {
        return Err(invalid(format!("{step} steps completed, past this run's {}", opts.steps)));
    }
    // A state written before skipped steps were counted applied every step.
    let applied = match header.get("applied") {
        None => step,
        Some(a) => a.as_u64().and_then(|a| u32::try_from(a).ok()).filter(|&a| a <= step).ok_or_else(|| invalid("applied-step count is not within the completed steps".to_string()))?,
    };
    let rng = header.get("rng").and_then(|r| r.as_str()).and_then(|r| r.parse::<u64>().ok()).map(Rng::from_state).ok_or_else(|| invalid("no batch generator state".to_string()))?;
    let names = model.optimized_params().ok_or_else(|| std::io::Error::other("exact resume: this model does not expose its optimizer state"))?;
    let host_only = if host.is_some() { host_only_params(model, &names) } else { Vec::new() };
    let saved = st.tensors.keys().filter(|k| k.starts_with("w:")).count();
    if saved != names.len() + host_only.len() {
        return Err(invalid(format!("holds {saved} optimised parameters, this model has {}", names.len() + host_only.len())));
    }
    for name in &host_only {
        let w = st.tensors.get(&format!("w:{name}")).ok_or_else(|| invalid(format!("no w for {name}")))?;
        if w.len() != model.read_weight(name).len() {
            return Err(invalid(format!("{name} holds {} values, this model's has a different size", w.len())));
        }
        model.write_weight(name, w);
    }
    for name in &names {
        let get = |kind: &str| st.tensors.get(&format!("{kind}:{name}")).ok_or_else(|| invalid(format!("no {kind} for {name}")));
        let (w, m, v) = (get("w")?, get("m")?, get("v")?);
        if w.len() != model.read_weight(name).len() {
            return Err(invalid(format!("{name} holds {} values, this model's has a different size", w.len())));
        }
        model.write_weight(name, w);
        model.write_moments(name, m, v).map_err(std::io::Error::other)?;
    }
    let host_owned = host.is_some();
    if let Some(host) = host {
        host.restore(&host_optimizer_path(path), applied)?;
    }
    let aux: Vec<(String, Vec<f32>)> = st.tensors.iter().filter_map(|(k, v)| k.strip_prefix("aux:").map(|name| (name.to_string(), v.clone()))).collect();
    model.restore_objective_state(applied + 1, &aux).map_err(invalid)?;
    if let Some((zero, coll)) = zero {
        match zero_dirs {
            [] => zero.restore(coll, &off_device_dir(path), applied)?,
            dirs => zero.restore_from(coll, &dirs.iter().map(std::path::PathBuf::as_path).collect::<Vec<_>>(), applied)?,
        };
    } else if !zero_dirs.is_empty() && model.off_device_state().is_some() {
        return Err(invalid("a resharded resume reads a replicated or optimizer-sharded state; this run keeps its state off the device in a form a reshard does not read".to_string()));
    } else if let Some(off) = model.off_device_state() {
        off.restore(&off_device_dir(path), applied)?;
    } else if let Some(host) = model.optimizer_parts().filter(|p| !host_owned && !p.store.offload.is_empty()) {
        let dir = off_device_dir(path);
        if !host.optim.host_restore_at(host.gpu, host.store, &optim::checkpoint::CheckpointDir::new(&dir)?, applied)? {
            return Err(invalid(format!("{}: no host optimizer state was committed at update {applied}", dir.display())));
        }
    }
    model.poll_wait();
    let selection = match (&header["selection"], opts.patience > 0) {
        (serde_json::Value::Null, false) => None,
        (serde_json::Value::Null, true) => return Err(invalid("saved by a run that did not select on held-out loss".to_string())),
        (saved, _) => Some(Selection::from_json(opts, saved, &st.tensors).ok_or_else(|| invalid("its selection record cannot be read".to_string()))?),
    };
    let cursor = match &header["objective_cursor"] {
        serde_json::Value::Null => None,
        saved => Some(saved.clone()),
    };
    let ledger = crate::runctl::RunLedger::from_state(header.get("ledger"), step, applied).map_err(invalid)?;
    Ok(SavedState { step, applied, rng, selection, cursor, ledger })
}

/// [`fit_with`], with the caller in the loop: a per-step report that can
/// stop the run, and exact resume through a saved training state (see
/// [`FitControl`]). Hands the trained model back, so a caller that wants
/// only part of it (a LoRA adapter) need not write and re-read a whole
/// checkpoint.
///
/// **Selecting on held-out loss.** With a [`FitOpts::patience`], every evaluation ([`FitOpts::eval_interval`],
/// and the last step) is a candidate: the parameters of the best one are
/// held in host memory and restored into the model before it is handed back
/// (and written to `out` when given), so what a caller exports is the
/// checkpoint the best held-out loss was measured on, not the last one
/// trained. A trainable set too large to hold ([`FitOpts::best_hold_floats`]) is written to `out` at each
/// improvement instead, as this always did, or - with no `out` - spilled beside [`FitControl::state`]
/// and read back at the end; with neither the run is refused at the first improvement, since
/// returning the last step as the selection would silently defeat early stopping. The selection is
/// part of the exact-resume state.
///
/// **Data parallelism.** A [`FitControl::grad_sync`] makes the run one rank of
/// a distributed job: each step's gradients are averaged over the group before
/// the optimizer runs, and the objective trains on its own shard of the
/// training-record stream ([`Objective::shard`]). Only rank 0 writes `out` and
/// the evaluation snapshots. A group whose objective cannot shard, or whose
/// model cannot write reduced gradients, is an error; it never falls back to a
/// single process.
pub fn fit_controlled<M: Model, O: Objective<M>>(model: M, obj: O, opts: &FitOpts, out: Option<&Path>, control: FitControl<'_>) -> std::io::Result<(FitReport, M)> {
    fit_controlled_sync(model, obj, opts, out, control, None)
}

/// Where a run's gradients are reduced: the group, and this rank in it.
#[derive(Clone, Copy)]
pub struct GradSync<'a> {
    /// The ranks to reduce with.
    pub collective: &'a dyn crate::Collective,
    /// This process's rank.
    pub rank: usize,
    /// The job and plan a checkpoint commit names, when the caller knows them.
    /// Without it a distributed run still trains, but publishes no commit and
    /// cannot verify what it resumes from.
    pub checkpoint: Option<CheckpointIdentity<'a>>,
    /// Told when each phase of a step completes on this rank ([`crate::jobfault::StepPhase`]) with the step's
    /// number: what a caller watching the job's progress, or a test injecting a fault at an exact point, hooks.
    pub observer: Option<&'a dyn Fn(crate::jobfault::StepPhase, u32)>,
}

/// What a checkpoint commit is filed under: the job's durable identity and the
/// exact plan every rank ran. A resume only continues a commit that names both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointIdentity<'a> {
    /// The job's identity, as the launcher named it.
    pub job: &'a str,
    /// The plan identity every rank joined under.
    pub plan: &'a str,
}

/// The held-out evaluation a step is due, agreed across `grad_sync`'s group.
///
/// Without a group this is the objective's own evaluation, unchanged. With
/// one, rank 0 scores the held-out batches and the scalar is broadcast to
/// every rank, because the replicas hold identical weights: a second rank
/// evaluating the same split would repeat the work for the same number.
///
/// The broadcast is called on every rank whenever the step is due, including
/// when the objective reports no evaluation: a rank 0 that skipped it while
/// its peers waited for the result would deadlock the group. The root's
/// "no evaluation" is therefore itself the broadcast value.
#[allow(clippy::too_many_arguments)] // the evaluation, its group, and the step and health a failure is reported with
fn agreed_eval<M: Model, O: Objective<M>>(obj: &mut O, model: &M, rng: &Rng, batches: u32, grad_sync: Option<&GradSync<'_>>, every_rank: bool, health: &mut crate::jobfault::CommHealth, step: u32) -> std::io::Result<Option<f32>> {
    let Some(sync) = grad_sync else {
        return Ok(obj.eval(model, &mut rng.clone(), batches));
    };
    // A parameter-sharded model's forward gathers its layers over the group, and an expert-parallel one exchanges its
    // routed rows over its expert group: every rank runs it, rank 0's result is the agreed one.
    let local = if every_rank { obj.eval(model, &mut rng.clone(), batches) } else { None };
    own_collective(model, health, step, "evaluation of a parameter-sharded model")?;
    // Only the root computes; everyone else sends a placeholder the root's
    // value replaces. `broadcast` ignores it, so its contents do not matter.
    let local = if sync.rank == 0 {
        match if every_rank { local } else { obj.eval(model, &mut rng.clone(), batches) } {
            Some(loss) => crate::collective::Payload::f32(vec![1.0, loss]),
            None => crate::collective::Payload::f32(vec![0.0, 0.0]),
        }
    } else {
        crate::collective::Payload::f32(Vec::new())
    };
    let agreed = health.guarded(step, "evaluation broadcast", || pollster::block_on(sync.collective.broadcast(sync.rank, local, 0)))?;
    if agreed.data.len() != 2 {
        return Err(std::io::Error::other(format!("the evaluation broadcast from rank 0 carried {} values, expected 2", agreed.data.len())));
    }
    Ok((agreed.data[0] != 0.0).then_some(agreed.data[1]))
}

/// End the run as the job's failure ([`crate::jobfault::JobFailure`], the restart status) when the job's collective
/// failed inside work the model ran itself in `step`'s `phase` ([`Model::collective_failure`]: a parameter-sharded
/// model gathers, reduces and updates its own units). Such a model's state is no step's result: some of its units may
/// hold the failed step's update and others not, so nothing of it may be committed or written.
fn own_collective<M: Model>(model: &M, health: &mut crate::jobfault::CommHealth, step: u32, phase: &'static str) -> std::io::Result<()> {
    match model.collective_failure() {
        Some(cause) => Err(health.failed(step, phase, cause)),
        None => Ok(()),
    }
}

/// [`fit_controlled`] with every optimizer step's gradients averaged across
/// `grad_sync`'s ranks first, which is what a data-parallel run needs. A group
/// already named by [`FitControl::grad_sync`] is the same request; naming a
/// different one is refused, not overridden.
///
/// Exact resume with a sync records the group's world size in the state's
/// identity, so a resume with a different group is refused.
pub fn fit_controlled_sync<M: Model, O: Objective<M>>(model: M, obj: O, opts: &FitOpts, out: Option<&Path>, control: FitControl<'_>, grad_sync: Option<GradSync<'_>>) -> std::io::Result<(FitReport, M)> {
    fit_controlled_sharded(model, obj, opts, out, control, grad_sync, None)
}

/// Publish the checkpoint `out` as a committed generation for `identity`, so a
/// restart can verify what it resumes from and another system can find it.
fn publish_commit(identity: CheckpointIdentity<'_>, out: &Path, step: u32, world: usize) -> std::io::Result<()> {
    let absolute = std::fs::canonicalize(out).map_err(|e| std::io::Error::other(format!("locating {} for its commit: {e}", out.display())))?;
    let dir = absolute.parent().ok_or_else(|| std::io::Error::other(format!("{} has no directory to commit into", out.display())))?;
    let commit = crate::job::CheckpointCommit::build(identity.job, identity.plan, step, world, dir, &[("weights", &absolute)])
        .map_err(|e| std::io::Error::other(format!("committing {}: {e}", out.display())))?;
    commit.write(dir).map_err(|e| std::io::Error::other(format!("committing {}: {e}", out.display())))?;
    Ok(())
}

/// Refuse to resume unless the newest committed generation beside `out` agrees
/// with this job, plan and world and every file still verifies.
fn verify_resume(identity: CheckpointIdentity<'_>, out: &Path, world: usize) -> std::io::Result<()> {
    let dir = out.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let Some(commit) = crate::job::CheckpointCommit::latest(dir).map_err(|e| std::io::Error::other(format!("reading the commits in {}: {e}", dir.display())))? else {
        return Err(std::io::Error::other(format!("{} holds a training state but no committed checkpoint; refusing to resume from an unverified state", dir.display())));
    };
    commit.verify(dir).map_err(|e| std::io::Error::other(format!("the checkpoint to resume is not valid: {e}")))?;
    if !commit.compatible_with(identity.job, identity.plan, world) {
        return Err(std::io::Error::other("the newest committed checkpoint belongs to a different job, plan or world; refusing to resume"));
    }
    Ok(())
}

/// `identity` with the gradient group's `world` size in it, as a distributed run's exact-resume state records it. A
/// caller that already names a world size must name this one; an identity that is not an object is kept under `run`.
fn identity_with_world(identity: &serde_json::Value, world: usize) -> std::io::Result<serde_json::Value> {
    let mut object = match identity {
        serde_json::Value::Object(map) => map.clone(),
        other => serde_json::Map::from_iter([("run".to_string(), other.clone())]),
    };
    match object.get("world_size").map(serde_json::Value::as_u64) {
        None => {
            object.insert("world_size".into(), serde_json::json!(world));
        }
        Some(Some(named)) if named == world as u64 => {}
        Some(named) => {
            return Err(std::io::Error::other(format!("the run identity names world size {named:?}, but the gradient group has {world} ranks")));
        }
    }
    Ok(serde_json::Value::Object(object))
}

/// [`fit_controlled_sync`] with each rank training on its own shard of the
/// batch stream ([`Objective::shard`]), so the gradients being averaged come
/// from different batches rather than the same one computed `world` times.
///
/// `shard` is `(rank, world)` and must describe the same rank and group as
/// `grad_sync` when both are given: a rank training on one shard while
/// contributing to another position's group would combine batches that do not
/// belong together. Without an explicit `shard`, a `grad_sync` (given here or
/// named by [`FitControl::grad_sync`]) shards the training stream by its own
/// rank and world size.
///
/// Only rank 0 writes: the checkpoint (`out`) and the evaluation snapshots. The
/// replicas are bit-identical, so one writer is enough, and several ranks
/// writing one path at once would corrupt it.
///
/// For the same reason rank 0 alone scores a due held-out evaluation: the
/// replicas hold identical weights, so a second rank's pass over the same
/// held-out split adds nothing to the number and costs a full evaluation on
/// every replica. The scalar is broadcast to the rest of the group, so every
/// rank drives its selection and early stopping from the same value.
pub fn fit_controlled_sharded<M: Model, O: Objective<M>>(
    mut model: M,
    mut obj: O,
    opts: &FitOpts,
    out: Option<&Path>,
    mut control: FitControl<'_>,
    grad_sync: Option<GradSync<'_>>,
    shard: Option<(usize, usize)>,
) -> std::io::Result<(FitReport, M)> {
    opts.validate().map_err(|why| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("invalid training options: {why}")))?;
    // The control's group is a request every caller of the shared loop honors,
    // so a trainer that reaches `fit_controlled` cannot silently run the job on
    // one process. Naming two different groups is contradictory, not an
    // override.
    let two_groups = matches!(
        (&grad_sync, &control.grad_sync),
        (Some(explicit), Some(from_control))
            if (explicit.rank, explicit.collective.world_size()) != (from_control.rank, from_control.collective.world_size())
    );
    if two_groups {
        return Err(std::io::Error::other("the gradient group passed to the run disagrees with the one its FitControl names; a run has one group"));
    }
    let grad_sync = grad_sync.or(control.grad_sync);
    let shard = shard.or_else(|| grad_sync.as_ref().map(|sync| (sync.rank, sync.collective.world_size())));
    if let Some(sync) = &grad_sync {
        if model.param_names().is_empty() {
            return Err(std::io::Error::other("the distributed run reduces gradients, but this model exposes no parameters to reduce"));
        }
        if sync.collective.world_size() == 0 {
            return Err(std::io::Error::other("the distributed run's gradient group has no ranks"));
        }
        // A model that keeps state off the device (a layer-streamed build) must say where its gradients are; one that
        // cannot holds them nowhere a reduction reaches at the end of a step, and is refused by what it lacks.
        if let (Err(why), true, false) = (model.device_grads(), model.off_device_state().is_some(), opts.sharding == crate::zero::Sharding::Parameters) {
            return Err(std::io::Error::other(format!("a data-parallel run cannot reduce this model's gradients: {why}")));
        }
    }
    // One writer: every rank holds the same replica, so a second writer would
    // only race the first.
    let parameter_sharded = opts.sharding == crate::zero::Sharding::Parameters;
    if parameter_sharded && opts.patience > 0 {
        // Each rank holds only its slices: holding the best parameters is not a collective yet.
        return Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "sharded training (Parameters): selecting on held-out loss (patience) is not run for a parameter-sharded model; the trained model is written at the end and the resume state per rank",
        ));
    }
    if parameter_sharded && opts.checkpoint_secs > 0 && out.is_some() {
        // A timed save is decided by each rank's own clock, which the ranks of a collective save cannot agree on.
        eprintln!("sharded training (Parameters): no timed checkpoints of the model are taken; the resume state is (state_every), and the model is written at the end");
    }
    let writer = grad_sync.as_ref().is_none_or(|sync| sync.rank == 0);
    // Where a parameter-sharded run's final save goes on every rank: all take part, the writer writes.
    let sharded_out = out.filter(|_| parameter_sharded);
    let out = out.filter(|_| writer);
    // A writer publishes what it saved, so a later attempt can verify exactly
    // what it resumes from and another system can find the artifact.
    let commit = |path: &Path, step: u32| -> std::io::Result<()> {
        match grad_sync.as_ref().and_then(|sync| sync.checkpoint.map(|identity| (identity, sync.collective.world_size()))) {
            Some((identity, world)) => publish_commit(identity, path, step, world),
            None => Ok(()),
        }
    };
    // A resumed group must be the same group: the state's identity carries the world size, recorded here, so a state
    // saved by one layout is refused by another instead of continuing as a different run.
    let identity = match &grad_sync {
        Some(sync) => identity_with_world(&control.identity, sync.collective.world_size())?,
        None => control.identity.clone(),
    };
    if let Some((rank, world)) = shard {
        if world == 0 || rank >= world {
            return Err(std::io::Error::other(format!("shard rank {rank} is not one of a world of {world}")));
        }
        if let Some(sync) = &grad_sync {
            let group = sync.collective.world_size();
            if (sync.rank, group) != (rank, world) {
                return Err(std::io::Error::other(format!(
                    "the batch shard {rank}/{world} disagrees with the gradient group's rank {}/{group}; every rank must train on the shard that matches its position in the group",
                    sync.rank
                )));
            }
        }
        obj.shard(rank, world)?;
    }
    obj.prepare(&mut model)?;
    obj.check_data(&model)?;
    model.set_pipeline_schedule(opts.pipeline_schedule).map_err(|why| std::io::Error::new(std::io::ErrorKind::Unsupported, format!("{}: {why}", std::any::type_name::<M>())))?;
    check_expert_parallel(opts, grad_sync.as_ref().map(|sync| (sync.rank, sync.collective.world_size()))).map_err(|why| std::io::Error::new(std::io::ErrorKind::Unsupported, why))?;
    if let Some(group) = &opts.expert_parallel {
        model.set_expert_parallel(group.clone()).map_err(|why| std::io::Error::new(std::io::ErrorKind::Unsupported, format!("{}: {why}", std::any::type_name::<M>())))?;
    }
    // A sharded run's optimizer takes the parameters over first: it refuses a parameter precision of its own accord.
    let mut zero = sharded_optimizer(&mut model, opts, grad_sync.as_ref())?;
    let mut host = host_optimizer(&model, opts, grad_sync.as_ref())?;
    // The tokens each applied update was drawn over, for a schedule indexed by tokens: rows x block x accumulation x
    // ranks, the same on every rank.
    let tokens_per_update = u64::from(opts.batch_size) * u64::from(opts.block_size) * u64::from(opts.grad_accum.max(1)) * grad_sync.as_ref().map_or(1, |s| s.collective.world_size() as u64);
    // The run's optimizer-state precision reaches every model here, before any step or resume.
    // A sharded run's `moments=host` placed the sharded state already; the model's own optimizer holds none.
    let precision = if zero.is_some() { crate::TrainPrecision { host_moments: false, ..opts.precision.clone() } } else { opts.precision.clone() };
    crate::trainprec::apply_train_precision(&mut model, &precision, std::any::type_name::<M>()).map_err(std::io::Error::other)?;
    model.set_exit_entropy(opts.exit_entropy).map_err(|why| std::io::Error::other(format!("{}: {why}", std::any::type_name::<M>())))?;
    if !opts.objectives.terms.is_empty() {
        if model.objective_support() == crate::objectives::ObjectiveSupport::default() {
            return Err(crate::training::Unsupported::of::<M>(crate::training::Capability::ObjectiveTerms).into());
        }
        model.set_objectives(&opts.objectives, opts.teacher.as_deref()).map_err(|why| std::io::Error::other(format!("{}: {why}", std::any::type_name::<M>())))?;
        if !opts.teacher_ensemble.is_empty() {
            opts.objectives.check_ensemble(opts.teacher_ensemble.len()).and_then(|()| model.set_objective_ensemble(&opts.teacher_ensemble)).map_err(|why| std::io::Error::other(format!("{}: {why}", std::any::type_name::<M>())))?;
        }
    }
    // Off by default: the model is not asked, so a default run dispatches what it always did.
    if opts.head_skipping {
        model.enable_head_skipping().map_err(|why| std::io::Error::new(std::io::ErrorKind::Unsupported, format!("{}: {why}", std::any::type_name::<M>())))?;
    }
    if let Some(passes) = opts.loop_passes {
        if model.loop_passes() != Some(passes) {
            let built = model.loop_passes().map_or_else(|| "has no loops to force".to_string(), |p| format!("was built to run {p} loop passes"));
            return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, format!("{}: loop forcing to {passes} passes asked for, and the model {built}", std::any::type_name::<M>())));
        }
    }
    if let Some(sparse) = opts.native_sparse {
        model.enable_native_sparse_attention(sparse).map_err(|why| std::io::Error::other(format!("{}: {why}", std::any::type_name::<M>())))?;
    }
    model.pin_rounding_seed(opts.seed);
    let mut rng = Rng::new(opts.seed ^ 0xA5A5_5A5A);
    let mut first_step = 0u32;
    // AdamW's step index `t` is the number of updates its moments have
    // absorbed; a step the objective skipped absorbed none, so it must not
    // advance the bias corrections.
    let mut applied = 0u32;
    let mut resumed_at = None;
    let mut selection = Selection::new(opts);
    // The run's totals: a data-parallel rank counts its own work unless the ranks exchange their counts.
    let ledger_scope = if grad_sync.is_some() { crate::runctl::LedgerScope::Rank } else { crate::runctl::LedgerScope::Run };
    let mut ledger = crate::runctl::RunLedger { scope: ledger_scope, ..Default::default() };
    // A distributed run keeps its exact-resume state as committed generations, one file per rank
    // (`crate::jobfault`): ranks hold different stream positions, and a restart must find every rank's state of
    // the same step. It resumes from the newest generation every rank committed.
    let generations = match (&grad_sync, control.state) {
        (Some(sync), Some(state)) => {
            let unnamed = CheckpointIdentity { job: "", plan: "" };
            Some(crate::jobfault::Generations::new(state, sync.rank, sync.collective.world_size(), sync.checkpoint.unwrap_or(unnamed))?)
        }
        _ => None,
    };
    let resume_generation = match (&generations, &grad_sync) {
        (Some(g), Some(sync)) => g.latest(sync.collective)?,
        _ => None,
    };
    // A deliberate reshard: this world has no generation yet, so it continues the previous world's newest one.
    let resharded = match (control.reshard.as_ref(), &generations, &grad_sync) {
        (None, ..) => None,
        (Some(_), _, None) => return Err(std::io::Error::other("a reshard continues a distributed run: it needs the run's gradient group")),
        (Some(_), None, Some(_)) => return Err(std::io::Error::other("a reshard reads the previous run's generations into this run's: it needs this run's state path")),
        (Some(_), Some(_), Some(_)) if resume_generation.is_some() => None,
        (Some(from), Some(g), Some(sync)) => {
            let (step, state, previous) = g.resharded(sync.collective, from)?;
            eprintln!("comm: resharding from committed generation {step} of {} ranks to {}", from.world, sync.collective.world_size());
            Some((step, state, previous, *from))
        }
    };
    let mut health = match resume_generation {
        Some(step) => crate::jobfault::CommHealth::rebuilding(step),
        None => crate::jobfault::CommHealth::default(),
    };
    let resume_from: Option<std::path::PathBuf> = match (&generations, resume_generation, &resharded) {
        (Some(g), Some(step), _) => Some(g.path(step)),
        (Some(_), None, Some((_, state, ..))) => Some(state.clone()),
        (Some(_), None, None) => None,
        (None, ..) => control.state.filter(|p| p.exists()).map(Path::to_path_buf),
    };
    // A resharded state was saved under the previous world: its identity names that world, and its sharded optimizer
    // state is every previous rank's.
    let (saved_identity, zero_dirs) = match &resharded {
        Some((_, _, previous, from)) => (identity_with_world(&control.identity, from.world)?, previous.iter().map(|p| off_device_dir(p)).collect()),
        None => (identity.clone(), Vec::new()),
    };
    if let Some(state) = resume_from.as_deref() {
        if let (Some(sync), Some(path), None) = (grad_sync.as_ref(), out, generations.as_ref()) {
            if let Some(identity) = sync.checkpoint {
                verify_resume(identity, path, sync.collective.world_size())?;
            }
        }
        let sharded = zero.as_mut().zip(grad_sync.as_ref().map(|sync| sync.collective));
        let saved = load_train_state(&model, state, opts, &saved_identity, sharded, &zero_dirs, host.as_mut())?;
        let step = saved.step;
        eprintln!("resuming at step {step} from {}", state.display());
        // The objective's stream position comes back before `begin`, which positions the loop's own shuffle.
        // Every rank of a sharded stream stands at one global position between draws, so a resharded rank continues it
        // from there in the new world; the exposure it counted was its previous rank's, so it starts incomplete.
        let cursor = match (saved.cursor.clone(), grad_sync.as_ref().filter(|_| resharded.is_some())) {
            (Some(mut cursor), Some(sync)) => {
                if let Some(fields) = cursor.as_object_mut() {
                    fields.insert("world".into(), serde_json::json!(sync.collective.world_size()));
                    fields.remove("exposure");
                }
                Some(cursor)
            }
            (cursor, _) => cursor,
        };
        match (cursor.as_ref(), obj.cursor().is_some()) {
            (Some(cursor), _) => obj.restore_cursor(cursor).map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", state.display())))?,
            (None, true) if step > 0 => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("{}: saved without the objective's stream position; resuming would restart its data at record 0 instead of continuing the run", state.display()),
                ))
            }
            (None, _) => {}
        }
        first_step = step;
        applied = saved.applied;
        ledger = crate::runctl::RunLedger { scope: ledger_scope, ..saved.ledger };
        rng = saved.rng;
        resumed_at = Some(step);
        if let Some(saved) = saved.selection {
            selection = saved;
        }
        if let Some(spill) = control.state.map(spill_path).filter(|spill| selection.spilled && !spill.exists()) {
            return Err(std::io::Error::other(format!("{}: the training state names a spilled best-parameters file that is gone; resuming would lose the best evaluation", spill.display())));
        }
    }

    if let Some(path) = opts.initial_moments.as_deref().filter(|_| resumed_at.is_none()) {
        if host.is_some() || zero.is_some() {
            return Err(std::io::Error::other(format!("{}: initial moments go into the model's own AdamW state; this run keeps its optimizer state off the model (host optimizer or ZeRO sharding)", path.display())));
        }
        load_initial_moments(&model, path)?;
    }
    obj.updates_applied(applied);
    obj.begin(opts.seed, u64::from(first_step) * u64::from(opts.grad_accum.max(1)) * opts.batch_size.max(1) as u64);

    // `None` until the first step when the run takes that step's own loss (`initial_probe_batches == 0`).
    let mut initial = (opts.initial_probe_batches > 0).then(|| {
        let probe_clock = std::time::Instant::now();
        let mut sample_rng = rng.clone();
        let mut total = 0.0;
        for _ in 0..opts.initial_probe_batches {
            total += obj.loss_probe(&model, &mut sample_rng);
        }
        gpu_core::profile::stage_time("fit: initial loss probe", probe_clock);
        total / opts.initial_probe_batches as f32
    });
    own_collective(&model, &mut health, first_step + 1, "initial loss probe")?;
    let mut gate = crate::stepgate::UpdateGate::new(opts.strict_updates);
    let mut last_train: Option<f32> = None;
    let mut completed = first_step;
    let mut interrupted = false;
    let mut last_save = std::time::Instant::now();
    // The best parameters were written to `out` as they were found (a
    // trainable set too large to hold), so the final save must not overwrite them.
    let mut best_written = false;
    let mut stopped_early = false;

    // The global norm of the latest applied sharded step, after its accumulation scale, when it clipped.
    let mut sharded_norm: Option<f32> = None;
    // Writes the training state after `$completed` steps: the selection record holds the evaluations too, saved whether
    // or not the run selects, so a resumed run reports every evaluation of the whole run, those before the resume
    // included. The objective is told once it is written.
    macro_rules! save_state {
        ($completed:expr) => {
            if let Some(state) = control.state {
                let completed = $completed;
                match (&generations, &grad_sync) {
                    (Some(g), Some(sync)) => {
                        let writing = sync.observer.map(|observe| move || observe(crate::jobfault::StepPhase::StateWriting, completed));
                        save_train_state(&model, &g.path(completed), completed, applied, &rng, opts, &identity, Some(&selection), obj.cursor(), zero.as_ref(), host.as_mut(), &ledger, writing.as_ref().map(|w| w as &dyn Fn()))?;
                        if let Some(observe) = sync.observer {
                            observe(crate::jobfault::StepPhase::StateSaved, completed);
                        }
                        g.commit(sync.collective, &mut health, completed)?;
                        if let Some(observe) = sync.observer {
                            observe(crate::jobfault::StepPhase::Committed, completed);
                        }
                    }
                    _ => save_train_state(&model, state, completed, applied, &rng, opts, &identity, Some(&selection), obj.cursor(), zero.as_ref(), host.as_mut(), &ledger, None)?,
                }
                obj.state_saved(completed);
            }
        };
    }
    // The policy the run starts from is offered before the run waits for input drawn from it.
    if let Some(publication) = control.publish.as_mut().filter(|p| writer && p.initial) {
        publication.offer(&model, completed)?;
    }
    // An objective fed while the run goes on may have nothing to train yet, or nothing at all.
    let steps_end = match obj.supply() {
        crate::objective::Supply::Ready => opts.steps,
        crate::objective::Supply::Finished => first_step,
        crate::objective::Supply::Stopped => {
            interrupted = first_step < opts.steps;
            first_step
        }
    };
    // Where the loop's time goes, for every step's report.
    let loop_clock = std::time::Instant::now();
    let mut time = LoopTime::default();
    let seconds_before = ledger.seconds;
    let system_clock = crate::runctl::MonotonicClock::default();
    let clock: &dyn crate::runctl::RunClock = opts.clock.as_deref().unwrap_or(&system_clock);
    let clock_origin = clock.now_secs();
    // A checkpoint a control update asked for, written after the step it took effect before.
    let mut checkpoint_asked = false;
    if let Some(probe) = &opts.utility {
        crate::utility::UtilityTracker::new(probe.opts).map_err(std::io::Error::other)?;
        if probe.every == 0 || probe.batches.is_empty() || probe.target.is_empty() {
            return Err(std::io::Error::other("utility: every must be at least 1 and the candidate and target batches non-empty"));
        }
    }
    let mut utility_tracker: Option<crate::utility::UtilityTracker> = None;
    let mut measured: Vec<(u32, crate::utility::UtilityReport)> = Vec::new();
    if let Some(schedule) = &opts.probes {
        if schedule.every == 0 || model.probe_seams().is_none() {
            return Err(std::io::Error::other("probes: every must be at least 1 and the model must offer probe seams"));
        }
    }
    let mut probed: Vec<(u32, crate::probes::ProbeReport)> = Vec::new();
    for step in first_step..steps_end {
        // What the caller sent since the last boundary applies from this step on (rank 0's view, in a group).
        if let Some(handle) = &opts.control {
            let mut taken = handle.take();
            if let Some(sync) = &grad_sync {
                let (header, weights) = crate::runctl::RunControl::to_words(taken.as_ref().filter(|_| sync.rank == 0));
                let header = health.guarded(step + 1, "agreement on the run control", || crate::collective::broadcast_words(sync.collective, sync.rank, &header, 0))?;
                let count = header.get(5).map_or(0, |n| n.saturating_sub(1)) as usize;
                let padded: Vec<u64> = (0..count).map(|i| weights.get(i).copied().unwrap_or(0)).collect();
                let weights = if count > 0 { health.guarded(step + 1, "agreement on the run control's domain weights", || crate::collective::broadcast_words(sync.collective, sync.rank, &padded, 0))? } else { Vec::new() };
                taken = crate::runctl::RunControl::from_words(&header, &weights);
            }
            if let Some(update) = taken {
                let refused = if update.checkpoint_now && control.state.is_none() {
                    Some("checkpoint_now writes the run's resume state, and this run has none".to_string())
                } else {
                    update.domain_weights.as_ref().and_then(|w| obj.set_domain_weights(w).err())
                };
                checkpoint_asked |= refused.is_none() && update.checkpoint_now;
                eprintln!("step {:>6}: run control {}{}", step + 1, ledger.control.version() + 1, refused.as_deref().map(|why| format!(" refused: {why}")).unwrap_or_default());
                ledger.control.record(update, step, refused);
            }
        }
        // The schedule counts applied updates (AdamW's `t` counts the same), so a step that applies none does not
        // consume warmup or shorten the decay. A cooldown is a window of loop steps with its own end, so it is
        // positioned by the loop step.
        let (scheduled, wd_factor) = match &opts.schedule {
            Some(schedule) => {
                let position = schedule.position(applied, tokens_per_update);
                (schedule.lr(opts.lr, position), schedule.weight_decay_factor(position))
            }
            None => (cosine_lr(applied, opts), 1.0),
        };
        let lr = selection.cooldown.map_or(scheduled, |c| c.lr(step, opts.min_lr)) * ledger.control.lr_scale;
        let wd = opts.weight_decay * wd_factor;
        let mut host_step = crate::optimizer::HostStep::default();
        let step_clock = std::time::Instant::now();
        if let Some(parts) = model.optimizer_parts() {
            parts.gpu.reset_memory_peak();
        }
        if let Some(probe) = opts.utility.as_ref().filter(|p| step.is_multiple_of(p.every.max(1))) {
            // At the step boundary, before the step's update index and gradients are set up: the measurement's own
            // forwards and backwards leave nothing the step reads (its gradients are zeroed below).
            let tracker = utility_tracker.get_or_insert_with(|| crate::utility::UtilityTracker::new(probe.opts).expect("checked when the run began"));
            let report = tracker.measure_all(&model, applied + 1, &probe.batches, &probe.target).map_err(|e| std::io::Error::other(format!("utility measurement at step {step}: {e}")))?;
            measured.push((step, report));
        }
        if let Some(schedule) = opts.probes.as_ref().filter(|p| step.is_multiple_of(p.every.max(1))) {
            // At the step boundary like the utility measurement: the pass leaves its gradients zero.
            let (report, _) = crate::probes::measure(&model, &schedule.set, &schedule.opts, None).map_err(|e| std::io::Error::other(format!("probe pass at step {step}: {e}")))?;
            probed.push((step, report));
        }
        model.begin_update(applied + 1);
        model.zero_grads();
        // Under --kernel-profile the first step prints the device time of each kernel kind it ran.
        let step_loss = match model.optimizer_parts().filter(|_| step == first_step) {
            Some(parts) => gpu_core::profile::device_table(parts.gpu, "fit: first step, forward and backward", || obj.micro_steps(&model, &mut rng, opts.grad_accum.max(1))),
            None => obj.micro_steps(&model, &mut rng, opts.grad_accum.max(1)),
        };
        gpu_core::profile::stage_time("fit: step micro-steps (forward+backward)", step_clock);
        own_collective(&model, &mut health, step + 1, "forward and backward")?;
        // What the micro-steps measured, taken once: its supervised count also
        // weights this rank in a data-parallel reduction below.
        let mut work = obj.step_work().unwrap_or_default();
        // The micro-steps' summed loss over this many is the step's mean; a data-parallel step's loss, over every
        // rank's records, is reduced with the step's weights below.
        let micro_batches = opts.grad_accum.max(1) as f32;
        let mut group_loss: Option<f32> = None;
        let update_clock = std::time::Instant::now();
        match obj.step_verdict() {
            StepVerdict::Apply => {
                // average grads over accumulation steps
                let scale = 1.0 / opts.grad_accum.max(1) as f32;
                let clip = (opts.grad_clip > 0.0).then_some(opts.grad_clip);
                // A token objective's gradient is a mean over this rank's
                // supervised positions, so ranks are weighted by them: the
                // step then descends the per-token mean of the whole step,
                // not the mean of the ranks' means. An objective that
                // reports no count is weighted equally.
                let weight = if work.supervised_positions > 0 { work.supervised_positions as f32 } else { 1.0 };
                if let (Some(zero), Some(sync)) = (zero.as_mut(), &grad_sync) {
                    // A sharded step is a transaction like the replicated one: every rank reduces (and the ranks agree on
                    // skipping it), then votes that its reduction completed, and only then updates. A failure is the
                    // job's (a lost or stalled rank): stop, and restart from the last commit.
                    let args = crate::zero::StepArgs { t: applied + 1, lr, wd, adam: opts.adam, clip, extra_scale: scale };
                    let reduction = health.guarded(step + 1, "sharded gradient reduction", || zero.reduce(sync.collective, weight, step_loss / micro_batches, &args))?;
                    let why = match reduction {
                        crate::zero::Reduction::Ready(reduced) => {
                            group_loss = Some(reduced.loss());
                            crate::jobfault::agree(sync.collective, sync.rank, &mut health, step + 1, "agreement that every rank's reduction completed")?;
                            if let Some(observe) = sync.observer {
                                observe(crate::jobfault::StepPhase::Reduced, step + 1);
                            }
                            match health.guarded(step + 1, "sharded update and gather", || zero.apply(sync.collective, &reduced))? {
                                crate::zero::StepOutcome::Applied { grad_norm } => {
                                    applied += 1;
                                    sharded_norm = clip.map(|_| grad_norm * scale);
                                    if let Some(observe) = sync.observer {
                                        observe(crate::jobfault::StepPhase::Applied, step + 1);
                                    }
                                    None
                                }
                                crate::zero::StepOutcome::Skipped(why) => Some(why),
                            }
                        }
                        crate::zero::Reduction::Skipped(why) => Some(why),
                    };
                    if let Some(why) = gate.verdict(why)? {
                        ledger.skipped_nonfinite += 1;
                        eprintln!("step {:>6}: no optimiser step taken: {why}", step + 1);
                    }
                } else if let (true, Some(sync)) = (parameter_sharded, &grad_sync) {
                    // A parameter-sharded model reduces inside its own step; the ranks agree on taking it first.
                    let finite = step_loss.is_finite();
                    let local = crate::collective::Payload::f32(vec![weight, if finite { 0.0 } else { 1.0 }, if finite { weight * step_loss / micro_batches } else { 0.0 }]);
                    let totals = health.guarded(step + 1, "agreement on taking the parameter-sharded step", || pollster::block_on(sync.collective.all_reduce(sync.rank, local)))?.data;
                    let why = (totals.get(1).copied().unwrap_or(1.0) > 0.0).then(|| "non-finite loss on a rank".to_string());
                    if let (None, Some(weighted)) = (&why, totals.get(2)) {
                        group_loss = Some(weighted / totals[0].max(1e-12));
                    }
                    match gate.verdict(why)? {
                        Some(why) => {
                            ledger.skipped_nonfinite += 1;
                            eprintln!("step {:>6}: no optimiser step taken: {why}", step + 1);
                        }
                        None => {
                            model.set_shard_weight(weight / totals[0].max(1e-12)).map_err(std::io::Error::other)?;
                            applied += 1;
                            model.adamw_step(applied, lr, wd, opts.adam, clip, scale);
                            // The model's step reduced and updated each unit as its gradient completed: a failure part way
                            // leaves some units updated, so it ends the run before anything of the step is committed.
                            own_collective(&model, &mut health, step + 1, "parameter-sharded backward and update")?;
                            gate.verify_committed(model.last_grad_norm(), step + 1)?;
                            if let Some(observe) = sync.observer {
                                observe(crate::jobfault::StepPhase::Applied, step + 1);
                            }
                        }
                    }
                } else {
                if let Some(sync) = &grad_sync {
                    group_loss = Some(health.guarded(step + 1, "gradient reduction", || crate::distributed::reduce_grads_weighted(&model, sync.collective, sync.rank, weight, step_loss / micro_batches))?);
                    // The step is a transaction: it is applied only once every rank says its reduction completed. A
                    // rank lost anywhere in the reduction leaves this vote unfinished, so no rank applies the step.
                    crate::jobfault::agree(sync.collective, sync.rank, &mut health, step + 1, "agreement that every rank's reduction completed")?;
                    if let Some(observe) = sync.observer {
                        observe(crate::jobfault::StepPhase::Reduced, step + 1);
                    }
                }
                // Moments, the applied-step count and the weights change only once the step passed the gate.
                match gate.admit(&model, step_loss)? {
                    Some(why) => {
                        ledger.skipped_nonfinite += 1;
                        eprintln!("step {:>6}: no optimiser step taken: {why}", step + 1);
                    }
                    None => {
                        applied += 1;
                        match host.as_mut() {
                            Some(host) => {
                                host_step = match (host.ownership().is_some(), &grad_sync) {
                                    // Each rank updates the tensors it owns and broadcasts them: a failure part way is the
                                    // job's, and the job restarts from its last commit.
                                    (true, Some(sync)) => health.guarded(step + 1, "owned host update and broadcast", || host.step_owned(&ModelParams(&model), sync.collective, sync.rank, applied, lr, wd_factor, clip, scale))?,
                                    _ => host.step(&ModelParams(&model), applied, lr, wd_factor, clip, scale)?,
                                };
                                if opts.objectives.has_heads() {
                                    // The auxiliary heads are not model tensors: they take their own AdamW at the run's
                                    // rate and the spec's default decay, clipped on their own norm, as on the device path.
                                    model.step_objective_heads(applied, lr, host.spec().rule.weight_decay() * wd_factor, opts.adam, clip, scale).map_err(std::io::Error::other)?;
                                }
                                gate.verify_committed(host_step.grad_norm, step + 1)?;
                            }
                            None => {
                                model.adamw_step(applied, lr, wd, opts.adam, clip, scale);
                                gate.verify_committed(model.last_grad_norm(), step + 1)?;
                            }
                        }
                        if let Some(observe) = grad_sync.as_ref().and_then(|sync| sync.observer) {
                            observe(crate::jobfault::StepPhase::Applied, step + 1);
                        }
                    }
                }
                }
            }
            StepVerdict::Skip(why) => eprintln!("step {:>6}: no optimiser step taken: {why}", step + 1),
            StepVerdict::Abort(e) => return Err(e),
        }
        obj.updates_applied(applied);
        model.poll_wait();
        gpu_core::profile::stage_time("fit: step optimizer update", update_clock);
        gpu_core::profile::stage_time("fit: step total", step_clock);
        let grad_norm = if zero.is_some() {
            sharded_norm
        } else if host.is_some() {
            host_step.grad_norm
        } else {
            model.last_grad_norm()
        };
        // Measuring the optimizer is the optimizer's share of the step.
        let diagnostics = host_step.diagnostics.take();
        // A data-parallel step's loss is the group's, over every rank's records, as one rank accumulating them would
        // measure it; this rank's own share is only its loss when it trains alone.
        let loss = group_loss.unwrap_or(step_loss / micro_batches);
        // The first step's loss, measured before its update, when the run takes it as its initial estimate.
        initial.get_or_insert(loss);
        // The optimizer's share of the step: everything the objective did not
        // measure, which is zeroing gradients, reducing them, AdamW and the
        // device wait above. The evaluation a step is due is not part of it.
        work.optimizer_secs = (step_clock.elapsed().as_secs_f64() - work.prepare_secs - work.forward_secs - work.backward_secs).max(0.0);
        work.device_memory = model.optimizer_parts().and_then(|parts| parts.gpu.memory_usage());
        if let (Some(m), true) = (work.device_memory, gpu_core::profile::enabled()) {
            eprintln!("fit: device memory after step {}: live {} B, reserved {} B, peak live {} B", step + 1, m.live, m.reserved, m.peak_live);
        }
        if let Some(norm) = grad_norm {
            let extra = obj.step_log().map(|text| format!("  {text}")).unwrap_or_default();
            eprintln!("step {:>6}  loss {loss:.4}  grad_norm {norm:.4}  lr {lr:.2e}{extra}", step + 1);
        }
        last_train = Some(loss);
        completed = step + 1;
        selection.step_trained(loss);
        time.steps_secs += work.step_secs();
        time.useful_tokens += work.useful_tokens;
        ledger.attempted = completed;
        ledger.applied = applied;
        let (mut step_forwarded, mut step_loss) = (work.computed_tokens, work.supervised_positions);
        let mut loop_seconds = (clock.now_secs() - clock_origin).max(0.0);
        if let (Some(sync), true) = (&grad_sync, opts.budget.is_set()) {
            // The ranks of a budgeted run stop after the same step: each counts the group's tokens and rank 0's seconds.
            let local = crate::collective::Payload::f32(crate::collective::words_to_values(&[step_forwarded, step_loss, loop_seconds.to_bits()]));
            let gathered = health.guarded(step + 1, "agreement on the run's budget", || pollster::block_on(sync.collective.all_gather(sync.rank, local)))?;
            let words = crate::collective::values_to_words(&gathered.data).map_err(|e| std::io::Error::other(format!("the run's budget: {e}")))?;
            step_forwarded = words.chunks(3).map(|w| w[0]).sum();
            step_loss = words.chunks(3).map(|w| w[1]).sum();
            loop_seconds = words.get(2).copied().map_or(loop_seconds, f64::from_bits);
            ledger.scope = crate::runctl::LedgerScope::Run;
        }
        ledger.forwarded_tokens += step_forwarded;
        ledger.loss_tokens += step_loss;
        ledger.seconds = seconds_before + loop_seconds;
        if ledger.budget_stop.is_none() {
            ledger.budget_stop = opts.budget.reached(&ledger, completed);
        }

        let last = step + 1 == opts.steps;
        let cooled = selection.cooldown.is_some_and(|c| c.ends_at(step));
        let due = opts.eval_interval > 0 && ((step + 1) % opts.eval_interval == 0 || ((last || cooled) && selection.selecting()));
        let mut step_eval = None;
        let eval_clock = std::time::Instant::now();
        if due {
            if let Some(eval_loss) = agreed_eval(&mut obj, &model, &rng, opts.eval_batches, grad_sync.as_ref(), parameter_sharded || opts.expert_parallel.is_some(), &mut health, step + 1)? {
                step_eval = Some(eval_loss);
                let train_loss = selection.take_interval();
                selection.evaluations.push(Evaluation { step: step + 1, train_loss, eval_loss });
                eprintln!("step {:>6}  lr {:.2e}  train {:.4}  eval {:.4}", step + 1, lr, loss, eval_loss);
                if let Some(snapshots) = control.snapshots.as_ref().filter(|_| writer) {
                    let path = snapshots.path(step + 1);
                    crate::adapter::file::save_lora_with_lineage(
                        path.to_str().expect("utf-8 path"),
                        &model,
                        &snapshots.lora,
                        snapshots.card_id,
                        snapshots.base_id,
                        snapshots.family,
                        None,
                        None,
                    )?;
                }
                match selection.watch.observe(eval_loss) {
                    Watch::Improved => {
                        selection.best_step = Some(step + 1);
                        // Hold the best parameters if they fit, and write them
                        // once after the loop. See `hold_trainable`: rewriting
                        // the whole checkpoint at every improvement cost a real
                        // run 19.8 GB of writes to preserve a 20 MB adapter. A
                        // trainable set too large to hold is written here, as
                        // this always did.
                        selection.held = None;
                        selection.spilled = false;
                        match hold_trainable(&model, opts.best_hold_floats) {
                            Some(held) => selection.held = Some(held),
                            None => match (out, control.state) {
                                (Some(p), _) => {
                                    model.save_with_itos(p.to_str().expect("utf-8 path"), obj.itos());
                                    best_written = true;
                                }
                                (None, Some(state)) => {
                                    write_spill(&model, &spill_path(state))?;
                                    selection.spilled = true;
                                }
                                // Nowhere to keep the best parameters: returning the
                                // last step as the selection would defeat the early
                                // stopping the run was asked for.
                                (None, None) => {
                                    return Err(std::io::Error::other(format!(
                                        "the best parameters of step {} exceed the in-memory budget of {} floats and the run has neither a checkpoint path nor a training state to write them to",
                                        step + 1,
                                        opts.best_hold_floats
                                    )))
                                }
                            },
                        }
                    }
                    Watch::Wait => {}
                    Watch::Stop if selection.cooldown.is_none() && opts.cooldown_steps > 0 && step + 1 < opts.steps => {
                        let steps = opts.cooldown_steps.min(opts.steps - (step + 1));
                        eprintln!(
                            "step {:>6}: held-out loss has not improved for {} evaluations (best {:.4}); cooling the rate to its floor over {} steps",
                            step + 1,
                            opts.patience,
                            selection.watch.best(),
                            steps
                        );
                        selection.cooldown = Some(Cooldown { first_step: step + 1, steps, from_lr: lr });
                    }
                    Watch::Stop => {
                        // Patience that ran out again during the cooldown is
                        // not a second stop; the cooldown's end is.
                        if selection.cooldown.is_none() {
                            eprintln!(
                                "stopping at step {}: held-out loss has not improved for {} evaluations (best {:.4}), \
                                 while the training loss went on falling - past this point the model is learning the \
                                 training rows rather than the task",
                                step + 1,
                                opts.patience,
                                selection.watch.best()
                            );
                            stopped_early = true;
                            break;
                        }
                    }
                }
            }
            for (name, value) in obj.metrics() {
                eprintln!("  {name}: {value:.4}");
            }
        }
        time.evaluation_secs += eval_clock.elapsed().as_secs_f64();
        if cooled {
            eprintln!("stopping at step {}: the cooldown is done; the best evaluation's parameters are kept", step + 1);
            stopped_early = true;
            break;
        }

        // Wall-clock checkpointing: once the timer has expired, the NEXT completed
        // step saves (atomic temp-rename), reports the save duration, and restarts
        // the timer. A slow big-model step thus never pays a per-eval 2.4 GB write.
        if let Some(p) = out.filter(|_| !parameter_sharded) {
            if opts.checkpoint_secs > 0 && last_save.elapsed().as_secs() >= opts.checkpoint_secs {
                let ts = std::time::Instant::now();
                model.save_with_itos(p.to_str().expect("utf-8 path"), obj.itos());
                eprintln!(
                    "step {:>6}  saved checkpoint -> {} ({:.1} s)",
                    step + 1,
                    p.display(),
                    ts.elapsed().as_secs_f64()
                );
                last_save = std::time::Instant::now();
                time.checkpoint_secs += ts.elapsed().as_secs_f64();
                commit(p, completed)?;
            }
        }

        // The adapter of every `every`-th step, written by the rank that writes and handed over before the step is
        // reported, so its report can say the version is out.
        if let Some(publication) = control.publish.as_mut().filter(|p| writer && p.due(completed)) {
            let published = std::time::Instant::now();
            publication.offer(&model, completed)?;
            time.checkpoint_secs += published.elapsed().as_secs_f64();
        }

        let keep_going = match control.on_step.as_mut() {
            Some(on_step) => {
                time.elapsed_secs = loop_clock.elapsed().as_secs_f64();
                on_step(&StepReport { step: completed, steps: opts.steps, loss, lr, grad_norm, eval_loss: step_eval, work, metrics: obj.metrics(), time, exposure: obj.exposure(), terms: model.objective_reports(), optimizer: diagnostics, ledger: ledger.clone(), pipeline: model.take_pipeline_step(), tempo: None })
            }
            None => true,
        };
        let periodic = control.state_every > 0 && completed.is_multiple_of(control.state_every);
        let mut saved_now = false;
        let saving = std::time::Instant::now();
        if keep_going && (periodic || checkpoint_asked) {
            save_state!(completed);
            saved_now = true;
            checkpoint_asked = false;
        }
        time.checkpoint_secs += saving.elapsed().as_secs_f64();
        // An objective fed while the run goes on waits here for the next step's records, after this step's state is
        // safe, so what it trained is durable however long the wait.
        let stop_asked = ledger.control.stops_at(completed);
        let next = match (keep_going, completed < opts.steps && ledger.budget_stop.is_none() && !stop_asked) {
            (false, _) => crate::objective::Supply::Stopped,
            (true, true) => {
                let waiting = std::time::Instant::now();
                let supply = obj.supply();
                time.waiting_for_records_secs += waiting.elapsed().as_secs_f64();
                supply
            }
            // The run's last step: nothing more is asked of the objective.
            (true, false) => crate::objective::Supply::Ready,
        };
        if next == crate::objective::Supply::Stopped && !saved_now {
            save_state!(completed);
        }
        match next {
            crate::objective::Supply::Ready => {}
            crate::objective::Supply::Finished => break,
            crate::objective::Supply::Stopped => {
                interrupted = completed < opts.steps;
                break;
            }
        }
        if let Some(stop) = &ledger.budget_stop {
            eprintln!("stopping at step {completed}: the run's budget is spent ({})", stop.to_json());
            break;
        }
        if stop_asked && completed < opts.steps {
            eprintln!("stopping at step {completed}: the run control asked to stop after step {}", ledger.control.stop_after.unwrap_or(completed));
            break;
        }
    }

    // Held parameters are restored into the model exactly once, here, and
    // written once when there is somewhere to write them: what is handed
    // back and what lands on disk is the checkpoint the best held-out loss
    // was measured on, not the last one trained. An interrupted run is not
    // finished: it is handed back as it stood, its selection in its state.
    let mut kept_best = best_written;
    let spill = control.state.map(spill_path).filter(|_| selection.spilled);
    let restored = match (selection.held.take(), &spill) {
        (Some(held), _) => Some(held),
        (None, Some(path)) if !interrupted => Some(read_spill(path)?),
        (None, _) => None,
    };
    if let Some(held) = restored.filter(|_| !interrupted) {
        for (name, w) in &held {
            model.write_weight(name, w);
        }
        model.poll_wait();
        if let Some(p) = out {
            let ts = std::time::Instant::now();
            model.save_with_itos(p.to_str().expect("utf-8 path"), obj.itos());
            eprintln!("restored the best parameters -> {} ({:.1} s)", p.display(), ts.elapsed().as_secs_f64());
            commit(p, completed)?;
        }
        kept_best = true;
        if let Some(path) = &spill {
            std::fs::remove_file(path)?;
        }
    }

    // The final save would overwrite the best checkpoint with the last one,
    // which is exactly the model early stopping exists to discard.
    if let Some(p) = sharded_out.filter(|_| !interrupted) {
        let ts = std::time::Instant::now();
        let path = p.to_str().expect("utf-8 path");
        let saved = model.save_sharded(writer.then_some(path));
        own_collective(&model, &mut health, completed, "writing the parameter-sharded model")?;
        saved.map_err(|e| std::io::Error::other(format!("{}: {e}", p.display())))?;
        if writer {
            eprintln!("saved checkpoint -> {} ({:.1} s)", p.display(), ts.elapsed().as_secs_f64());
            commit(p, completed)?;
        }
    } else if let Some(p) = out.filter(|_| !kept_best && !parameter_sharded) {
        let ts = std::time::Instant::now();
        model.save_with_itos(p.to_str().expect("utf-8 path"), obj.itos());
        eprintln!("saved checkpoint -> {} ({:.1} s)", p.display(), ts.elapsed().as_secs_f64());
        commit(p, completed)?;
    } else if kept_best {
        eprintln!(
            "kept the checkpoint with the best held-out loss ({:.4}){}",
            selection.watch.best(),
            if stopped_early { ", stopped early" } else { "" }
        );
    }
    let kept_best = kept_best.then(|| selection.best_step.map(|step| KeptBest { step, eval_loss: selection.watch.best() })).flatten();
    // A run that took no step (resumed at its end) has no first step to take the estimate from: one probe.
    let initial = initial.unwrap_or_else(|| obj.loss_probe(&model, &mut rng.clone()));
    // The run's last weights are measured too when the cadence lands on its end.
    if let Some(probe) = opts.utility.as_ref().filter(|p| !interrupted && completed.is_multiple_of(p.every.max(1)) && measured.last().map(|m| m.0) != Some(completed)) {
        let tracker = utility_tracker.get_or_insert_with(|| crate::utility::UtilityTracker::new(probe.opts).expect("checked when the run began"));
        let report = tracker.measure_all(&model, applied + 1, &probe.batches, &probe.target).map_err(|e| std::io::Error::other(format!("utility measurement at step {completed}: {e}")))?;
        measured.push((completed, report));
    }
    if let Some(schedule) = opts.probes.as_ref().filter(|p| !interrupted && completed.is_multiple_of(p.every.max(1)) && probed.last().map(|m| m.0) != Some(completed)) {
        let (report, _) = crate::probes::measure(&model, &schedule.set, &schedule.opts, None).map_err(|e| std::io::Error::other(format!("probe pass at step {completed}: {e}")))?;
        probed.push((completed, report));
    }
    let report = FitReport { utility: measured, probes: probed, emulated_gemm: model.emulated_gemm_report(), initial_loss: initial, final_loss: last_train, steps_completed: completed, resumed_at, interrupted, evaluations: selection.evaluations, kept_best, stopped_early, applied_steps: applied, exposure: obj.exposure_ledger(), ledger, optimizer_groups: host.as_ref().map(crate::optimizer::HostOptimizer::resolved) };
    Ok((report, model))
}

/// Train any [`Model`] on the token dataset in `dir`, writing the final
/// checkpoint to `out`. `cfg` carries the architecture; its `vocab`/`block_size`
/// are overridden from the dataset and `opts`. Returns `(initial_loss,
/// final_loss)`.
///
/// This is `gpt2::train::train` lifted to `M: Model` - same control flow, same
/// resume/eval/checkpoint semantics, no GPT-specific code. Delegates to
/// [`build_or_warm_start`] + [`fit_with`] over the `CausalLm` objective; the
/// loop body itself lives once, in `fit_with`.
pub fn fit<M: Model>(dir: &Path, cfg: M::Config, opts: &FitOpts, out: Option<&Path>) -> std::io::Result<(f32, f32)> {
    refuse_images(dir)?;
    let loaded = load(dir, opts)?;
    let (model, _start) = build_or_warm_start::<M>(cfg, opts, out, loaded.vocab);
    let obj = CausalLm::new(loaded.train, loaded.val, loaded.batch_cfg, loaded.itos);
    fit_with(model, obj, opts, out)
}

/// [`fit`] with `on_step` seeing every completed step; it returns false to
/// stop the run there (a served action's cancellation). The checkpoint at
/// `out` is written either way, with the steps that ran. Returns the run's
/// [`FitReport`].
pub fn fit_watched<M: Model>(dir: &Path, cfg: M::Config, opts: &FitOpts, out: Option<&Path>, on_step: &mut dyn FnMut(&StepReport) -> bool) -> std::io::Result<FitReport> {
    refuse_images(dir)?;
    let loaded = load(dir, opts)?;
    let (model, _start) = build_or_warm_start::<M>(cfg, opts, out, loaded.vocab);
    let obj = CausalLm::new(loaded.train, loaded.val, loaded.batch_cfg, loaded.itos);
    let control = FitControl { on_step: Some(on_step), ..Default::default() };
    fit_controlled(model, obj, opts, out, control).map(|(report, _)| report)
}

/// [`fit`], WARM-STARTING from WEIGHTS THE CALLER SUPPLIES (see [`StartKind`]).
///
/// [`fit`] has exactly two starting points: a warm start from an existing checkpoint at `out`,
/// or fresh random initialisation. That is right for a training job that
/// owns its output path and either starts or resumes. It is wrong for a
/// caller fine-tuning a PRETRAINED model into a new file, which is neither:
/// such a caller gets random initialisation and silently trains from
/// scratch, with nothing in the logs to say so but a missing "resuming from"
/// line.
///
/// `init` is the starting point, and the architecture comes from `cfg`, so a
/// fine-tune can be re-shaped (a shorter training window than the base was
/// exported with, say) in a way the resume path deliberately refuses.
/// Tensors absent from `init` fall back to the architecture's own fresh
/// initialisation - which is what a LoRA overlay needs, since the base
/// checkpoint has no `.lora_a`/`.lora_b` in it.
pub fn fit_from<M: Model>(
    dir: &Path,
    cfg: M::Config,
    opts: &FitOpts,
    out: Option<&Path>,
    init: &std::collections::HashMap<String, Vec<f32>>,
) -> std::io::Result<(f32, f32)> {
    refuse_images(dir)?;
    let loaded = load(dir, opts)?;
    // The MODEL's vocabulary wins, not the dataset's. `fit` takes the
    // dataset's because it is sizing a model that does not exist yet; here
    // the model exists and is being fine-tuned, and a pretrained embedding
    // reshaped to fit a tokenizer's count is a different model. Real case:
    // a Qwen3 checkpoint's embedding is padded to 151936 rows while its
    // tokenizer reports 151669, and taking the dataset's number silently
    // rebuilt the embedding 273408 rows short.
    let vocab = cfg.vocab();
    if loaded.vocab > vocab {
        return Err(std::io::Error::other(format!(
            "fit_from: the dataset uses {} token ids and this model has {vocab} - the ids past the end have no embedding row",
            loaded.vocab
        )));
    }
    let cfg = cfg.finalize_for_dataset(vocab, opts.block_size);
    eprintln!("start: weight warm start from the supplied weights (weights only: optimizer moments, schedule position, data order and generator restart; an exact resume is FitControl::state)");
    let mut weights = M::init_weights(&cfg, opts.seed);
    for (name, values) in init {
        // Only what the architecture actually has, and only at the shape it
        // has it: a tensor the config sized differently is the caller
        // handing over a different architecture, and overwriting silently
        // would train a model nobody described.
        match weights.get(name) {
            Some(slot) if slot.len() == values.len() => {
                weights.insert(name.clone(), values.clone());
            }
            Some(slot) => {
                return Err(std::io::Error::other(format!(
                    "fit_from: {name} is {} values in the supplied weights and {} in this config",
                    values.len(),
                    slot.len()
                )))
            }
            None => {}
        }
    }
    let model = build_for::<M>(cfg, opts, &weights)?;
    let obj = CausalLm::new(loaded.train, loaded.val, loaded.batch_cfg, loaded.itos);
    fit_with(model, obj, opts, out)
}

/// Train `M` on one rank's shard of the dataset in `dir`, averaging every
/// step's gradients over `grad_sync`'s group - the library entry point a
/// distributed launcher drives (`gpt2::train::train_distributed` is the GPT
/// binding of it).
///
/// The model and the dataset are built exactly as [`fit`] builds them, so
/// every rank starts from the same weights (an existing checkpoint at `out`
/// is resumed, else the run's seed initialises them), and each rank trains on
/// its own interleaved shard of the batch stream ([`Objective::shard`]). Only
/// rank 0 writes `out`: the replicas are bit-identical, so one writer is
/// enough, and several ranks writing one path at once would corrupt it. The
/// other ranks still read `out` to resume.
pub fn fit_distributed<M: Model>(
    dir: &Path,
    cfg: M::Config,
    opts: &FitOpts,
    out: Option<&Path>,
    grad_sync: GradSync<'_>,
) -> std::io::Result<(FitReport, M)> {
    let (train, val, batch_cfg, vocab, itos) = load_dataset_with_itos(dir, opts)?;
    let (model, _start) = build_or_warm_start::<M>(cfg, opts, out, vocab);
    let obj = CausalLm::new(train, val, batch_cfg, itos);
    let shard = (grad_sync.rank, grad_sync.collective.world_size());
    let write = if grad_sync.rank == 0 { out } else { None };
    fit_controlled_sharded(model, obj, opts, write, FitControl::default(), Some(grad_sync), Some(shard))
}

/// [`fit_distributed`] that survives losing a rank: every `state_every` steps each rank writes its exact-resume
/// state as a generation beside `state` and the job commits the generation once every rank's is durable
/// (`crate::jobfault`). A run started again with the same arguments resumes from the newest committed generation and
/// ends with the weights the uninterrupted run would have. A failure of the job's collective is a
/// [`crate::jobfault::JobFailure`]: no rank applies the step it failed in.
pub fn fit_distributed_resumable<M: Model>(dir: &Path, cfg: M::Config, opts: &FitOpts, out: Option<&Path>, grad_sync: GradSync<'_>, state: &Path, state_every: u32) -> std::io::Result<(FitReport, M)> {
    let (train, val, batch_cfg, vocab, itos) = load_dataset_with_itos(dir, opts)?;
    let (model, _start) = build_or_warm_start::<M>(cfg, opts, None, vocab);
    let obj = CausalLm::new(train, val, batch_cfg, itos);
    let shard = (grad_sync.rank, grad_sync.collective.world_size());
    let write = if grad_sync.rank == 0 { out } else { None };
    let control = FitControl { state: Some(state), state_every, ..FitControl::default() };
    fit_controlled_sharded(model, obj, opts, write, control, Some(grad_sync), Some(shard))
}

/// Generate `max_new` tokens continuing `prompt` for any token-head [`Model`].
/// Context is cropped to the model's block size. `temperature <= 0` selects
/// greedy argmax; `top_k = 0` disables top-k filtering. A thin wrapper over
/// `crate::rollout::ModelRollout::sample_n` (`n = 1`, no EOS) - the
/// always-correct, architecture-agnostic rollout this function's own
/// pre-P10 implementation was lifted into, byte-identical for a fixed
/// `(seed, temperature, top_k)` (see `qwen3`'s
/// `generate_output_is_byte_identical_across_the_rollout_refactor`).
pub fn generate<M: Model>(
    m: &M,
    prompt: &[u32],
    max_new: usize,
    temperature: f32,
    top_k: usize,
    rng: &mut Rng,
) -> Vec<u32> {
    use crate::rollout::{ModelRollout, Rollout, RolloutParams};
    use crate::serve::SampleParams;

    let params = RolloutParams { max_new, sample: SampleParams { temp: temperature, top_k, top_p: 1.0, ..SampleParams::greedy() }, eos: None };
    let mut rollout = ModelRollout::new(m);
    rollout.sample_n(prompt, 1, &params, rng).pop().expect("sample_n(1) returns exactly one completion").tokens
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::*;
    use crate::training::TokenObjectives;

    /// A caller of the training loop (the CLI, the SDK, a program that prints
    /// a JSON report) owns stdout; progress is a diagnostic and goes to
    /// stderr. A `println!` in the loop made a report unparseable.
    #[test]
    fn the_training_loop_writes_progress_to_stderr_never_stdout() {
        let source = include_str!("train.rs");
        let production = source.split("#[cfg(test)]").next().unwrap();
        let offenders: Vec<usize> = production.lines().enumerate().filter(|(_, l)| l.contains(" println!(") || l.trim_start().starts_with("println!(")).map(|(n, _)| n + 1).collect();
        assert!(offenders.is_empty(), "println! on lines {offenders:?}: use eprintln!");
    }

    /// Spec (B-030): an expert-parallel layout the fit loop does not run is refused by name before the first step:
    /// no data-parallel group, an expert group that does not divide it, a sharded state, a probe; a replicated run
    /// over a group the expert group divides is admitted, and a run without an expert group is never asked.
    #[test]
    fn an_expert_parallel_layout_the_fit_loop_does_not_run_is_refused_by_name() {
        let ep = |ranks: usize| Some(crate::moe::ep::ExpertParallel { collective: crate::collective::HostCollective::new(ranks), rank: 0 });
        let opts = |ranks: usize| FitOpts { expert_parallel: ep(ranks), ..FitOpts::default() };
        assert_eq!(check_expert_parallel(&FitOpts::default(), None), Ok(()));
        assert_eq!(check_expert_parallel(&opts(2), Some((0, 2))), Ok(()));
        assert_eq!(check_expert_parallel(&opts(2), Some((1, 4))), Ok(()));
        let refused = |o: &FitOpts, group: Option<(usize, usize)>| check_expert_parallel(o, group).expect_err("refused");
        assert!(refused(&opts(2), None).contains("data-parallel group, and this run has none"));
        assert!(refused(&opts(3), Some((0, 4))).contains("does not fit a data-parallel group of 4"));
        assert!(refused(&opts(1), Some((0, 2))).contains("does not fit"));
        let sharded = FitOpts { sharding: crate::zero::Sharding::Optimizer, ..opts(2) };
        assert!(refused(&sharded, Some((0, 2))).contains("expert parallelism with Optimizer sharding is not run"));
        let probed = FitOpts { probes: Some(Arc::new(crate::probes::ProbeSchedule { every: 1, set: crate::probes::ProbeSet { text: Vec::new(), induction: Vec::new() }, opts: Default::default() })), ..opts(2) };
        assert!(refused(&probed, Some((0, 2))).contains("probe"));
    }

    /// The shape this exists to catch: training loss falling all the way
    /// while held-out loss bottoms out and turns back up.
    ///
    /// The stop must land on the TURN, not on the end of the run, and the
    /// best it reports must be the bottom of the curve rather than the last
    /// thing it saw.
    #[test]
    fn it_stops_where_the_held_out_loss_turned_and_keeps_that_checkpoint() {
        // A real overfitting curve: down to 0.42 at the fourth eval, then up.
        let evals = [3.10f32, 1.40, 0.80, 0.42, 0.55, 0.71, 0.93, 1.20];
        let mut w = EarlyStop::new(2);
        let mut stopped_at = None;
        for (i, e) in evals.iter().enumerate() {
            match w.observe(*e) {
                Watch::Stop => {
                    stopped_at = Some(i);
                    break;
                }
                Watch::Improved | Watch::Wait => {}
            }
        }
        assert_eq!(stopped_at, Some(5), "two evaluations after the turn at index 3, not at the end of the run");
        assert!((w.best() - 0.42).abs() < 1e-6, "the best is the bottom of the curve, got {}", w.best());
    }

    /// A curve that is still improving must never be stopped, however long
    /// it runs. A stopper that fires on a healthy run is worse than none.
    #[test]
    fn a_run_that_keeps_improving_is_never_stopped() {
        let mut w = EarlyStop::new(2);
        for i in 0..50 {
            let eval = 3.0 - i as f32 * 0.05;
            assert_eq!(w.observe(eval), Watch::Improved, "step {i}");
        }
    }

    /// Patience is a budget, not a hair trigger: a single worse evaluation
    /// inside a run that then improves again is noise.
    #[test]
    fn one_bad_evaluation_inside_an_improving_run_does_not_stop_it() {
        let mut w = EarlyStop::new(3);
        assert_eq!(w.observe(1.00), Watch::Improved);
        assert_eq!(w.observe(1.05), Watch::Wait);
        assert_eq!(w.observe(0.90), Watch::Improved, "improving again resets the budget");
        assert_eq!(w.observe(0.95), Watch::Wait);
        assert_eq!(w.observe(0.96), Watch::Wait);
        assert_eq!(w.observe(0.97), Watch::Stop);
    }

    /// Disarmed is disarmed: the default must behave exactly as it did
    /// before this existed.
    #[test]
    fn patience_zero_never_stops_and_never_claims_a_best() {
        let mut w = EarlyStop::new(0);
        assert!(!w.armed());
        for e in [5.0f32, 0.1, 9.9, 0.01] {
            assert_eq!(w.observe(e), Watch::Wait);
        }
        assert_eq!(w.best(), f32::INFINITY, "a disarmed watcher has no opinion about any checkpoint");
    }

    /// A diverged step must not be allowed to claim the checkpoint.
    #[test]
    fn a_nan_evaluation_is_not_an_improvement() {
        let mut w = EarlyStop::new(2);
        assert_eq!(w.observe(0.5), Watch::Improved);
        assert_eq!(w.observe(f32::NAN), Watch::Wait);
        assert!((w.best() - 0.5).abs() < 1e-6, "NaN must not become the best, got {}", w.best());
    }

    #[test]
    fn cosine_lr_warmup_peak_and_floor() {
        let o = FitOpts { lr: 1.0, min_lr: 0.1, warmup: 10, decay_iters: 100, ..Default::default() };
        assert!(cosine_lr(0, &o) < cosine_lr(5, &o)); // ramping up
        assert!((cosine_lr(9, &o) - 1.0).abs() < 0.11); // near peak at end of warmup
        assert!((cosine_lr(200, &o) - 0.1).abs() < 1e-6); // floor after decay
    }

    /// [`LrSchedule`] is the schedule [`cosine_lr`] always computed, named as
    /// its own value so a trainer that is not `fit` can hold one. The two must
    /// stay the SAME numbers, bit for bit, at every step - that equality is
    /// what makes this a hoist rather than a second schedule.
    #[test]
    fn the_named_schedule_is_the_one_cosine_lr_computes() {
        let o = FitOpts { lr: 3e-4, min_lr: 3e-5, warmup: 17, decay_iters: 250, ..Default::default() };
        let s = LrSchedule::from(&o);
        for it in 0..400 {
            assert_eq!(s.at(it), cosine_lr(it, &o), "step {it}");
        }
    }

    /// The three properties a caller picks this schedule FOR, stated as
    /// numbers rather than left to the shape of the curve: the ramp starts
    /// below peak and reaches it, the decay is monotone down, and it lands
    /// exactly on the floor - the last being the one that matters for a
    /// short run, where "cosine" that never actually arrives is just a
    /// slightly smaller constant rate.
    #[test]
    fn warmup_ramps_decay_is_monotone_and_the_floor_is_reached() {
        let s = LrSchedule { peak: 1e-4, floor: 1e-5, warmup: 10, hold: 0, decay_iters: 200 };
        assert!(s.at(0) < s.peak, "a warmup must start below peak");
        assert!((s.at(9) - s.peak).abs() < 1e-6 * s.peak, "the ramp must reach peak at the end of warmup");
        for it in 10..200 {
            assert!(s.at(it) >= s.at(it + 1), "decay must be monotone at step {it}");
        }
        assert!((s.at(199) - s.floor).abs() < 2e-7, "the last trained step must be at the floor");
        assert_eq!(s.at(500), s.floor, "past the horizon the floor holds");

        // A run that asked for no schedule gets exactly the rate it asked for,
        // at every step - the previous behaviour, expressible.
        let c = LrSchedule::constant(1e-4);
        assert!((0..500).all(|it| c.at(it) == 1e-4));
    }

    /// `hold` is the constant-then-cooldown shape (arXiv:2405.18392): the rate for every step before the cooldown is the
    /// peak and does NOT depend on the step budget, which is the property that
    /// makes a run safe to extend. Only the tail is a function of the total.
    #[test]
    fn a_held_peak_is_budget_independent_until_the_cooldown_starts() {
        let short = LrSchedule { peak: 1e-4, floor: 1e-5, warmup: 0, hold: 160, decay_iters: 200 };
        let long = LrSchedule { peak: 1e-4, floor: 1e-5, warmup: 0, hold: 1600, decay_iters: 2000 };
        assert_eq!(short.decay_start(), 160);
        for step in 0..160 {
            assert_eq!(short.at(step), 1e-4, "the held phase is the peak rate at step {step}");
            assert_eq!(long.at(step), short.at(step), "the held phase does not know the budget");
        }
        // The cosine's own first sample is the peak, so the rate leaves it on
        // the step after the hold ends - not on it.
        assert!((short.at(160) - 1e-4).abs() < 1e-6 * 1e-4);
        assert!(short.at(161) < short.at(160), "the cooldown starts where the hold ends");
        for step in 160..199 {
            assert!(short.at(step) >= short.at(step + 1), "the cooldown must be monotone at {step}");
        }
        assert!(short.at(199) < short.floor + 0.01 * (short.peak - short.floor));
    }

    /// A model whose only parameter records which step produced it, and
    /// which remembers every save it was asked to make. Its forward is the
    /// mean of the batch's supervised targets, so an evaluation's arithmetic
    /// can be checked; its moments are the step count, so a resume can be.
    struct Recorder {
        w: std::cell::RefCell<Vec<f32>>,
        moments: std::cell::RefCell<(Vec<f32>, Vec<f32>)>,
        targets: std::cell::RefCell<Vec<u32>>,
        saves: std::rc::Rc<std::cell::RefCell<Vec<Vec<f32>>>>,
        /// The AdamW hyperparameters of every step, in order.
        adams: std::rc::Rc<std::cell::RefCell<Vec<optim::Adam>>>,
        /// The learning rate of every step, in order.
        lrs: std::rc::Rc<std::cell::RefCell<Vec<f32>>>,
        /// The AdamW step index `t` of every applied step, in order.
        indices: std::rc::Rc<std::cell::RefCell<Vec<u32>>>,
        /// The loss denominator named for each batch, in order.
        denominators: std::rc::Rc<std::cell::RefCell<Vec<f32>>>,
        /// The first supervised target of each batch run forward, in order:
        /// which example it was, when each example's targets are its own.
        drawn: std::rc::Rc<std::cell::RefCell<Vec<u32>>>,
        /// The split and examples named by each batch that named its examples, in order.
        named: std::rc::Rc<std::cell::RefCell<Vec<NamedBatch>>>,
        /// What `read_grad` reports for its one weight, and the norm the last update measured.
        grad: std::rc::Rc<std::cell::Cell<f32>>,
        norm: std::rc::Rc<std::cell::Cell<Option<f32>>>,
        /// Whether it declares it reads packed rows, and the targets and segment ids of every packed batch set.
        reads_packed: std::cell::Cell<bool>,
        packed: std::rc::Rc<std::cell::RefCell<Vec<PackedRecord>>>,
    }

    /// A batch that named its examples: the split and the example in each row.
    type NamedBatch = (Split, Vec<Option<usize>>);

    /// A packed batch's targets and segment ids.
    type PackedRecord = (Vec<u32>, Vec<u32>);

    #[derive(Clone)]
    struct RecorderCfg;
    impl ModelConfig for RecorderCfg {
        fn param_list(&self) -> Vec<(String, usize)> {
            vec![("w".into(), 1)]
        }
        fn to_json(&self) -> serde_json::Value {
            serde_json::json!({})
        }
        fn from_json(_v: &serde_json::Value) -> Self {
            RecorderCfg
        }
        fn vocab(&self) -> u32 {
            0
        }
        fn block_size(&self) -> u32 {
            0
        }
        fn finalize_for_dataset(self, _v: u32, _b: u32) -> Self {
            self
        }
    }

    impl Model for Recorder {
        type Config = RecorderCfg;
        fn new(_cfg: RecorderCfg, _b: u32, _t: u32, _init: &HashMap<String, Vec<f32>>) -> Self {
            Recorder { w: std::cell::RefCell::new(vec![0.0]), moments: std::cell::RefCell::new((vec![0.0], vec![0.0])), targets: Default::default(), saves: Default::default(), adams: Default::default(), denominators: Default::default(), drawn: Default::default(), named: Default::default(), lrs: Default::default(), indices: Default::default(), grad: Default::default(), norm: Default::default(), reads_packed: Default::default(), packed: Default::default() }
        }
        fn init_weights(_cfg: &RecorderCfg, _seed: u64) -> HashMap<String, Vec<f32>> {
            HashMap::new()
        }
        fn config(&self) -> &RecorderCfg {
            &RecorderCfg
        }
        fn set_batch(&self, b: Batch) {
            match b {
                Batch::Lm { targets, .. } => *self.targets.borrow_mut() = targets.to_vec(),
                Batch::LmExamples { split, targets, examples, .. } => {
                    *self.targets.borrow_mut() = targets.to_vec();
                    self.named.borrow_mut().push((split, examples.to_vec()));
                }
                Batch::LmPacked { targets, segments, .. } => {
                    assert!(self.reads_packed.get(), "the recorder was sent packed rows it does not read");
                    *self.targets.borrow_mut() = targets.to_vec();
                    self.packed.borrow_mut().push((targets.to_vec(), segments.to_vec()));
                }
                _ => {}
            }
        }
        fn reads_packed_rows(&self) -> bool {
            self.reads_packed.get()
        }
        /// Each pass leaves out one head row per supervised target, so the step's sum is observable.
        fn eliminated_work(&self) -> Option<crate::EliminatedWork> {
            let rows = self.targets.borrow().iter().filter(|&&t| t != IGNORE).count() as u64;
            Some(crate::EliminatedWork { head_rows: rows, forward_flops: 2 * rows, backward_flops: 4 * rows })
        }
        fn token_objectives(&self) -> Option<&dyn TokenObjectives> {
            Some(self)
        }
        fn forward(&self) -> f32 {
            let targets = self.targets.borrow();
            self.drawn.borrow_mut().extend(targets.iter().find(|&&t| t != IGNORE));
            let supervised: Vec<f32> = targets.iter().filter(|&&t| t != IGNORE).map(|&t| t as f32).collect();
            if supervised.is_empty() {
                0.0
            } else {
                supervised.iter().sum::<f32>() / supervised.len() as f32
            }
        }
        fn backward(&self) {}
        fn zero_grads(&self) {}
        /// The step number IS the weight, so a saved checkpoint says which
        /// step it came from.
        fn adamw_step(&self, t: u32, lr: f32, _wd: f32, adam: optim::Adam, _clip: Option<f32>, _extra: f32) {
            self.lrs.borrow_mut().push(lr);
            self.indices.borrow_mut().push(t);
            *self.w.borrow_mut() = vec![t as f32];
            *self.moments.borrow_mut() = (vec![t as f32], vec![t as f32]);
            self.adams.borrow_mut().push(adam);
        }
        fn poll_wait(&self) {}
        fn optimized_params(&self) -> Option<Vec<String>> {
            Some(vec!["w".into()])
        }
        fn read_moments(&self, _name: &str) -> Option<(Vec<f32>, Vec<f32>)> {
            Some(self.moments.borrow().clone())
        }
        fn write_moments(&self, _name: &str, m: &[f32], v: &[f32]) -> Result<(), String> {
            *self.moments.borrow_mut() = (m.to_vec(), v.to_vec());
            Ok(())
        }
        fn param_names(&self) -> Vec<String> {
            vec!["w".into()]
        }
        fn read_weight(&self, _name: &str) -> Vec<f32> {
            self.w.borrow().clone()
        }
        fn write_weight(&self, _name: &str, data: &[f32]) {
            *self.w.borrow_mut() = data.to_vec();
        }
        fn read_grad(&self, _name: &str) -> Vec<f32> {
            vec![self.grad.get()]
        }
        fn last_grad_norm(&self) -> Option<f32> {
            self.norm.get()
        }
        fn write_grad(&self, _name: &str, _data: &[f32]) -> Result<(), String> {
            Ok(())
        }
        fn logits_all(&self, _t: &[u32]) -> Option<Vec<f32>> {
            None
        }
        fn save(&self, _path: &str) {
            self.saves.borrow_mut().push(self.w.borrow().clone());
        }
        fn config_json(&self) -> serde_json::Value {
            serde_json::json!({})
        }
    }

    /// Only the loss denominator is observable on [`Recorder`]; the rest of
    /// the capability has nothing to configure on a model with no logits.
    impl TokenObjectives for Recorder {
        fn enable_weighted_loss(&mut self) {}
        fn batch_token_logprobs(&self) -> Vec<f32> {
            Vec::new()
        }
        fn set_loss_weights(&self, _weights: &[f32]) {}
        fn set_loss_denominator(&self, tokens: f32) {
            self.denominators.borrow_mut().push(tokens);
        }
        fn set_logit_scale(&mut self, _scale: f32) {}
    }

    /// An objective that replays a held-out curve: down to its bottom, then up.
    struct Curve {
        evals: Vec<f32>,
        next: std::cell::Cell<usize>,
    }
    impl Objective<Recorder> for Curve {
        fn regime(&self) -> &'static str {
            "curve"
        }
        fn micro_step(&mut self, _m: &Recorder, _r: &mut Rng) -> f32 {
            0.0
        }
        fn eval(&mut self, _m: &Recorder, _r: &mut Rng, _b: u32) -> Option<f32> {
            let i = self.next.get();
            self.next.set(i + 1);
            self.evals.get(i).copied()
        }
    }

    /// An objective that counts its loss probes and its training steps.
    struct Spy {
        probes: std::rc::Rc<std::cell::Cell<u32>>,
        steps: std::rc::Rc<std::cell::Cell<u32>>,
        /// Whether it can read a loss without differentiating it.
        cheap_probe: bool,
    }
    impl Objective<Recorder> for Spy {
        fn regime(&self) -> &'static str {
            "spy"
        }
        fn micro_step(&mut self, _m: &Recorder, _r: &mut Rng) -> f32 {
            self.steps.set(self.steps.get() + 1);
            0.0
        }
        fn loss_probe(&mut self, m: &Recorder, r: &mut Rng) -> f32 {
            if !self.cheap_probe {
                return self.micro_step(m, r);
            }
            self.probes.set(self.probes.get() + 1);
            0.0
        }
    }

    /// An objective that rules on each optimiser step from a script.
    struct Verdicts(std::collections::VecDeque<StepVerdict>);
    impl Objective<Recorder> for Verdicts {
        fn regime(&self) -> &'static str {
            "verdicts"
        }
        /// It draws no data, so there is no stream to split: a group is
        /// accepted and the objective simply computes the same step on every
        /// rank. This is what lets the reduction hook be tested on its own.
        fn shard(&mut self, _rank: usize, _world: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn micro_step(&mut self, _m: &Recorder, _r: &mut Rng) -> f32 {
            0.0
        }
        fn step_verdict(&mut self) -> StepVerdict {
            self.0.pop_front().unwrap_or(StepVerdict::Apply)
        }
    }

    /// An objective that records the applied-update counts the loop reports to it.
    struct Reporting(std::collections::VecDeque<StepVerdict>, std::rc::Rc<std::cell::RefCell<Vec<u32>>>);
    impl Objective<Recorder> for Reporting {
        fn regime(&self) -> &'static str {
            "reporting"
        }
        fn micro_step(&mut self, _m: &Recorder, _r: &mut Rng) -> f32 {
            0.0
        }
        fn step_verdict(&mut self) -> StepVerdict {
            self.0.pop_front().unwrap_or(StepVerdict::Apply)
        }
        fn updates_applied(&mut self, applied: u32) {
            self.1.borrow_mut().push(applied);
        }
    }

    /// The objective is told the loop's applied-update count before the first step and after every step,
    /// including a step its own verdict allowed that the update gate then skipped.
    #[test]
    fn the_objective_is_told_the_applied_update_count_after_every_step() {
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let told = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let nan = (f32::NAN, 0.0);
        let script = Scripted([(1.0, 0.5), nan, (1.0, 0.5)].into());
        struct Both(Scripted, Reporting);
        impl Objective<Recorder> for Both {
            fn regime(&self) -> &'static str {
                "both"
            }
            fn micro_step(&mut self, m: &Recorder, r: &mut Rng) -> f32 {
                self.0.micro_step(m, r)
            }
            fn loss_probe(&mut self, m: &Recorder, r: &mut Rng) -> f32 {
                self.0.loss_probe(m, r)
            }
            fn updates_applied(&mut self, applied: u32) {
                self.1.updates_applied(applied)
            }
        }
        let opts = FitOpts { steps: 3, eval_interval: 0, ..Default::default() };
        fit_controlled(model, Both(script, Reporting(Default::default(), told.clone())), &opts, None, FitControl::default()).expect("fit");
        assert_eq!(*told.borrow(), vec![0, 1, 1, 2], "start, then after each step: the gate-skipped second step adds none");
    }

    /// An objective that draws from no stream and does not override
    /// [`Objective::shard`]: the shape of every rollout-driven regime.
    struct Whole;
    impl Objective<Recorder> for Whole {
        fn regime(&self) -> &'static str {
            "whole"
        }
        fn micro_step(&mut self, _m: &Recorder, _r: &mut Rng) -> f32 {
            0.0
        }
    }

    /// An objective can refuse a step whose gradients hold nothing to learn
    /// from or must not reach the weights: no AdamW step is taken, the run
    /// goes on, and a later step it accepts is taken as usual.
    #[test]
    fn a_step_the_objective_skips_is_never_applied() {
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let lrs = std::rc::Rc::clone(&model.lrs);
        let script = [StepVerdict::Apply, StepVerdict::Skip("empty".into()), StepVerdict::Skip("empty".into()), StepVerdict::Apply];
        let opts = FitOpts { steps: 4, eval_interval: 0, ..Default::default() };
        let (report, _) = fit_controlled(model, Verdicts(script.into()), &opts, None, FitControl::default()).expect("fit");
        assert_eq!(lrs.borrow().len(), 2, "two of the four steps were applied");
        assert_eq!(report.steps_completed, 4, "a loop step counts as completed even when no update was applied");
    }

    /// A fresh run starts from the moments a file holds (a grown model continuing its parent's optimizer state); a
    /// file missing a parameter is refused before any step.
    #[test]
    fn a_fresh_run_starts_from_the_moments_file_it_names() {
        let scratch = brain_testutil::Scratch::file("brain-initial-moments", ".safetensors");
        let file = scratch.path().to_path_buf();
        write_moments_file(&file, &[("w".to_string(), (vec![5.0], vec![6.0]))].into_iter().collect()).unwrap();
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let opts = FitOpts { steps: 1, eval_interval: 0, initial_moments: Some(file.clone()), ..Default::default() };
        let (_, model) = fit_controlled(model, Verdicts([StepVerdict::Skip("hold".into())].into()), &opts, None, FitControl::default()).expect("fit");
        assert_eq!(*model.moments.borrow(), (vec![5.0], vec![6.0]), "no update was applied, so the moments are the file's");
        write_moments_file(&file, &[("other".to_string(), (vec![5.0], vec![6.0]))].into_iter().collect()).unwrap();
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let e = fit_controlled(model, Verdicts([StepVerdict::Apply].into()), &opts, None, FitControl::default()).err().expect("refused").to_string();
        assert!(e.contains("other"), "{e}");
    }

    /// The learning-rate schedule counts applied optimiser updates, the same count AdamW's bias correction uses: a
    /// step the objective skips neither consumes a warmup step nor shortens the decay.
    #[test]
    fn a_skipped_step_does_not_advance_the_learning_rate_schedule() {
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let lrs = std::rc::Rc::clone(&model.lrs);
        let script = [StepVerdict::Skip("empty".into()), StepVerdict::Apply, StepVerdict::Skip("empty".into()), StepVerdict::Apply, StepVerdict::Apply];
        let opts = FitOpts { steps: 5, eval_interval: 0, lr: 1e-3, min_lr: 1e-4, warmup: 3, ..Default::default() };
        fit_controlled(model, Verdicts(script.into()), &opts, None, FitControl::default()).expect("fit");
        let expected: Vec<f32> = (0..3).map(|applied| cosine_lr(applied, &opts)).collect();
        assert_eq!(*lrs.borrow(), expected, "the n-th applied update runs at the schedule's n-th rate");
    }

    /// An objective whose micro-steps report a scripted `(loss, gradient)`.
    struct Scripted(std::collections::VecDeque<(f32, f32)>);
    impl Objective<Recorder> for Scripted {
        fn regime(&self) -> &'static str {
            "scripted"
        }
        fn micro_step(&mut self, m: &Recorder, _r: &mut Rng) -> f32 {
            let (loss, grad) = self.0.pop_front().unwrap_or((0.0, 0.0));
            m.grad.set(grad);
            loss
        }
        /// The script belongs to the training steps, not to the initial estimate.
        fn loss_probe(&mut self, _m: &Recorder, _r: &mut Rng) -> f32 {
            0.0
        }
    }

    fn scripted_run(script: &[(f32, f32)], strict: bool) -> (std::io::Result<FitReport>, Vec<u32>) {
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let indices = std::rc::Rc::clone(&model.indices);
        let opts = FitOpts { steps: script.len() as u32, eval_interval: 0, strict_updates: strict, ..Default::default() };
        let report = fit_controlled(model, Scripted(script.iter().copied().collect()), &opts, None, FitControl::default()).map(|(r, _)| r);
        let applied = indices.borrow().clone();
        (report, applied)
    }

    /// A non-finite loss or gradient never reaches the optimiser, whatever the objective: the
    /// step is skipped, the applied-step index does not advance, and the run goes on.
    #[test]
    fn a_non_finite_loss_or_gradient_is_never_applied() {
        for bad in [(f32::NAN, 0.0), (f32::INFINITY, 0.0), (1.0, f32::NAN), (1.0, f32::NEG_INFINITY)] {
            let (report, applied) = scripted_run(&[(1.0, 0.5), bad, (1.0, 0.5)], false);
            let report = report.expect("one bad step does not stop the run");
            assert_eq!(applied, vec![1, 2], "{bad:?}: the bad step must not reach AdamW or advance its index");
            assert_eq!((report.steps_completed, report.applied_steps), (3, 2), "{bad:?}");
            let ledger = &report.ledger;
            assert_eq!((ledger.attempted, ledger.applied, ledger.skipped_nonfinite, ledger.declined(), ledger.counted_from), (3, 2, 1, 0, 0), "{bad:?}: the run reports the skipped step");
        }
    }

    #[test]
    fn consecutive_non_finite_steps_abort_the_run_with_a_typed_error() {
        let nan = (f32::NAN, 0.0);
        let (result, applied) = scripted_run(&[(1.0, 0.0), nan, nan, nan, (1.0, 0.0)], false);
        let error = result.expect_err("three in a row abort");
        assert_eq!(error.get_ref().and_then(|e| e.downcast_ref::<crate::stepgate::NonFiniteSteps>()), Some(&crate::stepgate::NonFiniteSteps { consecutive: 3 }));
        assert_eq!(applied, vec![1]);
        // A good step in between resets the count.
        let (result, applied) = scripted_run(&[nan, nan, (1.0, 0.0), nan, nan, (1.0, 0.0)], false);
        result.expect("the count restarts after an applied step");
        assert_eq!(applied, vec![1, 2]);
    }

    #[test]
    fn strict_mode_aborts_on_the_first_non_finite_step() {
        let (result, applied) = scripted_run(&[(1.0, 0.0), (1.0, f32::NAN), (1.0, 0.0)], true);
        assert!(result.is_err());
        assert_eq!(applied, vec![1], "the failing step is not applied");
    }

    /// The research options of a run (head skipping, loop forcing) are part of a saved state's fingerprint only when
    /// set, so a default run's state resumes as it always did; a model that cannot honour one is refused by name
    /// before the first step, never trained without it.
    #[test]
    fn research_options_are_in_the_fingerprint_only_when_set() {
        let plain = schedule_fingerprint(&FitOpts::default());
        assert!(plain.get("head_skipping").is_none() && plain.get("loop_passes").is_none(), "{plain}");
        assert_eq!(schedule_fingerprint(&FitOpts { head_skipping: true, ..Default::default() })["head_skipping"], true);
        assert_eq!(schedule_fingerprint(&FitOpts { loop_passes: Some(2), ..Default::default() })["loop_passes"], 2);
        for (opts, needle) in [(FitOpts { steps: 1, eval_interval: 0, head_skipping: true, ..Default::default() }, "head skipping"), (FitOpts { steps: 1, eval_interval: 0, loop_passes: Some(2), ..Default::default() }, "has no loops to force")] {
            let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
            let error = fit_controlled(model, Scripted(Default::default()), &opts, None, FitControl::default()).err().expect("refused");
            assert!(error.to_string().contains(needle), "{needle}: {error}");
        }
    }

    /// A model whose gradients cannot be scanned before the update is checked after it: a
    /// non-finite clip norm means the update already happened, so the run stops.
    #[test]
    fn a_non_finite_gradient_norm_after_an_update_stops_the_run() {
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        model.norm.set(Some(f32::INFINITY));
        let opts = FitOpts { steps: 2, eval_interval: 0, ..Default::default() };
        let error = fit_controlled(model, Scripted(Default::default()), &opts, None, FitControl::default()).err().expect("stops");
        assert!(error.to_string().contains("gradient norm"), "{error}");
    }

    /// AdamW's bias correction depends on how many updates the moments have
    /// absorbed, not on how many steps were attempted: a skipped step must not
    /// advance the index, and a resume must continue the applied count.
    #[test]
    fn adamw_index_counts_applied_steps_only() {
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let indices = std::rc::Rc::clone(&model.indices);
        let script = [StepVerdict::Apply, StepVerdict::Skip("empty".into()), StepVerdict::Apply, StepVerdict::Apply];
        let opts = FitOpts { steps: 4, eval_interval: 0, ..Default::default() };
        fit_controlled(model, Verdicts(script.into()), &opts, None, FitControl::default()).expect("fit");
        assert_eq!(*indices.borrow(), vec![1, 2, 3]);
    }

    /// A distributed step reduces the gradients across the group before the
    /// model's own optimiser runs; over one rank that reduction is the
    /// identity, so the run is unchanged.
    #[test]
    fn a_one_rank_gradient_sync_leaves_the_step_unchanged() {
        let opts = FitOpts { steps: 3, eval_interval: 0, ..Default::default() };
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let indices = std::rc::Rc::clone(&model.indices);
        let coll = crate::HostCollective::new(1);
        let sync = GradSync { collective: &*coll, rank: 0, checkpoint: None, observer: None };
        fit_controlled_sync(model, Verdicts(Default::default()), &opts, None, FitControl::default(), Some(sync)).expect("fit");
        assert_eq!(*indices.borrow(), vec![1, 2, 3]);
    }

    /// The ranks of a world draw disjoint shards of one deterministic record
    /// stream, and interleaved the shards are exactly the stream an unsharded
    /// run draws: rank `r` trains on record `n` when `n % world == r`, so
    /// averaging the ranks' gradients is data parallelism rather than the same
    /// record computed twice.
    #[test]
    fn the_ranks_draw_disjoint_shards_that_union_to_the_unsharded_stream() {
        const EXAMPLES: usize = 8;
        const WORLD: usize = 2;
        let drawn = |obj: &mut CausalLm, batches: u32| {
            Objective::<Recorder>::begin(obj, 11, 0); // seed: a fixed order makes two ranks' streams comparable
            let model = Recorder::new(RecorderCfg, 1, 4, &HashMap::new());
            let mut rng = Rng::new(1); // seed: the shard is a property of the stream, not of the generator
            Objective::<Recorder>::micro_steps(obj, &model, &mut rng, batches);
            let seen: Vec<u32> = model.drawn.borrow().clone();
            seen
        };
        let whole = drawn(&mut examples_objective(&[4; EXAMPLES], 4), EXAMPLES as u32);
        assert_eq!(whole.len(), EXAMPLES);

        let mut shards = Vec::new();
        for rank in 0..WORLD {
            let mut obj = examples_objective(&[4; EXAMPLES], 4);
            Objective::<Recorder>::shard(&mut obj, rank, WORLD).expect("an example stream shards");
            let seen = drawn(&mut obj, (EXAMPLES / WORLD) as u32);
            let expected: Vec<u32> = whole.iter().skip(rank).step_by(WORLD).copied().collect();
            assert_eq!(seen, expected, "rank {rank} must take every {WORLD}th record from record {rank}");
            shards.push(seen);
        }
        let mut interleaved = Vec::with_capacity(EXAMPLES);
        for i in 0..EXAMPLES / WORLD {
            for shard in &shards {
                interleaved.push(shard[i]);
            }
        }
        assert_eq!(interleaved, whole, "the union of the shards must be the whole stream");
        let mut every: Vec<u32> = shards.iter().flatten().copied().collect();
        every.sort_unstable();
        every.dedup();
        assert_eq!(every.len(), EXAMPLES, "the shards must not overlap");
    }

    /// A shard of one is the whole stream: a run through the sharded path
    /// draws exactly the batches, in exactly the order, of an unsharded run.
    #[test]
    fn a_shard_of_one_trains_exactly_like_an_unsharded_run() {
        let opts = FitOpts { steps: 4, eval_interval: 0, ..Default::default() };
        let plain = Recorder::new(RecorderCfg, 1, 4, &HashMap::new());
        let plain_drawn = std::rc::Rc::clone(&plain.drawn);
        fit_controlled(plain, examples_objective(&[4; 6], 4), &opts, None, FitControl::default()).expect("fit");

        let sharded = Recorder::new(RecorderCfg, 1, 4, &HashMap::new());
        let sharded_drawn = std::rc::Rc::clone(&sharded.drawn);
        let coll = crate::HostCollective::new(1);
        let sync = GradSync { collective: &*coll, rank: 0, checkpoint: None, observer: None };
        fit_controlled_sharded(sharded, examples_objective(&[4; 6], 4), &opts, None, FitControl::default(), Some(sync), Some((0, 1))).expect("fit");
        assert_eq!(*sharded_drawn.borrow(), *plain_drawn.borrow(), "a one-rank shard must draw the whole stream");
    }

    /// A row holds several records: rank `r` of `world` still trains on the
    /// records whose stream index leaves remainder `r`, not on whole rows. The
    /// union of the ranks' records is the unsharded stream, and each rank's
    /// sequence is that stream every `world`th record.
    #[test]
    fn records_shard_by_residue_even_when_a_row_holds_several() {
        const EXAMPLES: usize = 8;
        const WORLD: usize = 2;
        const BATCH: usize = 2;
        const BLOCK: usize = 4;
        // Each example's supervised targets are its own id (10 + i), so a row's
        // first supervised target names the record it holds.
        let rows = |model: &Recorder| -> Vec<u32> {
            let targets = model.targets.borrow();
            (0..BATCH)
                .map(|b| targets[b * BLOCK..(b + 1) * BLOCK].iter().copied().find(|&t| t != IGNORE).expect("a supervised target names the record"))
                .collect()
        };
        // Every run replays one generator seed so sharded and whole runs are comparable.
        let rng_seed = data::rng::random_seed();
        let run = |obj: &mut CausalLm, steps: u32| {
            Objective::<Recorder>::begin(obj, 21, 0);
            let model = Recorder::new(RecorderCfg, BATCH as u32, BLOCK as u32, &HashMap::new());
            let mut rng = Rng::new(rng_seed);
            let mut seen = Vec::new();
            for _ in 0..steps {
                Objective::<Recorder>::micro_step(obj, &model, &mut rng);
                seen.extend(rows(&model));
            }
            seen
        };
        let whole = run(&mut examples_objective_batched(&[BLOCK; EXAMPLES], BLOCK, BATCH), (EXAMPLES / BATCH) as u32);
        assert_eq!(whole.len(), EXAMPLES);

        let mut union = Vec::new();
        for rank in 0..WORLD {
            let mut obj = examples_objective_batched(&[BLOCK; EXAMPLES], BLOCK, BATCH);
            Objective::<Recorder>::shard(&mut obj, rank, WORLD).expect("an example stream shards by record");
            // Every step consumes BATCH * WORLD records and keeps BATCH.
            let seen = run(&mut obj, (EXAMPLES / (BATCH * WORLD)) as u32);
            let expected: Vec<u32> = whole.iter().skip(rank).step_by(WORLD).copied().collect();
            assert_eq!(seen, expected, "rank {rank} must train on records {rank}, {}, ...", rank + WORLD);
            union.extend(seen);
        }
        let mut sorted = union.clone();
        sorted.sort_unstable();
        let mut all = whole.clone();
        all.sort_unstable();
        assert_eq!(sorted, all, "the shards are disjoint and their union is the whole stream");

        // A world of one is the unsharded run, at record granularity too.
        let mut solo = examples_objective_batched(&[BLOCK; EXAMPLES], BLOCK, BATCH);
        Objective::<Recorder>::shard(&mut solo, 0, 1).expect("a one-rank shard");
        assert_eq!(run(&mut solo, (EXAMPLES / BATCH) as u32), whole, "a one-rank shard draws the whole stream in order");
    }

    /// A `FitControl` naming a gradient group is a distributed request the
    /// shared loop honors: it shards the record stream by the group's rank and
    /// reduces each step, instead of silently running one process. A one-rank
    /// group is the identity, so the run draws exactly the unsharded stream.
    #[test]
    fn a_fit_control_with_a_group_shards_the_record_stream() {
        let opts = FitOpts { steps: 2, eval_interval: 0, ..Default::default() };
        let plain = Recorder::new(RecorderCfg, 2, 4, &HashMap::new());
        let plain_drawn = std::rc::Rc::clone(&plain.drawn);
        fit_controlled(plain, examples_objective_batched(&[4; 6], 4, 2), &opts, None, FitControl::default()).expect("fit");

        let coll = crate::HostCollective::new(1);
        let control = FitControl { publish: None, grad_sync: Some(GradSync { collective: &*coll, rank: 0, checkpoint: None, observer: None }), ..Default::default() };
        let sharded = Recorder::new(RecorderCfg, 2, 4, &HashMap::new());
        let sharded_drawn = std::rc::Rc::clone(&sharded.drawn);
        fit_controlled(sharded, examples_objective_batched(&[4; 6], 4, 2), &opts, None, control).expect("fit");
        assert!(!plain_drawn.borrow().is_empty());
        assert_eq!(*sharded_drawn.borrow(), *plain_drawn.borrow(), "a one-rank group must draw exactly the unsharded stream");
    }

    /// An objective whose held-out curve is scripted, counting its
    /// evaluations so a test can see which rank actually ran them.
    struct EvalCurve {
        evals: Vec<f32>,
        next: usize,
        evals_run: Arc<AtomicUsize>,
    }
    impl Objective<Recorder> for EvalCurve {
        fn regime(&self) -> &'static str {
            "eval-curve"
        }
        /// There is no batch stream to split here; the test is about the
        /// evaluation, so every rank may be given the same shard.
        fn shard(&mut self, _rank: usize, _world: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn micro_step(&mut self, _m: &Recorder, _r: &mut Rng) -> f32 {
            0.0
        }
        fn eval(&mut self, _m: &Recorder, _r: &mut Rng, _b: u32) -> Option<f32> {
            self.evals_run.fetch_add(1, Ordering::SeqCst);
            let i = self.next;
            self.next += 1;
            self.evals.get(i).copied()
        }
    }

    /// Every step of a short run is a due evaluation, so the curve below
    /// bottoms out and the patience runs out inside the budget.
    fn eval_options() -> FitOpts {
        FitOpts { steps: 4, eval_interval: 1, eval_batches: 1, patience: 2, ..Default::default() }
    }

    /// `report` with its ledger's wall-clock seconds cleared and its scope set to `scope`: what two runs that trained
    /// the same steps agree on whatever time each took and however many ranks counted. The ledger's counts (steps
    /// attempted, applied and skipped, tokens) stay in and are compared.
    fn deterministic(report: &FitReport, scope: crate::runctl::LedgerScope) -> FitReport {
        let mut r = report.clone();
        r.ledger.seconds = 0.0;
        r.ledger.scope = scope;
        r
    }

    /// One [`EvalCurve`] run per rank over a real two-rank [`crate::HostCollective`],
    /// returning each rank's report and how many evaluations it ran itself.
    fn two_rank_run(evals: Vec<f32>) -> (Vec<FitReport>, Vec<usize>) {
        let coll = crate::HostCollective::new(2);
        let counts: Vec<Arc<AtomicUsize>> = (0..2).map(|_| Arc::new(AtomicUsize::new(0))).collect();
        let reports = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|rank| {
                    let coll = Arc::clone(&coll);
                    let count = Arc::clone(&counts[rank]);
                    let evals = evals.clone();
                    scope.spawn(move || {
                        let opts = eval_options();
                        let obj = EvalCurve { evals, next: 0, evals_run: count };
                        let sync = GradSync { collective: &*coll, rank, checkpoint: None, observer: None };
                        fit_controlled_sharded(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), obj, &opts, None, FitControl::default(), Some(sync), Some((rank, 2)))
                            .expect("fit")
                            .0
                    })
                })
                .collect();
            handles.into_iter().map(|handle| handle.join().expect("a rank's thread")).collect::<Vec<FitReport>>()
        });
        let counts = counts.iter().map(|c| c.load(Ordering::SeqCst)).collect();
        (reports, counts)
    }

    /// Replicas hold identical weights, so a held-out evaluation repeated on
    /// every rank measures the same number twice. Rank 0 scores it and
    /// broadcasts the scalar; every rank then selects, stops and reports the
    /// same thing.
    #[test]
    fn only_rank_zero_evaluates_and_every_rank_selects_the_same() {
        let (reports, evals_run) = two_rank_run(vec![1.0, 0.8, 0.9, 1.0]);
        assert_eq!(evals_run, vec![4, 0], "rank 0 runs every due evaluation; a replica must not repeat it");
        assert!(reports.iter().all(|r| r.ledger.scope == crate::runctl::LedgerScope::Rank), "each rank counts its own ledger");
        assert_eq!(deterministic(&reports[0], crate::runctl::LedgerScope::Rank), deterministic(&reports[1], crate::runctl::LedgerScope::Rank), "the broadcast must leave every rank with the same selection and score");
        assert!(reports[0].stopped_early && reports[0].steps_completed == 4, "{:?}", reports[0]);
        assert_eq!(reports[1].kept_best, Some(KeptBest { step: 2, eval_loss: 0.8 }));
    }

    /// A due step the objective has no evaluation for must still be agreed:
    /// the root broadcasts "none" rather than skipping the collective its
    /// peers wait on.
    #[test]
    fn every_rank_agrees_when_the_objective_reports_no_evaluation() {
        let (reports, evals_run) = two_rank_run(Vec::new());
        assert_eq!(evals_run, vec![4, 0], "the root still asks its objective at every due step");
        assert_eq!(deterministic(&reports[0], crate::runctl::LedgerScope::Rank), deterministic(&reports[1], crate::runctl::LedgerScope::Rank));
        assert!(reports[0].evaluations.is_empty(), "no evaluation was reported, so none is recorded");
        assert_eq!(reports[0].steps_completed, 4);
    }

    /// Without a group the loop evaluates on the one process at every due
    /// step, exactly as before the distributed path existed.
    #[test]
    fn a_single_process_run_still_evaluates_every_due_step() {
        let count = Arc::new(AtomicUsize::new(0));
        let obj = EvalCurve { evals: vec![1.0, 0.8, 0.9, 1.0], next: 0, evals_run: Arc::clone(&count) };
        let (report, _) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), obj, &eval_options(), None, FitControl::default()).expect("fit");
        assert_eq!(count.load(Ordering::SeqCst), 4, "a single process keeps evaluating every due step");
        let (distributed, _) = two_rank_run(vec![1.0, 0.8, 0.9, 1.0]);
        assert_eq!((report.ledger.scope, distributed[0].ledger.scope), (crate::runctl::LedgerScope::Run, crate::runctl::LedgerScope::Rank), "one process counts the run, a rank its share");
        let scope = crate::runctl::LedgerScope::Run;
        assert_eq!(deterministic(&report, scope), deterministic(&distributed[0], scope), "the single-process run must be unchanged by the distributed path");
    }

    /// A requested group cannot be reduced to a single-process run: an
    /// objective that does not implement `Objective::shard` fails with its own
    /// reason instead of training every rank on the whole stream.
    #[test]
    fn a_group_over_an_objective_that_cannot_shard_is_refused_by_name() {
        let opts = FitOpts { steps: 1, eval_interval: 0, ..Default::default() };
        let coll = crate::HostCollective::new(1);
        let control = FitControl { publish: None, grad_sync: Some(GradSync { collective: &*coll, rank: 0, checkpoint: None, observer: None }), ..Default::default() };
        let err = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Whole, &opts, None, control)
            .err()
            .expect("an objective with no shard must refuse");
        assert!(err.to_string().contains("cannot split its batch stream"), "{err}");
    }

    /// The applied count is part of the exact-resume state: a run stopped
    /// after a skipped step continues the index where it left off.
    #[test]
    fn a_resume_continues_the_applied_step_index() {
        let dir = tmp("applied-index");
        let state = dir.join("train.state");
        let identity = serde_json::json!({"run": 1});
        let opts = FitOpts { steps: 4, eval_interval: 0, ..Default::default() };
        let mut stop_at_two = |s: &StepReport| s.step < 2;
        let control = FitControl { on_step: Some(&mut stop_at_two), state: Some(&state), state_every: 0, identity: identity.clone(), snapshots: None, publish: None, grad_sync: None, reshard: None };
        let script = [StepVerdict::Skip("empty".into()), StepVerdict::Apply];
        fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Verdicts(script.into()), &opts, None, control).expect("fit");

        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let indices = std::rc::Rc::clone(&model.indices);
        let control = FitControl { on_step: None, state: Some(&state), state_every: 0, identity, snapshots: None, publish: None, grad_sync: None, reshard: None };
        fit_controlled(model, Verdicts(Default::default()), &opts, None, control).expect("fit");
        assert_eq!(*indices.borrow(), vec![2, 3]);
    }

    fn sgd(momentum: f32) -> crate::optimizer::OptimizerSpec {
        crate::optimizer::OptimizerSpec::uniform(crate::optimizer::RuleChoice::Element(optim::rule::Rule::SgdMomentum { momentum, wd: 0.0, nesterov: false }))
    }

    fn constant_schedule() -> Option<crate::schedule::Schedule> {
        Some(crate::schedule::Schedule { unit: crate::schedule::Unit::Steps, lr: crate::schedule::Curve::Constant {}, weight_decay: None })
    }

    /// A selected rule trains every tensor through the host optimizer and never through the model's AdamW step: SGD
    /// with momentum over a constant gradient follows its recurrence exactly.
    #[test]
    fn a_selected_rule_trains_on_the_host_and_never_reaches_adamw() {
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let indices = std::rc::Rc::clone(&model.indices);
        let opts = FitOpts { steps: 3, eval_interval: 0, lr: 0.1, grad_clip: 0.0, optimizer: Some(sgd(0.5)), schedule: constant_schedule(), ..Default::default() };
        let (report, model) = fit_controlled(model, Scripted([(1.0, 0.5); 3].into_iter().collect()), &opts, None, FitControl::default()).expect("fit");
        assert!(indices.borrow().is_empty(), "the model's AdamW step was called: {:?}", indices.borrow());
        assert_eq!(report.applied_steps, 3);
        // m1 = g, m_t = 0.5 m + g; w -= 0.1 m.
        let (mut w, mut m) = (0.0f32, 0.0f32);
        for t in 1..=3 {
            m = if t == 1 { 0.5 } else { 0.5 * m + 0.5 };
            w -= 0.1 * m;
        }
        assert_eq!(model.read_weight("w"), vec![w]);
    }

    /// The host optimizer's state is part of the exact-resume state: a run stopped after two steps and resumed ends
    /// with the uninterrupted run's weights, and a resume under another optimizer is refused.
    #[test]
    fn a_host_optimizer_run_resumes_exactly_and_only_under_its_own_rule() {
        let script: Vec<(f32, f32)> = vec![(1.0, 0.5), (1.0, -0.25), (1.0, 0.75), (1.0, 0.125)];
        let lion = crate::optimizer::OptimizerSpec::uniform(crate::optimizer::RuleChoice::Element(optim::rule::Rule::Lion { beta1: 0.9, beta2: 0.99, wd: 0.01 }));
        let opts = FitOpts { steps: 4, eval_interval: 0, lr: 0.05, grad_clip: 0.0, optimizer: Some(lion), ..Default::default() };
        let (_, straight) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Scripted(script.iter().copied().collect()), &opts, None, FitControl::default()).expect("fit");

        let dir = tmp("host-optimizer-resume");
        let state = dir.join("train.state");
        let identity = serde_json::json!({"run": 1});
        let mut stop_at_two = |s: &StepReport| s.step < 2;
        let control = FitControl { on_step: Some(&mut stop_at_two), state: Some(&state), identity: identity.clone(), ..Default::default() };
        fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Scripted(script.iter().copied().collect()), &opts, None, control).expect("fit");
        let other = FitOpts { optimizer: Some(sgd(0.9)), ..opts.clone() };
        let control = FitControl { state: Some(&state), identity: identity.clone(), ..Default::default() };
        let refused = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Scripted(script[2..].iter().copied().collect()), &other, None, control).err().expect("another rule must not continue the state");
        assert!(refused.to_string().contains("optimizer"), "{refused}");
        let control = FitControl { state: Some(&state), identity, ..Default::default() };
        let (_, resumed) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Scripted(script[2..].iter().copied().collect()), &opts, None, control).expect("resume");
        assert_eq!(resumed.read_weight("w"), straight.read_weight("w"));
    }

    /// A rule this run cannot execute is refused by name before any step, never replaced: a matrix rule on a model
    /// that declares no roles, and the host optimizer under a non-default training precision.
    #[test]
    fn a_rule_the_run_cannot_execute_is_refused_by_name() {
        let muon = crate::optimizer::OptimizerSpec::uniform(crate::optimizer::RuleChoice::Matrix(crate::matopt::MatrixRule::Muon(crate::matopt::muon::Muon::reference(0.0))));
        let opts = FitOpts { steps: 1, eval_interval: 0, optimizer: Some(muon), ..Default::default() };
        let err = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Whole, &opts, None, FitControl::default()).err().expect("refused");
        assert!(err.to_string().contains("muon/1") && err.to_string().contains("declares no parameter roles"), "{err}");
    }

    /// A schedule replaces the default curve on the model's own AdamW path too, indexed by applied updates or by the
    /// tokens they were drawn over.
    #[test]
    fn a_schedule_sets_every_applied_update_rate_by_steps_or_tokens() {
        for unit in [crate::schedule::Unit::Steps, crate::schedule::Unit::Tokens] {
            let schedule = crate::schedule::Schedule { unit, lr: crate::schedule::Curve::Wsd { warmup: 1, stable: 1, decay: 2, final_factor: 0.0, decay_shape: crate::schedule::DecayShape::Linear }, weight_decay: None };
            let (batch_size, block_size) = (2u32, 3u32);
            let per_update = u64::from(batch_size * block_size);
            let scale = if unit == crate::schedule::Unit::Tokens { per_update } else { 1 };
            let schedule = match schedule.lr {
                crate::schedule::Curve::Wsd { warmup, stable, decay, final_factor, decay_shape } => crate::schedule::Schedule { lr: crate::schedule::Curve::Wsd { warmup: warmup * scale, stable: stable * scale, decay: decay * scale, final_factor, decay_shape }, ..schedule },
                _ => unreachable!(),
            };
            let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
            let lrs = std::rc::Rc::clone(&model.lrs);
            let script = [StepVerdict::Apply, StepVerdict::Skip("empty".into()), StepVerdict::Apply, StepVerdict::Apply, StepVerdict::Apply];
            let opts = FitOpts { steps: 5, batch_size, block_size, eval_interval: 0, lr: 1e-3, schedule: Some(schedule.clone()), ..Default::default() };
            fit_controlled(model, Verdicts(script.into()), &opts, None, FitControl::default()).expect("fit");
            let expected: Vec<f32> = (0..4).map(|applied| schedule.lr(1e-3, schedule.position(applied, per_update))).collect();
            assert_eq!(*lrs.borrow(), expected, "{unit:?}");
            // Ramp, stable, then halfway down the decay; a token ramp is still climbing at the first update.
            assert_eq!(expected[1..], [1e-3, 1e-3, 5e-4], "{unit:?}");
            assert_eq!(expected[0] == 1e-3, unit == crate::schedule::Unit::Steps, "{unit:?}");
        }
    }

    /// Diagnostics are measured on every N-th applied update and reported with that step, never on others.
    #[test]
    fn optimizer_diagnostics_arrive_every_nth_update() {
        let mut spec = sgd(0.9);
        spec.diagnostics_every = 2;
        let opts = FitOpts { steps: 4, eval_interval: 0, lr: 0.1, grad_clip: 1.0, optimizer: Some(spec), ..Default::default() };
        let mut seen: Vec<(u32, Option<crate::optimizer::OptimizerDiagnostics>)> = Vec::new();
        let mut record = |s: &StepReport| {
            seen.push((s.step, s.optimizer.clone()));
            true
        };
        let control = FitControl { on_step: Some(&mut record), ..Default::default() };
        fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Scripted([(1.0, 0.5); 4].into_iter().collect()), &opts, None, control).expect("fit");
        let due: Vec<u32> = seen.iter().filter(|(_, d)| d.is_some()).map(|(s, _)| *s).collect();
        assert_eq!(due, vec![2, 4]);
        let d = seen[1].1.as_ref().expect("due");
        assert_eq!((d.update, d.groups.len()), (2, 1));
        let g = &d.groups[0];
        assert_eq!((g.group.as_str(), g.elements, g.nonfinite_grads), ("all", 1, 0));
        assert!((g.grad_norm - 0.5).abs() < 1e-6 && g.update_norm > 0.0 && g.momentum_norm > 0.0, "{g:?}");
        assert!((g.update_weight_ratio - g.update_norm / g.weight_norm).abs() < 1e-12);
    }

    /// A control update applies at the next step boundary and stays in force: a learning-rate scale from the step
    /// after it is sent, a checkpoint written after that step, domain weights the objective cannot take recorded as
    /// refused; the resume state carries the control, so a resumed run under a fresh handle keeps the scale, and a
    /// stop asked of it ends the run completed.
    #[test]
    fn run_control_applies_at_step_boundaries_and_resumes_with_the_run() {
        let lrs = |opts: &FitOpts, control: FitControl| fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Verdicts(Default::default()), opts, None, control).map(|(r, _)| r);
        let opts = FitOpts { steps: 6, eval_interval: 0, warmup: 2, decay_iters: 6, ..Default::default() };
        let mut planned = Vec::new();
        let mut record = |s: &StepReport| {
            planned.push(s.lr);
            true
        };
        lrs(&opts, FitControl { on_step: Some(&mut record), ..Default::default() }).expect("the plain run");

        let dir = tmp("run-control");
        let state = dir.join("train.state");
        let identity = serde_json::json!({"run": 1});
        let handle = crate::runctl::RunControl::new();
        let steered = FitOpts { control: Some(handle.clone()), ..opts.clone() };
        let (mut taken, mut saved_after_three) = (Vec::new(), false);
        let mut steer = |s: &StepReport| {
            taken.push(s.lr);
            match s.step {
                2 => drop(handle.send(crate::runctl::ControlUpdate { lr_scale: Some(0.5), checkpoint_now: true, ..Default::default() }).unwrap()),
                3 => drop(handle.send(crate::runctl::ControlUpdate { domain_weights: Some(vec![1.0, 1.0]), ..Default::default() }).unwrap()),
                4 => saved_after_three = state.exists(),
                _ => {}
            }
            s.step < 4
        };
        let first = lrs(&steered, FitControl { on_step: Some(&mut steer), state: Some(&state), identity: identity.clone(), ..Default::default() }).expect("the steered run");
        assert!(first.interrupted && saved_after_three, "checkpoint_now wrote the state after step 3");
        assert_eq!(taken, vec![planned[0], planned[1], planned[2] * 0.5, planned[3] * 0.5], "the scale applies from the step after it was sent");

        let fresh = crate::runctl::RunControl::new();
        fresh.send(crate::runctl::ControlUpdate { stop_after: Some(5), ..Default::default() }).unwrap();
        let resumed_opts = FitOpts { control: Some(fresh), ..opts.clone() };
        let mut resumed_lrs = Vec::new();
        let mut watch = |s: &StepReport| {
            resumed_lrs.push(s.lr);
            true
        };
        let resumed = lrs(&resumed_opts, FitControl { on_step: Some(&mut watch), state: Some(&state), identity, ..Default::default() }).expect("the resumed run");
        assert_eq!(resumed_lrs, vec![planned[4] * 0.5], "the resumed run keeps the scale and stops after step 5");
        assert!(!resumed.interrupted && resumed.steps_completed == 5, "a stop asked by the control completes the run");
        let control = &resumed.ledger.control;
        assert_eq!((control.lr_scale, control.stop_after, control.version()), (0.5, Some(5), 3));
        assert_eq!(control.history.iter().map(|r| (r.version, r.after_step, r.refused.is_some())).collect::<Vec<_>>(), vec![(1, 2, false), (2, 3, true), (3, 4, false)]);
        assert!(control.history[1].refused.as_deref().is_some_and(|why| why.contains("no weighted domains")), "{control:?}");
        assert!(crate::runctl::RunControl::new().send(crate::runctl::ControlUpdate { lr_scale: Some(0.0), ..Default::default() }).is_err(), "a scale no run can take is refused when sent");
    }

    /// A run publishes its own weights as versions: the model's weights as saved at the start (when asked), then after
    /// every `every`-th step, each handed over before the step is reported, and a version's file is the model's own save of the
    /// weights at that step.
    #[test]
    fn weights_are_published_as_versions_as_the_model_saved_them() {
        let dir = tmp("publish-weights");
        let opts = FitOpts { steps: 4, eval_interval: 0, ..Default::default() };
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let saves = std::rc::Rc::clone(&model.saves);
        let (handed, reported) = (std::cell::RefCell::new(Vec::new()), std::cell::RefCell::new(Vec::new()));
        let mut publish = |step: u32, path: &Path| -> std::io::Result<()> {
            handed.borrow_mut().push((step, path.to_path_buf(), saves.borrow().len()));
            Ok(())
        };
        let mut on_step = |s: &StepReport| {
            reported.borrow_mut().push((s.step, handed.borrow().len()));
            true
        };
        let publication = Publication { every: 2, at: &[], initial: true, content: Published::Weights { dir: &dir }, publish: &mut publish };
        let control = FitControl { on_step: Some(&mut on_step), publish: Some(publication), ..Default::default() };
        fit_controlled(model, Verdicts(Default::default()), &opts, None, control).expect("fit");

        let handed = handed.into_inner();
        assert_eq!(handed.iter().map(|(step, _, saved)| (*step, *saved)).collect::<Vec<_>>(), vec![(0, 1), (2, 2), (4, 3)], "the start, then every second step, one save of the model each");
        assert!(handed.iter().all(|(step, path, _)| *path == dir.join(format!("step-{step}.weights"))), "{handed:?}");
        assert_eq!(reported.into_inner(), vec![(1, 1), (2, 2), (3, 2), (4, 3)], "a version is out before the step that made it is reported");
    }

    /// Milestones: the weights after each step count a publication names are handed over too, once each, beside the
    /// periodic ones; a milestone past the run is never reached.
    #[test]
    fn weights_are_published_at_the_milestone_steps_a_publication_names() {
        let dir = tmp("publish-milestones");
        let opts = FitOpts { steps: 5, eval_interval: 0, ..Default::default() };
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let handed = std::cell::RefCell::new(Vec::new());
        let mut publish = |step: u32, _path: &Path| -> std::io::Result<()> {
            handed.borrow_mut().push(step);
            Ok(())
        };
        let publication = Publication { every: 4, at: &[1, 3, 4, 9], initial: false, content: Published::Weights { dir: &dir }, publish: &mut publish };
        let control = FitControl { publish: Some(publication), ..Default::default() };
        fit_controlled(model, Verdicts(Default::default()), &opts, None, control).expect("fit");
        assert_eq!(handed.into_inner(), vec![1, 3, 4], "each named step once (4 is both periodic and named), none past the run");
    }

    /// An objective fed while it runs: it has data for `ready` steps, then answers `end`; it records which steps'
    /// states were written.
    struct Fed {
        ready: u32,
        end: crate::objective::Supply,
        saved: std::rc::Rc<std::cell::RefCell<Vec<u32>>>,
        asked: std::rc::Rc<std::cell::Cell<u32>>,
    }
    impl Objective<Recorder> for Fed {
        fn regime(&self) -> &'static str {
            "fed"
        }
        fn micro_step(&mut self, _m: &Recorder, _r: &mut Rng) -> f32 {
            self.ready -= 1;
            0.0
        }
        fn loss_probe(&mut self, _m: &Recorder, _r: &mut Rng) -> f32 {
            0.0
        }
        fn supply(&mut self) -> crate::objective::Supply {
            self.asked.set(self.asked.get() + 1);
            if self.ready > 0 { crate::objective::Supply::Ready } else { self.end }
        }
        fn cursor(&self) -> Option<serde_json::Value> {
            Some(serde_json::json!(self.ready))
        }
        fn restore_cursor(&mut self, _cursor: &serde_json::Value) -> std::io::Result<()> {
            Ok(())
        }
        fn state_saved(&mut self, completed: u32) {
            self.saved.borrow_mut().push(completed);
        }
    }

    /// A fed objective whose stream ends completes the run short of its steps; one stopped leaves it interrupted with
    /// its state written; either way the objective hears of every state written, periodic ones included.
    #[test]
    fn a_fed_objective_ends_the_run_complete_or_stops_it_resumable() {
        use crate::objective::Supply;
        let dir = tmp("fed-objective");
        let state = dir.join("train.state");
        let opts = FitOpts { steps: 100, eval_interval: 0, initial_probe_batches: 0, ..Default::default() };
        let run = |end: Supply, every: u32| {
            let saved = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let _ = std::fs::remove_file(&state);
            let control = FitControl { state: Some(&state), state_every: every, identity: serde_json::json!({"run": 1}), ..Default::default() };
            let (report, _) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Fed { ready: 3, end, saved: saved.clone(), asked: Default::default() }, &opts, None, control).expect("fit");
            let saved = saved.borrow().clone();
            (report, saved)
        };
        let (finished, saved) = run(Supply::Finished, 2);
        assert_eq!((finished.steps_completed, finished.interrupted), (3, false));
        assert_eq!(saved, vec![2], "the periodic state only");
        let (stopped, saved) = run(Supply::Stopped, 2);
        assert_eq!((stopped.steps_completed, stopped.interrupted), (3, true));
        assert_eq!(saved, vec![2, 3], "a stop writes the state it stopped at");
        assert!(state.exists());
        let (empty, _) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Fed { ready: 0, end: Supply::Finished, saved: Default::default(), asked: Default::default() }, &opts, None, FitControl::default()).expect("fit");
        assert_eq!((empty.steps_completed, empty.interrupted), (0, false), "a stream that ends before any record trains nothing");
        // At the run's last step the objective is not asked for another (it would wait for records nobody trains).
        let asked = std::rc::Rc::new(std::cell::Cell::new(0));
        let short = FitOpts { steps: 2, ..opts.clone() };
        let (capped, _) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Fed { ready: 5, end: Supply::Stopped, saved: Default::default(), asked: asked.clone() }, &short, None, FitControl::default()).expect("fit");
        assert_eq!((capped.steps_completed, capped.interrupted, asked.get()), (2, false, 2));
    }

    /// An objective that walks a stream of its own: its position is saved with the exact-resume state and
    /// put back before the first resumed step.
    struct Walker {
        position: u64,
        restored: std::rc::Rc<std::cell::Cell<Option<u64>>>,
    }
    impl Objective<Recorder> for Walker {
        fn regime(&self) -> &'static str {
            "walker"
        }
        fn micro_step(&mut self, _m: &Recorder, _r: &mut Rng) -> f32 {
            self.position += 1;
            0.0
        }
        fn loss_probe(&mut self, _m: &Recorder, _r: &mut Rng) -> f32 {
            0.0
        }
        fn cursor(&self) -> Option<serde_json::Value> {
            Some(serde_json::json!(self.position))
        }
        fn restore_cursor(&mut self, cursor: &serde_json::Value) -> std::io::Result<()> {
            self.position = cursor.as_u64().expect("a position");
            self.restored.set(Some(self.position));
            Ok(())
        }
    }

    #[test]
    fn a_resume_puts_back_the_objectives_stream_position() {
        let dir = tmp("objective-cursor");
        let state = dir.join("train.state");
        let identity = serde_json::json!({"run": 1});
        let opts = FitOpts { steps: 4, eval_interval: 0, ..Default::default() };
        let restored = std::rc::Rc::new(std::cell::Cell::new(None));
        let mut stop_at_two = |s: &StepReport| s.step < 2;
        let control = FitControl { on_step: Some(&mut stop_at_two), state: Some(&state), state_every: 0, identity: identity.clone(), snapshots: None, publish: None, grad_sync: None, reshard: None };
        fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Walker { position: 0, restored: restored.clone() }, &opts, None, control).expect("fit");
        assert_eq!(restored.get(), None, "a fresh run restores nothing");

        let control = FitControl { on_step: None, state: Some(&state), state_every: 0, identity: identity.clone(), snapshots: None, publish: None, grad_sync: None, reshard: None };
        fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Walker { position: 0, restored: restored.clone() }, &opts, None, control).expect("fit");
        assert_eq!(restored.get(), Some(2));

        // A state saved by an objective with no position cannot continue one that has a position.
        let plain_state = dir.join("plain.state");
        let mut stop_at_two = |s: &StepReport| s.step < 2;
        let control = FitControl { on_step: Some(&mut stop_at_two), state: Some(&plain_state), state_every: 0, identity: identity.clone(), snapshots: None, publish: None, grad_sync: None, reshard: None };
        fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Verdicts(Default::default()), &opts, None, control).expect("fit");
        let control = FitControl { on_step: None, state: Some(&plain_state), state_every: 0, identity, snapshots: None, publish: None, grad_sync: None, reshard: None };
        let err = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Walker { position: 0, restored }, &opts, None, control).err().expect("refused");
        assert!(err.to_string().contains("stream position"), "{err}");
    }

    /// A saved state is only the same run when every number its arithmetic depends on is the same:
    /// AdamW's betas and epsilon, the GEMM precision and native sparse attention included. Resuming
    /// under others would continue a different optimiser from the saved moments.
    #[test]
    fn a_resume_under_changed_optimizer_or_gemm_arithmetic_is_refused() {
        let identity = serde_json::json!({"run": 1});
        let base = FitOpts { steps: 4, eval_interval: 0, ..Default::default() };
        let dir = tmp("arithmetic-identity");
        let state = dir.join("train.state");
        let mut stop_at_two = |s: &StepReport| s.step < 2;
        let control = FitControl { on_step: Some(&mut stop_at_two), state: Some(&state), state_every: 0, identity: identity.clone(), snapshots: None, publish: None, grad_sync: None, reshard: None };
        fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Verdicts(Default::default()), &base, None, control).expect("fit");

        let changed: Vec<(&str, FitOpts)> = vec![
            ("beta1", FitOpts { adam: crate::Adam { beta1: 0.8, ..base.adam }, ..base.clone() }),
            ("beta2", FitOpts { adam: crate::Adam { beta2: 0.99, ..base.adam }, ..base.clone() }),
            ("eps", FitOpts { adam: crate::Adam { eps: 1e-6, ..base.adam }, ..base.clone() }),
            ("gemm precision", FitOpts { gemm_precision: gpu_core::provider::library::GemmPrecision::Fp32Reference, ..base.clone() }),
        ];
        for (what, opts) in changed {
            let control = FitControl { on_step: None, state: Some(&state), state_every: 0, identity: identity.clone(), snapshots: None, publish: None, grad_sync: None, reshard: None };
            let result = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Verdicts(Default::default()), &opts, None, control);
            assert!(result.is_err(), "a resume with a different {what} must be refused");
        }
        let control = FitControl { on_step: None, state: Some(&state), state_every: 0, identity, snapshots: None, publish: None, grad_sync: None, reshard: None };
        fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Verdicts(Default::default()), &base, None, control).expect("the same options resume");
    }

    #[test]
    fn numeric_options_no_run_can_honour_are_refused_before_the_first_step() {
        let ok = FitOpts::default();
        assert!(ok.validate().is_ok());
        let adam = ok.adam;
        let invalid: Vec<(&str, FitOpts)> = vec![
            ("batch_size", FitOpts { batch_size: 0, ..ok.clone() }),
            ("block_size", FitOpts { block_size: 0, ..ok.clone() }),
            ("grad_accum", FitOpts { grad_accum: 0, ..ok.clone() }),
            ("lr", FitOpts { lr: f32::NAN, ..ok.clone() }),
            ("lr", FitOpts { lr: -1e-3, ..ok.clone() }),
            ("min_lr", FitOpts { min_lr: f32::INFINITY, ..ok.clone() }),
            ("min_lr", FitOpts { lr: 1e-5, ..ok.clone() }),
            ("weight_decay", FitOpts { weight_decay: -0.1, ..ok.clone() }),
            ("grad_clip", FitOpts { grad_clip: f32::NAN, ..ok.clone() }),
            ("beta1", FitOpts { adam: crate::Adam { beta1: 1.0, ..adam }, ..ok.clone() }),
            ("beta2", FitOpts { adam: crate::Adam { beta2: -0.1, ..adam }, ..ok.clone() }),
            ("eps", FitOpts { adam: crate::Adam { eps: 0.0, ..adam }, ..ok.clone() }),
        ];
        for (field, opts) in invalid {
            let why = opts.validate().expect_err(field);
            assert!(why.contains(field), "{field}: {why}");
            let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
            let lrs = std::rc::Rc::clone(&model.lrs);
            assert!(fit_controlled(model, Verdicts(Default::default()), &opts, None, FitControl::default()).is_err(), "{field}");
            assert!(lrs.borrow().is_empty());
        }
    }

    /// An abort stops the run with the objective's own error.
    #[test]
    fn an_aborting_objective_stops_the_run_with_its_error() {
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let lrs = std::rc::Rc::clone(&model.lrs);
        let script = [StepVerdict::Apply, StepVerdict::Abort(std::io::Error::other("diverged"))];
        let opts = FitOpts { steps: 4, eval_interval: 0, ..Default::default() };
        let err = fit_controlled(model, Verdicts(script.into()), &opts, None, FitControl::default()).err().expect("the run aborts");
        assert!(err.to_string().contains("diverged"), "{err}");
        assert_eq!(lrs.borrow().len(), 1, "no step after the abort");
    }

    /// The estimate of the loss a run starts from is five losses, and five
    /// backward passes just to read them cost a 7B fine-tune ten of its
    /// twelve minutes. An objective that can read a loss without
    /// differentiating it is asked to; one that cannot is stepped as before.
    #[test]
    fn the_initial_loss_is_estimated_without_backward_passes_where_the_objective_can() {
        for (cheap_probe, want_probes, want_steps) in [(true, 5, 2), (false, 0, 7)] {
            let (probes, steps) = (std::rc::Rc::new(std::cell::Cell::new(0)), std::rc::Rc::new(std::cell::Cell::new(0)));
            let spy = Spy { probes: probes.clone(), steps: steps.clone(), cheap_probe };
            let opts = FitOpts { steps: 2, eval_interval: 0, ..Default::default() };
            fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), spy, &opts, None, FitControl::default()).expect("fit");
            assert_eq!((probes.get(), steps.get()), (want_probes, want_steps), "cheap probe: {cheap_probe}");
        }
    }

    /// With no probe batches the initial estimate is the first step's own loss, read from the forward the step runs
    /// anyway: no probe and no extra step, and the report's initial loss is that step's.
    #[test]
    fn a_run_without_probe_batches_takes_its_initial_loss_from_its_first_step() {
        for cheap_probe in [true, false] {
            let (probes, steps) = (std::rc::Rc::new(std::cell::Cell::new(0)), std::rc::Rc::new(std::cell::Cell::new(0)));
            let spy = Spy { probes: probes.clone(), steps: steps.clone(), cheap_probe };
            let opts = FitOpts { steps: 2, eval_interval: 0, initial_probe_batches: 0, ..Default::default() };
            let mut first = None;
            let mut on_step = |s: &StepReport| {
                first.get_or_insert(s.loss);
                true
            };
            let control = FitControl { on_step: Some(&mut on_step), ..Default::default() };
            let (report, _) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), spy, &opts, None, control).expect("fit");
            assert_eq!((probes.get(), steps.get()), (0, 2), "cheap probe: {cheap_probe}");
            assert_eq!(Some(report.initial_loss), first);
        }
    }

    /// Keeping the best checkpoint used to mean rewriting the whole model at
    /// every improvement: a real LoRA run wrote 19.8 GB of checkpoints to
    /// preserve a 20 MB adapter. The parameters are held instead and written
    /// once - and what lands on disk must still be the best step's, not the
    /// last step's.
    #[test]
    fn the_best_parameters_are_written_once_and_are_the_best_ones() {
        let dir = tmp("best-written-once");
        // Eval every step: improves through step 3, then worsens until the
        // patience of 2 runs out.
        let evals = vec![1.0f32, 0.8, 0.6, 0.4, 0.9, 1.1];
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        // Shared, so the test sees what the training loop saved.
        let saves = std::rc::Rc::clone(&model.saves);
        let opts = FitOpts { steps: 6, eval_interval: 1, eval_batches: 1, patience: 2, ..Default::default() };
        let obj = Curve { evals, next: std::cell::Cell::new(0) };
        fit_with(model, obj, &opts, Some(&dir.join("ckpt"))).expect("fit");

        let saves = saves.borrow();
        assert_eq!(saves.len(), 1, "one write, not one per improvement: {saves:?}");
        // Step 4's eval (index 3) was the best, and `adamw_step` is called
        // with t = step + 1, so the best parameters are 4.0.
        assert_eq!(saves[0], vec![4.0], "the checkpoint must hold the best step's parameters");
    }

    /// A caller that wants the model back rather than a checkpoint (a LoRA
    /// run exporting its adapter) must get the best evaluation's parameters
    /// too, and be told which evaluation they are; the curve carries every
    /// evaluation up to the stop.
    #[test]
    fn the_model_handed_back_holds_the_best_evaluation_and_the_report_names_it() {
        let evals = vec![1.0f32, 0.8, 0.6, 0.4, 0.9, 1.1, 1.2, 1.3];
        let opts = FitOpts { steps: 8, eval_interval: 1, eval_batches: 1, patience: 2, ..Default::default() };
        let obj = Curve { evals, next: std::cell::Cell::new(0) };
        let (report, model) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), obj, &opts, None, FitControl::default()).expect("fit");
        assert_eq!(model.read_weight("w"), vec![4.0], "the parameters of the best evaluation, not the last step");
        assert_eq!(report.kept_best, Some(KeptBest { step: 4, eval_loss: 0.4 }));
        assert!(report.stopped_early && report.steps_completed == 6 && !report.interrupted, "{report:?}");
        assert_eq!(report.evaluations.iter().map(|e| (e.step, e.eval_loss)).collect::<Vec<_>>(), [(1, 1.0), (2, 0.8), (3, 0.6), (4, 0.4), (5, 0.9), (6, 1.1)]);

        // A patience the run never reaches spends the whole budget and
        // still hands back the best; the last step is evaluated as a
        // candidate even off the cadence.
        let evals = vec![1.0f32, 0.8, 0.6, 0.4, 0.9, 0.3];
        let opts = FitOpts { steps: 11, eval_interval: 2, eval_batches: 1, patience: u32::MAX, ..Default::default() };
        let (report, model) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Curve { evals, next: std::cell::Cell::new(0) }, &opts, None, FitControl::default()).expect("fit");
        assert_eq!(report.evaluations.iter().map(|e| e.step).collect::<Vec<_>>(), [2, 4, 6, 8, 10, 11]);
        assert_eq!((report.kept_best, model.read_weight("w"), report.stopped_early), (Some(KeptBest { step: 11, eval_loss: 0.3 }), vec![11.0], false));

        // Not selecting, evaluations are recorded and nothing is kept.
        let opts = FitOpts { steps: 4, eval_interval: 2, eval_batches: 1, ..Default::default() };
        let (report, model) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Curve { evals: vec![1.0, 2.0], next: std::cell::Cell::new(0) }, &opts, None, FitControl::default()).expect("fit");
        assert_eq!((report.kept_best, model.read_weight("w"), report.evaluations.len()), (None, vec![4.0], 2));
    }

    /// A best-so-far copy too large for host memory is spilled to disk beside the training
    /// state, never dropped: the 27B LoRA adapter (117M floats) is past the default budget, and
    /// a run that "kept" its last, diverged step instead of its best silently defeated early
    /// stopping.
    #[test]
    fn a_best_copy_too_large_to_hold_is_spilled_beside_the_state_and_restored() {
        let dir = tmp("best-spilled");
        let evals = vec![1.0f32, 0.8, 0.6, 0.4, 0.9, 1.1, 1.2, 1.3];
        let opts = FitOpts { steps: 8, eval_interval: 1, eval_batches: 1, patience: 2, best_hold_floats: 0, ..Default::default() };
        let state = dir.join("train.state");
        let control = FitControl { state: Some(&state), identity: serde_json::json!({"run": 1}), ..Default::default() };
        let (report, model) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Curve { evals: evals.clone(), next: std::cell::Cell::new(0) }, &opts, None, control).expect("fit");
        assert_eq!(model.read_weight("w"), vec![4.0], "the best evaluation's parameters, not the last step's");
        assert_eq!(report.kept_best, Some(KeptBest { step: 4, eval_loss: 0.4 }));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "the spill is removed once the best is restored");

        // Stopped after the best evaluation, the spill outlives the process and the resumed run restores it.
        let mut stop_at_five = |s: &StepReport| s.step < 5;
        let control = FitControl { on_step: Some(&mut stop_at_five), state: Some(&state), identity: serde_json::json!({"run": 1}), ..Default::default() };
        let (stopped, _) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Curve { evals: evals.clone(), next: std::cell::Cell::new(0) }, &opts, None, control).expect("fit");
        assert!(stopped.interrupted && stopped.kept_best.is_none(), "{stopped:?}");
        let control = FitControl { state: Some(&state), identity: serde_json::json!({"run": 1}), ..Default::default() };
        let (resumed, model) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Curve { evals: evals[5..].to_vec(), next: std::cell::Cell::new(0) }, &opts, None, control).expect("fit");
        assert_eq!((resumed.kept_best, model.read_weight("w")), (Some(KeptBest { step: 4, eval_loss: 0.4 }), vec![4.0]));
    }

    /// With nowhere to put a best copy that does not fit, the run fails at the first improvement
    /// instead of returning the last step as if it were the selection.
    #[test]
    fn a_best_copy_with_nowhere_to_go_fails_the_run_loudly() {
        let opts = FitOpts { steps: 4, eval_interval: 1, eval_batches: 1, patience: 2, best_hold_floats: 0, ..Default::default() };
        let obj = Curve { evals: vec![1.0, 0.8, 0.6, 0.4], next: std::cell::Cell::new(0) };
        let err = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), obj, &opts, None, FitControl::default()).err().expect("the run is refused");
        assert!(err.to_string().contains("best parameters"), "{err}");
    }

    /// An objective whose training loss is the step count, and whose
    /// held-out loss is constant.
    struct Counting {
        steps: std::cell::Cell<u32>,
    }
    impl Objective<Recorder> for Counting {
        fn regime(&self) -> &'static str {
            "counting"
        }
        fn micro_step(&mut self, _m: &Recorder, _r: &mut Rng) -> f32 {
            self.steps.set(self.steps.get() + 1);
            self.steps.get() as f32
        }
        fn loss_probe(&mut self, _m: &Recorder, _r: &mut Rng) -> f32 {
            0.0
        }
        fn eval(&mut self, _m: &Recorder, _r: &mut Rng, _b: u32) -> Option<f32> {
            Some(0.5)
        }
    }

    /// The training side of the curve is the mean over the steps since the
    /// previous evaluation - the same stretch the held-out side was measured
    /// after - not the one step the evaluation happened to land on.
    #[test]
    fn an_evaluation_carries_the_mean_training_loss_of_its_interval() {
        let opts = FitOpts { steps: 5, eval_interval: 2, eval_batches: 1, patience: u32::MAX, ..Default::default() };
        let (report, _) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Counting { steps: std::cell::Cell::new(0) }, &opts, None, FitControl::default()).expect("fit");
        assert_eq!(report.evaluations, [Evaluation { step: 2, train_loss: 1.5, eval_loss: 0.5 }, Evaluation { step: 4, train_loss: 3.5, eval_loss: 0.5 }, Evaluation { step: 5, train_loss: 5.0, eval_loss: 0.5 }]);
    }

    /// A run that selects on held-out loss and is stopped mid-way resumes
    /// with its selection - the best parameters, the watch and the curve -
    /// and ends exactly where the uninterrupted run did.
    #[test]
    fn a_selecting_run_resumes_with_its_selection() {
        let dir = tmp("selecting-resume");
        let evals = vec![1.0f32, 0.8, 0.6, 0.4, 0.9, 1.1, 1.2, 1.3];
        let opts = FitOpts { steps: 8, eval_interval: 1, eval_batches: 1, patience: 2, ..Default::default() };
        let (straight, model) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Curve { evals: evals.clone(), next: std::cell::Cell::new(0) }, &opts, None, FitControl::default()).expect("fit");
        assert_eq!(model.read_weight("w"), vec![4.0]);

        let state = dir.join("train.state");
        let mut stop_at_three = |s: &StepReport| s.step < 3;
        let control = FitControl { on_step: Some(&mut stop_at_three), state: Some(&state), state_every: 0, identity: serde_json::json!({"run": 1}), snapshots: None, publish: None, grad_sync: None, reshard: None };
        let (stopped, _) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Curve { evals: evals.clone(), next: std::cell::Cell::new(0) }, &opts, None, control).expect("fit");
        assert!(stopped.interrupted && stopped.steps_completed == 3 && stopped.kept_best.is_none(), "{stopped:?}");
        assert_eq!(stopped.evaluations.len(), 3);

        // The curve continues where the first run left off: its first
        // evaluation is the fourth of the whole run.
        let control = FitControl { on_step: None, state: Some(&state), state_every: 0, identity: serde_json::json!({"run": 1}), snapshots: None, publish: None, grad_sync: None, reshard: None };
        let (resumed, model) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Curve { evals: evals[3..].to_vec(), next: std::cell::Cell::new(0) }, &opts, None, control).expect("fit");
        assert_eq!(resumed.resumed_at, Some(3));
        assert_eq!(model.read_weight("w"), vec![4.0], "the best parameters of the whole run");
        assert_eq!((resumed.kept_best, resumed.stopped_early, resumed.steps_completed), (straight.kept_best, straight.stopped_early, straight.steps_completed));
        assert_eq!(resumed.evaluations, straight.evaluations, "the curve is the whole run's");

        // A state from a run that did not select is not continued by one that does.
        let plain = FitOpts { patience: 0, ..opts.clone() };
        let control = FitControl { on_step: None, state: Some(&state), state_every: 0, identity: serde_json::json!({"run": 1}), snapshots: None, publish: None, grad_sync: None, reshard: None };
        let Err(err) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Curve { evals: vec![], next: std::cell::Cell::new(0) }, &plain, None, control) else {
            panic!("a state saved with another selection must not be continued")
        };
        assert!(err.to_string().contains("different training options"), "{err}");
    }

    /// Scoring the whole validation split, one example per row in order,
    /// gives the per-position mean over every supervised position - each
    /// batch weighted back by its positions - and the same number every time.
    #[test]
    fn evaluating_every_example_is_the_per_position_mean_and_deterministic() {
        let dir = tmp("eval-every-example");
        let mut split = data::chat::EncodedSplit::default();
        for e in 0..3u32 {
            split.push(&[e * 10, e * 10 + 1, e * 10 + 2, e * 10 + 3], &[false, false, true, true]);
        }
        data::chat::write_split(&dir, "train", &split).unwrap();
        data::chat::write_split(&dir, "val", &split).unwrap();
        std::fs::write(dir.join("meta.json"), Meta::vocab_only(64)).unwrap();
        let opts = FitOpts { block_size: 6, batch_size: 2, eval_batches: 0, ..Default::default() };
        let (train, val, cfg, _vocab, itos) = load_dataset_with_itos(&dir, &opts).expect("load");
        let mut obj = causal_lm::<Recorder>(train, val, cfg, itos);
        let model = Recorder::new(RecorderCfg, 2, 6, &HashMap::new());
        // Supervised targets 2, 3, 12, 13, 22, 23: a mean of 12.5, which a
        // mean of the two batch means (7.5 and 22.5) would not give.
        let first = obj.eval(&model, &mut Rng::new(data::rng::random_seed()), 0).expect("scored");
        assert!((first - 12.5).abs() < 1e-5, "{first}");
        assert_eq!(obj.eval(&model, &mut Rng::new(data::rng::random_seed()), 0), Some(first), "the same split scores the same whatever the generator");
    }

    /// Held-out scoring over any model: the supervised-position mean of the
    /// split, with its record and position counts, the base score left out
    /// when a run continues an adapter, and the tuned score filled in later.
    #[test]
    fn a_held_out_set_is_scored_before_and_after_by_any_model() {
        let dir = tmp("score-held-out");
        let mut split = data::chat::EncodedSplit::default();
        for e in 0..3u32 {
            split.push(&[e * 10, e * 10 + 1, e * 10 + 2, e * 10 + 3], &[false, false, true, true]);
        }
        data::chat::write_split(&dir, "train", &split).unwrap();
        data::chat::write_split(&dir, "val", &split).unwrap();
        std::fs::write(dir.join("meta.json"), Meta::vocab_only(64)).unwrap();
        let opts = FitOpts { block_size: 6, batch_size: 2, eval_batches: 0, ..Default::default() };
        let model = Recorder::new(RecorderCfg, 2, 6, &HashMap::new());
        let sets = [dir.path()];
        let mut scored = crate::score_base(&model, &sets, &opts, false, None).expect("score");
        assert_eq!((scored[0].records, scored[0].positions), (3, 6));
        assert!((scored[0].base_loss.expect("scored") - 12.5).abs() < 1e-5);
        assert_eq!(scored[0].tuned_loss, None);
        crate::score_tuned(&model, &sets, &opts, &mut scored, None).expect("score");
        assert_eq!(scored[0].tuned_loss, scored[0].base_loss);
        let continued = crate::score_base(&model, &sets, &opts, true, None).expect("score");
        assert_eq!(continued[0].base_loss, None, "a continued adapter's start is not the base");
    }

    /// Every step runs with the run's AdamW hyperparameters, not constants.
    #[test]
    fn every_step_uses_the_runs_adam_hyperparameters() {
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let adams = std::rc::Rc::clone(&model.adams);
        let adam = optim::Adam { beta1: 0.8, beta2: 0.95, eps: 1e-6 };
        let opts = FitOpts { steps: 3, eval_interval: 0, adam, ..Default::default() };
        let obj = Curve { evals: vec![], next: std::cell::Cell::new(0) };
        fit_with(model, obj, &opts, None).expect("fit");
        assert_eq!(*adams.borrow(), vec![adam; 3]);
    }

    /// A run that stops on its plateau does not stop at a high rate: it
    /// spends its cooldown bringing the rate down to the floor, keeps
    /// selecting on what it evaluates on the way, and stops there.
    #[test]
    fn a_run_that_hits_its_patience_anneals_over_its_cooldown_before_stopping() {
        // Best at the second evaluation (step 4); patience 2 runs out at the
        // fourth (step 8); the cooldown is steps 9..=12.
        let evals = vec![0.5f32, 0.4, 0.45, 0.46, 0.47, 0.48];
        let opts = FitOpts { steps: 100, lr: 1.0, min_lr: 0.1, warmup: 0, decay_iters: 100, eval_interval: 2, eval_batches: 1, patience: 2, cooldown_steps: 4, ..Default::default() };
        let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let lrs = std::rc::Rc::clone(&model.lrs);
        let (report, model) = fit_controlled(model, Curve { evals, next: std::cell::Cell::new(0) }, &opts, None, FitControl::default()).expect("fit");
        assert!(report.stopped_early);
        assert_eq!(report.steps_completed, 12, "the cooldown, then the stop");
        assert_eq!(report.kept_best, Some(KeptBest { step: 4, eval_loss: 0.4 }));
        assert_eq!(model.read_weight("w"), vec![4.0]);
        assert_eq!(report.evaluations.last().map(|e| e.step), Some(12), "the end of the cooldown is evaluated");
        let lrs = lrs.borrow();
        let cooling = &lrs[8..];
        assert!(cooling.windows(2).all(|w| w[1] < w[0]), "{cooling:?}");
        assert!((cooling[3] - 0.1).abs() < 1e-6, "the cooldown ends at the floor: {cooling:?}");
        assert!(cooling[0] < lrs[7], "and starts from where the run stood: {lrs:?}");

        // Without a cooldown the run stops where its patience ran out.
        let opts = FitOpts { cooldown_steps: 0, ..opts };
        let evals = vec![0.5f32, 0.4, 0.45, 0.46, 0.47, 0.48];
        let (plain, _) = fit_controlled(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Curve { evals, next: std::cell::Cell::new(0) }, &opts, None, FitControl::default()).expect("fit");
        assert_eq!(plain.steps_completed, 8);
    }

    /// A causal-LM objective over `lengths.len()` examples, example `i` being
    /// `lengths[i]` tokens all `10 + i`, so a batch says which example it is.
    fn examples_objective(lengths: &[usize], block: usize) -> CausalLm {
        examples_objective_batched(lengths, block, 1)
    }

    /// [`examples_objective`] with a chosen row count, for the record-level
    /// shard cases: one record is one example regardless of the row count.
    fn examples_objective_batched(lengths: &[usize], block: usize, batch_size: usize) -> CausalLm {
        let cfg = BatchConfig { batch_size, block_size: block, ..Default::default() };
        let (mut data, mut starts) = (Vec::new(), Vec::new());
        for (i, &len) in lengths.iter().enumerate() {
            starts.push(data.len());
            data.extend(std::iter::repeat_n(10 + i as u32, len));
        }
        let dataset = || TokenDataset::new_examples(data.clone(), vec![true; data.len()], &starts, 0, &cfg).unwrap();
        CausalLm::new(dataset(), dataset(), cfg.clone(), None)
    }

    /// A dataset with per-token loss weights needs the model's weighted loss:
    /// a model without token objectives is refused before a step with the
    /// typed capability, never trained on the plain loss; without weights the
    /// same model trains as it always did.
    #[test]
    fn a_weighted_dataset_refuses_a_model_without_token_objectives_at_configuration() {
        let mut model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
        let mut plain = examples_objective(&[4, 4], 4);
        assert!(Objective::<Recorder>::prepare(&mut plain, &mut model).is_ok());

        let weighted = examples_objective(&[4, 4], 4);
        let mut weighted = CausalLm::new(weighted.train.with_weights(vec![0.3; 8]), weighted.val, weighted.batch_cfg, None);
        let refused = Objective::<Recorder>::prepare(&mut weighted, &mut model).expect_err("a weighted run on a model without the weighted loss");
        assert_eq!(refused.capability, crate::training::Capability::TokenObjectives, "{refused}");
    }

    /// [`examples_objective_batched`] packing its rows ([`causal_lm_packed`]).
    fn packed_objective(lengths: &[usize], block: usize, batch_size: usize) -> CausalLm {
        CausalLm { packer: Some(RowPacker::new()), ..examples_objective_batched(lengths, block, batch_size) }
    }

    fn packed_recorder(batch: usize, block: usize) -> Recorder {
        let model = Recorder::new(RecorderCfg, batch as u32, block as u32, &HashMap::new());
        model.reads_packed.set(true);
        model
    }

    /// The documents of a packed batch, in layout order: for each segment, the example it holds (its tokens and
    /// supervised targets are `10 + example`), `None` for padding. Asserts each document holds one example, whole:
    /// every target but its last is the example's id and the last is IGNORE.
    fn documents_of(targets: &[u32], segments: &[u32], block: usize, lengths: &[usize]) -> Vec<Option<usize>> {
        data::packing::document_positions(segments, block).expect("valid packed segments");
        let mut docs = Vec::new();
        let mut i = 0;
        while i < segments.len() {
            let end = (i..segments.len()).find(|&j| segments[j] != segments[i] || (j > i && j % block == 0)).unwrap_or(segments.len());
            let ids: Vec<u32> = targets[i..end].iter().copied().filter(|&t| t != IGNORE).collect();
            let example = ids.first().map(|&t| (t - 10) as usize);
            if let Some(e) = example {
                assert!(ids.iter().all(|&t| t == 10 + e as u32), "a document holds one example: {ids:?}");
                assert_eq!(end - i, lengths[e], "example {e} is laid out whole");
                assert_eq!(targets[end - 1], IGNORE, "example {e}: no target crosses into the next document");
            } else {
                assert!(targets[i..end].iter().all(|&t| t == IGNORE), "padding is never supervised");
            }
            docs.push(example);
            i = end;
        }
        docs
    }

    /// A packed run lays whole examples into rows, several per row, in the epoch order (every example once before any
    /// is taken again), each its own segment with no target crossing into the next.
    #[test]
    fn a_packed_run_lays_whole_examples_into_rows_in_epoch_order() {
        let lengths = [3usize, 5, 2, 7, 4, 2, 6, 3, 2];
        let (block, batch) = (8usize, 2usize);
        let mut obj = packed_objective(&lengths, block, batch);
        let mut model = packed_recorder(batch, block);
        Objective::<Recorder>::prepare(&mut obj, &mut model).expect("a model that reads packed rows");
        Objective::<Recorder>::begin(&mut obj, data::rng::random_seed(), 0);
        let mut rng = Rng::random();
        let mut order = Vec::new();
        while order.len() < 2 * lengths.len() {
            Objective::<Recorder>::micro_step(&mut obj, &model, &mut rng);
            let (targets, segments) = model.packed.borrow().last().cloned().expect("a packed batch");
            order.extend(documents_of(&targets, &segments, block, &lengths).into_iter().flatten());
        }
        for epoch in order[..2 * lengths.len()].chunks(lengths.len()) {
            let mut sorted = epoch.to_vec();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..lengths.len()).collect::<Vec<_>>(), "every example once per epoch: {order:?}");
        }
        assert!(model.packed.borrow().iter().any(|(_, seg)| seg[..block].windows(2).any(|w| w[0] != w[1])), "rows hold several documents");
    }

    /// The packed stream resumes exactly: a run restored from the cursor saved after its first step draws the
    /// uninterrupted run's second batch.
    #[test]
    fn a_resumed_packed_run_draws_what_the_uninterrupted_run_does() {
        let lengths = [3usize, 5, 2, 7, 4, 2, 6, 3, 2];
        let seed = data::rng::random_seed();
        let mut straight = packed_objective(&lengths, 8, 2);
        let model = packed_recorder(2, 8);
        Objective::<Recorder>::begin(&mut straight, seed, 0);
        let mut rng = Rng::random();
        Objective::<Recorder>::micro_step(&mut straight, &model, &mut rng);
        let cursor = Objective::<Recorder>::cursor(&straight).expect("a packed run keeps its stream position");
        Objective::<Recorder>::micro_step(&mut straight, &model, &mut rng);
        let mut resumed = packed_objective(&lengths, 8, 2);
        Objective::<Recorder>::restore_cursor(&mut resumed, &cursor).expect("restores");
        Objective::<Recorder>::begin(&mut resumed, seed, 1);
        let again = packed_recorder(2, 8);
        Objective::<Recorder>::micro_step(&mut resumed, &again, &mut rng);
        assert_eq!(again.packed.borrow()[0], model.packed.borrow()[1], "the resumed run draws the uninterrupted second batch");
    }

    /// A packed run refuses, before any step, a model that does not read packed rows, a sharded stream, a plain token
    /// stream (no documents) and a dataset with per-token loss weights.
    #[test]
    fn a_packed_run_refuses_what_it_cannot_train_by_name() {
        let mut obj = packed_objective(&[3, 4], 8, 1);
        let mut model = Recorder::new(RecorderCfg, 1, 8, &HashMap::new());
        let refused = Objective::<Recorder>::prepare(&mut obj, &mut model).expect_err("the recorder does not read packed rows");
        assert_eq!(refused.capability, crate::training::Capability::PackedRows);
        let err = Objective::<Recorder>::shard(&mut obj, 0, 2).expect_err("packed rows do not shard yet");
        assert_eq!(err.kind(), std::io::ErrorKind::Unsupported);
        let cfg = BatchConfig { batch_size: 1, block_size: 8, ..Default::default() };
        let stream = || TokenDataset::new((0..64).collect(), &cfg);
        assert!(causal_lm_packed::<Recorder>(stream(), stream(), cfg.clone(), None).is_err(), "a token stream has no documents to pack");
        let weighted = examples_objective_batched(&[3, 4], 8, 1);
        let refused = causal_lm_packed::<Recorder>(weighted.train.with_weights(vec![0.5; 7]), weighted.val, weighted.batch_cfg, None).err().expect("packed rows carry no loss weights yet");
        assert_eq!(refused.kind(), std::io::ErrorKind::Unsupported);
    }

    /// A pass over the data takes every example once before any is taken
    /// again, and a run resumed part way through an epoch carries on the order
    /// a straight run follows.
    #[test]
    fn the_examples_are_drawn_in_epochs_without_replacement_and_a_resume_continues_the_order() {
        let rng_seed = data::rng::random_seed();
        let draws = |first: u64, count: u32| {
            let mut obj = examples_objective(&[4; 5], 4);
            Objective::<Recorder>::begin(&mut obj, 7, first);
            let model = Recorder::new(RecorderCfg, 1, 4, &HashMap::new());
            let mut rng = Rng::new(rng_seed);
            Objective::<Recorder>::micro_steps(&mut obj, &model, &mut rng, count);
            let seen = model.drawn.borrow().clone();
            seen
        };
        let straight = draws(0, 15);
        for epoch in straight.chunks(5) {
            let mut sorted = epoch.to_vec();
            sorted.sort_unstable();
            assert_eq!(sorted, vec![10, 11, 12, 13, 14], "an epoch holds each example once: {straight:?}");
        }
        assert_ne!(straight[..5], straight[5..10], "each epoch is shuffled afresh");
        assert_eq!(draws(8, 7), straight[8..], "a resume at draw 8 follows the straight run");
    }

    /// The `k` batches of an optimiser step share one denominator, the mean
    /// count of their supervised positions, so a long record weighs what it
    /// holds and not as much as a short one.
    #[test]
    fn the_batches_of_a_step_are_divided_by_the_steps_mean_supervised_count() {
        // Examples of 3 and 7 tokens supervise 2 and 6 positions.
        let mut obj = examples_objective(&[3, 7], 8);
        Objective::<Recorder>::begin(&mut obj, 1, 0);
        let model = Recorder::new(RecorderCfg, 1, 8, &HashMap::new());
        let mut rng = Rng::new(data::rng::random_seed());
        Objective::<Recorder>::micro_steps(&mut obj, &model, &mut rng, 2);
        assert_eq!(*model.denominators.borrow(), vec![4.0, 4.0]);
    }

    /// The work a model reports eliminated is summed over a step's micro-batches into its `StepWork`, one micro-batch
    /// or several.
    #[test]
    fn a_steps_work_sums_the_work_each_micro_batch_eliminated() {
        let model = Recorder::new(RecorderCfg, 1, 8, &HashMap::new());
        let mut rng = Rng::new(data::rng::random_seed());
        let mut obj = examples_objective(&[3, 7], 8);
        Objective::<Recorder>::begin(&mut obj, 1, 0);
        Objective::<Recorder>::micro_steps(&mut obj, &model, &mut rng, 2);
        let work = Objective::<Recorder>::step_work(&mut obj).unwrap();
        assert_eq!(work.eliminated, crate::EliminatedWork { head_rows: 8, forward_flops: 16, backward_flops: 32 }, "2 + 6 supervised positions");
        Objective::<Recorder>::micro_step(&mut obj, &model, &mut rng);
        let one = Objective::<Recorder>::step_work(&mut obj).unwrap().eliminated.head_rows;
        assert!(one == 2 || one == 6, "one micro-batch reports its own: {one}");
    }

    /// A run that asks for it sends each batch with the example in every row, training and held-out alike; the
    /// others send plain batches.
    #[test]
    fn a_run_that_asks_names_the_example_in_every_row_of_every_batch() {
        let model = Recorder::new(RecorderCfg, 2, 4, &HashMap::new());
        let mut obj = CausalLm { tag_examples: true, ..examples_objective_batched(&[4; 3], 4, 2) };
        Objective::<Recorder>::begin(&mut obj, 7, 0);
        let mut rng = Rng::new(data::rng::random_seed());
        Objective::<Recorder>::micro_steps(&mut obj, &model, &mut rng, 2);
        let named = model.named.borrow().clone();
        assert_eq!(named.len(), 2, "one batch per micro-step, overlapped or not");
        assert!(named.iter().all(|(split, rows)| *split == Split::Train && rows.len() == 2 && rows.iter().all(Option::is_some)));
        assert_eq!(*model.drawn.borrow(), vec![10 + named[0].1[0].unwrap() as u32, 10 + named[1].1[0].unwrap() as u32], "the named example is the one in the row");

        model.named.borrow_mut().clear();
        Objective::<Recorder>::eval(&mut obj, &model, &mut rng, 0);
        assert_eq!(*model.named.borrow(), vec![(Split::Val, vec![Some(0), Some(1)]), (Split::Val, vec![Some(2), Some(3)])], "the held-out split is walked in order; the example past the last is a row of padding");

        // The loss probe and a random held-out draw take a window of one example per row, and name it too.
        let one = Recorder::new(RecorderCfg, 1, 4, &HashMap::new());
        let mut single = CausalLm { tag_examples: true, ..examples_objective(&[4; 3], 4) };
        for _ in 0..8 {
            let probed = Objective::<Recorder>::loss_probe(&mut single, &one, &mut rng);
            let evaluated = Objective::<Recorder>::eval(&mut single, &one, &mut rng, 1).unwrap();
            let named = one.named.borrow();
            let (probe, eval) = (&named[named.len() - 2], &named[named.len() - 1]);
            assert_eq!((probe.0, eval.0), (Split::Train, Split::Val));
            assert_eq!(probed, 10.0 + probe.1[0].expect("a probe row is an example") as f32, "the example named is the one in the row");
            assert_eq!(evaluated, 10.0 + eval.1[0].expect("a held-out row is an example") as f32);
        }

        let plain = Recorder::new(RecorderCfg, 2, 4, &HashMap::new());
        let mut untagged = examples_objective_batched(&[4; 3], 4, 2);
        Objective::<Recorder>::begin(&mut untagged, 7, 0);
        Objective::<Recorder>::micro_steps(&mut untagged, &plain, &mut rng, 1);
        assert!(plain.named.borrow().is_empty());
    }

    /// A dataset with images is not loaded by a trainer that would drop them.
    #[test]
    fn only_a_trainer_that_reads_images_loads_a_dataset_that_has_them() {
        let dir = tmp("images");
        let mut split = data::chat::EncodedSplit::default();
        split.push_with_media(&[1, 2, 3], &[false, false, true], &[b"img".as_slice().into()]);
        for name in ["train", "val"] {
            data::chat::write_split(&dir, name, &split).unwrap();
        }
        std::fs::write(dir.join("meta.json"), data::binio::Meta::vocab_only(8)).unwrap();
        let opts = FitOpts { batch_size: 1, block_size: 4, ..Default::default() };
        let err = load_dataset_with_itos(&dir, &opts).map(|_| ()).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::Unsupported);
        assert!(err.to_string().contains("train split holds images"), "{err}");
        load_dataset_with_images(&dir, &opts).expect("a trainer that reads images loads it");
        data::chat::write_split(&dir, "train", &data::chat::EncodedSplit::default()).unwrap();
        data::chat::write_split(&dir, "val", &data::chat::EncodedSplit::default()).unwrap();
    }

    /// A fresh scratch directory, removed when the returned guard drops (also when the test panics).
    fn tmp(name: &str) -> brain_testutil::Scratch {
        brain_testutil::Scratch::dir(&format!("brain-model-train-load-{name}"))
    }

    /// The exact defect a real `brain qwen finetune --lora` run hit: a
    /// dataset shorter than `block_size` used to load without error and then
    /// panic much later, deep in `TokenDataset::sample_start`, with a
    /// `data.len() - block_size - 1` usize underflow surfacing as a bizarre
    /// "index out of bounds" on a near-u64::MAX index -- nothing about that
    /// message points back at "your dataset is too small." `load_dataset`
    /// must instead reject it right here, by name, at the point this data
    /// enters the training loop.
    #[test]
    fn load_dataset_rejects_a_train_split_shorter_than_block_size_instead_of_panicking_later() {
        let dir = tmp("train-too-short");
        let tokens: Vec<u32> = (0..10).collect(); // 10 tokens, block_size will be 64
        binio::write_u32_bin(&dir.join("train.u32.bin"), &tokens).unwrap();
        binio::write_u32_bin(&dir.join("val.u32.bin"), &[]).unwrap();
        std::fs::write(dir.join("meta.json"), Meta::vocab_only(32)).unwrap();

        let opts = FitOpts { block_size: 64, ..Default::default() };
        let Err(err) = load_dataset(&dir, &opts) else { panic!("expected an error for a too-short train split") };
        let msg = err.to_string();
        assert!(msg.contains("train"), "{msg}");
        assert!(msg.contains("10"), "{msg}");
        assert!(msg.contains("64"), "{msg}");
    }

    /// A chat/tool-call dataset (token mask + `<|endoftext|>` separators) must
    /// load one example per row. Packed into a shared window instead, short
    /// instruction-tuning examples see each other's answers: with 42-token
    /// examples and a 1024-token row, two dozen question/answer pairs share a
    /// row and half of them find their own answer already written out earlier
    /// in it. The model can then drive train AND held-out loss to near zero by
    /// copying, and both numbers stop predicting anything about answering one
    /// question with nothing else in context.
    #[test]
    fn a_masked_chat_dataset_loads_one_example_per_row() {
        let dir = tmp("chat-one-per-row");
        // Four 4-token examples - two prompt tokens, two supervised - in a
        // 64-id vocabulary, indexed out of band.
        let mut split = data::chat::EncodedSplit::default();
        for e in 0..4u32 {
            split.push(&[e * 10, e * 10 + 1, e * 10 + 2, e * 10 + 3], &[false, false, true, true]);
        }
        data::chat::write_split(&dir, "train", &split).unwrap();
        data::chat::write_split(&dir, "val", &split).unwrap();
        std::fs::write(dir.join("meta.json"), Meta::vocab_only(64)).unwrap();

        // A row twice the length of an example: the old stream-window sampler
        // would have filled the rest of it with the following examples.
        let opts = FitOpts { block_size: 10, batch_size: 8, ..Default::default() };
        let (train, _val, cfg, _vocab) = load_dataset(&dir, &opts).expect("load");
        assert_eq!(train.example_count(), Some(4), "example boundaries must be recovered");

        let mut rng = data::rng::Rng::new(data::rng::random_seed());
        for _ in 0..20 {
            let (x, y) = train.get_batch(&cfg, &mut rng);
            for b in 0..cfg.batch_size {
                let row = &x[b * 10..(b + 1) * 10];
                let base = row[0];
                assert_eq!(&row[..4], &[base, base + 1, base + 2, base + 3], "row {row:?} is not one example");
                // The example's last token predicts nothing, and past it the
                // row is padding, which is never a target.
                for t in 3..10 {
                    assert_eq!(y[b * 10 + t], data::loader::IGNORE, "row {row:?} supervises position {t}");
                }
            }
        }
    }

    /// Writes a two-split masked chat dataset (four 4-token examples per split).
    fn masked_chat_dir(label: &str) -> brain_testutil::Scratch {
        let dir = tmp(label);
        let mut split = data::chat::EncodedSplit::default();
        for e in 0..4u32 {
            split.push(&[e * 10, e * 10 + 1, e * 10 + 2, e * 10 + 3], &[false, false, true, true]);
        }
        data::chat::write_split(&dir, "train", &split).unwrap();
        data::chat::write_split(&dir, "val", &split).unwrap();
        std::fs::write(dir.join("meta.json"), Meta::vocab_only(64)).unwrap();
        dir
    }

    /// A supervision mask that is present but cannot be used must refuse
    /// before the first step: falling back to unmasked training would
    /// silently supervise prompt tokens.
    #[test]
    fn a_mask_of_the_wrong_length_refuses_instead_of_training_unmasked() {
        for split in ["train", "val"] {
            let dir = masked_chat_dir(&format!("mask-length-{split}"));
            let path = dir.join(format!("{split}.mask.bin"));
            let mut mask = std::fs::read(&path).unwrap();
            mask.pop();
            std::fs::write(&path, mask).unwrap();
            let opts = FitOpts { block_size: 10, batch_size: 2, ..Default::default() };
            let Err(err) = load_dataset(&dir, &opts) else { panic!("a {split} mask one byte short must be refused") };
            assert!(err.to_string().contains(&format!("{split}.mask.bin")), "{err}");
        }
    }

    #[test]
    fn an_unreadable_mask_refuses_instead_of_training_unmasked() {
        let dir = masked_chat_dir("mask-unreadable");
        // A directory where the file belongs: present, but not readable as a mask.
        let path = dir.join("train.mask.bin");
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let opts = FitOpts { block_size: 10, batch_size: 2, ..Default::default() };
        assert!(load_dataset(&dir, &opts).is_err());
    }

    #[test]
    fn a_split_supervised_in_only_one_of_train_and_val_refuses() {
        let opts = FitOpts { block_size: 10, batch_size: 2, ..Default::default() };
        for missing in ["train", "val"] {
            let dir = masked_chat_dir(&format!("mask-missing-{missing}"));
            std::fs::remove_file(dir.join(format!("{missing}.mask.bin"))).unwrap();
            assert!(load_dataset(&dir, &opts).is_err(), "{missing} mask missing while the other split is masked");
        }
    }

    /// An indexed example longer than the row used to fall back to windows
    /// across examples, so a supervised token could see another example.
    #[test]
    fn an_example_longer_than_the_row_refuses_instead_of_windowing_across_examples() {
        let dir = masked_chat_dir("example-too-long");
        let opts = FitOpts { block_size: 3, batch_size: 2, ..Default::default() };
        let Err(err) = load_dataset(&dir, &opts) else { panic!("a 4-token example in a 3-token row must be refused") };
        assert!(err.to_string().contains("block"), "{err}");
    }

    /// A chat dataset written before examples were indexed closed each one
    /// with Qwen's `<|endoftext|>`; it still loads one example per row.
    #[test]
    fn a_legacy_separator_dataset_still_loads_one_example_per_row() {
        let dir = tmp("chat-legacy-separator");
        let sep = data::chat::LEGACY_EXAMPLE_SEPARATOR;
        let tokens: Vec<u32> = (0..3u32).flat_map(|e| [e * 10, e * 10 + 1, e * 10 + 2, sep]).collect();
        let mask: Vec<bool> = tokens.iter().map(|&t| t != sep).collect();
        binio::write_u32_bin(&dir.join("train.u32.bin"), &tokens).unwrap();
        binio::write_mask_bin(&dir.join("train.mask.bin"), &mask).unwrap();
        binio::write_u32_bin(&dir.join("val.u32.bin"), &[]).unwrap();
        std::fs::write(dir.join("meta.json"), Meta::vocab_only(151936)).unwrap();
        let opts = FitOpts { block_size: 8, batch_size: 2, ..Default::default() };
        let (train, ..) = load_dataset(&dir, &opts).expect("load");
        assert_eq!(train.example_count(), Some(3));
    }

    #[test]
    fn load_dataset_accepts_an_empty_validation_split_as_the_deliberate_skip_eval_signal() {
        let dir = tmp("val-empty-ok");
        let tokens: Vec<u32> = (0..100).collect();
        binio::write_u32_bin(&dir.join("train.u32.bin"), &tokens).unwrap();
        binio::write_u32_bin(&dir.join("val.u32.bin"), &[]).unwrap();
        std::fs::write(dir.join("meta.json"), Meta::vocab_only(32)).unwrap();

        let opts = FitOpts { block_size: 16, ..Default::default() };
        load_dataset(&dir, &opts).expect("an empty validation split must not be treated as too-short");
    }

    #[test]
    fn load_dataset_rejects_a_nonempty_validation_split_shorter_than_block_size() {
        let dir = tmp("val-too-short");
        let train: Vec<u32> = (0..100).collect();
        let val: Vec<u32> = (0..5).collect();
        binio::write_u32_bin(&dir.join("train.u32.bin"), &train).unwrap();
        binio::write_u32_bin(&dir.join("val.u32.bin"), &val).unwrap();
        std::fs::write(dir.join("meta.json"), Meta::vocab_only(32)).unwrap();

        let opts = FitOpts { block_size: 16, ..Default::default() };
        let Err(err) = load_dataset(&dir, &opts) else { panic!("expected an error for a too-short validation split") };
        assert!(err.to_string().contains("validation"), "{err}");
    }

    #[test]
    fn a_published_commit_is_what_a_resume_verifies() {
        let dir = tmp("commit");
        let weights = dir.join("weights.bin");
        std::fs::write(&weights, b"weights").unwrap();
        let identity = CheckpointIdentity { job: "job", plan: "plan" };
        publish_commit(identity, &weights, 3, 2).unwrap();
        verify_resume(identity, &weights, 2).unwrap();

        // Another plan, another world, or altered bytes are all refused.
        assert!(verify_resume(CheckpointIdentity { job: "job", plan: "other" }, &weights, 2).is_err());
        assert!(verify_resume(identity, &weights, 4).is_err());
        std::fs::write(&weights, b"altered").unwrap();
        assert!(verify_resume(identity, &weights, 2).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_distributed_state_carries_its_world_and_resumes_only_in_the_same_world() {
        let dir = tmp("world-identity");
        let identity = serde_json::json!({ "run": 1 });
        let opts = FitOpts { steps: 4, eval_interval: 0, ..Default::default() };
        // One `world`-rank run over `steps` of `opts`, rank r keeping its state in `state<r>`; the AdamW step indices
        // each rank applied, or the first rank's error.
        let run = |world: usize, stop_after: u32| -> Result<Vec<Vec<u32>>, String> {
            let coll = crate::HostCollective::new(world);
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..world)
                    .map(|rank| {
                        let (coll, dir, identity, opts) = (Arc::clone(&coll), &dir, identity.clone(), &opts);
                        scope.spawn(move || {
                            let state = dir.join(format!("state{rank}"));
                            let model = Recorder::new(RecorderCfg, 1, 1, &HashMap::new());
                            let indices = std::rc::Rc::clone(&model.indices);
                            let mut stop = |s: &StepReport| s.step < stop_after;
                            let control = FitControl { on_step: Some(&mut stop), state: Some(&state), identity, ..Default::default() };
                            let sync = GradSync { collective: &*coll, rank, checkpoint: None, observer: None };
                            fit_controlled_sharded(model, Verdicts(Default::default()), opts, None, control, Some(sync), None).map_err(|e| e.to_string())?;
                            let applied = indices.borrow().clone();
                            Ok(applied)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().expect("a rank's thread")).collect()
            })
        };
        // The caller names no world size: the run records it itself.
        assert_eq!(run(2, 2).expect("first half"), vec![vec![1, 2]; 2]);
        assert_eq!(run(2, 4).expect("the same world resumes"), vec![vec![3, 4]; 2]);
        // A state written by a two-rank job is not resumed by a one-rank one: rank 0's committed generations name
        // a world of two.
        let err = run(1, 4).expect_err("a different world must be refused");
        assert!(err.contains("over 2 ranks") && err.contains("over 1"), "the refusal names both worlds: {err}");
        // A caller that names a world size must name the group's.
        let coll = crate::HostCollective::new(1);
        let sync = GradSync { collective: &*coll, rank: 0, checkpoint: None, observer: None };
        let state = dir.join("named");
        let control = FitControl { state: Some(&state), identity: serde_json::json!({ "run": 1, "world_size": 3 }), ..Default::default() };
        let err = fit_controlled_sharded(Recorder::new(RecorderCfg, 1, 1, &HashMap::new()), Verdicts(Default::default()), &opts, None, control, Some(sync), None).err().expect("a contradictory world size");
        assert!(err.to_string().contains("world size"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A token corpus of `docs` (each `(length, domain)`), document `d`'s token `t` being `1000 * (d + 1) + t`, as a
    /// training dataset of document windows; the scratch directory holds the corpus for the dataset's life.
    fn corpus_dataset(name: &str, docs: &[(usize, &str)], cfg: &BatchConfig) -> (brain_testutil::Scratch, TokenDataset) {
        const TOKENIZER: &str = "sha256:3333333333333333333333333333333333333333333333333333333333333333";
        let root = brain_testutil::Scratch::dir(&format!("brain-model-corpus-{name}"));
        let spec = data::token_shard::CorpusSpec { tokenizer: TOKENIZER.to_string(), vocab_size: 70_000, domains: vec!["web".to_string(), "code".to_string()], shard_tokens: 16 };
        let mut w = data::token_shard::CorpusWriter::create(&root.join("c"), spec).unwrap();
        for (d, &(len, domain)) in docs.iter().enumerate() {
            let tokens: Vec<u32> = (0..len).map(|t| (1000 * (d + 1) + t) as u32).collect();
            w.push_document(data::token_shard::source_digest(&d.to_le_bytes()), domain, &tokens).unwrap();
        }
        w.finish().unwrap();
        let corpus = data::token_shard::TokenCorpus::open(&root.join("c"), TOKENIZER).unwrap();
        let ds = TokenDataset::from_corpus(std::sync::Arc::new(corpus), 0, cfg);
        (root, ds)
    }

    const MIXED_DOCS: [(usize, &str); 9] = [(9, "web"), (9, "code"), (9, "web"), (9, "web"), (9, "code"), (9, "web"), (9, "web"), (9, "code"), (9, "web")];

    fn mixture_objective(name: &str, web: f64, exhaustion: Exhaustion) -> (brain_testutil::Scratch, CausalLm) {
        let cfg = BatchConfig { batch_size: 1, block_size: 4, ..Default::default() };
        let (root, train) = corpus_dataset(name, &MIXED_DOCS, &cfg);
        let (_, val) = corpus_dataset(&format!("{name}-val"), &MIXED_DOCS[..2], &cfg);
        let obj = CausalLm::mixture(train, val, cfg, None, &[("web".to_string(), web), ("code".to_string(), 1.0)], exhaustion).expect("a valid mixture");
        (root, obj)
    }

    /// A mixture run below the objective replays exactly from its saved cursor: the resumed run draws the windows the
    /// uninterrupted run draws, and the ledger reports the requested share beside the delivered one.
    #[test]
    fn a_mixture_run_resumed_from_its_cursor_draws_what_the_uninterrupted_run_draws() {
        let seed = data::rng::random_seed();
        let draws = |stop: Option<u32>| -> (Vec<u32>, CausalLm) {
            let (_root, mut obj) = mixture_objective("replay", 3.0, Exhaustion::Repeat);
            let model = Recorder::new(RecorderCfg, 1, 4, &HashMap::new());
            Objective::<Recorder>::begin(&mut obj, seed, 0);
            let mut rng = Rng::random();
            let Some(stop) = stop else {
                Objective::<Recorder>::micro_steps(&mut obj, &model, &mut rng, 24);
                let seen = model.drawn.borrow().clone();
                return (seen, obj);
            };
            Objective::<Recorder>::micro_steps(&mut obj, &model, &mut rng, stop);
            let cursor = Objective::<Recorder>::cursor(&obj).expect("a mixture run keeps its position");
            let (_root2, mut resumed) = mixture_objective("replay-resumed", 3.0, Exhaustion::Repeat);
            Objective::<Recorder>::restore_cursor(&mut resumed, &cursor).expect("restores");
            Objective::<Recorder>::begin(&mut resumed, seed, u64::from(stop));
            Objective::<Recorder>::micro_steps(&mut resumed, &model, &mut rng, 24 - stop);
            let seen = model.drawn.borrow().clone();
            (seen, resumed)
        };
        let (straight, obj) = draws(None);
        for stop in [1, 7, 13] {
            let (resumed, again) = draws(Some(stop));
            assert_eq!(resumed, straight, "resumed after {stop} batches");
            assert_eq!(Objective::<Recorder>::exposure(&again), Objective::<Recorder>::exposure(&obj), "the ledger resumes with the stream");
        }
        let exposure = Objective::<Recorder>::exposure(&obj).expect("a ledger");
        let web = &exposure.domains[0];
        assert_eq!((web.name.as_str(), web.requested_share), ("web", Some(0.75)));
        assert!((web.delivered_share - 0.75).abs() <= 4.0 / exposure.loss_tokens as f64 + 1e-12, "web delivered {} of the loss tokens for a request of 0.75", web.delivered_share);
        // Every window is one document's: its first target is a token of a single document, never a mix.
        assert!(straight.iter().all(|&t| (1000..10_000).contains(&t) && t % 1000 < 9));
    }

    /// A mixture whose domain runs out under the `error` policy stops the run naming the domain; the step that found
    /// it out drew padding and is not applied.
    #[test]
    fn a_mixture_that_runs_out_under_the_error_policy_aborts_naming_the_domain() {
        // Equal weights: the three code documents' six windows run out before the web documents' twelve.
        let (_root, mut obj) = mixture_objective("exhaust", 1.0, Exhaustion::Error);
        let model = Recorder::new(RecorderCfg, 1, 4, &HashMap::new());
        Objective::<Recorder>::begin(&mut obj, data::rng::random_seed(), 0);
        let mut rng = Rng::random();
        for step in 0..40 {
            Objective::<Recorder>::micro_step(&mut obj, &model, &mut rng);
            match Objective::<Recorder>::step_verdict(&mut obj) {
                StepVerdict::Apply => continue,
                StepVerdict::Abort(e) => {
                    assert!(e.to_string().contains("\"code\""), "the refusal names the domain: {e}");
                    assert_eq!(step, 13, "aborted at the seventh code draw (draws alternate web, code), every code window drawn once before");
                    return;
                }
                StepVerdict::Skip(why) => panic!("an exhausted mixture is not skipped silently: {why}"),
            }
        }
        panic!("the code domain never ran out");
    }

    /// The ledger accounts for every supervised token: forwarded, trained, applied or discarded, unique, per domain and
    /// per document, and the totals agree with each other.
    #[test]
    fn the_exposure_ledger_accounts_for_every_trained_token() {
        let cfg = BatchConfig { batch_size: 2, block_size: 4, ..Default::default() };
        let docs = [(9usize, "web"), (3, "code"), (1, "web"), (6, "web")];
        let (_root, train) = corpus_dataset("ledger", &docs, &cfg);
        let (_root2, val) = corpus_dataset("ledger-val", &docs[..1], &cfg);
        let mut obj = CausalLm::new(train, val, cfg.clone(), None);
        let model = Recorder::new(RecorderCfg, 2, 4, &HashMap::new());
        Objective::<Recorder>::updates_applied(&mut obj, 0);
        Objective::<Recorder>::begin(&mut obj, data::rng::random_seed(), 0);
        let mut rng = Rng::random();
        // Documents of 9, 3, 1 and 6 tokens hold 8, 2, 0 and 5 targets in 2, 1, 0 and 2 windows: 13 web, 2 code.
        for applied in [1, 1, 2] {
            Objective::<Recorder>::micro_steps(&mut obj, &model, &mut rng, 2);
            Objective::<Recorder>::updates_applied(&mut obj, applied);
        }
        let ledger = Objective::<Recorder>::exposure_ledger(&obj).expect("a ledger");
        let t = &ledger.totals;
        assert!(t.complete);
        assert_eq!(t.forwarded_tokens, 3 * 2 * 2 * 4, "three steps of two micro-batches of two rows of four");
        assert_eq!(t.update_tokens + t.discarded_tokens, t.loss_tokens);
        assert!(t.discarded_tokens > 0 && t.update_tokens > 0, "the second step was not applied: {t:?}");
        assert_eq!(ledger.documents.iter().sum::<u64>(), t.loss_tokens, "the documents' tokens are the loss tokens");
        assert_eq!(ledger.documents[2], 0, "a one-token document trains nothing");
        assert_eq!(t.unique_tokens, Some(15), "twelve windows over five cover every trainable target");
        assert_eq!((t.domains[0].trainable_tokens, t.domains[1].trainable_tokens), (13, 2));
        assert_eq!(t.domains.iter().map(|d| d.loss_tokens).sum::<u64>(), t.loss_tokens);
        assert!((t.domains[0].epochs - t.domains[0].loss_tokens as f64 / 13.0).abs() < 1e-12);
    }
}
