// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for fine-tuning open-weight language
// models of any architecture through one training stack, for its clients. If
// your team needs expertise in wiring a new model family into full-parameter,
// adapter and preference training then you can procure our services by sending
// an email to info@swedishembedded.com.

//! The seam between the generic fine-tuners and a model family.
//!
//! A fine-tuner (full-parameter, LoRA, preference) is written once, over
//! [`Model`]: it owns the data, the objective, the schedule and the loop
//! ([`crate::fit_controlled`]). A model family contributes only what it alone
//! knows, by implementing [`ChatTrainer`]:
//!
//! * how to open a checkpoint and build the model for training (placement,
//!   frozen-base tier, adapter layout), and
//! * how to write what training produced (an adapter, a checkpoint directory).
//!
//! The family hands the model it built to a [`ModelFit`] visitor instead of
//! returning it, so a family whose trainable model has more than one concrete
//! type (one card or a pipeline of cards) needs no enum the generic code would
//! have to name: the visitor is instantiated once per type. Adding a family is
//! one [`ChatTrainer`] impl; nothing here, in `rl` or in the SDK names it.
//!
//! The optimizer state of a full fine-tune is chosen by [`OptimizerState`], where
//! its moments live, and [`crate::FitOpts::precision`], the format of everything a
//! run stores: both are passed to the model's builder, which refuses a choice it
//! does not run.

use std::path::{Path, PathBuf};

use gpu_core::select::Dtype;

use crate::ops::TierPolicy;
use crate::train::{causal_lm, load_dataset_with_itos, FitControl, FitOpts, FitReport};
use crate::Model;

/// Where the AdamW moments of a full-parameter run live.
///
/// The precision of the moments is the run's [`crate::FitOpts::precision`]; fp32 unless a run says otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizerState {
    /// On the device beside the weights and gradients.
    Device,
    /// In system RAM, only weights and gradients on the device.
    HostOffload,
}

impl OptimizerState {
    /// Run `build` (a model's construction) with this state selected.
    pub fn scope<R>(self, build: impl FnOnce() -> R) -> R {
        crate::offload::with_adam_offloaded(self == OptimizerState::HostOffload, build)
    }
}

/// A training run over whichever concrete [`Model`] a family builds.
pub trait ModelFit {
    /// Train `model` and hand it back with the run's report.
    fn fit<M: Model>(&mut self, model: M) -> std::io::Result<(FitReport, M)>;
}

/// Wall-clock stage timer printed under `--kernel-profile`, for callers that do not depend on `gpu-core`.
pub use gpu_core::profile::stage_time;

/// Next-token cross-entropy over a prepared dataset: the supervised fine-tune.
pub struct CausalLmFit<'a, 'c> {
    /// The prepared dataset directory ([`data::chat::prepare_chat_samples`]).
    pub dir: &'a Path,
    pub opts: &'a FitOpts,
    /// Where the finished (and best, when selecting) model is written, if anywhere.
    pub out: Option<&'a Path>,
    /// Consumed by the one run this value performs.
    pub control: Option<FitControl<'c>>,
}

impl ModelFit for CausalLmFit<'_, '_> {
    fn fit<M: Model>(&mut self, model: M) -> std::io::Result<(FitReport, M)> {
        let control = self.control.take().ok_or_else(|| std::io::Error::other("a CausalLmFit trains one model"))?;
        let (train, val, bcfg, _vocab, itos) = load_dataset_with_itos(self.dir, self.opts)?;
        match &self.opts.mixture {
            Some(mixture) => crate::fit_controlled(model, crate::causal_lm_mixture::<M>(train, val, bcfg, itos, &mixture.weights, mixture.exhaustion)?, self.opts, self.out, control),
            None => crate::fit_controlled(model, causal_lm::<M>(train, val, bcfg, itos), self.opts, self.out, control),
        }
    }
}

/// Held-out scoring around any run: each prepared set in `held_out` is scored on the model the trainer builds before
/// the first step (the base's loss, unless the run `continuing` an adapter, whose starting point is not the base) and
/// on the model the run returns, over the supervised positions training itself supervises
/// ([`crate::score_base`], [`crate::score_tuned`]). It scores on the resident model because a second copy of a large
/// base does not fit beside it.
pub struct ScoredFit<'a, F> {
    inner: &'a mut F,
    held_out: &'a [&'a Path],
    opts: &'a FitOpts,
    continuing: bool,
    sync: Option<crate::GradSync<'a>>,
    scored: Vec<crate::ScoredSet>,
}

impl<'a, F: ModelFit> ScoredFit<'a, F> {
    /// Score `held_out` around the run `inner` performs; in a data-parallel run (`sync`, the group the run reduces
    /// over) rank 0 scores and every rank gets its numbers ([`crate::score_base`]).
    pub fn new(inner: &'a mut F, held_out: &'a [&'a Path], opts: &'a FitOpts, continuing: bool, sync: Option<crate::GradSync<'a>>) -> ScoredFit<'a, F> {
        ScoredFit { inner, held_out, opts, continuing, sync, scored: Vec::new() }
    }

    /// One score per held-out set, in the order given (the tuned loss is `None` for an interrupted run).
    pub fn into_scored(self) -> Vec<crate::ScoredSet> {
        self.scored
    }
}

impl<F: ModelFit> ModelFit for ScoredFit<'_, F> {
    fn fit<M: Model>(&mut self, model: M) -> std::io::Result<(FitReport, M)> {
        self.scored = crate::score_base(&model, self.held_out, self.opts, self.continuing, self.sync.as_ref())?;
        let (report, model) = self.inner.fit(model)?;
        if !report.interrupted {
            crate::score_tuned(&model, self.held_out, self.opts, &mut self.scored, self.sync.as_ref())?;
        }
        Ok((report, model))
    }
}

/// A full-parameter fine-tune of the checkpoint at `base` on the prepared
/// dataset in `dir`, written to `out`: every weight trains in fp32 with the
/// moments where `state` says and in the format `opts.precision` names. Always a fresh start from `base`; a run stopped
/// by `control` writes nothing (the optimizer state a resume needs is three
/// times the model), so the report says it was interrupted and `out` is left
/// absent.
pub fn fit_full<T: ChatTrainer>(base: &Path, dir: &Path, opts: &FitOpts, out: &Path, state: OptimizerState, control: FitControl<'_>) -> std::io::Result<FitReport> {
    let mut fit = CausalLmFit { dir, opts, out: Some(out), control: Some(control) };
    fit_full_with::<T>(base, opts, state, out, &mut fit).map(|(report, _)| report)
}

/// The full-parameter build of the checkpoint at `base` trained through `fit`, whatever objective it runs: every
/// weight in fp32 (or the run's resident format) with the moments where `state` says, on the cores next to the card.
/// [`fit_full`] runs the supervised loss through it; a policy-gradient run over the base's own weights runs its
/// objective through it. `fit` writes the finished model to `out`; an interrupted run leaves none there.
pub fn fit_full_with<T: ChatTrainer>(base: &Path, opts: &FitOpts, state: OptimizerState, out: &Path, fit: &mut impl ModelFit) -> std::io::Result<(FitReport, T::Trained)> {
    T::TRAIN_PRECISION.check(&opts.precision).map_err(|why| std::io::Error::new(std::io::ErrorKind::Unsupported, why))?;
    let resident = opts.resident_config().map_err(std::io::Error::other)?;
    // The host half of the run (decoding the base, the optimizer update, every transfer) works next to the card.
    let near = gpu_core::devices::selected_device().and_then(|card| gpu_core::devices::host_cores_near(card.index)).unwrap_or_default();
    if gpu_core::profile::enabled() {
        eprintln!("host threads: {} cores next to the card", near.len());
    }
    let (report, trained) = backend_cpu::par::with_cores(&near, || match &resident {
        // f32 layers stream through the plain build: the fit loop hands the request to `Model::set_resident`.
        Some(resident) if resident.value == crate::resident_ft::ResidentValue::F32 => T::train_full(base, opts, state, fit),
        Some(resident) => T::train_full_resident(base, opts, resident, fit),
        None => T::train_full(base, opts, state, fit),
    })?;
    if report.interrupted {
        // fit_controlled does not write an interrupted run's model; make sure
        // a periodic save did not leave a partial one under the final name.
        let _ = std::fs::remove_file(out);
    }
    Ok((report, trained))
}

/// A resident low-precision full-parameter fine-tune of the checkpoint at `base` on the prepared dataset in
/// `dir`, written to `out` as the family's brain checkpoint (from the master copies): the linears train as
/// bf16 or FP8 weights resident on the device with their master and optimizer state off it
/// ([`crate::resident_ft`]), the rest in fp32. Hands the trained model back so the caller can export it in the
/// chosen format. Like [`fit_full`], always a fresh start from `base` (resume is through `control`'s state).
pub fn fit_full_resident<T: ChatTrainer>(
    base: &Path,
    dir: &Path,
    opts: &FitOpts,
    out: &Path,
    resident: &crate::resident_ft::ResidentFtConfig,
    control: FitControl<'_>,
) -> std::io::Result<(FitReport, T::Trained)> {
    let mut fit = CausalLmFit { dir, opts, out: Some(out), control: Some(control) };
    let (report, trained) = T::train_full_resident(base, opts, resident, &mut fit)?;
    if report.interrupted {
        let _ = std::fs::remove_file(out);
    }
    Ok((report, trained))
}

/// Where a LoRA adapter starts and its shape.
#[derive(Clone, Copy, Debug)]
pub struct LoraRequest<'a> {
    pub rank: u32,
    pub alpha: f32,
    /// An adapter file whose factors training continues; `None`: a fresh
    /// zero-delta adapter drawn from the run's seed.
    pub continue_from: Option<&'a Path>,
    /// How the frozen base is held on the device, per linear: every tier it
    /// names is one of the trainer's [`ChatTrainer::LORA_BASES`]. The generic
    /// fine-tuners refuse any other before a checkpoint is opened
    /// ([`LoraRequest::checked`]).
    pub base: &'a TierPolicy,
    /// Base tensors to train in full beside the factors and carry in the adapter file (PEFT's `modules_to_save`),
    /// by leaf, name or group as the family resolves them ([`ChatTrainer::MODULES_TO_SAVE`]). Empty: factors only.
    pub modules_to_save: &'a [String],
}

impl<'a> LoraRequest<'a> {
    /// The base policy, if `T` can hold every tier it names.
    pub fn checked<T: ChatTrainer>(&self) -> std::io::Result<&'a TierPolicy> {
        for tier in self.base.dtypes() {
            T::LORA_BASES.check(tier).map_err(|why| std::io::Error::new(std::io::ErrorKind::Unsupported, why))?;
        }
        Ok(self.base)
    }

    /// The one base tier of a family that holds its frozen base uniformly: a
    /// mixed base is refused by name, never held at one of its tiers.
    pub fn checked_uniform<T: ChatTrainer>(&self) -> std::io::Result<Dtype> {
        let policy = self.checked::<T>()?;
        policy.uniform_dtype().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::Unsupported, format!("{}: a mixed LoRA base ({}) is not supported; hold the base at one tier", T::LORA_BASES.model, policy.describe()))
        })
    }
}

/// What an adapter file records about where it came from.
pub struct AdapterLineage<'a> {
    pub card_id: &'a str,
    pub base_id: &'a str,
    pub dataset_id: Option<&'a str>,
    pub provenance: Option<checkpoint::st::TrainingProvenance>,
}

/// A model family's fine-tuning entry points. See the module docs.
pub trait ChatTrainer {
    /// What a run hands back (the model, or a wrapper that can save it).
    type Trained;

    /// The frozen-base formats [`Self::train_lora`] can hold the base in.
    const LORA_BASES: crate::policy::TrainBases;

    /// What of [`crate::TrainPrecision`] this family's full fine-tune runs. A request outside it is refused by
    /// [`fit_full`] before anything is opened, naming the family and the key.
    const TRAIN_PRECISION: crate::TrainPrecisionSupport;

    /// The weights file or directory to open for the base the caller named:
    /// `weights` is the resolved file, `model_dir` the directory it lives in.
    fn checkpoint_path(weights: &Path, model_dir: &Path) -> PathBuf;

    /// Whether [`Self::preference_margins`] scores pairs after the run from the
    /// exported adapter. A family that does not is scored on the resident
    /// model instead (reference = the model the run starts from).
    const SCORES_EXPORTED_PAIRS: bool = false;

    /// The weight formats this family's serving engine holds a linear in, one
    /// linear at a time (a per-leaf `--weight-format`). A precision search
    /// offers only these, so every plan it accepts can be served, and measures
    /// them through [`Self::serving_engine`], which a family declaring any must
    /// offer. Empty (the default): the family serves no per-leaf policy.
    const SERVED_WEIGHTS: &'static [Dtype] = &[];

    /// Whether [`Self::train_lora`] and [`Self::train_full`] cut the model into the stage count
    /// [`FitOpts::stages`] asks for. A family that lays itself out (or never does) refuses a request above zero.
    const PIPELINED: bool = false;

    /// Whether [`Self::train_lora`] runs the clipped policy-gradient objective of
    /// `rl::fit::PolicyGradientFit` on rollout records (the objective is written over [`crate::Model`], so a family
    /// whose trainable model carries [`crate::training::TokenObjectives`] declares it). A request for it is refused by name
    /// before the base is read where this is false.
    const POLICY_GRADIENT: bool = false;

    /// Whether [`Self::train_lora`] trains the base tensors a request names in `modules_to_save` in full beside the
    /// factors and saves them with the adapter. A request for it is refused by name where this is false.
    const MODULES_TO_SAVE: bool = false;

    /// Whether the held-out record sets of a run are scored on the resident model before the first step and after the
    /// last ([`ScoredFit`]). A request for it is refused by name where this is false.
    const SCORES_HELD_OUT: bool = false;

    /// Whether this family's model takes native sparse attention training ([`crate::Model::enable_native_sparse_attention`]).
    /// A request for it is refused by name before the base is read where this is false.
    const NATIVE_SPARSE: bool = false;

    /// Whether this family's model chooses its depth by exit gates and so takes an exit-entropy weight
    /// ([`crate::Model::set_exit_entropy`]); the trainers' default weight applies only where this is true.
    const EXIT_GATES: bool = false;

    /// The trainer builds a looped model forced to fewer passes on request ([`FitOpts::loop_passes`]); a run that asks
    /// a trainer without it is refused by name before anything is read.
    const LOOP_FORCING: bool = false;

    /// The trained model skips the LM-head chunks holding no supervised token on request ([`FitOpts::head_skipping`],
    /// [`crate::Model::enable_head_skipping`]); a run that asks a trainer without it is refused by name before anything
    /// is read.
    const HEAD_SKIPPING: bool = false;

    /// The trained model splits its routed experts over an expert group on request ([`FitOpts::expert_parallel`],
    /// [`crate::Model::set_expert_parallel`]); a run that asks a trainer without it is refused by name before anything
    /// is read.
    const EXPERT_PARALLEL: bool = false;

    /// The research options the checkpoint at `open` builds into the model (a looped decoder's arrangement and
    /// cross-loop memory, a decoder's residual-stream width or attention scale), each by its configuration name, as a
    /// run states them in its resolved settings; an empty object (the default) for a family with none.
    fn build_options(_open: &Path) -> Result<serde_json::Value, String> {
        Ok(serde_json::json!({}))
    }

    /// The vocabulary of the checkpoint at `open`.
    fn vocab(open: &Path) -> Result<usize, String>;

    /// `(parameters, layers, model width)` of the checkpoint at `open`: what a caller sizes the frozen base at each of
    /// [`Self::LORA_BASES`] by to choose one automatically. `None` (the default) declares no shape: a caller then
    /// trains at the base it was asked for, or its default.
    fn base_shape(_open: &Path) -> Result<Option<(u64, u64, u64)>, String> {
        Ok(None)
    }

    /// The device demands of a LoRA run of `rank` over the checkpoint at `open`, with steps of `tokens` tokens, on a
    /// card of `card_bytes`, for a family that plans its own placement on the card (its base held as the release
    /// stores it, the layers resident or streamed); with a description of the plan. What a caller reserves before the
    /// run is placed. `None` (the default): the caller sizes the base by [`Self::base_shape`] at a tier of
    /// [`Self::LORA_BASES`].
    fn lora_demands(_open: &Path, _rank: u32, _tokens: u32, _card_bytes: u64) -> Result<Option<(Vec<crate::memplan::Demand>, String)>, String> {
        Ok(None)
    }

    /// Train every parameter of the checkpoint at `base` through `fit`.
    fn train_full(base: &Path, opts: &FitOpts, state: OptimizerState, fit: &mut impl ModelFit) -> std::io::Result<(FitReport, Self::Trained)>;

    /// Train every parameter of the checkpoint at `base` with its linears resident in low precision
    /// ([`crate::resident_ft`]). A family that has not wired the resident state refuses by name.
    fn train_full_resident(_base: &Path, _opts: &FitOpts, _resident: &crate::resident_ft::ResidentFtConfig, _fit: &mut impl ModelFit) -> std::io::Result<(FitReport, Self::Trained)> {
        Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "this model family has no resident low-precision full fine-tune"))
    }

    /// Train a LoRA adapter over the frozen checkpoint at `base`.
    fn train_lora(base: &Path, lora: &LoraRequest<'_>, opts: &FitOpts, fit: &mut impl ModelFit) -> std::io::Result<(FitReport, Self::Trained)>;

    /// Write the trained adapter (never the frozen base) to `path`.
    fn save_adapter(trained: &Self::Trained, path: &Path, lineage: &AdapterLineage<'_>) -> std::io::Result<()>;

    /// Write the trained model, a brain-format file at `trained`, as a
    /// checkpoint directory at `out` the family's loaders and `brain serve`
    /// open as a base, with the tokenizer files of `tokenizer_dir`; `adapter`
    /// is folded in when given. `keep_going` is asked before each unit of work
    /// (a tensor, a chunk of a copy); once it says no the export answers
    /// `Err(CANCELLED)` and leaves no file of its own in `out`.
    fn export_checkpoint(trained: &Path, tokenizer_dir: &Path, out: &Path, adapter: Option<&Path>, keep_going: &mut dyn FnMut() -> bool) -> Result<(), String>;

    /// Whether this family starts from scratch: [`Self::init_params`] and [`Self::init_checkpoint`] are implemented. A
    /// request to create a model of a family where this is false is refused by name before anything is written.
    const FROM_SCRATCH: bool = false;

    /// The parameter count of a model of `config` (the family's `config.json` spelling, `vocab_size` included),
    /// after the family's own validation of it: what a from-scratch initialization is sized and bounded by before
    /// anything is allocated. Part of the from-scratch capability with [`Self::init_checkpoint`]; a family without
    /// it refuses by name (the default).
    fn init_params(_config: &serde_json::Value) -> Result<u64, String> {
        Err(format!("{}: no from-scratch initialization (the architecture does not declare one)", Self::LORA_BASES.model))
    }

    /// Write a randomly initialised checkpoint of `config` into the existing directory `out_dir`, in the format the
    /// family's own loaders and [`Self::train_full`] open, drawn by `init` from `seed` (the same spec and seed write
    /// the same bytes), and answer the record of the draw ([`crate::init_spec::InitManifest`], which the caller
    /// writes beside the weights). Only the weights (and, for a family whose checkpoint is a Hugging Face directory,
    /// its `config.json`): the tokenizer files are the caller's. A family without the capability refuses by name
    /// (the default).
    fn init_checkpoint(_config: &serde_json::Value, _init: &crate::init_spec::InitSpec, _seed: u64, _out_dir: &Path) -> Result<crate::init_spec::InitManifest, String> {
        Err(format!("{}: no from-scratch initialization (the architecture does not declare one)", Self::LORA_BASES.model))
    }

    /// The family's serving engine over the base at `base` with each linear
    /// at the tier `tiers` names (an `adapter` folded in when given), its
    /// fp32-weight products at `gemm` (the arithmetic the run trained at,
    /// [`FitOpts::gemm_precision`], so a served measurement differs from the
    /// trainer's by the tier and the kernels, not by a product precision the
    /// run never declared), sized for one sequence of `max_seq_len` tokens:
    /// what [`served_loss`] scores through. `None` when the family has no
    /// paged serving engine.
    fn serving_engine(_base: &Path, _tiers: &TierPolicy, _gemm: gpu_core::provider::library::GemmPrecision, _adapter: Option<&Path>, _max_seq_len: u32) -> Option<std::io::Result<Box<dyn crate::serve::PagedDecoder>>> {
        None
    }

    /// Per-pair preference margins of the adapter at `policy` against
    /// `reference` (or the base), `None` when the family does not score
    /// preference pairs. The base is held at `base`, the tier the run trained it at: a scoring pass at a wider
    /// tier than the run's costs several times the run's own forwards for numbers the run never computed.
    fn preference_margins(
        _weights: &Path,
        _reference: Option<&Path>,
        _policy: &Path,
        _pairs: &[(data::preference::EncodedTurn, data::preference::EncodedTurn)],
        _block: u32,
        _base: Dtype,
    ) -> Option<PreferenceMargins> {
        None
    }
}

/// Per-pair preference margins of a policy against a reference.
#[derive(Debug, Clone, PartialEq)]
pub struct PreferenceMargins {
    /// `(log pi(chosen) - log ref(chosen)) - (log pi(rejected) - log
    /// ref(rejected))` per scored pair, in nats, each log-probability summed
    /// over that candidate's supervised tokens only.
    pub margins: Vec<f64>,
    /// Pairs not scored because a candidate does not fit the scoring row.
    pub skipped: usize,
}

/// The file a brain-format checkpoint directory holds its weights in: the name the model store resolves a base by.
pub const BRAIN_WEIGHTS_FILE: &str = "model.brain.safetensors";

/// The [`ChatTrainer::export_checkpoint`] of a family with no Hugging Face
/// writer: a checkpoint directory holding the brain-format weights as
/// [`BRAIN_WEIGHTS_FILE`] and the tokenizer files of `tokenizer_dir`. With an
/// adapter, its `B A` is added into the weights it names (every pair must name
/// a tensor of the checkpoint) and the result is written in f32 with the
/// checkpoint's own config and card; without one the weights are copied in
/// chunks. `keep_going` is asked before each unit of the work; once it says no
/// the output is removed and the answer is `Err(CANCELLED)`.
pub fn export_brain_checkpoint(family: &str, trained: &Path, tokenizer_dir: &Path, out: &Path, adapter: Option<&Path>, keep_going: &mut dyn FnMut() -> bool) -> Result<(), String> {
    use std::io::{Read, Write};
    /// Bytes copied between two asks.
    const CHUNK: usize = 8 << 20;
    let created = !out.exists();
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    // The name the model store opens a brain checkpoint by: a directory holding it is a base `train`, `full_train`
    // and `brain serve` resolve by `<vendor>/<repo>` (under any other name the store finds no weights in it).
    let weights = out.join(BRAIN_WEIGHTS_FILE);
    let fold_weights = |adapter: &Path, keep_going: &mut dyn FnMut() -> bool| -> Result<bool, String> {
        let path = |p: &Path| p.to_str().map(str::to_string).ok_or_else(|| format!("{}: not a UTF-8 path", p.display()));
        let st = checkpoint::st::load_safetensors(&path(trained)?).map_err(|e| format!("{}: {e}", trained.display()))?;
        let mut tensors = st.tensors;
        if !keep_going() {
            return Ok(false);
        }
        crate::adapter::file::fold_adapter_into(&mut tensors, &path(adapter)?).map_err(|e| format!("{family}: folding {}: {e}", adapter.display()))?;
        if !keep_going() {
            return Ok(false);
        }
        let mut names: Vec<&String> = tensors.keys().collect();
        names.sort();
        let out_tensors: Vec<(String, Vec<u64>, Vec<f32>)> = names
            .into_iter()
            .map(|n| {
                let shape = st.shapes.get(n).map_or_else(|| vec![tensors[n].len() as u64], |s| s.iter().map(|&d| d as u64).collect());
                (n.clone(), shape, tensors[n].clone())
            })
            .collect();
        checkpoint::st::save_safetensors_with_metadata(&path(&weights)?, &out_tensors, st.metadata).map_err(|e| format!("{}: {e}", weights.display()))?;
        Ok(true)
    };
    let copy_weights = |keep_going: &mut dyn FnMut() -> bool| -> Result<bool, String> {
        let io = |e: std::io::Error| format!("{}: {e}", trained.display());
        let mut from = std::fs::File::open(trained).map_err(io)?;
        let mut to = std::fs::File::create(&weights).map_err(|e| format!("{}: {e}", weights.display()))?;
        let mut buf = vec![0u8; CHUNK];
        loop {
            if !keep_going() {
                return Ok(false);
            }
            let n = from.read(&mut buf).map_err(io)?;
            if n == 0 {
                return Ok(true);
            }
            to.write_all(&buf[..n]).map_err(|e| format!("{}: {e}", weights.display()))?;
        }
    };
    let written = match adapter {
        Some(adapter) => fold_weights(adapter, keep_going),
        None => copy_weights(keep_going),
    };
    match written {
        Ok(true) => {}
        stopped => {
            let _ = std::fs::remove_file(&weights);
            if created {
                let _ = std::fs::remove_dir(out);
            }
            return Err(stopped.err().unwrap_or_else(|| capability::failure::CANCELLED.to_string()));
        }
    }
    for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"] {
        let from = tokenizer_dir.join(f);
        if from.is_file() {
            std::fs::copy(&from, out.join(f)).map(drop).map_err(|e| format!("{}: {e}", from.display()))?;
        }
    }
    Ok(())
}

/// The held-out loss of the base at `base` with each linear at `tiers` (and
/// `adapter` applied, the products at `opts.gemm_precision`), scored through the family's serving engine
/// ([`ChatTrainer::serving_engine`]) over the validation split of the prepared
/// dataset at `dir`: what serving the policy computes, kernels and activation
/// quantization included. `None` when the family has no serving engine.
pub fn served_loss<T: ChatTrainer>(base: &Path, tiers: &TierPolicy, adapter: Option<&Path>, dir: &Path, opts: &FitOpts) -> Option<std::io::Result<f64>> {
    let rows = match crate::load_dataset(dir, opts) {
        Ok((_, val, cfg, _)) => crate::example_rows(&val, &data::loader::BatchConfig { batch_size: 1, ..cfg }),
        Err(e) => return Some(Err(e)),
    };
    let longest = rows.iter().map(|(x, _)| x.len()).max().unwrap_or(1) as u32;
    let mut engine = match T::serving_engine(base, tiers, opts.gemm_precision, adapter, longest)? {
        Ok(engine) => engine,
        Err(e) => return Some(Err(e)),
    };
    Some(crate::serve::teacher_forced_loss(&mut *engine, &rows).map_err(std::io::Error::other))
}

#[cfg(test)]
mod tests {
    use super::export_brain_checkpoint;
    use capability::{Invocation, Outcome};
    use capability_mock::cancellation::{certify, Bound};

    /// A token that fires mid-copy stops the weights copy at the next chunk and leaves neither a partial file nor the directory it made.
    #[test]
    fn a_brain_checkpoint_export_stops_at_the_next_chunk_and_leaves_nothing() {
        let dir = std::env::temp_dir().join(format!("brain-export-brain-cancel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let trained = dir.join("trained.safetensors");
        // Sparse: five chunks of zeros without writing them.
        std::fs::File::create(&trained).unwrap().set_len(40 << 20).unwrap();
        let out = dir.join("checkpoint");
        let run = |inv: &Invocation, progress: &mut dyn FnMut(capability::Progress)| {
            inv.cancel.check()?;
            export_brain_checkpoint("toy", &trained, &dir, &out, None, &mut inv.keep_going(progress, 0, "chunk"))?;
            Ok(Outcome::new())
        };
        certify("brain checkpoint export", &Invocation::new, &run, Bound::ONE_STEP);
        std::fs::remove_dir_all(&out).ok();
        let mut asks = 0;
        let err = export_brain_checkpoint("toy", &trained, &dir, &out, None, &mut || {
            asks += 1;
            asks < 3
        });
        assert_eq!(err.unwrap_err(), capability::failure::CANCELLED);
        assert!(!out.exists(), "a stopped export leaves no directory it made");
        std::fs::create_dir_all(&out).unwrap();
        let mut asks = 0;
        let err = export_brain_checkpoint("toy", &trained, &dir, &out, None, &mut || {
            asks += 1;
            asks < 3
        });
        assert_eq!(err.unwrap_err(), capability::failure::CANCELLED);
        assert_eq!(std::fs::read_dir(&out).unwrap().count(), 0, "a stopped export leaves no partial weights in a directory that was there");
        export_brain_checkpoint("toy", &trained, &dir, &out, None, &mut || true).unwrap();
        assert_eq!(std::fs::metadata(out.join(super::BRAIN_WEIGHTS_FILE)).unwrap().len(), 40 << 20);
        std::fs::remove_dir_all(&dir).ok();
    }
    /// With an adapter the exported weights are `W + B A` at the tensors it names, every other tensor and the config
    /// as they were; an adapter naming a tensor the checkpoint lacks is refused and leaves nothing behind.
    #[test]
    fn a_brain_checkpoint_export_folds_an_adapter() {
        use crate::adapter::file::{save_pairs, PairToSave};
        let dir = std::env::temp_dir().join(format!("brain-export-brain-fold-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let trained = dir.join("trained.safetensors");
        let (out_dim, inn) = (3usize, 4usize);
        let w: Vec<f32> = (0..out_dim * inn).map(|i| i as f32 * 0.5).collect();
        let other = vec![1.0f32, 2.0];
        let config = serde_json::json!({"model": "toy", "width": 4});
        checkpoint::st::save_safetensors(trained.to_str().unwrap(), &[("blocks.0.mlp.down.weight".into(), vec![3, 4], w.clone()), ("norm.weight".into(), vec![2], other.clone())], &config, None).unwrap();
        let (a, b) = (vec![1.0f32, 0.0, -1.0, 2.0], vec![0.5f32, -1.0, 2.0]);
        let adapter = dir.join("edit.safetensors");
        save_pairs(adapter.to_str().unwrap(), 1, &[PairToSave { base: "blocks.0.mlp.down.weight", leaf: "down", dims: (out_dim, inn), a: &a, b: &b }], "edit", "toy", "toy", None).unwrap();
        let out = dir.join("checkpoint");
        export_brain_checkpoint("toy", &trained, &dir, &out, Some(&adapter), &mut || true).unwrap();
        let st = checkpoint::st::load_safetensors(out.join(super::BRAIN_WEIGHTS_FILE).to_str().unwrap()).unwrap();
        let folded = &st.tensors["blocks.0.mlp.down.weight"];
        for o in 0..out_dim {
            for i in 0..inn {
                assert_eq!(folded[o * inn + i], w[o * inn + i] + b[o] * a[i], "[{o}, {i}]");
            }
        }
        assert_eq!(st.tensors["norm.weight"], other);
        assert_eq!(st.config(), config, "the checkpoint keeps its config");
        assert_eq!(st.shapes["blocks.0.mlp.down.weight"], vec![3, 4]);

        let stray = dir.join("stray.safetensors");
        save_pairs(stray.to_str().unwrap(), 1, &[PairToSave { base: "blocks.9.mlp.down.weight", leaf: "down", dims: (out_dim, inn), a: &a, b: &b }], "edit", "toy", "toy", None).unwrap();
        let elsewhere = dir.join("elsewhere");
        assert!(export_brain_checkpoint("toy", &trained, &dir, &elsewhere, Some(&stray), &mut || true).is_err());
        assert!(!elsewhere.exists(), "a refused fold leaves no directory it made");
        std::fs::remove_dir_all(&dir).ok();
    }
}
