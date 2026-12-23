// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements LoRA fine-tuning of chat models on a
// product's own conversations for its clients. If your team needs expertise
// in supervised fine-tuning and held-out evaluation of language models, you
// can procure our services by sending an email to info@swedishembedded.com.

//! [`ChatFineTune`]: LoRA fine-tuning of a Qwen3 chat model on a chat
//! dataset, and [`score_chat`]: the held-out measurement that says whether it
//! helped.
//!
//! ```no_run
//! # fn main() -> brain::Result<()> {
//! let outcome = brain::ChatFineTune::from_pretrained("/models/qwen3-0.6b/model.brain.safetensors")
//!     .dataset("train.jsonl")
//!     .held_out("held_out.jsonl")
//!     .out_dir("runs/support-1")
//!     .steps(200)
//!     .run()?;
//! if let (Some(base), Some(tuned)) = (outcome.base_score, outcome.tuned_score) {
//!     println!("held-out loss {:?} -> {:?}", base.loss, tuned.loss);
//! }
//! # Ok(()) }
//! ```
//!
//! The dataset is `generic-messages-v2` JSONL (see
//! [`crate::validate_chat_dataset`]), checked by
//! [`crate::validate_chat_dataset_for`] against the base's own tokenizer and
//! chat template before a device is claimed, and packed by
//! `data::chat::prepare_chat_samples`. Training is
//! `qwen3::finetune::finetune_lora_controlled` over `model::fit_controlled`,
//! the one training loop; scoring is `qwen3::eval::score_chat`. Nothing here
//! is a second implementation of any of them.
//!
//! **The mix.** Training draws rows in shuffled epochs (every listed row once
//! before any again, `model::train`'s epoch order) from the dataset and every
//! replay file. [`ChatFineTune::replay`] files join the
//! dataset as a plain union, or at [`ChatFineTune::replay_share`] of the
//! draws together; [`ChatFineTune::replay_at`] gives one file a share of its
//! own. A share is kept by listing each group of records as many times as
//! its share needs ([`mix_repeats`]), so a replay set many times the
//! dataset, or many times smaller, is drawn as often as asked.
//!
//! **Monitoring and selection.** With [`ChatFineTune::eval_every`] the run
//! scores a monitoring set ([`ChatFineTune::monitor`], else the held-out set)
//! as it trains and records the curve ([`ChatFineTuneOutcome::curve`]); with
//! [`ChatFineTune::keep_best`] or a [`ChatFineTune::patience`] it exports the
//! adapter of the evaluation with the lowest monitoring loss instead of the
//! last step's, and a patience stops it once that loss has not improved for
//! that many evaluations. Which step was exported, and why, is on the
//! outcome, in the training record and on the adapter's card.
//!
//! **Exact resume.** A run whose [`CancelToken`] fires stops at the next
//! step boundary and leaves its training state in the out directory:
//! weights, AdamW moments, step and batch position, and the selection so
//! far. Running the same fine-tune again continues it, and ends at the same
//! adapter an uninterrupted run would have produced. A state from a run with
//! different data, options or starting point is refused, never continued.

/// One position's teacher-forced readout, re-exported from the qwen35 model
/// crate so both scoring sides of a train-serve agreement check report the same
/// type.
pub use qwen35::score::TokenScore;

use std::path::{Path, PathBuf};

use data::chat::ChatSample;
use data::chat_template::ChatTemplate;
use data::qwen_tokenizer::QwenBpe;

use model::training::Capability;
use rl::objective::external::{PolicyGradientConfig, PolicyGradientStats};

use crate::{CancelToken, Device, Error, Result};

/// Where one run keeps its files, inside [`ChatFineTune::out_dir`].
const PREPARED_DIR: &str = "prepared";
/// What [`ChatFineTune::run_publishing`] hands each adapter to: the step count and the file, the callback's from then on.
pub type Publisher<'a> = dyn FnMut(u32, &Path) -> std::io::Result<()> + 'a;

/// Where a run writes the adapters it hands to its publisher.
const PUBLISHED_DIR: &str = "published";
const STATE_FILE: &str = "train.state";
const ADAPTER_FILE: &str = "adapter.safetensors";
const RECORD_FILE: &str = "training.json";

/// Training rows are at least this long, so a tiny dataset does not train on
/// a degenerate row.
pub(crate) const MIN_BLOCK: u32 = 64;

/// The learning rate a scoring pass's [`model::FitOpts`] carries. Scoring takes
/// no step, so the value is never applied; it is the fine-tune default's
/// neighbourhood so nothing downstream sees an unusual setting.
const SCORE_LR: f32 = 1e-4;

/// A LoRA fine-tune of a Qwen3 chat model. See this module's doc.
#[derive(Clone, Debug)]
pub struct ChatFineTune {
    base: String,
    arch: Option<String>,
    models_dir: Option<String>,
    dataset: Option<PathBuf>,
    held_out: Option<PathBuf>,
    held_out_text: Option<PathBuf>,
    monitor: Option<PathBuf>,
    replay: Vec<PathBuf>,
    replay_share: Option<f32>,
    weighted_replay: Vec<(PathBuf, f32)>,
    grad_accum: u32,
    micro_batch_rows: Option<u32>,
    strict_updates: bool,
    continue_from: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    adapter_id: Option<String>,
    rank: Option<u32>,
    alpha: Option<f32>,
    tuning: model::adapter::device::AdapterTuning,
    weight_decay: f32,
    /// The weight of the KL-to-champion term on rehearsal tokens ([`ChatFineTune::champion_beta`]).
    champion_beta: f32,
    cooldown_steps: Option<u32>,
    steps: u32,
    lr: f32,
    seed: Option<u64>,
    pub(crate) max_block: Option<u32>,
    checkpoint_every: u32,
    resume_state: Option<PathBuf>,
    eval_every: u32,
    patience: u32,
    keep_best: bool,
    evaluations_dir: Option<PathBuf>,
    cycle: u64,
    /// The training run and its epoch every adapter this run writes names ([`ChatFineTune::run_lineage`]).
    run_lineage: Option<(String, u64)>,
    device: Device,
    /// The caller has scoped this thread to its device ([`ChatFineTune::placed`]).
    placed: bool,
    bf16_base: bool,
    int8_base: bool,
    nf4_base: bool,
    f32_base: bool,
    base_format: Option<String>,
    gemm_precision: crate::GemmPrecision,
    pub(crate) thinking: bool,
    pub(crate) pack_answers: bool,
    /// What each step's backward keeps of its forward ([`ChatFineTune::activations`]); `None` is the base's own default.
    activations: Option<model::saved::SavedPolicy>,
    /// Train with the clipped policy-gradient objective on rollout records ([`ChatFineTune::policy_gradient`]).
    policy_gradient: Option<PolicyGradientConfig>,
    /// The teacher model whose scores the rollout records carry ([`ChatFineTune::distill_teacher`]).
    distill_teacher: Option<String>,
    /// This run as one rank of a data-parallel group.
    parallel: Option<crate::DataParallel>,
    /// Pipeline stages ([`ChatFineTune::stages`]).
    stages: u32,
    /// Native sparse attention training ([`ChatFineTune::native_sparse_attention`]).
    native_sparse: Option<model::NativeSparse>,
    /// Base tensors trained in full beside the adapter ([`ChatFineTune::modules_to_save`]).
    modules_to_save: Vec<String>,
    /// Train on rollout groups as they arrive instead of a dataset ([`ChatFineTune::rollout_stream`]).
    pub(crate) stream: Option<crate::rollout_stream::StreamRef>,
    /// Hand the adapter to the run's publisher every this-many steps ([`ChatFineTune::publish_every`]).
    publish_every: u32,
    /// Also hand it the adapter the run starts from, before its first step ([`ChatFineTune::publish_initial`]).
    publish_initial: bool,
}

/// The architecture a [`ChatFineTune`] trains, with the tier its frozen base
/// is held at. The one place that names a trainer: `qwen3` and `qwen35` each
/// have their own checkpoint reader and LoRA trainer over the shared
/// `model::fit_controlled` loop; every other registered architecture with a
/// chat trainer runs through that trainer's generic entry.
enum ChatFamily {
    /// Int8 over bf16 over fp32.
    Qwen3(qwen3::Dtype),
    /// NF4 over bf16 over fp32 (the 27B trains on one card only at the first two).
    Qwen35(qwen3::Dtype),
    /// The generic `model::finetune::ChatTrainer` entry of a registered architecture (Ripple, Inkling 2, ...), at one
    /// of the bases its trainer declares.
    Chat(&'static crate::chat_trainer::ChatEntry, qwen3::Dtype),
}

/// A trained LoRA, whichever trainer produced it.
enum TrainedLora {
    Qwen3(qwen3::finetune::Trained),
    Qwen35(Box<qwen35::model::Qwen35>),
    /// A family trained through the generic `model::finetune::ChatTrainer` entry: it writes its own adapter.
    Chat(crate::chat_trainer::SaveAdapter),
}

impl TrainedLora {
    fn save(self, path: &str, card_id: &str, base_id: &str, dataset_id: Option<&str>, provenance: checkpoint::st::TrainingProvenance) -> std::io::Result<()> {
        match self {
            TrainedLora::Qwen3(t) => t.save_adapter_with_lineage(path, card_id, base_id, dataset_id, Some(provenance)),
            TrainedLora::Qwen35(m) => model::adapter::file::save_model_adapter(path, &*m, card_id, base_id, dataset_id, Some(provenance)),
            TrainedLora::Chat(save) => save(Path::new(path), &model::finetune::AdapterLineage { card_id, base_id, dataset_id, provenance: Some(provenance) }),
        }
    }
}

impl ChatFamily {
    /// The family of `arch_id` with its base held as the narrowest of the flags (nf4, then int8, then
    /// bf16, else fp32), or as `format` when one is given; a format the family's trainer does not
    /// hold is refused naming the family and its supported set.
    fn of(arch_id: &str, bf16: bool, int8: bool, nf4: bool, format: Option<&str>) -> Result<ChatFamily> {
        let chat = match arch_id {
            "qwen3" | "qwen35" => None,
            other => match crate::study::arch(other)?.chat.as_ref() {
                Some(entry) => Some(entry),
                None => return Err(Error::Unsupported(model::training::Unsupported::new(other, Capability::ChatLoraFineTune))),
            },
        };
        let bases = match (arch_id, chat) {
            ("qwen3", _) => qwen3::finetune::TRAIN_BASES,
            (_, Some(entry)) => entry.lora_bases,
            _ => qwen35::base_source::TRAIN_BASES,
        };
        let dtype = match format {
            Some(_) if bf16 || int8 || nf4 => return Err(Error::InvalidRequest("ChatFineTune: base_format and the bf16_base, int8_base and nf4_base switches name the same setting; give one".to_string())),
            Some(spec) => bases.parse(spec).map_err(Error::Backend)?,
            None => {
                let narrowest = if nf4 {
                    qwen3::Dtype::NF4
                } else if int8 {
                    qwen3::Dtype::I8
                } else if bf16 {
                    qwen3::Dtype::BF16
                } else {
                    qwen3::Dtype::F32
                };
                bases.check(narrowest).map_err(|why| Error::InvalidRequest(format!("ChatFineTune: {why}")))?
            }
        };
        Ok(match (arch_id, chat) {
            ("qwen3", _) => ChatFamily::Qwen3(dtype),
            (_, Some(entry)) => ChatFamily::Chat(entry, dtype),
            _ => ChatFamily::Qwen35(dtype),
        })
    }

    /// The tier name recorded on an outcome.
    fn tier_name(&self) -> &'static str {
        match self {
            ChatFamily::Qwen3(dtype) | ChatFamily::Qwen35(dtype) | ChatFamily::Chat(_, dtype) => model::policy::format_name(*dtype),
        }
    }

    /// The same family at tier `tier`.
    fn with_tier(&self, tier: BaseTierChoice) -> ChatFamily {
        match self {
            ChatFamily::Qwen3(_) => ChatFamily::Qwen3(match tier {
                BaseTierChoice::Bf16 => qwen3::Dtype::BF16,
                BaseTierChoice::Quantised => qwen3::Dtype::I8,
                BaseTierChoice::F32 => qwen3::Dtype::F32,
            }),
            ChatFamily::Qwen35(_) => ChatFamily::Qwen35(match tier {
                BaseTierChoice::Bf16 => qwen3::Dtype::BF16,
                BaseTierChoice::Quantised => qwen3::Dtype::NF4,
                BaseTierChoice::F32 => qwen3::Dtype::F32,
            }),
            ChatFamily::Chat(entry, _) => ChatFamily::Chat(entry, match tier {
                BaseTierChoice::Bf16 => qwen3::Dtype::BF16,
                BaseTierChoice::Quantised => qwen3::Dtype::NF4,
                BaseTierChoice::F32 => qwen3::Dtype::F32,
            }),
        }
    }

    /// Device bytes of `params` parameters held at this family's quantised base: group-wise int8 for `qwen3`
    /// (one byte plus an f32 scale per group), NF4 for `qwen35` (half a byte plus an f32 scale per 32 weights).
    fn quantised_base_bytes(&self, params: u64) -> u64 {
        match self {
            ChatFamily::Qwen3(_) => params + 4 * params.div_ceil(model::int8::GROUP as u64),
            ChatFamily::Qwen35(_) | ChatFamily::Chat(..) => params / 2 + 4 * params.div_ceil(32),
        }
    }

    /// Device bytes of `params` parameters held at this family's current tier.
    fn base_bytes(&self, params: u64) -> u64 {
        match self {
            ChatFamily::Qwen3(dtype) | ChatFamily::Qwen35(dtype) | ChatFamily::Chat(_, dtype) => match *dtype {
                qwen3::Dtype::F32 => 4 * params,
                qwen3::Dtype::BF16 => 2 * params,
                qwen3::Dtype::I8 | qwen3::Dtype::NF4 => self.quantised_base_bytes(params),
                // FP8 weights: a byte each, and a scale per block of them (an f32 per 128x128 tile is a small fraction).
                _ => params + params / 64,
            },
        }
    }

    /// Device bytes one step of this family's trainer holds over `block`-token rows at its current tier, as the
    /// planner's categories, with an adapter of `rank` on every projection: for `qwen3` the trainer's own buffers
    /// (`qwen3::footprint::lora_training_demands`, held to the device's allocation accounting by that crate's
    /// `lora_footprint` test), the base at its tier and the activation rate calibrated on the 27B otherwise.
    /// `flash` is whether the device runs the flash attention kernels (a card does; the CPU backend does not).
    /// The step's micro-batch holds `rows` rows of `block` tokens.
    #[allow(clippy::too_many_arguments)]
    fn step_demands(&self, open: &Path, params: u64, layers: u64, width: u64, block: u32, rows: u32, rank: u32, flash: bool) -> Result<Vec<model::memplan::Demand>> {
        use model::memplan::{Category, Demand};
        match self {
            ChatFamily::Qwen3(dtype) => {
                let targets = qwen3::finetune::LORA_TARGETS.iter().map(|t| t.to_string()).collect();
                let cfg = qwen3::QwenConfig { lora: Some(qwen3::LoraCfg::new(rank, 2.0 * rank as f32, targets)), ..qwen3::checkpoint_config(utf8(open)?).map_err(Error::Backend)? };
                // The qwen3 LoRA trainer recomputes every layer from fp32 boundaries (`qwen3::finetune::build_trainer`).
                qwen3::footprint::lora_training_demands(&cfg, *dtype, rows, block, model::saved::SavedPolicy::Recompute, flash).map_err(Error::Backend)
            }
            ChatFamily::Qwen35(_) | ChatFamily::Chat(..) => Ok(vec![
                Demand::fixed(Category::Weights, "frozen base", self.base_bytes(params)),
                Demand::fixed(Category::Activations, format!("{rows} x {block}-token row (calibrated rate)"), u64::from(rows) * activation_bytes(block, layers, width)),
            ]),
        }
    }

    /// [`Self::step_demands`] less the frozen base: what a step holds beside the base, which the tier choice adds
    /// to each tier's base bytes.
    #[allow(clippy::too_many_arguments)]
    fn row_bytes(&self, open: &Path, params: u64, layers: u64, width: u64, block: u32, rank: u32, flash: bool) -> Result<u64> {
        Ok(model::memplan::device_total(&self.step_demands(open, params, layers, width, block, 1, rank, flash)?).saturating_sub(self.base_bytes(params)))
    }

    /// The most rows, up to `cap`, a micro-batch of `block`-token rows can hold beside the base on `cards` (the
    /// selected cards' memory in bytes; a family trained on one card is held to the largest, a pipelined one to
    /// all together), by the same planner that sizes the base's tier. `1` when not even that is modelled to fit: the
    /// run then fails or succeeds as it did before micro-batches held more than a row.
    #[allow(clippy::too_many_arguments)]
    fn rows_that_fit(&self, open: &Path, params: u64, layers: u64, width: u64, block: u32, rank: u32, cards: &[u64], cap: u32) -> u32 {
        // A long row of a `qwen35` base takes its long-sequence settings (segmented Gated-DeltaNet layers, a bf16
        // residual stream) at a batch of one only: more rows would be another arithmetic, not another layout.
        if matches!(self, ChatFamily::Qwen35(_)) && block >= qwen35::finetune::LONG_SEQ_TOKENS {
            return 1;
        }
        let largest = cards.iter().copied().max();
        let room = if matches!(self, ChatFamily::Qwen35(_)) { largest.unwrap_or(0) } else { cards.iter().sum() };
        let fits = |rows: u32| {
            self.step_demands(open, params, layers, width, block, rows, rank, true).is_ok_and(|demands| model::memplan::train_reservation(model::memplan::device_total(&demands), largest) <= room)
        };
        model::memplan::largest_fitting(1, cap, fits).unwrap_or(1)
    }

    /// `(parameters, layers, model width)` of the checkpoint at `open`, what the tier choice sizes a base by; `None`
    /// for a generic family whose trainer declares no shape ([`model::finetune::ChatTrainer::base_shape`]).
    fn base_shape(&self, open: &Path) -> Result<Option<(u64, u64, u64)>> {
        match self {
            ChatFamily::Qwen3(_) => {
                let cfg = qwen3::checkpoint_config(utf8(open)?).map_err(Error::Backend)?;
                Ok(Some((cfg.param_list().iter().map(|(_, n)| *n as u64).sum(), cfg.n_layers as u64, cfg.d_model as u64)))
            }
            ChatFamily::Qwen35(_) => {
                let cfg = qwen35::base_source::open_base(open).map_err(Error::Backend)?.cfg;
                Ok(Some((cfg.param_list().iter().map(|(_, n)| *n as u64).sum(), cfg.n_layers as u64, cfg.d_model as u64)))
            }
            ChatFamily::Chat(entry, _) => (entry.base_shape)(open).map_err(Error::Backend),
        }
    }

    /// The vocabulary the checkpoint at `open` was trained with.
    fn vocab(&self, open: &Path) -> Result<usize> {
        match self {
            ChatFamily::Qwen3(_) => Ok(qwen3::checkpoint_config(utf8(open)?).map_err(Error::Backend)?.vocab as usize),
            ChatFamily::Qwen35(_) => Ok(qwen35::base_source::open_base(open).map_err(Error::Backend)?.cfg.vocab as usize),
            ChatFamily::Chat(entry, _) => (entry.vocab)(open).map_err(Error::Backend),
        }
    }

    /// Whether the family scores held-out sets on the model the trainer holds (qwen35 and the generic trainers that
    /// declare it) rather than in a second process over the exported adapter.
    fn scores_in_process(&self) -> bool {
        match self {
            ChatFamily::Qwen3(_) => false,
            ChatFamily::Qwen35(_) | ChatFamily::Chat(..) => true,
        }
    }

    /// The tier held-out scoring runs at; `None` where the family cannot score.
    fn scoring_tier(&self) -> Option<qwen3::Dtype> {
        match self {
            ChatFamily::Qwen3(tier) => Some(*tier),
            ChatFamily::Qwen35(_) | ChatFamily::Chat(..) => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn train(
        &self,
        open: &Path,
        prepared_dir: &Path,
        opts: &model::FitOpts,
        rank: u32,
        alpha: f32,
        tuning: model::adapter::device::AdapterTuning,
        continue_from: Option<&Path>,
        control: model::FitControl<'_>,
        held_out: &[&Path],
        modules_to_save: &[String],
    ) -> std::io::Result<(model::FitReport, TrainedLora, Vec<model::ScoredSet>)> {
        match self {
            ChatFamily::Qwen3(tier) => {
                let start = match continue_from {
                    Some(path) => qwen3::finetune::LoraStart::Continue(path.to_str().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "adapter path is not UTF-8"))?),
                    None => qwen3::finetune::LoraStart::Fresh,
                };
                let weights = open.to_str().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "checkpoint path is not UTF-8"))?;
                let (report, trained) = qwen3::finetune::finetune_lora_tuned(weights, prepared_dir, opts, rank, alpha, tuning, &start, control, *tier)?;
                Ok((report, TrainedLora::Qwen3(trained), Vec::new()))
            }
            ChatFamily::Qwen35(dtype) => {
                let run = qwen35::finetune::StreamedRun::uniform(*dtype, qwen35_recompute(*dtype, opts.precision.activations)?, qwen35::finetune::LongSeqOverrides::default());
                let (report, trained, scored) = qwen35::finetune::finetune_lora_scored_tuned(open, prepared_dir, opts, rank, alpha, tuning, continue_from, &run, control, held_out)?;
                Ok((report, TrainedLora::Qwen35(Box::new(trained)), scored))
            }
            ChatFamily::Chat(entry, dtype) => {
                let (report, trained, scored, _) = self.train_chat(entry, *dtype, open, prepared_dir, opts, rank, alpha, tuning, continue_from, control, held_out, None, modules_to_save)?;
                Ok((report, trained, scored))
            }
        }
    }
}

impl ChatFamily {
    /// [`Self::train`] with the clipped policy-gradient objective over the rollout records of `prepared_dir`.
    #[allow(clippy::too_many_arguments)]
    fn train_policy_gradient(
        &self,
        open: &Path,
        prepared_dir: &Path,
        stream: Option<&std::sync::Arc<rl::objective::stream_pg::RolloutFeed>>,
        opts: &model::FitOpts,
        rank: u32,
        alpha: f32,
        tuning: model::adapter::device::AdapterTuning,
        continue_from: Option<&Path>,
        control: model::FitControl<'_>,
        config: PolicyGradientConfig,
        held_out: &[&Path],
        modules_to_save: &[String],
    ) -> std::io::Result<(model::FitReport, TrainedLora, PolicyGradientStats, Vec<model::ScoredSet>)> {
        if let ChatFamily::Chat(entry, dtype) = self {
            let (report, trained, scored, stats) = self.train_chat(entry, *dtype, open, prepared_dir, opts, rank, alpha, tuning, continue_from, control, held_out, Some((config, stream.cloned())), modules_to_save)?;
            return Ok((report, trained, stats.unwrap_or_default(), scored));
        }
        // The objective is written over `model::Model`: a family only builds its LoRA model and hands it to the visitor.
        let source = match stream {
            Some(feed) => rl::fit::RolloutSource::Stream(std::sync::Arc::clone(feed)),
            None => rl::fit::RolloutSource::Prepared(prepared_dir),
        };
        let mut fit = rl::fit::PolicyGradientFit::over(source, config, opts, control);
        let (report, trained) = self.visit_lora(open, prepared_dir, opts, rank, alpha, tuning, continue_from, &mut fit)?;
        Ok((report, trained, fit.into_stats().unwrap_or_default(), Vec::new()))
    }

    /// Build the family's LoRA model exactly as its supervised run does and hand it to `fit`.
    #[allow(clippy::too_many_arguments)]
    fn visit_lora(
        &self,
        open: &Path,
        prepared_dir: &Path,
        opts: &model::FitOpts,
        rank: u32,
        alpha: f32,
        tuning: model::adapter::device::AdapterTuning,
        continue_from: Option<&Path>,
        fit: &mut impl model::finetune::ModelFit,
    ) -> std::io::Result<(model::FitReport, TrainedLora)> {
        match self {
            ChatFamily::Qwen3(tier) => {
                let start = match continue_from {
                    Some(path) => qwen3::finetune::LoraStart::Continue(path.to_str().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "adapter path is not UTF-8"))?),
                    None => qwen3::finetune::LoraStart::Fresh,
                };
                let weights = open.to_str().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "checkpoint path is not UTF-8"))?;
                let (report, trained) = qwen3::finetune::finetune_lora_visited(weights, opts, rank, alpha, tuning, &start, *tier, fit)?;
                Ok((report, TrainedLora::Qwen3(trained)))
            }
            ChatFamily::Qwen35(dtype) => {
                let run = qwen35::finetune::StreamedRun::uniform(*dtype, qwen35_recompute(*dtype, opts.precision.activations)?, qwen35::finetune::LongSeqOverrides::default());
                let (report, trained) = qwen35::finetune::finetune_lora_visited(open, prepared_dir, opts, rank, alpha, tuning, continue_from, &run, fit)?;
                Ok((report, TrainedLora::Qwen35(Box::new(trained))))
            }
            ChatFamily::Chat(entry, _) => Err(std::io::Error::new(std::io::ErrorKind::Unsupported, format!("{} runs through its generic ChatTrainer entry", entry.model))),
        }
    }

    /// A LoRA run through the family's generic `ChatTrainer` entry ([`crate::chat_trainer::ChatEntry::lora`]):
    /// supervised or, with `policy_gradient`, on rollouts, scoring `held_out` on the resident model around it.
    #[allow(clippy::too_many_arguments)]
    fn train_chat(
        &self,
        entry: &crate::chat_trainer::ChatEntry,
        dtype: qwen3::Dtype,
        open: &Path,
        prepared_dir: &Path,
        opts: &model::FitOpts,
        rank: u32,
        alpha: f32,
        tuning: model::adapter::device::AdapterTuning,
        continue_from: Option<&Path>,
        control: model::FitControl<'_>,
        held_out: &[&Path],
        policy_gradient: Option<(PolicyGradientConfig, Option<std::sync::Arc<rl::objective::stream_pg::RolloutFeed>>)>,
        modules_to_save: &[String],
    ) -> std::io::Result<(model::FitReport, TrainedLora, Vec<model::ScoredSet>, Option<PolicyGradientStats>)> {
        if tuning != model::adapter::device::AdapterTuning::default() {
            return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, format!("{} trains the plain LoRA adapter; a rank-stabilised, LoRA+ or frozen-A variant is not wired for it", entry.model)));
        }
        let tiers = model::ops::TierPolicy::uniform(dtype);
        let (policy_gradient, stream) = policy_gradient.map_or((None, None), |(config, stream)| (Some(config), stream));
        let job = crate::chat_trainer::LoraJob { base: open, lora: model::finetune::LoraRequest { rank, alpha, continue_from, base: &tiers, modules_to_save }, opts, dir: prepared_dir, policy_gradient, stream, held_out };
        let run = (entry.lora)(job, control)?;
        Ok((run.report, TrainedLora::Chat(run.save), run.scored, run.policy_gradient))
    }
}

/// The tier the automatic choice picks, before it is named per family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BaseTierChoice {
    /// The device's native 16-bit floating-point tensor-core tier.
    Bf16,
    /// A quantised base (int8 for `qwen3`, NF4 for `qwen35`).
    Quantised,
    /// The exact fp32 reference tier.
    F32,
}

/// Activation bytes of one `block`-token row of a `layers`-deep, `width`-wide decoder ([`model::memplan::calibrated_activation_bytes`]).
pub(crate) fn activation_bytes(block: u32, layers: u64, width: u64) -> u64 {
    model::memplan::calibrated_activation_bytes(block, layers, width)
}

/// The frozen base's tier when the caller named none: **the accelerator's native floating-point tensor-core
/// tier by default, a quantised base only when that does not fit.**
///
/// * No selected card with native 16-bit tensor cores (compute capability 8.0 and up: a CPU, an older or
///   non-CUDA card): fp32, the exact reference, as before.
/// * Otherwise bf16 (the native 16-bit tensor-core tier this default targets)
///   when the bf16 base plus the activations of a `block`-token row fit: on the largest single card for
///   `qwen35` (its trainer is one card), on the cards together for `qwen3` (it pipelines).
/// * Otherwise the quantised base (NF4 for `qwen35`, int8 for `qwen3`), which is also what a card too small
///   for the bf16 base needs; if even that cannot fit the caller is told.
///
/// `cards` are the selected cards' total memory in bytes, `native` whether any has the native tier.
///
/// `activations` is what a step holds beside the base: its rows' activations and logits and the adapter's state.
#[allow(clippy::too_many_arguments)]
pub(crate) fn choose_base_tier(single_card: bool, native: bool, params: u64, activations: u64, block: u32, quantised_bytes: u64, cards: &[u64]) -> std::result::Result<(BaseTierChoice, String), String> {
    use model::memplan::{plan, Authorized, Capacity, Category, Demand, Lever, Variant};
    if !native {
        return Ok((BaseTierChoice::F32, "no selected device has native bf16 tensor cores: the fp32 reference tier".to_string()));
    }
    let room = if single_card { cards.iter().copied().max().unwrap_or(0) } else { cards.iter().sum() };
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    if room == 0 {
        // A device whose memory cannot be queried: the native tier, as before.
        return Ok((BaseTierChoice::Bf16, format!("native bf16 tensor cores; the device's memory is unknown, so the bf16 base and a {block}-token row (about {:.0} GiB) are not checked", gib(2 * params + activations))));
    }
    // The planner decides: the bf16 base is the stored form; converting it to the quantised base is the one lever
    // this caller authorizes, and it is only pulled when the bf16 base and the activations do not fit.
    let weights = Demand::with_variants(Category::Weights, vec![Variant::new(Lever::Base, "bf16 base", 2 * params, 0), Variant::new(Lever::ConvertWeights, "quantised base", quantised_bytes, 0)]).map_err(|e| e.to_string())?;
    let demands = [weights, Demand::fixed(Category::Activations, format!("{block}-token row"), activations)];
    let report = plan(&demands, Capacity { device_bytes: room, host_bytes: 0 }, &Authorized::only(&[Lever::ConvertWeights])).map_err(|e| format!("refusing to load: {e}"))?;
    let need = report.device_bytes;
    if report.decisions.is_empty() {
        Ok((BaseTierChoice::Bf16, format!("native bf16 tensor cores; the bf16 base and a {block}-token row need about {:.0} GiB of {:.0} GiB", gib(need), gib(room))))
    } else {
        Ok((BaseTierChoice::Quantised, format!("the bf16 base and a {block}-token row need about {:.0} GiB, more than the {:.0} GiB available: quantised base ({:.0} GiB with the row)", gib(2 * params + activations), gib(room), gib(need))))
    }
}

/// Where a [`ChatFineTune`]'s base is and which architecture it is.
pub(crate) struct Located {
    pub(crate) model_dir: PathBuf,
    base_id: String,
    arch: &'static crate::study::ArchEntry,
    /// What the trainer opens as the checkpoint.
    open: PathBuf,
}

/// Device memory a run is expected to need: what a workload scheduler reserves before the run is placed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainFootprint {
    /// Bytes on the card: the frozen base at its tier, the adapter with its gradients and optimiser state, the
    /// activations and logits of one row, the freed blocks the backend keeps, the device context, and a margin for
    /// what the estimate does not model.
    pub device_bytes: u64,
    /// The terms of [`Self::device_bytes`], one line, for a refusal or a log to quote.
    pub breakdown: String,
    /// The tier the frozen base will be held at (`f32`, `bf16`, `int8`, `nf4`, `fp8`...).
    pub base_tier: String,
    /// Why that tier.
    pub reason: String,
}


impl ChatFineTune {
    /// The checkpoint [`Self::from_pretrained`] named, resolved in the model store, and its architecture.
    fn locate_base(&self, named: Option<&'static crate::study::ArchEntry>) -> Result<Located> {
        let store_root = loader::model_dir::resolve(self.models_dir.as_deref());
        let (weights, model_dir, base_id) = loader::model_dir::resolve_base(&self.base, store_root.as_deref()).map_err(Error::ModelNotFound)?;
        let arch = match named {
            Some(arch) => arch,
            None => {
                let arch = crate::study::arch_of_checkpoint(&model_dir).map_or_else(|| crate::study::arch("qwen3"), Ok)?;
                arch.require(Capability::ChatLoraFineTune)?;
                arch
            }
        };
        let open = qwen3::store_checkpoint_path(&weights, &model_dir);
        Ok(Located { model_dir, base_id, arch, open })
    }

    /// How this run lays its step out in micro-batches over `block`-token rows ([`crate::micro_batch`]): the rows
    /// asked for, else the most that fit `cards` within the token budget. `family` holds the base at the tier the
    /// run trains it at.
    fn micro_batches(&self, family: &ChatFamily, open: &Path, block: u32, rank: u32, cards: &[u64]) -> Result<crate::micro_batch::StepLayout> {
        let fit = match (cards.is_empty(), family.base_shape(open)?) {
            (false, Some((params, layers, width))) => family.rows_that_fit(open, params, layers, width, block, rank, cards, crate::micro_batch::token_budget_rows(block)),
            _ => 1,
        };
        match self.stream {
            Some(_) => Ok(crate::micro_batch::StepLayout { rows: crate::micro_batch::stream_rows("ChatFineTune", self.micro_batch_rows, fit)?, micro_batches: 1 }),
            None => crate::micro_batch::step_layout("ChatFineTune", self.grad_accum, self.micro_batch_rows, fit),
        }
    }

    /// What this run needs on a card with `card_bytes` of memory (`None`: a host-tier run, whose base is
    /// the exact tier unless one is named) when its training rows are at most `block` tokens: the figure
    /// a scheduler reserves before the run is placed. It reads the checkpoint's headers only.
    ///
    /// # Errors
    /// The base is not found, is of an architecture without a chat trainer, or is held in a format its
    /// trainer does not hold.
    pub fn footprint(&self, block: u32, card_bytes: Option<u64>) -> Result<TrainFootprint> {
        let named = self.arch.as_deref().map(crate::study::arch).transpose()?;
        if let Some(arch) = named {
            arch.require(Capability::ChatLoraFineTune)?;
        }
        let located = self.locate_base(named)?;
        let family = ChatFamily::of(located.arch.id, self.bf16_base, self.int8_base, self.nf4_base, self.base_format.as_deref())?;
        let (rank, _, _) = lora_shape(None, self.rank, self.alpha, self.tuning)?;
        // A family that plans its own placement on the card (its base held as the release stores it) is reserved by
        // that plan.
        if let (ChatFamily::Chat(entry, _), Some(card)) = (&family, card_bytes) {
            if let Some((demands, plan)) = (entry.lora_demands)(&located.open, rank, block, card).map_err(Error::Backend)? {
                return Ok(planned_footprint(&demands, Some(card), "stored", plan));
            }
        }
        let (params, layers, width) = family.base_shape(&located.open)?.ok_or_else(|| Error::InvalidRequest(format!("ChatFineTune: {} declares no base shape, so its training footprint cannot be planned", located.arch.id)))?;
        let explicit = self.bf16_base || self.int8_base || self.nf4_base || self.f32_base || self.base_format.is_some();
        let (family, reason) = match (explicit, card_bytes) {
            (false, Some(card)) => {
                let row = family.with_tier(BaseTierChoice::Bf16).row_bytes(&located.open, params, layers, width, block, rank, true)?;
                let (choice, reason) = choose_base_tier(matches!(family, ChatFamily::Qwen35(_)), true, params, row, block, family.quantised_base_bytes(params), &[card]).map_err(Error::Backend)?;
                (family.with_tier(choice), reason)
            }
            (false, None) => (family.with_tier(BaseTierChoice::F32), "no accelerator: the fp32 reference tier".to_string()),
            (true, _) => (family, "asked for".to_string()),
        };
        let cards: Vec<u64> = card_bytes.into_iter().collect();
        let layout = self.micro_batches(&family, &located.open, block, rank, &cards)?;
        let demands = family.step_demands(&located.open, params, layers, width, block, layout.rows, rank, card_bytes.is_some())?;
        Ok(planned_footprint(&demands, card_bytes, family.tier_name(), reason))
    }
}

/// What a run of `demands` reserves on a card of `card_bytes` (`None`: a host-tier run), its base held at `base_tier`
/// for `reason`.
fn planned_footprint(demands: &[model::memplan::Demand], card_bytes: Option<u64>, base_tier: &str, reason: String) -> TrainFootprint {
    let device_bytes = model::memplan::train_reservation(model::memplan::device_total(demands), card_bytes);
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let cache = card_bytes.map_or(0, gpu_core::runtime::block_cache_cap);
    let breakdown = format!(
        "{} + {}% margin + {:.2} GiB device context + {:.2} GiB of freed blocks the backend keeps = {:.2} GiB",
        model::memplan::summary(demands),
        model::memplan::TRAIN_MARGIN_PERCENT,
        gib(model::memplan::TRAIN_DEVICE_CONTEXT_BYTES),
        gib(cache),
        gib(device_bytes)
    );
    TrainFootprint { device_bytes, breakdown, base_tier: base_tier.to_string(), reason }
}

impl ChatFineTune {
    /// A fine-tune of `base`: a checkpoint file, a `<models>/<vendor>/<repo>`
    /// directory, or a `vendor/repo` reference in the model store. The
    /// tokenizer (`tokenizer.json`) and chat template are read from the
    /// checkpoint's directory, as training and serving both read them.
    pub fn from_pretrained(base: impl Into<String>) -> ChatFineTune {
        ChatFineTune {
            base: base.into(),
            arch: None,
            models_dir: None,
            dataset: None,
            held_out: None,
            held_out_text: None,
            monitor: None,
            replay: Vec::new(),
            replay_share: None,
            weighted_replay: Vec::new(),
            grad_accum: 1,
            micro_batch_rows: None,
            strict_updates: false,
            stages: 0,
            native_sparse: None,
            modules_to_save: Vec::new(),
            stream: None,
            publish_every: 0,
            publish_initial: false,
            continue_from: None,
            out_dir: None,
            adapter_id: None,
            rank: None,
            alpha: None,
            tuning: Default::default(),
            weight_decay: LORA_WEIGHT_DECAY,
            champion_beta: DEFAULT_CHAMPION_BETA,
            cooldown_steps: None,
            steps: 100,
            lr: DEFAULT_LORA_LR,
            seed: None,
            max_block: None,
            checkpoint_every: 0,
            resume_state: None,
            eval_every: 0,
            patience: 0,
            keep_best: false,
            evaluations_dir: None,
            cycle: 0,
            run_lineage: None,
            device: Device::default(),
            placed: false,
            bf16_base: false,
            int8_base: false,
            nf4_base: false,
            f32_base: false,
            base_format: None,
            gemm_precision: crate::GemmPrecision::Auto,
            thinking: true,
            pack_answers: false,
            activations: None,
            policy_gradient: None,
            distill_teacher: None,
            parallel: None,
        }
    }

    /// Train as one rank of a data-parallel group ([`crate::DataParallel`]): every rank runs this fine-tune with the
    /// same settings and the same [`Self::seed`], each on its own card ([`Self::device`]), trains on its own shard of
    /// the records, and every step's gradients are reduced over the group before the optimizer step, so the ranks'
    /// adapters stay byte-identical. Rank 0 alone scores held-out records and broadcasts the result.
    pub fn data_parallel(mut self, rank: crate::DataParallel) -> Self {
        self.parallel = Some(rank);
        self
    }

    /// The architecture of the base (a `brain_arch` id). Unnamed, it is the one
    /// the base's `config.json` names (a Hugging Face checkpoint of the 27B is
    /// `qwen35`), else `qwen3`. Looked up in the same registry as
    /// [`crate::study::DocumentStudy`]; an architecture without a chat
    /// fine-tuner is refused before anything is read.
    pub fn arch(mut self, id: impl Into<String>) -> Self {
        self.arch = Some(id.into());
        self
    }

    /// The models directory a `vendor/repo` base resolves in (default:
    /// the published data root, then the standard location).
    pub fn models_dir(mut self, dir: impl Into<String>) -> Self {
        self.models_dir = Some(dir.into());
        self
    }

    /// The chat dataset to train on (required).
    pub fn dataset(mut self, path: impl Into<PathBuf>) -> Self {
        self.dataset = Some(path.into());
        self
    }

    /// Records to score base and tuned on, never trained on. Without it the
    /// outcome's scores are `None`.
    pub fn held_out(mut self, path: impl Into<PathBuf>) -> Self {
        self.held_out = Some(path.into());
        self
    }

    /// A second set of records to score base and tuned on, never trained on:
    /// held-out text of another kind than [`Self::held_out`] (a writer's own
    /// passages beside the dialogues it is asked as), reported apart in the
    /// outcome so a loss over the one is not drowned in the other.
    pub fn held_out_text(mut self, path: impl Into<PathBuf>) -> Self {
        self.held_out_text = Some(path.into());
        self
    }

    /// Records scored during training, every [`Self::eval_every`] steps,
    /// never trained on: the curve, and what the best adapter is selected on.
    /// Without it the held-out set is monitored - and a selection made on it
    /// biases the held-out score it is then measured by, so a caller that
    /// decides anything on that score gives the run a monitoring set of its own.
    pub fn monitor(mut self, path: impl Into<PathBuf>) -> Self {
        self.monitor = Some(path.into());
        self
    }

    /// Score the monitoring set every this many steps, and at the last step
    /// of a run that selects on it (default 0: never). Each evaluation is
    /// one deterministic pass over every monitoring record.
    pub fn eval_every(mut self, steps: u32) -> Self {
        self.eval_every = steps;
        self
    }

    /// Stop once the monitoring loss has not improved for this many
    /// evaluations, and export the adapter of the best one (default 0:
    /// never stop). Needs [`Self::eval_every`].
    pub fn patience(mut self, evaluations: u32) -> Self {
        self.patience = evaluations;
        self
    }

    /// Export the adapter of the evaluation with the lowest monitoring loss
    /// rather than the last step's, running every step (default off; a
    /// [`Self::patience`] implies it). Needs [`Self::eval_every`].
    pub fn keep_best(mut self, on: bool) -> Self {
        self.keep_best = on;
        self
    }

    /// Write the adapter of every evaluation to `dir` as `step-<N>.safetensors`
    /// (N the steps trained), so the one exported - the best by monitoring
    /// loss, or the last - is not the only one a caller can choose from by
    /// some other measure. The directory is created. Needs
    /// [`Self::eval_every`].
    pub fn keep_evaluations(mut self, dir: impl Into<PathBuf>) -> Self {
        self.evaluations_dir = Some(dir.into());
        self
    }

    /// Mix every record of another chat dataset into training - earlier
    /// experience replayed so the new data does not overwrite it. May be
    /// called more than once; each file is validated like the dataset. The
    /// mix is the union of the files unless [`Self::replay_share`] is set.
    pub fn replay(mut self, path: impl Into<PathBuf>) -> Self {
        self.replay.push(path.into());
        self
    }

    /// The share of training draws that come from the [`Self::replay`] files
    /// in all (0 < share < 1), however large they are next to the dataset.
    /// Examples are drawn in shuffled epochs over the listed rows, so a replay set many
    /// times the dataset's size would otherwise take almost every step, and
    /// one much smaller would hardly be drawn; the dataset's records and the
    /// replay's are each listed as many times as puts the replay at this
    /// share ([`mix_repeats`]). Without it the mix is the plain union.
    pub fn replay_share(mut self, share: f32) -> Self {
        self.replay_share = Some(share);
        self
    }

    /// Mix another chat dataset into training at `share` of the draws
    /// (0 < share < 1) of its own, beside the dataset and the [`Self::replay`]
    /// files: records a run must keep drawing at a set rate whatever else is
    /// trained, such as a base model's own answers replayed so the new data
    /// does not move it off them. May be called more than once; the shares
    /// of every weighted file and [`Self::replay_share`] together must leave
    /// the dataset some of the draws.
    pub fn replay_at(mut self, path: impl Into<PathBuf>, share: f32) -> Self {
        self.weighted_replay.push((path.into(), share));
        self
    }

    /// Micro-batches summed into each optimizer step (default 1). Rows are
    /// single examples, so this is the effective batch size.
    /// Cut the model into exactly this many pipeline stages (default 0: one stage when a device holds it, else the
    /// fewest that fit the selected cards). Only architectures whose trainer takes a count accept one.
    pub fn stages(mut self, stages: u32) -> Self {
        self.stages = stages;
        self
    }

    /// Also train the base tensors `patterns` name in full and save them with the adapter (PEFT's `modules_to_save`):
    /// a tensor name, a leaf (`input_layernorm`, `value_res_lambda`) or a group the architecture defines (Ripple:
    /// `norms`, `gates`). They are applied wherever the adapter is: the adapter file lists them on its card, a served
    /// adapter's rows read them per row of a batch. Architectures whose trainer does not declare it refuse by name.
    pub fn modules_to_save(mut self, patterns: Vec<String>) -> Self {
        self.modules_to_save = patterns;
        self
    }

    /// Train the global-attention layers with native sparse attention (N-LSA): each query reads its selection of
    /// `cfg` (window, sinks, clustered long-range keys) only. Qwen3 and Ripple take it; the others are refused by name,
    /// and so is a device without workgroup-barrier kernels (use a GPU or `software`).
    pub fn native_sparse_attention(mut self, cfg: model::lsa::LsaConfig, long_range: bool) -> Self {
        self.native_sparse = Some(model::NativeSparse { cfg, long_range });
        self
    }

    /// Abort the run at the first optimiser step whose loss or gradient is not finite, instead of skipping
    /// it and going on (the default skips up to two in a row and aborts on the third). The weights are left as
    /// they were either way: a non-finite value never reaches them.
    pub fn strict_updates(mut self, strict: bool) -> Self {
        self.strict_updates = strict;
        self
    }

    /// Records averaged into one optimiser step (default 1).
    pub fn grad_accum(mut self, records: u32) -> Self {
        self.grad_accum = records;
        self
    }

    /// Records a micro-batch holds: the step's [`Self::grad_accum`] records are trained this many at a time, one per
    /// row of the trainer's batch, so the model's matrix products see their tokens together instead of one record's.
    /// Each record trains exactly as it does alone (a row attends only to itself, shorter rows are masked up to the
    /// longest of their micro-batch, and the step's loss, gradient and statistics are normalised over the same
    /// records); only the order the fp32 sums are taken in differs. Must divide `grad_accum`. A micro-batch costs
    /// its rows' activations in memory.
    ///
    /// Unset, a run on a card holds the most records that fit it within a token budget and still cut the step into
    /// whole micro-batches; a run on no card trains one record at a time. A rollout stream's micro-batches are cut
    /// from the records of its step, which the stream sizes by tokens.
    pub fn micro_batch_rows(mut self, rows: u32) -> Self {
        self.micro_batch_rows = Some(rows);
        self
    }

    /// Continue training this adapter (a file [`ChatFineTune`] or brain's
    /// LoRA trainer wrote) instead of starting a fresh one. Its rank and
    /// alpha are the run's; its digest is recorded as the new adapter's
    /// parent (`trained_from`).
    pub fn continue_from(mut self, adapter: impl Into<PathBuf>) -> Self {
        self.continue_from = Some(adapter.into());
        self
    }

    /// Train with the clipped policy-gradient objective of GRPO/PPO on rollouts an orchestrator collected, instead
    /// of imitating every record (reinforcement learning from external rollouts).
    ///
    /// Each record is one model call of an agent (its trained assistant turn is the action) and carries the
    /// `"reward"` of the rollout it belongs to and the `"group"` of rollouts it is compared with, optionally with
    /// `"behavior_logprobs"` on the action ([`data::chat_rollout`], training-record contract v2). The run turns each
    /// group's rewards into the advantages of its rollouts by [`crate::PgLoss::advantage_norm`]. A record whose
    /// rollout's advantage is negative lowers the probability of its action, a positive one raises it; a record
    /// without a reward is imitated. The records the run trains on (the dataset and its replay sets together) are
    /// held to the contract's rules between records: a group holds at least two rollouts that reached an outcome, the
    /// records of one rollout agree on it, and the records that name a tokenizer name one. `config` sets the clip half-width,
    /// the KL coefficient and its reference policy (the base, or the adapter [`ChatFineTune::continue_from`] starts
    /// from), the loss normalisation and the sampling temperature; see
    /// [`rl::objective::external`] for what each means and exactly which policy the importance ratio is taken
    /// against when no behaviour log-probabilities were recorded.
    ///
    /// Records with a reward are refused without this call (supervised training would silently ignore the
    /// reward). Needs a `qwen35` base; incompatible with the held-out sets, [`ChatFineTune::eval_every`] and
    /// selection on a monitoring loss. The run's statistics are on the outcome
    /// ([`ChatFineTuneOutcome::policy_gradient`]) and its settings on the adapter's card.
    pub fn policy_gradient(mut self, config: PolicyGradientConfig) -> Self {
        self.policy_gradient = Some(config);
        self
    }

    /// Write the adapter every `steps` optimiser steps and hand it to the publisher [`Self::run_publishing`] is given,
    /// as the policy's next version (`0`: never). The adapter is written under [`Self::adapter_id`].
    pub fn publish_every(mut self, steps: u32) -> Self {
        self.publish_every = steps;
        self
    }

    /// With [`Self::publish_every`]: also hand the publisher the adapter the run starts from (the adapter it continues,
    /// or its fresh initialisation) before it waits for its first input, so a policy served while it trains is served
    /// from the start.
    #[must_use]
    pub fn publish_initial(mut self, initial: bool) -> Self {
        self.publish_initial = initial;
        self
    }

    /// Where the run's training state is, when it has a place: what a resumed run continues from.
    pub(crate) fn saved_state(&self) -> Option<PathBuf> {
        self.resume_state.clone().or_else(|| self.out_dir.as_ref().map(|dir| dir.join(STATE_FILE)))
    }

    /// The base and the policy-gradient configuration a stream trains with, every setting checked.
    pub(crate) fn stream_setup(&self, top_k: Option<usize>) -> Result<(Located, PolicyGradientConfig)> {
        let named = self.arch.as_deref().map(crate::study::arch).transpose()?;
        if let Some(arch) = named {
            arch.require(Capability::ChatLoraFineTune)?;
        }
        let located = self.locate_base(named)?;
        self.check_policy_gradient_setup(located.arch.id)?;
        let config = self.policy_gradient_for(&located.model_dir)?.ok_or_else(|| Error::InvalidRequest("ChatFineTune: a rollout stream trains the policy gradient; call .policy_gradient(..)".to_string()))?;
        rl::objective::stream_pg::check_streamable(&config, top_k).map_err(|e| Error::InvalidRequest(format!("ChatFineTune: policy_gradient: {e}")))?;
        Ok((located, config))
    }

    /// On-policy distillation from another model ([`rl::objective::onpolicy_distill`]): `teacher` (a model reference
    /// or a checkpoint directory, resolved like the base) is the model whose scores of the student's sampled answers
    /// the rollout records carry. Its tokenizer is compared with the base's
    /// ([`data::tokenizer_identity::TokenizerIdentity::check`]) and the answer decides what the run trains:
    /// per-token scores (`teacher_logprobs`, token-level reverse KL) only for identical tokenizers, refused otherwise;
    /// per-answer scores (`teacher_logprob`, the sequence-level estimator, higher variance) for any teacher. Only the
    /// teacher's tokenizer is read. Needs [`ChatFineTune::policy_gradient`]; the comparison is on the outcome's
    /// settings (`teacher_tokenizer`).
    pub fn distill_teacher(mut self, teacher: impl Into<String>) -> Self {
        self.distill_teacher = Some(teacher.into());
        self
    }

    /// The policy-gradient configuration the run trains with: the one asked for, with the comparison of the
    /// distillation teacher's tokenizer with the base's (`model_dir`) when a teacher is named.
    fn policy_gradient_for(&self, model_dir: &Path) -> Result<Option<PolicyGradientConfig>> {
        let Some(teacher) = &self.distill_teacher else { return Ok(self.policy_gradient) };
        let Some(config) = self.policy_gradient else {
            return Err(Error::InvalidRequest("ChatFineTune: distill_teacher names the teacher whose scores rollout records carry, and the run trains no policy_gradient; call .policy_gradient(..)".to_string()));
        };
        let teacher_dir = if Path::new(teacher).is_dir() {
            PathBuf::from(teacher)
        } else {
            let store_root = loader::model_dir::resolve(self.models_dir.as_deref());
            loader::model_dir::resolve_base(teacher, store_root.as_deref()).map_err(Error::ModelNotFound)?.1
        };
        let identity = data::tokenizer_identity::TokenizerIdentity::check(model_dir, &teacher_dir).map_err(|e| Error::InvalidRequest(format!("ChatFineTune: distill_teacher {teacher}: {e}")))?;
        Ok(Some(PolicyGradientConfig { teacher_tokenizer: Some(identity), ..config }))
    }

    /// Where the adapter, its training record, the packed dataset and any
    /// resume state go (required). One directory per run.
    pub fn out_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.out_dir = Some(dir.into());
        self
    }

    /// The id written on the adapter's card (default `<base id>:local:chat:latest`).
    pub fn adapter_id(mut self, id: impl Into<String>) -> Self {
        self.adapter_id = Some(id.into());
        self
    }

    /// LoRA rank (default 8). When continuing an adapter the default is its
    /// own rank, and a different one is refused.
    pub fn rank(mut self, rank: u32) -> Self {
        self.rank = Some(rank);
        self
    }

    /// LoRA alpha; the update is scaled by `alpha / rank` (default `2 * rank`,
    /// or a continued adapter's own alpha - a different one is refused).
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = Some(alpha);
        self
    }

    /// The adapter method: `lora` (default), `ia3` (learned output-channel
    /// scales) or `lokr` (a Kronecker-product delta, applied without forming
    /// it). A continued adapter must be continued with its own kind; the LoRA
    /// variants (`rank_stabilized`, `lora_plus`, `freeze_a`) apply to LoRA only.
    pub fn adapter_kind(mut self, kind: model::adapter::DeviceKind) -> Self {
        self.tuning.kind = kind;
        self
    }

    /// rsLoRA: scale the update by `alpha / sqrt(rank)` instead of
    /// `alpha / rank`, so a higher rank is not suppressed. A continued adapter
    /// must be continued with the setting it trained with.
    pub fn rank_stabilized(mut self, on: bool) -> Self {
        self.tuning.rank_stabilized = on;
        self
    }

    /// LoRA+: train the adapter's `B` matrices at `ratio` times the learning
    /// rate (default 1, plain LoRA).
    pub fn lora_plus(mut self, ratio: f32) -> Self {
        self.tuning.lr_ratio = ratio;
        self
    }

    /// LoRA-FA: keep the `A` matrices at their initial values and train only
    /// `B`, which halves the adapter's gradient and optimizer state.
    pub fn freeze_a(mut self, on: bool) -> Self {
        self.tuning.freeze_a = on;
        self
    }

    /// AdamW's decoupled weight decay on the adapter's matrices (default 0,
    /// as LoRA recipes use: the adapter starts at zero and decay only pulls
    /// it back there).
    pub fn weight_decay(mut self, decay: f32) -> Self {
        self.weight_decay = decay;
        self
    }

    /// The weight `beta` of the KL-to-champion term on the dataset's rehearsal tokens: the supervised answers that
    /// carry the champion's `champion_logprobs`, trained by `beta * (e^u - u - 1)` (`u` the policy's log-probability
    /// less the champion's) instead of cross-entropy, under the supervised objective and in a policy-gradient run's
    /// imitation records alike (default [`DEFAULT_CHAMPION_BETA`], 1). Inert for a dataset without rehearsal
    /// tokens; a value that is not a finite number of at least 0 is refused before training.
    pub fn champion_beta(mut self, beta: f32) -> Self {
        self.champion_beta = beta;
        self
    }

    /// Steps a run whose [`Self::patience`] runs out spends bringing the
    /// rate down to its floor before it stops (default a tenth of the
    /// steps): the anneal a run stopped on a plateau would otherwise never
    /// have, so the adapter it keeps is not the one trained at a high rate.
    pub fn cooldown(mut self, steps: u32) -> Self {
        self.cooldown_steps = Some(steps);
        self
    }

    /// Optimizer steps (default 100). The first twentieth warms the rate up,
    /// and it decays over all of them.
    pub fn steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }

    /// Peak learning rate (default 3e-4); it decays to a tenth of this.
    pub fn lr(mut self, lr: f32) -> Self {
        self.lr = lr;
        self
    }

    /// Seeds the fresh adapter's initialisation and the batch order. Unset, a
    /// run continuing a saved state takes that state's seed and any other
    /// draws a random one; [`ChatFineTuneOutcome::seed`] and the training
    /// record carry the seed used, and passing it reproduces the run.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// The longest training row allowed. Rows are sized to the longest
    /// record; a record longer than this is refused by name rather than
    /// trained on truncated.
    pub fn max_block(mut self, tokens: u32) -> Self {
        self.max_block = Some(tokens);
        self
    }

    /// Also save the resume state every this-many steps (default 0: only when
    /// cancelled), so a crash loses at most this many steps.
    pub fn checkpoint_every(mut self, steps: u32) -> Self {
        self.checkpoint_every = steps;
        self
    }

    /// Exact resume through this training-state file instead of `<out_dir>/train.state`: a caller whose out
    /// directory does not outlive the run (a job's private directory) keeps the state where it survives. A stopped
    /// run continues from it, to the adapter an uninterrupted run exports; a state of another run is refused.
    pub fn resume_state(mut self, path: impl Into<PathBuf>) -> Self {
        self.resume_state = Some(path.into());
        self
    }

    /// The caller's loop iteration this run belongs to, recorded in the
    /// adapter's training provenance (default 0).
    pub fn cycle(mut self, cycle: u64) -> Self {
        self.cycle = cycle;
        self
    }

    /// Name the training run (`run`, a resume key or an id the caller drew for it) and the job of it (`epoch`) every
    /// adapter this run writes belongs to: each published version's card and the exported adapter's record
    /// `TrainingProvenance::run` with the optimiser update the weights hold, so whoever serves the file names exactly
    /// these weights. The run's training state does not depend on it: a run continued under the next epoch resumes the
    /// same state.
    pub fn run_lineage(mut self, run: impl Into<String>, epoch: u64) -> Self {
        self.run_lineage = Some((run.into(), epoch));
        self
    }

    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    /// Run on the device this thread is already scoped to (`gpu_core::devices::with_gpu`, or the host tier), the
    /// way a residency-managed workload is: the process owns the device selection and other models are being served
    /// from it, so the run neither resolves [`Self::device`] nor publishes a selection of its own. The frozen
    /// base's tier is chosen against the memory of the scoped card.
    pub fn placed(mut self, on: bool) -> Self {
        self.placed = on;
        self
    }

    /// Whether the model is trained to reason before it answers (the
    /// default: records are rendered as the base's template renders them). Off,
    /// the model is trained for no-think mode: each supervised answer follows
    /// the block the base's template leaves a no-think prompt in
    /// ([`data::chat_template::ChatTemplate::no_think_block`]) and keeps it
    /// through rendering, so training sees what a model asked not to reason is
    /// asked from - without it, a reasoning model trained on bare answers and
    /// asked with its think block closed (or open) has never seen that state.
    /// A base that never reasons is unaffected. Scoring before and after
    /// renders the same way.
    pub fn thinking(mut self, on: bool) -> Self {
        self.thinking = on;
        self
    }

    /// Train a record that supervises several assistant turns as ONE sequence
    /// ([`ChatSample::answers_packed`]) instead of one example per turn
    /// ([`ChatSample::answers_as_asked`]). Each turn's target is the same
    /// either way; packing renders the conversation once, so a long
    /// tool-using trajectory costs its length once instead of once per turn.
    /// A step's gradient is the mean over the supervised tokens of the rows it
    /// accumulates either way, so a token weighs the same; what changes is
    /// that a row is a whole conversation, so a step of `n` rows spans far
    /// more tokens and an epoch has fewer rows. A record with one supervised
    /// turn is unaffected.
    pub fn pack_answers(mut self, on: bool) -> Self {
        self.pack_answers = on;
        self
    }

    /// Hold the frozen base at bf16, half the bytes of fp32 (a 7B decoder
    /// then trains on one 24 GB card); the adapters and optimiser stay fp32.
    /// Scoring before and after runs at the same tier.
    pub fn bf16_base(mut self, on: bool) -> Self {
        self.bf16_base = on;
        self
    }

    /// Hold the frozen base as int8 weights (a byte per weight and a scale per
    /// 32, about a quarter of fp32), which leaves the room of a 7B decoder's
    /// other half for activations: a longer context on one card. The weights
    /// are decoded as the matrix kernels read them and the activations stay
    /// fp32; the adapters and optimiser stay fp32. Takes precedence over
    /// [`Self::bf16_base`].
    pub fn int8_base(mut self, on: bool) -> Self {
        self.int8_base = on;
        self
    }

    /// Hold the frozen base as 4-bit NormalFloat blocks (QLoRA): the 27B
    /// `qwen35` base then trains in 44 GiB instead of 80. `qwen35` only; the
    /// adapters and optimiser stay fp32. Takes precedence over
    /// [`Self::bf16_base`].
    pub fn nf4_base(mut self, on: bool) -> Self {
        self.nf4_base = on;
        self
    }

    /// Hold the frozen base in the named format (`f32`, `bf16`, `int8`, `nf4`, `fp8`, ...): the one
    /// spelling for every architecture, refused naming the architecture and the formats its trainer
    /// holds. Replaces the `bf16_base`, `int8_base` and `nf4_base` switches, which it excludes.
    pub fn base_format(mut self, spec: impl Into<String>) -> Self {
        self.base_format = Some(spec.into());
        self
    }

    /// Hold the frozen base at fp32, the exact reference tier, whatever the device could run natively.
    /// Without any of the `*_base` choices the tier is picked from what the device has and what fits
    /// ([`choose_base_tier`]) and recorded on the outcome ([`ChatFineTuneOutcome::base_tier`]).
    pub fn f32_base(mut self, on: bool) -> Self {
        self.f32_base = on;
        self
    }

    /// Arithmetic of the frozen-base GEMMs. The default, [`GemmPrecision::Auto`], runs them on
    /// tensor cores where the card has them (bf16 or NF4 base: bf16 operands; fp32 base: TF32
    /// operands, a 10-bit mantissa, no extra memory), fp32 accumulation, and on the exact fp32
    /// kernels elsewhere; [`GemmPrecision::Fp32Reference`] pins the fp32 kernels. The adapters
    /// and their small products stay exact fp32 in every tier.
    pub fn gemm_precision(mut self, precision: crate::GemmPrecision) -> Self {
        self.gemm_precision = precision;
        self
    }

    /// What each step's backward keeps of its forward: every layer's activations ([`model::saved::SavedPolicy::Keep`])
    /// or only each layer's input, the layer recomputed in the backward for the same gradients at lower memory
    /// ([`model::saved::SavedPolicy::Recompute`]). Unset, the base decides: Qwen3 always recomputes, Qwen3.5 recomputes
    /// over a narrow base and keeps over an fp32 one. A choice the base cannot run fails the run by name before the
    /// first step.
    pub fn activations(mut self, policy: model::saved::SavedPolicy) -> Self {
        self.activations = Some(policy);
        self
    }

    /// The settings a policy-gradient run cannot honour, refused before any file is read.
    fn check_policy_gradient_setup(&self, arch_id: &str) -> Result<()> {
        let Some(config) = &self.policy_gradient else { return Ok(()) };
        let refuse = |why: String| Err(Error::InvalidRequest(format!("ChatFineTune: policy_gradient: {why}")));
        config.validate().or_else(refuse)?;
        let generic = crate::study::arch(arch_id).ok().and_then(|a| a.chat).is_some_and(|chat| chat.policy_gradient);
        if !generic {
            return refuse(format!("{arch_id}'s trainer does not declare ChatTrainer::POLICY_GRADIENT (its trainable model must implement model::training::TokenObjectives: weighted per-token loss, per-token log-probabilities, a logit scale)"));
        }
        if self.eval_every > 0 || self.patience > 0 || self.keep_best {
            return refuse("a run has no monitoring loss to select on; leave eval_every, patience and keep_best unset (its statistics are on the outcome)".to_string());
        }
        if arch_id == "qwen35" && (self.held_out.is_some() || self.held_out_text.is_some()) {
            return refuse("held-out sets are scored by the supervised pass; score the exported adapter with score_tokens_qwen35 instead".to_string());
        }
        Ok(())
    }

    /// Run to completion.
    pub fn run(&self) -> Result<ChatFineTuneOutcome> {
        self.run_with(&CancelToken::default(), |_| {})
    }

    /// Run, reporting every optimizer step to `on_progress` and stopping at
    /// the next step boundary once `cancel` fires. A cancelled run exports no
    /// adapter; it leaves its resume state
    /// ([`ChatFineTuneOutcome::resume_state`]) and running the same fine-tune
    /// again continues it.
    ///
    /// # Errors
    /// [`Error::DeviceOutOfMemory`] when the device refuses an allocation mid-run (the unwind is caught here: nothing
    /// above this call sees a panic for a full card).
    pub fn run_with(&self, cancel: &CancelToken, on_progress: impl FnMut(&FineTuneProgress)) -> Result<ChatFineTuneOutcome> {
        crate::error::typed_device_oom(|| self.run_unwinding(cancel, on_progress, None))
    }

    /// [`Self::run_with`], handing the adapter to `publish` every [`Self::publish_every`] steps with the step count;
    /// the file is the callback's from then on, and an error it returns ends the run.
    pub fn run_publishing(&self, cancel: &CancelToken, on_progress: impl FnMut(&FineTuneProgress), publish: &mut Publisher<'_>) -> Result<ChatFineTuneOutcome> {
        crate::error::typed_device_oom(|| self.run_unwinding(cancel, on_progress, Some(publish)))
    }

    /// [`Self::run_with`] before a device out-of-memory unwind is made an error.
    fn run_unwinding(&self, cancel: &CancelToken, mut on_progress: impl FnMut(&FineTuneProgress), publish: Option<&mut Publisher<'_>>) -> Result<ChatFineTuneOutcome> {
        // A named architecture is refused before anything is read.
        let named = self.arch.as_deref().map(crate::study::arch).transpose()?;
        if let Some(arch) = named {
            arch.require(Capability::ChatLoraFineTune)?;
        }
        let stream = self.stream.as_ref().map(|s| &s.0);
        let dataset = match (self.dataset.as_deref(), stream) {
            (Some(_), Some(_)) => return Err(Error::InvalidRequest("ChatFineTune: a run trains a dataset or a rollout stream, not both".to_string())),
            (None, None) => return Err(Error::MissingArgument("ChatFineTune: no dataset; call .dataset(path)".to_string())),
            (dataset, _) => dataset,
        };
        if stream.is_some() {
            let others = [(self.held_out.is_some(), "held_out"), (self.held_out_text.is_some(), "held_out_text"), (self.monitor.is_some(), "monitor"), (!self.replay.is_empty() || !self.weighted_replay.is_empty(), "replay"), (self.grad_accum != 1, "grad_accum (a stream's step is cut by its step_tokens)"), (self.parallel.is_some(), "data_parallel")];
            if let Some((_, name)) = others.iter().find(|(set, _)| *set) {
                return Err(Error::InvalidRequest(format!("ChatFineTune: a rollout stream trains its records alone; {name} is not taken with it")));
            }
        }
        let out_dir = self.out_dir.as_deref().ok_or_else(|| Error::MissingArgument("ChatFineTune: no out directory; call .out_dir(path)".to_string()))?;
        let Located { model_dir, base_id, arch, open } = self.locate_base(named)?;
        let weights_str = utf8(&open)?;
        let family = ChatFamily::of(arch.id, self.bf16_base, self.int8_base, self.nf4_base, self.base_format.as_deref())?;
        if self.stages > 0 && !matches!(family, ChatFamily::Chat(entry, _) if entry.pipelined) {
            return Err(Error::InvalidRequest(format!("ChatFineTune: {} stages asked for, and {} lays itself out over the cards and takes no stage count", self.stages, arch.id)));
        }
        if self.native_sparse.is_some() && !matches!(family, ChatFamily::Qwen3(_)) && !matches!(family, ChatFamily::Chat(entry, _) if entry.native_sparse) {
            return Err(Error::InvalidRequest(format!("ChatFineTune: native sparse attention training is not available for {}", arch.id)));
        }
        self.check_policy_gradient_setup(arch.id)?;
        let policy_gradient = self.policy_gradient_for(&model_dir)?;
        if !self.modules_to_save.is_empty() && !arch.chat.is_some_and(|chat| chat.modules_to_save) {
            return Err(Error::InvalidRequest(format!("ChatFineTune: {} does not train base tensors in full beside an adapter (modules_to_save)", arch.id)));
        }

        // Every file is checked against the base's own template before a
        // device is claimed.
        let (tok, tmpl) = tokenizer_and_template(&model_dir)?;
        let no_think = if self.thinking { None } else { tmpl.no_think_block() };
        let render = data::chat::RenderOpts { keep_reasoning: no_think.is_some() };
        let images = image_reader(arch.id, &model_dir)?;
        let asked = Asked { tok: &tok, tmpl: &tmpl, no_think: no_think.as_deref(), render, pack: self.pack_answers, images: &*images };
        let train_samples = match dataset {
            Some(path) => asked.read(path)?,
            None => Vec::new(),
        };
        let dataset_records = train_samples.len();
        let mut replay_samples = Vec::new();
        for path in &self.replay {
            replay_samples.extend(asked.read(path)?);
        }
        let mut weighted_samples = Vec::with_capacity(self.weighted_replay.len());
        for (path, share) in &self.weighted_replay {
            weighted_samples.push((asked.read(path)?, *share));
        }
        let held_out = self.held_out.as_deref().map(|path| asked.read(path)).transpose()?;
        let held_out_text = self.held_out_text.as_deref().map(|path| asked.read(path)).transpose()?;
        let monitor = self.monitor.as_deref().map(|path| asked.read(path)).transpose()?;
        check_one_kind([("dataset", &train_samples)].into_iter().chain(held_out.iter().map(|r| ("held-out set", r))).chain(held_out_text.iter().map(|r| ("held-out text set", r))).chain(monitor.iter().map(|r| ("monitoring set", r))))?;
        refuse_images_in(held_out.as_deref(), "held-out")?;
        refuse_images_in(held_out_text.as_deref(), "held-out text")?;
        let carries = |records: Option<&[ChatSample]>| records.is_some_and(|r| r.iter().any(|s| s.rollout.is_some()));
        // A stream's records are checked as they arrive.
        if stream.is_none() { check_rollout_records("ChatFineTune", policy_gradient.is_some(), &[
            ("dataset", carries(Some(&train_samples))),
            ("replay", carries(Some(&replay_samples)) || weighted_samples.iter().any(|(records, _)| carries(Some(records)))),
            ("held-out", carries(held_out.as_deref())),
            ("held-out text", carries(held_out_text.as_deref())),
            ("monitoring", carries(monitor.as_deref())),
        ])?; }
        if let (Some(feed), Some(config)) = (stream, &policy_gradient) {
            rl::objective::stream_pg::check_streamable(config, feed.settings().top_k).map_err(|e| Error::InvalidRequest(format!("ChatFineTune: policy_gradient: {e}")))?;
        }
        if let Some(config) = &policy_gradient {
            check_rollouts_together(&train_samples, &replay_samples, &weighted_samples, config.truncated, tok.digest())?;
        }
        if self.eval_every == 0 && self.evaluations_dir.is_some() {
            return Err(Error::InvalidRequest("ChatFineTune: keeping the evaluations needs eval_every > 0".to_string()));
        }
        if self.eval_every == 0 && (self.patience > 0 || self.keep_best) {
            return Err(Error::InvalidRequest("ChatFineTune: selecting on the monitoring loss needs eval_every > 0".to_string()));
        }

        let (rank, alpha, parent) = lora_shape(self.continue_from.as_deref(), self.rank, self.alpha, self.tuning)?;

        let Mix { rows: training, replay_records, repeats } = mix_rows(train_samples, replay_samples, self.replay_share, weighted_samples)?;
        // A held-out set may repeat training records on purpose, to measure fit: it is scored as given, and the run
        // says how many of its examples it also trains on.
        let trained_examples = match held_out.is_some() || held_out_text.is_some() {
            true => encoded_examples(&training, &tok, &tmpl, render)?.into_iter().collect(),
            false => std::collections::HashSet::new(),
        };
        let repeated_in = |records: Option<&[ChatSample]>| records.map(|r| encoded_examples(r, &tok, &tmpl, render).map(|held| repeated(held, &trained_examples))).transpose();
        let (held_out_repeats, held_out_text_repeats) = (repeated_in(held_out.as_deref())?, repeated_in(held_out_text.as_deref())?);
        // The packed validation split is what a periodic evaluation scores:
        // the monitoring set, else the held-out set, else (unread, when
        // nothing is evaluated) the training set.
        let val = monitor.as_deref().or(held_out.as_deref()).unwrap_or(&training[..]);
        let vocab = family.vocab(&open)?;
        let prepared_dir = out_dir.join(PREPARED_DIR);
        let prepared = data::chat::prepare_chat_samples(&training, val, &tok, &tmpl, render, vocab, &prepared_dir).map_err(|e| Error::Backend(format!("preparing the dataset: {e}")))?;
        // The held-out sets of a family that scores them in the training process (qwen35, and every family whose
        // trainer declares `SCORES_HELD_OUT`) are prepared like the monitoring split, and the training row has to
        // hold their longest example too.
        let mut longest = prepared.longest_example;
        let mut held_out_dirs: Vec<PathBuf> = Vec::new();
        if family.scores_in_process() {
            for (name, records) in [("prepared-held-out", held_out.as_deref()), ("prepared-held-out-text", held_out_text.as_deref())] {
                if let Some(records) = records {
                    let dir = out_dir.join(name);
                    let set = data::chat::prepare_chat_samples(records, records, &tok, &tmpl, render, vocab, &dir).map_err(|e| Error::Backend(format!("preparing {name}: {e}")))?;
                    longest = longest.max(set.longest_example);
                    held_out_dirs.push(dir);
                }
            }
        }
        let block = match (stream, self.max_block) {
            (Some(feed), Some(max)) if feed.settings().block == max as usize => max,
            (Some(_), _) => return Err(Error::InvalidRequest("ChatFineTune: a rollout stream trains rows of the max_block it was opened with".to_string())),
            (None, _) => block_for(longest, self.max_block)?,
        };

        let selected_gpus: Vec<u32> = if self.placed {
            gpu_core::devices::current_gpu().into_iter().collect()
        } else {
            crate::device::resolve(&self.device)?.gpus
        };
        // Where this rank trains, as resolved: what the run's report says it ran on.
        let ran_on = crate::data_parallel::place_rank("ChatFineTune", self.parallel.as_ref(), self.seed, &selected_gpus)?;
        let explicit = self.bf16_base || self.int8_base || self.nf4_base || self.f32_base || self.base_format.is_some();
        let shape = if explicit { None } else { family.base_shape(&open)? };
        let cards: Vec<u64> = gpu_core::devices::gpus().iter().filter(|d| selected_gpus.contains(&d.index)).map(|d| d.identity.vram_bytes).collect();
        // A trainer that plans its own placement holds the base as the release stores it, whatever the family's tier.
        let own_plan = match (&family, cards.iter().max()) {
            (ChatFamily::Chat(entry, _), Some(&card)) if !explicit => (entry.lora_demands)(&open, rank, block, card).map_err(Error::Backend)?.map(|(_, plan)| plan),
            _ => None,
        };
        let (family, base_tier_reason) = if explicit {
            (family, "asked for".to_string())
        } else if let Some(plan) = own_plan.clone() {
            (family, plan)
        } else if let Some((params, layers, width)) = shape {
            let native = !cards.is_empty() && gpu_core::select::int8_tensor_cores(gpu_core::Gpu::new(&[]).caps().arch.compute_capability);
            let row = family.with_tier(BaseTierChoice::Bf16).row_bytes(&open, params, layers, width, block, rank, !cards.is_empty())?;
            let (choice, reason) = choose_base_tier(matches!(family, ChatFamily::Qwen35(_)), native, params, row, block, family.quantised_base_bytes(params), &cards).map_err(Error::Backend)?;
            (family.with_tier(choice), reason)
        } else {
            (family, "the trainer declares no base shape to choose a tier by: the default of its declared bases".to_string())
        };
        let base_tier = if own_plan.is_some() { "stored" } else { family.tier_name() };
        eprintln!("ChatFineTune: base tier {base_tier} ({base_tier_reason})");
        let scoring_tier = family.scoring_tier();
        let parallel = self.parallel.as_ref();
        let (tok_ref, tmpl_ref) = (&tok, &tmpl);
        let score_with = move |records: &[ChatSample], adapter: Option<&str>, tier| score_records(weights_str, adapter, tok_ref, tmpl_ref, records, block, tier, render);
        let base_score = agreed_score(parallel, held_out.as_ref().zip(scoring_tier).map(|(records, tier)| move || score_with(records, None, tier)))?;
        let base_text_score = agreed_score(parallel, held_out_text.as_ref().zip(scoring_tier).map(|(records, tier)| move || score_with(records, None, tier)))?;

        if self.grad_accum == 0 {
            return Err(Error::InvalidRequest("ChatFineTune: grad_accum must be at least 1".to_string()));
        }
        let state_path = self.saved_state().expect("the out directory is set");
        let seed = resolve_seed(self.seed, Some(&state_path))?;
        let layout = self.micro_batches(&family, &open, block, rank, &cards)?;
        let requested = model::FitOpts {
            batch_size: layout.rows,
            grad_accum: layout.micro_batches,
            strict_updates: self.strict_updates,
            sharding: self.parallel.as_ref().map_or(model::zero::Sharding::Replicated, crate::DataParallel::sharding),
            eval_interval: self.eval_every,
            // Every monitoring record, once, each time.
            eval_batches: 0,
            // Keeping the best without a patience is a patience the run
            // never reaches.
            patience: if self.keep_best && self.patience == 0 { u32::MAX } else { self.patience },
            weight_decay: self.weight_decay,
            champion_beta: self.champion_beta,
            gemm_precision: self.gemm_precision,
            cooldown_steps: self.cooldown_steps.unwrap_or(self.steps / COOLDOWN_DIVISOR),
            precision: model::TrainPrecision { activations: self.activations, ..Default::default() },
            stages: self.stages,
            native_sparse: self.native_sparse,
            ..fit_opts(self.steps, block, self.lr, seed)
        };
        // A stream holds nothing to probe before it is fed: the first step's loss is the estimate. Its length is not
        // known in advance: a short warmup, and an open-ended stream keeps its peak rate.
        let requested = match stream {
            Some(_) => {
                let open_ended = self.steps >= crate::rollout_stream::OPEN_ENDED_STREAM_STEPS;
                model::FitOpts { initial_probe_batches: 0, warmup: (self.steps / WARMUP_DIVISOR).clamp(1, crate::rollout_stream::STREAM_MAX_WARMUP), min_lr: if open_ended { self.lr } else { requested.min_lr }, ..requested }
            }
            None => requested,
        };
        let checks: Vec<&dyn model::training_plan::PlanCheck> = policy_gradient.iter().map(|c| c as &dyn model::training_plan::PlanCheck).collect();
        let opts = model::training_plan::ValidatedTrainingPlan::build(requested, &checks).map_err(|e| Error::InvalidRequest(format!("ChatFineTune: {e}")))?.into_opts();
        let base_digest = base_digest(&open)?;
        let mut identity = serde_json::json!({
            "base": base_digest,
            "dataset": match (dataset, stream) {
                (Some(path), _) => serde_json::json!(digest(path)?),
                (None, Some(feed)) => serde_json::json!({"stream": {"step_tokens": feed.settings().step_tokens, "block": feed.settings().block}}),
                (None, None) => unreachable!("a run has a dataset or a stream"),
            },
            "replay": self.replay.iter().map(|p| digest(p)).collect::<Result<Vec<_>>>()?,
            "weighted_replay": self.weighted_replay.iter().map(|(p, share)| Ok((digest(p)?, share.to_bits()))).collect::<Result<Vec<_>>>()?,
            "monitor": self.monitor.as_deref().map(digest).transpose()?,
            "parent": parent,
            "rank": rank,
            "alpha_bits": alpha.to_bits(),
            "adapter_kind": self.tuning.kind.name(),
            "rank_stabilized": self.tuning.rank_stabilized,
            "lr_ratio_bits": self.tuning.lr_ratio.to_bits(),
            "freeze_a": self.tuning.freeze_a,
            "weight_decay_bits": self.weight_decay.to_bits(),
            "repeats": repeats,
            "grad_accum": self.grad_accum,
            // What else the resolved run depends on beyond the optimiser options the loop records itself: how the
            // frozen base is held (whatever the automatic choice came to), how the records are rendered, and which
            // base tensors train beside the adapter.
            "base_tier": base_tier,
            "thinking": self.thinking,
            "pack_answers": self.pack_answers,
            "modules_to_save": self.modules_to_save,
            "policy_gradient": policy_gradient.as_ref().map(rl::objective::pg_settings::identity),
        });
        // Named only off its default, so a run that does not set it resumes under the identity it was started with.
        if self.champion_beta != DEFAULT_CHAMPION_BETA {
            identity["champion_beta_bits"] = serde_json::json!(self.champion_beta.to_bits());
        }
        let mut step_work: Vec<model::StepWork> = Vec::new();
        let mut on_step = |s: &model::StepReport| {
            step_work.push(s.work);
            on_progress(&FineTuneProgress::of(s));
            crate::data_parallel::keep_going(self.parallel.as_ref(), s.step, cancel)
        };
        let snapshot_card = format!("{base_id}:local:chat:step");
        let snapshots = match &self.evaluations_dir {
            Some(dir) => {
                std::fs::create_dir_all(dir).map_err(|e| Error::Backend(format!("{}: {e}", dir.display())))?;
                Some(model::AdapterSnapshots { dir, card_id: &snapshot_card, base_id: &base_id, family: arch.family, lora: model::adapter::device::LoraCfg::new(rank, alpha, Vec::new()) })
            }
            None => None,
        };
        let published_card = self.adapter_id.clone().unwrap_or_else(|| format!("{base_id}:local:chat:latest"));
        let published_dir = out_dir.join(PUBLISHED_DIR);
        // A published version's card binds it to the base by digest and, for a run that names itself, says which
        // update of which run it is.
        let regime = if policy_gradient.is_some() { "policy_gradient_lora" } else { "sft_lora" };
        let published_provenance = |update: u32| checkpoint::st::TrainingProvenance {
            hyperparams: serde_json::json!({"rank": rank, "alpha": alpha, "lr": self.lr, "weight_decay": self.weight_decay, "steps_completed": update}),
            trained_from: parent.clone(),
            cycle: self.cycle,
            run: self.run_lineage.as_ref().map(|(run, epoch)| checkpoint::st::RunLineage { run: run.clone(), epoch: *epoch, update }),
            ..checkpoint::st::TrainingProvenance::on_base(regime, seed, gpu_core::backend_name(), base_digest.clone())
        };
        let publication = match publish {
            Some(publish) if self.publish_every > 0 => {
                std::fs::create_dir_all(&published_dir).map_err(|e| Error::Backend(format!("{}: {e}", published_dir.display())))?;
                let snapshots = model::AdapterSnapshots { dir: &published_dir, card_id: &published_card, base_id: &base_id, family: arch.family, lora: model::adapter::device::LoraCfg::new(rank, alpha, Vec::new()) };
                Some(model::Publication { every: self.publish_every, at: &[], initial: self.publish_initial, content: model::Published::Adapter { snapshots, provenance: Some(&published_provenance) }, publish })
            }
            Some(_) => None,
            None if self.publish_every > 0 => return Err(Error::InvalidRequest("ChatFineTune: publish_every hands adapters to a publisher; run it with run_publishing".to_string())),
            None => None,
        };
        let control = model::FitControl { on_step: Some(&mut on_step), state: Some(&state_path), state_every: self.checkpoint_every, identity, snapshots, publish: publication, grad_sync: self.parallel.as_ref().map(crate::DataParallel::grad_sync), reshard: self.parallel.as_ref().and_then(crate::DataParallel::reshard) };
        let held_out_refs: Vec<&Path> = held_out_dirs.iter().map(PathBuf::as_path).collect();
        let (report, trained, scored, policy_gradient) = match policy_gradient {
            Some(config) => {
                let (report, trained, stats, scored) = family.train_policy_gradient(&open, &prepared_dir, stream, &opts, rank, alpha, self.tuning, self.continue_from.as_deref(), control, config, &held_out_refs, &self.modules_to_save).map_err(|e| crate::error::training_error("training", e))?;
                (report, trained, scored, Some(PolicyGradientOutcome { config, stats }))
            }
            None => {
                let (report, trained, scored) = family.train(&open, &prepared_dir, &opts, rank, alpha, self.tuning, self.continue_from.as_deref(), control, &held_out_refs, &self.modules_to_save).map_err(|e| crate::error::training_error("training", e))?;
                (report, trained, scored, None)
            }
        };
        // In-process scores (qwen35): the sets come back in the order they were given.
        let mut in_process = scored.into_iter();
        let mut take_scored = |present: bool| if present { in_process.next() } else { None };
        let (scored_held_out, scored_text) = (take_scored(held_out.is_some() && !held_out_dirs.is_empty()), take_scored(held_out_text.is_some() && !held_out_dirs.is_empty()));
        let as_score = |loss: Option<f32>, set: &model::ScoredSet| HeldOutScore { loss, token_accuracy: None, positions: set.positions, records: set.records, skipped: 0 };
        let base_score = base_score.or(scored_held_out.as_ref().map(|set| as_score(set.base_loss, set)));
        let base_text_score = base_text_score.or(scored_text.as_ref().map(|set| as_score(set.base_loss, set)));

        let (selected_step, selection) = match report.kept_best {
            Some(best) => (best.step, Selection::BestMonitorLoss),
            None => (report.steps_completed, Selection::LastStep),
        };
        let mut outcome = ChatFineTuneOutcome {
            status: FineTuneStatus::Completed,
            adapter: None,
            adapter_digest: None,
            record: None,
            resume_state: None,
            seed,
            steps: self.steps,
            steps_completed: report.steps_completed,
            resumed_at: report.resumed_at,
            initial_loss: Some(report.initial_loss),
            final_loss: report.final_loss,
            train_records: dataset_records,
            replay_records,
            monitor_records: monitor.as_ref().map_or(0, Vec::len),
            eval_every: self.eval_every,
            patience: self.patience,
            curve: report.evaluations.iter().map(|e| MonitorPoint { step: e.step, train_loss: e.train_loss, monitor_loss: e.eval_loss }).collect(),
            selected_step,
            selection,
            stopped_early: report.stopped_early,
            block,
            rank,
            alpha,
            lr: self.lr,
            weight_decay: self.weight_decay,
            trained_from: parent.clone(),
            base_digest: Some(base_digest.clone()),
            base_score,
            tuned_score: None,
            base_text_score,
            tuned_text_score: None,
            base_tier: base_tier.to_string(),
            base_tier_reason,
            step_work,
            policy_gradient,
            held_out_repeats,
            held_out_text_repeats,
            parallel: crate::data_parallel::ParallelReport::of(self.parallel.as_ref(), ran_on),
        };
        if report.interrupted {
            outcome.status = FineTuneStatus::Cancelled;
            outcome.resume_state = Some(state_path);
            return Ok(outcome);
        }

        let adapter_path = out_dir.join(ADAPTER_FILE);
        let adapter_id = self.adapter_id.clone().unwrap_or_else(|| format!("{base_id}:local:chat:latest"));
        let provenance = checkpoint::st::TrainingProvenance {
            code_revision: format!("brain {}", env!("CARGO_PKG_VERSION")),
            regime: if outcome.policy_gradient.is_some() { "policy_gradient_lora" } else { "sft_lora" }.to_string(),
            seed,
            hyperparams: serde_json::json!({
                "rank": rank,
                "alpha": alpha,
                "steps": self.steps,
                "steps_completed": outcome.steps_completed,
                "selected_step": outcome.selected_step,
                "selection": outcome.selection,
                "eval_every": self.eval_every,
                "patience": self.patience,
                "lr": self.lr,
                "weight_decay": self.weight_decay,
                "block": block,
                "train_records": outcome.train_records,
                "replay_records": outcome.replay_records,
                "monitor_records": outcome.monitor_records,
                "policy_gradient": outcome.policy_gradient.as_ref().map(PolicyGradientOutcome::summary_json),
            }),
            environment: gpu_core::backend_name().to_string(),
            gate: None,
            trained_from: parent,
            base_digest: Some(base_digest),
            cycle: self.cycle,
            run: self.run_lineage.as_ref().map(|(run, epoch)| checkpoint::st::RunLineage { run: run.clone(), epoch: *epoch, update: outcome.steps_completed }),
        };
        let dataset_id = match dataset {
            Some(path) => digest(path)?,
            None => "rollout-stream".to_string(),
        };
        trained.save(utf8(&adapter_path)?, &adapter_id, &base_id, Some(&dataset_id), provenance)
            .map_err(|e| Error::Backend(format!("{}: saving the adapter: {e}", adapter_path.display())))?;
        outcome.adapter_digest = Some(digest(&adapter_path)?);
        let adapter_str = utf8(&adapter_path)?;
        outcome.tuned_score = match scored_held_out {
            Some(set) => Some(as_score(set.tuned_loss, &set)),
            None => agreed_score(parallel, held_out.as_ref().zip(scoring_tier).map(|(records, tier)| move || score_with(records, Some(adapter_str), tier)))?,
        };
        outcome.tuned_text_score = match scored_text {
            Some(set) => Some(as_score(set.tuned_loss, &set)),
            None => agreed_score(parallel, held_out_text.as_ref().zip(scoring_tier).map(|(records, tier)| move || score_with(records, Some(adapter_str), tier)))?,
        };
        outcome.adapter = Some(adapter_path);

        let record_path = out_dir.join(RECORD_FILE);
        std::fs::write(&record_path, serde_json::to_vec_pretty(&outcome.record_json(&base_id, &dataset_id)).map_err(|e| Error::Backend(e.to_string()))?)
            .map_err(|e| Error::Backend(format!("{}: {e}", record_path.display())))?;
        outcome.record = Some(record_path);
        // The run is exported; its state would only resume into the same
        // adapter again.
        std::fs::remove_file(&state_path).ok();
        Ok(outcome)
    }
}

/// One completed optimizer step.
#[derive(Clone, Debug, PartialEq)]
pub struct FineTuneProgress {
    /// Steps completed in the whole run (a resumed run continues the count).
    pub step: u32,
    pub steps: u32,
    /// This step's training loss.
    pub loss: f32,
    pub lr: f32,
    /// The global gradient norm of the step, when the model reports it.
    pub grad_norm: Option<f32>,
    /// The held-out loss measured after this step, when the run evaluated at it.
    pub eval_loss: Option<f32>,
    /// What the objective measured in this step, by name: a policy-gradient run's `pg_loss`, `pg_clip_fraction`,
    /// `pg_kl`, `pg_ratio_mean`/`min`/`max`, `pg_mean_advantage`, the teacher-advantage statistics of a
    /// self-distillation run and `pg_scoring_seconds` (the time the step spent scoring examples it drew for the
    /// first time). Empty for a supervised run.
    pub metrics: Vec<(String, f32)>,
    /// What the step measured: its phases' seconds, its token accounting and its device memory.
    pub work: crate::StepWork,
    /// The step's floating-point work as its architecture's training pricer prices it (forward and backward of its
    /// rows, a recomputed forward, its optimizer update), set by [`crate::Pretrain`]; `None` where nothing prices it.
    pub flops: Option<u64>,
    /// What a pipelined model's stages measured in this step (its schedule, wall time, each stage's busy and idle
    /// seconds and op counts); `None` for a model that is not a pipeline, or a step whose micro-batches did not run
    /// through the stages together.
    pub pipeline: Option<crate::PipelineStepReport>,
    /// Where the training loop's wall time has gone so far (optimizer steps, evaluation, checkpoints, waiting for
    /// records), cumulative from the loop's start.
    pub time: crate::LoopTime,
    /// Each auxiliary objective term's loss, weight, contribution, valid tokens and interval for this step
    /// ([`crate::Pretrain::objectives`]); empty without terms.
    pub terms: Vec<crate::TermReport>,
    /// What the run has done in total as of this step, those steps before a resume included: steps attempted,
    /// applied and skipped for non-finite values, tokens forwarded and supervised ([`model::RunLedger`]).
    pub ledger: model::RunLedger,
    /// What the segment did when the run is the PipeTempo experiment arm ([`crate::Pretrain::pipetempo`]): its stages'
    /// local updates, staleness and versions. Such a step is a segment of stage-local updates, never a synchronous
    /// step; `None` for every other run.
    pub tempo: Option<crate::TempoSegmentReport>,
}

impl FineTuneProgress {
    /// The progress of the optimiser step `s` just completed.
    pub(crate) fn of(s: &model::StepReport) -> FineTuneProgress {
        FineTuneProgress { step: s.step, steps: s.steps, loss: s.loss, lr: s.lr, grad_norm: s.grad_norm, eval_loss: s.eval_loss, metrics: s.metrics.iter().map(|(name, value)| (name.to_string(), *value)).collect(), work: s.work, flops: None, pipeline: s.pipeline.clone(), time: s.time, terms: s.terms.clone(), ledger: s.ledger.clone(), tempo: s.tempo.clone() }
    }
}

/// How a fine-tune ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FineTuneStatus {
    /// Every step ran; the adapter and its record are written.
    Completed,
    /// The cancel token stopped it; the resume state is written instead.
    Cancelled,
}

/// What one fine-tune did. Anything not measured is `None`.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatFineTuneOutcome {
    pub status: FineTuneStatus,
    /// The adapter file; `None` unless completed.
    pub adapter: Option<PathBuf>,
    /// `sha256:<hex>` of the adapter file - the digest a [`crate::ChatPipeline`]
    /// serving it reports in its identity.
    pub adapter_digest: Option<String>,
    /// The JSON training record written beside the adapter.
    pub record: Option<PathBuf>,
    /// The resume state a cancelled run left; running again continues it.
    pub resume_state: Option<PathBuf>,
    /// The seed of the fresh adapter's initialisation and the batch order:
    /// the one asked for, the one a continued state was saved with, or the
    /// one drawn. Passing it to [`ChatFineTune::seed`] reproduces the run.
    pub seed: u64,
    pub steps: u32,
    /// Steps completed in the whole run, including any before a resume.
    pub steps_completed: u32,
    /// The step this call resumed at, when it continued a saved state.
    pub resumed_at: Option<u32>,
    /// The training loss estimated before this call's first step.
    pub initial_loss: Option<f32>,
    /// The last step's training loss; `None` when this call ran no step.
    pub final_loss: Option<f32>,
    pub train_records: usize,
    pub replay_records: usize,
    /// Records in the monitoring set ([`ChatFineTune::monitor`]); 0 without one.
    pub monitor_records: usize,
    /// Steps between evaluations; 0 when nothing was evaluated during training.
    pub eval_every: u32,
    /// Evaluations without improvement the run was allowed; 0 when it was
    /// never to stop early.
    pub patience: u32,
    /// Every evaluation taken during training, in order; empty without
    /// [`ChatFineTune::eval_every`].
    pub curve: Vec<MonitorPoint>,
    /// The step whose adapter was exported: the best evaluation's, or the
    /// last step trained.
    pub selected_step: u32,
    /// Why that step.
    pub selection: Selection,
    /// True when the patience ran out before the step budget did.
    pub stopped_early: bool,
    /// The training row length, sized to the longest record.
    pub block: u32,
    pub rank: u32,
    pub alpha: f32,
    /// The peak learning rate of the run.
    pub lr: f32,
    /// The AdamW weight decay of the run.
    pub weight_decay: f32,
    /// The digest of the adapter this run continued, if it continued one.
    pub trained_from: Option<String>,
    /// `sha256:<hex>` of the base checkpoint file the adapter was trained on -
    /// the digest its card records as `TrainingProvenance::base_digest`, so a
    /// caller binding the adapter to its base need not hash the base again.
    /// `None` when the run did not compute it.
    pub base_digest: Option<String>,
    /// The base on the held-out records; `None` without [`ChatFineTune::held_out`].
    pub base_score: Option<HeldOutScore>,
    /// Base plus the new adapter on the same records; `None` unless
    /// completed with a held-out set.
    pub tuned_score: Option<HeldOutScore>,
    /// The base on the [`ChatFineTune::held_out_text`] records.
    pub base_text_score: Option<HeldOutScore>,
    /// Base plus the new adapter on the same records.
    pub tuned_text_score: Option<HeldOutScore>,
    /// Of the [`ChatFineTune::held_out`] examples, those the run also trains on (the same tokens with the same
    /// supervision as a training row): a held-out set may repeat training records on purpose, to measure fit, and
    /// its score is then partly a training score. `None` without a held-out set.
    pub held_out_repeats: Option<usize>,
    /// The same for the [`ChatFineTune::held_out_text`] examples.
    pub held_out_text_repeats: Option<usize>,
    /// The tier the frozen base was held at (`f32`, `bf16`, `int8` or `nf4`) and why: asked for, or the
    /// automatic choice ([`choose_base_tier`]) with its reason.
    pub base_tier: String,
    pub base_tier_reason: String,
    /// What every completed step of this call measured, in step order: the
    /// seconds its phases took and the tokens it accounted for
    /// ([`model::StepWork`]). A resumed run reports the steps it took, not
    /// those the state it resumed already trained. The training record carries
    /// the same, with the totals, under `step_work` and `work`.
    pub step_work: Vec<model::StepWork>,
    /// How a [`ChatFineTune::policy_gradient`] run was trained and what each step measured; `None` for a
    /// supervised run.
    pub policy_gradient: Option<PolicyGradientOutcome>,
    /// How the run was spread over ranks, cards and servers, as it ran ([`crate::ParallelReport`]).
    pub parallel: crate::ParallelReport,
}

/// A [`ChatFineTune::policy_gradient`] run: its settings and the statistics of every optimiser step it took.
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyGradientOutcome {
    pub config: PolicyGradientConfig,
    /// Per step: the mean advantage-weighted loss, clip fraction, KL to the reference and importance-ratio range
    /// ([`rl::objective::external::PolicyGradientStep`]), and how the behaviour policy was known for the dataset's
    /// tokens.
    pub stats: PolicyGradientStats,
}

impl PolicyGradientOutcome {
    /// The settings, the dataset's make-up and the run's means: what the adapter's card and the training record say
    /// about how it was trained.
    pub(crate) fn summary_json(&self) -> serde_json::Value {
        let s = &self.stats;
        let mut summary = self.settings_json();
        let measured = serde_json::json!({
            "behaviour": s.behaviour.name(),
            "sequences_with_teacher": s.sequences_with_teacher,
            "sequences_with_teacher_logprobs": s.sequences_with_teacher_logprobs,
            "sequences_with_teacher_logprob": s.sequences_with_teacher_logprob,
            "sequences_capped": s.sequences_capped,
            "sequences_with_advantage": s.sequences_with_advantage,
            "sequences_imitation": s.sequences_imitation,
            "tokens_recorded_behavior": s.tokens_recorded_behavior,
            "tokens_start_of_run_behavior": s.tokens_start_of_run_behavior,
            "sequences_truncated": s.sequences_truncated,
            "steps_skipped_nonfinite": s.steps_skipped_nonfinite,
            "steps_skipped_guard": s.steps_skipped_guard,
            "numerics": s.numerics,
            "mean_loss": s.mean_loss(),
            "mean_clip_fraction": s.mean_clip_fraction(),
            "mean_clip_fraction_dual": s.mean_clip_fraction_dual(),
            "mean_kl": s.mean_kl(),
            // The card is part of the adapter's bytes, so it holds what the run computed and nothing it timed: a
            // run resumed from its saved state scores again the examples its predecessor scored, and a step's
            // scoring time would make the resumed adapter's digest differ from the uninterrupted one's.
            "last_step": s.steps.last().map(|step| {
                let mut step = serde_json::to_value(step).unwrap_or_default();
                if let Some(fields) = step.as_object_mut() {
                    fields.remove("scoring_seconds");
                }
                step
            }),
        });
        if let (Some(fields), serde_json::Value::Object(more)) = (summary.as_object_mut(), measured) {
            fields.extend(more);
        }
        summary
    }

    /// What a run's report says of its policy gradient: the statistics without the per-step series, the number of steps
    /// and every setting the run trained with.
    pub(crate) fn report_json(&self) -> serde_json::Value {
        let mut stats = serde_json::to_value(&self.stats).unwrap_or(serde_json::Value::Null);
        if let Some(fields) = stats.as_object_mut() {
            fields.remove("steps");
            fields.insert("steps_taken".into(), serde_json::json!(self.stats.steps.len()));
            // Every setting the run trained with, a named algorithm expanded and the request's own settings over it.
            fields.insert("settings".into(), self.settings_json());
        }
        stats
    }

    /// Every setting the run trained with, in wire form: what a named algorithm expanded to, with the settings a caller
    /// named over it.
    pub fn settings_json(&self) -> serde_json::Value {
        rl::objective::pg_settings::settings(&self.config)
    }
}

impl ChatFineTuneOutcome {
    /// The run's report: the one document every front end returns for a finished chat fine-tune (the served `train`
    /// job's result, `brain finetune`'s `report.json`): the totals, held-out scores before and after, the training
    /// curve and the selected step. The per-step series stay in the training record.
    pub fn report(&self) -> serde_json::Value {
        let score = |score: Option<HeldOutScore>| match score {
            Some(s) => serde_json::json!({"loss": s.loss, "token_accuracy": s.token_accuracy, "positions": s.positions, "records": s.records, "skipped": s.skipped}),
            None => serde_json::Value::Null,
        };
        let policy_gradient = self.policy_gradient.as_ref().map(PolicyGradientOutcome::report_json);
        serde_json::json!({
            "adapter_sha256": self.adapter_digest,
            "base_digest": self.base_digest,
            "trained_from": self.trained_from,
            "records": self.train_records,
            "replay_records": self.replay_records,
            "monitor_records": self.monitor_records,
            "block": self.block,
            "seed": self.seed,
            "steps": self.steps,
            "steps_completed": self.steps_completed,
            "resumed_at": self.resumed_at,
            "rank": self.rank,
            "alpha": self.alpha,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "base_tier": self.base_tier,
            "base_tier_reason": self.base_tier_reason,
            "base_score": score(self.base_score),
            "tuned_score": score(self.tuned_score),
            "base_text_score": score(self.base_text_score),
            "tuned_text_score": score(self.tuned_text_score),
            "held_out_repeats": self.held_out_repeats,
            "held_out_text_repeats": self.held_out_text_repeats,
            "eval_every": self.eval_every,
            "patience": self.patience,
            "curve": self.curve.iter().map(|p| serde_json::json!({"step": p.step, "train_loss": p.train_loss, "monitor_loss": p.monitor_loss})).collect::<Vec<_>>(),
            "selected_step": self.selected_step,
            "selection": self.selection,
            "stopped_early": self.stopped_early,
            "policy_gradient": policy_gradient,
            "parallel": self.parallel,
        })
    }

    fn record_json(&self, base_id: &str, dataset_id: &str) -> serde_json::Value {
        let score = |s: &Option<HeldOutScore>| {
            s.as_ref().map(|s| serde_json::json!({ "loss": s.loss, "token_accuracy": s.token_accuracy, "positions": s.positions, "records": s.records, "skipped": s.skipped }))
        };
        serde_json::json!({
            "base": base_id,
            "base_digest": self.base_digest,
            "dataset": dataset_id,
            "adapter_digest": self.adapter_digest,
            "seed": self.seed,
            "trained_from": self.trained_from,
            "steps": self.steps,
            "steps_completed": self.steps_completed,
            "resumed_at": self.resumed_at,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "train_records": self.train_records,
            "replay_records": self.replay_records,
            "monitor_records": self.monitor_records,
            "eval_every": self.eval_every,
            "patience": self.patience,
            "curve": self.curve.iter().map(|p| serde_json::json!({ "step": p.step, "train_loss": p.train_loss, "monitor_loss": p.monitor_loss })).collect::<Vec<_>>(),
            "selected_step": self.selected_step,
            "selection": self.selection,
            "stopped_early": self.stopped_early,
            "block": self.block,
            "rank": self.rank,
            "alpha": self.alpha,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "base_score": score(&self.base_score),
            "tuned_score": score(&self.tuned_score),
            "base_text_score": score(&self.base_text_score),
            "tuned_text_score": score(&self.tuned_text_score),
            "held_out_repeats": self.held_out_repeats,
            "held_out_text_repeats": self.held_out_text_repeats,
            "base_tier": self.base_tier,
            "base_tier_reason": self.base_tier_reason,
            "step_work": step_work_json(self.first_step(), &self.step_work),
            "work": work_json(&self.step_work),
            "policy_gradient": self.policy_gradient.as_ref().map(|p| {
                let mut summary = p.summary_json();
                summary["steps"] = serde_json::json!(p.stats.steps);
                summary
            }),
        })
    }

    /// The first step this call trained (a resumed call continues the count).
    fn first_step(&self) -> u32 {
        self.resumed_at.unwrap_or(0) + 1
    }
}

/// One object per completed step of a call: `step` (counted from `first_step`), the four phases and their `step_s`,
/// and the token accounting. What a run's training record carries under `step_work`.
pub(crate) fn step_work_json(first_step: u32, step_work: &[model::StepWork]) -> Vec<serde_json::Value> {
    step_work
        .iter()
        .enumerate()
        .map(|(i, w)| {
            serde_json::json!({
                "step": first_step + i as u32,
                "prepare_s": w.prepare_secs,
                "forward_s": w.forward_secs,
                "backward_s": w.backward_secs,
                "optimizer_s": w.optimizer_secs,
                "step_s": w.step_secs(),
                "useful_tokens": w.useful_tokens,
                "computed_tokens": w.computed_tokens,
                "padded_tokens": w.padded_tokens(),
                "supervised_positions": w.supervised_positions,
                "device_peak_bytes": w.device_memory.map(|m| m.peak_live),
                "device_reserved_bytes": w.device_memory.map(|m| m.reserved),
                "eliminated": eliminated_json(&w.eliminated),
            })
        })
        .collect()
}

/// Work the passes left out because it could not change the result ([`model::EliminatedWork`]): LM-head rows computed
/// in neither pass and the FLOPs of the GEMMs not dispatched.
fn eliminated_json(w: &model::EliminatedWork) -> serde_json::Value {
    serde_json::json!({ "head_rows": w.head_rows, "forward_flops": w.forward_flops, "backward_flops": w.backward_flops })
}

/// The totals of [`step_work_json`] and the rates that follow from them: the numbers an optimization of the step is
/// compared on. What a run's training record carries under `work`.
pub(crate) fn work_json(step_work: &[model::StepWork]) -> serde_json::Value {
    let sum_secs = |k: fn(&model::StepWork) -> f64| step_work.iter().map(k).sum::<f64>();
    let (prepare, forward, backward, optimizer) = (sum_secs(|w| w.prepare_secs), sum_secs(|w| w.forward_secs), sum_secs(|w| w.backward_secs), sum_secs(|w| w.optimizer_secs));
    let useful: u64 = step_work.iter().map(|w| w.useful_tokens).sum();
    let computed: u64 = step_work.iter().map(|w| w.computed_tokens).sum();
    // Each step's padding is what it paid over its own useful tokens, so a
    // step that computed fewer than it held is not credited against one
    // that overran.
    let padded: u64 = step_work.iter().map(model::StepWork::padded_tokens).sum();
    let supervised: u64 = step_work.iter().map(|w| w.supervised_positions).sum();
    let mut eliminated = model::EliminatedWork::default();
    step_work.iter().for_each(|w| eliminated += w.eliminated);
    let step_secs = prepare + forward + backward + optimizer;
    serde_json::json!({
        "steps": step_work.len(),
        "prepare_s": prepare,
        "forward_s": forward,
        "backward_s": backward,
        "optimizer_s": optimizer,
        "step_s": step_secs,
        "useful_tokens": useful,
        "computed_tokens": computed,
        "padded_tokens": padded,
        "supervised_positions": supervised,
        "eliminated": eliminated_json(&eliminated),
        "useful_tokens_per_s": if step_secs > 0.0 { useful as f64 / step_secs } else { 0.0 },
        "computed_tokens_per_s": if step_secs > 0.0 { computed as f64 / step_secs } else { 0.0 },
    })
}

/// One evaluation of the monitoring set during training.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MonitorPoint {
    /// Steps completed when it was taken.
    pub step: u32,
    /// The mean training loss of the steps since the previous evaluation.
    pub train_loss: f32,
    /// The mean per-token loss over the monitoring records.
    pub monitor_loss: f32,
}

/// Which step's adapter a fine-tune exported.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Selection {
    /// The last step trained: the run did not select on the monitoring loss.
    LastStep,
    /// The evaluation with the lowest monitoring loss.
    BestMonitorLoss,
}

/// Teacher-forced cross-entropy of a model on held-out chat records, over
/// exactly the positions training supervises.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeldOutScore {
    /// Mean per-token cross-entropy over the supervised positions (lower is
    /// better); `None` when no position was scored.
    pub loss: Option<f32>,
    /// Fraction of supervised positions whose greedy next token was right;
    /// `None` when no position was scored.
    pub token_accuracy: Option<f64>,
    /// Supervised positions scored.
    pub positions: usize,
    /// Records scored.
    pub records: usize,
    /// Records skipped (longer than the scoring row, or not encodable).
    pub skipped: usize,
}

impl HeldOutScore {
    /// A value no f32's bits are: an absent loss on the wire.
    const NO_LOSS: u64 = 1 << 32;

    /// The score as exact words, to hand it to the other ranks of a group.
    fn words(&self) -> Vec<u64> {
        let loss = self.loss.map_or(Self::NO_LOSS, |l| u64::from(l.to_bits()));
        vec![loss, u64::from(self.token_accuracy.is_some()), self.token_accuracy.map_or(0, f64::to_bits), self.positions as u64, self.records as u64, self.skipped as u64]
    }

    /// The inverse of [`Self::words`]; `None` for anything it could not have produced.
    fn of_words(words: &[u64]) -> Option<HeldOutScore> {
        let &[loss, has_accuracy, accuracy, positions, records, skipped] = words else { return None };
        let loss = match loss {
            Self::NO_LOSS => None,
            bits => Some(f32::from_bits(u32::try_from(bits).ok()?)),
        };
        let token_accuracy = match has_accuracy {
            0 => None,
            1 => Some(f64::from_bits(accuracy)),
            _ => return None,
        };
        Some(HeldOutScore { loss, token_accuracy, positions: usize::try_from(positions).ok()?, records: usize::try_from(records).ok()?, skipped: usize::try_from(skipped).ok()? })
    }
}

/// Score `base` - optionally with `adapter` folded in, exactly as serving it
/// would - on the held-out chat records in `held_out`. `base` is resolved
/// like [`ChatFineTune::from_pretrained`]'s; the tokenizer and template come
/// from its directory. The scoring row fits the longest record, so none is
/// skipped for length.
pub fn score_chat(base: &str, adapter: Option<&Path>, held_out: &Path) -> Result<HeldOutScore> {
    let store_root = loader::model_dir::resolve(None);
    let (weights, model_dir, _) = loader::model_dir::resolve_base(base, store_root.as_deref()).map_err(Error::ModelNotFound)?;
    let open = qwen3::store_checkpoint_path(&weights, &model_dir);
    let weights_str = utf8(&open)?;
    qwen3::checkpoint_config(weights_str).map_err(Error::Backend)?;
    let (tok, tmpl) = tokenizer_and_template(&model_dir)?;
    let records = Asked { tok: &tok, tmpl: &tmpl, no_think: None, render: data::chat::RenderOpts::default(), pack: false, images: &data::chat::TextOnly::TRAINER }.read(held_out)?;
    let mut longest = 0usize;
    for (i, r) in records.iter().enumerate() {
        let (ids, _) = r.encode(&tok, &tmpl).map_err(|e| Error::Backend(format!("{}: record {}: {e}", held_out.display(), i + 1)))?;
        longest = longest.max(ids.len());
    }
    let adapter = match adapter {
        Some(path) => {
            checkpoint::st::read_card(utf8(path)?).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))?;
            Some(utf8(path)?)
        }
        None => None,
    };
    Ok(score_records(weights_str, adapter, &tok, &tmpl, &records, block_for(longest, None)?, qwen3::Dtype::F32, data::chat::RenderOpts::default()))
}

/// Per-token log-probabilities of `targets` given `tokens` under `base`
/// (optionally with `adapter` applied at run time, exactly as serving it
/// would), with every logit multiplied by `logit_scale` first: `1/T` scores
/// under the distribution a sampler at temperature `T` drew from, `1.0` the
/// plain model. `targets[i]` is the token that follows `tokens[i]`; an
/// [`crate::IGNORE_TARGET`] target scores `0.0`. Pass no `adapter` to score under the
/// frozen reference of a preference or policy-gradient objective: the same
/// base, adapter disabled.
///
/// `base` is resolved like [`ChatFineTune::from_pretrained`]'s. The scores are
/// the ones a trainer's `batch_token_logprobs` reads off its own forward, from
/// the full `logits_all` pass, so this is the always-correct oracle to compare
/// a training run against, not the fast path inside one.
pub fn score_tokens(base: &str, adapter: Option<&Path>, tokens: &[u32], targets: &[u32], logit_scale: f32, device: &Device) -> Result<Vec<f32>> {
    if tokens.is_empty() || tokens.len() != targets.len() {
        return Err(Error::MissingArgument(format!("score_tokens: need as many targets as tokens (got {} tokens, {} targets) and at least one", tokens.len(), targets.len())));
    }
    if !(logit_scale.is_finite() && logit_scale > 0.0) {
        return Err(Error::MissingArgument(format!("score_tokens: the logit scale must be finite and positive, got {logit_scale}")));
    }
    let store_root = loader::model_dir::resolve(None);
    let (weights, model_dir, _) = loader::model_dir::resolve_base(base, store_root.as_deref()).map_err(Error::ModelNotFound)?;
    let open = qwen3::store_checkpoint_path(&weights, &model_dir);
    let weights_str = utf8(&open)?;
    let cfg = qwen3::checkpoint_config(weights_str).map_err(Error::Backend)?;
    if let Some(&bad) = tokens.iter().chain(targets.iter().filter(|&&t| t != model::IGNORE)).find(|&&t| t >= cfg.vocab) {
        return Err(Error::Backend(format!("score_tokens: token {bad} is outside the model's vocabulary of {}", cfg.vocab)));
    }
    crate::device::resolve(device)?;
    let mut scored = qwen3::Qwen::load_inference(weights_str, 1, tokens.len() as u32);
    if let Some(path) = adapter {
        scored.attach_adapter(utf8(path)?).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))?;
    }
    Ok(model::logprobs::token_logprobs_scaled(&scored, tokens, targets, logit_scale).expect("a language model has logits"))
}

#[allow(clippy::too_many_arguments)]
/// `score`, when there is a set to score, run on rank 0 of `parallel`'s group only and its result handed to every
/// rank: the replicas hold the same model, so a second rank scoring the same records would repeat the work for the
/// same numbers. Every rank runs it when the group shards the parameters (its forward needs them all), and so does a
/// run that is no rank. Every rank must make the same call (whether there is a set is the request's, the same on
/// every rank).
pub(crate) fn agreed_score(parallel: Option<&crate::DataParallel>, score: Option<impl FnOnce() -> HeldOutScore>) -> Result<Option<HeldOutScore>> {
    let Some(score) = score else { return Ok(None) };
    let Some(rank) = parallel.filter(|p| p.sharding() != model::zero::Sharding::Parameters) else { return Ok(Some(score())) };
    let mine = (rank.rank() == 0).then(score);
    let words = mine.as_ref().map(HeldOutScore::words).unwrap_or_default();
    let agreed = rank.share_from_root(&words)?;
    match mine {
        Some(mine) => Ok(Some(mine)),
        None => HeldOutScore::of_words(&agreed).map(Some).ok_or_else(|| Error::Backend(format!("rank 0 sent {} words for a held-out score", agreed.len()))),
    }
}

fn score_records(weights: &str, adapter: Option<&str>, tok: &QwenBpe, tmpl: &ChatTemplate, records: &[ChatSample], block: u32, tier: qwen3::Dtype, render: data::chat::RenderOpts) -> HeldOutScore {
    let s = qwen3::eval::score_chat_rendered(weights, adapter, tok, tmpl, records, block, tier, render);
    HeldOutScore { loss: (s.positions > 0).then_some(s.loss), token_accuracy: s.token_accuracy, positions: s.positions, records: s.samples, skipped: s.skipped }
}

/// One record's teacher-forced readout.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordReadout {
    /// Index of the record in the file (0-based, input order).
    pub record: usize,
    /// Tokens the record encoded to.
    pub tokens: usize,
    /// Its supervised positions, ascending: each the model's log-probability of
    /// the recorded token and the token it would have picked itself.
    pub positions: Vec<TokenScore>,
}

/// A teacher-forced scoring pass over a record set.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TokenReadout {
    /// One entry per record, in the file's order.
    pub records: Vec<RecordReadout>,
    /// Supervised positions scored in all.
    pub positions: usize,
    /// Mean log-probability over those positions: higher means the model finds
    /// the records more likely (the mean log-probability, not the loss).
    pub mean_logprob: Option<f32>,
}

/// Teacher-forced per-position readouts of the records in `records` under the
/// 27B (`qwen35`) trainer's OWN forward, with `adapter` loaded and NO optimizer
/// step - the in-process side of a train-serve agreement measurement.
///
/// `base` is resolved like [`ChatFineTune::from_pretrained`]'s; the tokenizer
/// and chat template come from its directory, so a chat record is rendered the
/// way this checkpoint does (a file of `{"ids", "mask"}` token records is scored
/// as written instead - the form to use when the training run rendered a record
/// differently from its JSON). The records are laid out and walked by the same
/// batching a training step uses, so a position scored here is a position
/// trained there.
///
/// The model is built as a fine-tune builds it - the frozen base at bf16 with
/// LoRA adapters - and `adapter`'s rank and scale are read from its own card;
/// `tuning` supplies what the card does not carry (the adapter method and
/// whether its scale is rsLoRA's). With no adapter the fresh zero-delta
/// initialisation leaves the base's logits unchanged, so the base arm scores
/// the base exactly. The scoring row is the longest record (at least 64
/// tokens), one record at a time.
pub fn score_tokens_qwen35(base: &str, adapter: Option<&Path>, records: &Path, tuning: model::adapter::device::AdapterTuning, device: &Device) -> Result<TokenReadout> {
    let store_root = loader::model_dir::resolve(None);
    let (weights, model_dir, _) = loader::model_dir::resolve_base(base, store_root.as_deref()).map_err(Error::ModelNotFound)?;
    let open = qwen3::store_checkpoint_path(&weights, &model_dir);
    let (tok, tmpl) = tokenizer_and_template(&model_dir)?;
    let read = qwen35::score::read_records(records, &tok, &tmpl).map_err(Error::Backend)?;
    crate::device::resolve(device)?;
    let longest = read.iter().map(|r| r.ids.len()).max().unwrap_or(0);
    let block = u32::try_from(longest).map_err(|_| Error::Backend(format!("the longest record is {longest} tokens, past the largest supported row")))?.max(MIN_BLOCK);
    let seed = resolve_seed(None, None)?;
    let opts = fit_opts(0, block, SCORE_LR, seed);
    let run = qwen35::finetune::StreamedRun::uniform(qwen3::Dtype::BF16, true, qwen35::finetune::LongSeqOverrides::default());
    let scored = qwen35::finetune::score_records_streamed(&open, adapter, tuning, &read, &opts, &run).map_err(|e| Error::Backend(format!("scoring {}: {e}", records.display())))?;
    let positions = scored.positions;
    let sum: f64 = scored.records.iter().flatten().map(|s| s.logprob as f64).sum();
    Ok(TokenReadout {
        records: read
            .iter()
            .zip(scored.records)
            .enumerate()
            .map(|(record, (r, positions))| RecordReadout { record, tokens: r.ids.len(), positions })
            .collect(),
        positions,
        mean_logprob: (positions > 0).then(|| (sum / positions as f64) as f32),
    })
}

/// The held-out split of a chat dataset, written as the ids and masks the
/// trainer encodes, one JSONL line per record.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldOutRecords {
    /// The records file written (`{"ids":[...],"mask":[...]}` per line).
    pub out: PathBuf,
    /// The manifest beside it: the dataset's digest, the rule, and the counts.
    pub manifest: PathBuf,
    /// Raw dataset records the rule held out (before a record is split into one
    /// example per supervised answer).
    pub held_out: usize,
    /// Lines written: the examples the trainer would encode for them.
    pub emitted: usize,
    /// Tokens and supervised positions in all the emitted examples.
    pub tokens: usize,
    pub positions: usize,
}

/// The fractions a run's held-out split is made by: a tenth of the examinable
/// records, whole groups, grown to eight groups within a quarter - the rule
/// `split_dataset_file` applies before a run carves its monitoring set, and so
/// the split whose positions a run reports as its held-out score.
const HELD_OUT_SHARE: f64 = 0.1;
const HELD_OUT_MIN_GROUPS: usize = 8;
const HELD_OUT_MOST: f64 = 0.25;
/// The fewest records the rule splits at all (one to train on, one to hold out).
const SPLIT_MIN_RECORDS: usize = 2;

/// What one dataset record says about where it belongs (see [`held_out_flags`]).
struct Membership {
    /// `metadata.group`: the source text records share. `None` is its own.
    group: Option<String>,
    /// `metadata.task` or a non-empty `metadata.experiences`: it has a question
    /// a model can be examined on. One that has not follows its group.
    examinable: bool,
    /// `metadata.split`: a side the producer fixed, which no rule moves.
    side: Option<FixedSide>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FixedSide {
    Train,
    HeldOut,
}

impl Membership {
    fn of(record: &str) -> Membership {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(record) else {
            return Membership { group: None, examinable: true, side: None };
        };
        let metadata = &value["metadata"];
        Membership {
            group: metadata["group"].as_str().map(str::to_string),
            examinable: metadata["task"].is_string() || metadata["experiences"].as_array().is_some_and(|e| !e.is_empty()),
            side: match metadata["split"].as_str() {
                Some("train") => Some(FixedSide::Train),
                Some("held_out") => Some(FixedSide::HeldOut),
                _ => None,
            },
        }
    }
}

/// Which records of `records` a run holds out: `None` when there are too few
/// records to split.
///
/// The rule is the one a training run applies before it carves its monitoring
/// set: whole groups only (a group divided between training and scoring would
/// train on what it is later judged by), a tenth of the examinable records or
/// one whole group at least, grown to [`HELD_OUT_MIN_GROUPS`] groups while the
/// set stays within [`HELD_OUT_MOST`] of them - walked from the LAST record
/// backwards, so the split is a pure function of the file, with no seed and no
/// clock in it. A record whose producer fixed its side stays there, and a
/// record sharing its group follows it.
fn held_out_flags(records: &[String]) -> Option<Vec<bool>> {
    if records.len() < SPLIT_MIN_RECORDS {
        return None;
    }
    let memberships: Vec<Membership> = records.iter().map(|r| Membership::of(r)).collect();
    let mut fixed: std::collections::HashMap<&str, FixedSide> = std::collections::HashMap::new();
    for m in &memberships {
        if let (Some(group), Some(side)) = (m.group.as_deref(), m.side) {
            let entry = fixed.entry(group).or_insert(side);
            if side == FixedSide::Train {
                *entry = FixedSide::Train;
            }
        }
    }
    let followed = |m: &Membership| m.group.as_deref().and_then(|g| fixed.get(g)).copied();
    let free: Vec<usize> = (0..memberships.len()).filter(|&n| memberships[n].side.is_none() && followed(&memberships[n]).is_none()).collect();
    let mut held: Vec<bool> = memberships.iter().map(|m| m.side.or_else(|| followed(m)) == Some(FixedSide::HeldOut)).collect();
    if free.len() < SPLIT_MIN_RECORDS {
        return Some(held);
    }
    let loose: Vec<&Membership> = free.iter().map(|&n| &memberships[n]).collect();
    for (&n, chosen) in free.iter().zip(choose_held_out(&loose)) {
        held[n] = chosen;
    }
    Some(held)
}

/// Which of `memberships` (no side fixed) the held-out rule takes out.
fn choose_held_out(memberships: &[&Membership]) -> Vec<bool> {
    let keys: Vec<String> = memberships.iter().enumerate().map(|(n, m)| m.group.clone().unwrap_or_else(|| format!("\u{0}sample-{n}"))).collect();
    // The units and the counts are the examinable records'.
    let units: Vec<usize> = (0..memberships.len()).filter(|&n| memberships[n].examinable).collect();
    let mut sizes: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for &n in &units {
        *sizes.entry(keys[n].as_str()).or_default() += 1;
    }
    let of_units = |share: f64| (units.len() as f64 * share).floor() as usize;
    let wanted = of_units(HELD_OUT_SHARE).max(1);
    let half = units.len() / 2;
    let most = of_units(HELD_OUT_MOST);
    let mut held: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut count = 0;
    for &n in units.iter().rev() {
        if count >= wanted && held.len() >= HELD_OUT_MIN_GROUPS {
            break;
        }
        let key = keys[n].as_str();
        if held.contains(key) {
            continue;
        }
        let size = sizes[key];
        let for_the_tenth = count < wanted && count + size <= half;
        let for_the_groups = held.len() < HELD_OUT_MIN_GROUPS && count + size <= most;
        if for_the_tenth || for_the_groups {
            held.insert(key);
            count += size;
        }
    }
    keys.iter().map(|key| held.contains(key.as_str())).collect()
}

/// The held-out split of the chat dataset at `dataset`, written as the ids and
/// masks the trainer encodes (`{"ids":[...],"mask":[...]}` per line, in dataset
/// order) to `out`, with a manifest naming the dataset, the rule and the counts
/// beside it.
///
/// This is the set a run reports as its held-out score: the records the rule
/// holds out whole, read exactly as `ChatFineTune` reads them for that run
/// (`.thinking(thinking)` decides whether a supervised answer follows the
/// model's no-think block, and a record with several supervised answers - a tool
/// trajectory - becomes one example per answer, as training encodes it). The
/// ids and masks are therefore the ones the evidence was measured on, not a
/// re-rendering of the chat JSON, and the same file scores the served and the
/// in-process side of a train-serve comparison.
///
/// The split is deterministic: the rule reads the dataset's `metadata.group`,
/// `metadata.task`/`metadata.experiences` and `metadata.split` in file order,
/// with no seed and no clock, so the same dataset emits the same bytes.
pub fn emit_held_out_records(base: &str, dataset: &Path, out: &Path, thinking: bool, models_dir: Option<&Path>) -> Result<HeldOutRecords> {
    let store_root = loader::model_dir::resolve(models_dir.and_then(|d| d.to_str()));
    let (_weights, model_dir, _) = loader::model_dir::resolve_base(base, store_root.as_deref()).map_err(Error::ModelNotFound)?;
    let (tok, tmpl) = tokenizer_and_template(&model_dir)?;
    let text = std::fs::read_to_string(dataset).map_err(|e| Error::Backend(format!("{}: {e}", dataset.display())))?;
    let raw: Vec<String> = text.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_string).collect();
    let flags = held_out_flags(&raw).ok_or_else(|| Error::Backend(format!("{}: holds {} record(s); a split needs at least {SPLIT_MIN_RECORDS}", dataset.display(), raw.len())))?;
    let held: Vec<&String> = raw.iter().zip(&flags).filter(|(_, &h)| h).map(|(r, _)| r).collect();
    if held.is_empty() {
        return Err(Error::Backend(format!(
            "{}: no whole group could be held out ({} record(s), {} group(s)): dividing a group would train on what a score measures",
            dataset.display(),
            raw.len(),
            raw.iter().map(|r| Membership::of(r).group).collect::<std::collections::BTreeSet<_>>().len()
        )));
    }
    let held_groups: std::collections::BTreeSet<Option<String>> = held.iter().map(|r| Membership::of(r).group).collect();
    let kept_groups: std::collections::BTreeSet<Option<String>> = raw.iter().zip(&flags).filter(|(_, &h)| !h).map(|(r, _)| Membership::of(r).group).collect();
    // The trainer reads its records from a file; so does this, through the SAME
    // reader, so the rendering (per-answer examples, the no-think block) cannot
    // differ from the run's.
    // Staged where only this user can read it (`capability::scratch`): the
    // records are someone's training data.
    let scratch = capability::scratch::scratch_dir("held-out").map_err(|e| Error::Backend(format!("a scratch directory for the held-out records: {e}")))?;
    let tmp = scratch.join("held-out.jsonl");
    std::fs::write(&tmp, held.iter().map(|r| r.as_str()).collect::<Vec<_>>().join("\n")).map_err(|e| Error::Backend(format!("{}: {e}", tmp.display())))?;
    let no_think = if thinking { None } else { tmpl.no_think_block() };
    let render = data::chat::RenderOpts { keep_reasoning: no_think.is_some() };
    let asked = Asked { tok: &tok, tmpl: &tmpl, no_think: no_think.as_deref(), render, pack: false, images: &data::chat::TextOnly::TRAINER };
    let samples = asked.read(&tmp);
    std::fs::remove_dir_all(&scratch).ok();
    let samples = samples?;
    let (mut tokens, mut positions, mut lines) = (0usize, 0usize, String::new());
    for (at, sample) in samples.iter().enumerate() {
        let (ids, mask) = sample.encode_with(&tok, &tmpl, render).map_err(|e| Error::Backend(format!("{}: held-out example {} cannot be encoded: {e}", dataset.display(), at + 1)))?;
        let supervised = mask.iter().enumerate().skip(1).filter(|(_, &m)| m).count();
        if supervised == 0 {
            return Err(Error::Backend(format!("{}: held-out example {} encodes to {} token(s) with no supervised position, so it would score nothing", dataset.display(), at + 1, ids.len())));
        }
        tokens += ids.len();
        positions += supervised;
        let ids_json: Vec<String> = ids.iter().map(u32::to_string).collect();
        let mask_json: Vec<&str> = mask.iter().map(|&m| if m { "true" } else { "false" }).collect();
        lines.push_str(&format!("{{\"ids\":[{}],\"mask\":[{}]}}\n", ids_json.join(","), mask_json.join(",")));
    }
    if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| Error::Backend(format!("{}: {e}", dir.display())))?;
    }
    std::fs::write(out, &lines).map_err(|e| Error::Backend(format!("{}: {e}", out.display())))?;
    let manifest = out.with_extension("manifest.json");
    let record = serde_json::json!({
        "emitter": "brain::emit_held_out_records",
        "code_revision": format!("brain {}", env!("CARGO_PKG_VERSION")),
        "dataset": { "path": dataset.display().to_string(), "sha256": digest(dataset)?, "records": raw.len() },
        "rule": {
            "by": "metadata.group, whole groups only",
            "share": HELD_OUT_SHARE,
            "min_groups": HELD_OUT_MIN_GROUPS,
            "most": HELD_OUT_MOST,
            "min_records": SPLIT_MIN_RECORDS,
            "walk": "last record backwards, no seed",
        },
        "held_out": {
            "records": held.len(),
            "groups": held_groups.len(),
            "train_groups": kept_groups.len(),
            "group_names": held_groups.iter().map(|g| g.clone().unwrap_or_else(|| "(ungrouped)".to_string())).collect::<Vec<_>>(),
        },
        "emitted": { "records": samples.len(), "tokens": tokens, "positions": positions, "thinking": thinking, "out": out.display().to_string() },
    });
    std::fs::write(&manifest, serde_json::to_vec_pretty(&record).map_err(|e| Error::Backend(e.to_string()))?).map_err(|e| Error::Backend(format!("{}: {e}", manifest.display())))?;
    Ok(HeldOutRecords { out: out.to_path_buf(), manifest, held_out: held.len(), emitted: samples.len(), tokens, positions })
}

/// The LoRA rank and alpha of a run, and the digest of the adapter it
/// continues: a fresh adapter is rank 8 (or `rank`) at alpha `2 * rank`; a
/// continued one is its own rank - a different requested rank is refused -
/// and its own alpha. `alpha` overrides either.
pub(crate) fn lora_shape(continue_from: Option<&Path>, rank: Option<u32>, alpha: Option<f32>, tuning: model::adapter::device::AdapterTuning) -> Result<(u32, f32, Option<String>)> {
    tuning.validate().map_err(Error::Backend)?;
    let (rank, default_alpha, parent) = match continue_from {
        None => {
            let rank = rank.unwrap_or(DEFAULT_LORA_RANK);
            (rank, 2.0 * rank as f32, None)
        }
        Some(path) => {
            let card = checkpoint::st::read_card(utf8(path)?).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))?;
            let adapter = card.and_then(|c| c.adapter).ok_or_else(|| Error::Backend(format!("{}: not an adapter file (no adapter card)", path.display())))?;
            let own = adapter.rank.ok_or_else(|| Error::Backend(format!("{}: the adapter card has no rank", path.display())))?;
            if let Some(asked) = rank.filter(|&asked| asked != own) {
                return Err(Error::Backend(format!("{}: a rank-{own} adapter cannot be continued at rank {asked}", path.display())));
            }
            // The card holds the scale the adapter trained at; under rsLoRA the
            // training alpha that reproduces it is that scale times sqrt(rank).
            let card_alpha = adapter.alpha.unwrap_or(own as f32);
            let trained_alpha = if tuning.rank_stabilized { card_alpha / (own as f32).sqrt() } else { card_alpha };
            (own, trained_alpha, Some(digest(path)?))
        }
    };
    Ok((rank, alpha.unwrap_or(default_alpha), parent))
}

/// Validate `path` against the base's tokenizer and template, then read it.
/// How a fine-tune's records are asked for: the base's tokenizer and template,
/// and for a model trained for no-think mode the block its prompt leaves open.
pub(crate) struct Asked<'a> {
    pub tok: &'a dyn data::tokenizer::Tokenizer,
    pub tmpl: &'a ChatTemplate,
    pub no_think: Option<&'a str>,
    pub render: data::chat::RenderOpts,
    /// A record of several supervised answers is one packed example.
    pub pack: bool,
    /// How the records' image parts are read: [`image_reader`] for a base that reads images, else a reader that
    /// refuses them.
    pub images: &'a dyn data::chat::ImageReader,
}

impl Asked<'_> {
    /// The examples one record is trained as: see [`Asked::read`] for which shape each kind of record takes.
    pub(crate) fn examples_of(&self, record: &ChatSample) -> std::result::Result<Vec<ChatSample>, String> {
        let invalid = |e: &dyn std::fmt::Display| e.to_string();
        // A raw-text record is one example as it is: no turn, nothing to ask for.
        if record.document_text().is_some() {
            return Ok(vec![record.clone()]);
        }
        // A baseline-only record is kept whole: it is never encoded as an example, only counted in its group.
        if record.rollout.as_ref().is_some_and(|r| r.baseline_only) {
            return Ok(vec![record.clone()]);
        }
        // A compacted trajectory trains each answer in the context its model was given: one record per context.
        if record.messages.iter().any(|m| m.compaction) {
            let mut examples = Vec::new();
            for view in record.compacted_views()? {
                examples.extend(self.examples_of(&view)?);
            }
            return Ok(examples);
        }
        // A record that supervises observations (tool results, user turns) trains their contents in place, in one
        // rendering of the conversation; it never reaches the answer paths below.
        if let Some(observed) = record.observations_in_place(self.tmpl, self.no_think.is_none()).map_err(|e| invalid(&e))? {
            return Ok(vec![observed]);
        }
        // Whole-record masking is exact for plain answers in thinking mode
        // and refuses tool turns; everywhere else each answer is asked for,
        // and a record supervising only its last message has one boundary.
        if self.pack && record.messages.iter().filter(|m| m.train).count() > 1 {
            if let Some(packed) = record.answers_packed(self.tmpl, self.no_think.is_none()).map_err(|e| invalid(&e))? {
                return Ok(vec![packed]);
            }
        }
        // A rollout's action is the answer as the model is asked for it: what the sampler drew and recorded
        // log-probabilities of. Only the per-answer rendering supervises exactly that (the whole-conversation mask
        // also covers the turn's header, which no sampler drew and a negative advantage must not push down). A
        // rehearsal answer's champion scores number the same tokens.
        let per_answer = if self.no_think.is_some() || record.supervises_tool_calls() || record.rollout.is_some() || record.carries_champion_logprobs() {
            record.answers_as_asked(self.tmpl, self.no_think.is_none()).map_err(|e| invalid(&e))?
        } else if record.supervises_only_final_turn() && record.context_holds_tool_turns() {
            record.final_turn_as_asked(self.tmpl, true).map_err(|e| invalid(&e))?.map(|asked| vec![asked])
        } else {
            None
        };
        Ok(match (per_answer, self.no_think) {
            (Some(asked), _) => asked,
            (None, None) => vec![record.clone()],
            (None, Some(block)) => vec![record.answering_without_thinking(block)],
        })
    }

    /// The samples of `path` as they are trained on, each checked to encode
    /// against the template and to supervise something. A dialogue is one
    /// example per answer, each as the model is asked for it
    /// ([`ChatSample::answers_as_asked`]), for a model trained for no-think
    /// mode and, in thinking mode, for a record whose supervised turns call
    /// tools or that supervises only its last message after tool turns
    /// (whole-record masking refuses those); any other record keeps its shape,
    /// its answers following the no-think block when there is one.
    /// A record that supervises messages other than assistant answers (a
    /// tool's observations) is one example that trains those messages'
    /// contents where one rendering of the conversation places them
    /// ([`ChatSample::observations_in_place`]).
    pub(crate) fn read(&self, path: &Path) -> Result<Vec<ChatSample>> {
        let summary = crate::chat_dataset::validate_chat_dataset_with(path, self.images).map_err(Error::Backend)?;
        if summary.trained_messages == 0 && summary.text_records == 0 {
            return Err(Error::Backend(format!("{}: holds no supervised turns (`\"train\": true`)", path.display())));
        }
        let records = ChatSample::from_jsonl_with(path, self.images).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))?;
        self.samples(&records, &path.display().to_string())
    }

    /// The samples `records` are trained as, each checked to encode and to supervise something; `origin` names where
    /// they came from in an error.
    pub(crate) fn samples(&self, records: &[ChatSample], origin: &str) -> Result<Vec<ChatSample>> {
        let mut samples = Vec::with_capacity(records.len());
        // The record each sample came from, so an error about an example names its record.
        let mut origins: Vec<usize> = Vec::with_capacity(records.len());
        for (at, record) in records.iter().enumerate() {
            let examples = self.examples_of(record).map_err(|e| Error::Backend(format!("{}: record {} cannot be encoded for training: {e}", origin, at + 1)))?;
            origins.extend(std::iter::repeat_n(at, examples.len()));
            samples.extend(examples);
        }
        for (at, sample) in samples.iter_mut().enumerate() {
            if sample.rollout.as_ref().is_some_and(|r| r.baseline_only) {
                continue;
            }
            let (ids, mask) = sample
                .encode_with(self.tok, self.tmpl, self.render)
                .map_err(|e| Error::Backend(format!("{}: record {} (example {}) cannot be encoded for training: {e}", origin, origins[at] + 1, at + 1)))?;
            // An example made from one answer of a longer record holds the images its text places, the first ones.
            if let Some(placeholder) = self.images.placeholder_token() {
                sample.keep_images_placed_in(data::chat::token_runs(&ids, placeholder).len()).map_err(|e| Error::Backend(format!("{}: example {}: {e}", origin, at + 1)))?;
            }
            if !mask.iter().any(|m| *m) {
                return Err(Error::Backend(format!("{}: example {} encodes to {} token(s) with none supervised, so training on it would be a no-op", origin, at + 1, ids.len())));
            }
        }
        Ok(samples)
    }
}

/// Each example's tokens with their supervision, as the trainer reads them: what makes two examples the same one.
fn encoded_examples(samples: &[ChatSample], tok: &dyn data::tokenizer::Tokenizer, tmpl: &ChatTemplate, render: data::chat::RenderOpts) -> Result<Vec<(Vec<u32>, Vec<bool>)>> {
    samples.iter().enumerate().map(|(at, s)| s.encode_with(tok, tmpl, render).map_err(|e| Error::Backend(format!("example {}: {e}", at + 1)))).collect()
}

/// How many of the `held_out` examples are also `trained` ones, a repeat within the held-out set counted each time.
pub(crate) fn repeated<K: std::hash::Hash + Eq>(held_out: impl IntoIterator<Item = K>, trained: &std::collections::HashSet<K>) -> usize {
    held_out.into_iter().filter(|k| trained.contains(k)).count()
}

/// How a base's records are read for training: with the vision tower's geometry and placeholder tokens when the base
/// reads images (a `qwen35` checkpoint with a vision tower), else as text only, refusing an image part.
pub(crate) fn image_reader(arch_id: &str, model_dir: &Path) -> Result<Box<dyn data::chat::ImageReader>> {
    if arch_id == "qwen35" {
        if let Some(reader) = qwen35::vision_sft::VisionReader::open(model_dir).map_err(|e| Error::Backend(format!("{}: {e}", model_dir.display())))? {
            return Ok(Box::new(reader));
        }
        return Ok(Box::new(data::chat::TextOnly::NO_TOWER));
    }
    Ok(Box::new(data::chat::TextOnly::TRAINER))
}

/// Refuse held-out records that hold images: a held-out set is scored by a text pass, and scoring it without its
/// pictures would report a number about a different task. The monitoring set reads them.
fn refuse_images_in(records: Option<&[ChatSample]>, what: &str) -> Result<()> {
    match records {
        Some(records) if records.iter().any(|r| !r.media.is_empty()) => Err(Error::InvalidRequest(format!("ChatFineTune: the {what} records hold images, and a held-out set is scored without them; pass them as .monitor(..), which reads images"))),
        _ => Ok(()),
    }
}

/// The base's vocabulary and chat template: the family's own ([`crate::study::ArchEntry::chat_protocol`]) when its
/// release ships them in another layout or encodes records by a protocol of its own, else the directory's
/// `tokenizer.json` and Jinja template.
pub(crate) fn tokenizer_and_template(model_dir: &Path) -> Result<(QwenBpe, ChatTemplate)> {
    if let Some(open) = crate::study::arch_of_checkpoint(model_dir).and_then(|a| a.chat_protocol) {
        return open(model_dir).map_err(|e| Error::Backend(format!("{}: {e}", model_dir.display())));
    }
    let tmpl = ChatTemplate::from_model_dir(model_dir).map_err(|e| Error::Backend(format!("{}: {e}", model_dir.display())))?;
    let tok_path = model_dir.join("tokenizer.json");
    let tok = QwenBpe::from_file(utf8(&tok_path)?).map_err(|e| Error::Backend(format!("{}: {e}", tok_path.display())))?;
    Ok((tok, tmpl))
}

/// The training row for a dataset whose longest record is `longest` tokens:
/// exactly that long (at least [`MIN_BLOCK`]), capped at `max`. A record
/// longer than the cap is refused, since training on a row that cannot hold
/// it would supervise nothing of it. The row is not rounded up: attention
/// and every activation scale with it, so padding a 5646-token record to the
/// next power of two trains 8192 rows' worth of work for 5646 tokens of data.
pub(crate) fn block_for(longest: usize, max: Option<u32>) -> Result<u32> {
    if let Some(max) = max {
        if longest > max as usize {
            return Err(Error::Backend(format!("the longest record is {longest} tokens, past max_block {max}; raise max_block or shorten the record")));
        }
    }
    let block = u32::try_from(longest).map_err(|_| Error::Backend(format!("the longest record is {longest} tokens, past the largest supported row")))?.max(MIN_BLOCK);
    Ok(max.map_or(block, |m| block.min(m)))
}

/// The rows a fine-tune trains on, and how they were mixed.
pub(crate) struct Mix {
    /// Every row, each group listed as many times as its share needs.
    pub rows: Vec<ChatSample>,
    /// Records of the replay files and the weighted files, each counted once.
    pub replay_records: usize,
    /// How many times each group was listed, the dataset first.
    pub repeats: Vec<usize>,
}

/// Refuse files of records that are not all conversations or all raw text: a run trains one kind, and a replay of the
/// other kind would train a model on text it was never asked for in the framing it is read in.
pub(crate) fn check_one_kind<'a>(files: impl IntoIterator<Item = (&'a str, &'a Vec<ChatSample>)>) -> Result<()> {
    let mut first: Option<(&str, bool)> = None;
    for (name, samples) in files {
        let Some(sample) = samples.first() else { continue };
        let text = sample.document_text().is_some();
        match first {
            Some((earlier, was_text)) if was_text != text => {
                let kind = |text: bool| if text { "raw-text (\"text\")" } else { "chat (\"messages\")" };
                return Err(Error::InvalidRequest(format!("the {earlier} holds {} records and the {name} {} records; a run trains one kind of record", kind(was_text), kind(text))));
            }
            Some(_) => {}
            None => first = Some((name, text)),
        }
    }
    Ok(())
}

/// The groups of the mix, the dataset first: the replay files at their share
/// when one is set, else in the dataset's own group as the plain union they
/// always were; then each weighted file.
pub(crate) fn mix_rows(mut train_samples: Vec<ChatSample>, mut replay_samples: Vec<ChatSample>, replay_share: Option<f32>, weighted_samples: Vec<(Vec<ChatSample>, f32)>) -> Result<Mix> {
    let files = std::iter::once(("dataset", &train_samples)).chain(std::iter::once(("replay", &replay_samples))).chain(weighted_samples.iter().map(|(samples, _)| ("weighted replay", samples)));
    check_one_kind(files)?;
    let replay_records = replay_samples.len() + weighted_samples.iter().map(|(s, _)| s.len()).sum::<usize>();
    let mut groups: Vec<(Vec<ChatSample>, f32)> = Vec::new();
    match replay_share {
        Some(share) => groups.push((std::mem::take(&mut replay_samples), share)),
        None => train_samples.append(&mut replay_samples),
    }
    groups.extend(weighted_samples);
    let shares: Vec<(usize, f32)> = std::iter::once((train_samples.len(), 0.0)).chain(groups.iter().map(|(s, share)| (s.len(), *share))).collect();
    let repeats = mix_repeats(&shares)?;
    let mut rows = Vec::new();
    for (samples, &times) in std::iter::once(&train_samples).chain(groups.iter().map(|(s, _)| s)).zip(&repeats) {
        for _ in 0..times {
            rows.extend(samples.iter().cloned());
        }
    }
    Ok(Mix { rows, replay_records, repeats })
}

/// The most times the smallest group of a mix is listed in search of a closer
/// fit: repeats are whole numbers, and a ratio like 1.6 listed once or twice
/// is far from itself, but at a few times more it rounds within the tolerance.
const MIX_MAX_SCALE: usize = 16;

/// How far a group's realised share of the rows may lie from the share asked
/// before the mix is listed at a larger scale.
const MIX_TOLERANCE: f64 = 0.01;

/// How many times each group of records is listed so that, drawn in shuffled
/// epochs over all the listed rows, a group's records come up its share of
/// every epoch. `groups` is `(records, share)`, the dataset first: its share
/// is whatever the others leave. Each group's weight per record is its share
/// over its records; the repeats are those weights over the smallest, scaled
/// by the smallest whole factor up to [`MIX_MAX_SCALE`] that puts every
/// realised share within [`MIX_TOLERANCE`] of what was asked (the closest
/// scale when none does). An empty group is listed once, which lists nothing.
fn mix_repeats(groups: &[(usize, f32)]) -> Result<Vec<usize>> {
    let Some(((dataset, _), replays)) = groups.split_first() else {
        return Ok(Vec::new());
    };
    let mut total = 0.0f64;
    for &(_, share) in replays {
        if !(share > 0.0 && share < 1.0) {
            return Err(Error::InvalidRequest(format!("ChatFineTune: a replay share must be between 0 and 1, got {share}")));
        }
        total += f64::from(share);
    }
    if total >= 1.0 {
        return Err(Error::InvalidRequest(format!("ChatFineTune: the replay shares add up to {total}, leaving the dataset no draws")));
    }
    let shares: Vec<(usize, f64)> = std::iter::once((*dataset, 1.0 - total)).chain(replays.iter().map(|&(n, s)| (n, f64::from(s)))).collect();
    // Only a group with records is weighted; one without is listed once and adds nothing.
    let weights: Vec<Option<f64>> = shares.iter().map(|&(n, share)| (n > 0).then(|| share / n as f64)).collect();
    let Some(least) = weights.iter().flatten().copied().min_by(f64::total_cmp) else {
        return Ok(vec![1; groups.len()]);
    };
    let at_scale = |scale: usize| -> Vec<usize> { weights.iter().map(|w| w.map_or(1, |w| ((w / least) * scale as f64).round().max(1.0) as usize)).collect() };
    let deviation = |repeats: &[usize]| -> f64 {
        let rows: f64 = repeats.iter().zip(&shares).map(|(&r, &(n, _))| (r * n) as f64).sum();
        repeats.iter().zip(&shares).filter(|(_, &(n, _))| n > 0).map(|(&r, &(n, share))| ((r * n) as f64 / rows - share).abs()).fold(0.0, f64::max)
    };
    let mut best = (f64::INFINITY, Vec::new());
    for scale in 1..=MIX_MAX_SCALE {
        let repeats = at_scale(scale);
        let off = deviation(&repeats);
        if off <= MIX_TOLERANCE {
            return Ok(repeats);
        }
        if off < best.0 {
            best = (off, repeats);
        }
    }
    Ok(best.1)
}

/// AdamW weight decay of a LoRA fine-tune unless named: none. The adapter
/// starts at zero, so decay only pulls what it has learned back towards it.
pub const LORA_WEIGHT_DECAY: f32 = 0.0;

/// The weight of the KL-to-champion term on rehearsal tokens unless named ([`ChatFineTune::champion_beta`]).
pub const DEFAULT_CHAMPION_BETA: f32 = model::kl::DEFAULT_CHAMPION_BETA;

/// The LoRA rank of a fresh adapter unless named ([`ChatFineTune::rank`],
/// [`crate::PreferenceFineTune::rank`]); a continued adapter keeps its own.
pub const DEFAULT_LORA_RANK: u32 = 8;

/// The peak learning rate of a LoRA fine-tune unless named, supervised, by
/// policy gradient or by preference ([`ChatFineTune::lr`],
/// [`crate::PreferenceFineTune::lr`]).
pub const DEFAULT_LORA_LR: f32 = 3e-4;

/// The warmup is this share of the steps, as the divisor: a twentieth.
pub(crate) const WARMUP_DIVISOR: u32 = 20;

/// A run's cooldown after its patience runs out, unless named, is this
/// share of its steps, as the divisor: a tenth.
const COOLDOWN_DIVISOR: u32 = 10;

/// The seed a run trains with: the one asked for, else the one the saved
/// state at `state` was written with (the state only resumes under the
/// options it was saved with, the seed among them), else a random draw.
pub(crate) fn resolve_seed(requested: Option<u64>, state: Option<&Path>) -> Result<u64> {
    if let Some(seed) = requested {
        return Ok(seed);
    }
    let saved = match state {
        Some(path) => model::train::saved_seed(path).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))?,
        None => None,
    };
    Ok(saved.unwrap_or_else(crate::random_seed))
}

/// Whether a Qwen3.5 LoRA run over a `dtype` base recomputes its layers under `activations`: the base's default
/// (recompute over a narrow base, keep over fp32) when unset; recompute over fp32 is refused, the f32 resident trainer
/// keeping every layer.
fn qwen35_recompute(dtype: qwen3::Dtype, activations: Option<model::saved::SavedPolicy>) -> std::io::Result<bool> {
    use model::saved::SavedPolicy;
    let narrow = qwen35::base_source::is_frozen_only(dtype);
    match activations {
        None => Ok(narrow),
        Some(SavedPolicy::Keep) => Ok(false),
        Some(SavedPolicy::Recompute) if narrow => Ok(true),
        Some(other) => Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("qwen35 LoRA: activations {other:?} is not available over a {dtype:?} base; recompute needs a narrow base (bf16, nf4 or fp8)"))),
    }
}

pub(crate) fn fit_opts(steps: u32, block: u32, lr: f32, seed: u64) -> model::FitOpts {
    model::FitOpts {
        steps,
        batch_size: 1,
        block_size: block,
        lr,
        min_lr: lr / 10.0,
        warmup: (steps / WARMUP_DIVISOR).max(1),
        decay_iters: steps,
        weight_decay: LORA_WEIGHT_DECAY,
        grad_clip: 1.0,
        grad_accum: 1,
        // Held-out evidence is `score_chat`'s, measured on the served form;
        // the loop's own eval and early stop are off.
        eval_interval: 0,
        eval_batches: 0,
        seed,
        // The resume state is the checkpoint; no whole-model writes.
        checkpoint_secs: 0,
        mask_before: None,
        mask_per_line: false,
        align_to_lines: false,
        patience: 0,
        cooldown_steps: 0,
        adam: Default::default(),
        gemm_precision: Default::default(),
        ..Default::default()
    }
}

/// The content digest naming a base ([`brain_modelstore::fetch::base_digest_sidecar`]:
/// the file's own, or a `transformers` directory's config and weights), each file hashed once and then
/// answered from its validated sidecar: a fine-tune names the same base every round, and hashing a
/// multi-gigabyte base is the cost of reading it all.
pub(crate) fn base_digest(path: &Path) -> Result<String> {
    brain_modelstore::fetch::base_digest_sidecar(path).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))
}

pub(crate) fn digest(path: &Path) -> Result<String> {
    brain_modelstore::fetch::file_digest(path).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))
}

pub(crate) fn utf8(path: &Path) -> Result<&str> {
    path.to_str().ok_or_else(|| Error::Backend(format!("{}: not a UTF-8 path", path.display())))
}

/// The rules of the training-record contract that hold between records, over every record a policy-gradient run
/// trains on (the dataset and its replay sets, read together): the first refusal, naming its rule and field.
/// Records that carry a reward need the objective that reads it, and that objective needs some; neither a held-out set
/// nor a monitoring set has any (they are scored without it). `sets` is `(name, carries a rollout)`, `who` the fine-tuner
/// naming itself in the refusal.
pub(crate) fn check_rollout_records(who: &str, policy_gradient: bool, sets: &[(&str, bool)]) -> Result<()> {
    let carrying = |name: &str| sets.iter().any(|(n, carries)| *n == name && *carries);
    if !policy_gradient {
        return match sets.iter().find(|(_, carries)| *carries) {
            Some((name, _)) => Err(Error::Backend(format!(
                "{who}: the {name} records carry a \"reward\" or a \"teacher_context\", which supervised training would ignore; call .policy_gradient(..) to train on the rollouts, or remove the field"
            ))),
            None => Ok(()),
        };
    }
    if let Some(name) = ["held-out", "held-out text", "monitoring"].into_iter().find(|n| carrying(n)) {
        return Err(Error::InvalidRequest(format!("{who}: policy_gradient: the {name} records carry a \"reward\"; that set is scored without one")));
    }
    if !carrying("dataset") && !carrying("replay") {
        return Err(Error::InvalidRequest(format!("{who}: policy_gradient: no record of the dataset carries a \"reward\" or a \"teacher_context\"; this would be supervised training (drop .policy_gradient(..))")));
    }
    Ok(())
}

pub(crate) fn check_rollouts_together(dataset: &[ChatSample], replay: &[ChatSample], weighted: &[(Vec<ChatSample>, f32)], truncated: data::chat_rollout::TruncatedRollouts, base_tokenizer: Option<&str>) -> Result<()> {
    let sets = std::iter::once(("dataset", dataset)).chain(std::iter::once(("replay", replay))).chain(weighted.iter().map(|(records, _)| ("weighted replay", &records[..])));
    let records: Vec<(&str, usize, Option<&data::chat_rollout::Rollout>)> = sets.flat_map(|(name, records)| records.iter().enumerate().map(move |(at, r)| (name, at, r.rollout.as_ref()))).collect();
    let rollouts: Vec<Option<&data::chat_rollout::Rollout>> = records.iter().map(|(_, _, r)| *r).collect();
    match data::chat_rollout::check_records(&rollouts, truncated, base_tokenizer).into_iter().next() {
        None => Ok(()),
        Some((at, refusal)) => {
            let (name, index, _) = records[at];
            let rule = refusal.fault().map_or("", |f| f.rule.name());
            Err(Error::InvalidRequest(format!("ChatFineTune: policy_gradient: example {} of the {name} breaks the training-record rule {rule}: {refusal}", index + 1)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A policy-gradient configuration with every setting off its default (the numerics gate and a guard together
    /// are refused by `validate`, which identity and settings never consult).
    fn every_setting_off_default() -> PolicyGradientConfig {
        let tokenizer = br#"{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}}"#;
        PolicyGradientConfig {
            loss: crate::PgLoss { clip_eps: 0.3, clip_eps_high: Some(0.35), dual_clip: Some(4.0), kl_beta: 0.05, log_kl: false, loss_agg: rl::objective::grpo::LossAgg::ConstantLength(512), advantage_norm: crate::AdvantageNorm::ZScore, advantage_floor: crate::AdvantageFloor::Zero, max_step_kl: Some(0.1), max_step_grad_norm: Some(5.0), ..crate::PgLoss::RECORDED },
            importance: crate::ImportanceCorrection::Truncate { cap: 2.0 },
            numerics: Some(crate::NumericsBounds { max_abs_gap: Some(1.5), ..Default::default() }),
            kv_roundtrip: Some(crate::KvElement::Int8),
            reference: crate::ReferencePolicy::StartOfRun,
            behaviour: crate::BehaviourSource::StartOfRunProxy,
            temperature: 0.7,
            teacher: crate::ReferencePolicy::StartOfRun,
            advantage_bound: Some(2.0),
            sequence_advantage_cap: Some(3.0),
            truncated: crate::TruncatedRollouts::Keep,
            teacher_tokenizer: Some(data::tokenizer_identity::TokenizerIdentity::of_json(tokenizer, tokenizer).unwrap()),
        }
    }

    /// Hard constraint: a policy-gradient run's part of the run identity (what an exact resume is keyed by) and its
    /// settings (on the adapter's card, part of its bytes) are byte-identical to what brain wrote before the settings
    /// were declared once (EC-1, pinned on 41aec7d47): runs started then resume now. SHA-256 of the compact JSON.
    #[test]
    fn the_policy_gradient_identity_and_settings_are_pinned() {
        use sha2::Digest;
        let hex = |v: &serde_json::Value| sha2::Sha256::digest(serde_json::to_string(v).unwrap().as_bytes()).iter().map(|b| format!("{b:02x}")).collect::<String>();
        let settings = |config: PolicyGradientConfig| PolicyGradientOutcome { config, stats: Default::default() }.settings_json();
        let configs = [
            ("default", PolicyGradientConfig::default(), "6923aeedea381b0ad26ec4b391d93c7b62c4ba4a1891bf03768b04eeb58fe9f5", "f63a988338206144bb2d99b481910657ff40a61da30073d2acd18e2a14e06fd0"),
            ("every setting off its default", every_setting_off_default(), "da32aa1d11e3562ccb1dc0960629651728d5fd3bb5d6c8c29da6c1245efacf38", "1ed3e7e67f2682faaa1a11dfffb3597722c8db3cc624922c87c00cf364c8a6f3"),
            ("dapo", crate::PolicyGradientAlgorithm::Dapo.config(4096), "a281d0637d84256d59ec3991dbda2ac5281cce69de0f2047b3ca43e00d27d720", "097729f8d99ddf36efe98eabd7a3d7e5814c20815529b5e08acfe40725f0ac18"),
        ];
        for (name, config, identity, settings_hex) in configs {
            let id = rl::objective::pg_settings::identity(&config);
            assert_eq!(hex(&id), identity, "{name}: the identity changed: {id}");
            let s = settings(config);
            assert_eq!(hex(&s), settings_hex, "{name}: the settings changed: {s}");
        }
    }

    /// Spec: an architecture whose chat trainer does not declare the policy-gradient objective refuses it by name,
    /// before any file is read; one that declares it passes the check. Every architecture with chat LoRA declares it,
    /// so the refusal is held here, on the check itself.
    #[test]
    fn a_policy_gradient_is_refused_by_an_architecture_that_does_not_declare_it() {
        let config = rl::objective::external::PolicyGradientConfig { behaviour: rl::objective::external::BehaviourSource::StartOfRunProxy, ..Default::default() };
        let job = ChatFineTune::from_pretrained("base").policy_gradient(config);
        let err = job.check_policy_gradient_setup("qwen35moe").expect_err("qwen35moe's trainer does not declare it").to_string();
        assert!(err.contains("qwen35moe") && err.contains("policy_gradient"), "{err}");
        job.check_policy_gradient_setup("qwen3").expect("qwen3's trainer declares it");
    }

    /// A Qwen4 release directory: its vocabulary and chat template under `tokenizer-compat/`, as the release ships
    /// them, and a `config.json` that names the architecture. `vocabulary` is the `tokenizer.json` to ship.
    fn qwen4_release(dir: &Path, vocabulary: &Path) {
        std::fs::create_dir_all(dir.join("tokenizer-compat")).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe"}"#).unwrap();
        std::fs::copy(vocabulary, dir.join("tokenizer-compat/tokenizer.json")).unwrap();
        std::fs::write(dir.join("tokenizer-compat/chat_template.jinja"), "{% for m in messages %}{{ m.content }}{% endfor %}").unwrap();
    }

    /// The golden case `name` of the release encoder's fixture as a training record (every assistant turn supervised
    /// unless `train_first_assistant` is off) and the case itself.
    fn qwen4_golden(name: &str, train_first_assistant: bool) -> (ChatSample, serde_json::Value) {
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../../qwen4exp/tests/fixtures/encoding.json")).unwrap();
        let case = fixture["encode"].as_array().unwrap().iter().find(|c| c["name"] == name).unwrap().clone();
        let mut first = true;
        let messages = case["messages"].as_array().unwrap().iter().map(|m| {
            let calls = m["tool_calls"].as_array().map(|calls| calls.iter().map(|c| data::chat::ToolCall { id: c["id"].as_str().map(str::to_string), name: c["function"]["name"].as_str().unwrap().to_string(), arguments: c["function"]["arguments"].to_string() }).collect()).unwrap_or_default();
            let assistant = m["role"] == "assistant";
            let train = assistant && (!std::mem::take(&mut first) || train_first_assistant);
            data::chat::ChatMessage { role: m["role"].as_str().unwrap().to_string(), content: m["content"].as_str().unwrap_or_default().to_string(), tool_calls: calls, tool_call_id: None, reasoning_content: m["reasoning_content"].as_str().map(str::to_string), train, loss_weight: 1.0, loss_spans: Vec::new(), champion_logprobs: None, compaction: false }
        });
        (ChatSample { messages: messages.collect(), ..ChatSample::default() }, case)
    }

    /// Spec: a rehearsal answer (`champion_logprobs`) is trained as the model is asked for it, so its champion scores
    /// land on exactly the tokens that answer trains, even in a record the whole-conversation mask would otherwise
    /// keep whole (one plain answer, thinking mode).
    #[test]
    fn a_rehearsal_record_is_trained_answer_by_answer() {
        let tmp = tempfile::tempdir().unwrap();
        let toy = tmp.path().join("toy");
        crate::toy::write_toy_chat_checkpoint(&toy, data::rng::random_seed()).unwrap();
        let (tok, tmpl) = tokenizer_and_template(&toy).unwrap();
        let render = data::chat::RenderOpts::default();
        let line = |champion: &str| format!(r#"{{"messages": [{{"role":"user","content":"q","train":false}},{{"role":"assistant","content":"a","train":true{champion}}}]}}"#);
        let plain = ChatSample::from_json_line_with(&line(""), &data::chat::TextOnly::TRAINER).unwrap();
        let asked = plain.answers_as_asked(&tmpl, true).unwrap().unwrap();
        let (_, mask) = asked[0].encode_with(&tok, &tmpl, render).unwrap();
        let scores: Vec<f32> = (0..mask.iter().filter(|m| **m).count()).map(|i| -0.1 * (i + 1) as f32).collect();
        let record = ChatSample::from_json_line_with(&line(&format!(r#","champion_logprobs":{}"#, serde_json::to_string(&scores).unwrap())), &data::chat::TextOnly::TRAINER).unwrap();
        let reader = Asked { tok: &tok, tmpl: &tmpl, no_think: None, render, pack: false, images: &data::chat::TextOnly::TRAINER };
        let samples = reader.samples(std::slice::from_ref(&record), "record").unwrap();
        assert_eq!(samples.len(), 1);
        let encoded = samples[0].encode_rollout(&tok, &tmpl, render).unwrap();
        let placed: Vec<f32> = encoded.champion_logprobs.iter().zip(&encoded.mask).filter(|(_, m)| **m).map(|(c, _)| *c).collect();
        assert_eq!(placed, scores);
    }

    /// Spec: a compacted trajectory (its summary marked `"compaction": true`) trains exactly as the records of its
    /// contexts would: the answer before the compaction after the whole history, the answer after it after the system
    /// message and the summary.
    #[test]
    fn a_compacted_trajectory_trains_as_the_records_of_its_contexts() {
        let tmp = tempfile::tempdir().unwrap();
        let toy = tmp.path().join("toy");
        crate::toy::write_toy_chat_checkpoint(&toy, data::rng::random_seed()).unwrap();
        let (tok, tmpl) = tokenizer_and_template(&toy).unwrap();
        let render = data::chat::RenderOpts::default();
        let parse = |messages: &[&str]| ChatSample::from_json_line_with(&format!(r#"{{"messages": [{}]}}"#, messages.join(",")), &data::chat::TextOnly::TRAINER).unwrap();
        let (system, q, a1, a2) = (r#"{"role":"system","content":"s","train":false}"#, r#"{"role":"user","content":"q","train":false}"#, r#"{"role":"assistant","content":"a","train":true}"#, r#"{"role":"assistant","content":"b","train":true}"#);
        let summary = r#"{"role":"user","content":"m","train":false}"#;
        let compacted = parse(&[system, q, a1, &summary.replace("false}", "false,\"compaction\":true}"), a2]);
        let contexts = [parse(&[system, q, a1]), parse(&[system, summary, a2])];
        let reader = Asked { tok: &tok, tmpl: &tmpl, no_think: None, render, pack: false, images: &data::chat::TextOnly::TRAINER };
        let encoded = |records: &[ChatSample]| -> Vec<(Vec<u32>, Vec<bool>)> { reader.samples(records, "records").unwrap().iter().map(|e| e.encode_with(&tok, &tmpl, render).unwrap()).collect() };
        assert_eq!(encoded(std::slice::from_ref(&compacted)), encoded(&contexts));
    }

    /// Spec: a Qwen4 release ships its vocabulary in `tokenizer-compat/` and encodes conversations by its own protocol;
    /// the SDK prepares its records with that encoding, whose ids and loss mask are the reference's: a conversation
    /// with reasoning and a tool call encodes to the golden segments' tokens, supervising what they supervise, and a
    /// record that leaves an assistant turn unsupervised masks that turn.
    #[test]
    fn a_qwen4_record_is_prepared_by_the_releases_own_encoding() {
        use qwen4exp::encoding::{to_tokens, to_tokens_and_mask, Segment};
        let tmp = tempfile::tempdir().unwrap();
        let toy = tmp.path().join("toy");
        crate::toy::write_toy_chat_checkpoint(&toy, data::rng::random_seed()).unwrap();
        let (release, real) = (tmp.path().join("release"), tmp.path().join("real"));
        qwen4_release(&release, &toy.join("tokenizer.json"));
        let segments_of = |case: &serde_json::Value| -> Vec<Segment> { case["segments"].as_array().unwrap().iter().map(|s| Segment { text: s["text"].as_str().unwrap().to_string(), special: s["special"].as_bool().unwrap(), trainable: s["trainable"].as_bool().unwrap() }).collect() };
        let prepared = |dir: &Path, sample: &ChatSample| -> (Vec<u32>, Vec<bool>) {
            let (tok, tmpl) = tokenizer_and_template(dir).unwrap();
            let asked = Asked { tok: &tok, tmpl: &tmpl, no_think: None, render: data::chat::RenderOpts::default(), pack: false, images: &data::chat::TextOnly::TRAINER };
            let samples = asked.samples(std::slice::from_ref(sample), "record").unwrap();
            assert_eq!(samples.len(), 1, "a record with tool calls is one example, encoded whole by the release's encoding");
            samples[0].encode_with(&tok, &tmpl, data::chat::RenderOpts::default()).unwrap()
        };

        let (record, case) = qwen4_golden("call_after_content", true);
        let tok = qwen4exp::encoding::open_tokenizer(release.to_str().unwrap()).unwrap();
        let golden = to_tokens_and_mask(&tok, &segments_of(&case));
        assert!(golden.trainable.iter().any(|t| *t) && golden.trainable.iter().any(|t| !*t));
        assert_eq!(prepared(&release, &record), (golden.ids.clone(), golden.trainable.clone()));

        // the reference's own ids and labels, where the release's vocabulary is in the model store
        let store = brain_testutil::model_dir("Qwen/Qwen4-35B-A3B").map(std::path::PathBuf::from);
        let vocabulary = store.and_then(|d| [d.join("tokenizer.json"), d.join("tokenizer-compat/tokenizer.json")].into_iter().find(|p| p.is_file()));
        if let Some(vocabulary) = vocabulary {
            qwen4_release(&real, &vocabulary);
            let (ids, mask) = prepared(&real, &record);
            assert_eq!(serde_json::json!(ids), case["ids"]);
            let labels: Vec<i64> = ids.iter().zip(&mask).map(|(&id, &t)| if t { i64::from(id) } else { -100 }).collect();
            assert_eq!(serde_json::json!(labels), case["labels"]);
        } else {
            brain_testutil::skip("Qwen/Qwen4-35B-A3B is not in the model store; the golden ids and labels need its vocabulary (`brain pull Qwen/Qwen4-35B-A3B`)");
        }

        // an unsupervised first answer: its tokens are masked, the second answer's are not
        let (record, case) = qwen4_golden("history_off_effort_trained_labels", false);
        let messages = qwen4exp::encoding::parse_messages(&case["messages"].to_string()).unwrap();
        let mut segments = qwen4exp::encoding::encode(&messages, &[], &qwen4exp::encoding::EncodeOptions::default()).unwrap();
        segments.iter_mut().take_while(|s| s.text != "And 3+3?").for_each(|s| s.trainable = false);
        let ids = to_tokens(&tok, &segments);
        let mask: Vec<bool> = segments.iter().flat_map(|s| std::iter::repeat_n(s.trainable, to_tokens(&tok, std::slice::from_ref(s)).len())).collect();
        assert!(mask.iter().any(|m| *m));
        assert_eq!(prepared(&release, &record), (ids, mask));

        // the protocol supervises assistant turns only
        let mut observed = record.clone();
        observed.messages[0].train = true;
        let (tok, tmpl) = tokenizer_and_template(&release).unwrap();
        let err = observed.encode_with(&tok, &tmpl, data::chat::RenderOpts::default()).unwrap_err().to_string();
        assert!(err.contains("messages[0]") && err.contains("assistant turns only"), "{err}");
    }

    /// Spec: naming a distillation teacher compares its tokenizer with the base's and records the answer on the
    /// policy-gradient configuration the run trains with; it needs the policy-gradient objective.
    #[test]
    fn a_distillation_teacher_is_checked_against_the_bases_tokenizer() {
        let tmp = tempfile::tempdir().unwrap();
        let write = |name: &str, merges: serde_json::Value| {
            let dir = tmp.path().join(name);
            std::fs::create_dir(&dir).unwrap();
            std::fs::write(dir.join("tokenizer.json"), serde_json::json!({"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": merges}}).to_string()).unwrap();
            dir
        };
        let (base, same, other) = (write("base", serde_json::json!([["a", "b"]])), write("same", serde_json::json!(["a b"])), write("other", serde_json::json!([])));
        let config = rl::objective::external::PolicyGradientConfig::default();
        let teacher = |dir: &Path| ChatFineTune::from_pretrained("base").policy_gradient(config).distill_teacher(dir.to_str().unwrap()).policy_gradient_for(&base).unwrap().unwrap().teacher_tokenizer.expect("compared");
        assert!(teacher(&same).is_identical());
        assert_eq!(teacher(&other).differences().names(), ["merges"]);
        assert_eq!(ChatFineTune::from_pretrained("base").policy_gradient(config).policy_gradient_for(&base).unwrap(), Some(config), "no teacher, nothing compared");
        let err = ChatFineTune::from_pretrained("base").distill_teacher(same.to_str().unwrap()).policy_gradient_for(&base).expect_err("no policy gradient").to_string();
        assert!(err.contains("distill_teacher") && err.contains("policy_gradient"), "{err}");
    }

    /// Spec: a Qwen3.5 LoRA run takes the base's default without a choice, keeps on request, recomputes on request
    /// over a narrow base, and refuses recompute over fp32 by name.
    #[test]
    fn qwen35_activations_follow_the_base_and_refuse_what_it_cannot_run() {
        use model::saved::SavedPolicy;
        let narrow = qwen3::Dtype::BF16;
        assert_eq!(qwen35_recompute(narrow, None).unwrap(), qwen35::base_source::is_frozen_only(narrow));
        assert!(!qwen35_recompute(narrow, Some(SavedPolicy::Keep)).unwrap());
        assert!(qwen35_recompute(narrow, Some(SavedPolicy::Recompute)).unwrap());
        assert!(!qwen35_recompute(qwen3::Dtype::F32, None).unwrap());
        assert!(qwen35_recompute(qwen3::Dtype::F32, Some(SavedPolicy::Recompute)).unwrap_err().to_string().contains("qwen35"));
    }

    /// A continued rsLoRA adapter trains on at the alpha that reproduces the
    /// scale its card records, and a LoRA+ ratio that cannot train is refused.
    #[test]
    fn a_continued_rslora_adapter_keeps_the_scale_its_card_records() {
        use model::adapter::device::{alpha_matches, AdapterTuning, LoraCfg};
        let path = std::env::temp_dir().join(format!("brain-sdk-rs-card-{}.safetensors", std::process::id()));
        let trained = LoraCfg::new(4, 8.0, vec!["wq".into()]).with_tuning(AdapterTuning { rank_stabilized: true, ..Default::default() });
        let mut card = checkpoint::st::ModelCard::new("test:adapter", "qwen");
        card.adapter = Some(checkpoint::st::Adapter { kind: "lora".into(), rank: Some(4), base: None, alpha: Some(trained.card_alpha()), targets: Some(vec!["wq".into()]), dataset_id: None, per_target: None, modules_to_save: None });
        checkpoint::st::save_safetensors(path.to_str().unwrap(), &[("a.lora_a".to_string(), vec![4, 2], vec![0.0; 8])], &serde_json::json!({}), Some(&card)).unwrap();
        let tuning = AdapterTuning { rank_stabilized: true, ..Default::default() };
        let (rank, alpha, parent) = lora_shape(Some(&path), None, None, tuning).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!((rank, parent.is_some()), (4, true));
        assert!(alpha_matches(alpha, 8.0), "the training alpha is {alpha}");
        assert!(lora_shape(None, None, None, AdapterTuning { lr_ratio: -1.0, ..Default::default() }).is_err());
    }

    /// A fine-tune warms up over a twentieth of its steps, decays the rate
    /// over all of them, and decays no weights unless asked.
    #[test]
    fn the_recipe_warms_up_briefly_and_decays_no_weights_by_default() {
        let o = fit_opts(400, 256, 2e-4, 1);
        assert_eq!((o.warmup, o.decay_iters, o.weight_decay), (20, 400, 0.0));
        assert_eq!(fit_opts(10, 256, 2e-4, 1).warmup, 1);
    }

    /// A row is exactly as long as the longest record (a short dataset gets
    /// the minimum row), never longer than the caller's cap, and a record
    /// past the cap is refused by size, never truncated. A power-of-two row
    /// would pad a 5646-token record to 8192 rows.
    #[test]
    fn the_training_row_is_the_longest_record_within_the_cap() {
        assert_eq!(block_for(10, None).unwrap(), MIN_BLOCK);
        assert_eq!(block_for(65, None).unwrap(), 65);
        assert_eq!(block_for(5646, None).unwrap(), 5646);
        assert_eq!(block_for(5646, Some(5646)).unwrap(), 5646);
        assert_eq!(block_for(70, Some(512)).unwrap(), 70);
        assert_eq!(block_for(10, Some(32)).unwrap(), 32, "the cap wins over the minimum row");
        let refused = block_for(5647, Some(5646)).unwrap_err().to_string();
        assert!(refused.contains("max_block") && refused.contains("5647"), "{refused}");
    }

    /// The samples `Asked` reads from a dataset of `lines`, in the mode asked.
    fn read_lines(lines: &[&str], no_think: bool) -> Result<Vec<ChatSample>> {
        read_lines_packing(lines, no_think, false)
    }

    fn read_lines_packing(lines: &[&str], no_think: bool, pack: bool) -> Result<Vec<ChatSample>> {
        read_lines_with(lines, no_think, pack, &data::chat::TextOnly::TRAINER)
    }

    fn read_lines_with(lines: &[&str], no_think: bool, pack: bool, images: &dyn data::chat::ImageReader) -> Result<Vec<ChatSample>> {
        let tmpl = ChatTemplate::compile(&std::fs::read_to_string(brain_testutil::testdata("qwen3/chat_template.jinja")).unwrap()).unwrap();
        let chars: String = (32u8..127).map(char::from).chain(['\n']).collect();
        let tok = data::tokenizer::CharTokenizer::from_corpus(&chars);
        // One file per call: tests run in parallel and each removes its own.
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("brain-asked-{}-{call}.jsonl", std::process::id()));
        std::fs::write(&path, lines.join("\n")).unwrap();
        let no_think_block = no_think.then(|| tmpl.no_think_block().unwrap());
        let render = data::chat::RenderOpts { keep_reasoning: no_think };
        let read = Asked { tok: &tok, tmpl: &tmpl, no_think: no_think_block.as_deref(), render, pack, images }.read(&path);
        std::fs::remove_file(&path).unwrap();
        read
    }

    /// Reads `fake:<name>` URLs; an image stands for three `~` rows.
    struct Pictures;

    impl data::chat::ImageReader for Pictures {
        fn image(&self, url: &str) -> std::result::Result<(data::chat::ImageBytes, String), String> {
            let name = url.strip_prefix("fake:").ok_or_else(|| format!("{url} is not a picture"))?;
            Ok((name.as_bytes().into(), "~~~".to_string()))
        }
        fn check_text(&self, _text: &str) -> std::result::Result<(), String> {
            Ok(())
        }
        fn placeholder_token(&self) -> Option<u32> {
            use data::tokenizer::Tokenizer;
            Some(data::tokenizer::CharTokenizer::from_corpus(&(32u8..127).map(char::from).chain(['\n']).collect::<String>()).encode("~")[0])
        }
    }

    /// An example made from one answer of a longer record holds the images its text places, the first ones; the
    /// record read whole holds them all.
    #[test]
    fn an_example_holds_the_images_its_own_text_places() {
        let image = |name: &str| format!(r#"{{"type":"image_url","image_url":{{"url":"fake:{name}"}}}}"#);
        let record = format!(
            r#"{{"messages":[{{"role":"user","content":[{}],"train":false}},{{"role":"assistant","content":"a1","train":true}},{{"role":"user","content":[{}],"train":false}},{{"role":"assistant","content":"a2","train":true}}]}}"#,
            image("one"),
            image("two")
        );
        let names = |samples: &[ChatSample]| samples.iter().map(|s| s.media.iter().map(|m| String::from_utf8(m.to_vec()).unwrap()).collect::<Vec<_>>()).collect::<Vec<_>>();
        let per_answer = read_lines_with(&[&record], true, false, &Pictures).unwrap();
        assert_eq!(names(&per_answer), vec![vec!["one"], vec!["one", "two"]], "each answer is asked after its own context");
        for no_think in [false, true] {
            let packed = read_lines_with(&[&record], no_think, true, &Pictures).unwrap();
            assert_eq!(names(&packed), vec![vec!["one", "two"]], "a packed record holds every image, no_think={no_think}");
        }
        let err = read_lines_with(&[&record], true, false, &data::chat::TextOnly::NO_TOWER).map(|_| ()).unwrap_err().to_string();
        assert!(err.contains("no vision tower") && err.contains(":1:"), "{err}");
    }

    /// An image's placeholder rows carry no target on the way from a record to the trainer's batch: the record is
    /// read and encoded as a fine-tune reads it, prepared to disk, loaded by the loader a vision trainer reads, and
    /// every example is laid out as a training row. No row at a placeholder position is supervised, no target is a
    /// placeholder, and the answers still are, in every shape a record is trained in (whole, packed, per answer,
    /// thinking or not).
    #[test]
    fn image_placeholder_positions_carry_no_target_through_the_dataset_path() {
        let image = |name: &str| format!(r#"{{"type":"image_url","image_url":{{"url":"fake:{name}"}}}}"#);
        let one = format!(r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"see "}},{}],"train":false}},{{"role":"assistant","content":"a cat","train":true}}]}}"#, image("one"));
        let two = format!(
            r#"{{"messages":[{{"role":"user","content":[{}],"train":false}},{{"role":"assistant","content":"a1","train":true}},{{"role":"user","content":[{{"type":"text","text":"and "}},{}],"train":false}},{{"role":"assistant","content":"a2","train":true}}]}}"#,
            image("two"),
            image("three")
        );
        let placeholder = data::chat::ImageReader::placeholder_token(&Pictures).unwrap();
        let tmpl = ChatTemplate::compile(&std::fs::read_to_string(brain_testutil::testdata("qwen3/chat_template.jinja")).unwrap()).unwrap();
        let chars: String = (32u8..127).map(char::from).chain(['\n']).collect();
        let tok = data::tokenizer::CharTokenizer::from_corpus(&chars);
        // A thinking-mode dialogue trains packed only: unpacked, its earlier answers are not prefix-stable.
        for (no_think, pack, records, images) in [(false, false, vec![&one], 1), (false, true, vec![&one, &two], 3), (true, false, vec![&one, &two], 3), (true, true, vec![&one, &two], 3)] {
            let records: Vec<&str> = records.into_iter().map(String::as_str).collect();
            let samples = read_lines_with(&records, no_think, pack, &Pictures).unwrap();
            let dir = std::env::temp_dir().join(format!("brain-placeholder-targets-{}-{no_think}-{pack}", std::process::id()));
            let render = data::chat::RenderOpts { keep_reasoning: no_think };
            let prepared = data::chat::prepare_chat_samples(&samples, &samples, &tok, &tmpl, render, chars.len() + 1, &dir).unwrap();
            let opts = model::train::FitOpts { batch_size: 1, block_size: prepared.longest_example as u32, ..Default::default() };
            let (train, _, cfg, _, _) = model::train::load_dataset_with_images(&dir, &opts).unwrap();
            let (mut placeholders, mut supervised) = (0usize, 0usize);
            for example in 0..train.example_count().unwrap() {
                let (x, y) = train.example_batch(&cfg, &[Some(example)]).unwrap();
                for (t, (&input, &target)) in x.iter().zip(&y).enumerate() {
                    if input == placeholder {
                        placeholders += 1;
                        assert_eq!(target, data::loader::IGNORE, "no_think={no_think} pack={pack}: example {example} supervises the logits of image row {t}");
                    }
                    if target != data::loader::IGNORE {
                        supervised += 1;
                        assert_ne!(target as u32, placeholder, "no_think={no_think} pack={pack}: example {example} is trained to write an image row at {t}");
                    }
                }
            }
            std::fs::remove_dir_all(&dir).unwrap();
            assert!(placeholders >= 3 * images, "no_think={no_think} pack={pack}: every image reaches the rows ({placeholders} placeholder rows)");
            assert!(supervised > 0, "no_think={no_think} pack={pack}: the answers are still supervised");
        }
    }

    const ANSWER: &str = r#"{"messages":[{"role":"user","content":"q","train":false},{"role":"assistant","content":"a","train":true}]}"#;
    const DIALOGUE: &str = r#"{"messages":[{"role":"user","content":"q1","train":false},{"role":"assistant","content":"a1","train":true},{"role":"user","content":"q2","train":false},{"role":"assistant","content":"a2","train":true}]}"#;
    const TOOL_CONTEXT_FINAL_ANSWER: &str = r#"{"messages":[{"role":"user","content":"w","train":false},{"role":"assistant","content":"","train":false,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","content":"r","tool_call_id":"c1","train":false},{"role":"assistant","content":"done","train":true}]}"#;
    const TOOL_CONVERSATION: &str = r#"{"messages":[{"role":"user","content":"w","train":false},{"role":"assistant","content":"","train":true,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","content":"r","tool_call_id":"c1","train":false},{"role":"assistant","content":"done","train":true}]}"#;

    /// A conversation with a supervised tool call trains turn by turn in both
    /// thinking modes, while a dataset of plain answers keeps the shape it has
    /// always had in thinking mode: one example per record, encoded whole.
    #[test]
    fn tool_conversations_train_per_turn_and_plain_ones_as_before() {
        for no_think in [false, true] {
            let samples = read_lines(&[TOOL_CONVERSATION], no_think).unwrap();
            assert_eq!(samples.len(), 2, "no_think={no_think}");
            assert!(samples.iter().all(|s| s.rendered.is_some()));
        }
        let plain = read_lines(&[ANSWER], false).unwrap();
        assert_eq!(plain.len(), 1);
        assert!(plain[0].rendered.is_none(), "thinking-mode plain answers are encoded as the record");
        assert_eq!(read_lines(&[DIALOGUE], true).unwrap().len(), 2);
    }

    /// A record that supervises a tool's results, two of them in a row, is one
    /// example in every mode, whatever packing asks for, and it trains exactly
    /// the results' contents; one that also supervises an answer is refused
    /// naming the record.
    #[test]
    fn supervised_tool_results_are_one_example_of_their_contents() {
        const OBSERVED: &str = r#"{"messages":[{"role":"user","content":"w","train":false},{"role":"assistant","content":"","train":false,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"c2","type":"function","function":{"name":"g","arguments":"{}"}}]},{"role":"tool","content":"first result","tool_call_id":"c1","train":true,"loss_weight":0.3},{"role":"tool","content":"second result","tool_call_id":"c2","train":true},{"role":"assistant","content":"done","train":false}]}"#;
        let chars: String = (32u8..127).map(char::from).chain(['\n']).collect();
        let tok = data::tokenizer::CharTokenizer::from_corpus(&chars);
        let tmpl = ChatTemplate::compile(&std::fs::read_to_string(brain_testutil::testdata("qwen3/chat_template.jinja")).unwrap()).unwrap();
        for (no_think, pack) in [(false, false), (true, false), (false, true), (true, true)] {
            let samples = read_lines_packing(&[OBSERVED], no_think, pack).unwrap();
            assert_eq!(samples.len(), 1, "no_think={no_think} pack={pack}");
            let encoded = samples[0].encode_rollout(&tok, &tmpl, data::chat::RenderOpts::default()).unwrap();
            let supervised: Vec<u32> = encoded.ids.iter().zip(&encoded.mask).filter(|(_, m)| **m).map(|(&id, _)| id).collect();
            assert_eq!(data::tokenizer::Tokenizer::decode(&tok, &supervised), "first resultsecond result");
            let weights = encoded.loss_weights.unwrap();
            assert_eq!(weights.iter().filter(|&&w| w == 0.3).count(), "first result".len());
        }
        let mixed = OBSERVED.replace(r#""content":"done","train":false"#, r#""content":"done","train":true"#);
        let err = read_lines(&[&mixed], false).unwrap_err().to_string();
        assert!(err.contains("record 1") && err.contains("not both"), "{err}");
    }

    /// Packing turns a record of several supervised answers into one example
    /// in either thinking mode, and leaves one-answer records as they are.
    #[test]
    fn packing_makes_one_example_of_a_conversation_of_answers() {
        for no_think in [false, true] {
            assert_eq!(read_lines_packing(&[TOOL_CONVERSATION], no_think, true).unwrap().len(), 1, "no_think={no_think}");
            assert_eq!(read_lines_packing(&[DIALOGUE], no_think, true).unwrap().len(), 1, "no_think={no_think}");
            assert_eq!(read_lines_packing(&[TOOL_CONTEXT_FINAL_ANSWER], no_think, true).unwrap().len(), 1);
        }
        assert!(read_lines_packing(&[ANSWER], false, true).unwrap()[0].rendered.is_none());
    }

    /// A record that supervises only its final answer after a tool call and
    /// its result is one example in either thinking mode, not a refusal.
    #[test]
    fn a_final_answer_after_unsupervised_tool_turns_is_one_example() {
        for no_think in [false, true] {
            let samples = read_lines(&[TOOL_CONTEXT_FINAL_ANSWER], no_think).unwrap();
            assert_eq!(samples.len(), 1, "no_think={no_think}");
            assert!(samples[0].rendered.is_some());
        }
    }

    /// The share each group's rows make of the mix `repeats` lists.
    fn realised(groups: &[(usize, f32)], repeats: &[usize]) -> Vec<f64> {
        let rows: Vec<f64> = groups.iter().zip(repeats).map(|(&(n, _), &r)| (n * r) as f64).collect();
        let total: f64 = rows.iter().sum();
        rows.iter().map(|r| r / total).collect()
    }

    /// A replay set many times the dataset must not take every draw, and one
    /// much smaller must still be drawn its share: each group is listed as
    /// often as its share needs, to within a hundredth; several weighted
    /// groups each get their own share; no replay or no share leaves the
    /// plain union; and a share that leaves the dataset nothing is refused.
    #[test]
    fn a_replay_share_sets_how_often_each_group_is_listed() {
        // 100 target + 900 replay at a quarter: 27 x 100 = 2700 target rows beside 900.
        let large = [(100, 0.0), (900, 0.25)];
        let repeats = mix_repeats(&large).unwrap();
        assert_eq!(repeats, [27, 1]);
        // 100 target + 10 replay at a half: the replay is listed ten times.
        let scarce = [(100, 0.0), (10, 0.5)];
        assert_eq!(mix_repeats(&scarce).unwrap(), [1, 10]);
        // A ratio that rounds badly once is listed at a larger scale until it fits.
        let awkward = [(278, 0.0), (150, 0.25)];
        let repeats = mix_repeats(&awkward).unwrap();
        let shares = realised(&awkward, &repeats);
        assert!((shares[1] - 0.25).abs() <= MIX_TOLERANCE, "{repeats:?} -> {shares:?}");
        // Two weighted groups and the dataset each at their share.
        let three = [(278, 0.0), (60, 0.25), (93, 0.25)];
        let repeats = mix_repeats(&three).unwrap();
        let shares = realised(&three, &repeats);
        for (got, want) in shares.iter().zip([0.5, 0.25, 0.25]) {
            assert!((got - want).abs() <= MIX_TOLERANCE, "{repeats:?} -> {shares:?}");
        }
        // Nothing to weight is the plain union; an empty group lists nothing.
        assert_eq!(mix_repeats(&[(100, 0.0)]).unwrap(), [1]);
        assert_eq!(mix_repeats(&[(100, 0.0), (0, 0.25)]).unwrap(), [1, 1]);
        assert!(mix_repeats(&[]).unwrap().is_empty());
        for bad in [0.0, 1.0, -0.1, f32::NAN] {
            assert!(mix_repeats(&[(1, 0.0), (1, bad)]).unwrap_err().to_string().contains("replay share"));
        }
        assert!(mix_repeats(&[(1, 0.0), (1, 0.5), (1, 0.5)]).unwrap_err().to_string().contains("add up"));
    }
}

#[cfg(test)]
mod base_tier_tests {
    use super::ChatFamily;
    use qwen3::Dtype;

    fn qwen3_tier(bf16: bool, int8: bool) -> Dtype {
        match ChatFamily::of("qwen3", bf16, int8, false, None).unwrap() {
            ChatFamily::Qwen3(tier) => tier,
            ChatFamily::Qwen35(_) | ChatFamily::Chat(..) => unreachable!(),
        }
    }

    fn qwen35_tier(bf16: bool, nf4: bool) -> Dtype {
        match ChatFamily::of("qwen35", bf16, false, nf4, None).unwrap() {
            ChatFamily::Qwen35(tier) => tier,
            ChatFamily::Qwen3(_) | ChatFamily::Chat(..) => unreachable!(),
        }
    }

    /// Every registered architecture with a chat trainer trains a LoRA through its generic entry, at the bases that
    /// trainer declares: Inkling 2 (bf16 or f32 dense linears over its published expert banks) as much as Ripple.
    #[test]
    fn a_registered_chat_trainer_trains_a_lora_at_its_declared_bases() {
        let tier = |arch, spec| match ChatFamily::of(arch, false, false, false, spec) {
            Ok(ChatFamily::Chat(entry, t)) => Ok((entry.model, t)),
            Ok(_) => Err("a bespoke route".to_string()),
            Err(e) => Err(e.to_string()),
        };
        assert_eq!(tier("inkling2", Some("bf16")), Ok(("inkling2", Dtype::BF16)));
        assert_eq!(tier("inkling2", None), Ok(("inkling2", Dtype::F32)));
        assert_eq!(tier("ricursive", Some("nf4")), Ok(("ricursive", Dtype::NF4)));
        let refused = tier("inkling2", Some("nf4")).unwrap_err();
        assert!(refused.contains("inkling2"), "{refused}");
    }

    #[test]
    fn the_narrowest_requested_base_wins() {
        assert_eq!(qwen3_tier(false, false), Dtype::F32);
        assert_eq!(qwen3_tier(true, false), Dtype::BF16);
        assert_eq!(qwen3_tier(true, true), Dtype::I8);
        assert_eq!(qwen3_tier(false, true), Dtype::I8);
        assert_eq!(qwen35_tier(false, false), Dtype::F32);
        assert_eq!(qwen35_tier(true, false), Dtype::BF16);
        assert_eq!(qwen35_tier(true, true), Dtype::NF4);
    }

    #[test]
    fn one_format_flag_names_the_base_of_every_architecture() {
        let tier = |arch, spec| match ChatFamily::of(arch, false, false, false, Some(spec)).unwrap() {
            ChatFamily::Qwen3(t) | ChatFamily::Qwen35(t) | ChatFamily::Chat(_, t) => t,
        };
        assert_eq!(tier("ricursive", "nvfp4"), Dtype::F4E2M1, "the NVFP4 release is a base format of Ripple");
        assert_eq!(tier("ricursive", "nf4"), Dtype::NF4);
        assert_eq!(tier("qwen3", "nf4"), Dtype::NF4);
        assert_eq!(tier("qwen3", "fp8"), Dtype::F8E4M3);
        assert_eq!(tier("qwen35", "fp8"), Dtype::F8E4M3);
        assert_eq!(tier("qwen35", "bf16"), Dtype::BF16);
    }

    #[test]
    fn a_tier_the_architecture_lacks_is_refused() {
        let err = ChatFamily::of("qwen35", false, true, false, None).err().expect("qwen35 holds no int8 base");
        assert!(format!("{err:?}").contains("qwen35") && format!("{err:?}").contains("f32, bf16, nf4, fp8"), "{err:?}");
        assert!(ChatFamily::of("qwen3", false, false, false, Some("fp3")).is_err());
        assert!(ChatFamily::of("qwen3", true, false, false, Some("nf4")).is_err(), "a format and a switch name the same setting");
    }
}

#[cfg(test)]
mod tier_tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    // The 27B: about 27e9 parameters, 64 layers, width 5120.
    const BIG: (u64, u64, u64) = (27_000_000_000, 64, 5120);
    /// NF4 at 27e9 parameters: half a byte plus an f32 scale per 32 weights.
    const NF4_27B: u64 = 27_000_000_000 / 2 + 4 * (27_000_000_000 / 32);

    fn pick(single: bool, native: bool, shape: (u64, u64, u64), block: u32, cards: &[u64]) -> BaseTierChoice {
        choose_base_tier(single, native, shape.0, activation_bytes(block, shape.1, shape.2), block, NF4_27B, cards).unwrap().0
    }

    #[test]
    fn a_device_with_native_tensor_cores_trains_at_bf16_when_the_base_fits() {
        assert_eq!(pick(true, true, BIG, 16384, &[96 * GIB]), BaseTierChoice::Bf16, "the 27B at 16K tokens needs about 78 GiB of 96");
        assert_eq!(pick(true, true, BIG, 8192, &[80 * GIB]), BaseTierChoice::Bf16);
    }

    #[test]
    fn a_base_that_does_not_fit_at_bf16_falls_back_to_the_quantised_tier_and_says_why() {
        let (choice, why) = choose_base_tier(true, true, BIG.0, activation_bytes(16384, BIG.1, BIG.2), 16384, NF4_27B, &[64 * GIB]).unwrap();
        assert_eq!(choice, BaseTierChoice::Quantised);
        assert!(why.contains("quantised"), "{why}");
        // Two cards do not help a single-card trainer, but do help a pipelining one.
        assert_eq!(pick(true, true, BIG, 16384, &[48 * GIB, 48 * GIB]), BaseTierChoice::Quantised);
        assert_eq!(pick(false, true, BIG, 16384, &[48 * GIB, 48 * GIB]), BaseTierChoice::Bf16);
    }

    /// Even the quantised base and the row do not fit: refuse before anything loads, with the arithmetic.
    #[test]
    fn a_base_that_fits_at_no_tier_is_refused_with_the_planners_arithmetic() {
        let err = choose_base_tier(true, true, BIG.0, activation_bytes(16384, BIG.1, BIG.2), 16384, NF4_27B, &[16 * GIB]).unwrap_err();
        assert!(err.contains("refusing to load") && err.contains("Weights: quantised base") && err.contains("Activations"), "{err}");
    }

    #[test]
    fn a_device_without_native_tensor_cores_keeps_the_fp32_reference() {
        assert_eq!(pick(true, false, BIG, 1024, &[96 * GIB]), BaseTierChoice::F32);
        assert_eq!(pick(false, false, (600_000_000, 28, 1024), 1024, &[]), BaseTierChoice::F32, "a CPU run");
    }
}

#[cfg(test)]
mod agreed_score_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn the_held_out_score_is_computed_on_rank_zero_once_and_every_rank_reports_it() {
        let score = HeldOutScore { loss: Some(0.75), token_accuracy: Some(1.0 / 3.0), positions: 12, records: 3, skipped: 1 };
        let calls: Vec<AtomicUsize> = (0..2).map(|_| AtomicUsize::new(0)).collect();
        let ranks = crate::DataParallel::in_process(2).unwrap();
        let got: Vec<Result<Option<HeldOutScore>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = ranks
                .into_iter()
                .map(|rank| {
                    let (calls, score) = (&calls, &score);
                    scope.spawn(move || {
                        agreed_score(
                            Some(&rank),
                            Some(|| {
                                calls[rank.rank()].fetch_add(1, Ordering::SeqCst);
                                *score
                            }),
                        )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(calls.iter().map(|c| c.load(Ordering::SeqCst)).collect::<Vec<_>>(), vec![1, 0], "rank 1 does not score the set again");
        for g in got {
            assert_eq!(g.unwrap(), Some(score), "every rank reports rank 0's score exactly");
        }
        assert_eq!(agreed_score(None, None::<fn() -> HeldOutScore>).unwrap(), None, "no set, no score");
    }
}
