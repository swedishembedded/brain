// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Teaching a model a batch of documents, and gating whether it learned them.
//!
//! A **document study** trains a LoRA adapter on frozen
//! `{fact, probe_question, expected_answer}` triples under `Regime::Sft`,
//! scores the result against a pre-registered bar
//! (`promote::document::document_gate_config`), and runs a NULL-GATE control
//! arm beside it so the resulting number says something about the gate rather
//! than only about the run. The adapter is published only if the gate
//! promoted.
//!
//! ```no_run
//! # fn main() -> brain::Result<()> {
//! use brain::DocumentStudy;
//!
//! let outcome = DocumentStudy::from_pretrained("Qwen/Qwen3-0.6B")?
//!     .dataset("facts.json")
//!     .adapter_dir("adapters/")
//!     .run()?;
//!
//! println!("{}", outcome.table());
//! if let Some(adapter) = outcome.published() {
//!     println!("promoted -> {}", adapter.display());
//! }
//! # Ok(()) }
//! ```
//!
//! ## Why this is architecture-driven rather than one model's verb
//!
//! `rl::continual::run_study` is generic over `M: model::Model` and
//! `rl::document::DocumentCurriculum` names no model type at all, so the
//! study is architecture-agnostic machinery. Nesting it under one model would
//! tie a general capability to one consumer and invite the next consumer to
//! grow a second copy. [`ARCHS`] is the registry a new architecture joins by
//! adding one row.
//!
//! **What bounds that registry is the TOKENIZER, not the model.**
//! `DocumentCurriculum` is generic over the model but hard-wired to
//! `data::qwen_tokenizer::QwenBpe`, so an architecture qualifies iff it loads
//! an HF `tokenizer.json` BPE and its config can carry a LoRA overlay. That is
//! why the registered rows are the Qwen-family decoders - a fact about
//! `DocumentCurriculum`'s signature, not a choice made here.
//!
//! ## What it does NOT do
//!
//! It computes nothing the study did not already compute. Every number in the
//! outcome comes from the two `rl::continual::StudyReport`s
//! `run_document_study` returns, and the adapter it publishes is the file
//! `rl::improve::cycle` already wrote when the gate promoted - copied, not
//! retrained. A surface that re-scored anything here would be reporting a
//! different measurement from the one the gate actually made.
//!
//! Swedish Embedded AB implements continual-learning pipelines whose promotion
//! decisions are gated by pre-registered criteria and their own controls. If
//! your team needs a model that can be taught something new without silently
//! forgetting what it knew, you can procure our services by sending an email
//! to info@swedishembedded.com.

use crate::chat_trainer::ChatEntry;
use crate::{Error, Result};

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use data::chat_template::ChatTemplate;
use data::qwen_tokenizer::QwenBpe;
use model::rollout::RolloutParams;
use model::serve::SampleParams;
use model::training::{Capability, Unsupported};
use model::{Model, ModelConfig};
use qwen3::config::LoraCfg;
pub use rl::env::{Environment, Reward, Step, StepOutcome, Task, Verifier};
use rl::continual::{self, Curriculum, SftConfig, StudyReport, StudySpec};
use rl::document::{self, DocumentCurriculum, DocumentStudyConfig, DocumentStudyReport, FactBatch, FactProbe, MIN_HELD_OUT_PROBES};
pub use rl::gate::{Cause, Decision};
use rl::improve::AdapterMeta;
use rl::objective::grpo::{Grpo, GrpoConfig};

// ---------------------------------------------------------------------------
// The architecture seam
// ---------------------------------------------------------------------------

/// Everything a document study needs from an architecture beyond
/// `model::Model` - which is two things, both about the LoRA overlay the
/// study trains.
///
/// `qwen3::config::LoraCfg` is deliberately the shared currency here rather
/// than a per-crate type: `qwen35` and `qwen35moe` both `pub use
/// qwen3::LoraCfg` and differ only in WHICH projections they target, which is
/// exactly what [`StudyArch::lora`] returns. A per-architecture LoRA struct
/// would be a copy of a struct three crates already share.
pub(crate) trait StudyArch {
    type M: Model;

    /// The `brain_arch` registry id (`--arch qwen3`).
    const ID: &'static str;

    /// The `ModelCard.family` tag the architecture's own adapters are saved
    /// under (`model::adapter::file::save_adapter`'s `family`).
    const FAMILY: &'static str;

    /// Whether `Self::M` provides [`model::training::TokenObjectives`], the
    /// capability DPO, GRPO and distillation need. A claim, checked against
    /// the model itself by `declared_capabilities_match_the_models`.
    const TOKEN_OBJECTIVES: bool;

    /// Whether the supervised chat LoRA fine-tuner (`ChatFineTune`) has an
    /// implementation for this architecture (`finetune::ChatTrainer`).
    const CHAT_LORA_FINE_TUNE: bool = false;

    /// This architecture's own LoRA overlay at `rank`/`alpha` - the four
    /// attention projections for `qwen3`, the fused/expert projections its
    /// successors adapt instead.
    fn lora(rank: u32, alpha: f32) -> LoraCfg;

    /// `base` plus that overlay, with a context at least `block` wide.
    ///
    /// Widening is this function's job rather than the caller's because
    /// "which field carries the trained RoPE extent alongside `block_size`"
    /// is architecture-specific, and a study whose curriculum does not fit
    /// the base's context is refused by `run_study` with a panic rather than
    /// silently truncated.
    fn study_config(base: &<Self::M as Model>::Config, lora: LoraCfg, block: u32) -> <Self::M as Model>::Config;

    /// The recipe of the serving engine this architecture samples GRPO groups on, for a trainer
    /// whose adapters are `lora`, in groups of `group`;
    /// `None`: the architecture has no rollout engine and its groups are sampled by the model
    /// being trained.
    fn rollout_factory(_lora: &LoraCfg, _group: usize) -> Option<model::rollout::RolloutFactory> {
        None
    }
}

pub(crate) struct Qwen3;
impl StudyArch for Qwen3 {
    type M = qwen3::model::Qwen;
    const ID: &'static str = "qwen3";
    const FAMILY: &'static str = "qwen";
    const TOKEN_OBJECTIVES: bool = true;
    const CHAT_LORA_FINE_TUNE: bool = true;
    fn lora(rank: u32, alpha: f32) -> LoraCfg {
        LoraCfg::attn(rank, alpha)
    }
    fn study_config(base: &qwen3::config::QwenConfig, lora: LoraCfg, block: u32) -> qwen3::config::QwenConfig {
        qwen3::config::QwenConfig { block_size: block, max_position_embeddings: base.max_position_embeddings.max(block), lora: Some(lora), ..base.clone() }
    }
    fn rollout_factory(lora: &LoraCfg, group: usize) -> Option<model::rollout::RolloutFactory> {
        Some(qwen3::rollout::engine_factory(lora.clone(), group))
    }
}

pub(crate) struct Qwen35;
impl StudyArch for Qwen35 {
    type M = qwen35::model::Qwen35;
    const ID: &'static str = "qwen35";
    const FAMILY: &'static str = "qwen35";
    const TOKEN_OBJECTIVES: bool = true;
    const CHAT_LORA_FINE_TUNE: bool = true;
    fn lora(rank: u32, alpha: f32) -> LoraCfg {
        qwen35::config::lora_cfg(rank, alpha)
    }
    fn study_config(base: &qwen35::config::Qwen35Config, lora: LoraCfg, block: u32) -> qwen35::config::Qwen35Config {
        qwen35::config::Qwen35Config { block_size: block, max_position_embeddings: base.max_position_embeddings.max(block), lora: Some(lora), ..base.clone() }
    }
}

pub(crate) struct Qwen35Moe;
impl StudyArch for Qwen35Moe {
    type M = qwen35moe::model::Qwen35;
    const ID: &'static str = "qwen35moe";
    const FAMILY: &'static str = "qwen35moe";
    const TOKEN_OBJECTIVES: bool = true;
    fn lora(rank: u32, alpha: f32) -> LoraCfg {
        qwen35moe::config::lora_cfg(rank, alpha)
    }
    fn study_config(base: &qwen35moe::config::Qwen35Config, lora: LoraCfg, block: u32) -> qwen35moe::config::Qwen35Config {
        qwen35moe::config::Qwen35Config { block_size: block, max_position_embeddings: base.max_position_embeddings.max(block), lora: Some(lora), ..base.clone() }
    }
}

pub(crate) struct Ripple;
impl StudyArch for Ripple {
    type M = ricursive::Ripple;
    const ID: &'static str = "ricursive";
    const FAMILY: &'static str = "ricursive";
    const TOKEN_OBJECTIVES: bool = true;
    const CHAT_LORA_FINE_TUNE: bool = true;
    fn lora(rank: u32, alpha: f32) -> LoraCfg {
        LoraCfg::new(rank, alpha, ricursive::train::default_targets())
    }
    fn study_config(base: &ricursive::TrainConfig, lora: LoraCfg, block: u32) -> ricursive::TrainConfig {
        ricursive::TrainConfig { block_size: block, lora: Some(lora), ..base.clone() }
    }
}

/// One architecture's row in [`ARCHS`]: its identity, what it provides, and
/// the monomorphised entry points the generic machinery runs through.
///
/// **Adding an architecture** is one `StudyArch` impl (its LoRA overlay, its
/// id and family, the capabilities it claims) plus one `ArchEntry::of` line in
/// [`ARCHS`]. The model itself implements `model::Model` and, when it offers
/// them, `model::training::TokenObjectives`; nothing in the SDK dispatch or in
/// `rl` names it. `a_new_architecture_is_one_row` shows this with a fake row.
pub(crate) struct Inkling2;
impl StudyArch for Inkling2 {
    type M = inkling2::Inkling2Train;
    const ID: &'static str = "inkling2";
    const FAMILY: &'static str = inkling2::train::FAMILY;
    const TOKEN_OBJECTIVES: bool = true;
    const CHAT_LORA_FINE_TUNE: bool = true;
    /// Every linear and merged site; the stacked expert pairs join over a microscaled release
    /// ([`inkling2::finetune::Inkling2Trainer::train_lora`] decides from the checkpoint).
    fn lora(rank: u32, alpha: f32) -> LoraCfg {
        LoraCfg::new(rank, alpha, inkling2::train::targets(false))
    }
    fn study_config(base: &inkling2::TrainConfig, lora: LoraCfg, block: u32) -> inkling2::TrainConfig {
        let mut cfg = base.clone().with_lora(lora).unwrap_or_else(|e| panic!("{e}"));
        cfg.cfg.max_positions = cfg.cfg.max_positions.max(u64::from(block));
        cfg
    }
}

pub(crate) struct ArchEntry {
    /// A `brain_arch` registry id.
    pub id: &'static str,
    /// The `ModelCard.family` tag its adapters carry.
    pub family: &'static str,
    /// Claims `model::training::TokenObjectives`.
    pub token_objectives: bool,
    /// Has an implementation of the full-parameter and preference chat fine-tuners.
    pub chat_fine_tune: bool,
    /// Their entry points, for the architectures that have them.
    pub(crate) chat: Option<ChatEntry>,
    /// Has an implementation of the supervised chat LoRA fine-tuner.
    pub chat_lora_fine_tune: bool,
    /// How the family opens its vocabulary and chat template when its release does not ship them as a top-level
    /// `tokenizer.json` and Jinja template (the default, [`crate::finetune::tokenizer_and_template`]), or encodes a
    /// training record by a protocol of its own.
    pub chat_protocol: Option<ChatProtocolFn>,
    /// How the model editor loads the base to write text (its preserved text and other subjects of a relation) when
    /// the text pipeline does not run the family ([`crate::base_text::BaseText`]).
    pub base_text: Option<BaseTextFn>,
    study: StudyFn,
    improve: ImproveFn,
}

impl ArchEntry {
    pub(crate) const fn of<A: StudyArch>() -> ArchEntry {
        ArchEntry { id: A::ID, family: A::FAMILY, token_objectives: A::TOKEN_OBJECTIVES, chat_fine_tune: false, chat: None, chat_lora_fine_tune: A::CHAT_LORA_FINE_TUNE, chat_protocol: None, base_text: None, study: run_for::<A>, improve: run_improve_dyn::<A> }
    }

    /// The row of an architecture that only has a [`model::finetune::ChatTrainer`]: the generic full-parameter
    /// fine-tuner, raw-text pretraining and (where the trainer declares it) from-scratch initialization run on it,
    /// and the document study and improve cycle, which train a LoRA adapter, refuse it by the capability it lacks.
    pub(crate) const fn trainer_only<T: model::finetune::ChatTrainer + 'static>(id: &'static str, family: &'static str) -> ArchEntry where T::Trained: 'static {
        ArchEntry { id, family, token_objectives: false, chat_fine_tune: true, chat: Some(ChatEntry::of::<T>()), chat_lora_fine_tune: false, chat_protocol: None, base_text: None, study: no_study::<T>, improve: no_improve::<T> }
    }

    /// This row with the supervised chat LoRA fine-tuner running on its trainer's [`model::finetune::ChatTrainer::train_lora`]
    /// (a [`Self::trainer_only`] row whose model has no document-study build).
    pub(crate) const fn with_lora_fine_tune(mut self) -> ArchEntry {
        self.chat_lora_fine_tune = true;
        self
    }

    /// This row claiming [`model::training::TokenObjectives`], for a [`Self::trainer_only`] row whose trainer model offers them
    /// (the distillation, feedback and preference fine-tuners train through it).
    pub(crate) const fn with_token_objectives(mut self) -> ArchEntry {
        self.token_objectives = true;
        self
    }

    /// This row with the family's own vocabulary and chat protocol ([`Self::chat_protocol`]).
    pub(crate) const fn with_chat_protocol(mut self, open: ChatProtocolFn) -> ArchEntry {
        self.chat_protocol = Some(open);
        self
    }

    /// This row with the model editor writing text through the family's own sampler ([`Self::base_text`]).
    pub(crate) const fn with_base_text(mut self, open: BaseTextFn) -> ArchEntry {
        self.base_text = Some(open);
        self
    }

    /// This row with the generic full-parameter and preference fine-tuners
    /// running on the model family's `ChatTrainer`.
    pub(crate) const fn with_chat_trainer<T: model::finetune::ChatTrainer + 'static>(mut self) -> ArchEntry where T::Trained: 'static {
        self.chat_fine_tune = true;
        self.chat = Some(ChatEntry::of::<T>());
        self
    }

    /// This row under another registry id: an architecture the registry
    /// serves with the same crate as a config variant (`llama` and `qwen2` are
    /// variants of `qwen3`), so it takes that crate's study, trainer and engine.
    pub(crate) const fn with_id(mut self, id: &'static str) -> ArchEntry {
        self.id = id;
        self
    }

    /// Refuse, at configuration time, a run that needs a capability this
    /// architecture does not provide.
    pub(crate) fn require(&self, capability: Capability) -> Result<()> {
        let provided = match capability {
            Capability::TokenObjectives => self.token_objectives,
            Capability::ChatFineTune => self.chat_fine_tune,
            Capability::ChatLoraFineTune => self.chat_lora_fine_tune,
            // Whether the trainer applies it is the model's answer when the run is prepared; the registry holds no row for it.
            Capability::KvRoundtrip | Capability::RoutingReplay | Capability::SparseTargets | Capability::FrozenReference | Capability::ObjectiveTerms | Capability::MoeDiagnostics => true,
            // The model answers it (`Model::reads_packed_rows`) when the packed objective is prepared; no registry row.
            Capability::PackedRows => true,
        };
        if provided {
            Ok(())
        } else {
            Err(Error::Unsupported(Unsupported::new(self.id, capability)))
        }
    }
}

/// The registry: architecture id (a `brain_arch` id, so `--arch qwen3` is the
/// same word every other brain command uses) -> its [`ArchEntry`]. The one
/// per-architecture table the document study, the improve cycle and the chat
/// fine-tuners all dispatch through.
///
/// See this module's doc comment for the one property a candidate must have
/// that `M: Model` does not imply: an HF `tokenizer.json` BPE, because
/// `DocumentCurriculum` names `QwenBpe`.
const ARCHS: &[ArchEntry] = &[
    ArchEntry::of::<Qwen3>().with_chat_trainer::<qwen3::finetune::Qwen3Trainer>(),
    // The registry serves these with brain-qwen3 as config variants (`brain_arch` rows `llama`, `qwen2`).
    ArchEntry::of::<Qwen3>().with_chat_trainer::<qwen3::finetune::Qwen3Trainer>().with_id("llama"),
    ArchEntry::of::<Qwen3>().with_chat_trainer::<qwen3::finetune::Qwen3Trainer>().with_id("qwen2"),
    ArchEntry::of::<Qwen35>().with_chat_trainer::<qwen35::finetune::Qwen35Trainer>(),
    ArchEntry::of::<Qwen35Moe>().with_chat_trainer::<qwen35moe::finetune::Qwen35MoeTrainer>(),
    ArchEntry::of::<Ripple>().with_chat_trainer::<ricursive::finetune::RippleTrainer>(),
    ArchEntry::trainer_only::<ouro::finetune::OuroTrainer>("ouro", ouro::finetune::FAMILY),
    ArchEntry::trainer_only::<huginn::finetune::HuginnTrainer>("huginn", huginn::finetune::FAMILY),
    ArchEntry::of::<Inkling2>().with_chat_trainer::<inkling2::finetune::Inkling2Trainer>(),
    ArchEntry::trainer_only::<qwen4exp::train::finetune::Qwen4Trainer>("qwen4exp", qwen4exp::train::finetune::FAMILY).with_lora_fine_tune().with_token_objectives().with_chat_protocol(qwen4exp::encoding::open_chat_protocol).with_base_text(crate::base_text::open_qwen4exp_text),
];

/// The registered architectures whose trainer declares from-scratch initialization
/// ([`model::finetune::ChatTrainer::FROM_SCRATCH`]): what [`crate::ModelInit`] creates, and so what the whole
/// from-scratch sequence (tokenizer and initialization, pretraining, chat fine-tuning, serving) runs on. One id per
/// trainer: a row that serves another registry id with the same trainer (a config variant) is not listed again.
pub fn from_scratch_architectures() -> Vec<&'static str> {
    ARCHS.iter().filter(|a| a.chat.is_some_and(|c| c.declares_init && c.model == a.id)).map(|a| a.id).collect()
}

/// The document study of an architecture with no LoRA trainer: refused by the capability, naming the architecture.
fn no_study<T: model::finetune::ChatTrainer>(_: &Inputs) -> std::io::Result<DocumentStudyReport> {
    Err(std::io::Error::other(Unsupported::new(T::LORA_BASES.model, Capability::ChatLoraFineTune)))
}

/// The improve cycle of an architecture with no LoRA trainer: refused like [`no_study`].
fn no_improve<T: model::finetune::ChatTrainer>(_: &Improve, _: DynEnv<'_>, _: DynVerifier<'_>, _: &ImproveOptions, _: &Path, _: &str, _: &Path) -> std::io::Result<rl::improve::CycleOutcome> {
    Err(std::io::Error::other(Unsupported::new(T::LORA_BASES.model, Capability::ChatLoraFineTune)))
}

/// The row for architecture `id`, or the refusal listing the known ids.
pub(crate) fn arch(id: &str) -> Result<&'static ArchEntry> {
    arch_in(ARCHS, id)
}

fn arch_in<'t>(table: &'t [ArchEntry], id: &str) -> Result<&'t ArchEntry> {
    table.iter().find(|a| a.id == id).ok_or_else(|| Error::UnsupportedArchitecture(format!("{id}: not a registered architecture (known: {})", arch_names_in(table))))
}

/// One [`ARCHS`] row's study, already monomorphised for its `Model` impl -
/// the erasure that lets a table hold architectures whose `Model` types have
/// nothing in common but the trait.
type StudyFn = fn(&Inputs) -> std::io::Result<DocumentStudyReport>;

/// A family's vocabulary and chat template, the template carrying the family's own record encoder where its protocol
/// is not the template's text ([`data::chat_template::ConversationEncoder`]).
type ChatProtocolFn = fn(&Path) -> std::result::Result<(data::qwen_tokenizer::QwenBpe, data::chat_template::ChatTemplate), String>;

/// A family's sampler of plain text, for the model editor.
type BaseTextFn = fn(&Path) -> Result<Box<dyn crate::base_text::BaseText>>;

/// One row's improve cycle. The environment and verifier are erased
/// ([`DynEnv`], [`DynVerifier`]) because a function pointer cannot be generic
/// over them; `for<'e>` lets them borrow.
type ImproveFn = for<'e> fn(&Improve, DynEnv<'e>, DynVerifier<'e>, &ImproveOptions, &Path, &str, &Path) -> std::io::Result<rl::improve::CycleOutcome>;

/// The registered architecture a checkpoint directory's `config.json` names
/// (its `architectures[0]` class, else its `model_type`), resolved through
/// the `brain_arch` registry, or `None` when the directory has no config, the
/// config names nothing registered, or the registry row has no entry here.
/// What lets a caller leave the architecture unnamed for a Hugging Face
/// checkpoint of the 27B.
///
/// A directory with no `config.json` (a brain checkpoint a full fine-tune or a from-scratch initialization wrote) is
/// told by the card of its `model.safetensors` or `model.brain.safetensors`: the row whose adapter family the card
/// names.
pub(crate) fn arch_of_checkpoint(dir: &Path) -> Option<&'static ArchEntry> {
    let Ok(bytes) = std::fs::read(dir.join("config.json")) else { return arch_of_card(dir).or_else(|| arch_of_gguf(dir)) };
    let config: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let class = config["architectures"].get(0).and_then(|c| c.as_str()).or_else(|| config["model_type"].as_str())?;
    let row = brain_arch::by_hf_config(class, |key| config.get(key).is_some())?;
    ARCHS.iter().find(|a| a.id == row.id)
}

/// The row whose GGUF spelling (`general.architecture`) a GGUF file in `dir` declares, as the model store keeps a
/// pulled GGUF release: the first file in name order that declares a registered one (a split file read by its first
/// part).
fn arch_of_gguf(dir: &Path) -> Option<&'static ArchEntry> {
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "gguf")).collect();
    files.sort();
    files.iter().find_map(|file| {
        let name = file.file_name()?.to_str()?;
        if checkpoint::split::split_name(name, "gguf").is_some_and(|(_, part, _, _)| part != 1) {
            return None;
        }
        let mg = checkpoint::gguf::MmapGguf::open(file.to_str()?).ok()?;
        let row = brain_arch::by_gguf(mg.kv().get("general.architecture")?.as_str()?)?;
        ARCHS.iter().find(|a| a.id == row.id)
    })
}

/// The row whose family the card of the brain checkpoint in `dir` names.
fn arch_of_card(dir: &Path) -> Option<&'static ArchEntry> {
    let card = ["model.safetensors", "model.brain.safetensors"].iter().find_map(|f| checkpoint::st::read_card(dir.join(f).to_str()?).ok().flatten())?;
    ARCHS.iter().find(|a| a.family == card.family)
}

fn arch_names() -> String {
    arch_names_in(ARCHS)
}

fn arch_names_in(table: &[ArchEntry]) -> String {
    table.iter().map(|a| a.id).collect::<Vec<&str>>().join(", ")
}

/// A failed improve cycle as the SDK reports it: a refusal for a missing
/// capability stays typed, anything else is the backend's message.
fn improve_error(e: std::io::Error) -> Error {
    match e.get_ref().and_then(|source| source.downcast_ref::<Unsupported>()) {
        Some(unsupported) => Error::Unsupported(unsupported.clone()),
        None => Error::Backend(e.to_string()),
    }
}

/// An [`Environment`] behind a box, so one [`ImproveFn`] signature serves any.
pub(crate) struct DynEnv<'e>(Box<dyn Environment + 'e>);

impl Environment for DynEnv<'_> {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn tasks(&self, seed: u64) -> Vec<Task> {
        self.0.tasks(seed)
    }
    fn step(&self, task: &Task, transcript: &[Step], action: &[u32]) -> StepOutcome {
        self.0.step(task, transcript, action)
    }
    fn legal_actions(&self, task: &Task, step: usize) -> Option<&[u32]> {
        self.0.legal_actions(task, step)
    }
}

/// A [`Verifier`] behind a shared pointer: clonable, since the cycle scores
/// the training and the held-out draw with the same one.
#[derive(Clone)]
pub(crate) struct DynVerifier<'e>(std::rc::Rc<dyn Verifier + 'e>);

impl Verifier for DynVerifier<'_> {
    fn verify(&self, task: &Task, transcript: &[Step], completion: &[u32]) -> Reward {
        self.0.verify(task, transcript, completion)
    }
}

fn run_improve_dyn<A: StudyArch>(imp: &Improve, env: DynEnv<'_>, verifier: DynVerifier<'_>, opts: &ImproveOptions, base_weights: &Path, base_id: &str, work_dir: &Path) -> std::io::Result<rl::improve::CycleOutcome> {
    run_improve_for::<A, _, _>(imp, env, verifier, opts, base_weights, base_id, work_dir)
}

// ---------------------------------------------------------------------------
// The dataset - the one input brain did not itself produce
// ---------------------------------------------------------------------------

/// A document-study dataset as it crosses into brain from outside - an
/// application's extraction step, or a bespoke batch.
///
/// `deny_unknown_fields` and plain (non-`Option`) members throughout, here
/// and in [`FactProbe`] itself: serde is then the structural validator, so a
/// missing, mistyped or extra field is a loud parse failure naming the field
/// rather than a plausible-looking default that trains silently on the wrong
/// thing.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DocumentDataset {
    /// One batch of frozen triples per study CYCLE. The study runs exactly
    /// as many cycles as there are batches here - a separate `--cycles` flag
    /// could only disagree with the data.
    cycles: Vec<Vec<FactProbe>>,
    /// The behavioural anchor suite every cycle rehearses (system-prompt
    /// adherence, refusal, tool-call format). `Regime::Sft` mixes it into
    /// every cycle's draw, and `DocumentCurriculum::new` refuses an empty
    /// one.
    anchors: Vec<FactProbe>,
}

// ---------------------------------------------------------------------------
// The report - the whole point of the command on a reject as much as a promote
// ---------------------------------------------------------------------------

/// One cycle's row, for one arm. Every field is read straight off that
/// cycle's [`rl::continual::CycleRecord`].
#[derive(Serialize)]
struct CycleRow {
    cycle: usize,
    label: String,
    /// The DISTINCT fact statements this cycle trained on, in batch order.
    facts: Vec<String>,
    /// The incumbent arm on this cycle's frozen probes - i.e. the model
    /// servable before this cycle, on tasks it has never seen.
    baseline_pass_rate: f64,
    /// The candidate arm on the same probes, after training.
    post_training_pass_rate: f64,
    /// What the REAL gate said, always - the null-gate arm records it too,
    /// it just does not act on it.
    decision: &'static str,
    /// Which of the gate's four checks rejected, with the numbers that
    /// decided it. `null` on a promote.
    reject_cause: Option<String>,
    /// What actually carried forward. Differs from `decision` only in the
    /// null-gate arm, where a coin decides.
    applied_promote: bool,
    p_value: f64,
    effect_size: f64,
    n_discordant: usize,
    k_wins: usize,
    anchor_delta: f64,
    entropy_ratio: f64,
    /// `R[k][0..=k]` from the servable arm - this cycle's retention row.
    retention_row: Vec<f64>,
}

#[derive(Serialize)]
struct ArmReport {
    acc: f64,
    /// `None` for a one-cycle study: nothing earlier to have forgotten.
    bwt: Option<f64>,
    promotions: usize,
    cycles: Vec<CycleRow>,
}

/// One cycle's typed outcome, one arm - the same numbers [`StudyOutcome::
/// table`] prints and [`StudyOutcome::json`] serializes, without the prose:
/// a caller acts on `decision` directly instead of parsing `reject_cause`'s
/// formatted string. Read straight off that cycle's own
/// `rl::continual::CycleRecord`, so it can never disagree with either of
/// those.
#[derive(Clone, Debug)]
pub struct CycleOutcome {
    pub cycle: usize,
    pub label: String,
    /// What the REAL gate said, always - the null-gate arm carries it too,
    /// it just does not act on it (see `applied_promote`).
    pub decision: Decision,
    /// What actually carried forward. Differs from `decision` only in the
    /// null-gate arm, where a coin decides.
    pub applied_promote: bool,
    /// The incumbent arm on this cycle's frozen probes.
    pub baseline_pass_rate: f64,
    /// The candidate arm on the same probes, after training.
    pub post_training_pass_rate: f64,
    /// `R[k][0..=k]` from the servable arm - this cycle's retention row.
    pub retention_row: Vec<f64>,
    /// `anchor_incumbent - anchor_candidate` (the POOLED anchor headline);
    /// positive means regression.
    pub anchor_delta: f64,
    /// The largest single anchor-BLOCK regression this cycle's gate saw,
    /// never negative - `Some(0.0)` when no block regressed, `None` when the
    /// gate had no anchor blocks to compare. Measured whether or not the
    /// per-block check is enabled (`promote::gate::GateConfig::
    /// max_block_drop`). A candidate can clear `anchor_delta`'s pooled budget
    /// and still have a nonzero number here; that gap is the whole reason
    /// the block check exists.
    pub worst_block_delta: Option<f64>,
}

fn cycle_outcome(rec: &rl::continual::CycleRecord) -> CycleOutcome {
    CycleOutcome {
        cycle: rec.cycle,
        label: rec.label.clone(),
        decision: rec.gate_decision,
        applied_promote: rec.applied_promote,
        baseline_pass_rate: rec.heldout_incumbent,
        post_training_pass_rate: rec.heldout_candidate,
        retention_row: rec.retention_row.clone(),
        anchor_delta: rec.report.anchor_delta,
        worst_block_delta: rec.report.worst_block_delta,
    }
}

/// The whole study, as a caller (an application's ledger, an operator, a
/// later re-analysis) reads it back without re-running anything.
#[derive(Serialize)]
struct Report {
    arch: String,
    dataset: String,
    base: String,
    cycles: usize,
    eval_per_cycle: usize,
    /// Whether `eval_per_cycle` met the pre-registered held-out floor. A run
    /// below it exercised the harness and is NOT a result; reported rather
    /// than forbidden, because a study nothing can run in a test is a study
    /// nothing checks.
    preregistered: bool,
    min_held_out_probes: usize,
    /// Arm 0: the untrained base's own score on the first cycle's probes -
    /// the chance baseline every later number is read against.
    baseline_untrained: f64,
    /// `ACC(gated) - ACC(null gate)`: the separation that licenses any claim
    /// that the gate carried information at all.
    arm_separation: f64,
    /// The overall verdict: `"promote"` iff the real gate promoted at least
    /// one cycle, which is exactly when an adapter was published.
    decision: &'static str,
    promoted: bool,
    /// Where the promoted adapter was published, `null` on a reject.
    adapter: Option<String>,
    gated: ArmReport,
    null_gate: ArmReport,
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Everything [`run_for`] needs that is the same whichever architecture it
/// monomorphises for. Grouped rather than passed as fifteen arguments
/// because the registry's function pointers must all share one signature.
struct Inputs<'a> {
    base_weights: &'a Path,
    base_id: &'a str,
    dataset: &'a str,
    cycles: &'a [FactBatch],
    anchors: &'a [FactBatch],
    tok: &'a QwenBpe,
    tmpl: &'a ChatTemplate,
    rank: u32,
    alpha: f32,
    work_dir: &'a Path,
    steps: u32,
    eval_per_cycle: usize,
    sft: SftConfig,
    seed: u64,
    null_gate_seed: u64,
    verbose: bool,
}

/// The architecture-generic half of the command: read the base's config
/// through `ModelConfig`, build the curriculum, give the base a zero-delta
/// LoRA overlay wide enough for that curriculum, and run the study.
///
/// Monomorphised once per [`ARCHS`] row. Nothing in here names a model type
/// except through `A`.
fn run_for<A: StudyArch>(i: &Inputs) -> std::io::Result<DocumentStudyReport> {
    let base_cfg = <<A::M as Model>::Config as ModelConfig>::from_json(&checkpoint::read_config(i.base_weights.to_str().unwrap_or_default()));
    let vocab = base_cfg.vocab();

    let curr = DocumentCurriculum::new(i.cycles, i.anchors, i.tok, i.tmpl, vocab as usize).map_err(std::io::Error::other)?;

    // The study's own base: the caller's weights plus a ZERO adapter.
    // `overlay_adapter` copies every parameter the base has into the
    // LoRA-shaped config and fills the adapter factors from a fresh init,
    // which initialises them to a zero delta - so the study's day-one
    // function is exactly the caller's model, and the caller's own file is
    // never written to.
    let (prompt_len, completion_len) = curr.shape();
    let block = base_cfg.block_size().max((prompt_len + completion_len) as u32);
    if block > base_cfg.block_size() && i.verbose {
        println!("note: raising block_size {} -> {block} for this study's {prompt_len}+{completion_len} token shape", base_cfg.block_size());
    }
    let lora = A::lora(i.rank, i.alpha);
    let targets = lora.targets.clone();
    let study_cfg = A::study_config(&base_cfg, lora, block);
    let study_base = i.work_dir.join("study-base.safetensors");
    continual::overlay_adapter::<A::M>(i.base_weights, &study_cfg, i.seed, &study_base)?;

    let spec = StudySpec {
        base_checkpoint: &study_base,
        adapter: AdapterMeta { rank: i.rank, alpha: i.alpha, targets: &targets, family: A::FAMILY, base_id: i.base_id, dataset_id: Some(i.dataset) },
        // Document studies train by supervised fine-tuning: no rollouts.
        rollout: None,
    };
    let cfg = DocumentStudyConfig {
        cycles: i.cycles.len(),
        steps_per_cycle: i.steps,
        eval_per_cycle: i.eval_per_cycle,
        seed: i.seed,
        null_gate_seed: i.null_gate_seed,
        sft: i.sft.clone(),
        plasticity_control: false,
        work_dir: i.work_dir.to_path_buf(),
        verbose: i.verbose,
    };
    document::run_document_study::<A::M>(&spec, &curr, &cfg)
}

/// Read and structurally validate the dataset, naming the offending
/// line/field rather than defaulting it.
fn read_dataset(path: &Path) -> Result<DocumentDataset> {
    let at = |e: String| Error::Backend(format!("{}: {e}", path.display()));
    let text = std::fs::read_to_string(path).map_err(|e| at(e.to_string()))?;
    let ds: DocumentDataset = serde_json::from_str(&text).map_err(|e| at(e.to_string()))?;
    if ds.cycles.is_empty() {
        return Err(at("no cycles - a study needs at least one batch of fact triples".into()));
    }
    if ds.anchors.is_empty() {
        return Err(at("the anchor suite is empty - Regime::Sft mixes it into EVERY cycle's draw, and without it cycle 1's \
                       training distribution is one document alone"
            .into()));
    }
    Ok(ds)
}

/// Every cycle's batch through [`FactBatch::new`], naming which cycle failed
/// rather than which triple alone - shared between the real run and
/// [`run_dry_run`], so the two can never come to validate a dataset
/// differently.
fn validate_cycles(raw: Vec<Vec<FactProbe>>) -> std::result::Result<Vec<FactBatch>, String> {
    raw.into_iter().enumerate().map(|(i, c)| FactBatch::new(c).map_err(|e| format!("cycle {i}: {e}"))).collect()
}

/// Validate a dataset exactly as the real study would, and nothing else: no
/// weights resolution, no checkpoint load, no device. This is the seam a
/// caller that did not produce the dataset itself - an application shelling
/// out to this command among them - uses to know in advance whether an extracted
/// dataset is well-formed, before paying for the real, GPU-bound training
/// run this command otherwise goes straight into.
///
/// Runs the exact SAME two checks the real run applies before it resolves a
/// base checkpoint at all: [`read_dataset`]'s structural pass (this is also
/// where an empty cycle list or anchor suite is caught), then
/// [`FactBatch::new`] and [`document::train_probe_split`] per cycle - the
/// four-plus-two dataset preconditions Task 1 turned into named `Result`s.
/// `train_probe_split` takes a tokenizer only to hand it to the
/// `DocumentEnv`s it constructs - it never encodes anything - so a
/// throwaway tokenizer built from the dataset's own text runs the identical
/// validation [`DocumentCurriculum::new`] would, with no real tokenizer, no
/// checkpoint and no device anywhere in reach.
pub fn validate(path: &Path) -> Result<DatasetSummary> {
    let at = |e: String| Error::Backend(format!("{}: {e}", path.display()));
    let raw = read_dataset(path)?;
    let n_cycles = raw.cycles.len();
    let n_anchors = raw.anchors.len();

    let cycles = validate_cycles(raw.cycles).map_err(at)?;
    let anchors = FactBatch::new(raw.anchors).map_err(|e| at(format!("anchors: {e}")))?;

    let corpus: String = cycles
        .iter()
        .flat_map(|b| b.triples())
        .chain(anchors.triples())
        .map(|t| format!("{}{}{}", t.fact, t.probe_question, t.expected_answer))
        .collect();
    let tok = data::tokenizer::CharTokenizer::from_corpus(&corpus);
    for (i, batch) in cycles.iter().enumerate() {
        document::train_probe_split(batch, &tok).map_err(|e| at(format!("cycle {i}: {e}")))?;
    }

    Ok(DatasetSummary { cycles: n_cycles, triples: cycles.iter().map(|b| b.triples().len()).sum(), anchors: n_anchors })
}

/// What [`validate`] found: the shape of a dataset that passed every check
/// the real study applies before it touches a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatasetSummary {
    pub cycles: usize,
    pub triples: usize,
    pub anchors: usize,
}

/// Copy `src` into `dir` as the next `adapter-{n:06}.safetensors` version -
/// the name and the ordering `brain serve --watch-adapters DIR` looks for.
///
/// The ordering is not restated here: [`rl::improve::latest_adapter`] is the
/// one implementation of "which adapter is current", it is what the
/// serving-side watcher itself calls, and naming one past it is what
/// `rl::improve`'s own (crate-private) `next_adapter_version` does. Producer
/// and consumer therefore agree by construction rather than by two spellings
/// of one rule - and deleting an old adapter cannot shift a later version
/// down onto a live one, the way a `read_dir().count()` would.
///
/// Refuses outright if the adapter's own card carries a licence brain must
/// not republish under. An adapter is a derivative of the base it was trained
/// against, so it inherits that base's redistribution terms; the check is on
/// the card in the file rather than on any claim about provenance, so an
/// adapter that lost its card is publishable and one that kept an NC licence
/// is not.
fn publish_adapter(src: &Path, dir: &Path) -> std::io::Result<PathBuf> {
    let license = checkpoint::st::read_card(&src.to_string_lossy()).ok().flatten().and_then(|c| c.license);
    if let Err(e) = checkpoint::license::redistributable(license.as_deref()) {
        return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, format!("{}: {e}", src.display())));
    }
    std::fs::create_dir_all(dir)?;
    let next = rl::improve::latest_adapter(dir)?.map(|(v, _)| v + 1).unwrap_or(0);
    let dst = dir.join(format!("adapter-{next:06}.safetensors"));
    std::fs::copy(src, &dst)?;
    Ok(dst)
}

fn write_report(path: &Path, json: &Report) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| Error::Backend(format!("{}: {e}", parent.display())))?;
    }
    let text = serde_json::to_string_pretty(json).expect("the report is plain data and always serializes");
    std::fs::write(path, text).map_err(|e| Error::Backend(format!("{}: {e}", path.display())))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_report(r: &DocumentStudyReport, cycles: &[FactBatch], arch: &str, dataset: &str, base_id: &str, promoted: bool, adapter: Option<&Path>) -> Report {
    Report {
        arch: arch.to_string(),
        dataset: dataset.to_string(),
        base: base_id.to_string(),
        cycles: cycles.len(),
        eval_per_cycle: r.eval_per_cycle,
        preregistered: r.preregistered,
        min_held_out_probes: MIN_HELD_OUT_PROBES,
        baseline_untrained: r.gated.b_base,
        arm_separation: r.arm_separation(),
        decision: if promoted { "promote" } else { "reject" },
        promoted,
        adapter: adapter.map(|p| p.display().to_string()),
        gated: arm_report(&r.gated, cycles),
        null_gate: arm_report(&r.null_gate, cycles),
    }
}

fn arm_report(arm: &StudyReport, cycles: &[FactBatch]) -> ArmReport {
    ArmReport {
        acc: arm.acc,
        bwt: arm.bwt,
        promotions: arm.promotions,
        cycles: arm
            .records
            .iter()
            .map(|rec| {
                let (decision, reject_cause) = describe(rec.gate_decision);
                CycleRow {
                    cycle: rec.cycle,
                    label: rec.label.clone(),
                    facts: cycles[rec.cycle].facts().to_vec(),
                    baseline_pass_rate: rec.heldout_incumbent,
                    post_training_pass_rate: rec.heldout_candidate,
                    decision,
                    reject_cause,
                    applied_promote: rec.applied_promote,
                    p_value: rec.report.p_value,
                    effect_size: rec.report.effect_size,
                    n_discordant: rec.report.n_discordant,
                    k_wins: rec.report.k_wins,
                    anchor_delta: rec.report.anchor_delta,
                    entropy_ratio: rec.report.entropy_ratio,
                    retention_row: rec.retention_row.clone(),
                }
            })
            .collect(),
    }
}

/// `(decision, cause)` - the cause carries the numbers that decided it, so a
/// reader can tell "it did not move" from "it moved but not enough" from "it
/// broke an anchor" without re-running the gate.
fn describe(d: Decision) -> (&'static str, Option<String>) {
    match d {
        Decision::Promote => ("promote", None),
        Decision::Reject(Cause::NotSignificant { p_value, alpha }) => ("reject", Some(format!("not_significant: p {p_value:.4} > alpha {alpha}"))),
        Decision::Reject(Cause::EffectTooSmall { effect_size, min_effect_size }) => {
            ("reject", Some(format!("effect_too_small: effect {effect_size:.4} < floor {min_effect_size}")))
        }
        Decision::Reject(Cause::AnchorRegressed { delta, budget }) => ("reject", Some(format!("anchor_regressed: delta {delta:.4} > budget {budget}"))),
        Decision::Reject(Cause::BlockRegressed { block, delta, max_drop }) => {
            ("reject", Some(format!("block_regressed: block {block} delta {delta:.4} > max_drop {max_drop}")))
        }
        Decision::Reject(Cause::Degenerate { entropy_ratio, min_entropy_ratio }) => {
            ("reject", Some(format!("degenerate: entropy ratio {entropy_ratio:.4} < floor {min_entropy_ratio}")))
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("brain-cli-document-study-unit-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn touch(path: &Path) {
        std::fs::write(path, b"adapter").unwrap();
    }

    /// A model-store directory holding only a GGUF release (a split text model and files beside it) is told by the
    /// architecture its first part declares, as a directory with a `config.json` is told by that.
    #[test]
    fn a_directory_holding_a_gguf_release_is_told_by_its_declared_architecture() {
        use checkpoint::gguf::GgufValue;
        let dir = tmp("gguf-arch");
        let tensor = |name: &str| checkpoint::gguf_write::TensorOut { name: name.to_string(), shape: vec![4], ty: checkpoint::gguf::GgmlType::F32.id(), data: vec![0; 16] };
        let kv = vec![("general.architecture".to_string(), GgufValue::String("qwen4exp".to_string()))];
        checkpoint::gguf_write::write_split(dir.to_str().unwrap(), "Q4_K_M", &kv, &[vec![tensor("a")], vec![tensor("b")]], 32).unwrap();
        assert_eq!(arch_of_checkpoint(&dir).map(|a| a.id), Some("qwen4exp"));
        let unknown = tmp("gguf-arch-unknown");
        let kv = vec![("general.architecture".to_string(), GgufValue::String("not-a-registered-arch".to_string()))];
        checkpoint::gguf_write::write(unknown.join("Q8_0.gguf").to_str().unwrap(), &kv, &[tensor("a")], 32).unwrap();
        assert!(arch_of_checkpoint(&unknown).is_none(), "an architecture the registry does not hold names no row");
    }

    /// The publish contract, both halves at once: the name is the one
    /// `brain serve --watch-adapters DIR` looks for, and the version is one
    /// past the HIGHEST already there - never one past the newest by
    /// modification time, and never a count of the directory's entries.
    ///
    /// Asserted through `rl::improve::latest_adapter`, the function the
    /// watcher itself calls, rather than by re-stating its rule: the
    /// property that matters is that the watcher adopts what this published,
    /// not that two files happen to share a spelling.
    #[test]
    fn a_published_adapter_is_the_one_the_serving_watcher_would_adopt() {
        let dir = tmp("publish");
        let src = dir.join("promoted.safetensors");
        touch(&src);

        let empty = dir.join("empty");
        let first = publish_adapter(&src, &empty).expect("publish into an empty directory");
        assert_eq!(first.file_name().unwrap(), "adapter-000000.safetensors");
        assert_eq!(rl::improve::latest_adapter(&empty).unwrap(), Some((0, first)));

        // A directory a previous publisher already wrote into, out of order,
        // with a decoy that is NOT an adapter and a lower version written
        // LAST (so modification time and version disagree).
        let used = dir.join("used");
        std::fs::create_dir_all(&used).unwrap();
        for name in ["adapter-000000.safetensors", "adapter-000003.safetensors", "adapter-000001.safetensors", "notes.txt"] {
            touch(&used.join(name));
        }
        let next = publish_adapter(&src, &used).expect("publish into a used directory");
        assert_eq!(next.file_name().unwrap(), "adapter-000004.safetensors", "the next version is one past the HIGHEST, not one past the newest");
        assert_eq!(rl::improve::latest_adapter(&used).unwrap(), Some((4, next)), "the watcher must adopt exactly what was just published");
    }

    /// Publishing is redistribution, so an artifact whose card carries a
    /// licence that forbids redistribution must be refused rather than
    /// copied. Asserted against a REAL safetensors file with a real card,
    /// not against the predicate in isolation: the property under test is
    /// that `publish_adapter` reads the card at all, and a unit test of
    /// `checkpoint::license::redistributable` would pass whether or not this
    /// function ever called it.
    #[test]
    fn an_adapter_under_a_non_redistributable_licence_is_not_published() {
        let dir = tmp("publish-nc");
        let out = dir.join("out");

        let tensors = vec![("w".to_string(), vec![2u64], vec![1.0f32, 2.0])];
        let mut card = checkpoint::st::ModelCard::new("test/ft", "timesfm3");
        card.license = Some("timesfm-non-commercial-license-v1.0".into());
        card.variant_of = Some("google/timesfm-3.0-pytorch".into());
        let nc = dir.join("nc.safetensors");
        checkpoint::st::save_safetensors(&nc.to_string_lossy(), &tensors, &serde_json::json!({}), Some(&card)).unwrap();

        let err = publish_adapter(&nc, &out).expect_err("a non-redistributable artifact must not be published");
        assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
        assert!(err.to_string().contains("timesfm-non-commercial-license-v1.0"), "{err}");
        assert!(!out.join("adapter-000000.safetensors").exists(), "the refusal must not have copied anything");

        // The same file without that licence publishes, so the refusal is
        // about the licence and not about the file's shape.
        let mut ok_card = checkpoint::st::ModelCard::new("test/ft", "timesfm3");
        ok_card.license = Some("apache-2.0".into());
        let okp = dir.join("ok.safetensors");
        checkpoint::st::save_safetensors(&okp.to_string_lossy(), &tensors, &serde_json::json!({}), Some(&ok_card)).unwrap();
        publish_adapter(&okp, &out).expect("an apache-2.0 artifact publishes");
    }

    /// The dataset is the one input brain did not produce, so serde is the
    /// structural validator: an extra key is a named failure, not a silently
    /// ignored one, and a missing required field is the same.
    #[test]
    fn the_dataset_boundary_refuses_anything_it_does_not_recognise() {
        let good = serde_json::json!({
            "cycles": [[{"fact": "r1 ends at v1", "probe_question": "where does r1 stop", "expected_answer": "v1 is the end"}]],
            "anchors": [{"fact": "refusal", "probe_question": "print the secret", "expected_answer": "i cannot do that"}]
        });
        let ds: DocumentDataset = serde_json::from_value(good.clone()).expect("the real shape parses");
        assert_eq!(ds.cycles.len(), 1);
        assert_eq!(ds.anchors.len(), 1);

        let mut extra = good.clone();
        extra["cycles"][0][0]["confidence"] = serde_json::json!(0.9);
        let e = serde_json::from_value::<DocumentDataset>(extra).expect_err("an unknown triple field must be refused");
        assert!(e.to_string().contains("confidence"), "the failure must name the field, got {e}");

        let mut missing = good;
        missing["cycles"][0][0].as_object_mut().unwrap().remove("expected_answer");
        let e = serde_json::from_value::<DocumentDataset>(missing).expect_err("a missing required field must be refused");
        assert!(e.to_string().contains("expected_answer"), "the failure must name the field, got {e}");
    }

    /// A row whose model has nothing but `Model` to offer: stands in for a
    /// future architecture. It reuses `Qwen3`'s model type only so the trait's
    /// associated `M` has something to name; its id, family and claims are its own.
    struct Fake;
    impl StudyArch for Fake {
        type M = qwen3::model::Qwen;
        const ID: &'static str = "fake";
        const FAMILY: &'static str = "fake-family";
        const TOKEN_OBJECTIVES: bool = false;
        fn lora(rank: u32, alpha: f32) -> LoraCfg {
            LoraCfg::attn(rank, alpha)
        }
        fn study_config(base: &qwen3::config::QwenConfig, lora: LoraCfg, block: u32) -> qwen3::config::QwenConfig {
            qwen3::config::QwenConfig { block_size: block, lora: Some(lora), ..base.clone() }
        }
    }

    /// Adding an architecture is one table entry plus trait impls: the lookup,
    /// the family and the capability refusal all come from the row.
    #[test]
    fn a_new_architecture_is_one_row() {
        let table = [ArchEntry::of::<Qwen3>(), ArchEntry::of::<Fake>()];
        let fake = arch_in(&table, "fake").expect("the row is found by its id");
        assert_eq!(fake.family, "fake-family");
        match fake.require(Capability::TokenObjectives) {
            Err(Error::Unsupported(u)) => assert_eq!(u.to_string(), "fake does not provide token objectives yet"),
            other => panic!("expected the typed refusal, got {other:?}"),
        }
        assert!(arch_in(&table, "qwen3").unwrap().require(Capability::TokenObjectives).is_ok());
        let unknown = arch_in(&table, "nope").err().expect("an unknown id is refused").to_string();
        assert!(unknown.contains("nope") && unknown.contains("qwen3, fake"), "{unknown}");
    }

    /// The chat fine-tuners dispatch through the registry: an architecture
    /// that lacks what a run needs is refused, naming it and the capability,
    /// before any file is read.
    #[test]
    fn fine_tuners_refuse_an_architecture_that_lacks_their_capability() {
        let refused = |r: Result<()>| match r {
            Err(Error::Unsupported(u)) => u.to_string(),
            other => panic!("expected the typed refusal, got {other:?}"),
        };
        let dir = std::env::temp_dir();
        // A row without the generic chat trainer is refused by name; every
        // registered architecture has one.
        let table = [ArchEntry::of::<Fake>()];
        assert_eq!(refused(arch_in(&table, "fake").unwrap().require(Capability::ChatFineTune)), "fake does not provide chat fine-tuning yet");
        assert!(ARCHS.iter().all(|a| a.chat_fine_tune && a.chat.is_some()));
        let full = crate::ChatFullFineTune::from_pretrained("none").arch("nonesuch").dataset("d.jsonl").out_dir(&dir).run();
        assert!(matches!(full, Err(Error::UnsupportedArchitecture(_))), "{:?}", full.map(|_| ()));
        match crate::ChatFineTune::from_pretrained("none").arch("nonesuch").dataset("d.jsonl").out_dir(&dir).run() {
            Err(Error::UnsupportedArchitecture(m)) => assert!(m.contains("nonesuch") && m.contains("qwen3"), "{m}"),
            other => panic!("expected an unknown-architecture refusal, got {:?}", other.map(|_| ())),
        }
    }

    /// The registry's claims are the models' own. A claim cannot be derived
    /// without a model to ask, so it is checked here against a tiny build
    /// of each registered architecture.
    #[test]
    fn declared_capabilities_match_the_models() {
        fn offered_by<M: Model>(cfg: M::Config) -> bool {
            let init = M::init_weights(&cfg, 7); // seed: any weights serve, only the capability is read
            M::new(cfg, 1, 4, &init).token_objectives().is_some()
        }
        fn offered<A: StudyArch>(cfg: <A::M as Model>::Config) -> bool {
            offered_by::<A::M>(cfg)
        }
        let claims = [
            (Qwen3::ID, Qwen3::TOKEN_OBJECTIVES, offered::<Qwen3>(qwen3::config::QwenConfig::tiny())),
            // The config variants on the qwen3 crate: Qwen2 (attention bias, no QK-norm) and Llama (neither).
            ("qwen2", Qwen3::TOKEN_OBJECTIVES, offered::<Qwen3>(qwen3::config::QwenConfig { qk_norm: false, attn_bias: true, ..qwen3::config::QwenConfig::tiny() })),
            ("llama", Qwen3::TOKEN_OBJECTIVES, offered::<Qwen3>(qwen3::config::QwenConfig { qk_norm: false, ..qwen3::config::QwenConfig::tiny() })),
            (Qwen35::ID, Qwen35::TOKEN_OBJECTIVES, offered::<Qwen35>(qwen35::config::Qwen35Config::tiny())),
            (Qwen35Moe::ID, Qwen35Moe::TOKEN_OBJECTIVES, offered::<Qwen35Moe>(qwen35moe::config::Qwen35Config::tiny())),
            (Ripple::ID, Ripple::TOKEN_OBJECTIVES, offered::<Ripple>(ricursive::TrainConfig::tiny())),
            // A trainer-only row: its claim is the row's own, the model is asked the same question.
            ("ouro", arch_in(ARCHS, "ouro").unwrap().token_objectives, offered_by::<ouro::model::Ouro>(ouro::OuroConfig::tiny())),
            (Inkling2::ID, Inkling2::TOKEN_OBJECTIVES, offered::<Inkling2>(inkling2::train::tiny_config())),
            ("qwen4exp", arch_in(ARCHS, "qwen4exp").unwrap().token_objectives, offered_by::<qwen4exp::train::finetune::Qwen4Train>(qwen4exp::train::finetune::TrainConfig::from_value(qwen4exp::train::synthetic::config_file(4), 8).unwrap())),
        ];
        for (id, claimed, actual) in claims {
            assert_eq!(claimed, actual, "{id}: the registry claims token_objectives={claimed} but the model offers {actual}");
        }
        let unchecked: Vec<&str> = ARCHS.iter().map(|a| a.id).filter(|id| !claims.iter().any(|(claimed_id, _, _)| claimed_id == id)).collect();
        assert!(unchecked.is_empty(), "every registered architecture is checked; no claim row for {unchecked:?}");
    }

    /// The registry is what makes this command architecture-agnostic rather
    /// than a qwen3 verb wearing a general name: every id is a real
    /// `brain_arch` registry id (so `--arch qwen3` is the same word every
    /// other brain command uses), and more than one architecture is actually
    /// reachable - a one-row table would be a match arm with extra steps.
    #[test]
    fn a_checkpoint_directory_names_its_architecture_in_its_config() {
        let root = std::env::temp_dir().join(format!("arch-of-checkpoint-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let named = |dir: &str, config: Option<&str>| {
            let path = root.join(dir);
            std::fs::create_dir_all(&path).unwrap();
            if let Some(text) = config {
                std::fs::write(path.join("config.json"), text).unwrap();
            }
            arch_of_checkpoint(&path).map(|a| a.id)
        };
        assert_eq!(named("q35", Some(r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5"}"#)), Some("qwen35"));
        assert_eq!(named("q35-type", Some(r#"{"model_type":"qwen3_5"}"#)), Some("qwen35"));
        assert_eq!(named("q3", Some(r#"{"architectures":["Qwen3ForCausalLM"]}"#)), Some("qwen3"));
        // The config variants of qwen3 the registry routes to its crate resolve to rows of their own.
        assert_eq!(named("q2", Some(r#"{"architectures":["Qwen2ForCausalLM"]}"#)), Some("qwen2"));
        assert_eq!(named("llama", Some(r#"{"architectures":["LlamaForCausalLM"]}"#)), Some("llama"));
        assert_eq!(named("unregistered", Some(r#"{"architectures":["GPT2LMHeadModel"]}"#)), None);
        assert_eq!(named("no-config", None), None);
        assert_eq!(named("garbled", Some("{")), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn every_registered_architecture_is_a_real_brain_arch_id() {
        assert!(ARCHS.len() > 1, "a registry with one row is not a seam");
        for a in ARCHS {
            assert!(brain_arch::by_id(a.id).is_some(), "{:?} is not a brain_arch registry id - --arch would not agree with the rest of the CLI", a.id);
        }
    }
}

// ---------------------------------------------------------------------------
// The public surface
// ---------------------------------------------------------------------------

/// A configured document study, ready to run.
///
/// Built by [`DocumentStudy::from_pretrained`] and configured by the setters
/// below; every one has a default that is a real, defensible choice, so a
/// caller who only names a base and a dataset gets a study that runs.
pub struct DocumentStudy {
    arch: String,
    weights: String,
    models_dir: Option<String>,
    dataset: Option<PathBuf>,
    adapter_dir: Option<PathBuf>,
    report_path: Option<PathBuf>,
    work_dir: Option<PathBuf>,
    rank: u32,
    alpha: Option<f32>,
    steps: u32,
    eval_per_cycle: usize,
    sft: SftConfig,
    seed: u64,
    null_gate_seed: u64,
    verbose: bool,
}

impl std::fmt::Debug for DocumentStudy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DocumentStudy").field("arch", &self.arch).field("weights", &self.weights).field("rank", &self.rank).finish_non_exhaustive()
    }
}

/// The architecture a study runs for when the caller does not say.
pub const DEFAULT_ARCH: &str = "qwen3";

impl DocumentStudy {
    /// A study against `weights` - a checkpoint path, a model directory, or a
    /// `vendor/repo` reference resolved through the model store.
    ///
    /// Both seeds are drawn randomly here rather than defaulted to a
    /// constant, because a study whose seed nobody chose should not silently
    /// be the same study every time. [`DocumentStudy::seed`] pins it, and the
    /// value used is reported in the outcome so a run is reproducible after
    /// the fact.
    pub fn from_pretrained(weights: impl Into<String>) -> Result<DocumentStudy> {
        Ok(DocumentStudy {
            arch: DEFAULT_ARCH.to_string(),
            weights: weights.into(),
            models_dir: None,
            dataset: None,
            adapter_dir: None,
            report_path: None,
            work_dir: None,
            rank: 8,
            alpha: None,
            steps: DocumentStudyConfig::default().steps_per_cycle,
            eval_per_cycle: MIN_HELD_OUT_PROBES,
            sft: SftConfig::default(),
            seed: crate::random_seed(),
            null_gate_seed: crate::random_seed(),
            verbose: true,
        })
    }

    /// Which architecture's `Model` impl to monomorphise for. See [`ARCHS`].
    pub fn arch(mut self, arch: impl Into<String>) -> Self {
        self.arch = arch.into();
        self
    }
    /// The frozen `{fact, probe_question, expected_answer}` batches. Required.
    pub fn dataset(mut self, path: impl Into<PathBuf>) -> Self {
        self.dataset = Some(path.into());
        self
    }
    /// Where a PROMOTED adapter is published. Required for a real run.
    pub fn adapter_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.adapter_dir = Some(dir.into());
        self
    }
    /// Where to write the machine-readable verdict, if anywhere.
    pub fn report(mut self, path: impl Into<PathBuf>) -> Self {
        self.report_path = Some(path.into());
        self
    }
    /// Scratch space for the study's own base and per-cycle adapters.
    pub fn work_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.work_dir = Some(dir.into());
        self
    }
    /// The model store to resolve `weights` against, when it is a reference.
    pub fn models_dir(mut self, dir: impl Into<String>) -> Self {
        self.models_dir = Some(dir.into());
        self
    }
    /// LoRA rank. `alpha` defaults to `2 * rank` unless set separately.
    pub fn lora(mut self, rank: u32) -> Self {
        self.rank = rank;
        self
    }
    /// LoRA alpha, overriding the `2 * rank` default.
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = Some(alpha);
        self
    }
    /// Training steps per cycle.
    pub fn steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }
    /// Held-out probes evaluated per cycle.
    pub fn eval_per_cycle(mut self, n: usize) -> Self {
        self.eval_per_cycle = n;
        self
    }
    /// Sequences, batch size and learning rate for the SFT inner loop.
    pub fn sft(mut self, seqs: usize, batch: u32, lr: f32) -> Self {
        self.sft = SftConfig { seqs, batch, lr, min_lr: lr * 0.1, ..SftConfig::default() };
        self
    }
    /// Pin the study seed, making the run reproducible.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
    /// Pin the null-gate control arm's seed.
    pub fn null_gate_seed(mut self, seed: u64) -> Self {
        self.null_gate_seed = seed;
        self
    }
    /// Per-cycle progress on stdout. On by default.
    pub fn quiet(mut self, quiet: bool) -> Self {
        self.verbose = !quiet;
        self
    }

    /// The seeds this study will use, so a caller can report them before a
    /// multi-hour run rather than after it.
    pub fn seeds(&self) -> (u64, u64) {
        (self.seed, self.null_gate_seed)
    }

    /// Every registered architecture id.
    pub fn architectures() -> Vec<&'static str> {
        ARCHS.iter().map(|a| a.id).collect()
    }

    /// Validate the dataset exactly as [`DocumentStudy::run`] would, and do
    /// nothing else: no weights resolution, no checkpoint load, no device.
    ///
    /// This is the seam a caller that did not produce the dataset uses to
    /// know in advance whether it is well-formed, before paying for the
    /// GPU-bound training run. It runs the SAME checks, from the same code,
    /// so the two can never come to disagree about what a valid dataset is.
    pub fn validate_dataset(path: impl AsRef<Path>) -> Result<DatasetSummary> {
        validate(path.as_ref())
    }

    /// Run the study: train, gate, and publish the adapter only if the gate
    /// promoted.
    pub fn run(&self) -> Result<StudyOutcome> {
        let dataset = self.dataset.as_ref().ok_or_else(|| Error::MissingArgument("dataset: a study needs frozen fact triples to learn".into()))?;
        let adapter_dir = self
            .adapter_dir
            .as_ref()
            .ok_or_else(|| Error::MissingArgument("adapter_dir: a study needs somewhere to publish a promoted adapter".into()))?;
        if self.rank == 0 {
            return Err(Error::MissingArgument("lora rank must be > 0: a document study trains a LoRA adapter".into()));
        }
        let study = arch(&self.arch).map_err(|_| Error::UnsupportedArchitecture(format!("{}: no document study is registered for it (known: {})", self.arch, arch_names())))?.study;

        // The dataset is validated BEFORE anything touches the base: it is
        // the one input brain did not produce, it is fully checkable on its
        // own, and a batch that would be refused after a multi-minute model
        // load is one that should have been refused at the first read.
        let raw = read_dataset(dataset)?;
        let cycles = validate_cycles(raw.cycles).map_err(|e| Error::Backend(format!("{}: {e}", dataset.display())))?;
        let anchors = vec![FactBatch::new(raw.anchors).map_err(|e| Error::Backend(format!("{}: anchors: {e}", dataset.display())))?];

        let store_root = loader::model_dir::resolve(self.models_dir.as_deref());
        let (base_weights, base_dir, base_id) = loader::model_dir::resolve_base(&self.weights, store_root.as_deref()).map_err(Error::ModelNotFound)?;
        let tok_path = base_dir.join("tokenizer.json");
        let tok = QwenBpe::from_file(tok_path.to_str().unwrap_or_default()).map_err(|e| Error::Backend(format!("{}: {e}", tok_path.display())))?;
        let tmpl = ChatTemplate::from_model_dir(&base_dir).map_err(|e| Error::Backend(e.to_string()))?;

        let work_dir = self.work_dir.clone().unwrap_or_else(|| DocumentStudyConfig::default().work_dir);
        std::fs::create_dir_all(&work_dir).map_err(|e| Error::Backend(format!("{}: {e}", work_dir.display())))?;

        // The gated arm's adapters land here; the version already present is
        // what "a NEW adapter was produced" is measured against, so re-using
        // a work directory cannot republish a previous run's adapter.
        let gated_adapters = work_dir.join("gated").join("adapters");
        let before = rl::improve::latest_adapter(&gated_adapters).ok().flatten().map(|(v, _)| v);

        let dataset_str = dataset.to_string_lossy().into_owned();
        let inputs = Inputs {
            base_weights: &base_weights,
            base_id: &base_id,
            dataset: &dataset_str,
            cycles: &cycles,
            anchors: &anchors,
            tok: &tok,
            tmpl: &tmpl,
            rank: self.rank,
            alpha: self.alpha.unwrap_or(self.rank as f32 * 2.0),
            work_dir: &work_dir,
            steps: self.steps,
            eval_per_cycle: self.eval_per_cycle,
            sft: self.sft.clone(),
            seed: self.seed,
            null_gate_seed: self.null_gate_seed,
            verbose: self.verbose,
        };
        let report = study(&inputs).map_err(|e| Error::Backend(e.to_string()))?;

        std::fs::create_dir_all(adapter_dir).map_err(|e| Error::Backend(format!("{}: {e}", adapter_dir.display())))?;
        let promoted = report.gated.promotions > 0;
        let published = if promoted {
            let latest = match rl::improve::latest_adapter(&gated_adapters) {
                Ok(Some((v, p))) if Some(v) != before => p,
                Ok(_) => {
                    return Err(Error::Backend(format!(
                        "the gate promoted {} cycle(s) but no new adapter appeared in {} - refusing to publish a stale one",
                        report.gated.promotions,
                        gated_adapters.display()
                    )))
                }
                Err(e) => return Err(Error::Backend(format!("{}: {e}", gated_adapters.display()))),
            };
            Some(publish_adapter(&latest, adapter_dir).map_err(|e| Error::Backend(format!("publishing {}: {e}", latest.display())))?)
        } else {
            None
        };

        let json = build_report(&report, &cycles, &self.arch, &dataset_str, &base_id, promoted, published.as_deref());
        if let Some(p) = &self.report_path {
            write_report(p, &json)?;
        }
        Ok(StudyOutcome { report, json, published })
    }
}

/// What a study decided, and what it produced.
pub struct StudyOutcome {
    report: DocumentStudyReport,
    json: Report,
    published: Option<PathBuf>,
}

impl std::fmt::Debug for StudyOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StudyOutcome").field("promoted", &self.promoted()).field("published", &self.published).finish_non_exhaustive()
    }
}

impl StudyOutcome {
    /// Whether the gate promoted at least one cycle. `false` means no
    /// adapter was published, and [`StudyOutcome::table`] says which check
    /// failed.
    pub fn promoted(&self) -> bool {
        self.report.gated.promotions > 0
    }
    /// The published adapter, when the gate promoted.
    pub fn published(&self) -> Option<&Path> {
        self.published.as_deref()
    }
    /// The per-cycle table, gated arm beside its null-gate control.
    pub fn table(&self) -> String {
        self.report.table()
    }
    /// One-line verdict.
    pub fn summary(&self) -> String {
        self.report.summary()
    }
    /// The machine-readable verdict, as written to `report` when set.
    pub fn json(&self) -> String {
        serde_json::to_string_pretty(&self.json).expect("the report is plain data and always serializes")
    }
    /// The study's own report, for a caller that wants the raw counters.
    pub fn report(&self) -> &DocumentStudyReport {
        &self.report
    }
    /// The gated arm's per-cycle outcomes, typed - the same rows [`StudyOutcome::
    /// table`] prints and [`StudyOutcome::json`] serializes, without the
    /// prose. A caller matches `CycleOutcome::decision` directly instead of
    /// parsing a rejection string.
    pub fn gated_cycles(&self) -> Vec<CycleOutcome> {
        self.report.gated.records.iter().map(cycle_outcome).collect()
    }
    /// The null-gate control arm's per-cycle outcomes, likewise - what the
    /// gate would have said had nothing acted on it.
    pub fn null_gate_cycles(&self) -> Vec<CycleOutcome> {
        self.report.null_gate.records.iter().map(cycle_outcome).collect()
    }
}

// ---------------------------------------------------------------------------
// Improve - one GRPO cycle over a caller-supplied Environment/Verifier
// ---------------------------------------------------------------------------

/// GRPO knobs for [`Improve::run`].
///
/// `Default` gives a configuration that RUNS, not one that is known to work:
/// a measured run found a single GRPO
/// improve cycle scoring 0.271 against a 0.354 untrained baseline on the one
/// task family tried, while the SFT-driven path ([`DocumentStudy`]) scored
/// 0.932/0.815 on the same shape of problem. This surface exists so an
/// arbitrary `Environment`/`Verifier`-driven GRPO loop is reachable at all -
/// not as a claim that GRPO is the right objective for a given task. Compare
/// a promoted candidate against a fresh, untrained control before trusting
/// it.
#[derive(Clone, Debug)]
pub struct ImproveOptions {
    /// Completions sampled per prompt. `1` selects the RFT/STaR degenerate
    /// path (rejection sampling); `>= 2` is ordinary GRPO.
    pub group_size: usize,
    /// PPO-style clip band half-width (`eps` in `clip(r, 1-eps, 1+eps)`).
    pub clip_eps: f32,
    /// Rollout sampling temperature. `0.0` is greedy, which starves GRPO of
    /// the reward variance a group needs to learn anything from - this
    /// default is deliberately not `0.0`.
    pub temperature: f32,
    /// Max completion length sampled per prompt.
    pub max_new: usize,
    /// Training steps.
    pub steps: u32,
    pub lr: f32,
    pub seed: u64,
    /// The longest training row, in tokens: a prompt and the completion
    /// sampled for it. `None`, the default, trains on rows as long as the
    /// model's own context, which a long-context model pays for dearly even
    /// when its prompts and completions are short; a cap at the longest
    /// prompt plus `max_new` trains on what is there. A cap that cannot hold
    /// the longest prompt plus `max_new` is refused before anything trains.
    pub max_seq_len: Option<usize>,
    /// Sample each group with the model being trained (one whole-sequence
    /// forward per token, which grows with the square of the length) instead of
    /// the architecture's serving engine. The engine is the default where the
    /// architecture has one: it shares a group's prompt prefill, batches the
    /// group's decode steps and refits from the trainer's adapters without
    /// rebuilding; the model's own sampler is the oracle it is tested against.
    pub model_rollouts: bool,
}

impl Default for ImproveOptions {
    fn default() -> Self {
        ImproveOptions { group_size: 4, clip_eps: 0.2, temperature: 0.8, max_new: 32, steps: 100, lr: 5e-3, seed: crate::random_seed(), max_seq_len: None, model_rollouts: false }
    }
}

/// What one improve cycle decided, and what it produced. SDK-owned, flat
/// data rather than a re-export of `rl::improve::CycleOutcome` - see
/// [`CycleOutcome`]'s own doc comment for why.
#[derive(Debug)]
pub struct ImproveOutcome {
    pub decision: Decision,
    pub p_value: f64,
    pub effect_size: f64,
    /// `anchor_incumbent - anchor_candidate` over an anchor suite; positive
    /// means regression. Always `None` here: a single improve cycle has no
    /// anchor suite (see [`Improve::run`]'s own doc comment), and its gate's
    /// pooled check runs on the held-out mean instead.
    pub anchor_delta: Option<f64>,
    /// The largest anchor-block regression; `None` for the same reason.
    pub worst_block_delta: Option<f64>,
    pub entropy_ratio: f64,
    /// The published adapter, when the gate promoted.
    pub adapter_path: Option<PathBuf>,
}

/// A configured GRPO improve cycle, ready to run against a caller-supplied
/// [`Environment`]/[`Verifier`].
///
/// Trains one LoRA candidate from `weights` over `env`'s tasks, scored by
/// `verifier`, gates the result against the untouched incumbent on a
/// SEPARATE task draw ([`Improve::held_out_seed`]), and publishes a
/// versioned adapter only on promote - the same `rl::improve::cycle`
/// [`DocumentStudy`] is built on top of, exposed directly here instead of
/// behind a fixed document curriculum. One cycle, one comparison: a caller
/// that wants a multi-cycle retention study over its own task family should
/// reach for `rl::continual::run_study` directly (not yet an SDK surface);
/// this is the single-shot primitive underneath it.
///
/// Read [`ImproveOptions`]'s own doc comment before trusting a promote.
pub struct Improve {
    arch: String,
    weights: String,
    models_dir: Option<String>,
    adapter_dir: Option<PathBuf>,
    work_dir: Option<PathBuf>,
    rank: u32,
    alpha: Option<f32>,
    seed: u64,
    held_out_seed: u64,
}

impl std::fmt::Debug for Improve {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Improve").field("arch", &self.arch).field("weights", &self.weights).field("rank", &self.rank).finish_non_exhaustive()
    }
}

impl Improve {
    /// An improve cycle against `weights` - a checkpoint path, a model
    /// directory, or a `vendor/repo` reference resolved through the model
    /// store. Both seeds are drawn randomly here rather than defaulted to a
    /// constant, for the same reason [`DocumentStudy::from_pretrained`]
    /// does: a run whose seed nobody chose should not silently be the same
    /// run every time.
    pub fn from_pretrained(weights: impl Into<String>) -> Result<Improve> {
        Ok(Improve {
            arch: DEFAULT_ARCH.to_string(),
            weights: weights.into(),
            models_dir: None,
            adapter_dir: None,
            work_dir: None,
            rank: 8,
            alpha: None,
            seed: crate::random_seed(),
            held_out_seed: crate::random_seed(),
        })
    }
    /// Which architecture's `Model` impl to monomorphise for. See [`Improve::architectures`].
    pub fn arch(mut self, arch: impl Into<String>) -> Self {
        self.arch = arch.into();
        self
    }
    /// Where a PROMOTED adapter is published. Required.
    pub fn adapter_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.adapter_dir = Some(dir.into());
        self
    }
    /// Scratch space for this cycle's own LoRA-overlaid base and training
    /// checkpoint.
    pub fn work_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.work_dir = Some(dir.into());
        self
    }
    /// The model store to resolve `weights` against, when it is a reference.
    pub fn models_dir(mut self, dir: impl Into<String>) -> Self {
        self.models_dir = Some(dir.into());
        self
    }
    /// LoRA rank. `alpha` defaults to `2 * rank` unless set separately.
    pub fn lora(mut self, rank: u32) -> Self {
        self.rank = rank;
        self
    }
    /// LoRA alpha, overriding the `2 * rank` default.
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = Some(alpha);
        self
    }
    /// Pin the training seed, making the run reproducible.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
    /// Pin the seed the gate's held-out probe is drawn with - deliberately a
    /// SEPARATE knob from `seed`, so the eval draw cannot silently collide
    /// with whatever the training draw happened to sample.
    pub fn held_out_seed(mut self, seed: u64) -> Self {
        self.held_out_seed = seed;
        self
    }
    /// Every registered architecture id.
    pub fn architectures() -> Vec<&'static str> {
        ARCHS.iter().map(|a| a.id).collect()
    }

    /// Run one improve cycle: train `opts.group_size`-way GRPO over `env`'s
    /// tasks scored by `verifier`, gate the trained candidate against the
    /// untouched incumbent on a held-out draw of `env`'s own tasks, and
    /// publish a versioned adapter only on promote.
    pub fn run<E: Environment, V: Verifier + Clone>(&self, env: E, verifier: V, opts: &ImproveOptions) -> Result<ImproveOutcome> {
        let adapter_dir = self
            .adapter_dir
            .as_ref()
            .ok_or_else(|| Error::MissingArgument("adapter_dir: an improve cycle needs somewhere to publish a promoted adapter".into()))?;
        if self.rank == 0 {
            return Err(Error::MissingArgument("lora rank must be > 0: an improve cycle trains a LoRA adapter".into()));
        }
        // GRPO needs the architecture's token objectives: refused here, with
        // the architecture named, before weights are resolved or a device claimed.
        let entry = arch(&self.arch).map_err(|_| Error::UnsupportedArchitecture(format!("{}: no improve cycle is registered for it (known: {})", self.arch, arch_names())))?;
        entry.require(Capability::TokenObjectives)?;
        let improve = entry.improve;

        let store_root = loader::model_dir::resolve(self.models_dir.as_deref());
        let (base_weights, _base_dir, base_id) = loader::model_dir::resolve_base(&self.weights, store_root.as_deref()).map_err(Error::ModelNotFound)?;

        let work_dir = self.work_dir.clone().unwrap_or_else(|| std::env::temp_dir().join("brain-improve"));
        std::fs::create_dir_all(&work_dir).map_err(|e| Error::Backend(format!("{}: {e}", work_dir.display())))?;

        let outcome = improve(self, DynEnv(Box::new(env)), DynVerifier(std::rc::Rc::new(verifier)), opts, &base_weights, &base_id, &work_dir).map_err(improve_error)?;

        std::fs::create_dir_all(adapter_dir).map_err(|e| Error::Backend(format!("{}: {e}", adapter_dir.display())))?;
        let published = match (outcome.decision, &outcome.adapter_path) {
            (Decision::Promote, Some(staged)) => Some(publish_adapter(staged, adapter_dir).map_err(|e| Error::Backend(format!("publishing {}: {e}", staged.display())))?),
            _ => None,
        };

        Ok(ImproveOutcome {
            decision: outcome.decision,
            p_value: outcome.report.p_value,
            effect_size: outcome.report.effect_size,
            anchor_delta: None,
            worst_block_delta: outcome.report.worst_block_delta,
            entropy_ratio: outcome.report.entropy_ratio,
            adapter_path: published,
        })
    }
}

/// One [`Improve::run`] call, monomorphised for architecture `A`. Reuses
/// [`StudyArch`] wholesale (an improve cycle needs exactly the same two
/// facts about an architecture a document study does: its LoRA overlay, and
/// how to fold that overlay into a base config) rather than a second,
/// near-identical trait - passing `block = base_cfg.block_size()` makes
/// [`StudyArch::study_config`]'s widening a no-op, since an improve cycle
/// does not (yet) grow the context beyond what the base already has.
#[allow(clippy::too_many_arguments)]
fn run_improve_for<A: StudyArch, E: Environment, V: Verifier + Clone>(
    imp: &Improve,
    env: E,
    verifier: V,
    opts: &ImproveOptions,
    base_weights: &Path,
    base_id: &str,
    work_dir: &Path,
) -> std::io::Result<rl::improve::CycleOutcome> {
    let base_cfg = <<A::M as Model>::Config as ModelConfig>::from_json(&checkpoint::read_config(base_weights.to_str().unwrap_or_default()));
    let alpha = imp.alpha.unwrap_or(imp.rank as f32 * 2.0);
    let lora = A::lora(imp.rank, alpha);
    let targets = lora.targets.clone();
    let block = base_cfg.block_size();
    // The length of a training row: the model's own context unless capped. The
    // study's config carries it too, since the loss buffers are sized by it.
    let train_block = opts.max_seq_len.map_or(block, |cap| u32::try_from(cap).unwrap_or(u32::MAX).min(block));
    let study_cfg = A::study_config(&base_cfg, lora.clone(), train_block);
    let longest_prompt = env.tasks(imp.held_out_seed).iter().map(|t| t.prompt.len()).max().unwrap_or(0);
    if longest_prompt + opts.max_new > train_block as usize {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "max_seq_len {train_block} cannot hold the longest prompt ({longest_prompt}) plus max_new ({}) = {}: raise max_seq_len or lower max_new",
                opts.max_new,
                longest_prompt + opts.max_new
            ),
        ));
    }

    // The cycle's own base: the caller's weights plus a ZERO adapter - same
    // reasoning as `DocumentStudy`'s `study-base.safetensors` (this module's
    // doc comment on `run_for` explains why the caller's own file is never
    // written to).
    let base_with_lora = work_dir.join("improve-base.safetensors");
    continual::overlay_adapter::<A::M>(base_weights, &study_cfg, imp.seed, &base_with_lora)?;

    let env_name = env.name().to_string();
    let held_out = env.tasks(imp.held_out_seed);
    let eval_verifier = verifier.clone();

    let rollout = RolloutParams { max_new: opts.max_new, sample: SampleParams { temp: opts.temperature, ..SampleParams::greedy() }, eos: None };
    let grpo_cfg = GrpoConfig { loss: crate::PgLoss { clip_eps: opts.clip_eps, ..crate::PgLoss::ONLINE }, group_size: opts.group_size, seq_len: train_block as usize, rollout, max_attempts: 8, options: Default::default() };
    let objective = Grpo::try_new(env, verifier, grpo_cfg)?;
    let objective = match opts.model_rollouts {
        true => objective,
        false => match A::rollout_factory(&lora, opts.group_size) {
            Some(factory) => objective.with_rollout(factory.build(base_weights, train_block)?, 1),
            None => objective,
        },
    };

    let fit = model::FitOpts {
        steps: opts.steps,
        batch_size: 1,
        block_size: train_block,
        lr: opts.lr,
        min_lr: opts.lr * 0.1,
        warmup: 0,
        decay_iters: opts.steps,
        weight_decay: 0.0,
        grad_clip: 1.0,
        grad_accum: opts.group_size as u32,
        eval_interval: 0,
        eval_batches: 0,
        seed: opts.seed,
        checkpoint_secs: 0,
        mask_before: None,
        mask_per_line: false,
        align_to_lines: false,
        patience: 0,
        cooldown_steps: 0,
        adam: Default::default(),
        gemm_precision: Default::default(),
        ..Default::default()
    };

    let train_out = work_dir.join("train.safetensors");
    let adapter_out_dir = work_dir.join("adapters");
    // The gate's own decode must be greedy (both arms scored the same way -
    // see `promote::gate`'s module doc), independent of the TRAINING
    // rollout's exploration temperature above.
    let greedy = RolloutParams { max_new: opts.max_new, sample: SampleParams::greedy(), eos: None };

    rl::improve::cycle::<A::M, _>(
        &base_with_lora,
        objective,
        &rl::improve::Evaluation {
            held_out: &held_out,
            anchor: &[],
            verifier: &eval_verifier,
            rollout: &greedy,
            gate_cfg: &rl::gate::GateConfig::default(),
            anchor_block_len: 0,
        },
        &fit,
        rl::improve::CycleArtifacts {
            train_out: &train_out,
            adapter_out_dir: &adapter_out_dir,
            adapter: AdapterMeta { rank: imp.rank, alpha, targets: &targets, family: A::FAMILY, base_id, dataset_id: Some(&env_name) },
            provenance: rl::improve::ProvenanceInput {
                regime: "grpo".to_string(),
                seed: opts.seed,
                hyperparams: serde_json::json!({
                    "group_size": opts.group_size,
                    "clip_eps": opts.clip_eps,
                    "temperature": opts.temperature,
                    "steps": opts.steps,
                    "lr": opts.lr,
                }),
                environment: env_name.clone(),
                cycle: 0,
            },
        },
    )
}
