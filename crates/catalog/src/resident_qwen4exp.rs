// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for serving new large sparse models from their released files on the GPUs
// you already own for its clients. If your team needs expertise in model serving and inference engineering then you
// can procure our services by sending an email to info@swedishembedded.com.

//! The residency adapter of Qwen4-35B-A3B (`qwen4exp`): the device forward's paged engine
//! (`qwen4exp::serve::Engine` under the generic `model::serve::Scheduler`, driven by `llmserve`) behind the residency
//! [`Executor`](residency::Executor).
//!
//! Two ways in, both found by the model-dir scan:
//!
//! - [`Qwen4Resident::from_hf_dir`]: a published safetensors directory (BF16 or FP8, or a reduced slice of one), read
//!   in place, its `tokenizer.json` beside it;
//! - [`Qwen4Resident::from_gguf`]: the official GGUF text model (any part of the split file), its tokenizer embedded.
//!
//! Every tensor reaches the card in the encoding it is stored in (`qwen4exp::device`), the N-gram table stays in the
//! file and is read a row at a time. The prompt is the release's own chat encoding (`qwen4exp::encoding`): the
//! reasoning-effort system turn, tool definitions, client text with control tokens switched off; the reply is read
//! as reasoning, content and `<function=...>` tool calls.
//!
//! # Adapters
//!
//! A LoRA adapter the model store holds for a release (`<repo>/adapters/<owner>/<name>/<tag>/`, where a served
//! `train` job's adapter is filed) is served as a model of its own under its card id ([`Qwen4Resident::with_adapter`]):
//! the release read through [`qwen4exp::train::Folded`], each adapted linear `W + scale B A` as the device load streams
//! it and held again at the tier the release stores it at. The adapted model takes the memory the release takes, and
//! no base tensor is decoded to f32 on the host. A request names the adapter by its model id; the base's id answers
//! with the release alone. The two are separate instances (the engine has no per-row adapter slots), so the planner
//! prices each at the full weights plus the adapter's factors on the host, and the residency manager decides which
//! are resident at once.
//!
//! # Over the cards
//!
//! A resident served on cards ([`Qwen4Resident::place_on`]) is a [`MultiDeviceResidentModel`]: its layers go over the
//! cards as `qwen4exp::placement` plans them (`model::shard::plan_fewest_devices`) from each layer's device bytes at
//! the tier it is held (the weights, and the state of every resident sequence and cached prompt in that layer: GDN,
//! QSA and PLE state lives on the card that owns the layer), with one forward call's activations kept free on every
//! card. One card is used when one card holds it, the card with the most room; otherwise the fewest that do, one
//! contiguous layer range each (`qwen4exp::device::Qwen4Device::new_sharded`). The scheduler reserves each card's own
//! share. A claim the cards cannot take now (another process took memory, or the other residents could not be
//! evicted far enough) re-plans against the bytes each card can give now ([`ResidentModel::replan`]); a plan that
//! fits nothing is refused with the planner's reason.
//!
//! [`Qwen4Provider`] is the same resident behind `brain qwen4exp generate`, planned over the cards' free bytes on the
//! first request (the host forward's engine on the CPU backend without a card) and kept for the next; [`Qwen4Spec`] is
//! how the store's artifacts become its `weights` and `tokenizer` roles.
//!
//! # Speculation
//!
//! Opt-in (`--speculative`): `mtp` drafts with the release's multi-token-prediction head (the `mtp.*` tensors of a
//! safetensors directory, or the MTP GGUF found beside the text file), held on the card of the last layer and charged
//! there with every sequence's head cache; `ngram` drafts by prompt lookup; `auto` decodes plainly (the trained head
//! accepts most proposals on chat text but its verify rounds have not paid for themselves in decode speed); `dflash` is
//! refused. `--draft-max` bounds the proposals a sequence verifies a step.
//!
//! Scope: `EngineOptions` (`brain serve --ctx`, `--max-batch`) sizes every instance; see `qwen4exp::serve` for what the
//! engine batches and caches.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use brain_modelstore::inventory::{ArtifactKind, ArtifactRecord};
use brain_modelstore::resolve::{classify_tokenizer_role, vendor_dir, ArchSpec, AssembleOutcome, AssembledVariant, Confidence};
use capability::{Action, ActionResult, ActionSpec, Assembly, Invocation, Manifest, ParamSpec, ParamType, Progress, Provider};
use data::qwen_chat::TemplateFlavor;
use data::qwen_tokenizer::QwenBpe;
use gpu_core::select::Dtype;
use llmserve::{generate_spec, ScheduledInstance, TextFrontend};
use model::serve::{NgramDrafter, SpeculativeMode};
use model::shard::{LayerBytes, Placement};
use qwen3::chat::{ParsedRequest, PromptSource};
use qwen4exp::encoding::{EncodeOptions, ReasoningEffort};
use qwen4exp::gguf::GgufSource;
use qwen4exp::import::{open_dir, ImportScope, Qwen4Source};
use qwen4exp::manifest::{Layout, Manifest as TensorManifest};
use qwen4exp::mtp::GgufMtpSource;
use qwen4exp::placement::StateShape;
use qwen4exp::serve::{Engine, EngineOptions};
use qwen4exp::train::Folded;
use qwen4exp::weights::Weights;
use qwen4exp::Qwen4Config;
use residency::multi::{MultiDeviceCost, MultiDeviceResidentModel};
use residency::{on_device, Device, Instance, InstanceKey, MemCost, ResidentModel, Tier};
use std::ffi::OsStr;

use crate::resident_qwen35::Qwen35Sizing;

/// The family name, and the label of its front end.
pub const FAMILY: &str = "qwen4exp";

/// Tokens the prompt-lookup drafter matches on (`--speculative ngram`).
const NGRAM_ORDER: usize = 3;

/// Where a resident's proposals come from (`--speculative`).
#[derive(Clone, Debug, PartialEq, Eq)]
enum Drafting {
    /// Plain decoding.
    Off,
    /// The release's MTP head: its tensors in the safetensors directory, or the MTP GGUF at this path.
    Head(Option<String>),
    /// Prompt lookup: no model.
    Ngram,
}

impl Drafting {
    /// The drafting `--speculative` asks for, for the release at `release`.
    fn resolve(mode: Option<SpeculativeMode>, release: &Release, cfg: &Qwen4Config, id: &str) -> Result<Drafting, String> {
        match mode {
            None | Some(SpeculativeMode::Off) => Ok(Drafting::Off),
            Some(SpeculativeMode::Auto) => {
                eprintln!("brain: {id}: --speculative auto decodes plainly: speculation is opt-in for this model (--speculative mtp or ngram)");
                Ok(Drafting::Off)
            }
            Some(SpeculativeMode::Ngram) => Ok(Drafting::Ngram),
            Some(SpeculativeMode::Dflash) => Err(format!("{id}: --speculative dflash: Qwen4 has no DFlash2 draft model; its drafter is the release's MTP head (--speculative mtp)")),
            Some(SpeculativeMode::Mtp) => match release {
                Release::Dir(dir) => {
                    open_dir(Path::new(dir), cfg, ImportScope { mtp: true, vision: false }).map_err(|e| format!("{id}: --speculative mtp: {dir} does not hold the MTP head: {e}"))?;
                    Ok(Drafting::Head(None))
                }
                Release::Gguf(path) => mtp_gguf_beside(path, cfg).map(|p| Drafting::Head(Some(p))).ok_or_else(|| format!("{id}: --speculative mtp: no MTP GGUF of this model beside {path}")),
            },
        }
    }
}

/// The MTP GGUF of the text model `cfg` in the directory of the text file at `path`: the first `.gguf` there that opens
/// as its head.
fn mtp_gguf_beside(path: &str, cfg: &Qwen4Config) -> Option<String> {
    let dir = Path::new(path).parent()?;
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension() == Some(OsStr::new("gguf"))).collect();
    files.sort();
    files.into_iter().map(|p| p.to_string_lossy().into_owned()).find(|p| GgufMtpSource::open(p, cfg).is_ok())
}

/// The catalog id of the in-process capability (`brain qwen4exp generate`).
pub const MODEL: &str = "brain/qwen4exp";

/// Where a release's weights are.
#[derive(Clone, Debug)]
enum Release {
    /// A safetensors directory (`config.json`, shards, `tokenizer.json`).
    Dir(String),
    /// The GGUF text model.
    Gguf(String),
}

/// A release opened for reading, either kind.
pub enum ReleaseWeights {
    Dir(Box<Qwen4Source>),
    Gguf(Box<GgufSource>),
    /// A release with a LoRA adapter folded into its linears as they are read ([`Qwen4Resident::with_adapter`]).
    Folded(Box<Folded<ReleaseWeights>>),
}

impl ReleaseWeights {
    fn inner(&self) -> &dyn Weights {
        match self {
            ReleaseWeights::Dir(w) => w.as_ref(),
            ReleaseWeights::Gguf(w) => w.as_ref(),
            ReleaseWeights::Folded(w) => w.as_ref(),
        }
    }
}

impl Weights for ReleaseWeights {
    fn numel(&self, name: &str) -> Result<u64, String> {
        self.inner().numel(name)
    }
    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
        self.inner().read(name, start, len)
    }
    fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
        self.inner().ple_rows(layer, rows)
    }
    fn stored(&self) -> Option<Box<dyn checkpoint::TensorSource + '_>> {
        self.inner().stored()
    }
    fn stored_tier(&self, name: &str) -> Result<Dtype, String> {
        self.inner().stored_tier(name)
    }
}

/// Qwen4 behind the scheduler (see this module's doc).
pub struct Qwen4Resident {
    id: String,
    release: Release,
    cfg: Qwen4Config,
    /// The tokenizer file of a directory release; a GGUF carries its own.
    tokenizer: Option<String>,
    opts: EngineOptions,
    drafting: Drafting,
    /// Where the layers go over the cards, and what that costs.
    cards: Cards,
    /// Device bytes of the weights at the tiers they are held at: what a demoted instance keeps mapped.
    weight_bytes: u64,
    /// The adapter folded into the release when this resident serves one ([`Qwen4Resident::with_adapter`]).
    adapter: Option<FoldedAdapter>,
}

/// A LoRA adapter file served folded into a release.
#[derive(Clone, Debug)]
struct FoldedAdapter {
    path: PathBuf,
    /// Host bytes its factors take while a load folds them: the file's size, the factors being stored as it holds them.
    bytes: u64,
}

impl Qwen4Resident {
    /// A published safetensors directory, served under `id`: refused by name when the directory is not the release its
    /// `config.json` describes or has no `tokenizer.json`.
    pub fn from_hf_dir(dir: &str, id: &str, sizing: Qwen35Sizing) -> Result<Qwen4Resident, String> {
        let path = Path::new(dir);
        let config = std::fs::read_to_string(path.join("config.json")).map_err(|e| format!("{FAMILY}: {dir}/config.json: {e}"))?;
        let cfg = Qwen4Config::from_json_checked(&config).map_err(|e| format!("{FAMILY}: {dir}: {e}"))?;
        let tokenizer = path.join("tokenizer.json");
        if !tokenizer.is_file() {
            return Err(format!("{FAMILY}: {dir} has no tokenizer.json"));
        }
        let release = Release::Dir(dir.to_string());
        let drafting = Drafting::resolve(sizing.speculative, &release, &cfg, id)?;
        let source = open_dir(path, &cfg, ImportScope { mtp: drafting == Drafting::Head(None), vision: false }).map_err(|e| format!("{FAMILY}: {dir}: {e}"))?;
        Qwen4Resident::sized(id, release, cfg, Some(tokenizer.to_string_lossy().into_owned()), options(sizing, &drafting), drafting, &source)
    }

    /// The official GGUF text model at `path` (any part of a split file), served under `id`: refused by name when the
    /// file is not a `qwen4exp` text model or carries no tokenizer.
    pub fn from_gguf(path: &str, id: &str, sizing: Qwen35Sizing) -> Result<Qwen4Resident, String> {
        let src = GgufSource::open(path).map_err(|e| format!("{FAMILY}: {path}: {e}"))?;
        let mg = checkpoint::gguf::MmapGguf::open(path).map_err(|e| format!("{FAMILY}: {path}: {e}"))?;
        if mg.tokenizer().is_none() {
            return Err(format!("{FAMILY}: {path} carries no embedded tokenizer (tokenizer.ggml.*)"));
        }
        let cfg = src.config().clone();
        let release = Release::Gguf(path.to_string());
        let drafting = Drafting::resolve(sizing.speculative, &release, &cfg, id)?;
        match &drafting {
            Drafting::Head(Some(mtp)) => {
                let head = GgufMtpSource::open(mtp, &cfg).map_err(|e| format!("{FAMILY}: {mtp}: {e}"))?;
                Qwen4Resident::sized(id, release, cfg, None, options(sizing, &drafting), drafting.clone(), &WithHead { text: &src, head: &head })
            }
            _ => Qwen4Resident::sized(id, release, cfg, None, options(sizing, &drafting), drafting, &src),
        }
    }

    /// The resident of an opened release, its device bytes read from the tiers `weights` holds each tensor at.
    fn sized(id: &str, release: Release, cfg: Qwen4Config, tokenizer: Option<String>, opts: EngineOptions, drafting: Drafting, weights: &dyn Weights) -> Result<Qwen4Resident, String> {
        let manifest = TensorManifest::from_config(&cfg, Layout::Bf16).map_err(|e| format!("{FAMILY}: {e}"))?;
        let bytes = |shape| qwen4exp::placement::layer_bytes(&cfg.text, &manifest, &|name: &str| weights.stored_tier(name), shape).map_err(|e| format!("{FAMILY}: {e}"));
        let mtp = matches!(drafting, Drafting::Head(_));
        let weight_bytes = bytes(StateShape { max_seq_len: 1, sequences: 0, mtp })?.total();
        let cost = bytes(StateShape { max_seq_len: opts.max_seq_len, sequences: opts.max_batch + opts.prefix_entries, mtp })?;
        let cards = Cards::new(cost, qwen4exp::serve::activation_bytes(&cfg.text, &opts));
        Ok(Qwen4Resident { id: id.to_string(), release, cfg, tokenizer, opts, drafting, cards, weight_bytes, adapter: None })
    }

    /// The device forward over `stages` with the MTP head attached when the resident drafts with it.
    fn device(&self, stages: Vec<(gpu_core::Gpu, model::Shard)>) -> Result<qwen4exp::device::Qwen4Device<ReleaseWeights>, String> {
        let mut model = qwen4exp::device::Qwen4Device::new_sharded(stages, self.cfg.text.clone(), self.open()?)?;
        match (&self.drafting, &self.release) {
            (Drafting::Head(None), Release::Dir(dir)) => {
                let head = open_dir(Path::new(dir), &self.cfg, ImportScope { mtp: true, vision: false }).map_err(|e| format!("{FAMILY}: {dir}: {e}"))?;
                model.attach_mtp(&head)?;
            }
            (Drafting::Head(Some(path)), _) => model.attach_mtp(&GgufMtpSource::open(path, &self.cfg).map_err(|e| format!("{FAMILY}: {path}: {e}"))?)?,
            _ => {}
        }
        Ok(model)
    }

    /// Serve this resident on cards: its layers planned over `gpus` (`(index, total bytes)`, `reserved` kept free on
    /// each), or the planner's reason when no selection of them holds it.
    pub fn place_on(&self, gpus: &[(u32, u64)], reserved: u64) -> Result<(), String> {
        let offered: Vec<(usize, u64)> = gpus.iter().map(|&(i, total)| (i as usize, total.saturating_sub(reserved))).collect();
        let stages = self.cards.plan(&offered)?;
        *self.cards.stages.write().unwrap_or_else(|e| e.into_inner()) = Some(stages);
        Ok(())
    }

    /// Where the layers are, in words (`gpu0 layers 0..20 16.3 GiB, ...`): empty when the resident is not on cards.
    pub fn placement(&self) -> String {
        self.cards.stages().map(|s| describe(&s)).unwrap_or_default()
    }

    /// The tokenizer and the ids a reply ends at: the release's end of text and the chat's end of turn.
    pub fn tokenizer(&self) -> Result<(QwenBpe, Vec<u32>), String> {
        let (tok, dir, eos) = match (&self.tokenizer, &self.release) {
            (Some(file), _) => (QwenBpe::from_file(file)?, Path::new(file).parent().map(Path::to_path_buf), None),
            (None, Release::Gguf(path)) => {
                let mg = checkpoint::gguf::MmapGguf::open(path).map_err(|e| format!("{FAMILY}: {path}: {e}"))?;
                let gt = mg.tokenizer().ok_or_else(|| format!("{FAMILY}: {path} carries no embedded tokenizer"))?;
                (QwenBpe::from_gguf(&gt)?, None, gt.eos)
            }
            (None, Release::Dir(dir)) => return Err(format!("{FAMILY}: {dir} has no tokenizer.json")),
        };
        let stop = data::generation::stop_ids(dir.as_deref(), &tok, eos, Some(qwen4exp::encoding::tokens::IM_END)).map_err(|e| format!("{FAMILY}: {e}"))?;
        Ok((tok, stop))
    }

    /// This release served under `id` with the LoRA adapter at `adapter` folded into it: a model of its own with the
    /// release's sizing and cost, not yet placed on cards. Refused by name when the adapter names a linear the release
    /// does not hold (or one of another size), or the release has no stored form to fold into.
    pub fn with_adapter(&self, adapter: &Path, id: &str) -> Result<Qwen4Resident, String> {
        let bytes = std::fs::metadata(adapter).map_err(|e| format!("{FAMILY}: {}: {e}", adapter.display()))?.len();
        Folded::open(self.open_release()?, adapter).map_err(|e| format!("{FAMILY}: {id}: {e}"))?;
        Ok(Qwen4Resident {
            id: id.to_string(),
            release: self.release.clone(),
            cfg: self.cfg.clone(),
            tokenizer: self.tokenizer.clone(),
            opts: self.opts,
            drafting: self.drafting.clone(),
            cards: Cards::new(self.cards.cost.clone(), self.cards.workspace),
            weight_bytes: self.weight_bytes,
            adapter: Some(FoldedAdapter { path: adapter.to_path_buf(), bytes }),
        })
    }

    /// Host bytes this resident holds beside the cards': the adapter's factors while a load folds them.
    fn host_bytes(&self) -> u64 {
        self.adapter.as_ref().map_or(0, |a| a.bytes)
    }

    /// The release opened for reading, with the adapter folded in when this resident serves one.
    pub fn open(&self) -> Result<ReleaseWeights, String> {
        let release = self.open_release()?;
        match &self.adapter {
            Some(a) => Folded::open(release, &a.path).map(|f| ReleaseWeights::Folded(Box::new(f))).map_err(|e| format!("{FAMILY}: {}: {e}", self.id)),
            None => Ok(release),
        }
    }

    fn open_release(&self) -> Result<ReleaseWeights, String> {
        match &self.release {
            Release::Dir(dir) => open_dir(Path::new(dir), &self.cfg, ImportScope::default()).map(|s| ReleaseWeights::Dir(Box::new(s))).map_err(|e| format!("{FAMILY}: {dir}: {e}")),
            Release::Gguf(path) => GgufSource::open(path).map(|s| ReleaseWeights::Gguf(Box::new(s))).map_err(|e| format!("{FAMILY}: {path}: {e}")),
        }
    }

    /// The serving engine on the current device (`residency::on_device` chooses it).
    pub fn engine(&self) -> Result<Engine<ReleaseWeights>, String> {
        let gpu = gpu_core::Gpu::new(&qwen4exp::device::pipelines());
        Engine::new(self.device(vec![(gpu, model::Shard::whole(self.cfg.text.num_hidden_layers))])?, self.opts)
    }

    /// The serving engine over `stages`: each card's device opened under its own scope, its layer range uploaded to it.
    pub fn engine_on(&self, stages: &[Placement]) -> Result<Engine<ReleaseWeights>, String> {
        let mut built = Vec::with_capacity(stages.len());
        for p in stages {
            let card = u32::try_from(p.shard.gpu_index).map_err(|_| format!("{FAMILY}: card index {} is out of range", p.shard.gpu_index))?;
            built.push((on_device(Device::Gpu(card), || gpu_core::Gpu::new(&qwen4exp::device::pipelines()))?, p.shard.clone()));
        }
        Engine::new(self.device(built)?, self.opts)
    }

    /// The instance over a built engine: the release's chat front end on the shared continuous-batching scheduler.
    fn instance(&self, engine: Engine<ReleaseWeights>) -> Result<Box<dyn Instance>, String> {
        let (tok, stop) = self.tokenizer()?;
        let max_batch = self.opts.max_batch as usize;
        let front = TextFrontend::new(tok, stop, FAMILY, Arc::new(parse_request));
        let mut sched = model::serve::Scheduler::new(engine, max_batch);
        if self.drafting == Drafting::Ngram {
            sched.set_drafter(Box::new(NgramDrafter::new(NGRAM_ORDER)));
        }
        Ok(Box::new(ScheduledInstance::new(front, sched, max_batch)))
    }

    pub fn options(&self) -> &EngineOptions {
        &self.opts
    }

    /// Device bytes of the weights at the tiers they are held at (`qwen4exp::placement`), the N-gram table excluded: it
    /// stays in the file.
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }
}

/// Where a resident's layers go over the cards: the cost `qwen4exp::placement` places (every layer's weights and
/// sequence states, the embedding, the head), the activations each card keeps free, and the stages planned.
struct Cards {
    cost: LayerBytes,
    workspace: u64,
    /// `None` until the resident is placed on cards ([`Qwen4Resident::place_on`]); re-planned by [`Cards::replan`].
    stages: RwLock<Option<Vec<Placement>>>,
}

impl Cards {
    fn new(cost: LayerBytes, workspace: u64) -> Cards {
        Cards { cost, workspace, stages: RwLock::new(None) }
    }

    /// The stages over `offered` (`(index, usable bytes)`): the fewest cards that hold the model, the roomiest first
    /// (ties by index), so a model one card holds goes to the card with the most room.
    fn plan(&self, offered: &[(usize, u64)]) -> Result<Vec<Placement>, String> {
        let mut cards = offered.to_vec();
        cards.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        qwen4exp::placement::place(&self.cost, &cards, self.workspace)
    }

    fn stages(&self) -> Option<Vec<Placement>> {
        self.stages.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Each card's share and the activations every card keeps free, and `host_bytes` beside them; no device when the
    /// resident is not on cards.
    fn cost(&self, host_bytes: u64) -> MultiDeviceCost {
        match self.stages() {
            Some(stages) => MultiDeviceCost::new(stages.iter().map(|p| (Device::Gpu(p.shard.gpu_index as u32), p.bytes)).collect(), host_bytes).with_activation(self.workspace),
            None => MultiDeviceCost::new(Vec::new(), host_bytes),
        }
    }

    /// A new plan over what each card can give now (`usable`), kept when it differs from the current one; what changed,
    /// or `None` when nothing did or nothing fits (the current plan stands until the cards free up).
    fn replan(&self, usable: &[(Device, u64)]) -> Option<String> {
        let current = self.stages()?;
        let offered: Vec<(usize, u64)> = usable.iter().filter_map(|&(d, bytes)| if let Device::Gpu(i) = d { Some((i as usize, bytes)) } else { None }).collect();
        let fresh = self.plan(&offered).ok()?;
        if fresh == current {
            return None;
        }
        let change = format!("{} -> {}", describe(&current), describe(&fresh));
        *self.stages.write().unwrap_or_else(|e| e.into_inner()) = Some(fresh);
        Some(change)
    }
}

/// Stages in words: `gpu0 layers 0..20 16.3 GiB, gpu1 layers 20..40 16.3 GiB`.
fn describe(stages: &[Placement]) -> String {
    stages.iter().map(|p| format!("gpu{} layers {}..{} {:.1} GiB", p.shard.gpu_index, p.shard.start, p.shard.end, p.bytes as f64 / f64::from(1u32 << 30))).collect::<Vec<_>>().join(", ")
}

/// The engine sizing of the serving policy: `--ctx` tokens a sequence, `--max-batch` sequences, and when it drafts at
/// most `--draft-max` proposals a step (the engine's default otherwise).
fn options(sizing: Qwen35Sizing, drafting: &Drafting) -> EngineOptions {
    let s = sizing.sanitized();
    let mut opts = EngineOptions::new(s.ctx, s.max_batch);
    opts.spec_draft = match drafting {
        Drafting::Off => 0,
        _ => s.draft_max.unwrap_or(opts.spec_draft).min(qwen4exp::serve::MAX_SPEC_DRAFT),
    };
    opts
}

/// A GGUF text model and its MTP file as one source, for the placement's tier of every tensor.
struct WithHead<'a> {
    text: &'a GgufSource,
    head: &'a GgufMtpSource,
}

impl WithHead<'_> {
    fn of(&self, name: &str) -> &dyn Weights {
        if name.starts_with("mtp.") {
            self.head
        } else {
            self.text
        }
    }
}

impl Weights for WithHead<'_> {
    fn numel(&self, name: &str) -> Result<u64, String> {
        self.of(name).numel(name)
    }
    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
        self.of(name).read(name, start, len)
    }
    fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
        self.text.ple_rows(layer, rows)
    }
    fn stored_tier(&self, name: &str) -> Result<Dtype, String> {
        self.of(name).stored_tier(name)
    }
}

/// The reasoning effort a request asks for (`reasoning_effort`: `off`, `low`, `high`, `xhigh`), or `None` for the
/// release's default.
fn effort(inv: &Invocation) -> Result<Option<ReasoningEffort>, String> {
    inv.get_str("reasoning_effort").map(|s| s.parse::<ReasoningEffort>().map_err(|e| e.to_string())).transpose()
}

/// A request in the release's chat encoding: the messages (and tools) through `qwen4exp::encoding`, the sampling
/// parameters as every Qwen chat request reads them. The reply is read as the Qwen3.8 flavor reads it: reasoning up to
/// `</think>`, content, `<tool_call><function=...>` calls.
pub fn parse_request(tok: &QwenBpe, inv: &Invocation) -> Result<ParsedRequest, String> {
    // The sampling, stop and tool-choice reading is the shared Qwen request's; only the prompt is this release's. The
    // effort is this encoding's to read (the shared ChatML renderer takes none), so it is held back from that reading.
    let effort = effort(inv)?;
    let mut shared = inv.clone();
    if let Some(params) = shared.params.as_object_mut() {
        params.remove("reasoning_effort");
    }
    let inv = &shared;
    let mut req = qwen3::chat::parse_request(tok, inv)?;
    if req.raw {
        return Ok(req);
    }
    let PromptSource::Chat(chat) = qwen3::chat::prompt_source(&qwen3::chat::ChatFormat::Qwen, inv)? else { return Ok(req) };
    let messages = qwen4exp::encoding::parse_messages(&serde_json::to_string(&chat.turns).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let tools = match (&chat.tool_choice, inv.get_str("tools")) {
        (qwen3::chat::ToolChoice::None, _) | (_, None) => Vec::new(),
        (_, Some(raw)) => qwen4exp::encoding::parse_tools(&raw).map_err(|e| e.to_string())?,
    };
    let effort = match effort {
        Some(e) => e,
        None if !chat.thinking => ReasoningEffort::Off,
        None => ReasoningEffort::High,
    };
    let options = |generation: bool| EncodeOptions { add_generation_prompt: generation, reasoning_effort: Some(effort), ..EncodeOptions::default() };
    let ids = qwen4exp::encoding::render_tokens(tok, &messages, &tools, &options(true)).map_err(|e| e.to_string())?;
    let history = qwen4exp::encoding::render_tokens(tok, &messages, &tools, &options(false)).map_err(|e| e.to_string())?;
    req.prefill_len = ids.len().saturating_sub(history.len());
    req.thinking_open = effort != ReasoningEffort::Off;
    req.flavor = TemplateFlavor::Qwen38;
    req.history = None;
    req.ids = ids;
    Ok(req)
}

/// The chat parameters a request may set beyond the shared ones.
fn chat_params() -> Vec<ParamSpec> {
    vec![ParamSpec::new("reasoning_effort", ParamType::Str, "how much the model reasons, told to it in the first system turn: off, low, high (the default) or xhigh")]
}

fn manifest_of(id: &str, summary: &str) -> Manifest {
    Manifest::new(id, "text generation (Qwen4-35B-A3B sparse-MoE decoder)", llmserve::with_token_count(vec![llmserve::with_answer_constraints(generate_spec(summary, true)).params(chat_params())])).with_architecture(FAMILY)
}

/// The static manifest: safe to build with no weights on the machine.
pub fn manifest() -> Manifest {
    manifest_of(MODEL, "generate text (Qwen4-35B-A3B hybrid Gated-DeltaNet/QSA sparse-MoE decoder, weights as the release stores them)")
}

impl ResidentModel for Qwen4Resident {
    fn manifest(&self) -> Manifest {
        let summary = format!(
            "generate text (Qwen4-35B-A3B hybrid Gated-DeltaNet/QSA sparse-MoE decoder, weights as the release stores them, up to {} sequences of {} tokens)",
            self.opts.max_batch, self.opts.max_seq_len
        );
        manifest_of(&self.id, &summary).with_max_context_tokens(u64::from(self.opts.max_seq_len))
    }
    fn instance_key(&self, _action: &str, _inv: &Invocation) -> InstanceKey {
        InstanceKey::new(&self.id, "default")
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(self.opts.max_batch as usize)
    }
    /// The whole model on one device: the host tier's cost for a server without cards. A resident placed on cards is
    /// claimed through [`MultiDeviceResidentModel::estimate_multi`].
    fn estimate(&self, _key: &InstanceKey) -> MemCost {
        MemCost::new(self.cards.cost.total(), self.host_bytes()).with_activation(self.cards.workspace)
    }
    fn estimate_at(&self, key: &InstanceKey, tier: Tier) -> MemCost {
        match tier {
            Tier::Hot => self.estimate(key),
            // Demoted, the release is only its mapping.
            Tier::Warm | Tier::Cold => MemCost::new(0, self.host_bytes()).with_mapped(self.weight_bytes),
        }
    }
    fn activate(&self, _key: &InstanceKey, device: Device) -> Result<Box<dyn Instance>, String> {
        let engine = on_device(device, || self.engine())??;
        self.instance(engine)
    }
    fn replan(&self, _key: &InstanceKey, usable: &[(Device, u64)]) -> Option<String> {
        self.cards.replan(usable)
    }
}

impl MultiDeviceResidentModel for Qwen4Resident {
    fn estimate_multi(&self, _key: &InstanceKey) -> MultiDeviceCost {
        self.cards.cost(self.host_bytes())
    }

    fn unavailable_reason(&self, _key: &InstanceKey) -> Option<String> {
        self.cards.stages().is_none().then(|| format!("{}: not placed on cards (it is served on the host tier)", self.id))
    }

    /// The engine with each planned stage's layer range on its card; `devices` must be the plan's cards.
    fn activate_multi(&self, _key: &InstanceKey, devices: &[Device]) -> Result<Box<dyn Instance>, String> {
        let stages = self.cards.stages().ok_or_else(|| format!("{}: not placed on cards", self.id))?;
        let mut planned: Vec<usize> = stages.iter().map(|p| p.shard.gpu_index).collect();
        let mut given: Vec<Option<usize>> = devices.iter().map(|d| if let Device::Gpu(i) = d { Some(*i as usize) } else { None }).collect();
        planned.sort_unstable();
        given.sort_unstable();
        if given != planned.into_iter().map(Some).collect::<Vec<_>>() {
            return Err(format!("{}: activate_multi got devices {devices:?} but the plan placed {}", self.id, describe(&stages)));
        }
        let engine = self.engine_on(&stages)?;
        self.instance(engine)
    }
}

/// `brain qwen4exp generate` and the SDK: the resident of the resolved release (a directory or a GGUF), planned over the
/// cards' free bytes on the first request and kept for the next.
pub struct Qwen4Provider {
    state: Arc<ProviderState>,
}

struct ProviderState {
    weights: Option<PathBuf>,
    live: Mutex<Option<Box<dyn Instance>>>,
}

impl Qwen4Provider {
    /// A provider over the release the resolver chose (`None`: nothing is pulled).
    pub fn new(weights: Option<PathBuf>) -> Qwen4Provider {
        Qwen4Provider { state: Arc::new(ProviderState { weights, live: Mutex::new(None) }) }
    }
}

impl Provider for Qwen4Provider {
    fn manifest(&self) -> Manifest {
        manifest()
    }
    fn action(&self, name: &str) -> Option<Arc<dyn Action>> {
        (name == "generate").then(|| Arc::new(GenerateAction { state: self.state.clone() }) as Arc<dyn Action>)
    }
}

struct GenerateAction {
    state: Arc<ProviderState>,
}

impl Action for GenerateAction {
    fn spec(&self) -> ActionSpec {
        manifest().actions.into_iter().find(|a| a.name == "generate").expect("known action")
    }
    fn run(&self, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        inv.cancel.check()?;
        let mut live = self.state.live.lock().map_err(|_| format!("{FAMILY}: an earlier request panicked while holding the model"))?;
        if live.is_none() {
            let weights = self.state.weights.as_ref().ok_or_else(|| format!("{FAMILY}: no model on this machine (brain pull Qwen/Qwen4-35B-A3B)"))?;
            let path = weights.to_string_lossy();
            let sizing = Qwen35Sizing::default();
            let resident = if weights.is_dir() { Qwen4Resident::from_hf_dir(&path, MODEL, sizing)? } else { Qwen4Resident::from_gguf(&path, MODEL, sizing)? };
            let key = InstanceKey::new(MODEL, "default");
            let gpus = gpu_core::capacity::available_gpus();
            *live = Some(if gpus.is_empty() {
                resident.activate(&key, Device::Cpu)?
            } else {
                // Planned over what each card has free now: nothing else of this process is resident there.
                resident.place_on(&gpus, 0)?;
                let devices: Vec<Device> = resident.estimate_multi(&key).devices().collect();
                resident.activate_multi(&key, &devices)?
            });
        }
        live.as_mut().expect("built above").run("generate", inv, progress)
    }
}

/// Qwen4's [`ArchSpec`]: a published safetensors directory (a `config.json` of the `qwen4exp` row, shards and the
/// root `tokenizer.json`) or the official GGUF text model (its tokenizer embedded), read in place.
pub struct Qwen4Spec;

const ROLES: &[&str] = &["weights", "tokenizer"];

fn is_qwen4_gguf(rec: &ArtifactRecord) -> Option<bool> {
    let g = checkpoint::gguf::MmapGguf::open(&rec.path.to_string_lossy()).ok()?;
    (g.kv().get("general.architecture").and_then(|v| v.as_str()) == Some(qwen4exp::GGUF_ARCHITECTURE)).then(|| g.tokenizer().is_some())
}

impl ArchSpec for Qwen4Spec {
    fn arch(&self) -> &'static str {
        FAMILY
    }

    fn roles(&self) -> &'static [&'static str] {
        ROLES
    }

    fn classify(&self, records: &[ArtifactRecord], inventory_root: &Path) -> Vec<(usize, String, Confidence)> {
        let mut out = Vec::new();
        for (idx, rec) in records.iter().enumerate().filter(|(_, r)| r.usable()) {
            let declared = match rec.kind {
                ArtifactKind::HfDir => std::fs::read(rec.path.join("config.json"))
                    .ok()
                    .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                    .is_some_and(|config| brain_modelstore::family_of_config(&config) == Some(FAMILY)),
                ArtifactKind::Gguf => is_qwen4_gguf(rec).is_some(),
                _ => false,
            };
            if declared {
                out.push((idx, "weights".to_string(), Confidence::Declared));
            }
        }
        let weights: Vec<usize> = out.iter().map(|(idx, ..)| *idx).collect();
        let weight_paths: Vec<&Path> = weights.iter().map(|&idx| records[idx].path.as_path()).collect();
        classify_tokenizer_role(records, inventory_root, "tokenizer", &weight_paths, &mut out);
        // A GGUF carries its own tokenizer: it satisfies the role itself unless a sibling `tokenizer.json` already does.
        let siblings: BTreeSet<PathBuf> = out.iter().filter(|(_, role, _)| role == "tokenizer").filter_map(|(idx, ..)| vendor_dir(&records[*idx].path, inventory_root)).collect();
        for idx in weights.into_iter().filter(|&idx| records[idx].kind == ArtifactKind::Gguf) {
            let alone = vendor_dir(&records[idx].path, inventory_root).is_some_and(|vendor| !siblings.contains(&vendor));
            if alone && is_qwen4_gguf(&records[idx]) == Some(true) {
                out.push((idx, "tokenizer".to_string(), Confidence::Declared));
            }
        }
        out
    }

    /// A pulled directory is named for the repo it came from (`<vendor>/<repo>`), so a served model answers to what the
    /// client asked for.
    fn assemble(&self, chosen: &BTreeMap<String, usize>, records: &[ArtifactRecord], _overrides: &BTreeMap<String, String>) -> Result<AssembleOutcome, String> {
        let weights = *chosen.get("weights").ok_or("qwen4exp assemble: no weights chosen")?;
        chosen.get("tokenizer").ok_or("qwen4exp assemble: no tokenizer chosen")?;
        let path = &records[weights].path;
        let dir = if path.is_dir() { path.as_path() } else { path.parent().unwrap_or(path) };
        let name = |p: Option<&OsStr>| p.map(|n| n.to_string_lossy().into_owned());
        let id = name(dir.file_name()).zip(name(dir.parent().and_then(Path::file_name))).map(|(repo, vendor)| format!("{vendor}/{repo}"));
        Ok(AssembleOutcome::Assembled(AssembledVariant { id: id.unwrap_or_else(|| format!("local/{FAMILY}")), variant: None }))
    }

    fn validate(&self, assembly: &Assembly) -> Result<(), String> {
        assembly.roles.get("weights").ok_or("qwen4exp validate: assembly has no weights role")?;
        assembly.roles.get("tokenizer").ok_or("qwen4exp validate: assembly has no tokenizer role")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// Speculation is opt-in: `auto` and nothing decode plainly, `dflash` is refused, `mtp` names the missing head, and
    /// `--draft-max` bounds the engine's proposals only when it drafts.
    #[test]
    fn speculation_is_opt_in_and_names_what_is_missing() {
        let cfg = qwen4exp::train::synthetic::config();
        let gguf = Release::Gguf("missing-dir/qwen4.gguf".into());
        let resolve = |mode| Drafting::resolve(mode, &gguf, &cfg, "x/qwen4");
        assert_eq!(resolve(None), Ok(Drafting::Off));
        assert_eq!(resolve(Some(SpeculativeMode::Auto)), Ok(Drafting::Off));
        assert_eq!(resolve(Some(SpeculativeMode::Ngram)), Ok(Drafting::Ngram));
        assert!(resolve(Some(SpeculativeMode::Dflash)).unwrap_err().contains("no DFlash2 draft model"));
        assert!(resolve(Some(SpeculativeMode::Mtp)).unwrap_err().contains("no MTP GGUF"));
        let sizing = |draft_max| Qwen35Sizing { draft_max, ..Qwen35Sizing::default() };
        assert_eq!(options(sizing(Some(5)), &Drafting::Off).spec_draft, 0);
        assert_eq!(options(sizing(Some(5)), &Drafting::Ngram).spec_draft, 5);
        assert_eq!(options(sizing(Some(9)), &Drafting::Head(None)).spec_draft, qwen4exp::serve::MAX_SPEC_DRAFT);
        assert_eq!(options(sizing(None), &Drafting::Head(None)).spec_draft, qwen4exp::serve::DEFAULT_SPEC_DRAFT);
    }

    /// Ten layers of 1 GiB, a 1 GiB embedding and head, 1 GiB of activations kept free on each card: 12 GiB in all.
    fn cards() -> Cards {
        Cards::new(LayerBytes { per_layer: vec![GIB; 10], embed: GIB, head: GIB }, GIB)
    }

    /// What the scheduler charges on each card: its share and the declared activations.
    fn on(cards: &Cards) -> Vec<(Device, u64)> {
        let cost = cards.cost(0).placed(0);
        cost.devices().map(|d| (d, cost.on(d))).collect()
    }

    #[test]
    fn one_card_holds_it_when_one_can_and_two_split_it_when_none_can() {
        let c = cards();
        let one = c.plan(&[(0, 14 * GIB), (1, 20 * GIB)]).unwrap();
        assert_eq!((one.len(), one[0].shard.gpu_index), (1, 1), "the roomiest card that holds it: {}", describe(&one));
        *c.stages.write().unwrap() = Some(c.plan(&[(0, 10 * GIB), (1, 10 * GIB)]).unwrap());
        let split = c.stages().unwrap();
        assert_eq!(split.iter().map(|p| (p.shard.gpu_index, p.shard.start, p.shard.end)).collect::<Vec<_>>(), vec![(0, 0, 5), (1, 5, 10)]);
        // Each card is charged its own stage and the activations it keeps free.
        assert_eq!(on(&c), vec![(Device::Gpu(0), 7 * GIB), (Device::Gpu(1), 7 * GIB)]);
        let why = c.plan(&[(0, 6 * GIB), (1, 6 * GIB)]).unwrap_err();
        assert!(why.contains("12288 MiB") && why.contains("gpu0") && why.contains("1024 MiB free"), "the planner's reason: {why}");
    }

    /// The user's other jobs take memory on a card: a starved claim re-plans over what each card gives now, and when
    /// nothing fits the plan stands until they free it.
    #[test]
    fn a_starved_claim_re_plans_over_what_the_cards_give_now() {
        let c = cards();
        *c.stages.write().unwrap() = Some(c.plan(&[(0, 22 * GIB), (1, 22 * GIB)]).unwrap());
        assert_eq!(on(&c), vec![(Device::Gpu(0), 13 * GIB)]);
        assert_eq!(c.replan(&[(Device::Gpu(0), 22 * GIB), (Device::Gpu(1), 22 * GIB)]), None, "nothing changed");
        let change = c.replan(&[(Device::Gpu(0), 4 * GIB), (Device::Gpu(1), 22 * GIB)]).expect("gpu0 is taken: the model moves");
        assert!(change.contains("-> gpu1 layers 0..10"), "{change}");
        let change = c.replan(&[(Device::Gpu(0), 9 * GIB), (Device::Gpu(1), 9 * GIB), (Device::Cpu, 64 * GIB)]).expect("neither card holds it alone");
        assert!(change.contains("gpu0 layers") && change.contains("gpu1 layers"), "{change}");
        assert_eq!(on(&c).len(), 2);
        let before = c.stages();
        assert_eq!(c.replan(&[(Device::Gpu(0), 3 * GIB), (Device::Gpu(1), 3 * GIB)]), None);
        assert_eq!(c.stages(), before, "a plan that fits nothing is not taken");
        assert_eq!(Cards::new(LayerBytes { per_layer: vec![GIB], embed: 0, head: 0 }, 0).replan(&[(Device::Gpu(0), GIB)]), None, "a resident on the host tier is not re-planned");
    }
}
