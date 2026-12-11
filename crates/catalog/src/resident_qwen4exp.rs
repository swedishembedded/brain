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
//! Scope: one card per instance (`EngineOptions`: `brain serve --ctx`, `--max-batch`); see `qwen4exp::serve` for what
//! the engine batches and caches.

use std::path::Path;
use std::sync::Arc;

use capability::{Invocation, Manifest, ParamSpec, ParamType};
use data::qwen_chat::TemplateFlavor;
use data::qwen_tokenizer::QwenBpe;
use gpu_core::select::Dtype;
use llmserve::{generate_spec, ScheduledInstance, TextFrontend};
use qwen3::chat::{ParsedRequest, PromptSource};
use qwen4exp::encoding::{EncodeOptions, ReasoningEffort};
use qwen4exp::gguf::GgufSource;
use qwen4exp::import::{open_dir, ImportScope, Qwen4Source};
use qwen4exp::manifest::{Layout, Manifest as TensorManifest, Site, Trainability};
use qwen4exp::serve::{Engine, EngineOptions};
use qwen4exp::weights::Weights;
use qwen4exp::Qwen4Config;
use residency::{on_device, Device, Instance, InstanceKey, MemCost, ResidentModel, Tier};

use crate::resident_qwen35::Qwen35Sizing;

/// The family name, and the label of its front end.
pub const FAMILY: &str = "qwen4exp";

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
}

impl ReleaseWeights {
    fn inner(&self) -> &dyn Weights {
        match self {
            ReleaseWeights::Dir(w) => w.as_ref(),
            ReleaseWeights::Gguf(w) => w.as_ref(),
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
        open_dir(path, &cfg, ImportScope::default()).map_err(|e| format!("{FAMILY}: {dir}: {e}"))?;
        Ok(Qwen4Resident { id: id.to_string(), release: Release::Dir(dir.to_string()), cfg, tokenizer: Some(tokenizer.to_string_lossy().into_owned()), opts: options(sizing) })
    }

    /// The official GGUF text model at `path` (any part of a split file), served under `id`: refused by name when the
    /// file is not a `qwen4exp` text model or carries no tokenizer.
    pub fn from_gguf(path: &str, id: &str, sizing: Qwen35Sizing) -> Result<Qwen4Resident, String> {
        let src = GgufSource::open(path).map_err(|e| format!("{FAMILY}: {path}: {e}"))?;
        let mg = checkpoint::gguf::MmapGguf::open(path).map_err(|e| format!("{FAMILY}: {path}: {e}"))?;
        if mg.tokenizer().is_none() {
            return Err(format!("{FAMILY}: {path} carries no embedded tokenizer (tokenizer.ggml.*)"));
        }
        Ok(Qwen4Resident { id: id.to_string(), release: Release::Gguf(path.to_string()), cfg: src.config().clone(), tokenizer: None, opts: options(sizing) })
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

    /// The release opened for reading.
    pub fn open(&self) -> Result<ReleaseWeights, String> {
        match &self.release {
            Release::Dir(dir) => open_dir(Path::new(dir), &self.cfg, ImportScope::default()).map(|s| ReleaseWeights::Dir(Box::new(s))).map_err(|e| format!("{FAMILY}: {dir}: {e}")),
            Release::Gguf(path) => GgufSource::open(path).map(|s| ReleaseWeights::Gguf(Box::new(s))).map_err(|e| format!("{FAMILY}: {path}: {e}")),
        }
    }

    /// The serving engine on the current device (`residency::on_device` chooses it).
    pub fn engine(&self) -> Result<Engine<ReleaseWeights>, String> {
        let gpu = gpu_core::Gpu::new(&qwen4exp::device::pipelines());
        let model = qwen4exp::device::Qwen4Device::new(gpu, self.cfg.text.clone(), self.open()?)?;
        Engine::new(model, self.opts)
    }

    pub fn options(&self) -> &EngineOptions {
        &self.opts
    }

    /// Device bytes of the weights as the release stores them (each linear at its stored tier, every vector as f32), the
    /// N-gram table excluded: it stays in the file.
    pub fn weight_bytes(&self) -> Result<u64, String> {
        let w = self.open()?;
        let manifest = TensorManifest::from_config(&self.cfg, Layout::Bf16).map_err(|e| format!("{FAMILY}: {e}"))?;
        let mut total = 0u64;
        for e in manifest.entries() {
            if !matches!(e.site, Site::Global | Site::Layer(_)) || matches!(e.trainability, Trainability::Buffer | Trainability::Table) {
                continue;
            }
            total += match e.shape[..] {
                [n, k] => model::ops::Weight::bytes_for(w.stored_tier(&e.canonical)?, n as usize, k as usize),
                _ => 4 * e.numel(),
            };
        }
        Ok(total)
    }
}

/// The engine sizing of the serving policy: `--ctx` tokens a sequence, `--max-batch` sequences.
fn options(sizing: Qwen35Sizing) -> EngineOptions {
    let s = sizing.sanitized();
    EngineOptions::new(s.ctx, s.max_batch)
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

impl ResidentModel for Qwen4Resident {
    fn manifest(&self) -> Manifest {
        let summary = format!(
            "generate text (Qwen4-35B-A3B hybrid Gated-DeltaNet/QSA sparse-MoE decoder, weights as the release stores them, up to {} sequences of {} tokens)",
            self.opts.max_batch, self.opts.max_seq_len
        );
        Manifest::new(&self.id, "text generation (Qwen4-35B-A3B sparse-MoE decoder)", vec![generate_spec(&summary, true).params(chat_params())])
            .with_max_context_tokens(u64::from(self.opts.max_seq_len))
            .with_architecture(FAMILY)
    }
    fn instance_key(&self, _action: &str, _inv: &Invocation) -> InstanceKey {
        InstanceKey::new(&self.id, "default")
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(self.opts.max_batch as usize)
    }
    fn estimate(&self, _key: &InstanceKey) -> MemCost {
        let weights = self.weight_bytes().unwrap_or(0);
        let states = u64::from(self.opts.max_batch + self.opts.prefix_entries) * qwen4exp::device::state_bytes(&self.cfg.text, self.opts.max_seq_len as usize);
        MemCost::new(weights + states, 0).with_activation(qwen4exp::serve::activation_bytes(&self.cfg.text, &self.opts))
    }
    fn estimate_at(&self, key: &InstanceKey, tier: Tier) -> MemCost {
        match tier {
            Tier::Hot => self.estimate(key),
            // Demoted, the release is only its mapping.
            Tier::Warm | Tier::Cold => MemCost::new(0, 0).with_mapped(self.weight_bytes().unwrap_or(0)),
        }
    }
    fn activate(&self, _key: &InstanceKey, device: Device) -> Result<Box<dyn Instance>, String> {
        let (tok, stop) = self.tokenizer()?;
        let engine = on_device(device, || self.engine())??;
        let max_batch = self.opts.max_batch as usize;
        let front = TextFrontend::new(tok, stop, FAMILY, Arc::new(parse_request));
        Ok(Box::new(ScheduledInstance::new(front, model::serve::Scheduler::new(engine, max_batch), max_batch)))
    }
}
