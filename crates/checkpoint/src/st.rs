// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Safetensors-backed read/write (HF's official `safetensors` crate) plus a
//! [`ModelCard`] carried in the file's `__metadata__`.
//!
//! This is the forward-looking container that replaces the custom
//! `[len][json][f32 blob]` format in `lib.rs`. Everything is fp32 on the wire
//! for writes; reads dequantise F32/F16/BF16 to fp32. The card is stored as a
//! single JSON string under `brain.card` (the source of truth), with a few
//! well-known scalar fields mirrored as flat keys for human/tool inspection.

use std::collections::{BTreeMap, HashMap};
use std::io::{self, Read, Write};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// LoRA / adapter descriptor.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Adapter {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
    /// LoRA scaling factor (the effective update is `(alpha/rank)·B·A`).
    /// Additive: absent on any card written before this field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f32>,
    /// Which base projections this adapter targets (matched by leaf name,
    /// e.g. `["wq","wk","wv","wo"]`), matching `qwen3::LoraCfg::targets`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub targets: Option<Vec<String>>,
    /// The bench dataset this adapter was trained on
    /// (`sha256:...`, bench's `dataset_id`), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_id: Option<String>,
    /// Per-target rank/alpha, when they are not uniform across every
    /// target - `rank`/`alpha` above then carry the MAX seen, so an old
    /// reader that only understands the scalar pair still gets a safe
    /// (over-)estimate rather than a wrong one. Additive: absent on any
    /// card written before per-target rank existed, and absent when every
    /// target shares one rank/alpha (the common case).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_target: Option<Vec<AdapterTarget>>,
    /// Base tensors the adapter carries in full beside its factors (PEFT's `modules_to_save`: norm gains, a gate
    /// scalar, a whole linear), named as the base names them; each is a tensor of the file named `<name>.saved`.
    /// Additive: absent on any card written before the field existed, and when the adapter holds factors only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modules_to_save: Option<Vec<String>>,
}

/// One target's own rank/alpha, when [`Adapter::per_target`] is present.
/// `name` matches [`crate::st::StModel`]'s own tensor naming for that
/// target's base leaf - the same name a fold looks the base weight up by.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterTarget {
    pub name: String,
    pub rank: u32,
    pub alpha: f32,
    /// rsLoRA: this target's scale is `alpha/sqrt(rank)`, not `alpha/rank`.
    #[serde(default)]
    pub rs: bool,
}

/// Declared input/output modalities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Modalities {
    #[serde(default)]
    pub input: Vec<String>,
    #[serde(default)]
    pub output: Vec<String>,
}

/// Portable model metadata carried inside a safetensors file's `__metadata__`.
///
/// `Default` so that a writer can set the handful of fields that apply to it
/// and leave the rest absent, rather than spelling out twenty `None`s and
/// getting one of them wrong.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelCard {
    pub schema_version: u32,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    pub family: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant_of: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<Adapter>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Modalities>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owned_by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_dim: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_params: Option<Value>,
    /// The `<vendor>` half of this model's fully-qualified reference
    /// (`brain_modelref::ModelRef`), e.g. `"Qwen"` for `Qwen/Qwen3-0.6B`.
    /// Additive (`#[serde(default)]`): absent on any card written before this
    /// field existed, which still deserializes fine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vendor: Option<String>,
    /// The `<repo>` half of the reference (WITHOUT a quant suffix, matching
    /// `ModelRef::repo()`), e.g. `"Qwen3-0.6B"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    /// The upstream commit/revision these bytes were fetched at, when known
    /// (a HuggingFace commit SHA). Absent for a locally-produced or
    /// hand-imported checkpoint with no upstream provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// Set only when `quant` was NOT produced from `vendor/repo` directly, but
    /// downloaded from a sibling quantization repo (e.g. a `Qwen/Qwen3-0.6B-Q8_0`
    /// ref resolving to a file inside the upstream `Qwen/Qwen3-0.6B-GGUF` repo
    /// rather than being quantized locally) — records where the bytes actually
    /// came from, for provenance and for `brain models migrate`-style tooling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_repo: Option<String>,
    /// Training lineage (self-improve roadmap P16): WHICH training run
    /// produced these weights, distinct from [`ModelCard::variant_of`] (an
    /// architecture-variant relation, not a training-history one). Additive
    /// (`#[serde(default)]`): absent on any card written before this field
    /// existed, which still deserializes fine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training: Option<TrainingProvenance>,
}

/// The programmatic promote/reject decision a checkpoint was scored under
/// (`crates/rl/src/gate.rs::gate` produces these numbers; this struct only
/// carries them for lineage, so `checkpoint` never depends on `rl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateOutcome {
    /// `"promote"` or `"reject: <cause>"` (e.g. `"reject: not_significant"`).
    pub decision: String,
    pub p_value: f64,
    pub effect_size: f64,
    /// Anchor-suite regression (incumbent minus candidate); positive means
    /// the candidate did worse on the anchor suite.
    pub anchor_delta: f64,
    /// Candidate completion entropy over incumbent completion entropy on the
    /// held-out gate tasks; well below 1.0 flags mode collapse.
    pub entropy_ratio: f64,
}

/// Additive training-lineage record (self-improve roadmap P16) - WHICH
/// training run produced these weights, not which base architecture they
/// share tensors with (that is [`ModelCard::variant_of`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingProvenance {
    /// The training CODE's git commit (`git rev-parse --short HEAD`), with a
    /// `-dirty` suffix appended when the working tree was not clean at train
    /// time - reproducing a promoted checkpoint means checking out this
    /// exact revision (or acknowledging the local diff), never assuming HEAD
    /// on trust.
    pub code_revision: String,
    /// The training regime/objective name (e.g. `"grpo"`, `"dpo"`,
    /// `"distill_topk"`, `"mixture"`).
    pub regime: String,
    pub seed: u64,
    /// Regime-specific hyperparameters (learning rate, KL coefficient, rank,
    /// ...) - free-form since every regime's knobs differ.
    #[serde(default)]
    pub hyperparams: Value,
    /// Free-form description of the training environment (device/backend,
    /// e.g. `"gpu/wgpu"` or `"cpu/24c"`).
    pub environment: String,
    /// The promote/reject decision this checkpoint was gated under, when a
    /// gate ran (`None` for a checkpoint that was never gated, e.g. a base
    /// import or the very first cycle with no incumbent to compare against).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate: Option<GateOutcome>,
    /// The checkpoint id/path this training run started from (the
    /// incumbent), when this is a continuation cycle rather than a
    /// from-scratch run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trained_from: Option<String>,
    /// `sha256:<hex>` of the base checkpoint file the run trained against,
    /// when the trainer recorded it. An adapter is only meaningful folded
    /// into that exact base, so a server compares this with the digest of
    /// the base it serves rather than trusting a base id. Additive: absent on
    /// any card written before this field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_digest: Option<String>,
    /// The continuous-loop cycle number that produced this checkpoint.
    pub cycle: u64,
    /// Which optimiser update of which training run these weights are, for an adapter a run published while it
    /// trained ([`RunLineage`]). Additive: absent on any card written before this field existed, and on a card of
    /// weights no run published.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<RunLineage>,
}

/// The run-level identity of a published policy: the training run, the job of it (its epoch) and the optimiser
/// update. The three name one set of weights for good: a run continued from a saved state counts its updates on from
/// that state under the next epoch, so an update number taken again after a resume is told apart by its epoch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunLineage {
    /// The run: its resume key, or `job:<hex>` drawn once for a run that has none.
    pub run: String,
    /// The job of the run that took the update: 1 for the first, one more for each that continued it.
    pub epoch: u64,
    /// Optimiser updates the weights hold, counted over the whole run (0 for the policy it starts from).
    pub update: u32,
}

impl TrainingProvenance {
    /// The provenance of a run that has no gate and no parent: which regime
    /// trained these weights with which seed on which environment, bound to
    /// the base it trained on by `base_digest` (see [`Self::base_digest`]).
    /// Every adapter trainer records at least this, so a server can refuse
    /// the adapter on any other base.
    pub fn on_base(regime: &str, seed: u64, environment: &str, base_digest: String) -> Self {
        TrainingProvenance {
            code_revision: format!("brain {}", env!("CARGO_PKG_VERSION")),
            regime: regime.to_string(),
            seed,
            hyperparams: Value::Null,
            environment: environment.to_string(),
            gate: None,
            trained_from: None,
            base_digest: Some(base_digest),
            cycle: 0,
            run: None,
        }
    }
}

/// The single metadata key holding the whole card as a JSON string.
pub const CARD_KEY: &str = "brain.card";
/// The metadata key holding the model config as a JSON string.
pub const CONFIG_KEY: &str = "brain.config";

impl ModelCard {
    /// A minimal card: only the two required fields, everything else empty.
    pub fn new(id: impl Into<String>, family: impl Into<String>) -> Self {
        ModelCard {
            schema_version: 1,
            id: id.into(),
            display_name: None,
            family: family.into(),
            architecture: None,
            variant_of: None,
            adapter: None,
            capabilities: Vec::new(),
            modalities: None,
            context_length: None,
            param_count: None,
            license: None,
            created: None,
            owned_by: None,
            tokenizer: None,
            quant: None,
            embedding_dim: None,
            default_params: None,
            vendor: None,
            repo: None,
            revision: None,
            source_repo: None,
            training: None,
        }
    }

    /// A minimal card whose `id`/`vendor`/`repo`/`quant` come from a fully
    /// qualified `brain_modelref::ModelRef` (via its `Display` string and
    /// accessors, so `checkpoint` does not need a direct dependency on
    /// `brain-modelref` just for this constructor). `id` is the ref's full
    /// `Display` form (`"Qwen/Qwen3-0.6B-Q8_0"`), matching how the model store
    /// and the catalog key models by their canonical name.
    pub fn for_ref(id: &str, vendor: &str, repo: &str, quant: Option<&str>, family: impl Into<String>) -> Self {
        let mut card = ModelCard::new(id, family);
        card.vendor = Some(vendor.to_string());
        card.repo = Some(repo.to_string());
        card.quant = quant.map(str::to_string);
        card
    }

    /// Pack the card into safetensors `__metadata__` entries. `brain.card` is
    /// the JSON source of truth; well-known scalars are mirrored as flat keys.
    pub fn to_metadata(&self) -> BTreeMap<String, String> {
        let mut m = BTreeMap::new();
        m.insert(CARD_KEY.to_string(), serde_json::to_string(self).unwrap());
        m.insert("id".to_string(), self.id.clone());
        m.insert("family".to_string(), self.family.clone());
        if let Some(v) = &self.architecture {
            m.insert("architecture".to_string(), v.clone());
        }
        if let Some(v) = &self.license {
            m.insert("license".to_string(), v.clone());
        }
        if let Some(v) = self.param_count {
            m.insert("param_count".to_string(), v.to_string());
        }
        if let Some(v) = self.context_length {
            m.insert("context_length".to_string(), v.to_string());
        }
        if let Some(v) = &self.vendor {
            m.insert("vendor".to_string(), v.clone());
        }
        if let Some(v) = &self.repo {
            m.insert("repo".to_string(), v.clone());
        }
        m
    }

    /// Recover the card from `__metadata__`, reading only `brain.card`.
    pub fn from_metadata(meta: &BTreeMap<String, String>) -> Option<ModelCard> {
        let raw = meta.get(CARD_KEY)?;
        serde_json::from_str(raw).ok()
    }
}

/// A safetensors model read into memory: fp32 tensors + raw metadata map.
pub struct StModel {
    pub tensors: HashMap<String, Vec<f32>>,
    pub metadata: BTreeMap<String, String>,
    /// Every tensor's shape as the file's header records it: what tells a reader a rank-3 tensor from the matrix its
    /// flat data would also fill.
    pub shapes: HashMap<String, Vec<usize>>,
}

/// The value [`StModel::config`] reads back from a header written from `value`: its text parsed again. A reader that
/// compares what a file holds with a value it built itself compares against this, not `value`: unless every build of
/// the program parses floats exactly (serde_json's `float_roundtrip`, enabled only when a crate in the build asks for
/// it), the parse of a printed f32-derived number can land one ulp away, and the comparison would refuse its own file.
pub fn as_stored(value: &Value) -> Value {
    serde_json::from_str(&value.to_string()).unwrap_or(Value::Null)
}

impl StModel {
    /// The model config, parsed from `brain.config` (or `Null` if absent).
    pub fn config(&self) -> Value {
        self.metadata
            .get(CONFIG_KEY)
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or(Value::Null)
    }

    /// The model card, if one was stored.
    pub fn card(&self) -> Option<ModelCard> {
        ModelCard::from_metadata(&self.metadata)
    }
}

/// Decode a safetensors `TensorView` byte buffer of the given dtype to fp32.
fn decode(dtype: safetensors::Dtype, raw: &[u8]) -> Result<Vec<f32>, String> {
    Ok(match dtype {
        safetensors::Dtype::F32 => raw
            .as_chunks::<4>().0.iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        safetensors::Dtype::F16 => raw
            .as_chunks::<2>().0.iter()
            .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        safetensors::Dtype::BF16 => raw
            .as_chunks::<2>().0.iter()
            .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        other => return Err(format!("st: unsupported dtype {other:?}")),
    })
}

/// Parse a safetensors byte buffer into fp32 tensors + metadata
/// (`load_safetensors` reads the file first).
pub fn parse_safetensors(bytes: &[u8]) -> Result<StModel, String> {
    let st = safetensors::SafeTensors::deserialize(bytes).map_err(|e| format!("st: {e}"))?;
    let (mut tensors, mut shapes) = (HashMap::new(), HashMap::new());
    for (name, view) in st.tensors() {
        shapes.insert(name.clone(), view.shape().to_vec());
        tensors.insert(name, decode(view.dtype(), view.data())?);
    }
    let (_, meta) = safetensors::SafeTensors::read_metadata(bytes).map_err(|e| format!("st: {e}"))?;
    let metadata = meta
        .metadata()
        .clone()
        .map(|m| m.into_iter().collect())
        .unwrap_or_default();
    Ok(StModel { tensors, metadata, shapes })
}

/// Read a safetensors file from disk into fp32 tensors + metadata.
///
/// The result is what it always was: every tensor, decoded, in host memory.
/// How it gets there is not. The file is **mapped and streamed** - decode one
/// tensor, then tell the kernel it may drop that tensor's pages - rather than
/// read into an owned buffer and decoded out of it.
///
/// Both parts of that matter, and they fix different costs:
///
/// - `std::fs::read` put a whole second copy of the file on the **heap**,
///   live at the same time as every decoded tensor. On a box with no swap,
///   anonymous memory is the copy that cannot be reclaimed under pressure.
/// - Mapping alone does not fix the process's **resident** size, because
///   touching a mapping faults its pages in and they count. The mapping is
///   pre-faulted whole ([`crate::mmap::MmapSafetensors::open_populated`]), and
///   releasing each tensor's range once it has been decoded shrinks it as the
///   decoded copy grows, so the file and its decoded tensors are never both
///   fully resident.
///
/// Byte-identical to the eager route: [`crate::mmap::MmapSafetensors`]
/// decodes the same dtypes from the same bytes, `MADV_DONTNEED` on a
/// read-only mapping loses nothing (dropped pages re-fault from the file),
/// and the release happens only after the tensor has been decoded.
pub fn load_safetensors(path: &str) -> io::Result<StModel> {
    // `open_populated`, not `open`: every tensor in the file is about to be
    // decoded (the loop below), so the mapping should be pre-faulted in one
    // bulk kernel readahead rather than one page at a time as the parallel
    // decode below touches it - see that constructor's own doc.
    let m = crate::mmap::MmapSafetensors::open_populated(path)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let mut tensors = HashMap::with_capacity(m.names().len());
    let mut shapes = HashMap::with_capacity(m.names().len());
    for name in m.names() {
        let shape = m.shape(name).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("st: '{name}' has no shape in the header")))?;
        shapes.insert(name.clone(), shape.to_vec());
        let data = m
            .tensor_f32(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("st: '{name}' vanished between names() and tensor_f32()")))?;
        tensors.insert(name.clone(), data);
        m.advise_dontneed_tensor(name);
    }
    Ok(StModel { tensors, metadata: m.metadata().clone(), shapes })
}

/// Rewrite a serialised file's header with its keys in sorted order.
///
/// `safetensors` writes `__metadata__` straight out of the `HashMap` it is
/// handed, and a `HashMap`'s iteration order differs between instances, so
/// two saves of identical content differ in their bytes. Anything that
/// compares two checkpoints, hashes one for content addressing, or claims a
/// training run reproduces would then be answering about key order rather
/// than about content.
///
/// The keys and values are unchanged, so the re-serialised header is no
/// longer than the original and the remaining room is the space padding
/// `safetensors` already uses. A header that somehow does not fit is left
/// exactly as written: a correct file with an arbitrary key order beats a
/// corrupted one.
fn canonical_header(mut out: Vec<u8>) -> io::Result<Vec<u8>> {
    let Some(len_bytes) = out.get(..8) else { return Ok(out) };
    let claimed = u64::from_le_bytes(len_bytes.try_into().expect("8 bytes"));
    let Ok(n) = crate::safetensors::validate_header_len("serialised checkpoint", claimed, out.len() as u64) else { return Ok(out) };
    let header = &out[8..8 + n];
    // `serde_json::Map` is a `BTreeMap` unless `preserve_order` is on, which
    // this workspace deliberately leaves off, so parsing and re-emitting
    // sorts the keys.
    let parsed: serde_json::Value =
        serde_json::from_slice(header).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("st: header: {e}")))?;
    let mut sorted = serde_json::to_vec(&parsed).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("st: header: {e}")))?;
    if sorted.len() > n {
        return Ok(out);
    }
    sorted.resize(n, b' ');
    out[8..8 + n].copy_from_slice(&sorted);
    Ok(out)
}

/// Write tensors as F32 safetensors. `config` is stored under `brain.config`
/// and `card` (if any) via [`ModelCard::to_metadata`]. The write is atomic
/// and durable: a temporary file is written and fsynced, renamed over `path`,
/// and the directory is fsynced where the platform allows (see
/// [`write_durable`]), mirroring the custom-format `save`.
pub fn save_safetensors(
    path: &str,
    tensors: &[(String, Vec<u64>, Vec<f32>)],
    config: &Value,
    card: Option<&ModelCard>,
) -> io::Result<()> {
    let mut meta: BTreeMap<String, String> = BTreeMap::new();
    meta.insert(CONFIG_KEY.to_string(), serde_json::to_string(config)?);
    if let Some(c) = card {
        meta.extend(c.to_metadata());
    }
    save_safetensors_with_metadata(path, tensors, meta)
}

/// Write tensors as F32 safetensors under exactly the given `__metadata__`
/// map: for a format whose header carries its own keys instead of brain's
/// `brain.config` / card. Same canonical header and atomic write as
/// [`save_safetensors`], which is this function with brain's keys.
pub fn save_safetensors_with_metadata(
    path: &str,
    tensors: &[(String, Vec<u64>, Vec<f32>)],
    metadata: BTreeMap<String, String>,
) -> io::Result<()> {
    let meta: HashMap<String, String> = metadata.into_iter().collect();

    // Own the little-endian byte buffers so the borrowed TensorViews outlive
    // serialize.
    let mut bufs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(tensors.len());
    for (name, shape, data) in tensors {
        let mut b = Vec::with_capacity(data.len() * 4);
        for v in data {
            b.extend_from_slice(&v.to_le_bytes());
        }
        bufs.push((name.clone(), shape.iter().map(|&d| d as usize).collect(), b));
    }
    let views: Vec<(&str, safetensors::tensor::TensorView)> = bufs
        .iter()
        .map(|(name, shape, b)| {
            let v = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), b)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("st: {e}")))?;
            Ok((name.as_str(), v))
        })
        .collect::<io::Result<_>>()?;
    let out = safetensors::serialize(views, Some(meta))
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("st: {e}")))?;
    let out = canonical_header(out)?;

    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    write_durable(std::path::Path::new(path), &out)
}

/// Replace `path` with `bytes` so that a crash or a power loss leaves either
/// the previous file or the whole new one, never a short file under the name:
/// a temporary beside it, synced, renamed over it, then the directory synced.
/// The temporary is per-process: several ranks of one job may write the same
/// path (their replicas are bit-identical), and a shared temporary would let
/// them interleave into a corrupt file before the rename.
pub fn write_durable(path: &std::path::Path, bytes: &[u8]) -> io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}.tmp", std::process::id()));
    let tmp = std::path::PathBuf::from(tmp);
    {
        let mut file = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        file.write_all(bytes)?;
        file.into_inner().map_err(std::io::IntoInnerError::into_error)?.sync_all()?;
    }
    durable_rename(&tmp, path)
}

/// Rename a fully written and synced temporary into place, then sync the
/// directory so the rename itself survives a power loss: before it, a crash
/// leaves the previous file; after it, the new one, never a short file under
/// the final name. The caller syncs the temporary's data first. The directory
/// sync is best-effort (not every platform or file system can open one).
pub(crate) fn durable_rename(tmp: &std::path::Path, path: &std::path::Path) -> io::Result<()> {
    std::fs::rename(tmp, path)?;
    if let Some(parent) = path.parent() {
        let dir = if parent.as_os_str().is_empty() { std::path::Path::new(".") } else { parent };
        if let Ok(d) = std::fs::File::open(dir) {
            d.sync_all().ok();
        }
    }
    Ok(())
}

/// Read only the leading `[u64 len][JSON header]` of a safetensors file, never
/// the tensor blob: the header's byte length and its parsed JSON. The length
/// prefix is validated against the file's size before anything is allocated.
fn read_header(path: &str) -> io::Result<(u64, Value)> {
    let mut file = std::fs::File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut len_bytes = [0u8; 8];
    file.read_exact(&mut len_bytes)?;
    let hlen = crate::safetensors::validate_header_len(path, u64::from_le_bytes(len_bytes), file_len)?;
    let mut hbytes = vec![0u8; hlen];
    file.read_exact(&mut hbytes)?;
    let header = serde_json::from_slice(&hbytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok((hlen as u64, header))
}

/// Read the `__metadata__` map from a safetensors header without loading tensors.
pub fn read_metadata(path: &str) -> io::Result<BTreeMap<String, String>> {
    let (_, header) = read_header(path)?;
    let mut out = BTreeMap::new();
    if let Some(obj) = header.get("__metadata__").and_then(|m| m.as_object()) {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                out.insert(k.clone(), s.to_string());
            }
        }
    }
    Ok(out)
}

/// Read the [`ModelCard`] from a safetensors header without loading tensors.
pub fn read_card(path: &str) -> io::Result<Option<ModelCard>> {
    Ok(ModelCard::from_metadata(&read_metadata(path)?))
}

/// The byte offset a safetensors file's declared tensor data must extend to:
/// the `[8-byte len][JSON header]` prefix plus the furthest tensor's
/// `data_offsets[1]` (offsets are relative to the end of the header, per the
/// safetensors format). Reads only the length prefix and header JSON via
/// `read_exact` - never touches a tensor's own bytes - so it stays cheap even
/// on a multi-gigabyte file and, unlike opening the file as a full
/// [`crate::mmap::MmapSafetensors`], succeeds on a file truncated partway
/// through the tensor blob (the case this exists to detect).
pub fn declared_data_extent(path: &str) -> io::Result<u64> {
    let (hlen, header) = read_header(path)?;
    let obj = header.as_object().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "st: header not an object"))?;
    let mut max_end: u64 = 0;
    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        if let Some(end) = meta.get("data_offsets").and_then(|o| o.as_array()).and_then(|a| a.get(1)).and_then(|v| v.as_u64()) {
            max_end = max_end.max(end);
        }
    }
    Ok(8 + hlen + max_end)
}

/// Sum tensor element counts from a safetensors header without loading tensors.
pub fn param_count_from_header(path: &str) -> io::Result<u64> {
    let (_, header) = read_header(path)?;
    let obj = header
        .as_object()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "st: header not an object"))?;
    let mut total: u64 = 0;
    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        let mut n: u64 = 1;
        if let Some(shape) = meta.get("shape").and_then(|s| s.as_array()) {
            for d in shape {
                n *= d.as_u64().unwrap_or(0);
            }
            total += n;
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> String {
        std::env::temp_dir()
            .join(format!("brain-st-{}-{}.safetensors", name, std::process::id()))
            .to_str()
            .unwrap()
            .to_string()
    }

    /// The same tensors and the same card must produce the same file. The
    /// metadata goes through a `HashMap`, whose iteration order differs per
    /// instance, so without canonicalising the header two identical saves
    /// differ in their bytes - and every control that compares two artefacts
    /// for equality, every content hash and every reproducibility claim over
    /// a checkpoint would then be answering about key order rather than
    /// about content.
    #[test]
    fn the_same_content_saved_twice_is_the_same_bytes() {
        let tensors = vec![
            ("b.weight".to_string(), vec![2u64, 2], vec![1.0f32, 2.0, 3.0, 4.0]),
            ("a.weight".to_string(), vec![2u64], vec![5.0f32, 6.0]),
        ];
        let cfg = serde_json::json!({"rank": 4, "alpha": 8.0});
        let (p1, p2) = (scratch("canon-1"), scratch("canon-2"));
        save_safetensors(&p1, &tensors, &cfg, Some(&sample_card())).expect("save");
        save_safetensors(&p2, &tensors, &cfg, Some(&sample_card())).expect("save");
        let (a, b) = (std::fs::read(&p1).expect("read"), std::fs::read(&p2).expect("read"));
        assert_eq!(a, b, "two saves of the same content must be the same bytes");

        // And the file is still a safetensors file with its metadata intact,
        // rather than one that only happens to compare equal.
        let back = load_safetensors(&p1).expect("load");
        assert!(back.card().is_some(), "the card survives canonicalisation");
        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_file(&p2);
    }

    fn sample_card() -> ModelCard {
        ModelCard {
            adapter: Some(Adapter {
                kind: "lora".into(),
                rank: Some(16),
                base: Some("qwen3".into()),
                alpha: Some(32.0),
                targets: Some(vec!["wq".into(), "wk".into(), "wv".into(), "wo".into()]),
                dataset_id: Some("sha256:abc123".into()),
                per_target: None, modules_to_save: None,
            }),
            capabilities: vec!["text".into(), "chat".into()],
            modalities: Some(Modalities { input: vec!["text".into()], output: vec!["text".into()] }),
            context_length: Some(32768),
            param_count: Some(600_000_000),
            license: Some("apache-2.0".into()),
            architecture: Some("qwen3".into()),
            default_params: Some(serde_json::json!({"temperature": 0.7})),
            ..ModelCard::new("qwen3-0.6b", "qwen")
        }
    }

    #[test]
    fn old_card_json_without_vendor_repo_fields_still_deserializes() {
        // Exactly what a card written before vendor/repo/revision/source_repo
        // existed looks like on disk -- none of those four keys present.
        let old = serde_json::json!({
            "schema_version": 1,
            "id": "qwen3-0.6b",
            "family": "qwen",
        });
        let card: ModelCard = serde_json::from_value(old).expect("additive fields must not break old cards");
        assert_eq!(card.id, "qwen3-0.6b");
        assert_eq!(card.vendor, None);
        assert_eq!(card.repo, None);
        assert_eq!(card.revision, None);
        assert_eq!(card.source_repo, None);
    }

    #[test]
    fn for_ref_populates_vendor_repo_quant_and_mirrors_into_metadata() {
        let card = ModelCard::for_ref("Qwen/Qwen3-0.6B-Q8_0", "Qwen", "Qwen3-0.6B", Some("Q8_0"), "qwen");
        assert_eq!(card.id, "Qwen/Qwen3-0.6B-Q8_0");
        assert_eq!(card.vendor.as_deref(), Some("Qwen"));
        assert_eq!(card.repo.as_deref(), Some("Qwen3-0.6B"));
        assert_eq!(card.quant.as_deref(), Some("Q8_0"));

        let meta = card.to_metadata();
        assert_eq!(meta.get("vendor").map(String::as_str), Some("Qwen"));
        assert_eq!(meta.get("repo").map(String::as_str), Some("Qwen3-0.6B"));
        // brain.card round-trips the full struct, including the new fields.
        let roundtrip = ModelCard::from_metadata(&meta).unwrap();
        assert_eq!(roundtrip, card);
    }

    #[test]
    fn old_card_json_without_training_field_still_deserializes() {
        // Exactly what a card written before P16's `training` field existed
        // looks like on disk -- the key is simply absent.
        let old = serde_json::json!({
            "schema_version": 1,
            "id": "qwen3-0.6b",
            "family": "qwen",
        });
        let card: ModelCard = serde_json::from_value(old).expect("additive `training` field must not break old cards");
        assert_eq!(card.training, None);
    }

    #[test]
    fn model_card_round_trips_with_training_provenance_set() {
        let mut card = sample_card();
        card.training = Some(TrainingProvenance {
            code_revision: "abc1234-dirty".into(),
            regime: "grpo".into(),
            seed: data::rng::random_seed(),
            hyperparams: serde_json::json!({"lr": 1e-4, "kl_coeff": 0.1}),
            environment: "gpu/wgpu".into(),
            gate: Some(GateOutcome {
                decision: "promote".into(),
                p_value: 0.01,
                effect_size: 0.12,
                anchor_delta: -0.01,
                entropy_ratio: 0.97,
            }),
            trained_from: Some("qwen3-0.6b-cycle-3".into()),
            base_digest: Some("sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".into()),
            cycle: 4,
            run: None,
        });

        let meta = card.to_metadata();
        let roundtrip = ModelCard::from_metadata(&meta).expect("training-bearing card must round-trip");
        assert_eq!(roundtrip, card);
        assert_eq!(roundtrip.training.as_ref().unwrap().code_revision, "abc1234-dirty");
    }

    #[test]
    fn f32_roundtrip() {
        let p = scratch("f32");
        let cfg = serde_json::json!({"d_model": 8, "n_layers": 1});
        let tensors = vec![
            ("a".to_string(), vec![2u64, 2], vec![1.0f32, -2.5, 3.25, 4.0]),
            ("b".to_string(), vec![3u64], vec![0.1f32, 0.2, 0.3]),
        ];
        save_safetensors(&p, &tensors, &cfg, None).unwrap();
        let m = load_safetensors(&p).unwrap();
        assert_eq!(m.tensors["a"], vec![1.0, -2.5, 3.25, 4.0]);
        assert_eq!(m.tensors["b"], vec![0.1, 0.2, 0.3]);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn config_roundtrip() {
        let p = scratch("cfg");
        let cfg = serde_json::json!({"d_model": 8, "n_layers": 2, "name": "x"});
        save_safetensors(&p, &[("w".to_string(), vec![1], vec![1.0f32])], &cfg, None).unwrap();
        let m = load_safetensors(&p).unwrap();
        assert_eq!(m.config(), cfg);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn card_metadata_roundtrip() {
        let card = sample_card();
        let meta = card.to_metadata();
        // Mirrored flat keys are present alongside the JSON source of truth.
        assert_eq!(meta["id"], "qwen3-0.6b");
        assert_eq!(meta["family"], "qwen");
        assert_eq!(meta["architecture"], "qwen3");
        assert_eq!(meta["param_count"], "600000000");
        assert_eq!(ModelCard::from_metadata(&meta).unwrap(), card);
    }

    #[test]
    fn card_file_roundtrip_via_load() {
        let p = scratch("card");
        let card = sample_card();
        let cfg = serde_json::json!({"d_model": 4});
        save_safetensors(&p, &[("w".to_string(), vec![2], vec![1.0f32, 2.0])], &cfg, Some(&card))
            .unwrap();
        let m = load_safetensors(&p).unwrap();
        assert_eq!(m.card().unwrap(), card);
        assert_eq!(m.config(), cfg);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn read_card_and_metadata_without_tensors() {
        let p = scratch("hdr");
        let card = sample_card();
        let cfg = serde_json::json!({"d_model": 4});
        let big = vec![7.0f32; 4096]; // a blob big enough to notice if it were read
        save_safetensors(&p, &[("w".to_string(), vec![4096], big)], &cfg, Some(&card)).unwrap();

        let meta = read_metadata(&p).unwrap();
        assert_eq!(meta["id"], "qwen3-0.6b");
        assert!(meta.contains_key(CARD_KEY));
        assert!(meta.contains_key(CONFIG_KEY));
        assert_eq!(read_card(&p).unwrap().unwrap(), card);
        assert_eq!(param_count_from_header(&p).unwrap(), 4096);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn save_with_metadata_writes_exactly_the_given_keys() {
        let p = scratch("exact-meta");
        let meta = BTreeMap::from([("format".to_string(), "other".to_string()), ("step".to_string(), "7".to_string())]);
        save_safetensors_with_metadata(&p, &[("w".to_string(), vec![2], vec![1.0f32, 2.0])], meta.clone()).unwrap();
        assert_eq!(read_metadata(&p).unwrap(), meta, "no brain.config or card keys are added");
        assert_eq!(load_safetensors(&p).unwrap().tensors["w"], vec![1.0, 2.0]);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn f16_and_bf16_decode() {
        // Hand-build a safetensors with one F16 and one BF16 tensor.
        let f16 = [half::f16::from_f32(1.0), half::f16::from_f32(-2.5)];
        let bf16 = [half::bf16::from_f32(1.0), half::bf16::from_f32(-4.0)];
        let mut f16b = Vec::new();
        for v in f16 {
            f16b.extend_from_slice(&v.to_le_bytes());
        }
        let mut bf16b = Vec::new();
        for v in bf16 {
            bf16b.extend_from_slice(&v.to_le_bytes());
        }
        let a = safetensors::tensor::TensorView::new(safetensors::Dtype::F16, vec![2], &f16b).unwrap();
        let b =
            safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![2], &bf16b).unwrap();
        let bytes = safetensors::serialize(
            vec![("a".to_string(), a), ("b".to_string(), b)],
            None,
        )
        .unwrap();

        let m = parse_safetensors(&bytes).unwrap();
        assert_eq!(m.tensors["a"], vec![1.0, -2.5]);
        assert_eq!(m.tensors["b"], vec![1.0, -4.0]);
    }

    /// `declared_data_extent` must report the same extent whether or not the
    /// tensor bytes it describes still exist on disk - proof it reads only
    /// the `[len][json]` header, never the blob. Truncating right at the
    /// header boundary leaves zero tensor bytes in the file at all, so an
    /// unchanged, correct answer is only possible without reading past it.
    #[test]
    fn declared_data_extent_matches_a_whole_file_and_survives_truncation_to_the_header_boundary() {
        let path = scratch("extent");
        save_safetensors(&path, &[("w".to_string(), vec![4], vec![1.0, 2.0, 3.0, 4.0])], &serde_json::json!({}), None).unwrap();

        let actual = std::fs::metadata(&path).unwrap().len();
        let declared = declared_data_extent(&path).unwrap();
        assert_eq!(declared, actual, "an intact file's declared extent must equal its real size");

        let data_start = declared - 4 * 4; // one F32 tensor of 4 elements: 4 bytes/elem
        let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(data_start).unwrap();
        drop(f);
        let declared_after_truncation = declared_data_extent(&path).unwrap();
        assert_eq!(declared_after_truncation, declared, "header-only truncation must not change the computed extent");

        std::fs::remove_file(&path).ok();
    }
}
