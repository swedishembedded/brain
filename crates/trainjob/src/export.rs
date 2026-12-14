// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for shipping a fine-tuned model in the
// quantized file format a deployment runs, for its clients. If your team needs
// expertise in model export and weight quantization then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The `export` action: a checkpoint written as a quantized GGUF ([`brain::GgufExport`], what `brain quantize` runs),
//! published to the artifact store by digest. The checkpoint is a model of the model store (`base`, such as a merge
//! installed with `install_as`) or a checkpoint published by its manifest digest (`checkpoint_digest`, a `merge` or
//! `full_train` result), whose files are copied out of the store verified as `install_checkpoint` copies them. Only
//! safetensors weights are read. The conversion is host work: it streams one tensor at a time and takes no card.

use std::path::Path;

use capability::{ActionResult, ActionSpec, Invocation, Outcome, ParamSpec, ParamType, Progress};
use checkpoint::quantize::QuantizeSource;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::install::stage_checkpoint;
use crate::job::{self, store_failure, trainer_failure, JobEnv, Workdir, MAX_INPUT_BYTES};
use crate::store::{ArtifactStore, Digest};

/// The action's name.
pub const ACTION: &str = "export";
/// The most name patterns `keep` holds.
pub const MAX_KEEP_PATTERNS: usize = 64;
/// The longest name pattern of `keep`.
pub const MAX_KEEP_PATTERN_LEN: usize = 128;
/// The longest `arch`.
pub const MAX_ARCH_LEN: usize = 64;
/// The longest `name`.
pub const MAX_NAME_LEN: usize = 128;
/// What a conversion holds in host memory beside its largest tensor.
const HOST_OVERHEAD_BYTES: u64 = 256 << 20;
/// Host bytes per element of the largest tensor: its f32 values and, for a kept tensor, their f32 encoding.
const HOST_BYTES_PER_ELEMENT: u64 = 8;

/// What `export` is.
pub fn spec() -> ActionSpec {
    let tiers = brain::QuantTier::ALL.iter().map(|t| t.name().to_string()).collect();
    ActionSpec::new(ACTION, "write a checkpoint (a model of the model store, or one published by its manifest digest) as a quantized GGUF, published to the artifact store by digest: the conversion `brain quantize` runs")
        .training()
        .cancellable()
        .param(ParamSpec::new("base", ParamType::Str, "the checkpoint, a model of the server's model store, `<vendor>/<repo>` (a merge or full fine-tune installed with install_as, or any model whose weights are safetensors); exactly one of base and checkpoint_digest"))
        .param(ParamSpec::new("checkpoint_digest", ParamType::Str, "the checkpoint, as the blake3 digest of its manifest in the server's artifact store (the `checkpoint_digest` of a merge or full_train); exactly one of base and checkpoint_digest"))
        .param(ParamSpec::new("tier", ParamType::Enum(tiers), "the GGUF type every quantizable tensor is written at (a rank-2 tensor whose rows are whole blocks of the type); every other tensor is written as F32").default(json!(brain::QuantTier::Q8_0.name())))
        .param(ParamSpec::new("keep", ParamType::Str, &format!("never quantize a tensor whose name contains one of these comma-separated patterns (at most {MAX_KEEP_PATTERNS}, each 1 to {MAX_KEEP_PATTERN_LEN} printable characters)")))
        .param(ParamSpec::new("min_elems", ParamType::Int, "never quantize a tensor of fewer elements than this").default(json!(0)).min(0.0).max(capability::bounds::EXACT_INTEGER).step(1.0))
        .param(ParamSpec::new("arch", ParamType::Str, &format!("the GGUF's general.architecture (1 to {MAX_ARCH_LEN} lowercase letters, digits, `_`, `.`, `-`); default the architecture the checkpoint's config.json names, in its GGUF spelling")))
        .param(ParamSpec::new("name", ParamType::Str, &format!("the GGUF's general.name (1 to {MAX_NAME_LEN} printable characters); default the model id or the manifest digest")))
}

/// The settings, exactly the params the spec declares.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub base: Option<String>,
    pub checkpoint_digest: Option<String>,
    pub tier: String,
    pub keep: Option<String>,
    pub min_elems: u64,
    pub arch: Option<String>,
    pub name: Option<String>,
}

/// Where the checkpoint comes from.
#[derive(Debug, PartialEq, Eq)]
pub enum Checkpoint {
    /// A model of the model store, by its id.
    Model(String),
    /// A checkpoint of the artifact store, by its manifest's digest.
    Manifest(Digest),
}

/// A request that passed the spec and every check that needs no file.
#[derive(Debug)]
pub struct Request {
    pub checkpoint: Checkpoint,
    pub tier: brain::QuantTier,
    pub keep: Vec<String>,
    pub min_elems: usize,
    pub arch: Option<String>,
    pub name: Option<String>,
}

fn printable(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| !c.is_control())
}

impl Request {
    /// Reads the validated invocation `inv`: the checkpoint named exactly once, every text bounded and plain.
    pub fn from_invocation(inv: &Invocation) -> Result<Request, String> {
        let p: Params = serde_json::from_value(inv.params.clone()).map_err(|e| format!("{ACTION}: {e}"))?;
        if let Some(extra) = inv.blobs.keys().next() {
            return Err(format!("{ACTION}: the input blob \"{extra}\" is not an input of this action"));
        }
        let checkpoint = match (p.base, p.checkpoint_digest) {
            (Some(base), None) => Checkpoint::Model(base),
            (None, Some(digest)) => Checkpoint::Manifest(Digest::parse(&digest).map_err(|e| format!("{ACTION}: checkpoint_digest: {e}"))?),
            _ => return Err(format!("{ACTION}: name the checkpoint exactly once: as base or as checkpoint_digest")),
        };
        let tier = brain::QuantTier::parse(&p.tier).map_err(|e| format!("{ACTION}: tier: {e}"))?;
        let keep: Vec<String> = match &p.keep {
            Some(text) => text.split(',').map(str::to_string).collect(),
            None => Vec::new(),
        };
        if keep.len() > MAX_KEEP_PATTERNS || keep.iter().any(|k| !printable(k) || k.len() > MAX_KEEP_PATTERN_LEN) {
            return Err(format!("{ACTION}: keep is at most {MAX_KEEP_PATTERNS} comma-separated patterns, each 1 to {MAX_KEEP_PATTERN_LEN} printable characters"));
        }
        if let Some(arch) = &p.arch {
            if arch.is_empty() || arch.len() > MAX_ARCH_LEN || !arch.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || "_.-".contains(c)) || arch.starts_with('.') {
                return Err(format!("{ACTION}: arch is 1 to {MAX_ARCH_LEN} lowercase letters, digits, `_`, `.`, `-`, not starting with a dot"));
            }
        }
        if p.name.as_deref().is_some_and(|n| !printable(n) || n.len() > MAX_NAME_LEN) {
            return Err(format!("{ACTION}: name is 1 to {MAX_NAME_LEN} printable characters"));
        }
        let min_elems = usize::try_from(p.min_elems).map_err(|_| format!("{ACTION}: min_elems is out of range"))?;
        Ok(Request { checkpoint, tier, keep, min_elems, arch: p.arch, name: p.name })
    }
}

/// Whether a checkpoint of the files `names` (relative paths) holds safetensors weights an export reads: a shard index
/// or a `.safetensors` file that is not brain's own `*.brain.safetensors`.
fn holds_safetensors<'a>(mut names: impl Iterator<Item = &'a str>) -> bool {
    names.any(|n| n.ends_with(".safetensors.index.json") || (n.ends_with(".safetensors") && !n.ends_with(".brain.safetensors")))
}

fn not_safetensors() -> String {
    format!("{ACTION}: the checkpoint holds no safetensors weights (an export reads a checkpoint's safetensors files)")
}

/// The most elements of one tensor of `source`, as its header declares them (saturating: a header is the client's).
fn largest_tensor(source: &QuantizeSource) -> u64 {
    let manifest = source.manifest();
    manifest.tensor_names().iter().filter_map(|n| manifest.tensor_shape(n)).map(|s| s.iter().fold(1u64, |n, &d| n.saturating_mul(d as u64))).max().unwrap_or(0)
}

/// What an export of `request` holds in host memory, worked out from the checkpoint's headers: refused when it is not
/// there or holds no safetensors weights.
pub(crate) fn host_bytes(env: &JobEnv, request: &Request) -> Result<u64, String> {
    let store = env.store.as_ref().ok_or(format!("{ACTION}: this server has no artifact store (--artifact-store) to publish the GGUF to"))?;
    let largest = match &request.checkpoint {
        Checkpoint::Model(base) => {
            let dir = job::resolve_base(env.models_dir.as_deref(), base)?;
            largest_tensor(&open_model_dir(&dir)?)
        }
        Checkpoint::Manifest(digest) => {
            let files = crate::install::manifest_files(store, digest, ACTION)?;
            if !holds_safetensors(files.iter().map(|f| f.name.as_str())) {
                return Err(not_safetensors());
            }
            // Each shard's header, read where the store keeps it; the job verifies every byte when it copies them.
            let mut largest = 0;
            for file in files.iter().filter(|f| f.name.ends_with(".safetensors") && !f.name.ends_with(".brain.safetensors")) {
                let path = store.located(&file.digest, MAX_INPUT_BYTES).map_err(|e| store_failure(&e))?;
                let source = QuantizeSource::open(&path).map_err(|_| format!("{ACTION}: {} is not a safetensors file", file.name))?;
                largest = largest.max(largest_tensor(&source));
            }
            largest
        }
    };
    Ok(HOST_OVERHEAD_BYTES.saturating_add(HOST_BYTES_PER_ELEMENT.saturating_mul(largest)))
}

/// The checkpoint directory `dir` opened for conversion, refused when it holds no safetensors weights.
fn open_model_dir(dir: &Path) -> Result<QuantizeSource, String> {
    let names: Vec<String> = std::fs::read_dir(dir).map_err(|e| format!("{ACTION}: reading the checkpoint: {e}"))?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    if !holds_safetensors(names.iter().map(String::as_str)) {
        return Err(not_safetensors());
    }
    QuantizeSource::open(dir).map_err(|e| {
        eprintln!("brain train: {ACTION}: {e}");
        format!("{ACTION}: the checkpoint's weights could not be read")
    })
}

/// Runs the `export` job `inv`. Host work: it takes no card.
pub fn run(env: &JobEnv, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
    inv.cancel.check()?;
    let request = Request::from_invocation(inv)?;
    let store: &ArtifactStore = env.store.as_ref().ok_or(format!("{ACTION}: this server has no artifact store (--artifact-store) to publish the GGUF to"))?;
    let work = Workdir::create(env)?;
    let (dir, source_json, default_name) = match &request.checkpoint {
        Checkpoint::Model(base) => (job::resolve_base(env.models_dir.as_deref(), base)?, json!({"base": base}), base.clone()),
        Checkpoint::Manifest(digest) => {
            progress(Progress::event(0, 1, json!({"type": "stage", "stage": "staging the checkpoint", "phase": crate::observe::STAGING})));
            let dir = work.path().join("checkpoint");
            stage_checkpoint(store, digest, &work, &dir, &inv.cancel, ACTION)?;
            (dir, json!({"checkpoint_digest": digest.hex()}), digest.hex())
        }
    };
    open_model_dir(&dir)?;
    let mut export = brain::GgufExport::from_checkpoint(&dir).tier(request.tier).keep(&request.keep).min_elems(request.min_elems).name(request.name.clone().unwrap_or(default_name));
    if let Some(arch) = &request.arch {
        export = export.arch(arch.as_str());
    }
    if export.architecture().map_err(trainer_failure)?.is_none() {
        return Err(capability::failure::tag(capability::failure::FailureClass::InvalidRequest, format!("{ACTION}: the checkpoint names no architecture the registry knows; name the GGUF's architecture (arch)")));
    }
    progress(Progress::event(0, 1, json!({"type": "stage", "stage": "quantizing", "phase": crate::observe::MODEL_LOAD})));
    let out = work.path().join("export.gguf");
    let written = export
        .write(&out, &mut |p| {
            progress(Progress::step(p.index as u32 + 1, p.total as u32, "tensor"));
            !inv.cancel.is_cancelled()
        })
        .map_err(|e| match e {
            brain::Error::Cancelled => capability::failure::CANCELLED.to_string(),
            e => trainer_failure(e),
        })?;
    work.ensure_within_quota()?;
    let (digest, bytes) = store.publish(&written.path).map_err(|e| store_failure(&e))?;
    let report: Value = json!({
        "status": "completed",
        "objective": ACTION,
        "format": "gguf",
        "tier": request.tier.name(),
        "architecture": written.architecture,
        "artifact_digest": digest.hex(),
        "bytes": bytes,
        "tensors": written.report.rows.len(),
        "quantized": written.report.quantized(),
        "kept": written.report.kept(),
        "quantized_params": written.report.quantized_params(),
        "source": source_json,
    });
    let mut outcome = Outcome::new();
    outcome.outputs = report;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_safetensors_weights_are_read() {
        assert!(holds_safetensors(["config.json", "model.safetensors"].into_iter()));
        assert!(holds_safetensors(["model.safetensors.index.json"].into_iter()));
        assert!(!holds_safetensors(["config.json", "model.brain.safetensors"].into_iter()));
        assert!(!holds_safetensors(["pytorch_model.bin", "model.gguf"].into_iter()));
    }
}
