// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for delivering fine-tuned and edited checkpoints in the format their
// release ships in, for its clients. If your team needs expertise in checkpoint formats and model delivery then you
// can procure our services by sending an email to info@swedishembedded.com.

//! A trained or edited Qwen4 written back as a release directory ([`export`]): what `brain serve`, the importer and the
//! trainer open as a base.
//!
//! The text tensors the trainer holds are written in the release's own encoding (`model.safetensors`, the BF16
//! layout); every other tensor of the base (the N-gram tables, the derived buffers, the MTP head, the vision tower) is
//! copied as stored (`model-frozen.safetensors`); an index names the file of each. The integer buffers are derived
//! from the configuration and not written.
//!
//! An FP8 base is exported as a BF16 release, never as an FP8 one: the trained text is written BF16 (an FP8 grid
//! cannot hold a trained value), so the tensors the FP8 release stores in another encoding or under other names (the
//! MTP head's experts, the N-gram tables) are decoded and written BF16 in the BF16 layout's names as well, one stored
//! tensor at a time and grouped into bounded files ([`CONVERTED_PREFIX`]). That is a change of dtype for those
//! tensors (FP8 to BF16, never f32 on disk): a BF16 value is not always the FP8 value times its scale. Every other tensor
//! of the base is copied as stored.

use std::collections::HashMap;
use std::path::Path;

use checkpoint::packed::{BoundedWorkspace, CodecRegistry, LoadConfig, LoadPolicy, Loader, MemoryBudget, PackedReader, PackedTensorReader, QuantEncoding};

use super::finetune::{stored_dtype, stored_tensors};
use super::params::{held_params, load, Params};
use crate::config::Qwen4Config;
use crate::import::{open_dir, ImportScope, Qwen4Source};
use crate::manifest::{Entry, Layout, Manifest, Origin, Site, StoredDtype, Trainability};
use crate::weights::Weights;

/// The file holding the text tensors.
pub const WEIGHTS_FILE: &str = "model.safetensors";
/// The file holding the base's frozen tensors, as stored.
pub const FROZEN_FILE: &str = "model-frozen.safetensors";
/// The stored name whose presence marks the BF16 layout (fused routed experts).
const FUSED_EXPERTS: &str = "model.language_model.layers.0.mlp.experts.gate_up_proj";
/// Host staging the conversions may hold at once.
const STAGING_BYTES: u64 = 64 << 20;
/// The prefix of the files that hold an FP8 base's tensors decoded to BF16.
pub const CONVERTED_PREFIX: &str = "model-converted-";
/// The f32 elements one converted file is staged from at most (a stored tensor larger than this is a file of its own).
const CONVERTED_GROUP_ELEMS: u64 = 256 << 20;

/// What a cancelled export answers.
fn cancelled() -> String {
    capability::failure::CANCELLED.to_string()
}

/// The text tensors of `trained`, in the stored convention: a release directory read through the importer, or a file
/// of stored names ([`super::finetune::Qwen4Train::save_stored`]) read as it is.
fn text_params(cfg: &Qwen4Config, trained: &Path) -> Result<Params<f32>, String> {
    if trained.is_dir() {
        let source = open_dir(trained, cfg, ImportScope::default()).map_err(|e| format!("{}: {e}", trained.display()))?;
        return load(cfg, &source);
    }
    let name = trained.to_str().ok_or_else(|| format!("{}: not a UTF-8 path", trained.display()))?;
    let stored: HashMap<String, Vec<f32>> = checkpoint::safetensors::read(name).map_err(|e| format!("{name}: {e}"))?.into_iter().map(|t| (t.name, t.data)).collect();
    let manifest = Manifest::from_config(cfg, Layout::Bf16)?;
    let mut tensors = std::collections::BTreeMap::new();
    for (canonical, _, _) in held_params(cfg)? {
        let e = manifest.entries().iter().find(|e| e.canonical == canonical).ok_or_else(|| format!("qwen4exp: no manifest entry {canonical}"))?;
        let values = match &e.origin {
            Origin::Stored(s) => stored.get(s).cloned(),
            Origin::Slice { stored: s, elems } => stored.get(s).map(|v| v[elems.start as usize..elems.end as usize].to_vec()),
            Origin::Buffer { .. } => None,
        };
        tensors.insert(canonical.clone(), values.ok_or_else(|| format!("{name}: no stored tensor for {canonical}"))?);
    }
    Ok(Params::new(tensors))
}

/// Fold the adapter file at `adapter` into `params` (`model::adapter::file::fold_adapter_into`, canonical site names).
fn fold(params: &Params<f32>, adapter: &Path) -> Result<Params<f32>, String> {
    let path = adapter.to_str().ok_or_else(|| format!("{}: not a UTF-8 path", adapter.display()))?;
    // A trained adapter names a pair against its site's stem (`model::adapter`'s spelling); an edit's pairs are named
    // against the stored weight (`<stem>.weight`). The parameters are keyed the way this file names its pairs.
    let reader = checkpoint::weightio::WeightReader::open(path).map_err(|e| format!("{path}: {e}"))?;
    let by_weight = reader.names().any(|n| n.contains(".weight.lora_"));
    let key = |n: &str| if by_weight { n.to_string() } else { n.strip_suffix(".weight").unwrap_or(n).to_string() };
    let mut tensors: HashMap<String, Vec<f32>> = params.iter().map(|(n, v)| (key(n), v.to_vec())).collect();
    model::adapter::file::fold_adapter_into(&mut tensors, path).map_err(|e| format!("qwen4exp: folding {path}: {e}"))?;
    let named = params.names().map(|n| {
        let values = tensors.remove(&key(n)).expect("every parameter was handed to the fold");
        (n.to_string(), values)
    });
    Ok(Params::new(named.collect()))
}

/// Write `out` as a release directory (module doc): the text of `trained` with `adapter` folded in, the frozen rest
/// of the base release in `base` (its integer buffers derived again when it is opened), its configuration and tokenizer files. `keep_going` is asked before each tensor
/// written; once it says no, nothing the export wrote is left behind and the answer is `Err(CANCELLED)`.
pub(crate) fn export(trained: &Path, base: &Path, out: &Path, adapter: Option<&Path>, keep_going: &mut dyn FnMut() -> bool) -> Result<(), String> {
    if !base.join("config.json").is_file() && crate::gguf::text_model_in(base).map_err(|e| e.to_string())?.is_some() {
        return Err(format!("{}: a GGUF release is not exported (a release of the trained model would be a converted copy of all its weights); an adapter trained over it is served folded into the release's own file (qwen4exp::train::Folded)", base.display()));
    }
    let config_text = std::fs::read_to_string(base.join("config.json")).map_err(|e| format!("{}: config.json: {e}", base.display()))?;
    let cfg = Qwen4Config::from_json_checked(&config_text).map_err(|e| format!("{}: {e}", base.display()))?;
    let base_reader = PackedReader::open(base)?;
    let base_names = base_reader.names();
    // The importer's reading of an FP8 base, which the tensors stored otherwise than the BF16 layout has them are
    // decoded through (the MTP head's experts are among them; the vision tower is stored as the BF16 layout has it).
    let fp8_source = if base_names.iter().any(|n| n == FUSED_EXPERTS) { None } else { Some(open_dir(base, &cfg, ImportScope { mtp: true, vision: false }).map_err(|e| format!("{}: {e}", base.display()))?) };
    let mut params = text_params(&cfg, trained)?;
    if let Some(adapter) = adapter {
        params = fold(&params, adapter)?;
    }
    if !keep_going() {
        return Err(cancelled());
    }
    let created = !out.exists();
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let release = BaseRelease { dir: base, reader: &base_reader, names: &base_names, config_text: &config_text, fp8_source: fp8_source.as_ref() };
    let written = write_release(&cfg, &params, &release, out, keep_going);
    if written.is_err() {
        for f in [WEIGHTS_FILE, FROZEN_FILE, STAGING_FILE, INDEX_FILE, "config.json"] {
            let _ = std::fs::remove_file(out.join(f));
        }
        remove_converted(out);
        if created {
            let _ = std::fs::remove_dir_all(out);
        }
    }
    written
}

/// The f32 text tensors before their conversion to the release's encoding.
const STAGING_FILE: &str = ".text-f32.safetensors";
const INDEX_FILE: &str = "model.safetensors.index.json";

/// The base release being exported from.
#[derive(Clone, Copy)]
struct BaseRelease<'a> {
    dir: &'a Path,
    reader: &'a PackedReader,
    /// The names the reader serves.
    names: &'a [String],
    config_text: &'a str,
    /// The importer's reading of the base, when it is an FP8 release.
    fp8_source: Option<&'a Qwen4Source>,
}

/// The configuration the exported release carries: the base's, without the FP8 declaration of a base that stored one,
/// which would describe tensors the BF16 release no longer holds.
fn released_config(config_text: &str, from_fp8: bool) -> Result<String, String> {
    if !from_fp8 {
        return Ok(config_text.to_string());
    }
    let mut config: serde_json::Value = serde_json::from_str(config_text).map_err(|e| format!("config.json: {e}"))?;
    if let Some(fields) = config.as_object_mut() {
        fields.remove("quantization_config");
    }
    serde_json::to_string_pretty(&config).map_err(|e| e.to_string())
}

/// Remove the converted files an export wrote.
fn remove_converted(out: &Path) {
    let Ok(entries) = std::fs::read_dir(out) else { return };
    for path in entries.filter_map(|e| e.ok().map(|e| e.path())) {
        if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(CONVERTED_PREFIX)) {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// The rows of the N-gram table shard `e`, read by row (a table is addressed by row and has no whole-tensor read).
fn table_shard(source: &Qwen4Source, e: &Entry) -> Result<Vec<f32>, String> {
    let Site::Layer(layer) = e.site else { return Err(format!("qwen4exp: {} is a table outside a decoder layer", e.canonical)) };
    let shard: u64 = e.canonical.split_once(".shard_").and_then(|(_, rest)| rest.split('.').next()).and_then(|i| i.parse().ok()).ok_or_else(|| format!("qwen4exp: {} names no shard", e.canonical))?;
    let rows: Vec<u64> = (shard * e.shape[0]..(shard + 1) * e.shape[0]).collect();
    source.ple_rows(layer as usize, &rows).map_err(|e| e.to_string())
}

/// The values of the stored tensor `name` of the BF16 layout, assembled from the canonical tensors of `source` that
/// make it up (a fused expert tensor from its experts, a gain from its applied value).
fn assemble_stored(manifest: &Manifest, source: &Qwen4Source, name: &str, numel: u64) -> Result<Vec<f32>, String> {
    let mut values = vec![0.0f32; numel as usize];
    let mut covered = 0u64;
    for e in manifest.entries() {
        let range = match &e.origin {
            Origin::Stored(s) if s == name => 0..numel,
            Origin::Slice { stored, elems } if stored == name => elems.clone(),
            _ => continue,
        };
        let mut v = if e.trainability == Trainability::Table { table_shard(source, e)? } else { source.tensor(&e.canonical)? };
        if e.zero_centered {
            v.iter_mut().for_each(|g| *g -= 1.0);
        }
        values[range.start as usize..range.end as usize].copy_from_slice(&v);
        covered += range.end - range.start;
    }
    if covered != numel {
        return Err(format!("qwen4exp: the base holds {covered} of the {numel} values of {name}"));
    }
    Ok(values)
}

/// The stored tensors of the BF16 layout that an FP8 base does not store as they are (another name, shape or dtype),
/// decoded from `source` and written BF16 into [`CONVERTED_PREFIX`] files of bounded size; the file of each name.
fn write_converted(manifest: &Manifest, source: &Qwen4Source, names: &[&crate::manifest::StoredTensor], out: &Path, keep_going: &mut dyn FnMut() -> bool) -> Result<Vec<(String, String)>, String> {
    let codecs = CodecRegistry::reference();
    let mut placed = Vec::new();
    let mut group: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let (mut elems, mut files) = (0u64, 0usize);
    let mut flush = |group: &mut Vec<(String, Vec<u64>, Vec<f32>)>, elems: &mut u64| -> Result<(), String> {
        if group.is_empty() {
            return Ok(());
        }
        files += 1;
        let file = format!("{CONVERTED_PREFIX}{files:05}.safetensors");
        let staging = out.join(STAGING_FILE);
        let staging_name = staging.to_str().ok_or_else(|| format!("{}: not a UTF-8 path", staging.display()))?;
        checkpoint::st::save_safetensors(staging_name, group, &serde_json::json!({}), None).map_err(|e| format!("{staging_name}: {e}"))?;
        let staged = PackedReader::open(&staging)?;
        let requests: Vec<(String, LoadPolicy)> = group
            .iter()
            .map(|(name, _, _)| (name.clone(), if stored_dtype(manifest, name) == Some(StoredDtype::Bf16) { LoadPolicy::Convert(QuantEncoding::bf16()) } else { LoadPolicy::Preserve }))
            .collect();
        let loader = Loader { reader: &staged, codecs: &codecs, workspace: BoundedWorkspace::new(MemoryBudget::new(STAGING_BYTES, 0)), config: LoadConfig::default() };
        let converted = checkpoint::packed::convert_to_file_while(&loader, &requests, &out.join(&file), &serde_json::json!({}), keep_going);
        drop(staged);
        let _ = std::fs::remove_file(&staging);
        converted?.ok_or_else(cancelled)?;
        placed.extend(group.drain(..).map(|(name, _, _)| (name, file.clone())));
        *elems = 0;
        Ok(())
    };
    for t in names {
        let numel = t.shape.iter().product::<u64>();
        if elems > 0 && elems + numel > CONVERTED_GROUP_ELEMS {
            flush(&mut group, &mut elems)?;
        }
        group.push((t.name.clone(), t.shape.clone(), assemble_stored(manifest, source, &t.name, numel)?));
        elems += numel;
    }
    flush(&mut group, &mut elems)?;
    Ok(placed)
}

fn write_release(cfg: &Qwen4Config, params: &Params<f32>, base: &BaseRelease<'_>, out: &Path, keep_going: &mut dyn FnMut() -> bool) -> Result<(), String> {
    let BaseRelease { dir: base, reader: base_reader, names: base_names, config_text, fp8_source } = *base;
    let manifest = Manifest::from_config(cfg, Layout::Bf16)?;
    let text = stored_tensors(cfg, params)?;
    let staging = out.join(STAGING_FILE);
    let staging_name = staging.to_str().ok_or_else(|| format!("{}: not a UTF-8 path", staging.display()))?;
    checkpoint::st::save_safetensors(staging_name, &text, &serde_json::json!({}), None).map_err(|e| format!("{staging_name}: {e}"))?;
    let codecs = CodecRegistry::reference();
    let staged = PackedReader::open(&staging)?;
    let requests: Vec<(String, LoadPolicy)> = text
        .iter()
        .map(|(name, _, _)| {
            let policy = match stored_dtype(&manifest, name) {
                Some(StoredDtype::Bf16) => LoadPolicy::Convert(QuantEncoding::bf16()),
                _ => LoadPolicy::Preserve,
            };
            (name.clone(), policy)
        })
        .collect();
    let loader = Loader { reader: &staged, codecs: &codecs, workspace: BoundedWorkspace::new(MemoryBudget::new(STAGING_BYTES, 0)), config: LoadConfig::default() };
    let converted = checkpoint::packed::convert_to_file_while(&loader, &requests, &out.join(WEIGHTS_FILE), &serde_json::json!({}), keep_going);
    drop(staged);
    let _ = std::fs::remove_file(&staging);
    converted?.ok_or_else(cancelled)?;

    let written: std::collections::BTreeSet<&str> = text.iter().map(|(n, _, _)| n.as_str()).collect();
    // the integer buffers are derived from the configuration and not written (a release may omit them)
    let derived = |n: &str| manifest.stored().iter().any(|t| t.name == n && !t.required);
    // An FP8 base stores some tensors the BF16 layout has under another name, shape or dtype: those are decoded.
    let stored_in_base = |t: &crate::manifest::StoredTensor| fp8_source.is_none_or(|s| s.manifest().stored().iter().any(|b| b.name == t.name && b.dtype == t.dtype && b.shape == t.shape));
    let decoded: Vec<&crate::manifest::StoredTensor> = manifest.stored().iter().filter(|t| t.required && !written.contains(t.name.as_str()) && !stored_in_base(t)).collect();
    let decoded_names: std::collections::BTreeSet<&str> = decoded.iter().map(|t| t.name.as_str()).collect();
    let frozen: Vec<String> = if fp8_source.is_some() {
        manifest.stored().iter().filter(|t| t.required && !written.contains(t.name.as_str()) && !decoded_names.contains(t.name.as_str())).map(|t| t.name.clone()).collect()
    } else {
        base_names.iter().filter(|n| !written.contains(n.as_str()) && !derived(n)).cloned().collect()
    };
    let converted = match fp8_source {
        Some(source) => write_converted(&manifest, source, &decoded, out, keep_going)?,
        None => Vec::new(),
    };
    if !frozen.is_empty() {
        let requests: Vec<(String, LoadPolicy)> = frozen.iter().map(|n| (n.clone(), LoadPolicy::Preserve)).collect();
        let loader = Loader { reader: base_reader, codecs: &codecs, workspace: BoundedWorkspace::new(MemoryBudget::new(STAGING_BYTES, 0)), config: LoadConfig::default() };
        checkpoint::packed::convert_to_file_while(&loader, &requests, &out.join(FROZEN_FILE), &serde_json::json!({}), keep_going)?.ok_or_else(cancelled)?;
    }
    let weight_map: serde_json::Map<String, serde_json::Value> =
        written.iter().map(|n| (n.to_string(), serde_json::Value::from(WEIGHTS_FILE))).chain(frozen.iter().map(|n| (n.clone(), serde_json::Value::from(FROZEN_FILE)))).chain(converted.iter().map(|(n, f)| (n.clone(), serde_json::Value::from(f.as_str())))).collect();
    let index = serde_json::json!({ "metadata": {}, "weight_map": weight_map });
    std::fs::write(out.join(INDEX_FILE), serde_json::to_string_pretty(&index).map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", out.display()))?;
    std::fs::write(out.join("config.json"), released_config(config_text, fp8_source.is_some())?).map_err(|e| format!("{}: {e}", out.display()))?;
    for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json", "chat_template.jinja", "preprocessor_config.json"] {
        let from = base.join(f);
        if from.is_file() {
            std::fs::copy(&from, out.join(f)).map_err(|e| format!("{}: {e}", from.display()))?;
        }
    }
    let compat = base.join("tokenizer-compat");
    if compat.is_dir() {
        std::fs::create_dir_all(out.join("tokenizer-compat")).map_err(|e| format!("{}: {e}", out.display()))?;
        for entry in std::fs::read_dir(&compat).map_err(|e| format!("{}: {e}", compat.display()))? {
            let from = entry.map_err(|e| e.to_string())?.path();
            if from.is_file() {
                let to = out.join("tokenizer-compat").join(from.file_name().unwrap_or_default());
                std::fs::copy(&from, &to).map_err(|e| format!("{}: {e}", from.display()))?;
            }
        }
    }
    Ok(())
}

/// Write the checkpoint directory `src` (a release whose tensors are stored wider than the release stores them, an f32
/// reference dump) into `out` in the release's own encoding (the BF16 layout's dtypes), with its configuration: a
/// directory [`crate::import::open_dir`] opens. The derived integer buffers are left out.
pub fn encode_release(src: &Path, out: &Path) -> Result<(), String> {
    let config = std::fs::read_to_string(src.join("config.json")).map_err(|e| format!("{}: config.json: {e}", src.display()))?;
    let cfg = Qwen4Config::from_json_checked(&config).map_err(|e| format!("{}: {e}", src.display()))?;
    let manifest = Manifest::from_config(&cfg, Layout::Bf16)?;
    let reader = PackedReader::open(src)?;
    let requests: Vec<(String, LoadPolicy)> = reader
        .names()
        .into_iter()
        .filter_map(|n| {
            let stored = manifest.stored().iter().find(|t| t.name == n && t.required)?;
            let policy = if stored.dtype == StoredDtype::Bf16 { LoadPolicy::Convert(QuantEncoding::bf16()) } else { LoadPolicy::Preserve };
            Some((n, policy))
        })
        .collect();
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let codecs = CodecRegistry::reference();
    let loader = Loader { reader: &reader, codecs: &codecs, workspace: BoundedWorkspace::new(MemoryBudget::new(STAGING_BYTES, 0)), config: LoadConfig::default() };
    checkpoint::packed::convert_to_file(&loader, &requests, &out.join(WEIGHTS_FILE), &serde_json::json!({}))?;
    std::fs::write(out.join("config.json"), config).map_err(|e| format!("{}: {e}", out.display()))
}
