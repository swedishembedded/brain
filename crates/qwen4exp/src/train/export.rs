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
//! from the configuration and not written. Only a base in the BF16 layout is
//! exported: an FP8 release stores its experts and tables in another set of names, which the BF16 text would not
//! replace.

use std::collections::HashMap;
use std::path::Path;

use checkpoint::packed::{BoundedWorkspace, CodecRegistry, LoadConfig, LoadPolicy, Loader, MemoryBudget, PackedReader, PackedTensorReader, QuantEncoding};

use super::finetune::{stored_dtype, stored_tensors};
use super::params::{held_params, load, Params};
use crate::config::Qwen4Config;
use crate::import::{open_dir, ImportScope};
use crate::manifest::{Layout, Manifest, Origin, StoredDtype};

/// The file holding the text tensors.
pub const WEIGHTS_FILE: &str = "model.safetensors";
/// The file holding the base's frozen tensors, as stored.
pub const FROZEN_FILE: &str = "model-frozen.safetensors";
/// The stored name whose presence marks the BF16 layout (fused routed experts).
const FUSED_EXPERTS: &str = "model.language_model.layers.0.mlp.experts.gate_up_proj";
/// Host staging the conversions may hold at once.
const STAGING_BYTES: u64 = 64 << 20;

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
    let config_text = std::fs::read_to_string(base.join("config.json")).map_err(|e| format!("{}: config.json: {e}", base.display()))?;
    let cfg = Qwen4Config::from_json_checked(&config_text).map_err(|e| format!("{}: {e}", base.display()))?;
    let base_reader = PackedReader::open(base)?;
    let base_names = base_reader.names();
    if !base_names.iter().any(|n| n == FUSED_EXPERTS) {
        return Err(format!("{}: an FP8 release is not exported (its experts and tables are stored under other names than the BF16 text written); train from the BF16 release", base.display()));
    }
    let mut params = text_params(&cfg, trained)?;
    if let Some(adapter) = adapter {
        params = fold(&params, adapter)?;
    }
    if !keep_going() {
        return Err(cancelled());
    }
    let created = !out.exists();
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let written = write_release(&cfg, &params, base, (&base_reader, &base_names), out, &config_text, keep_going);
    if written.is_err() {
        for f in [WEIGHTS_FILE, FROZEN_FILE, STAGING_FILE, INDEX_FILE, "config.json"] {
            let _ = std::fs::remove_file(out.join(f));
        }
        if created {
            let _ = std::fs::remove_dir_all(out);
        }
    }
    written
}

/// The f32 text tensors before their conversion to the release's encoding.
const STAGING_FILE: &str = ".text-f32.safetensors";
const INDEX_FILE: &str = "model.safetensors.index.json";

/// The base release's reader and the names it serves.
type BaseRelease<'a> = (&'a PackedReader, &'a [String]);

fn write_release(cfg: &Qwen4Config, params: &Params<f32>, base: &Path, (base_reader, base_names): BaseRelease<'_>, out: &Path, config_text: &str, keep_going: &mut dyn FnMut() -> bool) -> Result<(), String> {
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
    let frozen: Vec<String> = base_names.iter().filter(|n| !written.contains(n.as_str()) && !derived(n)).cloned().collect();
    if !frozen.is_empty() {
        let requests: Vec<(String, LoadPolicy)> = frozen.iter().map(|n| (n.clone(), LoadPolicy::Preserve)).collect();
        let loader = Loader { reader: base_reader, codecs: &codecs, workspace: BoundedWorkspace::new(MemoryBudget::new(STAGING_BYTES, 0)), config: LoadConfig::default() };
        checkpoint::packed::convert_to_file_while(&loader, &requests, &out.join(FROZEN_FILE), &serde_json::json!({}), keep_going)?.ok_or_else(cancelled)?;
    }
    let weight_map: serde_json::Map<String, serde_json::Value> =
        written.iter().map(|n| (n.to_string(), serde_json::Value::from(WEIGHTS_FILE))).chain(frozen.iter().map(|n| (n.clone(), serde_json::Value::from(FROZEN_FILE)))).collect();
    let index = serde_json::json!({ "metadata": {}, "weight_map": weight_map });
    std::fs::write(out.join(INDEX_FILE), serde_json::to_string_pretty(&index).map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", out.display()))?;
    std::fs::write(out.join("config.json"), config_text).map_err(|e| format!("{}: {e}", out.display()))?;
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
