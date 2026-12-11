// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for serving quantized checkpoints exactly as their publisher stored them,
// with every tensor accounted for, for its clients. If your team needs expertise in model porting and inference
// engineering then you can procure our services by sending an email to info@swedishembedded.com.

//! The official Qwen4-35B-A3B GGUF release (llama.cpp's `qwen4exp`), served as stored.
//!
//! A release is three kinds of file, told apart by [`ArtifactKind::of_kv`]:
//!
//! - the text model, split over `-NNNNN-of-MMMMM.gguf` parts (`MmapGguf` opens any part and maps its siblings),
//!   `general.architecture = qwen4exp`, `block_count` the decoder depth;
//! - the multi-token-prediction head, also `qwen4exp`, carrying `nextn_predict_layers`, one block at index
//!   `block_count - 1` plus its own copy of the embedding and head;
//! - the vision projector, `general.architecture = clip`.
//!
//! Only the text model is read here: [`config_from_gguf`] reconstructs the configuration from the metadata,
//! [`plan`] maps every tensor to the canonical manifest and refuses the file when the two do not cover each other, and
//! [`GgufSource`] serves the canonical tensors in the encoding the file stores them in.
//!
//! The converter pre-applies math that the canonical form does not, and the source undoes each of it on read (each
//! was measured against the published BF16 checkpoint, see the ledger):
//!
//! - every zero-centred norm gain is stored applied (`1 + w`), where [`crate::weights::Weights`] serves gains as
//!   applied too, so nothing is added;
//! - `ssm_a` holds `-exp(A_log)`, and the value heads of the Gated DeltaNet leaves are stored group-major
//!   ([`gguf::GdnHeadOrder`]);
//! - matmuls that read one input are merged into one weight: `[down; inject]` for both gated residuals of a layer,
//!   `[qkv; z]` and `[beta; alpha]` for a Gated DeltaNet layer; the merged rows are cut by the canonical sizes;
//! - the PLE table is one `[rows, head_dim]` tensor (the checkpoint's shards concatenated), IQ4_NL in the official
//!   Q4_K release, and is only ever read a row at a time.

mod config;
pub(crate) mod plan;
mod source;

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use checkpoint::gguf::{GgufValue, MmapGguf};

pub use config::{config_from_gguf, config_from_kv, config_json_from_gguf};
pub use plan::{artifact_of_tensor, classify, plan, Class, Mapping, Plan, Source, TensorInfo, PLE_TABLE, PLE_TABLE_SCALE};
pub use source::GgufSource;

use crate::config::ConfigError;

/// Which file of a release a GGUF is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtifactKind {
    /// The decoder: every parameter of the text model.
    Text,
    /// The multi-token-prediction head, with its own copy of the embedding and head.
    Mtp,
    /// The vision projector (`mmproj-*.gguf`), a `clip` file.
    Mmproj,
}

impl fmt::Display for ArtifactKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ArtifactKind::Text => "text model",
            ArtifactKind::Mtp => "multi-token-prediction head",
            ArtifactKind::Mmproj => "vision projector",
        })
    }
}

impl ArtifactKind {
    /// The kind of file whose metadata is `kv`; an error for a file that is not part of a Qwen4 release. The
    /// architecture string is untrusted input (knowledge #64): it is matched exactly, never assumed.
    pub fn of_kv(kv: &BTreeMap<String, GgufValue>) -> Result<ArtifactKind, GgufError> {
        let architecture = kv.get("general.architecture").and_then(GgufValue::as_str).unwrap_or("");
        let declares = |key: &str| kv.get(&format!("{}.{key}", crate::GGUF_ARCHITECTURE)).and_then(GgufValue::as_u64);
        match architecture {
            crate::GGUF_ARCHITECTURE if declares("nextn_predict_layers").is_some_and(|n| n > 0) => Ok(ArtifactKind::Mtp),
            crate::GGUF_ARCHITECTURE => Ok(ArtifactKind::Text),
            "clip" => Ok(ArtifactKind::Mmproj),
            other => Err(GgufError::Metadata(format!("general.architecture is `{other}`, not a Qwen4 release file"))),
        }
    }
}

/// The text model of a GGUF release at `path`: the file itself when `path` is a `.gguf` file, else the one text model
/// among the directory's GGUF files (a split file by its first part; the multi-token-prediction head and the vision
/// projector beside it are not text models). `None` when `path` is neither, or the directory holds no text model; an
/// error when it holds more than one, or a file in it cannot be read.
pub fn text_model_in(path: &Path) -> Result<Option<PathBuf>, GgufError> {
    let is_gguf = |p: &Path| p.extension().is_some_and(|e| e == "gguf");
    if path.is_file() {
        return Ok(is_gguf(path).then(|| path.to_path_buf()));
    }
    let Ok(entries) = std::fs::read_dir(path) else { return Ok(None) };
    let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_file() && is_gguf(p)).collect();
    files.sort();
    let mut found = Vec::new();
    for file in files {
        let name = file.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if checkpoint::split::split_name(name, "gguf").is_some_and(|(_, part, _, _)| part != 1) {
            continue;
        }
        let mg = MmapGguf::open(&file.to_string_lossy()).map_err(|e| GgufError::Open(format!("{}: {e}", file.display())))?;
        if ArtifactKind::of_kv(mg.kv()).is_ok_and(|kind| kind == ArtifactKind::Text) {
            found.push(file);
        }
    }
    match found.len() {
        0 | 1 => Ok(found.pop()),
        n => Err(GgufError::Open(format!("{} holds {n} text models ({}); name the file", path.display(), found.iter().filter_map(|f| f.file_name()?.to_str()).collect::<Vec<_>>().join(", ")))),
    }
}

/// Why a GGUF was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufError {
    /// The file could not be opened or read.
    Open(String),
    /// A metadata key is missing, mistyped or contradicts another.
    Metadata(String),
    /// The metadata does not describe a valid Qwen4 configuration.
    Config(ConfigError),
    /// The file is a part of the release this reader does not serve.
    WrongArtifact { found: ArtifactKind },
    /// The file's tensors are not the configured text model. Each list is sorted.
    Coverage { missing: Vec<String>, unexpected: Vec<String>, mismatched: Vec<String> },
    /// A stored hash constant differs from the one the configuration derives.
    BufferMismatch { key: String, stored: Vec<i64>, derived: Vec<i64> },
    /// A tensor could not be decoded or read.
    Read(String),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn list(f: &mut fmt::Formatter<'_>, what: &str, names: &[String]) -> fmt::Result {
            const SHOWN: usize = 8;
            if names.is_empty() {
                return Ok(());
            }
            write!(f, "; {} {what}: {}", names.len(), names.iter().take(SHOWN).cloned().collect::<Vec<_>>().join(", "))?;
            if names.len() > SHOWN {
                write!(f, " and {} more", names.len() - SHOWN)?;
            }
            Ok(())
        }
        match self {
            GgufError::Open(m) | GgufError::Metadata(m) | GgufError::Read(m) => write!(f, "qwen4exp gguf: {m}"),
            GgufError::Config(e) => write!(f, "{e}"),
            GgufError::WrongArtifact { found } => write!(f, "qwen4exp gguf: this file is the {found}, not the text model"),
            GgufError::BufferMismatch { key, stored, derived } => write!(f, "qwen4exp gguf: {key} stores {stored:?}, the configuration derives {derived:?}"),
            GgufError::Coverage { missing, unexpected, mismatched } => {
                write!(f, "qwen4exp gguf: the file is not the configured text model")?;
                list(f, "missing", missing)?;
                list(f, "unexpected", unexpected)?;
                list(f, "of the wrong size", mismatched)
            }
        }
    }
}

impl std::error::Error for GgufError {}

impl From<ConfigError> for GgufError {
    fn from(e: ConfigError) -> GgufError {
        GgufError::Config(e)
    }
}
