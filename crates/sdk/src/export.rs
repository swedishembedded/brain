// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for shipping a trained model in the
// quantized file format a deployment runs, for its clients. If your team needs
// expertise in checkpoint export and weight quantization then you can procure
// our services by sending an email to info@swedishembedded.com.

//! [`GgufExport`]: a checkpoint written as a quantized GGUF, the one pipeline `brain quantize` and the served `export`
//! job both run.
//!
//! ```no_run
//! let exported = brain::GgufExport::from_checkpoint("merged/").write("model-Q8_0.gguf".as_ref(), &mut |_| true)?;
//! # Ok::<(), brain::Error>(())
//! ```
//!
//! Each tensor's fate is decided by [`checkpoint::quantize`]'s structural rules plus the names the caller keeps at
//! full precision; the conversion streams one tensor at a time. The output's `general.architecture` is the one named,
//! else the source's own (a GGUF declares it), else the architecture registry's GGUF spelling of the checkpoint's
//! `config.json`.

use std::path::{Path, PathBuf};

pub use checkpoint::quantize::{Decision, Kept, Report as QuantizeReport, Row as QuantizeRow, Tier as QuantTier};
use checkpoint::quantize::{Policy, QuantizeSource};

use crate::{Error, Result};

/// A checkpoint to write as a quantized GGUF. See the module doc.
#[derive(Clone, Debug)]
pub struct GgufExport {
    source: PathBuf,
    tier: QuantTier,
    keep: Vec<String>,
    min_elems: usize,
    arch: Option<String>,
    name: Option<String>,
}

/// Where a running [`GgufExport::write`] is: the tensor just written, by index, of how many.
pub struct ExportProgress<'a> {
    pub index: usize,
    pub total: usize,
    pub row: &'a QuantizeRow,
}

/// What [`GgufExport::write`] wrote.
#[derive(Clone, Debug)]
pub struct GgufExported {
    pub path: PathBuf,
    /// The `general.architecture` the file declares.
    pub architecture: String,
    /// Every tensor and what was decided for it.
    pub report: QuantizeReport,
    /// The file's size.
    pub bytes: u64,
}

fn stem(path: &Path) -> String {
    path.file_stem().map_or_else(|| path.to_string_lossy().into_owned(), |s| s.to_string_lossy().into_owned())
}

impl GgufExport {
    /// An export of `source` (a checkpoint directory of safetensors, a safetensors file or a GGUF) at [`QuantTier::Q8_0`],
    /// keeping only what the structural rules keep.
    pub fn from_checkpoint(source: impl Into<PathBuf>) -> GgufExport {
        GgufExport { source: source.into(), tier: QuantTier::Q8_0, keep: Vec::new(), min_elems: 0, arch: None, name: None }
    }

    /// The tier every quantizable tensor is written at.
    pub fn tier(mut self, tier: QuantTier) -> GgufExport {
        self.tier = tier;
        self
    }

    /// Never quantize a tensor whose name contains one of `patterns`.
    pub fn keep<S: AsRef<str>>(mut self, patterns: &[S]) -> GgufExport {
        self.keep.extend(patterns.iter().map(|p| p.as_ref().to_string()));
        self
    }

    /// Never quantize a tensor of fewer than `min` elements.
    pub fn min_elems(mut self, min: usize) -> GgufExport {
        self.min_elems = min;
        self
    }

    /// The output's `general.architecture`, instead of the one the source tells.
    pub fn arch(mut self, arch: impl Into<String>) -> GgufExport {
        self.arch = Some(arch.into());
        self
    }

    /// The output's `general.name` (default: the source's file stem).
    pub fn name(mut self, name: impl Into<String>) -> GgufExport {
        self.name = Some(name.into());
        self
    }

    fn open(&self) -> Result<QuantizeSource> {
        QuantizeSource::open(&self.source).map_err(Error::Backend)
    }

    fn policy(&self) -> Policy {
        let keep: Vec<&str> = self.keep.iter().map(String::as_str).collect();
        Policy::new().min_elems(self.min_elems).never_quantize(&keep)
    }

    /// The architecture the output will declare, when it can be told: the one named, the source's own, or the
    /// registry's GGUF spelling of the architecture the checkpoint's `config.json` names.
    ///
    /// # Errors
    /// The source cannot be opened.
    pub fn architecture(&self) -> Result<Option<String>> {
        if let Some(arch) = &self.arch {
            return Ok(Some(arch.clone()));
        }
        if let Some(arch) = self.open()?.architecture() {
            return Ok(Some(arch));
        }
        let registered = self.source.is_dir().then(|| crate::study::arch_of_checkpoint(&self.source)).flatten();
        Ok(registered.and_then(|entry| brain_arch::ARCHS.iter().find(|a| a.id == entry.id)).map(|a| a.gguf.unwrap_or(a.id).to_string()))
    }

    /// What would be written, tensor by tensor, without writing anything.
    ///
    /// # Errors
    /// The source cannot be opened or does not describe its tensors.
    pub fn plan(&self) -> Result<Vec<QuantizeRow>> {
        checkpoint::quantize::plan(self.open()?.manifest(), self.tier, &self.policy()).map_err(Error::Backend)
    }

    /// Writes the GGUF to `out` (through a temporary file renamed into place). `keep_going` hears each tensor once it is
    /// written; once it says no the export is [`Error::Cancelled`] and leaves no file. Without an architecture
    /// ([`Self::architecture`]) the output's stem is declared.
    ///
    /// # Errors
    /// The source cannot be opened or read, `out` cannot be written, or `keep_going` said no.
    pub fn write(&self, out: &Path, keep_going: &mut dyn FnMut(&ExportProgress<'_>) -> bool) -> Result<GgufExported> {
        let architecture = self.architecture()?.unwrap_or_else(|| stem(out));
        let name = self.name.clone().unwrap_or_else(|| stem(&self.source));
        let kv = checkpoint::quantize::gguf_metadata(self.tier, &architecture, &name, &stem(&self.source));
        let source = self.open()?;
        let manifest = source.manifest();
        let total = manifest.tensor_names().len();
        let text = out.to_str().ok_or_else(|| Error::Backend(format!("{}: not a UTF-8 path", out.display())))?;
        let report = checkpoint::quantize::convert_while(manifest, self.tier, &self.policy(), &kv, text, &mut |index, row| keep_going(&ExportProgress { index, total, row }))
            .map_err(Error::Backend)?
            .ok_or(Error::Cancelled)?;
        let bytes = std::fs::metadata(out).map_err(|e| Error::Backend(format!("{}: {e}", out.display())))?.len();
        Ok(GgufExported { path: out.to_path_buf(), architecture, report, bytes })
    }
}
