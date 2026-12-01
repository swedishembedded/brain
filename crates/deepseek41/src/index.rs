// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The release's `model.safetensors.index.json`, checked against the [`Manifest`].
//!
//! Three checks, cheapest first, each refusing by name:
//!
//! 1. [`CheckpointIndex::check_manifest`]: two-way name coverage (`checkpoint::coverage::validate_names`): every
//!    manifest tensor is in the index and every index tensor is in the manifest, and the manifest's stored bytes equal
//!    the index's `metadata.total_size`. Needs only the index.
//! 2. [`CheckpointIndex::check_shard`]: one shard's header holds exactly the tensors the index assigns to it, each with
//!    the manifest's dtype, shape and byte size. Needs that shard.
//! 3. [`CheckpointIndex::check_shards`]: (2) over every shard file present in a directory, reporting the ones that
//!    are absent or do not open (a shard still downloading) instead of guessing about them.
//!
//! The index is a downloaded file: unknown keys are refused, and a shard name must be a plain `.safetensors` file name
//! (no separator, no `..`), so a crafted index cannot point a reader outside the release directory.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Deserialize;

use checkpoint::mmap::MmapSafetensors;

use crate::manifest::Manifest;

/// `metadata` of the index.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexMetadata {
    /// Bytes of every stored tensor.
    pub total_size: u64,
}

/// A parsed `model.safetensors.index.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointIndex {
    pub metadata: IndexMetadata,
    /// Tensor name -> shard file name.
    pub weight_map: BTreeMap<String, String>,
}

/// The index file name of a sharded release.
pub const INDEX_FILE: &str = "model.safetensors.index.json";

/// What [`CheckpointIndex::check_shards`] could and could not check.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShardReport {
    /// Shards whose header was read and matched, with the tensors each holds.
    pub checked: Vec<(String, usize)>,
    /// Shards absent from the directory or not (yet) readable, with the reason.
    pub unreadable: Vec<(String, String)>,
}

fn plain_shard_name(name: &str) -> bool {
    name.ends_with(".safetensors") && !name.contains(['/', '\\']) && !name.starts_with('.') && name.len() > ".safetensors".len()
}

impl CheckpointIndex {
    /// Parse an index, refusing unknown keys and any shard name that is not a plain `.safetensors` file name.
    pub fn from_json(text: &str) -> Result<CheckpointIndex, String> {
        let index: CheckpointIndex = serde_json::from_str(text).map_err(|e| format!("{INDEX_FILE}: {e}"))?;
        if let Some((tensor, shard)) = index.weight_map.iter().find(|(_, shard)| !plain_shard_name(shard)) {
            return Err(format!("{INDEX_FILE}: {tensor} is assigned to {shard:?}, which is not a plain .safetensors file name"));
        }
        Ok(index)
    }

    /// Read `<dir>/model.safetensors.index.json`.
    pub fn from_dir(dir: &Path) -> Result<CheckpointIndex, String> {
        let path = dir.join(INDEX_FILE);
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        CheckpointIndex::from_json(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Tensor names, sorted.
    pub fn names(&self) -> Vec<String> {
        self.weight_map.keys().cloned().collect()
    }

    /// Shard file names, sorted.
    pub fn shards(&self) -> BTreeSet<&str> {
        self.weight_map.values().map(String::as_str).collect()
    }

    /// Two-way name coverage of `manifest` against this index, and its byte total against `metadata.total_size`.
    pub fn check_manifest(&self, manifest: &Manifest) -> Result<(), String> {
        checkpoint::coverage::validate_names(&self.names(), &manifest.names(), "deepseek41 index")?;
        if manifest.total_bytes() != self.metadata.total_size {
            return Err(format!("deepseek41 index: the manifest stores {} bytes, the index declares total_size {}", manifest.total_bytes(), self.metadata.total_size));
        }
        Ok(())
    }

    /// Check `shard`'s header (already opened) against the tensors this index assigns to it and the manifest's
    /// dtype, shape and size for each.
    pub fn check_shard(&self, manifest: &Manifest, shard: &str, st: &MmapSafetensors) -> Result<usize, String> {
        let who = format!("deepseek41 shard {shard}");
        let assigned: Vec<String> = self.weight_map.iter().filter(|(_, s)| s.as_str() == shard).map(|(n, _)| n.clone()).collect();
        checkpoint::coverage::validate_names(st.names(), &assigned, &who)?;
        for name in &assigned {
            let (_, want) = manifest.get(name).ok_or_else(|| format!("{who}: {name} is not in the manifest"))?;
            let dtype = st.dtype(name).unwrap_or_default();
            let shape: Vec<u64> = st.shape(name).unwrap_or_default().iter().map(|&d| d as u64).collect();
            if dtype != want.dtype.safetensors() || shape != want.shape {
                return Err(format!("{who}: {name} is {dtype} {shape:?}, the manifest expects {} {:?}", want.dtype.safetensors(), want.shape));
            }
            let bytes = st.nbytes(name).unwrap_or_default();
            if bytes != want.bytes() {
                return Err(format!("{who}: {name} spans {bytes} bytes, its {} {:?} shape needs {}", want.dtype.safetensors(), want.shape, want.bytes()));
            }
        }
        Ok(assigned.len())
    }

    /// [`Self::check_shard`] over every shard of `dir` that opens; the others are reported, not checked.
    pub fn check_shards(&self, manifest: &Manifest, dir: &Path) -> Result<ShardReport, String> {
        let mut report = ShardReport::default();
        for shard in self.shards() {
            let path = dir.join(shard);
            if !path.is_file() {
                report.unreadable.push((shard.to_string(), "absent".to_string()));
                continue;
            }
            match MmapSafetensors::open(&path) {
                Ok(st) => report.checked.push((shard.to_string(), self.check_shard(manifest, shard, &st)?)),
                Err(e) => report.unreadable.push((shard.to_string(), e)),
            }
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shard_name_that_leaves_the_directory_is_refused() {
        for bad in ["../x.safetensors", "a/b.safetensors", "a\\b.safetensors", ".safetensors", ".hidden.safetensors", "x.bin"] {
            let text = format!(r#"{{"metadata": {{"total_size": 1}}, "weight_map": {{"t": "{}"}}}}"#, bad.replace('\\', "\\\\"));
            let e = CheckpointIndex::from_json(&text).unwrap_err();
            assert!(e.contains("not a plain .safetensors file name"), "{bad}: {e}");
        }
        assert!(CheckpointIndex::from_json(r#"{"metadata": {"total_size": 1}, "weight_map": {"t": "model-00001-of-00002.safetensors"}}"#).is_ok());
    }

    #[test]
    fn unknown_index_keys_are_refused() {
        let e = CheckpointIndex::from_json(r#"{"metadata": {"total_size": 1, "format": "pt"}, "weight_map": {}}"#).unwrap_err();
        assert!(e.contains("unknown field `format`"), "{e}");
    }
}
