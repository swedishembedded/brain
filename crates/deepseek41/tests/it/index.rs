// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Two-way coverage of the manifest against the release's tensor index: the committed family fixture always, the
//! real index and shard headers when the release is in the model store.

use std::collections::BTreeMap;
use std::path::Path;

use deepseek41::index::{CheckpointIndex, IndexMetadata, INDEX_FILE};
use deepseek41::{Deepseek41Config, Manifest};

use crate::fixture::{header, header_u64, index_names, sha256_hex, CONFIG, RELEASE};

fn manifest() -> Manifest {
    Manifest::from_config(&Deepseek41Config::from_json(CONFIG).unwrap()).unwrap()
}

/// An index holding `names` (every one in shard `s.safetensors`) and the fixture's `total_size`.
fn index_of(names: impl IntoIterator<Item = String>) -> CheckpointIndex {
    let weight_map: BTreeMap<String, String> = names.into_iter().map(|n| (n, "s.safetensors".to_string())).collect();
    CheckpointIndex { metadata: IndexMetadata { total_size: header_u64("total_size") }, weight_map }
}

#[brain_testutil::test]
fn the_manifest_covers_the_index_both_ways() {
    let m = manifest();
    let index = index_of(index_names());
    assert_eq!(index.check_manifest(&m), Ok(()));
    let mut ours = m.names();
    ours.sort();
    assert_eq!(ours, index.names());
}

#[brain_testutil::test]
fn a_missing_or_extra_tensor_and_a_wrong_total_are_named() {
    let m = manifest();
    let names = index_names();
    let without = index_of(names.iter().filter(|n| n.as_str() != "layers.14.engram.embed.scale").cloned());
    assert_eq!(without.check_manifest(&m).unwrap_err(), "deepseek41 index: missing tensor layers.14.engram.embed.scale");
    let extra = index_of(names.iter().cloned().chain(["layers.3.attn.compressor.wkv.weight".to_string()]));
    assert_eq!(extra.check_manifest(&m).unwrap_err(), r#"deepseek41 index: unused source tensors: ["layers.3.attn.compressor.wkv.weight"]"#);
    let mut short = index_of(names);
    short.metadata.total_size -= 1;
    assert_eq!(short.check_manifest(&m).unwrap_err(), "deepseek41 index: the manifest stores 510286023000 bytes, the index declares total_size 510286022999");
}

/// The release in the model store, if it is there.
fn release_dir() -> Option<String> {
    let dir = brain_testutil::model_dir(RELEASE).unwrap_or_default();
    if !Path::new(&dir).join(INDEX_FILE).is_file() {
        brain_testutil::skip(&format!("{RELEASE} is not in the model store (no {dir}/{INDEX_FILE}); `brain pull {RELEASE}` fetches it"));
        return None;
    }
    Some(dir)
}

/// The fixture is the real index, folded: same files (sha256), same names, same total; the real config parses.
#[brain_testutil::test]
fn release_index_and_config_are_the_files_the_fixtures_record() {
    let Some(dir) = release_dir() else { return };
    let dir = Path::new(&dir);
    let raw = std::fs::read(dir.join(INDEX_FILE)).unwrap();
    assert_eq!(sha256_hex(&raw), header()["index_sha256"], "{INDEX_FILE} is not the revision the fixture was generated from");
    assert_eq!(sha256_hex(&std::fs::read(dir.join("config.json")).unwrap()), header()["config_sha256"]);
    let index = CheckpointIndex::from_dir(dir).unwrap();
    assert_eq!(index.names(), index_names());
    assert_eq!(index.metadata.total_size, header_u64("total_size"));
    let m = Manifest::from_config(&Deepseek41Config::from_dir(dir).unwrap()).unwrap();
    assert_eq!(index.check_manifest(&m), Ok(()));
}

/// Every shard header present holds exactly the tensors the index assigns it, with the manifest's dtype, shape and
/// size. Shards still absent or unreadable are named in a skip, after the present ones are checked.
#[brain_testutil::test]
fn release_shard_headers_match_the_manifest() {
    let Some(dir) = release_dir() else { return };
    let dir = Path::new(&dir);
    let index = CheckpointIndex::from_dir(dir).unwrap();
    let report = index.check_shards(&manifest(), dir).unwrap_or_else(|e| panic!("{e}"));
    let tensors: usize = report.checked.iter().map(|(_, n)| n).sum();
    eprintln!("checked {} of {} shards ({tensors} tensors)", report.checked.len(), index.shards().len());
    if !report.unreadable.is_empty() {
        let names: Vec<&str> = report.unreadable.iter().map(|(s, _)| s.as_str()).collect();
        brain_testutil::skip(&format!("{} of {} shards of {RELEASE} were not checked (absent or unreadable): {names:?}", names.len(), index.shards().len()));
    }
}
