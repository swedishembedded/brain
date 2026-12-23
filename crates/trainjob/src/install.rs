// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model release and deployment pipelines in which a checkpoint travels by content and
// is served where it lands, for its clients. If your team needs expertise in publishing and installing models on a
// fleet of inference servers, you can procure our services by sending an email to info@swedishembedded.com.

//! The `install_checkpoint` action: a checkpoint published by its manifest digest (a release, or a job of this or
//! another server that did not install it) installed in the model store as `local/<name>`, where the model-dir scan
//! serves it.
//!
//! A checkpoint a job installs is also served by the running server at once ([`crate::served`]): listed under
//! `local/<name>` and loaded on its first request, without a restart.
//!
//! The manifest is the one [`crate::consolidate`] publishes: `{format, files: [{name, digest, bytes}]}`. Every file
//! is copied out of the artifact store verified against its digest into a private directory, which is renamed into
//! the store whole, so a model is never half-installed. Installing the same files again under the same name is a
//! no-op; other files under a taken name are refused. A file name is a relative path of plain components within
//! [`MAX_CHECKPOINT_DEPTH`] directories: a manifest naming a path outside the checkpoint is refused before anything is
//! copied.

use std::collections::BTreeSet;
use std::path::{Component, Path};

use capability::{ActionResult, ActionSpec, Invocation, Outcome, ParamSpec, ParamType};
use serde_json::{json, Value};

use crate::consolidate::{check_install_name, install, manifest_digest_of, ManifestEntry, MANIFEST_FORMAT, MAX_CHECKPOINT_DEPTH, MAX_CHECKPOINT_FILES};
use crate::job::{store_failure, JobEnv, Workdir, MAX_INPUT_BYTES};
use crate::store::{ArtifactStore, Digest};

/// The action's name.
pub const ACTION: &str = "install_checkpoint";
/// The largest manifest read: a thousand file entries are well under it.
const MAX_MANIFEST_BYTES: u64 = 1 << 20;

/// What `install_checkpoint` is.
pub fn spec() -> ActionSpec {
    ActionSpec::new(
        ACTION,
        "install a checkpoint published to the artifact store (named by its manifest digest) in the model store as `local/<install_as>`, where the running server serves it at once as a model of its own (the result's `served`)",
    )
    .cancellable()
    .training()
    .param(ParamSpec::new("checkpoint_digest", ParamType::Str, "the checkpoint's manifest, as a blake3 digest of the server's artifact store (a job's `checkpoint_digest`)").required())
    .param(ParamSpec::new("install_as", ParamType::Str, "the model-store name, `local/<this name>` (letters, digits, `.`, `_`, `-`; it must not exist yet)").required())
}

/// The manifest digest and the name of a request, checked without touching any store.
pub fn request(inv: &Invocation) -> Result<(Digest, String), String> {
    let digest = inv.get_str("checkpoint_digest").ok_or(format!("{ACTION}: checkpoint_digest is required"))?;
    let digest = Digest::parse(&digest).map_err(|e| format!("{ACTION}: checkpoint_digest: {e}"))?;
    let name = inv.get_str("install_as").ok_or(format!("{ACTION}: install_as is required"))?;
    check_install_name(&name)?;
    Ok((digest, name))
}

/// One file the manifest lists.
pub(crate) struct Listed {
    pub(crate) name: String,
    pub(crate) digest: Digest,
}

/// The files of the checkpoint manifest `digest` names in `store`, read and checked as [`listed`] checks them; `action`
/// names the job in a refusal.
pub(crate) fn manifest_files(store: &ArtifactStore, digest: &Digest, action: &str) -> Result<Vec<Listed>, String> {
    let text = store.read(digest, MAX_MANIFEST_BYTES).map_err(|e| store_failure(&e))?;
    listed(&text, action)
}

/// Whether the artifact `digest` of `store` is a manifest of published files ([`MANIFEST_FORMAT`]) that [`listed`]
/// accepts: what a `pretrain` corpus by digest is told apart by (a token corpus, published by `tokenize_corpus`, from a
/// JSONL file).
pub(crate) fn is_manifest(store: &ArtifactStore, digest: &Digest) -> bool {
    store.read(digest, MAX_MANIFEST_BYTES).is_ok_and(|text| listed(&text, "").is_ok())
}

/// Copies the checkpoint whose manifest `digest` names out of `store` into the new directory `dir` of `work`, every file
/// verified against its digest and charged to the job's budget. Returns the files.
pub(crate) fn stage_checkpoint(store: &ArtifactStore, digest: &Digest, work: &Workdir, dir: &Path, cancel: &capability::CancelToken, action: &str) -> Result<Vec<Listed>, String> {
    let files = manifest_files(store, digest, action)?;
    for file in &files {
        cancel.check()?;
        let dest = dir.join(&file.name);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{action}: staging {}: {e}", file.name))?;
        }
        store.fetch(&file.digest, &dest, MAX_INPUT_BYTES).map_err(|e| store_failure(&e))?;
        work.ensure_within_quota()?;
    }
    Ok(files)
}

/// The files of the manifest `text`: a checkpoint manifest of this service's format whose names are plain relative
/// paths within the depth and count a published checkpoint can have, each named once.
fn listed(text: &[u8], action: &str) -> Result<Vec<Listed>, String> {
    let not_a_manifest = || format!("{action}: the digest names no checkpoint manifest ({MANIFEST_FORMAT})");
    let manifest: Value = serde_json::from_slice(text).map_err(|_| not_a_manifest())?;
    if manifest["format"] != MANIFEST_FORMAT {
        return Err(not_a_manifest());
    }
    let files = manifest["files"].as_array().ok_or_else(not_a_manifest)?;
    if files.is_empty() || files.len() > MAX_CHECKPOINT_FILES {
        return Err(format!("{action}: a checkpoint lists 1 to {MAX_CHECKPOINT_FILES} files, this one {}", files.len()));
    }
    let mut seen = BTreeSet::new();
    files
        .iter()
        .map(|f| {
            let name = f["name"].as_str().ok_or_else(not_a_manifest)?;
            let path = Path::new(name);
            let parts = path.components().count();
            let plain = !name.contains('\\') && path.components().all(|c| matches!(c, Component::Normal(_)));
            if !plain || parts == 0 || parts > MAX_CHECKPOINT_DEPTH + 1 || !seen.insert(name.to_string()) {
                return Err(format!("{action}: the manifest names \"{name}\", which is not a file path inside a checkpoint (or is named twice)"));
            }
            let digest = Digest::parse(f["digest"].as_str().ok_or_else(not_a_manifest)?).map_err(|e| format!("{action}: {name}: {e}"))?;
            Ok(Listed { name: name.to_string(), digest })
        })
        .collect()
}

/// Copies the checkpoint the request names out of the artifact store and installs it.
pub fn run(env: &JobEnv, inv: &Invocation) -> ActionResult {
    let (digest, name) = request(inv)?;
    let store = env.store.as_ref().ok_or(format!("{ACTION}: this server has no artifact store (--artifact-store)"))?;
    let models_dir = env.models_dir.as_deref().ok_or(format!("{ACTION}: this server has no model store to install into"))?;
    let work = Workdir::create(env)?;
    let dir = work.path().join("checkpoint");
    let files = stage_checkpoint(store, &digest, &work, &dir, &inv.cancel, ACTION)?;
    inv.cancel.check()?;
    // Identical files already installed under the name are this checkpoint: accepting them makes the action
    // idempotent for a caller that retries, or cannot tell whether an earlier call landed.
    let installed = install(models_dir, &name, &dir, true)?;
    // The manifest as this server writes one: the digest the installed files have whatever the published manifest's
    // own spelling, comparable with a job's `base_manifest_digest` when the installation is trained on.
    let entries = files
        .iter()
        .map(|f| Ok(ManifestEntry { name: f.name.clone(), digest: f.digest, bytes: std::fs::metadata(dir.join(&f.name)).map_err(|e| format!("{ACTION}: {}: {e}", f.name))?.len() }))
        .collect::<Result<Vec<ManifestEntry>, String>>()
        .map(|mut entries| {
            entries.sort_by(|a, b| a.name.cmp(&b.name));
            entries
        })?;
    let listing: Vec<Value> = files.iter().map(|f| json!({"name": f.name, "digest": f.digest.hex()})).collect();
    Ok(Outcome::new()
        .set("installed_as", json!(installed))
        .set("checkpoint_digest", json!(digest.hex()))
        .set("installed_manifest_digest", json!(manifest_digest_of(&entries).hex()))
        .set("served", json!(env.installed.serve(&installed)))
        .set("files", json!(listing)))
}
