// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verified release of fine-tuned model
// adapters into live inference servers for its clients. If your team needs
// expertise in serving and rolling out fine-tuned language models, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The release manifest a server follows to learn which adapter to serve:
//! `{"adapter": "<path>", "digest": "sha256:<hex>"}` (version 1), or
//! `{"version": 2, "adapter", "digest", "evaluation": {"ref", "digest"}}`
//! when the release carries the external examination it was judged by.
//!
//! A version 1 manifest has no `version` field, so every reader reads it. A
//! manifest that carries an evaluation states `version: 2`: a reader that
//! predates it refuses the unknown fields rather than serving the release
//! without the reference it was published with.
//!
//! The release step that publishes an adapter writes it with
//! [`AdapterManifest::write_atomically`]; the server reads it with the same
//! type, so the two cannot disagree about the shape. The server's checks (the
//! named file hashes to `digest`, binds to the served base) live with the
//! server; this module owns only the file.

use std::io::Write;
use std::path::{Path, PathBuf};

/// One release: the adapter file and the digest the server must find it at.
/// Unknown fields are refused on read: a manifest carrying a field this reader
/// does not know was written for a different reader, and guessing what it
/// meant would serve the wrong thing.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdapterManifest {
    /// The manifest's schema version: 1 (written without the field) or
    /// [`MANIFEST_VERSION`].
    #[serde(default = "version_1", skip_serializing_if = "is_version_1")]
    pub version: u32,
    /// The adapter file. A relative path is relative to the manifest's
    /// directory.
    pub adapter: PathBuf,
    /// `sha256:<hex>` of the adapter file, as `fetch::file_digest` states it.
    pub digest: String,
    /// The external examination this release was judged by (version 2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation: Option<ReleaseEvaluation>,
}

/// The newest manifest version this reader reads and writes.
pub const MANIFEST_VERSION: u32 = 2;
/// The longest evaluation reference a manifest may carry, in bytes.
pub const MAX_EVALUATION_REF_BYTES: usize = 2048;

/// A reference to the external examination a release was judged by: `ref`, an
/// opaque identifier the examiner issued (a URL, a record id), and the
/// `sha256:<hex>` digest of the report it names, so a caller can check it read
/// the report the release was published on. brain carries both and checks
/// their form; what the examination concluded is the examiner's.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseEvaluation {
    #[serde(rename = "ref")]
    pub reference: String,
    pub digest: String,
}

fn version_1() -> u32 {
    1
}

fn is_version_1(version: &u32) -> bool {
    *version == 1
}

/// Whether `digest` is `sha256:` and 64 lowercase hexadecimal digits.
pub fn is_sha256_digest(digest: &str) -> bool {
    digest.strip_prefix("sha256:").is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
}

impl AdapterManifest {
    /// A version 1 manifest: the adapter file and its digest.
    pub fn new(adapter: impl Into<PathBuf>, digest: impl Into<String>) -> AdapterManifest {
        AdapterManifest { version: 1, adapter: adapter.into(), digest: digest.into(), evaluation: None }
    }

    /// This release with the examination it was judged by: a version 2 manifest.
    #[must_use]
    pub fn with_evaluation(self, evaluation: ReleaseEvaluation) -> AdapterManifest {
        AdapterManifest { version: MANIFEST_VERSION, evaluation: Some(evaluation), ..self }
    }

    /// Check what the type cannot: a known version, an evaluation only from
    /// version 2 on, and every digest and reference well formed. A server
    /// calls this on every manifest it reads (the file is input it does not
    /// control); [`Self::write_atomically`] calls it before publishing.
    ///
    /// # Errors
    /// The first problem, naming the field.
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=MANIFEST_VERSION).contains(&self.version) {
            return Err(format!("version {} is not one this reader knows (1 to {MANIFEST_VERSION})", self.version));
        }
        if !is_sha256_digest(&self.digest) {
            return Err(format!("digest {:?} is not sha256:<64 lowercase hex digits>", self.digest));
        }
        let Some(evaluation) = &self.evaluation else { return Ok(()) };
        if self.version < 2 {
            return Err("evaluation needs version 2: a version 1 reader would refuse the field".to_string());
        }
        let reference = &evaluation.reference;
        if reference.is_empty() || reference.len() > MAX_EVALUATION_REF_BYTES || reference.chars().any(char::is_control) {
            return Err(format!("evaluation.ref must be 1 to {MAX_EVALUATION_REF_BYTES} bytes with no control characters"));
        }
        if !is_sha256_digest(&evaluation.digest) {
            return Err(format!("evaluation.digest {:?} is not sha256:<64 lowercase hex digits>", evaluation.digest));
        }
        Ok(())
    }

    /// Publish this manifest at `path`: written to a file beside it, then
    /// renamed over it, so a server polling `path` sees the old manifest or
    /// the new one, never a torn one. The adapter file it names must already
    /// be in place and must not change afterwards.
    ///
    /// # Errors
    /// The manifest does not [`validate`](Self::validate), `path` has no file
    /// name, the directory is not writable, or the manifest cannot be
    /// serialised (a non-UTF-8 adapter path). Nothing is left beside `path` on
    /// failure.
    pub fn write_atomically(&self, path: &Path) -> std::io::Result<()> {
        self.validate().map_err(|why| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("manifest {}: {why}", path.display())))?;
        let name = path.file_name().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("manifest path {} has no file name", path.display())))?;
        let mut body = serde_json::to_vec(self).map_err(std::io::Error::other)?;
        body.push(b'\n');
        let mut beside = std::ffi::OsString::from(".");
        beside.push(name);
        beside.push(format!(".{}.tmp", std::process::id()));
        let beside = path.with_file_name(beside);
        let written = std::fs::File::create(&beside).and_then(|mut file| {
            file.write_all(&body)?;
            file.sync_all()
        });
        written.and_then(|()| std::fs::rename(&beside, path)).inspect_err(|_| {
            let _ = std::fs::remove_file(&beside);
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Publishing replaces the previous manifest whole, reads back as written,
    /// and leaves nothing else in the directory.
    #[test]
    fn publishing_replaces_the_manifest_and_leaves_nothing_beside_it() {
        let dir = brain_testutil::Scratch::dir("brain-adapter-manifest");
        let path = dir.join("release.json");
        let first = AdapterManifest::new("releases/one.safetensors", format!("sha256:{}", "a".repeat(64)));
        let second = AdapterManifest::new("releases/two.safetensors", format!("sha256:{}", "b".repeat(64)));
        first.write_atomically(&path).unwrap();
        second.write_atomically(&path).unwrap();
        assert_eq!(serde_json::from_slice::<AdapterManifest>(&std::fs::read(&path).unwrap()).unwrap(), second);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        assert!(AdapterManifest::write_atomically(&first, Path::new("/")).is_err());
    }

    fn evaluation() -> ReleaseEvaluation {
        ReleaseEvaluation { reference: "https://exams.example/runs/42".to_string(), digest: format!("sha256:{}", "c".repeat(64)) }
    }

    /// A version 1 manifest is written exactly as before (no version field) and reads back; one carrying an
    /// evaluation is written as version 2 and reads back with it.
    #[test]
    fn a_plain_release_stays_version_one_and_an_evaluated_one_is_version_two() {
        let plain = AdapterManifest::new("a.safetensors", format!("sha256:{}", "a".repeat(64)));
        assert_eq!(serde_json::to_value(&plain).unwrap(), serde_json::json!({"adapter": "a.safetensors", "digest": plain.digest}));
        let evaluated = plain.clone().with_evaluation(evaluation());
        let written = serde_json::to_value(&evaluated).unwrap();
        assert_eq!(written["version"], serde_json::json!(2));
        assert_eq!(written["evaluation"], serde_json::json!({"ref": "https://exams.example/runs/42", "digest": format!("sha256:{}", "c".repeat(64))}));
        let read: AdapterManifest = serde_json::from_value(written).unwrap();
        assert_eq!(read, evaluated);
        read.validate().unwrap();
        plain.validate().unwrap();
    }

    /// A manifest is hostile input: an unknown field, an unknown version, an evaluation on version 1, and a malformed
    /// reference or digest are each refused, naming the problem, and never written.
    #[test]
    fn a_malformed_manifest_is_refused_naming_the_problem() {
        let digest = format!("sha256:{}", "a".repeat(64));
        assert!(serde_json::from_value::<AdapterManifest>(serde_json::json!({"adapter": "a", "digest": digest, "extra": 1})).is_err());
        let read = |v: serde_json::Value| serde_json::from_value::<AdapterManifest>(v).unwrap().validate().unwrap_err();
        assert!(read(serde_json::json!({"version": 3, "adapter": "a", "digest": digest})).contains("version 3"));
        assert!(read(serde_json::json!({"adapter": "a", "digest": digest, "evaluation": {"ref": "r", "digest": digest}})).contains("needs version 2"));
        assert!(read(serde_json::json!({"version": 2, "adapter": "a", "digest": digest, "evaluation": {"ref": "", "digest": digest}})).contains("evaluation.ref"));
        assert!(read(serde_json::json!({"version": 2, "adapter": "a", "digest": digest, "evaluation": {"ref": "a\nb", "digest": digest}})).contains("evaluation.ref"));
        assert!(read(serde_json::json!({"version": 2, "adapter": "a", "digest": digest, "evaluation": {"ref": "r", "digest": "md5:x"}})).contains("evaluation.digest"));
        assert!(read(serde_json::json!({"adapter": "a", "digest": "sha256:ABC"})).contains("digest"));
        let dir = brain_testutil::Scratch::dir("brain-adapter-manifest-bad");
        let bad = AdapterManifest::new("a", "not-a-digest");
        assert!(bad.write_atomically(&dir.join("release.json")).is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "nothing is published");
    }
}
