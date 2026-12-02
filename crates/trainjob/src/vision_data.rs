// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for preparing image datasets for
// training through one service API, for its clients. If your team needs
// expertise in vision data pipelines then you can procure our services by
// sending an email to info@swedishembedded.com.

//! `vision_pack`: a `vision.dataset/v1` directory, carried as one ustar
//! archive named by digest, checked and packed into one `vision.shard/v1`
//! file that leaves by digest: what every other vision action reads. A caller
//! that reaches brain only through its API makes its datasets trainable this
//! way, with brain's own reader of the format deciding what is valid.

use capability::{ActionResult, ActionSpec, Invocation, ParamSpec, ParamType};
use serde_json::json;

use crate::job::{bring, JobEnv, Workdir};
use crate::request::Source;
use crate::store::Digest;

pub const PACK: &str = "vision_pack";
/// The shard file `vision_pack` publishes.
pub const SHARD_FILE: &str = "dataset.vshard";
/// The most files a packed dataset may hold.
const MAX_FILES: usize = 20_000_000;

pub fn pack_spec() -> ActionSpec {
    ActionSpec::new(PACK, "check a vision.dataset/v1 directory (a ustar archive of it, by digest) and pack it into one vision.shard/v1 file, which leaves by digest with the dataset's sample, split and object counts").cancellable()
        .training()
        .param(ParamSpec::new("archive_digest", ParamType::Str, "a ustar archive of the dataset directory (dataset.json, samples.jsonl, its images), as a digest").required())
}

/// The digest a `vision_pack` call names.
pub fn pack_digest(inv: &Invocation) -> Result<Digest, String> {
    if let Some(blob) = inv.blobs.keys().next() {
        return Err(format!("{PACK}: the input blob \"{blob}\" is not an input of this action"));
    }
    let text = inv.get_str("archive_digest").ok_or_else(|| format!("{PACK}: archive_digest is required"))?;
    Digest::parse(&text).map_err(|e| format!("{PACK}: archive_digest: {e}"))
}

pub fn run_pack(env: &JobEnv, inv: &Invocation) -> ActionResult {
    let digest = pack_digest(inv)?;
    let store = env.store.as_ref().ok_or_else(|| format!("{PACK}: this server has no artifact store"))?;
    let work = Workdir::create(env)?;
    let archive = work.path().join("dataset.tar");
    bring(&Source::Digest(digest), &inv.blobs, Some(store), work.staging(), &archive)?;
    let dir = work.path().join("dataset");
    std::fs::create_dir(&dir).map_err(|e| format!("{PACK}: {e}"))?;
    let file = std::fs::File::open(&archive).map_err(|e| format!("{PACK}: {e}"))?;
    let limits = data::vision::archive::Limits { files: MAX_FILES, bytes: work.staging().remaining() };
    let unpacked = data::vision::archive::unpack(std::io::BufReader::new(file), &dir, limits).map_err(|e| format!("{PACK}: {e}"))?;
    work.staging().charge(unpacked.bytes)?;
    if inv.cancel.is_cancelled() {
        return Err(capability::failure::CANCELLED.to_string());
    }
    let ds = data::vision::Dataset::open(&dir).map_err(|e| format!("{PACK}: the dataset: {e}"))?;
    let shard = work.path().join(SHARD_FILE);
    data::vision::shard::pack(&ds, &shard).map_err(|e| format!("{PACK}: {e}"))?;
    let mut splits = std::collections::BTreeMap::new();
    for s in &ds.samples {
        *splits.entry(s.split).or_insert(0usize) += 1;
    }
    let (published, bytes) = store.publish(&shard).map_err(|e| format!("{PACK}: publishing the shard: {e}"))?;
    work.ensure_within_quota()?;
    Ok(capability::Outcome::new()
        .set("status", json!("completed"))
        .set("samples", json!(ds.samples.len()))
        .set("splits", json!(splits))
        .set("objects", json!(ds.samples.iter().map(|s| s.objects.len()).sum::<usize>()))
        .set("classes", json!(ds.header.classes))
        .set("files", json!([{"name": SHARD_FILE, "digest": published.hex(), "bytes": bytes}])))
}
