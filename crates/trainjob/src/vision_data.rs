// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for preparing image datasets for
// training through one service API, for its clients. If your team needs
// expertise in vision data pipelines then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The data actions of the vision workflow, every input and output by digest.
//!
//! `vision_pack`: a `vision.dataset/v1` directory, carried as one ustar
//! archive named by digest, checked and packed into one `vision.shard/v1`
//! file that leaves by digest: what every other vision action reads. A caller
//! that reaches brain only through its API makes its datasets trainable this
//! way, with brain's own reader of the format deciding what is valid.
//!
//! `vision_merge`: shards merged into one, each source by digest with the
//! splits it contributes and how often its train records are taken
//! ([`data::vision::merge`]).
//!
//! `vision_score`: a reading pipeline's predictions (one JSON line per image,
//! as `vision_eval` writes them) scored against a split of a shard by
//! [`textspot::score`]: the report leaves by digest, its headline numbers
//! beside it.

use capability::{ActionResult, ActionSpec, Invocation, ParamSpec, ParamType};
use serde_json::json;

use crate::job::{bring, JobEnv, Workdir};
use crate::request::Source;
use crate::store::Digest;

pub const PACK: &str = "vision_pack";
pub const SCORE: &str = "vision_score";
pub const MERGE: &str = "vision_merge";
/// The most sources one merge takes.
const MAX_SOURCES: usize = 64;
/// The report `vision_score` publishes.
pub const SCORE_FILE: &str = "score.json";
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

pub fn score_spec() -> ActionSpec {
    ActionSpec::new(SCORE, "score a text-spotting pipeline's predictions (one JSON line per image, as vision_eval writes them) against a split of a vision dataset shard, both by digest: detection recall and precision, mAP50, end-to-end recall, character error rates, per-region metrics, timing percentiles and every miss and misread, as a report by digest").cancellable()
        .training()
        .param(ParamSpec::new("dataset_digest", ParamType::Str, "the truth vision.shard/v1 file, as a digest").required())
        .param(ParamSpec::new("predictions_digest", ParamType::Str, "the predictions file, as a digest").required())
        .param(ParamSpec::new("split", ParamType::Enum(vec!["train".into(), "val".into(), "test".into()]), "the split scored").default(json!("test")))
        .param(ParamSpec::new("iou", ParamType::Float, "the IoU a detection needs to match a truth object").min(0.01).max(1.0).default(json!(0.5)))
}

/// The two digests a `vision_score` call names.
pub fn score_digests(inv: &Invocation) -> Result<[Digest; 2], String> {
    if let Some(blob) = inv.blobs.keys().next() {
        return Err(format!("{SCORE}: the input blob \"{blob}\" is not an input of this action"));
    }
    let d = |name: &str| -> Result<Digest, String> {
        let text = inv.get_str(name).ok_or_else(|| format!("{SCORE}: {name} is required"))?;
        Digest::parse(&text).map_err(|e| format!("{SCORE}: {name}: {e}"))
    };
    Ok([d("dataset_digest")?, d("predictions_digest")?])
}

pub fn run_score(env: &JobEnv, inv: &Invocation) -> ActionResult {
    let [dataset, predictions] = score_digests(inv)?;
    let store = env.store.as_ref().ok_or_else(|| format!("{SCORE}: this server has no artifact store"))?;
    let split = data::vision::Split::parse(&inv.get_str("split").unwrap_or_else(|| "test".into()))?;
    let iou = inv.get_f64("iou").unwrap_or(0.5) as f32;
    let work = Workdir::create(env)?;
    let (shard, pred) = (work.path().join("truth.vshard"), work.path().join("predictions.jsonl"));
    bring(&Source::Digest(dataset), &inv.blobs, Some(store), work.staging(), &shard)?;
    bring(&Source::Digest(predictions), &inv.blobs, Some(store), work.staging(), &pred)?;
    let truth = data::vision::Dataset::open(&shard).map_err(|e| format!("{SCORE}: the truth: {e}"))?;
    let report = textspot::score::score(&truth, split, &pred, iou).map_err(|e| format!("{SCORE}: {e}"))?;
    let out = work.path().join(SCORE_FILE);
    let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    std::fs::write(&out, text + "\n").map_err(|e| format!("{SCORE}: {e}"))?;
    let (digest, bytes) = store.publish(&out).map_err(|e| format!("{SCORE}: publishing the report: {e}"))?;
    work.ensure_within_quota()?;
    let o = &report.overall;
    Ok(capability::Outcome::new()
        .set("status", json!("completed"))
        .set("images", json!(report.images))
        .set("ignored_other_split", json!(report.ignored_other_split))
        .set("detection_recall", json!(o.detection.recall))
        .set("detection_precision", json!(o.detection.precision))
        .set("map50", json!(o.map50))
        .set("end_to_end_recall", json!(o.end_to_end.recall))
        .set("failures", json!(report.failures.len()))
        .set("files", json!([{"name": SCORE_FILE, "digest": digest.hex(), "bytes": bytes}])))
}

pub fn merge_spec() -> ActionSpec {
    ActionSpec::new(MERGE, "merge vision dataset shards, each by digest with the splits it contributes and how many times its train records are taken, into one shard by digest").cancellable()
        .training()
        .param(ParamSpec::new("sources", ParamType::Str, "the sources, separated by spaces: DIGEST (every split), DIGEST:split[,split] or DIGEST:split[,split]:xN (train records taken N times)").required())
        .param(ParamSpec::new("name", ParamType::Str, "the merged dataset's name").required())
}

/// One source of a `vision_merge` call.
pub struct MergeSource {
    pub digest: Digest,
    pub splits: Option<std::collections::BTreeSet<data::vision::Split>>,
    pub repeat: u32,
}

/// The sources a `vision_merge` call names.
pub fn merge_sources(inv: &Invocation) -> Result<Vec<MergeSource>, String> {
    if let Some(blob) = inv.blobs.keys().next() {
        return Err(format!("{MERGE}: the input blob \"{blob}\" is not an input of this action"));
    }
    let text = inv.get_str("sources").ok_or_else(|| format!("{MERGE}: sources is required"))?;
    let bad = |entry: &str, why: String| format!("{MERGE}: sources entry {entry:?}: {why}");
    let sources: Vec<MergeSource> = text
        .split_whitespace()
        .map(|entry| {
            let mut parts = entry.split(':');
            let digest = Digest::parse(parts.next().unwrap_or_default()).map_err(|e| bad(entry, e.to_string()))?;
            let splits = parts.next().map(|list| list.split(',').map(data::vision::Split::parse).collect::<Result<_, _>>()).transpose().map_err(|e| bad(entry, e))?;
            let repeat = match parts.next() {
                Some(x) => x.strip_prefix('x').and_then(|n| n.parse::<u32>().ok()).filter(|&n| (1..=1000).contains(&n)).ok_or_else(|| bad(entry, "a repeat is x1 to x1000".into()))?,
                None => 1,
            };
            if parts.next().is_some() {
                return Err(bad(entry, "DIGEST[:splits[:xN]]".into()));
            }
            Ok(MergeSource { digest, splits, repeat })
        })
        .collect::<Result<_, String>>()?;
    if sources.is_empty() || sources.len() > MAX_SOURCES {
        return Err(format!("{MERGE}: sources names 1 to {MAX_SOURCES} shards"));
    }
    Ok(sources)
}

pub fn run_merge(env: &JobEnv, inv: &Invocation) -> ActionResult {
    let sources = merge_sources(inv)?;
    let name = inv.get_str("name").ok_or_else(|| format!("{MERGE}: name is required"))?;
    let store = env.store.as_ref().ok_or_else(|| format!("{MERGE}: this server has no artifact store"))?;
    let work = Workdir::create(env)?;
    let mut datasets = Vec::with_capacity(sources.len());
    for (n, s) in sources.iter().enumerate() {
        let path = work.path().join(format!("source-{n}.vshard"));
        if !path.exists() {
            bring(&Source::Digest(s.digest), &inv.blobs, Some(store), work.staging(), &path)?;
        }
        datasets.push(data::vision::Dataset::open(&path).map_err(|e| format!("{MERGE}: source {n}: {e}"))?);
    }
    let merge: Vec<data::vision::merge::Source<'_>> = sources.iter().zip(&datasets).map(|(s, dataset)| data::vision::merge::Source { dataset, splits: s.splits.clone(), repeat: s.repeat }).collect();
    let shard = work.path().join(SHARD_FILE);
    let counts = data::vision::merge::merge(&merge, &name, &shard).map_err(|e| format!("{MERGE}: {e}"))?;
    if inv.cancel.is_cancelled() {
        return Err(capability::failure::CANCELLED.to_string());
    }
    let (published, bytes) = store.publish(&shard).map_err(|e| format!("{MERGE}: publishing the shard: {e}"))?;
    work.ensure_within_quota()?;
    Ok(capability::Outcome::new()
        .set("status", json!("completed"))
        .set("samples", json!(counts.values().sum::<usize>()))
        .set("splits", json!(counts))
        .set("files", json!([{"name": SHARD_FILE, "digest": published.hex(), "bytes": bytes}])))
}
