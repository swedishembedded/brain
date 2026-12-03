// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training a client's detectors
// and text recognizers through one training API, from data named by digest to
// a checkpoint published by digest, for its clients. If your team needs
// expertise in vision training services then you can procure our services by
// sending an email to info@swedishembedded.com.

//! `recognizer_train` and `detector_train`: a text recognizer (`brain/textrec`)
//! or a detector (`brain/yolov8`) trained as a job of `brain/train`, so a
//! caller that reaches brain only through its API names its data by digest
//! and gets the checkpoint back by digest, as it does for every other
//! training action.
//!
//! The dataset is one `vision.shard/v1` file (`brain data vision pack`) named
//! by `dataset_digest`; it is read in place, never unpacked. A run continues
//! from `base`, a model in the server's model store (`<vendor>/<repo>`), or
//! starts from fresh weights. Every other param is the model's own `train`
//! action's, except the host paths (`data`, `save`), which the job owns. The
//! checkpoint leaves by manifest digest in the artifact store (and optionally
//! into the model store, where it is served as a model of its own).

use std::path::{Path, PathBuf};

use capability::{ActionResult, ActionSpec, Invocation, ParamSpec, ParamType, Progress};
use serde_json::json;

use crate::consolidate::{check_install_name, checkpoint_outcome};
use crate::job::{bring, JobEnv, Workdir};
use crate::request::Source;
use crate::store::Digest;

pub const RECOGNIZER: &str = "recognizer_train";
pub const DETECTOR: &str = "detector_train";
/// Reading a split end to end with a detector and a recognizer, all by digest.
pub const EVAL: &str = "vision_eval";
/// The predictions file `vision_eval` publishes.
pub const PREDICTIONS_FILE: &str = "predictions.jsonl";
/// Reading the text lines of a split with a recognizer alone, all by digest.
pub const RECOGNIZER_EVAL: &str = "recognizer_eval";
/// The readings file `recognizer_eval` publishes.
pub const READINGS_FILE: &str = "readings.jsonl";
/// The device bytes a run of `kind` reserves: its batch's input in fp32 times a
/// factor for the activations, gradients and optimizer state the network
/// keeps per input element (measured: a crnn at 128 x 48 x 192 holds ~4.3 GiB,
/// a yolov8n at 8 x 640 x 640 under recompute ~7 GiB), and a floor for the
/// weights and workspace.
pub fn device_budget(kind: Kind, inv: &Invocation) -> u64 {
    let int = |k: &str, d: i64| inv.get_i64(k).unwrap_or(d).max(1) as u64;
    let (elements, factor) = match kind {
        Kind::Recognizer => (int("batch", 64) * int("height", 48) * int("width", 160) * 3, 400),
        Kind::Detector => {
            let side = inv.get_i64("input").filter(|&v| v > 0).unwrap_or(640) as u64;
            (int("batch", 4) * side * side * 3, 220)
        }
    };
    (elements * 4 * factor).max(512 << 20)
}

/// Which model a run trains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Recognizer,
    Detector,
}

impl Kind {
    pub fn of(action: &str) -> Option<Kind> {
        match action {
            RECOGNIZER => Some(Kind::Recognizer),
            DETECTOR => Some(Kind::Detector),
            _ => None,
        }
    }

    fn action(self) -> &'static str {
        match self {
            Kind::Recognizer => RECOGNIZER,
            Kind::Detector => DETECTOR,
        }
    }

    /// The card family of the checkpoints it writes and continues from.
    fn family(self) -> &'static str {
        match self {
            Kind::Recognizer => "textrec",
            Kind::Detector => "yolo",
        }
    }
}

/// The action spec: the model's own `train` params without its host paths,
/// with the dataset by digest, an optional base and an optional installation.
pub fn spec(kind: Kind) -> ActionSpec {
    let (mut spec, what) = match kind {
        Kind::Recognizer => (textrec::caps::train_spec(), "a CTC text recognizer (crnn, mixer, lcnet) on the text lines"),
        Kind::Detector => (yolov8::caps::train_spec(), "a YOLOv8 detector on the boxes"),
    };
    spec.name = kind.action().to_string();
    spec.summary = format!("train {what} of a vision dataset shard named by digest, from fresh weights or from a base in the model store: the checkpoint leaves by manifest digest in the artifact store (and optionally into the model store)");
    spec.params.retain(|p| p.name != "data" && p.name != "save");
    spec.param(ParamSpec::new("dataset_digest", ParamType::Str, "the vision.shard/v1 file (`brain data vision pack`), as a blake3 digest of the server's artifact store").required())
        .param(ParamSpec::new("base", ParamType::Str, "continue from this model in the server's model store (`<vendor>/<repo>`); fresh weights when not given"))
        .param(ParamSpec::new("start_digest", ParamType::Str, "continue from this checkpoint file (a model.safetensors an earlier job returned), as a digest; not with base"))
        .param(ParamSpec::new("install_as", ParamType::Str, "also install the checkpoint in the server's model store as `local/<this name>` (letters, digits, `.`, `_`, `-`; it must not exist yet)"))
}

/// What a call names outside the model's own params.
#[derive(Debug)]
pub struct Sources {
    pub dataset: Digest,
    pub base: Option<String>,
    /// A checkpoint file to continue from, by digest.
    pub start: Option<Digest>,
    pub install_as: Option<String>,
}

impl Sources {
    pub fn from_invocation(kind: Kind, inv: &Invocation) -> Result<Sources, String> {
        let action = kind.action();
        let dataset = inv.get_str("dataset_digest").ok_or_else(|| format!("{action}: dataset_digest is required"))?;
        let dataset = Digest::parse(&dataset).map_err(|e| format!("{action}: dataset_digest: {e}"))?;
        if let Some(blob) = inv.blobs.keys().next() {
            return Err(format!("{action}: the input blob \"{blob}\" is not an input of this action"));
        }
        let base = inv.get_str("base");
        if let Some(b) = &base {
            brain_modelref::ModelRef::parse(b).map_err(|e| format!("{action}: base: {e}"))?;
        }
        let install_as = inv.get_str("install_as");
        if let Some(name) = &install_as {
            check_install_name(name)?;
        }
        let start = inv.get_str("start_digest").map(|d| Digest::parse(&d).map_err(|e| format!("{action}: start_digest: {e}"))).transpose()?;
        if start.is_some() && base.is_some() {
            return Err(format!("{action}: name the starting point once: base or start_digest"));
        }
        Ok(Sources { dataset, base, start, install_as })
    }
}

/// The checkpoint of family `family` that the model store holds for `reference`.
fn base_checkpoint(models_dir: Option<&Path>, reference: &str, family: &str, action: &str) -> Result<PathBuf, String> {
    let models = models_dir.ok_or_else(|| format!("{action}: this server has no model store to read base {reference} from"))?;
    let dir = models.join(reference);
    let mut found: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map_err(|e| format!("{action}: base {reference} is not in the model store ({e})"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .filter(|p| p.to_str().and_then(|s| checkpoint::st::read_card(s).ok().flatten()).is_some_and(|c| c.family == family))
        .collect();
    found.sort();
    found.into_iter().next().ok_or_else(|| format!("{action}: base {reference} holds no {family} checkpoint"))
}

pub fn run(kind: Kind, env: &JobEnv, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
    let action = kind.action();
    let sources = Sources::from_invocation(kind, inv)?;
    let mut base = sources.base.as_deref().map(|b| base_checkpoint(env.models_dir.as_deref(), b, kind.family(), action)).transpose()?;
    let work = Workdir::create(env)?;
    if let Some(start) = sources.start {
        let path = work.path().join("start.safetensors");
        bring(&Source::Digest(start), &inv.blobs, env.store.as_ref(), work.staging(), &path)?;
        base = Some(path);
    }
    let shard = work.path().join("dataset.vshard");
    bring(&Source::Digest(sources.dataset), &inv.blobs, env.store.as_ref(), work.staging(), &shard)?;
    let out = work.path().join("model");
    std::fs::create_dir_all(&out).map_err(|e| format!("{action}: {e}"))?;
    let save = out.join("model.safetensors");
    let save_str = save.to_str().ok_or_else(|| format!("{action}: work directory is not UTF-8"))?;
    let seed = inv.get_i64("seed").map_or_else(data::rng::random_seed, |s| s as u64);
    let on_step = &mut |step: u32, steps: u32, loss: f32| {
        progress(Progress::step(step + 1, steps, format!("loss {loss:.4}")));
        !inv.cancel.is_cancelled()
    };
    let base_str = base.as_ref().and_then(|p| p.to_str());
    let mut report = match kind {
        Kind::Recognizer => {
            let opts = textrec::caps::options_of(inv, seed).map_err(|e| format!("{action}: {e}"))?;
            let r = textrec::train::run(&shard, base_str, save_str, &opts, on_step).map_err(|e| format!("{action}: {e}"))?;
            serde_json::to_value(&r).map_err(|e| e.to_string())?
        }
        Kind::Detector => {
            let opts = yolov8::caps::options_of(inv, seed).map_err(|e| format!("{action}: {e}"))?;
            let r = yolov8::train::run(&shard, base_str, save_str, &opts, on_step).map_err(|e| format!("{action}: {e}"))?;
            json!({"first_loss": r.first_loss, "last_loss": r.last_loss, "steps_run": r.steps_run, "nc": r.nc, "input": r.input, "init": r.init, "notes": r.notes})
        }
    };
    if inv.cancel.is_cancelled() {
        return Err(capability::failure::CANCELLED.to_string());
    }
    std::fs::remove_file(&shard).ok();
    let id = sources.install_as.as_ref().map_or_else(|| format!("local/{}", kind.family()), |name| format!("local/{name}"));
    let manifest = json!({"id": id, "family": kind.family(), "roles": {"weights": "model.safetensors"}});
    std::fs::write(out.join(brain_modelstore::MANIFEST_FILE), manifest.to_string()).map_err(|e| format!("{action}: writing the manifest: {e}"))?;
    report["status"] = json!("completed");
    report["objective"] = json!(action);
    report["seed"] = json!(seed);
    report["base"] = json!(sources.base);
    report["start_digest"] = json!(sources.start.map(|d| d.hex()));
    work.ensure_within_quota()?;
    checkpoint_outcome(env, &out, sources.install_as.as_deref(), report)
}

/// `vision_eval`: what a detector and a recognizer read of a split of a
/// shard, every input by digest, the predictions back by digest.
pub fn eval_spec() -> ActionSpec {
    textspot::caps::reading_params(ActionSpec::new(EVAL, "read every image of a split of a vision dataset shard with a detector and a text recognizer (each a checkpoint file by digest): the predictions (one JSON line per image, the scorer's format) leave by digest, with the per-stage latency").cancellable())
        .training()
        .param(ParamSpec::new("dataset_digest", ParamType::Str, "the vision.shard/v1 file, as a blake3 digest of the server's artifact store").required())
        .param(ParamSpec::new("detector_digest", ParamType::Str, "the detector checkpoint (its model.safetensors), as a digest").required())
        .param(ParamSpec::new("recognizer_digest", ParamType::Str, "the recognizer checkpoint (its model.safetensors), as a digest").required())
        .param(ParamSpec::new("split", ParamType::Enum(vec!["train".into(), "val".into(), "test".into()]), "the split read").default(json!("test")))
        .param(ParamSpec::new("warmup", ParamType::Int, "images read first and left out of the timing").min(0.0).max(1000.0).default(json!(3)))
        .param(ParamSpec::new("recognizer_also", ParamType::Str, "further recognizer checkpoints, as digests separated by spaces: every region is read by each and the reading `pick` prefers is kept"))
        .param(ParamSpec::new("int8", ParamType::Bool, "run the detector's convolutions on int8 (a CUDA card with dp4a), its scales calibrated on calibration_digest; refused where the device has no int8 forward").default(json!(false)))
        .param(ParamSpec::new("calibration_digest", ParamType::Str, "with int8: a vision.shard/v1 file whose images calibrate the int8 scales, as a digest (never the split being read)"))
        .param(ParamSpec::new("calibration_images", ParamType::Int, "with int8: how many of its images calibrate (an even spread)").min(1.0).max(4096.0).default(json!(256)))
}

/// Every digest a `vision_eval` call names.
pub fn eval_digests(inv: &Invocation) -> Result<[Digest; 3], String> {
    let d = |name: &str| -> Result<Digest, String> {
        let text = inv.get_str(name).ok_or_else(|| format!("{EVAL}: {name} is required"))?;
        Digest::parse(&text).map_err(|e| format!("{EVAL}: {name}: {e}"))
    };
    if let Some(blob) = inv.blobs.keys().next() {
        return Err(format!("{EVAL}: the input blob \"{blob}\" is not an input of this action"));
    }
    Ok([d("dataset_digest")?, d("detector_digest")?, d("recognizer_digest")?])
}

/// The further recognizers a `vision_eval` names (`recognizer_also`), at most 8.
pub fn eval_recognizers_also(inv: &Invocation) -> Result<Vec<Digest>, String> {
    let Some(text) = inv.get_str("recognizer_also") else { return Ok(Vec::new()) };
    let all = text.split_whitespace().map(|d| Digest::parse(d).map_err(|e| format!("{EVAL}: recognizer_also {d:?}: {e}"))).collect::<Result<Vec<_>, _>>()?;
    if all.len() > 8 {
        return Err(format!("{EVAL}: recognizer_also names {} recognizers; at most 8", all.len()));
    }
    Ok(all)
}

/// The calibration shard an int8 `vision_eval` names; `None` for an fp32 read.
pub fn eval_calibration(inv: &Invocation) -> Result<Option<Digest>, String> {
    if !inv.params.get("int8").and_then(serde_json::Value::as_bool).unwrap_or(false) {
        return Ok(None);
    }
    let text = inv.get_str("calibration_digest").ok_or_else(|| format!("{EVAL}: int8 needs calibration_digest, a shard whose images calibrate the scales"))?;
    Digest::parse(&text).map(Some).map_err(|e| format!("{EVAL}: calibration_digest: {e}"))
}

pub fn run_eval(env: &JobEnv, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
    let [dataset, detector, recognizer] = eval_digests(inv)?;
    let calibration = eval_calibration(inv)?;
    let also = eval_recognizers_also(inv)?;
    let store = env.store.as_ref().ok_or_else(|| format!("{EVAL}: this server has no artifact store"))?;
    let opts = textspot::caps::options(inv)?;
    let split = data::vision::Split::parse(&inv.get_str("split").unwrap_or_else(|| "test".into()))?;
    let warmup = inv.get_i64("warmup").unwrap_or(3).max(0) as usize;
    let work = Workdir::create(env)?;
    let paths = [("dataset.vshard", dataset), ("detector.safetensors", detector), ("recognizer.safetensors", recognizer)].map(|(name, digest)| (work.path().join(name), digest));
    for (path, digest) in &paths {
        bring(&Source::Digest(*digest), &inv.blobs, Some(store), work.staging(), path)?;
    }
    let as_str = |p: &Path| p.to_str().map(str::to_string).ok_or_else(|| format!("{EVAL}: work directory is not UTF-8"));
    let mut recognizers = vec![as_str(&paths[2].0)?];
    for (n, digest) in also.iter().enumerate() {
        let path = work.path().join(format!("recognizer-{}.safetensors", n + 1));
        bring(&Source::Digest(*digest), &inv.blobs, Some(store), work.staging(), &path)?;
        recognizers.push(as_str(&path)?);
    }
    let reader = textspot::reader::Reader::load_ensemble(&as_str(&paths[1].0)?, &recognizers)?;
    let precision = match calibration {
        Some(digest) => {
            let shard = work.path().join("calibration.vshard");
            bring(&Source::Digest(digest), &inv.blobs, Some(store), work.staging(), &shard)?;
            let calib = data::vision::Dataset::open(&shard).map_err(|e| format!("{EVAL}: the calibration shard: {e}"))?;
            let n = inv.get_i64("calibration_images").unwrap_or(256).max(1) as usize;
            let inputs = yolov8::calib::calibration_inputs(&calib, reader.detector.cfg.input, n).map_err(|e| format!("{EVAL}: {e}"))?;
            let quant = yolov8::calib::calibrate_int8(&reader.detector, &inputs);
            reader.detector.enable_int8(quant).map_err(|e| format!("{EVAL}: int8: {e}"))?;
            "int8"
        }
        None => "fp32",
    };
    let ds = data::vision::Dataset::open(&paths[0].0)?;
    let out = work.path().join(PREDICTIONS_FILE);
    let request = textspot::caps::DatasetRead { dataset: &ds, split, options: &opts, warmup, out: &out };
    let timing = textspot::caps::read_dataset(&reader, &request, &|| inv.cancel.is_cancelled(), progress)?;
    let (digest, bytes) = store.publish(&out).map_err(|e| format!("{EVAL}: publishing the predictions: {e}"))?;
    work.ensure_within_quota()?;
    Ok(capability::Outcome::new()
        .set("status", json!("completed"))
        .set("images", json!(ds.split(split).len()))
        .set("detector_precision", json!(precision))
        .set("recognizers", json!(recognizers.len()))
        .set("timing_ms", timing)
        .set("files", json!([{"name": PREDICTIONS_FILE, "digest": digest.hex(), "bytes": bytes}])))
}

/// `recognizer_eval`: what a recognizer reads of the text lines of a split of
/// a shard (rectified from their annotated corners), both by digest; the
/// readings (truth beside prediction, one line each) leave by digest with the
/// exact-match accuracy and character error rate.
pub fn recognizer_eval_spec() -> ActionSpec {
    ActionSpec::new(RECOGNIZER_EVAL, "read every text line of a split of a vision dataset shard with a text recognizer (a checkpoint file by digest): the readings leave by digest, with exact-match accuracy and character error rate").cancellable()
        .training()
        .param(ParamSpec::new("dataset_digest", ParamType::Str, "the vision.shard/v1 file, as a digest").required())
        .param(ParamSpec::new("recognizer_digest", ParamType::Str, "the recognizer checkpoint (its model.safetensors), as a digest").required())
        .param(ParamSpec::new("split", ParamType::Enum(vec!["train".into(), "val".into(), "test".into()]), "the split read").default(json!("val")))
        .param(ParamSpec::new("beam", ParamType::Int, "prefix beam width; 1 is greedy").min(1.0).max(64.0).default(json!(1)))
        .param(ParamSpec::new("batch", ParamType::Int, "lines per forward").min(1.0).max(4096.0).default(json!(64)))
}

/// The two digests a `recognizer_eval` call names.
pub fn recognizer_eval_digests(inv: &Invocation) -> Result<[Digest; 2], String> {
    let d = |name: &str| -> Result<Digest, String> {
        let text = inv.get_str(name).ok_or_else(|| format!("{RECOGNIZER_EVAL}: {name} is required"))?;
        Digest::parse(&text).map_err(|e| format!("{RECOGNIZER_EVAL}: {name}: {e}"))
    };
    if let Some(blob) = inv.blobs.keys().next() {
        return Err(format!("{RECOGNIZER_EVAL}: the input blob \"{blob}\" is not an input of this action"));
    }
    Ok([d("dataset_digest")?, d("recognizer_digest")?])
}

pub fn run_recognizer_eval(env: &JobEnv, inv: &Invocation) -> ActionResult {
    let [dataset, recognizer] = recognizer_eval_digests(inv)?;
    let store = env.store.as_ref().ok_or_else(|| format!("{RECOGNIZER_EVAL}: this server has no artifact store"))?;
    let split = data::vision::Split::parse(&inv.get_str("split").unwrap_or_else(|| "val".into()))?;
    let beam = inv.get_i64("beam").unwrap_or(1).max(1) as usize;
    let batch = inv.get_i64("batch").unwrap_or(64).max(1) as u32;
    let work = Workdir::create(env)?;
    let (shard, weights) = (work.path().join("dataset.vshard"), work.path().join("recognizer.safetensors"));
    bring(&Source::Digest(dataset), &inv.blobs, Some(store), work.staging(), &shard)?;
    bring(&Source::Digest(recognizer), &inv.blobs, Some(store), work.staging(), &weights)?;
    let ds = data::vision::Dataset::open(&shard)?;
    let model = textrec::TextRec::load(textrec::model::device(), weights.to_str().ok_or("work directory is not UTF-8")?, batch, false)?;
    let (score, readings) = textrec::train::evaluate(&model, &ds, split, beam)?;
    let out = work.path().join(READINGS_FILE);
    let mut text = String::new();
    for r in &readings {
        text += &serde_json::to_string(r).map_err(|e| e.to_string())?;
        text.push('\n');
    }
    std::fs::write(&out, text).map_err(|e| format!("{RECOGNIZER_EVAL}: {e}"))?;
    let (digest, bytes) = store.publish(&out).map_err(|e| format!("{RECOGNIZER_EVAL}: publishing the readings: {e}"))?;
    work.ensure_within_quota()?;
    Ok(capability::Outcome::new()
        .set("status", json!("completed"))
        .set("score", serde_json::to_value(&score).map_err(|e| e.to_string())?)
        .set("files", json!([{"name": READINGS_FILE, "digest": digest.hex(), "bytes": bytes}])))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_specs_take_the_dataset_by_digest_and_no_host_path() {
        for kind in [Kind::Recognizer, Kind::Detector] {
            let s = spec(kind);
            let names: Vec<_> = s.params.iter().map(|p| p.name.as_str()).collect();
            assert!(names.contains(&"dataset_digest") && names.contains(&"base") && names.contains(&"steps"), "{names:?}");
            assert!(!names.contains(&"data") && !names.contains(&"save"), "{names:?}");
            assert!(s.params.iter().all(|p| !p.host_resolved), "{} names a host path", s.name);
        }
        assert_eq!(Kind::of(RECOGNIZER), Some(Kind::Recognizer));
        assert_eq!(Kind::of("train"), None);
    }

    #[test]
    fn a_call_names_its_dataset_by_a_digest_and_a_plain_base() {
        let digest = "ab".repeat(32);
        let ok = Invocation::new().set("dataset_digest", json!(digest)).set("base", json!("Ultralytics/YOLOv8"));
        assert!(Sources::from_invocation(Kind::Detector, &ok).is_ok());
        assert!(Sources::from_invocation(Kind::Detector, &Invocation::new()).unwrap_err().contains("dataset_digest"));
        let bad = Invocation::new().set("dataset_digest", json!(digest)).set("install_as", json!("../x"));
        assert!(Sources::from_invocation(Kind::Recognizer, &bad).is_err());
    }
}
