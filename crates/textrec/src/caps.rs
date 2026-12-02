// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving text recognition next
// to detection on a client's own hardware for its clients. If your team needs
// expertise in OCR services and their training APIs then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The recognizer's actions: `recognize` reads text regions of an image,
//! `train` and `finetune` fit one to a `vision.dataset/v1` directory, `eval`
//! scores one on a split of it.

use std::path::Path;
use std::sync::Arc;

use capability::{hot::Hot, Action, ActionResult, ActionSpec, Blob, BlobSpec, Invocation, Manifest, Media, Outcome, ParamSpec, ParamType, Progress, Provider};
use data::vision::{Charset, Split};
use model::saved::SavedPolicy;
use serde_json::json;

use crate::config::Arch;
use crate::model::{device, TextRec};
use crate::train::{self, TrainOptions};

/// The id the catalog serves recognizers under.
pub const MODEL: &str = "brain/textrec";

/// Most lines one training step may hold.
const MAX_BATCH: f64 = 4096.0;
/// Most regions one `recognize` call may read.
const MAX_REGIONS: usize = 256;

fn recognize_spec() -> ActionSpec {
    ActionSpec::new("recognize", "read the text of regions of an image: each region (a box or four corners) is rectified to the recognizer's input and decoded with CTC").cancellable()
        .param(ParamSpec::new("regions", ParamType::Str, "JSON array of regions, each [x, y, w, h] or [[x,y],[x,y],[x,y],[x,y]] clockwise from top-left; empty reads the whole image as one line").default(json!("")))
        .param(ParamSpec::new("beam", ParamType::Int, "prefix beam width; 1 is greedy").min(1.0).max(64.0).default(json!(1)))
        .input(BlobSpec::new("image", Media::Image, "the image holding the text").required())
        .output(BlobSpec::new("readings", Media::Text, "JSON array of {text, confidence, char_conf} in region order"))
}

fn training_params(spec: ActionSpec) -> ActionSpec {
    spec.training()
        .streaming()
        .param(ParamSpec::new("data", ParamType::Str, "vision.dataset/v1 directory on the serving machine; its train split's objects with text are the lines, its val split chooses the kept checkpoint").required().host_resolved())
        .param(ParamSpec::new("save", ParamType::Str, "where to write the kept checkpoint (.safetensors) on the serving machine").required().host_resolved())
        .param(ParamSpec::new("steps", ParamType::Int, "optimizer steps").default(json!(2000)).min(1.0).max(capability::bounds::TRAIN_STEPS))
        .param(ParamSpec::new("batch", ParamType::Int, "lines per step").default(json!(64)).min(1.0).max(MAX_BATCH))
        .param(ParamSpec::new("lr", ParamType::Float, "peak AdamW learning rate (linear warm-up, cosine decay)").default(json!(2e-3)).min(0.0).max(capability::bounds::UNIT))
        .param(ParamSpec::new("wd", ParamType::Float, "AdamW weight decay").default(json!(1e-4)).min(0.0).max(capability::bounds::UNIT))
        .param(ParamSpec::new("warmup", ParamType::Int, "warm-up steps").default(json!(200)).min(0.0).max(capability::bounds::TRAIN_STEPS))
        .param(ParamSpec::new("eval_every", ParamType::Int, "steps between validations; 0 validates at the end only").default(json!(500)).min(0.0).max(capability::bounds::TRAIN_STEPS))
        .param(ParamSpec::new("workers", ParamType::Int, "image decode and augmentation threads").default(json!(8)).min(1.0).max(256.0))
        .param(ParamSpec::new("augment", ParamType::Bool, "geometric and photometric augmentation of the training lines").default(json!(true)))
        .param(ParamSpec::new("seed", ParamType::Int, "seed of the weights, the order and the augmentation (omit for random)").min(0.0))
        .param(ParamSpec::new("activations", ParamType::Enum(SavedPolicy::ACTIVATIONS_CHOICES.map(String::from).to_vec()), "what the backward keeps of the forward: every unit's intermediates, or only each unit's input, rebuilt in the backward for the same gradients at lower memory (default keep)"))
}

pub fn train_spec() -> ActionSpec {
    training_params(ActionSpec::new("train", "train a CTC text recognizer from fresh weights on the text lines of a vision dataset").cancellable())
        .from_scratch()
        .param(ParamSpec::new("arch", ParamType::Enum(Arch::NAMES.map(String::from).to_vec()), "family: crnn (dense VGG trunk), mixer (ConvNeXt mixing), lcnet (depthwise-separable, smallest)").default(json!("crnn")))
        .param(ParamSpec::new("height", ParamType::Int, "input height, x4").default(json!(48)).min(16.0).max(256.0))
        .param(ParamSpec::new("width", ParamType::Int, "input width, x4 (frames = width / 4)").default(json!(160)).min(32.0).max(2048.0))
        .param(ParamSpec::new("charset", ParamType::Str, "the alphabet; empty = every character of the training lines").default(json!("")))
}

fn finetune_spec() -> ActionSpec {
    training_params(ActionSpec::new("finetune", "continue training the resolved recognizer on a vision dataset; its architecture, geometry and alphabet are the checkpoint's").cancellable())
}

fn eval_spec() -> ActionSpec {
    ActionSpec::new("eval", "read every text line of a split and score exact-match accuracy and character error rate").cancellable()
        .param(ParamSpec::new("data", ParamType::Str, "vision.dataset/v1 directory on the serving machine").required().host_resolved())
        .param(ParamSpec::new("split", ParamType::Enum(vec!["train".into(), "val".into(), "test".into()]), "the split to read").default(json!("val")))
        .param(ParamSpec::new("beam", ParamType::Int, "prefix beam width; 1 is greedy").min(1.0).max(64.0).default(json!(1)))
        .param(ParamSpec::new("batch", ParamType::Int, "lines per forward").default(json!(64)).min(1.0).max(MAX_BATCH))
        .param(ParamSpec::new("misread_dir", ParamType::Str, "directory on the serving machine to write every misread line's rectified input into, as the recognizer saw it").host_resolved())
        .output(BlobSpec::new("readings", Media::Text, "JSONL, one line per text object: sample, object, truth, predicted, confidence"))
}

pub fn manifest() -> Manifest {
    Manifest::new(MODEL, "Compact CTC text-line recognizers (crnn, mixer, lcnet): reading, training, fine-tuning and evaluation.", vec![recognize_spec(), train_spec(), finetune_spec(), eval_spec()])
}

/// The recognizer behind the manifest, over one checkpoint (none serves only `train`).
#[derive(Default)]
pub struct TextRecProvider {
    weights: Option<String>,
    resident: Arc<Hot<String, TextRec>>,
}

impl TextRecProvider {
    pub fn new(weights: Option<String>) -> TextRecProvider {
        TextRecProvider { weights, ..TextRecProvider::default() }
    }
}

pub fn provider(assembly: &capability::Assembly) -> Result<Arc<dyn Provider>, String> {
    Ok(Arc::new(TextRecProvider::new(assembly.role_path("weights").ok())))
}

impl Provider for TextRecProvider {
    fn manifest(&self) -> Manifest {
        manifest()
    }
    fn action(&self, name: &str) -> Option<Arc<dyn Action>> {
        let weights = self.weights.clone();
        match name {
            "recognize" => Some(Arc::new(RecognizeAction { weights, resident: self.resident.clone() })),
            "train" => Some(Arc::new(TrainAction { weights: None })),
            "finetune" => Some(Arc::new(TrainAction { weights })),
            "eval" => Some(Arc::new(EvalAction { weights })),
            _ => None,
        }
    }
}

fn need(weights: &Option<String>, action: &str) -> Result<String, String> {
    weights.clone().ok_or_else(|| format!("textrec {action}: no recognizer checkpoint (train one, or name it with --weights)"))
}

/// Parse `regions`: each a box `[x, y, w, h]` or four corners.
pub fn parse_regions(text: &str, w: u32, h: u32) -> Result<Vec<[[f32; 2]; 4]>, String> {
    if text.trim().is_empty() {
        let (w, h) = (w as f32, h as f32);
        return Ok(vec![[[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]]);
    }
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Region {
        Box([f32; 4]),
        Quad([[f32; 2]; 4]),
    }
    let regions: Vec<Region> = serde_json::from_str(text).map_err(|e| format!("regions: {e}"))?;
    if regions.len() > MAX_REGIONS {
        return Err(format!("regions: {} regions exceed the limit of {MAX_REGIONS}", regions.len()));
    }
    regions
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            let q = match r {
                Region::Box([x, y, bw, bh]) => [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]],
                Region::Quad(q) => q,
            };
            if q.iter().flatten().any(|v| !v.is_finite() || v.abs() > 1e6) {
                return Err(format!("regions[{i}]: a coordinate is not finite or is out of range"));
            }
            Ok(q)
        })
        .collect()
}

struct RecognizeAction {
    weights: Option<String>,
    resident: Arc<Hot<String, TextRec>>,
}

impl Action for RecognizeAction {
    fn spec(&self) -> ActionSpec {
        recognize_spec()
    }

    fn run(&self, inv: &Invocation, _progress: &mut dyn FnMut(Progress)) -> ActionResult {
        inv.cancel.check()?;
        let weights = need(&self.weights, "recognize")?;
        let beam = inv.get_i64("beam").unwrap_or(1).max(1) as usize;
        let (hwc, w, h) = capability::blob::decode_image(inv, "image")?;
        let px: Vec<u8> = hwc.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
        let img = image::RgbImage::from_raw(w, h, px).ok_or("image: size does not match its pixels")?;
        let regions = parse_regions(&inv.get_str("regions").unwrap_or_default(), w, h)?;
        self.resident.try_get(weights.clone(), || TextRec::load(device(), &weights, 1, false), |model| {
            let charset = Charset::new(&model.cfg.charset)?;
            let ctx = model.ctx();
            let mut readings = Vec::new();
            for q in &regions {
                inv.cancel.check()?;
                model.set_images(&data::vision::line(&img, q, model.cfg.width, model.cfg.height, None)?)?;
                let d = model.decode(&model.logits(&ctx), beam).swap_remove(0);
                let confidence = d.char_conf.iter().copied().fold(1.0f32, f32::min);
                readings.push(json!({"text": charset.decode(&d.labels), "confidence": confidence, "char_conf": d.char_conf}));
            }
            let text = serde_json::to_string(&readings).map_err(|e| e.to_string())?;
            Ok(Outcome::new().set("count", json!(readings.len())).set("readings", json!(readings)).blob("readings", Blob::new(Media::Text, text.into_bytes())))
        })
    }
}

struct TrainAction {
    /// The checkpoint a fine-tune continues; `None` for `train`.
    weights: Option<String>,
}

pub fn options_of(inv: &Invocation, seed: u64) -> Result<TrainOptions, String> {
    let d = TrainOptions::default();
    let int = |k: &str, v: u32| inv.get_i64(k).map_or(v, |x| x.max(0) as u32);
    Ok(TrainOptions {
        arch: Arch::parse(&inv.get_str("arch").unwrap_or_else(|| "crnn".into()))?,
        height: int("height", d.height),
        width: int("width", d.width),
        charset: inv.get_str("charset").unwrap_or_default(),
        steps: int("steps", d.steps).max(1),
        batch: int("batch", d.batch).max(1),
        lr: inv.get_f64("lr").map_or(d.lr, |v| v as f32),
        wd: inv.get_f64("wd").map_or(d.wd, |v| v as f32),
        warmup: int("warmup", d.warmup),
        seed,
        workers: int("workers", d.workers as u32).max(1) as usize,
        augment: inv.get_bool("augment").unwrap_or(d.augment),
        eval_every: int("eval_every", d.eval_every),
        activations: inv.get_str("activations").map(|a| SavedPolicy::parse_activations(&a)).transpose()?,
    })
}

impl Action for TrainAction {
    fn spec(&self) -> ActionSpec {
        if self.weights.is_some() {
            finetune_spec()
        } else {
            train_spec()
        }
    }

    fn run(&self, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        inv.cancel.check()?;
        let verb = if self.weights.is_some() { "finetune" } else { "train" };
        let data = inv.get_str("data").ok_or_else(|| format!("textrec {verb}: missing required param 'data'"))?;
        let save = inv.get_str("save").ok_or_else(|| format!("textrec {verb}: missing required param 'save'"))?;
        let seed = inv.get_i64("seed").map_or_else(data::rng::random_seed, |s| s as u64);
        let opts = options_of(inv, seed).map_err(|e| format!("textrec {verb}: {e}"))?;
        let report = train::run(Path::new(&data), self.weights.as_deref(), &save, &opts, &mut |step, steps, loss| {
            progress(Progress::step(step + 1, steps, format!("loss {loss:.4}")));
            !inv.cancel.is_cancelled()
        })
        .map_err(|e| format!("textrec {verb}: {e}"))?;
        if report.steps_run < opts.steps {
            progress(Progress::step(report.steps_run, opts.steps, format!("cancelled after step {} (the checkpoint at {save} holds the best one so far)", report.steps_run)));
            return Err(capability::failure::CANCELLED.to_string());
        }
        let r = serde_json::to_value(&report).map_err(|e| e.to_string())?;
        Ok(Outcome::new().set("report", r).set("seed", json!(seed)).set("saved", json!(save)))
    }
}

struct EvalAction {
    weights: Option<String>,
}

impl Action for EvalAction {
    fn spec(&self) -> ActionSpec {
        eval_spec()
    }

    fn run(&self, inv: &Invocation, _progress: &mut dyn FnMut(Progress)) -> ActionResult {
        inv.cancel.check()?;
        let weights = need(&self.weights, "eval")?;
        let data = inv.get_str("data").ok_or("textrec eval: missing required param 'data'")?;
        let split = Split::parse(&inv.get_str("split").unwrap_or_else(|| "val".into()))?;
        let beam = inv.get_i64("beam").unwrap_or(1).max(1) as usize;
        let batch = inv.get_i64("batch").unwrap_or(64).max(1) as u32;
        let ds = data::vision::Dataset::open(Path::new(&data))?;
        let model = TextRec::load(device(), &weights, batch, false)?;
        let dump = inv.get_str("misread_dir").filter(|p| !p.is_empty());
        let (score, readings) = train::evaluate_dumping(&model, &ds, split, beam, dump.as_deref().map(Path::new))?;
        let mut lines = String::new();
        for r in &readings {
            lines += &serde_json::to_string(r).map_err(|e| e.to_string())?;
            lines.push('\n');
        }
        Ok(Outcome::new().set("score", serde_json::to_value(&score).map_err(|e| e.to_string())?).blob("readings", Blob::new(Media::Text, lines.into_bytes())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_parse_as_boxes_or_corners_and_default_to_the_whole_image() {
        assert_eq!(parse_regions("", 10, 4).unwrap(), vec![[[0.0, 0.0], [10.0, 0.0], [10.0, 4.0], [0.0, 4.0]]]);
        let r = parse_regions("[[1,2,3,4],[[0,0],[5,1],[5,4],[0,3]]]", 10, 4).unwrap();
        assert_eq!(r[0], [[1.0, 2.0], [4.0, 2.0], [4.0, 6.0], [1.0, 6.0]]);
        assert_eq!(r[1][1], [5.0, 1.0]);
        assert!(parse_regions("[[1,2,3]]", 10, 4).is_err());
        assert!(parse_regions("[[1e9,2,3,4]]", 10, 4).is_err());
    }

    #[test]
    fn the_manifest_declares_its_four_actions() {
        let m = manifest();
        let names: Vec<_> = m.actions.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, ["recognize", "train", "finetune", "eval"]);
    }
}
