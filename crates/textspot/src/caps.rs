// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving end-to-end text and
// plate reading as one API for its clients. If your team needs expertise in
// deployable vision pipelines then you can procure our services by sending an
// email to info@swedishembedded.com.

//! `brain/textspot`: `read` one image, or `read_dataset` every image of a
//! split of a `vision.dataset/v1` directory into predictions (one JSON line
//! per image: its id, its regions with their texts and scores, the stage
//! timings) and a latency summary.

use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use capability::{hot::Hot, Action, ActionResult, ActionSpec, Blob, BlobSpec, Invocation, Manifest, Media, Outcome, ParamSpec, ParamType, Progress, Provider};
use data::vision::{Dataset, Split};
use serde_json::json;
use textrec::grammar::Grammar;

use crate::reader::{ReadOptions, Reader, Timing};

pub const MODEL: &str = "brain/textspot";

pub fn reading_params(spec: ActionSpec) -> ActionSpec {
    spec.param(ParamSpec::new("conf", ParamType::Float, "detector confidence threshold").min(0.0).max(capability::bounds::UNIT).default(json!(0.25)))
        .param(ParamSpec::new("iou", ParamType::Float, "detector NMS IoU threshold").min(0.0).max(capability::bounds::UNIT).default(json!(0.45)))
        .param(ParamSpec::new("beam", ParamType::Int, "prefix beam width; 1 decodes greedily").min(1.0).max(64.0).default(json!(1)))
        .param(ParamSpec::new("pad", ParamType::Float, "each detected box grows by this fraction of its height on every side before it is read").min(0.0).max(1.0).default(json!(0.0)))
        .param(ParamSpec::new("grammar", ParamType::Str, "readings are decoded under this grammar: alternatives of L (letter), N (digit), A (either) separated by | (e.g. LLLNNNN|LLLNLNN); empty reads freely").default(json!("")))
        .param(ParamSpec::new("pick", ParamType::Enum(vec!["min_confidence".into(), "log_probability".into()]), "with several recognizers: the reading of a region kept is a grammatical one first, then the one with the most confident least-confident character (min_confidence) or the highest log-probability").default(json!("min_confidence")))
}

fn read_spec() -> ActionSpec {
    reading_params(ActionSpec::new("read", "find and read every text region (a number plate) of an image: detect, rectify, recognize").cancellable())
        .input(BlobSpec::new("image", Media::Image, "the image").required())
        .output(BlobSpec::new("plates", Media::Text, "JSON array of {box:[x,y,w,h], score, text, text_score, char_conf, grammatical}"))
}

fn read_dataset_spec() -> ActionSpec {
    reading_params(ActionSpec::new("read_dataset", "read every image of a split of a vision.dataset/v1 directory into predictions with per-stage timings").cancellable())
        .param(ParamSpec::new("data", ParamType::Str, "vision.dataset/v1 directory on the serving machine").required().host_resolved())
        .param(ParamSpec::new("split", ParamType::Enum(vec!["train".into(), "val".into(), "test".into()]), "the split read").default(json!("test")))
        .param(ParamSpec::new("predictions", ParamType::Str, "the file to write the predictions to, as JSONL, on the serving machine").required().host_resolved())
        .param(ParamSpec::new("warmup", ParamType::Int, "images read first and left out of the timing (pipeline creation, first-touch)").min(0.0).max(1000.0).default(json!(3)))
}

pub fn manifest() -> Manifest {
    Manifest::new(MODEL, "End-to-end text spotting (number plates): a detector and a CTC recognizer resident on one card.", vec![read_spec(), read_dataset_spec()])
}

#[derive(Default)]
pub struct TextspotProvider {
    detector: Option<String>,
    recognizer: Option<String>,
    resident: Arc<Hot<(String, String), Reader>>,
}

pub fn provider(assembly: &capability::Assembly) -> Result<Arc<dyn Provider>, String> {
    Ok(Arc::new(TextspotProvider { detector: assembly.role_path("detector").ok(), recognizer: assembly.role_path("recognizer").ok(), ..TextspotProvider::default() }))
}

impl Provider for TextspotProvider {
    fn manifest(&self) -> Manifest {
        manifest()
    }
    fn action(&self, name: &str) -> Option<Arc<dyn Action>> {
        let models = (self.detector.clone(), self.recognizer.clone());
        match name {
            "read" => Some(Arc::new(ReadAction { models, resident: self.resident.clone(), dataset: false })),
            "read_dataset" => Some(Arc::new(ReadAction { models, resident: self.resident.clone(), dataset: true })),
            _ => None,
        }
    }
}

struct ReadAction {
    models: (Option<String>, Option<String>),
    resident: Arc<Hot<(String, String), Reader>>,
    dataset: bool,
}

pub fn options(inv: &Invocation) -> Result<ReadOptions, String> {
    let grammar = inv.get_str("grammar").filter(|g| !g.trim().is_empty()).map(|g| Grammar::parse(&g)).transpose()?;
    Ok(ReadOptions {
        conf: inv.get_f64("conf").unwrap_or(0.25) as f32,
        iou: inv.get_f64("iou").unwrap_or(0.45) as f32,
        beam: inv.get_i64("beam").unwrap_or(1).max(1) as usize,
        pad: inv.get_f64("pad").unwrap_or(0.0) as f32,
        grammar,
        pick: crate::reader::Pick::parse(&inv.get_str("pick").unwrap_or_else(|| "min_confidence".into()))?,
    })
}

/// Mean, p50, p95, p99 and max of `v`.
pub fn summary(v: &mut [f64]) -> serde_json::Value {
    if v.is_empty() {
        return json!(null);
    }
    v.sort_by(f64::total_cmp);
    let q = |p: f64| v[(((v.len() - 1) as f64) * p).round() as usize];
    json!({"mean": v.iter().sum::<f64>() / v.len() as f64, "p50": q(0.5), "p95": q(0.95), "p99": q(0.99), "max": v[v.len() - 1], "n": v.len()})
}

/// What [`read_dataset`] reads and where it writes.
#[derive(Clone, Copy)]
pub struct DatasetRead<'a> {
    pub dataset: &'a Dataset,
    pub split: Split,
    pub options: &'a ReadOptions,
    /// Images read first and left out of the timing.
    pub warmup: usize,
    /// The predictions file written.
    pub out: &'a Path,
}

/// Read every image of the request's split into its predictions file (one
/// JSON line per image: its id, its regions with texts and scores, its stage
/// timings) after the warm-up images; returns the latency summary per stage.
pub fn read_dataset(reader: &Reader, request: &DatasetRead<'_>, cancelled: &dyn Fn() -> bool, progress: &mut dyn FnMut(Progress)) -> Result<serde_json::Value, String> {
    let DatasetRead { dataset: ds, split, options: opts, warmup, out } = *request;
    let indices = ds.split(split);
    let mut file = std::io::BufWriter::new(std::fs::File::create(out).map_err(|e| format!("{}: {e}", out.display()))?);
    let (mut detect, mut rectify, mut recognize, mut total) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &i in indices.iter().take(warmup) {
        reader.read(&ds.decode(i)?, opts)?;
    }
    for (n, &i) in indices.iter().enumerate() {
        if cancelled() {
            return Err(capability::failure::CANCELLED.to_string());
        }
        let (plates, t): (_, Timing) = reader.read(&ds.decode(i)?, opts)?;
        detect.push(t.detect);
        rectify.push(t.rectify);
        recognize.push(t.recognize);
        total.push(t.total);
        let objects: Vec<_> = plates.iter().map(|p| json!({"box": p.bbox, "score": p.score, "text": p.text, "text_score": p.text_score})).collect();
        let line = json!({"id": ds.samples[i].id, "objects": objects, "timing_ms": {"detect": t.detect, "rectify": t.rectify, "recognize": t.recognize, "total": t.total}});
        writeln!(file, "{line}").map_err(|e| e.to_string())?;
        progress(Progress::step(n as u32 + 1, indices.len() as u32, String::new()));
    }
    file.flush().map_err(|e| e.to_string())?;
    Ok(json!({"detect": summary(&mut detect), "rectify": summary(&mut rectify), "recognize": summary(&mut recognize), "total": summary(&mut total)}))
}

impl Action for ReadAction {
    fn spec(&self) -> ActionSpec {
        if self.dataset {
            read_dataset_spec()
        } else {
            read_spec()
        }
    }

    fn run(&self, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        inv.cancel.check()?;
        let (Some(det), Some(rec)) = self.models.clone() else {
            return Err("textspot: name both models (--detector and --recognizer, or have both in the store)".into());
        };
        let opts = options(inv)?;
        self.resident.try_get((det.clone(), rec.clone()), || Reader::load(&det, &rec), |reader| {
            if !self.dataset {
                let (hwc, w, h) = capability::blob::decode_image(inv, "image")?;
                let px: Vec<u8> = hwc.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
                let img = image::RgbImage::from_raw(w, h, px).ok_or("image: size does not match its pixels")?;
                let (plates, timing) = reader.read(&img, &opts)?;
                let text = serde_json::to_string(&plates).map_err(|e| e.to_string())?;
                return Ok(Outcome::new().set("plates", json!(plates)).set("timing_ms", json!(timing)).blob("plates", Blob::new(Media::Text, text.into_bytes())));
            }
            let data = inv.get_str("data").ok_or("textspot read_dataset: missing data")?;
            let out = inv.get_str("predictions").ok_or("textspot read_dataset: missing predictions")?;
            let split = Split::parse(&inv.get_str("split").unwrap_or_else(|| "test".into()))?;
            let warmup = inv.get_i64("warmup").unwrap_or(3).max(0) as usize;
            let ds = Dataset::open(Path::new(&data))?;
            let request = DatasetRead { dataset: &ds, split, options: &opts, warmup, out: Path::new(&out) };
            let timing = read_dataset(reader, &request, &|| inv.cancel.is_cancelled(), progress)?;
            Ok(Outcome::new().set("images", json!(ds.split(split).len())).set("predictions", json!(out)).set("timing_ms", timing))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_summary_reads_percentiles_and_the_manifest_its_actions() {
        let mut v = vec![4.0, 1.0, 3.0, 2.0, 5.0];
        let s = summary(&mut v);
        assert_eq!((s["mean"].as_f64(), s["p50"].as_f64(), s["max"].as_f64()), (Some(3.0), Some(3.0), Some(5.0)));
        let names: Vec<_> = manifest().actions.iter().map(|a| a.name.clone()).collect();
        assert_eq!(names, ["read", "read_dataset"]);
    }
}
