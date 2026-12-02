// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluation protocols that make text-spotting
// results comparable and honest for its clients. If your team needs expertise
// in measuring detection and OCR pipelines then you can procure our services
// by sending an email to info@swedishembedded.com.

//! Scoring a text-spotting pipeline's predictions against a `vision.dataset/v1`
//! truth split.
//!
//! The predictions are one JSON line per image (what [`crate::caps::read_dataset`]
//! writes): `{"id", "objects": [{"box": [x, y, w, h], "score", "text"?,
//! "text_score"?}], "timing_ms"?: {stage: ms}}`. Every image of the split is
//! scored; an image with no line has no detections, a line of another split is
//! counted and ignored, a line of an unknown or repeated id is refused.
//!
//! Per image, predictions are matched one to one to truth objects greedily by
//! descending score at IoU at least `iou`. Detection recall and precision come
//! from those matches, mAP50 is the area under the precision-recall curve at
//! IoU 0.5 over all scores, and the end-to-end recall is the share of truth
//! objects with text whose match reads it exactly, after [`text::normalise`]
//! (uppercase, spaces, `-` and `.` dropped) on both sides. Metrics are given
//! overall and per `meta.region` of the samples, with every miss and misread
//! listed, and each timing stage's percentiles.

mod matching;
mod metrics;
mod text;
mod timing;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use data::vision::{Dataset, Split};
use serde::{Deserialize, Serialize};

pub use metrics::{Failure, FailureKind, Metrics};
pub use timing::StageTiming;

use metrics::{evaluate, failures, ImageData, PredictedObject, TruthObject};

/// The region reported for samples without `meta.region`.
const UNKNOWN_REGION: &str = "unknown";
/// The schema of the report.
pub const REPORT_SCHEMA: &str = "textspot.score/v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PredictionLine {
    id: String,
    objects: Vec<PredictionObject>,
    timing_ms: Option<BTreeMap<String, f64>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PredictionObject {
    #[serde(rename = "box")]
    bbox: [f32; 4],
    score: f32,
    text: Option<String>,
    /// Carried for analysis; no metric uses it.
    #[allow(dead_code)]
    text_score: Option<f32>,
}

/// The scoring report.
#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub schema: &'static str,
    pub split: Split,
    pub iou: f32,
    pub images: usize,
    /// Prediction lines for samples of other splits, not scored.
    pub ignored_other_split: usize,
    pub overall: Metrics,
    pub regions: BTreeMap<String, Metrics>,
    pub timing_ms: BTreeMap<String, StageTiming>,
    pub failures: Vec<Failure>,
}

/// Score the predictions file `predictions` against `split` of `truth` at `iou` (in (0, 1]).
pub fn score(truth: &Dataset, split: Split, predictions: &Path, iou: f32) -> Result<Report, String> {
    if !(iou > 0.0 && iou <= 1.0) {
        return Err(format!("the IoU must be in (0, 1], got {iou}"));
    }
    let mut images: BTreeMap<String, ImageData> = BTreeMap::new();
    let mut other_split: BTreeSet<&str> = BTreeSet::new();
    for sample in &truth.samples {
        if sample.split != split {
            other_split.insert(&sample.id);
            continue;
        }
        let region = sample.meta.get("region").map_or(UNKNOWN_REGION, String::as_str);
        let objects = sample.objects.iter().map(|o| TruthObject { bbox: o.bbox, text: o.text.clone() }).collect();
        images.insert(sample.id.clone(), ImageData { id: sample.id.clone(), region: region.to_string(), truth: objects, predictions: Vec::new() });
    }

    let text = std::fs::read_to_string(predictions).map_err(|e| format!("{}: {e}", predictions.display()))?;
    let mut seen = BTreeSet::new();
    let mut ignored_other_split = 0;
    let mut stage_samples: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (n, raw) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let at = format!("{}: prediction {}", predictions.display(), n + 1);
        let line: PredictionLine = serde_json::from_str(raw).map_err(|e| format!("{at}: {e}"))?;
        if !seen.insert(line.id.clone()) {
            return Err(format!("{at}: id {} appears twice", line.id));
        }
        let Some(image) = images.get_mut(&line.id) else {
            if other_split.contains(line.id.as_str()) {
                ignored_other_split += 1;
                continue;
            }
            return Err(format!("{at}: unknown id {}", line.id));
        };
        for object in line.objects {
            let [x, y, w, h] = object.bbox;
            if ![x, y, w, h, object.score].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0 {
                return Err(format!("{at}: box {:?} with score {} must be finite with positive size", object.bbox, object.score));
            }
            image.predictions.push(PredictedObject { bbox: object.bbox, score: object.score, text: object.text });
        }
        for (stage, ms) in line.timing_ms.into_iter().flatten() {
            if !ms.is_finite() || ms < 0.0 {
                return Err(format!("{at}: timing {stage} = {ms} must be a non-negative number"));
            }
            stage_samples.entry(stage).or_default().push(ms);
        }
    }

    let all: Vec<&ImageData> = images.values().collect();
    let mut by_region: BTreeMap<&str, Vec<&ImageData>> = BTreeMap::new();
    for image in &all {
        by_region.entry(&image.region).or_default().push(image);
    }
    Ok(Report {
        schema: REPORT_SCHEMA,
        split,
        iou,
        images: all.len(),
        ignored_other_split,
        overall: evaluate(&all, iou),
        regions: by_region.into_iter().map(|(region, set)| (region.to_string(), evaluate(&set, iou))).collect(),
        timing_ms: timing::summarise(stage_samples),
        failures: failures(&all, iou),
    })
}
