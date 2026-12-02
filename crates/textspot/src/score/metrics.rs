// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluation protocols that make text-spotting
// recognition results comparable and honest for its clients. If your team needs
// expertise in measuring detection and OCR pipelines then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The metrics of the scoring protocol ([`super`]) over a set of images.

use serde::Serialize;

use super::matching::{average_precision, match_image};
use super::text::{levenshtein, normalise};

/// IoU of the legacy recall figure.
const LEGACY_IOU: f64 = 0.4;

/// A truth object.
#[derive(Clone, Debug)]
pub struct TruthObject {
    pub bbox: [f32; 4],
    pub text: Option<String>,
}

/// A predicted object.
#[derive(Clone, Debug)]
pub struct PredictedObject {
    pub bbox: [f32; 4],
    pub score: f32,
    pub text: Option<String>,
}

/// Truth and predictions of one image.
#[derive(Clone, Debug)]
pub struct ImageData {
    pub id: String,
    pub region: String,
    pub truth: Vec<TruthObject>,
    pub predictions: Vec<PredictedObject>,
}

impl ImageData {
    fn matches(&self, threshold: f64) -> Vec<Option<usize>> {
        let truth: Vec<[f32; 4]> = self.truth.iter().map(|t| t.bbox).collect();
        let boxes: Vec<[f32; 4]> = self.predictions.iter().map(|p| p.bbox).collect();
        let scores: Vec<f32> = self.predictions.iter().map(|p| p.score).collect();
        match_image(&truth, &boxes, &scores, threshold)
    }

    /// Whether a matched pair reads the same after normalisation (a missing prediction reads as empty).
    pub(super) fn reads_equal(&self, truth: usize, prediction: usize) -> bool {
        let want = self.truth[truth].text.as_deref().map(normalise);
        want.is_none_or(|want| {
            want == normalise(self.predictions[prediction].text.as_deref().unwrap_or(""))
        })
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Detection {
    pub truth: usize,
    pub predictions: usize,
    pub true_positives: usize,
    pub false_positives: usize,
    pub false_negatives: usize,
    pub recall: Option<f64>,
    pub precision: Option<f64>,
    pub recall_legacy_iou_0_4: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Ocr {
    /// Matched objects whose truth has text.
    pub evaluated: usize,
    pub correct_normalised: usize,
    pub correct_raw: usize,
    pub accuracy_normalised: Option<f64>,
    pub accuracy_raw: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct EndToEnd {
    /// Truth objects that have text.
    pub truth_with_text: usize,
    pub correct: usize,
    pub recall: Option<f64>,
    pub precision: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Cer {
    pub matched: Option<f64>,
    pub end_to_end: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ImageExact {
    pub images: usize,
    pub exact: usize,
    pub rate: Option<f64>,
}

/// Every metric over one set of images.
#[derive(Clone, Debug, Serialize)]
pub struct Metrics {
    pub images: usize,
    pub detection: Detection,
    pub map50: Option<f64>,
    pub map50_95: Option<f64>,
    pub ocr: Ocr,
    pub end_to_end: EndToEnd,
    pub cer: Cer,
    pub image_exact_match: ImageExact,
}

fn ratio(numerator: usize, denominator: usize) -> Option<f64> {
    (denominator > 0).then(|| numerator as f64 / denominator as f64)
}

/// Average precision at one IoU threshold over all `images` ranked together.
fn ap_at(images: &[&ImageData], threshold: f64) -> Option<f64> {
    let truth_count = images.iter().map(|i| i.truth.len()).sum();
    let mut ranked: Vec<(f32, bool)> = images
        .iter()
        .flat_map(|image| {
            let matches = image.matches(threshold);
            image
                .predictions
                .iter()
                .zip(matches)
                .map(|(p, m)| (p.score, m.is_some()))
        })
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let hits: Vec<bool> = ranked.into_iter().map(|(_, hit)| hit).collect();
    average_precision(&hits, truth_count)
}

/// All metrics of `images` at IoU `threshold`.
pub fn evaluate(images: &[&ImageData], threshold: f32) -> Metrics {
    let threshold = f64::from(threshold);
    let (mut truth, mut predictions, mut tp, mut legacy_tp) = (0, 0, 0, 0);
    let (mut ocr_n, mut ocr_norm, mut ocr_raw) = (0, 0, 0);
    let (mut text_truth, mut e2e_correct) = (0, 0);
    let (mut matched_dist, mut matched_len, mut unmatched_len) = (0, 0, 0);
    let mut exact_images = 0;

    for image in images {
        let matches = image.matches(threshold);
        let mut truth_matched = vec![false; image.truth.len()];
        let mut image_exact = true;
        for (p, m) in matches.iter().enumerate() {
            match m {
                Some(t) => {
                    truth_matched[*t] = true;
                    image_exact &= image.reads_equal(*t, p);
                }
                None => image_exact = false,
            }
        }
        for (t, plate) in image.truth.iter().enumerate() {
            let Some(text) = plate.text.as_deref() else {
                continue;
            };
            let reference = normalise(text);
            text_truth += 1;
            match matches.iter().position(|m| *m == Some(t)) {
                Some(p) => {
                    let predicted = image.predictions[p].text.as_deref();
                    let read = normalise(predicted.unwrap_or(""));
                    ocr_n += 1;
                    ocr_raw += usize::from(predicted == Some(text));
                    ocr_norm += usize::from(read == reference);
                    e2e_correct += usize::from(read == reference);
                    matched_dist += levenshtein(&reference, &read);
                    matched_len += reference.chars().count();
                }
                None => unmatched_len += reference.chars().count(),
            }
        }
        image_exact &= truth_matched.iter().all(|m| *m);
        exact_images += usize::from(image_exact);
        truth += image.truth.len();
        predictions += image.predictions.len();
        tp += matches.iter().flatten().count();
        legacy_tp += image.matches(LEGACY_IOU).iter().flatten().count();
    }

    let aps: Vec<Option<f64>> = (0..10)
        .map(|k| ap_at(images, 0.5 + 0.05 * f64::from(k)))
        .collect();
    Metrics {
        images: images.len(),
        detection: Detection {
            truth,
            predictions,
            true_positives: tp,
            false_positives: predictions - tp,
            false_negatives: truth - tp,
            recall: ratio(tp, truth),
            precision: ratio(tp, predictions),
            recall_legacy_iou_0_4: ratio(legacy_tp, truth),
        },
        map50: ap_at(images, 0.5),
        map50_95: aps
            .iter()
            .copied()
            .sum::<Option<f64>>()
            .map(|sum| sum / 10.0),
        ocr: Ocr {
            evaluated: ocr_n,
            correct_normalised: ocr_norm,
            correct_raw: ocr_raw,
            accuracy_normalised: ratio(ocr_norm, ocr_n),
            accuracy_raw: ratio(ocr_raw, ocr_n),
        },
        end_to_end: EndToEnd {
            truth_with_text: text_truth,
            correct: e2e_correct,
            recall: ratio(e2e_correct, text_truth),
            precision: ratio(e2e_correct, predictions),
        },
        cer: Cer {
            matched: ratio(matched_dist, matched_len),
            end_to_end: ratio(matched_dist + unmatched_len, matched_len + unmatched_len),
        },
        image_exact_match: ImageExact {
            images: images.len(),
            exact: exact_images,
            rate: ratio(exact_images, images.len()),
        },
    }
}

/// What went wrong with one object.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    Missed,
    FalsePositive,
    Misread,
}

/// One entry of the failure list.
#[derive(Clone, Debug, Serialize)]
pub struct Failure {
    pub id: String,
    pub kind: FailureKind,
    pub truth_text: Option<String>,
    pub predicted_text: Option<String>,
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
    pub score: Option<f32>,
}

/// Every miss, false positive and misread of `images` at IoU `threshold`.
pub fn failures(images: &[&ImageData], threshold: f32) -> Vec<Failure> {
    let mut found = Vec::new();
    for image in images {
        let matches = image.matches(f64::from(threshold));
        for (p, m) in matches.iter().enumerate() {
            let pred = &image.predictions[p];
            let entry = |kind, truth_text| Failure {
                id: image.id.clone(),
                kind,
                truth_text,
                predicted_text: pred.text.clone(),
                bbox: pred.bbox,
                score: Some(pred.score),
            };
            match m {
                None => found.push(entry(FailureKind::FalsePositive, None)),
                Some(t) if !image.reads_equal(*t, p) => {
                    found.push(entry(FailureKind::Misread, image.truth[*t].text.clone()));
                }
                Some(_) => {}
            }
        }
        for (t, plate) in image.truth.iter().enumerate() {
            if !matches.contains(&Some(t)) {
                found.push(Failure {
                    id: image.id.clone(),
                    kind: FailureKind::Missed,
                    truth_text: plate.text.clone(),
                    predicted_text: None,
                    bbox: plate.bbox,
                    score: None,
                });
            }
        }
    }
    found
}
