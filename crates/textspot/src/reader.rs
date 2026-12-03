// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for reading number plates, labels
// and codes in camera images end to end on the client's own hardware for its
// clients. If your team needs expertise in deployable detection plus
// recognition pipelines then you can procure our services by sending an email
// to info@swedishembedded.com.

//! One resident reading pipeline: the detector finds text regions, each is
//! rectified from its box into the recognizer's input, the recognizer reads it.
//! Both models stay loaded on one card (the recognizer's kernels on the
//! detector's device), and each stage's wall time is measured after its
//! results reached the host, so the timings include the device work.

use std::time::Instant;

use data::vision::line;
use gpu_core::Gpu;
use serde::Serialize;
use textrec::grammar::Grammar;
use textrec::TextRec;
use yolov8::Yolo;

/// How the pipeline reads.
#[derive(Clone, Debug)]
pub struct ReadOptions {
    /// Detector confidence threshold.
    pub conf: f32,
    /// Detector NMS IoU threshold.
    pub iou: f32,
    /// Prefix beam width; 1 decodes greedily.
    pub beam: usize,
    /// Each detected box grows by this fraction of its height on every side
    /// before it is rectified (on top of the recognizer's own line margin).
    pub pad: f32,
    /// The text grammar readings are decoded under, if any.
    pub grammar: Option<Grammar>,
    /// With several recognizers: which of their readings of a region is kept.
    pub pick: Pick,
}

/// Which reading of a region an ensemble keeps: a grammatical one before any other, then the one scoring highest
/// here (ties keep the earlier recognizer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    /// The reading whose least confident character is most confident.
    MinConfidence,
    /// The reading the recognizer finds most probable as a whole (its beam log-probability).
    LogProbability,
}

impl Pick {
    pub fn parse(name: &str) -> Result<Pick, String> {
        match name {
            "min_confidence" => Ok(Pick::MinConfidence),
            "log_probability" => Ok(Pick::LogProbability),
            other => Err(format!("pick {other:?}: min_confidence or log_probability")),
        }
    }

    /// The number this pick ranks a reading by.
    pub fn score(self, plate: &Plate) -> f64 {
        match self {
            Pick::MinConfidence => f64::from(plate.text_score),
            Pick::LogProbability => plate.logp,
        }
    }
}

/// One region read.
#[derive(Clone, Debug, Serialize)]
pub struct Plate {
    /// `[x, y, w, h]` in image pixels.
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
    pub score: f32,
    pub text: String,
    /// The lowest per-character confidence.
    pub text_score: f32,
    pub char_conf: Vec<f32>,
    /// Whether the grammar accepted the reading (always true without one).
    pub grammatical: bool,
    /// The reading's log-probability under its recognizer.
    pub logp: f64,
    /// Which of the reader's recognizers read it (0 with one).
    pub recognizer: usize,
}

/// Wall time per stage, milliseconds.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Timing {
    pub detect: f64,
    pub rectify: f64,
    pub recognize: f64,
    pub total: f64,
}

/// The resident models: a detector and one or more recognizers.
pub struct Reader {
    pub detector: Yolo,
    pub recognizers: Vec<TextRec>,
}

impl Reader {
    /// Load the detector and the recognizer onto one card.
    pub fn load(detector: &str, recognizer: &str) -> Result<Reader, String> {
        Reader::load_ensemble(detector, &[recognizer])
    }

    /// Load the detector and several recognizers onto one card; each region is read by every recognizer and the
    /// reading [`ReadOptions::pick`] prefers is kept.
    pub fn load_ensemble(detector: &str, recognizers: &[impl AsRef<str>]) -> Result<Reader, String> {
        if recognizers.is_empty() {
            return Err("a reader needs at least one recognizer".into());
        }
        let (cfg, weights) = yolov8::model::read_checkpoint(detector)?;
        let gpu = if gpu_core::backend_selected() { Gpu::new(yolov8::net::PIPELINES) } else { Gpu::new_cpu(yolov8::net::PIPELINES) };
        let recognizers = recognizers.iter().map(|r| TextRec::load(gpu.new_like(textrec::model::PIPELINES), r.as_ref(), 1, false)).collect::<Result<Vec<_>, _>>()?;
        let detector = Yolo::new_on(gpu, cfg, 1, 0, &weights);
        detector.set_eval(true);
        Ok(Reader { detector, recognizers })
    }

    /// Read every region of `img`.
    pub fn read(&self, img: &image::RgbImage, opts: &ReadOptions) -> Result<(Vec<Plate>, Timing), String> {
        let start = Instant::now();
        // The photograph's own bytes, widened on the device: a quarter of the upload and no host conversion.
        let dets = self.detector.detect_pixels(yolov8::Pixels::Rgb8(img.as_raw()), img.width(), img.height(), opts.conf, opts.iou);
        let detected = Instant::now();
        let (mut rectify, mut recognize) = (0.0, 0.0);
        let mut plates = Vec::with_capacity(dets.len());
        for d in &dets {
            let pad = opts.pad * (d[3] - d[1]);
            let (x0, y0, x1, y1) = (d[0] - pad, d[1] - pad, d[2] + pad, d[3] + pad);
            let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
            let mut best: Option<Plate> = None;
            for (n, rec) in self.recognizers.iter().enumerate() {
                let t0 = Instant::now();
                let chw = line(img, &corners, rec.cfg.width, rec.cfg.height, None)?;
                rec.set_images(&chw)?;
                let t1 = Instant::now();
                let logits = rec.logits(&rec.ctx());
                let (decoded, grammatical) = match &opts.grammar {
                    Some(g) => rec.decode_constrained(&logits, opts.beam, g)?,
                    None => (rec.decode(&logits, opts.beam).swap_remove(0), true),
                };
                let t2 = Instant::now();
                rectify += (t1 - t0).as_secs_f64() * 1e3;
                recognize += (t2 - t1).as_secs_f64() * 1e3;
                let charset = data::vision::Charset::new(&rec.cfg.charset)?;
                let text_score = decoded.char_conf.iter().copied().fold(1.0f32, f32::min);
                let plate = Plate { bbox: [d[0], d[1], d[2] - d[0], d[3] - d[1]], score: d[4], text: charset.decode(&decoded.labels), text_score, char_conf: decoded.char_conf, grammatical, logp: decoded.logp, recognizer: n };
                let key = |p: &Plate| (p.grammatical, opts.pick.score(p));
                if best.as_ref().is_none_or(|b| key(&plate) > key(b)) {
                    best = Some(plate);
                }
            }
            plates.extend(best);
        }
        let detect = (detected - start).as_secs_f64() * 1e3;
        Ok((plates, Timing { detect, rectify, recognize, total: start.elapsed().as_secs_f64() * 1e3 }))
    }
}
