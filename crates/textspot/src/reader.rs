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
}

/// Wall time per stage, milliseconds.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Timing {
    pub detect: f64,
    pub rectify: f64,
    pub recognize: f64,
    pub total: f64,
}

/// The two resident models.
pub struct Reader {
    pub detector: Yolo,
    pub recognizer: TextRec,
}

impl Reader {
    /// Load the detector and the recognizer onto one card.
    pub fn load(detector: &str, recognizer: &str) -> Result<Reader, String> {
        let (cfg, weights) = yolov8::model::read_checkpoint(detector)?;
        let gpu = if gpu_core::backend_selected() { Gpu::new(yolov8::net::PIPELINES) } else { Gpu::new_cpu(yolov8::net::PIPELINES) };
        let rec_gpu = gpu.new_like(textrec::model::PIPELINES);
        let detector = Yolo::new_on(gpu, cfg, 1, 0, &weights);
        detector.set_eval(true);
        let recognizer = TextRec::load(rec_gpu, recognizer, 1, false)?;
        Ok(Reader { detector, recognizer })
    }

    /// Read every region of `img`.
    pub fn read(&self, img: &image::RgbImage, opts: &ReadOptions) -> Result<(Vec<Plate>, Timing), String> {
        let start = Instant::now();
        // The photograph's own bytes, widened on the device: a quarter of the upload and no host conversion.
        let dets = self.detector.detect_pixels(yolov8::Pixels::Rgb8(img.as_raw()), img.width(), img.height(), opts.conf, opts.iou);
        let detected = Instant::now();
        let charset = data::vision::Charset::new(&self.recognizer.cfg.charset)?;
        let ctx = self.recognizer.ctx();
        let (mut rectify, mut recognize) = (0.0, 0.0);
        let mut plates = Vec::with_capacity(dets.len());
        for d in &dets {
            let t0 = Instant::now();
            let pad = opts.pad * (d[3] - d[1]);
            let (x0, y0, x1, y1) = (d[0] - pad, d[1] - pad, d[2] + pad, d[3] + pad);
            let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
            let chw = line(img, &corners, self.recognizer.cfg.width, self.recognizer.cfg.height, None)?;
            self.recognizer.set_images(&chw)?;
            let t1 = Instant::now();
            let logits = self.recognizer.logits(&ctx);
            let (decoded, grammatical) = match &opts.grammar {
                Some(g) => self.recognizer.decode_constrained(&logits, opts.beam, g)?,
                None => (self.recognizer.decode(&logits, opts.beam).swap_remove(0), true),
            };
            let t2 = Instant::now();
            rectify += (t1 - t0).as_secs_f64() * 1e3;
            recognize += (t2 - t1).as_secs_f64() * 1e3;
            let text_score = decoded.char_conf.iter().copied().fold(1.0f32, f32::min);
            plates.push(Plate { bbox: [d[0], d[1], d[2] - d[0], d[3] - d[1]], score: d[4], text: charset.decode(&decoded.labels), text_score, char_conf: decoded.char_conf, grammatical });
        }
        let detect = (detected - start).as_secs_f64() * 1e3;
        Ok((plates, Timing { detect, rectify, recognize, total: start.elapsed().as_secs_f64() * 1e3 }))
    }
}
