// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training text recognizers on a
// client's own imagery and keeping only the version that measures best for its
// clients. If your team needs expertise in OCR training pipelines then you can
// procure our services by sending an email to info@swedishembedded.com.

//! Training a recognizer on the text-bearing objects of a `vision.dataset/v1`
//! directory, and measuring one on a split of it.
//!
//! Each training item is one object with a transcription, rectified from its
//! corners into the recognizer's input with seeded augmentation; items stream
//! from decode workers in a deterministic order. The checkpoint kept is the
//! one with the best validation exact-match accuracy (lowest character error
//! rate on ties), or the last one when the dataset has no validation lines.

use std::path::Path;
use std::sync::Arc;

use data::rng::Rng;
use data::vision::{line, Charset, Dataset, LineAugment, Prepare, Sample, Split, Stream, StreamOptions};
use serde::Serialize;

use crate::config::{Arch, TextRecConfig};
use crate::model::{device, TextRec};

/// Every knob of a run.
#[derive(Clone, Debug)]
pub struct TrainOptions {
    pub arch: Arch,
    pub height: u32,
    pub width: u32,
    /// The alphabet; empty takes every character the training lines use, sorted.
    pub charset: String,
    pub steps: u32,
    pub batch: u32,
    pub lr: f32,
    pub wd: f32,
    /// Linear warm-up steps before the cosine decay.
    pub warmup: u32,
    pub seed: u64,
    pub workers: usize,
    pub augment: bool,
    /// Steps between validations; 0 validates only at the end.
    pub eval_every: u32,
    /// What the backward keeps of the forward; `None` keeps everything.
    pub activations: Option<model::saved::SavedPolicy>,
}

impl TrainOptions {
    /// The rate of every step: linear warm-up to `lr` over `warmup` steps, then cosine decay to a twentieth of it.
    pub fn lr_schedule(&self) -> model::LrSchedule {
        model::LrSchedule { peak: self.lr, floor: 0.05 * self.lr, warmup: self.warmup, hold: 0, decay_iters: self.steps }
    }
}

impl Default for TrainOptions {
    fn default() -> TrainOptions {
        TrainOptions {
            arch: Arch::Crnn,
            height: 48,
            width: 160,
            charset: String::new(),
            steps: 2000,
            batch: 64,
            lr: 2e-3,
            wd: 1e-4,
            warmup: 200,
            seed: data::rng::random_seed(),
            workers: 8,
            augment: true,
            eval_every: 500,
            activations: None,
        }
    }
}

/// How well a recognizer reads a split.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Score {
    pub lines: usize,
    pub exact: usize,
    pub accuracy: f64,
    /// Character edit distance over reference characters.
    pub cer: f64,
}

/// One line's reading.
#[derive(Clone, Debug, Serialize)]
pub struct Reading {
    pub sample: String,
    pub object: usize,
    pub truth: String,
    pub predicted: String,
    pub confidence: f32,
}

/// What a run did.
#[derive(Clone, Debug, Serialize)]
pub struct TrainReport {
    pub arch: String,
    pub params: usize,
    pub charset: String,
    pub first_loss: f32,
    pub last_loss: f32,
    pub steps_run: u32,
    pub train_lines: usize,
    pub val_lines: usize,
    pub evaluations: Vec<(u32, Score)>,
    /// The kept checkpoint's step and validation score.
    pub kept: Option<(u32, Score)>,
}

/// The `(sample, object)` pairs of `split` that carry text.
pub fn text_lines(ds: &Dataset, split: Split) -> Vec<(usize, usize)> {
    ds.split(split).into_iter().flat_map(|i| ds.samples[i].objects.iter().enumerate().filter(|(_, o)| o.text.is_some()).map(move |(j, _)| (i, j))).collect()
}

/// Levenshtein distance between two character sequences.
pub fn edit_distance(a: &[char], b: &[char]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + (ca != cb) as usize).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Read every text line of `split` (unaugmented, in order) and score it.
pub fn evaluate(model: &TextRec, ds: &Dataset, split: Split, beam: usize) -> Result<(Score, Vec<Reading>), String> {
    evaluate_dumping(model, ds, split, beam, None)
}

/// [`evaluate`], also writing every misread line's rectified input, exactly as
/// the recognizer saw it, as `<dir>/<sample>-<object>.png` (failure analysis).
pub fn evaluate_dumping(model: &TextRec, ds: &Dataset, split: Split, beam: usize, misread_dir: Option<&Path>) -> Result<(Score, Vec<Reading>), String> {
    let readings = read_lines(model, ds, &text_lines(ds, split), beam, misread_dir)?;
    Ok((score(&readings), readings))
}

/// Read `lines` (unaugmented, in order), writing misread inputs into `misread_dir` as [`evaluate_dumping`] does.
pub fn read_lines(model: &TextRec, ds: &Dataset, lines: &[(usize, usize)], beam: usize, misread_dir: Option<&Path>) -> Result<Vec<Reading>, String> {
    let charset = Charset::new(&model.cfg.charset)?;
    let ctx = model.ctx();
    let (w, h) = (model.cfg.width, model.cfg.height);
    let one = (3 * w * h) as usize;
    let mut readings = Vec::with_capacity(lines.len());
    for_batches(model, ds, lines, |chunk, chw| {
        let decoded = model.decode(&model.logits(&ctx), beam);
        for (k, (&(si, oi), d)) in chunk.iter().zip(decoded).enumerate() {
            let s = &ds.samples[si];
            let conf = d.char_conf.iter().copied().fold(1.0f32, f32::min);
            let r = Reading { sample: s.id.clone(), object: oi, truth: s.objects[oi].text.clone().unwrap_or_default(), predicted: charset.decode(&d.labels), confidence: conf };
            if let (Some(dir), true) = (misread_dir, r.truth != r.predicted) {
                save_chw(&chw[k * one..(k + 1) * one], w, h, &dir.join(format!("{}-{oi}.png", s.id)))?;
            }
            readings.push(r);
        }
        Ok(())
    })?;
    Ok(readings)
}

/// Upload `lines` (rectified from their corners, unaugmented) a batch at a
/// time and call `f(chunk, chw)` on each: `chunk` the batch's lines, `chw`
/// what was uploaded (a short last batch padded with copies of its first line).
pub(crate) fn for_batches(model: &TextRec, ds: &Dataset, lines: &[(usize, usize)], mut f: impl FnMut(&[(usize, usize)], &[f32]) -> Result<(), String>) -> Result<(), String> {
    let (b, w, h) = (model.batch as usize, model.cfg.width, model.cfg.height);
    let one = (3 * w * h) as usize;
    for chunk in lines.chunks(b) {
        let mut chw = Vec::with_capacity(b * one);
        for &(si, oi) in chunk {
            let img = ds.decode(si)?;
            chw.extend(line(&img, &ds.samples[si].objects[oi].corners(), w, h, None)?);
        }
        while chw.len() < b * one {
            chw.extend_from_within(0..one);
        }
        model.set_images(&chw)?;
        f(chunk, &chw)?;
    }
    Ok(())
}

/// Write a CHW `[0, 1]` image as PNG.
fn save_chw(chw: &[f32], w: u32, h: u32, path: &Path) -> Result<(), String> {
    let plane = (w * h) as usize;
    let img = image::RgbImage::from_fn(w, h, |x, y| {
        let i = (y * w + x) as usize;
        image::Rgb([0, 1, 2].map(|c| (chw[c * plane + i].clamp(0.0, 1.0) * 255.0).round() as u8))
    });
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    img.save(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Exact-match accuracy and character error rate of `readings`.
pub fn score(readings: &[Reading]) -> Score {
    let exact = readings.iter().filter(|r| r.truth == r.predicted).count();
    let (mut dist, mut chars) = (0usize, 0usize);
    for r in readings {
        let (t, p): (Vec<char>, Vec<char>) = (r.truth.chars().collect(), r.predicted.chars().collect());
        dist += edit_distance(&t, &p);
        chars += t.len();
    }
    Score { lines: readings.len(), exact, accuracy: if readings.is_empty() { 0.0 } else { exact as f64 / readings.len() as f64 }, cer: if chars == 0 { 0.0 } else { dist as f64 / chars as f64 } }
}

fn better(a: &Score, b: &Score) -> bool {
    a.accuracy > b.accuracy || (a.accuracy == b.accuracy && a.cer < b.cer)
}

/// Train on `data_dir`, from scratch or from `pretrained` (which then fixes the
/// architecture, geometry and alphabet), keeping the best checkpoint at
/// `save`. `on_step(step, steps, loss)` reports progress; returning `false`
/// stops the run (what was kept stays).
pub fn run(data_dir: &Path, pretrained: Option<&str>, save: &str, opts: &TrainOptions, on_step: &mut dyn FnMut(u32, u32, f32) -> bool) -> Result<TrainReport, String> {
    if opts.steps == 0 || opts.batch == 0 {
        return Err("steps and batch must be at least 1".into());
    }
    let ds = Arc::new(Dataset::open(data_dir)?);
    let train_lines = text_lines(&ds, Split::Train);
    if train_lines.is_empty() {
        return Err(format!("{} has no training lines (objects with text in the train split)", data_dir.display()));
    }
    let val_lines = text_lines(&ds, Split::Val);
    let model = match pretrained {
        Some(path) => TextRec::load(device(), path, opts.batch, true)?,
        None => {
            let charset = if opts.charset.is_empty() {
                let mut cs: Vec<char> = train_lines.iter().flat_map(|&(s, o)| ds.samples[s].objects[o].text.as_deref().unwrap_or("").chars()).collect();
                cs.sort_unstable();
                cs.dedup();
                cs.into_iter().collect()
            } else {
                opts.charset.clone()
            };
            let cfg = TextRecConfig::new(opts.arch, opts.height, opts.width, &charset)?;
            TextRec::new(device(), cfg, opts.batch, None, opts.seed, true)?
        }
    };
    if let Some(policy) = opts.activations {
        model.net.set_saved_policy(policy)?;
    }
    let charset = Charset::new(&model.cfg.charset)?;
    // Every line must be readable by this alphabet and alignable in the frames.
    for &(s, o) in train_lines.iter().chain(&val_lines) {
        let text = ds.samples[s].objects[o].text.as_deref().unwrap_or("");
        let ids = charset.encode(text).map_err(|e| format!("sample {}: {e}", ds.samples[s].id))?;
        if ids.len() > model.cfg.max_label() as usize {
            return Err(format!("sample {}: {text:?} is longer than the {} characters {} frames can hold", ds.samples[s].id, model.cfg.max_label(), model.cfg.frames()));
        }
    }

    let (w, h) = (model.cfg.width, model.cfg.height);
    let aug = LineAugment::DEFAULT;
    let augment = opts.augment;
    let cs = charset.clone();
    let prepare: Arc<Prepare<(Vec<f32>, Vec<u32>)>> = Arc::new(move |s: &Sample, img, rng: &mut Rng| {
        let texts: Vec<usize> = s.objects.iter().enumerate().filter(|(_, o)| o.text.is_some()).map(|(i, _)| i).collect();
        let o = &s.objects[texts[(rng.next_u64() % texts.len() as u64) as usize]];
        let chw = if augment { line(img, &o.corners(), w, h, Some((&aug, rng)))? } else { line(img, &o.corners(), w, h, None)? };
        Ok((chw, cs.encode(o.text.as_deref().unwrap_or(""))?))
    });
    let mut samples: Vec<usize> = train_lines.iter().map(|&(s, _)| s).collect();
    samples.dedup();
    let mut stream = Stream::new(ds.clone(), samples, StreamOptions { seed: opts.seed, start: 0, workers: opts.workers, prefetch: 4 * opts.batch as usize, shuffle: true }, prepare)?;

    let ctx = model.ctx();
    let mut report = TrainReport {
        arch: model.cfg.arch.name().into(),
        params: model.ps.params.iter().map(|(_, n)| n).sum(),
        charset: model.cfg.charset.clone(),
        first_loss: f32::NAN,
        last_loss: f32::NAN,
        steps_run: 0,
        train_lines: train_lines.len(),
        val_lines: val_lines.len(),
        evaluations: Vec::new(),
        kept: None,
    };
    let validate = |step: u32, report: &mut TrainReport| -> Result<(), String> {
        if val_lines.is_empty() {
            return Ok(());
        }
        model.net.set_eval(true);
        let (sc, _) = evaluate(&model, &ds, Split::Val, 1)?;
        model.net.set_eval(false);
        if report.kept.as_ref().is_none_or(|(_, k)| better(&sc, k)) {
            model.save(save)?;
            report.kept = Some((step, sc.clone()));
        }
        report.evaluations.push((step, sc));
        Ok(())
    };
    let schedule = opts.lr_schedule();
    for step in 0..opts.steps {
        let batch = stream.batch(opts.batch as usize)?;
        let mut chw = Vec::with_capacity(batch.len() * (3 * w * h) as usize);
        let mut labels = Vec::with_capacity(batch.len());
        for (_, (img, label)) in batch {
            chw.extend(img);
            labels.push(label);
        }
        model.set_images(&chw)?;
        let losses = model.train_step(&ctx, &labels, step + 1, schedule.at(step), opts.wd)?;
        let valid: Vec<f32> = losses.into_iter().filter(|&l| l >= 0.0).collect();
        let loss = valid.iter().sum::<f32>() / valid.len().max(1) as f32;
        if report.first_loss.is_nan() {
            report.first_loss = loss;
        }
        report.last_loss = loss;
        report.steps_run = step + 1;
        let stop = !on_step(step, opts.steps, loss);
        if opts.eval_every > 0 && (step + 1) % opts.eval_every == 0 && step + 1 < opts.steps {
            validate(step + 1, &mut report)?;
        }
        if stop {
            break;
        }
    }
    validate(report.steps_run, &mut report)?;
    if report.kept.is_none() {
        model.save(save)?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_distance_counts_substitutions_insertions_and_deletions() {
        let c = |s: &str| s.chars().collect::<Vec<_>>();
        assert_eq!(edit_distance(&c("ABC1234"), &c("ABC1234")), 0);
        assert_eq!(edit_distance(&c("ABC1234"), &c("A8C1234")), 1);
        assert_eq!(edit_distance(&c("AA11"), &c("A1")), 2);
        assert_eq!(edit_distance(&c(""), &c("XY")), 2);
    }
}
