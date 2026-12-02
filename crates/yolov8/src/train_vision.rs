// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements object detectors trained on a client's own
// imagery, at its own resolution, on the client's own hardware. If your team
// needs expertise in detector training pipelines then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Training the detector on real imagery: a `vision.dataset/v1` directory of
//! compressed images at any size, letterboxed to the model input with seeded
//! geometric and photometric augmentation that moves every box with its
//! pixels, streamed by decode workers in a deterministic order, under linear
//! warm-up and cosine decay. Every `eval_every` steps the val split is
//! detected at its own resolution and the checkpoint with the best F1 at IoU
//! 0.5 (recall on ties) is the one kept.

use std::path::Path;
use std::sync::Arc;

use data::rng::Rng;
use data::vision::{scene, Dataset, Prepare, Sample, SceneAugment, Split, Stream, StreamOptions};

use crate::model::{GtBox, LossMode, Yolo};
use crate::train::{apply_freezes, base_config, build_model, TrainOptions, TrainReport};

/// How well a detector finds the objects of a split.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Recall {
    pub images: usize,
    pub objects: usize,
    pub matched: usize,
    pub predictions: usize,
    pub recall: f64,
    pub precision: f64,
    pub f1: f64,
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let (x0, y0, x1, y1) = (a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3]));
    let inter = (x1 - x0).max(0.0) * (y1 - y0).max(0.0);
    let area = |r: [f32; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    inter / (area(a) + area(b) - inter).max(1e-9)
}

/// Greedy one-to-one matching by descending confidence at IoU >= `thr`;
/// `dets` are `[x1, y1, x2, y2, conf, class]`, truths `[x, y, w, h]`.
pub fn matches(dets: &[[f32; 6]], truths: &[[f32; 4]], thr: f32) -> usize {
    let mut order: Vec<usize> = (0..dets.len()).collect();
    order.sort_by(|&a, &b| dets[b][4].total_cmp(&dets[a][4]));
    let mut used = vec![false; truths.len()];
    let mut hit = 0;
    for i in order {
        let d = dets[i];
        let best = truths.iter().enumerate().filter(|(j, _)| !used[*j]).map(|(j, t)| (j, iou([d[0], d[1], d[2], d[3]], [t[0], t[1], t[0] + t[2], t[1] + t[3]]))).max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((j, v)) = best {
            if v >= thr {
                used[j] = true;
                hit += 1;
            }
        }
    }
    hit
}

/// Interleaved RGB bytes as the `[0, 1]` HWC floats `detect` takes.
fn hwc(raw: &[u8]) -> Vec<f32> {
    raw.iter().map(|&v| v as f32 / 255.0).collect()
}

/// Detect every image of `indices` with `model` (in batches of its own size)
/// and score the detections against the truth boxes.
pub fn score(model: &Yolo, ds: &Dataset, indices: &[usize], conf: f32, nms_iou: f32) -> Result<Recall, String> {
    let b = model.batch() as usize;
    let mut r = Recall { images: indices.len(), ..Recall::default() };
    for chunk in indices.chunks(b) {
        let imgs: Vec<(Vec<f32>, u32, u32)> = chunk
            .iter()
            .map(|&i| {
                let s = &ds.samples[i];
                let img = data::vision::decode(&std::fs::read(s.path(&ds.dir)).map_err(|e| format!("{}: {e}", s.id))?, s)?;
                Ok((hwc(img.as_raw()), img.width(), img.height()))
            })
            .collect::<Result<_, String>>()?;
        let mut views: Vec<(&[f32], u32, u32)> = imgs.iter().map(|(v, w, h)| (v.as_slice(), *w, *h)).collect();
        while views.len() < b {
            views.push(views[0]);
        }
        let dets = model.detect_batch(&views, conf, nms_iou);
        for (k, &i) in chunk.iter().enumerate() {
            let truths: Vec<[f32; 4]> = ds.samples[i].objects.iter().map(|o| o.bbox).collect();
            r.objects += truths.len();
            r.predictions += dets[k].len();
            r.matched += matches(&dets[k], &truths, 0.5);
        }
    }
    r.recall = if r.objects == 0 { 0.0 } else { r.matched as f64 / r.objects as f64 };
    r.precision = if r.predictions == 0 { 0.0 } else { r.matched as f64 / r.predictions as f64 };
    r.f1 = if r.recall + r.precision == 0.0 { 0.0 } else { 2.0 * r.recall * r.precision / (r.recall + r.precision) };
    Ok(r)
}

/// One training item: the letterboxed CHW image and its `[class, cx, cy, w, h]` boxes.
type SceneItem = (Vec<f32>, Vec<[f32; 5]>);

fn lr_at(step: u32, opts: &TrainOptions) -> f32 {
    if step < opts.warmup {
        return opts.lr * (step + 1) as f32 / opts.warmup.max(1) as f32;
    }
    let p = (step - opts.warmup) as f32 / (opts.steps - opts.warmup).max(1) as f32;
    opts.lr * (0.02 + 0.98 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
}

/// Train on the `vision.dataset/v1` directory `data_dir` (see the module doc).
pub fn run(data_dir: &Path, pretrained: Option<&str>, save: &str, opts: &TrainOptions, on_step: &mut dyn FnMut(u32, u32, f32) -> bool) -> Result<TrainReport, String> {
    let ds = Arc::new(Dataset::open(data_dir)?);
    let train = ds.split(Split::Train);
    if train.is_empty() {
        return Err(format!("{} has no train split", data_dir.display()));
    }
    let val = ds.split(Split::Val);
    let classes = ds.header.classes.len() as u32;
    let checkpoint = pretrained.map(crate::model::read_checkpoint).transpose()?;
    let side = if opts.input > 0 { opts.input } else { 640 };
    if side % 32 != 0 {
        return Err(format!("input {side} is not a multiple of 32"));
    }
    let mut model = build_model(base_config(opts, checkpoint.as_ref().map(|(cfg, _)| cfg), classes), opts, side);
    if let Some(policy) = opts.activations {
        model.set_saved_policy(policy)?;
    }
    let mut notes = Vec::new();
    let mut init = None;
    if let (Some((_, src)), Some(path)) = (&checkpoint, pretrained) {
        let rep = crate::finetune::load_pretrained(&model, src, opts.seed);
        if !rep.transferred_anything() {
            return Err(format!("{path} shares no tensor with this model: set arch to match the checkpoint, or train without it"));
        }
        init = Some(rep.summary());
    }
    let used: std::collections::BTreeSet<u32> = ds.samples.iter().flat_map(|s| s.objects.iter().map(|o| o.class)).collect();
    notes.extend(apply_freezes(&mut model, opts, used.len())?);

    let aug = SceneAugment::DEFAULT;
    let augment = opts.augment;
    let prepare: Arc<Prepare<SceneItem>> = Arc::new(move |s: &Sample, img, rng: &mut Rng| {
        let sc = if augment { scene(img, &s.objects, side, Some((&aug, rng)))? } else { scene(img, &s.objects, side, None)? };
        Ok((sc.chw, sc.boxes))
    });
    let mut stream = Stream::new(ds.clone(), train, StreamOptions { seed: opts.seed, start: 0, workers: opts.workers, prefetch: 3 * opts.batch as usize, shuffle: true }, prepare)?;

    model.set_mode(LossMode::Detection);
    model.set_eval(false);
    model.set_update_running(true);
    let image_len = (3 * side * side) as usize;
    let mut batch = vec![0.0f32; opts.batch as usize * image_len];
    let (mut first, mut last, mut done) = (f32::NAN, f32::NAN, 0u32);
    let mut best: Option<Recall> = None;
    let mut validate = |model: &Yolo, step: u32, notes: &mut Vec<String>| -> Result<(), String> {
        if val.is_empty() {
            return Ok(());
        }
        let r = score(model, &ds, &val, 0.25, 0.45)?;
        notes.push(format!("step {step}: val recall {:.4} precision {:.4} f1 {:.4} ({}/{} objects, {} predictions)", r.recall, r.precision, r.f1, r.matched, r.objects, r.predictions));
        let better = best.as_ref().is_none_or(|b| r.f1 > b.f1 || (r.f1 == b.f1 && r.recall > b.recall));
        if better {
            model.try_save(save)?;
            best = Some(r);
        }
        model.set_eval(false);
        Ok(())
    };
    for step in 0..opts.steps {
        let items = stream.batch(opts.batch as usize)?;
        let mut gts = Vec::new();
        for (j, (_, (chw, boxes))) in items.into_iter().enumerate() {
            batch[j * image_len..(j + 1) * image_len].copy_from_slice(&chw);
            gts.extend(boxes.iter().map(|b| GtBox { img: j as u32, cls: b[0] as u32, cx: b[1], cy: b[2], w: b[3], h: b[4] }));
        }
        model.set_image(&batch);
        model.set_targets(&gts);
        model.zero_grads();
        let loss = model.forward();
        model.backward();
        model.adamw_step(step + 1, lr_at(step, opts), opts.wd, Default::default(), Some(10.0), 1.0);
        model.poll_wait();
        if !loss.is_finite() {
            return Err(format!("step {}: the detection loss is {loss}", step + 1));
        }
        if first.is_nan() {
            first = loss;
        }
        last = loss;
        done = step + 1;
        let go_on = on_step(step, opts.steps, loss);
        if opts.eval_every > 0 && done % opts.eval_every == 0 && done < opts.steps {
            validate(&model, done, &mut notes)?;
        }
        if !go_on {
            break;
        }
    }
    validate(&model, done, &mut notes)?;
    if best.is_none() {
        model.try_save(save)?;
    } else if let Some(b) = &best {
        notes.push(format!("kept: val f1 {:.4} recall {:.4}", b.f1, b.recall));
    }
    Ok(TrainReport { first_loss: first, last_loss: last, steps_run: done, nc: model.cfg.nc, input: side, init, notes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use data::vision::Object;

    /// A white box on black at a size that is not the model's: train and val images.
    fn dataset(dir: &Path) {
        std::fs::create_dir_all(dir.join("images")).unwrap();
        let samples: Vec<Sample> = (0..6u32)
            .map(|i| {
                let (w, h) = (96 + 8 * i, 64);
                let bbox = [10.0 + 4.0 * i as f32, 12.0, 40.0, 20.0];
                let img = image::RgbImage::from_fn(w, h, |x, y| {
                    let inside = (x as f32) >= bbox[0] && (x as f32) < bbox[0] + bbox[2] && (y as f32) >= bbox[1] && (y as f32) < bbox[1] + bbox[3];
                    image::Rgb(if inside { [240, 240, 240] } else { [10, 10, 10] })
                });
                let id = format!("s{i}");
                img.save(dir.join(format!("images/{id}.png"))).unwrap();
                Sample { id: id.clone(), image: format!("images/{id}.png"), width: w, height: h, split: if i < 4 { Split::Train } else { Split::Val }, group: None, objects: vec![Object { class: 0, bbox, quad: None, text: None }], meta: Default::default() }
            })
            .collect();
        Dataset::write(dir, "boxes", &["box".into()], &samples).unwrap();
    }

    /// A vision dataset trains at the requested side whatever its images' sizes,
    /// validates on its val split and keeps a checkpoint that loads back.
    #[test]
    fn a_vision_dataset_trains_letterboxed_validates_and_keeps_a_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        dataset(dir.path());
        let save = dir.path().join("w.safetensors");
        let opts = TrainOptions { steps: 4, batch: 2, input: 64, seed: 5, workers: 2, eval_every: 2, warmup: 1, ..TrainOptions::default() };
        let rep = crate::train::run(dir.path(), None, save.to_str().unwrap(), &opts, &mut |_, _, _| true).unwrap();
        assert_eq!((rep.steps_run, rep.nc, rep.input), (4, 1, 64));
        assert!(rep.first_loss.is_finite() && rep.last_loss.is_finite());
        assert_eq!(rep.notes.iter().filter(|n| n.contains("val recall")).count(), 2, "{:?}", rep.notes);
        let loaded = Yolo::try_load_at(save.to_str().unwrap(), 1, 0).unwrap();
        assert_eq!((loaded.cfg.nc, loaded.cfg.input), (1, 64));
    }

    #[test]
    fn matching_is_one_to_one_by_confidence() {
        let truths = [[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 10.0, 10.0]];
        let dets = [[0.0, 0.0, 10.0, 10.0, 0.9, 0.0], [1.0, 1.0, 11.0, 11.0, 0.8, 0.0], [21.0, 20.0, 31.0, 30.0, 0.7, 0.0]];
        assert_eq!(matches(&dets, &truths, 0.5), 2);
        assert_eq!(matches(&dets[..2], &truths, 0.5), 1, "two detections of one object match it once");
        assert_eq!(matches(&dets, &truths, 0.99), 1);
    }
}
