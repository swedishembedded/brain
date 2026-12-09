// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for correcting a deployed text
// recognizer's misreadings without retraining it, through one training API,
// for its clients. If your team needs expertise in model repair services then
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! `recognizer_edit`: a text recognizer's classifier edited so it reads the
//! text lines of one split as labelled, while its readings of another split
//! stay as they were, every input by digest and the checkpoint back by digest.
//!
//! The rows come from the recognizer ([`textrec::edit`]: each frame's readout
//! input, and for an edited line its logits and the class its true label
//! aligns there); the solve is the model-independent readout edit of
//! [`modelopt::edit::readout`]. It is a repair of chosen mistakes, not
//! training: the classifier's weight is the only tensor that changes. The
//! caller measures the result on lines neither split holds.

use std::path::Path;

use capability::{ActionResult, ActionSpec, Invocation, ParamSpec, ParamType, Progress};
use data::vision::{Dataset, Split};
use modelopt::edit::readout::{margin_changes, ReadoutDiagnostics, ReadoutEdit};
use serde::Serialize;
use serde_json::json;
use textrec::train::{read_lines, score, text_lines, Score};
use textrec::TextRec;

use crate::consolidate::{check_install_name, checkpoint_outcome};
use crate::job::{bring, JobEnv, Workdir};
use crate::request::Source;
use crate::store::Digest;

pub const ACTION: &str = "recognizer_edit";

/// How an edit is made.
#[derive(Clone, Debug)]
pub struct EditOptions {
    /// How far above the best other class each frame's aligned class is raised (logits).
    pub margin: f32,
    /// The share of the median asking frame's change written (in (0, 1)); the rest keeps the preserved lines.
    pub share: f64,
    /// The preserved moment's ridge relative to its mean diagonal.
    pub relative_ridge: f64,
    /// The most preserved lines read (an even spread of the split's lines).
    pub preserve_lines: usize,
}

impl Default for EditOptions {
    /// The action's defaults. `share` writes nearly all of the median frame's change: a frame that needs more
    /// than the median still gets most of it, so an edited line's frames flip together, and the preserved lines'
    /// readings are kept by the solve's preservation term, not by writing less.
    fn default() -> EditOptions {
        EditOptions { margin: 2.0, share: 0.99, relative_ridge: 1e-4, preserve_lines: 20000 }
    }
}

/// What an edit did, read greedily before and after.
#[derive(Clone, Debug, Serialize)]
pub struct EditReport {
    pub edit_lines: usize,
    /// Edited lines whose label no path of the frames yields (left out of the edit).
    pub unalignable: usize,
    pub before: Score,
    pub after: Score,
    pub preserved_lines: usize,
    pub preserved_before: Score,
    pub preserved_after: Score,
    /// Preserved lines read differently after the edit.
    pub preserved_changed: usize,
    pub diagnostics: ReadoutDiagnostics,
}

/// Edit `model`'s classifier in place toward the text lines of `edit`, keeping its readings of `preserve`'s.
pub fn edit(model: &TextRec, edit: (&Dataset, Split), preserve: (&Dataset, Split), opts: &EditOptions) -> Result<EditReport, String> {
    let edit_lines = text_lines(edit.0, edit.1);
    if edit_lines.is_empty() {
        return Err(format!("{ACTION}: the {:?} split has no text lines to edit toward", edit.1));
    }
    let kept = textrec::edit::spread(text_lines(preserve.0, preserve.1), opts.preserve_lines);
    if kept.is_empty() {
        return Err(format!("{ACTION}: the {:?} split has no text lines to preserve", preserve.1));
    }
    let (_, _, width) = model.net.readout();
    let mut ed = ReadoutEdit::new(model.cfg.classes() as usize, width as usize)?;
    textrec::edit::preserved_rows(model, preserve.0, &kept, |features| ed.preserve(features))?;
    let unalignable = textrec::edit::aligned_rows(model, edit.0, &edit_lines, |features, logits, wanted| {
        let changes = margin_changes(logits, model.cfg.classes() as usize, wanted, opts.margin)?;
        ed.add(features, &changes).map(drop)
    })?;
    let read = |ds: &Dataset, lines: &[(usize, usize)]| read_lines(model, ds, lines, 1, None);
    let (before, kept_before) = (read(edit.0, &edit_lines)?, read(preserve.0, &kept)?);
    let edited = ed.solve(&model.readout_weight(), opts.relative_ridge, opts.share)?;
    model.set_readout_weight(&edited.weight)?;
    let (after, kept_after) = (read(edit.0, &edit_lines)?, read(preserve.0, &kept)?);
    Ok(EditReport {
        edit_lines: edit_lines.len(),
        unalignable,
        before: score(&before),
        after: score(&after),
        preserved_lines: kept.len(),
        preserved_before: score(&kept_before),
        preserved_after: score(&kept_after),
        preserved_changed: kept_before.iter().zip(&kept_after).filter(|(a, b)| a.predicted != b.predicted).count(),
        diagnostics: edited.diagnostics,
    })
}

fn split_param(name: &str, default: &str, what: &str) -> ParamSpec {
    ParamSpec::new(name, ParamType::Enum(vec!["train".into(), "val".into(), "test".into()]), what).default(json!(default))
}

pub fn spec() -> ActionSpec {
    let defaults = EditOptions::default();
    ActionSpec::new(ACTION, "edit a text recognizer's classifier (a checkpoint file by digest) so it reads the text lines of one split of a vision dataset shard as labelled while its readings of another split stay as they were: a closed-form, preservation-constrained edit of the readout alone; the checkpoint leaves by digest with the readings before and after").cancellable()
        .training()
        .param(ParamSpec::new("recognizer_digest", ParamType::Str, "the recognizer checkpoint (its model.safetensors), as a digest").required())
        .param(ParamSpec::new("dataset_digest", ParamType::Str, "the vision.shard/v1 file holding the lines to edit toward, as a digest").required())
        .param(split_param("edit_split", "train", "the split whose lines the edited recognizer reads as labelled"))
        .param(ParamSpec::new("preserve_digest", ParamType::Str, "the vision.shard/v1 file holding the lines whose readings are kept, as a digest; the edited shard when not given"))
        .param(split_param("preserve_split", "train", "the split whose lines' readings are kept"))
        .param(ParamSpec::new("preserve_lines", ParamType::Int, "the most preserved lines read (an even spread)").min(1.0).max(10_000_000.0).default(json!(defaults.preserve_lines)))
        .param(ParamSpec::new("margin", ParamType::Float, "logits each frame's aligned class is raised above the best other one").min(0.0).max(100.0).default(json!(defaults.margin)))
        .param(ParamSpec::new("share", ParamType::Float, "the share of the median frame's change written; the rest keeps the preserved lines").min(0.01).max(0.999).default(json!(defaults.share)))
        .param(ParamSpec::new("relative_ridge", ParamType::Float, "the preserved moment's ridge relative to its mean diagonal").min(0.0).max(0.01).default(json!(defaults.relative_ridge)))
        .param(ParamSpec::new("batch", ParamType::Int, "lines per forward").min(1.0).max(4096.0).default(json!(64)))
        .param(ParamSpec::new("install_as", ParamType::Str, "also install the checkpoint in the server's model store as `local/<this name>`"))
}

/// Every digest a call names: the recognizer, the edited shard and the preserved one.
pub fn digests(inv: &Invocation) -> Result<Vec<Digest>, String> {
    let d = |name: &str| -> Result<Option<Digest>, String> { inv.get_str(name).map(|t| Digest::parse(&t).map_err(|e| format!("{ACTION}: {name}: {e}"))).transpose() };
    if let Some(blob) = inv.blobs.keys().next() {
        return Err(format!("{ACTION}: the input blob \"{blob}\" is not an input of this action"));
    }
    let required = |name: &str| d(name)?.ok_or_else(|| format!("{ACTION}: {name} is required"));
    let mut all = vec![required("recognizer_digest")?, required("dataset_digest")?];
    all.extend(d("preserve_digest")?);
    if let Some(name) = inv.get_str("install_as") {
        check_install_name(&name)?;
    }
    Ok(all)
}

pub fn run(env: &JobEnv, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
    let digests = digests(inv)?;
    let store = env.store.as_ref().ok_or_else(|| format!("{ACTION}: this server has no artifact store"))?;
    let split = |name: &str| Split::parse(&inv.get_str(name).unwrap_or_else(|| "train".into()));
    let (edit_split, preserve_split) = (split("edit_split")?, split("preserve_split")?);
    let d = EditOptions::default();
    let opts = EditOptions {
        margin: inv.get_f64("margin").map_or(d.margin, |m| m as f32),
        share: inv.get_f64("share").unwrap_or(d.share),
        relative_ridge: inv.get_f64("relative_ridge").unwrap_or(d.relative_ridge),
        preserve_lines: inv.get_i64("preserve_lines").map_or(d.preserve_lines, |n| n.max(1) as usize),
    };
    let batch = inv.get_i64("batch").unwrap_or(64).max(1) as u32;
    let work = Workdir::create(env)?;
    let paths = ["recognizer.safetensors", "edit.vshard", "preserve.vshard"].map(|n| work.path().join(n));
    for (digest, path) in digests.iter().zip(&paths) {
        bring(&Source::Digest(*digest), &inv.blobs, Some(store), work.staging(), path)?;
    }
    let utf8 = |p: &Path| p.to_str().map(str::to_string).ok_or_else(|| format!("{ACTION}: work directory is not UTF-8"));
    progress(Progress::step(0, 1, "reading the preserved and edited lines"));
    let model = TextRec::load(textrec::model::device(), &utf8(&paths[0])?, batch, false)?;
    let ds_edit = Dataset::open(&paths[1])?;
    let ds_keep = if digests.len() > 2 { Some(Dataset::open(&paths[2])?) } else { None };
    let report = edit(&model, (&ds_edit, edit_split), (ds_keep.as_ref().unwrap_or(&ds_edit), preserve_split), &opts)?;
    if inv.cancel.is_cancelled() {
        return Err(capability::failure::CANCELLED.to_string());
    }
    let out = work.path().join("model");
    std::fs::create_dir_all(&out).map_err(|e| format!("{ACTION}: {e}"))?;
    model.save(&utf8(&out.join("model.safetensors"))?)?;
    let install_as = inv.get_str("install_as");
    let id = install_as.as_ref().map_or_else(|| "local/textrec".to_string(), |name| format!("local/{name}"));
    let manifest = json!({"id": id, "family": "textrec", "roles": {"weights": "model.safetensors"}});
    std::fs::write(out.join(brain_modelstore::MANIFEST_FILE), manifest.to_string()).map_err(|e| format!("{ACTION}: writing the manifest: {e}"))?;
    let mut value = serde_json::to_value(&report).map_err(|e| e.to_string())?;
    value["status"] = json!("completed");
    value["objective"] = json!(ACTION);
    value["recognizer_digest"] = json!(digests[0].hex());
    progress(Progress::step(1, 1, format!("{} of {} edited lines read as labelled", report.after.exact, report.edit_lines)));
    work.ensure_within_quota()?;
    checkpoint_outcome(env, &out, install_as.as_deref(), value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use data::vision::{Object, Sample};

    /// Each digit a distinct pattern of bars in its cell (its four bits), with a frame bar.
    fn render(text: &str, w: u32, h: u32) -> image::RgbImage {
        let mut img = image::RgbImage::from_pixel(w, h, image::Rgb([230, 230, 230]));
        let cell = w / text.len() as u32;
        for (i, c) in text.chars().enumerate() {
            let (code, x_cell) = (c as u32 - '0' as u32, i as u32 * cell);
            for y in 3..h - 3 {
                img.put_pixel(x_cell + 1, y, image::Rgb([20, 20, 20]));
                for bit in (0..4u32).filter(|b| code & (1 << b) != 0) {
                    let x0 = x_cell + 2 + bit * (cell - 4) / 4;
                    (x0..x0 + (cell - 4) / 4 - 1).for_each(|x| img.put_pixel(x, y, image::Rgb([20, 20, 20])));
                }
            }
        }
        img
    }

    /// One line per text, the last `held` of them in the val split.
    fn lines(dir: &Path, texts: &[&str], held: usize) -> Dataset {
        std::fs::create_dir_all(dir.join("images")).unwrap();
        let samples: Vec<Sample> = texts
            .iter()
            .enumerate()
            .map(|(i, text)| {
                let (w, h) = (24 * text.len() as u32, 24);
                let s = Sample { id: format!("l{i}"), image: format!("images/l{i}.png"), width: w, height: h, split: if i + held < texts.len() { Split::Train } else { Split::Val }, group: None, objects: vec![Object { class: 0, bbox: [0.0, 0.0, w as f32, h as f32], quad: None, text: Some(text.to_string()) }], meta: Default::default() };
                render(text, w, h).save(s.path(dir)).unwrap();
                s
            })
            .collect();
        Dataset::write(dir, "lines", &["text".into()], &samples).unwrap();
        Dataset::open(dir).unwrap()
    }

    /// A recognizer trained on lines of the digits 0-6, edited with the action's defaults toward two lines
    /// holding the 7, 8 and 9 it never learned, reads them as labelled and
    /// reads every line it was trained on as it did before.
    #[test]
    fn an_edit_reads_its_lines_as_labelled_and_keeps_the_preserved_readings() {
        let dir = tempfile::tempdir().unwrap();
        let ds = lines(dir.path(), &["0123", "4560", "2316", "5104", "6432", "1250", "3789", "9870"], 2);
        let save = dir.path().join("rec.safetensors");
        let train = textrec::train::TrainOptions { arch: textrec::Arch::Lcnet, height: 16, width: 64, charset: "0123456789".into(), steps: 200, batch: 4, lr: 3e-3, warmup: 20, seed: 3, workers: 2, augment: false, eval_every: 0, ..Default::default() };
        textrec::train::run(dir.path(), None, save.to_str().unwrap(), &train, &mut |_, _, _| true).unwrap();
        let model = TextRec::load(textrec::model::device(), save.to_str().unwrap(), 4, false).unwrap();
        let opts = EditOptions { preserve_lines: 100, ..EditOptions::default() };
        let r = edit(&model, (&ds, Split::Val), (&ds, Split::Train), &opts).unwrap();
        assert_eq!((r.edit_lines, r.unalignable, r.preserved_lines), (2, 0, 6), "{r:?}");
        assert_eq!(r.preserved_before.exact, 6, "the fixture trains to read its lines: {r:?}");
        assert!(r.before.exact < 2, "the fixture misreads a line it was not trained on: {r:?}");
        assert_eq!(r.after.exact, 2, "{r:?}");
        assert_eq!(r.preserved_changed, 0, "{r:?}");
        assert!(edit(&model, (&ds, Split::Test), (&ds, Split::Train), &opts).is_err(), "an empty edit split is refused");
    }
}
