// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training vision models on a
// client's own annotated imagery for its clients. If your team needs expertise
// in image dataset contracts and their validation then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The `vision.dataset/v1` contract: a directory of compressed images and one
//! annotation record per image.
//!
//! ```text
//! DIR/dataset.json   {"schema":"vision.dataset/v1","name":..,"classes":[..],"count":N}
//! DIR/samples.jsonl  one Sample per line
//! DIR/images/...     the images, JPEG or PNG, as produced (never re-encoded)
//! ```
//!
//! A sample names its image by a path relative to `DIR`, its declared size,
//! its split and its objects: a class, a pixel box `[x, y, w, h]` (top-left
//! origin), optionally four corners clockwise from top-left and a
//! transcription. Everything is parsed strictly (an unknown field is an error)
//! and checked semantically by [`Dataset::open`] before a single image is
//! decoded: a malformed record names its line and field.

use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The schema string `dataset.json` carries.
pub const SCHEMA: &str = "vision.dataset/v1";
/// The most records a dataset may hold: a bound on the index kept in memory.
pub const MAX_SAMPLES: usize = 50_000_000;
/// The most objects one image may carry.
pub const MAX_OBJECTS: usize = 1024;
/// The most characters one transcription may carry.
pub const MAX_TEXT: usize = 256;
/// Slack, in pixels, allowed when a box touches the image border.
const BORDER_SLACK: f32 = 0.5;

/// `dataset.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Header {
    pub schema: String,
    pub name: String,
    pub classes: Vec<String>,
    pub count: usize,
}

/// The partition a sample belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Train,
    Val,
    Test,
}

impl Split {
    pub fn parse(name: &str) -> Result<Split, String> {
        match name {
            "train" => Ok(Split::Train),
            "val" => Ok(Split::Val),
            "test" => Ok(Split::Test),
            other => Err(format!("unknown split {other:?} (expected train|val|test)")),
        }
    }
}

/// One annotated object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Object {
    pub class: u32,
    /// `[x, y, w, h]` in pixels, `x, y` the top-left corner.
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
    /// The four corners, clockwise from the top-left one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quad: Option<[[f32; 2]; 4]>,
    /// The object's transcription.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

impl Object {
    /// The corners recognition reads the object from: its quad, else its box's.
    pub fn corners(&self) -> [[f32; 2]; 4] {
        self.quad.unwrap_or_else(|| {
            let [x, y, w, h] = self.bbox;
            [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        })
    }
}

/// One record of `samples.jsonl`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub id: String,
    pub image: String,
    pub width: u32,
    pub height: u32,
    pub split: Split,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    pub objects: Vec<Object>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub meta: BTreeMap<String, String>,
}

/// An opened, validated dataset: its header and every record, images unread.
/// It is a directory, or a [`super::shard`] file read in place.
#[derive(Clone, Debug)]
pub struct Dataset {
    /// The directory, or the shard file.
    pub dir: PathBuf,
    pub header: Header,
    pub samples: Vec<Sample>,
    shard: Option<std::sync::Arc<super::shard::Shard>>,
}

fn plain_id(id: &str) -> bool {
    (1..=128).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
}

/// A relative path that stays inside the dataset directory.
fn contained(path: &str) -> bool {
    let p = Path::new(path);
    !path.is_empty() && p.components().all(|c| matches!(c, Component::Normal(_)))
}

impl Sample {
    /// Every semantic problem of this record against a dataset of `classes`
    /// classes, each prefixed by what it concerns.
    pub fn problems(&self, classes: usize) -> Vec<String> {
        let mut out = Vec::new();
        if !plain_id(&self.id) {
            out.push(format!("id {:?} is not 1-128 of [a-z0-9_-]", self.id));
        }
        if !contained(&self.image) {
            out.push(format!("image {:?} is not a relative path inside the dataset", self.image));
        }
        if self.width == 0 || self.height == 0 {
            out.push(format!("size {}x{} is empty", self.width, self.height));
        }
        if self.objects.len() > MAX_OBJECTS {
            out.push(format!("{} objects exceed the limit of {MAX_OBJECTS}", self.objects.len()));
        }
        let (w, h) = (self.width as f32, self.height as f32);
        for (i, o) in self.objects.iter().enumerate() {
            if o.class as usize >= classes {
                out.push(format!("objects[{i}].class {} is not one of the {classes} classes", o.class));
            }
            let [x, y, bw, bh] = o.bbox;
            if !o.bbox.iter().all(|v| v.is_finite()) || bw <= 0.0 || bh <= 0.0 {
                out.push(format!("objects[{i}].box {:?} is not a finite box of positive size", o.bbox));
            } else if x < -BORDER_SLACK || y < -BORDER_SLACK || x + bw > w + BORDER_SLACK || y + bh > h + BORDER_SLACK {
                out.push(format!("objects[{i}].box {:?} leaves the {}x{} image", o.bbox, self.width, self.height));
            }
            if let Some(q) = &o.quad {
                if !q.iter().flatten().all(|v| v.is_finite()) {
                    out.push(format!("objects[{i}].quad is not finite"));
                }
            }
            if let Some(t) = &o.text {
                if t.is_empty() || t.chars().count() > MAX_TEXT || t.chars().any(char::is_control) {
                    out.push(format!("objects[{i}].text {t:?} is empty, longer than {MAX_TEXT} or holds a control character"));
                }
            }
        }
        out
    }

    /// The image's path on disk.
    pub fn path(&self, dir: &Path) -> PathBuf {
        dir.join(&self.image)
    }
}

impl Dataset {
    /// Read and validate `dir`: the header, every record, unique ids, a count
    /// that matches and images that exist. Fails on the first malformed line
    /// (naming it) or with every semantic problem found.
    pub fn open(dir: &Path) -> Result<Dataset, String> {
        if super::shard::is_shard(dir) {
            let shard = super::shard::Shard::open(dir)?;
            return Ok(Dataset { dir: dir.to_path_buf(), header: shard.header.clone(), samples: shard.samples.clone(), shard: Some(std::sync::Arc::new(shard)) });
        }
        let header_path = dir.join("dataset.json");
        let header: Header = serde_json::from_slice(&std::fs::read(&header_path).map_err(|e| format!("{}: {e}", header_path.display()))?)
            .map_err(|e| format!("{}: {e}", header_path.display()))?;
        if header.schema != SCHEMA {
            return Err(format!("{}: schema is {:?}; expected {SCHEMA}", header_path.display(), header.schema));
        }
        if header.classes.is_empty() {
            return Err(format!("{}: classes is empty", header_path.display()));
        }
        let list = dir.join("samples.jsonl");
        let text = std::fs::read_to_string(&list).map_err(|e| format!("{}: {e}", list.display()))?;
        let mut samples = Vec::new();
        let mut ids = HashSet::new();
        let mut problems = Vec::new();
        for (n, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            if samples.len() == MAX_SAMPLES {
                return Err(format!("{}: more than {MAX_SAMPLES} samples", list.display()));
            }
            let s: Sample = serde_json::from_str(line).map_err(|e| format!("{} line {}: {e}", list.display(), n + 1))?;
            for p in s.problems(header.classes.len()) {
                problems.push(format!("line {} ({}): {p}", n + 1, s.id));
            }
            if !ids.insert(s.id.clone()) {
                problems.push(format!("line {}: id {} is used twice", n + 1, s.id));
            }
            if contained(&s.image) && !s.path(dir).is_file() {
                problems.push(format!("line {} ({}): image {} does not exist", n + 1, s.id, s.image));
            }
            samples.push(s);
        }
        if samples.len() != header.count {
            problems.push(format!("dataset.json counts {} samples; samples.jsonl holds {}", header.count, samples.len()));
        }
        if !problems.is_empty() {
            let shown: Vec<_> = problems.iter().take(20).cloned().collect();
            return Err(format!("{}: {} problem(s):\n  {}", dir.display(), problems.len(), shown.join("\n  ")));
        }
        Ok(Dataset { dir: dir.to_path_buf(), header, samples, shard: None })
    }

    /// Record `i`'s compressed image bytes, from its file or its shard.
    pub fn image_bytes(&self, i: usize) -> Result<Vec<u8>, String> {
        let s = self.samples.get(i).ok_or_else(|| format!("no sample {i}"))?;
        match &self.shard {
            Some(shard) => shard.image_bytes(i).map_err(|e| format!("{}: {e}", s.id)),
            None => std::fs::read(s.path(&self.dir)).map_err(|e| format!("{}: {e}", s.id)),
        }
    }

    /// The length of record `i`'s image bytes.
    pub fn image_len(&self, i: usize) -> Result<u64, String> {
        let s = self.samples.get(i).ok_or_else(|| format!("no sample {i}"))?;
        match &self.shard {
            Some(shard) => shard.image_len(i),
            None => std::fs::metadata(s.path(&self.dir)).map(|m| m.len()).map_err(|e| format!("{}: {e}", s.id)),
        }
    }

    /// Record `i` decoded (bounded, and checked against its declared size).
    pub fn decode(&self, i: usize) -> Result<image::RgbImage, String> {
        super::prepare::decode(&self.image_bytes(i)?, &self.samples[i])
    }

    /// The indices of the samples in `split`.
    pub fn split(&self, split: Split) -> Vec<usize> {
        self.samples.iter().enumerate().filter(|(_, s)| s.split == split).map(|(i, _)| i).collect()
    }

    /// Write `header` and `samples` to `dir` (the images are the caller's).
    pub fn write(dir: &Path, name: &str, classes: &[String], samples: &[Sample]) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let header = Header { schema: SCHEMA.into(), name: name.into(), classes: classes.to_vec(), count: samples.len() };
        let json = serde_json::to_vec_pretty(&header).map_err(|e| e.to_string())?;
        std::fs::write(dir.join("dataset.json"), json).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut lines = String::new();
        for s in samples {
            lines.push_str(&serde_json::to_string(s).map_err(|e| e.to_string())?);
            lines.push('\n');
        }
        std::fs::write(dir.join("samples.jsonl"), lines).map_err(|e| format!("{}: {e}", dir.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plate(id: &str) -> Sample {
        Sample {
            id: id.into(),
            image: format!("images/{id}.png"),
            width: 40,
            height: 30,
            split: Split::Train,
            group: None,
            objects: vec![Object { class: 0, bbox: [4.0, 5.0, 20.0, 8.0], quad: None, text: Some("ABC1234".into()) }],
            meta: BTreeMap::new(),
        }
    }

    fn write_fixture(dir: &Path, samples: &[Sample]) {
        Dataset::write(dir, "fixture", &["plate".into()], samples).unwrap();
        std::fs::create_dir_all(dir.join("images")).unwrap();
        for s in samples {
            image::RgbImage::new(s.width, s.height).save(s.path(dir)).unwrap();
        }
    }

    #[test]
    fn a_written_dataset_opens_with_its_records_and_splits() {
        let dir = tempfile::tempdir().unwrap();
        let mut b = plate("b");
        b.split = Split::Test;
        write_fixture(dir.path(), &[plate("a"), b]);
        let ds = Dataset::open(dir.path()).unwrap();
        assert_eq!(ds.samples.len(), 2);
        assert_eq!(ds.split(Split::Train), vec![0]);
        assert_eq!(ds.split(Split::Test), vec![1]);
        assert_eq!(ds.samples[0].objects[0].corners(), [[4.0, 5.0], [24.0, 5.0], [24.0, 13.0], [4.0, 13.0]]);
    }

    #[test]
    fn a_record_with_an_unknown_field_names_its_line() {
        let dir = tempfile::tempdir().unwrap();
        write_fixture(dir.path(), &[plate("a")]);
        let mut text = std::fs::read_to_string(dir.path().join("samples.jsonl")).unwrap();
        text = text.replace("\"split\"", "\"colour\":1,\"split\"");
        std::fs::write(dir.path().join("samples.jsonl"), text).unwrap();
        let err = Dataset::open(dir.path()).unwrap_err();
        assert!(err.contains("line 1") && err.contains("colour"), "{err}");
    }

    #[test]
    fn semantic_problems_are_all_reported() {
        let dir = tempfile::tempdir().unwrap();
        let mut bad = plate("a");
        bad.image = "../escape.png".into();
        bad.objects[0].class = 3;
        bad.objects[0].bbox = [30.0, 5.0, 20.0, 8.0];
        bad.objects[0].text = Some(String::new());
        write_fixture(dir.path(), &[plate("ok")]);
        Dataset::write(dir.path(), "fixture", &["plate".into()], &[plate("ok"), bad, plate("ok")]).unwrap();
        let err = Dataset::open(dir.path()).unwrap_err();
        for needle in ["inside the dataset", "not one of the 1 classes", "leaves the 40x30 image", "text \"\"", "used twice"] {
            assert!(err.contains(needle), "missing {needle:?} in {err}");
        }
    }

    #[test]
    fn a_count_mismatch_and_a_missing_image_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        write_fixture(dir.path(), &[plate("a")]);
        std::fs::remove_file(dir.path().join("images/a.png")).unwrap();
        let header = std::fs::read_to_string(dir.path().join("dataset.json")).unwrap().replace("\"count\": 1", "\"count\": 2");
        std::fs::write(dir.path().join("dataset.json"), header).unwrap();
        let err = Dataset::open(dir.path()).unwrap_err();
        assert!(err.contains("does not exist") && err.contains("counts 2"), "{err}");
    }
}
