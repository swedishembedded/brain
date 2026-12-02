// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for assembling training mixtures
// from real and synthetic image datasets for its clients. If your team needs
// expertise in vision data pipelines then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Datasets merged into one shard: each source contributes the splits it names
//! (all of them when it names none), its train samples taken `repeat` times to
//! oversample a scarce source. A repeated sample keeps its image and its
//! record under an id of its own (`<id>-r<k>`) in the original's group, so a
//! group-aware split never separates the copies. Ids must be distinct across
//! sources and the classes must agree: a clash is an error, never a silent drop.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::manifest::{Dataset, Header, Sample, Split, SCHEMA};

/// One source of a merge.
pub struct Source<'a> {
    pub dataset: &'a Dataset,
    /// The splits taken; `None` takes every split.
    pub splits: Option<BTreeSet<Split>>,
    /// How many times each train sample is taken (at least 1).
    pub repeat: u32,
}

/// Merge `sources` into the shard `out`, named `name`; returns the samples per split.
pub fn merge(sources: &[Source<'_>], name: &str, out: &Path) -> Result<BTreeMap<Split, usize>, String> {
    let classes = sources.first().map(|s| s.dataset.header.classes.clone()).ok_or("a merge needs at least one source")?;
    let mut records: Vec<(Sample, &Dataset, usize)> = Vec::new();
    let mut ids = BTreeSet::new();
    for (n, source) in sources.iter().enumerate() {
        let ds = source.dataset;
        if ds.header.classes != classes {
            return Err(format!("source {n} ({}) has classes {:?}; the merge has {classes:?}", ds.header.name, ds.header.classes));
        }
        if source.repeat == 0 {
            return Err(format!("source {n} ({}): a repeat is at least 1", ds.header.name));
        }
        for (i, s) in ds.samples.iter().enumerate() {
            if source.splits.as_ref().is_some_and(|keep| !keep.contains(&s.split)) {
                continue;
            }
            let copies = if s.split == Split::Train { source.repeat } else { 1 };
            for k in 0..copies {
                let mut record = s.clone();
                if k > 0 {
                    record.id = format!("{}-r{k}", s.id);
                    record.group = Some(s.group.clone().unwrap_or_else(|| s.id.clone()));
                }
                if !ids.insert(record.id.clone()) {
                    return Err(format!("sample id {} appears in more than one source", record.id));
                }
                records.push((record, ds, i));
            }
        }
    }
    let mut counts = BTreeMap::new();
    for (s, _, _) in &records {
        *counts.entry(s.split).or_insert(0usize) += 1;
    }
    let header = Header { schema: SCHEMA.into(), name: name.into(), classes, count: records.len() };
    super::shard::write(&header, &records, out)?;
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::manifest::Object;

    fn dataset(dir: &Path, name: &str, classes: &[&str], ids: &[(&str, Split)]) -> Dataset {
        std::fs::create_dir_all(dir.join("images")).unwrap();
        let samples: Vec<Sample> = ids
            .iter()
            .enumerate()
            .map(|(i, &(id, split))| {
                let s = Sample { id: id.into(), image: format!("images/{id}.png"), width: 8, height: 4, split, group: None, objects: vec![Object { class: 0, bbox: [0.0, 0.0, 8.0, 4.0], quad: None, text: Some(format!("T{i}")) }], meta: Default::default() };
                image::RgbImage::from_pixel(8, 4, image::Rgb([i as u8 * 40, 7, 9])).save(s.path(dir)).unwrap();
                s
            })
            .collect();
        let classes: Vec<String> = classes.iter().map(|c| c.to_string()).collect();
        Dataset::write(dir, name, &classes, &samples).unwrap();
        Dataset::open(dir).unwrap()
    }

    #[test]
    fn sources_contribute_their_splits_and_oversampled_train_records() {
        let dir = tempfile::tempdir().unwrap();
        let synth = dataset(&dir.path().join("synth"), "synth", &["plate"], &[("s0", Split::Train), ("s1", Split::Val)]);
        let real = dataset(&dir.path().join("real"), "real", &["plate"], &[("r0", Split::Train), ("r1", Split::Val), ("r2", Split::Test)]);
        let out = dir.path().join("mix.vshard");
        let sources = [
            Source { dataset: &synth, splits: Some([Split::Train].into()), repeat: 1 },
            Source { dataset: &real, splits: Some([Split::Train, Split::Val].into()), repeat: 3 },
        ];
        let counts = merge(&sources, "mix", &out).unwrap();
        assert_eq!(counts, BTreeMap::from([(Split::Train, 4), (Split::Val, 1)]));
        let mix = Dataset::open(&out).unwrap();
        let ids: Vec<&str> = mix.samples.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, ["s0", "r0", "r0-r1", "r0-r2", "r1"]);
        assert_eq!(mix.samples[3].group.as_deref(), Some("r0"), "copies share the original's group");
        assert_eq!(mix.image_bytes(3).unwrap(), real.image_bytes(0).unwrap(), "a copy keeps its image");
        assert_eq!((mix.header.name.as_str(), mix.header.count), ("mix", 5));

        let other = dataset(&dir.path().join("other"), "other", &["car"], &[("o0", Split::Train)]);
        let e = merge(&[Source { dataset: &synth, splits: None, repeat: 1 }, Source { dataset: &other, splits: None, repeat: 1 }], "x", &dir.path().join("x.vshard")).unwrap_err();
        assert!(e.contains("classes"), "{e}");
        let e = merge(&[Source { dataset: &synth, splits: None, repeat: 1 }, Source { dataset: &synth, splits: None, repeat: 1 }], "y", &dir.path().join("y.vshard")).unwrap_err();
        assert!(e.contains("more than one source"), "{e}");
    }
}
