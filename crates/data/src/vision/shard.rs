// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for moving and storing millions of
// training images as a few content-addressed files for its clients. If your
// team needs expertise in training data storage then you can procure our
// services by sending an email to info@swedishembedded.com.

//! `vision.shard/v1`: a `vision.dataset/v1` directory as one file, so it can
//! be named by one digest (an artifact store, a training job's input) and read
//! without unpacking.
//!
//! ```text
//! b"VSHARD01"  u64 LE index length  index (JSON)  image bytes ...
//! ```
//!
//! The index holds the dataset's header, its records and, per record, the
//! offset and length of its image bytes after the index. A reader opens the
//! file once and reads each image by position; nothing is extracted.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use checkpoint::pio::PositionedIo;
use serde::{Deserialize, Serialize};

use super::manifest::{Header, Sample};

/// The file's first bytes.
pub const MAGIC: &[u8; 8] = b"VSHARD01";
/// The index's schema.
pub const SCHEMA: &str = "vision.shard/v1";
/// The largest index read: 1 GiB of records.
pub const MAX_INDEX: u64 = 1 << 30;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    schema: String,
    header: Header,
    samples: Vec<Sample>,
    /// `[offset, length]` of each record's image, relative to the end of the index.
    extents: Vec<[u64; 2]>,
}

/// An opened shard: its header, records and where each image is.
#[derive(Debug)]
pub struct Shard {
    pub header: Header,
    pub samples: Vec<Sample>,
    extents: Vec<[u64; 2]>,
    base: u64,
    file: File,
    size: u64,
}

/// Whether `path` is a shard (a file that starts with [`MAGIC`]).
pub fn is_shard(path: &Path) -> bool {
    let mut magic = [0u8; 8];
    path.is_file() && File::open(path).and_then(|mut f| f.read_exact(&mut magic)).is_ok() && &magic == MAGIC
}

/// Pack the dataset directory `dir` (already validated by
/// [`super::Dataset::open`]) into the shard `out`.
pub fn pack(dataset: &super::Dataset, out: &Path) -> Result<(), String> {
    let records: Vec<(Sample, &super::Dataset, usize)> = dataset.samples.iter().enumerate().map(|(i, s)| (s.clone(), dataset, i)).collect();
    write(&dataset.header, &records, out)
}

/// Write the shard `out` holding `header` and `records`, each a record and the
/// dataset and index its image bytes are read from.
pub(crate) fn write(header: &Header, records: &[(Sample, &super::Dataset, usize)], out: &Path) -> Result<(), String> {
    let mut extents = Vec::with_capacity(records.len());
    let mut offset = 0u64;
    for (_, ds, i) in records {
        let len = ds.image_len(*i)?;
        extents.push([offset, len]);
        offset += len;
    }
    let samples = records.iter().map(|(s, _, _)| s.clone()).collect();
    let index = Index { schema: SCHEMA.into(), header: header.clone(), samples, extents };
    let json = serde_json::to_vec(&index).map_err(|e| e.to_string())?;
    let mut file = std::io::BufWriter::new(File::create(out).map_err(|e| format!("{}: {e}", out.display()))?);
    let w = |file: &mut std::io::BufWriter<File>, bytes: &[u8]| file.write_all(bytes).map_err(|e| format!("{}: {e}", out.display()));
    w(&mut file, MAGIC)?;
    w(&mut file, &(json.len() as u64).to_le_bytes())?;
    w(&mut file, &json)?;
    for (_, ds, i) in records {
        w(&mut file, &ds.image_bytes(*i)?)?;
    }
    file.flush().map_err(|e| format!("{}: {e}", out.display()))
}

impl Shard {
    /// Open `path`, checking the index against the file: every extent inside
    /// it, in order, without overlap.
    pub fn open(path: &Path) -> Result<Shard, String> {
        let at = |e: std::io::Error| format!("{}: {e}", path.display());
        let mut file = File::open(path).map_err(at)?;
        let size = file.metadata().map_err(at)?.len();
        let mut head = [0u8; 16];
        file.read_exact(&mut head).map_err(at)?;
        if &head[..8] != MAGIC {
            return Err(format!("{}: not a {SCHEMA} file", path.display()));
        }
        let len = u64::from_le_bytes(head[8..16].try_into().expect("eight bytes"));
        if len > MAX_INDEX || 16 + len > size {
            return Err(format!("{}: index of {len} bytes does not fit the file of {size}", path.display()));
        }
        let mut json = vec![0u8; len as usize];
        file.read_exact(&mut json).map_err(at)?;
        let index: Index = serde_json::from_slice(&json).map_err(|e| format!("{}: index: {e}", path.display()))?;
        if index.schema != SCHEMA || index.header.schema != super::manifest::SCHEMA {
            return Err(format!("{}: index schema {:?} / dataset schema {:?}", path.display(), index.schema, index.header.schema));
        }
        if index.extents.len() != index.samples.len() || index.samples.len() != index.header.count {
            return Err(format!("{}: {} records, {} extents, header counts {}", path.display(), index.samples.len(), index.extents.len(), index.header.count));
        }
        let base = 16 + len;
        let mut next = 0u64;
        for (i, &[off, n]) in index.extents.iter().enumerate() {
            if off != next || base + off + n > size {
                return Err(format!("{}: record {i}'s image [{off}, +{n}] is not where the shard holds it", path.display()));
            }
            next = off + n;
        }
        let mut problems = Vec::new();
        for (i, s) in index.samples.iter().enumerate() {
            problems.extend(s.problems(index.header.classes.len()).into_iter().map(|p| format!("record {i} ({}): {p}", s.id)));
        }
        if !problems.is_empty() {
            return Err(format!("{}: {}", path.display(), problems.join("; ")));
        }
        Ok(Shard { header: index.header, samples: index.samples, extents: index.extents, base, file, size })
    }

    /// Record `i`'s image bytes.
    pub fn image_bytes(&self, i: usize) -> Result<Vec<u8>, String> {
        let [off, n] = *self.extents.get(i).ok_or_else(|| format!("no record {i}"))?;
        let mut buf = vec![0u8; n as usize];
        self.file.read_exact_at(&mut buf, self.base + off).map_err(|e| format!("record {i}: {e} (shard of {} bytes)", self.size))?;
        Ok(buf)
    }

    pub fn image_len(&self, i: usize) -> Result<u64, String> {
        self.extents.get(i).map(|e| e[1]).ok_or_else(|| format!("no record {i}"))
    }
}

#[cfg(test)]
mod tests {
    use super::super::manifest::{Dataset, Object, Sample, Split};
    use super::*;

    fn dataset(dir: &Path) -> Dataset {
        std::fs::create_dir_all(dir.join("images")).unwrap();
        let samples: Vec<Sample> = (0..3u32)
            .map(|i| {
                let s = Sample { id: format!("s{i}"), image: format!("images/s{i}.png"), width: 5 + i, height: 4, split: Split::Train, group: None, objects: vec![Object { class: 0, bbox: [0.0, 0.0, 2.0, 2.0], quad: None, text: Some(format!("T{i}")) }], meta: Default::default() };
                image::RgbImage::from_pixel(s.width, s.height, image::Rgb([i as u8 * 40, 7, 9])).save(s.path(dir)).unwrap();
                s
            })
            .collect();
        Dataset::write(dir, "d", &["plate".into()], &samples).unwrap();
        Dataset::open(dir).unwrap()
    }

    #[test]
    fn a_packed_dataset_opens_in_place_with_the_same_records_and_images() {
        let tmp = tempfile::tempdir().unwrap();
        let ds = dataset(&tmp.path().join("d"));
        let file = tmp.path().join("d.vshard");
        pack(&ds, &file).unwrap();
        assert!(is_shard(&file) && !is_shard(&tmp.path().join("d")));
        let sh = Dataset::open(&file).unwrap();
        assert_eq!(sh.samples, ds.samples);
        for i in 0..3 {
            assert_eq!(sh.image_bytes(i).unwrap(), ds.image_bytes(i).unwrap());
            assert_eq!(sh.decode(i).unwrap().dimensions(), (5 + i as u32, 4));
        }
    }

    #[test]
    fn a_truncated_or_foreign_file_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let ds = dataset(&tmp.path().join("d"));
        let file = tmp.path().join("d.vshard");
        pack(&ds, &file).unwrap();
        let bytes = std::fs::read(&file).unwrap();
        std::fs::write(&file, &bytes[..bytes.len() - 5]).unwrap();
        assert!(Shard::open(&file).unwrap_err().contains("not where the shard holds it"));
        std::fs::write(&file, b"VSHARD01\xff\xff\xff\xff\xff\xff\xff\x7f").unwrap();
        assert!(Shard::open(&file).unwrap_err().contains("does not fit"));
        std::fs::write(&file, b"PNG.....").unwrap();
        assert!(!is_shard(&file));
    }
}
