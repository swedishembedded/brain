// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for loading released checkpoints with every tensor accounted for, without
// converting or copying them, for its clients. If your team needs expertise in model porting and inference
// engineering then you can procure our services by sending an email to info@swedishembedded.com.

//! A Qwen4-35B-A3B safetensors release (BF16 or FP8) as a [`PackedSource`] under canonical names, read where it lies.
//!
//! [`open_dir`] reads headers only and checks the checkpoint against the [`Manifest`] its configuration implies, in
//! both directions: a tensor the manifest expects and the checkpoint lacks, a tensor the checkpoint holds that the
//! manifest does not know, and a tensor of the wrong dtype or shape are each refused by name. The MTP head and the
//! vision tower are skipped by policy ([`ImportScope`]) and not counted against the checkpoint when not asked for.
//!
//! What the bytes are is `checkpoint::packed`'s: every tensor keeps the encoding it is stored in (BF16, or FP8 with
//! its scale grid), and a read decodes the tiles asked for. The fused routed experts of the BF16 release are cut into
//! per-expert views and the fused indexer projection into its query and key halves, in place; the FP8 release stores
//! experts per expert already. The PLE table is never assembled: its shards stay row-addressable ([`Qwen4Source::ple_rows`]),
//! and the FP8 table's one per-tensor scale is applied to every row.
//!
//! The three integer PLE buffers are derived ([`crate::ple`]); a checkpoint that stores them must agree.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::path::Path;

use checkpoint::packed::codec::decode_float_code;
use checkpoint::packed::{Binding, CodecRegistry, FloatFormat, HfQuant, PackedReader, PackedSource, SlicedReader};
use checkpoint::weightio::WeightReader;

use crate::config::Qwen4Config;
use crate::manifest::{Entry, Layout, Manifest, Origin, PleBuffer, Site, StoredDtype, StoredTensor, Trainability};
use crate::ple;

/// The scale block of the FP8 release when its `config.json` declares none.
const DEFAULT_FP8_BLOCK: u32 = 128;

/// The stored names a policy skips: the MTP head and the vision tower.
const MTP_PREFIX: &str = "mtp.";
const VISION_PREFIX: &str = "model.visual.";

/// Which optional parts of the release to import. Whatever is left out is skipped without being counted against the
/// checkpoint, so a text-only import of the full release is not an error.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImportScope {
    /// The multi-token-prediction head (`mtp.*`).
    pub mtp: bool,
    /// The vision tower (`model.visual.*`).
    pub vision: bool,
}

impl ImportScope {
    fn skips(self, stored_name: &str) -> bool {
        (!self.mtp && stored_name.starts_with(MTP_PREFIX)) || (!self.vision && stored_name.starts_with(VISION_PREFIX))
    }

    fn includes(self, e: &Entry) -> bool {
        match e.site {
            Site::Mtp | Site::MtpLayer(_) => self.mtp,
            Site::Vision => self.vision,
            Site::Global | Site::Layer(_) => true,
        }
    }
}

/// Why a checkpoint was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportError {
    /// The directory or a header could not be read.
    Open(String),
    /// The checkpoint is not the release the configuration describes. Each list is sorted.
    Coverage { missing: Vec<String>, unexpected: Vec<String>, mismatched: Vec<String> },
    /// A stored integer buffer differs from the one the configuration derives.
    BufferMismatch { name: String, stored: Vec<i64>, derived: Vec<i64> },
    /// The sources could not be bound or read.
    Source(String),
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn list(f: &mut fmt::Formatter<'_>, what: &str, names: &[String]) -> fmt::Result {
            const SHOWN: usize = 8;
            if names.is_empty() {
                return Ok(());
            }
            let more = names.len().saturating_sub(SHOWN);
            write!(f, "; {} {what}: {}", names.len(), names.iter().take(SHOWN).cloned().collect::<Vec<_>>().join(", "))?;
            if more > 0 {
                write!(f, " and {more} more")?;
            }
            Ok(())
        }
        match self {
            ImportError::Open(m) => write!(f, "qwen4exp import: {m}"),
            ImportError::Source(m) => write!(f, "qwen4exp import: {m}"),
            ImportError::BufferMismatch { name, stored, derived } => {
                write!(f, "qwen4exp import: {name} stores {stored:?}, the configuration derives {derived:?}")
            }
            ImportError::Coverage { missing, unexpected, mismatched } => {
                write!(f, "qwen4exp import: the checkpoint is not the configured release")?;
                list(f, "missing", missing)?;
                list(f, "unexpected", unexpected)?;
                list(f, "of the wrong dtype or shape", mismatched)
            }
        }
    }
}

impl std::error::Error for ImportError {}

/// The shards of one layer's N-gram table, as stored.
struct PleTable {
    /// Stored shard names, in row order.
    shards: Vec<String>,
    shard_rows: u64,
    row_len: usize,
    dtype: StoredDtype,
    /// The per-tensor scale of an FP8 table.
    scale: f32,
}

/// A release opened for reading: the canonical tensors, the derived PLE buffers and the row-addressed PLE tables.
pub struct Qwen4Source {
    manifest: Manifest,
    packed: PackedSource,
    buffers: HashMap<String, Vec<i64>>,
    ple: HashMap<usize, PleTable>,
    /// Maps the PLE shards; the packed source maps the rest.
    table_reader: WeightReader,
}

impl Qwen4Source {
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// The canonical tensors (everything but the integer buffers and the PLE shards' assembly), each readable in the
    /// encoding it is stored in.
    pub fn packed(&self) -> &PackedSource {
        &self.packed
    }

    /// The derived integer buffer `canonical` (for example `blocks.1.ple.layer_multipliers`).
    pub fn buffer(&self, canonical: &str) -> Option<&[i64]> {
        self.buffers.get(canonical).map(Vec::as_slice)
    }

    /// Rows `rows` of decoder layer `layer`'s fused N-gram table, concatenated in the order asked, decoded to f32. Only
    /// the rows asked for are read. A row outside the table, or a layer without one, is an error.
    pub fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, ImportError> {
        let table = self.ple.get(&layer).ok_or_else(|| ImportError::Source(format!("layer {layer} has no N-gram table")))?;
        let width = match table.dtype {
            StoredDtype::Bf16 => 2,
            _ => 1,
        };
        let mut out = Vec::with_capacity(rows.len() * table.row_len);
        for &row in rows {
            let shard = usize::try_from(row / table.shard_rows).ok().and_then(|s| table.shards.get(s));
            let shard = shard.ok_or_else(|| ImportError::Source(format!("row {row} is outside layer {layer}'s N-gram table of {} rows", table.shard_rows * table.shards.len() as u64)))?;
            let start = (row % table.shard_rows) as usize * table.row_len * width;
            let bytes = self.table_reader.raw_range(shard, start..start + table.row_len * width).ok_or_else(|| ImportError::Source(format!("{shard}: row {row} is not mapped")))?;
            match table.dtype {
                StoredDtype::Bf16 => out.extend(bytes.as_chunks::<2>().0.iter().map(|b| decode_float_code(FloatFormat::Bf16, u16::from_le_bytes(*b) as u32))),
                _ => out.extend(bytes.iter().map(|&b| decode_float_code(FloatFormat::E4M3Fn, b as u32) * table.scale)),
            }
        }
        Ok(out)
    }
}

/// Open the release in `dir` for `cfg`, detecting its layout (FP8 when the routed experts are stored per expert).
pub fn open_dir(dir: &Path, cfg: &Qwen4Config, scope: ImportScope) -> Result<Qwen4Source, ImportError> {
    let raw = WeightReader::open_hf_dir(dir).map_err(|e| ImportError::Open(format!("{}: {e}", dir.display())))?;
    let declared = HfQuant::from_dir(dir).map_err(ImportError::Open)?;
    let fused_experts = raw.shape("model.language_model.layers.0.mlp.experts.gate_up_proj").is_some();
    let layout = if fused_experts { Layout::Bf16 } else { Layout::Fp8 { block: declared.as_ref().and_then(HfQuant::fp8_block).unwrap_or(DEFAULT_FP8_BLOCK) } };
    open_reader(dir, raw, declared, cfg, layout, scope)
}

fn open_reader(dir: &Path, raw: WeightReader, declared: Option<HfQuant>, cfg: &Qwen4Config, layout: Layout, scope: ImportScope) -> Result<Qwen4Source, ImportError> {
    let manifest = Manifest::from_config(cfg, layout).map_err(ImportError::Source)?;
    let expected: Vec<&StoredTensor> = manifest.stored().iter().filter(|s| !scope.skips(&s.name)).collect();
    check_coverage(&raw, &expected, |name| scope.skips(name))?;
    let buffers = derived_buffers(&raw, &manifest, cfg, scope)?;

    let table_reader = WeightReader::open_hf_dir(dir).map_err(|e| ImportError::Open(format!("{}: {e}", dir.display())))?;
    let ple = ple_tables(&table_reader, &manifest, scope)?;
    let reader = PackedReader::new(raw).with_declaration(declared);

    let mut sliced = SlicedReader::new(Box::new(reader));
    let mut bindings = Vec::with_capacity(manifest.entries().len());
    for e in manifest.entries().iter().filter(|e| scope.includes(e) && e.trainability != Trainability::Table) {
        match &e.origin {
            Origin::Stored(name) => bindings.push((e.canonical.clone(), Binding { source: name.clone(), add: gain_offset(e) })),
            Origin::Slice { stored, elems } => {
                sliced = sliced.with_view(&e.canonical, stored, elems.clone(), e.shape.clone()).map_err(ImportError::Source)?;
                bindings.push((e.canonical.clone(), Binding { source: e.canonical.clone(), add: gain_offset(e) }));
            }
            Origin::Buffer { .. } => {}
        }
    }
    let packed = PackedSource::new(Box::new(sliced), CodecRegistry::reference(), bindings).map_err(ImportError::Source)?;
    Ok(Qwen4Source { manifest, packed, buffers, ple, table_reader })
}

/// Open the vision tower of the release in `dir` (a full release, or a directory holding only its `model.visual.*`
/// tensors) for `cfg`. Every tensor the manifest derives for the tower must be there with its dtype and shape, and
/// every `model.visual.*` tensor in the directory must be one of them; text and MTP tensors are not looked at.
pub fn open_vision_dir(dir: &Path, cfg: &Qwen4Config) -> Result<WeightReader, ImportError> {
    let raw = WeightReader::open_hf_dir(dir).map_err(|e| ImportError::Open(format!("{}: {e}", dir.display())))?;
    let layout = if raw.shape("model.language_model.layers.0.mlp.experts.gate_up_proj").is_some() { Layout::Bf16 } else { Layout::Fp8 { block: DEFAULT_FP8_BLOCK } };
    let manifest = Manifest::from_config(cfg, layout).map_err(ImportError::Source)?;
    let expected: Vec<&StoredTensor> = manifest.stored().iter().filter(|s| s.name.starts_with(VISION_PREFIX)).collect();
    if expected.is_empty() {
        return Err(ImportError::Source("the configuration has no vision tower".into()));
    }
    check_coverage(&raw, &expected, |name| !name.starts_with(VISION_PREFIX))?;
    Ok(raw)
}

/// The PLE tables of the layers in scope: their stored shards in row order, and the FP8 table's scale.
fn ple_tables(raw: &WeightReader, manifest: &Manifest, scope: ImportScope) -> Result<HashMap<usize, PleTable>, ImportError> {
    let mut tables: HashMap<usize, PleTable> = HashMap::new();
    for e in manifest.entries().iter().filter(|e| scope.includes(e) && e.trainability == Trainability::Table) {
        let (Site::Layer(l), Origin::Stored(stored)) = (e.site, &e.origin) else { continue };
        let dtype = manifest.stored().iter().find(|s| &s.name == stored).map(|s| s.dtype).unwrap_or(StoredDtype::Bf16);
        let table = tables.entry(l as usize).or_insert_with(|| PleTable { shards: Vec::new(), shard_rows: e.shape[0], row_len: e.shape[1] as usize, dtype, scale: 1.0 });
        table.shards.push(stored.clone());
        if dtype == StoredDtype::F8E4M3 && table.shards.len() == 1 {
            let scale = stored.split_once(".shard_").map(|(table, _)| format!("{table}.weight_scale")).unwrap_or_default();
            let bytes = raw.raw_range(&scale, 0..2).ok_or_else(|| ImportError::Source(format!("{scale}: the table's scale is not readable")))?;
            table.scale = decode_float_code(FloatFormat::Bf16, u16::from_le_bytes([bytes[0], bytes[1]]) as u32);
        }
    }
    Ok(tables)
}

/// A zero-centred norm gain is stored as `w` and applied as `1 + w`.
fn gain_offset(e: &Entry) -> f32 {
    if e.zero_centered {
        1.0
    } else {
        0.0
    }
}

/// Two-way coverage of the checkpoint's tensors against the manifest, with dtype and shape. Names `ignored` says so of
/// are outside the check: present or not, they are not counted.
fn check_coverage(raw: &WeightReader, expected: &[&StoredTensor], ignored: impl Fn(&str) -> bool) -> Result<(), ImportError> {
    let (mut missing, mut mismatched) = (Vec::new(), Vec::new());
    for s in expected {
        match (raw.dtype(&s.name), raw.shape(&s.name)) {
            (None, _) | (_, None) if s.required => missing.push(s.name.clone()),
            (None, _) | (_, None) => {}
            (Some(dtype), Some(shape)) => {
                if StoredDtype::from_safetensors(dtype) != Some(s.dtype) || shape != s.shape.as_slice() {
                    mismatched.push(format!("{} is {dtype} {shape:?}, expected {} {:?}", s.name, s.dtype.safetensors(), s.shape));
                }
            }
        }
    }
    let known: BTreeSet<&str> = expected.iter().map(|s| s.name.as_str()).collect();
    let unexpected: Vec<String> = raw.names().filter(|n| !known.contains(n) && !ignored(n)).map(str::to_string).collect();
    if missing.is_empty() && mismatched.is_empty() && unexpected.is_empty() {
        return Ok(());
    }
    let sorted = |mut v: Vec<String>| {
        v.sort();
        v
    };
    Err(ImportError::Coverage { missing: sorted(missing), unexpected: sorted(unexpected), mismatched: sorted(mismatched) })
}

/// The integer PLE buffers of the layers in scope, derived; a stored copy must equal its derivation.
fn derived_buffers(raw: &WeightReader, manifest: &Manifest, cfg: &Qwen4Config, scope: ImportScope) -> Result<HashMap<String, Vec<i64>>, ImportError> {
    let t = &cfg.text;
    let mut out = HashMap::new();
    for e in manifest.entries().iter().filter(|e| scope.includes(e)) {
        let Origin::Buffer { kind, ple_index, stored } = &e.origin else { continue };
        let derived = ple::derive(&t.ple, t.vocab_size, *ple_index, ple::RELEASE_HASH_SALT);
        let values = match kind {
            PleBuffer::LayerMultipliers => derived.layer_multipliers,
            PleBuffer::HeadOffsets => derived.head_offsets,
            PleBuffer::HeadVocabSizes => derived.head_vocab_sizes,
        };
        if let Some(on_disk) = raw.tensor_i64(stored) {
            if on_disk != values {
                return Err(ImportError::BufferMismatch { name: stored.clone(), stored: on_disk, derived: values });
            }
        }
        out.insert(e.canonical.clone(), values);
    }
    Ok(out)
}
