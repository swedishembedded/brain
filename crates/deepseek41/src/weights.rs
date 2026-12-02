// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Loading a checkpoint through the [`Manifest`]: every parameter the configuration implies is read from the shard the
//! index names, its stored dtype and shape checked against the manifest, and decoded to f32 by the encoding the
//! manifest assigns (`checkpoint::packed` codecs: fp8 32x32 tiles with E8M0 scales, MXFP4 experts, MXFP8 Engram rows,
//! BF16, F32). The coverage is two-way and checked when the checkpoint is opened: a stored tensor the manifest does not
//! name is refused, and so is a manifest tensor the index lacks.
//!
//! Decoding is per tensor and on demand. [`Weights::open`] reads the shard headers and decodes nothing;
//! [`Weights::get`] decodes a parameter the first time it is asked for and keeps it; [`Weights::take`] decodes one
//! without keeping it (a routed expert, used once per forward); [`Weights::rows`] gathers rows of an fp8 row table (the
//! release's Engram tables are 98 GB each and are never decoded whole). So a forward over the first layers of the
//! release holds only what those layers touch. [`Weights::load`] decodes everything, which suits the tiny reference
//! configuration and nothing larger.
//!
//! How the stored bytes are read is [`Reads`]: by default each tensor (or Engram row) is read as its exact byte range
//! with positioned reads ([`checkpoint::pio::RangeReader`], direct where the file system allows), so a forward that
//! touches 18 MB of a 10 GB shard reads 18 MB; [`Reads::Mapped`] faults them through the shard maps instead, whose
//! readahead reads about three times the bytes used when the slices are sparse (knowledge 651).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use checkpoint::mmap::MmapSafetensors;
use checkpoint::packed::codec::{CodecRegistry, Tile};
use checkpoint::pio::{RangeBytes, RangeReader, ReadMode};
use model::engram::Fp8RowTable;

use crate::config::Deepseek41Config;
use crate::manifest::{Manifest, Parameter, StoredDtype, StoredTensor};

/// How a checkpoint's stored bytes are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reads {
    /// Faulted through the shard memory maps (readahead included).
    Mapped,
    /// Exact byte ranges with positioned reads, through the page cache, the files advised random access.
    Buffered,
    /// Exact byte ranges (to the file system's alignment blocks) with direct reads that bypass the page cache, where
    /// the file system allows them; [`Reads::Buffered`] where it does not.
    Direct,
}

/// Stored bytes: borrowed from a shard map, or read into a buffer.
pub enum Bytes<'a> {
    Mapped(&'a [u8]),
    Read(RangeBytes),
}

impl std::ops::Deref for Bytes<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Mapped(b) => b,
            Bytes::Read(b) => b,
        }
    }
}

/// A parameter's stored bytes in a form a device decode reads directly (`weight_decode`'s fp8 tile and MXFP4 tiers).
pub enum Packed<'a> {
    /// E4M3 `[n, k]`, one scale per `block x block` tile, `[ceil(n / block), ceil(k / block)]` (decoded to f32 here:
    /// powers of two, exact).
    Fp8Tiles { n: usize, k: usize, block: usize, payload: Bytes<'a>, scales: Vec<f32> },
    /// E2M1 `[n, k]`, two codes per byte (the first in the low nibble), one E8M0 scale byte per 32 codes of a row.
    Mxfp4 { n: usize, k: usize, payload: Bytes<'a>, scales: Bytes<'a> },
}

/// A checkpoint opened through the manifest, decoded per parameter (`<module>.weight`, `layers.<l>.hc_attn_fn`, ...).
pub struct Weights {
    manifest: Manifest,
    weight_map: BTreeMap<String, String>,
    shards: HashMap<String, MmapSafetensors>,
    /// One range reader per shard (absent for [`Reads::Mapped`]).
    readers: HashMap<String, RangeReader>,
    /// Parameter name -> index into `manifest.params()`.
    params: HashMap<String, usize>,
    /// Decoded parameters kept by [`Weights::get`], one cell per manifest parameter.
    decoded: Vec<OnceLock<Vec<f32>>>,
    codecs: CodecRegistry,
    /// Stored bytes (payload and scales) decoded or gathered so far.
    read: AtomicU64,
    /// Row tables read whole into host memory ([`Weights::hold_table`]), by parameter name.
    held: RwLock<HashMap<String, Arc<HeldTable>>>,
}

/// An fp8 row table's stored bytes in host memory: the e4m3 payload `[rows, cols]` and its E8M0 scales `[rows, blocks]`.
struct HeldTable {
    payload: Vec<u8>,
    scales: Vec<u8>,
}

/// The bytes one read of [`Weights::hold_table`] asks for.
const HOLD_CHUNK: usize = 64 << 20;

#[derive(serde::Deserialize)]
struct IndexFile {
    #[allow(dead_code)] // parsed so that a malformed index fails loudly; the totals are checked by `index`
    metadata: serde_json::Value,
    weight_map: BTreeMap<String, String>,
}

impl Weights {
    /// Open the checkpoint directory `dir` (`model.safetensors.index.json` and its shards, or a single
    /// `model.safetensors`) for `cfg`: headers read, coverage checked both ways, nothing decoded; stored bytes read as
    /// exact ranges ([`Reads::Direct`]).
    pub fn open(dir: &Path, cfg: &Deepseek41Config) -> Result<Weights, String> {
        Weights::open_with(dir, cfg, Reads::Direct)
    }

    /// [`Weights::open`], reading stored bytes as `reads` says.
    pub fn open_with(dir: &Path, cfg: &Deepseek41Config, reads: Reads) -> Result<Weights, String> {
        let manifest = Manifest::from_config(cfg)?;
        let index = dir.join("model.safetensors.index.json");
        let weight_map: BTreeMap<String, String> = if index.is_file() {
            let text = std::fs::read_to_string(&index).map_err(|e| format!("{}: {e}", index.display()))?;
            serde_json::from_str::<IndexFile>(&text).map_err(|e| format!("{}: {e}", index.display()))?.weight_map
        } else {
            let st = MmapSafetensors::open(dir.join("model.safetensors"))?;
            st.names().iter().map(|n| (n.clone(), "model.safetensors".to_string())).collect()
        };
        let mut shards: HashMap<String, MmapSafetensors> = HashMap::new();
        for file in weight_map.values() {
            if !shards.contains_key(file) {
                if file.contains('/') || file.contains("..") {
                    return Err(format!("index names shard {file:?} outside the checkpoint directory"));
                }
                shards.insert(file.clone(), MmapSafetensors::open(dir.join(file))?);
            }
        }
        for (name, file) in &weight_map {
            if manifest.get(name).is_none() {
                return Err(format!("{name} (in {file}) is not a tensor of this configuration's manifest"));
            }
            if !shards[file].names().iter().any(|n| n == name) {
                return Err(format!("{name}: the index places it in {file}, which does not hold it"));
            }
        }
        if let Some(t) = manifest.stored().find(|t| !weight_map.contains_key(&t.name)) {
            return Err(format!("{}: missing from the checkpoint", t.name));
        }
        let mode = match reads {
            Reads::Mapped => None,
            Reads::Buffered => Some(ReadMode::Buffered),
            Reads::Direct => Some(ReadMode::Direct),
        };
        let mut readers = HashMap::new();
        if let Some(mode) = mode {
            for file in shards.keys() {
                let path = dir.join(file);
                readers.insert(file.clone(), RangeReader::open(&path, mode).map_err(|e| format!("{}: {e}", path.display()))?);
            }
        }
        let params = manifest.params().iter().enumerate().map(|(i, p)| (p.descriptor.name.clone(), i)).collect();
        let decoded = (0..manifest.params().len()).map(|_| OnceLock::new()).collect();
        Ok(Weights { manifest, weight_map, shards, readers, params, decoded, codecs: CodecRegistry::reference(), read: AtomicU64::new(0), held: RwLock::new(HashMap::new()) })
    }

    /// [`Weights::open`], then decode every parameter.
    pub fn load(dir: &Path, cfg: &Deepseek41Config) -> Result<Weights, String> {
        let w = Weights::open(dir, cfg)?;
        for p in w.manifest.params() {
            w.get(&p.descriptor.name)?;
        }
        Ok(w)
    }

    fn param(&self, name: &str) -> Result<(usize, &Parameter), String> {
        let &i = self.params.get(name).ok_or_else(|| format!("no parameter {name}"))?;
        Ok((i, &self.manifest.params()[i]))
    }

    /// The stored bytes of `t`, its dtype and shape checked against the shard header.
    fn bytes_of(&self, t: &StoredTensor) -> Result<Bytes<'_>, String> {
        self.range_of(t, 0..t.bytes() as usize)
    }

    /// Bytes `bytes` of `t`'s stored bytes, its dtype and shape checked against the shard header.
    fn range_of(&self, t: &StoredTensor, bytes: std::ops::Range<usize>) -> Result<Bytes<'_>, String> {
        let file = self.weight_map.get(&t.name).ok_or_else(|| format!("{}: missing from the checkpoint", t.name))?;
        let st = &self.shards[file];
        let (dtype, shape) = (st.dtype(&t.name).unwrap_or(""), st.shape(&t.name).unwrap_or(&[]));
        if dtype != t.dtype.safetensors() || shape.iter().map(|&d| d as u64).ne(t.shape.iter().copied()) {
            return Err(format!("{}: stored as {dtype} {shape:?}, the manifest expects {} {:?}", t.name, t.dtype.safetensors(), t.shape));
        }
        let unreadable = || format!("{}: byte range {bytes:?} unreadable", t.name);
        match self.readers.get(file) {
            None => st.raw_range(&t.name, bytes.clone()).map(Bytes::Mapped).ok_or_else(unreadable),
            Some(r) => {
                let at = st.file_range(&t.name, bytes.clone()).ok_or_else(unreadable)?;
                r.read(at).map(Bytes::Read).map_err(|e| format!("{}: {e}", unreadable()))
            }
        }
    }

    fn decode(&self, p: &Parameter) -> Result<Vec<f32>, String> {
        let desc = &p.descriptor;
        let payload = self.bytes_of(&p.payload)?;
        let scales = match &p.scale {
            Some(s) => vec![self.bytes_of(s)?],
            None => Vec::new(),
        };
        let n = desc.shape.iter().product::<u64>();
        self.read.fetch_add(payload.len() as u64 + scales.iter().map(|s| s.len() as u64).sum::<u64>(), Ordering::Relaxed);
        let mut out = Vec::with_capacity(n as usize);
        let tile = Tile { elems: 0..n, payload: &payload, scales: scales.iter().map(|s| &s[..]).collect() };
        self.codecs.decoder(&desc.encoding)?.decode_tile(desc, &tile, &mut out)?;
        if out.len() as u64 != n {
            return Err(format!("{}: decoded {} values, expected {n}", desc.name, out.len()));
        }
        Ok(out)
    }

    /// A decoded parameter, decoded on first use and kept.
    pub fn get(&self, name: &str) -> Result<&[f32], String> {
        let (i, p) = self.param(name)?;
        if let Some(v) = self.decoded[i].get() {
            return Ok(v.as_slice());
        }
        let v = self.decode(p)?;
        Ok(self.decoded[i].get_or_init(|| v).as_slice())
    }

    /// A decoded parameter, not kept (a copy when [`Weights::get`] already holds it).
    pub fn take(&self, name: &str) -> Result<Vec<f32>, String> {
        let (i, p) = self.param(name)?;
        match self.decoded[i].get() {
            Some(v) => Ok(v.clone()),
            None => self.decode(p),
        }
    }

    /// [`Weights::take`] of every name, decoded on up to `threads` threads (a layer's dense weights, a batch of
    /// routed experts), in the order given.
    pub fn take_many(&self, names: &[String], threads: usize) -> Result<Vec<Vec<f32>>, String> {
        let next = AtomicUsize::new(0);
        let slots: Vec<OnceLock<Result<Vec<f32>, String>>> = names.iter().map(|_| OnceLock::new()).collect();
        std::thread::scope(|sc| {
            for _ in 0..threads.clamp(1, names.len().max(1)) {
                sc.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(name) = names.get(i) else { break };
                    let _ = slots[i].set(self.take(name));
                });
            }
        });
        slots.into_iter().map(|s| s.into_inner().expect("every name decoded")).collect()
    }

    /// Whether `name` is stored as fp8 tiles or MXFP4 ([`Weights::packed`] returns its bytes), without reading it.
    pub fn is_packed(&self, name: &str) -> bool {
        self.param(name).is_ok_and(|(_, p)| self.packed_layout(p).is_some())
    }

    /// `(n, k, fp8 tile block)` of a parameter stored as fp8 tiles (`Some(block)`) or MXFP4 (`None`).
    fn packed_layout(&self, p: &Parameter) -> Option<(usize, usize, Option<usize>)> {
        let (Some(sc), &[n, k]) = (&p.scale, &p.descriptor.shape[..]) else { return None };
        if sc.dtype != StoredDtype::F8E8M0 || sc.shape.len() != 2 {
            return None;
        }
        let (n, k) = (n as usize, k as usize);
        let (s0, s1) = (sc.shape[0] as usize, sc.shape[1] as usize);
        match p.payload.dtype {
            StoredDtype::F8E4M3 if p.payload.shape == [n as u64, k as u64] => {
                [32usize, 64, 128].into_iter().find(|&b| n.div_ceil(b) == s0 && k.div_ceil(b) == s1).map(|b| (n, k, Some(b)))
            }
            StoredDtype::I8 if p.payload.shape == [n as u64, k as u64 / 2] && k.is_multiple_of(32) && s0 == n && s1 == k / 32 => Some((n, k, None)),
            _ => None,
        }
    }

    /// The stored bytes of `name` when they are fp8 tiles or MXFP4 (`None` for any other storage: decode it with
    /// [`Weights::take`]). Counted as read.
    pub fn packed(&self, name: &str) -> Result<Option<Packed<'_>>, String> {
        let (_, p) = self.param(name)?;
        let (Some((n, k, block)), Some(sc)) = (self.packed_layout(p), &p.scale) else { return Ok(None) };
        let packed = match block {
            Some(block) => {
                let scales = self.bytes_of(sc)?.iter().map(|&b| if b == 0 { f32::from_bits(0x0040_0000) } else { f32::from_bits(u32::from(b) << 23) }).collect();
                Packed::Fp8Tiles { n, k, block, payload: self.bytes_of(&p.payload)?, scales }
            }
            None => Packed::Mxfp4 { n, k, payload: self.bytes_of(&p.payload)?, scales: self.bytes_of(sc)? },
        };
        self.read.fetch_add(p.payload.bytes() + sc.bytes(), Ordering::Relaxed);
        Ok(Some(packed))
    }

    /// [`Weights::packed`] of every name, read on up to `threads` threads, each handed to `each` (on the calling
    /// thread, in the order the reads finish) with its index in `names`: the caller uploads one while the others are
    /// still being read. A name not stored packed is handed over as `None`.
    pub fn packed_each<'s>(&'s self, names: &[String], threads: usize, mut each: impl FnMut(usize, Option<Packed<'s>>) -> Result<(), String>) -> Result<(), String> {
        let next = AtomicUsize::new(0);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|sc| {
            for _ in 0..threads.clamp(1, names.len().max(1)) {
                let tx = tx.clone();
                let next = &next;
                sc.spawn(move || loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(name) = names.get(i) else { break };
                    if tx.send((i, self.packed(name))).is_err() {
                        break;
                    }
                });
            }
            drop(tx);
            let mut first_err = None;
            for (i, r) in rx {
                if first_err.is_some() {
                    continue;
                }
                if let Err(e) = r.and_then(|p| each(i, p)) {
                    // stop handing out work; the reads already started finish and are dropped
                    next.store(names.len(), Ordering::Relaxed);
                    first_err = Some(e);
                }
            }
            first_err.map_or(Ok(()), Err)
        })
    }

    /// Bytes asked of the file system by the exact-range reads so far (alignment blocks included; 0 with
    /// [`Reads::Mapped`], whose reads the kernel makes).
    pub fn bytes_requested(&self) -> u64 {
        self.readers.values().map(RangeReader::requested).sum()
    }

    /// How stored bytes are read: [`Reads::Direct`] only where every shard accepted direct reads.
    pub fn reads(&self) -> Reads {
        match self.readers.values().map(RangeReader::mode).reduce(|a, b| if a == b { a } else { ReadMode::Buffered }) {
            None => Reads::Mapped,
            Some(ReadMode::Direct) => Reads::Direct,
            Some(ReadMode::Buffered) => Reads::Buffered,
        }
    }

    /// Stored bytes (payload and scales) of `name`, unread.
    pub fn stored_bytes(&self, name: &str) -> u64 {
        self.param(name).map_or(0, |(_, p)| p.payload.bytes() + p.scale.as_ref().map_or(0, |s| s.bytes()))
    }

    /// Stored bytes (payloads and scales) decoded or gathered from the shards so far: the checkpoint bytes a forward
    /// touched (served from the page cache or from disk).
    pub fn bytes_read(&self) -> u64 {
        self.read.load(Ordering::Relaxed)
    }

    /// Whether `name` is an fp8 row table (e4m3 payload `[rows, cols]`, one E8M0 scale per block of a row), the form
    /// [`Weights::rows`] gathers row by row and [`Weights::hold_table`] keeps in host memory; its stored bytes when so.
    pub fn row_table_bytes(&self, name: &str) -> Option<u64> {
        let (_, p) = self.param(name).ok()?;
        let s = p.scale.as_ref()?;
        let &[rows, cols] = &p.descriptor.shape[..] else { return None };
        (p.payload.dtype == StoredDtype::F8E4M3 && s.shape.len() == 2 && s.shape[0] == rows && s.shape[1] > 0 && cols.is_multiple_of(s.shape[1])).then(|| p.payload.bytes() + s.bytes())
    }

    /// Read the fp8 row table `name` whole into host memory ([`Weights::row_table_bytes`] of it), on up to `threads`
    /// threads in chunks of exact ranges; from then on [`Weights::rows`] gathers its rows from there instead of reading
    /// each from storage. Held once (a second call does nothing).
    pub fn hold_table(&self, name: &str, threads: usize) -> Result<(), String> {
        if self.held.read().expect("held tables").contains_key(name) {
            return Ok(());
        }
        let (_, p) = self.param(name)?;
        if self.row_table_bytes(name).is_none() {
            return Err(format!("{name}: not an fp8 row table"));
        }
        let s = p.scale.as_ref().expect("a row table has scales");
        let whole = |t: &StoredTensor| -> Result<Vec<u8>, String> {
            let len = t.bytes() as usize;
            let mut out = vec![0u8; len];
            let parts: Mutex<Vec<(usize, &mut [u8])>> = Mutex::new(out.chunks_mut(HOLD_CHUNK).enumerate().collect());
            let first_err: Mutex<Option<String>> = Mutex::new(None);
            std::thread::scope(|sc| {
                for _ in 0..threads.clamp(1, len.div_ceil(HOLD_CHUNK).max(1)) {
                    sc.spawn(|| loop {
                        let Some((i, part)) = parts.lock().expect("parts").pop() else { break };
                        match self.range_of(t, i * HOLD_CHUNK..i * HOLD_CHUNK + part.len()) {
                            Ok(b) => part.copy_from_slice(&b),
                            Err(e) => {
                                *first_err.lock().expect("error") = Some(e);
                                break;
                            }
                        }
                    });
                }
            });
            drop(parts);
            match first_err.into_inner().expect("error") {
                Some(e) => Err(e),
                None => Ok(out),
            }
        };
        let table = HeldTable { payload: whole(&p.payload)?, scales: whole(s)? };
        self.read.fetch_add(p.payload.bytes() + s.bytes(), Ordering::Relaxed);
        self.held.write().expect("held tables").insert(name.to_string(), Arc::new(table));
        Ok(())
    }

    /// Whether [`Weights::hold_table`] holds `name`.
    pub fn holds_table(&self, name: &str) -> bool {
        self.held.read().expect("held tables").contains_key(name)
    }

    /// Host bytes of the row tables [`Weights::hold_table`] holds.
    pub fn held_bytes(&self) -> u64 {
        self.held.read().expect("held tables").values().map(|t| (t.payload.len() + t.scales.len()) as u64).sum()
    }

    /// Rows `ids` of the 2-D parameter `name`, `[ids.len(), cols]`. An fp8 row table (e4m3 payload, one E8M0 scale per
    /// block of a row) is gathered from host memory where [`Weights::hold_table`] holds it, else read row by row as
    /// exact ranges; anything else is decoded whole and sliced.
    pub fn rows(&self, name: &str, ids: &[i64]) -> Result<Vec<f32>, String> {
        let (i, p) = self.param(name)?;
        let shape = &p.descriptor.shape;
        let [rows, cols] = shape[..] else { return Err(format!("{name}: rows of a {}-D parameter", shape.len())) };
        let (rows, cols) = (rows, cols as usize);
        let mut out = vec![0f32; ids.len() * cols];
        let row = |id: i64| u64::try_from(id).ok().filter(|&r| r < rows).ok_or_else(|| format!("{name}: row {id} outside its {rows} rows"));
        let held = self.held.read().expect("held tables").get(name).cloned();
        if let (Some(t), Some(s)) = (held, &p.scale) {
            let nb = s.shape[1] as usize;
            for (k, &id) in ids.iter().enumerate() {
                let r = row(id)? as usize;
                Fp8RowTable::new(&t.payload[r * cols..(r + 1) * cols], &t.scales[r * nb..(r + 1) * nb], 1, cols, cols / nb)?.decode_row(0, &mut out[k * cols..(k + 1) * cols])?;
            }
            return Ok(out);
        }
        match (self.decoded[i].get(), &p.scale) {
            (None, Some(s)) if p.payload.dtype == StoredDtype::F8E4M3 && s.shape.len() == 2 && s.shape[0] == rows && s.shape[1] > 0 && (cols as u64).is_multiple_of(s.shape[1]) => {
                let nb = s.shape[1] as usize;
                // each row's e4m3 payload and its scales, as their own byte ranges (a table is far larger than what
                // a batch touches)
                for (k, &id) in ids.iter().enumerate() {
                    let r = row(id)? as usize;
                    let (wb, sb) = (self.range_of(&p.payload, r * cols..(r + 1) * cols)?, self.range_of(s, r * nb..(r + 1) * nb)?);
                    Fp8RowTable::new(&wb, &sb, 1, cols, cols / nb)?.decode_row(0, &mut out[k * cols..(k + 1) * cols])?;
                }
                self.read.fetch_add(ids.len() as u64 * (cols as u64 + s.shape[1]), Ordering::Relaxed);
            }
            _ => {
                let all = self.get(name)?;
                for (k, &id) in ids.iter().enumerate() {
                    let r = row(id)? as usize;
                    out[k * cols..(k + 1) * cols].copy_from_slice(&all[r * cols..(r + 1) * cols]);
                }
            }
        }
        Ok(out)
    }

    /// A parameter's logical shape.
    pub fn shape(&self, name: &str) -> Option<&[u64]> {
        self.param(name).ok().map(|(_, p)| p.descriptor.shape.as_slice())
    }

    /// Every parameter name of the manifest.
    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.manifest.params().iter().map(|p| &p.descriptor.name)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.params.contains_key(name)
    }

    /// Bytes of decoded values currently kept by [`Weights::get`].
    pub fn kept_bytes(&self) -> u64 {
        self.decoded.iter().filter_map(OnceLock::get).map(|v| v.len() as u64 * 4).sum()
    }
}
