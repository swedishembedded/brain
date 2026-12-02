// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Loading a checkpoint through the [`Manifest`]: every parameter the configuration implies is read from the shard the
//! index names, its stored dtype and shape checked against the manifest, and decoded to f32 by the encoding the
//! manifest assigns (`checkpoint::packed` codecs: fp8 32x32 tiles with E8M0 scales, MXFP4 experts, MXFP8 Engram rows,
//! BF16, F32). The coverage is two-way and checked when the checkpoint is opened: a stored tensor the manifest does not
//! name is refused, and so is a manifest tensor the index lacks.
//!
//! Decoding is per tensor and on demand. [`Weights::open`] maps the shards and decodes nothing; [`Weights::get`]
//! decodes a parameter the first time it is asked for and keeps it; [`Weights::take`] decodes one without keeping it
//! (a routed expert, used once per forward); [`Weights::rows`] gathers rows of an fp8 row table straight from the
//! memory map (the release's Engram tables are 98 GB each and are never decoded whole). So a forward over the first
//! layers of the release holds only what those layers touch. [`Weights::load`] decodes everything, which suits the tiny
//! reference configuration and nothing larger.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

use checkpoint::mmap::MmapSafetensors;
use checkpoint::packed::codec::{CodecRegistry, Tile};
use model::engram::Fp8RowTable;

use crate::config::Deepseek41Config;
use crate::manifest::{Manifest, Parameter, StoredDtype, StoredTensor};

/// A parameter's stored bytes in a form a device decode reads directly (`weight_decode`'s fp8 tile and MXFP4 tiers),
/// borrowed from the shard map.
pub enum Packed<'a> {
    /// E4M3 `[n, k]`, one scale per `block x block` tile, `[ceil(n / block), ceil(k / block)]` (decoded to f32 here:
    /// powers of two, exact).
    Fp8Tiles { n: usize, k: usize, block: usize, payload: &'a [u8], scales: Vec<f32> },
    /// E2M1 `[n, k]`, two codes per byte (the first in the low nibble), one E8M0 scale byte per 32 codes of a row.
    Mxfp4 { n: usize, k: usize, payload: &'a [u8], scales: &'a [u8] },
}

/// A checkpoint opened through the manifest, decoded per parameter (`<module>.weight`, `layers.<l>.hc_attn_fn`, ...).
pub struct Weights {
    manifest: Manifest,
    weight_map: BTreeMap<String, String>,
    shards: HashMap<String, MmapSafetensors>,
    /// Parameter name -> index into `manifest.params()`.
    params: HashMap<String, usize>,
    /// Decoded parameters kept by [`Weights::get`], one cell per manifest parameter.
    decoded: Vec<OnceLock<Vec<f32>>>,
    codecs: CodecRegistry,
    /// Stored bytes (payload and scales) decoded or gathered so far.
    read: AtomicU64,
}

#[derive(serde::Deserialize)]
struct IndexFile {
    #[allow(dead_code)] // parsed so that a malformed index fails loudly; the totals are checked by `index`
    metadata: serde_json::Value,
    weight_map: BTreeMap<String, String>,
}

impl Weights {
    /// Open the checkpoint directory `dir` (`model.safetensors.index.json` and its shards, or a single
    /// `model.safetensors`) for `cfg`: shards mapped, coverage checked both ways, nothing decoded.
    pub fn open(dir: &Path, cfg: &Deepseek41Config) -> Result<Weights, String> {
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
        let params = manifest.params().iter().enumerate().map(|(i, p)| (p.descriptor.name.clone(), i)).collect();
        let decoded = (0..manifest.params().len()).map(|_| OnceLock::new()).collect();
        Ok(Weights { manifest, weight_map, shards, params, decoded, codecs: CodecRegistry::reference(), read: AtomicU64::new(0) })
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
    fn bytes_of(&self, t: &StoredTensor) -> Result<&[u8], String> {
        let file = self.weight_map.get(&t.name).ok_or_else(|| format!("{}: missing from the checkpoint", t.name))?;
        let st = &self.shards[file];
        let (dtype, shape) = (st.dtype(&t.name).unwrap_or(""), st.shape(&t.name).unwrap_or(&[]));
        if dtype != t.dtype.safetensors() || shape.iter().map(|&d| d as u64).ne(t.shape.iter().copied()) {
            return Err(format!("{}: stored as {dtype} {shape:?}, the manifest expects {} {:?}", t.name, t.dtype.safetensors(), t.shape));
        }
        st.raw_range(&t.name, 0..t.bytes() as usize).ok_or_else(|| format!("{}: byte range unreadable", t.name))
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
        self.codecs.decoder(&desc.encoding)?.decode_tile(desc, &Tile { elems: 0..n, payload, scales }, &mut out)?;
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

    /// The stored bytes of `name` when they are fp8 tiles or MXFP4 (`None` for any other storage: decode it with
    /// [`Weights::take`]). Counted as read.
    pub fn packed(&self, name: &str) -> Result<Option<Packed<'_>>, String> {
        let (_, p) = self.param(name)?;
        let (Some(sc), &[n, k]) = (&p.scale, &p.descriptor.shape[..]) else { return Ok(None) };
        if sc.dtype != StoredDtype::F8E8M0 || sc.shape.len() != 2 {
            return Ok(None);
        }
        let (n, k) = (n as usize, k as usize);
        let (s0, s1) = (sc.shape[0] as usize, sc.shape[1] as usize);
        let packed = match p.payload.dtype {
            StoredDtype::F8E4M3 if p.payload.shape == [n as u64, k as u64] => {
                let Some(block) = [32usize, 64, 128].into_iter().find(|&b| n.div_ceil(b) == s0 && k.div_ceil(b) == s1) else { return Ok(None) };
                let scales = self.bytes_of(sc)?.iter().map(|&b| if b == 0 { f32::from_bits(0x0040_0000) } else { f32::from_bits(u32::from(b) << 23) }).collect();
                Packed::Fp8Tiles { n, k, block, payload: self.bytes_of(&p.payload)?, scales }
            }
            StoredDtype::I8 if p.payload.shape == [n as u64, k as u64 / 2] && k.is_multiple_of(32) && s0 == n && s1 == k / 32 => {
                Packed::Mxfp4 { n, k, payload: self.bytes_of(&p.payload)?, scales: self.bytes_of(sc)? }
            }
            _ => return Ok(None),
        };
        self.read.fetch_add(p.payload.bytes() + sc.bytes(), Ordering::Relaxed);
        Ok(Some(packed))
    }

    /// Stored bytes (payloads and scales) decoded or gathered from the shards so far: the checkpoint bytes a forward
    /// touched (served from the page cache or from disk).
    pub fn bytes_read(&self) -> u64 {
        self.read.load(Ordering::Relaxed)
    }

    /// Rows `ids` of the 2-D parameter `name`, `[ids.len(), cols]`. An fp8 row table (e4m3 payload, one E8M0 scale per
    /// block of a row) is read from the memory map row by row; anything else is decoded whole and sliced.
    pub fn rows(&self, name: &str, ids: &[i64]) -> Result<Vec<f32>, String> {
        let (i, p) = self.param(name)?;
        let shape = &p.descriptor.shape;
        let [rows, cols] = shape[..] else { return Err(format!("{name}: rows of a {}-D parameter", shape.len())) };
        let (rows, cols) = (rows, cols as usize);
        let mut out = vec![0f32; ids.len() * cols];
        let row = |id: i64| u64::try_from(id).ok().filter(|&r| r < rows).ok_or_else(|| format!("{name}: row {id} outside its {rows} rows"));
        match (self.decoded[i].get(), &p.scale) {
            (None, Some(s)) if p.payload.dtype == StoredDtype::F8E4M3 && s.shape.len() == 2 && s.shape[0] == rows && s.shape[1] > 0 && (cols as u64).is_multiple_of(s.shape[1]) => {
                let table = Fp8RowTable::new(self.bytes_of(&p.payload)?, self.bytes_of(s)?, rows, cols, cols / s.shape[1] as usize)?;
                for (k, &id) in ids.iter().enumerate() {
                    table.decode_row(row(id)?, &mut out[k * cols..(k + 1) * cols])?;
                }
                // a row's e4m3 payload and its scales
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
