// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Loading a checkpoint through the [`Manifest`]: every parameter the configuration implies is read from the shard the
//! index names, its stored dtype and shape checked against the manifest, and decoded to f32 by the encoding the
//! manifest assigns (`checkpoint::packed` codecs: fp8 32x32 tiles with E8M0 scales, MXFP4 experts, MXFP8 Engram rows,
//! BF16, F32). The coverage is two-way: a stored tensor the manifest does not name is refused, and so is a manifest
//! tensor the checkpoint lacks.
//!
//! Everything is decoded whole, which suits the tiny reference configuration and nothing larger: the release's Engram
//! tables alone are 98 GB and stay row-gathered from the memory map (`model::engram::Fp8RowTable`); a streaming,
//! device-resident load is later work (`.agents/roadmap/deepseek41.md`).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use checkpoint::mmap::MmapSafetensors;
use checkpoint::packed::codec::{CodecRegistry, Tile};

use crate::config::Deepseek41Config;
use crate::manifest::{Manifest, StoredTensor};

/// Decoded parameters, by manifest name (`<module>.weight`, `layers.<l>.hc_attn_fn`, ...), each with its logical shape.
pub struct Weights {
    tensors: HashMap<String, (Vec<u64>, Vec<f32>)>,
}

#[derive(serde::Deserialize)]
struct IndexFile {
    #[allow(dead_code)] // parsed so that a malformed index fails loudly; the totals are checked by `index`
    metadata: serde_json::Value,
    weight_map: BTreeMap<String, String>,
}

impl Weights {
    /// Load every manifest parameter of `cfg` from the checkpoint directory `dir` (`model.safetensors.index.json` and
    /// its shards, or a single `model.safetensors`).
    pub fn load(dir: &Path, cfg: &Deepseek41Config) -> Result<Weights, String> {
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
        let bytes_of = |t: &StoredTensor| -> Result<&[u8], String> {
            let file = weight_map.get(&t.name).ok_or_else(|| format!("{}: missing from the checkpoint", t.name))?;
            let st = &shards[file];
            let (dtype, shape) = (st.dtype(&t.name).unwrap_or(""), st.shape(&t.name).unwrap_or(&[]));
            if dtype != t.dtype.safetensors() || shape.iter().map(|&d| d as u64).ne(t.shape.iter().copied()) {
                return Err(format!("{}: stored as {dtype} {shape:?}, the manifest expects {} {:?}", t.name, t.dtype.safetensors(), t.shape));
            }
            st.raw_range(&t.name, 0..t.bytes() as usize).ok_or_else(|| format!("{}: byte range unreadable", t.name))
        };
        let codecs = CodecRegistry::reference();
        let mut tensors = HashMap::new();
        for p in manifest.params() {
            let desc = &p.descriptor;
            let payload = bytes_of(&p.payload)?;
            let scales = match &p.scale {
                Some(s) => vec![bytes_of(s)?],
                None => Vec::new(),
            };
            let n = desc.shape.iter().product::<u64>();
            let mut out = Vec::with_capacity(n as usize);
            codecs.decoder(&desc.encoding)?.decode_tile(desc, &Tile { elems: 0..n, payload, scales }, &mut out)?;
            if out.len() as u64 != n {
                return Err(format!("{}: decoded {} values, expected {n}", desc.name, out.len()));
            }
            tensors.insert(desc.name.clone(), (desc.shape.clone(), out));
        }
        Ok(Weights { tensors })
    }

    /// A decoded parameter.
    pub fn get(&self, name: &str) -> Result<&[f32], String> {
        self.tensors.get(name).map(|t| t.1.as_slice()).ok_or_else(|| format!("no parameter {name}"))
    }

    /// A parameter's logical shape.
    pub fn shape(&self, name: &str) -> Option<&[u64]> {
        self.tensors.get(name).map(|t| t.0.as_slice())
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}
