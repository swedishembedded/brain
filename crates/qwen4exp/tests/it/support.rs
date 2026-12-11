// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! A tiny release on disk: the real tensor naming at a configuration small enough to write in milliseconds.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use qwen4exp::manifest::{Layout, Manifest, StoredDtype, StoredTensor};
use qwen4exp::ple::{self, RELEASE_HASH_SALT};
use qwen4exp::Qwen4Config;
use serde_json::{json, Value};

const REAL_CONFIG: &str = include_str!("../fixtures/config.json");

/// The FP8 scale block of the tiny FP8 release (declared in its `config.json`).
pub const TINY_FP8_BLOCK: u32 = 16;

/// Four layers (three Gated DeltaNet, one QSA), two PLE layers, a one-layer MTP head and a two-block vision tower.
pub fn tiny_config() -> Qwen4Config {
    Qwen4Config::from_json_checked(&tiny_config_json().to_string()).unwrap_or_else(|e| panic!("{e}"))
}

/// [`tiny_config`] as the `config.json` a release of it carries.
pub fn tiny_config_json() -> Value {
    let mut v: Value = serde_json::from_str(REAL_CONFIG).unwrap();
    let t = &mut v["text_config"];
    for (key, value) in [
        ("hidden_size", json!(32)),
        ("num_hidden_layers", json!(4)),
        ("layer_types", json!(["linear_attention", "linear_attention", "linear_attention", "full_attention"])),
        ("num_attention_heads", json!(2)),
        ("num_key_value_heads", json!(1)),
        ("head_dim", json!(8)),
        ("partial_rotary_factor", json!(0.5)),
        ("linear_num_key_heads", json!(2)),
        ("linear_num_value_heads", json!(4)),
        ("linear_key_head_dim", json!(4)),
        ("linear_value_head_dim", json!(4)),
        ("num_experts", json!(4)),
        ("num_experts_per_tok", json!(2)),
        ("moe_intermediate_size", json!(16)),
        ("shared_expert_intermediate_size", json!(16)),
        ("hc_count", json!(2)),
        ("hc_lowrank", json!(4)),
        ("indexer_budget", json!(16)),
        ("indexer_compress_ratio", json!(2)),
        ("indexer_head_dim", json!(4)),
        ("indexer_n_heads", json!(2)),
        ("ple_layer_ids", json!([2, 4])),
        ("ple_embed_dim", json!(16)),
        ("heads_per_ngram", json!(2)),
        ("ngram_vocab_size_base", json!(50)),
        ("make_ngram_vocab_size_divisible_by", json!(8)),
        ("split_ngram_parts", json!(2)),
        ("vocab_size", json!(64)),
    ] {
        t[key] = value;
    }
    t["rope_parameters"]["mrope_section"] = json!([1, 1, 0]);
    let vision = &mut v["vision_config"];
    for (key, value) in [
        ("depth", json!(2)),
        ("hidden_size", json!(16)),
        ("intermediate_size", json!(32)),
        ("num_heads", json!(2)),
        ("patch_size", json!(2)),
        ("num_position_embeddings", json!(16)),
        ("out_hidden_size", json!(32)),
    ] {
        vision[key] = value;
    }
    v
}

/// A directory removed on drop.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!("qwen4exp-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A stable hash of a tensor name, to give every tensor its own values.
fn name_hash(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// The `i`-th value of the tensor `name`: a multiple of 1/8 in [-4, 4], exact in BF16.
pub fn value(name: &str, i: u64) -> f32 {
    ((name_hash(name).wrapping_add(i.wrapping_mul(7)) % 65) as f32 - 32.0) / 8.0
}

/// The `i`-th FP8 E4M3 code of the tensor `name`, never a NaN code.
pub fn code(name: &str, i: u64) -> u8 {
    ((name_hash(name).wrapping_add(i.wrapping_mul(13)) % 0x7F) as u8) | if i.is_multiple_of(3) { 0x80 } else { 0 }
}

/// The scale of block `i` of an FP8 scale grid.
pub fn scale(name: &str, i: u64) -> f32 {
    [0.5, 0.25, 1.0, 2.0][((name_hash(name) + i) % 4) as usize]
}

/// `x` as BF16 bytes; the values the tests write are exact in BF16, so truncation is the encoding.
fn bf16_bytes(x: f32) -> [u8; 2] {
    ((x.to_bits() >> 16) as u16).to_le_bytes()
}

/// The PLE layer a stored tensor belongs to: the tiny configuration has them at decoder layers 1 and 3.
fn ple_buffers_of(name: &str) -> ple::PleBuffers {
    let cfg = tiny_config();
    let ple_index = usize::from(name.contains(".layers.3."));
    ple::derive(&cfg.text.ple, cfg.text.vocab_size, ple_index, RELEASE_HASH_SALT)
}

fn bytes_of(t: &StoredTensor) -> Vec<u8> {
    let n: u64 = t.shape.iter().product();
    match t.dtype {
        StoredDtype::Bf16 if t.name.ends_with("ngram_embedding.weight_scale") => bf16_bytes(0.5).to_vec(),
        StoredDtype::Bf16 => (0..n).flat_map(|i| bf16_bytes(value(&t.name, i))).collect(),
        StoredDtype::F32 => (0..n).flat_map(|i| scale(&t.name, i).to_le_bytes()).collect(),
        StoredDtype::F8E4M3 => (0..n).map(|i| code(&t.name, i)).collect(),
        StoredDtype::I64 => {
            let b = ple_buffers_of(&t.name);
            let values = match t.name.rsplit('.').next().unwrap() {
                "layer_multipliers" => b.layer_multipliers,
                "ngram_heads_offsets" => b.head_offsets,
                _ => b.head_vocab_sizes,
            };
            values.iter().flat_map(|v| v.to_le_bytes()).collect()
        }
    }
}

/// Write `tensors` as `model.safetensors` in `dir`.
pub fn write_safetensors(dir: &Path, tensors: &[(StoredTensor, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (t, bytes) in tensors {
        header.insert(t.name.clone(), json!({"dtype": t.dtype.safetensors(), "shape": t.shape, "data_offsets": [offset, offset + bytes.len()]}));
        offset += bytes.len();
    }
    let mut h = serde_json::to_vec(&header).unwrap();
    h.resize(h.len().next_multiple_of(8), b' ');
    let mut file = (h.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&h);
    for (_, bytes) in tensors {
        file.extend_from_slice(bytes);
    }
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
}

/// What the importer is shown: the manifest's stored tensors with their bytes, ready to be edited before writing.
pub struct Release {
    pub tensors: Vec<(StoredTensor, Vec<u8>)>,
    pub layout: Layout,
}

impl Release {
    /// Every stored tensor of the tiny configuration in `layout`, filled from [`value`], [`code`] and [`scale`], with
    /// the PLE buffers the configuration derives.
    pub fn new(layout: Layout) -> Release {
        Release::with_config(&tiny_config(), layout)
    }

    /// [`Self::new`] for `cfg`, a variant of the tiny configuration (its PLE settings and vocabulary unchanged).
    pub fn with_config(cfg: &Qwen4Config, layout: Layout) -> Release {
        let manifest = Manifest::from_config(cfg, layout).unwrap();
        let tensors = manifest.stored().iter().map(|t| (t.clone(), bytes_of(t))).collect();
        Release { tensors, layout }
    }

    pub fn find(&self, name: &str) -> &(StoredTensor, Vec<u8>) {
        self.tensors.iter().find(|(t, _)| t.name == name).unwrap_or_else(|| panic!("no stored tensor {name}"))
    }

    pub fn remove(&mut self, name: &str) {
        let before = self.tensors.len();
        self.tensors.retain(|(t, _)| t.name != name);
        assert_eq!(self.tensors.len(), before - 1, "no stored tensor {name}");
    }

    pub fn write(&self, dir: &Path) {
        write_safetensors(dir, &self.tensors);
        if let Layout::Fp8 { block } = self.layout {
            let config = json!({"quantization_config": {"quant_method": "fp8", "weight_block_size": [block, block]}});
            std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        }
    }
}

/// A checkpoint with the real headers of `tensors` and no data (a sparse file the size of the release), except the
/// integer buffers, whose bytes `buffer` supplies. Reads of any other tensor return zeros without touching the disk.
pub fn write_header_only(dir: &Path, tensors: &[StoredTensor], buffer: impl Fn(&str) -> Vec<i64>) {
    use std::os::unix::fs::FileExt;

    let width = |d: StoredDtype| match d {
        StoredDtype::Bf16 => 2,
        StoredDtype::F32 => 4,
        StoredDtype::I64 => 8,
        StoredDtype::F8E4M3 => 1,
    };
    let mut header = serde_json::Map::new();
    let mut offset = 0u64;
    let mut buffers = Vec::new();
    for t in tensors {
        let len = t.shape.iter().product::<u64>() * width(t.dtype);
        header.insert(t.name.clone(), json!({"dtype": t.dtype.safetensors(), "shape": t.shape, "data_offsets": [offset, offset + len]}));
        if t.dtype == StoredDtype::I64 {
            buffers.push((offset, buffer(&t.name)));
        }
        offset += len;
    }
    let mut h = serde_json::to_vec(&header).unwrap();
    h.resize(h.len().next_multiple_of(8), b' ');
    let start = 8 + h.len() as u64;
    let file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    file.write_all_at(&(h.len() as u64).to_le_bytes(), 0).unwrap();
    file.write_all_at(&h, 8).unwrap();
    file.set_len(start + offset).unwrap();
    for (at, values) in buffers {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        file.write_all_at(&bytes, start + at).unwrap();
    }
}
