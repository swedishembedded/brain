// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements continuous-batching serving for sparse-attention mixture-of-experts language models
// for its clients. If your team needs expertise in serving such models then you can procure our services by sending
// an email to info@swedishembedded.com.

//! The serving engine (`deepseek41::serve::Engine`) through the generic [`model::serve::conformance`] suite, on a
//! tiny random checkpoint written in the release's own encodings (fp8 tiles and rows, fp4 experts, UE8M0 scales,
//! bf16 and f32): every tensor the configuration's manifest names, at the geometry of the reference goldens' tiny
//! model (64 wide, 9 layers, 3 DSpark stages) with a 512-token vocabulary. The suite checks what the scheduler does
//! over the engine contract (batching, cancellation, no head-of-line blocking, row readback); the engine declares no
//! prefix reuse, adapters, scoring or embedding rows, and the suite holds it to refusing those cleanly.

use std::path::Path;
use std::sync::OnceLock;

use brain_testutil::hfquant::{write_safetensors, Raw};
use deepseek41::forward::{kernels, Model, Numerics};
use deepseek41::manifest::{Manifest, StoredDtype};
use deepseek41::serve::Engine;
use deepseek41::weights::Weights;
use deepseek41::Deepseek41Config;
use model::serve::conformance::{self, Conformance, MIN_SEQ_TOKENS};

use crate::fixture::CONFIG;

const VOCAB: u32 = 512;
/// Engram's compressed classes: token `t` is class `t * 7 % CLASSES`.
const CLASSES: u32 = 256;
const LAYERS: u32 = 9;

/// The release's configuration cut to the reference goldens' tiny geometry (`tools/goldens/deepseek41_dump_reference.py`
/// `TINY`), with a vocabulary of [`VOCAB`] tokens.
fn tiny_config() -> Deepseek41Config {
    let mut v: serde_json::Value = serde_json::from_str(CONFIG).expect("the release config is JSON");
    let (engram_layers, max_ngram, engram_heads, engram_vocab) = (2usize, 4usize, 2usize, 1000u64);
    let rows: Vec<i64> = model::engram::consecutive_primes(engram_layers, max_ngram, engram_heads, engram_vocab).iter().map(|l| l.iter().flatten().sum()).collect();
    let text = serde_json::json!({
        "vocab_size": VOCAB, "hidden_size": 64, "moe_intermediate_size": 32, "num_hidden_layers": LAYERS,
        "num_attention_heads": 4, "head_dim": 64, "qk_rope_head_dim": 16, "q_lora_rank": 32, "o_lora_rank": 32,
        "o_groups": 2, "max_position_embeddings": 64, "n_routed_experts": 8, "num_experts_per_tok": 3, "sliding_window": 8,
        "compress_ratios": [0, 0, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0], "kv_source_layer_ids": [2, 4, 5],
        "index_source_layer_ids": [2, 4, 5, 7], "index_n_heads": 4, "index_head_dim": 32, "index_topk": 4,
        "candidate_source_layer_id": 5, "candidate_topk_blocks": 3, "candidate_block_size": 2,
        "engram_layer_ids": [1, 4], "engram_num_embeddings": rows, "engram_max_ngram_size": max_ngram,
        "engram_vocab_size": engram_vocab, "engram_n_heads": engram_heads, "engram_head_dim": 32,
        "engram_compressed_vocab_size": CLASSES, "num_nextn_predict_layers": 3, "dspark_noise_token_id": VOCAB - 2,
        "dspark_target_layer_ids": [6, 7, 8], "dspark_markov_rank": 16, "dspark_n_routed_experts": 4,
        "dspark_num_experts_per_tok": 2,
    });
    for (k, val) in text.as_object().expect("an object") {
        v["text_config"][k] = val.clone();
    }
    v["image_token_id"] = serde_json::json!(VOCAB - 1);
    let vision = serde_json::json!({"num_hidden_layers": 2, "hidden_size": 32, "num_attention_heads": 2, "intermediate_size": 48, "max_image_tokens": 64, "min_pixels": 2000});
    for (k, val) in vision.as_object().expect("an object") {
        v["vision_config"][k] = val.clone();
    }
    Deepseek41Config::from_json(&v.to_string()).unwrap_or_else(|e| panic!("tiny config: {e}"))
}

/// The standard deviation (and mean) of a tensor's values, by its role in the reference's tiny initialisation: every
/// sublayer's activations stay O(1).
fn init(name: &str, shape: &[u64]) -> (f32, f32) {
    let fan_in = shape.get(1).copied().unwrap_or(1) as f32;
    if name.ends_with("hc_attn_fn") || name.ends_with("hc_ffn_fn") {
        (0.5 / fan_in.sqrt(), 0.0)
    } else if name.ends_with("hc_attn_base") || name.ends_with("hc_ffn_base") || name.ends_with("gate.bias_vl") {
        (0.5, 0.0)
    } else if name.ends_with("hc_attn_scale") || name.ends_with("hc_ffn_scale") {
        (0.1, 0.7)
    } else if name.ends_with("attn_sink") || name.ends_with("embed.weight") || name.starts_with("image_") {
        (1.0, 0.0)
    } else if name.ends_with("gate.bias") {
        (0.1, 0.0)
    } else if shape.len() == 1 && (name.contains("norm") || name.ends_with("q_weight") || name.ends_with("k_weight")) {
        (0.1, 1.0)
    } else if name.ends_with(".bias") || shape.len() == 1 {
        (0.02, 0.0)
    } else if (name.contains("experts.") || name.contains("shared_experts")) && (name.ends_with("w1.weight") || name.ends_with("w3.weight")) {
        (4.0 / fan_in.sqrt(), 0.0)
    } else {
        (1.0 / fan_in.sqrt(), 0.0)
    }
}

/// Every finite fp8 E4M3 value with its code, ascending.
fn e4m3_table() -> Vec<(f32, u8)> {
    let mut t: Vec<(f32, u8)> = (0u8..=255)
        .filter(|c| c & 0x7f != 0x7f)
        .map(|c| {
            let (e, m) = (i32::from(c >> 3 & 0xf), f32::from(c & 7));
            let mag = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
            (if c & 0x80 != 0 { -mag } else { mag }, c)
        })
        .collect();
    t.sort_by(|a, b| a.0.total_cmp(&b.0));
    t
}

/// The code of the representable value nearest `x` in an ascending `(value, code)` table.
fn nearest(table: &[(f32, u8)], x: f32) -> u8 {
    let i = table.partition_point(|e| e.0 < x).min(table.len() - 1);
    if i > 0 && (x - table[i - 1].0).abs() <= (table[i].0 - x).abs() {
        table[i - 1].1
    } else {
        table[i].1
    }
}

/// Write the tiny checkpoint into `dir`: each tensor drawn from a fixed LCG, quantized ones encoded with one
/// power-of-two scale for the whole tensor.
fn write_checkpoint(dir: &Path, cfg: &Deepseek41Config) {
    let e4m3 = e4m3_table();
    let fp4: Vec<(f32, u8)> = {
        let mut t: Vec<(f32, u8)> = (0u8..16).map(|c| ([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(c & 7)] * if c & 8 != 0 { -1.0 } else { 1.0 }, c)).collect();
        t.sort_by(|a, b| a.0.total_cmp(&b.0));
        t
    };
    let mut rng = data::rng::Lcg::new(41);
    let mut tensors = Vec::new();
    for p in Manifest::from_config(cfg).expect("the tiny manifest").params() {
        let name = &p.descriptor.name;
        let (std, mean) = init(name, &p.descriptor.shape);
        let n = p.descriptor.numel() as usize;
        let values: Vec<f32> = (0..n).map(|_| mean + std * (rng.signed() + rng.signed() + rng.signed())).collect();
        let shape = |t: &deepseek41::StoredTensor| t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>();
        // The scale code `127 + k` multiplies by `2^k`: k puts the tensor's spread near 1 in code units.
        let k = std.log2().round() as i32;
        let bytes = match p.payload.dtype {
            StoredDtype::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            StoredDtype::Bf16 => values.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect(),
            StoredDtype::F8E4M3 => values.iter().map(|&v| nearest(&e4m3, v / 2f32.powi(k))).collect(),
            StoredDtype::I8 => values.chunks(2).map(|pair| nearest(&fp4, pair[0] / 2f32.powi(k)) | nearest(&fp4, pair[1] / 2f32.powi(k)) << 4).collect(),
            StoredDtype::F8E8M0 => unreachable!("a payload is never a scale"),
        };
        tensors.push(Raw { name: p.payload.name.clone(), dtype: p.payload.dtype.safetensors(), shape: shape(&p.payload), bytes });
        if let Some(s) = &p.scale {
            assert_eq!(s.dtype, StoredDtype::F8E8M0, "{}: a UE8M0 scale", s.name);
            tensors.push(Raw { name: s.name.clone(), dtype: s.dtype.safetensors(), shape: shape(s), bytes: vec![(127 + k) as u8; s.numel() as usize] });
        }
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors);
}

fn gpu() -> &'static gpu_core::Gpu {
    static GPU: OnceLock<gpu_core::Gpu> = OnceLock::new();
    GPU.get_or_init(|| gpu_core::testgpu::dev(kernels()))
}

/// A fresh engine over the tiny checkpoint, sized for four sequences of [`MIN_SEQ_TOKENS`].
fn engine() -> Engine<'static> {
    let cfg = tiny_config();
    // Loading decodes every tensor and keeps its files open, so the directory can go when this returns.
    let dir = brain_testutil::Scratch::dir("deepseek41-serve-conformance");
    write_checkpoint(&dir, &cfg);
    let weights = Weights::load(&dir, &cfg).unwrap_or_else(|e| panic!("{e}"));
    let classes = (0..VOCAB).map(|t| t * 7 % CLASSES).collect();
    let model = Model::new(gpu(), cfg, weights, classes, Numerics::Fp32, LAYERS as usize).unwrap_or_else(|e| panic!("{e}"));
    let budget = model.cache_bytes(MIN_SEQ_TOKENS) * 4;
    Engine::new(model, MIN_SEQ_TOKENS, budget).unwrap_or_else(|e| panic!("{e}"))
}

#[brain_testutil::test]
fn deepseek41_engine_conforms() {
    conformance::run_all(&Conformance { make: engine, prefix_reuse: false, prefix_prompt_tokens: 24, load_adapter: None });
}
