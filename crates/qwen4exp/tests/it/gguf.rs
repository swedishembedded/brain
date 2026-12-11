// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The official GGUF release: its configuration is the published one, its tensors cover the canonical manifest in both
//! directions, and a release written by a converter that applies llama.cpp's transforms is served back as the
//! canonical tensors it was made from, from the encodings it stores them in.
//!
//! Fixtures (`tests/fixtures/`), from `ggml-org/Qwen4-35B-A3B-GGUF` at revision
//! `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`: `gguf-header-kv.json` is the metadata of the first part of the Q2_K
//! release, the tokenizer's vocabulary reduced to its vision markers (the first part of a split file holds no tensors; its tensor infos live in the
//! other parts); `gguf-q4k-tensors.tsv` lists the Q4_K release's 882 tensors (name, ggml type, shape in torch order)
//! from the headers of its second and third part; `gguf-mtp-tensors.tsv` and `gguf-mmproj-tensors.tsv` the MTP head
//! file's and the vision projector's.

use std::collections::{BTreeMap, HashMap};

use checkpoint::gguf::{GgmlType, GgufValue};
use checkpoint::gguf_write::{write_split, TensorOut};
use qwen4exp::gguf::{artifact_of_tensor, config_from_kv, plan, ArtifactKind, GgufError, GgufSource, TensorInfo, PLE_TABLE};
use qwen4exp::import::{open_dir, ImportScope};
use qwen4exp::manifest::{Layout, Manifest, Site, Trainability};
use qwen4exp::ple::{self, RELEASE_HASH_SALT};
use qwen4exp::weights::Weights;
use qwen4exp::{LayerType, Qwen4Config};
use serde_json::Value;

use crate::manifest::{parse, real_config};
use crate::support::{tiny_config, Release, TempDir};

const HEADER_KV: &str = include_str!("../fixtures/gguf-header-kv.json");
pub(crate) const Q4K_TENSORS: &str = include_str!("../fixtures/gguf-q4k-tensors.tsv");
const MTP_TENSORS: &str = include_str!("../fixtures/gguf-mtp-tensors.tsv");
const MMPROJ_TENSORS: &str = include_str!("../fixtures/gguf-mmproj-tensors.tsv");

fn gguf_value(v: &Value) -> GgufValue {
    match v {
        Value::Bool(b) => GgufValue::Bool(*b),
        Value::String(s) => GgufValue::String(s.clone()),
        Value::Array(items) => GgufValue::Array(items.iter().map(gguf_value).collect()),
        Value::Number(n) if n.is_f64() => GgufValue::F32(n.as_f64().unwrap() as f32),
        Value::Number(n) => n.as_u64().filter(|&x| x > u32::MAX as u64).map_or_else(|| GgufValue::U32(n.as_u64().unwrap() as u32), GgufValue::U64),
        other => panic!("no GGUF value for {other}"),
    }
}

/// A vocabulary of `size` entries holding the vision markers at `ids` (video pad, vision start, vision end, image pad)
/// and a placeholder everywhere else: the markers are all the configuration reads from it.
fn vocabulary(size: usize, ids: [usize; 4]) -> GgufValue {
    let mut tokens = vec![GgufValue::String("<unused>".into()); size];
    for (id, text) in ids.into_iter().zip(["<|video_pad|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]) {
        tokens[id] = GgufValue::String(text.into());
    }
    GgufValue::Array(tokens)
}

/// The real release's metadata. The fixture leaves the 248 320 token strings out; the markers sit at the ids the
/// release's vocabulary gives them (checked against its first part).
fn header_kv() -> BTreeMap<String, GgufValue> {
    let Value::Object(map) = serde_json::from_str(HEADER_KV).unwrap() else { panic!("an object") };
    let mut kv: BTreeMap<_, _> = map.iter().map(|(k, v)| (k.clone(), gguf_value(v))).collect();
    let vocab = infos(Q4K_TENSORS).iter().find(|t| t.name == "token_embd.weight").unwrap().shape[0];
    kv.insert("tokenizer.ggml.tokens".into(), vocabulary(vocab, [248057, 248053, 248054, 248056]));
    kv
}

fn ggml_type(name: &str) -> GgmlType {
    (0..64).filter_map(GgmlType::from_id).find(|t| t.name() == name).unwrap_or_else(|| panic!("no ggml type {name}"))
}

pub(crate) fn infos(fixture: &str) -> Vec<TensorInfo> {
    parse(fixture).into_iter().map(|(name, (ty, shape))| TensorInfo { name, shape: shape.iter().map(|&d| d as usize).collect(), ty: ggml_type(&ty) }).collect()
}

/// The real release's configuration, as the header metadata and the Q4_K tensor list reconstruct it.
fn real_gguf_config() -> Qwen4Config {
    let tensors = infos(Q4K_TENSORS);
    let shape_of = |name: &str| tensors.iter().find(|t| t.name == name).map(|t| t.shape.clone());
    config_from_kv(&header_kv(), &shape_of).unwrap_or_else(|e| panic!("{e}"))
}

#[brain_testutil::test]
fn the_header_metadata_describes_the_published_configuration() {
    // The vision tower is the projector file's, not the text model's.
    let published = Qwen4Config { vision: None, ..real_config() };
    assert_eq!(real_gguf_config(), published);
}

#[brain_testutil::test]
fn the_q4k_release_covers_the_canonical_manifest_in_both_directions() {
    let cfg = real_gguf_config();
    let tensors = infos(Q4K_TENSORS);
    assert_eq!(tensors.len(), 882, "the split's declared tensor count");
    let planned = plan(&cfg, &tensors).unwrap_or_else(|e| panic!("{e}"));

    let manifest = Manifest::from_config(&cfg, Layout::Bf16).unwrap();
    let parameters = manifest.entries().iter().filter(|e| matches!(e.site, Site::Global | Site::Layer(_)) && !matches!(e.trainability, Trainability::Buffer | Trainability::Table)).count();
    assert_eq!(planned.sources.len(), parameters);
    assert_eq!(planned.ple_table, Some([160_003_584, 128]));
    assert!(!planned.ple_scale);

    // Merged tensors are cut by the canonical sizes: `[down; inject]`, `[qkv; z]`, `[beta; alpha]`.
    let d = 8192;
    let at = |name: &str| planned.sources[name].clone();
    let inject = at("blocks.0.attn_hyper_connection.block_inject_weight.weight");
    assert_eq!((inject.tensor.as_str(), inject.elems), ("blk.0.hc_attn_down_inject.weight", 256 * d..260 * d));
    let z = at("blocks.0.linear_attn.in_proj_z.weight");
    assert_eq!((z.tensor.as_str(), z.elems), ("blk.0.attn_qkv_gate.weight", 8192 * 2048..12288 * 2048));
    let alpha = at("blocks.0.linear_attn.in_proj_a.weight");
    assert_eq!((alpha.tensor.as_str(), alpha.elems), ("blk.0.ssm_beta_alpha.weight", 32 * 2048..64 * 2048));
    let expert = at("blocks.5.mlp.experts.255.down.weight");
    assert_eq!((expert.tensor.as_str(), expert.elems), ("blk.5.ffn_down_exps.weight", 255 * 2048 * 512..256 * 2048 * 512));
    // Only the Gated DeltaNet leaves are put back in value-head order.
    let fixed = planned.sources.values().filter(|s| s.fix.is_some()).count();
    assert_eq!(fixed, 30 * 8, "eight value-head leaves in each of the 30 Gated DeltaNet layers");

    // The encodings the release stores are the ones the mapping meets.
    let ty = |name: &str| tensors.iter().find(|t| t.name == name).unwrap().ty;
    assert_eq!(ty(PLE_TABLE), GgmlType::IQ4NL);
    assert_eq!(ty("blk.0.hc_ffn_up.weight"), GgmlType::BF16);
    assert_eq!(ty("blk.0.attn_qkv_gate.weight"), GgmlType::Q8_0);
    assert_eq!(ty("blk.0.ffn_gate_exps.weight"), GgmlType::Q4K);
}

#[brain_testutil::test]
fn a_file_that_is_not_the_configured_text_model_is_refused_by_name() {
    let cfg = real_gguf_config();
    let full = infos(Q4K_TENSORS);
    let refusal = |tensors: Vec<TensorInfo>| match plan(&cfg, &tensors) {
        Err(GgufError::Coverage { missing, unexpected, mismatched }) => (missing, unexpected, mismatched),
        other => panic!("expected a coverage error, got {other:?}"),
    };

    let (missing, _, _) = refusal(full.iter().filter(|t| t.name != "blk.0.ssm_a").cloned().collect());
    assert_eq!(missing, ["blocks.0.linear_attn.A_log"]);
    let (missing, _, _) = refusal(full.iter().filter(|t| t.name != PLE_TABLE).cloned().collect());
    assert_eq!(missing, [PLE_TABLE]);

    // The MTP head and the projector are other files of the release, and are named as such.
    let (_, unexpected, _) = refusal(full.iter().cloned().chain(infos(MTP_TENSORS).into_iter().filter(|t| t.name.starts_with("blk.40.nextn"))).chain(infos(MMPROJ_TENSORS).into_iter().take(1)).collect());
    assert!(unexpected.iter().any(|n| n.starts_with("blk.40.nextn.eh_proj.weight") && n.contains("multi-token-prediction head")), "{unexpected:?}");
    assert!(unexpected.iter().any(|n| n.contains("vision projector")), "{unexpected:?}");

    let mut wrong = full.clone();
    wrong.iter_mut().find(|t| t.name == "blk.3.attn_q.weight").unwrap().shape = vec![8192, 2047];
    let (_, _, mismatched) = refusal(wrong);
    assert!(mismatched.iter().any(|m| m.starts_with("blk.3.attn_q.weight")), "{mismatched:?}");

    // A merged weight and its separate halves are two holders of one parameter.
    let mut twice = full.clone();
    twice.push(TensorInfo { name: "blk.0.hc_attn_down.weight".into(), shape: vec![256, 8192], ty: GgmlType::BF16 });
    let (_, _, mismatched) = refusal(twice);
    assert!(mismatched.iter().any(|m| m.contains("is held by both")), "{mismatched:?}");

    // A tensor of the wrong layer type has no parameter to fill.
    let mut stray = full;
    stray.push(TensorInfo { name: "blk.3.ssm_a".into(), shape: vec![32], ty: GgmlType::F32 });
    let (_, unexpected, _) = refusal(stray);
    assert_eq!(unexpected, ["blk.3.ssm_a"]);
}

#[brain_testutil::test]
fn the_files_of_a_release_are_told_apart() {
    let mut kv = header_kv();
    assert_eq!(ArtifactKind::of_kv(&kv), Ok(ArtifactKind::Text));
    kv.insert("qwen4exp.nextn_predict_layers".into(), GgufValue::U32(1));
    assert_eq!(ArtifactKind::of_kv(&kv), Ok(ArtifactKind::Mtp));
    assert!(matches!(config_from_kv(&kv, &|_| None), Err(GgufError::WrongArtifact { found: ArtifactKind::Mtp })));
    let clip = BTreeMap::from([("general.architecture".to_string(), GgufValue::String("clip".into()))]);
    assert_eq!(ArtifactKind::of_kv(&clip), Ok(ArtifactKind::Mmproj));
    // The architecture string is the file's claim; a name that merely resembles the family is not one.
    let imposter = BTreeMap::from([("general.architecture".to_string(), GgufValue::String("qwen4exp2".into()))]);
    assert!(matches!(ArtifactKind::of_kv(&imposter), Err(GgufError::Metadata(_))));

    for t in infos(MTP_TENSORS) {
        let shared = t.name == "token_embd.weight" || t.name == "output.weight";
        assert_eq!(artifact_of_tensor(&t.name, 40), (!shared).then_some(ArtifactKind::Mtp), "{}", t.name);
    }
    assert!(infos(MMPROJ_TENSORS).iter().all(|t| artifact_of_tensor(&t.name, 40) == Some(ArtifactKind::Mmproj)));
}

#[brain_testutil::test]
fn metadata_that_contradicts_itself_is_refused() {
    let tensors = infos(Q4K_TENSORS);
    let shape_of = |name: &str| tensors.iter().find(|t| t.name == name).map(|t| t.shape.clone());
    let refused = |edit: &dyn Fn(&mut BTreeMap<String, GgufValue>)| {
        let mut kv = header_kv();
        edit(&mut kv);
        config_from_kv(&kv, &shape_of).expect_err("the mutated metadata was accepted")
    };

    // A hash constant the configuration does not derive.
    let err = refused(&|kv| {
        kv.insert("qwen4exp.ple.layer_multipliers".into(), GgufValue::Array(vec![GgufValue::U64(3), GgufValue::U64(5), GgufValue::U64(7)]));
    });
    assert!(matches!(err, GgufError::BufferMismatch { .. }), "{err}");
    // Compression ratios nonzero on a linear-attention layer.
    let err = refused(&|kv| {
        let mut ratios = vec![GgufValue::U32(0); 40];
        ratios[0] = GgufValue::U32(4);
        kv.insert("qwen4exp.attention.compress_ratios".into(), GgufValue::Array(ratios));
    });
    assert!(err.to_string().contains("compress_ratios[0]"), "{err}");
    // Rotary sections that do not fill the rotary width are the configuration's own check.
    let err = refused(&|kv| {
        kv.insert("qwen4exp.rope.dimension_sections".into(), GgufValue::Array([11, 11, 9, 0].map(GgufValue::U32).to_vec()));
    });
    assert!(matches!(err, GgufError::Config(_)), "{err}");
    let err = refused(&|kv| {
        kv.remove("qwen4exp.hyper_connection.count");
    });
    assert!(err.to_string().contains("qwen4exp.hyper_connection.count"), "{err}");
}

// ---- a release written the way llama.cpp's converter writes one -----------------------------------------------------

/// The configuration of the synthetic release: the tiny one with the release's PLE layout (one layer, one table).
fn tiny_gguf_config() -> Qwen4Config {
    let mut cfg = tiny_config();
    cfg.vision = None;
    let ple = &mut cfg.text.ple;
    ple.layers.truncate(1);
    ple.make_ngram_vocab_size_divisible_by = 512;
    ple.split_ngram_parts = 128;
    let vocab = cfg.text.vocab_size;
    (cfg.video_token_id, cfg.vision_start_token_id, cfg.vision_end_token_id, cfg.image_token_id) = (Some(vocab - 4), Some(vocab - 3), Some(vocab - 2), Some(vocab - 1));
    cfg
}

/// The metadata of `cfg`'s release, as llama.cpp's converter writes it.
fn kv_of(cfg: &Qwen4Config) -> Vec<(String, GgufValue)> {
    let t = &cfg.text;
    let u = |key: &str, v: usize| (format!("qwen4exp.{key}"), GgufValue::U32(v as u32));
    let f = |key: &str, v: f64| (format!("qwen4exp.{key}"), GgufValue::F32(v as f32));
    let ints = |key: &str, v: Vec<i64>| (format!("qwen4exp.{key}"), GgufValue::Array(v.into_iter().map(|x| GgufValue::U64(x as u64)).collect()));
    let linear = |l: &LayerType| *l == LayerType::LinearAttention;
    let buffers = ple::derive(&t.ple, t.vocab_size, 0, RELEASE_HASH_SALT);
    let [s0, s1, s2] = t.rope.mrope_section;
    let [video, start, end, image] = [cfg.video_token_id, cfg.vision_start_token_id, cfg.vision_end_token_id, cfg.image_token_id].map(Option::unwrap);
    vec![
        ("general.architecture".into(), GgufValue::String("qwen4exp".into())),
        ("tokenizer.ggml.tokens".into(), vocabulary(t.vocab_size, [video, start, end, image])),
        u("block_count", t.num_hidden_layers),
        u("context_length", t.max_position_embeddings),
        u("embedding_length", t.hidden_size),
        u("attention.head_count", t.num_attention_heads),
        u("attention.head_count_kv", t.num_key_value_heads),
        u("attention.key_length", t.head_dim),
        u("attention.value_length", t.head_dim),
        f("attention.layer_norm_rms_epsilon", t.rms_norm_eps),
        f("rope.freq_base", t.rope.theta),
        u("rope.dimension_count", t.rotary_dim()),
        ints("rope.dimension_sections", vec![s0 as i64, s1 as i64, s2 as i64, 0]),
        u("expert_count", t.moe.num_experts),
        u("expert_used_count", t.moe.num_experts_per_tok),
        u("expert_feed_forward_length", t.moe.moe_intermediate_size),
        u("expert_shared_feed_forward_length", t.moe.shared_expert_intermediate_size),
        u("ssm.conv_kernel", t.gdn.conv_kernel_dim),
        u("ssm.state_size", t.gdn.key_head_dim),
        u("ssm.group_count", t.gdn.num_key_heads),
        u("ssm.time_step_rank", t.gdn.num_value_heads),
        u("ssm.inner_size", t.gdn.num_value_heads * t.gdn.value_head_dim),
        (
            "qwen4exp.attention.recurrent_layers".into(),
            GgufValue::Array(t.layer_types.iter().map(|l| GgufValue::Bool(linear(l))).collect()),
        ),
        u("hyper_connection.count", t.hc.count),
        u("hyper_connection.low_rank", t.hc.lowrank),
        u("attention.indexer.head_count", t.indexer.n_heads),
        u("attention.indexer.key_length", t.indexer.head_dim),
        u("attention.indexer.top_k", t.indexer.budget),
        ints("attention.compress_ratios", t.layer_types.iter().map(|l| if linear(l) { 0 } else { t.indexer.compress_ratio as i64 }).collect()),
        ints("ple.layers", t.ple.layers.iter().map(|&l| l as i64).collect()),
        u("ple.ngram_size", t.ple.ngram_size),
        u("ple.heads_per_ngram", t.ple.heads_per_ngram),
        u("ple.conv_kernel", t.ple.conv_kernel_size),
        u("ple.eos_token_id", t.eos_token_id),
        u("ple.image_token_id", cfg.image_token_id.unwrap()),
        u("embedding_length_per_layer_input", t.ple.embed_dim / ((t.ple.ngram_size - 1) * t.ple.heads_per_ngram)),
        ints("ple.layer_multipliers", buffers.layer_multipliers),
        ints("ple.head_offsets", buffers.head_offsets),
        ints("ple.head_vocab_sizes", buffers.head_vocab_sizes),
    ]
}

/// llama.cpp stores value head `h = k * group + g` of a Gated DeltaNet layer at position `g * key_heads + k`.
fn stored_head(h: usize, key_heads: usize, group: usize) -> usize {
    (h % group) * key_heads + h / group
}

fn bf16(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A power of two as f16 bits (exponent `e` in `[-14, 15]`).
fn f16_pow2(e: i32) -> [u8; 2] {
    (((e + 15) as u16) << 10).to_le_bytes()
}

/// `values` as Q8_0 with power-of-two block scales, and what any decoder must return for it.
fn q8_0(values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let (mut bytes, mut decoded) = (Vec::new(), Vec::new());
    for block in values.chunks(32) {
        let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        let e = (amax / 127.0).max(f32::MIN_POSITIVE).log2().ceil() as i32;
        let scale = 2f32.powi(e);
        bytes.extend(f16_pow2(e));
        for v in block {
            let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
            bytes.push(q as u8);
            decoded.push(q as f32 * scale);
        }
    }
    (bytes, decoded)
}

/// ggml's `kvalues_iq4nl`.
const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// `blocks` IQ4_NL blocks of pseudo-random codes, and what any decoder must return for them.
fn iq4_nl(blocks: usize) -> (Vec<u8>, Vec<f32>) {
    let (mut bytes, mut decoded) = (Vec::new(), Vec::new());
    for b in 0..blocks {
        let e = -4 + (b % 3) as i32;
        let scale = 2f32.powi(e);
        let qs: Vec<u8> = (0..16).map(|j| ((b * 31 + j * 7 + (b ^ j) * 3) % 256) as u8).collect();
        bytes.extend(f16_pow2(e));
        bytes.extend(&qs);
        decoded.extend(qs.iter().map(|q| IQ4NL[(q & 15) as usize] as f32 * scale));
        decoded.extend(qs.iter().map(|q| IQ4NL[(q >> 4) as usize] as f32 * scale));
    }
    (bytes, decoded)
}

/// What a read of each canonical tensor must return, and the release's tensors.
struct Written {
    tensors: Vec<TensorOut>,
    expected: HashMap<String, Vec<f32>>,
    ple_table: Vec<f32>,
}

impl Written {
    fn put(&mut self, name: &str, shape: &[usize], ty: GgmlType, bytes: Vec<u8>) {
        self.tensors.push(TensorOut { name: name.into(), shape: shape.to_vec(), ty: ty.id(), data: bytes });
    }
}

/// The tiny release's canonical tensors (read through the safetensors importer), written as a GGUF release: llama.cpp's
/// names, the merged weights, `-exp(A_log)`, group-major value heads, and a mix of encodings.
fn convert(cfg: &Qwen4Config) -> Written {
    let release = TempDir::new("gguf-source");
    Release::new(Layout::Bf16).write(release.path());
    let source = open_dir(release.path(), &tiny_config(), ImportScope::default()).unwrap_or_else(|e| panic!("{e}"));
    let manifest = Manifest::from_config(cfg, Layout::Bf16).unwrap();
    let canonical = |name: &str| {
        let n = manifest.entry(name).unwrap_or_else(|| panic!("{name}")).numel();
        source.packed().read_range(name, 0, n).unwrap().unwrap()
    };
    let t = &cfg.text;
    let (nk, nv, hd) = (t.gdn.num_key_heads, t.gdn.num_value_heads, t.gdn.value_head_dim);
    let (group, key_dim, d) = (nv / nk, t.gdn.num_key_heads * t.gdn.key_head_dim, t.hidden_size);
    let rows_group_major = |v: &[f32], first_row: usize, row_w: usize, head_rows: usize| {
        let mut out = v.to_vec();
        for h in 0..nv {
            for r in 0..head_rows {
                let (from, to) = ((first_row + h * head_rows + r) * row_w, (first_row + stored_head(h, nk, group) * head_rows + r) * row_w);
                out[to..to + row_w].copy_from_slice(&v[from..from + row_w]);
            }
        }
        out
    };

    let mut w = Written { tensors: Vec::new(), expected: HashMap::new(), ple_table: Vec::new() };
    let shape_of = |name: &str| manifest.entry(name).unwrap().shape.iter().map(|&x| x as usize).collect::<Vec<_>>();
    // A tensor stored as is: the canonical values are what a read must return.
    let plain = |w: &mut Written, gguf: &str, canon: &str, shape: Vec<usize>, ty: GgmlType| {
        let v = canonical(canon);
        let bytes = if ty == GgmlType::BF16 { bf16(&v) } else { f32_bytes(&v) };
        w.put(gguf, &shape, ty, bytes);
        w.expected.insert(canon.into(), v);
    };

    plain(&mut w, "token_embd.weight", "tok.weight", shape_of("tok.weight"), GgmlType::BF16);
    plain(&mut w, "output.weight", "lm_head.weight", shape_of("lm_head.weight"), GgmlType::F32);
    for (gguf, leaf, ty) in [("output_hc_norm", "hc_norm", GgmlType::F32), ("output_hc_down", "input_mix_weight_down", GgmlType::BF16), ("output_hc_up", "input_mix_weight_up", GgmlType::BF16)] {
        let canon = format!("hyper_connection_mixer.{leaf}.weight");
        plain(&mut w, &format!("{gguf}.weight"), &canon, shape_of(&canon), ty);
    }

    for l in 0..t.num_hidden_layers {
        let (blk, p) = (format!("blk.{l}"), format!("blocks.{l}"));
        // The gated residuals: layer 1 writes the separate weights, the others the merged `[down; inject]`.
        for (which, gguf) in [("attn", "attn"), ("mlp", "ffn")] {
            let hc = format!("{p}.{which}_hyper_connection");
            plain(&mut w, &format!("{blk}.hc_{gguf}_norm.weight"), &format!("{hc}.hc_norm.weight"), shape_of(&format!("{hc}.hc_norm.weight")), GgmlType::F32);
            plain(&mut w, &format!("{blk}.hc_{gguf}_up.weight"), &format!("{hc}.input_mix_weight_up.weight"), shape_of(&format!("{hc}.input_mix_weight_up.weight")), GgmlType::BF16);
            let (down, inject) = (format!("{hc}.input_mix_weight_down.weight"), format!("{hc}.block_inject_weight.weight"));
            if l == 1 {
                plain(&mut w, &format!("{blk}.hc_{gguf}_down.weight"), &down, shape_of(&down), GgmlType::BF16);
                plain(&mut w, &format!("{blk}.hc_{gguf}_inject.weight"), &inject, shape_of(&inject), GgmlType::F32);
            } else {
                let (dv, iv) = (canonical(&down), canonical(&inject));
                let rows = shape_of(&down)[0] + shape_of(&inject)[0];
                w.put(&format!("{blk}.hc_{gguf}_down_inject.weight"), &[rows, shape_of(&down)[1]], GgmlType::BF16, bf16(&[dv.clone(), iv.clone()].concat()));
                w.expected.insert(down, dv);
                w.expected.insert(inject, iv);
            }
        }

        match t.layer_types[l] {
            LayerType::FullAttention => {
                for (gguf, leaf, ty) in [("attn_q", "q_proj", GgmlType::Q8_0), ("attn_k", "k_proj", GgmlType::BF16), ("attn_v", "v_proj", GgmlType::BF16), ("attn_output", "o_proj", GgmlType::BF16)] {
                    let canon = format!("{p}.self_attn.{leaf}.weight");
                    let v = canonical(&canon);
                    if ty == GgmlType::Q8_0 {
                        let (bytes, decoded) = q8_0(&v);
                        w.put(&format!("{blk}.{gguf}.weight"), &shape_of(&canon), ty, bytes);
                        w.expected.insert(canon, decoded);
                    } else {
                        plain(&mut w, &format!("{blk}.{gguf}.weight"), &canon, shape_of(&canon), ty);
                    }
                }
                for (gguf, leaf) in [("attn_q_norm", "self_attn.q_norm"), ("attn_k_norm", "self_attn.k_norm"), ("indexer.q_norm", "self_attn.indexer.q_layernorm"), ("indexer.k_norm", "self_attn.indexer.k_layernorm")] {
                    let canon = format!("{p}.{leaf}.weight");
                    plain(&mut w, &format!("{blk}.{gguf}.weight"), &canon, shape_of(&canon), GgmlType::F32);
                }
                for leaf in ["q_proj", "k_proj"] {
                    let canon = format!("{p}.self_attn.indexer.{leaf}.weight");
                    plain(&mut w, &format!("{blk}.indexer.{leaf}.weight"), &canon, shape_of(&canon), GgmlType::BF16);
                }
            }
            LayerType::LinearAttention => {
                let la = format!("{p}.linear_attn");
                let (qkv, z) = (canonical(&format!("{la}.in_proj_qkv.weight")), canonical(&format!("{la}.in_proj_z.weight")));
                let (qkv_g, z_g) = (rows_group_major(&qkv, 2 * key_dim, d, hd), rows_group_major(&z, 0, d, hd));
                let (b, a) = (canonical(&format!("{la}.in_proj_b.weight")), canonical(&format!("{la}.in_proj_a.weight")));
                let (b_g, a_g) = (rows_group_major(&b, 0, d, 1), rows_group_major(&a, 0, d, 1));
                if l == 1 {
                    w.put(&format!("{blk}.attn_qkv.weight"), &[qkv.len() / d, d], GgmlType::F32, f32_bytes(&qkv_g));
                    w.put(&format!("{blk}.attn_gate.weight"), &[z.len() / d, d], GgmlType::F32, f32_bytes(&z_g));
                    w.put(&format!("{blk}.ssm_beta.weight"), &[nv, d], GgmlType::F32, f32_bytes(&b_g));
                    w.put(&format!("{blk}.ssm_alpha.weight"), &[nv, d], GgmlType::F32, f32_bytes(&a_g));
                } else {
                    w.put(&format!("{blk}.attn_qkv_gate.weight"), &[(qkv.len() + z.len()) / d, d], GgmlType::BF16, bf16(&[qkv_g, z_g].concat()));
                    w.put(&format!("{blk}.ssm_beta_alpha.weight"), &[2 * nv, d], GgmlType::BF16, bf16(&[b_g, a_g].concat()));
                }
                for (name, v) in [("in_proj_qkv", qkv), ("in_proj_z", z), ("in_proj_b", b), ("in_proj_a", a)] {
                    w.expected.insert(format!("{la}.{name}.weight"), v);
                }

                let conv = canonical(&format!("{la}.conv1d.weight"));
                w.put(&format!("{blk}.ssm_conv1d.weight"), &[conv.len() / t.gdn.conv_kernel_dim, t.gdn.conv_kernel_dim], GgmlType::F32, f32_bytes(&rows_group_major(&conv, 2 * key_dim, t.gdn.conv_kernel_dim, hd)));
                w.expected.insert(format!("{la}.conv1d.weight"), conv);
                let (a_log, dt) = (canonical(&format!("{la}.A_log")), canonical(&format!("{la}.dt_bias")));
                // `ssm_a` is `-exp(A_log)`: negative, as in a real file (the importer refuses a non-negative one).
                w.put(&format!("{blk}.ssm_a"), &[nv], GgmlType::F32, f32_bytes(&rows_group_major(&a_log, 0, 1, 1).iter().map(|v| -v.exp()).collect::<Vec<_>>()));
                w.put(&format!("{blk}.ssm_dt.bias"), &[nv], GgmlType::F32, f32_bytes(&rows_group_major(&dt, 0, 1, 1)));
                w.expected.insert(format!("{la}.A_log"), a_log);
                w.expected.insert(format!("{la}.dt_bias"), dt);
                plain(&mut w, &format!("{blk}.ssm_norm.weight"), &format!("{la}.norm.weight"), shape_of(&format!("{la}.norm.weight")), GgmlType::F32);

                // `out_proj` takes its input from the value heads: its columns are the ones in group-major order.
                let out = canonical(&format!("{la}.out_proj.weight"));
                let mut stored = out.clone();
                let value_dim = nv * hd;
                for row in 0..d {
                    for h in 0..nv {
                        let (from, to) = (row * value_dim + h * hd, row * value_dim + stored_head(h, nk, group) * hd);
                        stored[to..to + hd].copy_from_slice(&out[from..from + hd]);
                    }
                }
                w.put(&format!("{blk}.ssm_out.weight"), &[d, value_dim], GgmlType::F32, f32_bytes(&stored));
                w.expected.insert(format!("{la}.out_proj.weight"), out);
            }
        }

        if t.ple.layers.contains(&l) {
            for (gguf, leaf, ty) in [("ple_key", "key_proj", GgmlType::BF16), ("ple_value", "value_proj", GgmlType::BF16), ("ple_norm_key", "norm_key", GgmlType::F32), ("ple_norm_query", "norm_query", GgmlType::F32), ("ple_norm_conv", "norm_conv", GgmlType::F32)] {
                let canon = format!("{p}.ple.{leaf}.weight");
                plain(&mut w, &format!("{blk}.{gguf}.weight"), &canon, shape_of(&canon), ty);
            }
            let canon = format!("{p}.ple.conv1d.weight");
            let conv = canonical(&canon);
            w.put(&format!("{blk}.ple_conv1d.weight"), &[conv.len() / t.ple.conv_kernel_size, t.ple.conv_kernel_size], GgmlType::F32, f32_bytes(&conv));
            w.expected.insert(canon, conv);
        }

        // The MoE block: routed experts stacked as `[experts, rows, cols]`, gate and up in Q8_0, down in BF16.
        plain(&mut w, &format!("{blk}.ffn_gate_inp.weight"), &format!("{p}.mlp.router.weight"), shape_of(&format!("{p}.mlp.router.weight")), GgmlType::F32);
        plain(&mut w, &format!("{blk}.ffn_gate_inp_shexp.weight"), &format!("{p}.mlp.shared_expert_gate.weight"), vec![d], GgmlType::F32);
        for (gguf, leaf) in [("gate", "gate"), ("up", "up"), ("down", "down")] {
            let canon = format!("{p}.mlp.shared_expert.{leaf}.weight");
            plain(&mut w, &format!("{blk}.ffn_{gguf}_shexp.weight"), &canon, shape_of(&canon), GgmlType::BF16);
        }
        for proj in ["gate", "up", "down"] {
            let names: Vec<String> = (0..t.moe.num_experts).map(|x| format!("{p}.mlp.experts.{x}.{proj}.weight")).collect();
            let per_expert = shape_of(&names[0]);
            let stacked: Vec<f32> = names.iter().flat_map(|n| canonical(n)).collect();
            let shape = [vec![names.len()], per_expert].concat();
            let decoded = if proj == "down" {
                w.put(&format!("{blk}.ffn_down_exps.weight"), &shape, GgmlType::BF16, bf16(&stacked));
                stacked
            } else {
                let (bytes, decoded) = q8_0(&stacked);
                w.put(&format!("{blk}.ffn_{proj}_exps.weight"), &shape, GgmlType::Q8_0, bytes);
                decoded
            };
            let n = decoded.len() / names.len();
            for (x, name) in names.into_iter().enumerate() {
                w.expected.insert(name, decoded[x * n..(x + 1) * n].to_vec());
            }
        }
    }

    // The N-gram table: one tensor, IQ4_NL, with rows that do not start on a block boundary.
    let buffers = ple::derive(&t.ple, t.vocab_size, 0, RELEASE_HASH_SALT);
    let rows = buffers.padded_rows(t.ple.make_ngram_vocab_size_divisible_by) as usize;
    let row_len = t.ple.embed_dim / ((t.ple.ngram_size - 1) * t.ple.heads_per_ngram);
    assert_eq!((rows * row_len) % 32, 0);
    let (bytes, decoded) = iq4_nl(rows * row_len / 32);
    w.put(PLE_TABLE, &[rows, row_len], GgmlType::IQ4NL, bytes);
    w.ple_table = decoded;
    w
}

#[brain_testutil::test]
fn a_converted_release_is_served_back_as_the_canonical_tensors_it_was_made_from() {
    let cfg = tiny_gguf_config();
    let written = convert(&cfg);
    assert_eq!(config_from_kv(&kv_of(&cfg).into_iter().collect(), &|name| written.tensors.iter().find(|t| t.name == name).map(|t| t.shape.clone())).unwrap_or_else(|e| panic!("{e}")), cfg, "the metadata reconstructs the configuration");

    // Two parts, as the official release is split: any part opens the whole.
    let dir = TempDir::new("gguf-release");
    let half = written.tensors.len() / 2;
    let (first, second): (Vec<_>, Vec<_>) = written.tensors.iter().enumerate().partition(|(i, _)| *i < half);
    let part = |v: Vec<(usize, &TensorOut)>| v.into_iter().map(|(_, t)| TensorOut { name: t.name.clone(), shape: t.shape.clone(), ty: t.ty, data: t.data.clone() }).collect::<Vec<_>>();
    let path = write_split(dir.path().to_str().unwrap(), "tiny-Q4_K", &kv_of(&cfg), &[part(first), part(second)], 32).unwrap();
    let src = GgufSource::open(&path).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(src.config(), &cfg);

    let manifest = Manifest::from_config(&cfg, Layout::Bf16).unwrap();
    let mut served = 0;
    for e in manifest.entries().iter().filter(|e| matches!(e.site, Site::Global | Site::Layer(_)) && !matches!(e.trainability, Trainability::Buffer | Trainability::Table)) {
        let want = &written.expected[&e.canonical];
        assert_eq!(src.numel(&e.canonical), Ok(e.numel()), "{}", e.canonical);
        let (got, ranged) = (src.tensor(&e.canonical).unwrap(), src.read(&e.canonical, e.numel() / 3, e.numel() / 4).unwrap());
        // `A_log` goes through `ln(-exp(.))`; every other tensor is exact.
        let tolerance = if e.canonical.ends_with("A_log") { 1e-5 } else { 0.0 };
        for (g, w) in got.iter().chain(&ranged).zip(want.iter().chain(&want[(e.numel() / 3) as usize..])) {
            assert!((g - w).abs() <= tolerance * w.abs().max(1.0), "{}: {g} vs {w}", e.canonical);
        }
        served += 1;
    }
    assert_eq!(served, written.expected.len());

    // PLE rows decode a row at a time, including rows that straddle a block, and an out-of-range row is an error.
    let layer = cfg.text.ple.layers[0];
    let row_len = cfg.text.ple.embed_dim / ((cfg.text.ple.ngram_size - 1) * cfg.text.ple.heads_per_ngram);
    let rows = [7u64, 0, 511, 7];
    let got = src.ple_rows(layer, &rows).unwrap();
    let want: Vec<f32> = rows.iter().flat_map(|&r| written.ple_table[r as usize * row_len..(r as usize + 1) * row_len].to_vec()).collect();
    assert_eq!(got, want);
    assert!(src.ple_rows(layer, &[512]).is_err());
    assert!(src.ple_rows(0, &[0]).is_err(), "layer 0 has no table");
}

#[brain_testutil::test]
fn a_part_of_the_release_that_is_not_the_text_model_is_not_opened_as_one() {
    let cfg = tiny_gguf_config();
    let dir = TempDir::new("gguf-mtp");
    let mut kv = kv_of(&cfg);
    kv.push(("qwen4exp.nextn_predict_layers".into(), GgufValue::U32(1)));
    let path = dir.path().join("mtp.gguf");
    let tensor = TensorOut { name: "token_embd.weight".into(), shape: vec![2], ty: GgmlType::F32.id(), data: f32_bytes(&[1.0, 2.0]) };
    checkpoint::gguf_write::write(path.to_str().unwrap(), &kv, &[tensor], 32).unwrap();
    assert!(matches!(GgufSource::open(path.to_str().unwrap()), Err(GgufError::WrongArtifact { found: ArtifactKind::Mtp })));
}
