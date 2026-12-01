// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The typed `config.json` of a DeepSeek V4.1 Flash release.
//!
//! [`CheckpointConfig`] is the file as published: every key has a field and an unknown key is refused at every level
//! (`text_config`, `vision_config`, `quantization_config`, `rope_scaling`), so a release that adds a switch fails at
//! the door instead of loading with different math. [`Deepseek41Config`] is that file validated: the switches the
//! recipe fixes are checked against it, every count and width is bounded, and the cross-references between fields are
//! resolved and checked:
//!
//! - `compress_ratios` has one entry per backbone layer and per DSpark stage, and the stages' entries are 0;
//! - every layer that compresses its history reads the compressed KV of a KV source and the selection of an index
//!   source at or before it with the same ratio (the reference keeps one "latest source" slot of each);
//! - KV sources and index sources compress, KV sources are index sources (their indexer owns the index keys), and the
//!   candidate source is an index source;
//! - `engram_num_embeddings` has one entry per `engram_layer_ids` entry, and each equals the rows the hash layout
//!   addresses: the sum of that layer's bucket primes, drawn as the reference draws them (the smallest unused prime
//!   above `engram_vocab_size - 1`, per n-gram order and head);
//! - layer ids are in range and strictly increasing, token ids are inside the vocabulary.

use std::fmt;

use serde::Deserialize;

/// Why a configuration was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// The JSON is malformed, has an unknown or missing key, or a mistyped value.
    Parse(String),
    /// The JSON parses but a field violates an invariant.
    Invalid { field: String, reason: String },
}

impl ConfigError {
    fn invalid(field: &str, reason: impl Into<String>) -> ConfigError {
        ConfigError::Invalid { field: field.to_string(), reason: reason.into() }
    }
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Parse(m) => write!(f, "deepseek41 config: {m}"),
            ConfigError::Invalid { field, reason } => write!(f, "deepseek41 config: field `{field}`: {reason}"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// The published `config.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointConfig {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub dtype: String,
    pub transformers_version: String,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub image_token_id: u32,
    pub quantization_config: QuantizationConfig,
    pub text_config: TextConfig,
    pub vision_config: VisionConfig,
}

/// `quantization_config`: fp8 weights in square tiles with power-of-two scales, fp4 routed experts.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantizationConfig {
    pub quant_method: String,
    pub activation_scheme: String,
    pub weight_block_size: Vec<u32>,
    pub scale_fmt: String,
    pub expert_dtype: String,
}

/// `text_config.rope_scaling`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RopeScaling {
    pub rope_type: String,
    pub factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub original_max_position_embeddings: u64,
}

/// `text_config`: the decoder, its compressed attention, Engram and the DSpark head.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextConfig {
    pub model_type: String,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub moe_intermediate_size: u32,
    pub num_hidden_layers: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub qk_rope_head_dim: u32,
    pub q_lora_rank: u32,
    pub o_lora_rank: u32,
    pub o_groups: u32,
    pub hidden_act: String,
    pub swiglu_limit: f64,
    pub rms_norm_eps: f64,
    pub attention_bias: bool,
    pub attention_dropout: f64,
    pub initializer_range: f64,
    pub use_cache: bool,
    pub tie_word_embeddings: bool,
    pub max_position_embeddings: u64,
    pub rope_theta: f64,
    pub rope_scaling: RopeScaling,
    pub n_routed_experts: u32,
    pub n_shared_experts: u32,
    pub num_experts_per_tok: u32,
    pub scoring_func: String,
    pub topk_method: String,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f64,
    pub sliding_window: u32,
    pub compress_ratios: Vec<u32>,
    pub compress_rope_theta: f64,
    pub kv_source_layer_ids: Vec<u32>,
    pub index_source_layer_ids: Vec<u32>,
    pub index_n_heads: u32,
    pub index_head_dim: u32,
    pub index_topk: u32,
    pub candidate_source_layer_id: u32,
    pub candidate_topk_blocks: u32,
    pub candidate_block_size: u32,
    pub hc_mult: u32,
    pub hc_sinkhorn_iters: u32,
    pub hc_eps: f64,
    pub engram_layer_ids: Vec<u32>,
    pub engram_num_embeddings: Vec<u64>,
    pub engram_max_ngram_size: u32,
    pub engram_vocab_size: u64,
    pub engram_n_heads: u32,
    pub engram_head_dim: u32,
    pub engram_pad_token_id: u32,
    pub engram_compressed_vocab_size: u32,
    pub num_nextn_predict_layers: u32,
    pub dspark_block_size: u32,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<u32>,
    pub dspark_markov_rank: u32,
    pub dspark_n_routed_experts: u32,
    pub dspark_num_experts_per_tok: u32,
}

/// `vision_config`: the ViT and its 3x3 aligner.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisionConfig {
    pub model_type: String,
    pub num_hidden_layers: u32,
    pub hidden_size: u32,
    pub num_attention_heads: u32,
    pub intermediate_size: u32,
    pub patch_size: u32,
    pub rope_theta: f64,
    pub downsample_ratio: u32,
    pub max_image_tokens: u32,
    pub min_pixels: u64,
    /// `null` in the release: no aspect-ratio cap.
    pub max_wh_ratio: Option<f64>,
}

/// One Engram layer's table: the rows its hash layout addresses and the bucket primes that lay them out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramTable {
    /// The backbone layer whose input the table writes into.
    pub layer: u32,
    /// Table rows: the sum of [`Self::primes`].
    pub rows: u64,
    /// Bucket sizes, `[n-gram order 2..=max][head]`; each (order, head) owns a disjoint row range of this size.
    pub primes: Vec<Vec<u64>>,
}

/// The ViT's validated geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionGeometry {
    pub layers: u32,
    pub hidden: u32,
    pub heads: u32,
    pub inter: u32,
    pub patch: u32,
    /// The aligner merges `ratio x ratio` patches into one decoder token.
    pub ratio: u32,
}

/// The validated configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Deepseek41Config {
    /// The file as published.
    pub raw: CheckpointConfig,
    pub vocab: u32,
    pub dim: u32,
    /// Backbone layers; the DSpark stages follow them with ids `n_layers..n_layers + n_mtp`.
    pub n_layers: u32,
    pub n_mtp: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub q_lora: u32,
    pub o_lora: u32,
    pub o_groups: u32,
    pub moe_inter: u32,
    pub experts: u32,
    pub top_k: u32,
    pub mtp_experts: u32,
    pub mtp_top_k: u32,
    /// Residual copies (`hc_mult`).
    pub hc: u32,
    pub window: u32,
    /// One entry per backbone layer and DSpark stage: 0 is window-only, `r > 0` also attends over the history
    /// compressed `r` to 1.
    pub compress_ratios: Vec<u32>,
    pub kv_sources: Vec<u32>,
    pub index_sources: Vec<u32>,
    pub candidate_source: u32,
    pub index_heads: u32,
    pub index_head_dim: u32,
    pub index_topk: u32,
    pub engram: Vec<EngramTable>,
    pub engram_heads: u32,
    pub engram_head_dim: u32,
    pub engram_max_ngram: u32,
    pub dspark_targets: Vec<u32>,
    pub markov_rank: u32,
    pub vision: VisionGeometry,
    /// Rows and columns of one fp8 scale tile (`weight_block_size`).
    pub weight_block: u32,
    /// Elements along a row sharing one scale of an fp4 expert weight or an Engram table row.
    pub micro_block: u32,
}

/// The HF class and `model_type`s of the release.
pub const ARCHITECTURE: &str = "DeepseekV41ForCausalLM";
pub const MODEL_TYPE: &str = "deepseek_v41";
pub const TEXT_MODEL_TYPE: &str = "deepseek_v41_text";
pub const VISION_MODEL_TYPE: &str = "deepseek_v41_vision";

/// Elements sharing one power-of-two scale in the microscaled tensors (fp4 experts, Engram table rows): the OCP MX
/// block, which `quantization_config` does not restate.
pub const MICRO_BLOCK: u32 = 32;

/// Upper bounds on counts and widths, far above the release and far below anything that would make the manifest or
/// the Engram prime search unbounded: a config is a downloaded file.
const MAX_LAYERS: u32 = 1024;
const MAX_STAGES: u32 = 64;
const MAX_EXPERTS: u32 = 1 << 16;
const MAX_WIDTH: u32 = 1 << 20;
const MAX_VOCAB: u32 = 1 << 24;
const MAX_HC: u32 = 64;
const MAX_ENGRAM_BUCKETS: u64 = 1 << 12;
const MAX_ENGRAM_VOCAB: u64 = 1 << 48;

fn positive(field: &str, v: u32, max: u32) -> Result<u32, ConfigError> {
    if v == 0 || v > max {
        return Err(ConfigError::invalid(field, format!("{v} is outside 1..={max}")));
    }
    Ok(v)
}

fn finite_positive(field: &str, v: f64) -> Result<f64, ConfigError> {
    if !(v.is_finite() && v > 0.0) {
        return Err(ConfigError::invalid(field, format!("{v} must be finite and positive")));
    }
    Ok(v)
}

fn expect_str(field: &str, got: &str, want: &str) -> Result<(), ConfigError> {
    if got != want {
        return Err(ConfigError::invalid(field, format!("{got:?} is not the published recipe ({want:?}); no reference defines that variant")));
    }
    Ok(())
}

fn expect_bool(field: &str, got: bool, want: bool) -> Result<(), ConfigError> {
    if got != want {
        return Err(ConfigError::invalid(field, format!("{got} is not the published recipe ({want}); no reference defines that variant")));
    }
    Ok(())
}

/// Layer ids that must be strictly increasing and below `bound`.
fn layer_ids(field: &str, ids: &[u32], bound: u32, what: &str) -> Result<(), ConfigError> {
    if ids.len() > MAX_LAYERS as usize {
        return Err(ConfigError::invalid(field, format!("{} entries exceed the {MAX_LAYERS}-layer bound", ids.len())));
    }
    for (i, &l) in ids.iter().enumerate() {
        if l >= bound {
            return Err(ConfigError::invalid(field, format!("layer {l} is not a {what} (0..{bound})")));
        }
        if i > 0 && ids[i - 1] >= l {
            return Err(ConfigError::invalid(field, format!("{:?} is not strictly increasing", ids)));
        }
    }
    Ok(())
}

fn token(field: &str, id: u32, vocab: u32) -> Result<(), ConfigError> {
    if id >= vocab {
        return Err(ConfigError::invalid(field, format!("token {id} is outside the {vocab}-token vocabulary")));
    }
    Ok(())
}

/// `a * b mod m` without overflow.
fn mul_mod(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % m as u128) as u64
}

fn pow_mod(mut b: u64, mut e: u64, m: u64) -> u64 {
    let mut r = 1 % m;
    b %= m;
    while e > 0 {
        if e & 1 == 1 {
            r = mul_mod(r, b, m);
        }
        b = mul_mod(b, b, m);
        e >>= 1;
    }
    r
}

/// Deterministic Miller-Rabin over every `u64` (the first twelve primes as witnesses suffice below 3.3e24).
fn is_prime(n: u64) -> bool {
    const WITNESSES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if n < 2 {
        return false;
    }
    for p in WITNESSES {
        if n.is_multiple_of(p) {
            return n == p;
        }
    }
    let (mut d, mut s) = (n - 1, 0);
    while d.is_multiple_of(2) {
        d /= 2;
        s += 1;
    }
    'witness: for a in WITNESSES {
        let mut x = pow_mod(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mul_mod(x, x, n);
            if x == n - 1 {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

/// The Engram bucket primes of every table, as the reference's layout draws them: for each layer, each n-gram order
/// and each head in turn, the smallest prime above `vocab - 1` that no earlier (layer, order, head) took.
fn engram_primes(layers: usize, orders: usize, heads: usize, vocab: u64) -> Vec<Vec<Vec<u64>>> {
    let mut taken = std::collections::HashSet::new();
    (0..layers)
        .map(|_| {
            (0..orders)
                .map(|_| {
                    let mut current = vocab - 1;
                    (0..heads)
                        .map(|_| {
                            current += 1;
                            while !is_prime(current) || taken.contains(&current) {
                                current += 1;
                            }
                            taken.insert(current);
                            current
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

impl Deepseek41Config {
    /// Parse and validate a `config.json`.
    pub fn from_json(text: &str) -> Result<Deepseek41Config, ConfigError> {
        let raw: CheckpointConfig = serde_json::from_str(text).map_err(|e| ConfigError::Parse(e.to_string()))?;
        Deepseek41Config::from_checkpoint(raw)
    }

    /// Read and validate `<dir>/config.json`.
    pub fn from_dir(dir: &std::path::Path) -> Result<Deepseek41Config, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Deepseek41Config::from_json(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Validate a parsed `config.json`.
    pub fn from_checkpoint(raw: CheckpointConfig) -> Result<Deepseek41Config, ConfigError> {
        if raw.architectures.as_slice() != [ARCHITECTURE] {
            return Err(ConfigError::invalid("architectures", format!("{:?}, a DeepSeek V4.1 release declares [{ARCHITECTURE:?}]", raw.architectures)));
        }
        expect_str("model_type", &raw.model_type, MODEL_TYPE)?;
        let t = &raw.text_config;
        let v = &raw.vision_config;
        let q = &raw.quantization_config;
        expect_str("text_config.model_type", &t.model_type, TEXT_MODEL_TYPE)?;
        expect_str("vision_config.model_type", &v.model_type, VISION_MODEL_TYPE)?;

        // Storage: fp8 weights in square tiles with UE8M0 scales, fp4 experts.
        expect_str("quantization_config.quant_method", &q.quant_method, "fp8")?;
        expect_str("quantization_config.activation_scheme", &q.activation_scheme, "dynamic")?;
        expect_str("quantization_config.scale_fmt", &q.scale_fmt, "ue8m0")?;
        expect_str("quantization_config.expert_dtype", &q.expert_dtype, "fp4")?;
        let weight_block = match q.weight_block_size.as_slice() {
            [r, c] if r == c => positive("quantization_config.weight_block_size", *r, 1 << 12)?,
            other => return Err(ConfigError::invalid("quantization_config.weight_block_size", format!("{other:?} is not a square [rows, cols] tile"))),
        };

        // Switches the recipe fixes.
        expect_str("text_config.hidden_act", &t.hidden_act, "silu")?;
        expect_str("text_config.scoring_func", &t.scoring_func, "sqrtsoftplus")?;
        expect_str("text_config.topk_method", &t.topk_method, "noaux_tc")?;
        expect_str("text_config.rope_scaling.rope_type", &t.rope_scaling.rope_type, "yarn")?;
        expect_bool("text_config.norm_topk_prob", t.norm_topk_prob, true)?;
        expect_bool("text_config.attention_bias", t.attention_bias, false)?;
        expect_bool("text_config.tie_word_embeddings", t.tie_word_embeddings, false)?;
        if t.attention_dropout != 0.0 {
            return Err(ConfigError::invalid("text_config.attention_dropout", format!("{}: the reference has no dropout", t.attention_dropout)));
        }
        if t.num_key_value_heads != 1 {
            return Err(ConfigError::invalid("text_config.num_key_value_heads", format!("{}: one latent is both key and value of every head", t.num_key_value_heads)));
        }
        if t.n_shared_experts != 1 {
            return Err(ConfigError::invalid("text_config.n_shared_experts", format!("{}: the recipe has exactly one shared expert", t.n_shared_experts)));
        }

        // Widths and counts.
        let vocab = positive("text_config.vocab_size", t.vocab_size, MAX_VOCAB)?;
        let dim = positive("text_config.hidden_size", t.hidden_size, MAX_WIDTH)?;
        let n_layers = positive("text_config.num_hidden_layers", t.num_hidden_layers, MAX_LAYERS)?;
        let n_mtp = positive("text_config.num_nextn_predict_layers", t.num_nextn_predict_layers, MAX_STAGES)?;
        let heads = positive("text_config.num_attention_heads", t.num_attention_heads, MAX_WIDTH)?;
        let head_dim = positive("text_config.head_dim", t.head_dim, MAX_WIDTH)?;
        let rope_dim = positive("text_config.qk_rope_head_dim", t.qk_rope_head_dim, head_dim)?;
        if !rope_dim.is_multiple_of(2) {
            return Err(ConfigError::invalid("text_config.qk_rope_head_dim", format!("{rope_dim} is odd; RoPE rotates pairs")));
        }
        let q_lora = positive("text_config.q_lora_rank", t.q_lora_rank, MAX_WIDTH)?;
        let o_lora = positive("text_config.o_lora_rank", t.o_lora_rank, MAX_WIDTH)?;
        let o_groups = positive("text_config.o_groups", t.o_groups, heads)?;
        if !heads.is_multiple_of(o_groups) {
            return Err(ConfigError::invalid("text_config.o_groups", format!("{o_groups} does not divide the {heads} heads")));
        }
        let moe_inter = positive("text_config.moe_intermediate_size", t.moe_intermediate_size, MAX_WIDTH)?;
        let experts = positive("text_config.n_routed_experts", t.n_routed_experts, MAX_EXPERTS)?;
        let top_k = positive("text_config.num_experts_per_tok", t.num_experts_per_tok, experts)?;
        let mtp_experts = positive("text_config.dspark_n_routed_experts", t.dspark_n_routed_experts, MAX_EXPERTS)?;
        let mtp_top_k = positive("text_config.dspark_num_experts_per_tok", t.dspark_num_experts_per_tok, mtp_experts)?;
        let hc = positive("text_config.hc_mult", t.hc_mult, MAX_HC)?;
        positive("text_config.hc_sinkhorn_iters", t.hc_sinkhorn_iters, 1 << 10)?;
        let window = positive("text_config.sliding_window", t.sliding_window, MAX_WIDTH)?;
        let index_heads = positive("text_config.index_n_heads", t.index_n_heads, MAX_WIDTH)?;
        let index_head_dim = positive("text_config.index_head_dim", t.index_head_dim, MAX_WIDTH)?;
        if index_head_dim < rope_dim {
            return Err(ConfigError::invalid("text_config.index_head_dim", format!("{index_head_dim} is narrower than the {rope_dim} rotated dims")));
        }
        let index_topk = positive("text_config.index_topk", t.index_topk, u32::MAX)?;
        positive("text_config.candidate_topk_blocks", t.candidate_topk_blocks, u32::MAX)?;
        positive("text_config.candidate_block_size", t.candidate_block_size, u32::MAX)?;
        positive("text_config.dspark_block_size", t.dspark_block_size, 1 << 10)?;
        let markov_rank = positive("text_config.dspark_markov_rank", t.dspark_markov_rank, MAX_WIDTH)?;
        for (field, x) in [
            ("text_config.swiglu_limit", t.swiglu_limit),
            ("text_config.rms_norm_eps", t.rms_norm_eps),
            ("text_config.rope_theta", t.rope_theta),
            ("text_config.compress_rope_theta", t.compress_rope_theta),
            ("text_config.routed_scaling_factor", t.routed_scaling_factor),
            ("text_config.hc_eps", t.hc_eps),
            ("text_config.rope_scaling.factor", t.rope_scaling.factor),
            ("text_config.rope_scaling.beta_fast", t.rope_scaling.beta_fast),
            ("text_config.rope_scaling.beta_slow", t.rope_scaling.beta_slow),
            ("vision_config.rope_theta", v.rope_theta),
        ] {
            finite_positive(field, x)?;
        }
        // `original_max_position_embeddings` is only YaRN's correction length: the reference applies YaRN on every
        // compressed layer whatever the context (`model.py` `precompute_freqs_cis`), so it may exceed
        // `max_position_embeddings` (the tiny reference configuration: 65536 over 64).
        if t.max_position_embeddings == 0 || t.rope_scaling.original_max_position_embeddings == 0 {
            return Err(ConfigError::invalid(
                "text_config.rope_scaling.original_max_position_embeddings",
                format!("{} and max_position_embeddings {} must be positive", t.rope_scaling.original_max_position_embeddings, t.max_position_embeddings),
            ));
        }

        // Token ids.
        for (field, id) in [
            ("bos_token_id", raw.bos_token_id),
            ("eos_token_id", raw.eos_token_id),
            ("pad_token_id", raw.pad_token_id),
            ("image_token_id", raw.image_token_id),
            ("text_config.engram_pad_token_id", t.engram_pad_token_id),
            ("text_config.dspark_noise_token_id", t.dspark_noise_token_id),
        ] {
            token(field, id, vocab)?;
        }
        positive("text_config.engram_compressed_vocab_size", t.engram_compressed_vocab_size, vocab)?;

        // Layer roles of the compressed attention.
        let total = n_layers + n_mtp;
        if t.compress_ratios.len() != total as usize {
            return Err(ConfigError::invalid(
                "text_config.compress_ratios",
                format!("{} entries, but num_hidden_layers + num_nextn_predict_layers = {n_layers} + {n_mtp} = {total}", t.compress_ratios.len()),
            ));
        }
        for (l, &r) in t.compress_ratios.iter().enumerate() {
            if l as u32 >= n_layers && r != 0 {
                return Err(ConfigError::invalid("text_config.compress_ratios", format!("entry {l} (DSpark stage {}): {r}, but a DSpark stage attends over its window only", l as u32 - n_layers)));
            }
        }
        let ratio = |l: u32| t.compress_ratios[l as usize];
        layer_ids("text_config.kv_source_layer_ids", &t.kv_source_layer_ids, n_layers, "backbone layer")?;
        layer_ids("text_config.index_source_layer_ids", &t.index_source_layer_ids, n_layers, "backbone layer")?;
        for (field, ids) in [("text_config.kv_source_layer_ids", &t.kv_source_layer_ids), ("text_config.index_source_layer_ids", &t.index_source_layer_ids)] {
            if let Some(&l) = ids.iter().find(|&&l| ratio(l) == 0) {
                return Err(ConfigError::invalid(field, format!("layer {l} has compress ratio 0 and compresses nothing")));
            }
        }
        if let Some(&l) = t.kv_source_layer_ids.iter().find(|l| !t.index_source_layer_ids.contains(l)) {
            return Err(ConfigError::invalid("text_config.index_source_layer_ids", format!("KV source layer {l} is missing: the indexer of a KV source owns its index keys")));
        }
        for l in 0..n_layers {
            if ratio(l) == 0 {
                continue;
            }
            for (field, ids, what) in [
                ("text_config.kv_source_layer_ids", &t.kv_source_layer_ids, "compressed KV"),
                ("text_config.index_source_layer_ids", &t.index_source_layer_ids, "top-k selection"),
            ] {
                match ids.iter().rev().find(|&&s| s <= l) {
                    None => return Err(ConfigError::invalid(field, format!("layer {l} compresses (ratio {}) but no source at or before it provides its {what}", ratio(l)))),
                    Some(&s) if ratio(s) != ratio(l) => {
                        return Err(ConfigError::invalid(field, format!("layer {l} (ratio {}) would read the {what} of layer {s}, which compresses with ratio {}", ratio(l), ratio(s))));
                    }
                    Some(_) => {}
                }
            }
        }
        let candidate_source = t.candidate_source_layer_id;
        if !t.index_source_layer_ids.contains(&candidate_source) {
            return Err(ConfigError::invalid("text_config.candidate_source_layer_id", format!("layer {candidate_source} is not an index source")));
        }

        // Engram tables.
        layer_ids("text_config.engram_layer_ids", &t.engram_layer_ids, n_layers, "backbone layer")?;
        if t.engram_num_embeddings.len() != t.engram_layer_ids.len() {
            return Err(ConfigError::invalid(
                "text_config.engram_num_embeddings",
                format!("{} entries, but engram_layer_ids names {} layers", t.engram_num_embeddings.len(), t.engram_layer_ids.len()),
            ));
        }
        let engram_heads = positive("text_config.engram_n_heads", t.engram_n_heads, MAX_WIDTH)?;
        let engram_head_dim = positive("text_config.engram_head_dim", t.engram_head_dim, MAX_WIDTH)?;
        let engram_max_ngram = positive("text_config.engram_max_ngram_size", t.engram_max_ngram_size, MAX_WIDTH)?;
        if engram_max_ngram < 2 {
            return Err(ConfigError::invalid("text_config.engram_max_ngram_size", format!("{engram_max_ngram}: the tables hash n-grams of order 2 and up")));
        }
        let buckets = t.engram_layer_ids.len() as u64 * (engram_max_ngram as u64 - 1) * engram_heads as u64;
        if buckets > MAX_ENGRAM_BUCKETS {
            return Err(ConfigError::invalid("text_config.engram_n_heads", format!("{buckets} hash buckets exceed the {MAX_ENGRAM_BUCKETS} bound")));
        }
        if t.engram_vocab_size < 2 || t.engram_vocab_size > MAX_ENGRAM_VOCAB {
            return Err(ConfigError::invalid("text_config.engram_vocab_size", format!("{} is outside 2..={MAX_ENGRAM_VOCAB}", t.engram_vocab_size)));
        }
        let primes = engram_primes(t.engram_layer_ids.len(), engram_max_ngram as usize - 1, engram_heads as usize, t.engram_vocab_size);
        let mut engram = Vec::with_capacity(primes.len());
        for ((&layer, &rows), primes) in t.engram_layer_ids.iter().zip(&t.engram_num_embeddings).zip(primes) {
            let addressed: u64 = primes.iter().flatten().sum();
            if rows != addressed {
                return Err(ConfigError::invalid(
                    "text_config.engram_num_embeddings",
                    format!("layer {layer}: {rows} rows, but its hash layout addresses {addressed} (the sum of its {} bucket primes)", primes.iter().map(Vec::len).sum::<usize>()),
                ));
            }
            engram.push(EngramTable { layer, rows, primes });
        }

        // DSpark.
        if t.dspark_target_layer_ids.is_empty() {
            return Err(ConfigError::invalid("text_config.dspark_target_layer_ids", "the DSpark head reads at least one backbone layer"));
        }
        layer_ids("text_config.dspark_target_layer_ids", &t.dspark_target_layer_ids, n_layers, "backbone layer")?;

        // Vision.
        let vision = VisionGeometry {
            layers: positive("vision_config.num_hidden_layers", v.num_hidden_layers, MAX_LAYERS)?,
            hidden: positive("vision_config.hidden_size", v.hidden_size, MAX_WIDTH)?,
            heads: positive("vision_config.num_attention_heads", v.num_attention_heads, MAX_WIDTH)?,
            inter: positive("vision_config.intermediate_size", v.intermediate_size, MAX_WIDTH)?,
            patch: positive("vision_config.patch_size", v.patch_size, 1 << 10)?,
            ratio: positive("vision_config.downsample_ratio", v.downsample_ratio, 1 << 6)?,
        };
        if !vision.hidden.is_multiple_of(vision.heads) {
            return Err(ConfigError::invalid("vision_config.num_attention_heads", format!("{} does not divide hidden_size {}", vision.heads, vision.hidden)));
        }
        positive("vision_config.max_image_tokens", v.max_image_tokens, u32::MAX)?;
        if v.min_pixels == 0 {
            return Err(ConfigError::invalid("vision_config.min_pixels", "must be positive"));
        }
        if let Some(r) = v.max_wh_ratio {
            finite_positive("vision_config.max_wh_ratio", r)?;
        }

        Ok(Deepseek41Config {
            vocab,
            dim,
            n_layers,
            n_mtp,
            heads,
            head_dim,
            rope_dim,
            q_lora,
            o_lora,
            o_groups,
            moe_inter,
            experts,
            top_k,
            mtp_experts,
            mtp_top_k,
            hc,
            window,
            compress_ratios: t.compress_ratios.clone(),
            kv_sources: t.kv_source_layer_ids.clone(),
            index_sources: t.index_source_layer_ids.clone(),
            candidate_source,
            index_heads,
            index_head_dim,
            index_topk,
            engram,
            engram_heads,
            engram_head_dim,
            engram_max_ngram,
            dspark_targets: t.dspark_target_layer_ids.clone(),
            markov_rank,
            vision,
            weight_block,
            micro_block: MICRO_BLOCK,
            raw,
        })
    }

    /// Compression ratio of backbone layer or DSpark stage `layer` (stages are numbered after the backbone).
    pub fn compress_ratio(&self, layer: u32) -> u32 {
        self.compress_ratios[layer as usize]
    }

    /// Whether backbone layer `layer` compresses its own KV (and owns a compressor).
    pub fn is_kv_source(&self, layer: u32) -> bool {
        self.kv_sources.contains(&layer)
    }

    /// Whether backbone layer `layer` runs its own indexer.
    pub fn is_index_source(&self, layer: u32) -> bool {
        self.index_sources.contains(&layer)
    }

    /// Whether `layer`'s indexer derives the index keys (`wk`, `k_norm`) from its own compressed latents.
    pub fn owns_index_keys(&self, layer: u32) -> bool {
        self.is_index_source(layer) && self.is_kv_source(layer)
    }

    /// The Engram table writing into backbone layer `layer`, if any.
    pub fn engram_table(&self, layer: u32) -> Option<&EngramTable> {
        self.engram.iter().find(|e| e.layer == layer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prime_test_agrees_with_trial_division_and_holds_at_the_u64_edge() {
        let trial = |n: u64| n >= 2 && (2..).take_while(|d| d * d <= n).all(|d| !n.is_multiple_of(d));
        for n in 0..20_000u64 {
            assert_eq!(is_prime(n), trial(n), "{n}");
        }
        // Strong pseudoprimes to small bases, and the largest prime below 2^64.
        for n in [3_215_031_751u64, 2_152_302_898_747, 3_474_749_660_383, 341_550_071_728_321] {
            assert!(!is_prime(n), "{n}");
        }
        assert!(is_prime(18_446_744_073_709_551_557));
        assert!(!is_prime(u64::MAX));
    }

    #[test]
    fn engram_primes_are_consecutive_and_never_reused() {
        // Two layers, two orders, two heads above 10: each (layer, order) restarts its search at 10 but skips taken
        // primes, so the eight primes above 10 are handed out in order.
        let p = engram_primes(2, 2, 2, 11);
        assert_eq!(p, vec![vec![vec![11, 13], vec![17, 19]], vec![vec![23, 29], vec![31, 37]]]);
    }
}
