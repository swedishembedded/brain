// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for loading untrusted model configurations safely for its clients.
// If your team needs expertise in model porting and inference engineering then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The typed `config.json` of a Qwen4-35B-A3B release (`model_type` `qwen4_moe`, with a `text_config` and an optional
//! `vision_config`).
//!
//! [`Qwen4Config::from_json_checked`] parses the file and validates it for internal consistency before any tensor is
//! planned: the layer plan has one known type per layer, the router picks no more experts than exist, the rotary
//! sections fill the rotary width, and the PLE layers are inside the stack. The config counts PLE layers from one;
//! [`PleConfig::layers`] holds them zero-indexed, like every other layer index here.

use std::fmt;

use serde::Deserialize;

/// Why a configuration was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// The JSON is malformed, lacks a key, or holds a mistyped or unknown value.
    Parse(String),
    /// The JSON parses but a field violates an invariant.
    Invalid { field: &'static str, reason: String },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Parse(m) => write!(f, "qwen4exp config: {m}"),
            ConfigError::Invalid { field, reason } => write!(f, "qwen4exp config: field `{field}`: {reason}"),
        }
    }
}

impl std::error::Error for ConfigError {}

fn invalid<T>(field: &'static str, reason: impl Into<String>) -> Result<T, ConfigError> {
    Err(ConfigError::Invalid { field, reason: reason.into() })
}

/// The `model_type` of the top-level file. Transformers' `qwen4_exp` is a different model.
const MODEL_TYPE: &str = "qwen4_moe";

/// The token mixer of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum LayerType {
    /// Gated DeltaNet.
    #[serde(rename = "linear_attention")]
    LinearAttention,
    /// Qwen Sparse Attention (gated grouped-query attention with a lightning indexer).
    #[serde(rename = "full_attention")]
    FullAttention,
}

/// The gate applied to the attention output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum OutputGateType {
    #[serde(rename = "sigmoid")]
    Sigmoid,
}

/// Rotary embedding: base, which rotary dimensions each position axis owns, and whether they interleave.
#[derive(Debug, Clone, PartialEq)]
pub struct RopeConfig {
    pub theta: f64,
    pub mrope_section: [usize; 3],
    pub mrope_interleaved: bool,
}

/// Gated DeltaNet geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnConfig {
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub conv_kernel_dim: usize,
}

/// Routed experts plus the one gated shared expert every layer carries.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
}

/// The gated residual streams: `count` parallel streams, gated through a low-rank map of width `lowrank`.
#[derive(Debug, Clone, PartialEq)]
pub struct HcConfig {
    pub count: usize,
    pub lowrank: usize,
}

/// The lightning indexer that selects the compressed groups a QSA layer attends to.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexerConfig {
    pub budget: usize,
    pub compress_ratio: usize,
    pub head_dim: usize,
    pub kv_heads: usize,
    pub n_heads: usize,
}

/// Per-layer embeddings: hashed N-gram tables plus a depthwise convolution branch.
#[derive(Debug, Clone, PartialEq)]
pub struct PleConfig {
    /// Zero-indexed layers that carry the tables.
    pub layers: Vec<usize>,
    pub embed_dim: usize,
    pub conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub split_ngram_parts: usize,
}

/// The multi-token-prediction block.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpConfig {
    pub hybrid: bool,
    pub layer_types: Vec<LayerType>,
    pub num_hidden_layers: usize,
    pub rope_theta: f64,
    pub use_dedicated_embeddings: bool,
}

/// The language model.
#[derive(Debug, Clone, PartialEq)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerType>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f64,
    pub rope: RopeConfig,
    pub gdn: GdnConfig,
    pub moe: MoeConfig,
    pub hc: HcConfig,
    pub indexer: IndexerConfig,
    pub ple: PleConfig,
    pub mtp: MtpConfig,
    pub output_gate_type: OutputGateType,
    pub vocab_size: usize,
    /// The end-of-sequence id (the first of a list): the padding of an N-gram look-back and the token after which a
    /// look-back never reaches.
    pub eos_token_id: usize,
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
}

impl TextConfig {
    /// The layers whose token mixer is `kind`, in order.
    pub fn layer_indices(&self, kind: LayerType) -> impl Iterator<Item = usize> + '_ {
        self.layer_types.iter().enumerate().filter(move |(_, t)| **t == kind).map(|(i, _)| i)
    }

    /// Width of the rotated part of a query/key head.
    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f64 * self.partial_rotary_factor) as usize
    }
}

/// The vision tower.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub num_position_embeddings: usize,
    pub out_hidden_size: usize,
    pub deepstack_visual_indexes: Vec<usize>,
}

/// A validated release configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Config {
    pub text: TextConfig,
    pub vision: Option<VisionConfig>,
    /// The id of the image placeholder token. The PLE hash stands it in for the positions an image occupies, since an
    /// image is decoded as an embeddings-only batch with no ids to hash.
    pub image_token_id: Option<usize>,
    /// The placeholder of a video frame group's rows and the markers around each run of placeholders.
    pub video_token_id: Option<usize>,
    pub vision_start_token_id: Option<usize>,
    pub vision_end_token_id: Option<usize>,
}

// The file as published, for serde. Unknown keys are ignored: the release carries many switches that do not change
// the math (dropout, cache flags, token ids the tokenizer owns).

#[derive(Deserialize)]
struct RawFile {
    model_type: String,
    text_config: RawText,
    vision_config: Option<VisionConfig>,
    image_token_id: Option<usize>,
    video_token_id: Option<usize>,
    vision_start_token_id: Option<usize>,
    vision_end_token_id: Option<usize>,
}

#[derive(Deserialize)]
struct RawRope {
    mrope_interleaved: bool,
    mrope_section: Vec<usize>,
    rope_theta: f64,
}

#[derive(Deserialize)]
struct RawMtp {
    hybrid: bool,
    layer_types: Vec<LayerType>,
    num_hidden_layers: usize,
    rope_theta: f64,
}

#[derive(Deserialize)]
struct RawText {
    hidden_size: usize,
    num_hidden_layers: usize,
    layer_types: Vec<LayerType>,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    partial_rotary_factor: f64,
    rope_parameters: RawRope,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    hc_count: usize,
    hc_lowrank: usize,
    indexer_budget: usize,
    indexer_compress_ratio: usize,
    indexer_head_dim: usize,
    indexer_kv_heads: usize,
    indexer_n_heads: usize,
    ple_layer_ids: Vec<usize>,
    ple_embed_dim: usize,
    ple_conv_kernel_size: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_vocab_size_base: usize,
    make_ngram_vocab_size_divisible_by: usize,
    split_ngram_parts: usize,
    mtp: RawMtp,
    mtp_use_dedicated_embeddings: bool,
    output_gate_type: OutputGateType,
    vocab_size: usize,
    eos_token_id: EosTokenId,
    rms_norm_eps: f64,
    max_position_embeddings: usize,
    tie_word_embeddings: bool,
}

/// `eos_token_id` is one id or a list of them in a release's `config.json`; the first is the one the model pads with.
#[derive(Deserialize)]
#[serde(untagged)]
enum EosTokenId {
    One(usize),
    Many(Vec<usize>),
}

fn is_positive_finite(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

fn positive(field: &'static str, value: usize) -> Result<usize, ConfigError> {
    if value == 0 {
        return invalid(field, "must be positive");
    }
    Ok(value)
}

impl RawText {
    fn validate(self) -> Result<TextConfig, ConfigError> {
        let layers = positive("num_hidden_layers", self.num_hidden_layers)?;
        if self.layer_types.len() != layers {
            return invalid("layer_types", format!("{} entries for {layers} layers", self.layer_types.len()));
        }
        if self.mtp.layer_types.len() != self.mtp.num_hidden_layers {
            return invalid(
                "mtp.layer_types",
                format!("{} entries for {} layers", self.mtp.layer_types.len(), self.mtp.num_hidden_layers),
            );
        }
        let heads = positive("num_attention_heads", self.num_attention_heads)?;
        let kv_heads = positive("num_key_value_heads", self.num_key_value_heads)?;
        if heads % kv_heads != 0 {
            return invalid("num_key_value_heads", format!("{kv_heads} does not divide {heads} attention heads"));
        }
        let head_dim = positive("head_dim", self.head_dim)?;
        if !is_positive_finite(self.partial_rotary_factor) || self.partial_rotary_factor > 1.0 {
            return invalid("partial_rotary_factor", "must be in (0, 1]");
        }
        let rotary_dim = (head_dim as f64 * self.partial_rotary_factor) as usize;
        let section: [usize; 3] = self
            .rope_parameters
            .mrope_section
            .as_slice()
            .try_into()
            .or_else(|_| invalid("mrope_section", "must have three entries (time, height, width)"))?;
        if section.iter().sum::<usize>() * 2 != rotary_dim {
            return invalid("mrope_section", format!("sections {section:?} do not fill the rotary width {rotary_dim}"));
        }
        if !is_positive_finite(self.rope_parameters.rope_theta) {
            return invalid("rope_theta", "must be positive");
        }

        let key_heads = positive("linear_num_key_heads", self.linear_num_key_heads)?;
        let value_heads = positive("linear_num_value_heads", self.linear_num_value_heads)?;
        if value_heads % key_heads != 0 {
            return invalid("linear_num_value_heads", format!("{value_heads} is not a multiple of {key_heads} key heads"));
        }
        positive("linear_key_head_dim", self.linear_key_head_dim)?;
        positive("linear_value_head_dim", self.linear_value_head_dim)?;
        positive("linear_conv_kernel_dim", self.linear_conv_kernel_dim)?;

        let experts = positive("num_experts", self.num_experts)?;
        let per_tok = positive("num_experts_per_tok", self.num_experts_per_tok)?;
        if per_tok > experts {
            return invalid("num_experts_per_tok", format!("{per_tok} experts per token of {experts}"));
        }
        positive("moe_intermediate_size", self.moe_intermediate_size)?;
        positive("shared_expert_intermediate_size", self.shared_expert_intermediate_size)?;

        positive("hc_count", self.hc_count)?;
        positive("hc_lowrank", self.hc_lowrank)?;
        positive("indexer_budget", self.indexer_budget)?;
        positive("indexer_compress_ratio", self.indexer_compress_ratio)?;
        positive("indexer_head_dim", self.indexer_head_dim)?;
        positive("indexer_kv_heads", self.indexer_kv_heads)?;
        positive("indexer_n_heads", self.indexer_n_heads)?;

        for (field, value) in [
            ("ple_embed_dim", self.ple_embed_dim),
            ("ple_conv_kernel_size", self.ple_conv_kernel_size),
            ("ngram_size", self.ngram_size),
            ("heads_per_ngram", self.heads_per_ngram),
            ("ngram_vocab_size_base", self.ngram_vocab_size_base),
            ("make_ngram_vocab_size_divisible_by", self.make_ngram_vocab_size_divisible_by),
            ("split_ngram_parts", self.split_ngram_parts),
        ] {
            positive(field, value)?;
        }
        let ple_layers = self
            .ple_layer_ids
            .iter()
            .map(|&id| {
                if (1..=layers).contains(&id) {
                    Ok(id - 1)
                } else {
                    invalid("ple_layer_ids", format!("layer {id} is outside 1..={layers} (the config counts from one)"))
                }
            })
            .collect::<Result<Vec<_>, _>>()?;

        positive("hidden_size", self.hidden_size)?;
        positive("vocab_size", self.vocab_size)?;
        positive("max_position_embeddings", self.max_position_embeddings)?;
        if !is_positive_finite(self.rms_norm_eps) {
            return invalid("rms_norm_eps", "must be positive");
        }

        let eos_token_id = match self.eos_token_id {
            EosTokenId::One(id) => id,
            EosTokenId::Many(ids) => match ids.first() {
                Some(&id) => id,
                None => return invalid("eos_token_id", "an empty list"),
            },
        };
        Ok(TextConfig {
            hidden_size: self.hidden_size,
            num_hidden_layers: layers,
            layer_types: self.layer_types,
            num_attention_heads: heads,
            num_key_value_heads: kv_heads,
            head_dim,
            partial_rotary_factor: self.partial_rotary_factor,
            rope: RopeConfig {
                theta: self.rope_parameters.rope_theta,
                mrope_section: section,
                mrope_interleaved: self.rope_parameters.mrope_interleaved,
            },
            gdn: GdnConfig {
                num_key_heads: key_heads,
                num_value_heads: value_heads,
                key_head_dim: self.linear_key_head_dim,
                value_head_dim: self.linear_value_head_dim,
                conv_kernel_dim: self.linear_conv_kernel_dim,
            },
            moe: MoeConfig {
                num_experts: experts,
                num_experts_per_tok: per_tok,
                moe_intermediate_size: self.moe_intermediate_size,
                shared_expert_intermediate_size: self.shared_expert_intermediate_size,
            },
            hc: HcConfig { count: self.hc_count, lowrank: self.hc_lowrank },
            indexer: IndexerConfig {
                budget: self.indexer_budget,
                compress_ratio: self.indexer_compress_ratio,
                head_dim: self.indexer_head_dim,
                kv_heads: self.indexer_kv_heads,
                n_heads: self.indexer_n_heads,
            },
            ple: PleConfig {
                layers: ple_layers,
                embed_dim: self.ple_embed_dim,
                conv_kernel_size: self.ple_conv_kernel_size,
                ngram_size: self.ngram_size,
                heads_per_ngram: self.heads_per_ngram,
                ngram_vocab_size_base: self.ngram_vocab_size_base,
                make_ngram_vocab_size_divisible_by: self.make_ngram_vocab_size_divisible_by,
                split_ngram_parts: self.split_ngram_parts,
            },
            mtp: MtpConfig {
                hybrid: self.mtp.hybrid,
                layer_types: self.mtp.layer_types,
                num_hidden_layers: self.mtp.num_hidden_layers,
                rope_theta: self.mtp.rope_theta,
                use_dedicated_embeddings: self.mtp_use_dedicated_embeddings,
            },
            output_gate_type: self.output_gate_type,
            vocab_size: self.vocab_size,
            eos_token_id,
            rms_norm_eps: self.rms_norm_eps,
            max_position_embeddings: self.max_position_embeddings,
            tie_word_embeddings: self.tie_word_embeddings,
        })
    }
}

impl Qwen4Config {
    /// Parses a release's `config.json` and refuses one that contradicts itself.
    pub fn from_json_checked(json: &str) -> Result<Qwen4Config, ConfigError> {
        let raw: RawFile = serde_json::from_str(json).map_err(|e| ConfigError::Parse(e.to_string()))?;
        if raw.model_type != MODEL_TYPE {
            return invalid("model_type", format!("`{}`, expected `{MODEL_TYPE}`", raw.model_type));
        }
        Ok(Qwen4Config {
            text: raw.text_config.validate()?,
            vision: raw.vision_config,
            image_token_id: raw.image_token_id,
            video_token_id: raw.video_token_id,
            vision_start_token_id: raw.vision_start_token_id,
            vision_end_token_id: raw.vision_end_token_id,
        })
    }
}
