// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for loading untrusted model metadata safely for its clients. If your team
// needs expertise in model porting and inference engineering then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The configuration a text-model GGUF's metadata describes.
//!
//! The keys are llama.cpp's `qwen4exp.*`. They cover everything the decoder's geometry needs; what the format has no
//! key for is fixed by the release and named in [`release`]. The result is assembled as the release's own
//! `config.json` and goes through [`Qwen4Config::from_json_checked`], so a GGUF is validated by exactly the code a
//! safetensors release is, and every derived value the file also stores (the PLE hash constants, the table shape,
//! tensor shapes) is cross-checked against the configuration rather than trusted.

use std::collections::BTreeMap;

use checkpoint::gguf::GgufValue;
use checkpoint::gguf::MmapGguf;
use gguf::KvScope;
use serde_json::{json, Value};

use super::{ArtifactKind, GgufError};
use crate::config::{LayerType, PleConfig, Qwen4Config};
use crate::ple;

/// What the release fixes that the GGUF format has no key for.
mod release {
    /// Shards the reference checkpoint splits the N-gram table into. The GGUF holds the table whole; this only has to
    /// divide its row count for the canonical manifest to be derivable.
    pub const SPLIT_NGRAM_PARTS: usize = 128;
    /// The row count of the table is padded to a multiple of this.
    pub const NGRAM_ROW_PADDING: usize = 512;
    /// The rotary sections interleave (llama.cpp rotates `qwen4exp` with `LLAMA_ROPE_TYPE_IMROPE`).
    pub const MROPE_INTERLEAVED: bool = true;
    /// The multi-token-prediction head is one hybrid full-attention block (its own file in a release).
    pub const MTP_LAYERS: usize = 1;
}

/// The id of the vocabulary entry spelled `text`, when the file carries a vocabulary that has one. The vision markers
/// have no key of their own: llama.cpp keeps only the image pad id, the rest are found by name in the tokenizer.
fn token_id(kv: &BTreeMap<String, GgufValue>, text: &str) -> Option<usize> {
    let Some(GgufValue::Array(tokens)) = kv.get("tokenizer.ggml.tokens") else { return None };
    tokens.iter().position(|t| matches!(t, GgufValue::String(s) if s == text))
}

fn metadata<T>(what: impl Into<String>) -> Result<T, GgufError> {
    Err(GgufError::Metadata(what.into()))
}

fn need<T>(value: Option<T>, key: &str) -> Result<T, GgufError> {
    value.ok_or_else(|| GgufError::Metadata(format!("missing or mistyped {}.{key}", crate::GGUF_ARCHITECTURE)))
}

/// `x` as the decimal the release's JSON spells: GGUF stores f32, and the shortest decimal that round-trips it
/// (`1e-6`, not `9.999999974752427e-07`) is the value the configuration was written with.
fn decimal(x: f32) -> f64 {
    x.to_string().parse().expect("a finite f32 prints as a decimal")
}

/// The token mixer of each layer: the recurrent flags when present, else every `interval`-th layer is attention.
fn layer_types(s: &KvScope, layers: usize) -> Result<Vec<LayerType>, GgufError> {
    let recurrent = match s.bool_array("attention.recurrent_layers") {
        Some(flags) => flags,
        None => {
            let interval = need(s.u32("full_attention_interval"), "full_attention_interval")? as usize;
            if interval == 0 {
                return metadata("full_attention_interval is zero");
            }
            (0..layers).map(|i| (i + 1) % interval != 0).collect()
        }
    };
    if recurrent.len() != layers {
        return metadata(format!("attention.recurrent_layers has {} entries for {layers} layers", recurrent.len()));
    }
    Ok(recurrent.into_iter().map(|r| if r { LayerType::LinearAttention } else { LayerType::FullAttention }).collect())
}

/// The QSA compression ratio: the one nonzero value of `attention.compress_ratios`, which must be nonzero exactly at
/// the attention layers.
fn compress_ratio(s: &KvScope, types: &[LayerType]) -> Result<usize, GgufError> {
    let ratios = need(s.u64_array("attention.compress_ratios"), "attention.compress_ratios")?;
    if ratios.len() != types.len() {
        return metadata(format!("attention.compress_ratios has {} entries for {} layers", ratios.len(), types.len()));
    }
    let mut ratio = 0;
    for (layer, (&r, ty)) in ratios.iter().zip(types).enumerate() {
        if (r != 0) != (*ty == LayerType::FullAttention) {
            return metadata(format!("attention.compress_ratios[{layer}] is {r} for a {ty:?} layer"));
        }
        if r != 0 && ratio != 0 && r != ratio {
            return metadata(format!("QSA layers must share one compress ratio, got {ratio} and {r}"));
        }
        ratio = r.max(ratio);
    }
    Ok(ratio as usize)
}

/// The PLE section of the configuration. The file stores the hash constants themselves; the configuration derives
/// them (`crate::ple`), so they are read back and must equal the derivation.
fn ple_fields(s: &KvScope, vocab: usize, layer_count: usize) -> Result<(Value, usize), GgufError> {
    let layers = need(s.u64_array("ple.layers"), "ple.layers")?;
    if layers.len() != 1 {
        return metadata(format!("ple.layers lists {}: the file holds one N-gram table, for exactly one layer", layers.len()));
    }
    if layers[0] as usize >= layer_count {
        return metadata(format!("ple.layers names layer {} of {layer_count}", layers[0]));
    }
    let ngram_size = need(s.u32("ple.ngram_size"), "ple.ngram_size")? as usize;
    let heads_per_ngram = need(s.u32("ple.heads_per_ngram"), "ple.heads_per_ngram")? as usize;
    let head_dim = need(s.u32("embedding_length_per_layer_input"), "embedding_length_per_layer_input")? as usize;
    let heads = ngram_size.saturating_sub(1) * heads_per_ngram;

    let stored = |key: &str| -> Result<Vec<i64>, GgufError> {
        Ok(need(s.u64_array(key), key)?.into_iter().map(|v| v as i64).collect())
    };
    let (multipliers, offsets, sizes) = (stored("ple.layer_multipliers")?, stored("ple.head_offsets")?, stored("ple.head_vocab_sizes")?);
    let first_head = *sizes.first().ok_or_else(|| GgufError::Metadata("ple.head_vocab_sizes is empty".into()))? as u64;

    // The base is not stored. The roundest one whose primes are the stored head sizes is the one the release was
    // written with (10 000 000 for the 10 000 019 of the first head); any other base with the same primes derives
    // the same buffers, which is all the model reads.
    let mut config = PleConfig {
        layers: vec![layers[0] as usize],
        embed_dim: head_dim * heads,
        conv_kernel_size: need(s.u32("ple.conv_kernel"), "ple.conv_kernel")? as usize,
        ngram_size,
        heads_per_ngram,
        ngram_vocab_size_base: 0,
        make_ngram_vocab_size_divisible_by: release::NGRAM_ROW_PADDING,
        split_ngram_parts: release::SPLIT_NGRAM_PARTS,
    };
    let derived_for = |base: u64, config: &mut PleConfig| {
        config.ngram_vocab_size_base = base as usize;
        ple::derive(config, vocab, 0, ple::RELEASE_HASH_SALT)
    };
    let base = (0..=first_head.checked_ilog10().unwrap_or(0))
        .rev()
        .map(|k| first_head - first_head % 10u64.pow(k))
        .find(|&base| derived_for(base, &mut config).head_vocab_sizes == sizes)
        .ok_or_else(|| GgufError::Metadata(format!("ple.head_vocab_sizes {sizes:?} are not the primes {ngram_size}-gram heads derive")))?;
    let derived = derived_for(base, &mut config);
    for (key, stored, derived) in [
        ("ple.layer_multipliers", multipliers, derived.layer_multipliers),
        ("ple.head_offsets", offsets, derived.head_offsets),
        ("ple.head_vocab_sizes", sizes, derived.head_vocab_sizes),
    ] {
        if stored != derived {
            return Err(GgufError::BufferMismatch { key: format!("{}.{key}", crate::GGUF_ARCHITECTURE), stored, derived });
        }
    }
    let fields = json!({
        "ple_layer_ids": [layers[0] + 1],
        "ple_embed_dim": config.embed_dim,
        "ple_conv_kernel_size": config.conv_kernel_size,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "ngram_vocab_size_base": base,
        "make_ngram_vocab_size_divisible_by": config.make_ngram_vocab_size_divisible_by,
        "split_ngram_parts": config.split_ngram_parts,
    });
    Ok((fields, head_dim))
}

/// The configuration the metadata `kv` describes. `shape_of` answers a tensor's shape in torch order (`None` when the
/// file has no such tensor); it must cover the file's tensors, because the vocabulary size and whether the head is
/// tied to the embedding are only known from them.
///
/// Every value a GGUF repeats in a second place is checked against the first: the head vocabulary against the
/// tokenizer, the rotary sections against the rotary width, the indexer key against its head width, the PLE table
/// against the rows the configuration pads to.
pub fn config_from_kv(kv: &BTreeMap<String, GgufValue>, shape_of: &dyn Fn(&str) -> Option<Vec<usize>>) -> Result<Qwen4Config, GgufError> {
    config_and_json_from_kv(kv, shape_of).map(|(config, _)| config)
}

/// [`config_from_kv`], with the `config.json` document the configuration was parsed from (what a cost model keys by).
fn config_and_json_from_kv(kv: &BTreeMap<String, GgufValue>, shape_of: &dyn Fn(&str) -> Option<Vec<usize>>) -> Result<(Qwen4Config, Value), GgufError> {
    match ArtifactKind::of_kv(kv)? {
        ArtifactKind::Text => {}
        found => return Err(GgufError::WrongArtifact { found }),
    }
    let s = KvScope::new(kv, crate::GGUF_ARCHITECTURE);
    let count = |key: &str| need(s.u32(key), key).map(|v| v as usize);

    let layers = count("block_count")?;
    let (hidden, heads, kv_heads, head_dim) = (count("embedding_length")?, count("attention.head_count")?, count("attention.head_count_kv")?, count("attention.key_length")?);
    if count("attention.value_length")? != head_dim {
        return metadata("attention.value_length differs from attention.key_length (unsupported)");
    }
    let types = layer_types(&s, layers)?;
    let ratio = compress_ratio(&s, &types)?;

    let rotary = count("rope.dimension_count")?;
    let sections = need(s.u64_array("rope.dimension_sections"), "rope.dimension_sections")?;
    let [t, h, w, 0] = sections[..] else { return metadata(format!("rope.dimension_sections {sections:?} is not three sections and a zero")) };
    let freq_base = decimal(need(s.f32("rope.freq_base"), "rope.freq_base")?);

    let (key_heads, value_heads, state, inner) = (count("ssm.group_count")?, count("ssm.time_step_rank")?, count("ssm.state_size")?, count("ssm.inner_size")?);
    if inner != value_heads * state {
        return metadata(format!("ssm.inner_size {inner} is not {value_heads} value heads of {state}"));
    }

    let embedding = shape_of("token_embd.weight").ok_or_else(|| GgufError::Metadata("no token_embd.weight in the tensor list".into()))?;
    let vocab = match embedding[..] {
        [rows, cols] if cols == hidden => rows,
        _ => return metadata(format!("token_embd.weight is {embedding:?}, expected [vocab, {hidden}]")),
    };
    if let Some(GgufValue::Array(tokens)) = kv.get("tokenizer.ggml.tokens") {
        if tokens.len() != vocab {
            return metadata(format!("the tokenizer has {} tokens for a {vocab}-row embedding", tokens.len()));
        }
    }
    let (ple, ple_head_dim) = ple_fields(&s, vocab, layers)?;
    let eos = need(s.u32("ple.eos_token_id"), "ple.eos_token_id")?;

    let index_head_dim = count("attention.indexer.key_length")?;
    if let Some(first) = types.iter().position(|t| *t == LayerType::FullAttention) {
        let name = format!("blk.{first}.indexer.k_proj.weight");
        // One indexer key head: llama.cpp's loader declares the key projection `[n_embd, indexer.key_length]`.
        if let Some(shape) = shape_of(&name).filter(|shape| shape[..] != [index_head_dim, hidden]) {
            return metadata(format!("{name} is {shape:?}, expected [{index_head_dim}, {hidden}]"));
        }
    }

    let name = |ty: &LayerType| if *ty == LayerType::LinearAttention { "linear_attention" } else { "full_attention" };
    let mut text = json!({
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "layer_types": types.iter().map(name).collect::<Vec<_>>(),
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "partial_rotary_factor": rotary as f64 / head_dim as f64,
        "rope_parameters": {"mrope_interleaved": release::MROPE_INTERLEAVED, "mrope_section": [t, h, w], "rope_theta": freq_base},
        "linear_num_key_heads": key_heads,
        "linear_num_value_heads": value_heads,
        "linear_key_head_dim": state,
        "linear_value_head_dim": state,
        "linear_conv_kernel_dim": count("ssm.conv_kernel")?,
        "num_experts": count("expert_count")?,
        "num_experts_per_tok": count("expert_used_count")?,
        "moe_intermediate_size": count("expert_feed_forward_length")?,
        "shared_expert_intermediate_size": count("expert_shared_feed_forward_length")?,
        "hc_count": count("hyper_connection.count")?,
        "hc_lowrank": count("hyper_connection.low_rank")?,
        "indexer_budget": count("attention.indexer.top_k")?,
        "indexer_compress_ratio": ratio,
        "indexer_head_dim": index_head_dim,
        "indexer_kv_heads": 1,
        "indexer_n_heads": count("attention.indexer.head_count")?,
        "mtp": {"hybrid": true, "layer_types": vec!["full_attention"; release::MTP_LAYERS], "num_hidden_layers": release::MTP_LAYERS, "rope_theta": freq_base},
        "mtp_use_dedicated_embeddings": false,
        "output_gate_type": "sigmoid",
        "vocab_size": vocab,
        "eos_token_id": eos,
        "rms_norm_eps": decimal(need(s.f32("attention.layer_norm_rms_epsilon"), "attention.layer_norm_rms_epsilon")?),
        "max_position_embeddings": count("context_length")?,
        "tie_word_embeddings": shape_of("output.weight").is_none(),
    });
    text.as_object_mut().expect("a JSON object").extend(ple.as_object().expect("a JSON object").clone());
    let image_token_id = s.u32("ple.image_token_id");
    if let Some(pad) = token_id(kv, "<|image_pad|>").filter(|&pad| image_token_id.is_some_and(|id| id as usize != pad)) {
        return metadata(format!("ple.image_token_id is {image_token_id:?}, the vocabulary puts <|image_pad|> at {pad}"));
    }
    let file = json!({
        "model_type": "qwen4_moe",
        "text_config": text,
        "image_token_id": image_token_id,
        "video_token_id": token_id(kv, "<|video_pad|>"),
        "vision_start_token_id": token_id(kv, "<|vision_start|>"),
        "vision_end_token_id": token_id(kv, "<|vision_end|>"),
    });
    let config = Qwen4Config::from_json_checked(&file.to_string())?;

    if ple_head_dim * (config.text.ple.ngram_size - 1) * config.text.ple.heads_per_ngram != config.text.ple.embed_dim {
        return metadata("embedding_length_per_layer_input does not tile the PLE embedding");
    }
    if let Some(table) = shape_of(super::PLE_TABLE) {
        let buffers = ple::derive(&config.text.ple, vocab, 0, ple::RELEASE_HASH_SALT);
        let rows = buffers.padded_rows(config.text.ple.make_ngram_vocab_size_divisible_by);
        if table[..] != [rows as usize, ple_head_dim] {
            return metadata(format!("{} is {table:?}, the configuration implies [{rows}, {ple_head_dim}]", super::PLE_TABLE));
        }
    }
    Ok((config, file))
}

/// The configuration of an open text-model GGUF (any part of a split file).
pub fn config_from_gguf(mg: &MmapGguf) -> Result<Qwen4Config, GgufError> {
    config_from_kv(mg.kv(), &|name| mg.shape(name).map(<[usize]>::to_vec))
}

/// The `config.json` document [`config_from_gguf`]'s configuration parses from.
pub fn config_json_from_gguf(mg: &MmapGguf) -> Result<Value, GgufError> {
    config_and_json_from_kv(mg.kv(), &|name| mg.shape(name).map(<[usize]>::to_vec)).map(|(_, json)| json)
}
