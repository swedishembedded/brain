// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Export a checkpoint of this decoder as a Hugging Face `transformers`
//! directory ([`export_hf`]) or a llama.cpp GGUF ([`export_gguf`]).
//!
//! The `transformers` directory holds sharded safetensors under the HF tensor
//! names, a `config.json` naming the class the configuration is (`Qwen3ForCausalLM` with QK-norm,
//! `Qwen2ForCausalLM` with q/k/v bias, `LlamaForCausalLM` with neither), and
//! the tokenizer files beside it. What brain trains, any `transformers`
//! stack loads.
//!
//! A HiRes model ([`QwenConfig::hires`]) exports the same way with brain's
//! own `hires_outer_width` field and its stream tensors
//! (`model.layers.N.hires_{attn,mlp}.*`): brain reads it back
//! ([`crate::hf::decoder_config`]); no `transformers` class implements it.
//!
//! Tensors stream one at a time from any [`TensorSource`] - a brain file, an
//! HF directory, a GGUF - so an export's peak memory is one tensor, not the
//! model.
//!
//! Swedish Embedded AB implements model training and conversion pipelines
//! like this for its clients. If your team needs expertise in moving models
//! between training stacks, you can procure our services by sending an email
//! to info@swedishembedded.com.

use checkpoint::pio::PositionedIo;
use model::adapter::peft::read_lora;
pub use model::adapter::peft::{adapter_pairs, PeftAdapter, PeftLora};
use std::path::Path;

use checkpoint::gguf::GgufValue;
use checkpoint::TensorSource;
use model::rope_scaling::RopeScaling;
use serde_json::{json, Value};

use crate::config::QwenConfig;
use crate::hf::HfNames;

/// The element type an export writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HfDtype {
    F32,
    Bf16,
    F16,
}

impl HfDtype {
    /// The export type that keeps weights stored at `tier` as they are: bf16 and f16 stay half-width, every
    /// other tier (fp32, or an encoding the engine decodes) is written f32. Norms follow the linears, as in
    /// the published Qwen3 checkpoints (all bf16).
    pub fn of_tier(tier: crate::Dtype) -> HfDtype {
        match tier {
            crate::Dtype::BF16 => HfDtype::Bf16,
            crate::Dtype::F16 => HfDtype::F16,
            _ => HfDtype::F32,
        }
    }

    fn bytes(self) -> u64 {
        match self {
            HfDtype::F32 => 4,
            HfDtype::Bf16 | HfDtype::F16 => 2,
        }
    }
    fn safetensors(self) -> &'static str {
        match self {
            HfDtype::F32 => "F32",
            HfDtype::Bf16 => "BF16",
            HfDtype::F16 => "F16",
        }
    }
    fn torch(self) -> &'static str {
        match self {
            HfDtype::F32 => "float32",
            HfDtype::Bf16 => "bfloat16",
            HfDtype::F16 => "float16",
        }
    }
    /// `x` narrowed to this type's little-endian bytes in `out` (replacing its contents).
    fn encode(self, x: &[f32], out: &mut Vec<u8>) {
        out.clear();
        match self {
            #[cfg(target_endian = "little")]
            HfDtype::F32 => out.extend_from_slice(bytemuck::cast_slice(x)),
            #[cfg(not(target_endian = "little"))]
            HfDtype::F32 => x.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
            HfDtype::Bf16 => x.iter().for_each(|v| out.extend_from_slice(&half::bf16::from_f32(*v).to_le_bytes())),
            HfDtype::F16 => x.iter().for_each(|v| out.extend_from_slice(&half::f16::from_f32(*v).to_le_bytes())),
        }
    }
}

/// How [`export_hf`] writes.
#[derive(Clone, Debug)]
pub struct HfExport<'a> {
    pub dtype: HfDtype,
    /// The most tensor bytes one shard holds; `transformers` itself shards
    /// at 5 GB.
    pub shard_bytes: u64,
    /// A directory holding the checkpoint's tokenizer files
    /// (`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`,
    /// `generation_config.json`), copied beside the weights when present.
    pub tokenizer_dir: Option<&'a Path>,
    /// A LoRA adapter (as `model::adapter::file::save_model_adapter` writes it) folded into
    /// the weights it targets as they are written: `W + (alpha/r)·B·A`.
    pub adapter: Option<&'a str>,
}

impl Default for HfExport<'_> {
    fn default() -> Self {
        HfExport { dtype: HfDtype::Bf16, shard_bytes: 5_000_000_000, tokenizer_dir: None, adapter: None }
    }
}

/// The HF architecture a configuration is, as `(class, model_type)`.
fn hf_class(cfg: &QwenConfig) -> Result<(&'static str, &'static str), String> {
    match (cfg.qk_norm, cfg.attn_bias) {
        (true, false) => Ok(("Qwen3ForCausalLM", "qwen3")),
        (false, true) => Ok(("Qwen2ForCausalLM", "qwen2")),
        (false, false) => Ok(("LlamaForCausalLM", "llama")),
        (true, true) => Err("a decoder with both QK-norm and q/k/v bias is no transformers architecture".to_string()),
    }
}

/// The `config.json` `transformers` reads back as `cfg` (every field
/// written, none left to a class default).
pub fn hf_config(cfg: &QwenConfig, dtype: HfDtype) -> Result<Value, String> {
    if cfg.lora.is_some() {
        return Err("export: a LoRA training configuration is not a checkpoint; export the base, and the adapter on its own".to_string());
    }
    let (class, model_type) = hf_class(cfg)?;
    let mut v = json!({
        "architectures": [class],
        "model_type": model_type,
        "vocab_size": cfg.vocab,
        "hidden_size": cfg.d_model,
        "intermediate_size": cfg.d_ff,
        "num_hidden_layers": cfg.n_layers,
        "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_kv_heads,
        "head_dim": cfg.head_dim,
        "hidden_act": "silu",
        "rms_norm_eps": cfg.rms_eps,
        "rope_theta": cfg.rope_theta,
        "max_position_embeddings": cfg.max_position_embeddings,
        "tie_word_embeddings": cfg.tie_embeddings,
        "rope_scaling": cfg.rope_scaling.as_ref().map(|s| s.to_config()),
        "torch_dtype": dtype.torch(),
    });
    if model_type == "llama" {
        // transformers' LlamaAttention biases o_proj too when this is set;
        // brain's decoder has no Llama bias to export.
        v["attention_bias"] = json!(false);
    }
    // muP's 1/head_dim logit scale, under the name `transformers` gives the softmax scale (Granite); brain's reader
    // ([`crate::hf::decoder_config`]) reads it back. Absent at the standard scale, so those exports are unchanged.
    if cfg.query_factor().is_some() {
        v["attention_multiplier"] = json!(cfg.attention_scale.logit_scale(cfg.head_dim));
    }
    // HiRes residual streams: brain's own field beside its stream tensors, which brain's reader builds the model from
    // and no `transformers` class reads. Absent for a one-width model, so those exports are unchanged.
    if let Some(outer) = cfg.hires {
        v["hires_outer_width"] = json!(outer);
    }
    Ok(v)
}

/// The shape a brain parameter has in the HF checkpoint (`[out, in]` for a
/// linear, `[n]` for a norm or bias).
fn hf_shape(name: &str, cfg: &QwenConfig) -> Result<Vec<u64>, String> {
    let (v, d, ff) = (cfg.vocab as u64, cfg.d_model as u64, cfg.d_ff as u64);
    let (hq, hkv, hd) = (cfg.q_dim() as u64, cfg.kv_dim() as u64, cfg.head_dim as u64);
    // The residual stream's width: the embedding, the final norm, the head and a HiRes read norm are this wide.
    let w = cfg.residual_width() as u64;
    let leaf = name.strip_prefix("blocks.").and_then(|r| r.split_once('.')).map_or(name, |(_, leaf)| leaf);
    let hires = cfg.hires.is_some();
    Ok(match leaf {
        "tok.weight" | "lm_head.weight" => vec![v, w],
        "norm.weight" => vec![w],
        "ln1.weight" | "ln2.weight" => vec![d],
        "hires_attn.read_norm.weight" | "hires_mlp.read_norm.weight" if hires => vec![w],
        "hires_attn.read.weight" | "hires_mlp.read.weight" if hires => vec![d, w],
        "hires_attn.write_norm.weight" | "hires_mlp.write_norm.weight" if hires => vec![d],
        "hires_attn.write.weight" | "hires_mlp.write.weight" if hires => vec![w, d],
        "attn.wq.weight" => vec![hq, d],
        "attn.wk.weight" | "attn.wv.weight" => vec![hkv, d],
        "attn.wo.weight" => vec![d, hq],
        "attn.q_norm.weight" | "attn.k_norm.weight" => vec![hd],
        "attn.wq.bias" => vec![hq],
        "attn.wk.bias" | "attn.wv.bias" => vec![hkv],
        "mlp.gate.weight" | "mlp.up.weight" => vec![ff, d],
        "mlp.down.weight" => vec![d, ff],
        other => return Err(format!("export: no HF shape for {other:?}")),
    })
}

/// One tensor of the export: its brain and HF names, shape and byte size.
struct Planned {
    brain: String,
    hf: String,
    shape: Vec<u64>,
    bytes: u64,
}

/// Write `cfg`'s checkpoint, read from `src`, to `out` as a `transformers`
/// directory (see the module doc). Shards are named
/// `model-0000i-of-0000n.safetensors` with a `model.safetensors.index.json`,
/// or `model.safetensors` alone when one holds everything.
///
/// `keep_going` is asked before each tensor is read; once it says no the
/// export answers `Err(CANCELLED)` and removes every shard it had written, so
/// no file of the unfinished export is left behind.
pub fn export_hf(src: &dyn TensorSource, cfg: &QwenConfig, out: &Path, opts: &HfExport, keep_going: &mut dyn FnMut() -> bool) -> Result<(), String> {
    let config = hf_config(cfg, opts.dtype)?;
    let names = HfNames::CAUSAL_LM;
    let plan: Vec<Planned> = cfg
        .param_list()
        .into_iter()
        .map(|(brain, numel)| {
            let hf = names.from_brain(&brain).ok_or_else(|| format!("export: no HF name for {brain:?}"))?;
            let shape = hf_shape(&brain, cfg)?;
            assert_eq!(shape.iter().product::<u64>(), numel as u64, "{brain}: shape and element count disagree");
            Ok(Planned { brain, hf, shape, bytes: numel as u64 * opts.dtype.bytes() })
        })
        .collect::<Result<_, String>>()?;

    // Greedy shards in parameter order, each at most `shard_bytes` unless one
    // tensor alone is larger.
    let mut shards: Vec<Vec<&Planned>> = vec![Vec::new()];
    let mut filled = 0u64;
    for p in &plan {
        if filled > 0 && filled + p.bytes > opts.shard_bytes {
            shards.push(Vec::new());
            filled = 0;
        }
        shards.last_mut().expect("one shard").push(p);
        filled += p.bytes;
    }

    let fold: std::collections::HashMap<String, model::lora::Pair> = match opts.adapter {
        None => Default::default(),
        Some(path) => {
            let lora = read_lora(path)?;
            let scale = lora.alpha / lora.r as f32;
            lora.pairs
                .into_iter()
                .map(|(base, a, b)| {
                    let (out_dim, in_dim) = (b.len() / lora.r, a.len() / lora.r);
                    let expected = plan.iter().find(|p| p.brain == base).map(|p| p.shape.iter().product::<u64>() as usize);
                    if expected != Some(out_dim * in_dim) {
                        return Err(format!("{path}: {base} is not a [{out_dim}, {in_dim}] weight of this checkpoint"));
                    }
                    // `Pair::delta` adds B·A scaled by its argument; the
                    // scale is folded into B once here.
                    Ok((base, model::lora::Pair::from_ab(out_dim, in_dim, lora.r, a, b.into_iter().map(|v| v * scale).collect())))
                })
                .collect::<Result<_, String>>()?
        }
    };
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let n = shards.len();
    let mut weight_map = serde_json::Map::new();
    let mut written: Vec<std::path::PathBuf> = Vec::new();
    for (i, shard) in shards.iter().enumerate() {
        let file = if n == 1 { "model.safetensors".to_string() } else { format!("model-{:05}-of-{n:05}.safetensors", i + 1) };
        let path = out.join(&file);
        if let Err(e) = write_shard(src, shard, opts.dtype, &fold, &path, keep_going) {
            written.iter().for_each(|done| drop(std::fs::remove_file(done)));
            return Err(e);
        }
        written.push(path);
        for p in shard {
            weight_map.insert(p.hf.clone(), json!(file));
        }
    }
    if n > 1 {
        let total: u64 = plan.iter().map(|p| p.bytes).sum();
        let index = json!({ "metadata": { "total_size": total }, "weight_map": weight_map });
        write_json(&out.join("model.safetensors.index.json"), &index)?;
    }
    write_json(&out.join("config.json"), &config)?;
    if let Some(dir) = opts.tokenizer_dir {
        for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"] {
            let from = dir.join(f);
            if from.is_file() {
                std::fs::copy(&from, out.join(f)).map_err(|e| format!("{}: {e}", from.display()))?;
            }
        }
    }
    Ok(())
}

fn write_json(path: &Path, v: &Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(v).map_err(|e| e.to_string())?;
    std::fs::write(path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))
}

/// One safetensors file: the header, then each tensor as it is read -
/// written to a temporary name and renamed into place, so an interrupted
/// export never leaves a truncated shard under its final name. A failed or
/// stopped shard removes its temporary file.
fn write_shard(src: &dyn TensorSource, shard: &[&Planned], dtype: HfDtype, fold: &std::collections::HashMap<String, model::lora::Pair>, path: &Path, keep_going: &mut dyn FnMut() -> bool) -> Result<(), String> {
    let tmp = path.with_extension("safetensors.tmp");
    let result = fill_shard(src, shard, dtype, fold, path, &tmp, keep_going);
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

fn fill_shard(src: &dyn TensorSource, shard: &[&Planned], dtype: HfDtype, fold: &std::collections::HashMap<String, model::lora::Pair>, path: &Path, tmp: &Path, keep_going: &mut dyn FnMut() -> bool) -> Result<(), String> {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_string(), json!({ "format": "pt" }));
    let mut offset = 0u64;
    for p in shard {
        header.insert(p.hf.clone(), json!({ "dtype": dtype.safetensors(), "shape": p.shape, "data_offsets": [offset, offset + p.bytes] }));
        offset += p.bytes;
    }
    let mut header = serde_json::to_vec(&Value::Object(header)).map_err(|e| e.to_string())?;
    // The data section starts 8-byte aligned, as the format asks.
    header.resize(header.len().div_ceil(8) * 8, b' ');

    let io = |e: std::io::Error| format!("{}: {e}", tmp.display());
    let file = std::fs::File::create(tmp).map_err(io)?;
    file.write_all_at(&(header.len() as u64).to_le_bytes(), 0).map_err(io)?;
    file.write_all_at(&header, 8).map_err(io)?;
    let data_start = 8 + header.len() as u64;
    let mut starts = Vec::with_capacity(shard.len());
    let mut offset = data_start;
    for p in shard {
        starts.push(offset);
        offset += p.bytes;
    }
    // Each tensor is read and encoded on this thread, while the ones before it are written by several.
    let mut failure: Option<String> = None;
    let written = checkpoint::weightio::overlapped(
        shard.len(),
        |i| {
            let p = shard[i];
            let mut buf = Vec::new();
            if failure.is_some() {
                return buf;
            }
            if !keep_going() {
                failure = Some(capability::failure::CANCELLED.to_string());
                return buf;
            }
            let found = match fold.get(&p.brain) {
                None => src.with_tensor(&p.brain, &mut |x| dtype.encode(x, &mut buf)),
                Some(pair) => src.with_tensor(&p.brain, &mut |x| {
                    let mut w = x.to_vec();
                    pair.delta(1.0, &mut w);
                    dtype.encode(&w, &mut buf);
                }),
            };
            if !found {
                failure = Some(format!("export: the checkpoint has no tensor {:?}", p.brain));
            } else if buf.len() as u64 != p.bytes {
                failure = Some(format!("export: {} holds {} bytes, expected {}", p.brain, buf.len(), p.bytes));
            }
            buf
        },
        |i, buf| file.write_all_at(&buf, starts[i]),
    );
    if let Some(why) = failure {
        return Err(why);
    }
    written.map_err(io)?;
    file.sync_all().map_err(io)?;
    drop(file);
    std::fs::rename(tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

/// The element type of a GGUF export's matrices (norms and biases are
/// always F32, as llama.cpp writes them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufDtype {
    F32,
    F16,
}

/// How [`export_gguf`] writes.
#[derive(Clone, Debug)]
pub struct GgufExport<'a> {
    pub dtype: GgufDtype,
    /// The checkpoint's tokenizer directory (`tokenizer.json`,
    /// `tokenizer_config.json`), embedded as the file's `tokenizer.ggml.*`
    /// keys: llama.cpp loads no GGUF without its vocabulary.
    pub tokenizer_dir: &'a Path,
    /// `general.name`.
    pub name: &'a str,
}

/// The pre-tokenizer of every tokenizer family this exporter embeds, by the
/// SHA-256 of its `tokenizer.json` `pre_tokenizer` (compact, keys sorted),
/// and the `tokenizer.ggml.pre` llama.cpp runs that pre-tokenizer as.
const PRE_TOKENIZERS: [(&str, &str); 4] = [
    // Qwen2/2.5/3 and the R1 Qwen distills.
    ("78d576476d401e55be4850cbdeeb3183809b5bb60da2d2e20872c6d43a2db99e", "qwen2"),
    // Llama 3 and the R1 Llama distill.
    ("65e1fe6fbe22e0df7a3877257a5e19e7b0336324a8678a75de61b6fc0df0e147", "llama-bpe"),
    // deepseek-coder 1.3b/6.7b.
    ("421985d88074b163d9dcc3f29f9b34dcac5cfd5a43e9eeae965ede66f7ac82cb", "deepseek-coder"),
    // deepseek-llm, deepseek-math and deepseek-coder v1.5.
    ("3fbf36c22d6c95d88cb3fdec944559ffbb3b7ed6df84913bd6bd16db03fc878d", "deepseek-llm"),
];

/// The `tokenizer.ggml.pre` for a `tokenizer.json`, or an error naming the
/// unknown pre-tokenizer: llama.cpp would split text differently from the
/// model's training, so an unrecognized one is refused, not guessed.
pub fn gguf_pre_tokenizer(tokenizer_json: &Value) -> Result<&'static str, String> {
    let pre = tokenizer_json.get("pre_tokenizer").ok_or("tokenizer.json has no pre_tokenizer")?;
    let hash = brain_modelstore::fetch::bytes_digest(serde_json::to_string(pre).map_err(|e| e.to_string())?.as_bytes());
    PRE_TOKENIZERS
        .iter()
        .find(|(h, _)| *h == hash)
        .map(|(_, name)| *name)
        .ok_or_else(|| format!("tokenizer.json: pre-tokenizer {hash} is not one this exporter knows the llama.cpp name of"))
}

/// A control token by its look, as llama.cpp's converter decides it for an
/// added token not flagged special (`does_token_look_special`:
/// deepseek-coder's `<pad>` is one).
fn looks_special(t: &str) -> bool {
    matches!(t, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
        || (t.starts_with("<|") && t.ends_with("|>"))
        || (t.starts_with("<｜") && t.ends_with("｜>"))
        || (t.starts_with("<unused") && t.ends_with('>'))
}

/// Whether encoding adds a BOS and an EOS, as llama.cpp's converter reads it
/// (`gguf.SpecialVocab`): the post-processor decides - `ByteLevel` adds
/// neither, a `TemplateProcessing` adds each its single-sequence template
/// opens or closes with - and `tokenizer_config.json`'s `add_*_token` only
/// where the post-processor says nothing.
fn adds_bos_eos(tj: &Value, tc: &Value) -> (Option<bool>, Option<bool>) {
    let (mut bos, mut eos) = (None, None);
    let post = &tj["post_processor"];
    let processors: Vec<&Value> = match post["processors"].as_array() {
        Some(list) => list.iter().collect(),
        None if !post.is_null() => vec![post],
        None => Vec::new(),
    };
    for p in processors {
        match p["type"].as_str() {
            Some("ByteLevel") => {
                bos.get_or_insert(false);
                eos.get_or_insert(false);
            }
            Some("TemplateProcessing") => {
                let single = p["single"].as_array().map(Vec::as_slice).unwrap_or_default();
                let special = |v: Option<&Value>| v.is_some_and(|v| v.get("SpecialToken").is_some());
                if single.len() > 1 {
                    bos = Some(special(single.first()));
                    eos = Some(special(single.last()));
                }
            }
            _ => {}
        }
    }
    (bos.or(tc["add_bos_token"].as_bool()), eos.or(tc["add_eos_token"].as_bool()))
}

/// The `tokenizer.ggml.*` keys (and chat template) of a BPE `tokenizer.json`
/// for a model with `rows` embedding rows: every id's token (`[PADn]` for a
/// row no token uses), its type (normal 1, control 3, user-defined 4,
/// unused 5), the merges, the pre-tokenizer and the special ids.
fn tokenizer_kv(dir: &Path, rows: u32) -> Result<Vec<(String, GgufValue)>, String> {
    let read = |f: &str| -> Result<Value, String> {
        let p = dir.join(f);
        serde_json::from_str(&std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?).map_err(|e| format!("{}: {e}", p.display()))
    };
    let tj = read("tokenizer.json")?;
    if tj["model"]["type"] != "BPE" {
        return Err(format!("tokenizer.json: model type {} - only BPE tokenizers are exported", tj["model"]["type"]));
    }
    let pre = gguf_pre_tokenizer(&tj)?;
    let mut tokens: Vec<Option<(String, i32)>> = vec![None; rows as usize];
    let mut put = |id: u64, text: &str, ty: i32| -> Result<(), String> {
        let slot = tokens.get_mut(id as usize).ok_or_else(|| format!("tokenizer.json: token {text:?} has id {id}, past the model's {rows} rows"))?;
        *slot = Some((text.to_string(), ty));
        Ok(())
    };
    for (text, id) in tj["model"]["vocab"].as_object().ok_or("tokenizer.json: model.vocab is not an object")? {
        put(id.as_u64().ok_or("tokenizer.json: non-integer vocab id")?, text, 1)?;
    }
    for t in tj["added_tokens"].as_array().into_iter().flatten() {
        let (Some(id), Some(text)) = (t["id"].as_u64(), t["content"].as_str()) else { continue };
        if t["special"].as_bool() == Some(true) || looks_special(text) {
            put(id, text, 3)?;
        } else {
            put(id, &text.replace('▁', " "), 4)?;
        }
    }
    let (texts, types): (Vec<GgufValue>, Vec<GgufValue>) = tokens
        .into_iter()
        .enumerate()
        .map(|(i, t)| {
            let (text, ty) = t.unwrap_or_else(|| (format!("[PAD{i}]"), 5));
            (GgufValue::String(text), GgufValue::I32(ty))
        })
        .unzip();
    let merges: Vec<GgufValue> = tj["model"]["merges"]
        .as_array()
        .ok_or("tokenizer.json: model.merges is not an array")?
        .iter()
        .map(|m| match m {
            Value::String(s) => Ok(GgufValue::String(s.clone())),
            Value::Array(p) if p.len() == 2 => Ok(GgufValue::String(format!("{} {}", p[0].as_str().unwrap_or(""), p[1].as_str().unwrap_or("")))),
            other => Err(format!("tokenizer.json: merge {other} is neither \"a b\" nor [a, b]")),
        })
        .collect::<Result<_, String>>()?;

    let mut kv = vec![
        ("tokenizer.ggml.model".to_string(), GgufValue::String("gpt2".into())),
        ("tokenizer.ggml.pre".to_string(), GgufValue::String(pre.into())),
        ("tokenizer.ggml.tokens".to_string(), GgufValue::Array(texts)),
        ("tokenizer.ggml.token_type".to_string(), GgufValue::Array(types)),
        ("tokenizer.ggml.merges".to_string(), GgufValue::Array(merges)),
    ];
    // Special ids and the chat template, from tokenizer_config.json.
    if let Ok(tc) = read("tokenizer_config.json") {
        let content = |v: &Value| v.as_str().map(str::to_string).or_else(|| v["content"].as_str().map(str::to_string));
        let id_of = |text: &str| -> Option<u32> {
            tj["added_tokens"].as_array().into_iter().flatten().find(|t| t["content"] == text).and_then(|t| t["id"].as_u64()).map(|i| i as u32).or_else(|| tj["model"]["vocab"][text].as_u64().map(|i| i as u32))
        };
        for (key, field) in [("bos_token_id", "bos_token"), ("eos_token_id", "eos_token"), ("unknown_token_id", "unk_token"), ("padding_token_id", "pad_token")] {
            if let Some(id) = content(&tc[field]).and_then(|t| id_of(&t)) {
                kv.push((format!("tokenizer.ggml.{key}"), GgufValue::U32(id)));
            }
        }
        let (bos, eos) = adds_bos_eos(&tj, &tc);
        for (key, add) in [("add_bos_token", bos), ("add_eos_token", eos)] {
            if let Some(add) = add {
                kv.push((format!("tokenizer.ggml.{key}"), GgufValue::Bool(add)));
            }
        }
        if let Some(t) = tc["chat_template"].as_str() {
            kv.push(("tokenizer.chat_template".to_string(), GgufValue::String(t.to_string())));
        }
    }
    Ok(kv)
}

/// Write `cfg`'s checkpoint, read from `src`, as one llama.cpp GGUF at
/// `path`, under the architecture the configuration is (`qwen3`, `qwen2`,
/// `llama`), with its tokenizer embedded. A llama checkpoint's q/k rows are
/// permuted into the interleaved order llama.cpp's RoPE expects (the inverse
/// of what the importer undoes), and a llama3 or per-frequency RoPE scaling
/// is written as the `rope_freqs.weight` divisors llama.cpp reads.
///
/// `keep_going` is asked before each tensor is read; once it says no the
/// export answers `Err(CANCELLED)` and removes the unfinished file.
pub fn export_gguf(src: &dyn TensorSource, cfg: &QwenConfig, path: &Path, opts: &GgufExport, keep_going: &mut dyn FnMut() -> bool) -> Result<(), String> {
    // A GGUF reader attends at 1/sqrt(head_dim): the format has no key for muP's scale.
    cfg.check_standard_attention("the GGUF export")?;
    cfg.check_one_residual_width("the GGUF export")?;
    let tokenizer = tokenizer_kv(opts.tokenizer_dir, cfg.vocab)?;
    write_gguf(src, cfg, path, opts.dtype, opts.name, tokenizer, keep_going)
}

/// [`export_gguf`] with the tokenizer keys already built.
fn write_gguf(src: &dyn TensorSource, cfg: &QwenConfig, path: &Path, dtype: GgufDtype, name: &str, tokenizer: Vec<(String, GgufValue)>, keep_going: &mut dyn FnMut() -> bool) -> Result<(), String> {
    use checkpoint::gguf::GgmlType;
    let (_, arch) = hf_class(cfg)?;
    if cfg.lora.is_some() {
        return Err("export: a LoRA training configuration is not a checkpoint".to_string());
    }
    let a = |k: &str| format!("{arch}.{k}");
    let mut kv = vec![
        ("general.architecture".to_string(), GgufValue::String(arch.into())),
        ("general.name".to_string(), GgufValue::String(name.into())),
        ("general.file_type".to_string(), GgufValue::U32(if dtype == GgufDtype::F16 { 1 } else { 0 })),
        ("general.quantization_version".to_string(), GgufValue::U32(2)),
        (a("vocab_size"), GgufValue::U32(cfg.vocab)),
        (a("context_length"), GgufValue::U32(cfg.max_position_embeddings)),
        (a("embedding_length"), GgufValue::U32(cfg.d_model)),
        (a("block_count"), GgufValue::U32(cfg.n_layers)),
        (a("feed_forward_length"), GgufValue::U32(cfg.d_ff)),
        (a("attention.head_count"), GgufValue::U32(cfg.n_heads)),
        (a("attention.head_count_kv"), GgufValue::U32(cfg.n_kv_heads)),
        (a("attention.key_length"), GgufValue::U32(cfg.head_dim)),
        (a("attention.value_length"), GgufValue::U32(cfg.head_dim)),
        (a("rope.dimension_count"), GgufValue::U32(cfg.head_dim)),
        (a("rope.freq_base"), GgufValue::F32(cfg.rope_theta)),
        (a("attention.layer_norm_rms_epsilon"), GgufValue::F32(cfg.rms_eps)),
    ];
    let mut rope_freqs: Option<Vec<f32>> = None;
    match &cfg.rope_scaling {
        None => {}
        Some(RopeScaling::Linear { factor }) => {
            kv.push((a("rope.scaling.type"), GgufValue::String("linear".into())));
            kv.push((a("rope.scaling.factor"), GgufValue::F32(*factor)));
        }
        Some(RopeScaling::Yarn(y)) => {
            kv.push((a("rope.scaling.type"), GgufValue::String("yarn".into())));
            kv.push((a("rope.scaling.factor"), GgufValue::F32(y.factor)));
            kv.push((a("rope.scaling.original_context_length"), GgufValue::U32(y.original_max_position_embeddings)));
            kv.push((a("rope.scaling.yarn_beta_fast"), GgufValue::F32(y.beta_fast)));
            kv.push((a("rope.scaling.yarn_beta_slow"), GgufValue::F32(y.beta_slow)));
            if let Some(f) = y.attention_factor {
                kv.push((a("rope.scaling.yarn_attn_factor"), GgufValue::F32(f)));
            }
        }
        Some(s @ (RopeScaling::Llama3 { .. } | RopeScaling::Factors(_))) => {
            // llama.cpp divides the base inverse frequencies by these.
            let base = model::rope_scaling::base_inv_freq(cfg.head_dim, cfg.rope_theta);
            let (scaled, _) = s.inv_freq(cfg.head_dim, cfg.rope_theta);
            rope_freqs = Some(match s {
                RopeScaling::Factors(f) => f.clone(),
                _ => base.iter().zip(&scaled).map(|(b, s)| b / s).collect(),
            });
        }
    }
    kv.extend(tokenizer);

    // Every tensor's name, shape, type and permutation, planned up front: the
    // header carries each one's offset before any bytes are written.
    let permute_heads = |name: &str| -> Option<u32> {
        (arch == "llama").then_some(()).and_then(|_| {
            if name.ends_with("attn.wq.weight") {
                Some(cfg.n_heads)
            } else if name.ends_with("attn.wk.weight") {
                Some(cfg.n_kv_heads)
            } else {
                None
            }
        })
    };
    struct Out {
        brain: Option<String>,
        gguf: String,
        shape: Vec<usize>,
        ty: GgmlType,
        permute: Option<u32>,
    }
    let mut outs: Vec<Out> = Vec::new();
    for (brain, _) in cfg.param_list() {
        let gguf = crate::gguf_import::brain_to_gguf(&brain).ok_or_else(|| format!("export: no GGUF name for {brain:?}"))?;
        let shape: Vec<usize> = hf_shape(&brain, cfg)?.into_iter().map(|d| d as usize).collect();
        let ty = if shape.len() == 1 || dtype == GgufDtype::F32 { GgmlType::F32 } else { GgmlType::F16 };
        outs.push(Out { permute: permute_heads(&brain), brain: Some(brain), gguf, shape, ty });
    }
    if let Some(f) = &rope_freqs {
        outs.push(Out { brain: None, gguf: "rope_freqs.weight".into(), shape: vec![f.len()], ty: GgmlType::F32, permute: None });
    }
    let bytes = |o: &Out| o.shape.iter().product::<usize>() * if o.ty == GgmlType::F16 { 2 } else { 4 };
    let plan = outs.iter().map(|o| checkpoint::gguf_write::TensorPlan { name: o.gguf.clone(), shape: o.shape.clone(), ty: o.ty.id(), nbytes: bytes(o) }).collect();
    let mut w = checkpoint::gguf_write::Writer::create(&path.to_string_lossy(), &kv, plan, 32).map_err(|e| format!("{}: {e}", path.display()))?;
    for o in &outs {
        if !keep_going() {
            w.abandon();
            return Err(capability::failure::CANCELLED.to_string());
        }
        let mut data = match &o.brain {
            None => rope_freqs.clone().expect("planned with it"),
            Some(brain) => {
                let mut v = Vec::new();
                if !src.with_tensor(brain, &mut |x| v.extend_from_slice(x)) {
                    w.abandon();
                    return Err(format!("export: the checkpoint has no tensor {brain:?}"));
                }
                v
            }
        };
        if let Some(n) = o.permute {
            // The importer reads brain row r from stored row order[r]; the
            // export stores brain row r at order[r].
            let cols = o.shape[1];
            let order = crate::gguf_import::llama_unpermute_order(n as usize, cfg.head_dim as usize);
            let mut stored = vec![0f32; data.len()];
            for (r, &from) in order.iter().enumerate() {
                stored[from as usize * cols..(from as usize + 1) * cols].copy_from_slice(&data[r * cols..(r + 1) * cols]);
            }
            data = stored;
        }
        let encoded: Vec<u8> = match o.ty {
            GgmlType::F16 => data.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect(),
            _ => data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        w.write_tensor(&o.gguf, &encoded).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    w.finish().map_err(|e| format!("{}: {e}", path.display()))
}

/// Write a LoRA adapter brain trained for this decoder (`adapter_path`, as
/// `model::adapter::file::save_model_adapter` writes it) as a PEFT adapter directory
/// ([`PeftAdapter::write`]): `adapter_model.safetensors` under PEFT's names
/// (`base_model.model.<HF module>.lora_A.weight` `[r, in]`, `.lora_B.weight`
/// `[out, r]`) and an `adapter_config.json` carrying the rank, `lora_alpha`
/// and target modules, so `peft.PeftModel.from_pretrained` applies it to the
/// HF checkpoint exactly as brain applies it to its own: `(alpha / r) · B·A`.
/// `base_model` names the HF checkpoint it applies to; `None` takes the base
/// the adapter's own card records. `keep_going` is asked before each pair is
/// assembled ([`PeftAdapter::write`]); a stopped export answers `Err(CANCELLED)`
/// and writes nothing.
pub fn export_peft(adapter_path: &str, out: &Path, base_model: Option<&str>, keep_going: &mut dyn FnMut() -> bool) -> Result<(), String> {
    let names = HfNames::CAUSAL_LM;
    let module = |base: &str| names.from_brain(base).and_then(|hf| hf.strip_suffix(".weight").map(str::to_string));
    let (loras, base) = adapter_pairs(adapter_path, &module)?;
    let base_model = base_model.map(str::to_string).or(base).ok_or_else(|| format!("{adapter_path}: no base model given and none on its card"))?;
    PeftAdapter { base_model, task_type: Some("CAUSAL_LM".into()), loras, modules_to_save: Vec::new(), saved: Vec::new() }.write(out, keep_going)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LoraCfg, Qwen, QwenConfig};
    use capability::{Invocation, Outcome, Progress};
    use capability_mock::cancellation::{certify, Bound};

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("brain-qwen-export-cancel-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn entries(dir: &Path) -> Vec<String> {
        std::fs::read_dir(dir).map(|d| d.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect()).unwrap_or_default()
    }

    /// A token that fires mid-export stops the export at the next tensor, and no shard of it is left behind.
    #[test]
    fn a_hf_export_stops_at_the_next_tensor_and_leaves_no_shard() {
        let cfg = QwenConfig::tiny();
        let weights = crate::init_weights(&cfg, 7);
        let dir = scratch("hf");
        let out = dir.join("out");
        // Small shards, so the stop lands after earlier shards were already renamed into place.
        let opts = HfExport { dtype: HfDtype::F32, shard_bytes: 2_000, ..Default::default() };
        let run = |inv: &Invocation, progress: &mut dyn FnMut(Progress)| {
            inv.cancel.check()?;
            export_hf(&weights, &cfg, &out, &opts, &mut inv.keep_going(progress, 0, "tensor"))?;
            Ok(Outcome::new())
        };
        certify("qwen export hf", &Invocation::new, &run, Bound::ONE_STEP);
        let _ = std::fs::remove_dir_all(&out);
        let mut asks = 0;
        let err = export_hf(&weights, &cfg, &out, &opts, &mut || {
            asks += 1;
            asks < 8
        });
        assert_eq!(err.unwrap_err(), capability::failure::CANCELLED);
        assert!(entries(&out).is_empty(), "a stopped export leaves no file: {:?}", entries(&out));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A token that fires mid-export stops the GGUF at the next tensor and removes the unfinished file.
    #[test]
    fn a_gguf_export_stops_at_the_next_tensor_and_leaves_no_file() {
        let cfg = QwenConfig::tiny();
        let weights = crate::init_weights(&cfg, 5);
        let dir = scratch("gguf");
        let path = dir.join("m.gguf");
        let run = |inv: &Invocation, progress: &mut dyn FnMut(Progress)| {
            inv.cancel.check()?;
            write_gguf(&weights, &cfg, &path, GgufDtype::F16, "m", Vec::new(), &mut inv.keep_going(progress, 0, "tensor"))?;
            Ok(Outcome::new())
        };
        certify("qwen export gguf", &Invocation::new, &run, Bound::ONE_STEP);
        let _ = std::fs::remove_file(&path);
        let mut asks = 0;
        let err = write_gguf(&weights, &cfg, &path, GgufDtype::F16, "m", Vec::new(), &mut || {
            asks += 1;
            asks < 4
        });
        assert_eq!(err.unwrap_err(), capability::failure::CANCELLED);
        assert!(entries(&dir).is_empty(), "a stopped export leaves no file: {:?}", entries(&dir));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A token that fires mid-export stops the PEFT export at the next pair and writes nothing.
    #[test]
    fn a_peft_export_stops_at_the_next_pair_and_writes_nothing() {
        use model::Model;
        let targets: Vec<String> = ["wq", "wv", "down"].iter().map(|s| s.to_string()).collect();
        let cfg = QwenConfig { lora: Some(LoraCfg::new(2, 2.0, targets)), ..QwenConfig::tiny() };
        let model = Qwen::new(cfg.clone(), 1, 4, &crate::init_weights(&cfg, 3));
        for name in model.param_names().into_iter().filter(|n| n.ends_with(".lora_a") || n.ends_with(".lora_b")) {
            let n = model.read_weight(&name).len();
            model.write_weight(&name, &(0..n).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.01).collect::<Vec<_>>());
        }
        let dir = scratch("peft");
        let adapter = dir.join("adapter.safetensors");
        model::adapter::file::save_model_adapter(adapter.to_str().unwrap(), &model, "acme/tiny-lora", "acme/tiny", None, None).unwrap();
        let out = dir.join("peft");
        let run = |inv: &Invocation, progress: &mut dyn FnMut(Progress)| {
            inv.cancel.check()?;
            export_peft(adapter.to_str().unwrap(), &out, None, &mut inv.keep_going(progress, 0, "adapter pair"))?;
            Ok(Outcome::new())
        };
        certify("qwen export peft", &Invocation::new, &run, Bound::ONE_STEP);
        let _ = std::fs::remove_dir_all(&out);
        let mut asks = 0;
        let err = export_peft(adapter.to_str().unwrap(), &out, None, &mut || {
            asks += 1;
            asks < 3
        });
        assert_eq!(err.unwrap_err(), capability::failure::CANCELLED);
        assert!(!out.exists(), "a stopped export creates no directory");
        std::fs::remove_dir_all(&dir).ok();
    }
}
