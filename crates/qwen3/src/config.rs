// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Qwen3 decoder configuration + parameter layout.
//!
//! Qwen3 (0.6B reference): RMSNorm (no bias), RoPE (base 1e6, half-split), GQA
//! (`n_kv_heads < n_heads`), per-head QK-RMSNorm over `head_dim` applied to q/k
//! before RoPE, SwiGLU MLP, tied embeddings, **no** attention/MLP biases, and a
//! **decoupled `head_dim`** (e.g. hidden 1024 but 16 heads × 128 = 2048 ≠ 1024).

use serde_json::Value;

pub use model::adapter::device::LoraCfg;

#[derive(Clone, Debug, PartialEq)]
pub struct QwenConfig {
    pub vocab: u32,
    pub block_size: u32,
    pub n_layers: u32,
    pub d_model: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub d_ff: u32,
    pub rope_theta: f32,
    pub rms_eps: f32,
    /// HF `max_position_embeddings` (the checkpoint's trained RoPE extent),
    /// carried through for reference — NOT what sizes runtime buffers (that is
    /// `block_size`/the `t` an instance is loaded/built with; see
    /// `hf::decoder_config`'s doc comment on why `block_size` doesn't
    /// default to it). Defaults to `block_size` when absent from the source
    /// (HF `config.json` predating this field, or a brain checkpoint written
    /// before this field existed), so old checkpoints keep loading unchanged.
    pub max_position_embeddings: u32,
    pub tie_embeddings: bool,
    /// Per-head QK-RMSNorm on q/k before RoPE. `true` for Qwen3; `false` for
    /// Qwen2 (which has no QK-norm). Governs both the forward and `param_list`.
    pub qk_norm: bool,
    /// Bias on the q/k/v projections. `false` for Qwen3 (bias-free); `true` for
    /// Qwen2 (q/k/v carry a bias, o/gate/up/down do not).
    pub attn_bias: bool,
    /// RoPE frequency scaling (`model::rope_scaling`: linear, llama3, YaRN,
    /// explicit factors). `None` - every checkpoint that declares none - is
    /// plain RoPE, exactly the analytic `theta^(-2i/d)` schedule.
    pub rope_scaling: Option<model::rope_scaling::RopeScaling>,
    /// `Some` selects LoRA fine-tuning (frozen base + adapters); `None` is a
    /// full (all-parameter) model.
    pub lora: Option<LoraCfg>,
    /// The attention logit scale: the standard `1/sqrt(head_dim)`, or muP's
    /// `1/head_dim` for a model initialized under muP
    /// ([`model::init_spec::InitSpec::attention_scale`]). The training forward
    /// and backward, the cached decode and the paged engine apply it (the
    /// rotated queries times `1/sqrt(head_dim)`); the GGUF and NPU exports
    /// refuse it by name ([`Self::check_standard_attention`]).
    pub attention_scale: model::init_spec::AttentionScale,
    /// Hierarchical residual streams ([`model::hires`]): `Some(outer)` carries the residual stream, the embedding,
    /// the final norm and the head `outer` wide while every sublayer computes at `d_model`, reading the stream through
    /// a norm and a `[d_model, outer]` projection and writing back through a norm on its output and an
    /// `[outer, d_model]` projection. `None` is the one-width decoder. The training forward and backward, the cached
    /// decode (steps, chunked prefill, a decode-only build) and the `transformers` export (brain's
    /// `hires_outer_width` beside the stream tensors, read back by [`crate::hf::decoder_config`]) implement it; the
    /// paged engine, LoRA, quantized boundaries and tiers, pipeline stages and the GGUF and NPU exports refuse it by
    /// name ([`Self::check_one_residual_width`]).
    pub hires: Option<u32>,
}

/// A saved adapter of this family carries the `"qwen"` tag on its card ([`model::adapter::file::save_model_adapter`]).
impl model::adapter::file::AdapterFamily for QwenConfig {
    const FAMILY: &'static str = "qwen";

    fn adapter(&self) -> Option<&LoraCfg> {
        self.lora.as_ref()
    }
}

impl QwenConfig {
    /// A tiny config for tests / gradient checks. Exercises GQA (4 q / 2 kv
    /// heads, group 2), a decoupled `head_dim` (8, vs d_model/n_heads = 4),
    /// QK-norm, RoPE-base, SwiGLU and the tied head.
    pub fn tiny() -> QwenConfig {
        QwenConfig {
            vocab: 23,
            block_size: 12,
            n_layers: 2,
            d_model: 16,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            d_ff: 32,
            rope_theta: 1.0e6,
            rms_eps: 1e-6,
            max_position_embeddings: 12,
            tie_embeddings: true,
            qk_norm: true,
            attn_bias: false,
            lora: None,
            rope_scaling: None,
            attention_scale: Default::default(),
            hires: Default::default(),
        }
    }

    /// [`Self::tiny`] at dims the INT8/W4A8 tiers can actually take.
    ///
    /// `model::int8::quantize_weight` scales a weight per `model::int8::GROUP`
    /// (32) elements of its contraction axis, so every quantized linear's `k`
    /// must be a whole number of groups. `tiny`'s `d_model = 16` is not, and
    /// `tiny` is shared by ~100 fp32 tests and the gradient checker, none of
    /// which should pay a bigger fixture for a constraint only the quantized
    /// tiers have. This raises exactly the three widths that ARE a quantized
    /// `k` - `d_model` (q/k/v-proj, gate, up), `q_dim` (o_proj) and `d_ff`
    /// (down) - to 64 / 32 / 96, keeping all four of `d_model`, `q_dim`,
    /// `kv_dim` and `d_ff` mutually DISTINCT so a transpose between any two
    /// still cannot hide (lesson #4), and leaves everything else `tiny`'s.
    pub fn tiny_i8() -> QwenConfig {
        QwenConfig { d_model: 64, d_ff: 96, ..QwenConfig::tiny() }
    }

    /// The published Qwen3-0.6B shape (from its `config.json`). Like every
    /// preset here, `block_size` and `max_position_embeddings` are the preset's
    /// own training extent (1024), not the checkpoint's 40960: a model built
    /// from a preset is trained at that length, and an import reads the
    /// checkpoint's extent from its `config.json` instead.
    pub fn qwen3_0_6b() -> QwenConfig {
        QwenConfig {
            vocab: 151936,
            block_size: 1024,
            n_layers: 28,
            d_model: 1024,
            n_heads: 16,
            n_kv_heads: 8,
            head_dim: 128,
            d_ff: 3072,
            rope_theta: 1.0e6,
            rms_eps: 1e-6,
            max_position_embeddings: 1024,
            tie_embeddings: true,
            qk_norm: true,
            attn_bias: false,
            lora: None,
            rope_scaling: None,
            attention_scale: Default::default(),
            hires: Default::default(),
        }
    }

    /// The published Qwen3-1.7B shape (from its `config.json`) — the text
    /// decoder used by Qwen3-ASR (`hidden_size` 2048, 28 layers, GQA 16/8,
    /// `head_dim` 128 so `q_dim` 2048, SwiGLU `d_ff` 6144, tied, θ 1e6).
    pub fn qwen3_1_7b() -> QwenConfig {
        QwenConfig {
            vocab: 151936,
            block_size: 1024,
            n_layers: 28,
            d_model: 2048,
            n_heads: 16,
            n_kv_heads: 8,
            head_dim: 128,
            d_ff: 6144,
            rope_theta: 1.0e6,
            rms_eps: 1e-6,
            max_position_embeddings: 1024,
            tie_embeddings: true,
            qk_norm: true,
            attn_bias: false,
            lora: None,
            rope_scaling: None,
            attention_scale: Default::default(),
            hires: Default::default(),
        }
    }

    /// The published Qwen3-4B shape (from its `config.json`) — the text encoder
    /// used by Z-Image and FLUX.2 (`hidden_size` 2560, 36 layers, GQA 32/8,
    /// `head_dim` 128 so `q_dim` 4096 ≠ 2560, SwiGLU `d_ff` 9728, tied).
    pub fn qwen3_4b() -> QwenConfig {
        QwenConfig {
            vocab: 151936,
            block_size: 1024,
            n_layers: 36,
            d_model: 2560,
            n_heads: 32,
            n_kv_heads: 8,
            head_dim: 128,
            d_ff: 9728,
            rope_theta: 1.0e6,
            rms_eps: 1e-6,
            max_position_embeddings: 1024,
            tie_embeddings: true,
            qk_norm: true,
            attn_bias: false,
            lora: None,
            rope_scaling: None,
            attention_scale: Default::default(),
            hires: Default::default(),
        }
    }


    /// The published Qwen3-8B shape (from its `config.json`) — the text encoder
    /// used by FLUX.2 Klein 9B (`hidden_size` 4096, 36 layers, GQA 32/8,
    /// `head_dim` 128, SwiGLU `d_ff` 12288, untied `lm_head`).
    pub fn qwen3_8b() -> QwenConfig {
        QwenConfig {
            vocab: 151936,
            block_size: 1024,
            n_layers: 36,
            d_model: 4096,
            n_heads: 32,
            n_kv_heads: 8,
            head_dim: 128,
            d_ff: 12288,
            rope_theta: 1.0e6,
            rms_eps: 1e-6,
            max_position_embeddings: 1024,
            tie_embeddings: false,
            qk_norm: true,
            attn_bias: false,
            lora: None,
            rope_scaling: None,
            attention_scale: Default::default(),
            hires: Default::default(),
        }
    }

    /// Vicuna-1.5-13B's decoder half - a LLaMA-2-13B fine-tune with **no**
    /// architecture changes: 40 layers, `hidden_size` 5120, 40 attention heads,
    /// `num_key_value_heads` 40 (plain MHA, unlike Qwen3's GQA), `head_dim` 128
    /// (5120/40), SwiGLU `intermediate_size` 13824, RoPE base 10000 (no
    /// `rope_scaling`), `rms_norm_eps` 1e-5, `max_position_embeddings` 4096,
    /// untied `lm_head`, no QK-norm, no attention bias. Read off the real
    /// `meta-llama/Llama-2-13b-hf` `config.json` (mirrored, ungated, at
    /// `NousResearch/Llama-2-13b-hf`) - vocab 32000 matches `data::llama_bpe`'s
    /// SentencePiece byte-fallback tokenizer.
    pub fn llama2_13b() -> QwenConfig {
        QwenConfig {
            vocab: 32000,
            block_size: 4096,
            n_layers: 40,
            d_model: 5120,
            n_heads: 40,
            n_kv_heads: 40,
            head_dim: 128,
            d_ff: 13824,
            rope_theta: 10000.0,
            rms_eps: 1e-5,
            max_position_embeddings: 4096,
            tie_embeddings: false,
            qk_norm: false,
            attn_bias: false,
            lora: None,
            rope_scaling: None,
            attention_scale: Default::default(),
            hires: Default::default(),
        }
    }

    /// Apply derived defaults (head_dim = d_model/n_heads when unset).
    pub fn with_defaults(mut self) -> Self {
        if self.head_dim == 0 {
            self.head_dim = self.d_model / self.n_heads;
        }
        self
    }

    /// Query projection width = `n_heads * head_dim` (may differ from d_model).
    pub fn q_dim(&self) -> u32 {
        self.n_heads * self.head_dim
    }
    /// Key/Value projection width = `n_kv_heads * head_dim`.
    pub fn kv_dim(&self) -> u32 {
        self.n_kv_heads * self.head_dim
    }
    /// Query heads per kv head (GQA grouping factor).
    pub fn group(&self) -> u32 {
        self.n_heads / self.n_kv_heads
    }
    /// The lm_head parameter name (tied -> the embedding table).
    pub fn head_weight(&self) -> &'static str {
        if self.tie_embeddings {
            "tok.weight"
        } else {
            "lm_head.weight"
        }
    }

    /// This config's scaled per-channel inverse-frequency table and its
    /// attention-magnitude factor, or `None` when `rope_scaling` is unset -
    /// the plain analytic RoPE path. Qwen rotates the full `head_dim`, so
    /// the table is `head_dim / 2` long, one entry per `(cos, sin)` pair.
    pub fn rope_table(&self) -> Option<(Vec<f32>, f32)> {
        self.rope_scaling.as_ref().map(|s| s.inv_freq(self.head_dim, self.rope_theta))
    }

    pub fn to_json(&self) -> Value {
        let mut v = serde_json::json!({
            "model": "qwen",
            "vocab_size": self.vocab, "block_size": self.block_size, "n_layers": self.n_layers,
            "d_model": self.d_model, "n_heads": self.n_heads, "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim, "d_ff": self.d_ff,
            "rope_theta": self.rope_theta, "rms_norm_eps": self.rms_eps,
            "max_position_embeddings": self.max_position_embeddings,
            "tie_word_embeddings": self.tie_embeddings,
            "qk_norm": self.qk_norm, "attention_bias": self.attn_bias
        });
        // A LoRA checkpoint must round-trip its adapter shape, or `param_list()`
        // rebuilds without the `.lora_a`/`.lora_b` names on load and the trained
        // adapters are silently dropped (see crates/qwen3/tests/it/lora_roundtrip.rs).
        if let Some(l) = &self.lora {
            v["lora"] = l.to_json();
        }
        if let Some(scaling) = &self.rope_scaling {
            v["rope_scaling"] = scaling.to_config();
        }
        // Written only when not the standard scale, so every other checkpoint's header is what it always was.
        if self.attention_scale != model::init_spec::AttentionScale::default() {
            v["attention_scale"] = serde_json::to_value(self.attention_scale).expect("a unit enum serializes");
        }
        if let Some(outer) = self.hires {
            v["hires_outer_width"] = outer.into();
        }
        v
    }

    /// The width of the residual stream, the embedding, the final norm and the head: [`Self::hires`]'s outer width,
    /// else `d_model`.
    pub fn residual_width(&self) -> u32 {
        self.hires.unwrap_or(self.d_model)
    }

    /// HiRes's read/write shape ([`model::hires::Shape`]), when the config opts in.
    pub fn hires_shape(&self) -> Option<model::hires::Shape> {
        self.hires.map(|outer| model::hires::Shape { outer: outer as usize, inner: self.d_model as usize, eps: f64::from(self.rms_eps) })
    }

    /// Refuses a configuration whose `path` assumes one residual width: HiRes streams are implemented by the
    /// training forward and backward, the cached decode and the `transformers` export only.
    pub fn check_one_residual_width(&self, path: &str) -> Result<(), String> {
        match self.hires {
            None => Ok(()),
            Some(outer) => Err(format!(
                "{path}: this checkpoint carries HiRes residual streams ({outer} wide around a {}-wide model, `hires_outer_width`), which {path} does not implement; they are implemented by the training forward and backward, the cached decode and the transformers export only",
                self.d_model
            )),
        }
    }

    /// The query factor the training forward applies after RoPE so the attention kernels' `1/sqrt(head_dim)`
    /// becomes [`Self::attention_scale`]; `None` at the standard scale, where nothing is dispatched.
    pub fn query_factor(&self) -> Option<f32> {
        self.attention_scale.query_factor(self.head_dim)
    }

    /// Refuses a configuration whose attention `path` (an export to a runtime with no such setting) does not apply:
    /// muP's `1/head_dim` logit scale is applied by brain's training forward and backward, cached decode and paged
    /// engine, and a path that attends at `1/sqrt(head_dim)` would compute a different model.
    pub fn check_standard_attention(&self, path: &str) -> Result<(), String> {
        match self.attention_scale {
            model::init_spec::AttentionScale::InvSqrtHeadDim => Ok(()),
            model::init_spec::AttentionScale::InvHeadDim => Err(format!(
                "{path}: this checkpoint attends with muP's 1/head_dim logit scale (`attention_scale: inv_head_dim`), which {path} does not apply; brain's own training, decode and serving paths apply it"
            )),
        }
    }

    /// The `hires_outer_width` a brain checkpoint header declares (absent: one width), refusing a value that is not a
    /// positive integer.
    pub(crate) fn hires_of(c: &Value) -> Result<Option<u32>, String> {
        match c.get("hires_outer_width") {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v.as_u64().filter(|&w| w > 0 && w <= u64::from(u32::MAX)).map(|w| Some(w as u32)).ok_or_else(|| format!("config: hires_outer_width {v} is not a positive width")),
        }
    }

    /// The `attention_scale` a brain checkpoint header declares (absent: the standard scale), refusing a value this
    /// decoder does not know.
    fn attention_scale_of(c: &Value) -> Result<model::init_spec::AttentionScale, String> {
        match c.get("attention_scale") {
            None | Some(Value::Null) => Ok(model::init_spec::AttentionScale::default()),
            Some(v) => serde_json::from_value(v.clone()).map_err(|_| format!("config: attention_scale {v} is not one of \"inv_sqrt_head_dim\", \"inv_head_dim\"")),
        }
    }

    /// Every JSON key [`Self::from_json`] must find to read this config's real
    /// SHAPE (param counts, FLOPs, tensor sizes) rather than silently
    /// substitute an unrelated hardcoded default for it - see that
    /// function's own `g`/`gf` closures, which do exactly that for any
    /// absent key with no warning. Deliberately excludes
    /// `max_position_embeddings` (documented on that field as legitimately
    /// absent from an old checkpoint, defaulting to `block_size`) and the
    /// boolean/optional fields (`tie_word_embeddings`, `qk_norm`,
    /// `attention_bias`, `lora`), whose defaults are small, sensible,
    /// Qwen3-shaped fallbacks - not a silently-wrong shape parameter the way
    /// a missing `vocab_size` defaulting to `23` is.
    pub const SHAPE_KEYS: &'static [&'static str] =
        &["vocab_size", "block_size", "n_layers", "d_model", "n_heads", "n_kv_heads", "head_dim", "d_ff", "rope_theta", "rms_norm_eps"];

    /// Which of [`Self::SHAPE_KEYS`] `c` is missing - empty means
    /// [`Self::from_json`] on `c` reads `c`'s real shape, not a default
    /// standing in for it.
    pub fn missing_shape_keys(c: &Value) -> Vec<&'static str> {
        Self::SHAPE_KEYS.iter().filter(|k| c.get(**k).is_none()).copied().collect()
    }

    /// [`Self::from_json`], but refuses a config that would silently default
    /// any shape-defining key instead of reading it - the gap that let a
    /// config spelling the vocab key `"vocab"` instead of `"vocab_size"` get
    /// silently priced as `vocab=23` with `brain perf flops`/`brain models
    // perf-number: quotes the tool's output text for the bug it describes, not a result
    /// profile` reporting "100% covered, exact" for the wrong model. Every
    /// caller that prices or serves a REAL checkpoint (as opposed to
    /// building a synthetic `tiny()`-style config by hand, which has no JSON
    /// to mismatch against) should call this, not `from_json` directly.
    pub fn from_json_checked(c: &Value) -> Result<QwenConfig, String> {
        model::rope_scaling::RopeScaling::from_config(&c["rope_scaling"]).map_err(|e| format!("config: {e}"))?;
        Self::attention_scale_of(c)?;
        Self::hires_of(c)?;
        let missing = Self::missing_shape_keys(c);
        if !missing.is_empty() {
            return Err(format!(
                "config is missing shape key(s) {missing:?} - from_json would silently substitute an unrelated default for each rather than this checkpoint's real value"
            ));
        }
        Ok(Self::from_json(c))
    }

    /// The config of the checkpoint `reader` has open, read from what that
    /// format declares: a GGUF's KV metadata
    /// ([`crate::gguf_import::config_from_gguf`]) or a brain checkpoint's
    /// header ([`Self::from_json_checked`]). A Hugging Face directory keeps
    /// its config in a `config.json` the reader does not see; that is read
    /// with [`crate::hf::decoder_config`].
    pub fn from_reader(reader: &checkpoint::weightio::WeightReader) -> Result<QwenConfig, String> {
        if let Some(mg) = reader.gguf() {
            return crate::gguf_import::config_from_gguf(mg);
        }
        let header = reader.config();
        if header.is_null() {
            return Err("checkpoint has no config header - a Hugging Face directory's config.json is read with qwen3::hf::decoder_config".into());
        }
        Self::from_json_checked(&header)
    }

    pub fn from_json(c: &Value) -> QwenConfig {
        let g = |k: &str, d: u32| c[k].as_u64().map(|v| v as u32).unwrap_or(d);
        let gf = |k: &str, d: f32| c[k].as_f64().map(|v| v as f32).unwrap_or(d);
        let block_size = g("block_size", 12);
        // An unimplemented scaling type is refused by `from_json_checked`;
        // this unchecked reader (hand-built and test configs) panics on one
        // rather than silently running unscaled.
        let rope_scaling = model::rope_scaling::RopeScaling::from_config(&c["rope_scaling"]).unwrap_or_else(|e| panic!("qwen config: {e}"));
        QwenConfig {
            vocab: g("vocab_size", 23),
            block_size,
            n_layers: g("n_layers", 2),
            d_model: g("d_model", 16),
            n_heads: g("n_heads", 4),
            n_kv_heads: g("n_kv_heads", 2),
            head_dim: g("head_dim", 8),
            d_ff: g("d_ff", 32),
            rope_theta: gf("rope_theta", 1.0e6),
            rms_eps: gf("rms_norm_eps", 1e-6),
            // Absent on brain checkpoints written before this field existed —
            // default to `block_size` so those keep loading unchanged.
            max_position_embeddings: g("max_position_embeddings", block_size),
            tie_embeddings: c["tie_word_embeddings"].as_bool().unwrap_or(true),
            // Qwen3 default (QK-norm on, bias-free); a Qwen2 loader sets these.
            qk_norm: c["qk_norm"].as_bool().unwrap_or(true),
            attn_bias: c["attention_bias"].as_bool().unwrap_or(false),
            lora: c.get("lora").and_then(|l| l.as_object()).map(LoraCfg::from_json),
            rope_scaling,
            // Refused by `from_json_checked`; this unchecked reader panics on an unknown scale rather than run another.
            attention_scale: Self::attention_scale_of(c).unwrap_or_else(|e| panic!("qwen {e}")),
            hires: Self::hires_of(c).unwrap_or_else(|e| panic!("qwen {e}")),
        }
        .with_defaults()
    }

    /// Qwen2 shape helper: QK-norm **off**, qkv **bias on** (the deltas vs Qwen3).
    /// `head_dim = d_model / n_heads`. Used by FastVLM's decoder.
    pub fn qwen2(vocab: u32, n_layers: u32, d_model: u32, n_heads: u32, n_kv_heads: u32, d_ff: u32, tie: bool) -> QwenConfig {
        QwenConfig {
            vocab,
            block_size: 2048,
            n_layers,
            d_model,
            n_heads,
            n_kv_heads,
            head_dim: d_model / n_heads,
            d_ff,
            max_position_embeddings: 2048,
            rope_theta: 1.0e6,
            rms_eps: 1e-6,
            tie_embeddings: tie,
            qk_norm: false,
            attn_bias: true,
            lora: None,
            rope_scaling: None,
            attention_scale: Default::default(),
            hires: Default::default(),
        }
    }

    /// `Qwen2-0.5B` (FastVLM-0.5B decoder).
    pub fn qwen2_0_5b() -> QwenConfig {
        Self::qwen2(151936, 24, 896, 14, 2, 4864, true)
    }
    /// `Qwen2-1.5B` (FastVLM-1.5B decoder).
    pub fn qwen2_1_5b() -> QwenConfig {
        Self::qwen2(151936, 28, 1536, 12, 2, 8960, true)
    }
    /// `Qwen2-7B` (FastVLM-7B decoder; untied head, vocab 152064).
    pub fn qwen2_7b() -> QwenConfig {
        Self::qwen2(152064, 28, 3584, 28, 4, 18944, false)
    }

    /// Parameter list: `(name, numel)`. With LoRA, targeted projections become a
    /// frozen base + trainable `A`/`B` adapters (see [`crate::model`]).
    pub fn param_list(&self) -> Vec<(String, usize)> {
        let d = self.d_model as usize;
        let ff = self.d_ff as usize;
        let v = self.vocab as usize;
        let hq = self.q_dim() as usize;
        let hkv = self.kv_dim() as usize;
        let hd = self.head_dim as usize;

        // The embedding, final norm and head are the residual stream's width.
        let w = self.residual_width() as usize;
        let mut out: Vec<(String, usize)> = vec![("tok.weight".to_string(), v * w)];
        // A linear `[out, in]` either as a plain trainable weight, or (LoRA on a
        // targeted leaf) as a frozen base + A[r,in] + B[out,r] adapters.
        let lin = |out_v: &mut Vec<(String, usize)>, name: String, leaf: &str, o: usize, i: usize| {
            let lora_here = self.lora.as_ref().is_some_and(|l| l.targets_leaf(leaf));
            if lora_here {
                out_v.push((name.clone(), o * i)); // frozen base
                if let Some(l) = &self.lora {
                    out_v.extend(l.param_list(&name, o, i));
                }
            } else {
                out_v.push((name, o * i));
            }
        };

        for l in 0..self.n_layers {
            let p = |s: &str| format!("blocks.{l}.{s}");
            out.push((p("ln1.weight"), d));
            lin(&mut out, p("attn.wq.weight"), "wq", hq, d);
            lin(&mut out, p("attn.wk.weight"), "wk", hkv, d);
            lin(&mut out, p("attn.wv.weight"), "wv", hkv, d);
            if self.attn_bias {
                // Qwen2: q/k/v projections carry a bias (o/gate/up/down do not).
                out.push((p("attn.wq.bias"), hq));
                out.push((p("attn.wk.bias"), hkv));
                out.push((p("attn.wv.bias"), hkv));
            }
            if self.qk_norm {
                out.push((p("attn.q_norm.weight"), hd));
                out.push((p("attn.k_norm.weight"), hd));
            }
            lin(&mut out, p("attn.wo.weight"), "wo", d, hq);
            out.push((p("ln2.weight"), d));
            lin(&mut out, p("mlp.gate.weight"), "gate", ff, d);
            lin(&mut out, p("mlp.up.weight"), "up", ff, d);
            lin(&mut out, p("mlp.down.weight"), "down", d, ff);
            if let Some(shape) = self.hires_shape() {
                out.extend(model::hires::param_list(&p("hires_attn."), shape));
                out.extend(model::hires::param_list(&p("hires_mlp."), shape));
            }
        }
        out.push(("norm.weight".to_string(), w));
        if !self.tie_embeddings {
            out.push(("lm_head.weight".to_string(), v * w));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pinned against the real `meta-llama/Llama-2-13b-hf` `config.json`:
    /// `hidden_size` 5120, `num_hidden_layers` 40, 40 attention heads, 40
    /// key/value heads (plain MHA), `intermediate_size` 13824, `rms_norm_eps`
    /// 1e-5, `max_position_embeddings` 4096, `tie_word_embeddings` false,
    /// vocab 32000, no `rope_scaling` (base 10000).
    #[test]
    fn llama2_13b_matches_the_published_shape() {
        let c = QwenConfig::llama2_13b().with_defaults();
        assert_eq!(c.vocab, 32000);
        assert_eq!(c.n_layers, 40);
        assert_eq!(c.d_model, 5120);
        assert_eq!(c.n_heads, 40);
        assert_eq!(c.n_kv_heads, 40, "Vicuna/LLaMA-2 is plain MHA, not GQA");
        assert_eq!(c.head_dim, 128);
        assert_eq!(c.q_dim(), c.kv_dim(), "MHA: query and kv widths must match");
        assert_eq!(c.group(), 1, "MHA: one query head per kv head");
        assert_eq!(c.d_ff, 13824);
        assert_eq!(c.rope_theta, 10000.0);
        assert_eq!(c.rms_eps, 1e-5);
        assert_eq!(c.max_position_embeddings, 4096);
        assert!(!c.tie_embeddings, "LLaMA-2-13B has an untied lm_head");
        assert!(!c.qk_norm, "no QK-norm in the LLaMA-2 family");
        assert!(!c.attn_bias, "no attention bias in the LLaMA-2 family");
        assert_eq!(c.head_weight(), "lm_head.weight");

        // 1 embed + 40 layers x 9 (ln1, wq, wk, wv, wo, ln2, gate, up, down -
        // no qk_norm rows, no attn-bias rows) + norm + lm_head.
        let params = c.param_list();
        assert_eq!(params.len(), 1 + 40 * 9 + 1 + 1);
    }

    #[test]
    fn from_json_checked_accepts_a_real_to_json_round_trip() {
        let c = QwenConfig::tiny().to_json();
        assert!(QwenConfig::missing_shape_keys(&c).is_empty(), "to_json's own output must satisfy from_json_checked - anything else means the two have drifted apart");
        assert!(QwenConfig::from_json_checked(&c).is_ok());
    }

    #[test]
    fn from_json_checked_rejects_a_config_using_the_wrong_key_name() {
        // The real bug this guards: "vocab" instead of "vocab_size" reads as
        // present-but-irrelevant to `from_json`'s `c["vocab_size"]` lookup,
        // which silently falls back to its hardcoded default (23) rather
        // than erroring - exactly the gap that let a mis-keyed test fixture
        // get priced as a different model than the one it named.
        let c = serde_json::json!({
            "vocab": 16, "block_size": 32, "n_layers": 2, "d_model": 8,
            "n_heads": 2, "n_kv_heads": 1, "head_dim": 4,
        });
        let err = QwenConfig::from_json_checked(&c).expect_err("a config missing vocab_size/d_ff/rope_theta/rms_norm_eps must be refused");
        for key in ["vocab_size", "d_ff", "rope_theta", "rms_norm_eps"] {
            assert!(err.contains(key), "error {err:?} should name the missing key {key:?}");
        }
        // "vocab" is not one of from_json's real keys, so it must NOT be
        // reported as satisfied.
        assert!(!err.contains("\"vocab\","), "must not be fooled by the similarly-named but wrong key: {err:?}");
    }

    #[test]
    fn missing_shape_keys_does_not_flag_the_deliberately_optional_fields() {
        // max_position_embeddings (documented default: block_size) and the
        // boolean/optional fields must never appear in SHAPE_KEYS - their
        // defaults are legitimate, not a silent-wrong-shape footgun.
        for optional in ["max_position_embeddings", "tie_word_embeddings", "qk_norm", "attention_bias", "lora"] {
            assert!(!QwenConfig::SHAPE_KEYS.contains(&optional), "{optional:?} must stay optional, not become a hard requirement");
        }
    }

    #[test]
    fn rope_scaling_defaults_to_none_and_round_trips_absent_through_json() {
        let cfg = QwenConfig::tiny();
        assert!(cfg.rope_scaling.is_none(), "an unconfigured checkpoint must not silently opt into YaRN");
        let json = cfg.to_json();
        assert!(json.get("rope_scaling").is_none(), "a None rope_scaling must not serialize a key at all");
        let back = QwenConfig::from_json(&json);
        assert!(back.rope_scaling.is_none());
    }

    #[test]
    fn rope_scaling_yarn_parses_from_config_json_and_round_trips() {
        let mut cfg = QwenConfig::tiny();
        cfg.rope_scaling = Some(model::rope_scaling::RopeScaling::Yarn(model::yarn::YarnConfig::new(4.0, 32768)));
        let json = cfg.to_json();
        assert_eq!(json["rope_scaling"]["rope_type"], "yarn");
        assert_eq!(json["rope_scaling"]["factor"], 4.0);
        assert_eq!(json["rope_scaling"]["original_max_position_embeddings"], 32768);

        let back = QwenConfig::from_json(&json);
        let Some(model::rope_scaling::RopeScaling::Yarn(y)) = back.rope_scaling else { panic!("rope_scaling must round-trip as yarn") };
        assert_eq!(y.factor, 4.0);
        assert_eq!(y.original_max_position_embeddings, 32768);
        assert_eq!(y.beta_fast, 32.0);
        assert_eq!(y.beta_slow, 1.0);
        assert_eq!(y.attention_factor, None);
    }

    #[test]
    fn a_linear_scaling_is_read_and_an_unknown_one_is_refused() {
        let with = |scaling: serde_json::Value| serde_json::json!({
            "vocab_size": 23, "block_size": 12, "n_layers": 2, "d_model": 16,
            "n_heads": 4, "n_kv_heads": 2, "head_dim": 8, "d_ff": 32,
            "rope_theta": 1.0e6, "rms_norm_eps": 1e-6, "rope_scaling": scaling,
        });
        let linear = QwenConfig::from_json_checked(&with(serde_json::json!({"type": "linear", "factor": 4.0}))).unwrap();
        assert_eq!(linear.rope_scaling, Some(model::rope_scaling::RopeScaling::Linear { factor: 4.0 }));
        let e = QwenConfig::from_json_checked(&with(serde_json::json!({"type": "dynamic", "factor": 4.0}))).unwrap_err();
        assert!(e.contains("dynamic"), "{e}");
    }

    #[test]
    fn rope_table_is_none_by_default_and_some_shaped_correctly_when_set() {
        let cfg = QwenConfig::tiny();
        assert!(cfg.rope_table().is_none());

        let mut scaled = cfg.clone();
        scaled.rope_scaling = Some(model::rope_scaling::RopeScaling::Yarn(model::yarn::YarnConfig::new(4.0, 16)));
        let (inv_freq, attention_factor) = scaled.rope_table().expect("rope_scaling set -> Some");
        assert_eq!(inv_freq.len(), (scaled.head_dim / 2) as usize);
        assert!(attention_factor > 1.0, "factor=4.0 must produce an attention_factor > 1.0, got {attention_factor}");
    }

    /// A checkpoint's config is written with `to_json` and read back with
    /// `from_json`; anything the pair loses is a different model on reload.
    #[test]
    fn json_roundtrip_is_identity() {
        let mut scaled = QwenConfig::qwen2_1_5b();
        scaled.rope_scaling = Some(model::rope_scaling::RopeScaling::Linear { factor: 4.0 });
        let mut lora = QwenConfig::tiny();
        lora.lora = Some(LoraCfg::new(4, 8.0, vec!["q".into(), "v".into()]));
        for cfg in [
            QwenConfig::tiny(),
            QwenConfig::tiny_i8(),
            QwenConfig::qwen3_0_6b(),
            QwenConfig::qwen3_8b(),
            QwenConfig::llama2_13b(),
            QwenConfig::qwen2_0_5b(),
            QwenConfig::qwen2_7b(),
            scaled,
            lora,
        ] {
            assert_eq!(QwenConfig::from_json_checked(&cfg.to_json()).unwrap(), cfg);
        }
    }
}
