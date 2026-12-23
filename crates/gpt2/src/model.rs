// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Dense GPT decoder Transformer (nanogpt parity), forward + backprop as WGSL
//! compute dispatches. Shares the engine with the MoE/PID models (`gpu_core`,
//! `paramstore`, `optim`, `kernels`).
//!
//! Architecture (pre-norm, matches nanogpt `GPT`; dropout disabled):
//!   x = tok_emb[idx] + pos_emb[pos]
//!   per block: h = LN1(x); x += Wo·MHA(h) ;  h = LN2(x); x += proj·GELU(fc·h)
//!   logits = tok_emb^T · LN_f(x)           // over vocab; the head has no bias
//!   loss   = cross-entropy (ignore_index = IGNORE), so masked datasets work.
//!
//! The output head is **tied** to the token embedding, as in GPT-2 and nanogpt:
//! `tok.weight` is both the embedding table and the head, and there is no
//! `lm_head.weight`. The backward writes the head's gradient into `tok.weight`'s
//! gradient first (`matmul_dw` adds into the buffer), then the embedding scatter
//! (`emb_bwd`) adds onto it, the same order `qwen3` uses for its tied head. A
//! pipeline stage that only heads therefore holds `tok.weight` too, and the
//! pipeline sums the table's gradient across its two holders
//! ([`model::Shardable::replicated_params`]). A checkpoint saved when the head
//! was a separate tensor is refused on load ([`reject_untied_head`]).
//!
//! Difference vs nanogpt, intentional and documented: GELU uses the tanh
//! approximation (see `kernels/wgsl/gelu.wgsl`).

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use serde_json::Value;

use gpu_core::{f, Gpu, Step};
use model::ops::{DenseRows, LayerNormGrad, NormRows, Ops, Weight};
use model::saved::{Residuals, SavedPolicy};
use model::streamed::StreamedStore;
use model::segmented::SegmentedPass;
use optim::Optim;
use paramstore::ParamStore;
pub use model::Shard;

/// The parameter subset a shard holds. A whole shard returns `cfg.param_list()`
/// verbatim; a partial shard keeps only its layers' weights, plus tok/pos
/// embeddings when it embeds, the final norm when it heads, and `tok.weight` when it
/// embeds or heads (the tied head reads the embedding table).
fn shard_param_list(cfg: &GptConfig, shard: &Shard) -> Vec<(String, usize)> {
    let full = cfg.param_list();
    if shard.is_whole(cfg.n_layers as usize) {
        return full;
    }
    full.into_iter()
        .filter(|(name, _)| {
            if let Some(rest) = name.strip_prefix("blocks.") {
                let l: usize = rest.split('.').next().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
                return shard.owns(l);
            }
            match name.as_str() {
                "tok.weight" => shard.embed || shard.head,
                "pos.weight" => shard.embed,
                "ln.weight" | "ln.bias" => shard.head,
                _ => false,
            }
        })
        .collect()
}

/// Name the tensor an older checkpoint carried for the head before it was tied to the embedding.
const UNTIED_HEAD: &str = "lm_head.weight";

/// Refuse a checkpoint that still carries a separate head. The tied model has nowhere to put it, and loading
/// anyway would drop a trained tensor silently and serve a different function than the one that was saved.
/// There is no conversion: the saved embedding and head differ, and neither is the tied table.
fn reject_untied_head(src: &dyn checkpoint::TensorSource) -> Result<(), String> {
    if src.numel(UNTIED_HEAD).is_some() {
        return Err(format!(
            "the checkpoint carries its own `{UNTIED_HEAD}`, but this model ties the output head to `tok.weight` (as GPT-2 does); \
             a checkpoint saved with an untied head cannot be loaded, retrain it or load one saved after the head was tied"
        ));
    }
    Ok(())
}

/// Cross-entropy ignore index (masked target positions). The data loader emits
/// `-1` as `i32`; reinterpreted as `u32` that is exactly this value.
pub const IGNORE: u32 = 0xFFFF_FFFF;

// ---- kernel indices (order matches INDEXED_PIPELINES) ----
const EMBED: usize = 0;
const POS_ADD: usize = 1;
const BIAS_ADD: usize = 2;
const BIAS_GRAD: usize = 3;
const ATTN_SCORES: usize = 4;
const ATTN_SOFTMAX: usize = 5;
const ATTN_APPLY: usize = 6;
const GELU: usize = 7;
const GELU_BWD: usize = 8;
const CE_VALUE: usize = 9;
#[allow(dead_code)]
const CE_GRAD: usize = 10;
const MATMUL_DX: usize = 11;
const MATMUL_DW: usize = 12;
const ATTN_DSCORES: usize = 13;
const ATTN_DV: usize = 14;
const ATTN_DQ: usize = 15;
const ATTN_DK: usize = 16;
const POS_BWD: usize = 17;
const EMB_BWD: usize = 18;
const ADD2: usize = 19;
const GRADNORM_SQ: usize = 20;
const GRAD_SCALE: usize = 21;
const ADAMW: usize = 22;
const CLIP_COEF: usize = 23;
const GRAD_SCALE_BUF: usize = 24;
const MATMUL_DX_REG: usize = 25;
const MATMUL_DW_REG: usize = 26;
const CE_STATS: usize = 27;
const CE_GRAD_STATS: usize = 28;
// Incremental KV-cache decode kernels (single new token vs the growing cache).
const ATTN_DECODE_SCORES: usize = 29;
const DECODE_SOFTMAX: usize = 30;
const ATTN_DECODE_APPLY: usize = 31;
const KV_APPEND: usize = 32;
// Vocab-tiled embedding gather (`model::block::vocab_tiles_on` + this kernel):
// each dispatch binds only a slice of `tok.weight`, so a `[vocab, d_model]`
// table larger than the device's max storage-binding size can still be
// gathered, the same pattern `qwen3::model`'s `embed_tiled` uses. Appended, so
// every index above is unchanged.
const EMBED_TILE: usize = 35;
// Cooperative one-workgroup-per-row attn_bwd_dscores (M5.2): thread t no
// longer owns the whole query row t (Op::AttnBwdDScores, see
// `dscores_kernel`). Appended, so every index above is unchanged.
const ATTN_BWD_DSCORES_ROWS: usize = 36;
// Per-row CE-gradient scale (`model::lossw::WeightedCe::hook`, self-improve
// P9) - `Batch::LmWeighted` opt-in only (`enable_weighted_loss`). Appended
// here (and only here) is the whole opt-in: an instance that never calls
// `enable_weighted_loss` never pushes this step and pays no extra dispatch.
const SCALE_ROW: usize = 37;

/// `rows` LayerNorm rows of `d`: GPT-2 normalises at `layer_norm_epsilon = 1e-5`.
fn ln_rows(d: u32, rows: u32) -> NormRows {
    NormRows { dim: d, rows, eps: 1e-5 }
}

/// The kernels this model dispatches by index (every slot constant above is a position in this list). [`PIPELINES`]
/// is this table followed by the shared façade's set, which the linears run through.
const INDEXED_PIPELINES: &[(&str, &str)] = &[
    ("embed", kernels::EMBED),
    ("pos_add", kernels::POS_ADD),
    ("bias_add", kernels::BIAS_ADD),
    ("bias_grad", kernels::BIAS_GRAD),
    ("attn_scores", kernels::ATTN_SCORES),
    ("attn_softmax", kernels::ATTN_SOFTMAX),
    ("attn_apply", kernels::ATTN_APPLY),
    ("gelu", kernels::GELU),
    ("gelu_bwd", kernels::GELU_BWD),
    ("ce_value_masked", kernels::CE_VALUE_MASKED),
    ("ce_grad_masked", kernels::CE_GRAD_MASKED),
    ("matmul_dx", kernels::MATMUL_DX),
    ("matmul_dw", kernels::MATMUL_DW),
    ("attn_bwd_dscores", kernels::ATTN_BWD_DSCORES),
    ("attn_bwd_dv", kernels::ATTN_BWD_DV),
    ("attn_bwd_dq", kernels::ATTN_BWD_DQ),
    ("attn_bwd_dk", kernels::ATTN_BWD_DK),
    ("pos_bwd", kernels::POS_BWD),
    ("emb_bwd", kernels::EMB_BWD),
    ("add2", kernels::ADD2),
    ("gradnorm_sq", kernels::GRADNORM_SQ),
    ("grad_scale", kernels::GRAD_SCALE),
    ("adamw", kernels::ADAMW),
    ("clip_coef", kernels::CLIP_COEF),
    ("grad_scale_buf", kernels::GRAD_SCALE_BUF),
    ("matmul_dx_reg", kernels::MATMUL_DX_REG),
    ("matmul_dw_reg", kernels::MATMUL_DW_REG),
    ("ce_stats", kernels::CE_STATS),
    ("ce_grad_stats", kernels::CE_GRAD_STATS),
    ("attn_decode_scores", kernels::ATTN_DECODE_SCORES),
    ("decode_softmax", kernels::DECODE_SOFTMAX),
    ("attn_decode_apply", kernels::ATTN_DECODE_APPLY),
    ("kv_append", kernels::KV_APPEND),
    // Cooperative grad-norm (optimiser): `gradnorm_part` + `clip_coef_wg` replace
    // the single-threaded `gradnorm_sq`/`clip_coef` walk. `optim::Optim` resolves
    // them BY NAME, so appending them here (and only here) is the whole opt-in.
    ("gradnorm_part", kernels::GRADNORM_PART),
    ("clip_coef_wg", kernels::CLIP_COEF_WG),
    ("embed_tile", kernels::EMBED_TILE),
    ("attn_bwd_dscores_rows", kernels::ATTN_BWD_DSCORES_ROWS),
    ("scale_row", kernels::SCALE_ROW),
    // Narrow boundary residuals (`model::saved::Residuals`), resolved by name.
    ("pack_bf16", kernels::PACK_BF16),
    ("unpack_bf16", kernels::UNPACK_BF16),
    ("pack_fp8_rows", kernels::PACK_FP8_ROWS),
    ("unpack_fp8_rows", kernels::UNPACK_FP8_ROWS),
    // A layer-streamed full fine-tune's device side (`model::ops::store_device_kernels`; `gradnorm_part` is above).
    ("copy_cols", kernels::COPY_COLS),
    ("gradnorm_part_bf16", kernels::GRADNORM_PART_BF16),
];

/// Every kernel a `Gpu` running the model registers: [`INDEXED_PIPELINES`], then what [`Ops`] resolves by name. Every
/// linear runs through [`Ops::linear`] and every LayerNorm through [`Ops::layernorm`] / [`Ops::layernorm_bwd`]; a
/// kernel is compiled on its first dispatch, so the façade kernels the model never runs cost nothing. Each name once,
/// [`INDEXED_PIPELINES`]' spelling first.
pub static PIPELINES: std::sync::LazyLock<Vec<(&'static str, &'static str)>> = std::sync::LazyLock::new(|| {
    let mut list = INDEXED_PIPELINES.to_vec();
    model::ops::extend_kernel_list(&mut list, model::ops::kernel_list());
    model::ops::extend_kernel_list(&mut list, model::ops::dense_linear_kernels());
    model::ops::extend_kernel_list(&mut list, model::ops::norm_kernels());
    list
});

/// The dense fp32 rule every linear runs at, `block::pick_gemm`'s: the register-tiled `matmul_reg3` once the output
/// fills a 128x128 tile (from 8 rows; A/B'd at `k=768, n=3072` over m = 8..127 it already leads at m=8,
/// bit-identical at every point), the naive one-thread-per-output `matmul` below it, `--naive-gemm` forcing the
/// naive kernel. Same math either way, so it only ever changes speed.
const DENSE_ROWS: DenseRows = DenseRows::TileWhenFull;


/// Backward GEMM pickers - the tiled `matmul_{dx,dw}_reg` (matmul_reg3
/// structure, a large fraction of the card's fp32 peak, bit-identical to the
/// naive kernels) once both output dims
/// fill a 128-tile, else the naive per-output kernel. `--naive-gemm`
/// forces naive (shares the forward's flag). Same math — gradcheck-gated.
fn dx_kernel(m: usize, k: usize) -> (usize, gpu_core::Dispatch) {
    model::block::pick_gemm(m, k, MATMUL_DX, MATMUL_DX_REG, false)
}
fn dw_kernel(nrows: usize, k: usize) -> (usize, gpu_core::Dispatch) {
    model::block::pick_gemm(nrows, k, MATMUL_DW, MATMUL_DW_REG, false)
}

/// Pick the attn_bwd_dscores kernel + its dispatch thread count
/// (`backend_api::select::Op::AttnBwdDScores`, M5.2): the cooperative
/// one-workgroup-per-row `attn_bwd_dscores_rows` wherever the device can run
/// a workgroup reduction (unconditionally on a GPU backend; never on the CPU
/// JIT, which cannot execute the barrier), else the per-element reference.
/// Same math either way - the row's `dot` reduction folds in a different
/// order, so the two agree to floating-point rounding, not to the bit (see
/// `attn_bwd_dscores_rows.wgsl`'s own doc), gated by
/// `dp_grad_parity_gpt`/`cpu_register_equals_cpu_naive`.
fn dscores_kernel(gpu: &Gpu, rows: u32) -> (usize, gpu_core::Dispatch) {
    use gpu_core::select::{DefaultSelector, KernelSelector, KernelVariant, Op, OpShape};
    let shape = OpShape { m: rows, n: 0, k: 0, dtype: gpu_core::select::Dtype::F32 };
    match DefaultSelector.select(Op::AttnBwdDScores, shape, &gpu.caps()) {
        KernelVariant::WorkgroupPerOutput => (ATTN_BWD_DSCORES_ROWS, gpu_core::Dispatch::Workgroups(rows)),
        _ => (ATTN_DSCORES, gpu_core::Dispatch::Threads(rows)),
    }
}

#[derive(Clone, Debug)]
pub struct GptConfig {
    pub vocab: u32,
    pub block_size: u32,
    pub n_layers: u32,
    pub d_model: u32,
    pub n_heads: u32,
    pub d_ff: u32,
}

impl GptConfig {
    /// A tiny config for tests / gradient checks.
    pub fn tiny() -> GptConfig {
        GptConfig {
            vocab: 65,
            block_size: 64,
            n_layers: 2,
            d_model: 32,
            n_heads: 4,
            d_ff: 128,
        }
    }

    /// nanogpt's `4 * d_model` feed-forward width.
    pub fn with_ff_default(mut self) -> Self {
        if self.d_ff == 0 {
            self.d_ff = 4 * self.d_model;
        }
        self
    }

    fn head_dim(&self) -> u32 {
        self.d_model / self.n_heads
    }

    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "model": "gpt",
            "vocab_size": self.vocab, "block_size": self.block_size, "n_layers": self.n_layers,
            "d_model": self.d_model, "n_heads": self.n_heads, "d_ff": self.d_ff
        })
    }

    /// Every JSON key [`Self::from_json`] must find to read this config's
    /// real SHAPE rather than silently substitute an unrelated hardcoded
    /// default - see that function's own `g` closure, which does exactly
    /// that for any absent key with no warning. See `qwen3::QwenConfig`'s
    /// sibling constant for the fuller rationale (same footgun, same fix).
    pub const SHAPE_KEYS: &'static [&'static str] = &["vocab_size", "block_size", "n_layers", "d_model", "n_heads", "d_ff"];

    /// Which of [`Self::SHAPE_KEYS`] `c` is missing.
    pub fn missing_shape_keys(c: &Value) -> Vec<&'static str> {
        Self::SHAPE_KEYS.iter().filter(|k| c.get(**k).is_none()).copied().collect()
    }

    /// [`Self::from_json`], but refuses a config that would silently default
    /// any shape-defining key instead of reading it.
    pub fn from_json_checked(c: &Value) -> Result<GptConfig, String> {
        let missing = Self::missing_shape_keys(c);
        if !missing.is_empty() {
            return Err(format!(
                "config is missing shape key(s) {missing:?} - from_json would silently substitute an unrelated default for each rather than this checkpoint's real value"
            ));
        }
        Ok(Self::from_json(c))
    }

    pub fn from_json(c: &Value) -> GptConfig {
        let g = |k: &str, d: u32| c[k].as_u64().map(|v| v as u32).unwrap_or(d);
        GptConfig {
            vocab: g("vocab_size", 65),
            block_size: g("block_size", 64),
            n_layers: g("n_layers", 2),
            d_model: g("d_model", 32),
            n_heads: g("n_heads", 4),
            d_ff: g("d_ff", 128),
        }
    }

    /// Parameter list: `(name, numel)`. Order is irrelevant to correctness.
    pub fn param_list(&self) -> Vec<(String, usize)> {
        let d = self.d_model as usize;
        let ff = self.d_ff as usize;
        let v = self.vocab as usize;
        let mut out = vec![
            ("tok.weight".to_string(), v * d),
            ("pos.weight".to_string(), self.block_size as usize * d),
        ];
        for l in 0..self.n_layers {
            let p = |s: &str| format!("blocks.{l}.{s}");
            out.push((p("ln1.weight"), d));
            out.push((p("ln1.bias"), d));
            out.push((p("attn.qkv.weight"), 3 * d * d));
            out.push((p("attn.qkv.bias"), 3 * d));
            out.push((p("attn.out.weight"), d * d));
            out.push((p("attn.out.bias"), d));
            out.push((p("ln2.weight"), d));
            out.push((p("ln2.bias"), d));
            out.push((p("mlp.fc.weight"), ff * d));
            out.push((p("mlp.fc.bias"), ff));
            out.push((p("mlp.proj.weight"), d * ff));
            out.push((p("mlp.proj.bias"), d));
        }
        out.push(("ln.weight".to_string(), d));
        out.push(("ln.bias".to_string(), d));
        // No head tensor: the head is `tok.weight`, tied.
        out
    }
}

#[derive(Clone)]
struct Layer {
    ln1_out: gpu_core::DeviceBuffer,
    qkv: gpu_core::DeviceBuffer,
    scores: gpu_core::DeviceBuffer,
    probs: gpu_core::DeviceBuffer,
    attn_ctx: gpu_core::DeviceBuffer,
    xmid: gpu_core::DeviceBuffer,
    ln2_out: gpu_core::DeviceBuffer,
    fc: gpu_core::DeviceBuffer,   // c_fc pre-activation
    gelu: gpu_core::DeviceBuffer, // GELU(fc)
}

pub struct Gpt {
    pub gpu: Gpu,
    /// The shared façade every linear runs through.
    ops: Ops,
    pub cfg: GptConfig,
    pub ps: ParamStore,
    /// Pipeline shard this instance owns (whole model on GPU 0 by default).
    pub shard: Shard,
    opt: Optim,
    b: u32,
    t: u32,
    count: Cell<f32>,

    tokens: gpu_core::DeviceBuffer,
    targets: gpu_core::DeviceBuffer,
    res: Residuals,
    layers: Vec<Layer>,
    proj: gpu_core::DeviceBuffer,
    ffn_out: gpu_core::DeviceBuffer,
    xn_final: gpu_core::DeviceBuffer,
    logits: gpu_core::DeviceBuffer,
    ce_buf: gpu_core::DeviceBuffer,

    // Reward/advantage-weighted CE gradient (off = None, ordinary supervised
    // training, zero extra dispatch) - see `model::lossw::WeightedCe`'s own
    // doc comment for the shared recipe this adopts (`qwen3::Qwen`'s own
    // `enable_weighted_loss` was the first adopter). See
    // `model::Batch::LmWeighted`'s doc comment for the contract this realizes.
    weighted_ce: Option<model::lossw::WeightedCe>,
    /// `Some` once a logit scale other than 1 was set: see `set_logit_scale`.
    logit_scale: Option<model::logitscale::LogitScale>,

    // backward temporaries
    dres: Vec<gpu_core::DeviceBuffer>,
    d_logits: gpu_core::DeviceBuffer,
    ce_stats: gpu_core::DeviceBuffer,
    d_xn: gpu_core::DeviceBuffer,
    d_branch: gpu_core::DeviceBuffer,
    d_tmp: gpu_core::DeviceBuffer,
    dxmid: gpu_core::DeviceBuffer,
    d_attn_ctx: gpu_core::DeviceBuffer,
    d_scores: gpu_core::DeviceBuffer,
    d_qkv: gpu_core::DeviceBuffer,
    d_gelu: gpu_core::DeviceBuffer,
    d_fc: gpu_core::DeviceBuffer,
    ln_mean: gpu_core::DeviceBuffer,
    ln_inv: gpu_core::DeviceBuffer,

    fwd_steps: SegmentedPass,
    bwd_steps: SegmentedPass,
    /// What the backward keeps of the forward: every layer's activations, or (recompute) the residual between layers,
    /// every layer sharing one set of activation buffers its replay before its backward refills
    /// ([`model::Model::set_saved_policy`]).
    saved: SavedPolicy,
    /// The per-layer tensors held in a device window of layers, when the run streams them
    /// ([`model::Model::set_resident`]); `None` keeps every layer in the store.
    streamed: Option<StreamedStore>,
    /// A streamed build runs its backward inside the update: set by `backward`, taken by `adamw_step`.
    backward_pending: Cell<bool>,
    ce_grad_uni: gpu_core::DeviceBuffer,

    // Incremental KV-cache decode state (lazily built on first `step`).
    dec: RefCell<Option<Decode>>,
    // Absolute position the next `step` will decode (cache fill level).
    dec_pos: Cell<u32>,
    /// Nestor's host attention in place of the dense one ([`Gpt::enable_nestor`]); `None` runs the dense kernels.
    nestor: Option<HostNestor>,
}

/// The state of Nestor's host attention: the routing, each layer's selections from the latest forward (sequence
/// major, then head) for its backward, and the cost the latest forward and backward executed.
struct HostNestor {
    routing: crate::nestor::NestorRouting,
    selections: RefCell<Vec<Vec<model::nestor::Selection>>>,
    cost: Cell<NestorCost>,
}

/// The dot products Nestor's attention executed over every layer, sequence and head of the latest forward and
/// backward, beside what dense causal attention computes for the same passes ([`Gpt::nestor_cost`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NestorCost {
    /// Query-summary routing scores (forward only: the backward holds the selection).
    pub routing: u64,
    /// Query-key scores of the forward attention (each also a weighted value read).
    pub forward_attention: u64,
    /// Query-key pairs the backward differentiated.
    pub backward_attention: u64,
    /// Query-key scores dense causal attention computes in one pass over the same layers, sequences and heads.
    pub dense: u64,
}

/// Per-layer / shared GPU scratch for the incremental single-token decode path,
/// plus the persistent K/V cache. Built lazily the first time [`Gpt::step`] runs
/// (inference-only; sized for `n=1` rows and a `block_size` cache), so the
/// training buffers above are never disturbed. The fused `attn.qkv.bias` is split
/// once into contiguous per-region `[d]` buffers so the decode path can add each
/// projection's bias without an unaligned buffer slice.
struct Decode {
    cap: u32, // K/V cache capacity == block_size (max context)
    tok_id: gpu_core::DeviceBuffer,
    pos_id: gpu_core::DeviceBuffer,
    tok_e: gpu_core::DeviceBuffer,
    pos_e: gpu_core::DeviceBuffer,
    res: Vec<gpu_core::DeviceBuffer>, // [n_layers+1] residual-stream snapshots, [d]
    xn1: gpu_core::DeviceBuffer,
    q: gpu_core::DeviceBuffer,
    k: gpu_core::DeviceBuffer,
    v: gpu_core::DeviceBuffer,
    scores: gpu_core::DeviceBuffer,
    probs: gpu_core::DeviceBuffer,
    ctx: gpu_core::DeviceBuffer,
    proj: gpu_core::DeviceBuffer,
    xmid: gpu_core::DeviceBuffer,
    ln2_out: gpu_core::DeviceBuffer,
    fc: gpu_core::DeviceBuffer,
    gelu: gpu_core::DeviceBuffer,
    ffn_out: gpu_core::DeviceBuffer,
    xn_final: gpu_core::DeviceBuffer,
    kcache: Vec<gpu_core::DeviceBuffer>, // per layer [cap*d]
    vcache: Vec<gpu_core::DeviceBuffer>,
    qbias: Vec<gpu_core::DeviceBuffer>, // per layer [d], split from attn.qkv.bias
    kbias: Vec<gpu_core::DeviceBuffer>,
    vbias: Vec<gpu_core::DeviceBuffer>,
}

impl Gpt {
    /// Load a model from a `.safetensors` checkpoint, sized for batch `b` × seq `t`.
    /// Streams the weights one tensor at a time off a mmap-backed
    /// [`WeightReader`](checkpoint::weightio::WeightReader) — peak host ≈ one
    /// tensor of f32, never the whole-model `checkpoint::load` + `by_role("")`
    /// host copy on top of the device copy. See [`Gpt::from_reader`].
    pub fn load(path: &str, b: u32, t: u32) -> Gpt {
        let reader = checkpoint::weightio::WeightReader::open(path)
            .unwrap_or_else(|e| panic!("cannot open {path}: {e}"));
        Gpt::from_reader(&reader, b, t)
    }

    pub fn new(cfg: GptConfig, b: u32, t: u32, init: &HashMap<String, Vec<f32>>) -> Gpt {
        let shard = Shard::whole(cfg.n_layers as usize);
        Gpt::new_shard(cfg, b, t, init, shard)
    }

    /// Streaming load: build directly from a mmap-backed [`WeightReader`],
    /// uploading one tensor at a time (peak host ≈ one tensor of f32) — the
    /// `checkpoint::load` + `by_role("")` whole-model host copy is never built.
    /// Numerically identical to [`Gpt::load`]; used by the resident serve path.
    pub fn from_reader(reader: &checkpoint::weightio::WeightReader, b: u32, t: u32) -> Gpt {
        let cfg = GptConfig::from_json(&reader.config());
        let shard = Shard::whole(cfg.n_layers as usize);
        Gpt::new_shard(cfg, b, t, reader, shard)
    }

    /// Build on an existing device handle (see `gpu_core::Gpu::share`) so a
    /// process holds ONE device however many components it loads.
    pub fn new_on(gpu: Gpu, cfg: GptConfig, b: u32, t: u32, init: &HashMap<String, Vec<f32>>) -> Gpt {
        let shard = Shard::whole(cfg.n_layers as usize);
        Gpt::new_shard_on(gpu, cfg, b, t, init, shard)
    }

    /// Build a single pipeline **stage**: only `shard`'s layers (and endpoint
    /// weights) are allocated on this device. `Shard::whole` is the single-device
    /// path, byte-for-byte unchanged. `shard.gpu_index` names the canonical
    /// physical card (device registry); `Shard::ANY_GPU` keeps the ambient
    /// selection.
    pub fn new_shard(cfg: GptConfig, b: u32, t: u32, src: &dyn checkpoint::TensorSource, shard: Shard) -> Gpt {
        let gpu = if shard.gpu_index == Shard::ANY_GPU {
            Gpu::new(&optim::with_moment_kernels(&PIPELINES))
        } else {
            Gpu::new_on_index(shard.gpu_index as u32, &PIPELINES)
                .unwrap_or_else(|e| panic!("gpt shard placement: {e}"))
        };
        Gpt::new_shard_on(gpu, cfg, b, t, src, shard)
    }

    pub(crate) fn new_shard_on(gpu: Gpu, cfg: GptConfig, b: u32, t: u32, src: &dyn checkpoint::TensorSource, shard: Shard) -> Gpt {
        Gpt::build(gpu, cfg, b, t, src, shard, None).unwrap_or_else(|e| panic!("gpt2: {e}"))
    }

    /// A training build whose per-layer tensors stream through a device window under `resident` from the start
    /// (see [`model::streamed`]): they are read from `src` into the window's host state and never all reach the
    /// device, so a model larger than it trains. The embeddings, the head and the final norm load as usual.
    pub fn new_resident_on(gpu: Gpu, cfg: GptConfig, b: u32, t: u32, src: &dyn checkpoint::TensorSource, resident: &model::resident_ft::ResidentFtConfig) -> Result<Gpt, String> {
        let shard = Shard::whole(cfg.n_layers as usize);
        Gpt::build(gpu, cfg, b, t, src, shard, Some(resident))
    }

    fn build(gpu: Gpu, cfg: GptConfig, b: u32, t: u32, src: &dyn checkpoint::TensorSource, shard: Shard, resident: Option<&model::resident_ft::ResidentFtConfig>) -> Result<Gpt, String> {
        reject_untied_head(src)?;
        let layer_of = |name: &str| model::streamed::blocks_layer(name).filter(|&l| shard.owns(l as usize));
        let roles = shard_param_list(&cfg, &shard)
            .into_iter()
            .map(|(name, numel)| {
                let role = if resident.is_some() && layer_of(&name).is_some() { paramstore::Role::Streamed } else { paramstore::Role::Trainable };
                (name, numel, role)
            })
            .collect();
        let mut ps = ParamStore::new_with_roles_src(&gpu, roles, src);
        let streamed = resident.map(|r| StreamedStore::attach(&gpu, &mut ps, r.clone(), src, &layer_of)).transpose()?;
        let opt = Optim::new(ADAMW, GRADNORM_SQ, GRAD_SCALE, CLIP_COEF, GRAD_SCALE_BUF);

        let n = (b * t) as u64;
        let d = cfg.d_model as u64;
        let ff = cfg.d_ff as u64;
        let v = cfg.vocab as u64;
        let bht2 = (b * cfg.n_heads * t * t) as u64;
        let st = |x: u64| gpu.storage(x);

        let tokens = gpu.buffer(
            "tokens",
            n * 4,
            gpu_core::BufUsage::STORAGE | gpu_core::BufUsage::COPY_DST,
        );
        let targets = gpu.buffer(
            "targets",
            n * 4,
            gpu_core::BufUsage::STORAGE | gpu_core::BufUsage::COPY_DST,
        );
        let ce_grad_uni = gpu.uniform_dynamic(4); // [n, vocab, IGNORE, count]

        // Residual stream: live only at this shard's boundaries (`start..=end`);
        // non-boundary indices are size-1 dummies (absolute `res[l]` indexing
        // preserved). A whole shard has every index live — identical to before.
        let mut res = Vec::new();
        let mut dres = Vec::new();
        for i in 0..=cfg.n_layers as usize {
            let live = i >= shard.start && i <= shard.end;
            res.push(if live { st(n * d) } else { st(1) });
            dres.push(if live { st(n * d) } else { st(1) });
        }
        let dummy_layer = || Layer {
            ln1_out: st(1), qkv: st(1), scores: st(1), probs: st(1), attn_ctx: st(1),
            xmid: st(1), ln2_out: st(1), fc: st(1), gelu: st(1),
        };
        let mut layers = Vec::new();
        for l in 0..cfg.n_layers as usize {
            layers.push(if shard.owns(l) {
                Layer {
                    ln1_out: st(n * d),
                    qkv: st(n * 3 * d),
                    scores: st(bht2),
                    probs: st(bht2),
                    attn_ctx: st(n * d),
                    xmid: st(n * d),
                    ln2_out: st(n * d),
                    fc: st(n * ff),
                    gelu: st(n * ff),
                }
            } else {
                dummy_layer()
            });
        }
        // Head-only buffers (final norm + tied head + CE): only the last stage; the
        // `n*vocab` logits buffers dominate the saving on other stages.
        let res = Residuals::new(res, shard.start..shard.end + 1);
        let head = shard.head;
        let hd_v = |x: u64| if head { st(x) } else { st(1) };
        let mut m = Gpt {
            ops: Ops::new(gpu.share()).map_err(|e| format!("the device lacks the shared kernel set (&gpt2::model::PIPELINES): {e}"))?,
            cfg,
            b,
            t,
            count: Cell::new(1.0),
            ps,
            shard,
            opt,
            tokens,
            targets,
            res,
            layers,
            proj: st(n * d),
            ffn_out: st(n * d),
            xn_final: hd_v(n * d),
            logits: hd_v(n * v),
            ce_buf: hd_v(n),
            weighted_ce: None,
            logit_scale: None,
            dres,
            d_logits: hd_v(n * v),
            ce_stats: hd_v(n * 2),
            d_xn: st(n * d),
            d_branch: st(n * d),
            d_tmp: st(n * d),
            dxmid: st(n * d),
            d_attn_ctx: st(n * d),
            d_scores: st(bht2),
            d_qkv: st(n * 3 * d),
            d_gelu: st(n * ff),
            d_fc: st(n * ff),
            ln_mean: st(n),
            ln_inv: st(n),
            fwd_steps: SegmentedPass::default(),
            bwd_steps: SegmentedPass::default(),
            saved: SavedPolicy::Keep,
            streamed,
            backward_pending: Cell::new(false),
            ce_grad_uni,
            dec: RefCell::new(None),
            dec_pos: Cell::new(0),
            nestor: None,
            gpu,
        };
        m.fwd_steps = m.forward_steps(m.b, m.t);
        m.bwd_steps = m.build_backward_steps();
        Ok(m)
    }

    /// Upload a batch. `y` uses [`IGNORE`] for masked positions.
    pub fn set_batch(&self, x: &[u32], y: &[u32]) {
        self.gpu.write(&self.tokens, x);
        self.gpu.write(&self.targets, y);
        let c = y.iter().filter(|&&v| v != IGNORE).count();
        self.count.set(c.max(1) as f32);
    }

    fn w(&self, name: &str) -> &gpu_core::DeviceBuffer {
        self.ps.w(name)
    }

    /// `out[m, n] = x[m, k] @ W^T` for the `[n, k]` weight `w`, through the shared façade at [`DENSE_ROWS`].
    fn linear(&self, s: &mut Vec<Step>, x: &gpu_core::DeviceBuffer, w: &gpu_core::DeviceBuffer, out: &gpu_core::DeviceBuffer, (m, k, n): (u32, u32, u32)) {
        self.ops.linear(s, &Weight::dense_f32(w.clone(), n, k), &self.ops.act_f32(x, 0, m, k), out, 0, DENSE_ROWS);
    }

    /// Vocab tiles for the token embedding (shared `model::block::vocab_tiles_on`,
    /// the same helper `qwen3`/`lfm2`/`t5encoder` use for their own embed/head
    /// tiling). Degenerates to a single `(0, vocab)` tile whenever `[vocab,
    /// d_model]` already fits one storage binding, which is every vocab size
    /// this crate currently ships (`calculator`/`reverser`/`shakespeare_char`).
    fn vocab_tiles(&self) -> Vec<(u32, u32)> {
        model::block::vocab_tiles_on(&self.gpu, self.cfg.vocab as u64, self.cfg.d_model as u64)
    }

    /// The token-embedding gather for `n` token rows (`tokens` -> `out[n,
    /// d_model]`), as tiled steps.
    ///
    /// `tok.weight` is bound as SUB-RANGES (`step_sliced`), one dispatch per
    /// vocab tile, because a single storage binding is capped at
    /// `max_storage_buffer_binding_size` - a `[vocab, d_model]` table large
    /// enough exceeds that on every backend, exactly the failure
    /// `qwen3::model`'s `embed_tiled` documents fixing for its own decode
    /// path. `EMBED_TILE` writes an output element only when its token falls
    /// in the bound tile, and every token belongs to exactly one, so across
    /// the tiles each element is written exactly once. This replaces the
    /// previous unconditional single-dispatch `EMBED` call, which was "safe"
    /// for gpt2 only because its vocab has so far stayed small enough not to
    /// hit that limit, not because it was tiled.
    fn embed_tiled(&self, tokens: &gpu_core::DeviceBuffer, out: &gpu_core::DeviceBuffer, n: u32) -> Vec<Step> {
        let d = self.cfg.d_model;
        let dw = d as u64;
        self.vocab_tiles()
            .into_iter()
            .map(|(v0, cnt)| {
                self.gpu.step_sliced(
                    EMBED_TILE,
                    &[tokens, self.w("tok.weight"), out],
                    &[(0, 0), (v0 as u64 * dw, cnt as u64 * dw), (0, 0)],
                    &[d, n, v0, cnt],
                    n * d,
                )
            })
            .collect()
    }

    /// The batched forward, one segment per layer (a layer-streamed build loads each layer before its segment).
    fn forward_steps(&self, b_use: u32, t_use: u32) -> SegmentedPass {
        let n = b_use * t_use;
        let mut pass = SegmentedPass::default();
        let mut s: Vec<Step> = Vec::new();

        // Token+positional embedding: only the embed stage; other stages receive
        // res[start] from the previous stage.
        if self.shard.embed {
            self.embed_steps(&mut s, n, t_use);
        }

        self.res.round_trip(&self.gpu, &mut s, self.shard.start);
        pass.segment(&mut s, None);
        for l in self.shard.start..self.shard.end {
            self.layer_forward(l, b_use, t_use, &mut s);
            self.res.round_trip(&self.gpu, &mut s, l + 1);
            pass.segment(&mut s, Some(l));
        }

        // Head epilogue (final norm + tied head + CE): only the head stage.
        if !self.shard.head {
            return pass;
        }
        self.head_steps(&mut s, n);
        pass.segment(&mut s, None);
        pass
    }

    /// The token and positional embeddings into `res[0]`.
    fn embed_steps(&self, s: &mut Vec<Step>, n: u32, t_use: u32) {
        let d = self.cfg.d_model;
        s.extend(self.embed_tiled(&self.tokens, &self.res[0], n));
        s.push(self.gpu.step(POS_ADD, &[&self.res[0], self.w("pos.weight")], &[n * d, d, t_use], n * d));
    }

    /// The head epilogue: final norm, tied head, the per-position cross-entropy.
    fn head_steps(&self, s: &mut Vec<Step>, n: u32) {
        let c = &self.cfg;
        let (d, v) = (c.d_model, c.vocab);
        let last = c.n_layers as usize;
        self.ops.layernorm(s, ln_rows(d, n), &self.res[last], (self.w("ln.weight"), self.w("ln.bias")), &self.xn_final);
        self.linear(s, &self.xn_final, self.w("tok.weight"), &self.logits, (n, d, v));
        if let Some(scale) = &self.logit_scale {
            scale.hook(&self.gpu, s, GRAD_SCALE_BUF, &self.logits, n * v);
        }
        s.push(self.gpu.step(CE_VALUE, &[&self.logits, &self.targets, &self.ce_buf], &[n, v, IGNORE], n));
    }

    /// Layer `l`'s forward over `b_use` sequences of `t_use` tokens, from `res[l]` into `res[l + 1]`.
    fn layer_forward(&self, l: usize, b_use: u32, t_use: u32, s: &mut Vec<Step>) {
        self.layer_attn_in(l, b_use, t_use, s);
        self.layer_attn_core(l, b_use, t_use, s);
        self.layer_attn_out(l, b_use, t_use, s);
    }

    /// Layer `l`'s attention input: the first norm and the packed q|k|v projection into `qkv`.
    fn layer_attn_in(&self, l: usize, b_use: u32, t_use: u32, s: &mut Vec<Step>) {
        let d = self.cfg.d_model;
        let n = b_use * t_use;
        let lb = &self.layers[l];
        let p = |name: &str| format!("blocks.{l}.{name}");
        self.ops.layernorm(s, ln_rows(d, n), &self.res[l], (self.w(&p("ln1.weight")), self.w(&p("ln1.bias"))), &lb.ln1_out);
        self.linear(s, &lb.ln1_out, self.w(&p("attn.qkv.weight")), &lb.qkv, (n, d, 3 * d));
        s.push(self.gpu.step(BIAS_ADD, &[&lb.qkv, self.w(&p("attn.qkv.bias"))], &[n, 3 * d], n * 3 * d));
    }

    /// Layer `l`'s dense causal attention from `qkv` into `attn_ctx` (Nestor's host attention replaces it,
    /// [`Gpt::enable_nestor`]).
    fn layer_attn_core(&self, l: usize, b_use: u32, t_use: u32, s: &mut Vec<Step>) {
        let c = &self.cfg;
        let d = c.d_model;
        let hd = c.head_dim();
        let lb = &self.layers[l];
        s.push(self.gpu.step(ATTN_SCORES, &[&lb.qkv, &lb.scores], &[b_use, c.n_heads, t_use, hd, 3 * d, 0, d], b_use * c.n_heads * t_use * t_use));
        s.push(self.gpu.step(ATTN_SOFTMAX, &[&lb.scores, &lb.probs], &[b_use, c.n_heads, t_use], b_use * c.n_heads * t_use));
        s.push(self.gpu.step(ATTN_APPLY, &[&lb.probs, &lb.qkv, &lb.attn_ctx], &[b_use, c.n_heads, t_use, hd, 3 * d, 2 * d, d], b_use * c.n_heads * t_use * hd));
    }

    /// Layer `l` after its attention: the output projection, the residual, the MLP and the second residual.
    fn layer_attn_out(&self, l: usize, b_use: u32, t_use: u32, s: &mut Vec<Step>) {
        let c = &self.cfg;
        let n = b_use * t_use;
        let d = c.d_model;
        let ff = c.d_ff;
        let lb = &self.layers[l];
        let p = |name: &str| format!("blocks.{l}.{name}");
        self.linear(s, &lb.attn_ctx, self.w(&p("attn.out.weight")), &self.proj, (n, d, d));
        s.push(self.gpu.step(BIAS_ADD, &[&self.proj, self.w(&p("attn.out.bias"))], &[n, d], n * d));
        s.push(self.gpu.step(ADD2, &[&self.res[l], &self.proj, &lb.xmid], &[n * d], n * d));
        // MLP: fc -> GELU -> proj
        self.ops.layernorm(s, ln_rows(d, n), &lb.xmid, (self.w(&p("ln2.weight")), self.w(&p("ln2.bias"))), &lb.ln2_out);
        self.linear(s, &lb.ln2_out, self.w(&p("mlp.fc.weight")), &lb.fc, (n, d, ff));
        s.push(self.gpu.step(BIAS_ADD, &[&lb.fc, self.w(&p("mlp.fc.bias"))], &[n, ff], n * ff));
        s.push(self.gpu.step(GELU, &[&lb.fc, &lb.gelu], &[n * ff], n * ff));
        self.linear(s, &lb.gelu, self.w(&p("mlp.proj.weight")), &self.ffn_out, (n, ff, d));
        s.push(self.gpu.step(BIAS_ADD, &[&self.ffn_out, self.w(&p("mlp.proj.bias"))], &[n, d], n * d));
        s.push(self.gpu.step(ADD2, &[&lb.xmid, &self.ffn_out, &self.res[l + 1]], &[n * d], n * d));
    }

    pub fn forward_submit(&self) {
        match &self.nestor {
            Some(nh) => self.nestor_forward(nh),
            None => self.submit_forward(&self.fwd_steps),
        }
    }

    /// Run each layer's attention through Nestor's nested routing on the host ([`model::nestor`], gpt2's
    /// [`crate::nestor`]) instead of the dense kernels, in the training forward and backward. Host math ignores the
    /// device, so this is offered on the CPU device only and refused on any other by name; refused as well for a
    /// build that recomputes or streams its layers (the backward reads each layer's own kept activations) and for a
    /// pipeline stage. The cached decode and [`Self::logits_all`] attend densely, so they refuse a Nestor build.
    pub fn enable_nestor(&mut self, routing: crate::nestor::NestorRouting) -> Result<(), String> {
        if self.gpu.kind() != "cpu" {
            return Err(format!("gpt2 nestor attention: a host path that runs on the CPU device only; this build runs on {}", self.gpu.kind()));
        }
        if self.saved.recomputes() || self.streamed.is_some() {
            return Err("gpt2 nestor attention: needs every layer's activations kept (no recompute, no streamed layers)".into());
        }
        if !self.shard.is_whole(self.cfg.n_layers as usize) {
            return Err("gpt2 nestor attention: needs the whole model, not a pipeline stage".into());
        }
        if routing.fine == 0 || routing.coarse == 0 {
            return Err(format!("gpt2 nestor attention: fine {} and coarse {} must be positive", routing.fine, routing.coarse));
        }
        self.nestor = Some(HostNestor { routing, selections: RefCell::new(vec![Vec::new(); self.cfg.n_layers as usize]), cost: Cell::new(NestorCost::default()) });
        Ok(())
    }

    /// What Nestor's attention executed over the latest forward and backward; `None` without Nestor.
    pub fn nestor_cost(&self) -> Option<NestorCost> {
        self.nestor.as_ref().map(|nh| nh.cost.get())
    }

    fn nestor_heads(&self) -> crate::nestor::Heads {
        crate::nestor::Heads { b: self.b as usize, t: self.t as usize, heads: self.cfg.n_heads as usize, hd: self.cfg.head_dim() as usize }
    }

    /// The forward with every layer's attention on the host: the device steps up to each layer's q|k|v, the host
    /// attention into its context, the device steps after it.
    fn nestor_forward(&self, nh: &HostNestor) {
        let (n, d) = ((self.b * self.t) as usize, self.cfg.d_model as usize);
        let mut s = Vec::new();
        self.embed_steps(&mut s, self.b * self.t, self.t);
        let mut cost = NestorCost::default();
        for l in 0..self.cfg.n_layers as usize {
            self.layer_attn_in(l, self.b, self.t, &mut s);
            self.gpu.submit(&[], &std::mem::take(&mut s));
            let lb = &self.layers[l];
            let qkv = self.gpu.read(&lb.qkv, n * 3 * d);
            let (ctx, sels, c) = crate::nestor::forward(&qkv, self.nestor_heads(), nh.routing).unwrap_or_else(|e| panic!("gpt2 layer {l}: {e}"));
            self.gpu.write_f32(&lb.attn_ctx, &ctx);
            nh.selections.borrow_mut()[l] = sels;
            cost.routing += c.routing;
            cost.forward_attention += c.attention;
            cost.dense += c.dense;
            self.layer_attn_out(l, self.b, self.t, &mut s);
        }
        self.head_steps(&mut s, self.b * self.t);
        self.gpu.submit(&[], &s);
        nh.cost.set(cost);
    }

    /// The backward with every layer's attention differentiated on the host under the forward's selections.
    fn nestor_backward(&self, nh: &HostNestor) {
        let (n, d) = ((self.b * self.t) as usize, self.cfg.d_model as usize);
        let mut s = Vec::new();
        self.head_backward_steps(&mut s);
        let mut cost = nh.cost.get();
        cost.backward_attention = 0;
        for l in (0..self.cfg.n_layers as usize).rev() {
            self.layer_backward_to_ctx(l, &mut s);
            self.gpu.submit(&[], &std::mem::take(&mut s));
            let lb = &self.layers[l];
            let (qkv, d_ctx) = (self.gpu.read(&lb.qkv, n * 3 * d), self.gpu.read(&self.d_attn_ctx, n * d));
            let sels = nh.selections.borrow();
            let d_qkv = crate::nestor::backward(&qkv, &d_ctx, &sels[l], self.nestor_heads(), nh.routing).unwrap_or_else(|e| panic!("gpt2 layer {l}: {e}"));
            cost.backward_attention += sels[l].iter().map(|sel| sel.keys.iter().map(|k| k.len() as u64).sum::<u64>()).sum::<u64>();
            self.gpu.write_f32(&self.d_qkv, &d_qkv);
            self.layer_backward_from_qkv(l, &mut s);
        }
        self.embed_backward_steps(&mut s);
        self.gpu.submit(&[], &s);
        nh.cost.set(cost);
    }

    /// Submit a recorded forward; a layer-streamed build loads each layer into its window slot as it is reached.
    fn submit_forward(&self, pass: &SegmentedPass) {
        match &self.streamed {
            Some(stream) => stream.forward(&self.gpu, pass).unwrap_or_else(|e| panic!("gpt2 layer-streamed forward: {e}")),
            None => pass.submit(&self.gpu),
        }
    }

    /// The full `[B*T, vocab]` logits from the last `forward_submit` (blocking
    /// read-back). Exposed for cross-backend/kernel equivalence benchmarks.
    pub fn logits_host(&self) -> Vec<f32> {
        let n = (self.b * self.t * self.cfg.vocab) as usize;
        self.gpu.read(&self.logits, n)
    }

    pub fn loss(&self) -> f32 {
        let n = (self.b * self.t) as usize;
        let losses = self.gpu.read(&self.ce_buf, n);
        // Must return the SAME scalar `backward`'s (weighted) `d_logits`
        // differentiates (the `Model::forward` contract) - see
        // `model::lossw::WeightedCe::loss`'s own doc comment for why.
        match &self.weighted_ce {
            Some(w) => w.loss(&self.gpu, &losses, self.count.get()),
            None => losses.iter().sum::<f32>() / self.count.get(),
        }
    }

    pub fn forward(&self) -> f32 {
        self.forward_submit();
        self.loss()
    }

    pub fn backward(&self) {
        let n = self.b * self.t;
        let v = self.cfg.vocab;
        // The kernel divides by this; a logit scale s turns the `1/count` of
        // the CE gradient into `s/count`.
        let divisor = match &self.logit_scale {
            Some(scale) => 1.0 / scale.grad_factor(self.count.get()),
            None => self.count.get(),
        };
        self.gpu.write(&self.ce_grad_uni, &[n, v, IGNORE, f(divisor)]);
        if self.streamed.as_ref().is_some_and(StreamedStore::is_layer_streamed) {
            // The weights of a layer-streamed build are not all on the device: the backward runs layer by layer in
            // `adamw_step`, where the layers it loads are the ones it updates.
            assert!(!self.backward_pending.replace(true), "gpt2 layer-streamed full fine-tune: a second backward before the update (gradient accumulation) is not supported; every micro-batch is its own step");
            return;
        }
        match &self.nestor {
            Some(nh) => self.nestor_backward(nh),
            None => self.bwd_steps.submit(&self.gpu),
        }
    }

    // ---- pipeline-parallel cross-stage seam (see `crate::shard`) ----
    fn res_numel(&self) -> usize {
        (self.b * self.t) as usize * self.cfg.d_model as usize
    }
    /// Read this stage's OUTPUT residual `res[end]` (input to the next stage).
    pub fn read_out_res(&self) -> Vec<f32> {
        self.gpu.read(&self.res[self.shard.end], self.res_numel())
    }
    /// Write this stage's INPUT residual `res[start]` (from the previous stage).
    pub fn write_in_res(&self, data: &[f32]) {
        self.gpu.write(&self.res[self.shard.start], bytemuck::cast_slice(data));
    }
    /// Read this stage's INPUT-side residual grad `dres[start]` (to the previous stage).
    pub fn read_in_dres(&self) -> Vec<f32> {
        self.gpu.read(&self.dres[self.shard.start], self.res_numel())
    }
    /// Write this stage's OUTPUT-side residual grad `dres[end]` (from the next stage).
    pub fn write_out_dres(&self, data: &[f32]) {
        self.gpu.write(&self.dres[self.shard.end], bytemuck::cast_slice(data));
    }

    /// The batched backward: the head, one segment per layer from the last down, then the embeddings.
    fn build_backward_steps(&self) -> SegmentedPass {
        let mut pass = SegmentedPass::default();
        let mut s: Vec<Step> = Vec::new();
        // head (no bias) + final layernorm — head stage only; other stages receive
        // dres[end] from the next stage and start straight at the layer loop.
        if self.shard.head {
            self.head_backward_steps(&mut s);
        }
        pass.segment(&mut s, None);
        for l in (self.shard.start..self.shard.end).rev() {
            if self.saved.recomputes() {
                // Every layer shares one set of activation buffers: rebuild this layer's from `res[l]` first.
                self.res.restore(&self.gpu, &mut s, l);
                self.layer_forward(l, self.b, self.t, &mut s);
            }
            self.layer_backward_to_ctx(l, &mut s);
            self.layer_attn_core_backward(l, &mut s);
            self.layer_backward_from_qkv(l, &mut s);
            pass.segment(&mut s, Some(l));
        }
        // embeddings backward — only the embed stage (owns tok/pos and dres[0]).
        if self.shard.embed {
            self.embed_backward_steps(&mut s);
        }
        pass.segment(&mut s, None);
        pass
    }

    /// The head's backward: the two-pass CE gradient, the tied head's weight and input gradients, the final norm into
    /// `dres[last]`.
    fn head_backward_steps(&self, s: &mut Vec<Step>) {
        let c = &self.cfg;
        let n = self.b * self.t;
        let (d, v) = (c.d_model, c.vocab);
        let g = |name: &str| self.ps.g(name);
        // Two-pass CE gradient (see qwen): O(rows*vocab) not O(rows*vocab^2).
        s.push(self.gpu.step(CE_STATS, &[&self.logits, &self.targets, &self.ce_stats], &[n, v, IGNORE], n));
        s.push(self.gpu.step_buf(CE_GRAD_STATS, &self.ce_grad_uni, &[&self.logits, &self.targets, &self.ce_stats, &self.d_logits], n * v));
        // `enable_weighted_loss()`-opt-in only: `WeightedCe::hook` scales the
        // freshly-computed per-position CE gradient into its own scratch
        // buffer, and everywhere downstream reads THAT instead of the raw
        // `d_logits`. An instance that never called `enable_weighted_loss`
        // never pushes this step and pays no extra dispatch.
        let d_logits_bw: &gpu_core::DeviceBuffer = match &self.weighted_ce {
            Some(w) => w.hook(&self.gpu, s, SCALE_ROW, &self.d_logits),
            None => &self.d_logits,
        };
        let (bk, bt) = dw_kernel(v as usize, d as usize);
        s.push(self.gpu.dispatch(bk, &[d_logits_bw, &self.xn_final, g("tok.weight")], &[n, d, v], bt));
        let (bk, bt) = dx_kernel(n as usize, d as usize);
        s.push(self.gpu.dispatch(bk, &[d_logits_bw, self.w("tok.weight"), &self.d_xn], &[n, d, v, 0], bt));
        let last = c.n_layers as usize;
        self.res.restore(&self.gpu, s, last);
        let grad = LayerNormGrad { x: &self.res[last], gamma: self.w("ln.weight"), dy: &self.d_xn, dx: &self.dres[last], mean: &self.ln_mean, inv: &self.ln_inv, dgamma: g("ln.weight"), dbeta: g("ln.bias") };
        self.ops.layernorm_bwd(s, ln_rows(d, n), &grad);
    }

    /// Layer `l`'s backward from `dres[l + 1]` through the MLP, the second norm and the attention's output projection,
    /// into `d_attn_ctx` (and `dxmid`, the residual's share).
    fn layer_backward_to_ctx(&self, l: usize, s: &mut Vec<Step>) {
        let c = &self.cfg;
        let n = self.b * self.t;
        let (d, ff) = (c.d_model, c.d_ff);
        let g = |name: &str| self.ps.g(name);
        let p = |name: &str| format!("blocks.{l}.{name}");
        let lb = &self.layers[l];
        // MLP backward (input grad = dres[l+1])
        s.push(self.gpu.step(BIAS_GRAD, &[&self.dres[l + 1], g(&p("mlp.proj.bias"))], &[n, d], d));
        let (bk, bt) = dw_kernel(d as usize, ff as usize);
        s.push(self.gpu.dispatch(bk, &[&self.dres[l + 1], &lb.gelu, g(&p("mlp.proj.weight"))], &[n, ff, d], bt));
        let (bk, bt) = dx_kernel(n as usize, ff as usize);
        s.push(self.gpu.dispatch(bk, &[&self.dres[l + 1], self.w(&p("mlp.proj.weight")), &self.d_gelu], &[n, ff, d, 0], bt));
        s.push(self.gpu.step(GELU_BWD, &[&lb.fc, &self.d_gelu, &self.d_fc], &[n * ff], n * ff));
        s.push(self.gpu.step(BIAS_GRAD, &[&self.d_fc, g(&p("mlp.fc.bias"))], &[n, ff], ff));
        let (bk, bt) = dw_kernel(ff as usize, d as usize);
        s.push(self.gpu.dispatch(bk, &[&self.d_fc, &lb.ln2_out, g(&p("mlp.fc.weight"))], &[n, d, ff], bt));
        let (bk, bt) = dx_kernel(n as usize, d as usize);
        s.push(self.gpu.dispatch(bk, &[&self.d_fc, self.w(&p("mlp.fc.weight")), &self.d_branch], &[n, d, ff, 0], bt));
        let grad = LayerNormGrad { x: &lb.xmid, gamma: self.w(&p("ln2.weight")), dy: &self.d_branch, dx: &self.d_tmp, mean: &self.ln_mean, inv: &self.ln_inv, dgamma: g(&p("ln2.weight")), dbeta: g(&p("ln2.bias")) };
        self.ops.layernorm_bwd(s, ln_rows(d, n), &grad);
        s.push(self.gpu.step(ADD2, &[&self.dres[l + 1], &self.d_tmp, &self.dxmid], &[n * d], n * d));

        // attention backward (input grad = dxmid)
        s.push(self.gpu.step(BIAS_GRAD, &[&self.dxmid, g(&p("attn.out.bias"))], &[n, d], d));
        let (bk, bt) = dw_kernel(d as usize, d as usize);
        s.push(self.gpu.dispatch(bk, &[&self.dxmid, &lb.attn_ctx, g(&p("attn.out.weight"))], &[n, d, d], bt));
        let (bk, bt) = dx_kernel(n as usize, d as usize);
        s.push(self.gpu.dispatch(bk, &[&self.dxmid, self.w(&p("attn.out.weight")), &self.d_attn_ctx], &[n, d, d, 0], bt));
    }

    /// The dense causal attention's backward from `d_attn_ctx` into the packed `d_qkv`.
    fn layer_attn_core_backward(&self, l: usize, s: &mut Vec<Step>) {
        let c = &self.cfg;
        let (d, hd) = (c.d_model, c.head_dim());
        let lb = &self.layers[l];
        let (dk, dt) = dscores_kernel(&self.gpu, self.b * c.n_heads * self.t);
        s.push(self.gpu.dispatch(dk, &[&self.d_attn_ctx, &lb.qkv, &lb.probs, &self.d_scores], &[self.b, c.n_heads, self.t, hd, 3 * d, 2 * d, d], dt));
        s.push(self.gpu.step(ATTN_DV, &[&lb.probs, &self.d_attn_ctx, &self.d_qkv], &[self.b, c.n_heads, self.t, hd, 3 * d, 2 * d, d], self.b * c.n_heads * self.t * hd));
        s.push(self.gpu.step(ATTN_DQ, &[&self.d_scores, &lb.qkv, &self.d_qkv], &[self.b, c.n_heads, self.t, hd, 3 * d, 0, d], self.b * c.n_heads * self.t * hd));
        s.push(self.gpu.step(ATTN_DK, &[&self.d_scores, &lb.qkv, &self.d_qkv], &[self.b, c.n_heads, self.t, hd, 3 * d, 0, d], self.b * c.n_heads * self.t * hd));
    }

    /// Layer `l`'s backward from the packed `d_qkv` through the projection's bias and weight and the first norm, into
    /// `dres[l]`.
    fn layer_backward_from_qkv(&self, l: usize, s: &mut Vec<Step>) {
        let c = &self.cfg;
        let n = self.b * self.t;
        let d = c.d_model;
        let g = |name: &str| self.ps.g(name);
        let p = |name: &str| format!("blocks.{l}.{name}");
        let lb = &self.layers[l];
        s.push(self.gpu.step(BIAS_GRAD, &[&self.d_qkv, g(&p("attn.qkv.bias"))], &[n, 3 * d], 3 * d));
        let (bk, bt) = dw_kernel((3 * d) as usize, d as usize);
        s.push(self.gpu.dispatch(bk, &[&self.d_qkv, &lb.ln1_out, g(&p("attn.qkv.weight"))], &[n, d, 3 * d], bt));
        let (bk, bt) = dx_kernel(n as usize, d as usize);
        s.push(self.gpu.dispatch(bk, &[&self.d_qkv, self.w(&p("attn.qkv.weight")), &self.d_branch], &[n, d, 3 * d, 0], bt));
        let grad = LayerNormGrad { x: &self.res[l], gamma: self.w(&p("ln1.weight")), dy: &self.d_branch, dx: &self.d_tmp, mean: &self.ln_mean, inv: &self.ln_inv, dgamma: g(&p("ln1.weight")), dbeta: g(&p("ln1.bias")) };
        self.ops.layernorm_bwd(s, ln_rows(d, n), &grad);
        s.push(self.gpu.step(ADD2, &[&self.dxmid, &self.d_tmp, &self.dres[l]], &[n * d], n * d));
    }

    /// The token and positional embeddings' backward from `dres[0]`.
    fn embed_backward_steps(&self, s: &mut Vec<Step>) {
        let c = &self.cfg;
        let (n, d) = (self.b * self.t, c.d_model);
        s.push(self.gpu.step(POS_BWD, &[&self.dres[0], self.ps.g("pos.weight")], &[self.b, self.t, d], self.t * d));
        s.push(self.gpu.step(EMB_BWD, &[&self.tokens, &self.dres[0], self.ps.g("tok.weight")], &[n, d, c.vocab], c.vocab * d));
    }

    pub fn zero_grads(&self) {
        self.ps.zero_grads(&self.gpu);
    }

    pub fn poll_wait(&self) {
        self.gpu.poll_wait();
    }

    // ---- reward/advantage-weighted CE gradient (model::Batch::LmWeighted) ----

    /// Opt into per-position weighted CE gradient - call once after
    /// construction (before the first `backward`); every ordinary
    /// (unweighted) `Gpt` pays zero extra dispatch, same opt-in shape as
    /// `qwen3::Qwen::enable_weighted_loss` (the reference implementation
    /// [`model::lossw::WeightedCe`] was hoisted from). Once enabled,
    /// `backward` always routes `d_logits` through `scale_row.wgsl` - a
    /// `model::Batch::Lm` batch on an enabled instance implicitly weights
    /// every position `1.0` (via [`Self::set_batch`]'s `Batch::Lm` arm, see
    /// the `model::Model::set_batch` impl below), reproducing the unweighted
    /// gradient exactly; `model::Batch::LmWeighted` supplies real
    /// per-position weights.
    pub fn enable_weighted_loss(&mut self) {
        let n = (self.b * self.t) as u64;
        let v = self.cfg.vocab as u64;
        self.weighted_ce = Some(model::lossw::WeightedCe::new(&self.gpu, n, v));
        if !self.bwd_steps.steps().is_empty() {
            self.bwd_steps = self.build_backward_steps();
        }
    }

    /// Multiply the head's logits by `scale` before the softmax of the loss,
    /// its gradient and [`Self::batch_token_logprobs`] (see
    /// `model::training::TokenObjectives::set_logit_scale`). The first scale
    /// other than 1 rebuilds the forward graph once to add the scaling step.
    pub fn set_logit_scale(&mut self, scale: f32) {
        assert!(scale.is_finite() && scale > 0.0, "the logit scale must be finite and positive, got {scale}");
        if self.logit_scale.is_none() {
            if scale == 1.0 {
                return;
            }
            self.logit_scale = Some(model::logitscale::LogitScale::new(&self.gpu));
            self.fwd_steps = self.forward_steps(self.b, self.t);
        }
        self.logit_scale.as_ref().expect("created above").set(&self.gpu, scale);
    }

    /// Keep what `policy` names of the forward: every layer's activations ([`SavedPolicy::Keep`]), or only the residual
    /// between layers ([`SavedPolicy::Recompute`]), where every layer shares one set of activation buffers (the others
    /// are released) and the backward replays each layer from its residual before its own backward, those residuals
    /// optionally held in bf16 or FP8 ([`SavedPolicy::Quantized`], see [`Residuals`]). A build only narrows what it
    /// keeps; widening again is refused by name.
    pub fn set_saved_policy(&mut self, policy: SavedPolicy) -> Result<(), String> {
        if !self.saved.narrows_to(policy) {
            return Err(format!("gpt2: a build keeping {:?} cannot go back to {policy:?}", self.saved));
        }
        if self.nestor.is_some() && policy != self.saved {
            return Err("gpt2: nestor attention's backward reads every layer's kept activations; it does not recompute".into());
        }
        if policy == self.saved {
            return Ok(());
        }
        if !self.saved.recomputes() {
            // The first owned layer's buffers serve every owned layer (a stage without layers has none to share).
            if let Some(shared) = self.layers[self.shard.start..self.shard.end].first().cloned() {
                self.layers[self.shard.start..self.shard.end].fill(shared);
            }
        }
        if let SavedPolicy::Quantized(format) = policy {
            self.res.quantize(&self.gpu, format, self.b * self.t, self.cfg.d_model).map_err(|e| format!("gpt2: {e}"))?;
        }
        self.saved = policy;
        self.fwd_steps = self.forward_steps(self.b, self.t);
        self.bwd_steps = self.build_backward_steps();
        Ok(())
    }

    pub fn set_loss_denominator(&self, tokens: f32) {
        assert!(tokens > 0.0, "the loss denominator must be positive, got {tokens}");
        self.count.set(tokens);
    }

    /// Write the per-position CE gradient weights (`[b·t]`) for the next
    /// `backward`. Panics if [`Self::enable_weighted_loss`] was never called.
    pub fn write_weights(&self, weights: &[f32]) {
        let w = self.weighted_ce.as_ref().expect("Gpt::write_weights: call enable_weighted_loss() first");
        w.write(&self.gpu, weights);
    }

    /// Per-position `log p_θ(target)` for the batch [`Self::forward`] most
    /// recently ran: the negation of `ce_buf`, which [`Self::forward`]
    /// already read back to host to sum into its scalar return. `0.0` at
    /// IGNORE positions, since `ce_value_masked.wgsl` writes exactly `0.0`
    /// there.
    pub fn batch_token_logprobs(&self) -> Vec<f32> {
        let n = (self.b * self.t) as usize;
        self.gpu.read(&self.ce_buf, n).iter().map(|&nll| -nll).collect()
    }

    /// OFFLINE FLOP/OPS cost of the recorded batch forward — walks the step
    /// list, executes nothing. Per this device/stage (a sharded instance
    /// reports only its own layers); see `gpu_core::cost`.
    pub fn cost_fwd(&self) -> gpu_core::cost::CostReport {
        self.gpu.cost_of(self.fwd_steps.steps())
    }

    /// OFFLINE cost of the recorded backward pass.
    pub fn cost_bwd(&self) -> gpu_core::cost::CostReport {
        self.gpu.cost_of(self.bwd_steps.steps())
    }

    pub fn adamw_step(&self, t: u32, lr: f32, wd: f32, adam: model::Adam, clip: Option<f32>, extra_scale: f32) {
        match &self.streamed {
            Some(stream) => {
                if stream.is_layer_streamed() {
                    assert!(self.backward_pending.replace(false), "gpt2 layer-streamed full fine-tune: adamw_step without a backward");
                }
                let args = model::resident_ft::StepArgs { step: t, lr, wd, adam, clip, extra_scale };
                stream.adamw_step(&self.gpu, &self.ps, &self.opt, &self.bwd_steps, &args).unwrap_or_else(|e| panic!("gpt2 layer-streamed update: {e}"));
            }
            None => self.opt.step(&self.gpu, &self.ps, t, lr, wd, adam, clip, extra_scale),
        }
    }

    pub fn read_grad(&self, name: &str) -> Vec<f32> {
        assert!(!self.is_streamed(name), "gpt2: {name} streams through a layer window; no gradient outlives its layer");
        self.ps.read_grad(&self.gpu, name)
    }
    /// Replace `name`'s gradient.
    pub fn write_grad(&self, name: &str, data: &[f32]) {
        assert!(!self.is_streamed(name), "gpt2: {name} streams through a layer window; no gradient outlives its layer");
        self.ps.write_grad(&self.gpu, name, data);
    }
    pub fn read_weight(&self, name: &str) -> Vec<f32> {
        match &self.streamed {
            Some(stream) if stream.holds(name) => stream.read_weight(&self.gpu, name).unwrap_or_else(|e| panic!("gpt2: reading {name}: {e}")),
            _ => self.ps.read_weight(&self.gpu, name),
        }
    }
    pub fn write_weight(&self, name: &str, data: &[f32]) {
        match &self.streamed {
            Some(stream) if stream.holds(name) => stream.write_weight(&self.gpu, name, data).unwrap_or_else(|e| panic!("gpt2: writing {name}: {e}")),
            _ => self.gpu.write(self.w(name), bytemuck::cast_slice(data)),
        }
    }

    fn is_streamed(&self, name: &str) -> bool {
        self.streamed.as_ref().is_some_and(|s| s.holds(name))
    }

    /// Stream every per-layer tensor through a device window under `cfg` (see [`model::streamed`]): the layers'
    /// f32 values and optimizer state move to the host, the device keeps the window's slots. The embeddings, the
    /// head and the final norm stay in the store under its own optimizer.
    pub fn set_resident(&mut self, cfg: &model::resident_ft::ResidentFtConfig) -> Result<(), String> {
        if self.streamed.is_some() {
            return Err("gpt2: the layers already stream".into());
        }
        if self.nestor.is_some() {
            return Err("gpt2: nestor attention runs over a build holding every layer".into());
        }
        let shard = self.shard.clone();
        let layer_of = |name: &str| model::streamed::blocks_layer(name).filter(|&l| shard.owns(l as usize));
        let stream = StreamedStore::convert(&self.gpu, &mut self.ps, cfg.clone(), &layer_of).map_err(|e| format!("gpt2: {e}"))?;
        self.opt.invalidate();
        self.streamed = Some(stream);
        // The recorded passes bound the store's buffers as they were: record them again over the window's slots
        // (which also releases the per-layer buffers they held).
        self.fwd_steps = self.forward_steps(self.b, self.t);
        self.bwd_steps = self.build_backward_steps();
        Ok(())
    }

    /// Logits for every position of a single sequence (B must be 1, t>=len).
    pub fn logits_all(&self, tokens: &[u32]) -> Vec<f32> {
        let t_use = tokens.len() as u32;
        assert!(t_use <= self.t && self.b == 1, "decoder sized too small");
        assert!(self.nestor.is_none(), "gpt2: logits_all attends densely, which a nestor attention build does not; read the training forward's logits");
        let ignore = vec![IGNORE; t_use as usize];
        self.set_batch(tokens, &ignore);
        self.submit_forward(&self.forward_steps(1, t_use));
        self.gpu.read(&self.logits, (t_use * self.cfg.vocab) as usize)
    }

    // ---- incremental KV-cache decode (nanoGPT single-token twin of forward) ----

    /// Reset the incremental KV cache to an empty sequence (next [`Self::step`] is
    /// absolute position 0).
    pub fn reset_cache(&self) {
        self.dec_pos.set(0);
    }

    /// The absolute position the next [`Self::step`] will decode (cache fill level).
    pub fn cache_pos(&self) -> u32 {
        self.dec_pos.get()
    }

    /// Build the lazy decode state (buffers + K/V cache) the first time it is
    /// needed. The fused `attn.qkv.bias` is read back and split into contiguous
    /// per-region `[d]` bias buffers here.
    fn ensure_decode(&self) {
        if self.dec.borrow().is_some() {
            return;
        }
        assert!(self.streamed.is_none(), "gpt2: a layer-streamed build holds a window of its layers; save it and load the checkpoint to decode");
        assert!(self.nestor.is_none(), "gpt2: the cached decode attends densely, which a nestor attention build does not");
        assert!(self.shard.is_whole(self.cfg.n_layers as usize), "step() requires a whole-model shard");
        let c = &self.cfg;
        let d = c.d_model as u64;
        let ff = c.d_ff as u64;
        let nh = c.n_heads as u64;
        let cap = c.block_size;
        let g = &self.gpu;
        let st = |x: u64| g.storage(x);
        let idbuf = || g.buffer("dec_id", 4, gpu_core::BufUsage::STORAGE | gpu_core::BufUsage::COPY_DST);
        let mut res = Vec::new();
        for _ in 0..=c.n_layers as usize {
            res.push(st(d));
        }
        let (mut kcache, mut vcache) = (Vec::new(), Vec::new());
        let (mut qbias, mut kbias, mut vbias) = (Vec::new(), Vec::new(), Vec::new());
        let dd = c.d_model as usize;
        for l in 0..c.n_layers as usize {
            kcache.push(st(cap as u64 * d));
            vcache.push(st(cap as u64 * d));
            let bias = self.ps.read_weight(g, &format!("blocks.{l}.attn.qkv.bias")); // [3d]
            qbias.push(g.storage_init("dec_qbias", &bias[0..dd]));
            kbias.push(g.storage_init("dec_kbias", &bias[dd..2 * dd]));
            vbias.push(g.storage_init("dec_vbias", &bias[2 * dd..3 * dd]));
        }
        let dec = Decode {
            cap,
            tok_id: idbuf(),
            pos_id: idbuf(),
            tok_e: st(d),
            pos_e: st(d),
            res,
            xn1: st(d),
            q: st(d),
            k: st(d),
            v: st(d),
            scores: st(nh * cap as u64),
            probs: st(nh * cap as u64),
            ctx: st(d),
            proj: st(d),
            xmid: st(d),
            ln2_out: st(d),
            fc: st(ff),
            gelu: st(ff),
            ffn_out: st(d),
            xn_final: st(d),
            kcache,
            vcache,
            qbias,
            kbias,
            vbias,
        };
        *self.dec.borrow_mut() = Some(dec);
    }

    /// **Incremental KV-cache decode** of a single token id at the current cache
    /// position, returning the final-LayerNorm hidden state (`[d_model]`) for that
    /// new token. This is the `O(T)`-per-token twin of the `O(T²)` full recompute
    /// ([`Self::logits_all`]): the same dense nanoGPT block math, but only the new
    /// token's Q/K/V are projected; its K/V are appended to the persistent per-layer
    /// cache and a single query attends over positions `0..=pos`. Expressed entirely
    /// in the existing WGSL op set, so it runs on whatever backend `Gpu` selected
    /// (GPU or the wgsl-cpu JIT). Apply the tied head (`tok.weight`) to the returned hidden
    /// row for logits.
    pub fn step(&self, token_id: u32) -> Vec<f32> {
        self.ensure_decode();
        let pos = self.dec_pos.get();
        let hidden = self.decode_at(token_id, pos);
        self.dec_pos.set(pos + 1);
        hidden
    }

    /// Record + run the incremental decode tape for one token at absolute `pos`.
    fn decode_at(&self, token_id: u32, pos: u32) -> Vec<f32> {
        let c = &self.cfg;
        let d = c.d_model;
        let ff = c.d_ff;
        let nh = c.n_heads;
        let hd = c.head_dim();
        let dd = d as usize;
        let t = pos + 1; // cached length after appending this token
        let scale = 1.0f32 / (hd as f32).sqrt();
        let g = &self.gpu;
        let w = |name: &str| self.ps.w(name);
        let dec_ref = self.dec.borrow();
        let dec = dec_ref.as_ref().unwrap();
        let cap_p = dec.cap;
        assert!(pos < dec.cap, "decode pos {pos} exceeds block_size {}", dec.cap);

        // --- token+position embedding: res[0] = tok[id] + pos[pos] ---
        g.write(&dec.tok_id, &[token_id]);
        g.write(&dec.pos_id, &[pos]);
        let mut s: Vec<Step> = Vec::new();
        s.extend(self.embed_tiled(&dec.tok_id, &dec.tok_e, 1));
        s.push(g.step(EMBED, &[&dec.pos_id, w("pos.weight"), &dec.pos_e], &[d, 1], d));
        s.push(g.step(ADD2, &[&dec.tok_e, &dec.pos_e, &dec.res[0]], &[d], d));

        for l in 0..c.n_layers as usize {
            let p = |name: &str| format!("blocks.{l}.{name}");
            // --- attention: LN -> fused-QKV (as three contiguous slices) -> attend ---
            self.ops.layernorm(&mut s, ln_rows(d, 1), &dec.res[l], (w(&p("ln1.weight")), w(&p("ln1.bias"))), &dec.xn1);
            // q/k/v via the fused `attn.qkv.weight [3d,d]` sliced by output-row block
            // (offsets d*d, 2*d*d are large + 256B-aligned) -> contiguous [d] buffers.
            let qkv = Weight::dense_f32(w(&p("attn.qkv.weight")).clone(), 3 * d, d);
            let xn1 = self.ops.act_f32(&dec.xn1, 0, 1, d);
            for (third, out) in [&dec.q, &dec.k, &dec.v].into_iter().enumerate() {
                self.ops.linear_rows(&mut s, qkv.rows(third as u32 * d, d), &xn1, out, 0, DENSE_ROWS);
            }
            s.push(g.step(BIAS_ADD, &[&dec.q, &dec.qbias[l]], &[1, d], d));
            s.push(g.step(BIAS_ADD, &[&dec.k, &dec.kbias[l]], &[1, d], d));
            s.push(g.step(BIAS_ADD, &[&dec.v, &dec.vbias[l]], &[1, d], d));
            // append this token's K/V to the persistent cache (row = pos)
            s.push(g.step(KV_APPEND, &[&dec.k, &dec.kcache[l]], &[d, pos], d));
            s.push(g.step(KV_APPEND, &[&dec.v, &dec.vcache[l]], &[d, pos], d));
            // single-query attention over positions 0..t (MHA: group=1, kv_stride=d)
            s.push(g.step(ATTN_DECODE_SCORES, &[&dec.q, &dec.kcache[l], &dec.scores], &[nh, 1, hd, t, cap_p, d, scale.to_bits()], nh * t));
            s.push(g.step(DECODE_SOFTMAX, &[&dec.scores, &dec.probs], &[nh, t, cap_p], nh));
            s.push(g.step(ATTN_DECODE_APPLY, &[&dec.probs, &dec.vcache[l], &dec.ctx], &[nh, 1, hd, t, cap_p, d], nh * hd));
            self.linear(&mut s, &dec.ctx, w(&p("attn.out.weight")), &dec.proj, (1, d, d));
            s.push(g.step(BIAS_ADD, &[&dec.proj, w(&p("attn.out.bias"))], &[1, d], d));
            s.push(g.step(ADD2, &[&dec.res[l], &dec.proj, &dec.xmid], &[d], d));
            // --- MLP: LN -> fc -> GELU -> proj ---
            self.ops.layernorm(&mut s, ln_rows(d, 1), &dec.xmid, (w(&p("ln2.weight")), w(&p("ln2.bias"))), &dec.ln2_out);
            self.linear(&mut s, &dec.ln2_out, w(&p("mlp.fc.weight")), &dec.fc, (1, d, ff));
            s.push(g.step(BIAS_ADD, &[&dec.fc, w(&p("mlp.fc.bias"))], &[1, ff], ff));
            s.push(g.step(GELU, &[&dec.fc, &dec.gelu], &[ff], ff));
            self.linear(&mut s, &dec.gelu, w(&p("mlp.proj.weight")), &dec.ffn_out, (1, ff, d));
            s.push(g.step(BIAS_ADD, &[&dec.ffn_out, w(&p("mlp.proj.bias"))], &[1, d], d));
            s.push(g.step(ADD2, &[&dec.xmid, &dec.ffn_out, &dec.res[l + 1]], &[d], d));
        }
        let last = c.n_layers as usize;
        self.ops.layernorm(&mut s, ln_rows(d, 1), &dec.res[last], (w("ln.weight"), w("ln.bias")), &dec.xn_final);
        g.submit(&[], &s);
        g.read(&dec.xn_final, dd)
    }

    pub fn save(&self, path: &str) {
        self.save_with_itos(path, None);
    }

    /// Save the checkpoint, optionally embedding the char-tokenizer vocab (`itos`)
    /// in the manifest so inference can reconstruct the tokenizer without the
    /// original dataset. `gpt gen` reads it back via [`Gpt::load_itos`].
    pub fn save_with_itos(&self, path: &str, itos: Option<&[char]>) {
        let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = self
            .ps
            .params
            .iter()
            .map(|(name, _)| (name.clone(), vec![self.ps.numel(name) as u64], self.read_weight(name)))
            .collect();
        let mut config = self.cfg.to_json();
        if let Some(itos) = itos {
            let arr: Vec<Value> = itos.iter().map(|c| Value::from(c.to_string())).collect();
            config["itos"] = Value::Array(arr);
        }
        // "brain/gpt" is the reserved-vendor fallback id, and the card is what
        // makes a checkpoint saved here discoverable by
        // crates/serving/src/model_dir.rs.
        checkpoint::save_carded(path, config, &tensors, &checkpoint::st::ModelCard::new("brain/gpt", "gpt"));
    }

    /// The embedded char-tokenizer vocab from a config object, if it was trained
    /// on a char-level dataset (else `None`, e.g. BPE checkpoints).
    pub fn itos_from_config(cfg: &Value) -> Option<Vec<char>> {
        let arr = cfg.get("itos")?.as_array()?;
        Some(
            arr.iter()
                .filter_map(|v| v.as_str().and_then(|s| s.chars().next()))
                .collect(),
        )
    }

    /// The embedded char-tokenizer vocab from a checkpoint. Reads only the
    /// mmap'd header/config (no tensor data is faulted in).
    pub fn load_itos(path: &str) -> Option<Vec<char>> {
        Self::itos_from_config(&checkpoint::weightio::WeightReader::open(path).ok()?.config())
    }
}

// ---- the architecture-agnostic Model seam (ADR 0001 §2.2/§2.3) ----
//
// GPT is the reference implementation: it already exposes nearly the whole
// surface as inherent methods, so these impls are thin adapters. `set_batch`
// maps `Batch::Lm` onto the inherent two-slice upload; `logits_all` wraps the
// always-present token head in `Some`.

impl model::ModelConfig for GptConfig {
    fn param_list(&self) -> Vec<(String, usize)> {
        GptConfig::param_list(self)
    }
    fn to_json(&self) -> Value {
        GptConfig::to_json(self)
    }
    fn from_json(v: &Value) -> Self {
        GptConfig::from_json(v)
    }
    fn vocab(&self) -> u32 {
        self.vocab
    }
    fn block_size(&self) -> u32 {
        self.block_size
    }
    fn finalize_for_dataset(mut self, vocab: u32, block_size: u32) -> Self {
        self.vocab = vocab;
        self.block_size = block_size;
        self.with_ff_default()
    }
}

impl model::training::TokenObjectives for Gpt {
    fn enable_weighted_loss(&mut self) {
        Gpt::enable_weighted_loss(self)
    }
    fn batch_token_logprobs(&self) -> Vec<f32> {
        Gpt::batch_token_logprobs(self)
    }
    fn set_loss_weights(&self, weights: &[f32]) {
        Gpt::write_weights(self, weights)
    }
    fn set_loss_denominator(&self, tokens: f32) {
        Gpt::set_loss_denominator(self, tokens)
    }
    fn set_logit_scale(&mut self, scale: f32) {
        Gpt::set_logit_scale(self, scale)
    }
}

impl model::Model for Gpt {
    fn optimizer_state(&mut self) -> Option<model::OptimizerState<'_>> {
        Some(model::OptimizerState { gpu: &self.gpu, store: &mut self.ps, optim: &self.opt })
    }

    fn optimizer_parts(&self) -> Option<model::OptimizerParts<'_>> {
        Some(model::OptimizerParts { gpu: &self.gpu, store: &self.ps, optim: &self.opt })
    }
    fn set_saved_policy(&mut self, policy: SavedPolicy) -> Result<(), String> {
        Gpt::set_saved_policy(self, policy)
    }
    fn set_resident(&mut self, cfg: &model::resident_ft::ResidentFtConfig) -> Result<(), String> {
        Gpt::set_resident(self, cfg)
    }
    fn off_device_state(&self) -> Option<&dyn model::OffDeviceState> {
        self.streamed.as_ref().map(|_| self as &dyn model::OffDeviceState)
    }

    type Config = GptConfig;

    fn new(cfg: GptConfig, b: u32, t: u32, init: &HashMap<String, Vec<f32>>) -> Self {
        Gpt::new(cfg, b, t, init)
    }
    fn new_resident(cfg: GptConfig, b: u32, t: u32, init: &HashMap<String, Vec<f32>>, resident: &model::resident_ft::ResidentFtConfig) -> Result<Self, String> {
        Gpt::new_resident_on(Gpu::new(&optim::with_moment_kernels(&PIPELINES)), cfg, b, t, init, resident)
    }

    fn init_weights(cfg: &GptConfig, seed: u64) -> HashMap<String, Vec<f32>> {
        crate::init::init_weights(cfg, seed)
    }

    fn config(&self) -> &GptConfig {
        &self.cfg
    }

    fn set_batch(&self, batch: model::Batch) {
        match batch {
            model::Batch::Lm { tokens, targets } => {
                Gpt::set_batch(self, tokens, targets);
                // An `enable_weighted_loss()`-enabled instance always routes
                // `backward` through `scale_row` (see that method's doc
                // comment) - an ordinary `Batch::Lm` on such an instance must
                // reproduce the unweighted gradient exactly, so weight every
                // position 1.0 rather than leaving the weighted-CE weights
                // stale from a previous `Batch::LmWeighted` call.
                if self.weighted_ce.is_some() {
                    let ones = vec![1.0f32; (self.b * self.t) as usize];
                    self.write_weights(&ones);
                }
            }
            model::Batch::LmWeighted { tokens, targets, weights } => {
                assert!(self.weighted_ce.is_some(), "gpt2::Gpt: Batch::LmWeighted requires enable_weighted_loss() to have been called first");
                Gpt::set_batch(self, tokens, targets);
                self.write_weights(weights);
            }
            _ => panic!("gpt2::Gpt only supports Batch::Lm / Batch::LmWeighted"),
        }
    }

    fn token_objectives(&self) -> Option<&dyn model::training::TokenObjectives> {
        Some(self)
    }
    fn token_objectives_mut(&mut self) -> Option<&mut dyn model::training::TokenObjectives> {
        Some(self)
    }

    fn forward(&self) -> f32 {
        Gpt::forward(self)
    }
    fn backward(&self) {
        Gpt::backward(self)
    }
    fn zero_grads(&self) {
        Gpt::zero_grads(self)
    }

    fn adamw_step(&self, t: u32, lr: f32, wd: f32, adam: model::Adam, clip: Option<f32>, extra_scale: f32) {
        Gpt::adamw_step(self, t, lr, wd, adam, clip, extra_scale)
    }

    fn poll_wait(&self) {
        Gpt::poll_wait(self)
    }

    fn param_names(&self) -> Vec<String> {
        self.ps.params.iter().map(|(n, _)| n.clone()).collect()
    }
    fn read_weight(&self, name: &str) -> Vec<f32> {
        Gpt::read_weight(self, name)
    }
    fn write_weight(&self, name: &str, data: &[f32]) {
        Gpt::write_weight(self, name, data)
    }
    fn read_grad(&self, name: &str) -> Vec<f32> {
        Gpt::read_grad(self, name)
    }

    fn write_grad(&self, name: &str, data: &[f32]) -> Result<(), String> {
        Gpt::write_grad(self, name, data);
        Ok(())
    }

    fn logits_all(&self, tokens: &[u32]) -> Option<Vec<f32>> {
        Some(Gpt::logits_all(self, tokens))
    }

    fn save(&self, path: &str) {
        Gpt::save(self, path)
    }
    fn save_with_itos(&self, path: &str, itos: Option<&[char]>) {
        Gpt::save_with_itos(self, path, itos)
    }
    fn config_json(&self) -> Value {
        self.cfg.to_json()
    }
}

impl model::OffDeviceState for Gpt {
    fn commit(&self, dir: &std::path::Path, step: u32) -> std::io::Result<()> {
        let stream = self.streamed.as_ref().ok_or_else(|| std::io::Error::other("gpt2: no streamed state to commit"))?;
        self.gpu.flush();
        stream.commit(&self.gpu, dir, step)
    }

    fn restore(&self, dir: &std::path::Path, step: u32) -> std::io::Result<()> {
        let stream = self.streamed.as_ref().ok_or_else(|| std::io::Error::other("gpt2: no streamed state to restore"))?;
        self.gpu.flush();
        stream.restore(&self.gpu, dir, step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel this model can dispatch has a cost formula — pins the
    /// FLOP/OPS accounting against silent drift when PIPELINES grows.
    #[test]
    fn pipelines_fully_costed() {
        for (name, _) in PIPELINES.iter() {
            assert!(
                gpu_core::cost::covers(name),
                "kernel '{name}' has no formula in gpu_core::cost::kernel_cost; \
                 add one (its dispatches would otherwise be reported UNCOVERED)"
            );
        }
    }

    #[test]
    fn from_json_checked_accepts_a_real_to_json_round_trip() {
        let c = GptConfig::tiny().to_json();
        assert!(GptConfig::missing_shape_keys(&c).is_empty());
        assert!(GptConfig::from_json_checked(&c).is_ok());
    }

    #[test]
    fn from_json_checked_rejects_a_config_using_the_wrong_key_name() {
        let c = serde_json::json!({"vocab": 65, "block_size": 64, "n_layers": 2, "d_model": 32, "n_heads": 4});
        let err = GptConfig::from_json_checked(&c).expect_err("missing vocab_size/d_ff must be refused");
        assert!(err.contains("vocab_size") && err.contains("d_ff"), "error {err:?} should name the missing keys");
    }

    fn gpu_disabled() -> bool {
        brain_testutil::gpu_tests_skipped()
    }

    /// The streaming `Gpt::load` (mmap `WeightReader`, one tensor uploaded at a
    /// time) yields byte-identical device weights to the eager whole-model-host-
    /// map path (`Gpt::new` over `by_role("")`), and both match the source init
    /// exactly. GPU-gated (testgpu / MOE_SKIP_GPU).
    #[test]
    fn streaming_load_matches_eager() {
        if gpu_disabled() {
            return;
        }
        let cfg = GptConfig::tiny();
        let cfg_json = cfg.to_json();
        let init = crate::init::init_weights(&cfg, 5);
        let tensors: Vec<(String, Vec<u64>, Vec<f32>)> =
            init.iter().map(|(n, v)| (n.clone(), vec![v.len() as u64], v.clone())).collect();
        let path = std::env::temp_dir().join(format!("gpt-stream-parity-{}.st", std::process::id()));
        let p = path.to_str().unwrap();
        checkpoint::st::save_safetensors(p, &tensors, &cfg_json, None).unwrap();

        let eager = Gpt::new(cfg, 1, 8, &checkpoint::load(p).by_role(""));
        let streamed = Gpt::load(p, 1, 8);

        for (name, _) in &eager.ps.params {
            assert_eq!(eager.read_weight(name), streamed.read_weight(name), "weight {name}");
            assert_eq!(&streamed.read_weight(name), &init[name], "streamed {name} vs source");
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn param_list_shapes() {
        let cfg = GptConfig::tiny(); // v=65 d=32 layers=2 ff=128
        let m: HashMap<_, _> = cfg.param_list().into_iter().collect();
        assert_eq!(m["tok.weight"], 65 * 32);
        assert_eq!(m["pos.weight"], 64 * 32);
        assert_eq!(m["blocks.0.mlp.fc.weight"], 128 * 32);
        assert_eq!(m["blocks.1.mlp.proj.weight"], 32 * 128);
        assert!(!m.contains_key("lm_head.weight"), "the head is the token embedding, not a second table");
        assert!(!m.contains_key("lm_head.bias"));
    }

    /// With the head tied, the parameter list of the published GPT-2 small shape is the published count.
    #[test]
    fn the_gpt2_small_shape_has_the_published_parameter_count() {
        let cfg = GptConfig { vocab: 50257, block_size: 1024, n_layers: 12, d_model: 768, n_heads: 12, d_ff: 3072 };
        let total: usize = cfg.param_list().iter().map(|(_, n)| n).sum();
        assert_eq!(total, 124_439_808);
    }

    /// GPT-2 shares one table between the embedding and the head, so the
    /// stage that only heads still needs `tok.weight`, and a pipeline sums the
    /// table's gradient across the two stages that hold it.
    #[test]
    fn a_head_only_shard_holds_the_tied_embedding_table() {
        let cfg = GptConfig::tiny();
        let head_only = Shard { start: 1, end: 2, embed: false, head: true, gpu_index: Shard::ANY_GPU };
        let names: Vec<String> = shard_param_list(&cfg, &head_only).into_iter().map(|(n, _)| n).collect();
        assert!(names.contains(&"tok.weight".to_string()), "{names:?}");
        assert!(!names.contains(&"pos.weight".to_string()), "{names:?}");
        let middle = Shard { start: 1, end: 2, embed: false, head: false, gpu_index: Shard::ANY_GPU };
        assert!(shard_param_list(&cfg, &middle).iter().all(|(n, _)| n != "tok.weight"));
    }

    /// A checkpoint written before the head was tied carries its own
    /// `lm_head.weight`. Loading it would silently discard a trained head, so
    /// it is refused with the reason.
    #[test]
    fn a_checkpoint_with_an_untied_head_is_refused() {
        let cfg = GptConfig::tiny();
        let mut init = crate::init::init_weights(&cfg, 3);
        assert!(reject_untied_head(&init).is_ok());
        init.insert("lm_head.weight".to_string(), vec![0.0; cfg.vocab as usize * cfg.d_model as usize]);
        let err = reject_untied_head(&init).unwrap_err();
        assert!(err.contains("lm_head.weight") && err.contains("tok.weight"), "{err}");
    }

    #[test]
    fn config_json_roundtrip() {
        let cfg = GptConfig { vocab: 100, block_size: 128, n_layers: 3, d_model: 48, n_heads: 6, d_ff: 192 };
        let back = GptConfig::from_json(&cfg.to_json());
        assert_eq!(back.vocab, 100);
        assert_eq!(back.n_layers, 3);
        assert_eq!(back.head_dim(), 8);
    }

    #[test]
    fn forward_finite_and_deterministic() {
        if gpu_disabled() {
            return;
        }
        let cfg = GptConfig { vocab: 65, block_size: 16, n_layers: 2, d_model: 32, n_heads: 4, d_ff: 64 };
        let init = crate::init::init_weights(&cfg, 7);
        let model = Gpt::new_on(gpu_core::testgpu::dev(&PIPELINES), cfg, 2, 8, &init);
        let x: Vec<u32> = (0..16).map(|i| (i * 3 % 65) as u32).collect();
        let y: Vec<u32> = (0..16).map(|i| ((i * 3 + 1) % 65) as u32).collect();
        model.set_batch(&x, &y);
        let l1 = model.forward();
        let l2 = model.forward();
        assert!(l1.is_finite() && l1 > 0.0, "loss {l1}");
        assert!((l1 - l2).abs() < 1e-6, "not deterministic");
        // untrained CE should be near ln(vocab).
        assert!(l1 < 2.0 * (65f32).ln(), "loss implausibly large: {l1}");
    }

    #[test]
    fn backward_grads_finite() {
        if gpu_disabled() {
            return;
        }
        let cfg = GptConfig { vocab: 65, block_size: 16, n_layers: 2, d_model: 32, n_heads: 4, d_ff: 64 };
        let init = crate::init::init_weights(&cfg, 9);
        let model = Gpt::new_on(gpu_core::testgpu::dev(&PIPELINES), cfg, 2, 8, &init);
        let x: Vec<u32> = (0..16).map(|i| (i * 5 % 65) as u32).collect();
        let y: Vec<u32> = (0..16).map(|i| ((i * 5 + 1) % 65) as u32).collect();
        model.set_batch(&x, &y);
        model.zero_grads();
        model.forward();
        model.backward();
        for (name, _) in model.ps.params.iter() {
            assert!(model.read_grad(name).iter().all(|v| v.is_finite()), "nan grad in {name}");
        }
    }

    #[test]
    fn one_adamw_step_reduces_loss_on_fixed_batch() {
        if gpu_disabled() {
            return;
        }
        let cfg = GptConfig { vocab: 65, block_size: 16, n_layers: 2, d_model: 32, n_heads: 4, d_ff: 64 };
        let init = crate::init::init_weights(&cfg, 11);
        let model = Gpt::new_on(gpu_core::testgpu::dev(&PIPELINES), cfg, 2, 8, &init);
        let x: Vec<u32> = (0..16).map(|i| (i * 7 % 65) as u32).collect();
        let y: Vec<u32> = (0..16).map(|i| ((i * 7 + 1) % 65) as u32).collect();
        model.set_batch(&x, &y);
        let before = model.forward();
        for step in 1..=50 {
            model.zero_grads();
            model.forward();
            model.backward();
            model.adamw_step(step, 1e-2, 0.0, Default::default(), Some(1.0), 1.0);
            model.poll_wait();
        }
        let after = model.forward();
        assert!(after < before, "overfit step did not reduce loss: {before} -> {after}");
    }
}
