// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Qwen3 dense decoder Transformer - forward + backprop as WGSL compute
//! dispatches, sharing the engine with the GPT/MoE/PID models (`gpu_core`,
//! `paramstore`, `optim`, `kernels`).
//!
//! Per pre-norm block (no biases anywhere):
//!   h  = RMSNorm(x)·ln1
//!   q,k,v = h·Wq, h·Wk, h·Wv         (separate, GQA: Wk/Wv narrower)
//!   q  = RoPE(QKNorm(q)·q_norm) ;  k = RoPE(QKNorm(k)·k_norm)
//!   x += Wo · GQA-attention(q,k,v)
//!   h  = RMSNorm(x)·ln2
//!   x += Wdown · ( SiLU(Wgate·h) ⊙ (Wup·h) )
//!   logits = Wᵀ · RMSNorm(x)·norm    (W = tok.weight when tied, lm_head.weight when not)
//!   loss   = masked cross-entropy (ignore_index = IGNORE)
//!
//! RoPE uses Qwen's half-split convention + base 1e6 (`rope_base.wgsl`), QK-norm
//! reuses `rmsnorm` over `head_dim`, and a tied head accumulates both the
//! lm_head and embedding gradients into `tok.weight` (matmul_dw then emb_bwd);
//! an untied one has its own `lm_head.weight` ([`QwenConfig::head_weight`]).

use std::cell::Cell;
use std::collections::HashMap;

use serde_json::Value;

use gpu_core::select::Dtype;
use gpu_core::{f, DeviceBuffer, Gpu, Step};
use model::adapter::exec::AdapterRuntime;
use model::adapter::sites::LoraSites;
use model::block::{self, Gqa, KernelIds};
use model::head_ce::{GradScale, HeadBackward, HeadCe, HeadCeConfig, HeadKernels, RowWeights, SparseTargets};
use model::kv_tier::KvElement;
use gpu_core::provider::library::GemmPrecision;
use model::ops::{Act, Ops, TierPolicy, Weight};
use model::saved::{BoundaryStore, SavedFormat, SavedPolicy};
pub use model::Shard;
use optim::Optim;
use paramstore::ParamStore;

use crate::config::{LoraCfg, QwenConfig};

/// Cross-entropy ignore index (masked target positions); the loader's `-1 i32`
/// reinterpreted as `u32`.
pub const IGNORE: u32 = 0xFFFF_FFFF;

// ---- kernel indices (order matches STATIC_PIPELINES) ----
// B7: the per-layer linears (attn q/k/v/o, mlp gate/up/down) no longer
// dispatch through a hand-numbered index here at all - they go through
// `model::ops::Ops` (see `self.ops`/`Weight`/`self.weights` below), which
// resolves its own kernel set BY NAME on a `Gpu` handle sharing this table's
// FULL compiled pipeline set (`pipelines()`, below `STATIC_PIPELINES`). That
// retired six entries this table used to carry positionally (`matmul_reg2`,
// `quant_pack`, `matmul_i8_dyn`, `max_abs_row`, `matmul_i8_gemv`,
// `matmul_gemv`) - deleted here, not just unreferenced,
// since nothing on `self.gpu` needs them any more. Everything else
// (attention/RoPE/norms/embed/LM-head/training backward) is legitimately
// still manual - `Ops` doesn't cover those kernel categories.
/// Plain (untiled) embedding gather - kept in PIPELINES at index 0 for stable
/// indexing; the forward uses the vocab-tiled `EMBED_TILE` instead.
#[allow(dead_code)]
const EMBED: usize = 0;
const MATMUL: usize = 1;
const RMSNORM: usize = 2;
const RMS_INV: usize = 3;
const RMSNORM_DX: usize = 4;
const RMSNORM_DW: usize = 5;
const ROPE: usize = 6;
const ROPE_BWD: usize = 7;
const GQA_SCORES: usize = 8;
const ATTN_SOFTMAX: usize = 9;
const GQA_APPLY: usize = 10;
const GQA_DSCORES: usize = 11;
const GQA_DV: usize = 12;
const GQA_DQ: usize = 13;
const GQA_DK: usize = 14;
const SILU_MUL: usize = 15;
const SILU_DA: usize = 16;
const SILU_DB: usize = 17;
const ADD2: usize = 18;
const CE_VALUE: usize = 19;
#[allow(dead_code)]
const CE_GRAD: usize = 20;
const MATMUL_DX: usize = 21;
const MATMUL_DW: usize = 22;
// 23 is `emb_bwd`, kept registered so the positions after it hold; the embedding gradient is `Ops::embedding_grad`.
const ADAMW: usize = 24;
const GRADNORM_SQ: usize = 25;
const GRAD_SCALE: usize = 26;
const CLIP_COEF: usize = 27;
const GRAD_SCALE_BUF: usize = 28;
const EMBED_TILE: usize = 30;
const MATMUL_DX_REG: usize = 32;
const MATMUL_DW_REG: usize = 33;
const CE_STATS: usize = 34;
const CE_GRAD_STATS: usize = 35;
// Incremental KV-cache decode kernels (single new token vs the growing cache).
const ATTN_DECODE_SCORES: usize = 36;
const DECODE_SOFTMAX: usize = 37;
const ATTN_DECODE_APPLY: usize = 38;
const KV_APPEND: usize = 39;
const ROPE_AT: usize = 40;
// Vision-language residual splice (image-embedding injection). Off unless
// `enable_mm_splice` was called; see `model::vlm`.
const SPLICE: usize = 41;
const SPLICE_BWD: usize = 42;
// Table-driven RoPE for the interleaved M-RoPE path (Qwen3-VL). Off unless
// `enable_mrope` was called; replaces the analytic rope_base on q/k.
const ROPE2D: usize = 43;
// DeepStack residual add (Qwen3-VL): adds a level's merged vision features into
// the residual at the image rows after a layer. Off unless `enable_deepstack`.
const SPLICE_ADD: usize = 44;
// Qwen2 q/k/v projection bias (add fwd, row-sum grad bwd). Used only when
// `cfg.attn_bias` (FastVLM's Qwen2 decoder); Qwen3 is bias-free.
const BIAS_ADD: usize = 45;
const BIAS_GRAD: usize = 46;
// Decode-regime fp32 kernel (A1/A2): workgroup-per-row rmsnorm - the m=1
// shapes KV decode is made of (the matching GEMV now lives behind `Ops`).
const RMSNORM_ROWS: usize = 47;
// Encoder right-padding key mask (FLUX.2 text-encoder parity).
const GQA_SCORES_KMASK: usize = 48;
// Workgroup-per-row softmax over the [B*H*T, T] score slab - the coalesced twin
// of `attn_softmax` (see the kmask attention below).
const SOFTMAX_ROWS: usize = 49;
// `matmul_reg2` with its shared-memory bank conflicts removed; bit-identical
// output, so it is a pure speed swap (see `linear_kernel`, now LM-head-only).
const MATMUL_REG3: usize = 50;
// DeepStack decode's own add: `splice_add`'s `base` lands on `dst` only, but
// decode needs to read `deepstack_bufs[level]` at an offset (`local_row * d`)
// while writing this step's own zero-offset residual row -- see
// `decode_steps`'s own call site.
const SPLICE_ADD_OFFSET_SRC: usize = 53;
const SCALE_ROW: usize = 54;
// The coalesced RMSNorm BACKWARD-x twin of `rmsnorm_dx` (index 4), the
// backward-half counterpart of `rmsnorm_rows` (index 47). `rmsnorm_dx.wgsl`
// gives thread `t` row `t` and walks that whole row TWICE (once for
// `sum(x^2)`, once for `sum(dy*w*x)`), so a warp's 32 loads are `dim` floats
// apart; `rmsnorm_dx_rows` splits the same two reductions across 64 threads of
// one workgroup and is coalesced by construction. Appended at the true end so
// every const above stays put.
const RMSNORM_DX_ROWS: usize = 55;
// Table-driven RoPE for a declared `rope_scaling` (`QwenConfig::rope_table`):
// the same half-split rotation as `rope_base`/`rope_base_bwd`/`rope_at`, with
// each channel's frequency read from the uploaded table. Appended at the end
// so every const above stays put.
const ROPE_TABLE: usize = 56;
const ROPE_TABLE_BWD: usize = 57;
const ROPE_TABLE_AT: usize = 58;
/// `matmul_gemv`: the first kernel [`pipelines`] appends after the static
/// table. Registered for the `Ops` façade; the LoRA `x·Aᵀ` projection also
/// dispatches it directly in the decode regime ([`block::gemv_tier`]).
const MATMUL_GEMV: usize = STATIC_PIPELINES.len();
// Causal GQA flash attention: the forward that also writes the row
// log-sum-exp, and its two backward halves (`block::FlashGqaIds`).
const FLASH_GQA_FWD: usize = 59;
const FLASH_GQA_BWD_DQ: usize = 60;
const FLASH_GQA_BWD_DKV: usize = 61;
/// Per-row cross-entropy plus its softmax statistics, one workgroup per row -
/// the large-vocab replacement of `CE_VALUE` + `CE_STATS` where the device
/// runs cooperative kernels.
const CE_VALUE_STATS_ROWS: usize = 62;
// Column-range copy between row-major matrices (`Qwen::head_tile_passes`).
const COPY_COLS: usize = 63;
// Chunked KV-cache prefill (`Qwen::prefill`, through `block::gqa_chunk_step`):
// the batched attention triad over the decode cache, and its fused twin.
const PAGED_DECODE_SCORES_BATCHED: usize = 64;
const DECODE_SOFTMAX_BATCHED: usize = 65;
const PAGED_DECODE_APPLY_BATCHED: usize = 66;
const PAGED_FLASH_PREFILL: usize = 67;
/// `kv_roundtrip_i8` / `kv_roundtrip_fp8`: keys and values through a KV cache's encoding (see
/// [`Qwen::set_kv_roundtrip`]).
const KV_ROUNDTRIP_I8: usize = 68;
const KV_ROUNDTRIP_FP8: usize = 69;

/// Prompt rows one [`Qwen::prefill`] chunk runs through the batched layer
/// forward on a decode-only build - the row count its activations are sized
/// for. Bounds that build's activation memory independently of the context
/// (~22 MiB for Qwen3-0.6B, ~0.4 GiB for an 8B), while a chunk still fills
/// the GEMMs and the fused attention's 64-row query tiles.
const DECODE_PREFILL_ROWS: u32 = 256;

/// The finest granularity a trimmed training batch's run length is rounded up to ([`Qwen::needed_len`]); longer runs
/// round to an eighth of their power of two, so a dataset meets few distinct lengths and each is recorded once.
pub const TRIM_QUANTUM: u32 = 64;

/// The run length a trimmed batch whose longest supervised row ends at `last` computes, at most the block `t`: with
/// no fixed step, `last` rounded up by an eighth of its power of two and at least to a whole [`TRIM_QUANTUM`] (eight
/// lengths an octave, few recorded passes); with a fixed step ([`Qwen::set_trim_step`]), to a whole step. What a
/// batch planner sizes its batches by.
#[must_use]
pub fn trimmed_len(last: u32, step: Option<u32>, t: u32) -> u32 {
    let q = step.unwrap_or_else(|| (last.max(1).next_power_of_two() / 8).max(TRIM_QUANTUM));
    last.max(1).next_multiple_of(q).min(t)
}

/// The sequences a trimmed batch whose last supervised sequence is `last` computes (`last` rounded up by an eighth
/// of its power of two: exact up to 8, eight counts an octave past it), at most the block's `b`
/// ([`Qwen::enable_batch_trimming`]).
#[must_use]
pub fn trimmed_rows(last: u32, b: u32) -> u32 {
    let last = last.max(1);
    last.next_multiple_of((last.next_power_of_two() / 8).max(1)).min(b)
}

/// The recorded forward and backward of one trimmed run length ([`Qwen::run_tape`]).
type RunTapes = std::sync::Arc<(Tape, Tape)>;
/// The scratch of HiRes streams ([`QwenConfig::hires`]), one layer's worth (the backward rebuilds each layer before
/// differentiating it), index 0 for the attention sublayer and 1 for the MLP: the normed stream `xr = rmsnorm(x) g_read`
/// `[n, outer]`, the sublayer input `u = R xr` `[n, inner]`, the normed output `yn = rmsnorm(y) g_write` `[n, inner]`,
/// and the write `W yn` `[n, outer]` before its residual add; the backward's gradients of those.
struct HiresBufs {
    xr: [DeviceBuffer; 2],
    u: [DeviceBuffer; 2],
    yn: [DeviceBuffer; 2],
    wout: DeviceBuffer,
    d_yn: DeviceBuffer,
    d_inner: DeviceBuffer,
    d_xr: DeviceBuffer,
    d_outer: DeviceBuffer,
}

/// A recorded run: rows, run length, and the LM-head chunks it computes when it skips some.
type RunKey = (u32, u32, Option<model::head_ce::LiveChunks>);

/// The recorded passes of trimmed run lengths a build keeps at once ([`Qwen::run_tape`]): two octaves of lengths.
const RUN_TAPES: usize = 64;

/// Rows every activation buffer of a [`Qwen::new_impl`] build holds: `b·t`
/// for a batched forward, one prefill chunk for a decode-only build (whose
/// single-token decode uses row 0).
pub(crate) fn activation_rows(b: u32, t: u32, decode_only: bool) -> u64 {
    if decode_only {
        DECODE_PREFILL_ROWS.min(t) as u64
    } else {
        b as u64 * t as u64
    }
}

const STATIC_PIPELINES: &[(&str, &str)] = &[
    ("embed", kernels::EMBED),
    ("matmul", kernels::MATMUL),
    ("rmsnorm", kernels::RMSNORM),
    ("rms_inv", kernels::RMS_INV),
    ("rmsnorm_dx", kernels::RMSNORM_DX),
    ("rmsnorm_dw", kernels::RMSNORM_DW),
    ("rope_base", kernels::ROPE_BASE),
    ("rope_base_bwd", kernels::ROPE_BASE_BWD),
    ("gqa_scores", kernels::GQA_SCORES),
    ("attn_softmax", kernels::ATTN_SOFTMAX),
    ("gqa_apply", kernels::GQA_APPLY),
    ("gqa_bwd_dscores", kernels::GQA_BWD_DSCORES),
    ("gqa_bwd_dv", kernels::GQA_BWD_DV),
    ("gqa_bwd_dq", kernels::GQA_BWD_DQ),
    ("gqa_bwd_dk", kernels::GQA_BWD_DK),
    ("silu_mul", kernels::SILU_MUL),
    ("silu_bwd_da", kernels::SILU_BWD_DA),
    ("silu_bwd_db", kernels::SILU_BWD_DB),
    ("add2", kernels::ADD2),
    ("ce_value", kernels::CE_VALUE_MASKED),
    ("ce_grad", kernels::CE_GRAD_MASKED),
    ("matmul_dx", kernels::MATMUL_DX),
    ("matmul_dw", kernels::MATMUL_DW),
    ("emb_bwd", kernels::EMB_BWD),
    ("adamw", kernels::ADAMW),
    ("gradnorm_sq", kernels::GRADNORM_SQ),
    ("grad_scale", kernels::GRAD_SCALE),
    ("clip_coef", kernels::CLIP_COEF),
    ("grad_scale_buf", kernels::GRAD_SCALE_BUF),
    ("axpy", kernels::AXPY),
    ("embed_tile", kernels::EMBED_TILE),
    ("matmul_tile", kernels::MATMUL_TILE),
    ("matmul_dx_reg", kernels::MATMUL_DX_REG),
    ("matmul_dw_reg", kernels::MATMUL_DW_REG),
    ("ce_stats", kernels::CE_STATS),
    ("ce_grad_stats", kernels::CE_GRAD_STATS),
    ("attn_decode_scores", kernels::ATTN_DECODE_SCORES),
    ("decode_softmax", kernels::DECODE_SOFTMAX),
    ("attn_decode_apply", kernels::ATTN_DECODE_APPLY),
    ("kv_append", kernels::KV_APPEND),
    ("rope_at", kernels::ROPE_AT),
    ("splice", kernels::SPLICE),
    ("splice_bwd", kernels::SPLICE_BWD),
    ("rope2d", kernels::ROPE2D),
    ("splice_add", kernels::SPLICE_ADD),
    ("bias_add", kernels::BIAS_ADD),
    ("bias_grad", kernels::BIAS_GRAD),
    ("rmsnorm_rows", kernels::RMSNORM_ROWS),
    ("gqa_scores_kmask", kernels::GQA_SCORES_KMASK),
    ("softmax_rows", kernels::SOFTMAX_ROWS),
    ("matmul_reg3", kernels::MATMUL_REG3),
    // Cooperative grad-norm (optimiser): `gradnorm_part` + `clip_coef_wg` replace
    // the single-threaded `gradnorm_sq`/`clip_coef` walk. `optim::Optim` resolves
    // them BY NAME, so appending them here (and only here) is the whole opt-in.
    ("gradnorm_part", kernels::GRADNORM_PART),
    ("clip_coef_wg", kernels::CLIP_COEF_WG),
    ("splice_add_offset_src", kernels::SPLICE_ADD_OFFSET_SRC),
    // Per-position CE-gradient weighting (model::Batch::LmWeighted /
    // `enable_weighted_loss`) - appended here (and only here) is the whole
    // opt-in, same convention as `gradnorm_part`/`clip_coef_wg` above.
    ("scale_row", kernels::SCALE_ROW),
    // Coalesced RMSNorm backward-x - `block::rmsnorm_bwd` selects it over
    // `rmsnorm_dx` through the same `block::rms_variant` policy the forward
    // half uses for `rmsnorm_rows`. Registering it here is the whole opt-in;
    // `rmsnorm_dx_variant_agreement` below is the numerical gate that buys it.
    ("rmsnorm_dx_rows", kernels::RMSNORM_DX_ROWS),
    ("rope_base_yarn", kernels::ROPE_BASE_YARN),
    ("rope_base_yarn_bwd", kernels::ROPE_BASE_YARN_BWD),
    ("rope_paged_yarn", kernels::ROPE_PAGED_YARN),
    ("flash_attn_causal_gqa", kernels::FLASH_ATTN_CAUSAL_GQA),
    ("flash_attn_causal_gqa_bwd_dq", kernels::FLASH_ATTN_CAUSAL_GQA_BWD_DQ),
    ("flash_attn_causal_gqa_bwd_dkv", kernels::FLASH_ATTN_CAUSAL_GQA_BWD_DKV),
    ("ce_value_stats_rows", kernels::CE_VALUE_STATS_ROWS),
    ("copy_cols", kernels::COPY_COLS),
    ("paged_decode_scores_batched", kernels::PAGED_DECODE_SCORES_BATCHED),
    ("decode_softmax_batched", kernels::DECODE_SOFTMAX_BATCHED),
    ("paged_decode_apply_batched", kernels::PAGED_DECODE_APPLY_BATCHED),
    ("paged_flash_prefill", kernels::PAGED_FLASH_PREFILL),
    ("kv_roundtrip_i8", kernels::KV_ROUNDTRIP_I8),
    ("kv_roundtrip_fp8", kernels::KV_ROUNDTRIP_FP8),
    // Extra targets per position beside the label (`model::head_ce::SparseTargets`), resolved by
    // name by `HeadCe`: appended after every entry an index constant above names.
    ("ce_sparse_targets", kernels::CE_SPARSE_TARGETS),
    ("ce_gather_logprob", kernels::CE_GATHER_LOGPROB),
];

/// This model's FULL kernel set: `STATIC_PIPELINES` (every hand-numbered
/// const above indexes into this - unchanged positions 0..53) followed by
/// the `model::ops::Ops` façade's own required kernels (B7), appended with
/// NO named consts of their own - exactly like `gradnorm_part`/`clip_coef_wg`
/// above, resolved by `Ops::new` purely BY NAME (`Gpu::kernel_index`), never
/// by position.
///
/// **Why these live on `self.gpu`'s own list instead of a second `Gpu` (e.g.
/// `Gpu::new_like`).** A `Step`'s `kind` is an index into the SPECIFIC `Gpu`
/// handle's own compiled pipeline vector - it is NOT portable across two
/// different handles, even two `new_like`d handles on the same physical
/// device, because each independently-built kernel list gets its own
/// pipeline vector with its own index assignment. `forward_steps`/
/// `decode_steps` build ONE combined `Vec<Step>` (mixing `self.gpu.step(...)`
/// calls with `self.ops.act`/`self.ops.matmul`'s own pushes) and submit it
/// through ONE `self.gpu.submit(...)` call - so `self.ops`'s internal `Gpu`
/// MUST resolve every kernel name to the SAME index `self.gpu` would, or a
/// mixed submission dispatches the wrong pipeline at that slot (confirmed the
/// hard way: `Gpu::new_like` initially used here produced exactly that -
/// `self.ops`'s `max_abs_row` index collided with `self.gpu`'s own `silu_mul`
/// slot, a wgpu bind-group-layout validation failure at test time, not a
/// silent corruption, but only because the two pipelines' binding COUNTS
/// happened to differ - a same-shape collision would NOT have been caught by
/// the backend at all). `Ops` is therefore built from `gpu.share()` - "same
/// adapter, queue and compiled pipelines" (`Gpu::share`'s own doc) - which
/// only works if the ORIGINAL handle already compiled every name `Ops::new`
/// looks up; hence this function, not a second kernel list.
/// Panic unless `parent` resolves every kernel of [`pipelines`] to the slot this crate's own handles do: a model built
/// on it records steps by those slots, so a handle built from another kernel list would dispatch the wrong pipelines.
fn assert_shares_pipelines(parent: &Gpu) {
    let list = pipelines();
    for (name, _) in list {
        let want = list.iter().position(|(n, _)| n == name);
        assert_eq!(parent.kernel_index(name), want, "qwen3: the parent device handle was not built from qwen3::pipelines() (kernel '{name}' sits elsewhere); build on another Qwen's gpu()");
    }
}

pub fn pipelines() -> &'static [(&'static str, &'static str)] {
    static LIST: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        let mut v = STATIC_PIPELINES.to_vec();
        v.push(("matmul_gemv", kernels::MATMUL_GEMV));
        // The per-row argmax a teacher-forced score reads beside the loss (`Qwen::score_positions`).
        v.push(("argmax_part", kernels::ARGMAX_PART));
        v.push(("argmax_final", kernels::ARGMAX_FINAL));
        // Device AdamW over bf16 or blockwise-int8 moments (`optim::Optim` resolves them by name).
        v.extend(optim::MOMENT_KERNELS);
        // `Ops::bind` resolves its `(RegisterTiled, F32)` kernel by the NAME
        // "matmul_reg2" - but `matmul_reg3` is the bit-identical, measurably
        // faster twin (identical `Params`, identical tiling, only the
        // shared-memory bank conflicts removed - swept across a wide shape
        // range with zero max|Δ| and a consistent speedup, no shape where
        // preferring `matmul_reg2` is correct) this crate's own
        // `linear_kernel` already prefers. Registering the NAME "matmul_reg2"
        // against the `matmul_reg3` SOURCE is exactly the sanctioned escape
        // hatch `Ops::bind`'s own doc comment describes. It is registered
        // BEFORE the façade set below, so `model::ops::extend_kernel_list`
        // keeps it and skips the façade's plain `matmul_reg2`.
        v.push(("matmul_reg2", kernels::MATMUL_REG3));
        // The runtime LoRA epilogue an attached adapter dispatches
        // (`Qwen::attach_adapter`, `model::dispatch::lora_rows_off`).
        v.push(("lora_delta", kernels::LORA_DELTA));
        // The weight-only int8 variants a LoRA build over an int8 base reads
        // its frozen linears through (`Qwen::new_lora_dt` at `Dtype::I8`).
        // `matmul_gemv` too: a decode step (one row) reads an int8 weight through the workgroup-per-column kernel.
        for (name, src) in [("matmul", kernels::MATMUL), ("matmul_reg3", kernels::MATMUL_REG3), ("matmul_gemv", kernels::MATMUL_GEMV), ("matmul_dx", kernels::MATMUL_DX), ("matmul_dx_reg", kernels::MATMUL_DX_REG)] {
            v.push(kernels::template::int8_weight_variant(name, src, "w", "ws").unwrap());
        }
        // The one-row GEMV over int8 weights a GPU decode step runs (a word of codes a thread, several columns a
        // workgroup): streams the codes at the card's bandwidth where a templated variant reads a byte a thread.
        v.push((W8_GEMV_ONE_ROW, kernels::MATMUL_W8_GEMV));
        // The `model::ops` façade set every `Ops` built on this handle requires
        // (every storage tier, compiled whether or not this crate builds a
        // weight of it), with the frozen-base training kernels the resident
        // FP8 full fine-tune multiplies through (`model::ops::tiled`):
        // appended whole, never re-listed by hand.
        model::ops::extend_kernel_list(&mut v, model::ops::training_kernel_list());
        // Quantized layer-boundary residuals (`model::saved`) pack and unpack on the device.
        model::ops::extend_kernel_list(&mut v, model::saved::kernels());
        model::adapter::exec::add_kernels(&mut v);
        // Native latent sparse attention: the device selection and attention
        // over each query's selection.
        model::ops::extend_kernel_list(&mut v, &model::lsa::device::KERNELS);
        model::ops::extend_kernel_list(&mut v, &model::lsa::native::KERNELS);
        model::ops::extend_kernel_list(&mut v, &gpu_core::sort::KERNELS);
        // The two-stage RMSNorm gain gradient `model::block::rmsnorm_dw_steps` takes over a long batch: one serial
        // pass over every row per channel is most of a large training step otherwise.
        model::ops::extend_kernel_list(&mut v, &[("rmsnorm_dw_part", kernels::RMSNORM_DW_PART), ("rmsnorm_dw_sum", kernels::RMSNORM_DW_SUM)]);
        // Rows of another model's hidden state copied into the residual stream (`Qwen::enable_row_injection`).
        model::ops::extend_kernel_list(&mut v, &[("anchor_rows_copy", kernels::ANCHOR_ROWS_COPY)]);
        // Another model's gradient of a residual stream point added into this one's (`Qwen::enable_residual_grad`).
        model::ops::extend_kernel_list(&mut v, &[("add_inplace", kernels::ADD_INPLACE)]);
        // The emulated low-precision operands of a training build's linears (`Qwen::set_emulated_gemm`).
        model::ops::extend_kernel_list(&mut v, &model::lowprec::KERNELS);
        v
    })
}

/// Pick the GEMM kernel + dispatch thread count for a forward linear
/// `[m,k]·[n,k]ᵀ`. Delegates to `model::block::pick_gemm` (B2: a thin adapter
/// over `backend_api::select::candidates`, whose `GEMM_TILE_MIN_ROWS`/
/// `GEMM_TILE_MIN_COLS` carry the measured P40 crossover this used to restate
/// here) - same math either way (parity gated by `tests/backend_parity` +
/// gradcheck), so this only changes speed. `--naive-gemm` forces the
/// naive kernel.
///
/// B7: the seven per-layer linears (attention q/k/v/o, SwiGLU gate/up/down)
/// no longer call this - they go through `Ops::matmul` (`self.ops`/
/// `self.weights`), which owns its own kernel selection. This function's ONE
/// remaining caller is the LM head (`forward_steps`'s single-tile case):
/// deliberately NOT migrated onto `Ops` (see the B7 ledger entry) - `Ops::act`
/// always quantizes its input eagerly and unconditionally, and the LM head's
/// activation (`xn_final`) is never paired with anything but an `F32` weight
/// (there is no int8 LM head in this crate), so routing it through `Ops`
/// would pay a real `max_abs_row`/`quant_pack` dispatch on every forward for
/// a quantized form nothing ever reads - a measurable prefill-throughput
/// regression for zero benefit. Embedding/LM-head dispatch is explicitly
/// listed as still-legitimately-manual in B7's own scope.
fn linear_kernel(m: usize, n: usize) -> (usize, gpu_core::Dispatch) {
    // `matmul_reg3` = `matmul_reg2` with the shared-memory bank conflicts
    // removed: identical tiling and identical K accumulation order, therefore
    // BIT-IDENTICAL output (measured max_abs 0.0), and measurably faster on the
    // FLUX.2 text encoder's prefill shapes (196 GEMMs at 512 tokens).
    // Same dispatch geometry, and the CPU backend routes both to one AVX2 GEMM.
    block::pick_gemm(m, n, MATMUL, MATMUL_REG3, false)
}

/// The registered name of the weight-only int8 GEMV for one row (see [`pipelines`]).
const W8_GEMV_ONE_ROW: &str = "matmul_w8_gemv";
/// Output columns one workgroup of [`W8_GEMV_ONE_ROW`] computes (its `COLS`): the dispatch is `ceil(n / COLS)`
/// workgroups.
const W8_GEMV_COLS: u32 = 4;

/// Storage-binding offset alignment, in f32 words. WebGPU's
/// `min_storage_buffer_offset_alignment` is 256 B (the downlevel default every
/// adapter brain has met reports), and 256 B / 4 B = 64 f32.
const HEAD_TILE_ALIGN: u32 = 64;

/// `block::vocab_tiles*`'s tiling, re-split so every tile BOUNDARY is a
/// multiple of [`HEAD_TILE_ALIGN`] rows.
///
/// The embedding gather does not need this: `embed_tile` slices only the
/// WEIGHT (offset `v0 * d_model`, already a large multiple of 64 for any real
/// `d_model`) and writes its output through a whole binding. The decode head
/// slices the `[vocab]` OUTPUT too, at word offset `v0`, so `v0` itself has to
/// clear the alignment - and the budget-derived row count generally does not
/// (a P40's 2047 MiB binding limit over `d_model = 4096` yields 65503 rows,
/// which is odd).
///
/// Rounding the stride DOWN keeps every tile inside the budget it was sized
/// for. A single tile needs no alignment at all (its offset is 0), so a small
/// vocab is returned untouched; a stride under one alignment unit (only
/// reachable via an artificially tiny forced tile budget) is raised to
/// one, since a correct binding beats a budget that no real device imposes.
fn align_head_tiles(base: &[(u32, u32)], vocab: u32) -> Vec<(u32, u32)> {
    if base.len() <= 1 {
        return base.to_vec();
    }
    let stride = (base[0].1 / HEAD_TILE_ALIGN * HEAD_TILE_ALIGN).max(HEAD_TILE_ALIGN);
    let mut out = Vec::new();
    let mut v0 = 0u32;
    while v0 < vocab {
        let cnt = stride.min(vocab - v0);
        out.push((v0, cnt));
        v0 += cnt;
    }
    out
}

/// Element count of the `scores`/`probs`/`d_scores` attention buffers a
/// [`Qwen::new_impl`] build allocates: `n_heads * ctx` for a decode-only
/// build, `b * n_heads * t * t` for a batched forward. Every factor is
/// widened to `u64` BEFORE multiplying -- computing `b * n_heads * t * t` in
/// `u32` overflows past `t ~= 16384` (16 heads * 16384^2 already exceeds
/// `u32::MAX`), silently wrapping in release and panicking in debug, well
/// inside the long-context range this crate now serves.
pub(crate) fn attn_score_elems(decode_only: bool, b: u32, n_heads: u32, t: u32) -> u64 {
    if decode_only {
        n_heads as u64 * t as u64
    } else {
        b as u64 * n_heads as u64 * t as u64 * t as u64
    }
}

/// Native latent sparse attention's state on a training build.
struct NativeLsa {
    cfg: model::lsa::LsaConfig,
    /// The attention kernels.
    kernels: model::lsa::native::NativeKernels,
    /// The device selection (index, Ward, read) and its kernels; `None` for
    /// the window-and-sinks baseline, whose selection never changes.
    selector: Option<(model::lsa::native::NativeSelector, model::lsa::native::SelectKernels)>,
    /// Per layer, its selection and the selection inverted per key, packed
    /// (`NativeShape::pack`): filled by the forward, read by the backward.
    index: Vec<DeviceBuffer>,
    /// The row log-sum-exp and the backward's `dO . O`; the backward's
    /// recompute of a layer rewrites them before that layer's backward.
    stats: DeviceBuffer,
}

/// Backward GEMM pickers: tiled `matmul_{dx,dw}_reg` (bit-identical to naive, and a large fraction of the card's
/// fp32 peak) once both output dims fill a 128-tile, else naive. Small LoRA-rank matmuls fall back automatically.
/// `--naive-gemm` forces naive.
fn dx_kernel_bw(m: u32, k: u32) -> (usize, gpu_core::Dispatch) {
    dx_kernel_among(MATMUL_DX, MATMUL_DX_REG, m, k)
}
/// The input-gradient kernel for an `[m, k]` result among a weight tier's
/// `naive` and register-tiled (`reg`) kernels: the tile wherever the shape
/// fills one.
fn dx_kernel_among(naive_kernel: usize, reg_kernel: usize, m: u32, k: u32) -> (usize, gpu_core::Dispatch) {
    block::pick_gemm(m as usize, k as usize, naive_kernel, reg_kernel, false)
}
fn dw_kernel_bw(nrows: u32, k: u32) -> (usize, gpu_core::Dispatch) {
    block::pick_gemm(nrows as usize, k as usize, MATMUL_DW, MATMUL_DW_REG, false)
}



/// The parameter subset a shard holds. A whole shard returns `cfg.param_list()`
/// verbatim (so the single-device store is byte-identical). A partial shard keeps
/// only its layers' weights, plus `tok.weight` when it embeds and/or carries the
/// tied head, and `norm.weight`+head when it is the head stage.
///
/// Public because it is also the *required-tensor set* for a shard-aware
/// import: a loader that will build this shard needs exactly these names and
/// no others, so `crate::import::hf_shard_source` derives its coverage check
/// from here rather than from the full `cfg.param_list()`. Keeping one
/// definition means the set a checkpoint is validated against cannot drift
/// from the set the build actually reads.
pub fn shard_param_list(cfg: &QwenConfig, shard: &Shard) -> Vec<(String, usize)> {
    let full = cfg.param_list();
    if shard.is_whole(cfg.n_layers as usize) {
        return full;
    }
    let head = cfg.head_weight(); // "tok.weight" (tied) or "lm_head.weight"
    let tied = head == "tok.weight";
    full.into_iter()
        .filter(|(name, _)| {
            if let Some(rest) = name.strip_prefix("blocks.") {
                let l: usize = rest.split('.').next().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
                return shard.owns(l);
            }
            match name.as_str() {
                "tok.weight" => shard.embed || (shard.head && tied),
                "norm.weight" => shard.head,
                _ if name == head => shard.head, // untied lm_head
                _ => false,
            }
        })
        .collect()
}

#[derive(Clone)]
struct Layer {
    xn1: DeviceBuffer,
    q_pre: DeviceBuffer,
    q: DeviceBuffer,
    k_pre: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    probs: DeviceBuffer,
    ctx: DeviceBuffer,
    xmid: DeviceBuffer,
    xn2: DeviceBuffer,
    gate_pre: DeviceBuffer,
    up: DeviceBuffer,
    h: DeviceBuffer,
}

mod projection;

pub use model::resident_ft::ResidentPlan;

/// How a FULL fine-tune build holds its trainable state: the precision of every parameter
/// ([`model::TrainPrecision`]), whether the AdamW moments live in host RAM, and - for a resident low-precision
/// build - the plan of the per-layer linears. Passed to the builder; nothing is read from the calling thread except
/// by [`Self::ambient`], the choice the generic `Model::new` constructors (a data-parallel trainer builds its
/// replicas through them) have no room to take.
#[derive(Clone)]
pub struct FullFtBuild {
    pub precision: model::TrainPrecision,
    pub offload: bool,
    pub resident: Option<ResidentPlan>,
}

impl FullFtBuild {
    /// fp32 everything, the moments where the calling thread's [`model::offload::with_adam_offloaded`] scope says.
    pub fn ambient() -> FullFtBuild {
        FullFtBuild { precision: model::TrainPrecision::default(), offload: model::offload::adam_offloaded(), resident: None }
    }
}

/// The `[n, k]` of the per-layer linear `leaf` of `cfg`.
pub(crate) fn linear_dims(cfg: &QwenConfig, leaf: &str) -> (u32, u32) {
    let (d, hq, hkv, ff) = (cfg.d_model, cfg.q_dim(), cfg.kv_dim(), cfg.d_ff);
    match leaf {
        "attn.wq.weight" => (hq, d),
        "attn.wk.weight" => (hkv, d),
        "attn.wv.weight" => (hkv, d),
        "attn.wo.weight" => (d, hq),
        "mlp.gate.weight" => (ff, d),
        "mlp.up.weight" => (ff, d),
        "mlp.down.weight" => (d, ff),
        other => panic!("qwen: unexpected linear leaf {other}"),
    }
}

/// The group of projections that read one activation and so share a basis: the query, key and value projections read
/// the normed residual, the gate and up projections the normed mid residual; the others read an activation of their own.
fn basis_group(leaf: &str) -> Option<&'static str> {
    match leaf {
        "attn.wq.weight" | "attn.wk.weight" | "attn.wv.weight" => Some("attn.qkv"),
        "mlp.gate.weight" | "mlp.up.weight" => Some("mlp.gate_up"),
        _ => None,
    }
}

/// The tensors of `shard` a resident full fine-tune holds in its own state: the linears in the run's encoding, then
/// the vocabulary tables the shard owns (the embedding table, and an untied LM head) in bf16. The norms stay in the
/// parameter store.
///
/// With `projection` the seven linears of a layer form their weight gradient in a basis ([`ResidentSpec::projected`]) of
/// the requested rank, capped at the width each contracts over; the tables stay dense.
pub fn resident_specs(cfg: &QwenConfig, shard: &Shard, projection: Option<model::projgrad::GradientProjection>) -> Vec<model::resident_ft::ResidentSpec> {
    use model::resident_ft::ResidentSpec;
    let mut specs = Vec::new();
    for l in shard.start..shard.end {
        for leaf in crate::q8::Q8::LINEARS {
            let (n, k) = linear_dims(cfg, leaf);
            let spec = ResidentSpec::linear(format!("blocks.{l}.{leaf}"), n, k, l as u32);
            specs.push(match (projection, basis_group(leaf)) {
                (Some(p), Some(group)) => spec.projected(p.rank.min(k)).sharing_basis(format!("blocks.{l}.{group}")),
                (Some(p), None) => spec.projected(p.rank.min(k)),
                (None, _) => spec,
            });
        }
    }
    let head = cfg.head_weight();
    let tied = head == "tok.weight";
    if shard.embed || (tied && shard.head) {
        specs.push(ResidentSpec::table("tok.weight", cfg.vocab, cfg.d_model));
    }
    if !tied && shard.head {
        specs.push(ResidentSpec::table(head, cfg.vocab, cfg.d_model));
    }
    specs
}

/// Refuse a resident full fine-tune that does not fit, before anything is loaded: the planner's arithmetic over the
/// resident weights, gradients, host-side master and state, and the demands of the fp32 norms.
pub fn check_resident_fits(cfg: &QwenConfig, shard: &Shard, plan: &ResidentPlan, projection: Option<model::projgrad::GradientProjection>) -> Result<model::memplan::PlanReport, String> {
    model::resident_ft::check_fits(&plan.cfg, &resident_specs(cfg, shard, projection), &plan.budget())
}

/// The precision of each tensor a resident full fine-tune of `shard` leaves in the parameter store (the norms),
/// checked against what the store trains: the run's precision governs the resident linears and tables, not these
/// ([`model::TrainPrecision::resident_store`]). A choice the device optimizer does not run is an `Err` naming the
/// tensor.
pub fn check_resident_store_precision(cfg: &QwenConfig, shard: &Shard, precision: &model::TrainPrecision) -> Result<Vec<paramstore::precision::ParamPrecision>, String> {
    let resident: std::collections::HashSet<String> = resident_specs(cfg, shard, None).into_iter().map(|s| s.name).collect();
    let store: Vec<(String, usize)> = shard_param_list(cfg, shard).into_iter().filter(|(n, _)| !resident.contains(n)).collect();
    precision.resident_store().resolve(&store, false)
}

/// The emulated low-precision numerics of a training build's per-layer linears ([`Qwen::set_emulated_gemm`]).
struct EmulatedGemm {
    /// Each low-precision linear's numerics by weight name; a linear absent here runs its f32 products.
    linears: HashMap<String, model::lowprec::GemmPrecision>,
    scratch: model::lowprec::EmulatedScratch,
    /// The run seed the random streams are keyed on (`Model::pin_rounding_seed`).
    run_seed: Cell<u64>,
    /// The optimizer update the recorded passes' streams are keyed on (`Model::begin_update`).
    update: u32,
    /// Whether any linear draws random streams, so the recorded passes change with the update.
    seeded: bool,
    /// The run seed the recorded passes were keyed on, once `Model::begin_update` recorded them.
    recorded_seed: Option<u64>,
    report: String,
}

pub struct Qwen {
    pub gpu: Gpu,
    pub cfg: QwenConfig,
    pub ps: ParamStore,
    /// Pipeline shard this instance owns (whole model on GPU 0 by default).
    pub shard: Shard,
    /// The device optimizer, and the host one over the parameters whose moments are offloaded (`Role::Offload`).
    opt: Optim,
    /// The per-layer linears of a resident low-precision full fine-tune, their master copies and state.
    resident: Option<std::cell::RefCell<model::resident_ft::ResidentFullFt>>,
    /// The global gradient norm of the latest clipped resident step (it spans both parameter groups).
    resident_norm: Cell<Option<f32>>,
    /// The bases the resident linears form their weight gradients in, and the schedule that refits them; `None` for
    /// dense gradients.
    projection: Option<projection::ProjectionRun>,
    /// A layer-streamed build defers its backward to [`Qwen::adamw_step`] (which runs it once per pass over the
    /// layers); set by `backward`, cleared by the step and by `zero_grads`.
    backward_pending: Cell<bool>,
    b: u32,
    t: u32,
    count: Cell<f32>,

    tokens: DeviceBuffer,
    /// The distinct ids of `tokens`, padded to `b * t` entries ([`model::ops::uniq_padded`]): the embedding gradient
    /// scatters over these rows only, with one dispatch shape the recorded backward replays. A training build's embed
    /// stage has one.
    tok_uniq: Option<DeviceBuffer>,
    targets: DeviceBuffer,
    res: Vec<DeviceBuffer>,
    /// The layer-boundary residuals in a narrow format ([`SavedPolicy::Quantized`]). `res` then holds two
    /// physical fp32 buffers shared by parity (`res[i]` is `pair[i % 2]`, as `dres`), and the backward decodes
    /// boundary `l` back into `res[l]` before it rebuilds layer `l`.
    res_saved: Option<BoundaryStore>,
    layers: Vec<Layer>,

    // Vision-language embedding splice (empty = off). The forward overwrites
    // each run's residual rows with its image rows (written by the vision
    // front-end via `write_img_embeds`) after the text token-embedding gather,
    // and the backward routes those rows' gradient out (read via
    // `read_d_img_embeds`) instead of into `tok.weight`.
    splice: model::vlm::SpliceRuns,
    // Every row of every sequence is an input embedding row the caller writes (`Qwen::enable_input_rows`): no token
    // gather in the forward, no embedding scatter in the backward.
    input_rows: bool,
    // Rows copied into the residual stream after the embedding from another model's buffer on this device
    // (`Qwen::enable_row_injection`): the source, the `(source row, destination row)` plan and its length.
    injection: Option<RowInjection>,
    // The parameters a residual override withdrew from the optimizer while it is set, so the backward computes no
    // weight gradient it does not read; they return when the override is removed.
    override_frozen: Vec<String>,
    /// The decoder stops at its final-norm hidden states and a caller's own
    /// head takes over the loss ([`Self::enable_external_head`]).
    external_head: Cell<bool>,

    // Interleaved M-RoPE (Qwen3-VL): when set, q/k use the table-driven `rope2d`
    // with these host-precomputed per-token cos/sin tables `[b·t, head_dim/2]`
    // (write via `write_mrope_tables`) instead of the analytic rope_base.
    mrope: Cell<bool>,
    /// The KV cache encoding the attention's keys and values are round-tripped through, when asked
    /// ([`Qwen::set_kv_roundtrip`]).
    kv_roundtrip: Cell<Option<KvElement>>,
    mrope_cos: DeviceBuffer,
    mrope_sin: DeviceBuffer,

    // Reward/advantage-weighted CE gradient (off = None, ordinary supervised
    // training, zero extra dispatch). When enabled via `enable_weighted_loss`,
    // the backward scales `d_logits` per ROW (token position) by the hoisted
    // `WeightedCe`'s weights (`scale_row.wgsl`) into its own scratch buffer,
    // and every downstream consumer (`head` dw/dx) reads that instead of the
    // raw `d_logits`. See `model::Batch::LmWeighted`'s doc comment for the
    // contract this realizes.
    weighted_ce: Option<model::lossw::WeightedCe>,
    /// Extra targets per position beside the label (`TokenObjectives::enable_sparse_targets`), laid out at the run
    /// length row after row as the targets and weights are.
    sparse_targets: Option<model::head_ce::SparseTargets>,
    /// `Some` once `set_logit_scale` was first given a scale other than 1: the
    /// head's logits are then scaled in place right after the LM head GEMM.
    logit_scale: Option<model::logitscale::LogitScale>,

    // Decode-path M-RoPE: a single-row `[1, head_dim/2]` cos/sin table, reused
    // (overwritten) every `step_mrope`/`step_embed_mrope` call rather than
    // sliced from `mrope_cos`/`mrope_sin` above -- those are sized for the
    // batched forward's whole KNOWN sequence, but decode generates tokens
    // beyond it one at a time, so each new token needs its OWN freshly
    // written table (mirrors `qwen3omnimoe::thinker::layer_decode_step`'s pattern:
    // a 1-row table needs no separate "decode" kernel, just `rope2d`'s
    // existing `tmod`-driven table indexing at `rows = tmod = 1`). Always
    // allocated (cheap: `head_dim/2` floats) so `step_mrope` needs no
    // separate `enable_*` call, unlike the batched path's `mrope_cos`/`sin`.
    decode_mrope_cos: DeviceBuffer,
    decode_mrope_sin: DeviceBuffer,

    /// The scaled RoPE table when the config declares a `rope_scaling`;
    /// `None` rotates at the analytic `theta` schedule.
    rope_table: Option<RopeTable>,

    // DeepStack (Qwen3-VL): `(n_rows, n_levels)` over the vision runs in
    // `deepstack_runs` (`(row0, n_rows)` each), and per level one `[n_rows·d]`
    // buffer per run. When set, level `l`'s features are added into the
    // residual at those rows right after decoder layer `l` (for `l <
    // n_levels`). Write each level via `write_deepstack`.
    deepstack: Cell<Option<(u32, u32)>>,
    deepstack_runs: Vec<(u32, u32)>,
    deepstack_bufs: Vec<Vec<DeviceBuffer>>,
    proj: DeviceBuffer,
    mlp_out: DeviceBuffer,
    scores: DeviceBuffer,
    // Additive per-key attention mask ([t] f32; 0 live / -3.4e38 excluded) and
    // its arming flag - the padded-encoder path (`encode_hiddens_padded`).
    kmask: DeviceBuffer,
    kmask_on: Cell<bool>,
    /// The device runs workgroup-cooperative reductions (barriers). Selects the
    /// coalesced workgroup-per-row RMSNorm / softmax; false on the CPU JIT,
    /// which keeps the per-element reference kernels (whose native AVX2 fast
    /// paths are the fast CPU route anyway).
    coop: bool,
    xn_final: DeviceBuffer,
    /// The chunked LM-head cross-entropy (`model::head_ce`); `None` off the head
    /// stage and on a decode-only build, which hold no logits.
    head_ce: Option<HeadCe>,
    /// `[vocab]` output for the DEVICE decode head ([`Qwen::decode_logits`]),
    /// allocated on first use. Deliberately NOT the batched `logits` slab
    /// above: that one is `n · vocab` and is a size-1 dummy on a decode-only
    /// build, which is exactly the allocation a decode build must not
    /// resurrect (~311 MB at vocab 152k, block 512). One decode row is 800 kB
    /// at vocab 200k.
    dec_logits: std::cell::RefCell<Option<DeviceBuffer>>,
    ce_buf: DeviceBuffer,

    // backward temporaries
    dres: Vec<DeviceBuffer>,
    /// The vocab tiles of the embedding and head, decided at build.
    vocab_tiles: Vec<(u32, u32)>,
    d_xn: DeviceBuffer,
    d_tmp: DeviceBuffer,
    dxmid: DeviceBuffer,
    d_ctx: DeviceBuffer,
    d_scores: DeviceBuffer,
    d_q: DeviceBuffer,
    d_k: DeviceBuffer,
    dq_pre: DeviceBuffer,
    dk_pre: DeviceBuffer,
    d_v: DeviceBuffer,
    d_h: DeviceBuffer,
    d_gate_pre: DeviceBuffer,
    d_up: DeviceBuffer,
    inv: DeviceBuffer,

    // LoRA scratch (sized for rank `r`; trivially small when LoRA is off).
    /// The trainable adapter's execution (forward correction, backward), when
    /// `cfg.lora` is set.
    adapter: Option<AdapterRuntime>,
    /// What the forward applies in place of this build's own adapter state
    /// ([`Self::attach_adapter`], [`Self::bypass_adapter`]); `None` applies
    /// the build's own: nothing on a plain build, `cfg.lora`'s trainable
    /// pairs on a LoRA build.
    attached: Option<AdapterOverride>,

    fwd_steps: Tape,
    bwd_steps: Tape,
    /// The per-row argmax ids and their reduction scratch [`Self::score_positions`] reads, allocated on first use.
    argmax_out: std::sync::OnceLock<(DeviceBuffer, DeviceBuffer)>,
    /// Tokens per row the current batch computes: `t`, or, for a training batch whose supervised positions end
    /// early, just past them ([`Self::needed_len`]). The buffers keep their `b * t` capacity; a trimmed batch is
    /// laid out at its run length, row after row.
    t_run: Cell<u32>,
    /// The forward and backward recorded for each trimmed run length met lately, newest last (at most
    /// [`RUN_TAPES`]); cleared whenever the full-length tapes are rebuilt.
    run_tapes: std::cell::RefCell<Vec<(RunKey, RunTapes)>>,
    /// HiRes streams' scratch ([`QwenConfig::hires`]); `None` for a one-width decoder.
    hires: Option<HiresBufs>,
    /// Head skipping is on ([`Self::enable_head_skipping`]).
    head_skip: bool,
    /// The current batch's live LM-head chunks when head skipping is on and the batch leaves a chunk unsupervised.
    live: std::cell::RefCell<Option<model::head_ce::LiveChunks>>,
    // Sequences the current batch computes (`Qwen::enable_batch_trimming`): the block's `b` unless trimmed.
    b_run: Cell<u32>,
    trim_batch: bool,
    // A fixed step of the trimmed run length (`Qwen::set_trim_step`); `None` is the default rule.
    trim_step: Option<u32>,
    // A gradient another model adds to this one's final-norm hidden states (`Qwen::enable_hidden_grad`), cleared once
    // consumed.
    hidden_grad: Option<DeviceBuffer>,
    // Gradients another model adds to this one's residual stream entering a layer (`Qwen::enable_residual_grad`), by
    // layer, with the `add_inplace` kernel; each is cleared once consumed.
    residual_grads: Vec<(usize, DeviceBuffer)>,
    /// The per-layer linears' emulated low-precision GEMM numerics (`Qwen::set_emulated_gemm`); `None` runs f32.
    emulated: Option<EmulatedGemm>,
    /// Auxiliary objective terms beside the next-token loss (`Qwen::set_objectives_with`); `None` trains that loss.
    objectives: Option<std::cell::RefCell<objectives::ObjectiveRun>>,
    /// `[1]`: `1/count` for the current batch, the CE gradient's scale.
    inv_count: DeviceBuffer,
    /// Rows of logits the head holds at once (`model::head_ce::rows_for_budget`).
    head_rows: u32,
    /// The flash-attention kernels, where this is a batched build on a device
    /// that runs them; `None` uses the materialised chain.
    flash: Option<block::FlashGqaIds>,
    /// Native latent sparse attention ([`Qwen::enable_native_lsa`]).
    nlsa: Option<NativeLsa>,
    /// `[b, n_heads, t]` row log-sum-exp the flash forward leaves for the
    /// backward, and the `D = dO·O` scratch the backward pair shares.
    attn_lse: DeviceBuffer,
    attn_dsum: DeviceBuffer,
    /// `[b, n_heads, t, t]` scores/probs for the padded-key-mask forward on a
    /// flash build, which otherwise keeps no such slab.
    kmask_scratch: std::cell::OnceCell<(DeviceBuffer, DeviceBuffer)>,

    // Persistent per-layer KV cache for incremental decode ([max_t, kv_dim] each),
    // and the next absolute position `step` will decode (cache fill level). Sized
    // for the whole model; the decode path requires a single-device (whole) shard.
    kv: std::cell::OnceCell<KvCache>,
    dec_pos: Cell<u32>,
    /// The plain decode tape, built on first use and replayed with its
    /// position uniforms rewritten each token (index 1: with the token
    /// embedding step, 0: without). Cleared whenever what it was recorded
    /// under changes.
    decode_tape: std::cell::RefCell<[Option<DecodeTape>; 2]>,
    /// Rows every activation buffer holds ([`activation_rows`]).
    rows: u32,
    /// Elements `scores` and each layer's `probs` hold - what bounds a
    /// prefill chunk that attends through the materialised triad.
    score_elems: u64,
    /// `[rows]` u32 each: a prefill chunk's one-block block table (all zeros:
    /// the KV cache is the `num_blocks = 1` case of a paged pool) and its
    /// per-row live-key counts - see `block::gqa_chunk_step`.
    chunk_blocks: DeviceBuffer,
    chunk_seq_lens: DeviceBuffer,
    /// The `Ops` façade (B3/B7) this model dispatches its per-layer linears
    /// through - a second handle onto the SAME device AND compiled pipeline
    /// set as `gpu` (`Gpu::share` - see `pipelines()`'s own doc comment for
    /// why sharing, not a second independent kernel list, is required),
    /// resolving kernels by name rather than a hand-numbered index.
    ops: Ops,
    /// Every one of the 7 per-layer linears (`attn.{wq,wk,wv,wo}`/
    /// `mlp.{gate,up,down}`, keyed `blocks.<l>.<leaf>`) this shard owns, as a
    /// `model::ops::Weight` - uniformly at whichever tier the constructor
    /// asked for AND the device's caps allow (`Weight::upload`'s own
    /// `want.promote(caps.numeric)` gate): `F32`, `I8` (needs
    /// `numeric.int8_dot`) or `F16` (needs `numeric.f16 || f16_storage`;
    /// the packed-f16 decode is plain integer/bitcast WGSL, so no device
    /// FEATURE is involved). Replaces the
    /// old per-model `q8` field (an `Option` wrapping `crate::q8::Q8`): the
    /// forward dispatches whatever tier a `Weight` value itself carries,
    /// never a separate on/off flag inspected at dispatch time. The `F32` tier costs no extra
    /// VRAM over the pre-B7 path - it wraps a `.clone()` of the SAME
    /// `DeviceBuffer` `ps` already holds (a cheap `Arc` bump, not a second
    /// upload).
    weights: HashMap<String, Weight>,
    /// The token embedding and the LM head of a LoRA build whose frozen base
    /// is bf16 (both are frozen there): packed two to a `u32`, so a tile of
    /// rows is `d_model / 2` words each. Empty on every other build, whose
    /// tables are the fp32 buffers in `ps`.
    tables: HashMap<String, DeviceBuffer>,
    half_tables: bool,
    /// The embedding and the LM head of a decode build over a checkpoint that stores them block-quantized, held as
    /// the int8 weights they are (`Weight::I8`, one scale per 32-element group, gathered and applied by the
    /// weight-only int8 kernels with fp32 activations). A table the checkpoint stores as floats is not in here: it
    /// stays the fp32 parameter. Empty unless [`Self::int8_base`].
    tables_i8: HashMap<String, Weight>,
    /// The linears are int8 weights read by weight-only kernels (a LoRA build or a decode build at `Dtype::I8` on a
    /// device with the native int8 dot): activations stay fp32.
    int8_base: bool,
    /// True for a [`Self::from_reader_decode`] build: activations are sized for
    /// one prefill chunk and `scores`/`probs` for `n_heads·ctx` (KV-cache
    /// prefill and decode only - the KV cache is the only ctx-scaled
    /// allocation). The batched
    /// forward/backward entry points assert against being called on such an
    /// instance instead of silently reading/writing past the smaller buffers.
    decode_only: bool,
}

/// A recorded batched pass, and the layer boundaries it is submitted at.
///
/// Submitted one layer at a time rather than as one list: at a long block a
/// layer is seconds of device work, and a whole pass handed over in one
/// `submit` becomes one batch the backend waits on as a unit, which a
/// 16k-token backward (tens of seconds on a P40) takes past `--gpu-wait-s`. Short
/// blocks are unaffected: a submission the backend's size valve does not
/// force out still joins the next one.
#[derive(Default)]
struct Tape {
    steps: Vec<Step>,
    /// Exclusive end indices of each segment but the last.
    ends: Vec<usize>,
}

mod edit_seams;
mod objectives;
mod probe_seams;

/// The rows copied over the residual stream at one boundary: another model's hidden states after the embedding
/// ([`Qwen::enable_row_injection`]), or an edit's candidate representations at any boundary
/// ([`model::editing::EditSeams::set_residual_override`]).
struct RowInjection {
    /// The residual boundary the rows replace (`res[boundary]`): 0 after the embedding, `l` after layer `l - 1`.
    boundary: usize,
    src: DeviceBuffer,
    plan: DeviceBuffer,
    rows: u32,
    kernel: usize,
    /// Where the injected rows' gradient goes (another model's [`Qwen::enable_hidden_grad`] buffer), with the reversed
    /// plan; `None` passes no gradient back.
    grad: Option<(DeviceBuffer, DeviceBuffer)>,
    /// For a boundary past the embedding: the plan copying one zero row (`.1`) over each replaced row of the residual
    /// gradient once it is taken, since a replaced row does not depend on the layers below it.
    clear: Option<(DeviceBuffer, DeviceBuffer)>,
}

impl Tape {
    /// End the current segment here.
    fn mark(&mut self) {
        self.ends.push(self.steps.len());
    }

    fn submit(&self, gpu: &Gpu) {
        self.submit_hooked(gpu, &mut |_| {});
    }

    /// Submit the segments in order, reporting [`SegmentEdge::Before`] ahead of segment `i` and
    /// [`SegmentEdge::After`] once it has been submitted, for every segment including an empty one (the segment
    /// index is what a layer-streamed trainer maps to a layer: it loads weights between segments).
    fn submit_hooked(&self, gpu: &Gpu, edge: &mut dyn FnMut(SegmentEdge)) {
        let mut start = 0;
        for (i, &end) in self.ends.iter().chain(std::iter::once(&self.steps.len())).enumerate() {
            edge(SegmentEdge::Before(i));
            if end > start {
                gpu.submit(&[], &self.steps[start..end]);
                start = end;
            }
            edge(SegmentEdge::After(i));
        }
    }
}

/// A boundary of a [`Tape`] segment, with the segment's index.
#[derive(Clone, Copy)]
enum SegmentEdge {
    Before(usize),
    After(usize),
}

/// What the queries of a batched layer forward attend
/// ([`Qwen::layer_fwd_steps`]).
#[derive(Clone, Copy)]
enum Attend {
    /// `b` independent sequences of `t` rows each, causal within their own
    /// rows - the training and scoring forward.
    Causal,
    /// ONE sequence's rows at absolute positions `start..start + rows`: their
    /// K/V are appended to the decode KV cache and each row attends every
    /// cached position up to its own - a prefill chunk.
    Cache { start: u32 },
}

/// The incremental-decode KV cache: one `[t, kv_dim]` key and value buffer
/// per layer.
struct KvCache {
    k: Vec<DeviceBuffer>,
    v: Vec<DeviceBuffer>,
}

impl KvCache {
    fn new(gpu: &Gpu, n_layers: u32, words: u64) -> KvCache {
        KvCache { k: (0..n_layers).map(|_| gpu.storage(words)).collect(), v: (0..n_layers).map(|_| gpu.storage(words)).collect() }
    }
}

/// The layer of `name` when it is one of a block's seven linears
/// (`blocks.<l>.attn.{wq,wk,wv,wo}.weight`, `blocks.<l>.mlp.{gate,up,down}.weight`)
/// in an `n_layers`-deep model - the tensors a LoRA adapter may correct.
fn linear_layer(name: &str, n_layers: u32) -> Option<usize> {
    const LEAVES: [&str; 7] = ["attn.wq", "attn.wk", "attn.wv", "attn.wo", "mlp.gate", "mlp.up", "mlp.down"];
    let (layer, leaf) = name.strip_prefix("blocks.")?.strip_suffix(".weight")?.split_once('.')?;
    let layer: u32 = layer.parse().ok()?;
    (layer < n_layers && LEAVES.contains(&leaf)).then_some(layer as usize)
}

/// A declared RoPE scaling, uploaded once: the per-channel `inv_freq` table,
/// the attention factor every cos/sin is scaled by, and the one-element
/// position buffer the decode rotation reads.
struct RopeTable {
    inv_freq: DeviceBuffer,
    attention_factor: f32,
    /// `[rows]` u32: the absolute position of each row a decode step or a
    /// prefill chunk rotates.
    positions: DeviceBuffer,
}

/// A LoRA adapter held on the device beside an unmodified base: each targeted
/// linear keeps its runtime correction ([`model::dispatch::LoraW`]: `A`, and
/// `B` transposed with `alpha/r` folded in), and every forward adds
/// `B·(A·x)` onto the base linear's output through
/// [`model::dispatch::lora_rows_off`] - the engine's one runtime-LoRA path.
///
/// Because nothing is folded, one resident base serves any adapter or none,
/// switching costs an upload of the adapter alone, and the correction arrives
/// in full on a quantized base, where a fold would be rounded back onto the
/// weight grid (`model::dispatch::LoraW` documents that failure).
struct AttachedLora {
    rank: u32,
    alpha: f32,
    /// Base-weight name (`blocks.<l>.<leaf>`) -> its correction.
    sites: HashMap<String, model::dispatch::LoraW>,
    /// `[rows · rank]` scratch for `A·x`; rows is 1 on a decode-only build.
    xa: DeviceBuffer,
    /// This model's `lora_delta` pipeline index.
    delta_kernel: usize,
}

/// An attached adapter of a kind the low-rank serving path cannot take: its
/// tensors on the device and the runtime that applies them.
struct AttachedRuntime {
    rt: AdapterRuntime,
    rank: u32,
    alpha: f32,
    params: HashMap<String, DeviceBuffer>,
    /// The fp32 base weights of the adapted linears the build holds as fp32 (not in
    /// a storage tier), for the kinds that read them (DoRA).
    bases: HashMap<String, DeviceBuffer>,
}

impl model::adapter::exec::ParamAccess for AttachedRuntime {
    fn base(&self, name: &str) -> Option<&DeviceBuffer> {
        self.bases.get(name)
    }
    fn weight(&self, name: &str) -> &DeviceBuffer {
        &self.params[name]
    }
    fn grad(&self, _name: &str) -> Option<&DeviceBuffer> {
        None
    }
}

impl AttachedRuntime {
    /// Does the attached adapter correct the linear `wname`?
    fn has(&self, wname: &str) -> bool {
        let first = self.rt.cfg().kind.suffixes()[0];
        self.params.contains_key(&model::adapter::device::param_name(wname, first))
    }
}

/// An inference-time replacement for a build's own adapter state. Training
/// refuses to run under one: the backward differentiates the build's own
/// parameters, which an override is not.
enum AdapterOverride {
    /// Apply this adapter instead.
    Lora(AttachedLora),
    /// Apply an adapter that has no low-rank form (IA3, LoKr) through the
    /// shared adapter runtime, beside the unmodified base.
    Runtime(Box<AttachedRuntime>),
    /// Apply no adapter at all: exactly the base weights.
    BaseOnly,
}

/// The tiers a LoRA training build may hold its frozen base in besides fp32:
/// the base is built once from the source tensor and only read afterwards, so
/// any tier the shared quantized-execution contract (`model::ops::tiled`)
/// multiplies forward and differentiates through is admissible.
pub const FROZEN_LORA_TIERS: &[Dtype] = &[Dtype::BF16, Dtype::I8, Dtype::NF4, Dtype::F8E4M3, Dtype::F8E5M2];

impl Qwen {
    /// Load a trainable model (weights + grad + AdamW moments) from a checkpoint.
    /// Streams the weights one tensor at a time off a mmap-backed
    /// [`WeightReader`](checkpoint::weightio::WeightReader) - peak host ≈ one
    /// tensor of f32, never the whole-model `checkpoint::load` + `by_role("")`
    /// host copy. AdamW moments are device zero-init (not read from disk), so
    /// this is byte-identical to the former eager path.
    pub fn load(path: &str, b: u32, t: u32) -> Qwen {
        let (cfg, src) = crate::open_checkpoint(path).unwrap_or_else(|e| panic!("{e}"));
        let shard = Shard::whole(cfg.n_layers as usize);
        Qwen::new_impl(cfg, b, t, &*src, true, shard, &TierPolicy::uniform(Dtype::F32), false, GemmPrecision::Fp32Reference, SavedPolicy::Recompute, &FullFtBuild::ambient(), None)
    }

    /// Load an **inference-only** model: parameters are frozen (weights only, no
    /// grad/AdamW buffers), cutting device memory ~4× - essential for loading a
    /// real 0.6B checkpoint for generation. Builds only the forward graph.
    pub fn load_inference(path: &str, b: u32, t: u32) -> Qwen {
        Self::load_inference_with(path, b, t, Dtype::F32)
    }

    /// Streaming inference load: build from a mmap-backed [`WeightReader`],
    /// uploading one tensor at a time (peak host ≈ one tensor of f32) - never the
    /// `checkpoint::load` + `by_role("")` whole-model host copy. Numerically
    /// identical to [`Qwen::load_inference`]; used by the resident serve path.
    pub fn from_reader_inference(reader: &checkpoint::weightio::WeightReader, b: u32, t: u32) -> Qwen {
        let cfg = Self::brain_config(reader);
        let shard = Shard::whole(cfg.n_layers as usize);
        Qwen::new_impl(cfg, b, t, reader, false, shard, &TierPolicy::uniform(Dtype::F32), false, GemmPrecision::Fp32Reference, SavedPolicy::Recompute, &FullFtBuild::ambient(), None)
    }

    /// Streaming **decode-only** load: like [`Self::from_reader_inference`]
    /// (mmap-backed, one tensor at a time), but shaped for incremental
    /// KV-cache decode only ([`Self::step`]/[`Self::prefill`]/[`Self::step_embed`])
    /// rather than the batched forward. Activations are sized for a single
    /// token (`n = 1`) instead of `b·t`, and `scores`/`probs` for `n_heads·ctx`
    /// instead of `n_heads·ctx²` - the KV cache (`[ctx, kv_dim]` per layer) is
    /// the only allocation that scales with `ctx`. No backward buffers and no
    /// `logits`/`d_logits` buffer (the LM head is applied host-side; see
    /// `sample::generate_kv_stream`). Calling a batched forward/backward entry
    /// point on the result panics loudly rather than reading/writing past the
    /// smaller buffers - use the KV-cache decode API instead.
    pub fn from_reader_decode(reader: &checkpoint::weightio::WeightReader, ctx: u32) -> Qwen {
        let cfg = Self::brain_config(reader);
        let shard = Shard::whole(cfg.n_layers as usize);
        Qwen::new_impl(cfg, 1, ctx, reader, false, shard, &TierPolicy::uniform(Dtype::F32), true, GemmPrecision::Fp32Reference, SavedPolicy::Recompute, &FullFtBuild::ambient(), None)
    }

    /// [`Self::from_reader_decode`], but from an in-memory tensor map instead of
    /// a mmap'd checkpoint file -- e.g. base tensors with a LoRA adapter folded
    /// in (`model::adapter::file::fold_adapter_into`). Pays the whole-model host copy
    /// `from_reader_decode` avoids. To switch adapters on a resident base
    /// without rebuilding, use [`Self::attach_adapter`] instead.
    pub fn from_tensors_decode(cfg: QwenConfig, tensors: &HashMap<String, Vec<f32>>, ctx: u32) -> Qwen {
        let shard = Shard::whole(cfg.n_layers as usize);
        Qwen::new_impl(cfg, 1, ctx, tensors, false, shard, &TierPolicy::uniform(Dtype::F32), true, GemmPrecision::Fp32Reference, SavedPolicy::Recompute, &FullFtBuild::ambient(), None)
    }

    /// [`Self::load_inference`] with the int8 numeric tier: group-wise weight
    /// quantisation + dynamic activation quant, for both batched forwards and
    /// KV-cache decode (the m=1 packed GEMV).
    pub fn load_inference_i8(path: &str, b: u32, t: u32) -> Qwen {
        Self::load_inference_with(path, b, t, Dtype::I8)
    }

    /// Streaming inference load shared by [`Self::load_inference`] and
    /// [`Self::load_inference_i8`]: drive the builder straight off a mmap-backed
    /// [`WeightReader`](checkpoint::weightio::WeightReader), uploading one tensor
    /// at a time - peak host ≈ one tensor of f32, never the whole-model
    /// `checkpoint::load` + `by_role("")` host copy on top of the device copy.
    /// Every non-fp32 tier reads + packs one linear at a time
    /// (`src.with_tensor`, the reader as a
    /// [`TensorSource`](checkpoint::TensorSource), feeding `Weight::upload`
    /// per leaf - see `new_impl`'s `weights` construction).
    fn load_inference_with(path: &str, b: u32, t: u32, dt: Dtype) -> Qwen {
        let (cfg, src) = crate::open_checkpoint(path).unwrap_or_else(|e| panic!("{e}"));
        let shard = Shard::whole(cfg.n_layers as usize);
        Qwen::new_impl(cfg, b, t, &*src, false, shard, &TierPolicy::uniform(dt), false, GemmPrecision::Fp32Reference, SavedPolicy::Recompute, &FullFtBuild::ambient(), None)
    }

    /// The config of a brain checkpoint `reader` has open. The `from_reader_*`
    /// builders read tensors by brain's names, which a GGUF does not use -
    /// that goes through [`crate::open_checkpoint`].
    fn brain_config(reader: &checkpoint::weightio::WeightReader) -> QwenConfig {
        assert!(reader.gguf().is_none(), "a GGUF is built through qwen3::open_checkpoint, which reads it under brain's names");
        QwenConfig::from_reader(reader).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn new(cfg: QwenConfig, b: u32, t: u32, init: &HashMap<String, Vec<f32>>) -> Qwen {
        let shard = Shard::whole(cfg.n_layers as usize);
        Qwen::new_impl(cfg, b, t, init, true, shard, &TierPolicy::uniform(Dtype::F32), false, GemmPrecision::Fp32Reference, SavedPolicy::Recompute, &FullFtBuild::ambient(), None)
    }

    /// A LoRA training build whose frozen base linears are held at the
    /// `dt` storage tier ([`Dtype::BF16`]: half the fp32 bytes), the
    /// adapters and everything else staying fp32. The forward reads the base
    /// through the tier and the backward's input gradient goes through the
    /// same tier's `matmul_dx`, so the adapters see the gradient of the
    /// model the forward computed. The tier is a request (see
    /// [`Self::new_shard_dt`]): ask [`Self::linear_dtype`] what landed.
    pub fn new_lora_dt(cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, dt: Dtype) -> Qwen {
        let shard = Shard::whole(cfg.n_layers as usize);
        Qwen::new_lora_shard_dt(cfg, b, t, init, shard, dt)
    }

    /// [`Self::new_lora_dt`] for one pipeline stage: only `shard`'s layers
    /// (and endpoint weights) are built, read from `init` a tensor at a time.
    pub fn new_lora_shard_dt(cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, shard: Shard, dt: Dtype) -> Qwen {
        Qwen::new_lora_shard_dt_gemm(cfg, b, t, init, shard, dt, GemmPrecision::Fp32Reference)
    }

    /// [`Self::new_lora_shard_dt`] with the arithmetic of the frozen-weight GEMMs chosen:
    /// `Auto` records tensor-core products (bf16 for a bf16 or NF4 base, TF32 for an fp32
    /// base) where the device has them, `Fp32Reference` the exact fp32 kernels. The tapes are
    /// recorded at construction, so the choice is made here, not afterwards.
    pub fn new_lora_shard_dt_gemm(cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, shard: Shard, dt: Dtype, gemm: GemmPrecision) -> Qwen {
        Qwen::new_impl(cfg, b, t, init, true, shard, &TierPolicy::uniform(dt), false, gemm, SavedPolicy::Recompute, &FullFtBuild::ambient(), None)
    }

    /// [`Self::new_lora_dt_gemm`] with the saved-activation policy chosen (`model::saved`, normally the planner's
    /// `memplan::saved_policy`): [`SavedPolicy::Recompute`] keeps fp32 layer-boundary residuals,
    /// [`SavedPolicy::Quantized`] holds them in bf16 or FP8. This trainer rebuilds every layer in the backward,
    /// so [`SavedPolicy::Keep`] is refused.
    pub fn new_lora_dt_saved(cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, dt: Dtype, gemm: GemmPrecision, saved: SavedPolicy) -> Qwen {
        let shard = Shard::whole(cfg.n_layers as usize);
        Qwen::new_impl(cfg, b, t, init, true, shard, &TierPolicy::uniform(dt), false, gemm, saved, &FullFtBuild::ambient(), None)
    }

    /// [`Self::new_lora_dt`] with the GEMM arithmetic chosen (see [`Self::new_lora_shard_dt_gemm`]).
    pub fn new_lora_dt_gemm(cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, dt: Dtype, gemm: GemmPrecision) -> Qwen {
        let shard = Shard::whole(cfg.n_layers as usize);
        Qwen::new_lora_shard_dt_gemm(cfg, b, t, init, shard, dt, gemm)
    }

    /// A LoRA training build whose frozen base holds EACH linear at the tier `tiers` names for it (FP8 attention
    /// next to NF4 MLP, say), the adapters and everything else staying fp32. Every tier must be a frozen LoRA tier
    /// ([`FROZEN_LORA_TIERS`]) or fp32; a source that stores a tensor packed loads it tile by tile into its tier.
    /// [`Self::linear_dtype_of`] and [`Self::precision_report`] state what landed.
    pub fn new_lora_tiers(cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, tiers: &TierPolicy, gemm: GemmPrecision) -> Qwen {
        let shard = Shard::whole(cfg.n_layers as usize);
        Qwen::new_impl(cfg, b, t, init, true, shard, tiers, false, gemm, SavedPolicy::Recompute, &FullFtBuild::ambient(), None)
    }

    /// A FULL fine-tune build with an explicit [`FullFtBuild`]: the precision of every trainable parameter, the
    /// place of the AdamW moments, and optionally the resident low-precision linears of a [`ResidentPlan`]. A choice
    /// this trainer does not run, or a plan that does not fit, is an `Err` naming the parameter or the category,
    /// returned before anything is allocated.
    pub fn new_full(cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, gemm: GemmPrecision, full: &FullFtBuild) -> Result<Qwen, String> {
        Qwen::new_full_on(None, cfg, b, t, init, gemm, full)
    }

    /// [`Self::new_full`] on `parent`'s device (see [`Self::new_training_on`]).
    fn new_full_on(parent: Option<&Gpu>, cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, gemm: GemmPrecision, full: &FullFtBuild) -> Result<Qwen, String> {
        let shard = Shard::whole(cfg.n_layers as usize);
        if let Some(plan) = &full.resident {
            check_resident_store_precision(&cfg, &shard, &full.precision)?;
            let projection = projection::requested(&full.precision);
            if let Some(settings) = projection {
                projection::check_build(&cfg, settings, b, t, plan)?;
            }
            check_resident_fits(&cfg, &shard, plan, projection)?;
        } else {
            full.precision.resolve(&shard_param_list(&cfg, &shard), full.offload)?;
        }
        Ok(Qwen::new_impl(cfg, b, t, init, true, shard, &TierPolicy::uniform(Dtype::F32), false, gemm, SavedPolicy::Recompute, full, parent))
    }

    /// A training build on `parent`'s device (`parent` is another Qwen's [`Self::gpu`], or `None` for the ambient
    /// device), so several decoders trained together are one device and one handle: a full fine-tune under `full`
    /// when `cfg.lora` is `None`, else a LoRA build over an fp32 base (`full` must then be the ambient default).
    /// Refuses, before allocating, what [`Self::new_full`] refuses.
    pub fn new_training_on(parent: Option<&Gpu>, cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, gemm: GemmPrecision, full: &FullFtBuild) -> Result<Qwen, String> {
        if cfg.lora.is_some() {
            if full.resident.is_some() || full.offload {
                return Err("a LoRA build freezes its base; a resident or offloaded full fine-tune does not apply to it".into());
            }
            let shard = Shard::whole(cfg.n_layers as usize);
            return Ok(Qwen::new_impl(cfg, b, t, init, true, shard, &TierPolicy::uniform(Dtype::F32), false, gemm, SavedPolicy::Recompute, &FullFtBuild::ambient(), parent));
        }
        Qwen::new_full_on(parent, cfg, b, t, init, gemm, full)
    }

    /// A forward-only build on `parent`'s device (as [`Self::new_training_on`] places one), its per-layer linears at the
    /// `dt` tier (a request, as [`Self::new_shard_dt`] takes it), for a frozen model that runs teacher-forced beside a
    /// trained one: no gradient, no optimizer state, no backward. With [`Self::enable_input_rows`] it trims each batch
    /// to its supervised rows as a training build does, so the two compute the same rows in the same layout.
    pub fn new_frozen_on(parent: Option<&Gpu>, cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, dt: Dtype, gemm: GemmPrecision) -> Qwen {
        let shard = Shard::whole(cfg.n_layers as usize);
        Qwen::new_impl(cfg, b, t, init, false, shard, &TierPolicy::uniform(dt), false, gemm, SavedPolicy::Recompute, &FullFtBuild::ambient(), parent)
    }

    /// A resident low-precision full fine-tune build (see [`ResidentPlan`]): whole model, fp32 norms, the per-layer
    /// linears at `plan.cfg.value` and the bf16 tables with their master copy off the device. Refuses, before allocating, a
    /// plan that does not fit.
    pub fn new_resident(cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, plan: &ResidentPlan, gemm: GemmPrecision) -> Result<Qwen, String> {
        Qwen::new_full(cfg, b, t, init, gemm, &FullFtBuild { precision: model::TrainPrecision::default(), offload: false, resident: Some(plan.clone()) })
    }

    /// Build a single pipeline **stage**: only the layers (and endpoint weights)
    /// in `shard` are allocated on this device. `train` selects the parameter
    /// roles (offload/LoRA/frozen) exactly as the whole-model path does.
    /// `shard.gpu_index` names the canonical physical card (device registry);
    /// `Shard::ANY_GPU` keeps the ambient selection.
    /// Takes any `checkpoint::TensorSource` - the eager `&HashMap<String,
    /// Vec<f32>>` every existing caller passes (coerces, unchanged), or a
    /// streaming mmap'd `WeightReader`/`RemapSource` pair, which never
    /// materializes the whole checkpoint on the host.
    pub fn new_shard(cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, train: bool, shard: Shard) -> Qwen {
        Qwen::new_shard_gemm(cfg, b, t, init, train, shard, GemmPrecision::Fp32Reference)
    }

    /// [`Self::new_shard`] with the GEMM arithmetic chosen (see [`Self::new_lora_shard_dt_gemm`]).
    pub fn new_shard_gemm(cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, train: bool, shard: Shard, gemm: GemmPrecision) -> Qwen {
        Qwen::new_impl(cfg, b, t, init, train, shard, &TierPolicy::uniform(Dtype::F32), false, gemm, SavedPolicy::Recompute, &FullFtBuild::ambient(), None)
    }

    /// Inference-only shard with the 7 per-layer linears quantized to int8 (DP4A).
    /// Weights are ~4× smaller than fp32, so the whole Qwen3-4B encoder (~4.8 GB of
    /// weights → ~9.5 GB resident) fits a single 24 GB card - where the fp32
    /// encoder (~30 GB resident on non-ReBAR Pascal) does not. Frozen, no LoRA.
    /// See [`Self::new_shard`]'s doc: `init` may be any `TensorSource`.
    ///
    /// A thin alias for [`Self::new_shard_dt`] at [`Dtype::I8`] - there is ONE
    /// implementation of the reduced-precision build, not one per tier.
    pub fn new_shard_i8(cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, shard: Shard) -> Qwen {
        Qwen::new_shard_dt(cfg, b, t, init, shard, Dtype::I8)
    }

    /// Inference-only shard at an explicit **weight storage tier** for the 7
    /// per-layer linears (`crate::q8::Q8::LINEARS`) - the dtype-parameterised
    /// constructor [`Self::new_shard_i8`] is an alias of.
    ///
    /// * [`Dtype::F32`] - identical to `new_shard(.., train = false, ..)`: the
    ///   `Weight`s alias the `ParamStore`'s own buffers, no second upload.
    /// * [`Dtype::I8`] - group-wise symmetric DP4A weights + dynamic
    ///   per-token activation quant (~4× smaller). Needs
    ///   `caps.numeric.int8_dot`.
    /// * [`Dtype::F16`] / [`Dtype::BF16`] - the **storage** tiers: the weight
    ///   is packed two-per-`u32` (`model::half::pack_f16`/`pack_bf16`, exactly
    ///   2× smaller) and decoded back to f32 *inside* the `#w=f16`/`#w=bf16`
    ///   kernel variant with plain integer/bitcast WGSL. The arithmetic stays
    ///   fp32, so **no device feature** (`wgpu::Features::SHADER_F16` and
    ///   friends) is required and the tier is available identically on the CPU
    ///   JIT and wgpu.
    /// * [`Dtype::Q4`] - W4A8, same shape as `I8`.
    ///
    /// The tier is a REQUEST, not a guarantee: `Weight::upload` runs it
    /// through `want.promote(caps.numeric)`, so a device that cannot execute
    /// it lands back on fp32 rather than dispatching a kernel it has no path
    /// for. Ask [`Self::linear_dtype`] what actually happened.
    ///
    /// **Only the 7 per-layer linears change tier** in an inference build.
    /// The token embedding (`tok.weight`) and the LM head stay fp32 there:
    /// host code reads them back as f32 (`read_weight`, the host sampler). A
    /// LoRA training build over a bf16 base freezes both tables and holds them
    /// in bf16 too ([`Self::head_dtype`]), through the `#emb=bf16` / `#w=bf16`
    /// kernel variants. The per-layer RMSNorm/QK-norm gains stay fp32: they
    /// are `[d]`/`[head_dim]` vectors consumed by norm kernels, not GEMMs.
    pub fn new_shard_dt(cfg: QwenConfig, b: u32, t: u32, init: &dyn checkpoint::TensorSource, shard: Shard, dt: Dtype) -> Qwen {
        Qwen::new_impl(cfg, b, t, init, false, shard, &TierPolicy::uniform(dt), false, GemmPrecision::Fp32Reference, SavedPolicy::Recompute, &FullFtBuild::ambient(), None)
    }

    /// [`Self::new_shard_dt`] shaped for **KV-cache decode**, the way
    /// [`Self::from_reader_decode`] is to [`Self::new_shard`] - the two axes
    /// (weight tier, activation shape) were previously only available one at
    /// a time.
    ///
    /// `new_shard_dt` builds the BATCHED forward shape: per-layer activations
    /// at `n = b·t`, `scores`/`probs` at `n_heads·ctx²`, a `logits` buffer at
    /// `n·vocab`, and - because the `bwd` scratch is dummied out by
    /// `decode_only` rather than by `train` - backward buffers, even on an
    /// inference build. A caller that only ever drives `prefill`/`step`/
    /// `step_embed` pays for every one of those and touches none of them.
    ///
    /// That is not a rounding error at real scale. An 8B model with
    /// `vocab = 200000` reaching for int8 to fit a 24 GB card gets its
    /// linears down to ~7 GB and then spends the saving back on batched
    /// scratch it never reads. This constructor is what makes "int8 so it
    /// fits" actually fit.
    ///
    /// Same tier semantics as [`Self::new_shard_dt`]: the request goes
    /// through `Weight::upload`'s own `promote`, so ask [`Self::linear_dtype`]
    /// what landed. Calling a batched forward/backward entry point on the
    /// result panics loudly rather than running past the smaller buffers.
    pub fn new_shard_dt_decode(cfg: QwenConfig, ctx: u32, init: &dyn checkpoint::TensorSource, shard: Shard, dt: Dtype) -> Qwen {
        Qwen::new_shard_tiers_decode(cfg, ctx, init, shard, &TierPolicy::uniform(dt))
    }

    /// [`Self::new_shard_dt_decode`] with each linear at the tier `tiers` names for it, such as the tiers a GGUF
    /// stores ([`crate::stored_weight_policy`]): a Q4_K or Q5_K linear stays a K-quant, every other block format is
    /// int8 ([`gguf::held_tier`]), and a leaf stored as floats takes the policy's default.
    ///
    /// When every linear is int8 and the device runs the int8 dot natively, the build is **weight-only int8**: the
    /// activations stay fp32 and the `#w=w8` kernels decode the weight, so a Q8_0 checkpoint is served with the
    /// values it stores. Its embedding and LM head, when the checkpoint stores them block-quantized, are held as int8
    /// too ([`Self::head_dtype`]); a table stored as floats stays fp32. A device without the native int8 dot reads
    /// the int8 weights through the shared tile decode (W8A8 products), and its tables stay fp32.
    pub fn new_shard_tiers_decode(cfg: QwenConfig, ctx: u32, init: &dyn checkpoint::TensorSource, shard: Shard, tiers: &TierPolicy) -> Qwen {
        Qwen::new_impl(cfg, 1, ctx, init, false, shard, tiers, true, GemmPrecision::Fp32Reference, SavedPolicy::Recompute, &FullFtBuild::ambient(), None)
    }

    /// The shared builder behind every constructor. `decode_only` (set only by
    /// [`Self::from_reader_decode`]) shapes the model for single-token KV-cache
    /// decode instead of the batched forward: activations at `n = 1`,
    /// `scores`/`probs` at `n_heads·ctx` (not `n_heads·ctx²`), no backward
    /// scratch, no `logits`/`d_logits`/CE buffers.
    #[allow(clippy::too_many_arguments)]
    fn new_impl(cfg: QwenConfig, b: u32, t: u32, src: &dyn checkpoint::TensorSource, train: bool, shard: Shard, tiers: &TierPolicy, decode_only: bool, gemm: GemmPrecision, saved: SavedPolicy, full: &FullFtBuild, parent: Option<&Gpu>) -> Qwen {
        let resident = full.resident.as_ref();
        // ONE reduced-precision build, parameterised by the per-linear tier policy - the int8 tier
        // is not a second code path, it is this one at `Dtype::I8`. Every
        // non-fp32 tier is inference-only for the same reason int8 always
        // was: the trainable master copy lives in the fp32 `ParamStore`, and
        // a packed/quantized `Weight` is built ONCE at construction from the
        // source tensor, never re-derived after an optimiser step. A LoRA
        // build freezes the base, so it may hold each linear in any of the
        // frozen tiers, a different one per tensor.
        assert!(
            !(train && tiers.quantizes_anything()) || (cfg.lora.is_some() && tiers.dtypes().all(|dt| dt == Dtype::F32 || FROZEN_LORA_TIERS.contains(&dt))),
            "the {} weight tier is inference-only (a LoRA training build may hold a frozen base in one of {FROZEN_LORA_TIERS:?})",
            tiers.describe()
        );
        assert!(!(decode_only && train), "decode-only build is inference-only");
        // HiRes streams run in a plain fp32 batched build of the whole model: every other path assumes one width.
        if cfg.hires.is_some() {
            let refuse = |path: &str| cfg.check_one_residual_width(path).unwrap_or_else(|e| panic!("qwen3: {e}"));
            if cfg.lora.is_some() {
                refuse("LoRA");
            }
            if tiers.quantizes_anything() {
                refuse("a quantized weight tier");
            }
            if saved.boundary_format() != SavedFormat::F32 {
                refuse("quantized boundary residuals");
            }
            if !shard.is_whole(cfg.n_layers as usize) {
                refuse("a pipeline stage");
            }
            if resident.is_some() {
                refuse("a resident full fine-tune");
            }
        }
        // This trainer always rebuilds a layer in the backward from its saved input (`build_backward_steps`):
        // the policies it can follow are Recompute and Quantized boundaries; Keep has no implementation here.
        assert!(saved.recomputes(), "qwen3 training recomputes each layer in the backward; SavedPolicy::Keep is not available");
        assert!(
            saved.boundary_format() == SavedFormat::F32 || (train && shard.is_whole(cfg.n_layers as usize)),
            "quantized boundary residuals need a whole-model training build (no stage seam or inference path reads the fp32 stream)"
        );
        // An explicitly-placed shard binds its canonical card through the
        // device registry; `Shard::ANY_GPU` (the `Shard::whole` default) keeps
        // the ambient selection (`--device` / scoped `with_gpu`).
        // A build on a parent handle (another Qwen's [`Self::gpu`]) shares its device and compiled pipelines, so the
        // two models' buffers live on one device a single handle can address (one gradient reduction over both).
        let gpu = if let Some(parent) = parent {
            assert_shares_pipelines(parent);
            parent.share()
        } else if shard.gpu_index == Shard::ANY_GPU {
            Gpu::new(pipelines())
        } else {
            Gpu::new_on_index(shard.gpu_index as u32, pipelines())
                .unwrap_or_else(|e| panic!("qwen shard placement: {e}"))
        };
        // Reclaim what previous builds dropped: on wgpu, buffers freed by
        // their last handle stay allocated until the device is polled, and
        // this crate's pipeline is exactly "build, score, drop, build
        // again" - a second build on a not-yet-polled device allocates a
        // second full copy of the weights on top of the first, and OOMs on
        // any card sized for one model. Polling here is a no-op when
        // nothing is pending.
        gpu.poll_wait();
        // A second handle onto the SAME device AND the SAME compiled
        // pipeline set (`Gpu::share`, not `Gpu::new_like` - see `pipelines`'s
        // own doc comment for why index-space compatibility, not just
        // physical-device sharing, is required here) for the `Ops` façade
        // (B7).
        let mut ops = Ops::new(gpu.share()).unwrap_or_else(|e| panic!("qwen: Ops::new: {e}"));
        if train {
            // A training build's GEMMs run the arithmetic its precision names on every handle it dispatches through.
            ops.set_training_gemm_precision(gemm);
            gpu.set_fp32_gemm(ops.fp32_gemm());
        } else {
            ops.set_gemm_precision(gemm);
        }
        // A frozen int8 base is read by the weight-only `#w=w8` kernels and the tile decode, float arithmetic on any device.
        if train && cfg.lora.is_some() {
            ops.hold_packed_by_float_read();
        }
        // Every build runs its steps in submission order on this one stream and already shares its packed
        // activations per shape (`Self::ops_act`), so the bf16 rounding of an activation is shared the same way: a
        // recorded forward and backward (which rebuilds every layer) otherwise hold one rounded copy per layer.
        ops.share_product_scratch();
        if !train {
            // A decode step allocates and frees the same few hundred
            // temporaries every token; on CUDA each is a driver call (and a
            // free synchronises the device) unless the backend keeps the
            // freed blocks. Both handles allocate: `gpu` the activations,
            // `ops` the quantised ones and the GEMM outputs.
            gpu.hold_freed_blocks(true);
            ops.gpu().hold_freed_blocks(true);
        }
        // The parameter set this stage actually holds: the whole list for a whole
        // shard (byte-identical to before), or just this stage's slice otherwise.
        // At any non-fp32 tier the 7 per-layer linears live in `weights`
        // (packed int8/f16/bf16/q4 `Weight`s), NOT the fp32 store - filter
        // them out so no fp32 copy is ever uploaded alongside the packed one.
        // Without this filter an f16 build would be BIGGER than fp32 (1.0x
        // master copy + 0.5x packed), not half the size.
        assert!(resident.is_none() || (train && cfg.lora.is_none() && !tiers.quantizes_anything() && !decode_only), "a resident low-precision build is a full fine-tune: training, no adapter, an fp32 base");
        let quantized = tiers.quantizes_anything() || resident.is_some();
        // A LoRA build freezes the embedding and the head, so a bf16 base
        // holds them in bf16 as well (on a device that runs the tier).
        let lora_base_tier = train && cfg.lora.is_some() && tiers.dtypes().any(|dt| FROZEN_LORA_TIERS.contains(&dt) && ops.lands(dt) == dt);
        // An int8 base reads fp32 activations (its kernels decode the weight): the frozen int8 base of a LoRA build
        // and the resident int8 weights of a quantization-aware full fine-tune.
        // The weight-only `#w=w8` kernels run where the device does the int8 work natively; elsewhere (the CPU JIT cannot
        // compile their register-tiled form) the int8 weights are read through `Ops`' tile decode like every other
        // packed tier.
        // A decode build is weight-only int8 when every linear is: a K-quant beside int8 linears needs the packed
        // int8 activations the others do not read, so a mixed policy keeps the shared W8A8 products.
        let int8_base = ops.caps().numeric.int8_dot && (lora_base_tier && tiers.dtypes().any(|dt| dt == Dtype::I8) || decode_only && tiers.dtypes().all(|dt| dt == Dtype::I8))
            || resident.is_some_and(|r| r.cfg.value == model::resident_ft::ResidentValue::Int8);
        // The tables of a half-precision or int8 base are held in bf16, and so are the trained tables of a resident
        // full fine-tune (its own state holds them).
        let half_tables = (lora_base_tier || resident.is_some()) && Dtype::BF16.promote(&ops.caps().numeric) == Dtype::BF16;
        assert!(resident.is_none() || half_tables, "a resident full fine-tune holds its tables in bf16, which this device does not run");
        assert!(!half_tables || cfg.d_model.is_multiple_of(2), "a bf16 table packs two values to a word, so d_model must be even");
        let is_table = |name: &str| name == "tok.weight" || name == "lm_head.weight";
        // A decode build over weight-only int8 holds a table the checkpoint stores block-quantized as int8 too: a
        // Q8_0 table is its own int8 codes, and widening it to fp32 would hold four times the bytes of the same values.
        let int8_table = |name: &str| decode_only && int8_base && is_table(name) && cfg.d_model.is_multiple_of(model::int8::GROUP as u32) && crate::open::stored_quant(src, name).is_some();
        let plist: Vec<(String, usize)> = shard_param_list(&cfg, &shard)
            .into_iter()
            .filter(|(name, _)| !(quantized && crate::q8::Q8::is_i8_linear(name)) && !(half_tables && is_table(name)) && !int8_table(name))
            .collect();
        // Role assignment:
        //  - inference (`!train`): every parameter Frozen (weights only).
        //  - LoRA training: only `*.lora_a`/`*.lora_b` trainable; base Frozen.
        //  - full training: every parameter Trainable (or Offload).
        let mut ps = if !train {
            let roles = plist
                .into_iter()
                .map(|(n, c)| (n, c, paramstore::Role::Frozen))
                .collect();
            ParamStore::new_with_roles_src(&gpu, roles, src)
        } else if cfg.lora.is_some() {
            let roles = plist
                .into_iter()
                .map(|(n, c)| {
                    let role = model::adapter::device::role_of(&n, &cfg.lora.as_ref().expect("checked by the branch").hp());
                    (n, c, role)
                })
                .collect();
            ParamStore::new_with_roles_src(&gpu, roles, src)
        } else if full.offload && resident.is_none() {
            // Full fine-tuning with the AdamW moments in system RAM (Role::Offload):
            // GPU holds only weight+grad (2×model) instead of 4×model.
            let precisions = full.precision.resolve(&plist, true).unwrap_or_else(|e| panic!("qwen3 full fine-tune (unvalidated build): {e}"));
            let roles: Vec<_> = plist.iter().cloned().map(|(n, c)| (n, c, paramstore::Role::Offload)).collect();
            let mut ps = ParamStore::new_with_roles_src(&gpu, roles, src);
            for ((n, _), p) in plist.iter().zip(precisions) {
                ps.set_precision(n, p);
            }
            ps
        } else {
            // A resident build's store holds only what the resident state does not: those tensors train as the store runs them.
            let precision = if resident.is_some() { full.precision.resident_store() } else { full.precision.clone() };
            precision.resolve(&plist, false).unwrap_or_else(|e| panic!("qwen3 full fine-tune (unvalidated build): {e}"));
            let roles: Vec<_> = plist.into_iter().map(|(n, c)| (n, c, paramstore::Role::Trainable)).collect();
            ParamStore::new_with_policy_src(&gpu, roles, src, &precision.policy)
        };
        if let Some(lora) = cfg.lora.as_ref().filter(|_| train) {
            model::adapter::device::apply_groups(&mut ps, &lora.hp());
        }
        let opt = Optim::new(ADAMW, GRADNORM_SQ, GRAD_SCALE, CLIP_COEF, GRAD_SCALE_BUF);

        // Decode-only: activations for one prefill chunk instead of b·t, and
        // the score/prob extent at n_heads·ctx instead of n_heads·ctx² - the
        // KV cache below is the only allocation left that scales with ctx.
        let n = activation_rows(b, t, decode_only);
        let d = cfg.d_model as u64;
        // The residual stream's width: `d` unless HiRes widens it (`QwenConfig::hires`).
        let w = cfg.residual_width() as u64;
        let ff = cfg.d_ff as u64;
        let v = cfg.vocab as u64;
        let hq = cfg.q_dim() as u64;
        let hkv = cfg.kv_dim() as u64;
        // Batched attention runs the flash kernels wherever the device can -
        // training (forward and backward) and inference alike - so no
        // `[H,T,T]` slab is ever allocated: `scores`/`probs` then keep only
        // the decode extent (`n_heads·t`, for decoding on a batched build).
        // A device without them (the CPU JIT) runs the materialised chain.
        // A decode-only build has no batched forward to route. The estimator
        // (`footprint::runs_flash`) states this same condition.
        let flash = (!decode_only && block::FlashGqaIds::supported(&gpu, cfg.head_dim)).then_some(block::FlashGqaIds { fwd: FLASH_GQA_FWD, bwd_dq: FLASH_GQA_BWD_DQ, bwd_dkv: FLASH_GQA_BWD_DKV, native: !ops.tensor_gemm().is_reference_pinned() });
        let bht2 = attn_score_elems(decode_only || flash.is_some(), b, cfg.n_heads, t);
        let st = |x: u64| gpu.storage(x);

        let tokens = gpu.buffer(
            "tokens",
            n * 4,
            gpu_core::BufUsage::STORAGE | gpu_core::BufUsage::COPY_DST,
        );
        let tok_uniq = (train && shard.embed).then(|| gpu.storage(n));
        let targets = gpu.buffer(
            "targets",
            n * 4,
            gpu_core::BufUsage::STORAGE | gpu_core::BufUsage::COPY_DST,
        );

        // Residual stream: `res[i]` is live only at this shard's boundaries
        // (`start..=end`); non-boundary indices are size-1 dummies so the model's
        // absolute `res[l]`/`res[l+1]` indexing is preserved unchanged. For a
        // whole shard every index is live - identical to the single-device path.
        let mut res = Vec::new();
        let mut dres = Vec::new();
        // The backward reads `dres[l+1]` and writes `dres[l]` and nothing
        // else, one layer at a time, so two physical buffers alternating by
        // parity serve every index - the boundaries (`dres[start]`,
        // `dres[end]`) included, each still holding its final value when read.
        let dres_pair = if train { [st(n * w), st(n * w)] } else { [st(1), st(1)] };
        let res_saved = (saved.boundary_format() != SavedFormat::F32).then(|| {
            BoundaryStore::new(&gpu, saved.boundary_format(), cfg.n_layers as usize + 1, n as u32, d as u32).unwrap_or_else(|e| panic!("qwen: {e}"))
        });
        let res_pair = res_saved.as_ref().map(|_| [st(n * d), st(n * d)]);
        for i in 0..=cfg.n_layers as usize {
            let live = i >= shard.start && i <= shard.end;
            res.push(match (&res_pair, live) {
                (Some(pair), _) => pair[i % 2].clone(),
                (None, true) => st(n * w),
                (None, false) => st(1),
            });
            // `dres[l]` is the gradient w.r.t. the residual entering layer
            // `l`, read only by `build_backward_steps` - never touched by a
            // pure forward pass. Gated on `train` (not `!decode_only`, which
            // used to allocate it for EVERY `!decode_only` build regardless
            // of whether backward ever runs - `decode_only` builds always
            // have `train == false`, see the `new_impl` assert above, so
            // this is a strict generalisation, not a behaviour change for
            // that case).
            dres.push(if live && train { dres_pair[i % 2].clone() } else { st(1) });
        }
        let dummy_layer = || Layer {
            xn1: st(1), q_pre: st(1), q: st(1), k_pre: st(1), k: st(1), v: st(1),
            probs: st(1), ctx: st(1), xmid: st(1), xn2: st(1), gate_pre: st(1), up: st(1), h: st(1),
        };
        // Per-layer scratch: `forward_steps`/`decode_submit` process layer `l`
        // strictly before layer `l+1` and only ever read `lb.*` from WITHIN
        // that one layer's own dispatch sequence - the value that actually
        // crosses a layer boundary is `res[l+1]`, never `lb.xn1`/`lb.q`/etc.
        // So every layer's temporaries are the SAME physical buffers,
        // overwritten each layer, instead of one resident copy per layer
        // (N_LAYERS copies of buffers only one of which is ever live).
        //
        // Training included: the backward recomputes layer `l`'s forward from
        // the saved `res[l]` immediately before differentiating it
        // (`build_backward_steps`), so activation memory is one layer's worth
        // plus the residual stream rather than every layer's - the difference
        // between a few thousand trainable tokens and tens of thousands. The
        // price is one more forward through the layers per step.
        let shared = Layer {
            xn1: st(n * d),
            q_pre: st(n * hq),
            q: st(n * hq),
            k_pre: st(n * hkv),
            k: st(n * hkv),
            v: st(n * hkv),
            probs: st(bht2),
            ctx: st(n * hq),
            xmid: st(n * w),
            xn2: st(n * d),
            gate_pre: st(n * ff),
            up: st(n * ff),
            h: st(n * ff),
        };
        let layers: Vec<Layer> = (0..cfg.n_layers as usize).map(|l| if shard.owns(l) { shared.clone() } else { dummy_layer() }).collect();
        // `inv` must hold the per-row RMS for the largest norm: QK-norm-q has
        // n*n_heads rows (>= n*n_kv and >= n).
        let inv_rows = n * cfg.n_heads as u64;
        // The widest projection output across all adapter sites.
        let max_out = hq.max(ff).max(d).max(hkv);
        let adapter = cfg.lora.as_ref().map(|lora| AdapterRuntime::new(&gpu, lora, n as u32, max_out as u32));

        // Head-only buffers (final norm + lm_head + cross-entropy). Only the last
        // pipeline stage carries them; on other stages they are size-1 dummies -
        // this is where sharding saves the most (`logits`/`d_logits` are
        // `n·vocab`, ~311 MB each at vocab 152k, block 512).
        let head = shard.head;
        let hd_v = |x: u64| if head { st(x) } else { st(1) };
        // Decode-only builds skip the CE-head buffers (the LM head is applied
        // host-side, see `sample::generate_kv_stream`) and all backward scratch
        // (backward never runs - `train` is forced false), regardless of `head`.
        let hd_or_dummy = |x: u64| if decode_only { st(1) } else { hd_v(x) };
        // The LM head's logits live one row chunk at a time (`head_chunks`):
        // `n·vocab` floats is 9.9 GB at 16k tokens and vocab 152k, past both
        // the storage-binding limit and any sensible share of the card.
        let head_rows = model::head_ce::rows_for_budget(n, v, block::tile_budget_words_for(&gpu));
        // A packed table's rows are `d / 2` words, so it tiles (and, below
        // the binding limit, does not) by that width.
        let all_tables_i8 = shard_param_list(&cfg, &shard).iter().filter(|(n, _)| is_table(n)).all(|(n, _)| int8_table(n));
        let vocab_tiles = block::vocab_tiles_on(&gpu, v, if half_tables { w / 2 } else if all_tables_i8 { w / 4 } else { w });
        // Backward scratch: read only by `build_backward_steps`/`backward`,
        // which never run unless `train`. The old gate here was
        // `decode_only` alone, so a batched forward-only build
        // (`train=false, decode_only=false` - exactly what
        // `Qwen::new_shard(..., false, ...)` passes) still paid for a full
        // set of backward-shaped buffers it could never dispatch into.
        // `decode_only` builds are always `train == false` too (see the
        // `new_impl` assert above), so this is a strict generalisation of
        // the old condition, not a behaviour change for that case.
        let bwd = |x: u64| if train { st(x) } else { st(1) };

        // Per-layer linear weights (B7): every layer this shard owns gets its 7
        // projections as a `model::ops::Weight`, built ONCE here. A non-fp32
        // `dt` is handed straight to `Weight::upload` - its own
        // `want.promote(ops.caps().numeric)` is the ONE capability gate
        // (never blindly sending int8/f16 dispatch work to a device that
        // can't execute it, unlike the old `q8.rs` path, which quantized
        // unconditionally regardless of
        // backend). The `else` (fp32) arm does NOT go through `Weight::
        // upload` - it wraps a `.clone()` of the buffer `ps` already holds
        // (a cheap `Arc` bump, `backend_api::DeviceBuffer`'s own doc comment),
        // so the common non-i8 case costs no extra VRAM or re-upload.
        let resident_ft = resident.map(|plan| {
            let specs = resident_specs(&cfg, &shard, projection::requested(&full.precision));
            model::resident_ft::ResidentFullFt::new(&ops, plan.cfg.clone(), specs, src, &plan.budget()).unwrap_or_else(|e| panic!("qwen: {e}"))
        });
        // Host staging for tiled uploads: one tile at a time, whatever the tensor size.
        let staging = checkpoint::packed::BoundedWorkspace::new(checkpoint::packed::MemoryBudget::new(64 << 20, 0));
        let mut weights: HashMap<String, Weight> = HashMap::new();
        for l in shard.start..shard.end {
            for leaf in crate::q8::Q8::LINEARS {
                let name = format!("blocks.{l}.{leaf}");
                let (wn, wk) = linear_dims(&cfg, leaf);
                let (wn, wk) = (wn as usize, wk as usize);
                let w = if let Some(ft) = &resident_ft {
                    ft.weight(ft.index_of(&name).expect("every per-layer linear is a resident tensor")).clone()
                } else if quantized {
                    // Each linear goes through the packed loader at ITS OWN tier: a checkpoint that stores it
                    // packed streams tile by tile into the resident weight, never through a whole f32 tensor.
                    let built = gguf::upload_weight(&ops, src, &name, wn, wk, tiers.want(&name), &staging).unwrap_or_else(|| panic!("qwen: missing init weight {name} at {:?}", tiers.want(&name)));
                    // An mmap-backed source's pages behind this tensor can go now: this loop is the ONE place
                    // the 7 per-layer quantized linears - QKVO + MLP gate/up/down, the overwhelming majority of
                    // a transformer's bytes - are ever read.
                    src.advise_drop(&name);
                    built
                } else {
                    Weight::F32 { w: ps.w(&name).clone(), n: wn as u32, k: wk as u32 }
                };
                weights.insert(name, w);
            }
        }

        let mut tables: HashMap<String, DeviceBuffer> = HashMap::new();
        if let Some(ft) = &resident_ft {
            for i in ft.tables() {
                tables.insert(ft.specs()[i].name.clone(), ft.table_words(i).clone());
            }
        } else if half_tables {
            for (name, _) in shard_param_list(&cfg, &shard).into_iter().filter(|(n, _)| is_table(n)) {
                let built = model::ops::upload_from_source(&ops, src, &name, v as usize, w as usize, Dtype::BF16, &staging);
                assert!(built.is_some(), "qwen: missing init weight {name}");
                src.advise_drop(&name);
                let Some(Weight::BF16 { w, .. }) = built else { unreachable!("a bf16 upload is a bf16 weight") };
                tables.insert(name, w);
            }
        }

        let mut tables_i8: HashMap<String, Weight> = HashMap::new();
        for (name, _) in shard_param_list(&cfg, &shard).into_iter().filter(|(n, _)| int8_table(n)) {
            let built = model::ops::upload_from_source(&ops, src, &name, v as usize, w as usize, Dtype::I8, &staging).unwrap_or_else(|| panic!("qwen: missing init weight {name}"));
            src.advise_drop(&name);
            tables_i8.insert(name, built);
        }

        // Incremental-decode KV cache: one [t, kv_dim] key/value buffer per layer.
        // Only meaningful for a whole (single-device) model - `step` asserts that -
        // so allocate for every layer regardless of `shard`. A training build
        // allocates it on its first decode instead: at a long block it is
        // gigabytes a step never reads.
        let kv = std::cell::OnceCell::new();
        if !train {
            let _ = kv.set(KvCache::new(&gpu, cfg.n_layers, t as u64 * hkv));
        }

        let decode_mrope_cos = st((cfg.head_dim / 2) as u64);
        let decode_mrope_sin = st((cfg.head_dim / 2) as u64);
        let rope_table = cfg.rope_table().map(|(inv_freq, attention_factor)| RopeTable {
            inv_freq: gpu.storage_init("rope_inv_freq", &inv_freq),
            attention_factor,
            positions: st(n),
        });
        let chunk_blocks = st(n);
        gpu.write(&chunk_blocks, &vec![0u32; n as usize]);
        let attn_stat_len = if flash.is_some() { b as u64 * cfg.n_heads as u64 * t as u64 } else { 1 };
        // The LM head over the (possibly bf16-packed) table, as a float-read
        // `Weight` sharing the table's buffer.
        let head_ce = (shard.head && !decode_only).then(|| {
            let name = cfg.head_weight();
            let table = tables.get(name).unwrap_or_else(|| ps.w(name)).clone();
            let head = if half_tables { Weight::BF16 { w: table, n: v as u32, k: w as u32 } } else { Weight::F32 { w: table, n: v as u32, k: w as u32 } };
            let kernels = HeadKernels {
                ce_value: CE_VALUE,
                ce_value_stats_rows: Some(CE_VALUE_STATS_ROWS),
                ce_stats: CE_STATS,
                ce_grad_stats: CE_GRAD_STATS,
                grad_scale: GRAD_SCALE,
                grad_scale_buf: GRAD_SCALE_BUF,
                scale_row: SCALE_ROW,
                copy_cols: COPY_COLS,
                matmul_dw: MATMUL_DW,
                matmul_dw_reg: Some(MATMUL_DW_REG),
            };
            HeadCe::new(&ops, w as u32, v as u32, &head, HeadCeConfig { rows_per_chunk: head_rows as u32, tile_budget_words: None }, kernels)
                .unwrap_or_else(|e| panic!("qwen: LM head: {e}"))
        });
        let cfg_hires = cfg.hires;
        let projection = projection::requested(&full.precision).zip(resident_ft.as_ref()).map(|(settings, ft)| {
            let seed = resident.and_then(|plan| plan.cfg.seed).expect("a projected build was checked to carry the run's seed");
            projection::ProjectionRun::new(settings, &cfg, &shard, ft, seed)
        });
        let mut m = Qwen {
            cfg,
            b,
            t,
            count: Cell::new(1.0),
            ps,
            shard,
            resident: resident_ft.map(std::cell::RefCell::new),
            projection,
            resident_norm: Cell::new(None),
            backward_pending: Cell::new(false),
            opt,
            tokens,
            tok_uniq,
            targets,
            res,
            layers,
            splice: model::vlm::SpliceRuns::none(),
            input_rows: false,
            injection: None,
            override_frozen: Vec::new(),
            external_head: Cell::new(false),
            mrope: Cell::new(false),
            kv_roundtrip: Cell::new(None),
            mrope_cos: st(1),
            mrope_sin: st(1),
            weighted_ce: None,
            sparse_targets: None,
            logit_scale: None,
            decode_mrope_cos,
            decode_mrope_sin,
            rope_table,
            deepstack: Cell::new(None),
            deepstack_runs: Vec::new(),
            deepstack_bufs: Vec::new(),
            proj: st(n * d),
            mlp_out: st(n * d),
            scores: st(bht2),
            // Not ctx-scaled in the decode-only build: unused there (no padded
            // encoder mask during single-token decode), so the only allocation
            // left that scales with ctx is the KV cache below.
            kmask: if decode_only { st(1) } else { st(t as u64) },
            kmask_on: Cell::new(false),
            coop: gpu.caps().workgroup_reductions,
            xn_final: hd_v(n * w),
            head_ce,
            dec_logits: std::cell::RefCell::new(None),
            ce_buf: hd_or_dummy(n),
            dres,
            vocab_tiles,
            // The head's input gradient (residual width) and the layers' normed-input gradient share it.
            d_xn: bwd(n * d.max(w)),
            d_tmp: bwd(n * d),
            dxmid: bwd(n * w),
            d_ctx: bwd(n * hq),
            d_scores: bwd(if flash.is_some() { 1 } else { bht2 }),
            d_q: bwd(n * hq),
            d_k: bwd(n * hkv),
            dq_pre: bwd(n * hq),
            dk_pre: bwd(n * hkv),
            d_v: bwd(n * hkv),
            d_h: bwd(n * ff),
            d_gate_pre: bwd(n * ff),
            d_up: bwd(n * ff),
            inv: bwd(inv_rows),
            adapter,
            attached: None,
            res_saved,
            fwd_steps: Tape::default(),
            bwd_steps: Tape::default(),
            argmax_out: std::sync::OnceLock::new(),
            t_run: Cell::new(t),
            run_tapes: Default::default(),
            hires: cfg_hires.map(|_| HiresBufs {
                xr: [st(n * w), st(n * w)],
                u: [st(n * d), st(n * d)],
                yn: [st(n * d), st(n * d)],
                wout: st(n * w),
                d_yn: bwd(n * d),
                d_inner: bwd(n * d),
                d_xr: bwd(n * w),
                d_outer: bwd(n * w),
            }),
            head_skip: false,
            live: Default::default(),
            b_run: Cell::new(b),
            trim_batch: false,
            trim_step: None,
            hidden_grad: None,
            residual_grads: Vec::new(),
            emulated: None,
            objectives: None,
            inv_count: bwd(1),
            head_rows: head_rows as u32,
            flash,
            attn_lse: st(attn_stat_len),
            attn_dsum: st(attn_stat_len),
            kmask_scratch: std::cell::OnceCell::new(),
            kv,
            dec_pos: Cell::new(0),
            decode_tape: std::cell::RefCell::new([None, None]),
            rows: n as u32,
            score_elems: bht2,
            nlsa: None,
            chunk_blocks,
            chunk_seq_lens: st(n),
            ops,
            weights,
            tables,
            half_tables,
            tables_i8,
            int8_base,
            decode_only,
            gpu,
        };
        // Decode-only builds never call the batched forward_steps (its dispatch
        // sizes assume the b·t-sized buffers this build deliberately doesn't
        // have) - the KV-cache decode path builds its own tape per call
        // (`decode_submit`). `forward()`/`run_forward()` assert against being
        // called on a decode-only instance rather than relying on this being empty.
        m.fwd_steps = if decode_only { Tape::default() } else { m.forward_steps(m.b, m.t) };
        m.bwd_steps = if train { m.build_backward_steps() } else { Tape::default() };
        m
    }

    pub fn set_batch(&self, x: &[u32], y: &[u32]) {
        // `embed_tile.wgsl` (the batched forward's embedding gather) tile-gates
        // its own reads, so an out-of-vocab token here can't OOB-read the way
        // decode_submit's single-token EMBED could - but it silently leaves
        // that position's embedding row at whatever the buffer previously held
        // (no tile ever claims it), which is a correctness bug, not a crash.
        // Same root cause as the decode-path segfault (a checkpoint/tokenizer
        // vocab mismatch); fail loudly here too rather than serving garbage.
        if let Some(&bad) = x.iter().find(|&&t| t as usize >= self.cfg.vocab as usize) {
            panic!("batched-forward token id {bad} exceeds vocab {} (checkpoint/tokenizer mismatch?)", self.cfg.vocab);
        }
        let run = self.needed_len(y);
        self.t_run.set(run);
        let b_run = self.needed_rows(y);
        self.b_run.set(b_run);
        let (tokens, targets): (std::borrow::Cow<[u32]>, std::borrow::Cow<[u32]>) = if run == self.t && b_run == self.b {
            (x.into(), y.into())
        } else {
            // The first `b_run` rows' first `run` tokens, row after row: what the trimmed forward and backward read.
            let (t, run) = (self.t as usize, run as usize);
            let rows = |v: &[u32]| v.chunks(t).take(b_run as usize).flat_map(|row| row[..run].iter().copied()).collect::<Vec<u32>>();
            (rows(x).into(), rows(y).into())
        };
        self.gpu.write(&self.tokens, &tokens);
        if let Some(uniq) = &self.tok_uniq {
            self.gpu.write(uniq, &model::ops::uniq_padded(&tokens, (self.b * self.t) as usize));
        }
        self.gpu.write(&self.targets, &targets);
        *self.live.borrow_mut() = if self.head_skip && !self.external_head.get() { Some(self.head_ce().live_chunks(&targets)).filter(model::head_ce::LiveChunks::skips_any) } else { None };
        let c = y.iter().filter(|&&v| v != IGNORE).count();
        self.count.set(c.max(1) as f32);
        if let Some(t) = &self.sparse_targets {
            t.clear(&self.gpu);
        }
    }

    /// The tokens per row worth computing for `targets` (`b` rows of `t`): a training batch needs nothing past the
    /// last supervised position of its longest row. The model is causal and each row attends only to itself, so a
    /// row's tail past its last supervised position changes no earlier activation and adds no loss and no gradient;
    /// skipping it makes a record padded to the block cost its own length (rounded up by at most an eighth, at least
    /// to whole [`TRIM_QUANTUM`]s, so a run of records needs few recorded passes). The full row is kept by a build that is not training, and by
    /// every build whose passes read the whole row: quantized boundaries (sized for it), a pipeline stage (its
    /// neighbours run the whole row), an external head, an image splice, DeepStack, M-RoPE, native sparse
    /// attention, a scaled loss, the padded-key mask and a layer-streamed full fine-tune. A weighted loss trims: its weights
    /// are laid out at the run length as the targets are ([`Self::write_weights`]), and a trimmed position carries no
    /// target, so its weight multiplies a zero gradient.
    fn needed_len(&self, targets: &[u32]) -> u32 {
        let trimmable = ((self.trains_or_reads_rows() && !self.external_head.get()) || self.trims_hidden())
            && self.res_saved.is_none()
            && self.shard.embed
            && self.shard.head
            && self.splice.is_empty()
            // Another model's injected rows name rows of the whole block; an edit's residual override maps its
            // positions after the batch is set, so it holds in a trimmed layout too.
            && self.injection.as_ref().is_none_or(|inj| inj.clear.is_some())
            && self.deepstack.get().is_none()
            && !self.mrope.get()
            && self.nlsa.is_none()
            && self.logit_scale.is_none()
            && !self.kmask_on.get()
            // A layer-streamed build loads each layer as the whole block's recorded forward reaches it and runs its
            // backward layer by layer in the update: both over the block.
            && !self.layer_streamed()
            && targets.len() == (self.b * self.t) as usize;
        if !trimmable {
            return self.t;
        }
        let last = targets.chunks(self.t as usize).map(|row| row.iter().rposition(|&v| v != IGNORE).map_or(0, |i| i + 1)).max().unwrap_or(0) as u32;
        // An eighth of the length's power of two, at least the trim quantum: at most 12.5 % past the record, eight
        // lengths an octave.
        trimmed_len(last, self.trim_step, self.t)
    }

    /// Whether a batch may be trimmed at all: a training build, or a forward-only one fed input rows
    /// ([`Self::new_frozen_on`]), whose rows past the last target change nothing it is read for.
    fn trains_or_reads_rows(&self) -> bool {
        !self.bwd_steps.steps.is_empty() || self.input_rows
    }

    /// Whether a forward-only build with the head moved out trims its batch: one that asked to
    /// ([`Self::enable_batch_trimming`]), whose caller reads [`Self::forward_hidden`] at the positions its targets mark
    /// (an embedder's last tokens). A training build's [`Self::backward_hidden`] takes a gradient for every row of the
    /// block, so it never trims with the head moved out.
    fn trims_hidden(&self) -> bool {
        self.external_head.get() && self.trim_batch && self.bwd_steps.steps.is_empty()
    }

    /// Tokens per row the current batch computes ([`Self::needed_len`]).
    pub fn run_len(&self) -> u32 {
        self.t_run.get()
    }

    /// Rows (sequences) the current batch computes: the block's `b`, or fewer on a build that trims its batch
    /// ([`Self::enable_batch_trimming`]).
    pub fn batch_run(&self) -> u32 {
        self.b_run.get()
    }

    /// Compute only the leading rows of a batch that carry a target (rounded up by at most an eighth, [`trimmed_rows`],
    /// so a run of batches needs few recorded passes), so a batch filled to a token budget rather than to the
    /// block's row count costs what it holds. The rows past the last supervised one are not computed and their
    /// input is ignored. Not with a weighted loss or extra targets, whose per-position buffers are laid out for every
    /// row; a build that does not trim (see [`Self::needed_len`]) computes every row as before. On a forward-only
    /// build with the head moved out ([`Self::enable_external_head`]) a target only marks a position the caller reads
    /// from [`Self::forward_hidden`], and the rows and length are trimmed the same way.
    pub fn enable_batch_trimming(&mut self) {
        self.trim_batch = true;
    }

    /// Trim a batch's rows to a whole multiple of `step` tokens ([`trimmed_len`]) instead of the default rule: a
    /// planner that buckets its batches by length wastes less on rounding, at the price of more recorded passes.
    pub fn set_trim_step(&mut self, step: u32) {
        assert!(step > 0, "the trim step must be positive");
        self.trim_step = Some(step);
    }

    /// The rows a batch of `targets` computes ([`Self::enable_batch_trimming`]).
    fn needed_rows(&self, targets: &[u32]) -> u32 {
        let trimmable = self.trim_batch
            && ((self.trains_or_reads_rows() && !self.external_head.get()) || self.trims_hidden())
            && self.weighted_ce.is_none()
            && self.sparse_targets.is_none()
            && self.res_saved.is_none()
            && self.shard.embed
            && self.shard.head
            && self.splice.is_empty()
            && self.deepstack.get().is_none()
            && !self.mrope.get()
            && self.nlsa.is_none()
            && self.logit_scale.is_none()
            && !self.kmask_on.get()
            && self.resident.is_none()
            && targets.len() == (self.b * self.t) as usize;
        if !trimmable {
            return self.b;
        }
        let last = targets.chunks(self.t as usize).rposition(|row| row.iter().any(|&v| v != IGNORE)).map_or(1, |i| i + 1) as u32;
        trimmed_rows(last, self.b)
    }

    /// The recorded forward and backward of a batch trimmed to `rows` rows of `run` tokens, recorded on first use.
    fn run_tape(&self, rows: u32, run: u32, live: Option<&model::head_ce::LiveChunks>) -> RunTapes {
        let key: RunKey = (rows, run, live.cloned());
        let mut tapes = self.run_tapes.borrow_mut();
        if let Some(i) = tapes.iter().position(|(shape, _)| *shape == key) {
            let hit = tapes.remove(i);
            tapes.push(hit);
        } else {
            if tapes.len() == RUN_TAPES {
                tapes.remove(0);
            }
            // A forward-only build records no backward.
            let backward = if self.bwd_steps.steps.is_empty() { Tape::default() } else { self.build_backward_steps_live(rows, run, live) };
            tapes.push((key, std::sync::Arc::new((self.forward_steps_live(rows, run, live), backward))));
        }
        tapes.last().expect("just pushed").1.clone()
    }

    /// Whether the current batch computes the whole block.
    fn whole_block(&self) -> bool {
        self.run_len() == self.t && self.batch_run() == self.b
    }

    /// Divides the current batch's loss and gradient by `tokens` rather than
    /// by the batch's own count of supervised positions. Batches accumulated
    /// into one optimiser step name the step's mean count here, so the step
    /// is a mean over its supervised tokens and a short record counts for
    /// what it holds instead of as much as a long one. Call after
    /// [`Self::set_batch`], which resets the denominator to the batch's own.
    pub fn set_loss_denominator(&self, tokens: f32) {
        assert!(tokens > 0.0, "the loss denominator must be positive, got {tokens}");
        self.count.set(tokens);
    }

    fn w(&self, name: &str) -> &DeviceBuffer {
        self.ps.w(name)
    }
    fn g(&self, name: &str) -> &DeviceBuffer {
        self.ps.g(name)
    }

    /// The gradient of table `name` (the embedding, an untied head) and its dtype: the resident state's on a resident
    /// full fine-tune, the parameter store's fp32 one where the table trains there, `None` for a frozen table.
    fn table_grad(&self, name: &str) -> Option<(DeviceBuffer, model::ops::GradDtype)> {
        if let Some(ft) = &self.resident {
            let ft = ft.borrow();
            if let Some(i) = ft.index_of(name) {
                return Some((ft.grad_buffer(i).clone(), ft.grad_dtype()));
            }
        }
        self.trainable(name).then(|| (self.g(name).clone(), model::ops::GradDtype::F32))
    }

    /// The embedding / LM-head table `name`: its packed bf16 buffer on a
    /// build that holds the tables in bf16, else the fp32 parameter.
    fn table(&self, name: &str) -> &DeviceBuffer {
        self.tables.get(name).unwrap_or_else(|| self.ps.w(name))
    }

    /// Words of one row of table `name`: `d_model`, half that packed in bf16, a quarter of it as int8 codes. Tile
    /// offsets and sizes into the table are in these.
    fn table_row_words(&self, name: &str) -> u64 {
        let packing = if self.half_tables {
            2
        } else if self.tables_i8.contains_key(name) {
            4
        } else {
            1
        };
        self.cfg.residual_width() as u64 / packing
    }

    /// Whether the int8 linears are read by the weight-only kernels (fp32 activations) rather than as int8 products
    /// that quantize the activations too: true where the device runs the int8 dot natively.
    pub fn weight_only_int8(&self) -> bool {
        self.int8_base
    }

    /// The storage tier of the LM head: bf16 in a LoRA build with a bf16 base (the tables are frozen there), int8 in a
    /// decode build over a checkpoint that stores it block-quantized, fp32 otherwise.
    pub fn head_dtype(&self) -> Dtype {
        if self.half_tables {
            Dtype::BF16
        } else if self.tables_i8.contains_key(self.cfg.head_weight()) {
            Dtype::I8
        } else {
            Dtype::F32
        }
    }

    /// The storage tier of the token embedding, as [`Self::head_dtype`] answers for the head (the two are one table
    /// when the embeddings are tied).
    pub fn embedding_dtype(&self) -> Dtype {
        if self.half_tables {
            Dtype::BF16
        } else if self.tables_i8.contains_key("tok.weight") {
            Dtype::I8
        } else {
            Dtype::F32
        }
    }

    /// `kernel` (a plain fp32 GEMM / GEMV id) as the bf16-table variant when
    /// the tables are packed; unchanged otherwise.
    fn table_gemm(&self, kernel: usize) -> usize {
        if !self.half_tables {
            return kernel;
        }
        let name = if kernel == MATMUL {
            "matmul#w=bf16"
        } else if kernel == MATMUL_REG3 {
            "matmul_reg3#w=bf16"
        } else if Some(kernel) == self.gpu.kernel_index("matmul_gemv") {
            "matmul_gemv#w=bf16"
        } else {
            panic!("qwen: no bf16-table variant for GEMM kernel {kernel}")
        };
        self.gpu.kernel_index(name).unwrap_or_else(|| panic!("qwen: kernel {name} is not registered"))
    }

    /// The input-gradient kernel against a bf16 matrix `[.., k]` of `m` rows.
    fn bf16_dx(&self, m: u32, k: u32) -> (usize, gpu_core::Dispatch) {
        let named = |n: &str| self.gpu.kernel_index(n).unwrap_or_else(|| panic!("qwen: kernel {n} is not registered"));
        dx_kernel_among(named("matmul_dx#w=bf16"), named("matmul_dx_reg#w=bf16"), m, k)
    }

    /// True if `name` has a gradient buffer (i.e. is optimised). Frozen
    /// parameters (LoRA base, inference) have none, so their weight-gradient
    /// dispatches must be skipped - only the input-gradient (dX) path runs to
    /// keep backprop flowing to lower-layer adapters.
    /// Whether `name` takes a gradient: it has a gradient buffer and is in the optimised set (a parameter
    /// [`Self::freeze_params`] withdrew keeps its buffer but takes no gradient).
    fn trainable(&self, name: &str) -> bool {
        self.ps.grad.contains_key(name) && self.ps.trained_params().any(|(n, _)| n == name)
    }

    /// Kernel-index map for the shared `model::block` Step-builders.
    fn ids() -> KernelIds {
        KernelIds {
            rmsnorm: RMSNORM,
            rms_inv: RMS_INV,
            rmsnorm_dx: RMSNORM_DX,
            rmsnorm_dx_rows: RMSNORM_DX_ROWS,
            rmsnorm_dw: RMSNORM_DW,
            rope: ROPE,
            rope_bwd: ROPE_BWD,
            gqa_scores: GQA_SCORES,
            gqa_apply: GQA_APPLY,
            attn_softmax: ATTN_SOFTMAX,
            gqa_dscores: GQA_DSCORES,
            gqa_dv: GQA_DV,
            gqa_dq: GQA_DQ,
            gqa_dk: GQA_DK,
            silu_mul: SILU_MUL,
            silu_da: SILU_DA,
            silu_db: SILU_DB,
            rmsnorm_rows: block::UNREGISTERED,
        }
    }

    /// Kernel-index map for [`block::gqa_decode_step`] - the hoisted twin of
    /// this struct's own original inline KV-cache decode dispatch (`decode_steps`
    /// below), migrated onto `model::block` so `qwen3omnimoe::thinker` (the primitive's
    /// second user) and this, its original owner, share one implementation
    /// instead of two copies that can drift apart.
    /// The chunked-prefill attention [`Attend::Cache`] dispatches.
    fn chunk_ids() -> block::GqaChunkIds {
        block::GqaChunkIds {
            splice: SPLICE,
            scores_batched: PAGED_DECODE_SCORES_BATCHED,
            softmax_batched: DECODE_SOFTMAX_BATCHED,
            apply_batched: PAGED_DECODE_APPLY_BATCHED,
            fused_prefill: Some(PAGED_FLASH_PREFILL),
            fused_prefill_hd256: None,
        }
    }

    fn decode_ids() -> block::GqaDecodeIds {
        block::GqaDecodeIds { kv_append: KV_APPEND, attn_decode_scores: ATTN_DECODE_SCORES, decode_softmax: DECODE_SOFTMAX, attn_decode_apply: ATTN_DECODE_APPLY }
    }

    /// RMSNorm, choosing the workgroup-per-row kernel wherever the device runs
    /// workgroup reductions. `rmsnorm.wgsl` gives thread *t* row *t*, so a
    /// warp's 32 loads are `dim` floats apart and each 32-byte sector fetched
    /// serves ONE useful float; `rmsnorm_rows` walks a row with 64 threads and
    /// is coalesced by construction. That penalty is per-access, not per-thread,
    /// so it does not go away at prefill row counts - measured on the FLUX.2
    /// text encoder (512 tokens, 28 layers, 112 dispatches) as **an order of
    /// magnitude**.
    fn rms_step(&self, x: &DeviceBuffer, w: &DeviceBuffer, out: &DeviceBuffer, dim: u32, rows: u32) -> Step {
        if self.coop {
            self.gpu.dispatch(RMSNORM_ROWS, &[x, w, out], &[dim, rows, f(self.cfg.rms_eps)], gpu_core::Dispatch::Workgroups(rows))
        } else {
            block::rmsnorm_fwd(&self.gpu, &Self::ids(), x, w, out, dim, rows, self.cfg.rms_eps)
        }
    }

    /// Masked-pad GQA attention (the FLUX.2 text-encoder path): scores with an
    /// additive per-key mask, row softmax, context. `block::gqa_fwd_kmask`'s
    /// shape, with the softmax choosing the workgroup-per-row kernel where the
    /// device runs workgroup reductions.
    ///
    /// `softmax_rows` normalises the WHOLE row while `attn_softmax` normalises
    /// `j <= i`, and here the two are identical: `gqa_scores_kmask` already
    /// writes `-3.4e38` into every `j > i` slot, so those terms exponentiate to
    /// 0 and cannot move the max or the sum. (No row is ever fully masked: a
    /// query at position `i` always sees the content keys at `j <= i`, pad
    /// queries included.) One thread per row vs 64 cooperating on one row, at
    /// [B*H*T = 16384, T = 512]: **several times faster** over the encoder's 28
    /// layers.
    #[allow(clippy::too_many_arguments)]
    fn gqa_kmask_steps(
        &self,
        a: &block::Gqa,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        scores: &DeviceBuffer,
        probs: &DeviceBuffer,
        ctx: &DeviceBuffer,
    ) -> Vec<Step> {
        let rows = a.b * a.n_heads * a.t;
        let p = [a.b, a.n_heads, a.n_kv_heads, a.t, a.head_dim, a.group()];
        let softmax = if self.coop {
            self.gpu.dispatch(SOFTMAX_ROWS, &[scores, probs], &[rows, a.t], gpu_core::Dispatch::Workgroups(rows))
        } else {
            self.gpu.step(ATTN_SOFTMAX, &[scores, probs], &[a.b, a.n_heads, a.t], rows)
        };
        vec![
            self.gpu.step(GQA_SCORES_KMASK, &[q, k, &self.kmask, scores], &p, rows * a.t),
            softmax,
            self.gpu.step(GQA_APPLY, &[probs, v, ctx], &p, rows * a.head_dim),
        ]
    }

    /// Round-trip the keys and values the training attention reads through a KV cache's encoding (`Some(Int8)` or
    /// `Some(Fp8E4m3)`), so the teacher-forced forward scores tokens with the numerics a server using that cache sampled
    /// them with; `None` reads them as they are. Applied in place after the rotary embedding, per (token, kv head) with
    /// the cache's own scale and rounding (`kv_roundtrip_i8`, `kv_roundtrip_fp8`, bit-identical to what the paged append
    /// stores); the backward reads the rounded values and passes the gradient straight through. The f32 and bf16 tiers
    /// are refused: the first is the identity, and the second is a precision this trainer's own compute already has.
    pub fn set_kv_roundtrip(&mut self, element: Option<KvElement>) -> Result<(), String> {
        match element {
            None | Some(KvElement::Int8) | Some(KvElement::Fp8E4m3) => {}
            Some(other) => return Err(format!("qwen3: a {other:?} KV cache cannot be round-tripped (int8 and fp8 are the lossy tiers)")),
        }
        if self.kv_roundtrip.replace(element) != element && !self.decode_only {
            // The batched forward and the backward's recompute are recorded graphs: they are built again with the round trip in.
            self.fwd_steps = self.forward_steps(self.b, self.t);
            self.run_tapes.get_mut().clear();
            if !self.bwd_steps.steps.is_empty() {
                self.bwd_steps = self.build_backward_steps();
            }
        }
        Ok(())
    }

    fn kv_roundtrip_kernel(&self) -> Option<usize> {
        self.kv_roundtrip.get().map(|e| if e == KvElement::Int8 { KV_ROUNDTRIP_I8 } else { KV_ROUNDTRIP_FP8 })
    }

    /// GQA shape for `b`×`t` (the buffers are sized for the max `b`/`t`).
    fn gqa(&self, b: u32, t: u32) -> Gqa {
        Gqa { b, t, n_heads: self.cfg.n_heads, n_kv_heads: self.cfg.n_kv_heads, head_dim: self.cfg.head_dim }
    }

    /// The q or k rotation of the batched forward (`bwd` false) or its inverse
    /// in the backward: at the declared scaling's table when there is one,
    /// otherwise at the analytic `theta` schedule.
    #[allow(clippy::too_many_arguments)]
    fn rope_step(&self, ids: &KernelIds, buf: &DeviceBuffer, n: u32, heads: u32, head_dim: u32, row_stride: u32, t: u32, theta: f32, bwd: bool) -> Step {
        match (&self.rope_table, bwd) {
            (Some(rt), _) => {
                let kind = if bwd { ROPE_TABLE_BWD } else { ROPE_TABLE };
                let params = [n, heads, head_dim, row_stride, 0, t, f(rt.attention_factor)];
                self.gpu.step(kind, &[buf, &rt.inv_freq], &params, n * heads * (head_dim / 2))
            }
            (None, false) => block::rope_fwd(&self.gpu, ids, buf, n, heads, head_dim, row_stride, t, theta),
            (None, true) => block::rope_bwd(&self.gpu, ids, buf, n, heads, head_dim, row_stride, t, theta),
        }
    }

    /// RoPE on `rows` rows of q and k at the absolute positions
    /// `pos..pos + rows` - a decode step (`rows = 1`) or a prefill chunk: the
    /// declared `rope_scaling` table when there is one, else the analytic
    /// `theta` schedule.
    /// muP's query factor ([`QwenConfig::query_factor`]) on `rows` rotated query rows of the cached paths, in place, so
    /// the cached attention attends at the scale the training forward does; nothing at the standard scale.
    fn query_factor_step(&self, s: &mut Vec<Step>, q: &DeviceBuffer, rows: u32) {
        if let Some(factor) = self.cfg.query_factor() {
            let n = rows * self.cfg.q_dim();
            s.push(self.gpu.step(GRAD_SCALE, &[q], &[n, factor.to_bits()], n));
        }
    }

    fn rope_at_steps(&self, s: &mut Vec<Step>, q: &DeviceBuffer, k: &DeviceBuffer, rows: u32, pos: u32) {
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.n_heads, c.n_kv_heads, c.head_dim);
        let (hq, hkv, half) = (c.q_dim(), c.kv_dim(), hd / 2);
        let g = &self.gpu;
        match &self.rope_table {
            Some(rt) => {
                g.write(&rt.positions, &(pos..pos + rows).collect::<Vec<u32>>());
                let af = f(rt.attention_factor);
                s.push(g.step(ROPE_TABLE_AT, &[q, &rt.positions, &rt.inv_freq], &[rows, nh, hd, hq, af], rows * nh * half));
                s.push(g.step(ROPE_TABLE_AT, &[k, &rt.positions, &rt.inv_freq], &[rows, nkv, hd, hkv, af], rows * nkv * half));
            }
            None => {
                s.push(g.step(ROPE_AT, &[q], &[rows, nh, hd, hq, 0, pos, f(c.rope_theta)], rows * nh * half));
                s.push(g.step(ROPE_AT, &[k], &[rows, nkv, hd, hkv, 0, pos, f(c.rope_theta)], rows * nkv * half));
            }
        }
    }

    /// One table-driven M-RoPE rotation (`rope2d`) over the q or k buffer (region
    /// offset 0, table rows = token rows). `sign` = 1 forward, -1 = the exact
    /// inverse rotation (backward). Uses the host-written `mrope_cos/sin` tables.
    fn rope2d_step(&self, buf: &DeviceBuffer, rows: u32, heads: u32, head_dim: u32, row_stride: u32, sign: f32) -> Step {
        let half = head_dim / 2;
        self.gpu.step(
            ROPE2D,
            &[buf, &self.mrope_cos, &self.mrope_sin],
            &[rows, heads, half, row_stride, 0, rows, f(sign)],
            rows * heads * half,
        )
    }

    /// RMSNorm backward via the shared builder: input grad always, gain grad only
    /// when the gain is trainable (frozen LoRA base / inference skip it).
    fn rmsnorm_bwd(&self, s: &mut Vec<Step>, x: &DeviceBuffer, wname: &str, dy: &DeviceBuffer, dx: &DeviceBuffer, dim: u32, rows: u32) {
        let gw = self.trainable(wname).then(|| self.g(wname));
        s.extend(block::rmsnorm_bwd(&self.gpu, &Self::ids(), x, self.w(wname), dy, dx, &self.inv, gw, dim, rows, self.cfg.rms_eps));
    }

    /// The activation every per-layer linear on this shard reads, packed for
    /// int8 only where an int8 weight will actually read it.
    ///
    /// `Ops::act`'s packing is two dispatches and one `I8Scratch` allocation
    /// per activation, and a decode tape builds four of them per layer per
    /// token - all of it dead on a model whose weights are all fp32, bf16 or
    /// f16 (those tiers read the raw fp32 rows, `Ops::matmul`), which is what
    /// every `from_tensors_decode`/`load_inference` build and every bf16 LoRA
    /// base is. On a bf16 base the dead packing was `n` bytes per input
    /// element per linear per layer, dropped as the tape was recorded: 4 GiB
    /// of abandoned buffers at 8192 tokens on an 8B stage, enough to trip
    /// the backend's reclaim ceiling. The tier is read off the resident
    /// weights rather than off a remembered request, the same rule
    /// `Self::linear_dtype` states, so a tier that silently fell back to
    /// fp32 gets the cheap path it deserves.
    fn ops_act(&self, s: &mut Vec<Step>, x: &DeviceBuffer, rows: u32, k: u32) -> Act {
        // An int8 base reads fp32 activations: its kernels decode the weight.
        if self.int8_base || self.weights.values().all(Weight::reads_f32_activations) {
            return self.ops.act_f32(x, 0, rows, k);
        }
        self.ops.act_shared_scratch(s, x, 0, rows, k)
    }

    /// Dispatch one per-layer linear `out = act @ Wᵀ` through the `Ops`
    /// façade: `self.weights[wname]` carries whichever tier `Weight::upload`
    /// picked for this model at construction, so the forward never branches
    /// on a separate int8-on/off flag, only on what `self.weights` holds. A
    /// LoRA correction is independent of that tier ([`Self::lora_fwd`] reads
    /// the fp32 activation), so callers apply it unconditionally.
    fn ops_linear(&self, s: &mut Vec<Step>, act: &Act, wname: &str, out: &DeviceBuffer) {
        let w = self.weights.get(wname).unwrap_or_else(|| panic!("qwen: no Ops weight for {wname}"));
        if let (true, Weight::I8 { w: packed, s: scales, n, k }) = (self.int8_base, w) {
            let (x, xr0, m, ak) = self.ops.f32_rows(act);
            assert!(xr0 == 0 && ak == *k, "qwen: the int8 base reads whole fp32 rows ({xr0}, {ak} vs {k})");
            // A decode step is one row against the whole weight: the workgroup-per-column GEMV reads each weight row
            // coalesced where the one-thread-per-output kernel strides `k` apart.
            let (kernel, grid) = match block::gemv_tier(&self.gpu, m, *n).filter(|_| self.decode_only) {
                Some(_) if m == 1 && k.is_multiple_of(4) => (self.w8_gemv_one_row(), gpu_core::Dispatch::Workgroups(n.div_ceil(W8_GEMV_COLS))),
                Some(grid) => (self.w8_variant(MATMUL_GEMV), grid),
                None => {
                    let (kernel, grid) = linear_kernel(m as usize, *n as usize);
                    (self.w8_variant(kernel), grid)
                }
            };
            s.push(self.gpu.dispatch(kernel, &[x, packed, out, scales], &[m, *k, *n], grid));
            return;
        }
        self.ops.matmul(s, w, act, out, 0);
    }

    /// [`Self::ops_linear`] for a linear of the training graph: under the linear's emulated low-precision forward
    /// ([`Self::set_emulated_gemm`]) when `emulate` and one is set, its f32 product otherwise.
    fn linear_fwd(&self, s: &mut Vec<Step>, emulate: bool, act: &Act, wname: &str, out: &DeviceBuffer) {
        if let Some((e, p)) = self.emulated.as_ref().filter(|_| emulate).and_then(|e| e.linears.get(wname).map(|p| (e, p))) {
            let (x, xr0, m, k) = self.ops.f32_rows(act);
            assert_eq!(xr0, 0, "qwen: an emulated linear reads whole activation rows");
            let n = self.linear_out(wname);
            let seed = model::lowprec::linear_step_seed(e.run_seed.get(), e.update, wname);
            if p.forward_steps(&self.ops, s, &e.scratch, x, self.w(wname), out, (m as usize, n, k as usize), seed).expect("qwen: shapes checked by set_emulated_gemm") {
                return;
            }
        }
        self.ops_linear(s, act, wname, out);
    }

    /// The output width of the per-layer linear `wname`.
    fn linear_out(&self, wname: &str) -> usize {
        // `blocks.<l>.<leaf>`
        let leaf = wname.splitn(3, '.').nth(2).unwrap_or(wname);
        linear_dims(&self.cfg, leaf).0 as usize
    }

    /// The weight-only int8 variant of a plain fp32 GEMM kernel id.
    fn w8_variant(&self, kernel: usize) -> usize {
        let name = if kernel == MATMUL {
            "matmul#w=w8"
        } else if kernel == MATMUL_GEMV {
            "matmul_gemv#w=w8"
        } else {
            "matmul_reg3#w=w8"
        };
        self.gpu.kernel_index(name).unwrap_or_else(|| panic!("qwen: kernel {name} is not registered"))
    }

    /// The one-row weight-only int8 GEMV ([`W8_GEMV_ONE_ROW`]), dispatched as `ceil(n / W8_GEMV_COLS)` workgroups.
    fn w8_gemv_one_row(&self) -> usize {
        self.gpu.kernel_index(W8_GEMV_ONE_ROW).unwrap_or_else(|| panic!("qwen: kernel {W8_GEMV_ONE_ROW} is not registered"))
    }

    /// The adapter runtime's view of this build: the adapter tensors in the parameter store and the
    /// frozen linears in the tier they are held at, so a kind that reads its base (DoRA) works over any tier.
    fn adapter_params(&self) -> model::adapter::exec::TieredBase<'_> {
        model::adapter::exec::TieredBase { params: &self.ps, ops: &self.ops, weights: &self.weights }
    }

    /// Forward correction of a targeted linear: `y += scale * (x A^t) B^t`, or
    /// an attached adapter's runtime correction. No-op for an untargeted leaf.
    /// `m` x `k` is the input, `nout` the output.
    ///
    /// `x` is the fp32 activation whatever tier the base linear ran at, so the
    /// correction is exact on a quantized base too. `own` ignores any attached
    /// override - the backward's recompute, which must rebuild the activations
    /// of the parameters it differentiates.
    #[allow(clippy::too_many_arguments)]
    fn lora_fwd(&self, s: &mut Vec<Step>, leaf: &str, x: &DeviceBuffer, wname: &str, y: &DeviceBuffer, m: u32, k: u32, nout: u32, own: bool) {
        match (&self.attached, own) {
            (Some(AdapterOverride::Lora(at)), false) => {
                if let Some(lora) = at.sites.get(wname) {
                    // The A projection: the fp32 GEMM selector's tier, with the
                    // workgroup-per-output GEMV on a device that runs it - at
                    // decode (`m = 1`) the naive kernel would run `r` threads
                    // down a serial `k`-long loop.
                    let gemv = if self.coop { Some(MATMUL_GEMV) } else { None };
                    let tier = block::GemmVariants::Fast { gemv, tiled: MATMUL_REG3 };
                    s.extend(model::dispatch::lora_rows_off(&self.gpu, tier, at.delta_kernel, lora, &at.xa, x, y, 0, 0, m, k, nout));
                }
            }
            (Some(AdapterOverride::Runtime(at)), false) => {
                if at.has(wname) {
                    let params = model::adapter::exec::TieredBase { params: &**at, ops: &self.ops, weights: &self.weights };
                    at.rt.forward(self.ops.tensor_gemm(), s, &params, wname, x, y, m, k, nout);
                }
            }
            (Some(AdapterOverride::BaseOnly), false) => {}
            _ => {
                if let Some(rt) = self.adapter.as_ref().filter(|rt| rt.hits(leaf)) {
                    rt.forward(self.ops.tensor_gemm(), s, &self.adapter_params(), wname, x, y, m, k, nout);
                }
            }
        }
    }

    /// Backward for a (possibly-LoRA) linear `y = x·Wᵀ`. Accumulates the input
    /// gradient into `dx` (flag `acc`). For a full weight: base dW + dX. For a
    /// LoRA-targeted leaf: the base weight is frozen (dX only, no dW) and the
    /// adapter grads gA/gB are produced (scale folded in by scaling `d_out`).
    #[allow(clippy::too_many_arguments)]
    fn proj_bwd(&self, s: &mut Vec<Step>, leaf: &str, d_out: &DeviceBuffer, x: &DeviceBuffer, wname: &str, dx: &DeviceBuffer, m: u32, k: u32, nout: u32, acc: u32) {
        match self.adapter.as_ref().filter(|rt| rt.hits(leaf)) {
            Some(rt) => {
                // base: dx += d_out·W (frozen weight - no dW). d_out is NOT mutated
                // here: for `wo` it is `dxmid`, reused downstream as the residual
                // grad.
                rt.backward(self.ops.tensor_gemm(), s, &self.adapter_params(), wname, d_out, x, dx, m, k, nout, &|s, dy| self.base_dx(s, dy, wname, dx, m, k, nout, acc));
            }
            None => {
                let emulated = self.emulated.as_ref().and_then(|e| e.linears.get(wname).map(|p| (e, p, model::lowprec::linear_step_seed(e.run_seed.get(), e.update, wname))));
                let shape = (m as usize, nout as usize, k as usize);
                if let Some((e, p, seed)) = emulated.filter(|_| self.trainable(wname)).filter(|(_, p, _)| p.wgrad.is_some()) {
                    p.wgrad_steps(&self.ops, s, &e.scratch, d_out, x, self.g(wname), shape, seed).expect("qwen: shapes checked by set_emulated_gemm");
                } else if self.trainable(wname) {
                    if self.ops.tensor_gemm().is_active() {
                        // Tensor-core products where the device runs them (TF32 for the fp32 gradient), accumulating
                        // as the kernel below does; the fp32 reference tier keeps the exact kernel.
                        self.ops.matmul_dw(s, x, d_out, m, nout, k, self.g(wname));
                    } else {
                        let (bk, bt) = dw_kernel_bw(nout, k);
                        s.push(self.gpu.dispatch(bk, &[d_out, x, self.g(wname)], &[m, k, nout], bt));
                    }
                } else if let Some(ft) = &self.resident {
                    // A resident low-precision linear: its dW comes from the shared op against the stored tier.
                    let ft = ft.borrow();
                    let i = ft.index_of(wname).unwrap_or_else(|| panic!("qwen: {wname} is neither optimised nor resident"));
                    ft.weight_grad(&self.ops, s, i, x, d_out, m);
                }
                match emulated.filter(|(_, p, _)| p.dgrad.is_some()) {
                    Some((e, p, seed)) => {
                        p.dgrad_steps(&self.ops, s, &e.scratch, d_out, self.w(wname), dx, shape, acc != 0, seed).expect("qwen: shapes checked by set_emulated_gemm");
                    }
                    None => self.base_dx(s, d_out, wname, dx, m, k, nout, acc),
                }
            }
        }
    }

    /// `dx (+)= d_out · W` through the tier the base linear `wname` was
    /// built at: the fp32 weight lives in the parameter store, a bf16 one
    /// only as its packed `Weight`.
    #[allow(clippy::too_many_arguments)]
    fn base_dx(&self, s: &mut Vec<Step>, d_out: &DeviceBuffer, wname: &str, dx: &DeviceBuffer, m: u32, k: u32, nout: u32, acc: u32) {
        match self.weights.get(wname) {
            // Tensor-core products where the device runs them (TF32 for an fp32 weight, bf16 for a bf16 one);
            // `Ops::matmul_dx` then falls back to its own fp32 kernels on any decline.
            Some(w @ (Weight::F32 { .. } | Weight::BF16 { .. })) if self.ops.tensor_gemm().is_active() => self.ops.matmul_dx(s, w, d_out, m, dx, acc != 0),
            Some(Weight::BF16 { w, .. }) => {
                let (kernel, grid) = self.bf16_dx(m, k);
                s.push(self.gpu.dispatch(kernel, &[d_out, w, dx], &[m, k, nout, acc], grid));
            }
            Some(Weight::I8 { w, s: scales, .. }) if self.int8_base => {
                let named = |n: &str| self.gpu.kernel_index(n).unwrap_or_else(|| panic!("qwen: kernel {n} is not registered"));
                let (kernel, grid) = dx_kernel_among(named("matmul_dx#w=w8"), named("matmul_dx_reg#w=w8"), m, k);
                s.push(self.gpu.dispatch(kernel, &[d_out, w, dx, scales], &[m, k, nout, acc], grid));
            }
            // Every other tier (NF4, block-scaled FP8, ...) runs the shared quantized-execution
            // contract: a bounded tile decode feeding the dense product.
            Some(w) if !matches!(w, Weight::F32 { .. }) => self.ops.matmul_dx(s, w, d_out, m, dx, acc != 0),
            // An fp32 linear: its own buffer in a quantized build (a mixed base holds it beside the packed ones),
            // the parameter store's otherwise.
            dense => {
                let (bk, bt) = dx_kernel_bw(m, k);
                let w = dense.and_then(Weight::dense_buffer).unwrap_or_else(|| self.w(wname));
                s.push(self.gpu.dispatch(bk, &[d_out, w, dx], &[m, k, nout, acc], bt));
            }
        }
    }

    /// Vocab tiles for the embedding / lm_head (shared `block::vocab_tiles`),
    /// as they were decided when the model was built: the head's column-pass
    /// scratch is sized by that decision, so a later change of the tile
    /// budget (a test hook) must not re-tile a model already built.
    fn vocab_tiles(&self) -> Vec<(u32, u32)> {
        self.vocab_tiles.clone()
    }

    /// The token-embedding gather for `n` token rows, as tiled steps.
    ///
    /// `tok.weight` is bound as SUB-RANGES (`step_sliced`), one per vocab
    /// tile, because a single storage binding is capped at
    /// `max_storage_buffer_binding_size` - which wgpu clamps to `i32::MAX`
    /// (2047 MiB) on EVERY backend, not just small ones. A `[200000, 4096]`
    /// fp32 table is 3.28 GB, so it cannot be bound whole on any card,
    /// including a 24 GB P40 whose `max_buffer_size` is twice the binding
    /// limit. `EMBED_TILE` writes an output element only when its token
    /// falls in the bound tile, and every token belongs to exactly one, so
    /// across the tiles each element is written exactly once.
    ///
    /// This is the ONE embedding gather. The batched forward already
    /// tiled; the decode path did not, and dispatched the untiled `EMBED`
    /// against the whole table - which is fine for a small vocab and a hard
    /// validation error for a large one. That split is why an 8B model with
    /// `vocab = 200000` failed in `create_bind_group` on real hardware
    /// while its own batched forward was perfectly happy.
    fn embed_tiled(&self, g: &Gpu, out: &DeviceBuffer, n: u32) -> Vec<Step> {
        if let Some(table) = self.tables_i8.get("tok.weight") {
            let mut steps = Vec::new();
            self.ops.embed(&mut steps, table, &self.tokens, n, out);
            return steps;
        }
        let d = self.cfg.residual_width();
        let dw = self.table_row_words("tok.weight");
        let kernel = if self.half_tables { self.gpu.kernel_index("embed_tile#emb=bf16").expect("qwen: kernel embed_tile#emb=bf16 is not registered") } else { EMBED_TILE };
        self.vocab_tiles()
            .into_iter()
            .map(|(v0, cnt)| {
                g.step_sliced(
                    kernel,
                    &[&self.tokens, self.table("tok.weight"), out],
                    &[(0, 0), (v0 as u64 * dw, cnt as u64 * dw), (0, 0)],
                    &[d, n, v0, cnt],
                    n * d,
                )
            })
            .collect()
    }

    /// The vocab tiles the DECODE lm_head uses: [`Self::vocab_tiles`], re-split
    /// so every tile boundary is [`HEAD_TILE_ALIGN`]-row aligned. See
    /// [`align_head_tiles`] for why the head needs that and the embedding does
    /// not.
    fn head_tiles(&self) -> Vec<(u32, u32)> {
        align_head_tiles(&self.vocab_tiles(), self.cfg.vocab)
    }

    /// The lm_head dispatches for the ONE decode row sitting in `xn_final`:
    /// `out[v] = head[v] · xn_final[0]` over the whole vocab, one dispatch per
    /// entry of `tiles`.
    ///
    /// All three bindings are sub-ranges (`step_sliced`):
    ///
    /// * the head weight, because `max_storage_buffer_binding_size` is clamped
    ///   to `i32::MAX` (2047 MiB) on every backend and a `[200000, 4096]` fp32
    ///   table is 3.28 GB - the same reason [`Self::embed_tiled`] slices;
    /// * the OUTPUT, because the kernels selected here (`matmul_gemv` /
    ///   `matmul_reg3`) write `out[row * n + col]` with `col` local to the
    ///   dispatch, so a tile lands at the right absolute vocab id only if the
    ///   binding itself starts at `v0`. That is what forces [`head_tiles`]'s
    ///   alignment, and it is why this does NOT reuse `matmul_tile` (whose
    ///   `n_off`/`n_full` params exist precisely to avoid an offset output
    ///   binding): `matmul_tile` is one thread per output element with a
    ///   `k`-long serial reduction, so adjacent threads read weight rows
    ///   `d_model` floats apart - uncoalesced, on a dispatch that is pure
    ///   memory traffic over multiple GB.
    ///
    /// The kernel comes from the shared [`block::gemm_variant`] selector, not a
    /// ad-hoc branch. `gemv` is offered only on a device that runs
    /// workgroup reductions: on the CPU JIT the register-tiled kernel is what
    /// `backend-cpu` recognises and routes to its native AVX2 GEMM
    /// (`matmul_gemv` has no such fast path), so offering it there would be a
    /// GPU win paid for on CPU.
    ///
    /// The head stays **fp32** here. It is not dispatched through
    /// `Ops::matmul`, so an f16/int8-packed weight would be read as garbage by
    /// these kernels; `self.weights` (the packed tier) only ever holds the 7
    /// per-layer linears, and `tok.weight`/`lm_head.weight` live in `ps` as
    /// plain f32 - see `linear_kernel`'s own note on why the head was
    /// deliberately left off `Ops`.
    fn head_steps(&self, out: &DeviceBuffer, tiles: &[(u32, u32)]) -> Vec<Step> {
        let d = self.cfg.residual_width();
        let head = self.cfg.head_weight();
        let dw = self.table_row_words(head);
        let gemv = if self.coop { self.gpu.kernel_index("matmul_gemv") } else { None };
        if let Some((codes, scales)) = self.tables_i8.get(head).and_then(Weight::int8_parts) {
            // The int8 head: codes and group scales are sliced alongside the output (`d / 32` scales a row).
            let sw = (d / model::int8::GROUP as u32) as u64;
            return tiles
                .iter()
                .map(|&(v0, cnt)| {
                    let (mk, mt) = block::gemm_variant(block::GemmVariants::Fast { gemv, tiled: MATMUL_REG3 }, 1, cnt);
                    let (kernel, grid) = match gemv {
                        Some(_) if d.is_multiple_of(4) => (self.w8_gemv_one_row(), gpu_core::Dispatch::Workgroups(cnt.div_ceil(W8_GEMV_COLS))),
                        _ => (self.w8_variant(mk), mt),
                    };
                    self.gpu.dispatch_sliced(
                        kernel,
                        &[&self.xn_final, codes, out, scales],
                        &[(0, 0), (v0 as u64 * dw, cnt as u64 * dw), (v0 as u64, cnt as u64), (v0 as u64 * sw, cnt as u64 * sw)],
                        &[1, d, cnt],
                        grid,
                    )
                })
                .collect();
        }
        tiles
            .iter()
            .map(|&(v0, cnt)| {
                let (mk, mt) = block::gemm_variant(block::GemmVariants::Fast { gemv, tiled: MATMUL_REG3 }, 1, cnt);
                self.gpu.dispatch_sliced(
                    self.table_gemm(mk),
                    &[&self.xn_final, self.table(head), out],
                    &[(0, 0), (v0 as u64 * dw, cnt as u64 * dw), (v0 as u64, cnt as u64)],
                    &[1, d, cnt],
                    mt,
                )
            })
            .collect()
    }

    /// The `[vocab]` decode-logits buffer, allocated on first use.
    ///
    /// A decode-only build deliberately sizes `logits` as a size-1 dummy (the
    /// batched `[n, vocab]` slab is what pipeline sharding saves the most on),
    /// so the device head needs an output of its own. One row is 800 kB at
    /// `vocab = 200000` - trivial - but it is still only paid by a caller that
    /// asks for logits on device.
    fn decode_logits_buf(&self) -> DeviceBuffer {
        let mut slot = self.dec_logits.borrow_mut();
        slot.get_or_insert_with(|| self.gpu.storage(self.cfg.vocab as u64)).clone()
    }

    /// [`Self::decode_logits`] against a caller-supplied tiling - the seam the
    /// tests drive to exercise the multi-tile sliced-binding path at a size
    /// that does not need a multi-GB weight.
    fn decode_logits_tiled(&self, tiles: &[(u32, u32)]) -> Vec<f32> {
        assert!(self.shard.head, "Qwen::decode_logits: this shard does not own the lm_head");
        let buf = self.decode_logits_buf();
        self.gpu.submit(&[], &self.head_steps(&buf, tiles));
        self.gpu.read(&buf, self.cfg.vocab as usize)
    }

    /// **The lm_head, on device**, applied to the final-norm hidden state the
    /// last [`Self::step`] / [`Self::step_embed`] / [`Self::prefill`] left in
    /// `xn_final`. Returns `[vocab]` logits.
    ///
    /// The decode entry points return the hidden state and leave the head to
    /// the caller, which is right for a caller that wants the hidden state -
    /// but every caller that wants LOGITS then applied a `[vocab, d_model]`
    /// table on the HOST (`model::hostmath::matvec_par` over a `read_weight`
    /// copy). At `minimaxmusic3`'s dims that table is 3.28 GB, applied twice
    /// per 25 Hz frame: ~6.6 GB of host memory streamed per frame, plus a
    /// full duplicate of the table held in RAM. This is the same GEMV where it
    /// belongs - on the device the weights are already resident on, vocab-tiled
    /// so the binding limit is respected (see [`Self::head_steps`]).
    ///
    /// **Stateful by design**: it reads whatever the last decode submission
    /// wrote, so call it directly after the step whose logits you want. It does
    /// NOT advance the KV-cache position and does not disturb it, so
    /// `let h = lm.step(id); let l = lm.decode_logits();` is exactly
    /// `h`'s logits. [`Self::embed_row`] is likewise safe to interleave (it
    /// never touches `xn_final`).
    ///
    /// The host path is unchanged and still supported - this is an addition,
    /// not a replacement.
    pub fn decode_logits(&self) -> Vec<f32> {
        self.decode_logits_tiled(&self.head_tiles())
    }

    /// The whole batched forward: [`Self::body_tape`], then on the head
    /// stage the LM head and per-row cross-entropy, one logits chunk at a
    /// time ([`Self::head_chunks`]).
    fn forward_steps(&self, b_use: u32, t_use: u32) -> Tape {
        self.forward_steps_live(b_use, t_use, None)
    }

    /// [`Self::forward_steps`], the LM head computing only `live`'s chunks when given ([`Self::enable_head_skipping`]).
    fn forward_steps_live(&self, b_use: u32, t_use: u32, live: Option<&model::head_ce::LiveChunks>) -> Tape {
        let mut tape = self.body_tape(b_use, t_use);
        if self.shard.head && !self.external_head.get() {
            match live {
                Some(live) => self.head_ce().forward_steps_live(&self.ops, &mut tape.steps, &self.xn_final, &self.targets, &self.ce_buf, live, 1.0),
                None => self.head_ce().forward_steps_with(&self.ops, &mut tape.steps, &self.xn_final, b_use * t_use, &self.targets, &self.ce_buf, None, self.sparse_targets.as_ref(), 1.0),
            }
        }
        tape
    }

    /// The forward up to the LM head: the token embedding (embed stage),
    /// every layer this shard owns, and the final norm into `xn_final` (head
    /// stage), segmented after every layer: a long sequence's layer is
    /// seconds of device work, so the pass is handed over one layer at a
    /// time rather than as one submission the backend waits on as a unit.
    fn body_tape(&self, b_use: u32, t_use: u32) -> Tape {
        assert!(
            !self.decode_only,
            "forward_steps: batched forward called on a decode-only-built Qwen \
             (activations sized for n=1, no logits buffer) - use step/prefill/step_embed instead"
        );
        let n = b_use * t_use;
        let d = self.cfg.residual_width();
        let mut s: Vec<Step> = Vec::new();

        // Token embedding, tiled over vocab so each `tok.weight` binding stays
        // under the backend's max-binding size (GL: 128MB). Only the embed stage
        // runs it; other stages receive `res[start]` from the previous stage.
        if self.shard.embed && !self.input_rows {
            s.extend(self.embed_tiled(&self.gpu, &self.res[0], n));
            // Vision-language splice: overwrite the image-placeholder rows of the
            // freshly-gathered residual stream with the projected image tokens.
            s.extend(self.splice.fwd(&self.gpu, SPLICE, &self.res[0], 0, n));
            if let Some(inj) = self.injection.as_ref().filter(|inj| inj.boundary == 0) {
                let d = self.cfg.residual_width();
                s.push(self.gpu.step(inj.kernel, &[&inj.plan, &inj.src, &self.res[0]], &[inj.rows, d], inj.rows * d));
            }
        }
        let mut tape = Tape { steps: s, ends: Vec::new() };
        self.round_trip_boundary(&mut tape.steps, self.shard.start, n);
        for l in self.shard.start..self.shard.end {
            self.layer_fwd_steps(&mut tape.steps, l, b_use, t_use, false, Attend::Causal);
            if let Some(inj) = self.injection.as_ref().filter(|inj| inj.boundary == l + 1) {
                let d = self.cfg.residual_width();
                tape.steps.push(self.gpu.step(inj.kernel, &[&inj.plan, &inj.src, &self.res[l + 1]], &[inj.rows, d], inj.rows * d));
            }
            self.round_trip_boundary(&mut tape.steps, l + 1, n);
            tape.mark();
        }
        if self.shard.head {
            let last = self.cfg.n_layers as usize;
            tape.steps.push(self.rms_step(&self.res[last], self.w("norm.weight"), &self.xn_final, d, n));
        }
        tape
    }

    /// With quantized boundaries, store boundary `l` and read it back over itself, so the next layer starts
    /// from the very value the backward will decode (the rounding is part of the model, not a forward/backward
    /// mismatch). A no-op with fp32 boundaries.
    fn round_trip_boundary(&self, s: &mut Vec<Step>, l: usize, n: u32) {
        if let Some(store) = &self.res_saved {
            assert_eq!(n, self.b * self.t, "quantized boundary residuals are sized for the build's own b*t rows");
            s.push(store.store_step(&self.gpu, l, &self.res[l]));
            s.push(store.load_step(&self.gpu, l, &self.res[l]));
        }
    }

    /// Layer `l`'s forward from `res[l]` into the shared layer scratch and
    /// `res[l+1]`.
    ///
    /// `recompute` is the backward's re-run (`build_backward_steps`): it
    /// rebuilds exactly the activations layer `l`'s backward reads - the same
    /// dispatches over the same inputs, so the same values - and stops there,
    /// before the down projection and the residual write. `res[l+1]` already
    /// holds its forward value, and writing it again (DeepStack's add
    /// especially) would change it. It applies the build's own adapter state,
    /// never an inference override, because that is what the backward
    /// differentiates.
    ///
    /// `attend` picks what the rows' queries see - see [`Attend`].
    #[allow(clippy::too_many_arguments)]
    fn layer_fwd_steps(&self, s: &mut Vec<Step>, l: usize, b_use: u32, t_use: u32, recompute: bool, attend: Attend) {
        let c = &self.cfg;
        let n = b_use * t_use;
        let d = c.d_model;
        let ff = c.d_ff;
        let hd = c.head_dim;
        let hq = c.q_dim();
        let hkv = c.kv_dim();
        let nh = c.n_heads;
        let nkv = c.n_kv_heads;
        let ids = Self::ids();
        let ga = self.gqa(b_use, t_use);
        let lb = &self.layers[l];
        let p = |name: &str| format!("blocks.{l}.{name}");
        // Only the training graph's linears emulate low-precision numerics; a cached prefill serves in f32.
        let emulate = matches!(attend, Attend::Causal);
        // --- attention --- (projections stay here: they carry LoRA/bias;
        // norms/RoPE/attention-core come from the shared block builders)
        // HiRes reads the sublayer's input out of the wider stream; the one-width decoder reads the stream itself.
        let attn_in = match &self.hires {
            Some(h) => {
                self.hires_read_steps(s, l, 0, &self.res[l], n);
                &h.u[0]
            }
            None => &self.res[l],
        };
        s.push(self.rms_step(attn_in, self.w(&p("ln1.weight")), &lb.xn1, d, n));
        // xn1 quantized once (`Ops::act`), shared by q/k/v; on an all-fp32
        // model `ops_act` is a no-op.
        let act1 = self.ops_act(s, &lb.xn1, n, d);
        self.linear_fwd(s, emulate, &act1, &p("attn.wq.weight"), &lb.q_pre);
        self.lora_fwd(s, "wq", &lb.xn1, &p("attn.wq.weight"), &lb.q_pre, n, d, hq, recompute);
        self.linear_fwd(s, emulate, &act1, &p("attn.wk.weight"), &lb.k_pre);
        self.lora_fwd(s, "wk", &lb.xn1, &p("attn.wk.weight"), &lb.k_pre, n, d, hkv, recompute);
        self.linear_fwd(s, emulate, &act1, &p("attn.wv.weight"), &lb.v);
        self.lora_fwd(s, "wv", &lb.xn1, &p("attn.wv.weight"), &lb.v, n, d, hkv, recompute);
        // Qwen2 q/k/v projection bias (Qwen3 is bias-free).
        if c.attn_bias {
            s.push(self.gpu.step(BIAS_ADD, &[&lb.q_pre, self.w(&p("attn.wq.bias"))], &[n, hq], n * hq));
            s.push(self.gpu.step(BIAS_ADD, &[&lb.k_pre, self.w(&p("attn.wk.bias"))], &[n, hkv], n * hkv));
            s.push(self.gpu.step(BIAS_ADD, &[&lb.v, self.w(&p("attn.wv.bias"))], &[n, hkv], n * hkv));
        }
        // Optional per-head QK-RMSNorm (Qwen3); Qwen2 uses q_pre/k_pre directly.
        let (q_buf, k_buf): (&DeviceBuffer, &DeviceBuffer) = if c.qk_norm {
            s.push(self.rms_step(&lb.q_pre, self.w(&p("attn.q_norm.weight")), &lb.q, hd, n * nh));
            s.push(self.rms_step(&lb.k_pre, self.w(&p("attn.k_norm.weight")), &lb.k, hd, n * nkv));
            (&lb.q, &lb.k)
        } else {
            (&lb.q_pre, &lb.k_pre)
        };
        // Half-split RoPE on q/k (in place on the routed buffers), then the
        // attention core.
        match attend {
            Attend::Cache { start } => {
                self.rope_at_steps(s, q_buf, k_buf, n, start);
                self.query_factor_step(s, q_buf, n);
                let kv = self.kv_cache();
                s.extend(block::gqa_chunk_step(&self.gpu, &Self::chunk_ids(), nh, nkv, hd, 0, start, n, self.t, q_buf, k_buf, &lb.v, &kv.k[l], &kv.v[l], &self.chunk_blocks, &self.chunk_seq_lens, &self.scores, &lb.probs, &lb.ctx));
            }
            Attend::Causal => {
                if self.mrope.get() {
                    s.push(self.rope2d_step(q_buf, n, nh, hd, hq, 1.0));
                    s.push(self.rope2d_step(k_buf, n, nkv, hd, hkv, 1.0));
                } else {
                    s.push(self.rope_step(&ids, q_buf, n, nh, hd, hq, t_use, c.rope_theta, false));
                    s.push(self.rope_step(&ids, k_buf, n, nkv, hd, hkv, t_use, c.rope_theta, false));
                }
                // muP's 1/head_dim logit scale: the rotated queries times 1/sqrt(head_dim), in place, so every attention
                // kernel below (each scaling by 1/sqrt(head_dim)) attends at 1/head_dim. Nothing at the standard scale.
                if let Some(factor) = c.query_factor() {
                    s.push(self.gpu.step(GRAD_SCALE, &[q_buf], &[n * hq, factor.to_bits()], n * hq));
                }
                // The masked encoder path as one native launch where the
                // device offers it: it never visits the key tiles past the
                // last live key, so a short caption padded far costs its
                // content, and it needs no materialised scores.
                let fused = if self.kmask_on.get() {
                    let p = [ga.b, ga.n_heads, ga.n_kv_heads, ga.t, ga.head_dim, ga.group()];
                    // Priced as the materialised chain it replaces, built over the layer's own scratch and never submitted.
                    self.gpu.fused_step(gpu_core::Fused::FlashGqaKmask, &[q_buf, k_buf, &self.kmask, &lb.v, &lb.ctx], &p).map(|step| {
                        let chain = self.gqa_kmask_steps(&ga, q_buf, k_buf, &lb.v, &self.scores, &lb.probs, &lb.ctx);
                        self.gpu.priced_as_chain(step, &chain)
                    })
                } else {
                    None
                };
                // A server's int8 or fp8 KV cache holds each row at its tier's precision: the attention reads these.
                if let Some(kernel) = self.kv_roundtrip_kernel() {
                    s.push(block::kv_roundtrip(&self.gpu, kernel, k_buf, n, nkv, hd));
                    s.push(block::kv_roundtrip(&self.gpu, kernel, &lb.v, n, nkv, hd));
                }
                match (self.flash, self.kmask_on.get()) {
                    _ if fused.is_some() => s.extend(fused),
                    // Native sparse attention: each query attends its own
                    // selection, made on the device from this layer's
                    // rotated queries and keys right before; the backward's
                    // recompute reuses the selection the forward made.
                    (_, false) if self.nlsa.is_some() => {
                        let nl = self.nlsa.as_ref().expect("checked");
                        if let (Some((selector, ids)), false) = (&nl.selector, recompute) {
                            s.extend(selector.record(&self.gpu, ids, q_buf, k_buf, &nl.index[l]).unwrap_or_else(|e| panic!("qwen3 layer {l}: {e}")));
                        }
                        let shape = Self::native_shape(&nl.cfg, &ga);
                        s.push(shape.forward(&self.gpu, &nl.kernels, q_buf, k_buf, &lb.v, &nl.index[l], &lb.ctx, &nl.stats).unwrap_or_else(|e| panic!("qwen3 layer {l}: {e}")));
                    }
                    (Some(fl), false) => s.push(block::flash_gqa_causal_fwd(&self.gpu, &fl, &ga, q_buf, k_buf, &lb.v, &lb.ctx, &self.attn_lse)),
                    // The padded-key mask is an encoder path the flash kernel
                    // does not take; a training build serves it on
                    // materialised scratch allocated the first time it is
                    // asked to.
                    (Some(_), true) => {
                        let (scores, probs) = self.kmask_scratch.get_or_init(|| {
                            let len = attn_score_elems(false, self.b, nh, self.t);
                            (self.gpu.storage(len), self.gpu.storage(len))
                        });
                        s.extend(self.gqa_kmask_steps(&ga, q_buf, k_buf, &lb.v, scores, probs, &lb.ctx));
                    }
                    (None, true) => s.extend(self.gqa_kmask_steps(&ga, q_buf, k_buf, &lb.v, &self.scores, &lb.probs, &lb.ctx)),
                    (None, false) => s.extend(block::gqa_fwd(&self.gpu, &ids, &ga, q_buf, k_buf, &lb.v, &self.scores, &lb.probs, &lb.ctx)),
                }
            }
        }
        let act_o = self.ops_act(s, &lb.ctx, n, hq);
        self.linear_fwd(s, emulate, &act_o, &p("attn.wo.weight"), &self.proj);
        self.lora_fwd(s, "wo", &lb.ctx, &p("attn.wo.weight"), &self.proj, n, hq, d, recompute);
        let mlp_in = match &self.hires {
            Some(h) => {
                let wd = c.residual_width();
                self.hires_write_steps(s, l, 0, &self.proj, n);
                s.push(self.gpu.step(ADD2, &[&self.res[l], &h.wout, &lb.xmid], &[n * wd], n * wd));
                self.hires_read_steps(s, l, 1, &lb.xmid, n);
                &h.u[1]
            }
            None => {
                s.push(self.gpu.step(ADD2, &[&self.res[l], &self.proj, &lb.xmid], &[n * d], n * d));
                &lb.xmid
            }
        };
        // --- SwiGLU MLP ---
        s.push(self.rms_step(mlp_in, self.w(&p("ln2.weight")), &lb.xn2, d, n));
        // xn2 quantized once, shared by gate/up.
        let act2 = self.ops_act(s, &lb.xn2, n, d);
        self.linear_fwd(s, emulate, &act2, &p("mlp.gate.weight"), &lb.gate_pre);
        self.lora_fwd(s, "gate", &lb.xn2, &p("mlp.gate.weight"), &lb.gate_pre, n, d, ff, recompute);
        self.linear_fwd(s, emulate, &act2, &p("mlp.up.weight"), &lb.up);
        self.lora_fwd(s, "up", &lb.xn2, &p("mlp.up.weight"), &lb.up, n, d, ff, recompute);
        s.push(block::swiglu_fwd(&self.gpu, &ids, &lb.gate_pre, &lb.up, &lb.h, n * ff));
        // A recompute stops here, before the down projection, unless HiRes's write needs its output normed.
        if recompute && self.hires.is_none() {
            return;
        }
        let act_h = self.ops_act(s, &lb.h, n, ff);
        self.linear_fwd(s, emulate, &act_h, &p("mlp.down.weight"), &self.mlp_out);
        self.lora_fwd(s, "down", &lb.h, &p("mlp.down.weight"), &self.mlp_out, n, ff, d, false);
        match &self.hires {
            Some(h) => {
                let wd = c.residual_width();
                self.hires_write_steps(s, l, 1, &self.mlp_out, n);
                if recompute {
                    return;
                }
                s.push(self.gpu.step(ADD2, &[&lb.xmid, &h.wout, &self.res[l + 1]], &[n * wd], n * wd));
            }
            None => s.push(self.gpu.step(ADD2, &[&lb.xmid, &self.mlp_out, &self.res[l + 1]], &[n * d], n * d)),
        }
        // DeepStack: add level `l`'s merged vision features into the image rows
        // of this layer's output (level i -> layer i), for l < n_levels. A
        // prefill chunk's rows are not the sequence the image rows index.
        if let (Some((_, nl)), Attend::Causal) = (self.deepstack.get(), attend) {
            if self.shard.embed && (l as u32) < nl {
                for (&(row0, n_rows), buf) in self.deepstack_runs.iter().zip(&self.deepstack_bufs[l]) {
                    s.push(self.gpu.step(SPLICE_ADD, &[buf, &self.res[l + 1]], &[n_rows * d, row0 * d], n_rows * d));
                }
            }
        }
    }

    /// HiRes sublayer `i`'s (0 attention, 1 MLP) parameter `leaf` of layer `l`.
    fn hires_param(l: usize, i: usize, leaf: &str) -> String {
        format!("blocks.{l}.{}.{leaf}", if i == 0 { "hires_attn" } else { "hires_mlp" })
    }

    /// `out = x W^T` for a HiRes read or write projection `wname` (`[nout, k]`, fp32 in the parameter store).
    #[allow(clippy::too_many_arguments)]
    fn hires_linear(&self, s: &mut Vec<Step>, x: &DeviceBuffer, wname: &str, out: &DeviceBuffer, m: u32, k: u32, nout: u32) {
        let w = Weight::dense_f32(self.w(wname).clone(), nout, k);
        self.ops.matmul(s, &w, &self.ops.act_f32(x, 0, m, k), out, 0);
    }

    /// HiRes read of sublayer `i` of layer `l`: `u = R (rmsnorm(x) g_read)` from the stream `x` `[n, outer]`
    /// ([`model::hires::read`]).
    fn hires_read_steps(&self, s: &mut Vec<Step>, l: usize, i: usize, x: &DeviceBuffer, n: u32) {
        let h = self.hires.as_ref().expect("a HiRes build");
        let (outer, inner) = (self.cfg.residual_width(), self.cfg.d_model);
        s.push(self.rms_step(x, self.w(&Self::hires_param(l, i, "read_norm.weight")), &h.xr[i], outer, n));
        self.hires_linear(s, &h.xr[i], &Self::hires_param(l, i, "read.weight"), &h.u[i], n, outer, inner);
    }

    /// HiRes write of sublayer `i` of layer `l`: `wout = W (rmsnorm(y) g_write)` from its output `y` `[n, inner]`
    /// ([`model::hires::write`]); the caller adds `wout` to the stream.
    fn hires_write_steps(&self, s: &mut Vec<Step>, l: usize, i: usize, y: &DeviceBuffer, n: u32) {
        let h = self.hires.as_ref().expect("a HiRes build");
        let (outer, inner) = (self.cfg.residual_width(), self.cfg.d_model);
        s.push(self.rms_step(y, self.w(&Self::hires_param(l, i, "write_norm.weight")), &h.yn[i], inner, n));
        self.hires_linear(s, &h.yn[i], &Self::hires_param(l, i, "write.weight"), &h.wout, n, inner, outer);
    }

    /// The backward of [`Self::hires_write_steps`] (recomputed before it): from the stream gradient `d_out`
    /// `[n, outer]`, `W`'s and the write norm's gradients and the sublayer output's gradient into `dy` `[n, inner]`.
    fn hires_write_bwd(&self, s: &mut Vec<Step>, l: usize, i: usize, y: &DeviceBuffer, d_out: &DeviceBuffer, dy: &DeviceBuffer, n: u32) {
        let h = self.hires.as_ref().expect("a HiRes build");
        let (outer, inner) = (self.cfg.residual_width(), self.cfg.d_model);
        self.proj_bwd(s, "hires", d_out, &h.yn[i], &Self::hires_param(l, i, "write.weight"), &h.d_yn, n, inner, outer, 0);
        self.rmsnorm_bwd(s, y, &Self::hires_param(l, i, "write_norm.weight"), &h.d_yn, dy, inner, n);
    }

    /// The backward of [`Self::hires_read_steps`]: from the sublayer input's gradient `du` `[n, inner]`, `R`'s and
    /// the read norm's gradients and the stream's share into `dx` `[n, outer]` (overwritten).
    fn hires_read_bwd(&self, s: &mut Vec<Step>, l: usize, i: usize, x: &DeviceBuffer, du: &DeviceBuffer, dx: &DeviceBuffer, n: u32) {
        let h = self.hires.as_ref().expect("a HiRes build");
        let (outer, inner) = (self.cfg.residual_width(), self.cfg.d_model);
        self.proj_bwd(s, "hires", du, &h.xr[i], &Self::hires_param(l, i, "read.weight"), &h.d_xr, n, outer, inner, 0);
        self.rmsnorm_bwd(s, x, &Self::hires_param(l, i, "read_norm.weight"), &h.d_xr, dx, outer, n);
    }

    /// The chunked LM head (head stage of a batched build).
    fn head_ce(&self) -> &HeadCe {
        self.head_ce.as_ref().expect("qwen: no LM head on this build (not the head stage, or decode-only)")
    }

    pub fn forward(&self) -> f32 {
        assert!(!self.decode_only, "Qwen::forward: batched forward called on a decode-only-built model; use step/prefill/step_embed instead");
        if let Some(live) = self.live.borrow().as_ref() {
            // The skipped chunks' per-token losses are not written: they read as zero, as at IGNORE.
            self.gpu.submit(&[&self.ce_buf], &[]);
            self.run_tape(self.batch_run(), self.run_len(), Some(live)).0.submit(&self.gpu);
        } else if self.whole_block() {
            self.submit_forward();
        } else {
            self.run_tape(self.batch_run(), self.run_len(), None).0.submit(&self.gpu);
        }
        let n = (self.batch_run() * self.run_len()) as usize;
        let losses = self.gpu.read(&self.ce_buf, n);
        match &self.weighted_ce {
            // Must return the SAME scalar `backward`'s (weighted) `d_logits`
            // differentiates (the `Model::forward` contract) - see
            // `model::lossw::WeightedCe::loss`'s own doc comment for why.
            Some(w) => w.loss(&self.gpu, &losses, self.count.get()),
            None => losses.iter().sum::<f32>() / self.count.get(),
        }
    }

    /// Per-position `log p_θ(target)` for the batch [`Self::forward`] most
    /// recently ran: the negation of `ce_buf`, which [`Self::forward`]
    /// already read back to host to sum into its scalar return. `0.0` at
    /// IGNORE positions, since `ce_value_masked.wgsl` writes exactly `0.0`
    /// there. See `model::training::TokenObjectives::batch_token_logprobs`'s doc comment for the
    /// validity window (immediately after `forward`, until the next
    /// `set_batch`/`forward`).
    pub fn batch_token_logprobs(&self) -> Vec<f32> {
        assert!(!self.decode_only, "Qwen::batch_token_logprobs: batched forward called on a decode-only-built model");
        let (t, run) = (self.t as usize, self.run_len() as usize);
        let computed = self.gpu.read(&self.ce_buf, self.b as usize * run);
        // A trimmed row's positions past its run length were not computed: they are unsupervised, `0.0` as IGNORE is.
        computed.chunks(run).flat_map(|row| row.iter().map(|&nll| -nll).chain(std::iter::repeat_n(0.0, t - run))).collect()
    }

    pub fn backward(&self) {
        assert!(!self.decode_only, "Qwen::backward: batched backward called on a decode-only-built model (no backward buffers were allocated)");
        assert!(!self.kmask_on.get(), "Qwen::backward: the padded-key mask is a forward-only encoder path; disarm it before training");
        self.assert_trainable_state("backward");
        self.write_inv_count();
        self.prepare_projection();
        if self.layer_streamed() {
            // The weights of a layer-streamed build are not all on the device: the backward runs layer by layer in
            // `adamw_step`, where the layers it loads are the ones it updates.
            assert!(!self.backward_pending.replace(true), "qwen3 layer-streamed full fine-tune: a second backward before the update (gradient accumulation) is not supported; every micro-batch is its own step");
            return;
        }
        if let Some(live) = self.live.borrow().as_ref() {
            // The skipped chunks' rows of the head's input gradient are not written: zero, as at IGNORE.
            self.gpu.submit(&[&self.d_xn], &[]);
            self.run_tape(self.batch_run(), self.run_len(), Some(live)).1.submit(&self.gpu);
        } else if self.whole_block() {
            self.bwd_steps.submit(&self.gpu);
        } else {
            self.run_tape(self.batch_run(), self.run_len(), None).1.submit(&self.gpu);
        }
    }

    /// Skip the LM-head chunks whose rows all carry IGNORE ([`model::head_ce::LiveChunks`]) in the forward and the
    /// backward, and report the work left out ([`Self::eliminated_work`]). A batch with every chunk supervised runs the
    /// tapes it always ran. Refused, by name, where the head's chunks are not this build's alone to drop: a build
    /// without the chunked head (decode-only, a pipeline stage without it, an external head), extra targets (their
    /// log-probabilities are read per chunk), head groups, and a resident or layer-streamed full fine-tune (whose
    /// backward runs in the update).
    pub fn enable_head_skipping(&mut self) -> Result<(), String> {
        let refuse = |why: &str| Err(format!("qwen3 head skipping: {why}"));
        if self.decode_only || !self.shard.head || self.head_ce.is_none() {
            return refuse("this build has no chunked LM head");
        }
        if self.external_head.get() {
            return refuse("the LM head is external to this build");
        }
        if self.sparse_targets.is_some() {
            return refuse("extra targets read every chunk's log-probabilities");
        }
        if self.head_ce().head_groups().is_some() {
            return refuse("head groups compute every chunk");
        }
        if self.resident.is_some() {
            return refuse("a resident full fine-tune runs its backward in the update");
        }
        self.head_skip = true;
        Ok(())
    }

    /// The work the current batch's forward and backward left out with head skipping on: the skipped chunks' head
    /// GEMMs ([`model::head_ce::HeadCe::eliminated_work`]); zero when every chunk is supervised or skipping is off.
    pub fn eliminated_work(&self) -> model::EliminatedWork {
        match self.live.borrow().as_ref() {
            Some(live) => {
                let trains_head = !self.bwd_steps.steps.is_empty() && self.table_grad(self.cfg.head_weight()).is_some();
                let mut w = self.head_ce().eliminated_work(live, trains_head);
                if self.bwd_steps.steps.is_empty() {
                    w.backward_flops = 0;
                }
                w
            }
            None => model::EliminatedWork::default(),
        }
    }

    fn layer_streamed(&self) -> bool {
        self.resident.as_ref().is_some_and(|ft| ft.borrow().is_layer_streamed())
    }

    /// Submit the batched forward; a layer-streamed build loads each layer's weights into its device slots as the
    /// forward reaches it.
    fn submit_forward(&self) {
        if !self.layer_streamed() {
            self.fwd_steps.submit(&self.gpu);
            return;
        }
        let layers = self.shard.end - self.shard.start;
        self.fwd_steps.submit_hooked(&self.gpu, &mut |edge| {
            if let SegmentEdge::Before(seg) = edge {
                if seg < layers {
                    self.stream_load(self.shard.start + seg);
                }
            }
        });
    }

    /// Load `layer` into its device slots.
    fn stream_load(&self, layer: usize) {
        let ft = self.resident.as_ref().expect("layer-streamed builds are resident");
        self.gpu.flush();
        let loaded = ft.borrow_mut().load_layer(&self.ops, layer);
        // A failed group collective voids the step: the forward runs on, and the fit loop ends the run on it.
        model::resident_ft::unless_group_failed(ft, || format!("qwen3 layer-streamed full fine-tune: loading layer {layer}"), loaded);
    }

    /// The CE gradient's `1/count` for the current batch, which the recorded
    /// backward reads from `inv_count`.
    fn write_inv_count(&self) {
        let factor = match &self.logit_scale {
            Some(scale) => scale.grad_factor(self.count.get()),
            None => 1.0 / self.count.get(),
        };
        self.gpu.write_f32(&self.inv_count, &[factor]);
    }

    fn build_backward_steps(&self) -> Tape {
        self.build_backward_steps_at(self.b, self.t)
    }

    /// The backward of a batch of `b` rows of `t` tokens laid out row after row (the build's own `b * t`, or a
    /// trimmed run length, [`Self::needed_len`]).
    fn build_backward_steps_at(&self, b: u32, t: u32) -> Tape {
        self.build_backward_steps_live(b, t, None)
    }

    /// [`Self::build_backward_steps_at`], the LM head differentiating only `live`'s chunks when given.
    fn build_backward_steps_live(&self, b: u32, t: u32, live: Option<&model::head_ce::LiveChunks>) -> Tape {
        assert!(!self.decode_only, "build_backward_steps: no backward buffers on a decode-only-built Qwen");
        let c = &self.cfg;
        let n = b * t;
        let d = c.d_model;
        let ff = c.d_ff;
        let hd = c.head_dim;
        let hq = c.q_dim();
        let hkv = c.kv_dim();
        let nh = c.n_heads;
        let nkv = c.n_kv_heads;
        let theta = c.rope_theta;
        let ids = Self::ids();
        let ga = self.gqa(b, t);
        let mut s: Vec<Step> = Vec::new();

        // ---- head + final norm ---- (head stage only; other stages receive
        // dres[end] from the next stage and start straight at the layer loop)
        if self.shard.head {
            // One logits chunk at a time (`HeadCe`). A single chunk still holds
            // what the forward wrote; with several, only the last does, so each
            // is recomputed from `xn_final` first. The CE gradient's `1/count`
            // is the per-batch `inv_count` the recorded steps read, so they
            // never change with the batch. `enable_weighted_loss()` opts into
            // scaling the rows' gradient by their weights.
            if !self.external_head.get() {
                let head_dw = self.table_grad(c.head_weight());
                let row_weights = self.weighted_ce.as_ref().map(|w| RowWeights { weights: w.weights(), scratch: w.scratch() });
                let head = HeadBackward {
                    hidden: &self.xn_final,
                    d_hidden: &self.d_xn,
                    n,
                    labels: &self.targets,
                    grad_scale: GradScale::Buf(&self.inv_count),
                    logit_scale: 1.0,
                    row_weights,
                    dw: head_dw.as_ref().map(|(buf, dtype)| model::head_ce::HeadGrad { buf, dtype: *dtype }),
                    sparse: self.sparse_targets.as_ref(),
                    forward_state_held: true,
                };
                match live {
                    Some(live) => self.head_ce().backward_steps_live(&self.ops, &mut s, &head, live),
                    None => self.head_ce().backward_steps(&self.ops, &mut s, &head),
                }
            }
            let last = c.n_layers as usize;
            if let Some(store) = &self.res_saved {
                s.push(store.load_step(&self.gpu, last, &self.res[last]));
            }
            // A second model's gradient of these hidden states joins the head's, then is cleared for the next batch.
            let d_hidden = match &self.hidden_grad {
                Some(extra) => {
                    s.push(self.gpu.step(ADD2, &[&self.d_xn, extra, &self.d_tmp], &[n * d], n * d));
                    s.push(self.gpu.step(GRAD_SCALE, &[extra], &[n * d, 0f32.to_bits()], n * d));
                    &self.d_tmp
                }
                None => &self.d_xn,
            };
            self.rmsnorm_bwd(&mut s, &self.res[last], "norm.weight", d_hidden, &self.dres[last], c.residual_width(), n);
            self.residual_grad_steps(&mut s, last, n);
        }

        let mut ends = Vec::new();
        // An edit's residual override with every weight withdrawn reads one gradient, the override boundary's: the
        // layers below it and the embedding have nothing to differentiate for it.
        let stop_below = self.injection.as_ref().filter(|inj| inj.clear.is_some() && !self.override_frozen.is_empty()).map(|inj| inj.boundary);
        for l in (self.shard.start..self.shard.end).rev() {
            if stop_below.is_some_and(|b| l < b) {
                return Tape { steps: s, ends };
            }
            ends.push(s.len());
            // Rebuild this layer's activations from the saved `res[l]` (see
            // `new_impl`'s layer scratch) before differentiating it.
            if let Some(store) = &self.res_saved {
                s.push(store.load_step(&self.gpu, l, &self.res[l]));
            }
            self.layer_fwd_steps(&mut s, l, b, t, true, Attend::Causal);
            let lb = &self.layers[l];
            let p = |name: &str| format!("blocks.{l}.{name}");

            // ---- SwiGLU MLP backward (input grad = dres[l+1]; under HiRes, through the MLP's write first) ----
            let d_mlp_out = match &self.hires {
                Some(h) => {
                    self.hires_write_bwd(&mut s, l, 1, &self.mlp_out, &self.dres[l + 1], &h.d_inner, n);
                    &h.d_inner
                }
                None => &self.dres[l + 1],
            };
            self.proj_bwd(&mut s, "down", d_mlp_out, &lb.h, &p("mlp.down.weight"), &self.d_h, n, ff, d, 0);
            s.extend(block::swiglu_bwd(&self.gpu, &ids, &lb.gate_pre, &lb.up, &self.d_h, &self.d_gate_pre, &self.d_up, n * ff));
            self.proj_bwd(&mut s, "up", &self.d_up, &lb.xn2, &p("mlp.up.weight"), &self.d_xn, n, d, ff, 0);
            self.proj_bwd(&mut s, "gate", &self.d_gate_pre, &lb.xn2, &p("mlp.gate.weight"), &self.d_xn, n, d, ff, 1);
            match &self.hires {
                Some(h) => {
                    let wd = c.residual_width();
                    self.rmsnorm_bwd(&mut s, &h.u[1], &p("ln2.weight"), &self.d_xn, &self.d_tmp, d, n);
                    self.hires_read_bwd(&mut s, l, 1, &lb.xmid, &self.d_tmp, &h.d_outer, n);
                    s.push(self.gpu.step(ADD2, &[&self.dres[l + 1], &h.d_outer, &self.dxmid], &[n * wd], n * wd));
                }
                None => {
                    self.rmsnorm_bwd(&mut s, &lb.xmid, &p("ln2.weight"), &self.d_xn, &self.d_tmp, d, n);
                    s.push(self.gpu.step(ADD2, &[&self.dres[l + 1], &self.d_tmp, &self.dxmid], &[n * d], n * d));
                }
            }

            // ---- attention backward (input grad = dxmid; under HiRes, through the attention's write first) ----
            let d_proj = match &self.hires {
                Some(h) => {
                    self.hires_write_bwd(&mut s, l, 0, &self.proj, &self.dxmid, &h.d_inner, n);
                    &h.d_inner
                }
                None => &self.dxmid,
            };
            self.proj_bwd(&mut s, "wo", d_proj, &lb.ctx, &p("attn.wo.weight"), &self.d_ctx, n, hq, d, 0);
            // The roped q/k live in q/k (QK-norm) or q_pre/k_pre (Qwen2).
            let (q_buf, k_buf): (&DeviceBuffer, &DeviceBuffer) =
                if self.cfg.qk_norm { (&lb.q, &lb.k) } else { (&lb.q_pre, &lb.k_pre) };
            match &self.flash {
                _ if self.nlsa.is_some() => {
                    let nl = self.nlsa.as_ref().expect("checked");
                    let bufs = model::lsa::native::NativeBackward { q: q_buf, k: k_buf, v: &lb.v, ctx: &lb.ctx, d_ctx: &self.d_ctx, index: &nl.index[l], stats: &nl.stats, d_q: &self.d_q, d_k: &self.d_k, d_v: &self.d_v };
                    s.extend(Self::native_shape(&nl.cfg, &ga).backward(&self.gpu, &nl.kernels, &bufs).unwrap_or_else(|e| panic!("qwen3 layer {l}: {e}")));
                }
                Some(fl) => s.extend(block::flash_gqa_causal_bwd(&self.gpu, fl, &ga, q_buf, k_buf, &lb.v, &lb.ctx, &self.attn_lse, &self.d_ctx, &self.attn_dsum, &self.d_q, &self.d_k, &self.d_v)),
                None => s.extend(block::gqa_bwd(&self.gpu, &ids, &ga, q_buf, k_buf, &lb.v, &lb.probs, &self.d_ctx, &self.d_scores, &self.d_q, &self.d_k, &self.d_v)),
            }
            // The forward's muP query factor ([`QwenConfig::query_factor`]): the gradient of the rotated queries is the
            // scaled queries' gradient times the same factor.
            if let Some(factor) = c.query_factor() {
                s.push(self.gpu.step(GRAD_SCALE, &[&self.d_q], &[n * hq, factor.to_bits()], n * hq));
            }
            // RoPE backward (in place on d_q/d_k)
            if self.mrope.get() {
                s.push(self.rope2d_step(&self.d_q, n, nh, hd, hq, -1.0));
                s.push(self.rope2d_step(&self.d_k, n, nkv, hd, hkv, -1.0));
            } else {
                s.push(self.rope_step(&ids, &self.d_q, n, nh, hd, hq, t, theta, true));
                s.push(self.rope_step(&ids, &self.d_k, n, nkv, hd, hkv, t, theta, true));
            }
            // Optional QK-norm backward -> dq_pre/dk_pre; else d_q/d_k is the
            // projection-output grad directly.
            let (dq_buf, dk_buf): (&DeviceBuffer, &DeviceBuffer) = if self.cfg.qk_norm {
                self.rmsnorm_bwd(&mut s, &lb.q_pre, &p("attn.q_norm.weight"), &self.d_q, &self.dq_pre, hd, n * nh);
                self.rmsnorm_bwd(&mut s, &lb.k_pre, &p("attn.k_norm.weight"), &self.d_k, &self.dk_pre, hd, n * nkv);
                (&self.dq_pre, &self.dk_pre)
            } else {
                (&self.d_q, &self.d_k)
            };
            // Qwen2 q/k/v bias grad = row-sum of each projection-output grad.
            if self.cfg.attn_bias {
                if self.trainable(&p("attn.wq.bias")) {
                    s.push(self.gpu.step(BIAS_GRAD, &[dq_buf, self.g(&p("attn.wq.bias"))], &[n, hq], hq));
                }
                if self.trainable(&p("attn.wk.bias")) {
                    s.push(self.gpu.step(BIAS_GRAD, &[dk_buf, self.g(&p("attn.wk.bias"))], &[n, hkv], hkv));
                }
                if self.trainable(&p("attn.wv.bias")) {
                    s.push(self.gpu.step(BIAS_GRAD, &[&self.d_v, self.g(&p("attn.wv.bias"))], &[n, hkv], hkv));
                }
            }
            // q/k/v projection backward -> accumulate into d_xn (= grad wrt xn1)
            self.proj_bwd(&mut s, "wv", &self.d_v, &lb.xn1, &p("attn.wv.weight"), &self.d_xn, n, d, hkv, 0);
            self.proj_bwd(&mut s, "wk", dk_buf, &lb.xn1, &p("attn.wk.weight"), &self.d_xn, n, d, hkv, 1);
            self.proj_bwd(&mut s, "wq", dq_buf, &lb.xn1, &p("attn.wq.weight"), &self.d_xn, n, d, hq, 1);
            // ln1 backward -> d_tmp ; dres[l] = dxmid + d_tmp (under HiRes, d_tmp through the attention's read first)
            match &self.hires {
                Some(h) => {
                    let wd = c.residual_width();
                    self.rmsnorm_bwd(&mut s, &h.u[0], &p("ln1.weight"), &self.d_xn, &self.d_tmp, d, n);
                    self.hires_read_bwd(&mut s, l, 0, &self.res[l], &self.d_tmp, &h.d_outer, n);
                    s.push(self.gpu.step(ADD2, &[&self.dxmid, &h.d_outer, &self.dres[l]], &[n * wd], n * wd));
                }
                None => {
                    self.rmsnorm_bwd(&mut s, &self.res[l], &p("ln1.weight"), &self.d_xn, &self.d_tmp, d, n);
                    s.push(self.gpu.step(ADD2, &[&self.dxmid, &self.d_tmp, &self.dres[l]], &[n * d], n * d));
                }
            }
            self.residual_grad_steps(&mut s, l, n);
        }

        // Vision-language splice backward: move the image rows' residual grad into
        // `d_img_embeds` and ZERO them in dres[0] BEFORE emb_bwd, so the scatter
        // below never trains the placeholder token's embedding row.
        if self.shard.embed {
            s.extend(self.splice.bwd(&self.gpu, SPLICE_BWD, &self.dres[0]));
            if let Some((inj, (grad, back))) = self.injection.as_ref().filter(|i| i.boundary == 0).and_then(|i| i.grad.as_ref().map(|g| (i, g))) {
                s.push(self.gpu.step(inj.kernel, &[back, &self.dres[0], grad], &[inj.rows, d], inj.rows * d));
            }
        }

        // embedding backward (tied: accumulates onto the head grad in tok.weight);
        // only the embed stage, which owns the embedding rows and dres[0].
        if let Some((dw, grad)) = self.table_grad("tok.weight").filter(|_| self.shard.embed && !self.input_rows) {
            let ids = self.tok_uniq.as_ref().expect("a training build's embed stage keeps the distinct ids");
            self.ops.embedding_grad(&mut s, &model::ops::EmbeddingGrad { tokens: &self.tokens, uniq: ids, n_uniq: n, d_x: &self.dres[0], n_rows: n, width: c.residual_width(), dw: &dw, grad });
        }
        Tape { steps: s, ends }
    }

    pub fn zero_grads(&self) {
        self.backward_pending.set(false);
        self.ps.zero_grads(&self.gpu);
        if let Some(ft) = &self.resident {
            self.gpu.flush();
            ft.borrow().zero_grads(&self.ops);
        }
    }
    /// Device bytes of the resident linears' weights: every layer's, or the window's slots when layer-streamed
    /// (`None` for a build with no resident state).
    pub fn resident_device_weight_bytes(&self) -> Option<u64> {
        self.resident.as_ref().map(|ft| ft.borrow().device_weight_bytes())
    }
    /// Host time of the resident update by phase (`None` for a build with no resident state).
    pub fn resident_host_times(&self) -> Option<model::resident_ft::HostTimes> {
        self.resident.as_ref().map(|ft| ft.borrow().host_times())
    }

    fn resident_index(&self, name: &str) -> Option<usize> {
        self.resident.as_ref().and_then(|ft| ft.borrow().index_of(name))
    }

    /// Export the trained model in a low-precision format: every per-layer linear re-encoded from its master copy
    /// as `encoding` (one tile of host staging at a time), the remaining parameters in fp32, as one safetensors
    /// file a loader opens like any brain checkpoint. Only a resident build has masters to export from.
    pub fn export_resident(&self, path: &std::path::Path, encoding: &checkpoint::packed::QuantEncoding) -> Result<model::resident_ft::ResidentExport, String> {
        use checkpoint::packed::{QuantEncoding, TensorDescriptor, TensorSink};
        let ft = self.resident.as_ref().ok_or("export_resident: this model was not built as a resident low-precision full fine-tune")?;
        self.gpu.flush();
        let mut ft = ft.borrow_mut();
        let encodings = vec![encoding.clone(); ft.specs().len()];
        let linear_descs = ft.export_descriptors(&encodings).map_err(|e| e.to_string())?;
        let rest: Vec<TensorDescriptor> = self.ps.params.iter().map(|(n, numel)| TensorDescriptor::new(n.clone(), vec![*numel as u64], QuantEncoding::f32())).collect();
        let all: Vec<TensorDescriptor> = linear_descs.iter().chain(&rest).cloned().collect();
        let mut sink = checkpoint::packed::SafetensorsSink::create(path, &all, &self.cfg.to_json()).map_err(|e| e.to_string())?;
        let report = ft.export(&self.ops, &encodings, &mut sink).map_err(|e| e.to_string())?;
        for d in &rest {
            let vals = self.ps.read_weight(&self.gpu, &d.name);
            sink.begin(d)?;
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            sink.write_tile(d, &checkpoint::packed::Tile { elems: 0..vals.len() as u64, payload: &bytes, scales: Vec::new() })?;
            sink.finish(d)?;
        }
        sink.commit().map_err(|e| e.to_string())?;
        Ok(model::resident_ft::ResidentExport { linears: report, bytes: all.iter().map(|d| d.payload_bytes() + (0..d.encoding.scales.len()).map(|l| d.scale_bytes(l)).sum::<u64>()).sum() })
    }

    pub fn poll_wait(&self) {
        self.gpu.poll_wait();
    }
    pub fn adamw_step(&self, t: u32, lr: f32, wd: f32, adam: model::Adam, clip: Option<f32>, extra_scale: f32) {
        // A resident build updates its linears against their host masters through the generic resident step, whose
        // global clip spans them and the device-optimised remainder; that step also updates the remainder.
        if let Some(ft) = &self.resident {
            assert!(!self.layer_streamed() || self.backward_pending.replace(false), "qwen3 layer-streamed full fine-tune: adamw_step without a backward before it");
            let args = model::resident_ft::StepArgs { step: t, lr, wd, adam, clip, extra_scale };
            let norm = model::resident_ft::adamw_step(self, ft, &self.ops, &args);
            // A failed group collective voids the step: the fit loop ends the run on `collective_failure`.
            self.resident_norm.set(model::resident_ft::unless_group_failed(ft, || "qwen3 resident full fine-tune: update".to_string(), norm).flatten());
            return;
        }
        self.update_device_params(&model::resident_ft::StepArgs { step: t, lr, wd, adam, clip: None, extra_scale: 1.0 }, clip, extra_scale);
    }

    /// The optimizer over the parameters held in the store (all of them for a plain full fine-tune; the norms of a
    /// resident build), on the device or, for offloaded moments, on the host, clipping by `clip` and scaling by `scale`.
    fn update_device_params(&self, args: &model::resident_ft::StepArgs, clip: Option<f32>, scale: f32) {
        let model::resident_ft::StepArgs { step: t, lr, wd, adam, .. } = *args;
        self.opt.step(&self.gpu, &self.ps, t, lr, wd, adam, clip, scale);
    }
    /// Physical bytes of the host-offloaded optimizer state and the host staging
    /// its update holds; `None` before the first offloaded step or when no
    /// parameter is offloaded.
    pub fn offload_host_bytes(&self) -> Option<(u64, usize)> {
        self.opt.host_bytes()
    }
    /// The accumulated gradient of `name`, as host f32: the resident state's buffer for a tensor that state holds, the
    /// parameter store's otherwise.
    pub fn read_grad(&self, name: &str) -> Vec<f32> {
        if let (Some(ft), Some(i)) = (self.resident.as_ref(), self.resident_index(name)) {
            return ft.borrow().read_grad(&self.gpu, i);
        }
        self.ps.read_grad(&self.gpu, name)
    }
    pub fn read_weight(&self, name: &str) -> Vec<f32> {
        if let Some(i) = self.resident_index(name) {
            // The master copy: the highest-precision weight, which is what a saved checkpoint should carry.
            self.gpu.flush();
            return self.resident.as_ref().expect("indexed").borrow_mut().read_master(&self.ops, i).unwrap_or_else(|e| panic!("qwen3 resident full fine-tune: reading {name}: {e}"));
        }
        if let Some(values) = self.tables_i8.get(name).and_then(|table| table.read_int8(&self.gpu)) {
            return values;
        }
        match self.tables.get(name) {
            Some(packed) => {
                let n = (self.cfg.vocab as usize * self.cfg.residual_width() as usize).div_ceil(2);
                let words: Vec<u32> = self.gpu.read(packed, n).into_iter().map(f32::to_bits).collect();
                words.iter().flat_map(|w| [f32::from_bits(w << 16), f32::from_bits(w & 0xffff_0000)]).collect()
            }
            None => match self.held_f32_linear(name) {
                Some((w, numel)) => self.gpu.read(w, numel),
                None => self.ps.read_weight(&self.gpu, name),
            },
        }
    }

    /// A per-layer linear a tiered frozen base holds at fp32 outside the parameter store (a build whose other linears
    /// are packed keeps every linear as its own [`Weight`]): its buffer and element count.
    fn held_f32_linear(&self, name: &str) -> Option<(&DeviceBuffer, usize)> {
        let w = self.weights.get(name).filter(|_| !self.ps.holds(name))?;
        w.dense_buffer().map(|buf| (buf, w.n() as usize * w.k() as usize))
    }
    pub fn write_weight(&self, name: &str, data: &[f32]) {
        if let Some(i) = self.resident_index(name) {
            self.gpu.flush();
            self.resident.as_ref().expect("indexed").borrow_mut().write_master(&self.ops, i, data).unwrap_or_else(|e| panic!("qwen3 resident full fine-tune: writing {name}: {e}"));
            return;
        }
        match self.tables.get(name) {
            Some(packed) => self.gpu.write(packed, bytemuck::cast_slice(&model::half::pack_bf16(data))),
            None => match self.held_f32_linear(name) {
                Some((w, numel)) => {
                    assert_eq!(data.len(), numel, "qwen: writing {name}: {} values for a weight of {numel}", data.len());
                    self.gpu.write(w, bytemuck::cast_slice(data));
                }
                None => self.gpu.write(self.w(name), bytemuck::cast_slice(data)),
            },
        }
    }

    // ---- pipeline-parallel cross-stage seam ----

    /// Residual-stream element count at a stage boundary (`b·t·d_model`).
    fn res_numel(&self) -> usize {
        (self.b * self.t) as usize * self.cfg.residual_width() as usize
    }
    /// Does this stage hold parameter `name` (weight buffer present)?
    pub fn has_param(&self, name: &str) -> bool {
        self.ps.weight.contains_key(name) || self.tables.contains_key(name) || self.resident_index(name).is_some()
    }
    /// Run the forward graph without reading the loss (non-head stages).
    pub fn run_forward(&self) {
        assert!(!self.decode_only, "Qwen::run_forward: batched forward called on a decode-only-built model");
        self.submit_forward();
    }
    /// Read this stage's OUTPUT residual `res[end]` (for the next stage's input).
    pub fn read_out_res(&self) -> Vec<f32> {
        self.gpu.read(&self.res[self.shard.end], self.res_numel())
    }
    /// The residual stream at `point` after the last forward, `[b * t, d]`:
    /// `2l` is the stream entering layer `l` (`2 * n_layers` the one leaving
    /// the last), `2l + 1` the stream inside layer `l` after its attention
    /// sublayer. A shard holds the points of its own layers, in fp32 unless
    /// its boundaries are saved in a narrow format.
    pub fn read_residual(&self, point: usize) -> Vec<f32> {
        let layer = point / 2;
        assert!(
            layer >= self.shard.start && (layer < self.shard.end || point == 2 * self.shard.end),
            "Qwen::read_residual: point {point} is outside this shard's layers {}..{}",
            self.shard.start,
            self.shard.end
        );
        assert!(self.res_saved.is_none(), "Qwen::read_residual: this build keeps its boundaries in a narrow format");
        let buf = if point.is_multiple_of(2) { &self.res[layer] } else { &self.layers[layer].xmid };
        self.gpu.read(buf, self.res_numel())
    }
    /// Write this stage's INPUT residual `res[start]` (from the previous stage).
    pub fn write_in_res(&self, data: &[f32]) {
        self.gpu.write(&self.res[self.shard.start], bytemuck::cast_slice(data));
    }

    // ---- vision-language embedding splice seam ----

    /// Enable the VLM embedding splice at residual rows `[row0, row0+n_rows)`:
    /// after the text token-embedding gather the forward overwrites those rows
    /// with the image tokens written via [`Self::write_img_embeds`], and the
    /// backward routes their gradient to [`Self::read_d_img_embeds`] (zeroing them
    /// in dres[0] so `emb_bwd` never trains the placeholder token). Reallocates the
    /// image buffers and rebuilds the fwd/bwd graphs - call once after construction
    /// (before the first forward). No effect on `tok.weight`/other params.
    pub fn enable_mm_splice(&mut self, row0: u32, n_rows: u32) {
        self.enable_mm_splices(&[(row0, n_rows)]);
    }

    /// [`Self::enable_mm_splice`] for an example with several images: each
    /// `(row0, n_rows)` run of the residual stream is overwritten by its own
    /// image's rows. [`Self::write_img_embeds`] takes the images' rows
    /// concatenated in this order and [`Self::read_d_img_embeds`] returns
    /// their gradient the same way. The runs must not overlap.
    pub fn enable_mm_splices(&mut self, regions: &[(u32, u32)]) {
        self.splice = model::vlm::SpliceRuns::new(&self.gpu, regions, self.cfg.residual_width());
        // A decode-only build (`from_reader_decode`/`from_tensors_decode`) never
        // runs `forward()`/`backward()` (both assert `!self.decode_only`) - only
        // the incremental KV-cache decode path, which reads the state just set
        // above, not `fwd_steps`. Rebuilding the batched step graph here would
        // bind the quadratic (non-decode-shaped) `scores`/`logits` buffers this
        // build never allocated at their real batched-forward size (they're the
        // `st(1)` dummies `new_impl` gives a decode-only build) - dead work at
        // best, an oversized/undersized-buffer bind-group mismatch at worst.
        if !self.decode_only {
            self.fwd_steps = self.forward_steps(self.b, self.t);
            self.run_tapes.get_mut().clear();
            if !self.bwd_steps.steps.is_empty() {
                self.bwd_steps = self.build_backward_steps();
            }
        }
    }

    /// Feed every row of every sequence as an input embedding row ([`Self::write_input_rows`]) instead of a token's
    /// embedding: the model of a stream that is not tokens (a speech decoder's per-frame sums of codebook embeddings
    /// and projected text). The forward gathers no token and the backward scatters nothing into `tok.weight` (whose
    /// gradient stays zero; freeze it with [`Self::freeze_params`] unless the head is tied to it). Unlike the image
    /// splice, a batch is still trimmed to its last supervised position ([`Self::run_len`]): the rows are written at
    /// the run length. Rebuilds the recorded passes; call once, before the first forward, on a whole-model build.
    pub fn enable_input_rows(&mut self) {
        assert!(self.splice.is_empty() && self.deepstack.get().is_none(), "Qwen::enable_input_rows: every row is already an input row; an image splice or DeepStack on top has nothing to overwrite");
        assert!(self.shard.embed, "Qwen::enable_input_rows: only the embedding stage reads input rows");
        assert!(self.res_saved.is_none(), "Qwen::enable_input_rows: quantized boundary residuals are sized for whole rows");
        self.input_rows = true;
        if !self.decode_only {
            self.fwd_steps = self.forward_steps(self.b, self.t);
            self.run_tapes.get_mut().clear();
            if !self.bwd_steps.steps.is_empty() {
                self.bwd_steps = self.build_backward_steps();
            }
        }
    }

    /// Write the input rows of the batch [`Self::set_batch`] last set: `[b·t, d_model]` row-major, row `r` of
    /// sequence `s` at `s·t + r`, as the targets are laid out. Only each sequence's first [`Self::run_len`] rows are
    /// computed, so only those are uploaded. Call after `set_batch` (which decides the run length) and before the
    /// forward ([`Self::enable_input_rows`] builds only).
    pub fn write_input_rows(&self, rows: &[f32]) {
        assert!(self.input_rows, "Qwen::write_input_rows: call enable_input_rows first");
        let (t, run, d) = (self.t as usize, self.run_len() as usize, self.cfg.residual_width() as usize);
        assert_eq!(rows.len(), self.b as usize * t * d, "Qwen::write_input_rows: one [d_model] row per position of the [b, t] batch");
        if self.whole_block() {
            self.gpu.write_f32(&self.res[0], rows);
        } else {
            let packed: Vec<f32> = rows.chunks(t * d).take(self.batch_run() as usize).flat_map(|seq| seq[..run * d].iter().copied()).collect();
            self.gpu.write_f32(&self.res[0], &packed);
        }
    }

    /// The device buffer the input rows live in ([`Self::enable_input_rows`] builds only), for a caller that assembles
    /// them on the device instead of uploading them ([`Self::write_input_rows`]): `[rows·run, d_model]` at the current
    /// batch's computed rows and run length ([`Self::batch_run`], [`Self::run_len`], decided by [`Self::set_batch`]),
    /// row `r` of sequence `s` at `s·run + r`. Write it after `set_batch` and before the forward.
    pub fn input_rows_buffer(&self) -> &DeviceBuffer {
        assert!(self.input_rows, "Qwen::input_rows_buffer: call enable_input_rows first");
        &self.res[0]
    }

    /// The gradient of the loss with respect to the input rows after a backward ([`Self::enable_input_rows`] builds
    /// only), on the device and in [`Self::input_rows_buffer`]'s layout.
    pub fn input_rows_grad_buffer(&self) -> &DeviceBuffer {
        assert!(self.input_rows, "Qwen::input_rows_grad_buffer: call enable_input_rows first");
        &self.dres[0]
    }

    /// Stop the decoder at its final-norm hidden states and let the caller
    /// own the head and the loss, as a model with an output head of its own
    /// needs (Janus-Pro's image-token head). [`Self::forward_hidden`] then
    /// returns the hidden states and [`Self::backward_hidden`] takes their
    /// gradient back; the built-in head, its loss and [`Self::forward`]'s
    /// number are not computed. Rebuilds the forward and backward graphs -
    /// call once after construction, before the first forward.
    pub fn enable_external_head(&mut self) {
        self.external_head.set(true);
        if !self.decode_only {
            self.fwd_steps = self.forward_steps(self.b, self.t);
            self.run_tapes.get_mut().clear();
            if !self.bwd_steps.steps.is_empty() {
                self.bwd_steps = self.build_backward_steps();
            }
        }
    }

    /// The batch's final-norm hidden states, `[b·t, d_model]` row-major, after
    /// running the decoder on the batch set by [`Self::set_batch`]
    /// ([`Self::enable_external_head`] builds only). On a trimmed batch
    /// ([`Self::enable_batch_trimming`]) the positions not computed read 0.
    pub fn forward_hidden(&self) -> Vec<f32> {
        assert!(self.external_head.get(), "Qwen::forward_hidden: call enable_external_head first");
        assert!(!self.decode_only, "Qwen::forward_hidden: batched forward called on a decode-only-built model");
        let d = self.cfg.residual_width() as usize;
        if self.whole_block() {
            self.submit_forward();
            return self.gpu.read(&self.xn_final, (self.b * self.t) as usize * d);
        }
        let (rows, run, t) = (self.batch_run() as usize, self.run_len() as usize, self.t as usize);
        self.run_tape(rows as u32, run as u32, None).0.submit(&self.gpu);
        let computed = self.gpu.read(&self.xn_final, rows * run * d);
        let mut hidden = vec![0.0f32; self.b as usize * t * d];
        for (r, row) in computed.chunks(run * d).enumerate() {
            hidden[r * t * d..(r * t + run) * d].copy_from_slice(row);
        }
        hidden
    }

    /// Backward from the gradient of the loss with respect to the hidden
    /// states [`Self::forward_hidden`] returned (`[b·t, d_model]`; zero at
    /// positions the head does not read), accumulating every trainable
    /// gradient as [`Self::backward`] does.
    pub fn backward_hidden(&self, d_hidden: &[f32]) {
        assert!(self.external_head.get(), "Qwen::backward_hidden: call enable_external_head first");
        assert!(!self.decode_only, "Qwen::backward_hidden: batched backward called on a decode-only-built model");
        assert_eq!(d_hidden.len(), (self.b * self.t) as usize * self.cfg.residual_width() as usize, "one gradient row per hidden row");
        self.gpu.write_f32(&self.d_xn, d_hidden);
        self.assert_trainable_state("backward");
        self.prepare_projection();
        self.bwd_steps.submit(&self.gpu);
    }

    /// Write the projected image tokens of every run (`[sum n_rows, d_model]`
    /// row-major, in run order) to splice into the residual stream on the next
    /// forward.
    pub fn write_img_embeds(&self, data: &[f32]) {
        self.splice.write(&self.gpu, data);
    }

    /// Read the gradient of the spliced image embeddings after `backward`, in
    /// run order - feeds the vision connector/encoder backward.
    pub fn read_d_img_embeds(&self) -> Vec<f32> {
        self.splice.read_grad(&self.gpu)
    }

    // ---- native latent sparse attention (N-LSA) ----

    /// Train (and run) with native latent sparse attention (N-LSA): every
    /// layer's queries read only their LSA selection - sinks, window and the
    /// expanded best buckets of the layer's own keys - with the selection held
    /// fixed (no gradient through it) and exact gradients through the
    /// selected entries, the paper's native formulation. The index space is
    /// the attention's own: each layer's un-rotated keys and KV-group-summed
    /// queries, so `cfg.index_dim` is set to `n_kv_heads * head_dim` and no
    /// projection is learned.
    ///
    /// `long_range: false` keeps only the window and sinks (a sliding-window
    /// baseline under the same machinery).
    ///
    /// Attention runs over each query's selection only
    /// ([`model::lsa::native`]): time and memory linear in the context, with
    /// a per-layer index of `b * t * (2 * selection width + 2)` words in
    /// place of any `[t, t]` scores or masks. Refused on decode-only and
    /// layer-streamed builds.
    pub fn enable_native_lsa(&mut self, cfg: model::lsa::LsaConfig, long_range: bool) -> Result<(), String> {
        if self.decode_only || self.layer_streamed() {
            return Err("native sparse attention needs a batched, fully resident build".into());
        }
        let c = &self.cfg;
        let cfg = model::lsa::LsaConfig { index_dim: (c.n_kv_heads * c.head_dim) as usize, ..cfg };
        cfg.validate()?;
        let name = |k: usize| {
            let n = model::lsa::native::KERNELS[k].0;
            self.gpu.kernel_index(n).ok_or_else(|| format!("native sparse attention: {n} is not registered"))
        };
        let kernels = model::lsa::native::NativeKernels { fwd: name(0)?, bwd_dq: name(1)?, bwd_dkv: name(2)? };
        let shape = Self::native_shape(&cfg, &self.gqa(self.b, self.t));
        let index: Vec<DeviceBuffer> = (0..c.n_layers).map(|_| self.gpu.storage(shape.index_words())).collect();
        let stats = self.gpu.storage(shape.stats_words());
        let selector = if long_range {
            let pipe = |n: &str| self.gpu.kernel_index(n).ok_or_else(|| format!("native sparse attention: {n} is not registered"));
            let [vectors, read, ward] = model::lsa::device::KERNELS.map(|(n, _)| n);
            let [scan_block, scan_add, sort_hist, sort_scatter] = gpu_core::sort::KERNELS.map(|(n, _)| n);
            let sort = gpu_core::sort::SortKernels { scan: gpu_core::sort::ScanKernels { scan_block: pipe(scan_block)?, scan_add: pipe(scan_add)? }, sort_hist: pipe(sort_hist)?, sort_scatter: pipe(sort_scatter)? };
            let ids = model::lsa::native::SelectKernels { index_vectors: pipe(vectors)?, read: pipe(read)?, ward: pipe(ward)?, pairs: name(3)?, offsets: name(4)?, sort };
            Some((model::lsa::native::NativeSelector::new(&self.gpu, cfg, shape, model::lsa::device::Rope::Base(c.rope_theta))?, ids))
        } else {
            // The window and sinks never change: packed once.
            let packed = shape.pack(&vec![model::lsa::native::window_selection(&cfg, self.t as usize); self.b as usize])?;
            for buf in &index {
                self.gpu.write(buf, &packed);
            }
            None
        };
        self.nlsa = Some(NativeLsa { cfg, kernels, selector, index, stats });
        self.fwd_steps = self.forward_steps(self.b, self.t);
            self.run_tapes.get_mut().clear();
        if !self.bwd_steps.steps.is_empty() {
            self.bwd_steps = self.build_backward_steps();
        }
        Ok(())
    }

    /// The native sparse attention shape of `ga` under `cfg`.
    fn native_shape(cfg: &model::lsa::LsaConfig, ga: &Gqa) -> model::lsa::native::NativeShape {
        model::lsa::native::NativeShape { b: ga.b, t: ga.t, n_heads: ga.n_heads, n_kv_heads: ga.n_kv_heads, head_dim: ga.head_dim, width: model::lsa::native::row_width(cfg) }
    }

    // ---- interleaved M-RoPE seam (Qwen3-VL) ----

    /// Switch q/k to the table-driven `rope2d` M-RoPE path (from the analytic
    /// rope_base). Allocates the `[b·t, head_dim/2]` cos/sin tables and rebuilds
    /// the fwd/bwd graphs - call once after construction, then supply the tables
    /// each batch via [`Self::write_mrope_tables`] (computed by
    /// `qwen3vl::mrope::{get_rope_index, mrope_tables}`).
    pub fn enable_mrope(&mut self) {
        let sz = (self.b * self.t * self.cfg.head_dim / 2) as u64;
        self.mrope_cos = self.gpu.storage(sz);
        self.mrope_sin = self.gpu.storage(sz);
        self.mrope.set(true);
        // See `enable_mm_splice`'s comment: a decode-only build never executes
        // `fwd_steps`, only the KV-cache decode path (which reads `self.mrope`
        // directly), so rebuilding the batched graph here is skipped for it.
        if !self.decode_only {
            self.fwd_steps = self.forward_steps(self.b, self.t);
            self.run_tapes.get_mut().clear();
            if !self.bwd_steps.steps.is_empty() {
                self.bwd_steps = self.build_backward_steps();
            }
        }
    }

    // ---- reward/advantage-weighted CE gradient (model::Batch::LmWeighted) ----

    /// Opt into per-position weighted CE gradient - call once after
    /// construction (before the first `backward`); every ordinary
    /// (unweighted) `Qwen` pays zero extra dispatch, same opt-in shape as
    /// [`Self::enable_mrope`]/[`Self::enable_mm_splice`]. Once enabled,
    /// `backward` always routes `d_logits` through `scale_row.wgsl` - a
    /// `model::Batch::Lm` batch on an enabled instance implicitly weights
    /// every position `1.0` (via [`Self::set_batch`]'s `Batch::Lm` arm),
    /// reproducing the unweighted gradient exactly; `model::Batch::LmWeighted`
    /// supplies real per-position weights.
    pub fn enable_weighted_loss(&mut self) {
        let n = (self.b * self.t) as u64;
        let v = self.cfg.vocab as u64;
        self.weighted_ce = Some(model::lossw::WeightedCe::new_chunked(&self.gpu, n, v, self.head_rows as u64));
        // A trimmed run's recorded passes were recorded without the weighting.
        self.run_tapes.get_mut().clear();
        if !self.bwd_steps.steps.is_empty() {
            self.bwd_steps = self.build_backward_steps();
        }
    }

    /// `model::training::TokenObjectives::enable_sparse_targets`: the head's extra targets, after which the recorded
    /// passes are recorded again to read them.
    pub fn enable_sparse_targets(&mut self, k: u32) -> Result<(), String> {
        if self.head_skip {
            return Err("qwen3: extra targets read every head chunk's log-probabilities, and head skipping is on".to_string());
        }
        let had = self.sparse_targets.is_some();
        SparseTargets::enable(&mut self.sparse_targets, &self.gpu, self.head_ce.as_ref(), self.weighted_ce.is_some(), self.b * self.t, k, "qwen3")?;
        if !had && !self.decode_only {
            self.fwd_steps = self.forward_steps(self.b, self.t);
            self.run_tapes.get_mut().clear();
            if !self.bwd_steps.steps.is_empty() {
                self.bwd_steps = self.build_backward_steps();
            }
        }
        Ok(())
    }

    /// Per-position values of the caller's `[b, t, width]` layout as the device holds them: each row's first
    /// [`Self::run_len`] positions, row after row (the whole batch when nothing is trimmed), the rest `fill`.
    fn at_run_length<T: Copy>(&self, values: &[T], width: usize, fill: T) -> Vec<T> {
        let (t, run, n) = (self.t as usize * width, self.run_len() as usize * width, (self.b * self.t) as usize * width);
        let mut out: Vec<T> = values.chunks(t).flat_map(|row| row[..run].iter().copied()).collect();
        out.resize(n, fill);
        out
    }

    fn sparse(&self) -> Result<&SparseTargets, String> {
        self.sparse_targets.as_ref().ok_or_else(|| "qwen3: extra targets need enable_sparse_targets first".to_string())
    }

    /// Withdraw every trainable parameter `pred` names from the optimizer (`paramstore::ParamStore::freeze_where`):
    /// its weight is never stepped (weight decay included) and it leaves [`model::Model::param_names`], so a
    /// gradient reduction skips it. For a table the forward never reads through its gradient path (an embedding every
    /// row of which is spliced in, [`Self::enable_mm_splices`]). Returns how many were withdrawn.
    pub fn freeze_params(&mut self, pred: impl Fn(&str) -> bool) -> usize {
        let frozen = self.ps.freeze_where(pred);
        // A frozen table or head takes no gradient: the backward stops computing it.
        if frozen > 0 && !self.decode_only && !self.bwd_steps.steps.is_empty() {
            self.run_tapes.get_mut().clear();
            self.bwd_steps = self.build_backward_steps();
        }
        frozen
    }

    /// Copy `rows` rows of `src` (a buffer of `d_model`-wide rows on this model's device: another model's
    /// [`Self::final_hidden_buffer`]) into the residual stream right after the embedding, at the rows the plan
    /// ([`Self::write_injection`]) names: a decoder conditioned on another one's hidden state at some of its
    /// positions (a code predictor's first position reads the Talker's hidden state of its frame). With `grad`, the
    /// backward copies the injected rows' gradient into `grad` at their source rows (the other model's
    /// [`Self::enable_hidden_grad`] buffer); a pair whose destination carries no gradient may name any source, and
    /// the reversed copy writes it to the sink row [`Self::write_injection`] is given. Without `grad`, none flows back.
    /// The token an injected row replaces must take no gradient, so `tok.weight` must be frozen first
    /// ([`Self::freeze_params`]). The batch is not trimmed along its rows (the plan names rows of the whole block),
    /// only along its sequences ([`Self::enable_batch_trimming`]). Rebuilds the recorded passes; call once, before
    /// the first forward.
    pub fn enable_row_injection(&mut self, src: &DeviceBuffer, rows: u32, grad: Option<&DeviceBuffer>) -> Result<(), String> {
        if self.trainable("tok.weight") {
            return Err("Qwen::enable_row_injection: an injected row's gradient would train the token it replaces; freeze tok.weight first".into());
        }
        if !self.shard.embed || self.input_rows || self.decode_only {
            return Err("Qwen::enable_row_injection: needs a batched build of the embedding stage that gathers tokens".into());
        }
        let kernel = self.gpu.kernel_index("anchor_rows_copy").ok_or("Qwen::enable_row_injection: kernel 'anchor_rows_copy' is not registered")?;
        let plan = self.gpu.storage(u64::from(rows) * 2);
        let grad = grad.map(|g| (g.clone(), self.gpu.storage(u64::from(rows) * 2)));
        self.injection = Some(RowInjection { boundary: 0, src: src.clone(), plan, rows, kernel, grad, clear: None });
        self.fwd_steps = self.forward_steps(self.b, self.t);
        self.run_tapes.get_mut().clear();
        if !self.bwd_steps.steps.is_empty() {
            self.bwd_steps = self.build_backward_steps();
        }
        Ok(())
    }

    /// The `(source row, destination row)` pairs the next forward injects ([`Self::enable_row_injection`]): exactly
    /// the `rows` it was enabled with, every destination a row of the `[b, t]` block.
    /// `real` pairs are the injected rows whose gradient flows back ([`Self::enable_row_injection`] with a gradient);
    /// the rest send theirs to row `sink` of the gradient buffer.
    pub fn write_injection(&self, pairs: &[(u32, u32)], real: usize, sink: u32) {
        let inj = self.injection.as_ref().expect("Qwen::write_injection: call enable_row_injection first");
        assert_eq!(pairs.len(), inj.rows as usize, "Qwen::write_injection: one pair per injected row");
        assert!(pairs.iter().all(|&(_, dst)| dst < self.b * self.t), "Qwen::write_injection: a destination row outside the [b, t] block");
        let words: Vec<u32> = pairs.iter().flat_map(|&(src, dst)| [src, dst]).collect();
        self.gpu.write(&inj.plan, &words);
        if let Some((_, back)) = &inj.grad {
            let words: Vec<u32> = pairs.iter().enumerate().flat_map(|(i, &(src, dst))| [dst, if i < real { src } else { sink }]).collect();
            self.gpu.write(back, &words);
        }
    }

    /// The device buffer [`Self::final_hidden`] reads, for a second model on this device that consumes the hidden
    /// states without a host round trip ([`Self::enable_row_injection`]).
    pub fn final_hidden_buffer(&self) -> &DeviceBuffer {
        &self.xn_final
    }

    /// The final-norm hidden states of the batch the latest [`Self::forward`] ran (the input of the head): what a
    /// second model conditioned on this one's hidden state reads. `[rows·run, d_model]` row-major at the batch's
    /// computed rows and run length ([`Self::batch_run`], [`Self::run_len`]): row `r` of sequence `s` at `s·run + r`.
    pub fn final_hidden(&self) -> Vec<f32> {
        assert!(!self.decode_only, "Qwen::final_hidden: a decode-only build keeps no batched hidden states");
        self.gpu.read(&self.xn_final, (self.batch_run() * self.run_len()) as usize * self.cfg.residual_width() as usize)
    }

    /// Add `grad` (a buffer of at least `b·t` `d_model`-wide rows on this device, at the batch's run layout as
    /// [`Self::final_hidden`]) to the gradient of the final-norm hidden states in every backward, then clear it: the
    /// gradient a second model that read those hidden states ([`Self::enable_row_injection`] with a gradient) sends
    /// back, so both models train as one. Rebuilds the recorded backward.
    pub fn enable_hidden_grad(&mut self, grad: &DeviceBuffer) {
        assert!(self.shard.head && !self.external_head.get(), "Qwen::enable_hidden_grad: only the head stage of a build with its own head has a hidden gradient to add to");
        if let Err(e) = self.cfg.check_one_residual_width("a second model's hidden gradient") {
            panic!("qwen3: {e}");
        }
        self.hidden_grad = Some(grad.clone());
        self.run_tapes.get_mut().clear();
        if !self.decode_only && !self.bwd_steps.steps.is_empty() {
            self.bwd_steps = self.build_backward_steps();
        }
    }

    /// The residual stream entering layer `layer` after the latest forward (`n_layers`: the stream leaving the last
    /// layer, before the final norm), on the device: `[rows·run, d_model]` at the batch's computed rows and run length,
    /// as [`Self::final_hidden_buffer`]. For a second model that reads an intermediate state without a host round trip.
    pub fn residual_buffer(&self, layer: usize) -> &DeviceBuffer {
        assert!(self.shard.start == 0 && layer <= self.shard.end, "Qwen::residual_buffer: layer {layer} is outside this build's layers");
        assert!(self.res_saved.is_none(), "Qwen::residual_buffer: this build keeps its boundaries in a narrow format");
        &self.res[layer]
    }

    /// Add `grad` (a buffer of at least `b·t` `d_model`-wide rows on this device, in [`Self::residual_buffer`]'s
    /// layout) to the gradient of the residual stream entering `layer` in every backward, then clear it: the gradient
    /// of a loss a second model computed from that state ([`Self::residual_buffer`]). Rebuilds the recorded backward.
    pub fn enable_residual_grad(&mut self, layer: usize, grad: &DeviceBuffer) -> Result<(), String> {
        if self.bwd_steps.steps.is_empty() || !self.shard.is_whole(self.cfg.n_layers as usize) || self.res_saved.is_some() {
            return Err("Qwen::enable_residual_grad: needs a whole-model training build with fp32 boundaries".into());
        }
        self.cfg.check_one_residual_width("a second model's residual gradient")?;
        if layer > self.cfg.n_layers as usize || self.residual_grads.iter().any(|(l, _)| *l == layer) {
            return Err(format!("Qwen::enable_residual_grad: layer {layer} is past the {} layers or already has a gradient", self.cfg.n_layers));
        }
        self.gpu.kernel_index("add_inplace").ok_or("Qwen::enable_residual_grad: kernel 'add_inplace' is not registered")?;
        self.residual_grads.push((layer, grad.clone()));
        self.run_tapes.get_mut().clear();
        self.bwd_steps = self.build_backward_steps();
        Ok(())
    }

    /// Steps adding the gradient another model sent for the residual stream entering `layer` into `dres[layer]`, and
    /// clearing it for the next batch ([`Self::enable_residual_grad`]).
    fn residual_grad_steps(&self, s: &mut Vec<Step>, layer: usize, n: u32) {
        let d = self.cfg.residual_width();
        for (_, grad) in self.residual_grads.iter().filter(|(l, _)| *l == layer) {
            let add = self.gpu.kernel_index("add_inplace").expect("checked by enable_residual_grad");
            s.push(self.gpu.step(add, &[&self.dres[layer], grad], &[n * d], n * d));
            s.push(self.gpu.step(GRAD_SCALE, &[grad], &[n * d, 0f32.to_bits()], n * d));
        }
        // A residual override past the embedding: its rows' gradient is complete here, so take it, then clear those
        // rows, which do not depend on the layers below.
        if let Some(inj) = self.injection.as_ref().filter(|inj| inj.boundary == layer && layer > 0) {
            if let Some((grad, back)) = &inj.grad {
                s.push(self.gpu.step(inj.kernel, &[back, &self.dres[layer], grad], &[inj.rows, d], inj.rows * d));
            }
            if let Some((plan, zero)) = &inj.clear {
                s.push(self.gpu.step(inj.kernel, &[plan, zero, &self.dres[layer]], &[inj.rows, d], inj.rows * d));
            }
        }
    }

    /// Run the per-layer linears' forward, dgrad and wgrad GEMMs under `policy`'s emulated low-precision numerics
    /// (`model::lowprec`), each linear resolved by its weight name (`blocks.<l>.attn.wq.weight`, ...): its operands
    /// rotated and quantize-dequantized on the device before an f32 product, the f32 passes untouched. The embedding
    /// and the LM head keep f32 GEMMs; a rule that asks otherwise for them is refused rather than ignored. Needs an f32
    /// full fine-tune build of whole sequences (no adapters, no resident weights, no trimmed batches) whose every
    /// low-precision contraction axis is whole blocks of its format (the tokens of a batch for the wgrad). Rebuilds the
    /// recorded passes; returns the per-linear report, which says "emulated".
    pub fn set_emulated_gemm(&mut self, policy: &model::lowprec::LowPrecisionPolicy) -> Result<String, String> {
        if self.decode_only || self.bwd_steps.steps.is_empty() || self.adapter.is_some() || self.resident.is_some() || self.trim_batch {
            return Err("qwen3: emulated GEMMs need an f32 full fine-tune build of whole sequences (no adapters, no resident weights, no trimmed batches)".into());
        }
        for table in ["lm_head.weight", "tok.weight"] {
            if let Some((_, p)) = policy.rules.iter().find(|(m, p)| m.matches(table, usize::MAX) && !p.is_f32()) {
                return Err(format!("qwen3: {table} runs f32 GEMMs (the embedding is a row gather, no GEMM to emulate; the LM head runs inside the chunked cross-entropy, whose fused logits, softmax and gradient passes the emulation's staged-operand seam does not reach); a rule asks {} for it", p.spec()));
            }
        }
        let rows = (self.b * self.t) as usize;
        let mut linears = HashMap::new();
        let mut lines = Vec::new();
        let (mut widest_n, mut widest_k) = (0usize, 0usize);
        for l in self.shard.start..self.shard.end {
            for leaf in ["attn.wq.weight", "attn.wk.weight", "attn.wv.weight", "attn.wo.weight", "mlp.gate.weight", "mlp.up.weight", "mlp.down.weight"] {
                let name = format!("blocks.{l}.{leaf}");
                let p = policy.resolve(&name);
                lines.push(format!("{name}: {}", p.describe()));
                if p.is_f32() {
                    continue;
                }
                if !self.weights.get(&name).is_some_and(Weight::is_dense_f32) || !self.trainable(&name) {
                    return Err(format!("qwen3: {name} is not a trained f32 linear; emulated GEMMs read the f32 weights a full fine-tune trains"));
                }
                let (n, k) = linear_dims(&self.cfg, leaf);
                p.check_shape(rows, n as usize, k as usize).map_err(|e| format!("qwen3: {name} ({rows} tokens, {n} outputs, {k} inputs): {e}"))?;
                (widest_n, widest_k) = (widest_n.max(n as usize), widest_k.max(k as usize));
                linears.insert(name, p);
            }
        }
        lines.push("lm_head and tok embedding: f32 GEMMs".into());
        let report = lines.join("\n");
        self.emulated = if linears.is_empty() {
            None
        } else {
            for (name, _) in model::lowprec::KERNELS {
                self.gpu.kernel_index(name).ok_or_else(|| format!("qwen3: kernel '{name}' is not registered"))?;
            }
            let seeded = linears.values().any(|p| p.is_seeded());
            let run_seed = self.emulated.as_ref().map_or(0, |e| e.run_seed.get());
            Some(EmulatedGemm { linears, scratch: model::lowprec::EmulatedScratch::new(&self.gpu, rows, widest_n, widest_k), run_seed: Cell::new(run_seed), update: 1, seeded, recorded_seed: None, report: report.clone() })
        };
        self.record_passes_again();
        Ok(report)
    }

    /// Record the forward and backward passes again (a change of what a linear computes).
    fn record_passes_again(&mut self) {
        self.fwd_steps = self.forward_steps(self.b, self.t);
        self.run_tapes.get_mut().clear();
        if !self.bwd_steps.steps.is_empty() {
            self.bwd_steps = self.build_backward_steps();
        }
    }

    /// Score the rows of each sequence by position with their own heads of the stacked head
    /// ([`model::head_ce::HeadGroups`]: position `offset + h` reads head `h`, a label in `[0, width)`), each head one
    /// GEMM over exactly its rows. The block's rows per sequence must be the groups' period. Rebuilds the recorded
    /// passes; call before the first forward.
    pub fn set_head_groups(&mut self, groups: model::head_ce::HeadGroups) -> Result<(), String> {
        if groups.period != self.t {
            return Err(format!("qwen3: head groups of period {} over sequences of {}", groups.period, self.t));
        }
        if groups.capacity < self.b {
            return Err(format!("qwen3: head groups for {} sequences under a batch of {}", groups.capacity, self.b));
        }
        let head = self.head_ce.as_mut().ok_or("qwen3: this build has no chunked LM head to group")?;
        head.set_head_groups(&self.gpu, groups)?;
        if !self.decode_only {
            self.fwd_steps = self.forward_steps(self.b, self.t);
            self.run_tapes.get_mut().clear();
            if !self.bwd_steps.steps.is_empty() {
                self.bwd_steps = self.build_backward_steps();
            }
        }
        Ok(())
    }

    /// Multiply the head's logits by `scale` before the softmax of the loss,
    /// its gradient and [`Self::batch_token_logprobs`] (see
    /// `model::training::TokenObjectives::set_logit_scale`). The first scale
    /// other than 1 rebuilds the forward and backward graphs once to add the
    /// scaling step; later values are written to the device scalar.
    pub fn set_logit_scale(&mut self, scale: f32) {
        assert!(scale.is_finite() && scale > 0.0, "the logit scale must be finite and positive, got {scale}");
        if self.logit_scale.is_none() {
            if scale == 1.0 {
                return;
            }
            self.logit_scale = Some(model::logitscale::LogitScale::new(&self.gpu));
            let scale_buf = self.logit_scale.as_ref().map(|l| l.buffer().clone());
            if let Some(head) = self.head_ce.as_mut() {
                head.set_scale_buffer(scale_buf);
            }
            if !self.decode_only {
                self.fwd_steps = self.forward_steps(self.b, self.t);
            self.run_tapes.get_mut().clear();
                if !self.bwd_steps.steps.is_empty() {
                    self.bwd_steps = self.build_backward_steps();
                }
            }
        }
        self.logit_scale.as_ref().expect("created above").set(&self.gpu, scale);
    }

    /// Write the per-position CE gradient weights (`[b·t]`) of the batch [`Self::set_batch`] last set, for the next
    /// `backward`. A trimmed batch keeps each row's first [`Self::run_len`] weights, laid out row after row as its
    /// tokens and targets are. Panics if [`Self::enable_weighted_loss`] was never called - the same "opt in before
    /// use" contract as the M-RoPE/VLM splice setters above.
    pub fn write_weights(&self, weights: &[f32]) {
        let w = self.weighted_ce.as_ref().expect("Qwen::write_weights: call enable_weighted_loss() first");
        let (t, run) = (self.t as usize, self.run_len() as usize);
        assert_eq!(weights.len(), self.b as usize * t, "Qwen::write_weights: one weight per position of the {} rows of {t}", self.b);
        if run == t {
            w.write(&self.gpu, weights);
        } else {
            w.write_prefix(&self.gpu, &weights.chunks(t).flat_map(|row| row[..run].iter().copied()).collect::<Vec<f32>>());
        }
    }

    /// Write the per-token M-RoPE cos/sin tables (`[b·t, head_dim/2]` row-major)
    /// for the next forward.
    pub fn write_mrope_tables(&self, cos: &[f32], sin: &[f32]) {
        self.gpu.write(&self.mrope_cos, bytemuck::cast_slice(cos));
        self.gpu.write(&self.mrope_sin, bytemuck::cast_slice(sin));
    }

    // ---- DeepStack seam (Qwen3-VL) ----

    /// Enable DeepStack: `n_levels` merged vision-feature buffers (each `[n_rows,
    /// d_model]`) added into the image rows `[row0, row0+n_rows)` right after
    /// decoder layers `0..n_levels`. Allocates the level buffers and rebuilds the
    /// forward graph. The add is linear, so the decoder's parameter backward is
    /// unchanged (no backward step is emitted); a full-tower finetune would gather
    /// the residual grad at the image rows for the DeepStack merger grads.
    pub fn enable_deepstack(&mut self, row0: u32, n_rows: u32, n_levels: u32) {
        self.enable_deepstack_runs(&[(row0, n_rows)], n_levels);
    }

    /// [`Self::enable_deepstack`] for a prompt with several vision runs: each
    /// `(row0, n_rows)` run receives its own rows of every level, and
    /// [`Self::write_deepstack`] takes the runs' rows concatenated in this
    /// order. The runs must not overlap. KV-cache decode
    /// ([`Self::decode_steps`]) indexes the concatenated rows directly.
    pub fn enable_deepstack_runs(&mut self, runs: &[(u32, u32)], n_levels: u32) {
        let n_rows: u32 = runs.iter().map(|&(_, n)| n).sum();
        let d = self.cfg.residual_width() as u64;
        self.deepstack_bufs = (0..n_levels).map(|_| runs.iter().map(|&(_, n)| self.gpu.storage(n as u64 * d)).collect()).collect();
        self.deepstack_runs = runs.to_vec();
        self.deepstack.set(Some((n_rows, n_levels)));
        // See `enable_mm_splice`'s comment: skip the batched-graph rebuild for
        // a decode-only build - `decode_steps` reads `self.deepstack` directly.
        if !self.decode_only {
            self.fwd_steps = self.forward_steps(self.b, self.t);
            self.run_tapes.get_mut().clear();
        }
    }

    /// Write DeepStack level `level`'s merged features `[rows, d_model]` for the
    /// next forward, filling the runs in order. The runs' row counts are a
    /// capacity: a resident sized once for its largest request writes a
    /// smaller request's rows as a prefix, and the rows past them are never
    /// read (decode indexes only the request's own rows).
    pub fn write_deepstack(&self, level: usize, data: &[f32]) {
        let d = self.cfg.residual_width() as usize;
        let capacity: usize = self.deepstack_runs.iter().map(|&(_, n)| n as usize * d).sum();
        assert!(
            data.len().is_multiple_of(d) && data.len() <= capacity,
            "write_deepstack: level {level} got {} values, expected whole rows of {d} within the runs' capacity of {capacity}",
            data.len()
        );
        let mut rest = data;
        for (&(_, n), buf) in self.deepstack_runs.iter().zip(&self.deepstack_bufs[level]) {
            if rest.is_empty() {
                break;
            }
            let (run, tail) = rest.split_at(rest.len().min(n as usize * d));
            self.gpu.write(buf, bytemuck::cast_slice(run));
            rest = tail;
        }
    }
    /// Run the backward graph. The head stage refreshes the CE-grad uniform first
    /// (it drives `ce_grad_stats`); other stages consume `dres[end]` written by
    /// [`Self::write_out_dres`].
    pub fn run_backward(&self) {
        assert!(!self.decode_only, "Qwen::run_backward: batched backward called on a decode-only-built model (no backward buffers were allocated)");
        self.assert_trainable_state("run_backward");
        if self.shard.head {
            self.write_inv_count();
        }
        self.bwd_steps.submit(&self.gpu);
    }
    /// Read this stage's INPUT-side residual grad `dres[start]` (for the previous stage).
    pub fn read_in_dres(&self) -> Vec<f32> {
        self.gpu.read(&self.dres[self.shard.start], self.res_numel())
    }
    /// Write this stage's OUTPUT-side residual grad `dres[end]` (from the next stage).
    pub fn write_out_dres(&self, data: &[f32]) {
        self.gpu.write(&self.dres[self.shard.end], bytemuck::cast_slice(data));
    }
    /// Overwrite gradient buffer `name` (used to write back a summed tied grad).
    pub fn write_grad(&self, name: &str, data: &[f32]) {
        self.gpu.write(self.g(name), bytemuck::cast_slice(data));
    }

    /// The maximum sequence length this instance was sized for (the `t` it was
    /// built/loaded with) - generation must keep its context within this.
    pub fn ctx_len(&self) -> usize {
        self.t as usize
    }

    /// Logits for every position of a single sequence (B must be 1, t>=len).
    /// Teacher-forced scores of one sequence, reduced on the device: for each position `i`, the negative
    /// log-probability of `targets[i]` (`0.0` where it is `IGNORE`) and the token the model would pick there itself.
    /// Two numbers a position reach the host, never the `[len, vocab]` logits [`Self::logits_all`] reads back (10 GB
    /// for a 16K-token row of a 152K vocabulary). B must be 1 and `tokens.len() <= t`.
    pub fn score_positions(&self, tokens: &[u32], targets: &[u32]) -> (Vec<f32>, Vec<u32>) {
        let t_use = tokens.len() as u32;
        assert!(t_use <= self.t && self.b == 1 && targets.len() == tokens.len(), "qwen: score_positions takes one sequence of at most {} tokens with a target per token", self.t);
        let head = self.head_ce();
        let (ids, scratch) = self.argmax_out.get_or_init(|| (self.gpu.storage(u64::from(self.b * self.t)), head.argmax_scratch(&self.gpu)));
        self.set_batch(tokens, targets);
        let mut tape = self.body_tape(1, t_use);
        head.forward_steps_with(&self.ops, &mut tape.steps, &self.xn_final, t_use, &self.targets, &self.ce_buf, Some(model::head_ce::ArgmaxOut { ids, scratch }), None, 1.0);
        tape.submit(&self.gpu);
        let nll = self.gpu.read(&self.ce_buf, t_use as usize);
        let picked = self.gpu.read(ids, t_use as usize).into_iter().map(|id| id as u32).collect();
        (nll, picked)
    }

    pub fn logits_all(&self, tokens: &[u32]) -> Vec<f32> {
        let t_use = tokens.len() as u32;
        assert!(t_use <= self.t && self.b == 1, "qwen decoder sized too small");
        let ignore = vec![IGNORE; t_use as usize];
        self.set_batch(tokens, &ignore);
        self.body_tape(1, t_use).submit(&self.gpu);
        let v = self.cfg.vocab as usize;
        let mut out = Vec::with_capacity(t_use as usize * v);
        let head = self.head_ce();
        for (r0, rows) in head.chunks(t_use) {
            let mut steps = Vec::new();
            head.logits_steps(&self.ops, &mut steps, &self.xn_final, r0, rows, 1.0);
            self.gpu.submit(&[], &steps);
            out.extend(self.gpu.read(head.logits(), rows as usize * v));
        }
        out
    }

    /// Hidden state (residual stream) at a given depth for a single sequence,
    /// row-major `[len·d_model]`. `layer` indexes the residual buffer: `res[0]`
    /// is the token embedding, `res[l]` (1..=n_layers) is the output of block
    /// `l-1` (pre-final-norm). This is what diffusion text encoders consume -
    /// Z-Image/FLUX.2 use the **penultimate** hidden state (transformers
    /// `hidden_states[-2]`), which is `res[n_layers-1]` (see [`Self::encode`]).
    ///
    /// Runs the full forward with `IGNORE` targets (as [`Self::logits_all`]
    /// does, so the masked CE is a safe no-op); the lm_head is computed but its
    /// result is unused. B must be 1 and `t >= len`.
    ///
    /// On a [`Self::new_shard_dt_decode`]-built (`decode_only`) model there is
    /// no batched forward to run at all (activations are sized for a single
    /// token, and `forward_steps` refuses outright) - see
    /// [`Self::encode_hidden_via_steps`] for the incremental-decode path this
    /// takes instead. Same external contract either way: row-major
    /// `[len·d_model]` at `layer`, no observable difference to the caller.
    pub fn encode_hidden(&self, tokens: &[u32], layer: usize) -> Vec<f32> {
        let t_use = tokens.len() as u32;
        assert!(t_use <= self.t && self.b == 1, "qwen decoder sized too small");
        assert!(layer <= self.cfg.n_layers as usize, "layer {layer} > n_layers");
        assert!(self.res_saved.is_none(), "qwen: a build with quantized boundary residuals keeps no per-layer hidden state to read");
        if self.decode_only {
            return self.encode_hidden_via_steps(tokens, &[layer]).swap_remove(0);
        }
        let ignore = vec![IGNORE; t_use as usize];
        self.set_batch(tokens, &ignore);
        self.body_tape(1, t_use).submit(&self.gpu);
        self.gpu.read(&self.res[layer], (t_use * self.cfg.residual_width()) as usize)
    }

    /// [`Self::encode_hidden`]/[`Self::encode_hiddens`]'s path for a
    /// `decode_only`-built model: walk `tokens` one position at a time
    /// through the incremental KV-cache decode ([`Self::decode_submit`], the
    /// same per-step dispatch [`Self::step`]/[`Self::prefill`] use) instead of
    /// one batched `forward_steps` call, reading back `res[layer]` after each
    /// step before the next overwrites it. Linear in `t` with no
    /// quadratic-attention or logits scratch, exactly the point of building
    /// a text encoder `decode_only` in the first place (a frozen, one-shot
    /// feature extractor over a whole prompt has no use for `forward_steps`'s
    /// batched/training shape).
    ///
    /// Resets the KV cache first, so this is stateless from the caller's
    /// perspective like the batched path is - a caller layering image rows on
    /// top (`encode_hidden_with_image`'s vision splice) still writes those
    /// via `write_img_embeds`/`write_mrope_tables` BEFORE calling this, same
    /// as the batched path's contract.
    fn encode_hidden_via_steps(&self, tokens: &[u32], layers: &[usize]) -> Vec<Vec<f32>> {
        self.reset_cache();
        let d = self.cfg.residual_width() as usize;
        let mut out: Vec<Vec<f32>> = layers.iter().map(|_| Vec::with_capacity(tokens.len() * d)).collect();
        for &tok in tokens {
            let pos = self.dec_pos.get();
            self.decode_submit(Some(tok), pos, None, None);
            self.dec_pos.set(pos + 1);
            for (li, &layer) in layers.iter().enumerate() {
                out[li].extend(self.gpu.read(&self.res[layer], d));
            }
        }
        out
    }

    /// The **penultimate** hidden state (`res[n_layers-1]`, un-normed) - the
    /// caption features Z-Image and FLUX.2 feed to the DiT (diffusers
    /// `text_encoder(...).hidden_states[-2]`). Returns row-major `[len·d_model]`.
    pub fn encode(&self, tokens: &[u32]) -> Vec<f32> {
        self.encode_hidden(tokens, self.cfg.n_layers as usize - 1)
    }

    /// [`Self::encode_hiddens`] over a **right-padded** sequence, reproducing
    /// the HF `attention_mask` semantics: tokens `content_len..` are pad
    /// queries with real outputs (they rope at their own positions and attend
    /// the content), but are **excluded as keys** for every query. Without
    /// this, pad-row features diverge wildly from the reference (the FLUX.2
    /// text encoder feeds all 512 rows - pads included - to the DiT unmasked,
    /// so parity requires the masked values).
    pub fn encode_hiddens_padded(
        &self,
        tokens: &[u32],
        content_len: usize,
        layers: &[usize],
    ) -> Vec<Vec<f32>> {
        self.arm_pad_kmask(tokens, content_len);
        let out = self.encode_hiddens(tokens, layers);
        self.disarm_kmask();
        out
    }

    /// [`Self::encode`] over a **right-padded** sequence - the penultimate
    /// hidden with the same HF-`attention_mask` semantics as
    /// [`Self::encode_hiddens_padded`] (pads excluded as keys). What a
    /// fixed-`cap_len` caption encoder (Z-Image's resident pipeline) needs
    /// for a short prompt to be sound.
    pub fn encode_padded(&self, tokens: &[u32], content_len: usize) -> Vec<f32> {
        self.arm_pad_kmask(tokens, content_len);
        let out = self.encode(tokens);
        self.disarm_kmask();
        out
    }

    /// Arm the per-key pad mask (`tokens[content_len..]` excluded as keys)
    /// for the next forward(s) - public so a SPLIT encoder (two `Qwen`
    /// shards run back to back, e.g. `s3dit::pipeline::Encoder::Split`) can
    /// arm both halves around its manual `run_forward` sequence. Pair with
    /// [`Self::disarm_kmask`].
    pub fn arm_pad_kmask(&self, tokens: &[u32], content_len: usize) {
        assert!(content_len <= tokens.len());
        let mut mask = vec![0.0f32; self.t as usize];
        for m in mask[content_len..tokens.len()].iter_mut() {
            *m = -3.4e38;
        }
        self.gpu.write(&self.kmask, bytemuck::cast_slice(&mask));
        self.kmask_on.set(true);
    }

    /// Disarm the pad mask - see [`Self::arm_pad_kmask`].
    pub fn disarm_kmask(&self) {
        self.kmask_on.set(false);
    }

    /// Several hidden-state taps from **one** forward, each row-major
    /// `[len·d_model]` in the order requested. FLUX.2 Klein concatenates
    /// `hidden_states[9|18|27]` per token - with [`Self::encode_hidden`] that
    /// would be three full forwards; every `res[l]` buffer is live after a
    /// single pass, so this reads them all.
    pub fn encode_hiddens(&self, tokens: &[u32], layers: &[usize]) -> Vec<Vec<f32>> {
        let t_use = tokens.len() as u32;
        assert!(t_use <= self.t && self.b == 1, "qwen decoder sized too small");
        for &l in layers {
            assert!(l <= self.cfg.n_layers as usize, "layer {l} > n_layers");
        }
        if self.decode_only {
            return self.encode_hidden_via_steps(tokens, layers);
        }
        let ignore = vec![IGNORE; t_use as usize];
        self.set_batch(tokens, &ignore);
        assert!(self.res_saved.is_none(), "qwen: a build with quantized boundary residuals keeps no per-layer hidden state to read");
        let tape = self.body_tape(1, t_use);
        gpu_core::profile::program_table(&self.gpu, "qwen3 encode", &tape.steps);
        tape.submit(&self.gpu);
        layers
            .iter()
            .map(|&l| self.gpu.read(&self.res[l], (t_use * self.cfg.residual_width()) as usize))
            .collect()
    }

    /// One stage of an encode split across layer shards: run this shard's
    /// layers over the prompt `tokens` and return the stream leaving them,
    /// `[tokens.len(), d_model]` - the next stage's `incoming`, or the hidden
    /// state after `shard.end` layers from the last stage. The embed stage
    /// gathers `tokens` itself and takes no `incoming`; every later stage
    /// takes the previous stage's output. Only the prompt's own rows run and
    /// cross the cut, exactly as [`Self::encode_hiddens`] runs them.
    pub fn encode_stage(&self, tokens: &[u32], incoming: Option<&[f32]>) -> Vec<f32> {
        let t_use = tokens.len() as u32;
        assert!(t_use <= self.t && self.b == 1, "qwen encode stage sized too small");
        assert_eq!(self.shard.embed, incoming.is_none(), "qwen encode stage: the embed stage gathers tokens, every other stage takes the previous stage's stream");
        assert!(!self.decode_only && self.res_saved.is_none(), "qwen encode stage: needs a batched build with fp32 boundaries");
        let rows = (t_use * self.cfg.residual_width()) as usize;
        match incoming {
            None => self.set_batch(tokens, &vec![IGNORE; t_use as usize]),
            Some(stream) => {
                assert_eq!(stream.len(), rows, "qwen encode stage: incoming stream is not [tokens, d_model]");
                self.gpu.write(&self.res[self.shard.start], bytemuck::cast_slice(stream));
            }
        }
        self.body_tape(1, t_use).submit(&self.gpu);
        self.gpu.read(&self.res[self.shard.end], rows)
    }

    // ---- incremental KV-cache decode (the O(T)/token twin of the O(T²) forward) ----

    /// The decode KV cache, allocated on first use by a training build.
    fn kv_cache(&self) -> &KvCache {
        self.kv.get_or_init(|| KvCache::new(&self.gpu, self.cfg.n_layers, self.t as u64 * self.cfg.kv_dim() as u64))
    }

    /// Reset the incremental KV cache to an empty sequence (the next [`Self::step`]
    /// decodes absolute position 0).
    pub fn reset_cache(&self) {
        self.dec_pos.set(0);
    }

    /// The absolute position the next [`Self::step`] will decode (the cache fill level).
    pub fn cache_pos(&self) -> u32 {
        self.dec_pos.get()
    }

    /// **Incremental KV-cache decode** of a single new token id at the current cache
    /// position, returning the final-norm hidden state (`[d_model]`) for that token.
    /// This is the `O(T)`-per-token twin of the `O(T²)` full recompute
    /// ([`Self::logits_all`] / [`Self::encode_hidden`]): the same Qwen3 block math,
    /// but the new token's K/V are projected, QK-normed, RoPE'd at the absolute
    /// position, appended to the persistent per-layer cache, and attended by a
    /// single query over positions `0..=pos`. Expressed entirely in the WGSL op set,
    /// so it runs on whatever backend `Gpu` selected (GPU or the wgsl-cpu JIT).
    ///
    /// The token is embedded through the `tok.weight` table; apply the head
    /// ([`QwenConfig::head_weight`]: `tok.weight` when tied, `lm_head.weight` when
    /// not) to the returned hidden to get logits, `logits[v] = head[v]·hidden`.
    pub fn step(&self, token_id: u32) -> Vec<f32> {
        let pos = self.dec_pos.get();
        let hidden = self.decode_at(Some(token_id), pos, None, None);
        self.dec_pos.set(pos + 1);
        hidden
    }

    /// [`Self::step`], with the q/k rotation from a caller-supplied M-RoPE
    /// table instead of the analytic `rope_at` position -- the decode-path
    /// twin of [`Self::enable_mrope`]/[`Self::write_mrope_tables`], for a
    /// multimodal front-end generating past a spliced prompt (`qwenvl`'s own
    /// `mrope::mrope_tables`, called with a single-element `positions` slice
    /// for this token's real 3-axis position). `cos`/`sin` are `[head_dim/2]`
    /// -- one row, this token only; `qwen3::Qwen` stays agnostic to how the
    /// 3-axis position was derived (that is `qwenvl`'s job, avoiding a
    /// `qwen -> qwenvl` dependency cycle, since `qwenvl` already depends on
    /// `qwen`).
    pub fn step_mrope(&self, token_id: u32, cos: &[f32], sin: &[f32]) -> Vec<f32> {
        self.prefill_mrope(PrefillInput::Token(token_id), cos, sin, None);
        self.gpu.read(&self.xn_final, self.cfg.residual_width() as usize)
    }

    /// One M-RoPE decode step that leaves its result ON THE DEVICE: the KV
    /// cache is filled and `xn_final` holds the step's final-norm hidden
    /// state, but nothing is read back and the cache position is advanced.
    ///
    /// [`Self::step_mrope`] and [`Self::step_embed_mrope`] are this plus the
    /// `[d_model]` readback they promise, so there is one implementation of
    /// the step and the readback is what differs. A caller that only wants the
    /// cache filled (a multimodal PREFILL, where the prompt is mostly image
    /// rows) or that applies the head on the device ([`Self::decode_logits`])
    /// never looks at that vector, and paying a submit+fence+map round trip
    /// per prompt token to produce it is pure waste - this is the per-row
    /// entry point with the M-RoPE table and DeepStack row
    /// [`Self::prefill`] cannot carry.
    ///
    /// `deepstack_row`: see [`Self::decode_steps`].
    pub fn prefill_mrope(&self, input: PrefillInput<'_>, cos: &[f32], sin: &[f32], deepstack_row: Option<u32>) {
        let pos = self.dec_pos.get();
        let token = match input {
            PrefillInput::Token(t) => Some(t),
            PrefillInput::Embed(e) => {
                assert_eq!(e.len(), self.cfg.d_model as usize, "prefill_mrope wants one d_model row");
                // The embedding lands where EMBED would have written it.
                self.gpu.write(&self.res[0], bytemuck::cast_slice(e));
                None
            }
        };
        self.write_decode_mrope_table(cos, sin);
        self.decode_submit(token, pos, Some((&self.decode_mrope_cos, &self.decode_mrope_sin)), deepstack_row);
        self.dec_pos.set(pos + 1);
    }

    /// Write this step's 1-row M-RoPE table -- see [`Self::step_mrope`]'s doc.
    fn write_decode_mrope_table(&self, cos: &[f32], sin: &[f32]) {
        let half = (self.cfg.head_dim / 2) as usize;
        assert_eq!(cos.len(), half, "decode M-RoPE cos table must be [head_dim/2]");
        assert_eq!(sin.len(), half, "decode M-RoPE sin table must be [head_dim/2]");
        self.gpu.write(&self.decode_mrope_cos, bytemuck::cast_slice(cos));
        self.gpu.write(&self.decode_mrope_sin, bytemuck::cast_slice(sin));
    }

    /// Prefill many positions with ONE readback: tokens and raw-embedding rows
    /// interleave freely, every position's K/V lands in the cache, and only
    /// the LAST hidden state is read back - and left in `xn_final` row 0,
    /// where [`Self::decode_logits`] and the next [`Self::step`] expect it.
    ///
    /// The prompt runs through the batched layer forward
    /// ([`Attend::Cache`]) in chunks of up to [`Self::prefill_chunk_rows`]
    /// rows, ending at every token/embedding boundary: one submission per
    /// chunk instead of one decode step per position. It is the
    /// [`Self::step`]/[`Self::step_embed`] walk over the same inputs up to
    /// fp32 summation order.
    pub fn prefill(&self, inputs: &[PrefillInput<'_>]) -> Vec<f32> {
        assert!(!inputs.is_empty(), "prefill of nothing");
        assert!(self.shard.is_whole(self.cfg.n_layers as usize), "KV-cache prefill requires a whole (single-device) model");
        let c = &self.cfg;
        let (d, g) = (c.d_model, &self.gpu);
        let mut done = 0usize;
        while done < inputs.len() {
            let start = self.dec_pos.get();
            let left = inputs.len() - done;
            assert!(start as usize + left <= self.t as usize, "prefill of {left} positions from {start} exceeds ctx_len {}", self.t);
            let embeds = matches!(inputs[done], PrefillInput::Embed(_));
            let run = inputs[done..].iter().take(self.prefill_chunk_rows(start) as usize).take_while(|i| matches!(i, PrefillInput::Embed(_)) == embeds).count();
            let rows = run as u32;
            let mut s: Vec<Step> = Vec::new();
            if embeds {
                let mut flat = Vec::with_capacity(run * d as usize);
                for input in &inputs[done..done + run] {
                    if let PrefillInput::Embed(e) = input {
                        assert_eq!(e.len(), d as usize, "prefill wants d_model rows");
                        flat.extend_from_slice(e);
                    }
                }
                // The rows land where EMBED would have written them.
                g.write_f32(&self.res[0], &flat);
            } else {
                let ids: Vec<u32> = inputs[done..done + run].iter().filter_map(|i| if let PrefillInput::Token(t) = i { Some(*t) } else { None }).collect();
                // An id past the embedding table would make EMBED's gather read
                // out of bounds - silently wrong on a GPU, a segfault on the
                // CPU JIT (see `decode_steps`).
                if let Some(bad) = ids.iter().find(|&&t| t >= c.vocab) {
                    panic!("prefill token id {bad} exceeds vocab {} (checkpoint/tokenizer mismatch?)", c.vocab);
                }
                g.write(&self.tokens, &ids);
                s.extend(self.embed_tiled(g, &self.res[0], rows));
            }
            g.write(&self.chunk_seq_lens, &(start + 1..=start + rows).collect::<Vec<u32>>());
            for l in 0..c.n_layers as usize {
                self.layer_fwd_steps(&mut s, l, 1, rows, false, Attend::Cache { start });
            }
            done += run;
            self.dec_pos.set(start + rows);
            if done == inputs.len() {
                // Only the last row's final norm is wanted: copy that row of
                // the residual stream out (`proj` is free once the layers are
                // done) and normalise it alone into `xn_final` row 0.
                // A HiRes stream's row is the outer width: it goes through the write scratch, free here too.
                let (last, wd) = (&self.res[c.n_layers as usize], c.residual_width());
                let row = self.hires.as_ref().map_or(&self.proj, |h| &h.wout);
                s.push(g.step(COPY_COLS, &[last, row], &[1, wd, wd, (rows - 1) * wd, wd, 0], wd));
                s.push(self.rms_step(row, self.w("norm.weight"), &self.xn_final, wd, 1));
            }
            g.submit(&[], &s);
        }
        g.read(&self.xn_final, c.residual_width() as usize)
    }

    /// Rows the next prefill chunk at absolute position `start` may hold: the
    /// activation rows, the context left, and - when the chunk attends
    /// through the materialised triad (the CPU JIT, a head_dim with no fused
    /// kernel) - as many as keep its `[rows, n_heads, start + rows]` score
    /// slab inside `scores`. Never fewer than one, a decode step's extent.
    fn prefill_chunk_rows(&self, start: u32) -> u32 {
        let most = self.rows.min(self.t - start);
        if block::gqa_chunk_fused(&self.gpu, &Self::chunk_ids(), self.cfg.head_dim).is_some() {
            return most;
        }
        let fits = |r: u32| r as u64 * self.cfg.n_heads as u64 * (start + r) as u64 <= self.score_elems;
        let (mut lo, mut hi) = (1u32, most);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    }

    /// [`Self::step`] from a RAW embedding instead of a token id - the seam a
    /// vision-language front-end feeds image embeddings through: prefill walks
    /// text tokens via `step` and image rows via `step_embed`, and the KV cache
    /// never knows the difference. No residual splice needed on this path.
    pub fn step_embed(&self, embed: &[f32]) -> Vec<f32> {
        assert_eq!(embed.len(), self.cfg.d_model as usize, "step_embed wants one d_model row");
        let pos = self.dec_pos.get();
        // The embedding lands where EMBED would have written it (res[0] row 0).
        self.gpu.write(&self.res[0], bytemuck::cast_slice(embed));
        let hidden = self.decode_at(None, pos, None, None);
        self.dec_pos.set(pos + 1);
        hidden
    }

    /// The raw `tok.weight` embedding row for `token_id` - the SAME gather
    /// [`Self::step`]'s own `EMBED` dispatch uses internally, exposed
    /// standalone (no transformer layers run, the KV-cache position is NOT
    /// advanced) for a caller that needs a token's embedding for something
    /// OTHER than this model's own decode state (e.g. a downstream head
    /// that embeds one of THIS model's vocab ids without asking this
    /// instance to "see" that token itself). Writes into a fresh buffer,
    /// never `self.res[0]`/`self.tokens`' own decode-path role, so this has
    /// no effect on a subsequent [`Self::step`]/[`Self::step_embed`] call.
    pub fn embed_row(&self, token_id: u32) -> Vec<f32> {
        let d = self.cfg.residual_width();
        self.gpu.write(&self.tokens, &[token_id]);
        let out = self.gpu.storage(d as u64);
        self.gpu.submit(&[], &self.embed_tiled(&self.gpu, &out, 1));
        self.gpu.read(&out, d as usize)
    }

    /// [`Self::step_embed`] with M-RoPE -- see [`Self::step_mrope`]'s doc for
    /// the `cos`/`sin` convention. `deepstack_row`: see [`Self::decode_steps`]'s
    /// doc -- `Some(local_row)` when this embedding is image row `local_row`
    /// on a DeepStack-enabled checkpoint, `None` otherwise (every caller
    /// before this parameter existed, unchanged).
    pub fn step_embed_mrope(&self, embed: &[f32], cos: &[f32], sin: &[f32], deepstack_row: Option<u32>) -> Vec<f32> {
        self.prefill_mrope(PrefillInput::Embed(embed), cos, sin, deepstack_row);
        self.gpu.read(&self.xn_final, self.cfg.residual_width() as usize)
    }

    /// Record + run the incremental decode tape for one token at absolute `pos`.
    /// Mirrors [`Self::forward_steps`] at `n = 1` (row 0 of the sized scratch),
    /// swapping the batched GQA core for the decode kernels + persistent KV cache.
    /// `mrope`: `Some((cos, sin))` (a 1-row `[1, head_dim/2]` table, e.g. from
    /// [`Self::write_decode_mrope_table`]) switches q/k to the table-driven
    /// `rope2d` path for this step only; `None` keeps the analytic `rope_at`
    /// path every existing caller already uses.
    fn decode_at(&self, token_id: Option<u32>, pos: u32, mrope: Option<(&DeviceBuffer, &DeviceBuffer)>, deepstack_row: Option<u32>) -> Vec<f32> {
        self.decode_submit(token_id, pos, mrope, deepstack_row);
        self.gpu.read(&self.xn_final, self.cfg.residual_width() as usize)
    }

    /// Record + submit one incremental decode step WITHOUT reading back.
    fn decode_submit(&self, token_id: Option<u32>, pos: u32, mrope: Option<(&DeviceBuffer, &DeviceBuffer)>, deepstack_row: Option<u32>) {
        // The plain step (no M-RoPE table, no DeepStack row, analytic RoPE) is
        // the one a generation loop repeats: record it once and replay it, so
        // the CUDA backend sees the same submission every token and can run
        // it as a graph instead of launching a thousand kernels one by one.
        if mrope.is_none() && deepstack_row.is_none() && self.rope_table.is_none() && self.shard.is_whole(self.cfg.n_layers as usize) {
            self.decode_replay(token_id, pos);
            return;
        }
        let s = self.decode_steps(token_id, pos, mrope, deepstack_row);
        self.gpu.submit(&[], &s);
    }

    /// [`Self::decode_submit`] for the plain step, from the recorded tape.
    fn decode_replay(&self, token_id: Option<u32>, pos: u32) {
        assert!(pos < self.t, "decode pos {pos} exceeds ctx_len {}", self.t);
        let slot = usize::from(token_id.is_some());
        if self.decode_tape.borrow()[slot].is_none() {
            let g = &self.gpu;
            let pos_bufs = DecodePosBufs {
                rope_q: g.uniform_dynamic(7),
                rope_k: g.uniform_dynamic(7),
                append: g.uniform_dynamic(2),
                scores: g.uniform_dynamic(7),
                softmax: g.uniform_dynamic(3),
                apply: g.uniform_dynamic(6),
            };
            let steps = self.decode_steps_at(token_id.map(|_| 0), DecodePos::Dynamic(&pos_bufs), None, None);
            self.decode_tape.borrow_mut()[slot] = Some(DecodeTape { steps, pos: pos_bufs });
        }
        if let Some(token) = token_id {
            assert!((token as usize) < self.cfg.vocab as usize, "decode token id {token} exceeds vocab {} (checkpoint/tokenizer mismatch?)", self.cfg.vocab);
            self.gpu.write(&self.tokens, &[token]);
        }
        let tape = self.decode_tape.borrow();
        let tape = tape[slot].as_ref().expect("recorded above");
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.n_heads, c.n_kv_heads, c.head_dim);
        let (hq, hkv) = (c.q_dim(), c.kv_dim());
        let (group, t, cap) = (nh / nkv, pos + 1, self.t);
        let scale = f(1.0 / (hd as f32).sqrt());
        let theta = f(c.rope_theta);
        let g = &self.gpu;
        g.write(&tape.pos.rope_q, &[1, nh, hd, hq, 0, pos, theta]);
        g.write(&tape.pos.rope_k, &[1, nkv, hd, hkv, 0, pos, theta]);
        g.write(&tape.pos.append, &[hkv, pos]);
        g.write(&tape.pos.scores, &[nh, group, hd, t, cap, hkv, scale]);
        g.write(&tape.pos.softmax, &[nh, t, cap]);
        g.write(&tape.pos.apply, &[nh, group, hd, t, cap, hkv]);
        g.submit(&[], &tape.steps);
    }

    /// The dispatches of one incremental decode step, in submit order, WITHOUT
    /// submitting them.
    ///
    /// Split out of [`Self::decode_submit`] purely so the profiler can time the
    /// decode tape per kernel kind - `gpu_core::profile` needs a step list, and
    /// the decode tape is rebuilt per token rather than recorded once like
    /// `fwd_steps`, so there was nothing to hand it. Behaviour is unchanged:
    /// `decode_submit` records exactly this and submits it.
    ///
    /// `mrope`: see [`Self::decode_at`]'s doc. `None` reproduces this
    /// function's behaviour before M-RoPE decode support existed, bit-for-bit
    /// (the analytic `rope_at` dispatch is untouched in that branch).
    /// `deepstack_row`: `Some(local_row)` when this step decodes image row
    /// `local_row` (0-based within the spliced image) on a checkpoint with
    /// `enable_deepstack` on - applies that row's per-level residual add.
    /// `None` (every existing caller before this parameter existed, and
    /// every non-image-row step) is a no-op, bit-for-bit unchanged.
    pub fn decode_steps(&self, token_id: Option<u32>, pos: u32, mrope: Option<(&DeviceBuffer, &DeviceBuffer)>, deepstack_row: Option<u32>) -> Vec<Step> {
        self.decode_steps_at(token_id, DecodePos::At(pos), mrope, deepstack_row)
    }

    /// [`Self::decode_steps`] with the position baked in or read from
    /// uniforms. With [`DecodePos::Dynamic`] the token id is only a marker for
    /// "include the embedding step": the id itself is written per token.
    fn decode_steps_at(&self, token_id: Option<u32>, position: DecodePos<'_>, mrope: Option<(&DeviceBuffer, &DeviceBuffer)>, deepstack_row: Option<u32>) -> Vec<Step> {
        assert!(
            self.shard.is_whole(self.cfg.n_layers as usize),
            "KV-cache decode requires a whole (single-device) model"
        );
        let pos = match position {
            DecodePos::At(pos) => pos,
            DecodePos::Dynamic(_) => 0,
        };
        assert!(pos < self.t, "decode pos {pos} exceeds ctx_len {}", self.t);
        // A token id the tokenizer produced but this checkpoint's embedding
        // table doesn't cover (a checkpoint/tokenizer vocab mismatch) used to
        // reach EMBED's `emb[tokens[t] * d_model + c]` gather unchecked and
        // read arbitrarily far out of bounds of the embedding buffer - on the
        // CPU JIT (raw pointer arithmetic, no bounds checks: see wgsl-cpu's
        // "we synthesise our own bounds via the kernel's early-return mask"
        // doc comment, which only covers `idx`, never a value READ from a
        // buffer) this reliably segfaults; on GPU the same OOB read is just
        // silently wrong. Fail loudly here instead, at the one point every
        // decode caller (`step`, `step_embed`'s sibling, `prefill`) funnels
        // through.
        if let Some(tid) = token_id {
            assert!(
                (tid as usize) < self.cfg.vocab as usize,
                "decode token id {tid} exceeds vocab {} (checkpoint/tokenizer mismatch?)",
                self.cfg.vocab
            );
        }

        let c = &self.cfg;
        let d = c.d_model;
        let ff = c.d_ff;
        let hd = c.head_dim;
        let hq = c.q_dim();
        let hkv = c.kv_dim();
        let nh = c.n_heads;
        let nkv = c.n_kv_heads;
        let cap = self.t; // scores/probs row stride (== max cached length)
        let ids = Self::ids();
        let decode_ids = Self::decode_ids();
        let kv = self.kv_cache();
        let g = &self.gpu;
        let w = |name: &str| self.ps.w(name);
        // KV decode is m=1 by construction - the decode regime. Use the
        // workgroup-cooperative kernels (A1/A2: rmsnorm_rows, matmul_gemv)
        // wherever the device executes workgroup reductions; the per-element
        // reference kernels run ONE thread per row here (measured: rmsnorm was
        // a large share of prefill GPU time across 13k single-thread calls). Same policy
        // the serving engine's selector applies, at the always-m=1 call site.
        let fast = g.caps().workgroup_reductions;
        let eps = self.cfg.rms_eps;
        let rms = |s: &mut Vec<Step>, x: &DeviceBuffer, wt: &DeviceBuffer, out: &DeviceBuffer, dim: u32, rows: u32| {
            if fast {
                s.push(g.dispatch(RMSNORM_ROWS, &[x, wt, out], &[dim, rows, gpu_core::f(eps)], gpu_core::Dispatch::Workgroups(rows)));
            } else {
                s.push(block::rmsnorm_fwd(g, &ids, x, wt, out, dim, rows, eps));
            }
        };
        // B7: the fp32-vs-int8 GEMV pick used to be a SECOND, independent
        // copy of the selection a (now-deleted) local `mm` closure made by
        // hand (a bare `fast ? <gemv kernel> : <naive kernel>` branch), with
        // a matching (now-deleted) local `mm8` closure hardcoding the
        // decode-regime int8 GEMV kernel unconditionally and NEVER going
        // through any selector at all - a real, structural divergence from
        // both the batched forward's own int8 path (which - pre-B7 - always
        // dispatched the TILED int8 kernel, even at small `n`) and from
        // `serve.rs`'s tuned selector. `self.ops_linear` (below) now drives
        // EVERY decode-path linear through the same `Ops::matmul` call the
        // batched forward uses, which resolves `select::candidates` for the
        // real `m=1` shape - `WorkgroupPerOutput`/GEMV whenever the device's
        // `workgroup_reductions` capability allows it (true on every real
        // GPU backend, false on the CPU JIT, exactly the `fast` split the
        // bespoke `mm` closure this replaces used to encode), never the
        // tiled kernel at this row count.

        // Embed the token id into res[0] row 0 via the tied table (non-tiled
        // gather); `None` = the caller already wrote a raw embedding there
        // (`step_embed`).
        let mut s: Vec<Step> = Vec::new();
        if let Some(token_id) = token_id {
            if matches!(position, DecodePos::At(_)) {
                g.write(&self.tokens, &[token_id]);
            }
            s.extend(self.embed_tiled(g, &self.res[0], 1));
        }

        // HiRes streams: each sublayer reads its input out of, and writes its output back into, the wider stream
        // (`hires_{read,write}_steps` at one row), as the batched forward does.
        let wd = c.residual_width();
        for l in 0..c.n_layers as usize {
            let lb = &self.layers[l];
            let p = |name: &str| format!("blocks.{l}.{name}");
            // --- attention: project, QK-norm, RoPE-at-pos, append, decode-attend ---
            let attn_in = match &self.hires {
                Some(h) => {
                    self.hires_read_steps(&mut s, l, 0, &self.res[l], 1);
                    &h.u[0]
                }
                None => &self.res[l],
            };
            rms(&mut s, attn_in, w(&p("ln1.weight")), &lb.xn1, d, 1);
            // Int8 (m=1): quantize the input row once per distinct input
            // (`Ops::act`), then every linear reading it. Each linear then
            // takes its LoRA correction, if an adapter is attached or this
            // is a LoRA build - the same `lora_fwd` the batched forward runs.
            let act1 = self.ops_act(&mut s, &lb.xn1, 1, d);
            self.ops_linear(&mut s, &act1, &p("attn.wq.weight"), &lb.q_pre);
            self.lora_fwd(&mut s, "wq", &lb.xn1, &p("attn.wq.weight"), &lb.q_pre, 1, d, hq, false);
            self.ops_linear(&mut s, &act1, &p("attn.wk.weight"), &lb.k_pre);
            self.lora_fwd(&mut s, "wk", &lb.xn1, &p("attn.wk.weight"), &lb.k_pre, 1, d, hkv, false);
            self.ops_linear(&mut s, &act1, &p("attn.wv.weight"), &lb.v);
            self.lora_fwd(&mut s, "wv", &lb.xn1, &p("attn.wv.weight"), &lb.v, 1, d, hkv, false);
            // Qwen2-style biased projections and Qwen3-style QK-norm, gated
            // exactly as the batched forward gates them.
            if c.attn_bias {
                s.push(g.step(BIAS_ADD, &[&lb.q_pre, w(&p("attn.wq.bias"))], &[1, hq], hq));
                s.push(g.step(BIAS_ADD, &[&lb.k_pre, w(&p("attn.wk.bias"))], &[1, hkv], hkv));
                s.push(g.step(BIAS_ADD, &[&lb.v, w(&p("attn.wv.bias"))], &[1, hkv], hkv));
            }
            // Optional per-head QK-RMSNorm (Qwen3); Qwen2 routes q_pre/k_pre.
            let (q_buf, k_buf): (&DeviceBuffer, &DeviceBuffer) = if c.qk_norm {
                rms(&mut s, &lb.q_pre, w(&p("attn.q_norm.weight")), &lb.q, hd, nh);
                rms(&mut s, &lb.k_pre, w(&p("attn.k_norm.weight")), &lb.k, hd, nkv);
                (&lb.q, &lb.k)
            } else {
                (&lb.q_pre, &lb.k_pre)
            };
            // M-RoPE decode: table-driven rope2d over a 1-row table this
            // step's caller already wrote (write_decode_mrope_table),
            // mirroring qwen3omnimoe::thinker::layer_decode_step's pattern -- a
            // 1-row table needs no separate "decode" kernel. `None` (every
            // existing caller) is bit-for-bit the prior ROPE_AT dispatch.
            match mrope {
                Some((cos, sin)) => {
                    s.push(block::rope2d_fwd(g, ROPE2D, q_buf, cos, sin, 1, nh, hd, hq));
                    s.push(block::rope2d_fwd(g, ROPE2D, k_buf, cos, sin, 1, nkv, hd, hkv));
                }
                None => match position {
                    DecodePos::At(pos) => self.rope_at_steps(&mut s, q_buf, k_buf, 1, pos),
                    DecodePos::Dynamic(u) => {
                        let half = hd / 2;
                        s.push(g.step_buf(ROPE_AT, &u.rope_q, &[q_buf], nh * half));
                        s.push(g.step_buf(ROPE_AT, &u.rope_k, &[k_buf], nkv * half));
                    }
                },
            }
            self.query_factor_step(&mut s, q_buf, 1);
            // Hoisted to model::block (see Self::decode_ids's doc) -- same
            // append+decode-attend dispatch this function always did, now
            // shared with qwen3omnimoe::thinker instead of duplicated.
            match position {
                DecodePos::At(pos) => s.extend(block::gqa_decode_step(g, &decode_ids, nh, nkv, hd, pos, cap, q_buf, k_buf, &lb.v, &kv.k[l], &kv.v[l], &self.scores, &lb.probs, &lb.ctx)),
                DecodePos::Dynamic(u) => {
                    s.push(g.step_buf(decode_ids.kv_append, &u.append, &[k_buf, &kv.k[l]], hkv));
                    s.push(g.step_buf(decode_ids.kv_append, &u.append, &[&lb.v, &kv.v[l]], hkv));
                    s.push(g.step_buf(decode_ids.attn_decode_scores, &u.scores, &[q_buf, &kv.k[l], &self.scores], nh * cap));
                    s.push(g.step_buf(decode_ids.decode_softmax, &u.softmax, &[&self.scores, &lb.probs], nh));
                    s.push(g.step_buf(decode_ids.attn_decode_apply, &u.apply, &[&lb.probs, &kv.v[l], &lb.ctx], nh * hd));
                }
            }
            let act_o = self.ops_act(&mut s, &lb.ctx, 1, hq);
            self.ops_linear(&mut s, &act_o, &p("attn.wo.weight"), &self.proj);
            self.lora_fwd(&mut s, "wo", &lb.ctx, &p("attn.wo.weight"), &self.proj, 1, hq, d, false);
            let mlp_in = match &self.hires {
                Some(h) => {
                    self.hires_write_steps(&mut s, l, 0, &self.proj, 1);
                    s.push(g.step(ADD2, &[&self.res[l], &h.wout, &lb.xmid], &[wd], wd));
                    self.hires_read_steps(&mut s, l, 1, &lb.xmid, 1);
                    &h.u[1]
                }
                None => {
                    s.push(g.step(ADD2, &[&self.res[l], &self.proj, &lb.xmid], &[d], d));
                    &lb.xmid
                }
            };
            // --- SwiGLU MLP ---
            rms(&mut s, mlp_in, w(&p("ln2.weight")), &lb.xn2, d, 1);
            let act2 = self.ops_act(&mut s, &lb.xn2, 1, d);
            self.ops_linear(&mut s, &act2, &p("mlp.gate.weight"), &lb.gate_pre);
            self.lora_fwd(&mut s, "gate", &lb.xn2, &p("mlp.gate.weight"), &lb.gate_pre, 1, d, ff, false);
            self.ops_linear(&mut s, &act2, &p("mlp.up.weight"), &lb.up);
            self.lora_fwd(&mut s, "up", &lb.xn2, &p("mlp.up.weight"), &lb.up, 1, d, ff, false);
            s.push(block::swiglu_fwd(g, &ids, &lb.gate_pre, &lb.up, &lb.h, ff));
            let act_h = self.ops_act(&mut s, &lb.h, 1, ff);
            self.ops_linear(&mut s, &act_h, &p("mlp.down.weight"), &self.mlp_out);
            self.lora_fwd(&mut s, "down", &lb.h, &p("mlp.down.weight"), &self.mlp_out, 1, ff, d, false);
            match &self.hires {
                Some(h) => {
                    self.hires_write_steps(&mut s, l, 1, &self.mlp_out, 1);
                    s.push(g.step(ADD2, &[&lb.xmid, &h.wout, &self.res[l + 1]], &[wd], wd));
                }
                None => s.push(g.step(ADD2, &[&lb.xmid, &self.mlp_out, &self.res[l + 1]], &[d], d)),
            }
            // DeepStack decode: this step's row IS one of the image rows
            // (`deepstack_row = Some(local_row)`, the row's 0-based offset
            // within the image) -- add level `l`'s merged vision feature for
            // THAT row into `res[l+1]`, for `l < n_levels`. Unlike
            // `forward_steps`' whole-range `SPLICE_ADD` (line ~1084, which
            // reads the WHOLE compact `deepstack_bufs[l]` from its own index 0
            // and writes it into the big sequence buffer at `row0*d`), decode
            // needs the OPPOSITE offset direction: `res[l+1]` here is already
            // a single `[d]`-sized row needing no offset, while
            // `deepstack_bufs[l]` (still the full `[n_rows,d]` compact block)
            // must be READ starting at `local_row * d` to pick out this step's
            // own row. `splice_add.wgsl`'s `base` param lands on the
            // DESTINATION only, so it can't express this; `splice_add_offset_src`
            // (a source-offset sibling, added for exactly this) can. This used
            // to be a `step_sliced` bind-group offset on the source buffer,
            // which is semantically right but requires the offset to be a
            // multiple of `min_storage_buffer_offset_alignment` (256B) --
            // `local_row * d` has no such guarantee, and that produced a real
            // wgpu validation failure on hardware enforcing the full 256B
            // limit. A uniform-parameter source offset has
            // no such constraint. `None` (every caller except
            // `step_embed_mrope` on an image row) is a pure no-op, bit-for-bit
            // unchanged from before this parameter existed.
            if let Some(local_row) = deepstack_row {
                if let Some((n_rows, nl)) = self.deepstack.get() {
                    if (l as u32) < nl {
                        assert!(
                            local_row < n_rows,
                            "decode_steps: deepstack_row {local_row} out of range for n_rows {n_rows}"
                        );
                        // `local_row` indexes the runs' rows concatenated.
                        let (mut run, mut row) = (0, local_row);
                        while row >= self.deepstack_runs[run].1 {
                            row -= self.deepstack_runs[run].1;
                            run += 1;
                        }
                        s.push(g.step(SPLICE_ADD_OFFSET_SRC, &[&self.deepstack_bufs[l][run], &self.res[l + 1]], &[d, row * d, 0], d));
                    }
                }
            }
        }
        let last = c.n_layers as usize;
        rms(&mut s, &self.res[last], w("norm.weight"), &self.xn_final, wd, 1);
        s
    }

    /// Attach the LoRA adapter at `path` (written by
    /// [`model::adapter::file::save_model_adapter`]) to this model's resident base, applied
    /// at runtime: the base weights are neither reloaded nor modified, so
    /// [`Self::detach_adapter`] returns the model to exactly what it was, and
    /// a different adapter can be attached in its place at the cost of
    /// uploading the adapter alone. Replaces any adapter already attached.
    ///
    /// Works at every weight tier: the correction is computed in fp32 from
    /// the fp32 activation, so it is not rounded away on an int8 base the way
    /// a fold would be.
    ///
    /// On a LoRA training build the attached adapter replaces the trainable
    /// one for inference, so one resident base serves training and any
    /// adapter; training ([`Self::backward`]) is refused until it is
    /// detached.
    ///
    /// The KV cache is reset: its keys and values were computed under the
    /// previous adapter and are not valid under this one.
    ///
    /// Refused, leaving the model unchanged, when the adapter names a tensor
    /// that is not one of this model's linears or disagrees with its shape. A
    /// pair for a layer another pipeline stage holds is not this shard's to
    /// apply and is skipped.
    pub fn attach_adapter(&mut self, path: &str) -> Result<(), String> {
        let file = model::adapter::file::AdapterFile::read(path).map_err(|e| e.to_string())?;
        if file.kind != model::adapter::DeviceKind::Lora {
            return self.attach_runtime_adapter(&file).map_err(|e| format!("{path}: {e}"));
        }
        let adapter = file.into_low_rank(false).map_err(|e| e.to_string())?;
        self.attach_adapter_pairs(&adapter)
    }

    /// Attach an adapter of a kind with no low-rank form beside the unmodified
    /// base, applied by the shared adapter runtime. Every tensor must belong to
    /// a site of this model at that site's dimensions; a pair for a layer
    /// another pipeline stage holds is skipped.
    fn attach_runtime_adapter(&mut self, file: &model::adapter::file::AdapterFile) -> Result<(), String> {
        let sites = self.cfg.lora_sites();
        let mut params = HashMap::new();
        let mut bases = HashMap::new();
        for base in file.bases() {
            let site = sites.iter().find(|s| s.name == base).ok_or_else(|| format!("{base} is not a linear of this model"))?;
            if let Some((out, inn)) = file.dims.get(&base) {
                if (*out, *inn) != (site.spec.out, site.spec.inn) {
                    return Err(format!("{base}: the adapter was trained on a [{out}, {inn}] linear, this model's is [{}, {}]", site.spec.out, site.spec.inn));
                }
            }
            if !linear_layer(&base, self.cfg.n_layers).is_some_and(|l| self.shard.owns(l)) {
                continue;
            }
            // DoRA reads its base: a linear held in a storage tier is read through the shared tile decode,
            // an fp32 one from the parameter store.
            if file.kind == model::adapter::DeviceKind::Dora && !self.weights.contains_key(&base) {
                match self.ps.weight.get(&base) {
                    Some(w) => {
                        bases.insert(base.clone(), w.clone());
                    }
                    None => return Err(format!("{base}: a dora adapter reads the base weight, which this build holds neither in a storage tier nor as fp32")),
                }
            }
            for suffix in file.kind.suffixes() {
                let name = model::adapter::device::param_name(&base, suffix);
                let data = file.tensors.get(&name).ok_or_else(|| format!("{name} is missing"))?;
                let want: usize = file.kind.params(&model::adapter::TargetHp::new(file.rank as usize, file.alpha), &site.spec).into_iter().find(|p| p.suffix == *suffix).map_or(0, |p| p.numel());
                if data.len() != want {
                    return Err(format!("{name} holds {} values, a {} adapter of this site holds {want}", data.len(), file.kind.name()));
                }
                params.insert(name, self.gpu.storage_init("attached_adapter", data));
            }
        }
        let cfg = LoraCfg::new(file.rank, file.alpha, file.targets.clone()).with_kind(file.kind);
        let max_out = sites.iter().map(|s| s.spec.out as u32).max().unwrap_or(1);
        let rt = AdapterRuntime::new(&self.gpu, &cfg, self.rows, max_out);
        self.set_override(Some(AdapterOverride::Runtime(Box::new(AttachedRuntime { rt, rank: file.rank, alpha: file.alpha, params, bases }))));
        Ok(())
    }

    /// [`Self::attach_adapter`] from an adapter already in host memory
    /// ([`model::adapter::file::read_adapter`], or pairs a caller assembled itself).
    pub fn attach_adapter_pairs(&mut self, adapter: &model::adapter::file::DeviceAdapter) -> Result<(), String> {
        let r = adapter.rank;
        if r == 0 {
            return Err("attach_adapter: adapter rank is 0".into());
        }
        // Every pair is a site of this model with that site's shapes (the
        // check every model shares); a shard then keeps only the pairs of the
        // layers it owns.
        model::adapter::sites::validate(adapter, &self.cfg.lora_sites()).map_err(|e| format!("attach_adapter: {e}"))?;
        let mut owned = Vec::with_capacity(adapter.sites.len());
        for site in &adapter.sites {
            let layer = linear_layer(&site.base, self.cfg.n_layers).ok_or_else(|| format!("attach_adapter: {} is not a linear of this model", site.base))?;
            if !self.shard.owns(layer) {
                continue;
            }
            if !self.weights.contains_key(&site.base) {
                return Err(format!("attach_adapter: {} is not resident on this shard", site.base));
            }
            owned.push(site);
        }
        let delta_kernel = self.gpu.kernel_index("lora_delta").expect("qwen3::pipelines registers lora_delta");
        let rows = self.rows as u64;
        let scale = adapter.scale();
        let sites = owned
            .into_iter()
            .map(|site| {
                let (out, _) = site.dims(r);
                // `B [out, r]` -> `[r, out]`, scaled: the layout `lora_delta`
                // reads coalesced.
                let bt: Vec<f32> = (0..r as usize).flat_map(|k| site.b.iter().skip(k).step_by(r as usize).map(move |&v| v * scale)).collect();
                debug_assert_eq!(bt.len(), out * r as usize);
                let lora = model::dispatch::LoraW { a: self.gpu.storage_init("adapter_a", &site.a), bt: self.gpu.storage_init("adapter_bt", &bt), r };
                (site.base.clone(), lora)
            })
            .collect();
        self.set_override(Some(AdapterOverride::Lora(AttachedLora { rank: r, alpha: adapter.alpha, sites, xa: self.gpu.storage(rows * r as u64), delta_kernel })));
        Ok(())
    }

    /// Serve exactly the base weights: no attached adapter, and on a LoRA
    /// build not its trainable one either. On a plain build this is
    /// [`Self::detach_adapter`]; on a LoRA build it is undone by
    /// [`Self::detach_adapter`], and training is refused until then. Resets
    /// the KV cache.
    pub fn bypass_adapter(&mut self) {
        let over = self.cfg.lora.is_some().then_some(AdapterOverride::BaseOnly);
        self.set_override(over);
    }

    /// Return to this build's own adapter state: exactly the base on a plain
    /// build, the trainable adapter on a LoRA build (the forward records the
    /// build's own dispatches again). Resets the KV cache, as
    /// [`Self::attach_adapter`] does. `false` when there was nothing to undo.
    pub fn detach_adapter(&mut self) -> bool {
        if self.attached.is_none() {
            return false;
        }
        self.set_override(None);
        true
    }

    /// `(rank, alpha)` of the attached adapter, `None` when none is attached.
    pub fn attached_adapter(&self) -> Option<(u32, f32)> {
        match &self.attached {
            Some(AdapterOverride::Lora(a)) => Some((a.rank, a.alpha)),
            Some(AdapterOverride::Runtime(a)) => Some((a.rank, a.alpha)),
            _ => None,
        }
    }

    /// Install `over` and invalidate everything recorded under the previous
    /// adapter state: the KV cache, and the batched forward tape (a decode
    /// tape is rebuilt per token, and the backward's recompute never reads
    /// an override, so neither needs more).
    fn set_override(&mut self, over: Option<AdapterOverride>) {
        self.attached = over;
        *self.decode_tape.borrow_mut() = [None, None];
        self.reset_cache();
        if !self.decode_only {
            self.fwd_steps = self.forward_steps(self.b, self.t);
            self.run_tapes.get_mut().clear();
        }
    }

    /// Refuse to train under an inference override: the recorded forward
    /// then computes a loss the backward does not differentiate.
    fn assert_trainable_state(&self, what: &str) {
        assert!(self.attached.is_none(), "Qwen::{what}: an adapter override (attach_adapter/bypass_adapter) is inference-only; detach_adapter before training");
    }

    /// The device this model runs on (profiling/observability).
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// The path the frozen-weight GEMMs run on and whether fp32 weights take TF32.
    pub fn gemm_report(&self) -> (gpu_core::provider::library::GemmPath, bool) {
        (self.ops.gemm_path().clone(), self.ops.tensor_gemm().tf32_enabled())
    }

    /// The storage tier the 7 per-layer linears ACTUALLY landed on - read off
    /// the resident `Weight` values themselves, never off a remembered
    /// request. `new_shard_dt(.., Dtype::F16)` on a device whose
    /// `caps.numeric` cannot serve f16 reports `F32` here, because
    /// `Weight::upload`'s `want.promote(caps.numeric)` demoted it; that is the
    /// distinction a caller (or a test) needs to tell "the tier ran" from "the
    /// tier silently fell back". `None` when this shard owns no layer at all
    /// (an embed-only or head-only pipeline stage), since there is then no
    /// linear whose tier could be reported.
    pub fn linear_dtype(&self) -> Option<Dtype> {
        self.weights.values().next().map(|w| w.dtype())
    }

    /// The tier of the per-layer linear `name` as it landed (`None` for a name that is not a linear of this stage).
    pub fn linear_dtype_of(&self, name: &str) -> Option<Dtype> {
        self.weights.get(name).map(Weight::dtype)
    }

    /// The format every resident per-layer linear and narrow table is held in, with its device bytes. A tier that
    /// is a storage encoding is named by its encoding, so the rows compare directly with a checkpoint's
    /// [`PackedSource::precision_report`](checkpoint::packed::PackedSource::precision_report). Parameters the
    /// store holds (norms, adapters, fp32 tables) are f32.
    pub fn precision_report(&self) -> checkpoint::packed::PrecisionReport {
        let mut report = checkpoint::packed::PrecisionReport::default();
        let tier_format = |dt: Dtype| model::ops::encoding_for(dt).map_or_else(|| dt.name().to_string(), |e| e.to_string());
        for (name, w) in &self.weights {
            report.push(name, vec![w.n() as u64, w.k() as u64], tier_format(w.dtype()), w.resident_bytes());
        }
        for (name, numel) in self.cfg.param_list() {
            if self.tables.contains_key(&name) {
                report.push(&name, vec![self.cfg.vocab as u64, self.cfg.residual_width() as u64], tier_format(Dtype::BF16), numel as u64 * 2);
            } else if let Some(table) = self.tables_i8.get(&name) {
                report.push(&name, vec![self.cfg.vocab as u64, self.cfg.residual_width() as u64], tier_format(Dtype::I8), table.resident_bytes());
            } else if !self.weights.contains_key(&name) && self.ps.weight.contains_key(&name) {
                report.push(&name, vec![numel as u64], tier_format(Dtype::F32), numel as u64 * 4);
            }
        }
        report
    }

    /// Bytes the resident per-layer linears occupy on the device, at whatever
    /// tier [`Self::linear_dtype`] reports - the packed size `Weight::upload`
    /// actually allocated (`Dtype::per_word()` values to a `u32` word, plus
    /// the `[n, k/32]` f32 GROUP scale the `I8`/`Q4` tiers carry -
    /// `model::int8::GROUP`), not a driver VRAM reading and not the fp32 size
    /// of the source tensor.
    pub fn linear_weight_bytes(&self) -> u64 {
        self.weights.values().map(Weight::resident_bytes).sum()
    }

    /// OFFLINE FLOP/OPS cost of the recorded batch forward - walks the step
    /// list, executes nothing. Per this device/stage: a sharded instance
    /// reports only its own layers. The int8 path shows up as `int_ops`
    /// (`matmul_i8_*`), fp32 as `flops`; see `gpu_core::cost`.
    pub fn cost_fwd(&self) -> gpu_core::cost::CostReport {
        self.gpu.cost_of(&self.fwd_steps.steps)
    }

    /// OFFLINE cost of the recorded backward (empty when built for inference).
    pub fn cost_bwd(&self) -> gpu_core::cost::CostReport {
        self.gpu.cost_of(&self.bwd_steps.steps)
    }

    /// The forward dispatches of one batched pass, in submit order.
    ///
    /// Exposed for the PROFILER (`qwen_bench`), not for driving - `forward()`
    /// owns the submit and the readback. `gpu_core::profile` needs the step
    /// list to build the per-kernel-kind table needed
    /// before anyone optimises, and until this existed there was no
    /// way to get one for a decoder LM at all: every recorded qwen number
    /// came from `--kernel-profile`'s timestamp table on a
    /// synthetic shape. Same contract and same reason as
    /// `vqgan::train::VqganTrainer::fwd_steps`.
    pub fn fwd_steps(&self) -> &[Step] {
        &self.fwd_steps.steps
    }

    /// The backward dispatches of one training step, in submit order (empty
    /// when the model was built for inference). Profiler-only, as above.
    pub fn bwd_steps(&self) -> &[Step] {
        &self.bwd_steps.steps
    }

    pub fn save(&self, path: &str) {
        self.save_with_itos(path, None);
    }

    /// [`Self::save`] of a resident build, parameter-sharded or not
    /// ([`model::resident_ft::ResidentFullFt::save_checkpoint`]): every rank of a sharded group calls it, the rank
    /// given `path` writes a qwen3 checkpoint with the resident linears and tables at the tier they train in (bf16 for
    /// a bf16 build) and the norms in f32, no rank holding more than one layer.
    pub fn save_sharded(&self, path: Option<&str>) -> Result<(), String> {
        self.save_resident(path, self.cfg.to_json())
    }

    fn save_resident(&self, path: Option<&str>, config: Value) -> Result<(), String> {
        let ft = self.resident.as_ref().ok_or("qwen3: save_sharded: this build has no resident state to save")?;
        self.gpu.flush();
        let read = |name: &str| self.ps.read_weight(&self.gpu, name);
        ft.borrow_mut().save_checkpoint(&self.ops, path.map(std::path::Path::new), &self.ps.params, &read, &config, self.card().as_ref())
    }

    /// A base checkpoint carries the `qwen` card, so the model store resolves it (`crate::spec::Qwen3Spec`); a
    /// checkpoint extended with LoRA tensors is a training artifact, not a base.
    fn card(&self) -> Option<checkpoint::st::ModelCard> {
        self.cfg.lora.is_none().then(|| checkpoint::st::ModelCard::new(crate::MODEL, crate::spec::CARD_FAMILY))
    }

    pub fn save_with_itos(&self, path: &str, itos: Option<&[char]>) {
        let mut config = self.cfg.to_json();
        if let Some(itos) = itos {
            let arr: Vec<Value> = itos.iter().map(|c| Value::from(c.to_string())).collect();
            config["itos"] = Value::Array(arr);
        }
        // A resident build keeps its linears outside the parameter store: they are saved from their masters, at the
        // tier they train in.
        if self.resident.is_some() {
            return self.save_resident(Some(path), config).unwrap_or_else(|e| panic!("qwen3: saving {path}: {e}"));
        }
        let plan: Vec<(String, Vec<u64>)> = self.ps.params.iter().map(|(name, _)| (name.clone(), vec![self.ps.numel(name) as u64])).collect();
        // One tensor at a time off the device, written while the next is read.
        checkpoint::weightio::save_streamed(path, &config, self.card().as_ref(), &plan, |name| self.read_weight(name)).expect("save safetensors");
    }
}

impl model::resident_ft::ResidentBackward for Qwen {
    fn flush_backward(&self) {
        self.gpu.flush();
    }

    fn zero_remainder_grads(&self) {
        self.ps.zero_grads(&self.gpu);
    }

    fn remainder_grad_sum_sq(&self, norm: &optim::gradnorm::DeviceGradNorm) -> f64 {
        let items: Vec<optim::gradnorm::NormItem<'_>> =
            self.ps.opt_params().iter().map(|(name, numel)| optim::gradnorm::NormItem { buf: self.ps.g(name), numel: *numel, dtype: model::ops::GradDtype::F32 }).collect();
        norm.sum_sq(&self.gpu, &items)
    }

    /// The batched backward tape, segment 0 the head and final norm, then one segment per layer from the last down
    /// (the embedding gradient completes with the first layer's segment).
    fn backward_pass(&self, on: &mut dyn FnMut(model::resident_ft::LayerEvent) -> std::io::Result<()>) -> std::io::Result<()> {
        use model::resident_ft::LayerEvent;
        let end = self.shard.end;
        // The tape's hook cannot fail: the first error is kept and the remaining segments report nothing.
        let mut failed: Option<std::io::Error> = None;
        self.bwd_steps.submit_hooked(&self.gpu, &mut |edge| {
            let event = match edge {
                SegmentEdge::Before(seg) if seg >= 1 => LayerEvent::BeforeBackward(end - seg),
                SegmentEdge::After(0) => LayerEvent::AfterHead,
                SegmentEdge::After(seg) => LayerEvent::AfterBackward(end - seg),
                SegmentEdge::Before(_) => return,
            };
            if failed.is_none() {
                failed = on(event).err();
            }
        });
        failed.map_or(Ok(()), Err)
    }

    fn remainder_grads(&self) -> Result<model::DeviceGrads, String> {
        let names: Vec<String> = self.ps.opt_params().iter().map(|(n, _)| n.clone()).collect();
        model::DeviceGrads::from_store(&self.gpu, &self.ps, &names)
    }

    fn update_remainder(&self, args: &model::resident_ft::StepArgs, grad_multiplier: f32) {
        self.update_device_params(args, None, grad_multiplier);
    }
}

impl model::OffDeviceState for Qwen {
    fn commit(&self, dir: &std::path::Path, step: u32) -> std::io::Result<()> {
        let ckpt = optim::checkpoint::CheckpointDir::new(dir)?;
        if let Some(ft) = &self.resident {
            self.gpu.flush();
            let mut ft = ft.borrow_mut();
            let run = ft.run_state(0, Vec::new());
            if run.step != step {
                return Err(std::io::Error::other(format!("the run has absorbed {step} updates, the resident state {}", run.step)));
            }
            return ft.commit(&self.ops, &ckpt, &run).map(drop);
        }
        Err(std::io::Error::other("qwen3: no resident state to commit"))
    }

    fn restore(&self, dir: &std::path::Path, step: u32) -> std::io::Result<()> {
        let ckpt = optim::checkpoint::CheckpointDir::new(dir)?;
        self.gpu.flush();
        let restored = match &self.resident {
            Some(ft) => ft.borrow_mut().restore_at(&self.ops, &ckpt, step)?.is_some(),
            None => return Err(std::io::Error::other("qwen3: no resident state to restore")),
        };
        self.forget_projection_schedule();
        if restored {
            Ok(())
        } else {
            Err(std::io::Error::other(format!("{}: no training state was committed at update {step}", dir.display())))
        }
    }
}

/// The six uniforms a decode step's position drives. Every layer binds the
/// same buffer for a kind, so a token rewrites six buffers, not one per layer.
struct DecodePosBufs {
    rope_q: DeviceBuffer,
    rope_k: DeviceBuffer,
    append: DeviceBuffer,
    scores: DeviceBuffer,
    softmax: DeviceBuffer,
    apply: DeviceBuffer,
}

/// A recorded decode step list and the uniforms that carry its position.
struct DecodeTape {
    steps: Vec<Step>,
    pos: DecodePosBufs,
}

/// Where a decode step list gets its position from.
enum DecodePos<'a> {
    /// Baked into this one list (the list is rebuilt per token).
    At(u32),
    /// Read from uniforms rewritten per token (the list is recorded once).
    Dynamic(&'a DecodePosBufs),
}


/// One prefill position: a token id or a raw d_model embedding row.
pub enum PrefillInput<'a> {
    Token(u32),
    Embed(&'a [f32]),
}

// ---- architecture-agnostic Model seam ----

impl model::ModelConfig for QwenConfig {
    fn param_list(&self) -> Vec<(String, usize)> {
        QwenConfig::param_list(self)
    }
    fn to_json(&self) -> Value {
        QwenConfig::to_json(self)
    }
    fn from_json(v: &Value) -> Self {
        QwenConfig::from_json(v)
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
        self.with_defaults()
    }
}

impl model::training::TokenObjectives for Qwen {
    fn enable_weighted_loss(&mut self) {
        Qwen::enable_weighted_loss(self)
    }
    fn enable_sparse_targets(&mut self, k: u32) -> Result<(), String> {
        Qwen::enable_sparse_targets(self, k)
    }
    fn set_sparse_target_ids(&self, ids: &[u32]) -> Result<(), String> {
        let t = self.sparse()?;
        if ids.len() != (self.b * self.t * t.k()) as usize {
            return Err(format!("qwen3: {} extra-target ids for {} positions of {}", ids.len(), self.b * self.t, t.k()));
        }
        t.write_ids_checked(&self.gpu, &self.at_run_length(ids, t.k() as usize, IGNORE), self.cfg.vocab)
    }
    fn set_sparse_target_weights(&self, coefs: &[f32]) -> Result<(), String> {
        let t = self.sparse()?;
        if coefs.len() != (self.b * self.t * t.k()) as usize {
            return Err(format!("qwen3: {} extra-target coefficients for {} positions of {}", coefs.len(), self.b * self.t, t.k()));
        }
        t.write_coefs_checked(&self.gpu, &self.at_run_length(coefs, t.k() as usize, 0.0))
    }
    fn batch_sparse_target_logprobs(&self) -> Option<Vec<f32>> {
        let t = self.sparse_targets.as_ref()?;
        let (k, t_len, run) = (t.k() as usize, self.t as usize, self.run_len() as usize);
        let computed = t.read_logprobs(&self.gpu, self.b * self.run_len());
        Some(computed.chunks(run * k).flat_map(|row| row.iter().copied().chain(std::iter::repeat_n(0.0, (t_len - run) * k))).collect())
    }
    fn batch_token_logprobs(&self) -> Vec<f32> {
        Qwen::batch_token_logprobs(self)
    }
    fn set_loss_weights(&self, weights: &[f32]) {
        Qwen::write_weights(self, weights)
    }
    fn head_chunk_rows(&self) -> Option<u32> {
        Some(self.head_rows)
    }
    fn set_kv_roundtrip(&mut self, element: Option<KvElement>) -> Result<(), String> {
        Qwen::set_kv_roundtrip(self, element)
    }
    fn set_loss_denominator(&self, tokens: f32) {
        Qwen::set_loss_denominator(self, tokens)
    }
    fn set_logit_scale(&mut self, scale: f32) {
        Qwen::set_logit_scale(self, scale)
    }
}

impl model::Model for Qwen {
    fn enable_native_sparse_attention(&mut self, sparse: model::NativeSparse) -> Result<(), String> {
        model::lsa::native::require_barrier_kernels(&self.gpu)?;
        self.enable_native_lsa(sparse.cfg, sparse.long_range)
    }

    fn optimizer_state(&mut self) -> Option<model::OptimizerState<'_>> {
        Some(model::OptimizerState { gpu: &self.gpu, store: &mut self.ps, optim: &self.opt })
    }

    fn optimizer_parts(&self) -> Option<model::OptimizerParts<'_>> {
        Some(model::OptimizerParts { gpu: &self.gpu, store: &self.ps, optim: &self.opt })
    }
    /// This trainer always rebuilds every layer in the backward from its residual; the residual's format is fixed
    /// when the model is built (`SavedPolicy::Quantized` at construction), so a request for it is answered from the
    /// build, never ignored.
    fn set_saved_policy(&mut self, policy: model::saved::SavedPolicy) -> Result<(), String> {
        use model::saved::{SavedFormat, SavedPolicy};
        let built = self.res_saved.as_ref().map_or(SavedFormat::F32, |b| b.format());
        match policy {
            SavedPolicy::Keep => Err("qwen3 always recomputes each layer in the backward; keeping every layer is not available".into()),
            SavedPolicy::Recompute if built == SavedFormat::F32 => Ok(()),
            SavedPolicy::Quantized(f) if f == built => Ok(()),
            other => Err(format!("qwen3 was built keeping {built:?} residuals; {other:?} is chosen when the model is built")),
        }
    }

    type Config = QwenConfig;

    fn new(cfg: QwenConfig, b: u32, t: u32, init: &HashMap<String, Vec<f32>>) -> Self {
        Qwen::new(cfg, b, t, init)
    }
    /// The training build of [`Self::new`] with its GEMMs at `gemm` (the run's `FitOpts::gemm_precision`).
    fn new_with_gemm(cfg: QwenConfig, b: u32, t: u32, init: &HashMap<String, Vec<f32>>, gemm: GemmPrecision) -> Self {
        Qwen::new_shard_gemm(cfg.clone(), b, t, init, true, Shard::whole(cfg.n_layers as usize), gemm)
    }
    /// The same weights and the same forward arithmetic as [`Self::new`],
    /// without the backward scratch or the per-layer copies of every
    /// activation that only a backward pass reads. `new_impl` shares one set
    /// of per-layer temporaries across layers when `train` is false, which is
    /// where nearly all of the difference is: a 0.6B decoder at a 2048 block
    /// asks the device for roughly 16 GiB through `new` and a small fraction
    /// of that through here.
    fn new_inference(cfg: QwenConfig, b: u32, t: u32, init: &HashMap<String, Vec<f32>>) -> Self {
        let shard = Shard::whole(cfg.n_layers as usize);
        Qwen::new_shard(cfg, b, t, init, false, shard)
    }
    fn init_weights(cfg: &QwenConfig, seed: u64) -> HashMap<String, Vec<f32>> {
        crate::init::init_weights(cfg, seed)
    }
    fn config(&self) -> &QwenConfig {
        &self.cfg
    }
    fn set_batch(&self, batch: model::Batch) {
        match batch {
            model::Batch::Lm { tokens, targets } => {
                Qwen::set_batch(self, tokens, targets);
                self.objective_batch(tokens, targets);
                // An `enable_weighted_loss()`-enabled instance always routes
                // `backward` through `scale_row` (see that method's doc
                // comment) - an ordinary `Batch::Lm` on such an instance must
                // reproduce the unweighted gradient exactly, so weight every
                // position 1.0 rather than leaving the weighted-CE weights
                // stale from a previous `Batch::LmWeighted` call.
                if let Some(w) = &self.weighted_ce {
                    w.write_prefix(&self.gpu, &vec![1.0f32; (self.b * self.run_len()) as usize]);
                }
            }
            model::Batch::LmWeighted { tokens, targets, weights } => {
                assert!(self.weighted_ce.is_some(), "qwen3::Qwen: Batch::LmWeighted requires enable_weighted_loss() to have been called first");
                Qwen::set_batch(self, tokens, targets);
                self.objective_batch(tokens, targets);
                self.write_weights(weights);
            }
            _ => panic!("qwen3::Qwen only supports Batch::Lm / Batch::LmWeighted"),
        }
    }
    fn token_objectives(&self) -> Option<&dyn model::training::TokenObjectives> {
        Some(self)
    }
    fn token_objectives_mut(&mut self) -> Option<&mut dyn model::training::TokenObjectives> {
        Some(self)
    }
    fn edit_seams(&self) -> Option<&dyn model::editing::EditSeams> {
        Some(self)
    }
    fn edit_seams_mut(&mut self) -> Option<&mut dyn model::editing::EditSeams> {
        Some(self)
    }
    fn probe_seams(&self) -> Option<&dyn model::probes::ProbeSeams> {
        Some(self)
    }
    fn forward(&self) -> f32 {
        let loss = Qwen::forward(self);
        self.objective_forward();
        loss
    }
    fn computed_tokens(&self) -> Option<u64> {
        Some(u64::from(self.batch_run()) * u64::from(self.run_len()))
    }
    fn enable_head_skipping(&mut self) -> Result<(), String> {
        Qwen::enable_head_skipping(self)
    }
    fn eliminated_work(&self) -> Option<model::EliminatedWork> {
        self.head_skip.then(|| Qwen::eliminated_work(self))
    }
    fn backward(&self) {
        Qwen::backward(self);
        self.objective_backward();
    }
    fn zero_grads(&self) {
        Qwen::zero_grads(self);
        self.objective_zero_grads();
    }
    fn adamw_step(&self, t: u32, lr: f32, wd: f32, adam: model::Adam, clip: Option<f32>, extra_scale: f32) {
        Qwen::adamw_step(self, t, lr, wd, adam, clip, extra_scale);
        self.objective_adamw_step(t, lr, wd, adam, clip, extra_scale);
    }
    fn objective_support(&self) -> model::objectives::ObjectiveSupport {
        self.objective_support_of()
    }
    fn step_objective_heads(&self, t: u32, lr: f32, wd: f32, adam: model::Adam, clip: Option<f32>, extra_scale: f32) -> Result<(), String> {
        self.objective_adamw_step(t, lr, wd, adam, clip, extra_scale);
        Ok(())
    }
    fn set_objectives(&mut self, spec: &model::objectives::ObjectiveSpec, teacher: Option<&std::path::Path>) -> Result<(), String> {
        self.set_objectives_from(spec, teacher)
    }
    fn set_objective_ensemble(&mut self, members: &[std::path::PathBuf]) -> Result<(), String> {
        self.set_objective_members(members)
    }
    fn objective_reports(&self) -> Vec<model::objectives::TermReport> {
        self.objective_reports_of()
    }
    fn objective_state(&self) -> Vec<(String, Vec<f32>)> {
        self.with_objective_terms(|t| t.state_tensors()).unwrap_or_default()
    }
    fn restore_objective_state(&self, update: u32, tensors: &[(String, Vec<f32>)]) -> Result<(), String> {
        match self.with_objective_terms(|t| t.restore_state(update, tensors)) {
            Some(restored) => restored,
            None if tensors.is_empty() => Ok(()),
            None => Err("the saved state holds auxiliary objective heads, and this run trains no objective terms".into()),
        }
    }
    fn poll_wait(&self) {
        Qwen::poll_wait(self)
    }
    fn off_device_state(&self) -> Option<&dyn model::OffDeviceState> {
        self.resident.is_some().then_some(self as &dyn model::OffDeviceState)
    }
    fn parameter_shards(&self) -> Option<model::zero::ShardGroup> {
        self.resident.as_ref().and_then(|ft| ft.borrow().shard_group().cloned())
    }
    fn collective_failure(&self) -> Option<String> {
        self.resident.as_ref().and_then(|ft| ft.borrow().collective_failure())
    }
    fn save_sharded(&self, path: Option<&str>) -> Result<(), String> {
        Qwen::save_sharded(self, path)
    }
    fn set_shard_weight(&self, share: f32) -> Result<(), String> {
        self.resident.as_ref().ok_or("this model does not shard its parameters")?.borrow_mut().set_shard_weight(share)
    }
    fn pin_rounding_seed(&self, seed: u64) {
        // Domain-separated from the batch generator, which the run keys on the same seed.
        let seed = seed ^ 0x5eed_0000_1234_9876;
        self.opt.set_rounding_seed(seed);
        // The emulated GEMMs' streams take the run seed too; `begin_update` records the passes with it.
        if let Some(e) = &self.emulated {
            e.run_seed.set(seed.rotate_left(23));
        }
    }
    fn set_emulated_gemm(&mut self, policy: &model::lowprec::LowPrecisionPolicy) -> Result<String, String> {
        Qwen::set_emulated_gemm(self, policy)
    }
    fn emulated_gemm_report(&self) -> Option<String> {
        self.emulated.as_ref().map(|e| e.report.clone())
    }
    fn begin_update(&mut self, t: u32) {
        self.objective_begin_update(t);
        let Some(e) = self.emulated.as_mut().filter(|e| e.seeded) else { return };
        // The recorded passes carry their seeds; a new update (or a run seed pinned since) records them again.
        let key = (t, e.run_seed.get());
        if e.update != t || e.recorded_seed != Some(key.1) {
            e.update = t;
            e.recorded_seed = Some(key.1);
            self.record_passes_again();
        }
    }
    fn last_grad_norm(&self) -> Option<f32> {
        match &self.resident {
            Some(_) => self.resident_norm.get(),
            None => self.opt.last_grad_norm(&self.gpu, &self.ps),
        }
    }
    fn param_names(&self) -> Vec<String> {
        // The optimised set: full-training `trainable` plus any `offload` params
        // (both carry a gradient; frozen params do not). LoRA -> adapters only.
        let resident: Vec<String> = self.resident.as_ref().map(|ft| ft.borrow().specs().iter().map(|s| s.name.clone()).collect()).unwrap_or_default();
        self.ps.trained_params().map(|(n, _)| n.clone()).chain(resident).collect()
    }
    /// The embedding (tied when the config ties the head to it), the untied head, every attention and MLP projection
    /// a hidden matrix, biases and norm gains; refused for a layer-streamed build, whose tensors its own state updates.
    fn param_roles(&self) -> Result<Vec<model::roles::ParamInfo>, String> {
        if self.resident.is_some() {
            return Err("a layer-streamed build updates its layers in its own resident state".into());
        }
        let params: Vec<(String, usize)> = self.ps.trained_params().cloned().collect();
        let tied = self.cfg.tie_embeddings;
        let names = model::roles::DecoderNames { embedding: "tok.weight", head: (!tied).then_some("lm_head.weight"), tied };
        let mut linears: Vec<model::roles::Matrix> = model::Model::linear_sites(self).into_iter().filter(|s| s.spec == model::adapter::TargetSpec::whole(s.spec.out, s.spec.inn)).map(|s| model::roles::Matrix::hidden(s.name, s.spec.out, s.spec.inn)).collect();
        // HiRes's read `[inner, outer]` and write `[outer, inner]` projections are hidden matrices too.
        if let Some(h) = self.cfg.hires_shape() {
            for l in 0..self.cfg.n_layers as usize {
                for i in 0..2 {
                    linears.push(model::roles::Matrix::hidden(Self::hires_param(l, i, "read.weight"), h.inner, h.outer));
                    linears.push(model::roles::Matrix::hidden(Self::hires_param(l, i, "write.weight"), h.outer, h.inner));
                }
            }
        }
        model::roles::decoder_roles(&params, &linears, &[], &names, self.cfg.residual_width() as usize)
    }
    fn frozen_adapter_param_names(&self) -> Vec<String> {
        model::adapter::device::frozen_adapter_params(&self.ps)
    }
    fn adapter_sites(&self) -> Vec<model::adapter::LinearSite> {
        model::adapter::sites::LoraSites::lora_sites(&self.cfg)
    }
    /// Each layer's MLP hidden channels: the rows of gate and up, the columns
    /// of down, one `d_ff` for every layer.
    fn prunable_dims(&self) -> Vec<model::prunable::PrunableDim> {
        use model::prunable::{Axis, PrunableDim};
        (0..self.cfg.n_layers)
            .map(|l| PrunableDim {
                name: format!("blocks.{l}.mlp"),
                width: self.cfg.d_ff as usize,
                config_key: "d_ff",
                slices: vec![(format!("blocks.{l}.mlp.gate.weight"), Axis::Rows), (format!("blocks.{l}.mlp.up.weight"), Axis::Rows), (format!("blocks.{l}.mlp.down.weight"), Axis::Cols)],
            })
            .collect()
    }
    /// The serving engine fuses each layer's Q/K/V into one GEMM and its
    /// gate/up into another (`serve::Engine::build`).
    fn coupled_tensors(&self) -> Vec<Vec<String>> {
        (0..self.cfg.n_layers)
            .flat_map(|l| {
                [&["attn.wq.weight", "attn.wk.weight", "attn.wv.weight"][..], &["mlp.gate.weight", "mlp.up.weight"][..]]
                    .map(|leaves| leaves.iter().map(|leaf| format!("blocks.{l}.{leaf}")).collect())
            })
            .collect()
    }
    fn read_weight(&self, name: &str) -> Vec<f32> {
        Qwen::read_weight(self, name)
    }
    fn write_weight(&self, name: &str, data: &[f32]) {
        Qwen::write_weight(self, name, data)
    }
    fn read_grad(&self, name: &str) -> Vec<f32> {
        Qwen::read_grad(self, name)
    }
    /// Replace a trainable parameter's gradient with the group's mean, which is
    /// what a data-parallel step applies. Only the optimised set has a gradient
    /// buffer; a frozen base parameter has none to write.
    fn write_grad(&self, name: &str, data: &[f32]) -> Result<(), String> {
        if !self.param_names().iter().any(|n| n == name) {
            return Err(format!("{name}: not a trainable parameter of this qwen3 model, so it has no gradient to reduce"));
        }
        match (self.resident.as_ref(), self.resident_index(name)) {
            // A resident full fine-tune keeps this gradient in its own state, in that state's gradient type.
            (Some(ft), Some(i)) => ft.borrow().write_grad(&self.ops, i, data),
            _ => Qwen::write_grad(self, name, data),
        }
        Ok(())
    }
    fn device_grads(&self) -> Result<model::DeviceGrads, String> {
        let resident = self.resident.as_ref().map(|ft| ft.borrow());
        model::DeviceGrads::from_store_and_resident(&self.gpu, &self.ps, resident.as_deref(), &model::Model::param_names(self))
    }
    fn logits_all(&self, tokens: &[u32]) -> Option<Vec<f32>> {
        Some(Qwen::logits_all(self, tokens))
    }
    fn save(&self, path: &str) {
        Qwen::save(self, path)
    }
    fn save_with_itos(&self, path: &str, itos: Option<&[char]>) {
        Qwen::save_with_itos(self, path, itos)
    }
    fn config_json(&self) -> Value {
        self.cfg.to_json()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel index constant names the pipeline it is meant to: an entry
    /// inserted into [`STATIC_PIPELINES`] before them shifts the list under the
    /// constants, and the steps then dispatch the wrong kernel.
    #[test]
    fn every_kernel_index_names_its_pipeline() {
        let named = [
            (EMBED, "embed"),
            (MATMUL, "matmul"),
            (RMSNORM, "rmsnorm"),
            (RMS_INV, "rms_inv"),
            (RMSNORM_DX, "rmsnorm_dx"),
            (RMSNORM_DW, "rmsnorm_dw"),
            (ROPE, "rope_base"),
            (ROPE_BWD, "rope_base_bwd"),
            (GQA_SCORES, "gqa_scores"),
            (ATTN_SOFTMAX, "attn_softmax"),
            (GQA_APPLY, "gqa_apply"),
            (GQA_DSCORES, "gqa_bwd_dscores"),
            (GQA_DV, "gqa_bwd_dv"),
            (GQA_DQ, "gqa_bwd_dq"),
            (GQA_DK, "gqa_bwd_dk"),
            (SILU_MUL, "silu_mul"),
            (SILU_DA, "silu_bwd_da"),
            (SILU_DB, "silu_bwd_db"),
            (ADD2, "add2"),
            (CE_VALUE, "ce_value"),
            (CE_GRAD, "ce_grad"),
            (MATMUL_DX, "matmul_dx"),
            (MATMUL_DW, "matmul_dw"),
            (ADAMW, "adamw"),
            (GRADNORM_SQ, "gradnorm_sq"),
            (GRAD_SCALE, "grad_scale"),
            (CLIP_COEF, "clip_coef"),
            (GRAD_SCALE_BUF, "grad_scale_buf"),
            (EMBED_TILE, "embed_tile"),
            (MATMUL_DX_REG, "matmul_dx_reg"),
            (MATMUL_DW_REG, "matmul_dw_reg"),
            (CE_STATS, "ce_stats"),
            (CE_GRAD_STATS, "ce_grad_stats"),
            (ATTN_DECODE_SCORES, "attn_decode_scores"),
            (DECODE_SOFTMAX, "decode_softmax"),
            (ATTN_DECODE_APPLY, "attn_decode_apply"),
            (KV_APPEND, "kv_append"),
            (ROPE_AT, "rope_at"),
            (SPLICE, "splice"),
            (SPLICE_BWD, "splice_bwd"),
            (ROPE2D, "rope2d"),
            (SPLICE_ADD, "splice_add"),
            (BIAS_ADD, "bias_add"),
            (BIAS_GRAD, "bias_grad"),
            (RMSNORM_ROWS, "rmsnorm_rows"),
            (GQA_SCORES_KMASK, "gqa_scores_kmask"),
            (SOFTMAX_ROWS, "softmax_rows"),
            (MATMUL_REG3, "matmul_reg3"),
            (SPLICE_ADD_OFFSET_SRC, "splice_add_offset_src"),
            (SCALE_ROW, "scale_row"),
            (RMSNORM_DX_ROWS, "rmsnorm_dx_rows"),
            (ROPE_TABLE, "rope_base_yarn"),
            (ROPE_TABLE_BWD, "rope_base_yarn_bwd"),
            (ROPE_TABLE_AT, "rope_paged_yarn"),
            (FLASH_GQA_FWD, "flash_attn_causal_gqa"),
            (FLASH_GQA_BWD_DQ, "flash_attn_causal_gqa_bwd_dq"),
            (FLASH_GQA_BWD_DKV, "flash_attn_causal_gqa_bwd_dkv"),
            (CE_VALUE_STATS_ROWS, "ce_value_stats_rows"),
            (COPY_COLS, "copy_cols"),
            (PAGED_DECODE_SCORES_BATCHED, "paged_decode_scores_batched"),
            (DECODE_SOFTMAX_BATCHED, "decode_softmax_batched"),
            (PAGED_DECODE_APPLY_BATCHED, "paged_decode_apply_batched"),
            (PAGED_FLASH_PREFILL, "paged_flash_prefill"),
            (KV_ROUNDTRIP_I8, "kv_roundtrip_i8"),
            (KV_ROUNDTRIP_FP8, "kv_roundtrip_fp8"),
        ];
        for (index, name) in named {
            assert_eq!(STATIC_PIPELINES[index].0, name, "kernel index {index}");
        }
    }

    /// Spec: a resident full fine-tune accepts the documented resident precisions. The run's `grad`/`master`/`value`
    /// govern the resident linears and tables; the norms left in the store train f32 with no master, the tables are
    /// never checked as store tensors. A state the device optimizer does not run is refused by name.
    #[test]
    fn resident_precision_governs_resident_tensors_and_leaves_the_store_f32() {
        let cfg = QwenConfig::tiny();
        let shard = Shard::whole(cfg.n_layers as usize);
        for spec in ["weights=bf16,grad=bf16,state=bf16,master=f32", "weights=bf16,state=int8", "weights=bf16"] {
            let run = model::TrainPrecision::parse(spec).unwrap();
            let store = check_resident_store_precision(&cfg, &shard, &run).unwrap_or_else(|e| panic!("{spec}: {e}"));
            assert!(!store.is_empty() && store.iter().all(|p| p.value == paramstore::precision::ValueDtype::F32 && p.master == paramstore::precision::MasterPolicy::None), "{spec}");
        }
        let err = check_resident_store_precision(&cfg, &shard, &model::TrainPrecision::parse("weights=bf16,state=log8").unwrap()).unwrap_err();
        assert!(err.contains("ln1.weight") && err.contains("Log8Block"), "{err}");
    }

    fn gpu_disabled() -> bool {
        brain_testutil::gpu_tests_skipped()
    }

    /// `b * n_heads * t * t` computed in `u32` before widening overflows at
    /// t=16384 with 16 heads; the fixed helper must widen every factor first
    /// and return the correct product at 32768, where a Qwen3-Embedding-sized
    /// context lands.
    #[test]
    fn attn_score_elems_does_not_overflow_at_32k_context() {
        let t = 32768u32;
        let n_heads = 16u32;
        let b = 1u32;
        let got = attn_score_elems(false, b, n_heads, t);
        let expect = (b as u64) * (n_heads as u64) * (t as u64) * (t as u64);
        assert_eq!(got, expect);
        assert!(got > u32::MAX as u64, "this case exists to prove the product exceeds u32 range");
    }

    #[test]
    fn attn_score_elems_decode_only_is_linear_in_context() {
        assert_eq!(attn_score_elems(true, 1, 16, 32768), 16 * 32768);
    }

    /// The streaming mmap load (`from_reader_inference`) uploads byte-identical
    /// device weights to the eager whole-model-host-map load (`Qwen::new` over
    /// `by_role("")`) - proving equivalence, not merely that it compiles. Also
    /// pins both to the source init exactly. GPU-gated (testgpu / MOE_SKIP_GPU).
    #[test]
    fn streaming_load_matches_eager() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let cfg_json = cfg.to_json();
        let init = crate::init::init_weights(&cfg, 5);
        // Persist as safetensors - flat 1-D tensors (only the values matter here).
        let tensors: Vec<(String, Vec<u64>, Vec<f32>)> =
            init.iter().map(|(n, v)| (n.clone(), vec![v.len() as u64], v.clone())).collect();
        let path = std::env::temp_dir().join(format!("qwen-stream-parity-{}.st", std::process::id()));
        let p = path.to_str().unwrap();
        checkpoint::st::save_safetensors(p, &tensors, &cfg_json, None).unwrap();

        // Eager: whole-model host map -> Qwen::new. Streaming: the `::load_inference`
        // entrypoint (opens a mmap WeightReader, uploads one tensor at a time).
        let eager = Qwen::new(cfg, 1, 8, &checkpoint::load(p).by_role(""));
        let streamed = Qwen::load_inference(p, 1, 8);

        for (name, _) in &eager.ps.params {
            assert_eq!(eager.read_weight(name), streamed.read_weight(name), "weight {name}");
            assert_eq!(&streamed.read_weight(name), &init[name], "streamed {name} vs source");
        }
        std::fs::remove_file(&path).ok();
    }

    /// [`Qwen::embed_row`] returns exactly `tok.weight`'s row `token_id` -
    /// checked directly against the whole embedding table (cheap at
    /// `QwenConfig::tiny()`'s vocab) - and does not disturb a subsequent
    /// [`Qwen::step`]'s own decode state (same hidden state whether or not
    /// `embed_row` was called first).
    #[test]
    fn embed_row_matches_the_embedding_table_and_does_not_disturb_decode_state() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let init = crate::init::init_weights(&cfg, 9);
        let d = cfg.d_model as usize;
        let table = init.get("tok.weight").expect("tiny config has an embedding table");

        let m = Qwen::new(cfg.clone(), 1, 4, &init);
        for token_id in [0u32, 1, cfg.vocab - 1] {
            let got = m.embed_row(token_id);
            let want = &table[token_id as usize * d..(token_id as usize + 1) * d];
            assert_eq!(got, want, "embed_row({token_id}) != tok.weight row {token_id}");
        }

        let a = Qwen::new(cfg.clone(), 1, 4, &init);
        let b = Qwen::new(cfg, 1, 4, &init);
        let _ = a.embed_row(0); // read-only probe; must not perturb decode state
        let hidden_a = a.step(2);
        let hidden_b = b.step(2);
        assert_eq!(hidden_a, hidden_b, "embed_row must not affect a subsequent step()'s result");
    }

    /// Writes `cfg`'s `init` to a temp `.st` file and opens a [`checkpoint::weightio::WeightReader`]
    /// on it - the fixture [`streaming_load_matches_eager`] already established
    /// for exercising the streaming (`from_reader_*`) constructors.
    fn write_reader_fixture(cfg: &QwenConfig, init: &HashMap<String, Vec<f32>>, tag: &str) -> std::path::PathBuf {
        let tensors: Vec<(String, Vec<u64>, Vec<f32>)> =
            init.iter().map(|(n, v)| (n.clone(), vec![v.len() as u64], v.clone())).collect();
        let path = std::env::temp_dir().join(format!("qwen-decode-only-{tag}-{}.st", std::process::id()));
        checkpoint::st::save_safetensors(path.to_str().unwrap(), &tensors, &cfg.to_json(), None).unwrap();
        path
    }

    /// Read `n` elements from `buf`, or `None` if that panics (out of bounds) -
    /// lets a test prove a buffer's TRUE extent (not just that it's big enough)
    /// by bracketing a read that must succeed against one that must not.
    fn try_read(gpu: &Gpu, buf: &DeviceBuffer, n: usize) -> Option<Vec<f32>> {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {})); // silence the expected panic's backtrace
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| gpu.read(buf, n)));
        std::panic::set_hook(prev);
        r.ok()
    }

    /// [`Qwen::from_reader_decode`] must build activations for one prefill
    /// chunk ([`DECODE_PREFILL_ROWS`] rows) and `scores`/`probs` at
    /// `n_heads·ctx` (NOT `n_heads·ctx²`) - the KV cache is the only
    /// ctx-scaled allocation. For each buffer, reading exactly the
    /// decode-shaped extent succeeds while reading the batched-forward
    /// (`b·t` / `ctx²`) extent is out of bounds - proving the buffer genuinely
    /// IS the smaller size, not merely that it's big enough to under-read.
    #[test]
    fn from_reader_decode_sizes_activations_by_chunk_and_scores_by_context() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny(); // n_heads=4, d_model=16
        let init = crate::init::init_weights(&cfg, 5);
        let path = write_reader_fixture(&cfg, &init, "sizes");
        // Longer than one prefill chunk, so a chunk-sized activation and a
        // ctx-sized one are told apart.
        let ctx = 2 * DECODE_PREFILL_ROWS;
        let reader = checkpoint::weightio::WeightReader::open(path.to_str().unwrap()).unwrap();
        let dec = Qwen::from_reader_decode(&reader, ctx);
        assert!(dec.decode_only);
        assert_eq!(dec.ctx_len(), ctx as usize);

        let d = cfg.d_model as usize;
        let nh = cfg.n_heads as usize;

        // Activations hold one prefill chunk: `xn1` is `[DECODE_PREFILL_ROWS, d_model]`, not `[ctx, d_model]`.
        let chunk = DECODE_PREFILL_ROWS as usize;
        assert!(try_read(&dec.gpu, &dec.layers[0].xn1, chunk * d).is_some(), "xn1 must hold one prefill chunk");
        assert!(try_read(&dec.gpu, &dec.layers[0].xn1, ctx as usize * d).is_none(), "xn1 must NOT be ctx-sized (one chunk, not n=b*t)");

        // scores/probs: `n_heads·ctx`, not `n_heads·ctx²`.
        let decode_shaped = nh * ctx as usize;
        let prefill_shaped = nh * ctx as usize * ctx as usize;
        assert!(try_read(&dec.gpu, &dec.scores, decode_shaped).is_some(), "scores must hold n_heads*ctx elements");
        assert!(try_read(&dec.gpu, &dec.scores, prefill_shaped).is_none(), "scores must NOT be n_heads*ctx^2 (the batched-forward shape)");
        assert!(try_read(&dec.gpu, &dec.layers[0].probs, decode_shaped).is_some(), "probs must hold n_heads*ctx elements");
        assert!(try_read(&dec.gpu, &dec.layers[0].probs, prefill_shaped).is_none(), "probs must NOT be n_heads*ctx^2");

        // No LM-head scratch at all (no `logits`/`d_logits`): the head is
        // applied host-side, even though this is a head-carrying (whole) shard.
        assert!(dec.head_ce.is_none(), "a decode-only build must hold no chunked-head scratch");

        // The KV cache is the one allocation that DOES scale with ctx.
        let hkv = cfg.kv_dim() as usize;
        assert!(try_read(&dec.gpu, &dec.kv_cache().k[0], ctx as usize * hkv).is_some(), "the KV cache must still be ctx-sized");

        std::fs::remove_file(&path).ok();
    }

    /// Calling a batched forward/backward entry point on a decode-only build
    /// must panic loudly (a mis-wire) rather than read/write past the smaller
    /// buffers `from_reader_decode` allocated.
    #[test]
    fn from_reader_decode_batched_entry_points_panic() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let init = crate::init::init_weights(&cfg, 6);
        let path = write_reader_fixture(&cfg, &init, "panics");
        let reader = checkpoint::weightio::WeightReader::open(path.to_str().unwrap()).unwrap();
        let dec = Qwen::from_reader_decode(&reader, 12);

        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dec.forward())).is_err(), "forward() must panic on a decode-only build");
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dec.run_forward())).is_err(), "run_forward() must panic on a decode-only build");
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dec.logits_all(&[1, 2, 3]))).is_err(), "logits_all() must panic on a decode-only build");
        std::panic::set_hook(prev);

        // The decode API itself still works (this is what the build is FOR).
        let hidden = dec.step(1);
        assert_eq!(hidden.len(), cfg.d_model as usize);

        std::fs::remove_file(&path).ok();
    }

    // ---- device LM head on the decode path ----

    /// A device GEMV reassociates the `d_model`-long reduction, so the gate is
    /// numeric, never bit-identical - and never cosine alone. Cosine is blind
    /// to a uniform scale (an RMSNorm epsilon mutation once scored a clean
    /// 1.000000 and was caught only by the magnitude term), so both must hold.
    const HEAD_COS_FLOOR: f64 = 0.999999;
    const HEAD_REL_L2_CEIL: f64 = 1e-5;

    fn gate_head(got: &[f32], want: &[f32], label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let (cos, max_abs) = brain_testutil::parity::compare(got, want);
        let rel = brain_testutil::parity::rel_l2(got, want);
        println!("{label}: cosine={cos:.9} rel_l2={rel:.3e} max_abs={max_abs:.3e}");
        assert!(cos >= HEAD_COS_FLOOR, "{label}: cosine {cos:.9} below floor {HEAD_COS_FLOOR}");
        assert!(rel <= HEAD_REL_L2_CEIL, "{label}: rel_l2 {rel:.3e} above ceiling {HEAD_REL_L2_CEIL:.0e}");
    }

    /// The host reference this whole change replaces: `logits[v] =
    /// head[v] · hidden`, exactly what every caller does today.
    fn host_head(dec: &Qwen, head: &[f32], hidden: &[f32]) -> Vec<f32> {
        model::hostmath::matvec_par(head, hidden, dec.cfg.vocab as usize, dec.cfg.d_model as usize)
    }

    /// [`Qwen::decode_logits`] must reproduce the host head every decode caller
    /// applies today, at every decode entry point (`prefill`, `step`,
    /// `step_embed`) and after an interleaved [`Qwen::embed_row`] - which must
    /// not disturb `xn_final`.
    #[test]
    fn decode_logits_matches_the_host_lm_head() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let init = crate::init::init_weights(&cfg, 11);
        let path = write_reader_fixture(&cfg, &init, "decode-logits");
        let reader = checkpoint::weightio::WeightReader::open(path.to_str().unwrap()).unwrap();
        let dec = Qwen::from_reader_decode(&reader, 12);
        let head = dec.read_weight(cfg.head_weight());

        let hidden = dec.prefill(&[PrefillInput::Token(1), PrefillInput::Token(4), PrefillInput::Token(9)]);
        gate_head(&dec.decode_logits(), &host_head(&dec, &head, &hidden), "prefill");

        for tok in [2u32, 7, 3] {
            let hidden = dec.step(tok);
            // An embedding lookup between the step and the head must be a
            // no-op for `xn_final` (the depth-decoder feedback loop in
            // `minimaxmusic3` interleaves exactly this).
            let _ = dec.embed_row(5);
            gate_head(&dec.decode_logits(), &host_head(&dec, &head, &hidden), &format!("step({tok})"));
        }

        let embed: Vec<f32> = (0..cfg.d_model).map(|i| ((i as f32) * 0.037).sin()).collect();
        let hidden = dec.step_embed(&embed);
        gate_head(&dec.decode_logits(), &host_head(&dec, &head, &hidden), "step_embed");

        std::fs::remove_file(&path).ok();
    }

    /// The tiled path is the one that matters (a real head cannot be bound
    /// whole), so it must be exercised, must be PROVEN to have dispatched, and
    /// must agree with the host to the same gate as the single-tile path.
    ///
    /// A vocab of 200 over four 64-aligned tiles puts three non-zero sliced
    /// OUTPUT bindings (word offsets 64/128/192 -> 256/512/768 bytes) through
    /// `create_bind_group`, which is exactly the validation an unaligned tiling
    /// would fail.
    #[test]
    fn the_tiled_decode_head_dispatches_per_tile_and_still_matches_the_host() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig { vocab: 200, ..QwenConfig::tiny() };
        let init = crate::init::init_weights(&cfg, 12);
        let path = write_reader_fixture(&cfg, &init, "decode-logits-tiled");
        let reader = checkpoint::weightio::WeightReader::open(path.to_str().unwrap()).unwrap();
        let dec = Qwen::from_reader_decode(&reader, 12);
        let head = dec.read_weight(cfg.head_weight());
        let tiles = [(0u32, 64u32), (64, 64), (128, 64), (192, 8)];

        let hidden = dec.step(17);
        let want = host_head(&dec, &head, &hidden);

        // The dispatch itself: one step per tile, each a real GEMM/GEMV kernel
        // - never a silent host fallback, and never the uncoalesced
        // `matmul_tile` this path deliberately does not use.
        let out = dec.decode_logits_buf();
        let steps = dec.head_steps(&out, &tiles);
        assert_eq!(steps.len(), tiles.len(), "one dispatch per vocab tile");
        let names: Vec<&str> = steps.iter().map(|s| dec.gpu.kernel_name(s.meta().expect("step meta").kernel).expect("kernel name")).collect();
        let expect = if dec.coop { "matmul_gemv" } else { "matmul_reg3" };
        assert!(names.iter().all(|n| *n == expect), "decode head dispatched {names:?}, expected all {expect:?} (coop={})", dec.coop);

        gate_head(&dec.decode_logits_tiled(&tiles), &want, "tiled head");
        // ...and the tiling the model picks for itself agrees with it.
        gate_head(&dec.decode_logits(), &want, "auto-tiled head");

        std::fs::remove_file(&path).ok();
    }

    /// Every tile boundary a sliced OUTPUT binding can land on must clear the
    /// 256-byte `min_storage_buffer_offset_alignment`, at the real
    /// `minimaxmusic3` head shape as well as at a toy budget - and the tiles
    /// must still cover the vocab exactly and stay inside the budget they were
    /// sized from.
    /// The unaligned tiling `model::block::tiles_with_budget` produces, built
    /// here rather than reached for: that function is private, and widening
    /// `model::block`'s public API to let one test see it would be the tail
    /// wagging the dog. `align_head_tiles` is a pure function of a base
    /// tiling, so feeding it one built to the same rule tests exactly what
    /// production feeds it.
    fn base_tiling(vocab: u64, d_model: u64, budget: u64) -> Vec<(u32, u32)> {
        let rows = (budget / d_model.max(1)).max(1);
        let mut out = Vec::new();
        let mut v0 = 0u64;
        while v0 < vocab {
            let cnt = rows.min(vocab - v0);
            out.push((v0 as u32, cnt as u32));
            v0 += cnt;
        }
        out
    }

    #[test]
    fn head_tiles_are_offset_aligned_and_cover_the_vocab() {
        for (vocab, d_model, budget) in [(200_000u64, 4096u64, 268_304_384u64), (151_936, 1024, 24 * 1024 * 1024), (200, 16, 1024), (23, 16, 24 * 1024 * 1024)] {
            let base = base_tiling(vocab, d_model, budget);
            let tiles = align_head_tiles(&base, vocab as u32);
            let mut next = 0u32;
            for &(v0, cnt) in &tiles {
                assert_eq!(v0, next, "vocab={vocab}: tiles must be contiguous");
                assert!(v0 % HEAD_TILE_ALIGN == 0, "vocab={vocab}: tile offset {v0} is not {HEAD_TILE_ALIGN}-row aligned");
                assert!(cnt as u64 * d_model <= budget.max(HEAD_TILE_ALIGN as u64 * d_model), "vocab={vocab}: tile of {cnt} rows exceeds the budget");
                next += cnt;
            }
            assert_eq!(next as u64, vocab, "vocab={vocab}: tiles must cover the vocab exactly");
        }
    }

    /// REGRESSION (CPU-backend JIT dispatch segfault): a
    /// decode token id the checkpoint's embedding table doesn't cover (a
    /// checkpoint/tokenizer vocab mismatch - e.g. a real BPE tokenizer's
    /// `<|im_start|>`-class special token fed to a tiny synthetic checkpoint)
    /// used to reach `EMBED`'s unchecked `emb[tokens[t]*d_model+c]` gather and
    /// read arbitrarily far out of bounds - 100% reproducible SIGSEGV on the
    /// CPU JIT backend (no bounds checks on a value read FROM a buffer, only
    /// on the invocation index), silently wrong on GPU. Must now be a clean,
    /// catchable panic naming the offending id, on every backend.
    #[test]
    fn step_rejects_a_token_id_outside_the_vocab() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny(); // vocab 23
        let init = crate::init::init_weights(&cfg, 9);
        let path = write_reader_fixture(&cfg, &init, "vocab-guard");
        let reader = checkpoint::weightio::WeightReader::open(path.to_str().unwrap()).unwrap();
        let dec = Qwen::from_reader_decode(&reader, 12);

        // The real Qwen3 tokenizer's `<|im_start|>` id - exactly what a
        // checkpoint/tokenizer mismatch fed into the crash.
        let out_of_vocab = 151644u32;
        assert!(out_of_vocab as usize >= cfg.vocab as usize);

        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dec.step(out_of_vocab)));
        std::panic::set_hook(prev);
        let err = res.expect_err("step() must panic on an out-of-vocab token, not read out of bounds");
        let msg = err.downcast_ref::<String>().map(String::as_str).or_else(|| err.downcast_ref::<&str>().copied()).unwrap_or_default();
        assert!(msg.contains("151644") && msg.contains("vocab"), "panic message should name the id and 'vocab': {msg:?}");

        // A valid token id right at the vocab boundary still works normally.
        let hidden = dec.step(cfg.vocab - 1);
        assert_eq!(hidden.len(), cfg.d_model as usize);

        std::fs::remove_file(&path).ok();
    }

    /// Sibling of [`step_rejects_a_token_id_outside_the_vocab`] for the
    /// batched-forward path (`set_batch` → `embed_tile.wgsl`): that kernel
    /// tile-gates its own reads so an out-of-vocab id can't OOB-read the way
    /// the single-token `EMBED` kernel could, but it silently leaves the
    /// position's embedding row un-written (stale/garbage) - a correctness
    /// bug, not a crash. Must also fail loudly instead.
    #[test]
    fn logits_all_rejects_a_token_id_outside_the_vocab() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let init = crate::init::init_weights(&cfg, 10);
        let model = Qwen::new(cfg.clone(), 1, 16, &init);

        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| model.logits_all(&[1, 2, 151644])));
        std::panic::set_hook(prev);
        let err = res.expect_err("logits_all() must panic on an out-of-vocab token");
        let msg = err.downcast_ref::<String>().map(String::as_str).or_else(|| err.downcast_ref::<&str>().copied()).unwrap_or_default();
        assert!(msg.contains("151644") && msg.contains("vocab"), "panic message should name the id and 'vocab': {msg:?}");
    }

    /// Every kernel this model can dispatch has a cost formula - pins the
    /// FLOP/OPS accounting against silent drift when `pipelines()` grows.
    #[test]
    fn pipelines_fully_costed() {
        for (name, _) in pipelines() {
            assert!(
                gpu_core::cost::covers(name),
                "kernel '{name}' has no formula in gpu_core::cost::kernel_cost; \
                 add one (its dispatches would otherwise be reported UNCOVERED)"
            );
        }
    }

    /// `pipelines()` (the list `self.ops` is built from, via `Gpu::share` -
    /// see that function's own doc comment) against `model::ops::
    /// REQUIRED_KERNELS` - a pure name-set comparison, no `Gpu`/GPU device
    /// required. Catches drift at `cargo test` time; the same class of bug
    /// `qwen3::serve::ops_kernel_list` had (15 kernels short of
    /// `REQUIRED_KERNELS`), which only surfaced on a live server's first
    /// real request rather than here.
    #[test]
    fn pipelines_has_every_kernel_ops_new_requires() {
        model::ops::assert_training_kernel_list_complete(pipelines());
    }

    /// `step_embed` must be indistinguishable from `step`: feeding token t's
    /// own embedding row produces the identical hidden state. This is the seam
    /// a VLM front-end trusts when it interleaves image rows with text tokens.
    #[test]
    fn step_embed_matches_step() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let w = crate::init::init_weights(&cfg, 7);
        let m = Qwen::new(cfg.clone(), 1, 16, &w);
        let prompt = [1u32, 5, 3, 9];
        m.reset_cache();
        let mut via_step = Vec::new();
        for &t in &prompt {
            via_step = m.step(t);
        }
        let emb = m.read_weight("tok.weight");
        let d = cfg.d_model as usize;
        let m2 = Qwen::new(cfg, 1, 16, &w);
        m2.reset_cache();
        let mut via_embed = Vec::new();
        for &t in &prompt {
            via_embed = m2.step_embed(&emb[t as usize * d..(t as usize + 1) * d]);
        }
        assert_eq!(via_step, via_embed, "an embedding row must be a perfect stand-in for its token");
    }

    /// `encode_hidden`/`encode_hiddens` on a [`Qwen::new_shard_dt_decode`]
    /// (`decode_only`) build must agree with the batched-forward path a
    /// [`Qwen::new`] build takes for the SAME weights - the whole point of
    /// [`Qwen::encode_hidden_via_steps`] is that a caller sees no difference,
    /// only a smaller resident model. Caught for real: a `decode_only` Qwen3-VL
    /// text encoder (MiniMax-H3's, built to fit host memory) panicked calling
    /// `encode_hidden` at all, since the un-gated original always called
    /// `forward_steps`, which refuses outright on a `decode_only` build.
    ///
    /// Relative-error tolerance, not bit-exact (matches this file's own
    /// `new_shard_i8` parity tests' style): the incremental per-step
    /// attention accumulates its softmax/weighted-sum in a different order
    /// than the batched kernel's one-shot reduction over the whole sequence,
    /// so the two are numerically equivalent, not bit-identical, even both
    /// at fp32.
    #[test]
    fn encode_hidden_on_a_decode_only_build_matches_the_batched_forward() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let w = crate::init::init_weights(&cfg, 11);
        let tokens = [1u32, 5, 3, 9, 2];
        let layer = cfg.n_layers as usize - 1;
        let rel_err = |a: &[f32], b: &[f32]| -> f32 {
            let err: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
            let norm: f32 = a.iter().map(|v| v * v).sum::<f32>().sqrt();
            err / norm.max(1e-12)
        };

        let batched = Qwen::new(cfg.clone(), 1, 16, &w);
        let want = batched.encode_hidden(&tokens, layer);

        let decode = Qwen::new_shard_dt_decode(cfg.clone(), 16, &w, Shard::whole(cfg.n_layers as usize), Dtype::F32);
        let got = decode.encode_hidden(&tokens, layer);
        assert!(rel_err(&got, &want) < 1e-4, "decode_only encode_hidden must match the batched forward: rel_err {}", rel_err(&got, &want));

        // encode_hiddens (multi-layer) must agree too, and at every layer
        // requested in one call, not just the last one.
        let layers = [0usize, cfg.n_layers as usize / 2, cfg.n_layers as usize - 1];
        let want_multi = batched.encode_hiddens(&tokens, &layers);
        let got_multi = decode.encode_hiddens(&tokens, &layers);
        for (l, (g, w)) in layers.iter().zip(got_multi.iter().zip(&want_multi)) {
            assert!(rel_err(g, w) < 1e-4, "layer {l}: decode_only encode_hiddens must match the batched forward: rel_err {}", rel_err(g, w));
        }
    }

    /// Int8 KV decode (the packed GEMV at m=1) must track the fp32 KV decode
    /// within honest quantisation noise: a scale-handling bug is O(1) relative
    /// error, group-wise int8 noise is well under the 10% gate.
    #[test]
    fn int8_kv_decode_tracks_fp32() {
        if gpu_disabled() {
            return;
        }
        // `tiny_i8`, not `tiny`: the int8 tier scales per 32-element group of
        // each linear's contraction axis (see that constructor's own doc).
        let cfg = QwenConfig::tiny_i8();
        let w = crate::init::init_weights(&cfg, 7);
        let f = Qwen::new(cfg.clone(), 1, 16, &w);
        let q = Qwen::new_shard_i8(cfg.clone(), 1, 16, &w, model::shard::Shard::whole(cfg.n_layers as usize));
        f.reset_cache();
        q.reset_cache();
        let (mut hf, mut hq) = (Vec::new(), Vec::new());
        for &t in &[1u32, 5, 3, 9, 2, 7] {
            hf = f.step(t);
            hq = q.step(t);
        }
        let err: f32 = hf.iter().zip(&hq).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
        let norm: f32 = hf.iter().map(|v| v * v).sum::<f32>().sqrt();
        let rel = err / norm.max(1e-12);
        assert!(rel < 0.10, "int8 KV decode diverged from fp32: rel L2 {rel:.4}");
        // `linear_weight_bytes` must account for the tier it actually got: a
        // quarter of fp32 for the packed weights, plus the `[n, k/32]` f32
        // group scale int8 (unlike f16) also has to keep resident.
        if q.linear_dtype() == Some(Dtype::I8) {
            let scales: u64 = crate::q8::Q8::LINEARS
                .iter()
                .map(|leaf| {
                    let (n, k) = dims_of(&cfg, leaf);
                    model::int8::scale_len(n as usize, k as usize) as u64
                })
                .sum::<u64>()
                * cfg.n_layers as u64;
            assert_eq!(q.linear_weight_bytes(), f.linear_weight_bytes() / 4 + scales * 4, "int8 resident linear bytes");
        }
    }

    /// `(n_out, k_in)` of one per-layer linear leaf - the test-side mirror of
    /// `new_impl`'s own `dims` closure, for sizing assertions.
    fn dims_of(cfg: &QwenConfig, leaf: &str) -> (u32, u32) {
        let (d, hq, hkv, ff) = (cfg.d_model, cfg.q_dim(), cfg.kv_dim(), cfg.d_ff);
        match leaf {
            "attn.wq.weight" => (hq, d),
            "attn.wk.weight" | "attn.wv.weight" => (hkv, d),
            "attn.wo.weight" => (d, hq),
            "mlp.gate.weight" | "mlp.up.weight" => (ff, d),
            "mlp.down.weight" => (d, ff),
            other => panic!("unexpected linear leaf {other}"),
        }
    }

    /// Cosine similarity and relative L2 of `a` against the reference `b`.
    /// Both, never cosine alone: cosine is scale-invariant, so a uniformly
    /// mis-scaled output still scores 1.0 - the house rule this repo's other
    /// parity gates (`sdxlunet`, `controlnet`, ...) follow.
    fn cos_rel(a: &[f32], b: &[f32]) -> (f64, f64) {
        assert_eq!(a.len(), b.len(), "cos_rel: length mismatch");
        let (mut dot, mut na, mut nb, mut de) = (0f64, 0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            let (x, y) = (*x as f64, *y as f64);
            dot += x * y;
            na += x * x;
            nb += y * y;
            de += (x - y) * (x - y);
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-30), de.sqrt() / nb.sqrt().max(1e-30))
    }

    /// Every kernel NAME the recorded step list `steps` dispatches on `m`'s
    /// device, in order.
    fn kernel_names(m: &Qwen, steps: &[Step]) -> Vec<String> {
        steps
            .iter()
            .filter_map(|s| s.meta())
            .filter_map(|meta| m.gpu().kernel_name(meta.kernel))
            .map(|n| n.to_string())
            .collect()
    }

    /// A **half-precision STORAGE tier** (`new_shard_dt(.., Dtype::F16 |
    /// Dtype::BF16)`) against the fp32 build, at one model shape. Returns the
    /// distinct `#w=<tag>` kernel names the batched forward dispatched, or
    /// `None` when the device has no such storage path at all (a skip,
    /// already reported), paired with this
    /// device's `workgroup_reductions` capability (which is what decides
    /// WHICH f16 kernel the selector can reach - see the caller).
    ///
    /// Three things are asserted, and the FIRST is what makes the other two
    /// mean anything:
    ///
    /// 1. **The tier really dispatched.** `linear_dtype()` must report `F16`
    ///    AND the recorded batched forward must contain real `#w=f16` kernel
    ///    dispatches - one per per-layer linear - while the fp32 build
    ///    contains none. A silent demotion to fp32 would make a closeness
    ///    check pass while proving nothing; it is accepted ONLY when the
    ///    device genuinely reports no f16 storage path (the same "a fallback
    ///    must imply a missing capability" shape
    ///    `serve::tests::int8_weights_track_fp32` uses for int8).
    /// 2. **Numerics.** f16 storage is LOSSY: binary16 has a 10-bit explicit
    ///    mantissa, so round-to-nearest costs each weight a relative error of
    ///    up to 2^-11 = 4.9e-4. Sign-random accumulation over K keeps a dot
    ///    product at that same relative order rather than growing it, and the
    ///    RMSNorm in front of every projection re-normalizes the stream each
    ///    layer, so the end-to-end error stays within a small multiple of the
    ///    per-weight bound. The gate is **cosine >= 0.9999 and rel_l2 <=
    ///    5e-3** - ~10x headroom over that 4.9e-4 bound (enough to absorb the
    ///    depth factor and a different GEMM reduction order between the two
    ///    kernels), while any REAL defect in this tier - a mis-decoded
    ///    exponent bias, a swapped hi/lo half, packed words read as raw f32 -
    ///    is an O(1) error, orders of magnitude clear of it. bf16 keeps only
    ///    7 mantissa bits, so its bound scales to 4e-2 by the same rule (see
    ///    `rel_max`). Checked on both
    ///    the batched forward and the KV-cache decode (m = 1), which dispatch
    ///    DIFFERENT f16 kernel variants.
    /// 3. **The tier pays for itself**: the resident linear bytes must halve.
    fn half_tier_gate(cfg: QwenConfig, t: u32, toks: &[u32], dt: Dtype) -> Option<(Vec<String>, bool)> {
        type Supported = fn(&gpu_core::NumericSupport) -> bool;
        // `rel_max` is 10x the tier's own worst-case per-weight relative
        // rounding error (2^-(mantissa_bits+1)): f16 keeps 10 explicit
        // mantissa bits -> 4.9e-4 -> 5e-3, bf16 only 7 -> 3.9e-3 -> 4e-2.
        // See this function's doc comment for why 10x is the right headroom.
        let (tag, rel_max, supported): (&str, f64, Supported) = match dt {
            Dtype::F16 => ("#w=f16", 5e-3, |n| n.f16 || n.f16_storage),
            Dtype::BF16 => ("#w=bf16", 4e-2, |n| n.bf16 || n.bf16_storage),
            other => panic!("half_tier_gate: {other:?} is not a half-precision storage tier"),
        };
        let w = crate::init::init_weights(&cfg, 7);
        let whole = model::shard::Shard::whole(cfg.n_layers as usize);
        let f32m = Qwen::new_shard(cfg.clone(), 1, t, &w, false, whole.clone());
        let tierm = Qwen::new_shard_dt(cfg.clone(), 1, t, &w, whole, dt);

        // (1) The requested tier must be what is actually resident.
        let got = tierm.linear_dtype().expect("a whole-model build owns every layer's linears");
        if got != dt {
            let n = &tierm.gpu().caps().numeric;
            assert!(
                !supported(n),
                "device reports {dt:?} storage support ({n:?}) but the build demoted the \
                 weights to {got:?} - a silent fp32 fallback on capable hardware is exactly what this \
                 test exists to catch"
            );
            brain_testutil::skip_unavailable(&format!("{dt:?} storage comparison: device has no {dt:?} weight path"));
            return None;
        }

        // ... and the recorded forward must really run the packed-f16 kernels.
        let want = 7 * cfg.n_layers as usize;
        let fwd_names = kernel_names(&tierm, tierm.fwd_steps());
        let dispatched: Vec<String> = fwd_names.iter().filter(|n| n.ends_with(tag)).cloned().collect();
        assert_eq!(
            dispatched.len(),
            want,
            "expected one `{tag}` dispatch per per-layer linear ({want}), got {} in {fwd_names:?}",
            dispatched.len()
        );
        let f32_names = kernel_names(&f32m, f32m.fwd_steps());
        assert!(
            !f32_names.iter().any(|n| n.contains("#w=")),
            "the fp32 build must dispatch no packed-storage kernel at all: {f32_names:?}"
        );
        // The m=1 KV-cache decode is a SEPARATE step list and a different
        // kernel variant - cover it too, or half the tier stays unproven.
        // A bf16 linear at one row reads through the dense bf16 GEMV
        // (`matmul_bf16_gemv`), which decodes the packed weight itself.
        let dec_names = kernel_names(&tierm, &tierm.decode_steps(Some(1), 0, None, None));
        let tier_dispatch = |n: &&String| n.ends_with(tag) || (dt == Dtype::BF16 && n.starts_with("matmul_bf16_gemv"));
        assert_eq!(
            dec_names.iter().filter(tier_dispatch).count(),
            want,
            "the KV-cache decode path must dispatch {dt:?} too: {dec_names:?}"
        );
        tierm.reset_cache();

        // (2) Numerics: batched forward (logits) and KV-cache decode (hidden).
        let (cos_l, rel_l) = cos_rel(&tierm.logits_all(toks), &f32m.logits_all(toks));
        f32m.reset_cache();
        tierm.reset_cache();
        let (mut hf, mut h16) = (Vec::new(), Vec::new());
        for &tok in &toks[..toks.len() / 2] {
            hf = f32m.step(tok);
            h16 = tierm.step(tok);
        }
        let (cos_h, rel_h) = cos_rel(&h16, &hf);
        let d = cfg.d_model;
        println!(
            "{dt:?} vs f32 (d_model {d}, m {t}): logits cos {cos_l:.10} rel_l2 {rel_l:.3e} | decode hidden cos {cos_h:.10} rel_l2 {rel_h:.3e}"
        );
        for (what, cos, rel) in [("logits", cos_l, rel_l), ("decode hidden", cos_h, rel_h)] {
            assert!(cos >= 0.9999, "{dt:?} {what} cosine {cos:.10} below the 0.9999 floor");
            assert!(rel <= rel_max, "{dt:?} {what} rel_l2 {rel:.3e} above the {rel_max:.0e} bound");
        }

        // (3) Half the bytes - the whole point of the tier.
        let (b32, b16) = (f32m.linear_weight_bytes(), tierm.linear_weight_bytes());
        println!("linear weight bytes: fp32 {b32} -> {dt:?} {b16}");
        assert_eq!(b16 * 2, b32, "{dt:?} linears must be exactly half of fp32 ({b16} vs {b32})");

        let mut distinct: Vec<String> = dispatched;
        distinct.sort();
        distinct.dedup();
        Some((distinct, tierm.gpu.caps().workgroup_reductions))
    }

    /// A deliberately WIDE tiny config: `n >= select::GEMM_TILE_MIN_COLS`
    /// (128) on 5 of the 7 projections and a row count above
    /// `DECODE_REGIME_MAX_ROWS` (32), which is what makes the selector reach
    /// for `KernelVariant::RegisterTiled` - a physically DIFFERENT f16 kernel
    /// (`matmul_reg3#w=f16`) from the one `QwenConfig::tiny()`'s narrow
    /// projections take. `wk`/`wv` stay at n = 64 on purpose, so one run
    /// covers both the tiled and the narrow kernel.
    fn tile_shaped_cfg() -> QwenConfig {
        QwenConfig {
            vocab: 32,
            block_size: 64,
            n_layers: 2,
            d_model: 128,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 32,
            d_ff: 256,
            max_position_embeddings: 64,
            ..QwenConfig::tiny()
        }
    }

    /// See [`f16_tier_gate`] for what is asserted. Run at TWO shapes, because
    /// the tier is not one kernel: a narrow/decode-shaped GEMM and a
    /// tile-shaped one bind to different physical `#w=f16` kernels, and the
    /// packed-word decode has to be right in every one of them.
    #[test]
    fn f16_storage_tier_tracks_fp32_and_really_dispatches_f16_kernels() {
        if gpu_disabled() {
            return;
        }
        let narrow: Vec<u32> = vec![1, 5, 3, 9, 2, 7, 11, 4, 0, 13, 6, 8];
        let Some((narrow_kernels, coop)) = half_tier_gate(QwenConfig::tiny(), 16, &narrow, Dtype::F16) else {
            return; // no f16 storage path on this device (already reported)
        };
        let cfg = tile_shaped_cfg();
        let wide: Vec<u32> = (0..cfg.block_size).map(|i| i * 7 % cfg.vocab).collect();
        let (wide_kernels, _) = half_tier_gate(cfg, 64, &wide, Dtype::F16).expect("f16 availability cannot change mid-test");
        println!("f16 kernels dispatched: narrow {narrow_kernels:?}, wide {wide_kernels:?}");

        // Which variant each shape lands on is the SELECTOR's business, but
        // the split is a device-capability fact, and asserting it is what
        // keeps this from silently degenerating into "one kernel, tested
        // twice". `matmul_gemv`/`matmul_reg3` both stage their tile behind a
        // `workgroupBarrier()`, so a backend without `workgroup_reductions`
        // (the CPU JIT) legitimately runs everything on the reference kernel.
        let all: Vec<&String> = narrow_kernels.iter().chain(&wide_kernels).collect();
        assert!(
            all.iter().all(|n| ["matmul#w=f16", "matmul_gemv#w=f16", "matmul_reg3#w=f16"].contains(&n.as_str())),
            "unexpected f16 kernel name among {all:?}"
        );
        if coop {
            assert!(
                wide_kernels.iter().any(|n| n == "matmul_reg3#w=f16"),
                "a device with workgroup reductions must reach the register-tiled f16 kernel at these \
                 shapes, got {wide_kernels:?}"
            );
        } else {
            assert!(
                all.iter().all(|n| n.as_str() == "matmul#w=f16"),
                "without workgroup reductions every f16 dispatch must be the reference kernel: {all:?}"
            );
        }
    }

    /// The SAME gate at [`Dtype::BF16`] - not because bf16 is this phase's
    /// deliverable, but because `new_shard_dt` claims to be genuinely
    /// dtype-parameterised rather than an f16 special case, and a claim that
    /// nothing exercises rots. One shape is enough: what differs between the
    /// two tiers is only which packed decode expression
    /// `kernels::template::dtype_variant` substituted, not the model-side
    /// plumbing this test covers.
    #[test]
    fn bf16_storage_tier_is_the_same_one_implementation() {
        if gpu_disabled() {
            return;
        }
        let toks: Vec<u32> = vec![1, 5, 3, 9, 2, 7, 11, 4, 0, 13, 6, 8];
        let Some((kernels, _)) = half_tier_gate(QwenConfig::tiny(), 16, &toks, Dtype::BF16) else {
            return; // no bf16 storage path on this device (already reported)
        };
        assert!(
            kernels.iter().all(|n| n.ends_with("#w=bf16")),
            "every dispatched tier kernel must be a bf16 variant: {kernels:?}"
        );
    }

    #[test]
    fn param_list_shapes_and_tied_head() {
        let cfg = QwenConfig::tiny(); // v23 d16 L2 nh4 nkv2 hd8 ff32 tied
        let m: HashMap<_, _> = cfg.param_list().into_iter().collect();
        assert_eq!(m["tok.weight"], 23 * 16);
        assert_eq!(m["blocks.0.attn.wq.weight"], (4 * 8) * 16); // Hq x d
        assert_eq!(m["blocks.0.attn.wk.weight"], (2 * 8) * 16); // Hkv x d
        assert_eq!(m["blocks.0.attn.q_norm.weight"], 8); // head_dim
        assert_eq!(m["blocks.1.attn.wo.weight"], 16 * (4 * 8)); // d x Hq
        assert_eq!(m["blocks.0.mlp.gate.weight"], 32 * 16);
        assert_eq!(m["blocks.0.mlp.down.weight"], 16 * 32);
        // tied head: no separate lm_head tensor.
        assert!(!m.contains_key("lm_head.weight"));
    }

    #[test]
    fn config_json_roundtrip() {
        let cfg = QwenConfig::qwen3_0_6b();
        let back = QwenConfig::from_json(&cfg.to_json());
        assert_eq!(back.vocab, 151936);
        assert_eq!(back.n_kv_heads, 8);
        assert_eq!(back.head_dim, 128);
        assert_eq!(back.group(), 2);
        assert!((back.rope_theta - 1.0e6).abs() < 1.0);
        assert!(back.tie_embeddings);
    }

    /// A model's head tiling is decided when it is built, together with the
    /// scratch the tiled passes need; changing the tile budget afterwards (a
    /// test hook another test may set at any moment) must not re-tile a model
    /// already built, whose graphs are recorded again for other lengths.
    #[test]
    fn a_built_model_keeps_its_head_tiling_when_the_tile_budget_changes() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let init = crate::init::init_weights(&cfg, 7);
        let model = Qwen::new(cfg.clone(), 1, 8, &init);
        let tokens = [1u32, 5, 9, 2];
        let before = model.logits_all(&tokens);
        // A budget that would split this head into several tiles, in force on
        // this thread only: a process-wide variable would re-tile every other
        // test's model mid-run.
        let after = ::model::block::with_tile_budget_words(cfg.vocab as u64 * cfg.d_model as u64 / 3, || model.logits_all(&tokens));
        assert_eq!(before, after, "the built model's head did not change with the budget");
    }

    #[test]
    fn forward_finite_and_deterministic() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let init = crate::init::init_weights(&cfg, 7);
        let model = Qwen::new(cfg, 2, 8, &init);
        let x: Vec<u32> = (0..16).map(|i| (i * 3 % 23) as u32).collect();
        let y: Vec<u32> = (0..16).map(|i| ((i * 3 + 1) % 23) as u32).collect();
        model.set_batch(&x, &y);
        let l1 = model.forward();
        let l2 = model.forward();
        assert!(l1.is_finite() && l1 > 0.0, "loss {l1}");
        assert!((l1 - l2).abs() < 1e-6, "not deterministic");
        assert!(l1 < 2.0 * (23f32).ln(), "loss implausibly large: {l1}");
    }

    #[test]
    fn batch_token_logprobs_matches_oracle_with_ignore() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let init = crate::init::init_weights(&cfg, 13);
        // b=1: `logprobs::token_logprobs`'s oracle path goes through
        // `Qwen::logits_all`, which requires a single-sequence instance.
        let model = Qwen::new(cfg, 1, 8, &init);
        let x: Vec<u32> = (0..8).map(|i| (i * 5 % 23) as u32).collect();
        let mut y: Vec<u32> = (0..8).map(|i| ((i * 5 + 1) % 23) as u32).collect();
        y[2] = model::IGNORE;
        y[5] = model::IGNORE;
        model.set_batch(&x, &y);
        model.forward();
        let fast = model::Model::token_objectives(&model).expect("qwen3 exposes token objectives").batch_token_logprobs();
        // `logits_all` resets the batch as a side effect (its own doc
        // comment says so), so call the oracle AFTER capturing `fast`.
        let oracle = model::logprobs::token_logprobs(&model, &x, &y).expect("qwen3 has a token head");
        assert_eq!(fast.len(), oracle.len());
        for (i, (&f, &o)) in fast.iter().zip(&oracle).enumerate() {
            if y[i] == model::IGNORE {
                assert_eq!(f, 0.0, "position {i}: fast path should read 0.0 at IGNORE");
                assert_eq!(o, 0.0, "position {i}: oracle should read 0.0 at IGNORE");
            }
            assert!((f - o).abs() < 1e-5, "position {i}: fast={f} oracle={o} disagree");
        }
    }

    #[test]
    fn one_overfit_run_reduces_loss() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let init = crate::init::init_weights(&cfg, 11);
        let model = Qwen::new(cfg, 2, 8, &init);
        let x: Vec<u32> = (0..16).map(|i| (i * 7 % 23) as u32).collect();
        let y: Vec<u32> = (0..16).map(|i| ((i * 7 + 1) % 23) as u32).collect();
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
        assert!(after < before, "overfit did not reduce loss: {before} -> {after}");
    }
}

#[cfg(test)]
mod kv_tests {
    use super::*;
    use data::rng::Rng;
    use std::collections::HashMap;

    fn gpu_disabled() -> bool {
        brain_testutil::gpu_tests_skipped()
    }

    fn maxabs(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
    }

    /// An inference build routes its batched attention to the flash kernels
    /// wherever the device runs them (no `[H,T,T]` slab), and the result equals
    /// the materialised chain's: the padded-key-mask forward with every key live
    /// is the same causal attention on the chain. On a device without the flash
    /// kernels (the CPU JIT) both runs take the chain and the test only pins
    /// the routing decision.
    #[test]
    fn inference_flash_forward_matches_the_materialised_chain() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let n_layers = cfg.n_layers as usize;
        let head_dim = cfg.head_dim;
        let v = cfg.vocab as u64;
        let mut rng = Rng::new(data::rng::random_seed());
        let map: HashMap<String, Vec<f32>> = cfg
            .param_list()
            .into_iter()
            .map(|(name, count)| {
                let gain = name == "norm.weight" || name.ends_with("ln1.weight") || name.ends_with("ln2.weight") || name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight");
                let val = if gain { vec![1.0f32; count] } else { (0..count).map(|_| rng.next_gaussian() as f32 * 0.08).collect() };
                (name, val)
            })
            .collect();
        let tokens: Vec<u32> = (0..8).map(|_| (rng.next_u64() % v) as u32).collect();
        let model = Qwen::new_shard_dt(cfg, 1, 8, &map, Shard::whole(n_layers), Dtype::F32);
        assert_eq!(model.flash.is_some(), block::FlashGqaIds::supported(&model.gpu, head_dim), "an inference build takes the flash path exactly where the device supports it");

        let flash = model.encode_hiddens(&tokens, &[n_layers]).swap_remove(0);
        model.arm_pad_kmask(&tokens, tokens.len());
        let chain = model.encode_hiddens(&tokens, &[n_layers]).swap_remove(0);
        model.disarm_kmask();
        let scale = chain.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-6);
        let worst = flash.iter().zip(&chain).map(|(a, b)| (a - b).abs() / scale).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "flash forward differs from the chain by {worst} of the largest activation");
    }

    /// The incremental KV-cache `step` must reproduce the `O(T²)` full-recompute
    /// (`logits_all`) for every prefix - the cache is algebraically exact, same
    /// engine, same weights, so any difference is only attention reduction order.
    /// Runs on GPU and (with `BRAIN_DEVICE=cpu`) the wgsl-cpu JIT; both must pass.
    #[test]
    fn kv_step_matches_full_recompute() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny(); // v23 d16 L2 GQA 4/2 hd8 ff32 tied
        let d = cfg.d_model as usize;
        let v = cfg.vocab as usize;
        let max_t = 8u32;
        let seq = 6usize;
        let mut rng = Rng::random();

        // Random decoder weights; RMSNorm/QK-norm gains at 1 (as init_weights does),
        // other linears + the tied embedding table Normal(0, 0.08).
        let mut map: HashMap<String, Vec<f32>> = HashMap::new();
        for (name, count) in cfg.param_list() {
            let val = if name == "norm.weight"
                || name.ends_with("ln1.weight")
                || name.ends_with("ln2.weight")
                || name.ends_with("q_norm.weight")
                || name.ends_with("k_norm.weight")
            {
                vec![1.0f32; count]
            } else {
                (0..count).map(|_| rng.next_gaussian() as f32 * 0.08).collect()
            };
            map.insert(name, val);
        }
        let model = Qwen::new(cfg, 1, max_t, &map);

        // A random token sequence within the tiny vocab.
        let tokens: Vec<u32> = (0..seq).map(|_| (rng.next_u64() % v as u64) as u32).collect();

        // Incremental: feed one token at a time through the KV cache, apply the tied
        // head on the host to get each new token's logits.
        model.reset_cache();
        let tok_w = model.read_weight("tok.weight"); // [v, d]
        let inc_logits: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&tid| {
                let hidden = model.step(tid); // [d], final-norm hidden
                (0..v)
                    .map(|row| {
                        let wr = &tok_w[row * d..(row + 1) * d];
                        wr.iter().zip(&hidden).map(|(a, b)| a * b).sum::<f32>()
                    })
                    .collect()
            })
            .collect();

        // Reference: full recompute of each prefix; compare the last row's logits.
        let mut worst = 0.0f32;
        for i in 0..seq {
            let full = model.logits_all(&tokens[..i + 1]); // [(i+1)*v]
            let ref_last = &full[i * v..(i + 1) * v];
            let err = maxabs(&inc_logits[i], ref_last);
            worst = worst.max(err);
            assert!(err < 2e-3, "prefix {i}: KV step vs full recompute maxabs={err}");
        }
        println!("kv_step_matches_full_recompute: worst maxabs over {seq} prefixes = {worst:e}");
    }

    /// [`kv_step_matches_full_recompute`], but M-RoPE: `step_mrope`'s
    /// per-step 1-row table must reproduce `enable_mrope`'s whole-sequence
    /// batched forward for every prefix, exactly as the plain (analytic)
    /// case above does. Positions are a synthetic multimodal-splice-shaped
    /// sequence (T=H=W plain text, THEN a block with varying H/W simulating
    /// an image, THEN more plain text) -- NOT computed via
    /// `qwen3vl::mrope::get_rope_index_multi`/`mrope_tables` (this crate does
    /// not depend on `qwenvl` -- `qwenvl` depends on `qwen`, the other
    /// direction), but via the identical formula, inlined: `qwen3::Qwen`'s
    /// M-RoPE API (`enable_mrope`/`write_mrope_tables`/`step_mrope`) only
    /// ever consumes cos/sin tables, never derives positions itself, so this
    /// test only needs to prove that consumption is correct, not re-test
    /// `mrope_tables`' own formula (covered by `qwenvl`'s own tests).
    #[test]
    fn mrope_step_matches_full_recompute() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let d = cfg.d_model as usize;
        let v = cfg.vocab as usize;
        let half = (cfg.head_dim / 2) as usize;
        let theta = cfg.rope_theta;
        let max_t = 8u32;
        let seq = 6usize;
        let mut rng = Rng::random();

        let mut map: HashMap<String, Vec<f32>> = HashMap::new();
        for (name, count) in cfg.param_list() {
            let val = if name == "norm.weight" || name.ends_with("ln1.weight") || name.ends_with("ln2.weight") || name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight") {
                vec![1.0f32; count]
            } else {
                (0..count).map(|_| rng.next_gaussian() as f32 * 0.08).collect()
            };
            map.insert(name, val);
        }
        let mut model = Qwen::new(cfg, 1, max_t, &map);
        model.enable_mrope();

        let tokens: Vec<u32> = (0..seq).map(|_| (rng.next_u64() % v as u64) as u32).collect();

        // Synthetic 3-axis positions: rows 0-1 plain text (T=H=W), rows 2-3
        // an "image" (T pinned, H/W vary -- the shape a real vision splice
        // produces), rows 4-5 plain text again, continuing the T axis past
        // the image block -- mirrors get_rope_index_multi's own documented
        // shape without importing it.
        let positions: Vec<[u32; 3]> = vec![[0, 0, 0], [1, 1, 1], [2, 0, 0], [2, 1, 1], [3, 3, 3], [4, 4, 4]];
        assert_eq!(positions.len(), seq);

        // mrope_section = [half/2, half/4, half/4]-ish split (T/H/W channel
        // counts summing to `half`) -- any real split works; this is the
        // same axis_map qwen3vl::mrope::axis_map builds, inlined.
        let section = [half / 2, half / 4, half - half / 2 - half / 4];
        let axis_of = |d: usize| -> usize {
            if d < section[0] {
                0
            } else if d < section[0] + section[1] {
                1
            } else {
                2
            }
        };
        let head_dim = model.cfg.head_dim;
        let table_row = |pos: [u32; 3]| -> (Vec<f32>, Vec<f32>) {
            let mut cos = vec![0f32; half];
            let mut sin = vec![0f32; half];
            for dd in 0..half {
                let inv_freq = theta.powf(-2.0 * dd as f32 / head_dim as f32);
                let angle = pos[axis_of(dd)] as f32 * inv_freq;
                cos[dd] = angle.cos();
                sin[dd] = angle.sin();
            }
            (cos, sin)
        };

        // Reference: whole-sequence table, one batched forward.
        let (mut whole_cos, mut whole_sin) = (Vec::with_capacity(seq * half), Vec::with_capacity(seq * half));
        for &p in &positions {
            let (c, s) = table_row(p);
            whole_cos.extend(c);
            whole_sin.extend(s);
        }
        model.write_mrope_tables(&whole_cos, &whole_sin);
        let full = model.logits_all(&tokens);

        // Incremental: one step_mrope call per token, per-step 1-row table.
        model.reset_cache();
        let tok_w = model.read_weight("tok.weight");
        let mut worst = 0.0f32;
        for (i, &tid) in tokens.iter().enumerate() {
            let (cos, sin) = table_row(positions[i]);
            let hidden = model.step_mrope(tid, &cos, &sin);
            let inc_logits: Vec<f32> = (0..v)
                .map(|row| {
                    let wr = &tok_w[row * d..(row + 1) * d];
                    wr.iter().zip(&hidden).map(|(a, b)| a * b).sum::<f32>()
                })
                .collect();
            let ref_row = &full[i * v..(i + 1) * v];
            let err = maxabs(&inc_logits, ref_row);
            worst = worst.max(err);
            assert!(err < 2e-3, "position {i} ({:?}): M-RoPE step vs full recompute maxabs={err}", positions[i]);
        }
        println!("mrope_step_matches_full_recompute: worst maxabs over {seq} positions = {worst:e}");
    }

    /// Several DeepStack runs: after layer 0 each run's rows of level 0 land
    /// on that run's residual rows and nowhere else, read back in the order
    /// `write_deepstack` concatenated them.
    #[test]
    fn deepstack_runs_add_each_runs_rows_after_their_layer() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let d = cfg.d_model as usize;
        let mut rng = Rng::new(5);
        let map: HashMap<String, Vec<f32>> = cfg.param_list().into_iter().map(|(name, count)| (name, (0..count).map(|_| rng.next_gaussian() as f32 * 0.08).collect())).collect();
        let tokens: Vec<u32> = (0..8u32).map(|i| (i * 7 + 3) % cfg.vocab).collect();
        let runs = [(1u32, 2u32), (5, 3)];
        let n_rows: usize = runs.iter().map(|&(_, n)| n as usize).sum();
        let level0: Vec<f32> = (0..n_rows * d).map(|_| rng.next_gaussian() as f32).collect();

        let plain = Qwen::new(cfg.clone(), 1, tokens.len() as u32, &map).encode_hidden(&tokens, 1);
        let mut model = Qwen::new(cfg.clone(), 1, tokens.len() as u32, &map);
        model.enable_deepstack_runs(&runs, 1);
        model.write_deepstack(0, &level0);
        let with = model.encode_hidden(&tokens, 1);

        let mut expected = vec![0f32; tokens.len() * d];
        let mut src = 0;
        for &(row0, n) in &runs {
            expected[row0 as usize * d..(row0 + n) as usize * d].copy_from_slice(&level0[src * d..(src + n as usize) * d]);
            src += n as usize;
        }
        for (i, ((w, p), e)) in with.iter().zip(&plain).zip(&expected).enumerate() {
            assert!((w - p - e).abs() < 1e-4, "row {} col {}: added {} where {e} was expected", i / d, i % d, w - p);
        }
    }

    /// [`mrope_step_matches_full_recompute`], but for DeepStack too:
    /// `decode_steps`'s `deepstack_row` parameter (this session's addition -
    /// before it existed, `qwen3vl::Qwen3Vl::generate()` called
    /// `write_deepstack` into buffers the incremental path never read, a
    /// real silent bug, fixed by adding `deepstack_row`)
    /// must reproduce `enable_deepstack`'s whole-sequence `SPLICE_ADD` in
    /// `forward_steps` exactly, position by position, the same way M-RoPE's
    /// decode table already does.
    #[test]
    fn deepstack_step_matches_full_recompute() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny(); // n_layers=2
        let d = cfg.d_model as usize;
        let v = cfg.vocab as usize;
        let half = (cfg.head_dim / 2) as usize;
        let theta = cfg.rope_theta;
        let max_t = 8u32;
        let seq = 6usize;
        let mut rng = Rng::random();

        let mut map: HashMap<String, Vec<f32>> = HashMap::new();
        for (name, count) in cfg.param_list() {
            let val = if name == "norm.weight" || name.ends_with("ln1.weight") || name.ends_with("ln2.weight") || name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight") {
                vec![1.0f32; count]
            } else {
                (0..count).map(|_| rng.next_gaussian() as f32 * 0.08).collect()
            };
            map.insert(name, val);
        }
        let mut model = Qwen::new(cfg.clone(), 1, max_t, &map);
        model.enable_mrope();
        // Rows 2-3 are the "image" (row0=2, n_rows=2), same shape
        // `mrope_step_matches_full_recompute`'s positions already use.
        let (row0, n_rows) = (2u32, 2u32);
        model.enable_mm_splice(row0, n_rows);
        let n_levels = cfg.n_layers.min(2); // tiny() has 2 layers
        model.enable_deepstack(row0, n_rows, n_levels);

        let tokens: Vec<u32> = (0..seq).map(|_| (rng.next_u64() % v as u64) as u32).collect();
        let positions: Vec<[u32; 3]> = vec![[0, 0, 0], [1, 1, 1], [2, 0, 0], [2, 1, 1], [3, 3, 3], [4, 4, 4]];
        assert_eq!(positions.len(), seq);
        let section = [half / 2, half / 4, half - half / 2 - half / 4];
        let axis_of = |dd: usize| -> usize {
            if dd < section[0] { 0 } else if dd < section[0] + section[1] { 1 } else { 2 }
        };
        let head_dim = model.cfg.head_dim;
        let table_row = |pos: [u32; 3]| -> (Vec<f32>, Vec<f32>) {
            let mut cos = vec![0f32; half];
            let mut sin = vec![0f32; half];
            for dd in 0..half {
                let inv_freq = theta.powf(-2.0 * dd as f32 / head_dim as f32);
                let angle = pos[axis_of(dd)] as f32 * inv_freq;
                cos[dd] = angle.cos();
                sin[dd] = angle.sin();
            }
            (cos, sin)
        };

        // Random "visual" embeds for the 2 image rows, and one DeepStack
        // level buffer (also [n_rows, d]) per level.
        let visual: Vec<f32> = (0..(n_rows as usize * d)).map(|_| rng.next_gaussian() as f32 * 0.1).collect();
        let ds_levels: Vec<Vec<f32>> = (0..n_levels as usize)
            .map(|_| (0..(n_rows as usize * d)).map(|_| rng.next_gaussian() as f32 * 0.1).collect())
            .collect();

        // Reference: whole-sequence table + spliced embeds + DeepStack, one
        // batched forward. Token ids at the image rows are irrelevant (the
        // splice overwrites res[0] there).
        let (mut whole_cos, mut whole_sin) = (Vec::with_capacity(seq * half), Vec::with_capacity(seq * half));
        for &p in &positions {
            let (c, s) = table_row(p);
            whole_cos.extend(c);
            whole_sin.extend(s);
        }
        model.write_mrope_tables(&whole_cos, &whole_sin);
        model.write_img_embeds(&visual);
        for (level, data) in ds_levels.iter().enumerate() {
            model.write_deepstack(level, data);
        }
        let full = model.logits_all(&tokens);

        // Incremental: step_mrope for text rows, step_embed_mrope(...,
        // Some(local_row)) for the image rows.
        model.reset_cache();
        let tok_w = model.read_weight("tok.weight");
        let mut worst = 0.0f32;
        let mut local_row = 0usize;
        for (i, &tid) in tokens.iter().enumerate() {
            let (cos, sin) = table_row(positions[i]);
            let hidden = if i as u32 >= row0 && (i as u32) < row0 + n_rows {
                let row = &visual[local_row * d..(local_row + 1) * d];
                let h = model.step_embed_mrope(row, &cos, &sin, Some(local_row as u32));
                local_row += 1;
                h
            } else {
                model.step_mrope(tid, &cos, &sin)
            };
            let inc_logits: Vec<f32> = (0..v)
                .map(|row| {
                    let wr = &tok_w[row * d..(row + 1) * d];
                    wr.iter().zip(&hidden).map(|(a, b)| a * b).sum::<f32>()
                })
                .collect();
            let ref_row = &full[i * v..(i + 1) * v];
            let err = maxabs(&inc_logits, ref_row);
            worst = worst.max(err);
            assert!(err < 2e-3, "position {i} ({:?}): DeepStack step vs full recompute maxabs={err}", positions[i]);
        }
        println!("deepstack_step_matches_full_recompute: worst maxabs over {seq} positions = {worst:e}");
    }

    /// Mutation-verify: a WRONG `deepstack_row` (off by one) must actually
    /// change the output vs the correct one - proving
    /// `deepstack_step_matches_full_recompute`'s tolerance isn't so loose it
    /// would pass even with the feature silently disabled/misindexed.
    #[test]
    fn deepstack_row_index_is_load_bearing() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let d = cfg.d_model as usize;
        let max_t = 8u32;
        let mut rng = Rng::random();
        let mut map: HashMap<String, Vec<f32>> = HashMap::new();
        for (name, count) in cfg.param_list() {
            let val = if name == "norm.weight" || name.ends_with("ln1.weight") || name.ends_with("ln2.weight") || name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight") {
                vec![1.0f32; count]
            } else {
                (0..count).map(|_| rng.next_gaussian() as f32 * 0.08).collect()
            };
            map.insert(name, val);
        }
        let mut model = Qwen::new(cfg.clone(), 1, max_t, &map);
        model.enable_mrope();
        model.enable_mm_splice(0, 2);
        let n_levels = cfg.n_layers.min(2);
        model.enable_deepstack(0, 2, n_levels);
        // DeepStack buffers start zero-initialised: row 0 and row 1 would be
        // indistinguishable (both add zero) unless real, DISTINCT data is
        // written first -- the actual point under test.
        for level in 0..n_levels as usize {
            let data: Vec<f32> = (0..(2 * d)).map(|_| rng.next_gaussian() as f32 * 0.5).collect();
            model.write_deepstack(level, &data);
        }
        let half = (cfg.head_dim / 2) as usize;
        let cos = vec![1.0f32; half];
        let sin = vec![0.0f32; half];
        let row: Vec<f32> = (0..d).map(|_| rng.next_gaussian() as f32 * 0.1).collect();

        model.reset_cache();
        let correct = model.step_embed_mrope(&row, &cos, &sin, Some(0));
        model.reset_cache();
        let wrong = model.step_embed_mrope(&row, &cos, &sin, Some(1));
        let diff = maxabs(&correct, &wrong);
        assert!(diff > 1e-6, "deepstack_row=0 vs deepstack_row=1 produced identical output (diff={diff:e}) -- the index is not load-bearing");
    }

    /// A DeepStack run sized as a CAPACITY (a resident built once for the
    /// largest request it admits) takes a request's fewer rows as a prefix,
    /// and those rows act exactly as they do in a build sized to fit them.
    #[test]
    fn deepstack_capacity_takes_a_prefix_of_rows() {
        if gpu_disabled() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let d = cfg.d_model as usize;
        let mut rng = Rng::random();
        let mut map: HashMap<String, Vec<f32>> = HashMap::new();
        for (name, count) in cfg.param_list() {
            map.insert(name, (0..count).map(|_| rng.next_gaussian() as f32 * 0.08).collect());
        }
        let rows: Vec<f32> = (0..(2 * d)).map(|_| rng.next_gaussian() as f32 * 0.5).collect();
        let embed: Vec<f32> = (0..d).map(|_| rng.next_gaussian() as f32 * 0.1).collect();
        let half = (cfg.head_dim / 2) as usize;
        let (cos, sin) = (vec![1.0f32; half], vec![0.0f32; half]);
        let step_with_capacity = |capacity: u32| {
            let mut model = Qwen::new(cfg.clone(), 1, 8, &map);
            model.enable_mrope();
            model.enable_mm_splice(0, capacity);
            model.enable_deepstack(0, capacity, 1);
            model.write_deepstack(0, &rows);
            model.reset_cache();
            model.step_embed_mrope(&embed, &cos, &sin, Some(1))
        };
        let exact = step_with_capacity(2);
        let roomy = step_with_capacity(4);
        assert!(maxabs(&exact, &roomy) < 1e-6, "a prefix write into a capacity buffer diverged from the exact-size build");
    }
}

/// The coalesced RMSNorm BACKWARD-x this model now selects (`rmsnorm_dx_rows`,
/// via `block::rms_variant` inside `block::rmsnorm_bwd`) is NOT bit-identical
/// to the per-element `rmsnorm_dx` it replaced: the row's two reductions
/// (`sum(x^2)` and `sum(dy*w*x)`) fold as 64 partials in a different order.
/// It was adopted for throughput, so what it computes is gated here, against a
/// HOST reference, at the `(rows, dim)` pairs THIS model's own backward tape
/// really dispatches - including the narrow per-head QK-norm rows, which are
/// both where the two reduction orders differ most and the whole reason the
/// swap is worth making.
///
/// Every gradient this crate produces flows through that kernel, and so does
/// every gradient of every model that embeds this decoder (`qwen3tts`'s
/// Talker is `qwen3::Qwen` verbatim), which is why the gate is a numerical
/// comparison and not merely "the pipeline compiled".
#[cfg(test)]
mod rmsnorm_dx_variant_agreement {
    use super::*;

    /// The slot really names the coalesced kernel. A registration this model
    /// gets wrong by one index does not fail - it silently dispatches a
    /// DIFFERENT kernel through the RMSNorm-backward bindings, and the four
    /// buffers happen to line up for several neighbours in this list.
    #[test]
    fn the_registered_slot_names_the_coalesced_kernel() {
        assert_eq!(STATIC_PIPELINES[Qwen::ids().rmsnorm_dx_rows].0, "rmsnorm_dx_rows");
        assert_eq!(pipelines()[MATMUL_GEMV].0, "matmul_gemv");
        assert_eq!(STATIC_PIPELINES[FLASH_GQA_FWD].0, "flash_attn_causal_gqa");
        assert_eq!(STATIC_PIPELINES[FLASH_GQA_BWD_DQ].0, "flash_attn_causal_gqa_bwd_dq");
        assert_eq!(STATIC_PIPELINES[FLASH_GQA_BWD_DKV].0, "flash_attn_causal_gqa_bwd_dkv");
        assert_eq!(STATIC_PIPELINES[CE_VALUE_STATS_ROWS].0, "ce_value_stats_rows");
    }

    /// `ce_value_stats_rows` is `ce_value_masked` + `ce_stats` in one
    /// cooperative pass: the same losses and statistics, at the real
    /// 151936-wide vocab and at the tiny fixture's 23, with ignored rows and
    /// a row count that is not a multiple of anything.
    #[test]
    fn the_fused_ce_rows_kernel_matches_the_per_row_pair() {
        if brain_testutil::gpu_tests_skipped() {
            return;
        }
        let gpu = gpu_core::testgpu::dev(pipelines());
        if !(gpu.caps().workgroup_reductions && gpu.caps().max_workgroup_size >= 256) {
            brain_testutil::skip_unavailable("the device cannot run 256-thread cooperative kernels");
            return;
        }
        for (rows, v) in [(37u32, QwenConfig::qwen3_0_6b().vocab), (13, QwenConfig::tiny().vocab)] {
            let logits: Vec<f32> = (0..rows as usize * v as usize).map(|i| (i as f32 * 0.37).sin() * 9.0 + (i % 7) as f32).collect();
            let targets: Vec<u32> = (0..rows).map(|r| if r % 5 == 2 { IGNORE } else { (r * 7919) % v }).collect();
            let lg = gpu.storage_init("logits", &logits);
            let tg = gpu.buffer("targets", rows as u64 * 4, gpu_core::BufUsage::STORAGE | gpu_core::BufUsage::COPY_DST);
            gpu.write(&tg, &targets);
            let (loss_ref, stats_ref, loss, stats) = (gpu.storage(rows as u64), gpu.storage(2 * rows as u64), gpu.storage(rows as u64), gpu.storage(2 * rows as u64));
            gpu.submit(
                &[],
                &[
                    gpu.step(CE_VALUE, &[&lg, &tg, &loss_ref], &[rows, v, IGNORE], rows),
                    gpu.step(CE_STATS, &[&lg, &tg, &stats_ref], &[rows, v, IGNORE], rows),
                    gpu.dispatch(CE_VALUE_STATS_ROWS, &[&lg, &tg, &loss, &stats], &[rows, v, IGNORE], gpu_core::Dispatch::Workgroups(rows)),
                ],
            );
            let close = |got: &[f32], want: &[f32], what: &str| {
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    assert!((g - w).abs() <= 1e-4 * w.abs().max(1.0), "v={v} {what}[{i}]: {g} vs {w}");
                }
            };
            close(&gpu.read(&loss, rows as usize), &gpu.read(&loss_ref, rows as usize), "loss");
            let (st, st_ref) = (gpu.read(&stats, 2 * rows as usize), gpu.read(&stats_ref, 2 * rows as usize));
            // The max is exact; the sum of exponentials is reassociated.
            for r in 0..rows as usize {
                assert_eq!(st[2 * r], st_ref[2 * r], "v={v} row {r} max");
            }
            close(&st, &st_ref, "stats");
        }
    }

    #[test]
    fn the_backward_tape_norms_match_the_host_reference() {
        if brain_testutil::gpu_tests_skipped() {
            return;
        }
        // Every `(rows, dim)` `build_backward_steps` dispatches an RMSNorm
        // backward at, read off a real published config rather than written
        // down: the three d_model-wide block norms at `rows = b*t`, and the
        // two per-head QK-norms at `rows = b*t*n_heads` / `b*t*n_kv_heads`
        // over a `head_dim`-wide row.
        let c = QwenConfig::qwen3_0_6b();
        let n = 8 * 128u32; // a real training microbatch: b=8, t=128
        let shapes = [
            (n, c.d_model, "ln1/ln2/final norm at training width"),
            (n * c.n_heads, c.head_dim, "attn.q_norm"),
            (n * c.n_kv_heads, c.head_dim, "attn.k_norm"),
            // The gradcheck fixture's own shape: tiny rows AND a dim far
            // below the 64-thread workgroup, so the cooperative kernel's
            // idle-lane tail is covered by the same gate the big shapes are.
            (12, QwenConfig::tiny().d_model, "the gradcheck fixture's block norms"),
            (12 * 4, QwenConfig::tiny().head_dim, "the gradcheck fixture's QK-norms"),
        ];
        let gpu = gpu_core::testgpu::dev(pipelines());
        block::assert_rmsnorm_dx_variant_agrees(&gpu, &Qwen::ids(), c.rms_eps, &shapes);
    }
}

/// P10 (generic rollout) gate: `model::train::generate` becomes a thin
/// wrapper over `model::rollout::ModelRollout::sample_n(n=1)`. This module's
/// job is proving that refactor changed nothing observable for an existing
/// caller - every test here is pinned against `Qwen`, the model these
/// primitives were lifted from.
#[cfg(test)]
mod rollout_tests {
    use super::*;
    use data::rng::Rng;

    fn gpu_disabled() -> bool {
        brain_testutil::gpu_tests_skipped()
    }

    fn tiny_model() -> Qwen {
        let cfg = QwenConfig::tiny();
        let init = crate::init::init_weights(&cfg, 42);
        Qwen::new(cfg.clone(), 1, cfg.block_size, &init)
    }

    /// **The refactor's own gate.** `model::train::generate`'s output for a
    /// fixed `(seed, temp, top_k)` must be byte-identical before and after
    /// the rollout refactor. This literal `Vec<u32>` was captured by running
    /// this exact test against the PRE-refactor `generate` (its private
    /// `sample_logits`/`argmax`, not `ModelRollout`).
    ///
    /// Fixed at `temp = 0.0` (greedy) deliberately: `sample_from_topk`'s
    /// inverse-CDF walks candidates in probability-SORTED order (required for
    /// its top-p nucleus truncation, `crate::serve::sample_from_topk`'s own
    /// doc comment), while the old private `sample_logits` walked the raw
    /// vocab in INDEX order. For the same `rng` draw those two summation
    /// orders pick different tokens whenever more than one candidate survives
    /// filtering - real (temp > 0), reproducible, but not byte-identical to
    /// the old algorithm's specific accumulation order. Greedy decoding does
    /// not consume `rng` or depend on summation order at all (both old
    /// `argmax` and the new sorted-candidates-take-first pick the same
    /// lowest-index maximum), so it is the one setting where "byte-identical"
    /// and "not reinventing sampling" are both simultaneously true.
    #[test]
    fn generate_output_is_byte_identical_across_the_rollout_refactor() {
        if gpu_disabled() {
            return;
        }
        let model = tiny_model();
        let prompt = vec![1u32, 5, 3, 9, 2];
        let mut rng = Rng::random();
        let out = model::train::generate(&model, &prompt, 6, 0.0, 0, &mut rng);
        assert_eq!(out, vec![2, 2, 2, 2, 2, 2]);
    }
}

/// A batch's loss is a sum over its supervised tokens divided by a count:
/// its own by default, or the one a caller names so that several batches
/// accumulated into one step share a single denominator.
#[cfg(test)]
mod loss_denominator_tests {
    use super::*;
    use model::Model;

    #[test]
    fn a_named_denominator_scales_the_loss_and_its_gradient() {
        if brain_testutil::gpu_tests_skipped() {
            return;
        }
        let cfg = QwenConfig::tiny();
        let init = crate::init::init_weights(&cfg, 42);
        let model = Qwen::new(cfg.clone(), 1, cfg.block_size, &init);
        let t = cfg.block_size as usize;
        let x: Vec<u32> = (0..t as u32).map(|i| (i * 5 + 1) % cfg.vocab).collect();
        let mut y: Vec<u32> = (0..t as u32).map(|i| (i * 3 + 2) % cfg.vocab).collect();
        for slot in y.iter_mut().take(t - 4) {
            *slot = IGNORE;
        }
        let supervised = 4.0f32;
        let grad_of = |denominator: Option<f32>| {
            model.set_batch(&x, &y);
            if let Some(d) = denominator {
                model.set_loss_denominator(d);
            }
            model.zero_grads();
            let loss = model.forward();
            model.backward();
            model.poll_wait();
            let name = model.param_names().into_iter().find(|n| n.contains("wq")).unwrap();
            (loss, model.read_grad(&name))
        };
        let (loss, grad) = grad_of(None);
        let (half_loss, half_grad) = grad_of(Some(2.0 * supervised));
        assert!((half_loss - loss / 2.0).abs() < 1e-5 * loss.abs().max(1.0), "{half_loss} vs {loss}");
        assert!(grad.iter().any(|g| g.abs() > 1e-9));
        for (g, h) in grad.iter().zip(&half_grad) {
            assert!((h - g / 2.0).abs() <= 1e-5 + 1e-4 * g.abs(), "{h} vs {g}/2");
        }
        // The next batch is back to its own count.
        let (again, _) = grad_of(None);
        assert!((again - loss).abs() < 1e-6, "{again} vs {loss}");
    }
}
