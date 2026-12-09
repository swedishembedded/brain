// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Qwen3-TTS **Talker generation** engine: an inference-only forward of the
//! 28-layer Talker decoder that accepts an *arbitrary input-embedding* sequence
//! (`[T, d_model]`) — the text/codec/speaker-conditioned prefix the autoregressive
//! voice synthesis needs — rather than token ids.
//!
//! The shared [`qwen3::Qwen`] backbone (used for parity/training in [`crate::talker`])
//! only embeds *token ids* through its `tok.weight` table and exposes neither an
//! input-embedding entry point nor the per-position hidden state the MTP needs. So
//! generation builds its own forward graph from the shared `model::block`
//! step-builders (exactly as [`crate::mtp`] does), feeding `inputs_embeds` straight
//! into the residual stream and reading back the final-norm hidden states. The
//! decoder weights, the codec embedding/head tables and the text-projection
//! front-end are all loaded once from the same brain checkpoint that
//! [`crate::talker::TalkerModel`] uses — no second copy of the 0.6 B decoder.
//!
//! There is no KV-cache (none exists in the shared engine), so each step re-runs
//! the forward over the whole growing context — correct but `O(T²)`; keep the
//! generated length modest on the CPU backend.

use gpu_core::{DeviceBuffer, Gpu, Step};
use model::block::{self, Gqa, KernelIds};
use model::ops::{DenseRows, Ops, Weight};
use paramstore::ParamStore;

use crate::config::TalkerConfig;
use crate::talker::TextProjection;

// ---- kernel pipeline table (forward subset; indices match block::KernelIds) ----
// The linears are not here: they run through `model::ops::Ops::linear`, which resolves its kernels by name.
const RMSNORM: usize = 0;
const RMS_INV: usize = 1;
const ROPE: usize = 2;
const GQA_SCORES: usize = 3;
const ATTN_SOFTMAX: usize = 4;
const GQA_APPLY: usize = 5;
const SILU_MUL: usize = 6;
const ADD2: usize = 7;
// Incremental KV-cache decode kernels (single new token vs the growing cache).
const ATTN_DECODE_SCORES: usize = 8;
const DECODE_SOFTMAX: usize = 9;
const ATTN_DECODE_APPLY: usize = 10;
const KV_APPEND: usize = 11;
const ROPE_AT: usize = 12;
// Coalesced RMSNorm - the throughput twin of `RMSNORM`, selected by
// `block::rms_variant` inside `block::rmsnorm_fwd`.
const RMSNORM_ROWS: usize = 13;
// M4.5: fuses RMSNORM_ROWS + ROPE_BASE into one dispatch, the non-paged
// sibling of qwen3::serve's `qknorm_rope_fused` (M4.2) - see
// `qknorm_rope_base_fused.wgsl`'s own header for the derivation.
const QKNORM_ROPE_BASE_FUSED: usize = 14;
// M4.6: fuses RMSNORM_ROWS + ROPE_AT into one dispatch for the cached-tape
// decode step - the incremental-decode sibling of QKNORM_ROPE_BASE_FUSED,
// with an explicit rewritable `pos_base` uniform in place of a row-derived
// position - see `qknorm_rope_at_fused.wgsl`'s own header for the
// derivation.
const QKNORM_ROPE_AT_FUSED: usize = 15;

/// The kernels this engine dispatches by index (every slot constant above is a position in this list). [`PIPELINES`]
/// is this table followed by the shared façade's set, which the linears run through.
const INDEXED_PIPELINES: &[(&str, &str)] = &[
    ("rmsnorm", kernels::RMSNORM),
    ("rms_inv", kernels::RMS_INV),
    ("rope_base", kernels::ROPE_BASE),
    ("gqa_scores", kernels::GQA_SCORES),
    ("attn_softmax", kernels::ATTN_SOFTMAX),
    ("gqa_apply", kernels::GQA_APPLY),
    ("silu_mul", kernels::SILU_MUL),
    ("add2", kernels::ADD2),
    ("attn_decode_scores", kernels::ATTN_DECODE_SCORES),
    ("decode_softmax", kernels::DECODE_SOFTMAX),
    ("attn_decode_apply", kernels::ATTN_DECODE_APPLY),
    ("kv_append", kernels::KV_APPEND),
    ("rope_at", kernels::ROPE_AT),
    ("rmsnorm_rows", kernels::RMSNORM_ROWS),
    ("qknorm_rope_base_fused", kernels::QKNORM_ROPE_BASE_FUSED),
    ("qknorm_rope_at_fused", kernels::QKNORM_ROPE_AT_FUSED),
];

/// Every kernel a `Gpu` running the engine registers: [`INDEXED_PIPELINES`], then what [`Ops`] resolves by name. A
/// kernel is compiled on its first dispatch, so the façade kernels the engine never runs cost nothing.
pub static PIPELINES: std::sync::LazyLock<Vec<(&'static str, &'static str)>> = std::sync::LazyLock::new(|| {
    let mut list = INDEXED_PIPELINES.to_vec();
    model::ops::extend_kernel_list(&mut list, model::ops::kernel_list());
    model::ops::extend_kernel_list(&mut list, model::ops::dense_linear_kernels());
    list
});

/// The dense fp32 rule every linear runs at, `block::gemm_variant`'s: the workgroup-per-output GEMV in the decode
/// regime, the register tile above it, the naive reference on a device without workgroup barriers (the CPU backend
/// routes it to its native GEMM). Every variant is bit-identical; only the thread mapping differs.
const DENSE_ROWS: DenseRows = DenseRows::GemvWhenFew;

/// Which position-dependent uniform a cached decode step needs refreshed each token.
#[derive(Clone, Copy)]
#[repr(usize)]
enum PosUniform {
    RopeQ,
    RopeK,
    Append,
    Scores,
    Softmax,
    Apply,
    // M4.6: the fused QKNORM_ROPE_AT_FUSED dispatch's own uniform - same
    // (buffer, kind) rewrite mechanism as RopeQ/RopeK, one field wider
    // (rows/head_dim/eps/rope_base are rewritten too, same as RopeQ/RopeK
    // already rewrite their own constant-across-steps fields every call).
    QkNormAtQ,
    QkNormAtK,
}

/// Per-layer / shared GPU scratch (reused across all layers since the forward is
/// strictly sequential and only the final hidden state is read back).
struct Scratch {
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
    proj: DeviceBuffer,
    mlp_out: DeviceBuffer,
    scores: DeviceBuffer,
    xn_final: DeviceBuffer,
}

/// A built incremental-decode tape: the recorded step list plus the
/// `(buffer, uniform)` pairs whose position fields are rewritten each step.
type DecodeTape = (Vec<Step>, Vec<(DeviceBuffer, PosUniform)>);

/// Inference-only Talker, specialised for autoregressive generation from input
/// embeddings.
pub struct TalkerGen {
    pub cfg: TalkerConfig,
    gpu: Gpu,
    /// The shared façade every linear runs through.
    ops: Ops,
    ps: ParamStore,
    max_t: u32,
    // residual stream snapshots between layers (res[0] = input embeds).
    res: Vec<DeviceBuffer>,
    sc: Scratch,
    // Persistent per-layer KV cache for incremental decode ([max_t, kv_dim] each).
    kcache: Vec<DeviceBuffer>,
    vcache: Vec<DeviceBuffer>,
    // Next absolute position the incremental `step` will decode (cache fill level).
    dec_pos: std::cell::Cell<u32>,
    // Cached decode tape (built once, reused every token) + the position-dependent
    // uniform buffers to refresh per step — eliminates per-token tape rebuilding.
    dec_cache: std::cell::RefCell<Option<DecodeTape>>,
    // CPU tables.
    pub text: TextProjection,
    codec_embedding: Vec<f32>, // talker codec table [vocab, d] (= tok.weight)
    codec_head: Vec<f32>,      // [vocab, d]
}

fn only_fwd_ids() -> KernelIds {
    KernelIds {
        rmsnorm: RMSNORM,
        rms_inv: RMS_INV,
        // No backward graph is built here, so every backward slot is
        // UNREGISTERED rather than a stand-in index for another live kernel.
        rmsnorm_dx: block::UNREGISTERED,
        rmsnorm_dx_rows: block::UNREGISTERED,
        rmsnorm_dw: block::UNREGISTERED,
        rope: ROPE,
        rope_bwd: block::UNREGISTERED,
        gqa_scores: GQA_SCORES,
        gqa_apply: GQA_APPLY,
        attn_softmax: ATTN_SOFTMAX,
        gqa_dscores: block::UNREGISTERED,
        gqa_dv: block::UNREGISTERED,
        gqa_dq: block::UNREGISTERED,
        gqa_dk: block::UNREGISTERED,
        silu_mul: SILU_MUL,
        silu_da: block::UNREGISTERED,
        silu_db: block::UNREGISTERED,
        rmsnorm_rows: RMSNORM_ROWS,
    }
}

impl TalkerGen {
    /// `out[m, n] = x[m, k] @ W^T` for the `[n, k]` weight `w`, through the shared façade at [`DENSE_ROWS`].
    fn linear(&self, s: &mut Vec<Step>, x: &DeviceBuffer, w: &DeviceBuffer, out: &DeviceBuffer, m: u32, k: u32, n: u32) {
        self.ops.linear(s, &Weight::dense_f32(w.clone(), n, k), &self.ops.act_f32(x, 0, m, k), out, 0, DENSE_ROWS);
    }

    pub(crate) fn decoder_param_list(cfg: &TalkerConfig) -> Vec<(String, usize)> {
        let d = cfg.d_model as usize;
        let ff = cfg.d_ff as usize;
        let hq = cfg.q_dim() as usize;
        let hkv = cfg.kv_dim() as usize;
        let hd = cfg.head_dim as usize;
        let mut out = Vec::new();
        for l in 0..cfg.n_layers {
            let p = |s: &str| format!("blocks.{l}.{s}");
            out.push((p("ln1.weight"), d));
            out.push((p("attn.wq.weight"), hq * d));
            out.push((p("attn.wk.weight"), hkv * d));
            out.push((p("attn.wv.weight"), hkv * d));
            out.push((p("attn.q_norm.weight"), hd));
            out.push((p("attn.k_norm.weight"), hd));
            out.push((p("attn.wo.weight"), d * hq));
            out.push((p("ln2.weight"), d));
            out.push((p("mlp.gate.weight"), ff * d));
            out.push((p("mlp.up.weight"), ff * d));
            out.push((p("mlp.down.weight"), d * ff));
        }
        out.push(("norm.weight".to_string(), d));
        out
    }

    /// Load an inference Talker for generation from the brain checkpoint written
    /// by [`crate::import::import_talker`]. `max_t` is the largest context length
    /// (prefix + generated frames) the buffers are sized for.
    pub fn load(path: &str, max_t: u32) -> TalkerGen {
        Self::load_on(Gpu::new(&PIPELINES), path, max_t)
    }

    /// Build on an existing device handle (see `gpu_core::Gpu::share`) so a
    /// process holds ONE device however many components it loads.
    pub fn load_on(gpu: Gpu, path: &str, max_t: u32) -> TalkerGen {
        let c = crate::import::load_talker(path);
        let qcfg = qwen3::QwenConfig::from_json_checked(&c.header["config"]).unwrap_or_else(|e| panic!("{path}: {e}"));
        let mut cfg = TalkerConfig::from_qwen(&qcfg);
        let take = |name: &str| {
            c.find(name, "")
                .cloned()
                .unwrap_or_else(|| panic!("import: missing tensor {name}"))
        };

        let mut decoder = std::collections::HashMap::new();
        for (n, _) in Self::decoder_param_list(&cfg) {
            decoder.insert(n.clone(), take(&n));
        }
        let roles = Self::decoder_param_list(&cfg)
            .into_iter()
            .map(|(n, c)| (n, c, paramstore::Role::Frozen))
            .collect();
        let ps = ParamStore::new_with_roles(&gpu, roles, &decoder);

        // CPU tables.
        let codec_embedding = take("tok.weight");
        let codec_head = take("lm_head.weight");
        let fc1_w = take("text_projection.fc1.weight");
        let fc1_b = take("text_projection.fc1.bias");
        let fc2_w = take("text_projection.fc2.weight");
        let fc2_b = take("text_projection.fc2.bias");
        let text_embedding = c.find("text_embedding.weight", "").cloned();
        let inter = fc1_b.len();
        let in_dim = fc1_w.len() / inter;
        let out = fc2_b.len();
        let text_vocab = text_embedding.as_ref().map(|e| e.len() / in_dim).unwrap_or(0);
        cfg.text_hidden_size = in_dim as u32;
        if text_vocab > 0 {
            cfg.text_vocab_size = text_vocab as u32;
        }
        let text = TextProjection {
            text_embedding,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
            in_dim,
            inter,
            out,
            text_vocab,
        };

        let d = cfg.d_model as u64;
        let ff = cfg.d_ff as u64;
        let hq = cfg.q_dim() as u64;
        let hkv = cfg.kv_dim() as u64;
        let n = max_t as u64;
        let bht2 = (cfg.n_heads * max_t * max_t) as u64;
        let st = |x: u64| gpu.storage(x);
        let mut res = Vec::new();
        for _ in 0..=cfg.n_layers {
            res.push(st(n * d));
        }
        let mut kcache = Vec::new();
        let mut vcache = Vec::new();
        for _ in 0..cfg.n_layers {
            kcache.push(st(n * hkv));
            vcache.push(st(n * hkv));
        }
        let sc = Scratch {
            xn1: st(n * d),
            q_pre: st(n * hq),
            q: st(n * hq),
            k_pre: st(n * hkv),
            k: st(n * hkv),
            v: st(n * hkv),
            probs: st(bht2),
            ctx: st(n * hq),
            xmid: st(n * d),
            xn2: st(n * d),
            gate_pre: st(n * ff),
            up: st(n * ff),
            h: st(n * ff),
            proj: st(n * d),
            mlp_out: st(n * d),
            scores: st(bht2),
            xn_final: st(n * d),
        };

        TalkerGen {
            cfg,
            ops: Self::ops_on(&gpu),
            gpu,
            ps,
            max_t,
            res,
            sc,
            kcache,
            vcache,
            dec_pos: std::cell::Cell::new(0),
            dec_cache: std::cell::RefCell::new(None),
            text,
            codec_embedding,
            codec_head,
        }
    }

    /// Test-only: build a decoder-only Talker from an in-memory weight map (the
    /// `decoder_param_list` leaves), for KV-parity tests without a checkpoint.
    #[cfg(test)]
    pub(crate) fn from_decoder_map(cfg: TalkerConfig, map: &std::collections::HashMap<String, Vec<f32>>, max_t: u32) -> TalkerGen {
        let gpu = gpu_core::testgpu::dev(&PIPELINES);
        let roles = Self::decoder_param_list(&cfg).into_iter().map(|(n, c)| (n, c, paramstore::Role::Frozen)).collect();
        let ps = ParamStore::new_with_roles(&gpu, roles, map);
        let d = cfg.d_model as u64;
        let ff = cfg.d_ff as u64;
        let hq = cfg.q_dim() as u64;
        let hkv = cfg.kv_dim() as u64;
        let n = max_t as u64;
        let bht2 = (cfg.n_heads * max_t * max_t) as u64;
        let st = |x: u64| gpu.storage(x);
        let mut res = Vec::new();
        for _ in 0..=cfg.n_layers {
            res.push(st(n * d));
        }
        let mut kcache = Vec::new();
        let mut vcache = Vec::new();
        for _ in 0..cfg.n_layers {
            kcache.push(st(n * hkv));
            vcache.push(st(n * hkv));
        }
        let sc = Scratch {
            xn1: st(n * d),
            q_pre: st(n * hq),
            q: st(n * hq),
            k_pre: st(n * hkv),
            k: st(n * hkv),
            v: st(n * hkv),
            probs: st(bht2),
            ctx: st(n * hq),
            xmid: st(n * d),
            xn2: st(n * d),
            gate_pre: st(n * ff),
            up: st(n * ff),
            h: st(n * ff),
            proj: st(n * d),
            mlp_out: st(n * d),
            scores: st(bht2),
            xn_final: st(n * d),
        };
        let text = TextProjection {
            text_embedding: None,
            fc1_w: Vec::new(),
            fc1_b: Vec::new(),
            fc2_w: Vec::new(),
            fc2_b: Vec::new(),
            in_dim: 0,
            inter: 0,
            out: 0,
            text_vocab: 0,
        };
        TalkerGen { cfg, ops: Self::ops_on(&gpu), gpu, ps, max_t, res, sc, kcache, vcache, dec_pos: std::cell::Cell::new(0), dec_cache: std::cell::RefCell::new(None), text, codec_embedding: Vec::new(), codec_head: Vec::new() }
    }

    /// The façade on `gpu`, which must hold [`PIPELINES`].
    fn ops_on(gpu: &Gpu) -> Ops {
        Ops::new(gpu.share()).unwrap_or_else(|e| panic!("TalkerGen: the device lacks the shared kernel set (qwen3tts::gen::PIPELINES): {e}"))
    }

    /// d_model.
    pub fn d(&self) -> usize {
        self.cfg.d_model as usize
    }

    /// Overwrite the decoder tensor `name` in place (a fold of a trained
    /// adapter, say). The device buffers keep their addresses, so a recorded
    /// decode graph stays valid. Panics on an unknown name or a wrong size.
    pub fn set_weight(&self, name: &str, data: &[f32]) {
        assert_eq!(self.ps.numel(name), data.len(), "{name}: {} values given, {} expected", data.len(), self.ps.numel(name));
        self.gpu.write(self.ps.w(name), bytemuck::cast_slice(data));
    }

    /// Talker codebook-0 embedding row for `id` (`[d_model]`).
    pub fn codec_embed(&self, id: u32) -> &[f32] {
        let d = self.d();
        let s = id as usize * d;
        &self.codec_embedding[s..s + d]
    }

    /// M4.5: fuses `rmsnorm_fwd` + `rope_fwd` into one dispatch
    /// (`QKNORM_ROPE_BASE_FUSED`) when the device supports cooperative
    /// reductions - the non-paged sibling of `qwen3::serve::Engine::
    /// qk_norm_rope` (M4.2): this engine has no per-row `positions` buffer
    /// (a plain forward computes every row's RoPE position directly from its
    /// own row index, `rope_base.wgsl`'s own contract), so the fused kernel
    /// reproduces that arithmetic instead of requiring one. Falls back to
    /// the original unfused pair on a device without that capability (the
    /// CPU JIT), exactly like every other kernel in this family - see
    /// `qknorm_rope_base_fused.wgsl`'s own header for the derivation and the
    /// bit-identity argument. `heads` is `nh` for Q, `nkv` for K (the SAME
    /// `n * heads` flattening `block::rmsnorm_fwd`'s own row count already
    /// assumes); `n` is this call's row/token count, matching both the
    /// unfused `rope_fwd`'s `t` argument and this fused kernel's `tcols`.
    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope_base(&self, s: &mut Vec<Step>, ids: &KernelIds, x: &DeviceBuffer, w: &DeviceBuffer, out: &DeviceBuffer, hd: u32, heads: u32, n: u32, theta: f32) {
        let g = &self.gpu;
        if g.caps().workgroup_reductions {
            s.push(g.dispatch(
                QKNORM_ROPE_BASE_FUSED,
                &[x, w, out],
                &[n * heads, heads, hd, gpu_core::f(1e-6), gpu_core::f(theta), n],
                gpu_core::Dispatch::Workgroups(n * heads),
            ));
        } else {
            s.push(block::rmsnorm_fwd(g, ids, x, w, out, hd, n * heads, self.cfg.rms_norm_eps));
            s.push(block::rope_fwd(g, ids, out, n, heads, hd, heads * hd, n, theta));
        }
    }

    fn forward_steps(&self, n: u32) -> Vec<Step> {
        let c = &self.cfg;
        let d = c.d_model;
        let ff = c.d_ff;
        let hd = c.head_dim;
        let hq = c.q_dim();
        let hkv = c.kv_dim();
        let nh = c.n_heads;
        let nkv = c.n_kv_heads;
        let ids = only_fwd_ids();
        let ga = Gqa {
            b: 1,
            t: n,
            n_heads: nh,
            n_kv_heads: nkv,
            head_dim: hd,
        };
        let theta = c.rope_theta;
        let g = &self.gpu;
        let sc = &self.sc;
        let w = |name: &str| self.ps.w(name);
        let mut s: Vec<Step> = Vec::new();

        for l in 0..c.n_layers as usize {
            let p = |name: &str| format!("blocks.{l}.{name}");
            s.push(block::rmsnorm_fwd(g, &ids, &self.res[l], w(&p("ln1.weight")), &sc.xn1, d, n, self.cfg.rms_norm_eps));
            self.linear(&mut s, &sc.xn1, w(&p("attn.wq.weight")), &sc.q_pre, n, d, hq);
            self.linear(&mut s, &sc.xn1, w(&p("attn.wk.weight")), &sc.k_pre, n, d, hkv);
            self.linear(&mut s, &sc.xn1, w(&p("attn.wv.weight")), &sc.v, n, d, hkv);
            // M4.5: fused QK-norm+RoPE (2 dispatches) in place of the four
            // separate rmsnorm/rope pairs above.
            self.qk_norm_rope_base(&mut s, &ids, &sc.q_pre, w(&p("attn.q_norm.weight")), &sc.q, hd, nh, n, theta);
            self.qk_norm_rope_base(&mut s, &ids, &sc.k_pre, w(&p("attn.k_norm.weight")), &sc.k, hd, nkv, n, theta);
            s.extend(block::gqa_fwd(g, &ids, &ga, &sc.q, &sc.k, &sc.v, &sc.scores, &sc.probs, &sc.ctx));
            self.linear(&mut s, &sc.ctx, w(&p("attn.wo.weight")), &sc.proj, n, hq, d);
            s.push(g.step(ADD2, &[&self.res[l], &sc.proj, &sc.xmid], &[n * d], n * d));
            s.push(block::rmsnorm_fwd(g, &ids, &sc.xmid, w(&p("ln2.weight")), &sc.xn2, d, n, self.cfg.rms_norm_eps));
            self.linear(&mut s, &sc.xn2, w(&p("mlp.gate.weight")), &sc.gate_pre, n, d, ff);
            self.linear(&mut s, &sc.xn2, w(&p("mlp.up.weight")), &sc.up, n, d, ff);
            s.push(block::swiglu_fwd(g, &ids, &sc.gate_pre, &sc.up, &sc.h, n * ff));
            self.linear(&mut s, &sc.h, w(&p("mlp.down.weight")), &sc.mlp_out, n, ff, d);
            s.push(g.step(ADD2, &[&sc.xmid, &sc.mlp_out, &self.res[l + 1]], &[n * d], n * d));
        }
        let last = c.n_layers as usize;
        s.push(block::rmsnorm_fwd(g, &ids, &self.res[last], w("norm.weight"), &sc.xn_final, d, n, self.cfg.rms_norm_eps));
        s
    }

    /// Run the decoder over `inputs_embeds` (`[n, d_model]`, row-major) and return
    /// the final-norm hidden states (`[n, d_model]`).
    pub fn forward(&self, inputs_embeds: &[f32]) -> Vec<f32> {
        let d = self.d();
        let n = inputs_embeds.len() / d;
        assert_eq!(inputs_embeds.len(), n * d);
        assert!(n as u32 <= self.max_t, "context {n} exceeds max_t {}", self.max_t);
        self.gpu.write(&self.res[0], bytemuck::cast_slice(inputs_embeds));
        let steps = self.forward_steps(n as u32);
        self.gpu.submit(&[], &steps);
        self.gpu.read(&self.sc.xn_final, n * d)
    }

    /// Reset the incremental KV cache to an empty sequence (next `step` is pos 0).
    pub fn reset_cache(&self) {
        self.dec_pos.set(0);
    }

    /// The absolute position the next [`Self::step`] will decode.
    pub fn cache_pos(&self) -> u32 {
        self.dec_pos.get()
    }

    /// **Incremental KV-cache decode** of a single new token embedding (`[d_model]`)
    /// at the current cache position, returning the final-norm hidden state
    /// (`[d_model]`). This is the `O(T)`-per-token twin of [`Self::forward`]'s
    /// `O(T²)` recompute: the same Qwen3 block math, but K/V for the new token are
    /// projected, QK-normed, RoPE'd at the absolute position, appended to the
    /// persistent per-layer cache, and attended by a single query over positions
    /// `0..=pos`. Expressed entirely in the WGSL op set, so it runs on whatever
    /// backend `Gpu` selected (GPU or the wgsl-cpu JIT) — one engine, any device.
    pub fn step(&self, embed: &[f32]) -> Vec<f32> {
        let pos = self.dec_pos.get();
        let hidden = self.decode_cached(embed, pos);
        self.dec_pos.set(pos + 1);
        hidden
    }

    /// Position-dependent uniform contents for a cached decode step at `pos`.
    fn pu_params(&self, k: PosUniform, pos: u32) -> Vec<u32> {
        let c = &self.cfg;
        let (hd, hq, hkv) = (c.head_dim, c.q_dim(), c.kv_dim());
        let (nh, nkv) = (c.n_heads, c.n_kv_heads);
        let group = nh / nkv;
        let cap = self.max_t;
        let t = pos + 1;
        let scale = (1.0f32 / (hd as f32).sqrt()).to_bits();
        let theta = c.rope_theta.to_bits();
        match k {
            PosUniform::RopeQ => vec![1, nh, hd, hq, 0, pos, theta],
            PosUniform::RopeK => vec![1, nkv, hd, hkv, 0, pos, theta],
            PosUniform::Append => vec![hkv, pos],
            PosUniform::Scores => vec![nh, group, hd, t, cap, hkv, scale],
            PosUniform::Softmax => vec![nh, t, cap],
            PosUniform::Apply => vec![nh, group, hd, t, cap, hkv],
            // qknorm_rope_at_fused.wgsl's Params: rows, head_dim, eps,
            // rope_base, pos_base - rows is the head count in THIS buffer
            // (nh for Q, nkv for K), matching rmsnorm_fwd's own row count
            // for a one-token decode step.
            PosUniform::QkNormAtQ => vec![nh, hd, gpu_core::f(1e-6), theta, pos],
            PosUniform::QkNormAtK => vec![nkv, hd, gpu_core::f(1e-6), theta, pos],
        }
    }

    /// Build the decode tape ONCE: constant-shape steps bake their uniforms; the
    /// position-dependent steps per layer (seven on a device without
    /// `workgroup_reductions`, five when QKNORM_ROPE_AT_FUSED collapses the QK
    /// norm+RoPE pair into two fused pos-dependent dispatches instead of four -
    /// see M4.6) bind reusable uniform buffers that [`Self::decode_cached`]
    /// refreshes each token. Reused across all tokens, this removes the
    /// per-token host tape-rebuild the profiler flagged.
    fn build_dec_cache(&self) -> (Vec<Step>, Vec<(DeviceBuffer, PosUniform)>) {
        let c = &self.cfg;
        let (d, ff, hd) = (c.d_model, c.d_ff, c.head_dim);
        let (hq, hkv) = (c.q_dim(), c.kv_dim());
        let (nh, nkv) = (c.n_heads, c.n_kv_heads);
        let half = hd / 2;
        let cap = self.max_t;
        let g = &self.gpu;
        let sc = &self.sc;
        let ids = only_fwd_ids();
        let w = |name: &str| self.ps.w(name);
        let mut s: Vec<Step> = Vec::new();
        let mut pus: Vec<(DeviceBuffer, PosUniform)> = Vec::new();
        // A pos-dependent step: allocate its reusable uniform, record via step_buf,
        // return both so the caller pushes into `s` and `pus` (no captured borrows).
        // A position uniform depends on the position alone, so every layer
        // binds one buffer per kind instead of its own: a decode call then
        // rewrites a handful of buffers, not one per layer per kind.
        let shared: std::cell::RefCell<Vec<(usize, DeviceBuffer)>> = std::cell::RefCell::new(Vec::new());
        let posstep = |kind: usize, nfields: usize, bufs: &[&DeviceBuffer], threads: u32, pu: PosUniform| -> (Step, Option<DeviceBuffer>) {
            let existing = shared.borrow().iter().find(|(k, _)| *k == pu as usize).map(|(_, b)| b.clone());
            let (ub, fresh) = match existing {
                Some(ub) => (ub, false),
                None => {
                    let ub = g.uniform_dynamic(nfields);
                    shared.borrow_mut().push((pu as usize, ub.clone()));
                    (ub, true)
                }
            };
            (g.step_buf(kind, &ub, bufs, threads), fresh.then_some(ub))
        };
        let add_pos = |s: &mut Vec<Step>, pus: &mut Vec<(DeviceBuffer, PosUniform)>, pair: (Step, Option<DeviceBuffer>), pu: PosUniform| {
            s.push(pair.0);
            if let Some(ub) = pair.1 {
                pus.push((ub, pu));
            }
        };
        for l in 0..c.n_layers as usize {
            let p = |name: &str| format!("blocks.{l}.{name}");
            s.push(block::rmsnorm_fwd(g, &ids, &self.res[l], w(&p("ln1.weight")), &sc.xn1, d, 1, self.cfg.rms_norm_eps));
            self.linear(&mut s, &sc.xn1, w(&p("attn.wq.weight")), &sc.q_pre, 1, d, hq);
            self.linear(&mut s, &sc.xn1, w(&p("attn.wk.weight")), &sc.k_pre, 1, d, hkv);
            self.linear(&mut s, &sc.xn1, w(&p("attn.wv.weight")), &sc.v, 1, d, hkv);
            // M4.6: fused QKNORM_ROPE_AT_FUSED (2 dispatches, both
            // pos-dependent - see qknorm_rope_at_fused.wgsl's own header)
            // when the device supports cooperative reductions, in place of
            // the four separate rmsnorm_fwd/ROPE_AT dispatches below.
            if g.caps().workgroup_reductions {
                add_pos(&mut s, &mut pus, posstep(QKNORM_ROPE_AT_FUSED, 5, &[&sc.q_pre, w(&p("attn.q_norm.weight")), &sc.q], nh * 64, PosUniform::QkNormAtQ), PosUniform::QkNormAtQ);
                add_pos(&mut s, &mut pus, posstep(QKNORM_ROPE_AT_FUSED, 5, &[&sc.k_pre, w(&p("attn.k_norm.weight")), &sc.k], nkv * 64, PosUniform::QkNormAtK), PosUniform::QkNormAtK);
            } else {
                s.push(block::rmsnorm_fwd(g, &ids, &sc.q_pre, w(&p("attn.q_norm.weight")), &sc.q, hd, nh, self.cfg.rms_norm_eps));
                s.push(block::rmsnorm_fwd(g, &ids, &sc.k_pre, w(&p("attn.k_norm.weight")), &sc.k, hd, nkv, self.cfg.rms_norm_eps));
                add_pos(&mut s, &mut pus, posstep(ROPE_AT, 7, &[&sc.q], nh * half, PosUniform::RopeQ), PosUniform::RopeQ);
                add_pos(&mut s, &mut pus, posstep(ROPE_AT, 7, &[&sc.k], nkv * half, PosUniform::RopeK), PosUniform::RopeK);
            }
            add_pos(&mut s, &mut pus, posstep(KV_APPEND, 2, &[&sc.k, &self.kcache[l]], hkv, PosUniform::Append), PosUniform::Append);
            add_pos(&mut s, &mut pus, posstep(KV_APPEND, 2, &[&sc.v, &self.vcache[l]], hkv, PosUniform::Append), PosUniform::Append);
            add_pos(&mut s, &mut pus, posstep(ATTN_DECODE_SCORES, 7, &[&sc.q, &self.kcache[l], &sc.scores], nh * cap, PosUniform::Scores), PosUniform::Scores);
            add_pos(&mut s, &mut pus, posstep(DECODE_SOFTMAX, 3, &[&sc.scores, &sc.probs], nh, PosUniform::Softmax), PosUniform::Softmax);
            add_pos(&mut s, &mut pus, posstep(ATTN_DECODE_APPLY, 6, &[&sc.probs, &self.vcache[l], &sc.ctx], nh * hd, PosUniform::Apply), PosUniform::Apply);
            self.linear(&mut s, &sc.ctx, w(&p("attn.wo.weight")), &sc.proj, 1, hq, d);
            s.push(g.step(ADD2, &[&self.res[l], &sc.proj, &sc.xmid], &[d], d));
            s.push(block::rmsnorm_fwd(g, &ids, &sc.xmid, w(&p("ln2.weight")), &sc.xn2, d, 1, self.cfg.rms_norm_eps));
            self.linear(&mut s, &sc.xn2, w(&p("mlp.gate.weight")), &sc.gate_pre, 1, d, ff);
            self.linear(&mut s, &sc.xn2, w(&p("mlp.up.weight")), &sc.up, 1, d, ff);
            s.push(block::swiglu_fwd(g, &ids, &sc.gate_pre, &sc.up, &sc.h, ff));
            self.linear(&mut s, &sc.h, w(&p("mlp.down.weight")), &sc.mlp_out, 1, ff, d);
            s.push(g.step(ADD2, &[&sc.xmid, &sc.mlp_out, &self.res[l + 1]], &[d], d));
        }
        let last = c.n_layers as usize;
        s.push(block::rmsnorm_fwd(g, &ids, &self.res[last], w("norm.weight"), &sc.xn_final, d, 1, self.cfg.rms_norm_eps));
        (s, pus)
    }

    /// Incremental decode using the cached tape: refresh the position-dependent
    /// uniforms, submit the prebuilt steps, read the hidden state.
    fn decode_cached(&self, embed: &[f32], pos: u32) -> Vec<f32> {
        assert_eq!(embed.len(), self.cfg.d_model as usize, "step embed must be [d_model]");
        assert!(pos < self.max_t, "decode pos {pos} exceeds max_t {}", self.max_t);
        if self.dec_cache.borrow().is_none() {
            *self.dec_cache.borrow_mut() = Some(self.build_dec_cache());
        }
        let g = &self.gpu;
        g.write(&self.res[0], bytemuck::cast_slice(embed));
        let cache = self.dec_cache.borrow();
        let (steps, pus) = cache.as_ref().unwrap();
        for (ub, k) in pus {
            g.write(ub, &self.pu_params(*k, pos));
        }
        g.submit(&[], steps);
        g.read(&self.sc.xn_final, self.cfg.d_model as usize)
    }

    /// Codebook-0 logits (`[vocab]`) for a single final-norm hidden row. Shared
    /// host head used by the GPU/CPU recompute loop and the NPU loop alike.
    pub fn codec_head_logits(&self, hidden_row: &[f32]) -> Vec<f32> {
        let d = self.d();
        let v = self.cfg.vocab as usize;
        assert_eq!(hidden_row.len(), d);
        // `hostmath::matvec` is the AVX2+FMA, rayon-over-rows `matmul_abt`,
        // not the scalar row loop this replaced - the same head shape
        // (`[vocab, d_model]` against one hidden row) that call site's own doc
        // records as hundreds of ms per token when left scalar.
        model::hostmath::matvec(&self.codec_head, hidden_row, v, d)
    }
}

impl crate::prompt::TalkerHost for TalkerGen {
    fn d(&self) -> usize {
        self.cfg.d_model as usize
    }
    fn text(&self) -> &TextProjection {
        &self.text
    }
    fn codec_embed(&self, id: u32) -> &[f32] {
        TalkerGen::codec_embed(self, id)
    }
}

#[cfg(test)]
mod kv_tests {
    use super::*;
    use crate::config::TalkerConfig;
    use data::rng::Rng;
    use std::collections::HashMap;

    fn maxabs(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
    }

    /// The incremental KV-cache `step` must reproduce the `O(T²)` `forward`
    /// recompute for every prefix (the cache is algebraically exact) — same engine,
    /// same weights, so any difference is only attention reduction order.
    #[test]
    fn kv_step_matches_full_recompute() {
        let cfg = TalkerConfig::tiny(); // d16 L2 GQA 4/2 hd8 ff32
        let d = cfg.d_model as usize;
        let max_t = 8u32;
        let seq = 6usize;
        let mut rng = Rng::new(data::rng::random_seed());

        // Random decoder weights; norm/qk-norm/ln weights initialised to 1.
        let mut map: HashMap<String, Vec<f32>> = HashMap::new();
        for (name, count) in TalkerGen::decoder_param_list(&cfg) {
            let v = if name.contains("ln") || name.ends_with("norm.weight") {
                vec![1.0f32; count]
            } else {
                (0..count).map(|_| rng.next_gaussian() as f32 * 0.08).collect()
            };
            map.insert(name, v);
        }
        let tg = TalkerGen::from_decoder_map(cfg.clone(), &map, max_t);

        let embeds: Vec<f32> = (0..seq * d).map(|_| rng.next_gaussian() as f32).collect();

        // Incremental: feed one token at a time through the KV cache.
        tg.reset_cache();
        let inc: Vec<Vec<f32>> = (0..seq).map(|i| tg.step(&embeds[i * d..(i + 1) * d])).collect();

        // Reference: full recompute of each prefix; compare the last row.
        for i in 0..seq {
            let full = tg.forward(&embeds[..(i + 1) * d]);
            let last = &full[i * d..(i + 1) * d];
            let err = maxabs(&inc[i], last);
            assert!(err < 2e-3, "prefix {i}: KV step vs full recompute maxabs={err}");
        }
    }

    /// The shared-engine KV `step` must also match the INDEPENDENT ad-hoc
    /// `CpuTalker` KV oracle on the same weights — the direct evidence that the two
    /// tts engines (GPU `TalkerGen` + CPU `CpuTalker`) can collapse into this one.
    #[test]
    fn kv_step_matches_cpu_talker() {
        use crate::gen_kv::CpuTalker;
        let cfg = TalkerConfig::tiny();
        let d = cfg.d_model as usize;
        let map = random_decoder(&cfg, 20240727);
        let tg = TalkerGen::from_decoder_map(cfg.clone(), &map, 8);
        let mut cpu = CpuTalker::from_decoder_map(cfg.clone(), &map);
        let mut rng = Rng::new(data::rng::random_seed());
        tg.reset_cache();
        cpu.reset();
        let mut worst = 0f32;
        for _ in 0..6 {
            let e: Vec<f32> = (0..d).map(|_| rng.next_gaussian() as f32).collect();
            worst = worst.max(maxabs(&tg.step(&e), &cpu.step(&e)));
        }
        println!("kv_step vs CpuTalker: worst maxabs = {worst}");
        assert!(worst < 1e-2, "engine KV step vs CpuTalker oracle maxabs={worst}");
    }

    fn medium_cfg() -> TalkerConfig {
        let mut c = TalkerConfig::tiny();
        c.n_layers = 12;
        c.d_model = 512;
        c.head_dim = 128;
        c.n_heads = 8;
        c.n_kv_heads = 4;
        c.d_ff = 2048;
        c
    }

    fn random_decoder(cfg: &TalkerConfig, seed: u64) -> HashMap<String, Vec<f32>> {
        let mut rng = Rng::new(seed);
        let mut map = HashMap::new();
        for (name, count) in TalkerGen::decoder_param_list(cfg) {
            let v = if name.contains("ln") || name.ends_with("norm.weight") {
                vec![1.0f32; count]
            } else {
                (0..count).map(|_| rng.next_gaussian() as f32 * 0.02).collect()
            };
            map.insert(name, v);
        }
        map
    }

    /// Throughput: incremental KV `step` (O(T)/token) vs `forward` full-recompute
    /// (O(T²)) at growing context. Run with:
    ///   cargo test -p brain-tts --lib bench_kv_decode -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bench_kv_decode() {
        let cfg = medium_cfg();
        let d = cfg.d_model as usize;
        let max_t = 1200u32;
        let tg = TalkerGen::from_decoder_map(cfg.clone(), &random_decoder(&cfg, 7), max_t);
        let mut rng = Rng::new(data::rng::random_seed());
        let embed: Vec<f32> = (0..d).map(|_| rng.next_gaussian() as f32).collect();
        println!("Talker medium: d={} L={} heads={}/{} hd={} ff={}", cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.d_ff);
        for &ctx in &[128usize, 512, 1024] {
            // Prime the KV cache to `ctx` positions, then time one incremental step.
            tg.reset_cache();
            for _ in 0..ctx {
                tg.step(&embed);
            }
            let iters = 20;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                tg.step(&embed);
            }
            let kv_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            // O(T²) baseline: recompute the whole ctx-length prefix per token.
            let prefix: Vec<f32> = (0..ctx * d).map(|i| embed[i % d]).collect();
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                tg.forward(&prefix);
            }
            let full_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("ctx={ctx:>5}: KV step {kv_ms:>7.2} ms/tok ({:>6.1} tok/s)  |  full-recompute {full_ms:>8.2} ms/tok ({:>5.1} tok/s)  |  speedup {:.1}x", 1e3 / kv_ms, 1e3 / full_ms, full_ms / kv_ms);
        }
    }
}

/// M4.5: `TalkerGen::qk_norm_rope_base`'s fused dispatch must be bit-
/// identical to the unfused `rmsnorm_fwd` -> `rope_fwd` pair it collapsed -
/// not merely close, since normalizing then rotating the same values in the
/// same order is not a reassociation (the same argument `qwen3::serve`'s own
/// M4.2 test makes for its paged sibling). Runs against the SAME `q_pre`/
/// `k_pre` inputs a real `forward()` call's last layer already fused, so
/// this is a real A/B on real activations, not a synthetic input.
#[cfg(test)]
mod qk_norm_rope_base_fused_tests {
    use super::*;
    use crate::config::TalkerConfig;
    use data::rng::Rng;
    use std::collections::HashMap;

    fn random_decoder(cfg: &TalkerConfig, seed: u64) -> HashMap<String, Vec<f32>> {
        let mut rng = Rng::new(seed);
        let mut map = HashMap::new();
        for (name, count) in TalkerGen::decoder_param_list(cfg) {
            let v = if name.contains("ln") || name.ends_with("norm.weight") {
                vec![1.0f32; count]
            } else {
                (0..count).map(|_| rng.next_gaussian() as f32 * 0.08).collect()
            };
            map.insert(name, v);
        }
        map
    }

    #[test]
    fn qk_norm_rope_base_fused_is_bit_identical_to_the_unfused_pair() {
        let cfg = TalkerConfig::tiny(); // d16 L2 GQA 4/2 hd8 ff32
        let d = cfg.d_model as usize;
        let max_t = 8u32;
        let n_rows = 5u32;
        let map = random_decoder(&cfg, 987);
        let tg = TalkerGen::from_decoder_map(cfg.clone(), &map, max_t);

        let mut rng = Rng::new(data::rng::random_seed());
        let embeds: Vec<f32> = (0..n_rows as usize * d).map(|_| rng.next_gaussian() as f32).collect();
        let _ = tg.forward(&embeds);

        // `sc.q_pre`/`sc.k_pre`/`sc.q`/`sc.k` are reused every layer, so after
        // `forward` they still hold exactly the inputs/outputs the LAST
        // layer's fused dispatch consumed/produced.
        let l = cfg.n_layers as usize - 1;
        let (hd, nh, nkv) = (cfg.head_dim, cfg.n_heads, cfg.n_kv_heads);
        let g = &tg.gpu;
        let ids = only_fwd_ids();
        let w = |name: &str| tg.ps.w(&format!("blocks.{l}.{name}"));
        let theta = cfg.rope_theta;

        let unfused = |x: &DeviceBuffer, weight_name: &str, heads: u32| -> Vec<f32> {
            let out = g.storage((n_rows * heads * hd) as u64);
            let rms_step = block::rmsnorm_fwd(g, &ids, x, w(weight_name), &out, hd, n_rows * heads, cfg.rms_norm_eps);
            g.submit(&[], &[rms_step]);
            g.poll_wait();
            let rope_step = block::rope_fwd(g, &ids, &out, n_rows, heads, hd, heads * hd, n_rows, theta);
            g.submit(&[], &[rope_step]);
            g.poll_wait();
            g.read(&out, (n_rows * heads * hd) as usize)
        };

        let fused_q = g.read(&tg.sc.q, (n_rows * nh * hd) as usize);
        let ref_q = unfused(&tg.sc.q_pre, "attn.q_norm.weight", nh);
        assert_eq!(fused_q, ref_q, "M4.5: fused Q (norm+RoPE) must be bit-identical to the unfused pair");

        let fused_k = g.read(&tg.sc.k, (n_rows * nkv * hd) as usize);
        let ref_k = unfused(&tg.sc.k_pre, "attn.k_norm.weight", nkv);
        assert_eq!(fused_k, ref_k, "M4.5: fused K (norm+RoPE) must be bit-identical to the unfused pair");
    }
}

/// M4.6: the cached-tape decode step's fused `QKNORM_ROPE_AT_FUSED` dispatch
/// must be bit-identical to the unfused `rmsnorm_fwd` -> `ROPE_AT` pair it
/// collapsed - the same argument `qk_norm_rope_base_fused_tests` makes for
/// the prefill fused kernel, adapted to the decode-step/cached-tape shape:
/// one row per head (`n_rows = 1`), an absolute `pos_base` rewritten between
/// decode-tape reuses instead of a row-derived position. Steps the tape
/// forward THREE tokens (`pos` 0, 1, 2) before comparing, so this is not
/// exercising only the `pos = 0` case the fused kernel could special-case by
/// accident.
#[cfg(test)]
mod qk_norm_rope_at_fused_tests {
    use super::*;
    use crate::config::TalkerConfig;
    use data::rng::Rng;
    use std::collections::HashMap;

    fn random_decoder(cfg: &TalkerConfig, seed: u64) -> HashMap<String, Vec<f32>> {
        let mut rng = Rng::new(seed);
        let mut map = HashMap::new();
        for (name, count) in TalkerGen::decoder_param_list(cfg) {
            let v = if name.contains("ln") || name.ends_with("norm.weight") {
                vec![1.0f32; count]
            } else {
                (0..count).map(|_| rng.next_gaussian() as f32 * 0.08).collect()
            };
            map.insert(name, v);
        }
        map
    }

    #[test]
    fn qk_norm_rope_at_fused_is_bit_identical_to_the_unfused_pair() {
        let cfg = TalkerConfig::tiny(); // d16 L2 GQA 4/2 hd8 ff32
        let d = cfg.d_model as usize;
        let max_t = 8u32;
        let map = random_decoder(&cfg, 4242);
        let tg = TalkerGen::from_decoder_map(cfg.clone(), &map, max_t);

        tg.reset_cache();
        let mut rng = Rng::new(data::rng::random_seed());
        for _ in 0..3 {
            let e: Vec<f32> = (0..d).map(|_| rng.next_gaussian() as f32).collect();
            tg.step(&e);
        }

        // `sc.q_pre`/`sc.k_pre`/`sc.q`/`sc.k` are reused every layer AND every
        // step, so after the loop above they still hold exactly the inputs/
        // outputs the LAST layer's fused dispatch consumed/produced for the
        // just-completed step, at `pos = cache_pos() - 1`.
        let l = cfg.n_layers as usize - 1;
        let (hd, nh, nkv) = (cfg.head_dim, cfg.n_heads, cfg.n_kv_heads);
        let pos = tg.cache_pos() - 1;
        let g = &tg.gpu;
        let ids = only_fwd_ids();
        let w = |name: &str| tg.ps.w(&format!("blocks.{l}.{name}"));
        let theta = cfg.rope_theta;

        // Unfused reference: rmsnorm_fwd then ROPE_AT at the SAME absolute
        // position, on the SAME q_pre/k_pre inputs the fused dispatch read.
        let unfused = |x: &DeviceBuffer, weight_name: &str, heads: u32| -> Vec<f32> {
            let out = g.storage((heads * hd) as u64);
            let rms_step = block::rmsnorm_fwd(g, &ids, x, w(weight_name), &out, hd, heads, cfg.rms_norm_eps);
            g.submit(&[], &[rms_step]);
            g.poll_wait();
            let rope_step = g.step(ROPE_AT, &[&out], &[1, heads, hd, heads * hd, 0, pos, gpu_core::f(theta)], heads * (hd / 2));
            g.submit(&[], &[rope_step]);
            g.poll_wait();
            g.read(&out, (heads * hd) as usize)
        };

        let fused_q = g.read(&tg.sc.q, (nh * hd) as usize);
        let ref_q = unfused(&tg.sc.q_pre, "attn.q_norm.weight", nh);
        assert_eq!(fused_q, ref_q, "M4.6: fused decode-step Q (norm+RoPE-at) must be bit-identical to the unfused pair");

        let fused_k = g.read(&tg.sc.k, (nkv * hd) as usize);
        let ref_k = unfused(&tg.sc.k_pre, "attn.k_norm.weight", nkv);
        assert_eq!(fused_k, ref_k, "M4.6: fused decode-step K (norm+RoPE-at) must be bit-identical to the unfused pair");
    }
}

/// The coalesced RMSNorm this model now selects (`rmsnorm_rows`, via
/// `block::rms_variant` inside `block::rmsnorm_fwd`) is NOT bit-identical to
/// the per-element `rmsnorm` it replaced: 64 partial sums fold in a different
/// order. It was adopted for throughput, so what it computes is gated here,
/// against a HOST reference, at the shapes THIS model's decode tape really
/// dispatches - narrow rows are where the two reduction orders differ most,
/// and they are also the whole reason the swap is worth making.
#[cfg(test)]
mod rmsnorm_variant_agreement {
    use super::*;

    /// The slot really names the coalesced kernel. A registration this model
    /// gets wrong by one index does not fail - it silently dispatches a
    /// DIFFERENT kernel through the RMSNorm bindings.
    #[test]
    fn the_registered_slot_names_the_coalesced_kernel() {
        assert_eq!(PIPELINES[only_fwd_ids().rmsnorm_rows].0, "rmsnorm_rows");
    }

    #[test]
    fn the_decode_tape_norms_match_the_host_reference() {
        // The released 0.6B Talker: d_model 1024, 16/8 heads of 128 (see
        // `TalkerConfig`). `build_dec_cache` dispatches ln1/ln2/final at
        // `rows = 1` and the two QK-norms at a HEAD count.
        let shapes = [(1, 1024, "ln1/ln2/final norm at decode"), (16, 128, "q_norm at decode"), (8, 128, "k_norm at decode")];
        let gpu = gpu_core::testgpu::dev(&PIPELINES);
        block::assert_rmsnorm_variant_agrees(&gpu, &only_fwd_ids(), crate::config::TalkerConfig::tiny().rms_norm_eps, &shapes);
    }
}
