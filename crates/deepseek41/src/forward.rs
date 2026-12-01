// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The text forward of DeepSeek V4.1 Flash, assembled from the shared operations (every equation is a `model` op;
//! this file only wires them):
//!
//! embedding -> four hyper-connected copies (`model::mhc`, the one-sublayer lag) -> per layer: Engram on its layers
//! (`model::engram` hashing, row gather, the `engram_gate` op), attention (low-rank q, window KV in a ring, the KV
//! compressor `model::kv_compress` on KV sources, the lightning indexer and two-level candidates
//! `model::lightning_index` on index sources, cross-layer sharing `model::index_share`, partial interleaved RoPE
//! `model::rope_table`, sparse attention with sink `model::sparse_attn_sink`, inverse RoPE, grouped low-rank output
//! `model::grouped_oproj`), MoE (sqrt-softplus noaux router `model::moe::router_fwd_biased`, clamped SwiGLU experts
//! with the routing weight before `w2`, the shared expert) -> the final collapse, norm and head.
//!
//! [`Numerics::Quant`] applies every fake-quant the reference applies (`model::act_quant::FakeQuant`): the e4m3 1x32
//! activation quant in front of each fp8/fp4 GEMM, FQ8 of the window KV and of `o`, FQ4 of the indexer's queries and
//! keys and of the compressed KV, and the `w2` input of every expert after its routing weight (`q(w * h)`).
//!
//! Phase 1 executes on the host between operations (activations are host vectors; the router, experts and the Engram
//! gate run as device steps on the given `Gpu`, which may be the CPU backend): it is the parity-gated assembly, not
//! the served path. A device-resident graph with the same wiring is the next step.
//!
//! One prefill chunk from position 0, then single-token decode steps: the reference supports nothing else (its
//! compressor, indexer and window decode branches assume one token).

use std::collections::HashMap;

use gpu_core::{DeviceBuffer, Gpu};
use model::act_quant::FakeQuant;
use model::engram::{engram_gate_fwd, EngramGateShape, EngramIds, NgramHashLayout, NgramHistory};
use model::glu::{expert_fwd_glu_weight_first, GatedAct, GluIds, GluLayout, GluScratch, GluSpec, GluWeights};
use model::grouped_oproj::{grouped_oproj_host, OprojShape};
use model::hostmath::{linear_rows, rmsnorm_rows};
use model::index_share::{CandidateRole, LayerRoles, Producer, SharedState, Slot};
use model::kv_compress::{compressed_len, compressed_positions, CompressorState};
use model::lightning_index::{host as lix, CandidateBlocks, IndexerShape, Span};
use model::mhc::{host as mhc, MhcShape};
use model::moe::{router_fwd_biased, shared_expert_fwd_glu, MoeIds, MoeShape, RouterBias, RouterKind, SharedExpertIds, SharedExpertScratch};
use model::rope_table::{inv_freq_table, PairWindow, RopeTable};
use model::sparse_attn_sink::{sparse_attn_sink_host, window_indices, Numerics as AttnNumerics, SparseShape};

use crate::config::Deepseek41Config;
use crate::weights::Weights;

/// The device kernels the forward dispatches (register them on the `Gpu` it is given).
pub const KERNELS: &[(&str, &str)] = &[
    ("matmul", kernels::MATMUL),
    ("router_gate_sigmoid", kernels::ROUTER_GATE_SIGMOID),
    ("moe_linear_gated", kernels::MOE_LINEAR_GATED),
    ("glu_act", kernels::GLU_ACT),
    ("glu_act_bwd", kernels::GLU_ACT_BWD),
    ("silu_mul", kernels::SILU_MUL),
    ("scale_add", kernels::SCALE_ADD),
    ("add_inplace", kernels::ADD_INPLACE),
    ("sigmoid", kernels::SIGMOID),
    ("scale_row", kernels::SCALE_ROW),
    ("add2", kernels::ADD2),
    ("rows_gather_weighted", kernels::ROWS_GATHER_WEIGHTED),
    ("rows_gather_weighted_bwd", kernels::ROWS_GATHER_WEIGHTED_BWD),
    ("engram_gate", kernels::ENGRAM_GATE),
    ("engram_gate_bwd_rows", kernels::ENGRAM_GATE_BWD_ROWS),
    ("engram_gate_bwd_cols", kernels::ENGRAM_GATE_BWD_COLS),
    model::act_quant::KERNELS[0],
];

/// Which numerics the forward reproduces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Numerics {
    /// fp32 activations, no activation quantizer (the weights are the stored fp8/fp4 values, decoded).
    Fp32,
    /// Every activation fake-quant of the reference (see the module doc).
    Quant,
}

/// A stage tap: `(name, values)`, named as the reference goldens (`layers.<l>.attn.wq_a.out`, `norm.out`, ...).
pub type Tap<'a> = &'a mut dyn FnMut(&str, &[f32]);

struct Dev<'g> {
    g: &'g Gpu,
    matmul: usize,
    add_inplace: usize,
    moe: MoeIds,
    glu: GluIds,
    shared: SharedExpertIds,
    engram: EngramIds,
    bufs: HashMap<String, DeviceBuffer>,
}

impl Dev<'_> {
    fn buf(&self, name: &str) -> &DeviceBuffer {
        self.bufs.get(name).unwrap_or_else(|| panic!("device weight {name} not uploaded"))
    }
}

/// Per-sequence state: the position, each layer's window ring, the compressors' carried groups, the compressed KV and
/// index keys of their source layers, and the Engram n-gram history.
pub struct Cache {
    pos: usize,
    ring: Vec<Vec<f32>>,
    compressor: Vec<Option<CompressorState>>,
    ckv: Vec<Vec<f32>>,
    ikeys: Vec<Vec<f32>>,
    ngram: NgramHistory,
}

impl Cache {
    /// Positions consumed so far.
    pub fn pos(&self) -> usize {
        self.pos
    }
}

/// The assembled text model.
pub struct Model<'g> {
    pub cfg: Deepseek41Config,
    pub w: Weights,
    numerics: Numerics,
    dev: Dev<'g>,
    roles: LayerRoles,
    inv: Vec<Vec<f32>>,
    tables: Vec<RopeTable>,
    hc: MhcShape,
    eps: f32,
    layout: Option<NgramHashLayout>,
    token_class: Vec<u32>,
    cand: CandidateBlocks,
    image_token: u32,
    max_pos: usize,
    /// Blocks run: the first `layers` of the configuration.
    layers: usize,
}

/// Integer ids tapped exactly as two f32 halves, `<name>.hi` = `v >> 24` and `<name>.lo` = `v & 0xffffff` (the
/// release's Engram row ids are past f32's exact integers; the real-weight goldens store them so).
fn tap_split(tap: Tap, name: &str, ids: &[i64]) {
    tap(&format!("{name}.hi"), &ids.iter().map(|&v| (v >> 24) as f32).collect::<Vec<_>>());
    tap(&format!("{name}.lo"), &ids.iter().map(|&v| (v & 0xff_ffff) as f32).collect::<Vec<_>>());
}

fn fq(x: &[f32], k: usize, q: FakeQuant) -> Vec<f32> {
    q.host(x, k)
}

impl<'g> Model<'g> {
    /// Wire the model over a checkpoint. `token_class` is the Engram compressed vocabulary
    /// (`data::engram_vocab::compressed_vocab(tokenizer.json).map`). `layers` is how many blocks run: all of them
    /// (`cfg.n_layers`), or the first few, whose output then goes through the final collapse, norm and head (a
    /// truncated stack: the layers are exactly the release's, roles and sources by layer id). Only what those layers
    /// use is decoded and uploaded; routed experts are decoded and uploaded when the router selects them.
    pub fn new(g: &'g Gpu, cfg: Deepseek41Config, w: Weights, token_class: Vec<u32>, numerics: Numerics, layers: usize) -> Result<Model<'g>, String> {
        let t = &cfg.raw.text_config;
        if layers == 0 || layers > cfg.n_layers as usize {
            return Err(format!("forward: {layers} layers of {}", cfg.n_layers));
        }
        let n = layers;
        let below = |v: &[u32]| v.iter().map(|&x| x as usize).filter(|&x| x < n).collect::<Vec<_>>();
        let cand = Some(cfg.candidate_source as usize).filter(|&c| c < n);
        let roles = LayerRoles::resolve(&cfg.compress_ratios[..n], &below(&cfg.kv_sources), &below(&cfg.index_sources), cand)?;
        let rd = cfg.rope_dim;
        let yarn = model::yarn::YarnConfig {
            factor: t.rope_scaling.factor as f32,
            original_max_position_embeddings: t.rope_scaling.original_max_position_embeddings as u32,
            beta_fast: t.rope_scaling.beta_fast as f32,
            beta_slow: t.rope_scaling.beta_slow as f32,
            attention_factor: None,
        };
        let max_pos = t.max_position_embeddings as usize;
        let inv: Vec<Vec<f32>> = (0..n)
            .map(|l| {
                if cfg.compress_ratios[l] > 0 {
                    model::yarn::scaled_inv_freq(rd, t.compress_rope_theta as f32, &yarn).0
                } else {
                    model::rope_scaling::base_inv_freq(rd, t.rope_theta as f32)
                }
            })
            .collect();
        let tables = inv.iter().map(|f| inv_freq_table(f, max_pos)).collect();
        let hc = MhcShape { hc: cfg.hc, d: cfg.dim, sinkhorn_iters: t.hc_sinkhorn_iters, hc_eps: t.hc_eps as f32, norm_eps: t.rms_norm_eps as f32 };
        let layout = if cfg.engram.is_empty() {
            None
        } else {
            let classes = u64::from(t.engram_compressed_vocab_size);
            if token_class.len() != cfg.vocab as usize || token_class.iter().any(|&c| u64::from(c) >= classes) {
                return Err(format!("engram: the compressed vocabulary has {} entries, the model {} tokens and {classes} classes", token_class.len(), cfg.vocab));
            }
            let mult: Vec<Vec<i64>> = cfg.engram.iter().map(|e| model::engram::hash_multipliers(u64::from(e.layer), classes, cfg.engram_max_ngram as usize)).collect();
            let primes: Vec<Vec<Vec<i64>>> = cfg.engram.iter().map(|e| e.primes.iter().map(|o| o.iter().map(|&p| p as i64).collect()).collect()).collect();
            let pad = i64::from(token_class[t.engram_pad_token_id as usize]);
            Some(NgramHashLayout::new(cfg.engram_max_ngram as usize, cfg.engram_heads as usize, pad, &mult, &primes)?)
        };
        let k = |name: &str| g.kernel_index(name).ok_or_else(|| format!("kernel {name} not registered (deepseek41::forward::KERNELS)"));
        let mut dev = Dev {
            g,
            matmul: k("matmul")?,
            add_inplace: k("add_inplace")?,
            moe: MoeIds { router_gate: k("router_gate_sigmoid")?, linear_gated: k("moe_linear_gated")?, silu_mul: k("silu_mul")?, scale_add: k("scale_add")? },
            glu: GluIds { act: k("glu_act")?, act_bwd: k("glu_act_bwd")? },
            shared: SharedExpertIds { matmul: k("matmul")?, silu_mul: k("silu_mul")?, sigmoid: k("sigmoid")?, scale_row: k("scale_row")?, add2: k("add2")? },
            engram: EngramIds::by_name(g)?,
            bufs: HashMap::new(),
        };
        for l in 0..n {
            let f = |s: &str| format!("layers.{l}.ffn.{s}");
            for name in [f("gate.weight"), f("shared_experts.w1.weight"), f("shared_experts.w2.weight"), f("shared_experts.w3.weight")] {
                dev.bufs.insert(name.clone(), g.storage_init(&name, w.get(&name)?));
            }
            let mut bias = w.get(&f("gate.bias"))?.to_vec();
            bias.extend_from_slice(w.get(&f("gate.bias_vl"))?);
            dev.bufs.insert(f("gate.bias_sets"), g.storage_init("bias", &bias));
            if cfg.engram_table(l as u32).is_some() {
                let e = |s: &str| w.get(&format!("layers.{l}.engram.{s}"));
                let gw: Vec<f32> = e("q_weight")?.iter().zip(e("k_weight")?).map(|(a, b)| a * b).collect();
                dev.bufs.insert(format!("layers.{l}.engram.gate_w"), g.storage_init("gate_w", &gw));
            }
        }
        let cand = CandidateBlocks { block_size: t.candidate_block_size, topk_blocks: t.candidate_topk_blocks };
        Ok(Model { max_pos, eps: t.rms_norm_eps as f32, image_token: cfg.raw.image_token_id, cfg, w, numerics, dev, roles, inv, tables, hc, layout, token_class, cand, layers })
    }

    /// An empty sequence.
    pub fn cache(&self) -> Cache {
        let n = self.layers;
        let (hd, win) = (self.cfg.head_dim as usize, self.cfg.window as usize);
        Cache {
            pos: 0,
            ring: vec![vec![0.0; win * hd]; n],
            compressor: (0..n).map(|l| (self.roles.layer(l).kv == Producer::Own && self.cfg.compress_ratios[l] > 1).then(|| CompressorState::new(self.cfg.compress_ratios[l] as usize, hd))).collect(),
            ckv: vec![Vec::new(); n],
            ikeys: vec![Vec::new(); n],
            ngram: NgramHistory::new(),
        }
    }

    fn quant(&self) -> Option<FakeQuant> {
        (self.numerics == Numerics::Quant).then_some(FakeQuant::DEEPSEEK_E4M3)
    }

    /// The input of an fp8/fp4 GEMM: quantized 1x32 e4m3 in [`Numerics::Quant`].
    fn act(&self, x: &[f32], k: usize) -> Vec<f32> {
        match self.quant() {
            Some(q) => fq(x, k, q),
            None => x.to_vec(),
        }
    }

    fn wt(&self, name: &str) -> &[f32] {
        self.w.get(name).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Run `tokens` (the whole prompt at position 0, or one token after it) and return the last position's logits.
    /// Text only: no image spans (`token_types` all text).
    pub fn forward(&self, cache: &mut Cache, tokens: &[u32], tap: Tap) -> Result<Vec<f32>, String> {
        let s = tokens.len();
        let start = cache.pos;
        if s == 0 || (start > 0 && s != 1) {
            return Err(format!("forward: {s} tokens at position {start}; the reference runs one prefill chunk from 0, then one token per step"));
        }
        if start + s > self.max_pos {
            return Err(format!("forward: position {} is past max_position_embeddings", start + s));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t >= self.cfg.vocab || t == self.image_token) {
            return Err(format!("forward: token {t} is out of range or an image token (no vision input in the text forward)"));
        }
        let (d, hc) = (self.cfg.dim as usize, self.cfg.hc as usize);
        let embed = self.wt("embed.weight");
        let h: Vec<f32> = tokens.iter().flat_map(|&t| embed[t as usize * d..(t as usize + 1) * d].iter().copied()).collect();
        tap("embed.out", &h);
        let hash = match &self.layout {
            Some(layout) => {
                let cids: Vec<Option<i64>> = tokens.iter().map(|&t| Some(i64::from(self.token_class[t as usize]))).collect();
                let ids = cache.ngram.hash(layout, &cids);
                tap("engram_hash.out", &ids.iter().map(|&v| v as f32).collect::<Vec<_>>());
                tap_split(tap, "engram_hash.out", &ids);
                ids
            }
            None => Vec::new(),
        };
        let mut x: Vec<f32> = h.chunks(d).flat_map(|r| std::iter::repeat_n(r, hc).flatten().copied()).collect();
        let mut pre = mhc::identity_pre(&self.hc, s);
        let mut shared_topk: SharedState<Vec<i32>> = SharedState::default();
        let mut shared_cand: SharedState<Vec<bool>> = SharedState::default();
        for l in 0..self.layers {
            if let Some(ei) = self.cfg.engram.iter().position(|e| e.layer as usize == l) {
                x = self.engram(l, ei, &x, &hash, s, tap)?;
            }
            let p = |what: &str| format!("layers.{l}.{what}");
            tap(&p("in.x"), &x);
            tap(&p("in.pre_mix"), &pre);
            // attention sublayer
            let (_, amaps) = self.mixer(l, "attn", &x, s, tap);
            let u = mhc::pre(&self.hc, &x, &pre, hc, 0, s);
            tap(&p("hc_pre_attn"), &u);
            let a = rmsnorm_rows(&u, self.wt(&p("attn_norm.weight")), s, d, self.eps);
            tap(&p("attn_norm.out"), &a);
            let f = self.attention(l, cache, &a, s, start, &mut shared_topk, &mut shared_cand, tap)?;
            let y = mhc::post(&self.hc, &f, &x, &amaps, s);
            tap(&p("hc_post_attn"), &y);
            // FFN sublayer: its collapse reads the attention mixer's gains (the lag)
            let (_, fmaps) = self.mixer(l, "ffn", &y, s, tap);
            let u = mhc::pre(&self.hc, &y, &amaps, self.hc.mix() as usize, 0, s);
            tap(&p("hc_pre_ffn"), &u);
            let a = rmsnorm_rows(&u, self.wt(&p("ffn_norm.weight")), s, d, self.eps);
            tap(&p("ffn_norm.out"), &a);
            let f = self.moe(l, &a, s, tap);
            x = mhc::post(&self.hc, &f, &y, &fmaps, s);
            let mix = self.hc.mix() as usize;
            pre = (0..s).flat_map(|r| fmaps[r * mix..r * mix + hc].to_vec()).collect();
            tap(&p("out.x"), &x);
            tap(&p("out.pre_mix"), &pre);
        }
        let z = mhc::pre(&self.hc, &x, &pre, hc, 0, s);
        tap(&format!("layers.{}.final_hc_pre", self.layers - 1), &z);
        let zn = rmsnorm_rows(&z, self.wt("norm.weight"), s, d, self.eps);
        tap("norm.out", &zn);
        tap("head.in", &zn);
        let logits = linear_rows(&zn[(s - 1) * d..], self.wt("head.weight"), 1, d, self.cfg.vocab as usize);
        tap("logits", &logits);
        cache.pos += s;
        Ok(logits)
    }

    /// One hyper-connection mixer: `(mixes, maps)`, tapped as `hc_<which>.{hc_mixes,pre,post,comb}`.
    fn mixer(&self, l: usize, which: &str, x: &[f32], s: usize, tap: Tap) -> (Vec<f32>, Vec<f32>) {
        let w = |part: &str| self.wt(&format!("layers.{l}.hc_{which}_{part}"));
        let (mixes, _) = mhc::mixes(&self.hc, x, w("fn"), s);
        let maps = mhc::maps(&self.hc, &mixes, w("scale"), w("base"), s);
        let (hc, mix) = (self.cfg.hc as usize, self.hc.mix() as usize);
        tap(&format!("layers.{l}.hc_{which}.hc_mixes"), &mixes);
        for (part, lo, hi) in [("pre", 0, hc), ("post", hc, 2 * hc), ("comb", 2 * hc, mix)] {
            let v: Vec<f32> = (0..s).flat_map(|r| maps[r * mix + lo..r * mix + hi].to_vec()).collect();
            tap(&format!("layers.{l}.hc_{which}.{part}"), &v);
        }
        (mixes, maps)
    }

    /// Engram memory `ei` writing into the stream before block `l`.
    fn engram(&self, l: usize, ei: usize, x: &[f32], hash: &[i64], s: usize, tap: Tap) -> Result<Vec<f32>, String> {
        let layout = self.layout.as_ref().expect("an Engram layer implies a hash layout");
        let (d, hc, hd) = (self.cfg.dim as usize, self.cfg.hc as usize, self.cfg.engram_head_dim as usize);
        let (cols, layers) = (layout.columns(), layout.layers.len());
        let p = |what: &str| format!("layers.{l}.engram.{what}");
        tap(&p("in.x"), x);
        let ids: Vec<i64> = (0..s).flat_map(|r| hash[(r * layers + ei) * cols..(r * layers + ei + 1) * cols].to_vec()).collect();
        tap(&p("hash_ids"), &ids.iter().map(|&v| v as f32).collect::<Vec<_>>());
        tap_split(tap, &p("hash_ids"), &ids);
        let e = self.w.rows(&p("embed.weight"), &ids).map_err(|e| format!("engram layer {l}: {e}"))?;
        if e.len() != ids.len() * hd {
            return Err(format!("engram layer {l}: table rows are not {hd} wide"));
        }
        tap(&p("embed.out"), &e);
        let kvw = (hc + 1) * d;
        let kv = linear_rows(&self.act(&e, cols * hd), self.wt(&p("wkv.weight")), s, cols * hd, kvw);
        tap(&p("wkv.out"), &kv);
        let g = self.dev.g;
        let shape = EngramGateShape::new(s as u32, hc as u32, d as u32, self.eps, 1e-6);
        let mask = vec![1.0f32; s];
        let (xb, kvb, mb) = (g.storage_init("x", x), g.storage_init("kv", &kv), g.storage_init("mask", &mask));
        let (y, stat) = (g.storage((s * hc * d) as u64), g.storage((s * hc * 2) as u64));
        g.submit(&[], &[engram_gate_fwd(g, &self.dev.engram, &shape, &xb, &kvb, self.dev.buf(&p("gate_w")), &mb, &y, &stat)]);
        let out = g.read(&y, s * hc * d);
        tap(&p("out"), &out);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(&self, l: usize, cache: &mut Cache, a: &[f32], s: usize, start: usize, topk: &mut SharedState<Vec<i32>>, cand: &mut SharedState<Vec<bool>>, tap: Tap) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        let (d, heads, hd, rd) = (c.dim as usize, c.heads, c.head_dim as usize, c.rope_dim);
        let (qr_dim, win) = (c.q_lora as usize, c.window as usize);
        let p = |what: &str| format!("layers.{l}.attn.{what}");
        let table = &self.tables[l];
        let pos: Vec<u32> = (start..start + s).map(|v| v as u32).collect();
        let (qw, kw) = (PairWindow::tail(heads, hd as u32, rd), PairWindow::tail(1, hd as u32, rd));
        // low-rank q
        let qa = linear_rows(&self.act(a, d), self.wt(&p("wq_a.weight")), s, d, qr_dim);
        tap(&p("wq_a.out"), &qa);
        let qr = rmsnorm_rows(&qa, self.wt(&p("q_norm.weight")), s, qr_dim, self.eps);
        tap(&p("q_norm.out"), &qr);
        let mut q = linear_rows(&self.act(&qr, qr_dim), self.wt(&p("wq_b.weight")), s, qr_dim, heads as usize * hd);
        tap(&p("wq_b.out"), &q);
        qw.apply_host(&mut q, &pos, table, false);
        // window KV: this layer's own
        let kv0 = linear_rows(&self.act(a, d), self.wt(&p("wkv.weight")), s, d, hd);
        tap(&p("wkv.out"), &kv0);
        let mut kv = rmsnorm_rows(&kv0, self.wt(&p("kv_norm.weight")), s, hd, self.eps);
        tap(&p("kv_norm.out"), &kv);
        kw.apply_host(&mut kv, &pos, table, false);
        tap(&p("fq8_3d.in"), &kv);
        if let Some(fq8) = self.quant() {
            kv = fq(&kv, hd, fq8);
        }
        let ring = &mut cache.ring[l];
        for (i, &t) in pos.iter().enumerate().skip(s.saturating_sub(win)) {
            let slot = t as usize % win;
            ring[slot * hd..(slot + 1) * hd].copy_from_slice(&kv[i * hd..(i + 1) * hd]);
        }
        let mut kv_set = if start == 0 { kv.clone() } else { ring.clone() };
        let offset = (kv_set.len() / hd) as u32;
        tap(&p("window_kv"), &kv_set);
        let widx = window_indices(win as u32, s as u32, start as u32);
        tap(&p("window_idx"), &widx.iter().map(|&v| v as f32).collect::<Vec<_>>());
        let ww = widx.len() / s;
        let mut idx = widx.clone();
        let mut width = ww;
        let role = *self.roles.layer(l);
        if role.ratio > 0 {
            let ish = IndexerShape { heads: c.index_heads, head_dim: c.index_head_dim, rope_dim: rd, topk: c.index_topk, ratio: role.ratio };
            if role.kv == Producer::Own {
                self.compress(l, cache, a, s, start, &ish, tap)?;
            }
            let src = role.kv.layer(l).expect("a compressed layer has a KV source");
            let end = (start + s) as u32;
            let visible = compressed_len(end, role.ratio) as usize;
            let ckv = &cache.ckv[src][..visible * hd];
            tap(&p("compress_kv"), ckv);
            kv_set.extend_from_slice(ckv);
            if role.topk == Producer::Own {
                let list = self.indexer(l, cache, a, &qr, s, start, offset, &ish, &role.candidates, cand, tap)?;
                topk.publish(&self.roles, l, Slot::TopK, list)?;
            }
            let list = topk.read(&self.roles, l, Slot::TopK)?;
            tap(&p("compress_idx"), &list.iter().map(|&v| v as f32).collect::<Vec<_>>());
            let cw = list.len() / s;
            idx = (0..s).flat_map(|r| widx[r * ww..(r + 1) * ww].iter().chain(&list[r * cw..(r + 1) * cw]).copied().collect::<Vec<_>>()).collect();
            width = ww + cw;
        }
        tap(&p("sparse_attn.q"), &q);
        tap(&p("sparse_attn.kv"), &kv_set);
        tap(&p("sparse_attn.idx"), &idx.iter().map(|&v| v as f32).collect::<Vec<_>>());
        let shape = SparseShape { rows: s as u32, heads, head_dim: hd as u32, topk: width as u32, kv_rows: (kv_set.len() / hd) as u32 };
        let mut o = sparse_attn_sink_host(&q, &kv_set, self.wt(&p("attn_sink")), &idx, shape, (hd as f32).powf(-0.5), AttnNumerics::Exact);
        tap(&p("sparse_attn.out"), &o);
        qw.apply_host(&mut o, &pos, table, true);
        tap(&p("fq8_4d.in"), &o);
        let oshape = OprojShape { groups: c.o_groups, group_in: heads * hd as u32 / c.o_groups, rank: c.o_lora, out_dim: c.dim };
        let (r, out) = grouped_oproj_host(&o, s, self.wt(&p("wo_a.weight")), self.wt(&p("wo_b.weight")), oshape, self.quant());
        tap(&p("wo_b.in"), &r);
        tap(&p("wo_b.out"), &out);
        tap(&p("out"), &out);
        Ok(out)
    }

    /// A KV source's compressor: new latents of this call appended to its compressed KV (rotated at `j * ratio`,
    /// FQ4) and, for an index-key owner, its index keys.
    #[allow(clippy::too_many_arguments)]
    fn compress(&self, l: usize, cache: &mut Cache, a: &[f32], s: usize, start: usize, ish: &IndexerShape, tap: Tap) -> Result<(), String> {
        let c = &self.cfg;
        let (d, hd) = (c.dim as usize, c.head_dim as usize);
        let p = |what: &str| format!("layers.{l}.attn.{what}");
        let kvp = linear_rows(a, self.wt(&p("compressor.wkv.weight")), s, d, hd);
        let pooled = match cache.compressor[l].as_mut() {
            None => Some(kvp),
            Some(st) => {
                let gate = linear_rows(a, self.wt(&p("compressor.wgate.weight")), s, d, hd);
                if start == 0 {
                    Some(st.prefill(&kvp, &gate))
                } else {
                    st.decode(start as u32, &kvp, &gate)
                }
            }
        };
        let Some(pooled) = pooled else { return Ok(()) };
        let n = pooled.len() / hd;
        if n == 0 {
            return Ok(());
        }
        let latent = rmsnorm_rows(&pooled, self.wt(&p("compressor.norm.weight")), n, hd, self.eps);
        tap(&p("compressor.out"), &latent);
        let first = cache.ckv[l].len() / hd;
        if self.roles.layer(l).index_keys == Producer::Own {
            let mut keys = lix::index_keys(ish, &latent, hd, n, first, self.wt(&p("indexer.wk.weight")), self.wt(&p("indexer.k_norm.weight")), self.eps, &self.inv[l], None);
            tap(&p("indexer.fq4_k.in"), &keys);
            if self.quant().is_some() {
                keys = fq(&keys, ish.head_dim as usize, FakeQuant::E2m1Ue8m0x32);
            }
            cache.ikeys[l].extend_from_slice(&keys);
        }
        let mut cr = latent;
        let cpos = compressed_positions(first as u32, n as u32, ish.ratio);
        PairWindow::tail(1, hd as u32, c.rope_dim).apply_host(&mut cr, &cpos, &self.tables[l], false);
        tap(&p("fq4_e4m3_16.in"), &cr);
        if self.quant().is_some() {
            cr = fq(&cr, hd, FakeQuant::E2m1E4m3x16);
        }
        cache.ckv[l].extend_from_slice(&cr);
        Ok(())
    }

    /// An index source's indexer: the compressed positions each query attends (`+ offset`, `-1` pads).
    #[allow(clippy::too_many_arguments)]
    fn indexer(&self, l: usize, cache: &Cache, a: &[f32], qr: &[f32], s: usize, start: usize, offset: u32, ish: &IndexerShape, role: &CandidateRole, cand: &mut SharedState<Vec<bool>>, tap: Tap) -> Result<Vec<i32>, String> {
        let c = &self.cfg;
        let d = c.dim as usize;
        let p = |what: &str| format!("layers.{l}.attn.{what}");
        let ihd = ish.head_dim as usize;
        let mut q = lix::index_queries(ish, &self.act(qr, c.q_lora as usize), c.q_lora as usize, s, start, self.wt(&p("indexer.wq_b.weight")), &self.inv[l], None);
        tap(&p("indexer.fq4_q.in"), &q);
        if self.quant().is_some() {
            q = fq(&q, ihd, FakeQuant::E2m1Ue8m0x32);
        }
        let wp = linear_rows(a, self.wt(&p("indexer.weights_proj.weight")), s, d, ish.heads as usize);
        tap(&p("indexer.weights_proj.out"), &wp);
        let hw = lix::head_weights(ish, &wp);
        tap(&p("indexer.weights"), &hw);
        let src = self.roles.layer(l).index_keys.layer(l).ok_or_else(|| format!("layer {l}: an indexer without index keys"))?;
        let sp = Span::new(ish, s as u32, start as u32);
        let keys = &cache.ikeys[src][..sp.ncols as usize * ihd];
        tap(&p("indexer.index_k"), keys);
        let mut score = lix::scores(ish, sp, &q, keys, &hw);
        match *role {
            CandidateRole::Produce => {
                tap(&p("indexer.candidate_logits"), &score);
                let m = lix::candidate_blocks(ish, &self.cand, sp, &score);
                tap(&p("indexer.candidates"), &m.iter().map(|&b| b as u8 as f32).collect::<Vec<_>>());
                cand.publish(&self.roles, l, Slot::Candidates, m)?;
            }
            CandidateRole::Consume(_) => {
                let m = cand.read(&self.roles, l, Slot::Candidates)?;
                tap(&p("indexer.candidates_in"), &m.iter().map(|&b| b as u8 as f32).collect::<Vec<_>>());
                lix::mask_fill(&mut score, m);
            }
            CandidateRole::None => {}
        }
        tap(&p("indexer.score"), &score);
        let list = lix::topk_list(ish, sp, offset, &score);
        tap(&p("indexer.topk_idx"), &list.iter().map(|&v| v as f32).collect::<Vec<_>>());
        Ok(list)
    }

    /// The MoE sublayer on the device: router, routed experts (weight before `w2`), shared expert.
    fn moe(&self, l: usize, x: &[f32], s: usize, tap: Tap) -> Vec<f32> {
        let c = &self.cfg;
        let (d, ff, ne) = (c.dim as usize, c.moe_inter as usize, c.experts as usize);
        let t = &c.raw.text_config;
        let f = |what: &str| format!("layers.{l}.ffn.{what}");
        let dev = &self.dev;
        let g = dev.g;
        let kind = RouterKind::SqrtSoftplusNoAuxTc { norm_topk_prob: t.norm_topk_prob, routed_scaling: t.routed_scaling_factor as f32 };
        let spec = GluSpec { act: GatedAct::Clamped { limit: t.swiglu_limit as f32 }, layout: GluLayout::Separate };
        let shape = MoeShape { rows: s as u32, d_model: d as u32, moe_ff: ff as u32, n_experts: ne as u32, top_k: c.top_k };
        tap(&f("gate.in"), x);
        let xb = g.storage_init("x", x);
        let xq = g.storage_init("xq", &self.act(x, d));
        let row_set = model::routing::upload_experts(g, &vec![0u32; s]);
        let (logits, gate, probs) = (g.storage((s * ne) as u64), g.storage((s * ne) as u64), g.storage((s * ne) as u64));
        g.submit(
            &[],
            &[
                g.step(dev.matmul, &[&xb, dev.buf(&f("gate.weight")), &logits], &[s as u32, d as u32, ne as u32], (s * ne) as u32),
                router_fwd_biased(g, &dev.moe, kind, &shape, &logits, RouterBias::PerRow { table: dev.buf(&f("gate.bias_sets")), sets: 2, row_set: &row_set }, &gate, Some(&probs)),
            ],
        );
        let gate_h = g.read(&gate, s * ne);
        tap(&f("gate.scores"), &g.read(&probs, s * ne));
        let (mut ind, mut wts) = (Vec::new(), Vec::new());
        for r in 0..s {
            for e in 0..ne {
                if gate_h[r * ne + e] != 0.0 {
                    ind.push(e as f32);
                    wts.push(gate_h[r * ne + e]);
                }
            }
        }
        tap(&f("gate.indices_sorted"), &ind);
        tap(&f("gate.weights_sorted"), &wts);
        let acc = g.storage((s * d) as u64);
        let tmp = g.storage((s * d) as u64);
        let (gu, up, h, hw, eo) = (g.storage((s * ff) as u64), g.storage((s * ff) as u64), g.storage((s * ff) as u64), g.storage((s * ff) as u64), g.storage((s * d) as u64));
        g.submit(&[&acc], &[]);
        // only the selected experts, each decoded and uploaded for this call (an unselected expert's rows are all
        // zero-weighted, so skipping it changes nothing)
        let mut chosen: Vec<usize> = ind.iter().map(|&e| e as usize).collect();
        chosen.sort_unstable();
        chosen.dedup();
        for e in chosen {
            let upload = |p: &str| -> DeviceBuffer {
                let name = f(&format!("experts.{e}.{p}.weight"));
                g.storage_init(&name, &self.w.take(&name).unwrap_or_else(|err| panic!("{err}")))
            };
            let (w1, w3, w2) = (upload("w1"), upload("w3"), upload("w2"));
            let gw = GluWeights { gate_w: &w1, up_w: Some(&w3), down_w: &w2, gate_off: 0, down_off: 0 };
            let sc = GluScratch { gate_up: &gu, up: Some(&up), h: &h, expert_out: &eo };
            let mut steps = expert_fwd_glu_weight_first(g, &dev.moe, dev.add_inplace, &dev.glu, &spec, &shape, &xq, &gate, &gw, &sc, &hw, &tmp, e as u32, false, self.quant());
            steps.push(g.step(dev.add_inplace, &[&acc, &tmp], &[(s * d) as u32], (s * d) as u32));
            g.submit(&[], &steps);
        }
        let (out, mlp_out, unused) = (g.storage((s * d) as u64), g.storage((s * d) as u64), g.storage(s as u64));
        let scratch = SharedExpertScratch { gate_pre: &gu, up: &up, h: &h, mlp_out: &mlp_out, gate_logits: &unused, gate_scalar: &unused, scaled: &tmp };
        let steps = shared_expert_fwd_glu(g, &dev.shared, &dev.glu, &spec, None, s as u32, d as u32, ff as u32, &xq, dev.buf(&f("shared_experts.w1.weight")), dev.buf(&f("shared_experts.w3.weight")), dev.buf(&f("shared_experts.w2.weight")), None, &scratch, &acc, &out, self.quant());
        g.submit(&[], &steps);
        tap(&f("shared_experts.out"), &g.read(&mlp_out, s * d));
        let y = g.read(&out, s * d);
        tap(&f("out"), &y);
        y
    }
}
