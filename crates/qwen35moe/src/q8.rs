// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Int8 (DP4A) inference path for Qwen3.5's per-layer 256-expert sparse MoE
//! (`model::moe::expert_fwd_i8`, reused unchanged - see this module's own
//! `as_moe` adapter below for the one seam needed to call it). The GDN/GQA
//! mixer linears are quantized separately, through the shared
//! `model::ops::{Ops, Act, Weight}` façade driven by `model.rs` itself - this
//! module no longer owns or dispatches them (`Qwen35Q8::is_i8_linear` still
//! names both groups, since `model.rs`'s fp32-`ParamStore` role filter needs
//! one combined predicate regardless of which struct quantizes which leaf).
//!
//! ## Banks at the tier the checkpoint stores
//!
//! Each layer's routed experts of a projection are one bank ([`ExpertBank`]) at one tier: int8
//! ([`Bank8`]) or an affine K-quant ([`KqBank`], `model::moe_kq`: Q4_K as it is, Q5_K in 8-bit
//! codes), whichever [`Qwen35Q8::bank_tier`] names for it. A K-quant release therefore serves its experts at
//! their stored width (a Q4_K bank about 4.6 bits a weight instead of 9) and computes with the stored
//! values. Banks of one model may differ in tier (a Q4_K_M's Q6_K `ffn_down_exps`, which hold at int8,
//! beside its Q4_K gate and up). The shared expert rides in the banks as the last block where it has the
//! routed experts' shape and the same tier ([`Qwen35Q8::shared_in_banks`]); stored at another tier it is
//! held as `model::ops::Weight`s of its own. The int8 gather GEMV has a grouped prefill form; a K-quant bank
//! is gathered per slot at every row count.
//!
//! ## Which linears are quantized, and why
//!
//! **Quantized** (the attention/mixer + MoE-expert GEMMs - where nearly all
//! the FLOPs and, for the experts, nearly all the PARAMETERS live):
//! - GDN layers: `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`
//!   (via `model::ops::Weight` in `model.rs`, not this module).
//! - GQA layers: `q_proj`, `k_proj`, `v_proj`, `o_proj` (ditto).
//! - Every routed expert's `gate`/`up`/`down` (256 experts/layer at the real
//!   35B-A3B scale - by far the dominant share of total parameters: 256×3
//!   expert tensors per layer vs. 5-9 mixer tensors and 1 router tensor;
//!   quantized by this module).
//!
//! **Left fp32** (small, precision-sensitive, or not a GEMM at all):
//! - `mlp.router.weight`: the softmax router logit projection is `[d_model,
//!   n_experts]` - tiny next to a single expert's weights, let alone 256 of
//!   them - and it picks a hard top-k routing DECISION per token; a
//!   quantization-noised logit can flip which experts get selected entirely
//!   (not just perturb a continuous output), a qualitatively worse failure
//!   mode than a noised activation. Not a throughput bottleneck either way.
//! - `mlp.shared_expert_gate` and, where the shared expert is not in the banks and no tier rule
//!   names it, `mlp.shared_expert.{gate,up,down}`: ONE
//!   shared expert per layer vs. 256 routed ones - even though its own
//!   `shared_expert_intermediate_size` roughly matches one routed expert's
//!   `moe_intermediate_size` (512 vs 512 at the real scale), it is 1/256th of
//!   the routed-expert parameter mass per layer. `model::moe::
//!   shared_expert_fwd` also has no int8 counterpart today (only
//!   `expert_fwd`/`expert_fwd_i8` have a quantized sibling) - adding one
//!   would be new kernel work outside this task's "integration, not new
//!   math" scope, for a path that is not the bottleneck.
//! - `tok.weight`: the embedding is a gather (`embed.wgsl`), not a GEMM -
//!   there is no DP4A kernel it could dispatch to. The untied `lm_head` is
//!   NOT in this list: under an int8 policy `model.rs` holds it as an int8
//!   `model::ops::Weight` (the GGUF's own `Q8_0` `output.weight`, read once
//!   per decode pass instead of its fp32 expansion).
//! - Norms/RoPE/`A_log`/`dt_bias`/conv1d: not matmuls, untouched either way.
//!
//! ## The k%32 scale-group constraint, and why the real checkpoint always clears it
//!
//! `model::int8::quantize_weight` scales a weight per 32-element GROUP of the
//! contraction dimension `k` (`model::int8::GROUP`, GGUF `Q8_0`'s own block),
//! so every quantized linear's `k` must be a multiple of 32 (asserted in
//! `quantize_weight` itself - the same
//! constraint applies to the mixer linears' `model::ops::Weight::upload` in
//! `model.rs`). At the real 35B-A3B scale every `k` this module quantizes
//! against IS a multiple of 32 (`d_model=2048`, `moe_intermediate_size=512`,
//! ...) - real Transformer hidden widths are chosen to divide evenly for far
//! more demanding tiling reasons than this one. `Qwen35Config::tiny()`'s
//! deliberately tiny, deliberately ODD toy dimensions do NOT all clear this
//! bar (`moe_intermediate_size=10`, feeding every expert's `down`), so
//! `crates/qwen35moe/tests/it/model_i8_smoke.rs` exercises this module against a
//! bespoke small-but-int8-shaped config instead of `tiny()` verbatim - see
//! that test's own doc for why that is the right call rather than adding
//! silent per-tensor fp32-fallback logic here for a toy-scale-only edge case
//! that never occurs at any real checkpoint size.

use gpu_core::select::Dtype;
use gpu_core::{DeviceBuffer, Gpu, Step};
use model::gdn_mixer::GdnProj;
use model::gqa_mixer::GqaProj;
use model::moe_kq::{KqBank, KqKernels};
use model::ops::{TierPolicy, Weight};

pub use model::int8::quantize_weight;

use crate::config::Qwen35Config;

/// One projection of every expert of a layer as ONE fused int8 bank: expert
/// `e`'s `[n, k]` matrix is rows `e*n .. (e+1)*n` of a `[blocks * n, k/4]`
/// packed-word buffer with a `[blocks * n, k/32]` group-scale sibling - exactly
/// llama.cpp's own stacked-expert layout, so a Q8_0 GGUF becomes this by a byte
/// repack. One buffer per projection per layer (not one per expert) is what
/// lets a single `moe_i8_gemv_gather` dispatch serve every expert a token
/// routes to.
///
/// `blocks` is `n_experts`, plus one when the shared expert rides in the bank
/// as block `n_experts` (see [`Q8MoeLayer::router_ext`]).
pub struct Bank8 {
    pub packed: DeviceBuffer,
    pub scale: DeviceBuffer,
    /// Output width of one expert's matrix.
    pub n: u32,
    /// Input width (contraction dimension).
    pub k: u32,
    pub blocks: u32,
}

/// One projection's bank at the tier the checkpoint stores it in: int8 (a Q8_0
/// stack is a byte repack; other block formats fit within it) or an affine
/// K-quant (Q4_K as it is, Q5_K in 8-bit codes) held exactly as stored.
pub enum ExpertBank {
    I8(Bank8),
    Kq(KqBank),
}

impl ExpertBank {
    /// The tier the bank is held at.
    pub fn tier(&self) -> Dtype {
        match self {
            ExpertBank::I8(_) => Dtype::I8,
            ExpertBank::Kq(b) => b.tier(),
        }
    }

    /// Stacked matrices (experts, plus the shared expert when it rides along).
    pub fn blocks(&self) -> u32 {
        match self {
            ExpertBank::I8(b) => b.blocks,
            ExpertBank::Kq(b) => b.blocks,
        }
    }

    /// Output width of one expert's matrix.
    pub fn n(&self) -> u32 {
        match self {
            ExpertBank::I8(b) => b.n,
            ExpertBank::Kq(b) => b.n,
        }
    }

    /// Contraction width.
    pub fn k(&self) -> u32 {
        match self {
            ExpertBank::I8(b) => b.k,
            ExpertBank::Kq(b) => b.k,
        }
    }
}

/// One layer's routed experts (256 at real scale) as three fused banks, and -
/// when the shared expert fits the same shape and is held at the same tier -
/// the shared expert as the bank's last block.
pub struct Q8MoeLayer {
    pub gate: ExpertBank,
    pub up: ExpertBank,
    pub down: ExpertBank,
    /// `[n_experts + 1, d_model]` f32 router weight with the shared expert's
    /// gate row appended, so ONE matmul produces the routed logits and the
    /// shared gate's logit. `Some` exactly when the shared expert is in the
    /// banks; `None` leaves the shared expert on the fp32 path.
    pub router_ext: Option<Weight>,
}

impl Q8MoeLayer {
    pub fn shared_in_bank(&self) -> bool {
        self.router_ext.is_some()
    }
}

/// Resident int8 MoE-expert banks for every layer + shared
/// activation-quant scratch. Single-GPU only (no sharding - `moe` is a plain
/// `Vec` indexed by absolute layer index, not a `HashMap<usize, _>` of an
/// owned subset the way `qwen3::q8::Q8` supports for its sharded pipeline;
/// qwen35 multi-GPU sharding is separate, already-scoped follow-on work per
/// this task's own brief, not attempted here). The GDN/GQA mixer linears
/// live in `model.rs`'s own `weights: HashMap<String, model::ops::Weight>`
/// instead - see this module's doc.
pub struct Qwen35Q8 {
    pub moe: Vec<Q8MoeLayer>,
    /// The K-quant gather and group-sum kernels, resolved when any bank is a K-quant.
    pub kq: Option<KqKernels>,
    /// `[n_tokens]` per-token activation scale, shared by every quantized
    /// linear this module dispatches (one distinct input is live in
    /// `xq`/`sx` at a time - see [`Qwen35Q8::quant`]'s doc).
    pub sx: DeviceBuffer,
    /// `[n_tokens * d_model/4]` packed activation - `d_model` is the only
    /// width this module's sole quant call site (`xn2` feeding every
    /// expert's gate/up) ever reads.
    pub xq: DeviceBuffer,
    /// Rows `sx`/`xq` hold: the `n_tokens` they were built for.
    rows: u32,
    k_max_abs_row: usize,
    k_quant_pack: usize,
}

impl Qwen35Q8 {
    /// Is `name` (e.g. `blocks.5.self_attn.q_proj.weight` or
    /// `blocks.3.mlp.experts.17.down.weight`) one of the linears this tier
    /// quantizes? Mirrors `qwen3::q8::Q8::is_i8_linear`'s "leaf-name lookup"
    /// shape, extended with the per-expert-index prefix match the 256-expert
    /// MoE needs (an expert's own leaf embeds its index, so a fixed name
    /// list can't enumerate it directly).
    pub fn is_i8_linear(name: &str) -> bool {
        Self::is_mixer_linear(name) || Self::is_expert_linear(name)
    }

    /// Is `name` one of the GDN/GQA mixer projections (held as a `model::ops::Weight`)?
    pub fn is_mixer_linear(name: &str) -> bool {
        let mixer = |leaf: &str| GdnProj::ALL.iter().any(|p| p.tensor() == leaf) || GqaProj::ALL.iter().any(|p| p.tensor() == leaf);
        name.strip_prefix("blocks.").and_then(|r| r.split_once('.')).is_some_and(|(_, leaf)| mixer(leaf))
    }

    /// Is `name` one routed expert's gate, up or down projection
    /// (`blocks.{l}.mlp.experts.{e}.{gate,up,down}.weight`)? The router
    /// (`mlp.router.weight`) and shared expert (`mlp.shared_expert.*`,
    /// `mlp.shared_expert_gate.weight`) do NOT share the `mlp.experts.`
    /// prefix, so they are not.
    pub fn is_expert_linear(name: &str) -> bool {
        name.strip_prefix("blocks.")
            .and_then(|r| r.split_once('.'))
            .and_then(|(_, leaf)| leaf.strip_prefix("mlp.experts."))
            .is_some_and(|rest| rest.split_once('.').is_some_and(|(_idx, tail)| matches!(tail, "gate.weight" | "up.weight" | "down.weight")))
    }

    /// The leaf a policy is asked about for layer `layer`'s routed bank of `proj`
    /// (`gate`, `up` or `down`): expert 0's. The whole stacked tensor is one
    /// tier, so one expert speaks for all of them.
    pub fn bank_leaf(layer: usize, proj: &str) -> String {
        format!("blocks.{layer}.mlp.experts.0.{proj}.weight")
    }

    /// The brain name under which a layer's whole expert stack of one projection
    /// (`gate`, `up` or `down`) is served: every expert's `[out, in]` matrix back
    /// to back in expert order, exactly llama.cpp's own layout.
    pub fn bank_name(layer: usize, proj: &str) -> String {
        format!("blocks.{layer}.mlp.experts.{proj}.bank")
    }

    /// Layer `layer`'s shared-expert projection `proj`.
    pub fn shared_leaf(layer: usize, proj: &str) -> String {
        format!("blocks.{layer}.mlp.shared_expert.{proj}.weight")
    }

    /// The tier `tier` holds layer `layer`'s routed bank of `proj` at.
    pub fn bank_tier(tier: &TierPolicy, layer: usize, proj: &str) -> Dtype {
        tier.want(&Self::bank_leaf(layer, proj))
    }

    /// Whether `tier` puts the routed experts in banks (int8 or K-quant) rather than fp32 parameters. A policy
    /// that quantizes some bank and leaves another at floats is refused by name: the two run different MoE
    /// sublayers, and a bank cannot be made wider than it is stored.
    pub fn experts_banked(cfg: &Qwen35Config, tier: &TierPolicy) -> bool {
        let tiers: Vec<(usize, &str, Dtype)> = (0..cfg.n_layers as usize).flat_map(|l| ["gate", "up", "down"].map(|p| (l, p, Self::bank_tier(tier, l, p)))).collect();
        let banked = |t: Dtype| matches!(t, Dtype::I8 | Dtype::Q4K | Dtype::Q8K);
        for &(l, p, t) in &tiers {
            assert!(banked(t) || t == Dtype::F32, "qwen35moe: tier {t:?} is not implemented for layer {l}'s {p} experts (F32, I8, Q4K and Q8K only)");
        }
        let any = tiers.iter().any(|&(_, _, t)| banked(t));
        if let Some(&(l, p, _)) = tiers.iter().find(|&&(_, _, t)| any && !banked(t)) {
            panic!("qwen35moe: layer {l}'s {p} experts are held as floats beside quantized banks: the expert tier is one per model, floats or banks");
        }
        any
    }

    /// Whether the shared expert rides in the routed banks (as block `n_experts`): it has the routed experts'
    /// shape and no explicit rule of `tier` puts one of its projections at another tier than the routed bank it
    /// would join. Without a rule it follows the routed experts.
    pub fn shared_in_banks(cfg: &Qwen35Config, tier: &TierPolicy) -> bool {
        Self::shared_fits_bank(cfg)
            && (0..cfg.n_layers as usize).all(|l| ["gate", "up", "down"].iter().all(|p| tier.rule_for(&Self::shared_leaf(l, p)).is_none_or(|t| t == Self::bank_tier(tier, l, p))))
    }

    /// Is `name` one of the shared expert's three projections - the leaves that
    /// live in the int8 banks (as block `n_experts`) instead of the fp32 store
    /// whenever [`Self::shared_fits_bank`].
    pub fn is_shared_expert_linear(name: &str) -> bool {
        name.strip_prefix("blocks.")
            .and_then(|r| r.split_once('.'))
            .is_some_and(|(_, leaf)| matches!(leaf, "mlp.shared_expert.gate.weight" | "mlp.shared_expert.up.weight" | "mlp.shared_expert.down.weight"))
    }

    /// The shared expert can ride in the routed experts' banks only if its
    /// matrices have the routed experts' shape.
    pub fn shared_fits_bank(cfg: &Qwen35Config) -> bool {
        cfg.shared_expert_intermediate_size == cfg.moe_intermediate_size
    }

    /// Quantize+upload every layer's expert banks from `source`, one
    /// projection at a time (peak host RAM ~= one bank's packed words - a
    /// quarter of the fp32 bank - never the model; same discipline as
    /// `paramstore`'s own streaming load). `n_tokens = b*t`, matching the
    /// model's own activation extent.
    ///
    /// Each bank is held at the tier `tier` names for it
    /// ([`Self::bank_tier`]): int8, or a K-quant exactly as a K-quant
    /// checkpoint stores it. A source that lends llama.cpp's stacked tensors
    /// under [`Qwen35Q8::bank_name`] is read whole (a Q8_0 stack is a byte
    /// repack, a K-quant stack a row-by-row relayout); any other source (the
    /// tiny test checkpoints) is read expert by expert and assembled, so both
    /// land in the same bank layout.
    pub fn build(
        gpu: &Gpu,
        source: &dyn checkpoint::TensorSource,
        cfg: &Qwen35Config,
        tier: &TierPolicy,
        n_tokens: u32,
        k_max_abs_row: usize,
        k_quant_pack: usize,
    ) -> Qwen35Q8 {
        let mut up = paramstore::upload::Uploader::new(gpu);
        let (d, ff) = (cfg.d_model as usize, cfg.moe_intermediate_size as usize);
        let shared = Self::shared_in_banks(cfg, tier);

        let mut moe = Vec::with_capacity(cfg.n_layers as usize);
        for l in 0..cfg.n_layers as usize {
            let bank = |up: &mut paramstore::upload::Uploader, proj: &str, n: usize, k: usize| {
                build_bank(up, source, BankSpec { layer: l, proj, n, k, experts: cfg.n_experts as usize, with_shared: shared, want: Self::bank_tier(tier, l, proj) })
            };
            let gate = bank(&mut up, "gate", ff, d);
            let up_bank = bank(&mut up, "up", ff, d);
            let down = bank(&mut up, "down", d, ff);
            let router_ext = shared.then(|| {
                let mut w = Vec::with_capacity((cfg.n_experts as usize + 1) * d);
                for name in [format!("blocks.{l}.mlp.router.weight"), format!("blocks.{l}.mlp.shared_expert_gate.weight")] {
                    assert!(source.with_tensor(&name, &mut |t| w.extend_from_slice(t)), "qwen35 q8: missing {name}");
                }
                let (n, k) = (cfg.n_experts + 1, cfg.d_model);
                Weight::F32 { w: gpu.storage_init(&format!("blocks.{l}.mlp.router_ext"), &w), n, k }
            });
            moe.push(Q8MoeLayer { gate, up: up_bank, down, router_ext });
        }

        // `d_model` is the only width this module's sole quant call site
        // (`xn2`, feeding every expert's gate/up) ever reads -- the expert's
        // own `h` is quantized separately by `moe_swiglu_quant`.
        let sx = gpu.storage(model::int8::act_scale_len(n_tokens as usize, d).max(1) as u64);
        let xq = gpu.storage(((n_tokens as u64) * (d as u64) / 4).max(1));
        let any_kq = moe.iter().any(|m| [&m.gate, &m.up, &m.down].iter().any(|b| matches!(b, ExpertBank::Kq(_))));
        let kq = any_kq.then(|| KqKernels::resolve(gpu).unwrap_or_else(|e| panic!("qwen35moe: {e}")));
        Qwen35Q8 { moe, kq, sx, xq, rows: n_tokens, k_max_abs_row, k_quant_pack }
    }

    /// Quantize activation `x` `[n_tokens · k]` into `self.xq` with fresh
    /// group scales `self.sx`. Call once per distinct input (shared by
    /// every linear that reads that SAME input, e.g. xn1 -> q/k/v-proj); a
    /// later `quant` call for a DIFFERENT input safely overwrites `xq`/`sx`
    /// once every earlier consumer's step has already been pushed ahead of it
    /// in the same (or an earlier, already-submitted) step list - identical in
    /// spirit to `qwen3::q8::Q8::quant`'s own doc.
    /// `n_tokens` may not exceed [`Self::rows`]: the packing would be written past
    /// the end of `xq`/`sx` (a wider pass packs into buffers of its own with
    /// [`Self::quant_into`]).
    pub fn quant(&self, gpu: &Gpu, s: &mut Vec<Step>, x: &DeviceBuffer, k: u32, n_tokens: u32) {
        assert!(n_tokens <= self.rows, "qwen35 q8: {n_tokens} rows do not fit the {}-row activation packing", self.rows);
        self.quant_into(gpu, s, x, k, n_tokens, &self.xq, &self.sx);
    }

    /// [`Self::quant`] into caller-owned `xq` (`[n_tokens * k / 4]`) and `sx`
    /// (`act_scale_len(n_tokens, k)`).
    #[allow(clippy::too_many_arguments)]
    pub fn quant_into(&self, gpu: &Gpu, s: &mut Vec<Step>, x: &DeviceBuffer, k: u32, n_tokens: u32, xq: &DeviceBuffer, sx: &DeviceBuffer) {
        s.push(gpu.step(self.k_max_abs_row, &[x, sx], &[n_tokens, k], n_tokens));
        s.push(gpu.step(self.k_quant_pack, &[x, sx, xq], &[n_tokens, k], n_tokens * k / 4));
    }

    /// Rows the shared activation packing holds.
    pub fn rows(&self) -> u32 {
        self.rows
    }
}

/// Which bank [`build_bank`] builds.
struct BankSpec<'a> {
    layer: usize,
    /// `gate`, `up` or `down`.
    proj: &'a str,
    /// Output width of one expert's matrix.
    n: usize,
    /// Contraction width.
    k: usize,
    experts: usize,
    /// The shared expert is appended as the last block.
    with_shared: bool,
    /// The tier the bank is held at.
    want: Dtype,
}

/// One fused bank of `proj` (`gate`/`up`: `[ff, d]` per expert; `down`: `[d,
/// ff]`), the shared expert appended as the last block when `with_shared`.
fn build_bank(up: &mut paramstore::upload::Uploader, source: &dyn checkpoint::TensorSource, spec: BankSpec) -> ExpertBank {
    let BankSpec { layer, proj, n, k, experts: e, with_shared, want } = spec;
    // (source tensor, rows it contributes)
    let mut parts: Vec<(String, usize)> = Vec::new();
    let stacked = Qwen35Q8::bank_name(layer, proj);
    if source.numel(&stacked) == Some(e * n * k) {
        parts.push((stacked, e * n));
    } else {
        parts.extend((0..e).map(|ei| (format!("blocks.{layer}.mlp.experts.{ei}.{proj}.weight"), n)));
    }
    if with_shared {
        parts.push((Qwen35Q8::shared_leaf(layer, proj), n));
    }
    let blocks = (e + usize::from(with_shared)) as u32;
    let gpu = up.gpu();
    if matches!(want, Dtype::Q4K | Dtype::Q8K) {
        let after_chunk = &mut |bytes: u64, plane: &DeviceBuffer| {
            up.account(bytes);
            up.maybe_drain(plane);
        };
        let bank = gguf::upload_kq_bank(gpu, source, &parts, n, k, want, after_chunk).unwrap_or_else(|e| panic!("qwen35moe: layer {layer} {proj} experts at {want:?}: {e}"));
        assert_eq!(bank.blocks, blocks, "layer {layer} {proj}: the bank holds {} matrices, expected {blocks}", bank.blocks);
        return ExpertBank::Kq(bank);
    }
    assert_eq!(want, Dtype::I8, "qwen35moe: layer {layer} {proj} experts at {want:?}: only int8 and K-quant banks are built");
    let rows: usize = parts.iter().map(|p| p.1).sum();
    gpu.binds_whole(&format!("qwen35moe: layer {layer}'s int8 {proj} expert bank ({blocks} x [{n}, {k}])"), (rows * k) as u64).unwrap_or_else(|err| panic!("{err}"));
    let (packed, scale) = (gpu.storage((rows * k / 4) as u64), gpu.storage((rows * k / model::int8::GROUP) as u64));
    let (mut word_off, mut scale_off) = (0u64, 0u64);
    for (name, part_rows) in &parts {
        let (words, scales) =
            model::int8::quantize_from(source, name, *part_rows, k).unwrap_or_else(|| panic!("qwen35 q8: '{name}' is not present in this source"));
        gpu.write_at(&packed, word_off, &words);
        gpu.write_f32_at(&scale, scale_off, &scales);
        word_off += words.len() as u64;
        scale_off += scales.len() as u64;
        up.account(4 * (words.len() + scales.len()) as u64);
        up.maybe_drain(&packed);
    }
    ExpertBank::I8(Bank8 { packed, scale, n: n as u32, k: k as u32, blocks })
}
