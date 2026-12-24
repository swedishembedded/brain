// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The Gated DeltaNet mixer's LoRA/dtype-agnostic internals: depthwise causal
//! conv1d, the query/key/value split, L2-normalize, decay-gate expansion,
//! chunked recurrence ([`crate::gdn::gdn_chunk_fwd`]/[`crate::gdn::
//! gdn_chunk_bwd`]), and the gated RMSNorm - everything between a layer's
//! `in_proj_*` projections and its `out_proj`. Both `qwen35` and `qwen35moe`
//! run byte-identical code here (verified by `crates/model/tests/
//! gdn_mixer_equivalence.rs`); only the projections around this differ per
//! model (LoRA adapters, and for `qwen35moe`, `model::ops::Weight` int8
//! dispatch) - [`crate::block`]'s own module doc states the reason: "Linear
//! projections stay in the model (they carry model-specific concerns such as
//! LoRA adapters and bias)".
//!
//! [`gdn_mixer_fwd`] takes the layer's ALREADY-projected `mixed_qkv`/`bproj`/
//! `aproj`/`z` (the caller's own `in_proj_qkv`/`in_proj_b`/`in_proj_a`/
//! `in_proj_z` outputs) and returns `gated`, ready for the caller's own
//! `out_proj`. [`gdn_mixer_bwd`] is the exact mirror: it takes `d_gated` (the
//! caller's own `out_proj` backward output) and returns `(d_mixed_qkv,
//! d_bproj, d_aproj, d_z)` for the caller's own `in_proj_*` backward.
//! [`gdn_layer_bwd`] is the whole layer's backward around it - the order and
//! accumulation of the five projections' backwards - with each projection's
//! own backward asked of the model ([`ProjBwd`], [`GdnProj`]), so every trainer of this
//! layer runs one implementation of it.

use gpu_core::{f, DeviceBuffer, Gpu, Step};

use gpu_core::conv::{conv1d_bwd, conv1d_fwd, Conv1d, ConvKernels};

use crate::block::{kv_expand_bwd, kv_expand_fwd, rmsnorm_bwd, rmsnorm_fwd, KernelIds, ProjBwd, UNREGISTERED};
use crate::gdn::{
    gdn_chunk_bwd_tokens, gdn_chunk_bwd_with, gdn_chunk_fwd, gdn_chunk_fwd_tokens, gdn_chunk_fwd_train, gdn_chunk_fwd_train_tokens, gdn_qk_bwd_tokens, gdn_recurrent_step, tokens_prefix_offered, GdnBwdIds, GdnBwdScratchBufs, GdnChunkMajorOut, GdnIds, GdnRecurrentScratch, GdnScratchBufs, GdnTokScratchBufs, GdnTokenInputs,
    GdnScratchTrainBufs, GdnShape, GdnWyBackward,
};

/// Kernel-pipeline indices [`gdn_mixer_fwd`]/[`gdn_mixer_bwd`] dispatch,
/// beyond the sub-Ids they bundle. Resolved by the calling model against its
/// own registered pipeline list, same convention as [`crate::block::
/// GqaAttnIds`].
#[derive(Clone, Copy)]
pub struct GdnMixerIds {
    /// `rmsnorm`/`rms_inv`/`rmsnorm_dx`/`rmsnorm_dw` for the gated RMSNorm.
    pub kernels: KernelIds,
    /// Depthwise causal conv1d fwd/dx/dw (`crates/gpu-core/src/conv.rs`).
    pub conv: ConvKernels,
    /// [`crate::gdn::gdn_chunk_fwd`]/[`crate::gdn::gdn_chunk_fwd_train`]'s own ids.
    pub chunk: GdnIds,
    /// [`crate::gdn::gdn_chunk_bwd`]'s own ids, beyond `chunk` - unused by
    /// [`gdn_mixer_fwd`], only [`gdn_mixer_bwd`] reads this field.
    pub chunk_bwd: GdnBwdIds,
    pub nlc_nchw: usize,
    pub nchw_nlc: usize,
    pub silu: usize,
    pub silu_bwd: usize,
    pub concat_split: usize,
    pub concat2: usize,
    pub l2norm_scale: usize,
    pub l2norm_scale_dx: usize,
    pub sigmoid: usize,
    pub sigmoid_bwd: usize,
    pub gdn_decay_gate: usize,
    pub gdn_decay_gate_bwd: usize,
    pub kv_expand: usize,
    pub kv_expand_bwd: usize,
    pub gdn_layout_permute: usize,
    pub mul: usize,
    pub bias_grad: usize,
}

impl GdnMixerIds {
    /// Every slot resolved by name in `g`'s pipeline list ([`crate::block::kernel_slot`]), once, where a model is
    /// built: what a Qwen3.5 decoder's resident, streamed and benchmark builds all dispatch the mixer through.
    pub fn resolve(g: &Gpu) -> GdnMixerIds {
        let k = |name: &str| crate::block::kernel_slot(g, name);
        GdnMixerIds {
            kernels: KernelIds::resolve(g),
            conv: ConvKernels { fwd: k("conv1d"), dx: k("conv1d_dx"), dw: k("conv1d_dw") },
            chunk: GdnIds::resolve(g),
            chunk_bwd: GdnBwdIds::resolve(g),
            nlc_nchw: k("nlc_nchw"),
            nchw_nlc: k("nchw_nlc"),
            silu: k("silu"),
            silu_bwd: k("silu_bwd"),
            concat_split: k("concat_split"),
            concat2: k("concat2"),
            l2norm_scale: k("l2norm_scale"),
            l2norm_scale_dx: k("l2norm_scale_dx"),
            sigmoid: k("sigmoid"),
            sigmoid_bwd: k("sigmoid_bwd"),
            gdn_decay_gate: k("gdn_decay_gate"),
            gdn_decay_gate_bwd: k("gdn_decay_gate_bwd"),
            kv_expand: k("kv_expand"),
            kv_expand_bwd: k("kv_expand_bwd"),
            gdn_layout_permute: k("gdn_layout_permute"),
            mul: k("mul"),
            bias_grad: k("bias_grad"),
        }
    }

    /// The slots [`gdn_mixer_stream_fwd`] dispatches for an inference forward, resolved by name in `g`'s pipeline list
    /// (which must hold [`FORWARD_KERNELS`]); every backward slot is [`UNREGISTERED`], so a backward on these ids fails
    /// loudly instead of running the kernel at index 0.
    pub fn resolve_forward(g: &Gpu) -> GdnMixerIds {
        let k = |name: &str| crate::block::kernel_slot(g, name);
        let bwd = UNREGISTERED;
        let kernels = KernelIds {
            rmsnorm: k("rmsnorm"),
            rms_inv: bwd,
            rmsnorm_dx: bwd,
            rmsnorm_dx_rows: bwd,
            rmsnorm_dw: bwd,
            rope: bwd,
            rope_bwd: bwd,
            gqa_scores: bwd,
            gqa_apply: bwd,
            attn_softmax: bwd,
            gqa_dscores: bwd,
            gqa_dv: bwd,
            gqa_dq: bwd,
            gqa_dk: bwd,
            silu_mul: bwd,
            silu_da: bwd,
            silu_db: bwd,
            rmsnorm_rows: g.kernel_index("rmsnorm_rows").unwrap_or(UNREGISTERED),
        };
        let chunk_bwd = GdnBwdIds {
            splice_add: bwd,
            row_dot: bwd,
            scale_add: bwd,
            reverse_cumsum_step: bwd,
            ut_bwd_dattn0: bwd,
            ut_bwd_dtmat: bwd,
            mask_strict_lower_bwd: bwd,
            decay_mask_bwd: bwd,
            decay_scale_bwd: bwd,
            decay_scale_bwd_last: bwd,
            state_decay_bwd_dscale: bwd,
        };
        GdnMixerIds {
            kernels,
            conv: ConvKernels { fwd: k("conv1d"), dx: bwd, dw: bwd },
            chunk: GdnIds::resolve(g),
            chunk_bwd,
            nlc_nchw: k("nlc_nchw"),
            nchw_nlc: k("nchw_nlc"),
            silu: k("silu"),
            silu_bwd: bwd,
            concat_split: k("concat_split"),
            concat2: k("concat2"),
            l2norm_scale: k("l2norm_scale"),
            l2norm_scale_dx: bwd,
            sigmoid: k("sigmoid"),
            sigmoid_bwd: bwd,
            gdn_decay_gate: k("gdn_decay_gate"),
            gdn_decay_gate_bwd: bwd,
            kv_expand: k("kv_expand"),
            kv_expand_bwd: bwd,
            gdn_layout_permute: k("gdn_layout_permute"),
            mul: k("mul"),
            bias_grad: bwd,
        }
    }
}

/// The kernels an inference [`gdn_mixer_stream_fwd`] dispatches ([`GdnMixerIds::resolve_forward`]), for a model's
/// pipeline list.
pub const FORWARD_KERNELS: &[(&str, &str)] = &[
    ("rmsnorm", kernels::RMSNORM),
    ("conv1d", kernels::CONV1D),
    ("bmm", kernels::BMM),
    ("bmm_acc", kernels::BMM_ACC),
    ("gdn_chunk_cumsum_step", kernels::GDN_CHUNK_CUMSUM_STEP),
    ("gdn_decay_mask", kernels::GDN_DECAY_MASK),
    ("gdn_mask_strict_lower", kernels::GDN_MASK_STRICT_LOWER),
    ("gdn_ut_step", kernels::GDN_UT_STEP),
    ("gdn_add_identity", kernels::GDN_ADD_IDENTITY),
    ("scale_row", kernels::SCALE_ROW),
    ("gdn_row_scale_off", kernels::GDN_ROW_SCALE_OFF),
    ("gdn_decay_scale", kernels::GDN_DECAY_SCALE),
    ("gdn_state_decay", kernels::GDN_STATE_DECAY),
    ("exp", kernels::EXP),
    ("sub", kernels::SUB),
    ("mul", kernels::MUL),
    ("region_copy", kernels::REGION_COPY),
    ("nlc_nchw", kernels::NLC_NCHW),
    ("nchw_nlc", kernels::NCHW_NLC),
    ("silu", kernels::SILU),
    ("concat_split", kernels::CONCAT_SPLIT),
    ("concat2", kernels::CONCAT2),
    ("l2norm_scale", kernels::L2NORM_SCALE),
    ("sigmoid", kernels::SIGMOID),
    ("gdn_decay_gate", kernels::GDN_DECAY_GATE),
    ("kv_expand", kernels::KV_EXPAND),
    ("gdn_layout_permute", kernels::GDN_LAYOUT_PERMUTE),
];

/// The mixer's shape, beyond the pure chunked-recurrence [`GdnShape`] it
/// wraps (`gdn.h`/`gdn.dk`/`gdn.dv` are `linear_num_value_heads`/
/// `linear_key_head_dim`/`linear_value_head_dim`). `nkh` (`linear_num_key_heads`)
/// and `conv_kernel` (`linear_conv_kernel_dim`) are the only two dims this
/// layer needs beyond what feeds the chunked recurrence directly - every
/// other width (`key_dim`/`value_dim`/`conv_dim`/`group`) is derived below,
/// mirroring [`GdnShape`]'s own `n_chunks`/`bh`/`bhc` computed-method
/// convention rather than storing a redundant field a caller could pass out
/// of sync with the others.
#[derive(Clone, Copy)]
pub struct GdnMixerShape {
    pub gdn: GdnShape,
    pub nkh: u32,
    pub conv_kernel: u32,
    /// The gated output RMSNorm's epsilon (the checkpoint's `rms_norm_eps`).
    pub rms_eps: f32,
    /// The activation of the gated RMSNorm's gate `z`.
    pub out_gate: GdnOutputGate,
}

/// The activation the gated RMSNorm applies to its gate `z`: `normed * act(z)`. Qwen3.5 uses SiLU; Qwen4's release
/// config (`output_gate_type`) selects the sigmoid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnOutputGate {
    Silu,
    Sigmoid,
}

impl GdnOutputGate {
    /// The forward and backward kernel slots of the activation (`silu`/`silu_bwd` or `sigmoid`/`sigmoid_bwd`: both
    /// backwards take the pre-activation).
    fn kernels(self, ids: &GdnMixerIds) -> (usize, usize) {
        match self {
            GdnOutputGate::Silu => (ids.silu, ids.silu_bwd),
            GdnOutputGate::Sigmoid => (ids.sigmoid, ids.sigmoid_bwd),
        }
    }
}

impl GdnMixerShape {
    /// Whether the native fused pooled, streaming, verify and segment kernels serve this gate: their gated norm is
    /// SiLU-only. The one-sequence decode kernel (`gdn_decode`) takes either gate ([`Self::decode_gate_param`]).
    pub(crate) fn native_gate(&self) -> bool {
        self.out_gate == GdnOutputGate::Silu
    }

    /// The gate `gdn_decode`'s params name at index 7: 0 SiLU, 1 sigmoid.
    fn decode_gate_param(&self) -> u32 {
        u32::from(self.out_gate == GdnOutputGate::Sigmoid)
    }

    pub fn key_dim(&self) -> u32 {
        self.nkh * self.gdn.dk
    }
    pub fn value_dim(&self) -> u32 {
        self.gdn.h * self.gdn.dv
    }
    pub fn conv_dim(&self) -> u32 {
        2 * self.key_dim() + self.value_dim()
    }
    /// The widths the layer's projections map between, at residual width `d_model`.
    pub fn widths(&self, d_model: u32) -> GdnWidths {
        GdnWidths { d_model, conv_dim: self.conv_dim(), value_dim: self.value_dim(), value_heads: self.gdn.h, value_head_dim: self.gdn.dv, conv_kernel: self.conv_kernel }
    }
    /// GQA-style repeat factor for the linear-attention heads
    /// (`num_v_heads / num_k_heads`).
    pub fn group(&self) -> u32 {
        self.gdn.h / self.nkh
    }
}

/// The mixer's non-projection weights - never a LoRA target, never quantized
/// (see `qwen35moe::q8`'s own module doc: "Norms/RoPE/`A_log`/`dt_bias`/
/// conv1d: not matmuls, untouched either way"), so always plain fp32 buffers
/// regardless of which dtype tier the caller's projections use.
pub struct GdnMixerWeights<'a> {
    pub conv1d_weight: &'a DeviceBuffer,
    pub a_log: &'a DeviceBuffer,
    pub dt_bias: &'a DeviceBuffer,
    pub norm_weight: &'a DeviceBuffer,
    /// `[linear_key_head_dim]` all-ones buffer bound as `l2norm_scale.wgsl`'s
    /// per-dim scale (query/key L2-norm has no learnable gain).
    pub ones_khd: &'a DeviceBuffer,
}

/// [`GdnMixerWeights`]'s gradient buffers, for [`gdn_mixer_bwd`]. `None` when
/// the corresponding weight is Frozen (inference, or a non-LoRA-targeted
/// weight under a LoRA build - none of these four are ever a LoRA target).
pub struct GdnMixerGrads<'a> {
    pub conv1d_weight: Option<&'a DeviceBuffer>,
    pub a_log: Option<&'a DeviceBuffer>,
    pub dt_bias: Option<&'a DeviceBuffer>,
    pub norm_weight: Option<&'a DeviceBuffer>,
}

/// The mixer's own checkpoint leaves within a layer's `linear_attn.` scope, in [`GdnMixerWeights`] field order.
const MIXER_LEAVES: [&str; 4] = ["conv1d.weight", "A_log", "dt_bias", "norm.weight"];

/// A fresh Qwen3.5 hybrid decoder: every one of `params` (`name`, element count) from one `Lcg` stream at
/// `seed`, as the reference's `_init_weights` does it. RMSNorm gains (`*norm.weight`) and `dt_bias` are ones;
/// `A_log` is `ln(A)`, `A ~ Uniform(0, 16)` floored at `1e-4` so it is never `-inf`; an adapter tensor follows its
/// own init (`model::adapter::device::init_of`: `B` zero, `A` drawn); every other tensor is drawn uniform on
/// `[-0.02, 0.02)` (standard deviation `0.02 / sqrt(3)`): test filler; a from-scratch model draws through
/// [`crate::init_spec`] with [`init_role`].
pub fn init_params(params: impl IntoIterator<Item = (String, usize)>, seed: u64) -> std::collections::HashMap<String, Vec<f32>> {
    use crate::adapter::device::init_of;
    use crate::adapter::ParamInit;
    let mut rng = data::rng::Lcg::new(seed);
    let std = 0.02f32;
    let mut w = std::collections::HashMap::new();
    for (name, numel) in params {
        let v = if name.ends_with("norm.weight") || name.ends_with(".dt_bias") {
            vec![1.0f32; numel]
        } else if name.ends_with(".A_log") {
            (0..numel).map(|_| (rng.unit() * 16.0).max(1e-4).ln()).collect()
        } else if init_of(&name) == Some(ParamInit::Zeros) {
            vec![0.0f32; numel]
        } else {
            rng.vec_scaled(numel, std)
        };
        w.insert(name, v);
    }
    w
}

/// The initialization role ([`crate::init_spec::InitRole`]) of a Qwen3.5 hybrid decoder tensor, dense or MoE, by
/// its checkpoint name: RMSNorm gains and `dt_bias` one, `A_log` the log of `Uniform(1e-4, 16)` (the reference's
/// `Uniform(0, 16)` kept off `ln 0`), every tensor whose output is added to the residual stream (attention and GDN
/// output projections, MLP and expert down projections, the anchor memory's output and writer down projections)
/// residual-scaled, the router a router, the read-gate bias zero, adapters by their own rule, the embedding and head
/// vocabulary-dependent, every other tensor a hidden matrix.
pub fn init_role(name: &str) -> crate::init_spec::InitRole {
    use crate::adapter::device::init_of;
    use crate::adapter::ParamInit;
    use crate::init_spec::InitRole;
    match () {
        _ if init_of(name) == Some(ParamInit::Zeros) => InitRole::Zeros,
        _ if init_of(name) == Some(ParamInit::Drawn) => InitRole::Adapter,
        _ if name.ends_with("norm.weight") || name.ends_with(".dt_bias") => InitRole::Ones,
        _ if name.ends_with(".A_log") => InitRole::LogUniform { lo: 1e-4, hi: 16.0 },
        _ if name.ends_with("read_gate_bias") => InitRole::Zeros,
        _ if name == "tok.weight" => InitRole::Embedding,
        _ if name == "lm_head.weight" => InitRole::Head,
        _ if name.ends_with("mlp.router.weight") => InitRole::Router,
        _ if ["out_proj.weight", "o_proj.weight", "down.weight", "write_down_proj.weight"].iter().any(|leaf| name.ends_with(leaf)) => InitRole::ResidualOut,
        _ => InitRole::Hidden,
    }
}

/// Which token-mixer a Qwen3.5 hybrid decoder layer uses. Generated from
/// `full_attention_interval` exactly like the reference's `__post_init__`:
/// layer `i` (0-indexed) is `Full` iff `(i + 1) % interval == 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerType {
    /// Gated DeltaNet linear attention.
    Linear,
    /// GQA full (softmax) attention with a sigmoid output gate.
    Full,
}

/// Build the layer-type schedule for `n_layers` at the given
/// `full_attention_interval` (reference default 4).
pub fn layer_types(n_layers: u32, interval: u32) -> Vec<LayerType> {
    assert!(interval > 0, "full_attention_interval must be > 0");
    (0..n_layers)
        .map(|i| if (i + 1) % interval == 0 { LayerType::Full } else { LayerType::Linear })
        .collect()
}

/// A Gated DeltaNet layer's linear projections. Their checkpoint names (here, and [`MIXER_LEAVES`] for the
/// mixer's own weights) live in this module because the Qwen3.5 dense and MoE decoders both read them: the
/// lowest layer the two model crates share owns them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnProj {
    Qkv,
    Z,
    B,
    A,
    Out,
}

/// The widths a Gated DeltaNet layer's tensors are sized by: the residual, the `in_proj_qkv` output
/// (`2 * key_dim + value_dim`), the value width, the value-head count and width, and the causal conv's taps.
#[derive(Clone, Copy, Debug)]
pub struct GdnWidths {
    pub d_model: u32,
    pub conv_dim: u32,
    pub value_dim: u32,
    pub value_heads: u32,
    pub value_head_dim: u32,
    pub conv_kernel: u32,
}

/// The parameter count of one layer's token mixer averaged over a hybrid stack of `n_linear` Gated DeltaNet and
/// `n_full` attention layers: the per-layer mixer cost a pipeline cut balances (`model::shard::ShardCost` takes one
/// scalar per layer). The stack counts at least one Gated DeltaNet layer.
pub fn mean_mixer_params(gdn: &GdnWidths, gqa: &crate::gqa_mixer::GqaWidths, n_linear: usize, n_full: usize) -> f64 {
    let total = |params: Vec<MixerParam>| params.iter().map(|p| p.numel() as f64).sum::<f64>();
    let (n_gdn, n_gqa) = (n_linear.max(1) as f64, n_full as f64);
    (n_gdn * total(gdn.params("")) + n_gqa * total(gqa.params(""))) / (n_gdn + n_gqa).max(1.0)
}

/// One tensor of a mixer layer's parameter list: a projection (its adapter site `leaf` and `(out, inp)` shape,
/// which a LoRA build lists as a frozen base and its adapters) or a plain tensor.
pub enum MixerParam {
    Linear { name: String, leaf: &'static str, out: usize, inp: usize },
    Plain { name: String, numel: usize },
}

impl MixerParam {
    pub fn numel(&self) -> usize {
        match self {
            MixerParam::Linear { out, inp, .. } => out * inp,
            MixerParam::Plain { numel, .. } => *numel,
        }
    }
}

impl GdnWidths {
    /// The layer's mixer parameters under `prefix` (`blocks.{l}.`), in checkpoint order: the four in-projections,
    /// the conv taps, `A_log`, `dt_bias`, the gated norm's gain and `out_proj`.
    pub fn params(&self, prefix: &str) -> Vec<MixerParam> {
        let linear = |proj: GdnProj| {
            let (out, inp) = proj.dims(self);
            MixerParam::Linear { name: format!("{prefix}{}", proj.tensor()), leaf: proj.leaf(), out: out as usize, inp: inp as usize }
        };
        let plain = |leaf: &str, numel: u32| MixerParam::Plain { name: format!("{prefix}{}.{leaf}", GdnProj::SCOPE), numel: numel as usize };
        let mut params: Vec<MixerParam> = [GdnProj::Qkv, GdnProj::Z, GdnProj::B, GdnProj::A].map(linear).into();
        let numels = [self.conv_dim * self.conv_kernel, self.value_heads, self.value_heads, self.value_head_dim];
        params.extend(MIXER_LEAVES.iter().zip(numels).map(|(leaf, numel)| plain(leaf, numel)));
        params.push(linear(GdnProj::Out));
        params
    }
}

impl GdnProj {
    /// Every projection, in the order a layer's parameters, adapter sites and weight tables list them.
    pub const ALL: [GdnProj; 5] = [GdnProj::Qkv, GdnProj::Z, GdnProj::B, GdnProj::A, GdnProj::Out];

    /// The mixer's checkpoint scope within a layer (`blocks.{l}.linear_attn.*`).
    pub const SCOPE: &'static str = "linear_attn";

    /// The projection's weight `(out, in)`.
    pub const fn dims(self, w: &GdnWidths) -> (u32, u32) {
        match self {
            GdnProj::Qkv => (w.conv_dim, w.d_model),
            GdnProj::Z => (w.value_dim, w.d_model),
            GdnProj::B | GdnProj::A => (w.value_heads, w.d_model),
            GdnProj::Out => (w.d_model, w.value_dim),
        }
    }

    /// The projection's weight within a layer: `linear_attn.` then [`Self::weight`].
    pub const fn tensor(self) -> &'static str {
        match self {
            GdnProj::Qkv => "linear_attn.in_proj_qkv.weight",
            GdnProj::Z => "linear_attn.in_proj_z.weight",
            GdnProj::B => "linear_attn.in_proj_b.weight",
            GdnProj::A => "linear_attn.in_proj_a.weight",
            GdnProj::Out => "linear_attn.out_proj.weight",
        }
    }

    /// The projection's checkpoint leaf within a layer's `linear_attn.` scope, which is also its adapter site.
    pub const fn leaf(self) -> &'static str {
        match self {
            GdnProj::Qkv => "in_proj_qkv",
            GdnProj::Z => "in_proj_z",
            GdnProj::B => "in_proj_b",
            GdnProj::A => "in_proj_a",
            GdnProj::Out => "out_proj",
        }
    }

    /// The projection's weight leaf, [`Self::leaf`] then `.weight`.
    pub const fn weight(self) -> &'static str {
        match self {
            GdnProj::Qkv => "in_proj_qkv.weight",
            GdnProj::Z => "in_proj_z.weight",
            GdnProj::B => "in_proj_b.weight",
            GdnProj::A => "in_proj_a.weight",
            GdnProj::Out => "out_proj.weight",
        }
    }
}

impl<'a> GdnMixerWeights<'a> {
    /// The mixer's weights, each looked up by its checkpoint leaf (`conv1d.weight`, `A_log`, `dt_bias`,
    /// `norm.weight`) through the caller's `weight`.
    pub fn by_leaf(weight: impl Fn(&str) -> &'a DeviceBuffer, ones_khd: &'a DeviceBuffer) -> Self {
        let [conv1d_weight, a_log, dt_bias, norm_weight] = MIXER_LEAVES.map(weight);
        GdnMixerWeights { conv1d_weight, a_log, dt_bias, norm_weight, ones_khd }
    }
}

impl<'a> GdnMixerGrads<'a> {
    /// The gradient buffers of [`GdnMixerWeights::by_leaf`]'s weights, `None` where `grad` says the leaf is frozen.
    pub fn by_leaf(grad: impl Fn(&str) -> Option<&'a DeviceBuffer>) -> Self {
        let [conv1d_weight, a_log, dt_bias, norm_weight] = MIXER_LEAVES.map(grad);
        GdnMixerGrads { conv1d_weight, a_log, dt_bias, norm_weight }
    }
}

/// Everything [`gdn_mixer_bwd`] needs beyond what it recomputes fresh -
/// exactly the forward's own internal activations, saved only when the
/// caller is a training build (mirrors every other model crate's own
/// `is_train`-gated Acts pattern). The caller's own `gated` (this function's
/// forward return value) is NOT included here - the caller already owns it.
pub struct GdnMixerActs {
    pub shape: GdnShape,
    /// Rows of conv history prepended to this call's own input (`K-1` for a
    /// continued [`GdnStream`] forward, `0` for a fresh sequence). `ncl_in`
    /// holds `conv_ctx + t` rows per channel; [`gdn_mixer_stream_bwd`] reads it
    /// to size the conv backward and to hand the history's gradient back.
    pub conv_ctx: u32,
    // conv1d: its input (dw needs it) and pre-SiLU output (silu_bwd needs it).
    pub conv: ConvActs,
    // pre-L2-norm query/key, and the (post-SiLU, post-split, un-permuted)
    // value - `gdn_chunk_bwd` never needs `value` token-major (only
    // `value_cm`, below), so this is diagnostic-only: parity-debugging
    // introspection against `tools/goldens/qwen35_gguf_reference_forward.py`
    // (see `qwen35::model::Qwen35::debug_gdn_trace`) needs a token-major `v`
    // it can compare 1:1 against the script's own `v`, and re-deriving it
    // from `value_cm`'s chunk-major layout at the call site is needless
    // work when the un-permuted buffer already exists here for free.
    pub query: DeviceBuffer,
    pub key: DeviceBuffer,
    pub value: DeviceBuffer,
    // bproj (pre-sigmoid), aproj (for gdn_decay_gate_bwd), g_decay
    // (gdn_decay_gate's own output - needed for d_A_log = bias_grad(d_g_decay
    // * g_decay), see that gradient's own derivation in
    // `gdn_decay_gate_bwd.wgsl`'s header).
    pub bproj: DeviceBuffer,
    pub aproj: DeviceBuffer,
    pub g_decay: DeviceBuffer,
    // chunk-major inputs gdn_chunk_bwd itself reads.
    pub query_cm: DeviceBuffer,
    pub key_cm: DeviceBuffer,
    pub value_cm: DeviceBuffer,
    pub beta_cm: DeviceBuffer,
    // gdn_chunk_fwd_train's saved history.
    pub scratch_train: GdnScratchTrainBufs,
    // token-major output (gated RMSNorm's `x`).
    pub out_tok: DeviceBuffer,
    // gated RMSNorm ("norm before gate").
    pub normed: DeviceBuffer,
    pub z: DeviceBuffer,
    /// `act(z)` of the shape's [`GdnOutputGate`].
    pub z_gate: DeviceBuffer,
}

/// What the convolution leaves for the backward: the layout depends on which forward ran.
pub enum ConvActs {
    /// The generic convolution's channel-major copies: `ncl_in` (`[conv_dim, conv_ctx + t]`, the history
    /// rows followed by the round's) and the pre-SiLU `ncl_out` (`[conv_dim, t]`).
    ChannelMajor { ncl_in: DeviceBuffer, ncl_out: DeviceBuffer },
    /// The token-major fused convolution (`gdn_conv_silu_tok`) kept its input `x` (`[tokens, conv_dim]`, the
    /// projection output), the pre-SiLU output `pre` (`[tokens, conv_dim]`) and, for a continued round, a copy
    /// of the history it started from (`[conv_dim, K-1]`, channel-major).
    TokenMajor { x: DeviceBuffer, pre: DeviceBuffer, hist_in: Option<DeviceBuffer> },
}

/// One sequence's PERSISTENT Gated-DeltaNet stream state, threaded across
/// successive [`gdn_mixer_stream_fwd`] calls so a prompt can be consumed in
/// several bounded rounds instead of one whole-sequence forward.
///
/// Both buffers are read as this round's INPUT state and overwritten in place
/// with its OUTPUT state, the same convention
/// [`crate::gdn::gdn_recurrent_step`]'s `state` and
/// [`crate::gdn::gdn_causal_conv1d_step`]'s `hist` already use at `n = 1` -
/// and they are bit-for-bit the SAME two buffers those decode primitives
/// thread, so a chunked prefill and a per-token decode can be interleaved on
/// one sequence.
pub struct GdnStream<'a> {
    /// `[bh, dk, dv]` recurrent state: [`crate::gdn::gdn_chunk_fwd`]'s
    /// `initial_state` on the way in, its `final_state` on the way out. Zero
    /// for a fresh sequence.
    pub state: &'a DeviceBuffer,
    /// `[conv_dim, conv_kernel-1]` causal-conv history, channel-major, oldest
    /// tap first - `gdn_causal_conv1d_step`'s own `hist` layout. Zero for a
    /// fresh sequence; after a round it holds the LAST `conv_kernel-1` rows of
    /// that round's `mixed_qkv` (the conv's own input, NOT its output), which
    /// is exactly the window the next round's first token needs.
    pub hist: &'a DeviceBuffer,
}

/// `mixed_qkv = in_proj_qkv(xn1)`, `bproj = in_proj_b(xn1)`, `aproj =
/// in_proj_a(xn1)`, `z = in_proj_z(xn1)` -> `gated`, ready for the caller's
/// own `out_proj`. `n` is the row count (`b*t`); `is_train` gates whether the
/// activations [`gdn_mixer_bwd`] needs are saved.
///
/// Always starts from a FRESH sequence: a zero recurrent state and a zero
/// conv history (`conv1d_fwd`'s own left `pad = K-1`). That is what a training
/// forward wants; a serving prefill that consumes a long prompt in rounds
/// wants [`gdn_mixer_stream_fwd`] instead.
#[allow(clippy::too_many_arguments)]
pub fn gdn_mixer_fwd(
    g: &Gpu,
    ids: &GdnMixerIds,
    shape: &GdnMixerShape,
    w: &GdnMixerWeights,
    mixed_qkv: &DeviceBuffer,
    bproj: &DeviceBuffer,
    aproj: &DeviceBuffer,
    z: &DeviceBuffer,
    n: u32,
    is_train: bool,
) -> (DeviceBuffer, Option<GdnMixerActs>) {
    gdn_mixer_stream_fwd(g, ids, shape, w, mixed_qkv, bproj, aproj, z, n, is_train, None)
}

/// [`gdn_mixer_fwd`] with an optional persistent [`GdnStream`] - the seam a
/// CHUNKED prefill needs, where round `r > 0` must continue from round
/// `r-1`'s recurrent state and conv tail rather than from zero.
///
/// `None` is [`gdn_mixer_fwd`] exactly (same dispatches, same buffers, same
/// numbers). `Some` changes exactly two things and nothing else:
///
/// 1. **The conv.** `conv1d_fwd`'s left `pad = K-1` IS the zero history, so it
///    cannot express "continue from these `K-1` real values". Instead this
///    prepends the history rows to the round's own `mixed_qkv` and convolves
///    the `K-1+t` extended input with `pad = 0`, which yields exactly `t`
///    outputs whose first `K-1` now see real left context. The new history is
///    the extended input's own last `K-1` rows.
/// 2. **The recurrence.** `gdn_chunk_fwd` already takes `initial_state` and
///    writes `final_state` explicitly; this binds the caller's persistent
///    buffer to the first and copies the result back into it, instead of
///    letting both default to a fresh (zeroed) allocation.
///
/// Requires `shape.gdn.b == 1` (the stream state is per sequence). With
/// `is_train` the returned acts cover THIS round only and carry
/// [`GdnMixerActs::conv_ctx`]; [`gdn_mixer_stream_bwd`] is their reverse, and
/// [`crate::gdn_segment`] chains rounds into a segmented training layer.
#[allow(clippy::too_many_arguments)]
pub fn gdn_mixer_stream_fwd(
    g: &Gpu,
    ids: &GdnMixerIds,
    shape: &GdnMixerShape,
    w: &GdnMixerWeights,
    mixed_qkv: &DeviceBuffer,
    bproj: &DeviceBuffer,
    aproj: &DeviceBuffer,
    z: &DeviceBuffer,
    n: u32,
    is_train: bool,
    cont: Option<GdnStream>,
) -> (DeviceBuffer, Option<GdnMixerActs>) {
    let gdn = shape.gdn;
    let (conv_dim, key_dim, value_dim, group) = (shape.conv_dim(), shape.key_dim(), shape.value_dim(), shape.group());
    let (nkh, nvh, khd, vhd, kw) = (shape.nkh, gdn.h, gdn.dk, gdn.dv, shape.conv_kernel);
    let (b, t, chunk) = (gdn.b, gdn.t, gdn.chunk);
    let n_chunks = t / chunk;
    if cont.is_some() {
        assert_eq!(b, 1, "gdn_mixer_stream_fwd: a persistent GdnStream is per SEQUENCE, so b must be 1 (got {b})");
    }

    // Depthwise causal conv1d + SiLU (activation AFTER the conv), then the split into query/key/value. On a device
    // with the tensor-core kernels all of it is two launches on the token-major rows (three with a persistent
    // stream); declined, the channel-major sequence below runs.
    let (conv, query, key, value) = match conv_fused_fwd(g, ids, shape, w, mixed_qkv, n, is_train, cont.as_ref()) {
        Some(f) => (ConvActs::TokenMajor { x: mixed_qkv.clone(), pre: f.pre, hist_in: f.hist_in }, f.query, f.key, f.value),
        None => {
            // Depthwise causal conv1d + SiLU (activation AFTER the conv).
            // conv1d.wgsl is NCL ([N,Cin,L]); mixed_qkv is token-major ([B,T,C]).
            let ncl_out = g.storage((n * conv_dim) as u64);
            let ncl_in = match &cont {
                None => {
                    let ncl_in = g.storage((n * conv_dim) as u64);
                    g.submit(&[], &[g.step(ids.nlc_nchw, &[mixed_qkv, &ncl_in], &[n * conv_dim, conv_dim, t], n * conv_dim)]);
                    let conv_shape = Conv1d { n: b, cin: conv_dim, l: t, cout: conv_dim, k: kw, stride: 1, pad: kw - 1, dilation: 1, groups: conv_dim, lo: t };
                    g.submit(&[], &[conv1d_fwd(g, &ids.conv, &conv_shape, &ncl_in, w.conv1d_weight, &ncl_out)]);
                    ncl_in
                }
                Some(st) => {
                    // The K-1 history rows, channel-major -> token-major, so they can
                    // be prepended to this round's own token-major rows.
                    let kw1 = kw - 1;
                    let ext_rows = kw1 + t;
                    let hist_tok = g.storage((kw1 * conv_dim) as u64);
                    g.submit(&[], &[g.step(ids.nchw_nlc, &[st.hist, &hist_tok], &[kw1 * conv_dim, conv_dim, kw1], kw1 * conv_dim)]);
                    // [history | this round], a flat row concatenation (N=H=W=1).
                    let ext_tok = g.storage((ext_rows * conv_dim) as u64);
                    g.submit(&[], &[g.step(ids.concat2, &[&hist_tok, mixed_qkv, &ext_tok], &[1, kw1 * conv_dim, t * conv_dim, 1, 1], ext_rows * conv_dim)]);
                    // The NEXT round's history: the extended input's own last K-1
                    // rows (correct even when t < K-1, where some of them are still
                    // this round's inherited history). Read before `st.hist` is
                    // overwritten below - separate dispatches, submitted in order.
                    let tail_tok = g.storage((kw1 * conv_dim) as u64);
                    g.submit(
                        &[],
                        &[
                            g.step(ids.concat_split, &[&ext_tok, &tail_tok], &[1, ext_rows * conv_dim, kw1 * conv_dim, t * conv_dim, 1, 1], kw1 * conv_dim),
                            g.step(ids.nlc_nchw, &[&tail_tok, st.hist], &[kw1 * conv_dim, conv_dim, kw1], kw1 * conv_dim),
                        ],
                    );
                    // pad = 0 over K-1+t inputs gives exactly t outputs, the causal
                    // window of each already filled by real left context.
                    let ncl_in = g.storage((ext_rows * conv_dim) as u64);
                    g.submit(&[], &[g.step(ids.nlc_nchw, &[&ext_tok, &ncl_in], &[ext_rows * conv_dim, conv_dim, ext_rows], ext_rows * conv_dim)]);
                    let conv_shape = Conv1d { n: 1, cin: conv_dim, l: ext_rows, cout: conv_dim, k: kw, stride: 1, pad: 0, dilation: 1, groups: conv_dim, lo: t };
                    g.submit(&[], &[conv1d_fwd(g, &ids.conv, &conv_shape, &ncl_in, w.conv1d_weight, &ncl_out)]);
                    ncl_in
                }
            };
            let ncl_act = g.storage((n * conv_dim) as u64);
            g.submit(&[], &[g.step(ids.silu, &[&ncl_out, &ncl_act], &[n * conv_dim], n * conv_dim)]);
            let mixed_act = g.storage((n * conv_dim) as u64);
            g.submit(&[], &[g.step(ids.nchw_nlc, &[&ncl_act, &mixed_act], &[n * conv_dim, conv_dim, t], n * conv_dim)]);

            // Split into query/key/value - ONE whole-row contiguous split.
            let query = g.storage((n * key_dim) as u64);
            let key = g.storage((n * key_dim) as u64);
            let value = g.storage((n * value_dim) as u64);
            g.submit(
                &[],
                &[
                    g.step(ids.concat_split, &[&mixed_act, &query], &[n, conv_dim, key_dim, 0, 1, 1], n * key_dim),
                    g.step(ids.concat_split, &[&mixed_act, &key], &[n, conv_dim, key_dim, key_dim, 1, 1], n * key_dim),
                    g.step(ids.concat_split, &[&mixed_act, &value], &[n, conv_dim, value_dim, 2 * key_dim, 1, 1], n * value_dim),
                ],
            );

            (ConvActs::ChannelMajor { ncl_in, ncl_out }, query, key, value)
        }
    };

    // beta = sigmoid(bproj); g = -exp(A_log)*softplus(aproj+dt_bias).
    // Elementwise products of exactly n rows: every word is written, so no clear.
    let beta = g.storage_uninit((n * nvh) as u64);
    let g_decay = g.storage_uninit((n * nvh) as u64);
    g.submit(
        &[],
        &[
            g.step(ids.sigmoid, &[bproj, &beta], &[n * nvh], n * nvh),
            g.step(ids.gdn_decay_gate, &[aproj, w.a_log, w.dt_bias, &g_decay], &[n, nvh], n * nvh),
        ],
    );

    let bh = gdn.bh() as u64;
    let state_len = bh * khd as u64 * vhd as u64;
    // Fresh sequence -> a zero `initial_state` (every `Gpu::storage` here is
    // zero-fresh); a continued one -> the caller's own persistent buffer.
    // `gdn_chunk_fwd` reads `initial_state` exactly once (its first step
    // copies it into `final_state`) and never writes it, so binding the
    // caller's buffer directly is safe.
    let owned_initial = cont.is_none().then(|| g.storage(state_len));
    let initial_state = match (&cont, &owned_initial) {
        (Some(st), _) => st.state,
        (None, Some(zeroed)) => zeroed,
        (None, None) => unreachable!("owned_initial is Some whenever cont is None"),
    };
    let scratch_train = if is_train { Some(GdnScratchTrainBufs::new(g, &gdn)) } else { None };
    // The serving fold below writes every word of the end state and of the output; the portable sequences keep
    // their zero-fresh buffers.
    let fold_infer = scratch_train.is_none() && tokens_prefix_offered(g, &ids.chunk, &gdn, group);
    let final_state = if fold_infer { g.storage_uninit(state_len) } else { g.storage(state_len) };
    let out_len = gdn.bhc() as u64 * chunk as u64 * vhd as u64;
    let out_cm = if fold_infer { g.storage_uninit(out_len) } else { g.storage(out_len) };
    let cm_len = |dim: u32| b as u64 * nvh as u64 * n_chunks as u64 * chunk as u64 * dim as u64;

    // The training forward on a device with the tensor-core prefix reads query, key, value, beta and
    // the decay in the layout the projections left them in: the normalisation, the head repeat and
    // the chunk-major permutes below happen inside that one kernel, which also writes the
    // chunk-major tensors the backward reads. `None` (no opt-in, no tensor cores, another head
    // width) leaves everything unwritten and the dispatch sequence it has always run follows.
    // The tensor-core recurrence also writes its output rows token-major itself when it can (`out_is_tok`), which
    // spares the chunk-major to token-major permute after it.
    let out_is_tok = std::cell::Cell::new(false);
    let fused = scratch_train.as_ref().filter(|_| tokens_prefix_offered(g, &ids.chunk, &gdn, group)).and_then(|strain| {
        let cm = (g.storage(cm_len(khd)), g.storage(cm_len(khd)), g.storage(cm_len(vhd)), g.storage(cm_len(1)));
        let tok = GdnTokenInputs { query: &query, key: &key, value: &value, raw_g: &g_decay, beta: &beta, group, l2_eps: 1e-6 };
        let out = GdnChunkMajorOut { query_cm: &cm.0, key_cm: &cm.1, value_cm: &cm.2, beta_cm: &cm.3 };
        let (steps, token_major) = gdn_chunk_fwd_train_tokens(g, &ids.chunk, &ids.chunk_bwd, &gdn, &tok, &out, initial_state, &strain.as_ref(), &out_cm, &final_state, true)?;
        out_is_tok.set(token_major);
        g.submit(&strain.clears(), &steps);
        Some(cm)
    });

    // The same fold for a forward that saves nothing for a backward (the first pass of a recompute
    // step, serving prefill): only the chunk-major query and key the recurrence reads are written.
    let fused_infer = fold_infer
        && {
            // The prep kernel writes every word of both, the recurrence every word of the output and the end state.
            let (query_cm, key_cm) = (g.storage_uninit(cm_len(khd)), g.storage_uninit(cm_len(khd)));
            let scratch = GdnTokScratchBufs::new(g, &gdn);
            let tok = GdnTokenInputs { query: &query, key: &key, value: &value, raw_g: &g_decay, beta: &beta, group, l2_eps: 1e-6 };
            match gdn_chunk_fwd_tokens(g, &ids.chunk, &gdn, &tok, &query_cm, &key_cm, initial_state, &scratch.as_ref(), &out_cm, &final_state, true) {
                Some((steps, token_major)) => {
                    out_is_tok.set(token_major);
                    g.submit(&[], &steps);
                    true
                }
                None => false,
            }
        };

    let cm = match fused {
        Some(cm) => Some(cm),
        None if fused_infer => None,
        None => {
            // L2-normalize query/key - bare l2norm (no learnable scale).
            let query_n = g.storage((n * key_dim) as u64);
            let key_n = g.storage((n * key_dim) as u64);
            g.submit(
                &[],
                &[
                    g.step(ids.l2norm_scale, &[&query, w.ones_khd, &query_n], &[n * nkh, khd, f(1e-6)], n * key_dim),
                    g.step(ids.l2norm_scale, &[&key, w.ones_khd, &key_n], &[n * nkh, khd, f(1e-6)], n * key_dim),
                ],
            );

            // Repeat query/key from linear_num_key_heads to linear_num_value_heads.
            let query_w = g.storage((n * nvh * khd) as u64);
            let key_w = g.storage((n * nvh * khd) as u64);
            g.submit(
                &[],
                &[
                    kv_expand_fwd(g, ids.kv_expand, &query_n, &query_w, n, nvh, group, khd, nvh * khd, 0),
                    kv_expand_fwd(g, ids.kv_expand, &key_n, &key_w, n, nvh, group, khd, nvh * khd, 0),
                ],
            );

            // Chunk-major permute (token-major -> chunk-major) for gdn_chunk_fwd.
            let permute_fwd = |src: &DeviceBuffer, dim: u32| -> DeviceBuffer {
                let dst = g.storage(cm_len(dim));
                g.submit(
                    &[],
                    &[g.step(ids.gdn_layout_permute, &[src, &dst], &[b, nvh, n_chunks, chunk, dim, 1], b * nvh * n_chunks * chunk * dim)],
                );
                dst
            };
            let query_cm = permute_fwd(&query_w, khd);
            let key_cm = permute_fwd(&key_w, khd);
            let value_cm = permute_fwd(&value, vhd);
            let g_cm = permute_fwd(&g_decay, 1);
            let beta_cm = permute_fwd(&beta, 1);

            // gdn_chunk_fwd - the chunked-recurrence forward itself. Training builds
            // use gdn_chunk_fwd_train instead: bit-identical out/final_state but
            // additionally saves the per-chunk history gdn_chunk_bwd needs.
            if let Some(strain) = &scratch_train {
                let steps = gdn_chunk_fwd_train(
                    g,
                    &ids.chunk,
                    &ids.chunk_bwd,
                    &gdn,
                    &query_cm,
                    &key_cm,
                    &value_cm,
                    &g_cm,
                    &beta_cm,
                    initial_state,
                    &strain.as_ref(),
                    &out_cm,
                    &final_state,
                );
                g.submit(&strain.clears(), &steps);
            } else {
                let scratch = GdnScratchBufs::new(g, &gdn);
                let steps = gdn_chunk_fwd(g, &ids.chunk, &gdn, &query_cm, &key_cm, &value_cm, &g_cm, &beta_cm, initial_state, &scratch.as_ref(), &out_cm, &final_state);
                g.submit(&scratch.clears(), &steps);
            }
            Some((query_cm, key_cm, value_cm, beta_cm))
        }
    };
    // Persist this round's end state for the next one. Done after the loop
    // rather than by aliasing `final_state` to the caller's buffer, so
    // `gdn_chunk_fwd`'s own seeding copy never has the same buffer on both
    // sides of a dispatch.
    if let Some(st) = &cont {
        let len = state_len as u32;
        g.submit(&[], &[g.step(ids.chunk.region_copy, &[&final_state, st.state], &[1, len, len, 0], len)]);
    }

    // Permute back to token-major.
    let out_tok = if out_is_tok.get() {
        out_cm
    } else {
        let out_tok = g.storage_uninit((n * value_dim) as u64);
        g.submit(&[], &[g.step(ids.gdn_layout_permute, &[&out_cm, &out_tok], &[b, nvh, n_chunks, chunk, vhd, 0], b * nvh * n_chunks * chunk * vhd)]);
        out_tok
    };

    // Gated RMSNorm ("norm before gate"): normed = RMSNorm(out_tok)*weight,
    // THEN * act(z).
    let normed = g.storage_uninit((n * value_dim) as u64);
    let z_gate = g.storage_uninit((n * value_dim) as u64);
    let gated = g.storage_uninit((n * value_dim) as u64);
    g.submit(
        &[],
        &[
            rmsnorm_fwd(g, &ids.kernels, &out_tok, w.norm_weight, &normed, vhd, n * nvh, shape.rms_eps),
            g.step(shape.out_gate.kernels(ids).0, &[z, &z_gate], &[n * value_dim], n * value_dim),
            g.step(ids.mul, &[&normed, &z_gate, &gated], &[n * value_dim], n * value_dim),
        ],
    );

    let conv_ctx = if cont.is_some() { kw - 1 } else { 0 };
    let acts = scratch_train.map(|scratch_train| {
        let (query_cm, key_cm, value_cm, beta_cm) = cm.expect("a training forward always has its chunk-major tensors");
        GdnMixerActs {
            shape: gdn,
            conv_ctx,
            conv,
            query,
            key,
            value: value.clone(),
            bproj: bproj.clone(),
            aproj: aproj.clone(),
            g_decay,
            query_cm,
            key_cm,
            value_cm,
            beta_cm,
            scratch_train,
            out_tok,
            normed,
            z: z.clone(),
            z_gate,
        }
    });
    (gated, acts)
}

/// Kernel-pipeline indices the DECODE entry point
/// ([`gdn_mixer_decode_fwd`]) needs beyond [`GdnMixerIds`]. Kept separate
/// rather than folded into that struct because the whole-sequence forward and
/// its backward - every other caller of [`GdnMixerIds`] - dispatch neither of
/// these, and a slot a caller must fill but can never use is exactly the
/// [`crate::block::UNREGISTERED`] hazard.
#[derive(Clone, Copy)]
pub struct GdnMixerDecodeIds {
    /// `causal_conv1d_step.wgsl` - the streaming, one-token-per-sequence conv
    /// that replaces the whole-sequence `conv1d_fwd` in decode.
    pub conv: crate::gdn::GdnConvIds,
    /// `splice.wgsl` - stages one sequence's persistent recurrent state / conv
    /// history into its row of the batch slab, and writes the updated row back
    /// (see [`gdn_mixer_decode_fwd`]'s own doc for why a batch needs staging at
    /// all). Never dispatched at `b == 1`.
    pub splice: usize,
}

impl GdnMixerDecodeIds {
    /// Both slots resolved by name in `g`'s pipeline list ([`crate::block::kernel_slot`]).
    pub fn resolve(g: &Gpu) -> GdnMixerDecodeIds {
        GdnMixerDecodeIds { conv: crate::gdn::GdnConvIds { causal_conv1d_step: crate::block::kernel_slot(g, "causal_conv1d_step") }, splice: crate::block::kernel_slot(g, "splice") }
    }
}

/// The kernel ids of a Qwen3.5 hybrid decoder's mixers, resolved once where the model is built
/// ([`Self::resolve`]) and read by every dispatch after.
#[derive(Clone, Copy)]
pub struct HybridMixerIds {
    pub gdn: GdnMixerIds,
    pub gdn_decode: GdnMixerDecodeIds,
    pub gqa: crate::gqa_mixer::GqaMixerIds,
}

impl HybridMixerIds {
    pub fn resolve(g: &Gpu) -> HybridMixerIds {
        HybridMixerIds { gdn: GdnMixerIds::resolve(g), gdn_decode: GdnMixerDecodeIds::resolve(g), gqa: crate::gqa_mixer::GqaMixerIds::resolve(g) }
    }

    /// The shared block builders' ids (RMSNorm, attention, SwiGLU).
    pub fn kernels(&self) -> KernelIds {
        self.gdn.kernels
    }
}

/// A serving engine's recurrent state for the whole resident set: one row per
/// sequence of two per-layer pools - the recurrent state and the conv history -
/// so staging a batch is one gather and one scatter whatever its size.
pub struct GdnPoolRows<'a> {
    /// `[rows, state_len]` recurrent states of this layer.
    pub state: &'a DeviceBuffer,
    /// `[rows, hist_len]` conv histories of this layer.
    pub hist: &'a DeviceBuffer,
    /// `[b]` u32: the pool row of each batch row, distinct.
    pub rows: &'a DeviceBuffer,
    /// `pool_rows_gather2.wgsl` and `pool_rows_scatter2.wgsl`.
    pub gather: usize,
    pub scatter: usize,
    /// Run a one-sequence step as the single native launch
    /// ([`gdn_mixer_decode_fused`]) where the device is offered it. Off, the
    /// step is always the nineteen-kernel chain it is gated against.
    pub fuse: bool,
    /// The pools store bf16 (two elements to a word, widened to f32 wherever they are read): `gather` and `scatter`
    /// are then the bf16 builds, and the fused launch is the bf16 pool kernel.
    pub bf16: bool,
    /// Run the fused launch as the occupancy-built candidate (`Fused::GdnDecodePoolWide`: agrees with the exact body to f32
    /// reassociation) where it serves the shape; off, always the exact body the WGSL chain is gated against.
    pub wide: bool,
}

/// Where [`gdn_mixer_decode_state_fwd`] finds each batch row's state.
pub enum GdnDecodeState<'a> {
    /// One buffer pair per sequence, in batch-row order. A batch of more than
    /// one is staged by a copy per sequence in and out.
    Streams(&'a [GdnStream<'a>]),
    /// Rows of a pool, staged by a single dispatch in and out.
    Pool(GdnPoolRows<'a>),
}

/// ONE decode token for each of `shape.gdn.b` INDEPENDENT sequences, in one
/// set of dispatches - the batched, decode-shaped sibling of
/// [`gdn_mixer_stream_fwd`], and the Gated-DeltaNet half of a hybrid decoder's
/// batched decode step.
///
/// Takes the caller's already-projected `mixed_qkv`/`bproj`/`aproj`/`z`
/// (`[b, conv_dim]`/`[b, h]`/`[b, h]`/`[b, value_dim]`, one row per sequence)
/// and returns `gated` (`[b, value_dim]`), ready for the caller's own
/// `out_proj` - the same contract [`gdn_mixer_fwd`] has, at `t = 1` and `b`
/// genuinely distinct requests instead of one batch of training rows.
///
/// `streams` holds one [`GdnStream`] per batch row, in batch-row order, and
/// every one is read as this token's input state and OVERWRITTEN with its
/// output state - the same in-place convention the single-sequence primitives
/// use, so a caller may freely mix batched steps, single steps and
/// [`gdn_mixer_stream_fwd`] prefill rounds on the same buffers.
///
/// **Why the state is staged.** Both stateful kernels
/// ([`crate::gdn::gdn_causal_conv1d_step`] and
/// [`crate::gdn::gdn_recurrent_step`]) address the batch through one flat
/// axis - `[N, C, K-1]` and `[b*h, dk, dv]` - so they need the batch's state
/// CONTIGUOUS, while a serving engine owns one buffer per resident sequence and
/// gets an arbitrary subset of them in an arbitrary order each step. This
/// gathers the rows in, runs the batch, and scatters them back. It is real
/// traffic, but it is `b * (state + hist)` words each way against a step that
/// reads every projection weight in the layer, and the alternative - a
/// slot-indirected state binding - is a change to five kernels for a saving
/// that does not show up next to the weight reads.
///
/// At `b == 1` there is nothing to gather: the caller's own buffers are bound
/// directly and the staging dispatches do not exist, so a single-sequence
/// decode step through this function is dispatch-for-dispatch what it was
/// before the function was batched.
///
/// Requires `shape.gdn.t == 1` (one token per sequence) and
/// `streams.len() == shape.gdn.b`.
pub fn gdn_mixer_decode_fwd(
    g: &Gpu,
    ids: &GdnMixerIds,
    dec: &GdnMixerDecodeIds,
    shape: &GdnMixerShape,
    w: &GdnMixerWeights,
    mixed_qkv: &DeviceBuffer,
    bproj: &DeviceBuffer,
    aproj: &DeviceBuffer,
    z: &DeviceBuffer,
    streams: &[GdnStream],
) -> DeviceBuffer {
    gdn_mixer_decode_state_fwd(g, ids, dec, shape, w, mixed_qkv, bproj, aproj, z, &GdnDecodeState::Streams(streams))
}

/// [`gdn_mixer_decode_fwd`] over either way of holding the batch's state
/// ([`GdnDecodeState`]). A pooled batch is staged in ONE dispatch whatever its
/// size - at 32 sequences that is the difference between 2 and 128 dispatches
/// per layer, each a serial node of the step's graph.
#[allow(clippy::too_many_arguments)]
pub fn gdn_mixer_decode_state_fwd(
    g: &Gpu,
    ids: &GdnMixerIds,
    dec: &GdnMixerDecodeIds,
    shape: &GdnMixerShape,
    w: &GdnMixerWeights,
    mixed_qkv: &DeviceBuffer,
    bproj: &DeviceBuffer,
    aproj: &DeviceBuffer,
    z: &DeviceBuffer,
    batch_state: &GdnDecodeState,
) -> DeviceBuffer {
    let gdn = shape.gdn;
    let (conv_dim, key_dim, value_dim, group) = (shape.conv_dim(), shape.key_dim(), shape.value_dim(), shape.group());
    let (nkh, nvh, khd, vhd, kw) = (shape.nkh, gdn.h, gdn.dk, gdn.dv, shape.conv_kernel);
    let b = gdn.b;
    assert_eq!(gdn.t, 1, "gdn_mixer_decode_fwd is a DECODE step: exactly one token per sequence (got t={})", gdn.t);
    if let GdnDecodeState::Streams(streams) = batch_state {
        assert_eq!(streams.len(), b as usize, "gdn_mixer_decode_fwd: {} GdnStreams for a batch of {b}", streams.len());
    }
    let state_len = nvh * khd * vhd;
    let hist_len = conv_dim * (kw - 1);

    // A pooled batch the native kernel serves runs in place on its rows: no
    // staging in or out, and the whole step is one launch.
    if let GdnDecodeState::Pool(pool) = batch_state {
        if pool.fuse {
            if let Some(gated) = gdn_mixer_decode_pooled_fused(g, shape, w, mixed_qkv, bproj, aproj, z, pool) {
                return gated;
            }
        }
    }

    // Stage the batch's persistent state contiguously - see this function's
    // own doc. One sequence over its own buffers binds them directly instead.
    let (state, hist) = match batch_state {
        GdnDecodeState::Pool(pool) => {
            let st = g.storage((b * state_len) as u64);
            let hi = g.storage((b * hist_len).max(1) as u64);
            g.submit(&[], &[g.step(pool.gather, &[pool.state, pool.hist, pool.rows, &st, &hi], &[b, state_len, hist_len], b * (state_len + hist_len))]);
            (st, hi)
        }
        GdnDecodeState::Streams(streams) if b > 1 => {
            let st = g.storage((b * state_len) as u64);
            let hi = g.storage((b * hist_len).max(1) as u64);
            let mut s = Vec::with_capacity(2 * b as usize);
            for (i, sm) in streams.iter().enumerate() {
                let row = i as u32;
                s.push(g.step(dec.splice, &[sm.state, &st], &[state_len, row * state_len], state_len));
                if hist_len > 0 {
                    s.push(g.step(dec.splice, &[sm.hist, &hi], &[hist_len, row * hist_len], hist_len));
                }
            }
            g.submit(&[], &s);
            (st, hi)
        }
        GdnDecodeState::Streams(streams) => (streams[0].state.clone(), streams[0].hist.clone()),
    };

    // 1. Streaming causal conv1d + SiLU (activation after the conv). No
    // NLC/NCHW round trip: `gdn_causal_conv1d_step`'s x/y are `[N, C]`, which
    // is already `mixed_qkv`'s own layout at one token per sequence.
    let conv_out = g.storage((b * conv_dim) as u64);
    let conv_shape = crate::gdn::GdnConvShape { n: b, c: conv_dim, k: kw };
    g.submit(&[], &[crate::gdn::gdn_causal_conv1d_step(g, &dec.conv, &conv_shape, mixed_qkv, w.conv1d_weight, &hist, &conv_out)]);
    let mixed_act = g.storage((b * conv_dim) as u64);
    g.submit(&[], &[g.step(ids.silu, &[&conv_out, &mixed_act], &[b * conv_dim], b * conv_dim)]);

    // 2. Split each row into query/key/value - a whole-row split, so the row
    // count is the only thing the batch changes.
    let query = g.storage((b * key_dim) as u64);
    let key = g.storage((b * key_dim) as u64);
    let value = g.storage((b * value_dim) as u64);
    g.submit(
        &[],
        &[
            g.step(ids.concat_split, &[&mixed_act, &query], &[b, conv_dim, key_dim, 0, 1, 1], b * key_dim),
            g.step(ids.concat_split, &[&mixed_act, &key], &[b, conv_dim, key_dim, key_dim, 1, 1], b * key_dim),
            g.step(ids.concat_split, &[&mixed_act, &value], &[b, conv_dim, value_dim, 2 * key_dim, 1, 1], b * value_dim),
        ],
    );

    // 3. Per-head L2-normalize query/key.
    let query_n = g.storage((b * key_dim) as u64);
    let key_n = g.storage((b * key_dim) as u64);
    g.submit(
        &[],
        &[
            g.step(ids.l2norm_scale, &[&query, w.ones_khd, &query_n], &[b * nkh, khd, f(1e-6)], b * key_dim),
            g.step(ids.l2norm_scale, &[&key, w.ones_khd, &key_n], &[b * nkh, khd, f(1e-6)], b * key_dim),
        ],
    );

    // 4. beta = sigmoid(bproj); g_decay = decay-gate(aproj).
    let beta = g.storage((b * nvh) as u64);
    let g_decay = g.storage((b * nvh) as u64);
    g.submit(
        &[],
        &[
            g.step(ids.sigmoid, &[bproj, &beta], &[b * nvh], b * nvh),
            g.step(ids.gdn_decay_gate, &[aproj, w.a_log, w.dt_bias, &g_decay], &[b, nvh], b * nvh),
        ],
    );

    // 5. Repeat query/key from the key-head count to the value-head count.
    let query_w = g.storage((b * nvh * khd) as u64);
    let key_w = g.storage((b * nvh * khd) as u64);
    g.submit(
        &[],
        &[
            kv_expand_fwd(g, ids.kv_expand, &query_n, &query_w, b, nvh, group, khd, nvh * khd, 0),
            kv_expand_fwd(g, ids.kv_expand, &key_n, &key_w, b, nvh, group, khd, nvh * khd, 0),
        ],
    );

    // 6. The recurrent state update. `gdn_recurrent_step` consumes only
    // `bh = b*h`, so a batch row is indistinguishable from an extra head to
    // every kernel it dispatches - which is exactly why the staging above has
    // to get the row order right, and why this module's own decode test
    // compares per-sequence state, not just the layer's output.
    let bh = gdn.bh();
    let kv_mem = g.storage((bh * vhd) as u64);
    let sub_out = g.storage((bh * vhd) as u64);
    let scratch = GdnRecurrentScratch { kv_mem: &kv_mem, sub_out: &sub_out };
    let out_bh = g.storage((bh * vhd) as u64);
    g.submit(&[], &gdn_recurrent_step(g, &ids.chunk, &gdn, &query_w, &key_w, &value, &g_decay, &beta, &state, &scratch, &out_bh));

    // 7. Gated RMSNorm (norm before gate).
    let normed = g.storage((b * value_dim) as u64);
    let z_gate = g.storage((b * value_dim) as u64);
    let gated = g.storage((b * value_dim) as u64);
    g.submit(
        &[],
        &[
            rmsnorm_fwd(g, &ids.kernels, &out_bh, w.norm_weight, &normed, vhd, bh, shape.rms_eps),
            g.step(shape.out_gate.kernels(ids).0, &[z, &z_gate], &[b * value_dim], b * value_dim),
            g.step(ids.mul, &[&normed, &z_gate, &gated], &[b * value_dim], b * value_dim),
        ],
    );

    // Return each sequence's evolved state to where it lives.
    match batch_state {
        GdnDecodeState::Pool(pool) => {
            g.submit(&[], &[g.step(pool.scatter, &[&state, &hist, pool.rows, pool.state, pool.hist], &[b, state_len, hist_len], b * (state_len + hist_len))]);
        }
        GdnDecodeState::Streams(streams) if b > 1 => {
            let mut s = Vec::with_capacity(2 * b as usize);
            for (i, sm) in streams.iter().enumerate() {
                let row = i as u32;
                s.push(g.step(ids.concat_split, &[&state, sm.state], &[1, b * state_len, state_len, row * state_len, 1, 1], state_len));
                if hist_len > 0 {
                    s.push(g.step(ids.concat_split, &[&hist, sm.hist], &[1, b * hist_len, hist_len, row * hist_len, 1, 1], hist_len));
                }
            }
            g.submit(&[], &s);
        }
        GdnDecodeState::Streams(_) => {}
    }
    gated
}

/// [`gdn_mixer_decode_fwd`] for ONE sequence natively - the conv, the gates, the
/// delta-rule state update and the gated norm that function dispatches nineteen
/// kernels for, leaving `stream`'s state and conv window updated exactly as it
/// does: the split pair (`gdn_conv_pool`, then a block per value head) where the
/// device offers it, else the one-launch `gdn_decode` kernel (a block per key
/// head). Returns `gated` (`[1, value_dim]`).
///
/// `None` - nothing submitted, `stream` untouched - where the device is not
/// offered the kernel, or the shape is outside its block shape: one sequence,
/// 128-wide key and value heads, a 4-tap conv, and at most three value heads
/// per key head. The caller then runs [`gdn_mixer_decode_fwd`], which is what
/// this is gated byte-for-byte against (`tests/gdn_decode_native.rs`).
pub fn gdn_mixer_decode_fused(
    g: &Gpu,
    shape: &GdnMixerShape,
    w: &GdnMixerWeights,
    mixed_qkv: &DeviceBuffer,
    bproj: &DeviceBuffer,
    aproj: &DeviceBuffer,
    z: &DeviceBuffer,
    stream: &GdnStream,
) -> Option<DeviceBuffer> {
    gdn_mixer_rows_fused(g, shape, w, mixed_qkv, bproj, aproj, z, stream, 1)
}

/// Whether `shape` (one sequence, any `t`) is one the native recurrent kernel's
/// block shape serves: 128-wide key and value heads, a 4-tap conv, and at most
/// three value heads per key head. A caller that must commit to the kernel for
/// a whole pass up front asks this and [`Gpu::has_fused`] before starting.
fn rows_fused_shape_ok(shape: &GdnMixerShape) -> bool {
    let gdn = shape.gdn;
    gdn.b == 1 && gdn.dk == 128 && gdn.dv == 128 && shape.conv_kernel == 4 && shape.nkh != 0 && gdn.h.is_multiple_of(shape.nkh) && (1..=3).contains(&shape.group())
}

/// Whether the chain's gated RMSNorm over `rows` rows of the layer's value heads is the cooperative `rmsnorm_rows`, whose
/// reduction the exact native bodies (`gdn_decode`, `gdn_decode_pool`, `gdn_recur_pool`) reproduce. Where the chain keeps the
/// per-element `rmsnorm` they would compute another rounding of the same norm, so they are declined.
fn exact_norm_matches(g: &Gpu, shape: &GdnMixerShape, rows: u32) -> bool {
    crate::block::rms_rows_selected(g, rows * shape.gdn.h, shape.gdn.dv)
}

/// Whether [`gdn_mixer_rows_fused`] will be taken for this `shape` on `g`: the
/// device is offered the kernel, the shape is one it serves and the chain's norm
/// is the one it reproduces.
pub fn rows_fused_offered(g: &Gpu, shape: &GdnMixerShape) -> bool {
    g.has_fused(gpu_core::Fused::GdnDecode) && rows_fused_shape_ok(shape) && exact_norm_matches(g, shape, shape.gdn.t.max(1))
}

/// [`gdn_mixer_decode_fused`] for `rows` CONSECUTIVE tokens of one sequence in a
/// single launch (one row takes the split pair where it is offered): the rows are taken in order inside the kernel, each from the
/// state and conv window the previous one left, so the outputs, the state and
/// the window are exactly what `rows` single steps produce. `shape.gdn.t` must
/// be `rows`; the inputs and the returned `gated` are `[rows, ..]`.
///
/// This is the recurrent half of a speculative verify round: the rows are
/// dependent, so they cannot be a batch, and running them through the chunked
/// parallel form would verify on different arithmetic than plain decode runs.
#[allow(clippy::too_many_arguments)]
pub fn gdn_mixer_rows_fused(
    g: &Gpu,
    shape: &GdnMixerShape,
    w: &GdnMixerWeights,
    mixed_qkv: &DeviceBuffer,
    bproj: &DeviceBuffer,
    aproj: &DeviceBuffer,
    z: &DeviceBuffer,
    stream: &GdnStream,
    rows: u32,
) -> Option<DeviceBuffer> {
    let gdn = shape.gdn;
    if rows == 0 || gdn.t != rows || !rows_fused_shape_ok(shape) || !exact_norm_matches(g, shape, rows) {
        return None;
    }
    let gated = g.storage(rows as u64 * shape.value_dim() as u64);
    let params = [shape.nkh, gdn.h, shape.group(), f(1e-6), f(shape.rms_eps), f(1.0f32 / (gdn.dk as f32).sqrt()), rows, shape.decode_gate_param()];
    if rows == 1 && split_step_one(g, shape, w, mixed_qkv, bproj, aproj, z, stream, &params, &gated) {
        return Some(gated);
    }
    let step = g.fused_step(
        gpu_core::Fused::GdnDecode,
        &[mixed_qkv, w.conv1d_weight, stream.hist, bproj, aproj, w.a_log, w.dt_bias, stream.state, z, w.norm_weight, &gated],
        &params,
    )?;
    g.submit(&[], &[step]);
    Some(gated)
}

/// One decode step of one sequence as the split pair the pooled decode runs where the device offers it for every gate: the
/// conv of every channel (`gdn_conv_pool`), then a block per value head for the rest (`gdn_recur_pool_reg`), the sequence's
/// state and window a pool of one row. The single-launch body runs a block per key head (16 on a 16-key-head layer, under
/// the multiprocessors of a mid-size card); the split runs twice as many blocks for the recurrence, bit-identical to it.
/// `false` (nothing submitted) where a launch is not offered; `params` are the single-launch body's for one row.
#[allow(clippy::too_many_arguments)]
fn split_step_one(g: &Gpu, shape: &GdnMixerShape, w: &GdnMixerWeights, mixed_qkv: &DeviceBuffer, bproj: &DeviceBuffer, aproj: &DeviceBuffer, z: &DeviceBuffer, stream: &GdnStream, params: &[u32; 8], gated: &DeviceBuffer) -> bool {
    let (conv, recur) = (gpu_core::Fused::GdnConvPool, gpu_core::Fused::GdnRecurPoolReg);
    let conv_params = [shape.nkh, shape.gdn.h, 1, 0];
    if !(g.has_fused(conv) && g.has_fused(recur) && conv.serves(&conv_params) && recur.serves(params)) {
        return false;
    }
    // Pool row 0 of a one-row pool: the zero-filled word.
    let row = g.storage(1);
    let conv_out = g.storage_uninit(shape.conv_dim() as u64);
    let conv_step = g.fused_step(conv, &[mixed_qkv, w.conv1d_weight, stream.hist, &conv_out, &row], &conv_params);
    let recur_step = conv_step.is_some().then(|| g.fused_step(recur, &[&conv_out, bproj, aproj, w.a_log, w.dt_bias, stream.state, z, w.norm_weight, gated, &row], params)).flatten();
    let (Some(conv_step), Some(recur_step)) = (conv_step, recur_step) else { return false };
    g.submit(&[], &[conv_step, recur_step]);
    true
}

/// [`gdn_mixer_decode_state_fwd`] for a BATCH over pool rows as a single native
/// launch - the `gdn_decode_pool` kernel, which runs [`gdn_mixer_decode_fused`]'s
/// body for every (key head, sequence) on that sequence's pool row of `state` and
/// `hist`, in place. Returns `gated` (`[b, value_dim]`); each row is what
/// [`gdn_mixer_decode_fused`] and the nineteen-kernel chain produce for it.
///
/// `None` - nothing submitted, the pools untouched - where the device is not
/// offered the kernel or the shape is outside its block shape (128-wide key and
/// value heads, a 4-tap conv, at most three value heads per key head).
#[allow(clippy::too_many_arguments)]
pub fn gdn_mixer_decode_pooled_fused(
    g: &Gpu,
    shape: &GdnMixerShape,
    w: &GdnMixerWeights,
    mixed_qkv: &DeviceBuffer,
    bproj: &DeviceBuffer,
    aproj: &DeviceBuffer,
    z: &DeviceBuffer,
    pool: &GdnPoolRows,
) -> Option<DeviceBuffer> {
    // The fused decode kernel writes every word of each sequence's output row.
    let gated = g.storage_uninit(shape.gdn.b as u64 * shape.value_dim() as u64);
    gdn_mixer_decode_pooled_fused_into(g, shape, w, mixed_qkv, bproj, aproj, z, pool, &gated).then_some(gated)
}

/// [`gdn_mixer_decode_pooled_fused`] writing the batch's `[b, value_dim]` output to the first rows of `gated`, and reading
/// the first `b` rows of the projections: a mixed round's decode rows lead its row blocks, so they need no copy in or out.
/// `false` (nothing submitted) where the launch is not served.
#[allow(clippy::too_many_arguments)]
pub fn gdn_mixer_decode_pooled_fused_into(
    g: &Gpu,
    shape: &GdnMixerShape,
    w: &GdnMixerWeights,
    mixed_qkv: &DeviceBuffer,
    bproj: &DeviceBuffer,
    aproj: &DeviceBuffer,
    z: &DeviceBuffer,
    pool: &GdnPoolRows,
    gated: &DeviceBuffer,
) -> bool {
    let gdn = shape.gdn;
    if !shape.native_gate() || gdn.t != 1 || gdn.dk != 128 || gdn.dv != 128 || shape.conv_kernel != 4 || shape.nkh == 0 || !gdn.h.is_multiple_of(shape.nkh) {
        return false;
    }
    let params = [shape.nkh, gdn.h, shape.group(), f(1e-6), f(shape.rms_eps), f(1.0f32 / (gdn.dk as f32).sqrt()), gdn.b, 0];
    let bufs = [mixed_qkv, w.conv1d_weight, pool.hist, bproj, aproj, w.a_log, w.dt_bias, pool.state, z, w.norm_weight, gated, pool.rows];
    // A bf16 pool streams: one launch whose threads each own two state columns (the memory-roof build).
    if pool.bf16 && pool.wide {
        if let Some(step) = g.fused_step(gpu_core::Fused::GdnDecodePoolStreamBf16, &bufs, &params) {
            g.submit(&[], &[step]);
            return true;
        }
    }
    // An f32 pool streams as the split pair: the conv, then the recurrence built for the memory roof.
    if stream_split_offered(g, shape, pool) && stream_split_step(g, shape, w, mixed_qkv, bproj, aproj, z, 0, pool, gated) {
        return true;
    }
    let wide = if pool.bf16 { gpu_core::Fused::GdnDecodePoolWideBf16 } else { gpu_core::Fused::GdnDecodePoolWide };
    if let Some(step) = pool.wide.then(|| g.fused_step(wide, &bufs, &params)).flatten() {
        g.submit(&[], &[step]);
        return true;
    }
    // The exact body as two launches: the conv of every channel, then a block per (sequence, value head) for the rest. The
    // single-launch body keeps one block per key head (16 of the card's 132 SMs at one sequence) and runs several times slower at 16.
    if !exact_norm_matches(g, shape, gdn.b) {
        return false;
    }
    let (conv, recur) = if pool.bf16 { (gpu_core::Fused::GdnConvPoolBf16, gpu_core::Fused::GdnRecurPoolBf16) } else { (gpu_core::Fused::GdnConvPool, gpu_core::Fused::GdnRecurPool) };
    if g.has_fused(conv) && g.has_fused(recur) && conv.serves(&[shape.nkh, gdn.h, gdn.b, 0]) && recur.serves(&params) {
        let conv_out = g.storage_uninit(gdn.b as u64 * shape.conv_dim() as u64);
        let conv_step = g.fused_step(conv, &[mixed_qkv, w.conv1d_weight, pool.hist, &conv_out, pool.rows], &[shape.nkh, gdn.h, gdn.b, 0]);
        let recur_step = conv_step.is_some().then(|| g.fused_step(recur, &[&conv_out, bproj, aproj, w.a_log, w.dt_bias, pool.state, z, w.norm_weight, gated, pool.rows], &params)).flatten();
        if let (Some(conv_step), Some(recur_step)) = (conv_step, recur_step) {
            g.submit(&[], &[conv_step, recur_step]);
            return true;
        }
    }
    let exact = if pool.bf16 { gpu_core::Fused::GdnDecodePoolBf16 } else { gpu_core::Fused::GdnDecodePool };
    let Some(step) = g.fused_step(exact, &bufs, &params) else { return false };
    g.submit(&[], &[step]);
    true
}

/// Whether an f32 pool is decoded by the streaming split pair (`gdn_conv_pool`, then `gdn_recur_pool_stream`): the occupancy
/// candidate is on (`pool.wide`, the serving default), the head shape is the block shape (128-wide key and value heads, a 4-tap
/// conv, at most three value heads per key head) and the device is offered both kernels.
pub(crate) fn stream_split_offered(g: &Gpu, shape: &GdnMixerShape, pool: &GdnPoolRows) -> bool {
    let gdn = shape.gdn;
    shape.native_gate()
        && !pool.bf16
        && pool.wide
        && gdn.dk == 128
        && gdn.dv == 128
        && shape.conv_kernel == 4
        && shape.nkh != 0
        && gdn.h.is_multiple_of(shape.nkh)
        && (1..=3).contains(&shape.group())
        && g.has_fused(gpu_core::Fused::GdnConvPool)
        && g.has_fused(gpu_core::Fused::GdnRecurPoolStream)
}

/// The streaming split pair over an f32 pool, writing the batch's `[b, value_dim]` output to the first rows of `gated`. `mixed`
/// and `z` are two arrays (`stride` 0) or both the rows of one fused projection of `stride` columns, a row's qkv then its z.
/// `false` (nothing submitted) where the device declines a launch.
#[allow(clippy::too_many_arguments)]
fn stream_split_step(g: &Gpu, shape: &GdnMixerShape, w: &GdnMixerWeights, mixed: &DeviceBuffer, bproj: &DeviceBuffer, aproj: &DeviceBuffer, z: &DeviceBuffer, stride: u32, pool: &GdnPoolRows, gated: &DeviceBuffer) -> bool {
    let gdn = shape.gdn;
    let conv_out = g.storage_uninit(gdn.b as u64 * shape.conv_dim() as u64);
    let params = [shape.nkh, gdn.h, shape.group(), f(1e-6), f(shape.rms_eps), f(1.0f32 / (gdn.dk as f32).sqrt()), gdn.b, stride];
    let conv_step = g.fused_step(gpu_core::Fused::GdnConvPool, &[mixed, w.conv1d_weight, pool.hist, &conv_out, pool.rows], &[shape.nkh, gdn.h, gdn.b, stride]);
    let recur_step = conv_step.is_some().then(|| g.fused_step(gpu_core::Fused::GdnRecurPoolStream, &[&conv_out, bproj, aproj, w.a_log, w.dt_bias, pool.state, z, w.norm_weight, gated, pool.rows], &params)).flatten();
    let (Some(conv_step), Some(recur_step)) = (conv_step, recur_step) else { return false };
    g.submit(&[], &[conv_step, recur_step]);
    true
}

/// Whether the mixer reads `in_proj_qkv` and `in_proj_z` in place from one fused projection's rows: the streaming kernels
/// ([`gdn_mixer_decode_pooled_qkvz`], and [`crate::gdn_verify::gdn_mixer_verify_pooled_qkvz`] over the same bodies) are the only
/// builds that take a row stride. A bf16 pool streams in one launch, an f32 pool as the conv then the recurrence; both serve
/// 128-wide key and value heads, a 4-tap conv and at most three value heads per key head.
#[must_use]
pub fn qkvz_in_place_offered(g: &Gpu, shape: &GdnMixerShape, pool: &GdnPoolRows) -> bool {
    let gdn = shape.gdn;
    shape.native_gate()
        && pool.fuse
        && pool.wide
        && gdn.dk == 128
        && gdn.dv == 128
        && shape.conv_kernel == 4
        && shape.nkh != 0
        && gdn.h.is_multiple_of(shape.nkh)
        && (1..=3).contains(&shape.group())
        && if pool.bf16 { g.has_fused(gpu_core::Fused::GdnDecodePoolStreamBf16) } else { stream_split_offered(g, shape, pool) }
}

/// The columns of a fused `in_proj_qkv | in_proj_z` row: the width of the one product, and the row stride the streaming kernels
/// read it at (`qkv` in the first `conv_dim` columns, `z` in the last `value_dim`).
#[must_use]
pub fn qkvz_row_width(shape: &GdnMixerShape) -> u32 {
    shape.conv_dim() + shape.value_dim()
}

/// [`gdn_mixer_decode_pooled_fused`] over the rows of one fused projection `qkvz` (`[b, qkvz_row_width]`, a row's qkv then its
/// z), read in place by the streaming kernel: the bits of the launch over two separate arrays holding the same values.
/// `None` - nothing submitted - where [`qkvz_in_place_offered`] says no.
#[allow(clippy::too_many_arguments)]
pub fn gdn_mixer_decode_pooled_qkvz(g: &Gpu, shape: &GdnMixerShape, w: &GdnMixerWeights, qkvz: &DeviceBuffer, bproj: &DeviceBuffer, aproj: &DeviceBuffer, pool: &GdnPoolRows) -> Option<DeviceBuffer> {
    if !qkvz_in_place_offered(g, shape, pool) {
        return None;
    }
    let gdn = shape.gdn;
    let gated = g.storage_uninit(gdn.b as u64 * shape.value_dim() as u64);
    if !pool.bf16 {
        // The conv's `mixed` and the recurrence's `z` are this array, `z` read after the qkv columns of each row.
        return stream_split_step(g, shape, w, qkvz, bproj, aproj, qkvz, qkvz_row_width(shape), pool, &gated).then_some(gated);
    }
    let params = [shape.nkh, gdn.h, shape.group(), f(1e-6), f(shape.rms_eps), f(1.0f32 / (gdn.dk as f32).sqrt()), gdn.b, qkvz_row_width(shape)];
    // `qkvz` is bound twice: the kernel's `mixed` and `z` are this array, `z` read after the qkv columns of each row.
    let bufs = [qkvz, w.conv1d_weight, pool.hist, bproj, aproj, w.a_log, w.dt_bias, pool.state, qkvz, w.norm_weight, &gated, pool.rows];
    let step = g.fused_step(gpu_core::Fused::GdnDecodePoolStreamBf16, &bufs, &params)?;
    g.submit(&[], &[step]);
    Some(gated)
}

/// The token-major convolution kernels' share of the mixer: the fused forward and backward below run on
/// the opt-in the tensor-core chunk kernels use ([`crate::gdn::GdnFastIds::tensor_core`]) and decline for
/// any convolution but four taps.
fn conv_tokens_offered(g: &Gpu, ids: &GdnIds, shape: &GdnMixerShape) -> bool {
    crate::gdn::tensor_core_enabled(g, ids) && shape.conv_kernel == 4
}

type ConvLayout = gpu_core::provider::cuda::GdnConvLayout;

fn conv_layout(shape: &GdnMixerShape, n: u32) -> ConvLayout {
    gpu_core::provider::cuda::GdnConvLayout { rows: n, conv_dim: shape.conv_dim(), seq_len: shape.gdn.t, key_dim: shape.key_dim(), value_dim: shape.value_dim(), kernel: shape.conv_kernel }
}

/// What [`conv_fused_fwd`] produced.
struct FusedConvFwd {
    query: DeviceBuffer,
    key: DeviceBuffer,
    value: DeviceBuffer,
    /// The pre-SiLU convolution output the backward needs (a placeholder when `is_train` is off).
    pre: DeviceBuffer,
    /// A copy of the history a continued training round started from.
    hist_in: Option<DeviceBuffer>,
}

/// The forward's depthwise convolution, SiLU and query/key/value split as the token-major kernels
/// (`gdn_conv_silu_tok`, and `gdn_conv_hist_tok` for a continued round's next history), or `None` when this
/// call is not served and nothing was submitted.
#[allow(clippy::too_many_arguments)]
fn conv_fused_fwd(g: &Gpu, ids: &GdnMixerIds, shape: &GdnMixerShape, w: &GdnMixerWeights, mixed_qkv: &DeviceBuffer, n: u32, is_train: bool, cont: Option<&GdnStream>) -> Option<FusedConvFwd> {
    if !conv_tokens_offered(g, &ids.chunk, shape) {
        return None;
    }
    let (conv_dim, key_dim, value_dim, kw1) = (shape.conv_dim(), shape.key_dim(), shape.value_dim(), shape.conv_kernel - 1);
    let layout = conv_layout(shape, n);
    // The fused kernel writes all n rows of each (and `pre` when training), so none is cleared.
    let (query, key, value) = (g.storage_uninit((n * key_dim) as u64), g.storage_uninit((n * key_dim) as u64), g.storage_uninit((n * value_dim) as u64));
    let pre = g.storage_uninit(if is_train { (n * conv_dim) as u64 } else { 1 });
    let hist = cont.map(|st| st.hist);
    let fwd = gpu_core::provider::cuda::gdn_conv_silu_tok_step(g, &[mixed_qkv, w.conv1d_weight, hist.unwrap_or(w.conv1d_weight), &query, &key, &value, &pre], layout, cont.is_some(), is_train)?;
    let tail = match hist {
        Some(hist) => Some(gpu_core::provider::cuda::gdn_conv_hist_tok_step(g, &[mixed_qkv, hist], layout)?),
        None => None,
    };
    // The history the training backward starts from, taken before the update below overwrites it.
    let hist_in = hist.filter(|_| is_train).map(|hist| {
        let copy = g.storage_uninit((conv_dim * kw1) as u64); // region_copy writes all `len` words
        let len = conv_dim * kw1;
        g.submit(&[], &[g.step(ids.chunk.region_copy, &[hist, &copy], &[1, len, len, 0], len)]);
        copy
    });
    g.submit(&[], &[fwd]);
    if let Some(tail) = tail {
        g.submit(&[], &[tail]);
    }
    Some(FusedConvFwd { query, key, value, pre, hist_in })
}

/// The backward of the convolution chain as `gdn_conv_silu_bwd_tok` when the forward ran fused and the
/// convolution weight is not trained: the gradients of `d_mixed_qkv` and, for a continued round, of the
/// history rows. `None` (nothing submitted) otherwise.
#[allow(clippy::too_many_arguments)]
fn conv_fused_bwd(
    g: &Gpu,
    ids: &GdnMixerIds,
    shape: &GdnMixerShape,
    w: &GdnMixerWeights,
    gw: &GdnMixerGrads,
    la: &GdnMixerActs,
    d_query: &DeviceBuffer,
    d_key: &DeviceBuffer,
    d_value: &DeviceBuffer,
    n: u32,
) -> Option<(DeviceBuffer, Option<DeviceBuffer>)> {
    let ConvActs::TokenMajor { pre, .. } = &la.conv else { return None };
    if gw.conv1d_weight.is_some() || !conv_tokens_offered(g, &ids.chunk, shape) {
        return None;
    }
    let (conv_dim, ctx) = (shape.conv_dim(), la.conv_ctx);
    let d_mixed_qkv = g.storage((n * conv_dim) as u64);
    let d_hist = (ctx > 0).then(|| g.storage((ctx * conv_dim) as u64));
    let placeholder;
    let d_hist_buf = match &d_hist {
        Some(h) => h,
        None => {
            placeholder = g.storage(1);
            &placeholder
        }
    };
    let step = gpu_core::provider::cuda::gdn_conv_silu_bwd_tok_step(g, &[d_query, d_key, d_value, pre, w.conv1d_weight, &d_mixed_qkv, d_hist_buf], conv_layout(shape, n), ctx)?;
    g.submit(&[], &[step]);
    Some((d_mixed_qkv, d_hist))
}

/// The channel-major `(ncl_in, ncl_out)` the generic convolution backward reads, rebuilt from what the
/// token-major forward kept: `ncl_out` is the transposed pre-activation, `ncl_in` the transposed input
/// (preceded by the history rows of a continued round).
#[allow(clippy::too_many_arguments)]
fn channel_major_conv(g: &Gpu, ids: &GdnMixerIds, shape: &GdnMixerShape, x: &DeviceBuffer, pre: &DeviceBuffer, hist_in: Option<&DeviceBuffer>, ctx: u32, n: u32) -> (DeviceBuffer, DeviceBuffer) {
    let (conv_dim, t) = (shape.conv_dim(), shape.gdn.t);
    let ncl_out = g.storage((n * conv_dim) as u64);
    g.submit(&[], &[g.step(ids.nlc_nchw, &[pre, &ncl_out], &[n * conv_dim, conv_dim, t], n * conv_dim)]);
    let ncl_in = match hist_in {
        Some(hist) if ctx > 0 => {
            let ext_rows = ctx + t;
            let hist_tok = g.storage((ctx * conv_dim) as u64);
            let ext_tok = g.storage((ext_rows * conv_dim) as u64);
            let ncl_in = g.storage((ext_rows * conv_dim) as u64);
            g.submit(
                &[],
                &[
                    g.step(ids.nchw_nlc, &[hist, &hist_tok], &[ctx * conv_dim, conv_dim, ctx], ctx * conv_dim),
                    g.step(ids.concat2, &[&hist_tok, x, &ext_tok], &[1, ctx * conv_dim, t * conv_dim, 1, 1], ext_rows * conv_dim),
                    g.step(ids.nlc_nchw, &[&ext_tok, &ncl_in], &[ext_rows * conv_dim, conv_dim, ext_rows], ext_rows * conv_dim),
                ],
            );
            ncl_in
        }
        _ => {
            let ncl_in = g.storage((n * conv_dim) as u64);
            g.submit(&[], &[g.step(ids.nlc_nchw, &[x, &ncl_in], &[n * conv_dim, conv_dim, t], n * conv_dim)]);
            ncl_in
        }
    };
    (ncl_in, ncl_out)
}

/// Reverse of [`gdn_mixer_fwd`]: `d_gated` (the caller's own `out_proj`
/// backward output) -> `(d_mixed_qkv, d_bproj, d_aproj, d_z)`, for the
/// caller's own `in_proj_*` backward. `n` must match the forward call's own.
pub fn gdn_mixer_bwd(g: &Gpu, ids: &GdnMixerIds, shape: &GdnMixerShape, w: &GdnMixerWeights, gw: &GdnMixerGrads, la: &GdnMixerActs, d_gated: &DeviceBuffer, n: u32) -> (DeviceBuffer, DeviceBuffer, DeviceBuffer, DeviceBuffer) {
    gdn_mixer_bwd_with(GdnWyBackward::Reference, g, ids, shape, w, gw, la, d_gated, n)
}

/// [`gdn_mixer_bwd`] with the chunked recurrence's local WY backward taken as `form` says ([`GdnWyBackward`]).
#[allow(clippy::too_many_arguments)]
pub fn gdn_mixer_bwd_with(form: GdnWyBackward, g: &Gpu, ids: &GdnMixerIds, shape: &GdnMixerShape, w: &GdnMixerWeights, gw: &GdnMixerGrads, la: &GdnMixerActs, d_gated: &DeviceBuffer, n: u32) -> (DeviceBuffer, DeviceBuffer, DeviceBuffer, DeviceBuffer) {
    gdn_mixer_stream_bwd_with(form, g, ids, shape, w, gw, la, d_gated, n, None).0
}

/// What a Gated DeltaNet layer's training forward saved for its mixer's backward.
pub enum GdnSaved {
    /// Every intermediate of the whole sequence ([`gdn_mixer_fwd`]'s acts), reversed by [`gdn_mixer_bwd`].
    Full(Box<GdnMixerActs>),
    /// The four projections and a state snapshot per segment ([`crate::gdn_segment::gdn_mixer_seg_fwd`]), the
    /// intermediates rebuilt one segment at a time by [`crate::gdn_segment::gdn_mixer_seg_bwd`].
    Segmented { bounds: crate::gdn_segment::GdnSegmentBounds, mixed_qkv: DeviceBuffer, bproj: DeviceBuffer, aproj: DeviceBuffer, z: DeviceBuffer },
}

/// Everything a Gated DeltaNet layer's training forward keeps for [`gdn_layer_bwd`]: the mixer's saved state and
/// its output `gated`, `out_proj`'s input.
pub struct GdnLayerActs {
    pub saved: GdnSaved,
    pub gated: DeviceBuffer,
}

/// One Gated DeltaNet layer's backward: the mixer's shape and weights as the forward ran it, what the forward kept
/// (`acts`), the layer's input `xn1` (`[n, d_model]`, every in-projection's input), the gradient `d_out` into the
/// layer's output and `d_xn1`, which receives the input gradient. `wy_backward` chooses the algebra of the chunked
/// recurrence's local WY backward ([`GdnWyBackward`]; `Reference` is what every trainer ran before the choice).
pub struct GdnLayerBwd<'a> {
    pub shape: GdnMixerShape,
    pub wy_backward: GdnWyBackward,
    pub weights: GdnMixerWeights<'a>,
    pub grads: GdnMixerGrads<'a>,
    pub acts: &'a GdnLayerActs,
    pub xn1: &'a DeviceBuffer,
    pub d_out: &'a DeviceBuffer,
    pub d_xn1: &'a DeviceBuffer,
    pub d_model: u32,
    pub n: u32,
}

/// The reverse of a Gated DeltaNet layer - `out_proj`, the mixer, then the four in-projections - with each
/// projection's backward run by the model's `proj_bwd`. `in_proj_b` writes `d_xn1` first and `in_proj_a`,
/// `in_proj_z` and, in a submission of its own, `in_proj_qkv` accumulate onto it.
pub fn gdn_layer_bwd(g: &Gpu, ids: &GdnMixerIds, layer: &GdnLayerBwd, proj_bwd: &mut dyn FnMut(&mut Vec<Step>, GdnProj, &ProjBwd)) {
    let n = layer.n;
    let widths = layer.shape.widths(layer.d_model);
    let (xn1, d_xn1) = (layer.xn1, layer.d_xn1);
    let mut run = |s: &mut Vec<Step>, proj: GdnProj, d_out, x, dx, accumulate| {
        let (nout, k) = proj.dims(&widths);
        proj_bwd(s, proj, &ProjBwd { d_out, x, dx, m: n, k, nout, accumulate });
    };

    let d_gated = g.storage((n * widths.value_dim) as u64);
    let mut s = Vec::new();
    run(&mut s, GdnProj::Out, layer.d_out, &layer.acts.gated, &d_gated, false);
    g.submit(&[], &s);

    let (d_mixed_qkv, d_bproj, d_aproj, d_z) = match &layer.acts.saved {
        GdnSaved::Full(acts) => gdn_mixer_bwd_with(layer.wy_backward, g, ids, &layer.shape, &layer.weights, &layer.grads, acts, &d_gated, n),
        GdnSaved::Segmented { bounds, mixed_qkv, bproj, aproj, z } => {
            let inputs = crate::gdn_segment::GdnMixerInputs { mixed_qkv, bproj, aproj, z };
            crate::gdn_segment::gdn_mixer_seg_bwd_with(layer.wy_backward, g, ids, &layer.shape, &layer.weights, &layer.grads, &inputs, bounds, &d_gated)
        }
    };

    let mut s = Vec::new();
    run(&mut s, GdnProj::B, &d_bproj, xn1, d_xn1, false);
    run(&mut s, GdnProj::A, &d_aproj, xn1, d_xn1, true);
    run(&mut s, GdnProj::Z, &d_z, xn1, d_xn1, true);
    g.submit(&[], &s);
    let mut s = Vec::new();
    run(&mut s, GdnProj::Qkv, &d_mixed_qkv, xn1, d_xn1, true);
    g.submit(&[], &s);
}

/// What a continued round's backward sends to the round BEFORE it.
pub struct GdnStreamGrad {
    /// `[bh, dk, dv]` gradient w.r.t. the round's `initial_state`: the
    /// previous round's `d_final_state`.
    pub d_state: DeviceBuffer,
    /// `[conv_kernel-1, conv_dim]` token-major gradient w.r.t. the conv
    /// history rows, i.e. w.r.t. the previous round's last `K-1` `mixed_qkv`
    /// rows (to be ADDED to that round's own `d_mixed_qkv`).
    pub d_hist: DeviceBuffer,
}

/// [`gdn_mixer_bwd`] for one round of a [`gdn_mixer_stream_fwd`] training
/// forward. `d_next_state` is the gradient the FOLLOWING round sent into this
/// round's final recurrent state (`None` for the last round, which has no
/// follower). The second result is `Some` exactly when the forward was
/// continued (`la.conv_ctx > 0`): the gradients this round owes the previous
/// one. Weight gradients accumulate into `gw`, so calling this once per round
/// sums them over the whole sequence.
#[allow(clippy::too_many_arguments)]
pub fn gdn_mixer_stream_bwd(
    g: &Gpu,
    ids: &GdnMixerIds,
    shape: &GdnMixerShape,
    w: &GdnMixerWeights,
    gw: &GdnMixerGrads,
    la: &GdnMixerActs,
    d_gated: &DeviceBuffer,
    n: u32,
    d_next_state: Option<&DeviceBuffer>,
) -> ((DeviceBuffer, DeviceBuffer, DeviceBuffer, DeviceBuffer), Option<GdnStreamGrad>) {
    gdn_mixer_stream_bwd_with(GdnWyBackward::Reference, g, ids, shape, w, gw, la, d_gated, n, d_next_state)
}

/// [`gdn_mixer_stream_bwd`] with the chunked recurrence's local WY backward taken as `form` says
/// ([`GdnWyBackward`]). Under [`GdnWyBackward::ReWy`] the fused tensor-core backward (which implements the reference
/// algebra only) is never taken: the portable sequence runs [`crate::gdn::gdn_chunk_bwd_with`]'s residual-system
/// pullback. `Reference` dispatches exactly what [`gdn_mixer_stream_bwd`] always has.
#[allow(clippy::too_many_arguments)]
pub fn gdn_mixer_stream_bwd_with(
    form: GdnWyBackward,
    g: &Gpu,
    ids: &GdnMixerIds,
    shape: &GdnMixerShape,
    w: &GdnMixerWeights,
    gw: &GdnMixerGrads,
    la: &GdnMixerActs,
    d_gated: &DeviceBuffer,
    n: u32,
    d_next_state: Option<&DeviceBuffer>,
) -> ((DeviceBuffer, DeviceBuffer, DeviceBuffer, DeviceBuffer), Option<GdnStreamGrad>) {
    let gdn = shape.gdn;
    let (conv_dim, key_dim, value_dim, group) = (shape.conv_dim(), shape.key_dim(), shape.value_dim(), shape.group());
    let (nkh, nvh, khd, vhd, kw) = (shape.nkh, gdn.h, gdn.dk, gdn.dv, shape.conv_kernel);
    let (b, t, chunk) = (gdn.b, gdn.t, gdn.chunk);
    let n_chunks = t / chunk;

    // ---- gated RMSNorm backward: gated = normed*z_gate; z_gate = act(z); normed = rmsnorm(out_tok) ----
    let d_normed = g.storage((n * value_dim) as u64);
    let d_z_gate = g.storage((n * value_dim) as u64);
    let d_z = g.storage((n * value_dim) as u64);
    let d_out_tok = g.storage((n * value_dim) as u64);
    {
        let inv = g.storage((n * nvh) as u64);
        let mut s = vec![
            g.step(ids.mul, &[d_gated, &la.z_gate, &d_normed], &[n * value_dim], n * value_dim),
            g.step(ids.mul, &[d_gated, &la.normed, &d_z_gate], &[n * value_dim], n * value_dim),
            g.step(shape.out_gate.kernels(ids).1, &[&la.z, &d_z_gate, &d_z], &[n * value_dim], n * value_dim),
        ];
        s.extend(rmsnorm_bwd(g, &ids.kernels, &la.out_tok, w.norm_weight, &d_normed, &d_out_tok, &inv, gw.norm_weight, vhd, n * nvh, shape.rms_eps));
        g.submit(&[], &s);
    }

    let bh = gdn.bh() as u64;
    let bhc = gdn.bhc() as u64;
    let cw = gdn.chunk as u64;
    let dk = gdn.dk as u64;
    let dv = gdn.dv as u64;
    let zero_final = d_next_state.is_none().then(|| g.storage(bh * dk * dv)); // last round: nothing flows in
    let d_final_state = d_next_state.or(zero_final.as_ref()).expect("one of the two is Some");
    let d_initial_state = g.storage(bh * dk * dv);
    let bwd_scratch = GdnBwdScratchBufs::new_for(g, &ids.chunk, &gdn);

    // ---- the chunked-recurrence backward ----
    // On a device with the tensor-core kernels it reads `d_out_tok` and writes `d_value`, `d_g_decay` and
    // `d_beta` token-major itself, and one more kernel sums `d_query` / `d_key` over each key head's value
    // heads and takes them back through the L2 normalisation: none of the permutes, the group sum or the
    // normalisation backward below runs. Declined (no opt-in, no tensor cores, another head width) leaves
    // every buffer untouched and the dispatch sequence it has always run follows.
    let fused = (form == GdnWyBackward::Reference && bwd_scratch.as_ref().d_state_hist.is_some() && tokens_prefix_offered(g, &ids.chunk, &gdn, group)).then(|| {
        let (d_query_cm, d_key_cm) = (g.storage(bhc * cw * dk), g.storage(bhc * cw * dk));
        let d_value = g.storage((n * value_dim) as u64);
        let (d_g_decay, d_beta) = (g.storage((n * nvh) as u64), g.storage((n * nvh) as u64));
        let (d_query, d_key) = (g.storage((n * key_dim) as u64), g.storage((n * key_dim) as u64));
        let cm = GdnChunkMajorOut { query_cm: &la.query_cm, key_cm: &la.key_cm, value_cm: &la.value_cm, beta_cm: &la.beta_cm };
        let steps = gdn_chunk_bwd_tokens(
            g,
            &ids.chunk,
            &gdn,
            &cm,
            &la.scratch_train.as_ref(),
            &d_out_tok,
            d_final_state,
            &bwd_scratch.as_ref(),
            &d_query_cm,
            &d_key_cm,
            &d_value,
            &d_g_decay,
            &d_beta,
            &d_initial_state,
        )?;
        let qk = gdn_qk_bwd_tokens(g, &ids.chunk, &gdn, group, 1e-6, &d_query_cm, &d_key_cm, &la.query, &la.key, &d_query, &d_key)?;
        g.submit(&[], &steps);
        g.submit(&[], &[qk]);
        Some((d_query, d_key, d_value, d_g_decay, d_beta))
    });
    let (d_query, d_key, d_value, d_g_decay, d_beta) = match fused.flatten() {
        Some(grads) => grads,
        None => {
            // ---- permute back to chunk-major (forward used to_chunk_major=0; backward flips it) ----
            let d_out_cm = g.storage(bhc * cw * vhd as u64);
            g.submit(&[], &[g.step(ids.gdn_layout_permute, &[&d_out_tok, &d_out_cm], &[b, nvh, n_chunks, chunk, vhd, 1], b * nvh * n_chunks * chunk * vhd)]);

            // ---- gdn_chunk_bwd - the chunked-recurrence backward itself ----
            let d_query_cm = g.storage(bhc * cw * dk);
            let d_key_cm = g.storage(bhc * cw * dk);
            let d_value_cm = g.storage(bhc * cw * dv);
            let d_g_cm = g.storage(bhc * cw);
            let d_beta_cm = g.storage(bhc * cw);
            let steps = gdn_chunk_bwd_with(
                form,
                g,
                &ids.chunk,
                &ids.chunk_bwd,
                &gdn,
                &la.query_cm,
                &la.key_cm,
                &la.value_cm,
                &la.beta_cm,
                &la.scratch_train.as_ref(),
                &d_out_cm,
                d_final_state,
                &bwd_scratch.as_ref(),
                &d_query_cm,
                &d_key_cm,
                &d_value_cm,
                &d_g_cm,
                &d_beta_cm,
                &d_initial_state,
            );
            // Every output with more than one contributing forward use is
            // explicitly zeroed by the caller (see gdn_chunk_bwd's own doc):
            // d_query/d_key/d_beta. `d_final_state` is an INPUT (the next round's
            // gradient, or a zero-fresh buffer) and must not be cleared.
            let mut clears = bwd_scratch.clears();
            clears.push(&d_query_cm);
            clears.push(&d_key_cm);
            clears.push(&d_beta_cm);
            g.submit(&clears, &steps);

            // ---- permute back to token-major (forward used to_chunk_major=1; backward flips it) ----
            let permute_bwd = |src_cm: &DeviceBuffer, dim: u32| -> DeviceBuffer {
                let dst = g.storage(n as u64 * nvh as u64 * dim as u64);
                g.submit(&[], &[g.step(ids.gdn_layout_permute, &[src_cm, &dst], &[b, nvh, n_chunks, chunk, dim, 0], b * nvh * n_chunks * chunk * dim)]);
                dst
            };
            let d_query_w = permute_bwd(&d_query_cm, khd);
            let d_key_w = permute_bwd(&d_key_cm, khd);
            let d_value = permute_bwd(&d_value_cm, vhd);
            let d_g_decay = permute_bwd(&d_g_cm, 1);
            let d_beta = permute_bwd(&d_beta_cm, 1);

            // ---- kv_expand backward (group-sum, overwrite - no accumulate needed) ----
            let d_query_n = g.storage((n * key_dim) as u64);
            let d_key_n = g.storage((n * key_dim) as u64);
            g.submit(
                &[],
                &[
                    kv_expand_bwd(g, ids.kv_expand_bwd, &d_query_w, &d_query_n, n, nvh, group, khd, nvh * khd, 0),
                    kv_expand_bwd(g, ids.kv_expand_bwd, &d_key_w, &d_key_n, n, nvh, group, khd, nvh * khd, 0),
                ],
            );

            // ---- L2-norm backward ----
            let d_query = g.storage((n * key_dim) as u64);
            let d_key = g.storage((n * key_dim) as u64);
            g.submit(
                &[],
                &[
                    g.step(ids.l2norm_scale_dx, &[&la.query, w.ones_khd, &d_query_n, &d_query], &[n * nkh, khd, f(1e-6)], n * key_dim),
                    g.step(ids.l2norm_scale_dx, &[&la.key, w.ones_khd, &d_key_n, &d_key], &[n * nkh, khd, f(1e-6)], n * key_dim),
                ],
            );
            (d_query, d_key, d_value, d_g_decay, d_beta)
        }
    };

    // ---- beta/g_decay backward into bproj/aproj, A_log/dt_bias reductions ----
    let d_bproj = g.storage((n * nvh) as u64);
    let d_aproj = g.storage((n * nvh) as u64);
    {
        let mut s = vec![
            g.step(ids.sigmoid_bwd, &[&la.bproj, &d_beta, &d_bproj], &[n * nvh], n * nvh),
            g.step(ids.gdn_decay_gate_bwd, &[&la.aproj, w.a_log, w.dt_bias, &d_g_decay, &d_aproj], &[n, nvh], n * nvh),
        ];
        // d_A_log[h] = sum_row d_g_decay[row,h]*g_decay[row,h]; d_dt_bias[h] = sum_row d_aproj[row,h].
        // Neither is ever a LoRA target - Frozen under a LoRA build, same as
        // any other non-targeted weight - so skip these reductions entirely
        // when frozen (no grad buffer to write into).
        let mul_tmp = g.storage((n * nvh) as u64);
        s.push(g.step(ids.mul, &[&d_g_decay, &la.g_decay, &mul_tmp], &[n * nvh], n * nvh));
        if let Some(ga) = gw.a_log {
            s.push(g.step(ids.bias_grad, &[&mul_tmp, ga], &[n, nvh], nvh));
        }
        if let Some(gdt) = gw.dt_bias {
            s.push(g.step(ids.bias_grad, &[&d_aproj, gdt], &[n, nvh], nvh));
        }
        g.submit(&[], &s);
    }

    // ---- qkv split backward and conv1d + SiLU backward ----
    // A continued forward convolved `[history | this round]` with pad 0, so the input gradient has `conv_ctx`
    // extra leading rows: the history's gradient.
    let ctx = la.conv_ctx;
    let (d_mixed_qkv, d_hist) = match conv_fused_bwd(g, ids, shape, w, gw, la, &d_query, &d_key, &d_value, n) {
        Some(grads) => grads,
        None => {
            // The channel-major copies the generic convolution backward reads: kept by the forward, or rebuilt
            // from the token-major ones when the fused forward ran and this backward cannot be fused (a
            // convolution weight that is trained, or a declined launch).
            let rebuilt;
            let (ncl_in, ncl_out) = match &la.conv {
                ConvActs::ChannelMajor { ncl_in, ncl_out } => (ncl_in, ncl_out),
                ConvActs::TokenMajor { x, pre, hist_in } => {
                    rebuilt = channel_major_conv(g, ids, shape, x, pre, hist_in.as_ref(), ctx, n);
                    (&rebuilt.0, &rebuilt.1)
                }
            };
            // ---- qkv split backward (concat2 x2: the 3-way split's adjoint) ----
            let d_qk = g.storage((n * 2 * key_dim) as u64);
            let d_mixed_act = g.storage((n * conv_dim) as u64);
            g.submit(
                &[],
                &[
                    g.step(ids.concat2, &[&d_query, &d_key, &d_qk], &[n, key_dim, key_dim, 1, 1], n * 2 * key_dim),
                    g.step(ids.concat2, &[&d_qk, &d_value, &d_mixed_act], &[n, 2 * key_dim, value_dim, 1, 1], n * conv_dim),
                ],
            );

            // ---- conv1d + SiLU backward ----
            let ext_rows = ctx + t;
            let d_ncl_act = g.storage((n * conv_dim) as u64);
            let d_ncl_out = g.storage((n * conv_dim) as u64);
            // `ctx == 0` convolves `b` sequences of `t` rows (`n = b * t` rows in all);
            // a continued round is a single sequence of `ext_rows` (`n == t` there).
            let d_ncl_in = g.storage((n.max(ext_rows) * conv_dim) as u64);
            let d_mixed_qkv = g.storage((n * conv_dim) as u64);
            let conv_shape = if ctx == 0 {
                Conv1d { n: b, cin: conv_dim, l: t, cout: conv_dim, k: kw, stride: 1, pad: kw - 1, dilation: 1, groups: conv_dim, lo: t }
            } else {
                Conv1d { n: 1, cin: conv_dim, l: ext_rows, cout: conv_dim, k: kw, stride: 1, pad: 0, dilation: 1, groups: conv_dim, lo: t }
            };
            let mut d_hist = None;
            {
                let mut s = vec![
                    g.step(ids.nlc_nchw, &[&d_mixed_act, &d_ncl_act], &[n * conv_dim, conv_dim, t], n * conv_dim),
                    g.step(ids.silu_bwd, &[ncl_out, &d_ncl_act, &d_ncl_out], &[n * conv_dim], n * conv_dim),
                ];
                s.extend(conv1d_bwd(g, &ids.conv, &conv_shape, &d_ncl_out, ncl_in, w.conv1d_weight, Some(&d_ncl_in), gw.conv1d_weight));
                if ctx == 0 {
                    s.push(g.step(ids.nchw_nlc, &[&d_ncl_in, &d_mixed_qkv], &[n * conv_dim, conv_dim, t], n * conv_dim));
                } else {
                    let d_ext_tok = g.storage((ext_rows * conv_dim) as u64);
                    let hist = g.storage((ctx * conv_dim) as u64);
                    s.push(g.step(ids.nchw_nlc, &[&d_ncl_in, &d_ext_tok], &[ext_rows * conv_dim, conv_dim, ext_rows], ext_rows * conv_dim));
                    s.push(g.step(ids.concat_split, &[&d_ext_tok, &hist], &[1, ext_rows * conv_dim, ctx * conv_dim, 0, 1, 1], ctx * conv_dim));
                    s.push(g.step(ids.concat_split, &[&d_ext_tok, &d_mixed_qkv], &[1, ext_rows * conv_dim, t * conv_dim, ctx * conv_dim, 1, 1], t * conv_dim));
                    d_hist = Some(hist);
                }
                g.submit(&[], &s);
            }

            (d_mixed_qkv, d_hist)
        }
    };

    let carry = d_hist.map(|d_hist| GdnStreamGrad { d_state: d_initial_state, d_hist });
    ((d_mixed_qkv, d_bproj, d_aproj, d_z), carry)
}
