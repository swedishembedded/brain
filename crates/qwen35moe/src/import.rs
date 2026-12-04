// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! GGUF import for Qwen3.5-35B-A3B.
//!
//! We fetch this model as **GGUF** (`bartowski/Qwen_Qwen3.5-35B-A3B-GGUF`),
//! not HF safetensors - at the download throughput available when this was
//! built (a few MB/s regardless of connection count), fetching the
//! ~72 GB bf16 safetensors checkpoint just to re-quantize it ourselves would
//! cost hours more than fetching an already-quantized GGUF directly. That
//! means the import source is **llama.cpp's own tensor-naming convention**,
//! not the HF `modeling_qwen3_5_moe.py` names `crates/qwen35moe/src/config.rs`'s
//! doc comments otherwise reference - and llama.cpp maps Gated DeltaNet onto
//! its generic Mamba/SSM tensor-naming scheme, which differs substantially
//! from HF's `linear_attn.in_proj_*` names.
//!
//! **This mapping was derived empirically** - checkpoint headers are free
//! architecture docs - by range-reading
//! the GGUF header (magic + KV metadata + tensor info list, all present near
//! the start of the file, long before the bulk tensor data) directly off the
//! partially-downloaded `Qwen3.5-35B-A3B-Q4_K_M.gguf`, decoding it by hand
//! against the GGUF spec, and cross-checking every mapped tensor's SHAPE
//! against the corresponding HF tensor's shape from the real
//! `model.safetensors.index.json` from the released checkpoint (resolved
//! under the model store root) - not just its name.
//! Every mapping
//! below has a shape-equality proof in this file's own doc comments; nothing
//! here is guessed.
//!
//! ## The real file's header (`general.architecture = "qwen35moe"`)
//!
//! - `qwen35moe.block_count = 41` - **NOT 40.** llama.cpp folds the MTP
//!   ("next-token prediction", HF's `mtp.*`) layer into the SAME `blk.N`
//!   index space, as block **40** (confirmed: `blk.40` is the only block
//!   carrying `blk.N.nextn.*` tensors, and it also carries its own
//!   `attn_q`/`attn_k`/... - matching HF's `mtp.layers.0.self_attn.*`, a
//!   single full-attention layer). MTP is out of scope for this port (same
//!   deferral GLM's `check_glm_mtp` treats as separate follow-on work), so
//!   `n_layers` here is `block_count - 1 = 40` and every `blk.40.*` tensor is
//!   dropped at import - **loudly counted, not silently ignored** (see
//!   `import_gguf's coverage check). Not every conversion carries that block: the
//!   unsloth `Qwen3.6-35B-A3B` GGUFs have `block_count = 40` and no `nextn.*`
//!   tensor, so [`config_from_gguf`] subtracts the MTP block only when the file has one.
//! - 11 blocks carry `attn_q`/`attn_k`/`attn_v`/`attn_output`/`attn_q_norm`/
//!   `attn_k_norm` (full attention) = the 10 real full-attention decoder
//!   layers (`full_attention_interval=4` over 40 layers) **plus block 40's
//!   MTP attention**. 30 blocks carry `ssm_*` (Gated DeltaNet) = the
//!   remaining 30 real decoder layers. 41 blocks carry `ffn_*` (MoE) - every
//!   block, both mixer kinds, matching HF (`Qwen3_5MoeDecoderLayer.mlp` is
//!   unconditional).
//!
//! ## Verified tensor name + shape mapping (GGUF dims are `ne[0]`-fastest,
//! i.e. torch-shape-reversed; "torch" below is the already-reversed shape,
//! directly comparable to the HF checkpoint's `index.json`)
//!
//! Full-attention leaves (`blk.N.*`, present only where HF's `layer_types[N]
//! == "full_attention"`):
//!
//! | GGUF name | GGUF dims | torch shape | HF name (shape) |
//! |---|---|---|---|
//! | `attn_q.weight` | `[2048,8192]` | `[8192,2048]` | `self_attn.q_proj.weight` (`[n_heads*head_dim*2, hidden]` = `[16*256*2,2048]` = `[8192,2048]` - doubled for the value+gate split) |
//! | `attn_k.weight` | `[2048,512]` | `[512,2048]` | `self_attn.k_proj.weight` (`[n_kv*head_dim,hidden]`=`[2*256,2048]`) |
//! | `attn_v.weight` | `[2048,512]` | `[512,2048]` | `self_attn.v_proj.weight` (same shape as k) |
//! | `attn_q_norm.weight` | `[256]` | `[256]` | `self_attn.q_norm.weight` (`head_dim`) |
//! | `attn_k_norm.weight` | `[256]` | `[256]` | `self_attn.k_norm.weight` |
//! | `attn_output.weight` | `[4096,2048]` | `[2048,4096]` | `self_attn.o_proj.weight` (`[hidden,n_heads*head_dim]`) |
//!
//! Linear-attention (Gated DeltaNet) leaves (`blk.N.*`, present only where
//! HF's `layer_types[N] == "linear_attention"`) - **llama.cpp's generic
//! SSM/Mamba naming, mapped to HF's `Qwen3_5MoeGatedDeltaNet` field-for-field
//! by matching shapes, since the names don't correspond lexically**:
//!
//! | GGUF name | GGUF dims | torch shape | HF name (shape) |
//! |---|---|---|---|
//! | `attn_qkv.weight` | `[2048,8192]` | `[8192,2048]` | `linear_attn.in_proj_qkv.weight` (`[2*key_dim+value_dim,hidden]` = `[2*2048+4096,2048]`=`[8192,2048]`) |
//! | `attn_gate.weight` | `[2048,4096]` | `[4096,2048]` | `linear_attn.in_proj_z.weight` (`[value_dim,hidden]`=`[4096,2048]`) - "gate" because this feeds the gated-RMSNorm's `z` input, not a router gate |
//! | `ssm_alpha.weight` | `[2048,32]` | `[32,2048]` | `linear_attn.in_proj_a.weight` (`[num_v_heads,hidden]`=`[32,2048]`) - HF's math literally computes the decay from `a` |
//! | `ssm_beta.weight` | `[2048,32]` | `[32,2048]` | `linear_attn.in_proj_b.weight` (same shape) - HF computes `beta=sigmoid(b)` |
//! | `ssm_conv1d.weight` | `[4,8192]` | `[8192,4]` | `linear_attn.conv1d.weight` (`[conv_dim,kernel]`=`[8192,4]` - HF's own `nn.Conv1d` weight is `[conv_dim,1,4]`, squeezed; the reference code itself calls `.squeeze(1)` before use) |
//! | `ssm_a` | `[32]` | `[32]` | `linear_attn.A_log` (`[num_v_heads]`) - **values transformed**, `A_log = ln(-ssm_a)`: llama.cpp stores `-exp(A_log)`, see `gguf::import::ElemOp::LnNeg` |
//! | `ssm_dt.bias` | `[32]` | `[32]` | `linear_attn.dt_bias` (`[num_v_heads]`) |
//! | `ssm_norm.weight` | `[128]` | `[128]` | `linear_attn.norm.weight` (`[head_v_dim]`, the gated-RMSNorm weight) |
//! | `ssm_out.weight` | `[4096,2048]` | `[2048,4096]` | `linear_attn.out_proj.weight` (`[hidden,value_dim]`) |
//!
//! MoE leaves (`blk.N.*`, every block):
//!
//! | GGUF name | GGUF dims | torch shape | HF name (shape) |
//! |---|---|---|---|
//! | `ffn_gate_inp.weight` | `[2048,256]` | `[256,2048]` | `mlp.router.weight` (`[n_experts,hidden]`) |
//! | `ffn_gate_inp_shexp.weight` | `[2048]` | `[2048]` | `mlp.shared_expert_gate.weight` (HF `[1,hidden]`, squeezed by llama.cpp - same element count, reshaped on import) |
//! | `ffn_gate_shexp.weight` | `[2048,512]` | `[512,2048]` | `mlp.shared_expert.gate_proj.weight` (`[shared_ff,hidden]`) |
//! | `ffn_up_shexp.weight` | `[2048,512]` | `[512,2048]` | `mlp.shared_expert.up_proj.weight` |
//! | `ffn_down_shexp.weight` | `[512,2048]` | `[2048,512]` | `mlp.shared_expert.down_proj.weight` (`[hidden,shared_ff]`) |
//! | `ffn_gate_exps.weight` | `[2048,512,256]` | `[256,512,2048]` | **fan-out**: HF's `mlp.experts.gate_up_proj` is ONE fused `[256,1024,2048]` tensor (gate+up concatenated on dim 1); llama.cpp's GGUF conversion **already split it** into separate `[256,512,2048]` gate/up tensors - this import does NOT need to split a fused gate+up itself, only slice per expert (dim 0, contiguous - `dequantize`'s row-major output means expert `e`'s slice is `data[e*512*2048 .. (e+1)*512*2048]`) |
//! | `ffn_up_exps.weight` | `[2048,512,256]` | `[256,512,2048]` | (as above, the up half) |
//! | `ffn_down_exps.weight` | `[512,2048,256]` | `[256,2048,512]` | `mlp.experts.down_proj` (`[n_experts,hidden,moe_ff]`, NOT fused with anything - one contiguous per-expert slice of `hidden*moe_ff`) |
//!
//! Top level: `token_embd.weight` (`[248320,2048]`) → `tok.weight`;
//! `output.weight` (`[248320,2048]`) → `lm_head.weight` (untied,
//! `tie_word_embeddings: false`); `output_norm.weight` (`[2048]`) → `norm.weight`.
//!
//! Vision (`v.*`/`mm.*` - not yet enumerated from this GGUF's header; deferred
//! along with the rest of vision splice wiring) and `blk.40.nextn.*` (MTP) are
//! dropped.

use std::collections::HashMap;

use checkpoint::gguf::MmapGguf;
use checkpoint::st::ModelCard;
use gguf::import::{self, Mapped};
use gguf::ArchKv;

use crate::config::{layer_types, LayerType, Qwen35Config};

/// llama.cpp's `general.architecture` value for this model family.
pub const GGUF_ARCHITECTURE: &str = "qwen35moe";

/// Derive [`Qwen35Config`] from a GGUF file's KV metadata, cross-checked
/// against the real tensor shapes of the first Gated-DeltaNet block found
/// (the `qwen35moe.ssm.*` KV keys reuse generic Mamba/SSM field names whose
/// exact semantic mapping onto `linear_num_key_heads`/`linear_num_value_heads`/
/// `linear_key_head_dim`/`linear_value_head_dim` is a plausible-but-unproven
/// reading of llama.cpp's SSM KV schema - the TENSOR SHAPES are ground truth
/// and this function derives the head-shape fields from them directly rather
/// than trusting the KV key names, verifying empirically.
/// `qwen35moe.ssm.group_count` is used only as an
/// assertion cross-check (it must equal the derived `linear_num_key_heads`),
/// not as the primary source.
pub fn config_from_gguf(mg: &MmapGguf) -> Result<Qwen35Config, String> {
    let kv = ArchKv::expect_architecture(mg, GGUF_ARCHITECTURE)?;

    let block_count = kv.req_u32("block_count")?;
    // llama.cpp folds an MTP layer into the same blk.N index space as the last
    // block (see this file's module doc), but only some conversions carry it:
    // the bartowski Qwen3.5-35B-A3B file has `block_count = 41` with the MTP
    // block at index 40, the unsloth Qwen3.6-35B-A3B file `block_count = 40`
    // and no MTP block at all. The tensors say which - an MTP block is the one
    // that owns `nextn.*` leaves - so a file without one keeps all
    // `block_count` layers. (Reading the second as "depth + 1" silently dropped
    // the real last layer.)
    let last = block_count.checked_sub(1).ok_or("qwen35: block_count must be >= 1")?;
    let nextn_prefix = format!("blk.{last}.nextn.");
    let carries_mtp = mg.names().iter().any(|n| n.starts_with(&nextn_prefix));
    let n_layers = if carries_mtp { last } else { block_count };
    if n_layers == 0 {
        return Err("qwen35: no decoder layer left once the MTP block is excluded".into());
    }

    let d_model = kv.req_u32("embedding_length")?;
    let n_heads = kv.req_u32("attention.head_count")?;
    let n_kv_heads = kv.req_u32("attention.head_count_kv")?;
    let head_dim = kv.req_u32("attention.key_length")?;
    let head_dim_v = kv.u32_or("attention.value_length", head_dim);
    if head_dim_v != head_dim {
        return Err(format!("qwen35: attention key_length {head_dim} != value_length {head_dim_v} (unsupported asymmetric head_dim)"));
    }
    let rope_theta = kv.f32_or("rope.freq_base", 10_000_000.0);
    let rotary_dim = kv.req_u32("rope.dimension_count")?;
    let partial_rotary_factor = rotary_dim as f32 / head_dim as f32;
    let full_attention_interval = kv.u32_or("full_attention_interval", 4);

    let n_experts = kv.req_u32("expert_count")?;
    let top_k = kv.req_u32("expert_used_count")?;
    let moe_intermediate_size = kv.req_u32("expert_feed_forward_length")?;
    let shared_expert_intermediate_size = kv.req_u32("expert_shared_feed_forward_length")?;
    let linear_conv_kernel_dim = kv.req_u32("ssm.conv_kernel")?;

    // Derive linear-attention head shapes from the FIRST Gated-DeltaNet
    // block's real tensor shapes, per this function's own doc comment.
    let types = layer_types(n_layers, full_attention_interval);
    let first_linear = types.iter().position(|t| *t == LayerType::Linear).ok_or("qwen35: no linear-attention layer found")?;
    let qkv_shape = mg
        .shape(&format!("blk.{first_linear}.attn_qkv.weight"))
        .ok_or_else(|| format!("qwen35: missing blk.{first_linear}.attn_qkv.weight"))?;
    let gate_shape = mg
        .shape(&format!("blk.{first_linear}.attn_gate.weight"))
        .ok_or_else(|| format!("qwen35: missing blk.{first_linear}.attn_gate.weight"))?;
    let norm_shape = mg
        .shape(&format!("blk.{first_linear}.ssm_norm.weight"))
        .ok_or_else(|| format!("qwen35: missing blk.{first_linear}.ssm_norm.weight"))?;
    // torch shapes: attn_qkv [2*key_dim+value_dim, hidden]; attn_gate
    // [value_dim, hidden]; ssm_norm [head_v_dim].
    let value_dim = *gate_shape.first().ok_or("qwen35: attn_gate.weight has no leading dim")?;
    let head_v_dim = *norm_shape.first().ok_or("qwen35: ssm_norm.weight has no leading dim")?;
    let qkv_width = *qkv_shape.first().ok_or("qwen35: attn_qkv.weight has no leading dim")?;
    let key_dim = (qkv_width - value_dim) / 2;
    let linear_num_value_heads = (value_dim / head_v_dim) as u32;
    let linear_value_head_dim = head_v_dim as u32;
    // key_head_dim: cross-check against ssm.state_size if present, else
    // assume it equals the value head dim (true for every released Qwen3.5
    // config so far) and derive num_key_heads from key_dim.
    let linear_key_head_dim = kv.u32_or("ssm.state_size", linear_value_head_dim);
    let linear_num_key_heads = (key_dim as u32) / linear_key_head_dim;
    if let Some(group_count) = kv.u32("ssm.group_count") {
        if group_count != linear_num_key_heads {
            return Err(format!(
                "qwen35: ssm.group_count={group_count} disagrees with tensor-shape-derived linear_num_key_heads={linear_num_key_heads}"
            ));
        }
    }

    Ok(Qwen35Config {
        vocab: mg.shape("token_embd.weight").and_then(|s| s.first().copied()).ok_or("qwen35: missing token_embd.weight")? as u32,
        block_size: 4096,
        n_layers,
        d_model,
        rms_eps: kv.f32_or("attention.layer_norm_rms_epsilon", 1e-6),
        max_position_embeddings: kv.u32_or("context_length", 262144),
        tie_embeddings: !mg.names().iter().any(|n| n == "output.weight"),

        n_heads,
        n_kv_heads,
        head_dim,
        attn_bias: false,
        rope_theta,
        partial_rotary_factor,
        mrope_section: [11, 11, 10],

        full_attention_interval,
        linear_num_key_heads,
        linear_num_value_heads,
        linear_key_head_dim,
        linear_value_head_dim,
        linear_conv_kernel_dim,

        n_experts,
        top_k,
        moe_intermediate_size,
        shared_expert_intermediate_size,

        lora: None,
    })
}

/// Not imported, by reason - [`Mapped::Dropped`]'s payload, counted and
/// printed by the shared driver so a drop is always on the record.
const DROP_MTP: &str = "MTP / out-of-range block (blk.N for N >= n_layers)";
const DROP_OTHER: &str = "vision (v.*/mm.*) or an unrecognized leaf";

/// Classify one GGUF tensor name into the shared [`Mapped`] disposition.
/// `n_layers` is the real decoder depth - MTP's block, at index `n_layers`, is
/// always dropped, and a caller doing a truncated load passes its own smaller
/// depth to drop every block past the cut the same way.
pub(crate) fn classify(name: &str, cfg: &Qwen35Config) -> Mapped {
    let (n_layers, n_experts) = (cfg.n_layers, cfg.n_experts);
    // The `blk.N.leaf` / `token_embd` / `output` / `output_norm` structure is
    // llama.cpp's, shared by every architecture it converts, so the splitting
    // is `gguf::import`'s and only the leaf decision below is qwen35moe's.
    let (l, leaf) = match import::split_name(name, n_layers) {
        import::Leaf::TokenEmbd => return Mapped::Simple("tok.weight".to_string()),
        import::Leaf::Output => return Mapped::Simple("lm_head.weight".to_string()),
        import::Leaf::OutputNorm => return Mapped::Simple("norm.weight".to_string()),
        import::Leaf::PastDepth { .. } => return Mapped::Dropped(DROP_MTP),
        import::Leaf::Other => return Mapped::Dropped(DROP_OTHER),
        import::Leaf::Block { layer, leaf } => (layer, leaf),
    };
    let p = |s: &str| format!("blocks.{l}.{s}");
    let gdn = |into: String| match gguf::GdnLeaf::of(&into) {
        Some(leaf) => Mapped::Transformed { into, op: gguf::import::ElemOp::GdnVHeads { leaf, order: cfg.gdn_head_order() } },
        None => unreachable!("classify names a GDN leaf gdn_order does not know: {into}"),
    };
    // The leaf VOCABULARY (which spellings exist and what they structurally
    // mean) is `gguf::leaf`'s, shared with `qwen3`; only the brain-parameter
    // suffix below is qwen35moe-specific.
    let Some(role) = gguf::leaf::role(leaf) else {
        return Mapped::Dropped(DROP_OTHER);
    };
    use gguf::leaf::Role;
    match role {
        Role::AttnNorm => Mapped::Simple(p("ln1.weight")),
        Role::FfnNorm => Mapped::Simple(p("ln2.weight")),
        // Full attention.
        Role::AttnQ => Mapped::Simple(p("self_attn.q_proj.weight")),
        Role::AttnK => Mapped::Simple(p("self_attn.k_proj.weight")),
        Role::AttnV => Mapped::Simple(p("self_attn.v_proj.weight")),
        Role::AttnQNorm => Mapped::Simple(p("self_attn.q_norm.weight")),
        Role::AttnKNorm => Mapped::Simple(p("self_attn.k_norm.weight")),
        Role::AttnOutput => Mapped::Simple(p("self_attn.o_proj.weight")),
        // Gated DeltaNet (linear attention). Eight of these leaves are indexed
        // by VALUE head, which llama.cpp stores group-major; the model wants
        // sub-major (see `gguf::gdn_order`). `ssm_a` additionally holds
        // `-exp(A_log)`, which `GdnLeaf::ALog`'s fix undoes too - a plain
        // `ElemOp::LnNeg` here was the original defect's other half.
        Role::AttnQkv => gdn(p("linear_attn.in_proj_qkv.weight")),
        Role::AttnGate => gdn(p("linear_attn.in_proj_z.weight")),
        Role::SsmAlpha => gdn(p("linear_attn.in_proj_a.weight")),
        Role::SsmBeta => gdn(p("linear_attn.in_proj_b.weight")),
        Role::SsmConv1d => gdn(p("linear_attn.conv1d.weight")),
        Role::SsmA => gdn(p("linear_attn.A_log")),
        Role::SsmDtBias => gdn(p("linear_attn.dt_bias")),
        Role::SsmNorm => Mapped::Simple(p("linear_attn.norm.weight")),
        Role::SsmOut => gdn(p("linear_attn.out_proj.weight")),
        // MoE.
        Role::FfnGateInp => Mapped::Simple(p("mlp.router.weight")),
        Role::FfnGateInpShexp => Mapped::Simple(p("mlp.shared_expert_gate.weight")),
        Role::FfnGateShexp => Mapped::Simple(p("mlp.shared_expert.gate.weight")),
        Role::FfnUpShexp => Mapped::Simple(p("mlp.shared_expert.up.weight")),
        Role::FfnDownShexp => Mapped::Simple(p("mlp.shared_expert.down.weight")),
        Role::FfnGateExps => Mapped::expert_stack(l, "gate", n_experts as usize),
        Role::FfnUpExps => Mapped::expert_stack(l, "up", n_experts as usize),
        Role::FfnDownExps => Mapped::expert_stack(l, "down", n_experts as usize),
        _ => Mapped::Dropped(DROP_OTHER),
    }
}

/// Import a GGUF checkpoint into brain's native format.
///
/// The streaming loop, the per-expert fan-out and the two-way coverage check
/// all live in `gguf::import` - shared with every other GGUF-sourced model.
/// What is qwen35moe-specific, and stays here, is the pair of decisions the
/// driver takes as arguments: [`config_from_gguf`]'s manifest and
/// [`classify`]'s name map.
pub fn import_gguf(gguf_path: &str, out_path: &str, id_override: Option<&str>) -> Result<(), String> {
    let mg = MmapGguf::open(gguf_path)?;
    import_mmap(&mg, out_path, id_override)
}

/// [`import_gguf`] over an ALREADY-OPEN checkpoint. The generic
/// architecture-dispatch registry (`brain import-gguf`) opens the file and
/// reads `general.architecture` before it can know which importer to call, so
/// it hands the open handle straight through rather than mmapping twice.
pub fn import_mmap(mg: &MmapGguf, out_path: &str, id_override: Option<&str>) -> Result<(), String> {
    let cfg = config_from_gguf(mg)?;
    let params = cfg.param_list();

    // "qwen35moe": must NOT collide with the dense sibling's own "qwen35"
    // family (`crates/qwen35`) - `model_dir.rs`'s `resident_for` dispatches
    // on this exact family string.
    let mut card = ModelCard::new(id_override.unwrap_or("qwen35moe"), "qwen35moe");
    card.context_length = Some(cfg.max_position_embeddings as u64);
    card.param_count = Some(params.iter().map(|(_, n)| *n as u64).sum());

    import::to_st(
        mg,
        &params,
        &|n| Ok(classify(n, &cfg)),
        out_path,
        &cfg.to_json(),
        Some(&card),
        "qwen35moe",
    )?;
    Ok(())
}

/// A **truncated, in-memory** GGUF import: real weights for layers
/// `[0, cfg.n_layers)` only, collected straight into a `HashMap` instead of
/// written to an intermediate safetensors file.
///
/// Why this exists: `import_gguf`'s own safetensors output is a
/// full fp32 re-encoding of the checkpoint - at the real 35B-A3B shape that
/// is ~140 GB on disk, which does not fit alongside the already-downloaded
/// ~60 GB of GGUF source files in this box's available disk. Loading directly
/// into a `HashMap<String, Vec<f32>>` for a **truncated** layer count instead
/// needs only that truncated slice's own resident size (no disk intermediate
/// at all, and no cost paid for the layers beyond the cut - `classify`'s own
/// `l >= n_layers` rule, reused UNCHANGED here with the caller's (possibly
/// truncated) `cfg.n_layers` standing in for the real depth, drops every
/// higher-numbered block's tensor name before `mg.tensor()` is ever called on
/// it, so the expensive per-tensor GGUF dequantization is only ever paid for
/// the layers actually kept).
///
/// `cfg` must already carry the REAL checkpoint's non-layer-count shape
/// fields (typically `config_from_gguf(&mg)` with `n_layers` overridden down) -
/// this function does not re-derive them, only classifies and copies.
/// Fails loudly on any coverage gap in `cfg.param_list()`, same contract as
/// [`import_gguf`].
pub fn import_gguf_truncated_to_map(mg: &checkpoint::gguf::MmapGguf, cfg: &Qwen35Config) -> Result<HashMap<String, Vec<f32>>, String> {
    // Same classifier, same coverage contract, different sink: layer-scoped
    // tensors past the cut are dropped by `classify`'s own `l >= n_layers`
    // rule before the driver ever asks for their bytes, while the top-level
    // tensors (`tok`/`lm_head`/`norm`) are wanted regardless of truncation.
    import::to_map(mg, &cfg.param_list(), &|n| Ok(classify(n, cfg)), "qwen35 truncated")
}

/// Test fixtures for this importer, shared across crates.
///
/// `pub` (not `#[cfg(test)]`) so `brain-cli`'s GGUF-import-registry tests can
/// drive a REAL conversion through the generic architecture dispatch without
/// a second, drifting copy of this checkpoint builder. Not part of the model's
/// runtime surface.
#[doc(hidden)]
pub mod testing {
    use super::*;
    use checkpoint::gguf::GgufValue;
    use checkpoint::gguf_write::{write, TensorOut};

    fn kv(key: &str, v: GgufValue) -> (String, GgufValue) {
        (key.to_string(), v)
    }

    /// Write a minimal synthetic GGUF exercising every tensor kind
    /// `classify` handles, at a tiny shape (2 layers: one linear-attention,
    /// one full-attention, `full_attention_interval=2` so layer 1 is Full;
    /// `n_experts=3`), plus a dropped MTP block at index 2 and a dropped
    /// unrecognized leaf, to prove the coverage check actually distinguishes
    /// "dropped on purpose" from "silently lost".
    pub fn write_synthetic_gguf(path: &str) {
        write_synthetic(path, true);
    }

    /// [`write_synthetic_gguf`] as a checkpoint that does NOT carry the MTP
    /// block - what the unsloth Qwen3.6 GGUFs are: `block_count` is the real
    /// decoder depth, not depth + 1.
    pub fn write_synthetic_gguf_without_mtp(path: &str) {
        write_synthetic(path, false);
    }

    fn write_synthetic(path: &str, with_mtp: bool) {
        let d = 4u64; // hidden
        let n_heads = 2u64;
        let head_dim = 4u64; // -> q_proj width doubled = 16
        let n_kv = 1u64;
        let lin_kh = 2u64; // with lin_vh = 4: group 2, so the value-head reorder is not the identity
        let lin_kd = 3u64; // key_head_dim
        let lin_vh = 4u64;
        let lin_vd = 3u64; // value_head_dim (kept distinct from lin_kd)
        let key_dim = lin_kh * lin_kd; // 6
        let value_dim = lin_vh * lin_vd; // 12
        let conv_k = 2u64;
        let n_experts = 3u64;
        let moe_ff = 2u64;
        let shared_ff = 2u64;
        let vocab = 10u64;

        let f32t = |shape: Vec<u64>, name: &str| {
            let numel: u64 = shape.iter().product();
            let shape_us: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            TensorOut { name: name.to_string(), shape: shape_us, ty: 0, data: (0..numel).flat_map(|i| ((i + 1) as f32 * 0.1).to_le_bytes()).collect() }
        };
        // `ssm_a` holds `-exp(A_log)` in a llama.cpp GGUF, so every element is
        // strictly negative - the fixture has to be realistic about that to
        // exercise `gguf::import::ElemOp::LnNeg` (and would be refused by it
        // otherwise).
        let neg_exp_t = |shape: Vec<u64>, name: &str| {
            let numel: u64 = shape.iter().product();
            let shape_us: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            TensorOut { name: name.to_string(), shape: shape_us, ty: 0, data: (0..numel).flat_map(|i| (-((i + 1) as f32 * 0.1)).to_le_bytes()).collect() }
        };

        let mut tensors = vec![
            f32t(vec![vocab, d], "token_embd.weight"),
            f32t(vec![vocab, d], "output.weight"),
            f32t(vec![d], "output_norm.weight"),
        ];

        // Layer 0: linear attention (Gated DeltaNet).
        tensors.push(f32t(vec![d], "blk.0.attn_norm.weight"));
        tensors.push(f32t(vec![d], "blk.0.post_attention_norm.weight"));
        tensors.push(f32t(vec![2 * key_dim + value_dim, d], "blk.0.attn_qkv.weight"));
        tensors.push(f32t(vec![value_dim, d], "blk.0.attn_gate.weight"));
        tensors.push(f32t(vec![lin_vh, d], "blk.0.ssm_alpha.weight"));
        tensors.push(f32t(vec![lin_vh, d], "blk.0.ssm_beta.weight"));
        tensors.push(f32t(vec![2 * key_dim + value_dim, conv_k], "blk.0.ssm_conv1d.weight"));
        tensors.push(neg_exp_t(vec![lin_vh], "blk.0.ssm_a"));
        tensors.push(f32t(vec![lin_vh], "blk.0.ssm_dt.bias"));
        tensors.push(f32t(vec![lin_vd], "blk.0.ssm_norm.weight"));
        tensors.push(f32t(vec![d, value_dim], "blk.0.ssm_out.weight"));

        // Layer 1: full attention.
        tensors.push(f32t(vec![d], "blk.1.attn_norm.weight"));
        tensors.push(f32t(vec![d], "blk.1.post_attention_norm.weight"));
        tensors.push(f32t(vec![n_heads * head_dim * 2, d], "blk.1.attn_q.weight"));
        tensors.push(f32t(vec![n_kv * head_dim, d], "blk.1.attn_k.weight"));
        tensors.push(f32t(vec![n_kv * head_dim, d], "blk.1.attn_v.weight"));
        tensors.push(f32t(vec![head_dim], "blk.1.attn_q_norm.weight"));
        tensors.push(f32t(vec![head_dim], "blk.1.attn_k_norm.weight"));
        tensors.push(f32t(vec![d, n_heads * head_dim], "blk.1.attn_output.weight"));

        // MoE (every real layer).
        for l in 0..2u64 {
            tensors.push(f32t(vec![n_experts, d], format!("blk.{l}.ffn_gate_inp.weight").leak()));
            tensors.push(f32t(vec![d], format!("blk.{l}.ffn_gate_inp_shexp.weight").leak()));
            tensors.push(f32t(vec![shared_ff, d], format!("blk.{l}.ffn_gate_shexp.weight").leak()));
            tensors.push(f32t(vec![shared_ff, d], format!("blk.{l}.ffn_up_shexp.weight").leak()));
            tensors.push(f32t(vec![d, shared_ff], format!("blk.{l}.ffn_down_shexp.weight").leak()));
            tensors.push(f32t(vec![n_experts, moe_ff, d], format!("blk.{l}.ffn_gate_exps.weight").leak()));
            tensors.push(f32t(vec![n_experts, moe_ff, d], format!("blk.{l}.ffn_up_exps.weight").leak()));
            tensors.push(f32t(vec![n_experts, d, moe_ff], format!("blk.{l}.ffn_down_exps.weight").leak()));
        }

        // MTP: block index == n_layers (2), must be dropped, not miscounted
        // as a third real layer.
        if with_mtp {
            tensors.push(f32t(vec![d], "blk.2.attn_norm.weight"));
            tensors.push(f32t(vec![d], "blk.2.nextn.enorm.weight"));
        }

        let kvs = vec![
            kv("general.architecture", GgufValue::String(GGUF_ARCHITECTURE.to_string())),
            kv("qwen35moe.block_count", GgufValue::U32(if with_mtp { 3 } else { 2 })), // 2 real layers (+ 1 MTP)
            kv("qwen35moe.embedding_length", GgufValue::U32(d as u32)),
            kv("qwen35moe.attention.head_count", GgufValue::U32(n_heads as u32)),
            kv("qwen35moe.attention.head_count_kv", GgufValue::U32(n_kv as u32)),
            kv("qwen35moe.attention.key_length", GgufValue::U32(head_dim as u32)),
            kv("qwen35moe.attention.value_length", GgufValue::U32(head_dim as u32)),
            kv("qwen35moe.attention.layer_norm_rms_epsilon", GgufValue::F32(1e-6)),
            kv("qwen35moe.rope.freq_base", GgufValue::F32(1_000_000.0)),
            kv("qwen35moe.rope.dimension_count", GgufValue::U32((head_dim / 2) as u32)),
            kv("qwen35moe.full_attention_interval", GgufValue::U32(2)),
            kv("qwen35moe.context_length", GgufValue::U32(4096)),
            kv("qwen35moe.expert_count", GgufValue::U32(n_experts as u32)),
            kv("qwen35moe.expert_used_count", GgufValue::U32(2)),
            kv("qwen35moe.expert_feed_forward_length", GgufValue::U32(moe_ff as u32)),
            kv("qwen35moe.expert_shared_feed_forward_length", GgufValue::U32(shared_ff as u32)),
            kv("qwen35moe.ssm.conv_kernel", GgufValue::U32(conv_k as u32)),
            kv("qwen35moe.ssm.group_count", GgufValue::U32(lin_kh as u32)),
        ];

        write(path, &kvs, &tensors, 32).unwrap();
    }

    /// The widths of [`write_kquant_gguf`]'s checkpoint: every contraction width is one 256-element K-quant
    /// super-block, so each linear and expert tensor can be stored in any block format.
    pub const KQUANT_D_MODEL: u64 = 256;

    /// Write a two-layer synthetic GGUF (layer 0 Gated DeltaNet, layer 1 full attention, four experts, the shared
    /// expert the routed experts' shape, no MTP block) whose linears, experts, shared experts, embedding and head
    /// are stored in the block format `format_of(gguf tensor name)` names, with random values drawn from `seed`; every other
    /// tensor is fp32. What a K-quant release of the 35B looks like, at a size a test can serve.
    pub fn write_kquant_gguf(path: &str, seed: u64, format_of: &dyn Fn(&str) -> checkpoint::gguf::GgmlType) {
        use checkpoint::gguf::GgmlType;
        let d = KQUANT_D_MODEL;
        let (n_heads, head_dim, n_kv) = (4u64, 64u64, 2u64);
        let (lin_kh, lin_kd, lin_vh, lin_vd, conv_k) = (2u64, 64u64, 4u64, 64u64, 4u64);
        let (n_experts, ff, vocab) = (4u64, 256u64, 64u64);
        let (key_dim, value_dim) = (lin_kh * lin_kd, lin_vh * lin_vd);
        let mut rng = data::rng::Lcg::new(seed);
        let mut uniform = move |scale: f32, n: u64| -> Vec<f32> { (0..n).map(|_| ((rng.next_u32() % 2001) as f32 - 1000.0) * 1e-3 * scale).collect() };
        let mut tensors: Vec<TensorOut> = Vec::new();
        let mut linear = |name: String, shape: Vec<u64>, scale: f32| {
            let numel: u64 = shape.iter().product();
            let values = uniform(scale, numel);
            let ty = format_of(&name);
            let data = if ty == GgmlType::F32 { values.iter().flat_map(|v| v.to_le_bytes()).collect() } else { checkpoint::quant::quantize_par(ty.id(), &values).expect("a block format that fits the width") };
            tensors.push(TensorOut { name, shape: shape.iter().map(|&x| x as usize).collect(), ty: ty.id(), data });
        };
        linear("token_embd.weight".into(), vec![vocab, d], 0.1);
        linear("output.weight".into(), vec![vocab, d], 0.1);
        linear("output_norm.weight".into(), vec![d], 0.2);
        for l in 0..2u64 {
            linear(format!("blk.{l}.attn_norm.weight"), vec![d], 0.2);
            linear(format!("blk.{l}.post_attention_norm.weight"), vec![d], 0.2);
            if l == 0 {
                linear("blk.0.attn_qkv.weight".into(), vec![2 * key_dim + value_dim, d], 0.08);
                linear("blk.0.attn_gate.weight".into(), vec![value_dim, d], 0.08);
                linear("blk.0.ssm_alpha.weight".into(), vec![lin_vh, d], 0.08);
                linear("blk.0.ssm_beta.weight".into(), vec![lin_vh, d], 0.08);
                linear("blk.0.ssm_conv1d.weight".into(), vec![2 * key_dim + value_dim, conv_k], 0.3);
                linear("blk.0.ssm_dt.bias".into(), vec![lin_vh], 0.1);
                linear("blk.0.ssm_norm.weight".into(), vec![lin_vd], 0.2);
                linear("blk.0.ssm_out.weight".into(), vec![d, value_dim], 0.08);
            } else {
                linear("blk.1.attn_q.weight".into(), vec![n_heads * head_dim * 2, d], 0.08);
                linear("blk.1.attn_k.weight".into(), vec![n_kv * head_dim, d], 0.08);
                linear("blk.1.attn_v.weight".into(), vec![n_kv * head_dim, d], 0.08);
                linear("blk.1.attn_q_norm.weight".into(), vec![head_dim], 0.2);
                linear("blk.1.attn_k_norm.weight".into(), vec![head_dim], 0.2);
                linear("blk.1.attn_output.weight".into(), vec![d, n_heads * head_dim], 0.08);
            }
            linear(format!("blk.{l}.ffn_gate_inp.weight"), vec![n_experts, d], 0.5);
            linear(format!("blk.{l}.ffn_gate_inp_shexp.weight"), vec![d], 0.5);
            for proj in ["gate", "up"] {
                linear(format!("blk.{l}.ffn_{proj}_shexp.weight"), vec![ff, d], 0.08);
                linear(format!("blk.{l}.ffn_{proj}_exps.weight"), vec![n_experts, ff, d], 0.08);
            }
            linear(format!("blk.{l}.ffn_down_shexp.weight"), vec![d, ff], 0.08);
            linear(format!("blk.{l}.ffn_down_exps.weight"), vec![n_experts, d, ff], 0.08);
        }
        // `ssm_a` holds `-exp(A_log)`: strictly negative.
        let ssm_a: Vec<u8> = (0..lin_vh).flat_map(|i| (-(0.4 + 0.3 * i as f32)).to_le_bytes()).collect();
        tensors.push(TensorOut { name: "blk.0.ssm_a".into(), shape: vec![lin_vh as usize], ty: GgmlType::F32.id(), data: ssm_a });
        let kvs = vec![
            kv("general.architecture", GgufValue::String(GGUF_ARCHITECTURE.to_string())),
            kv("qwen35moe.block_count", GgufValue::U32(2)),
            kv("qwen35moe.embedding_length", GgufValue::U32(d as u32)),
            kv("qwen35moe.attention.head_count", GgufValue::U32(n_heads as u32)),
            kv("qwen35moe.attention.head_count_kv", GgufValue::U32(n_kv as u32)),
            kv("qwen35moe.attention.key_length", GgufValue::U32(head_dim as u32)),
            kv("qwen35moe.attention.value_length", GgufValue::U32(head_dim as u32)),
            kv("qwen35moe.attention.layer_norm_rms_epsilon", GgufValue::F32(1e-6)),
            kv("qwen35moe.rope.freq_base", GgufValue::F32(1_000_000.0)),
            kv("qwen35moe.rope.dimension_count", GgufValue::U32((head_dim / 2) as u32)),
            kv("qwen35moe.full_attention_interval", GgufValue::U32(2)),
            kv("qwen35moe.context_length", GgufValue::U32(4096)),
            kv("qwen35moe.expert_count", GgufValue::U32(n_experts as u32)),
            kv("qwen35moe.expert_used_count", GgufValue::U32(2)),
            kv("qwen35moe.expert_feed_forward_length", GgufValue::U32(ff as u32)),
            kv("qwen35moe.expert_shared_feed_forward_length", GgufValue::U32(ff as u32)),
            kv("qwen35moe.ssm.conv_kernel", GgufValue::U32(conv_k as u32)),
            kv("qwen35moe.ssm.group_count", GgufValue::U32(lin_kh as u32)),
            kv("qwen35moe.ssm.state_size", GgufValue::U32(lin_kd as u32)),
        ];
        write(path, &kvs, &tensors, 32).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::testing::write_synthetic_gguf as synthetic_gguf;

    #[test]
    fn config_from_gguf_matches_synthetic_header() {
        let path = std::env::temp_dir().join(format!("qwen35-import-test-{}.gguf", std::process::id())).to_string_lossy().into_owned();
        synthetic_gguf(&path);
        let mg = MmapGguf::open(&path).unwrap();
        let cfg = config_from_gguf(&mg).unwrap();

        assert_eq!(cfg.n_layers, 2, "block_count(3) - 1(MTP) = 2");
        assert_eq!(cfg.d_model, 4);
        assert_eq!(cfg.n_heads, 2);
        assert_eq!(cfg.n_kv_heads, 1);
        assert_eq!(cfg.head_dim, 4);
        assert_eq!(cfg.full_attention_interval, 2);
        assert_eq!(cfg.layer_types(), vec![LayerType::Linear, LayerType::Full]);
        assert_eq!(cfg.linear_num_key_heads, 2);
        assert_eq!(cfg.linear_num_value_heads, 4);
        assert_eq!(cfg.linear_key_head_dim, 3);
        assert_eq!(cfg.linear_value_head_dim, 3);
        assert_eq!(cfg.n_experts, 3);
        assert_eq!(cfg.top_k, 2);
        assert_eq!(cfg.moe_intermediate_size, 2);
        assert_eq!(cfg.shared_expert_intermediate_size, 2);
        assert!(!cfg.tie_embeddings, "output.weight is present -> untied");
        assert_eq!(cfg.vocab, 10);

        std::fs::remove_file(&path).ok();
    }


    /// `block_count` is the decoder depth PLUS the MTP block only when the file
    /// carries one. The unsloth Qwen3.6-35B-A3B GGUF has none (`block_count =
    /// 40`, 40 real layers); reading it as "depth + 1" dropped the real last
    /// layer and the model produced fluent-looking nonsense after its first
    /// token.
    #[test]
    fn a_checkpoint_without_an_mtp_block_keeps_every_layer() {
        let path = std::env::temp_dir().join(format!("qwen35-import-test-nomtp-{}.gguf", std::process::id())).to_string_lossy().into_owned();
        super::testing::write_synthetic_gguf_without_mtp(&path);
        let mg = MmapGguf::open(&path).unwrap();
        let cfg = config_from_gguf(&mg).unwrap();
        assert_eq!(cfg.n_layers, 2, "block_count(2), no blk.2.nextn.* tensors: both blocks are real layers");
        assert_eq!(cfg.layer_types(), vec![LayerType::Linear, LayerType::Full]);
        // Both layers' tensors are classified as layers, none dropped as MTP.
        let stats = import::dry_run(&mg, &cfg.param_list(), &|n| Ok(classify(n, &cfg)), "qwen35 no-mtp").expect("full coverage");
        assert!(!stats.dropped.contains_key(DROP_MTP), "{stats}");
        std::fs::remove_file(&path).ok();
    }
    #[test]
    fn import_gguf_covers_every_planned_tensor_and_drops_mtp() {
        let dir = std::env::temp_dir().join(format!("qwen35-import-test-out-{}", std::process::id()));
        std::fs::create_dir_all(&dir).ok();
        let src = dir.join("src.gguf").to_string_lossy().into_owned();
        let out = dir.join("out.safetensors").to_string_lossy().into_owned();
        synthetic_gguf(&src);

        import_gguf(&src, &out, Some("test/qwen35-tiny")).expect("import must succeed with full coverage");

        // Re-open and spot check a few tensors, including one from each
        // fan-out expert stack and both mixer kinds.
        let reader = checkpoint::weightio::WeightReader::open(&out).unwrap();
        assert!(reader.tensor("tok.weight").is_some());
        assert!(reader.tensor("lm_head.weight").is_some());
        assert!(reader.tensor("blocks.0.linear_attn.in_proj_qkv.weight").is_some());
        assert!(reader.tensor("blocks.1.self_attn.q_proj.weight").is_some());
        assert!(reader.tensor("blocks.0.mlp.experts.0.gate.weight").is_some());
        assert!(reader.tensor("blocks.0.mlp.experts.2.down.weight").is_some());
        // MTP (block index 2, out of range for n_layers=2) must NOT appear.
        assert!(reader.tensor("blocks.2.ln1.weight").is_none());

        std::fs::remove_dir_all(&dir).ok();
    }


    /// llama.cpp stores a Gated-DeltaNet layer's value heads group-major
    /// (`g * num_k_heads + k`); the model indexes them sub-major
    /// (`k * group + g`). At `num_k_heads = 2, group = 2` the head order is
    /// `[0, 2, 1, 3]`, so the import must read head `h` from `src_head(h)` for
    /// every leaf that is indexed by value head - hand-computed here from the
    /// fixture's own `(i + 1) * 0.1` values, not from the implementation.
    #[test]
    fn import_regroups_the_gated_deltanet_value_heads() {
        let dir = std::env::temp_dir().join(format!("qwen35-import-test-regroup-{}", std::process::id()));
        std::fs::create_dir_all(&dir).ok();
        let src = dir.join("src.gguf").to_string_lossy().into_owned();
        let out = dir.join("out.safetensors").to_string_lossy().into_owned();
        synthetic_gguf(&src);
        import_gguf(&src, &out, None).unwrap();
        let reader = checkpoint::weightio::WeightReader::open(&out).unwrap();
        let got = |n: &str| reader.tensor(&format!("blocks.0.linear_attn.{n}")).unwrap();
        let close = |a: &[f32], b: &[f32], what: &str| {
            assert_eq!(a.len(), b.len(), "{what}");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert!((x - y).abs() < 1e-5, "{what}[{i}]: got {x}, want {y}");
            }
        };

        // dt_bias = [0.1, 0.2, 0.3, 0.4] on disk -> heads read from [0, 2, 1, 3].
        close(&got("dt_bias"), &[0.1, 0.3, 0.2, 0.4], "dt_bias");
        // ssm_a = -[0.1 .. 0.4] holds -exp(A_log): A_log = ln(-ssm_a), same order.
        let ln = |x: f32| x.ln();
        close(&got("A_log"), &[ln(0.1), ln(0.3), ln(0.2), ln(0.4)], "A_log");
        // in_proj_a / in_proj_b: one row of d_model = 4 per head, row r = 0.1*(4r+1 ..= 4r+4).
        let row = |r: usize| (0..4).map(|c| (r * 4 + c + 1) as f32 * 0.1).collect::<Vec<f32>>();
        let want_rows: Vec<f32> = [0, 2, 1, 3].iter().flat_map(|&r| row(r)).collect();
        close(&got("in_proj_a.weight"), &want_rows, "in_proj_a");
        close(&got("in_proj_b.weight"), &want_rows, "in_proj_b");
        // in_proj_z: 3 rows (value_head_dim) of width 4 per head.
        let want_z: Vec<f32> = [0usize, 2, 1, 3].iter().flat_map(|&h| (0..3).flat_map(move |r| row(h * 3 + r))).collect();
        close(&got("in_proj_z.weight"), &want_z, "in_proj_z");
        // out_proj [d_model = 4, value_dim = 12]: head blocks of 3 columns per row.
        let want_out: Vec<f32> = (0..4)
            .flat_map(|r| [0usize, 2, 1, 3].iter().flat_map(move |&h| (0..3).map(move |c| (r * 12 + h * 3 + c + 1) as f32 * 0.1)).collect::<Vec<f32>>())
            .collect();
        close(&got("out_proj.weight"), &want_out, "out_proj");
        // The q|k prefix (rows 0..2*key_dim = 12) of in_proj_qkv and conv1d is untouched; v rows move.
        let qkv = got("in_proj_qkv.weight");
        let first_prefix_rows = 12 * 4;
        close(&qkv[..first_prefix_rows], &(0..first_prefix_rows).map(|i| (i + 1) as f32 * 0.1).collect::<Vec<f32>>(), "in_proj_qkv q|k prefix");
        let want_v: Vec<f32> = [0usize, 2, 1, 3].iter().flat_map(|&h| (0..3).flat_map(move |r| row(12 + h * 3 + r))).collect();
        close(&qkv[first_prefix_rows..], &want_v, "in_proj_qkv v rows");
        // Everything that is not indexed by value head is a plain copy.
        close(&got("norm.weight"), &[0.1, 0.2, 0.3], "norm");

        std::fs::remove_dir_all(&dir).ok();
    }
    #[test]
    fn expert_stack_slices_are_contiguous_and_ordered_by_expert_index() {
        // A dedicated shape-focused check: expert e's slice of a
        // [n_experts, moe_ff, d] stack must be EXACTLY data[e*chunk..(e+1)*chunk],
        // not transposed or interleaved -- this is the one thing that would
        // be silently wrong (not a crash) if GGUF's dequant order didn't
        // match the assumption this file's module doc states.
        let dir = std::env::temp_dir().join(format!("qwen35-import-test-slice-{}", std::process::id()));
        std::fs::create_dir_all(&dir).ok();
        let src = dir.join("src.gguf").to_string_lossy().into_owned();
        let out = dir.join("out.safetensors").to_string_lossy().into_owned();
        synthetic_gguf(&src);
        import_gguf(&src, &out, None).unwrap();

        let mg = MmapGguf::open(&src).unwrap();
        let raw = mg.tensor("blk.0.ffn_gate_exps.weight").unwrap().unwrap();
        let reader = checkpoint::weightio::WeightReader::open(&out).unwrap();
        let (moe_ff, d, n_experts) = (2usize, 4usize, 3usize);
        let chunk = moe_ff * d;
        for e in 0..n_experts {
            let want = &raw[e * chunk..(e + 1) * chunk];
            let got = reader.tensor(&format!("blocks.0.mlp.experts.{e}.gate.weight")).unwrap();
            assert_eq!(got, want, "expert {e}'s slice must be contiguous rows [{}, {})", e * chunk, (e + 1) * chunk);
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
