// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Every tensor a validated configuration implies, as the release stores it.
//!
//! A [`Parameter`] is one model weight: its [`TensorDescriptor`] (the payload's name, the LOGICAL shape of the decoded
//! values and the [`QuantEncoding`] that decodes them), the stored payload tensor and, for a quantized weight, its
//! stored scale tensor, plus the [`Role`] it plays and the [`Site`] it belongs to. The release stores four encodings:
//!
//! | encoding | tensors | payload | scale |
//! |---|---|---|---|
//! | fp8 E4M3, one UE8M0 scale per `b x b` tile | attention projections, indexer `wq_b`, shared experts, Engram `wkv`, DSpark `main_proj` | `F8_E4M3 [O, I]` | `F8_E8M0 [ceil(O/b), ceil(I/b)]` |
//! | fp4 E2M1, one UE8M0 scale per 32 along a row | routed experts | `I8 [O, I/2]`, two codes a byte, low nibble first | `F8_E8M0 [O, I/32]` |
//! | fp8 E4M3, one UE8M0 scale per 32 along a row | Engram tables | `F8_E4M3 [rows, d]` | `F8_E8M0 [rows, d/32]` |
//! | bf16 or f32, unscaled | embeddings, head, norms, router, compressor, indexer keys and weights, Engram gates, DSpark heads, vision; f32 for hyper-connection mixers, attention sinks and router biases | as is | - |
//!
//! The scale of `<m>.weight` is `<m>.scale`: [`SCALE_SUFFIX`] REPLACES the payload's `.weight` rather than following
//! it, unlike the `<payload><suffix>` sidecars `checkpoint::packed` resolves by itself. Each [`Parameter`] names its
//! scale tensor explicitly for that reason.
//!
//! Building the manifest checks every descriptor against the stored tensors it names (payload bytes, scale count), so
//! an encoding that disagrees with the stored layout fails here, by name, not in a loader.

use std::collections::HashMap;

use checkpoint::packed::{FloatFormat, QuantEncoding, ScaleGranularity, TensorDescriptor};

use crate::config::Deepseek41Config;

/// The scale tensor of `<m>.weight` is `<m>` followed by this suffix (see the module doc).
pub const SCALE_SUFFIX: &str = ".scale";

/// A safetensors dtype the release stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StoredDtype {
    Bf16,
    F32,
    F8E4M3,
    /// Unsigned power-of-two scale, `2^(code - 127)`.
    F8E8M0,
    /// Two fp4 E2M1 codes per byte (the release declares the packed bytes as `I8`).
    I8,
}

impl StoredDtype {
    /// The safetensors header spelling.
    pub fn safetensors(self) -> &'static str {
        match self {
            StoredDtype::Bf16 => "BF16",
            StoredDtype::F32 => "F32",
            StoredDtype::F8E4M3 => "F8_E4M3",
            StoredDtype::F8E8M0 => "F8_E8M0",
            StoredDtype::I8 => "I8",
        }
    }

    pub fn bytes(self) -> u64 {
        match self {
            StoredDtype::Bf16 => 2,
            StoredDtype::F32 => 4,
            StoredDtype::F8E4M3 | StoredDtype::F8E8M0 | StoredDtype::I8 => 1,
        }
    }
}

/// One tensor as the checkpoint stores it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredTensor {
    pub name: String,
    pub dtype: StoredDtype,
    pub shape: Vec<u64>,
}

impl StoredTensor {
    pub fn numel(&self) -> u64 {
        self.shape.iter().product()
    }

    pub fn bytes(&self) -> u64 {
        self.numel() * self.dtype.bytes()
    }
}

/// What a parameter is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Role {
    /// The token embedding.
    Embed,
    /// The unembedding.
    Head,
    /// An RMSNorm weight of the decoder: sublayer input norms, the q and kv latent norms, final norms.
    Norm,
    /// A hyper-connection mixer (`hc_{attn,ffn}_{fn,base,scale}`).
    Hc,
    /// Attention projections and the per-head sink.
    Attention,
    /// The KV compressor of a KV source layer.
    Compressor,
    /// The sparse indexer of an index source layer.
    Indexer,
    /// The MoE router: gate weight and its two selection biases.
    Router,
    /// One routed expert's projection.
    RoutedExpert,
    /// The shared expert's projection.
    SharedExpert,
    /// An Engram table, its key/value projection and its gate weights.
    Engram,
    /// The DSpark head's own tensors: the target-feature projection, the Markov head and the confidence head.
    Dspark,
    /// The ViT, its aligner and the image span delimiters.
    Vision,
}

/// Where a parameter sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Site {
    /// Embedding, head and final norm.
    Global,
    /// Backbone layer `l` (`layers.<l>.*`).
    Layer(u32),
    /// DSpark stage `s` (`mtp.<s>.*`; layer id `num_hidden_layers + s`).
    Stage(u32),
    /// The vision tower, aligner and delimiters.
    Vision,
}

/// One model weight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parameter {
    /// The payload's name, logical shape and encoding.
    pub descriptor: TensorDescriptor,
    pub role: Role,
    pub site: Site,
    /// The routed expert's index, for [`Role::RoutedExpert`].
    pub expert: Option<u32>,
    /// The payload as stored.
    pub payload: StoredTensor,
    /// The scale tensor of a quantized payload.
    pub scale: Option<StoredTensor>,
}

impl Parameter {
    /// Logical (decoded) element count.
    pub fn numel(&self) -> u64 {
        self.descriptor.numel()
    }

    /// The stored tensors this parameter occupies: the payload, then its scale.
    pub fn stored(&self) -> impl Iterator<Item = &StoredTensor> {
        std::iter::once(&self.payload).chain(self.scale.as_ref())
    }
}

/// Every parameter of a release, in model order.
#[derive(Clone, Debug)]
pub struct Manifest {
    params: Vec<Parameter>,
    /// Stored tensor name -> (parameter index, whether it is the scale).
    by_name: HashMap<String, (usize, bool)>,
    total_bytes: u64,
    logical_params: u64,
}

/// More entries than any configuration the bounds in `config` admit at the release's proportions; a guard against a
/// config that multiplies layers by experts into an allocation nobody meant.
const MAX_PARAMETERS: usize = 1 << 22;

fn fp8_tiled(block: u32) -> QuantEncoding {
    let mut e = QuantEncoding::fp8_e4m3_tiled(block);
    e.scales[0].format = FloatFormat::E8M0;
    e.scales[0].suffix = SCALE_SUFFIX.into();
    e
}

fn microscaled(mut e: QuantEncoding, block: u32) -> QuantEncoding {
    e.scales[0].granularity = ScaleGranularity::Block(block);
    e.scales[0].suffix = SCALE_SUFFIX.into();
    e
}

fn checked_numel(name: &str, shape: &[u64]) -> Result<u64, String> {
    shape.iter().try_fold(1u64, |n, &d| n.checked_mul(d)).ok_or_else(|| format!("{name}: shape {shape:?} overflows u64 elements"))
}

struct Builder<'a> {
    cfg: &'a Deepseek41Config,
    params: Vec<Parameter>,
}

impl Builder<'_> {
    fn push(&mut self, descriptor: TensorDescriptor, role: Role, site: Site, expert: Option<u32>, payload: StoredTensor, scale: Option<StoredTensor>) -> Result<(), String> {
        let name = descriptor.name.clone();
        if self.params.len() >= MAX_PARAMETERS {
            return Err(format!("deepseek41 manifest: more than {MAX_PARAMETERS} parameters"));
        }
        checked_numel(&name, &descriptor.shape)?;
        for t in std::iter::once(&payload).chain(scale.as_ref()) {
            checked_numel(&t.name, &t.shape)?.checked_mul(t.dtype.bytes()).ok_or_else(|| format!("{}: byte size overflows u64", t.name))?;
        }
        descriptor.validate()?;
        // The encoding must describe the stored layout exactly.
        if descriptor.payload_bytes() != payload.bytes() {
            return Err(format!("{name}: {} decodes from {} payload bytes, but {} {:?} {:?} holds {}", descriptor.encoding, descriptor.payload_bytes(), payload.name, payload.dtype, payload.shape, payload.bytes()));
        }
        match (&scale, descriptor.encoding.scales.len()) {
            (None, 0) => {}
            (Some(s), 1) if descriptor.scale_numel(0) == s.numel() && descriptor.scale_bytes(0) == s.bytes() => {}
            (s, levels) => return Err(format!("{name}: {} has {levels} scale level(s) of {:?} values, but the stored scale is {s:?}", descriptor.encoding, (levels == 1).then(|| descriptor.scale_numel(0)))),
        }
        self.params.push(Parameter { descriptor, role, site, expert, payload, scale });
        Ok(())
    }

    fn plain(&mut self, name: String, shape: Vec<u64>, dtype: StoredDtype, role: Role, site: Site) -> Result<(), String> {
        let encoding = match dtype {
            StoredDtype::Bf16 => QuantEncoding::bf16(),
            StoredDtype::F32 => QuantEncoding::f32(),
            other => return Err(format!("{name}: {other:?} is not an unscaled dtype")),
        };
        let payload = StoredTensor { name: name.clone(), dtype, shape: shape.clone() };
        self.push(TensorDescriptor::new(name, shape, encoding), role, site, None, payload, None)
    }

    fn bf16(&mut self, name: String, shape: Vec<u64>, role: Role, site: Site) -> Result<(), String> {
        self.plain(name, shape, StoredDtype::Bf16, role, site)
    }

    fn f32(&mut self, name: String, shape: Vec<u64>, role: Role, site: Site) -> Result<(), String> {
        self.plain(name, shape, StoredDtype::F32, role, site)
    }

    /// `<stem>.weight` in fp8 E4M3 with UE8M0 tile scales in `<stem>.scale`.
    fn fp8(&mut self, stem: &str, rows: u64, cols: u64, role: Role, site: Site) -> Result<(), String> {
        let b = self.cfg.weight_block as u64;
        let payload = StoredTensor { name: format!("{stem}.weight"), dtype: StoredDtype::F8E4M3, shape: vec![rows, cols] };
        let scale = StoredTensor { name: format!("{stem}{SCALE_SUFFIX}"), dtype: StoredDtype::F8E8M0, shape: vec![rows.div_ceil(b), cols.div_ceil(b)] };
        let d = TensorDescriptor::new(payload.name.clone(), vec![rows, cols], fp8_tiled(self.cfg.weight_block));
        self.push(d, role, site, None, payload, Some(scale))
    }

    /// `<stem>.weight` in fp4 E2M1, two codes per stored byte, with UE8M0 scales per 32 along a row in `<stem>.scale`.
    fn fp4(&mut self, stem: &str, rows: u64, cols: u64, role: Role, site: Site, expert: u32) -> Result<(), String> {
        let m = self.cfg.micro_block as u64;
        if !cols.is_multiple_of(m) {
            return Err(format!("{stem}.weight: {cols} columns are not whole {m}-element fp4 scale blocks"));
        }
        let payload = StoredTensor { name: format!("{stem}.weight"), dtype: StoredDtype::I8, shape: vec![rows, cols / 2] };
        let scale = StoredTensor { name: format!("{stem}{SCALE_SUFFIX}"), dtype: StoredDtype::F8E8M0, shape: vec![rows, cols / m] };
        let d = TensorDescriptor::new(payload.name.clone(), vec![rows, cols], microscaled(QuantEncoding::mxfp4(), self.cfg.micro_block));
        self.push(d, role, site, Some(expert), payload, Some(scale))
    }

    /// `<stem>.weight` in fp8 E4M3 rows with UE8M0 scales per 32 along a row in `<stem>.scale` (an Engram table).
    fn fp8_rows(&mut self, stem: &str, rows: u64, cols: u64, role: Role, site: Site) -> Result<(), String> {
        let m = self.cfg.micro_block as u64;
        if !cols.is_multiple_of(m) {
            return Err(format!("{stem}.weight: {cols} columns are not whole {m}-element scale blocks"));
        }
        let payload = StoredTensor { name: format!("{stem}.weight"), dtype: StoredDtype::F8E4M3, shape: vec![rows, cols] };
        let scale = StoredTensor { name: format!("{stem}{SCALE_SUFFIX}"), dtype: StoredDtype::F8E8M0, shape: vec![rows, cols / m] };
        let d = TensorDescriptor::new(payload.name.clone(), vec![rows, cols], microscaled(QuantEncoding::mxfp8(), self.cfg.micro_block));
        self.push(d, role, site, None, payload, Some(scale))
    }

    /// The tensors every block has, backbone layer or DSpark stage: hyper-connection mixers, sublayer norms,
    /// attention, router, routed and shared experts.
    fn block(&mut self, p: &str, site: Site, experts: u32) -> Result<(), String> {
        let c = self.cfg;
        let (d, hc) = (c.dim as u64, c.hc as u64);
        let mix = (2 + hc) * hc;
        for s in ["attn", "ffn"] {
            self.f32(format!("{p}.hc_{s}_fn"), vec![mix, hc * d], Role::Hc, site)?;
            self.f32(format!("{p}.hc_{s}_base"), vec![mix], Role::Hc, site)?;
            self.f32(format!("{p}.hc_{s}_scale"), vec![3], Role::Hc, site)?;
        }
        self.bf16(format!("{p}.attn_norm.weight"), vec![d], Role::Norm, site)?;
        self.bf16(format!("{p}.ffn_norm.weight"), vec![d], Role::Norm, site)?;

        let (h, hd, ql, g, or) = (c.heads as u64, c.head_dim as u64, c.q_lora as u64, c.o_groups as u64, c.o_lora as u64);
        self.f32(format!("{p}.attn.attn_sink"), vec![h], Role::Attention, site)?;
        self.fp8(&format!("{p}.attn.wq_a"), ql, d, Role::Attention, site)?;
        self.bf16(format!("{p}.attn.q_norm.weight"), vec![ql], Role::Norm, site)?;
        self.fp8(&format!("{p}.attn.wq_b"), h * hd, ql, Role::Attention, site)?;
        self.fp8(&format!("{p}.attn.wkv"), hd, d, Role::Attention, site)?;
        self.bf16(format!("{p}.attn.kv_norm.weight"), vec![hd], Role::Norm, site)?;
        self.fp8(&format!("{p}.attn.wo_a"), g * or, h * hd / g, Role::Attention, site)?;
        self.fp8(&format!("{p}.attn.wo_b"), d, g * or, Role::Attention, site)?;

        let e = experts as u64;
        let f = c.moe_inter as u64;
        self.bf16(format!("{p}.ffn.gate.weight"), vec![e, d], Role::Router, site)?;
        self.f32(format!("{p}.ffn.gate.bias"), vec![e], Role::Router, site)?;
        self.f32(format!("{p}.ffn.gate.bias_vl"), vec![e], Role::Router, site)?;
        for x in 0..experts {
            self.fp4(&format!("{p}.ffn.experts.{x}.w1"), f, d, Role::RoutedExpert, site, x)?;
            self.fp4(&format!("{p}.ffn.experts.{x}.w2"), d, f, Role::RoutedExpert, site, x)?;
            self.fp4(&format!("{p}.ffn.experts.{x}.w3"), f, d, Role::RoutedExpert, site, x)?;
        }
        self.fp8(&format!("{p}.ffn.shared_experts.w1"), f, d, Role::SharedExpert, site)?;
        self.fp8(&format!("{p}.ffn.shared_experts.w2"), d, f, Role::SharedExpert, site)?;
        self.fp8(&format!("{p}.ffn.shared_experts.w3"), f, d, Role::SharedExpert, site)
    }

    /// A backbone layer: the shared block, plus its compressor, indexer and Engram table where it has them.
    fn layer(&mut self, l: u32) -> Result<(), String> {
        let c = self.cfg;
        let p = format!("layers.{l}");
        let site = Site::Layer(l);
        self.block(&p, site, c.experts)?;
        let (d, hd, ql) = (c.dim as u64, c.head_dim as u64, c.q_lora as u64);
        if c.is_kv_source(l) {
            self.bf16(format!("{p}.attn.compressor.wkv.weight"), vec![hd, d], Role::Compressor, site)?;
            if c.compress_ratio(l) > 1 {
                self.bf16(format!("{p}.attn.compressor.wgate.weight"), vec![hd, d], Role::Compressor, site)?;
            }
            self.bf16(format!("{p}.attn.compressor.norm.weight"), vec![hd], Role::Compressor, site)?;
        }
        if c.is_index_source(l) {
            let (ih, ihd) = (c.index_heads as u64, c.index_head_dim as u64);
            self.fp8(&format!("{p}.attn.indexer.wq_b"), ih * ihd, ql, Role::Indexer, site)?;
            self.bf16(format!("{p}.attn.indexer.weights_proj.weight"), vec![ih, d], Role::Indexer, site)?;
            if c.owns_index_keys(l) {
                self.bf16(format!("{p}.attn.indexer.wk.weight"), vec![ihd, hd], Role::Indexer, site)?;
                self.bf16(format!("{p}.attn.indexer.k_norm.weight"), vec![ihd], Role::Indexer, site)?;
            }
        }
        if let Some(t) = c.engram_table(l) {
            let ehd = c.engram_head_dim as u64;
            let cols = (c.engram_max_ngram as u64 - 1) * c.engram_heads as u64 * ehd;
            self.fp8_rows(&format!("{p}.engram.embed"), t.rows, ehd, Role::Engram, site)?;
            self.fp8(&format!("{p}.engram.wkv"), (c.hc as u64 + 1) * d, cols, Role::Engram, site)?;
            self.bf16(format!("{p}.engram.q_weight"), vec![c.hc as u64, d], Role::Engram, site)?;
            self.bf16(format!("{p}.engram.k_weight"), vec![c.hc as u64, d], Role::Engram, site)?;
        }
        Ok(())
    }

    /// DSpark stage `s`: the shared block with the draft expert count; the first stage projects the target layers'
    /// features, the last carries the final norm, the Markov head and the confidence head.
    fn stage(&mut self, s: u32) -> Result<(), String> {
        let c = self.cfg;
        let p = format!("mtp.{s}");
        let site = Site::Stage(s);
        self.block(&p, site, c.mtp_experts)?;
        let (d, v, r) = (c.dim as u64, c.vocab as u64, c.markov_rank as u64);
        if s == 0 {
            self.fp8(&format!("{p}.main_proj"), d, d * c.dspark_targets.len() as u64, Role::Dspark, site)?;
            self.bf16(format!("{p}.main_norm.weight"), vec![d], Role::Dspark, site)?;
        }
        if s + 1 == c.n_mtp {
            self.bf16(format!("{p}.norm.weight"), vec![d], Role::Norm, site)?;
            self.bf16(format!("{p}.markov_head.embed.weight"), vec![v, r], Role::Dspark, site)?;
            self.bf16(format!("{p}.markov_head.head.weight"), vec![v, r], Role::Dspark, site)?;
            self.bf16(format!("{p}.confidence_head.proj.weight"), vec![1, d + r], Role::Dspark, site)?;
        }
        Ok(())
    }

    fn vision(&mut self) -> Result<(), String> {
        let c = self.cfg;
        let v = c.vision;
        let (hid, inter, patch, ratio, d) = (v.hidden as u64, v.inter as u64, v.patch as u64, v.ratio as u64, c.dim as u64);
        let site = Site::Vision;
        let r = Role::Vision;
        self.bf16("vision.patch_embed.proj.weight".into(), vec![hid, 3 * patch * patch], r, site)?;
        self.bf16("vision.patch_embed.proj.bias".into(), vec![hid], r, site)?;
        for b in 0..v.layers {
            let p = format!("vision.blocks.{b}");
            self.bf16(format!("{p}.attn.wqkv.weight"), vec![3 * hid, hid], r, site)?;
            self.bf16(format!("{p}.attn.wqkv.bias"), vec![3 * hid], r, site)?;
            self.bf16(format!("{p}.attn.wo.weight"), vec![hid, hid], r, site)?;
            self.bf16(format!("{p}.attn.wo.bias"), vec![hid], r, site)?;
            self.bf16(format!("{p}.mlp.w1.weight"), vec![2 * inter, hid], r, site)?;
            self.bf16(format!("{p}.mlp.w2.weight"), vec![hid, inter], r, site)?;
            self.bf16(format!("{p}.norm1.weight"), vec![hid], r, site)?;
            self.bf16(format!("{p}.norm2.weight"), vec![hid], r, site)?;
        }
        self.bf16("vision.norm.weight".into(), vec![hid], r, site)?;
        self.bf16("aligner.w1.weight".into(), vec![d, hid * ratio * ratio], r, site)?;
        self.bf16("aligner.w1.bias".into(), vec![d], r, site)?;
        self.bf16("aligner.w2.weight".into(), vec![d, d], r, site)?;
        self.bf16("aligner.w2.bias".into(), vec![d], r, site)?;
        for delim in ["image_start", "image_end", "image_newline"] {
            self.bf16(delim.into(), vec![d], r, site)?;
        }
        Ok(())
    }
}

impl Manifest {
    /// The manifest `cfg` implies.
    pub fn from_config(cfg: &Deepseek41Config) -> Result<Manifest, String> {
        let mut b = Builder { cfg, params: Vec::new() };
        let (v, d) = (cfg.vocab as u64, cfg.dim as u64);
        b.bf16("embed.weight".into(), vec![v, d], Role::Embed, Site::Global)?;
        for l in 0..cfg.n_layers {
            b.layer(l)?;
        }
        b.bf16("norm.weight".into(), vec![d], Role::Norm, Site::Global)?;
        b.bf16("head.weight".into(), vec![v, d], Role::Head, Site::Global)?;
        for s in 0..cfg.n_mtp {
            b.stage(s)?;
        }
        b.vision()?;

        let params = b.params;
        let mut by_name = HashMap::with_capacity(params.len() * 2);
        let (mut total_bytes, mut logical_params) = (0u64, 0u64);
        for (i, p) in params.iter().enumerate() {
            for t in p.stored() {
                if by_name.insert(t.name.clone(), (i, !std::ptr::eq(t, &p.payload))).is_some() {
                    return Err(format!("deepseek41 manifest: {} is declared twice", t.name));
                }
                total_bytes = total_bytes.checked_add(t.bytes()).ok_or("deepseek41 manifest: total bytes overflow u64")?;
            }
            logical_params = logical_params.checked_add(p.numel()).ok_or("deepseek41 manifest: parameter count overflows u64")?;
        }
        Ok(Manifest { params, by_name, total_bytes, logical_params })
    }

    /// Every parameter, in model order.
    pub fn params(&self) -> &[Parameter] {
        &self.params
    }

    /// Every stored tensor: each parameter's payload, then its scale.
    pub fn stored(&self) -> impl Iterator<Item = &StoredTensor> {
        self.params.iter().flat_map(Parameter::stored)
    }

    /// The stored tensor named `name`, and the parameter it belongs to.
    pub fn get(&self, name: &str) -> Option<(&Parameter, &StoredTensor)> {
        let &(i, is_scale) = self.by_name.get(name)?;
        let p = &self.params[i];
        Some((p, if is_scale { p.scale.as_ref().expect("indexed as a scale") } else { &p.payload }))
    }

    /// Stored tensor names, in model order.
    pub fn names(&self) -> Vec<String> {
        self.stored().map(|t| t.name.clone()).collect()
    }

    /// Bytes of every stored tensor: what the release's index declares as `metadata.total_size`.
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Decoded values over every parameter (fp4 counted unpacked, scales excluded).
    pub fn logical_params(&self) -> u64 {
        self.logical_params
    }
}
