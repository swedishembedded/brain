// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for importing released checkpoints tensor for tensor, with every name and
// shape accounted for, for its clients. If your team needs expertise in model porting and inference engineering then
// you can procure our services by sending an email to info@swedishembedded.com.

//! Every tensor a validated configuration implies.
//!
//! The manifest has two sides. The *stored* side lists the tensors a release holds, under the names and dtypes it
//! stores them with ([`Manifest::stored`]); the importer checks a checkpoint against it in both directions. The
//! *canonical* side lists what the model asks for ([`Manifest::entries`]): one [`Entry`] per parameter, with brain's
//! name, its logical shape, the role it plays, how it trains and where it comes from ([`Origin`]). The two meet at the
//! fused tensors: a release stores every expert of a layer as one `gate_up_proj` and one `down_proj`, and an entry
//! that is a slice of one names the element range it covers, so the importer reads the bytes where they lie.
//!
//! Two storage layouts exist ([`Layout`]). The BF16 release stores the routed experts fused. The FP8 release stores
//! each expert's three matrices as FP8 payloads with a block-scale grid beside them (`weight_scale_inv`) and the PLE
//! table as FP8 shards under one per-tensor scale; everything else stays BF16. Canonical names and shapes are the same
//! in both, so nothing downstream depends on the layout.
//!
//! Canonical names drop the `model.language_model.` prefix, call decoder layers `blocks.N` (`mtp.blocks.N` for the
//! MTP block, `visual.*` for the vision tower), the embedding `tok.weight`, the router `mlp.router.weight` and the
//! shared expert's projections `gate`, `up`, `down`, like the Qwen3.5 family. The gated attention's doubled
//! `q_proj` (queries and output gates interleaved head by head) keeps its stored shape: the Qwen3.5 attention reads
//! it in that layout, and a head-interleaved split is not one contiguous slice. The fused indexer projection is
//! split at its boundary into the indexer's queries and its key.

use std::collections::HashMap;
use std::ops::Range;

use crate::config::{LayerType, Qwen4Config, TextConfig, VisionConfig};
use crate::ple;

/// How the release stores its weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Every tensor BF16 (except the integer buffers); routed experts fused per layer.
    Bf16,
    /// Routed experts and the PLE table in FP8 E4M3: experts per expert with one `block x block` scale grid each, the
    /// PLE shards under one per-tensor scale. Everything else BF16.
    Fp8 { block: u32 },
}

/// A safetensors dtype a release stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StoredDtype {
    Bf16,
    F32,
    I64,
    F8E4M3,
}

impl StoredDtype {
    /// The safetensors header spelling.
    pub fn safetensors(self) -> &'static str {
        match self {
            StoredDtype::Bf16 => "BF16",
            StoredDtype::F32 => "F32",
            StoredDtype::I64 => "I64",
            StoredDtype::F8E4M3 => "F8_E4M3",
        }
    }

    pub fn from_safetensors(name: &str) -> Option<StoredDtype> {
        [StoredDtype::Bf16, StoredDtype::F32, StoredDtype::I64, StoredDtype::F8E4M3].into_iter().find(|d| d.safetensors() == name)
    }
}

/// One tensor as a release stores it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredTensor {
    pub name: String,
    pub dtype: StoredDtype,
    pub shape: Vec<u64>,
    /// A checkpoint may omit it: the integer buffers, which are derived from the configuration.
    pub required: bool,
}

/// What a parameter is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Role {
    Embed,
    Head,
    /// The gated residual streams: the mixers, `hc_norm`, the low-rank down/up maps and the block-inject weights.
    HyperConnection,
    /// Gated DeltaNet token mixer.
    Gdn,
    /// Gated grouped-query attention (projections, norms).
    Attn,
    /// The QSA lightning indexer.
    Indexer,
    /// The MoE router.
    Router,
    /// A routed expert's projection.
    Expert,
    /// The shared expert and its gate.
    SharedExpert,
    /// Per-layer N-gram embedding: table shards, projections, norms, convolution and the integer buffers.
    Ple,
    /// Tensors only the MTP head has (the fusion projections and their input norms).
    Mtp,
    Vision,
}

/// Where a parameter sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Site {
    /// Embedding, head and the stream mixer.
    Global,
    /// Decoder layer `l`.
    Layer(u32),
    /// Layer `l` of the MTP head.
    MtpLayer(u32),
    /// The MTP head's own tensors outside its layers.
    Mtp,
    Vision,
}

/// How a parameter takes part in training, which decides what an adapter or an optimizer does with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Trainability {
    /// A dense matrix: full fine-tuning trains it and a low-rank adapter attaches to it.
    Dense,
    /// One routed expert's matrix: frozen under adapters unless experts are asked for.
    Expert,
    /// A token embedding or the output head.
    Embedding,
    /// A huge row-addressed table (the PLE shards): never materialized, so trained only through its rows.
    Table,
    /// A norm gain, bias, decay or convolution tap: small, cheap to train, never adapted.
    Vector,
    /// An integer buffer derived from the configuration: not a parameter.
    Buffer,
}

/// An integer buffer of a PLE layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleBuffer {
    LayerMultipliers,
    HeadOffsets,
    HeadVocabSizes,
}

/// Where a parameter's values come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Origin {
    /// The stored tensor `name`, whole.
    Stored(String),
    /// Elements `elems` (flat, row-major) of the stored tensor `stored`.
    Slice { stored: String, elems: Range<u64> },
    /// Derived from the configuration; the checkpoint's copy under `stored`, when it has one, must equal it.
    Buffer { kind: PleBuffer, ple_index: usize, stored: String },
}

/// One parameter the model asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub canonical: String,
    pub shape: Vec<u64>,
    pub role: Role,
    pub site: Site,
    pub trainability: Trainability,
    pub origin: Origin,
    /// A norm gain stored as `w` and applied as `1 + w` (the release's `RMSNorm` initializes it to zero). The gated
    /// DeltaNet norm is a plain weight and is not one. The MTP head's input norms (`pre_fc_norm_*`) have no
    /// Transformers implementation; llama.cpp's converter stores them applied like every other zero-centred gain.
    pub zero_centered: bool,
}

/// The norm gains the release applies as `1 + w`.
fn is_zero_centered(canonical: &str) -> bool {
    const SUFFIXES: [&str; 10] = [
        "hc_norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "indexer.q_layernorm.weight",
        "indexer.k_layernorm.weight",
        "ple.norm_key.weight",
        "ple.norm_query.weight",
        "ple.norm_conv.weight",
    ];
    SUFFIXES.iter().any(|s| canonical == *s || canonical.ends_with(&format!(".{s}")))
}

impl Entry {
    pub fn numel(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// Every tensor of a release, in model order.
#[derive(Clone, Debug)]
pub struct Manifest {
    layout: Layout,
    entries: Vec<Entry>,
    stored: Vec<StoredTensor>,
    entry_of: HashMap<String, usize>,
}

/// A configuration that fits no release the manifest knows.
fn unsupported<T>(what: impl Into<String>) -> Result<T, String> {
    Err(format!("qwen4exp manifest: {}", what.into()))
}

struct Builder<'a> {
    text: &'a TextConfig,
    layout: Layout,
    entries: Vec<Entry>,
    stored: Vec<StoredTensor>,
}

fn join(prefix: &str, leaf: &str) -> String {
    if prefix.is_empty() {
        leaf.to_string()
    } else {
        format!("{prefix}.{leaf}")
    }
}

/// A name prefix pair and the site every tensor under it has.
struct Scope {
    stored: String,
    canonical: String,
    site: Site,
}

impl Builder<'_> {
    fn stored_tensor(&mut self, name: String, dtype: StoredDtype, shape: Vec<u64>, required: bool) {
        self.stored.push(StoredTensor { name, dtype, shape, required });
    }

    fn entry(&mut self, canonical: String, shape: Vec<u64>, role: Role, site: Site, trainability: Trainability, origin: Origin) {
        let zero_centered = is_zero_centered(&canonical);
        self.entries.push(Entry { canonical, shape, role, site, trainability, origin, zero_centered });
    }

    /// A BF16 tensor stored and used whole: `<scope.stored>.<stored_leaf>` as `<scope.canonical>.<canonical_leaf>`.
    fn whole(&mut self, scope: &Scope, stored_leaf: &str, canonical_leaf: &str, shape: &[u64], role: Role, trainability: Trainability) {
        let stored = join(&scope.stored, stored_leaf);
        self.stored_tensor(stored.clone(), StoredDtype::Bf16, shape.to_vec(), true);
        self.entry(join(&scope.canonical, canonical_leaf), shape.to_vec(), role, scope.site, trainability, Origin::Stored(stored));
    }

    /// [`Self::whole`] where the canonical leaf is the stored one.
    fn same(&mut self, scope: &Scope, leaf: &str, shape: &[u64], role: Role, trainability: Trainability) {
        self.whole(scope, leaf, leaf, shape, role, trainability);
    }

    /// A contiguous slice of a stored tensor, as its own parameter.
    fn slice(&mut self, scope: &Scope, canonical_leaf: &str, stored: &str, elems: Range<u64>, shape: &[u64], role: Role, trainability: Trainability) {
        let origin = Origin::Slice { stored: stored.to_string(), elems };
        self.entry(join(&scope.canonical, canonical_leaf), shape.to_vec(), role, scope.site, trainability, origin);
    }

    fn hyper_connection(&mut self, scope: &Scope, name: &str, with_block_inject: bool) {
        let t = self.text;
        let (hc, d, low) = (t.hc.count as u64, t.hidden_size as u64, t.hc.lowrank as u64);
        let role = Role::HyperConnection;
        let leaf = |s: &str| format!("{name}.{s}");
        self.same(scope, &leaf("hc_norm.weight"), &[hc * d], role, Trainability::Vector);
        self.same(scope, &leaf("input_mix_weight_down.weight"), &[low, hc * d], role, Trainability::Dense);
        self.same(scope, &leaf("input_mix_weight_up.weight"), &[hc * d, low], role, Trainability::Dense);
        if with_block_inject {
            self.same(scope, &leaf("block_inject_weight.weight"), &[hc, hc * d], role, Trainability::Dense);
        }
    }

    fn linear_attention(&mut self, scope: &Scope) {
        let g = &self.text.gdn;
        let d = self.text.hidden_size as u64;
        let key_dim = (g.num_key_heads * g.key_head_dim) as u64;
        let value_dim = (g.num_value_heads * g.value_head_dim) as u64;
        let conv_dim = 2 * key_dim + value_dim;
        let vh = g.num_value_heads as u64;
        let (role, dense, vector) = (Role::Gdn, Trainability::Dense, Trainability::Vector);
        self.same(scope, "linear_attn.A_log", &[vh], role, vector);
        self.same(scope, "linear_attn.conv1d.weight", &[conv_dim, 1, g.conv_kernel_dim as u64], role, vector);
        self.same(scope, "linear_attn.dt_bias", &[vh], role, vector);
        self.same(scope, "linear_attn.in_proj_a.weight", &[vh, d], role, dense);
        self.same(scope, "linear_attn.in_proj_b.weight", &[vh, d], role, dense);
        self.same(scope, "linear_attn.in_proj_qkv.weight", &[conv_dim, d], role, dense);
        self.same(scope, "linear_attn.in_proj_z.weight", &[value_dim, d], role, dense);
        self.same(scope, "linear_attn.norm.weight", &[g.value_head_dim as u64], role, vector);
        self.same(scope, "linear_attn.out_proj.weight", &[d, value_dim], role, dense);
    }

    fn full_attention(&mut self, scope: &Scope) {
        let t = self.text;
        let (d, hd) = (t.hidden_size as u64, t.head_dim as u64);
        let (heads, kv) = (t.num_attention_heads as u64, t.num_key_value_heads as u64);
        let (attn, dense, vector) = (Role::Attn, Trainability::Dense, Trainability::Vector);
        // Queries and their output gates, interleaved head by head: twice the query width.
        self.same(scope, "self_attn.q_proj.weight", &[heads * hd * 2, d], attn, dense);
        self.same(scope, "self_attn.k_proj.weight", &[kv * hd, d], attn, dense);
        self.same(scope, "self_attn.v_proj.weight", &[kv * hd, d], attn, dense);
        self.same(scope, "self_attn.o_proj.weight", &[d, heads * hd], attn, dense);
        self.same(scope, "self_attn.q_norm.weight", &[hd], attn, vector);
        self.same(scope, "self_attn.k_norm.weight", &[hd], attn, vector);

        let ix = &t.indexer;
        let (ihd, q_rows, k_rows) = (ix.head_dim as u64, (ix.n_heads * ix.head_dim) as u64, (ix.kv_heads * ix.head_dim) as u64);
        let fused = format!("{}.self_attn.indexer.index_qk_proj.weight", scope.stored);
        self.stored_tensor(fused.clone(), StoredDtype::Bf16, vec![q_rows + k_rows, d], true);
        let split = |b: &mut Self, leaf: &str, rows: Range<u64>| {
            let (elems, shape) = (rows.start * d..rows.end * d, [rows.end - rows.start, d]);
            b.slice(scope, leaf, &fused, elems, &shape, Role::Indexer, dense);
        };
        split(self, "self_attn.indexer.q_proj.weight", 0..q_rows);
        split(self, "self_attn.indexer.k_proj.weight", q_rows..q_rows + k_rows);
        self.same(scope, "self_attn.indexer.q_layernorm.weight", &[ihd], Role::Indexer, vector);
        self.same(scope, "self_attn.indexer.k_layernorm.weight", &[ihd], Role::Indexer, vector);
    }

    fn mlp(&mut self, scope: &Scope) -> Result<(), String> {
        let t = self.text;
        let (d, e) = (t.hidden_size as u64, t.moe.num_experts as u64);
        let (ff, sff) = (t.moe.moe_intermediate_size as u64, t.moe.shared_expert_intermediate_size as u64);
        self.whole(scope, "mlp.gate.weight", "mlp.router.weight", &[e, d], Role::Router, Trainability::Dense);
        self.routed_experts(scope, e, ff, d)?;
        let shared = Role::SharedExpert;
        self.whole(scope, "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.gate.weight", &[sff, d], shared, Trainability::Dense);
        self.whole(scope, "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.up.weight", &[sff, d], shared, Trainability::Dense);
        self.whole(scope, "mlp.shared_expert.down_proj.weight", "mlp.shared_expert.down.weight", &[d, sff], shared, Trainability::Dense);
        self.same(scope, "mlp.shared_expert_gate.weight", &[1, d], shared, Trainability::Dense);
        Ok(())
    }

    /// The routed experts of one layer: `e` experts of `ff` intermediate width over hidden size `d`.
    fn routed_experts(&mut self, scope: &Scope, e: u64, ff: u64, d: u64) -> Result<(), String> {
        let expert = (Role::Expert, Trainability::Expert);
        match self.layout {
            Layout::Bf16 => {
                let gate_up = format!("{}.mlp.experts.gate_up_proj", scope.stored);
                let down = format!("{}.mlp.experts.down_proj", scope.stored);
                self.stored_tensor(gate_up.clone(), StoredDtype::Bf16, vec![e, 2 * ff, d], true);
                self.stored_tensor(down.clone(), StoredDtype::Bf16, vec![e, d, ff], true);
                for x in 0..e {
                    let base = x * 2 * ff * d;
                    let leaf = |proj: &str| format!("mlp.experts.{x}.{proj}.weight");
                    self.slice(scope, &leaf("gate"), &gate_up, base..base + ff * d, &[ff, d], expert.0, expert.1);
                    self.slice(scope, &leaf("up"), &gate_up, base + ff * d..base + 2 * ff * d, &[ff, d], expert.0, expert.1);
                    self.slice(scope, &leaf("down"), &down, x * d * ff..(x + 1) * d * ff, &[d, ff], expert.0, expert.1);
                }
            }
            Layout::Fp8 { block } => {
                let b = block as u64;
                for x in 0..e {
                    for (proj, rows, cols) in [("gate", ff, d), ("up", ff, d), ("down", d, ff)] {
                        let payload = format!("{}.mlp.experts.{x}.{proj}_proj.weight", scope.stored);
                        self.stored_tensor(format!("{payload}_scale_inv"), StoredDtype::F32, vec![rows.div_ceil(b), cols.div_ceil(b)], true);
                        self.stored_tensor(payload.clone(), StoredDtype::F8E4M3, vec![rows, cols], true);
                        let canonical = format!("{}.mlp.experts.{x}.{proj}.weight", scope.canonical);
                        self.entry(canonical, vec![rows, cols], expert.0, scope.site, expert.1, Origin::Stored(payload));
                    }
                }
            }
        }
        Ok(())
    }

    /// The PLE tensors of the `ple_index`-th PLE layer, which sits at decoder layer `layer`.
    fn ple(&mut self, scope: &Scope, ple_index: usize, vocab: usize) -> Result<(), String> {
        let t = self.text;
        let p = &t.ple;
        let (d, hc) = (t.hidden_size as u64, t.hc.count as u64);
        let heads = (p.ngram_size - 1) * p.heads_per_ngram;
        if !p.embed_dim.is_multiple_of(heads) {
            return unsupported(format!("ple_embed_dim {} is not a multiple of the {heads} N-gram heads", p.embed_dim));
        }
        let head_dim = (p.embed_dim / heads) as u64;
        let buffers = ple::derive(p, vocab, ple_index, ple::RELEASE_HASH_SALT);
        let rows = buffers.padded_rows(p.make_ngram_vocab_size_divisible_by);
        if !rows.is_multiple_of(p.split_ngram_parts as u64) {
            return unsupported(format!("the {rows}-row N-gram table does not split into {} equal shards", p.split_ngram_parts));
        }
        let shard_rows = rows / p.split_ngram_parts as u64;

        let (ple_role, vector) = (Role::Ple, Trainability::Vector);
        let (embed, hc_d) = (p.embed_dim as u64, hc * d);
        self.same(scope, "ple.key_proj.weight", &[hc_d, embed], ple_role, Trainability::Dense);
        self.same(scope, "ple.value_proj.weight", &[d, embed], ple_role, Trainability::Dense);
        for norm in ["norm_conv", "norm_key", "norm_query"] {
            self.same(scope, &format!("ple.{norm}.weight"), &[hc_d], ple_role, vector);
        }
        self.same(scope, "ple.conv1d.weight", &[hc_d, 1, p.conv_kernel_size as u64], ple_role, vector);

        let table = format!("{}.ple.ple_embedding.ngram_embedding", scope.stored);
        let shard_dtype = match self.layout {
            Layout::Bf16 => StoredDtype::Bf16,
            Layout::Fp8 { .. } => StoredDtype::F8E4M3,
        };
        for i in 0..p.split_ngram_parts {
            let stored = format!("{table}.shard_{i}.weight");
            self.stored_tensor(stored.clone(), shard_dtype, vec![shard_rows, head_dim], true);
            let canonical = format!("{}.ple.ngram_embedding.shard_{i}.weight", scope.canonical);
            self.entry(canonical, vec![shard_rows, head_dim], ple_role, scope.site, Trainability::Table, Origin::Stored(stored));
        }
        if matches!(self.layout, Layout::Fp8 { .. }) {
            self.stored_tensor(format!("{table}.weight_scale"), StoredDtype::Bf16, vec![1], true);
        }

        let buffers_stored = format!("{}.ple.ple_embedding", scope.stored);
        let buffer_shapes = [
            (PleBuffer::LayerMultipliers, "layer_multipliers", p.ngram_size as u64),
            (PleBuffer::HeadOffsets, "ngram_heads_offsets", heads as u64),
            (PleBuffer::HeadVocabSizes, "ngram_heads_vocab_sizes", heads as u64),
        ];
        for (kind, leaf, len) in buffer_shapes {
            let stored = format!("{buffers_stored}.{leaf}");
            self.stored_tensor(stored.clone(), StoredDtype::I64, vec![len], false);
            let origin = Origin::Buffer { kind, ple_index, stored };
            self.entry(format!("{}.ple.{leaf}", scope.canonical), vec![len], ple_role, scope.site, Trainability::Buffer, origin);
        }
        Ok(())
    }

    /// One decoder block of the backbone or the MTP head: the gated residuals, the token mixer and the MLP.
    fn block(&mut self, scope: &Scope, mixer: LayerType) -> Result<(), String> {
        self.hyper_connection(scope, "attn_hyper_connection", true);
        match mixer {
            LayerType::LinearAttention => self.linear_attention(scope),
            LayerType::FullAttention => self.full_attention(scope),
        }
        self.hyper_connection(scope, "mlp_hyper_connection", true);
        self.mlp(scope)
    }

    fn vision(&mut self, v: &VisionConfig, out_hidden: u64) -> Result<(), String> {
        if !v.deepstack_visual_indexes.is_empty() {
            return unsupported("deepstack visual mergers are not part of any known release");
        }
        let scope = Scope { stored: "model.visual".into(), canonical: "visual".into(), site: Site::Vision };
        let (hid, inter) = (v.hidden_size as u64, v.intermediate_size as u64);
        let merged = hid * (v.spatial_merge_size * v.spatial_merge_size) as u64;
        let (role, dense, vector) = (Role::Vision, Trainability::Dense, Trainability::Vector);
        let patch = [hid, v.in_channels as u64, v.temporal_patch_size as u64, v.patch_size as u64, v.patch_size as u64];
        self.same(&scope, "patch_embed.proj.weight", &patch, role, dense);
        self.same(&scope, "patch_embed.proj.bias", &[hid], role, vector);
        self.same(&scope, "pos_embed.weight", &[v.num_position_embeddings as u64, hid], role, Trainability::Embedding);
        for i in 0..v.depth {
            let p = format!("blocks.{i}");
            for (leaf, shape, train) in [
                ("attn.qkv.weight", vec![3 * hid, hid], dense),
                ("attn.qkv.bias", vec![3 * hid], vector),
                ("attn.proj.weight", vec![hid, hid], dense),
                ("attn.proj.bias", vec![hid], vector),
                ("mlp.linear_fc1.weight", vec![inter, hid], dense),
                ("mlp.linear_fc1.bias", vec![inter], vector),
                ("mlp.linear_fc2.weight", vec![hid, inter], dense),
                ("mlp.linear_fc2.bias", vec![hid], vector),
                ("norm1.weight", vec![hid], vector),
                ("norm1.bias", vec![hid], vector),
                ("norm2.weight", vec![hid], vector),
                ("norm2.bias", vec![hid], vector),
            ] {
                self.same(&scope, &format!("{p}.{leaf}"), &shape, role, train);
            }
        }
        for (leaf, shape, train) in [
            ("merger.norm.weight", vec![hid], vector),
            ("merger.norm.bias", vec![hid], vector),
            ("merger.linear_fc1.weight", vec![merged, merged], dense),
            ("merger.linear_fc1.bias", vec![merged], vector),
            ("merger.linear_fc2.weight", vec![out_hidden, merged], dense),
            ("merger.linear_fc2.bias", vec![out_hidden], vector),
        ] {
            self.same(&scope, leaf, &shape, role, train);
        }
        Ok(())
    }
}

impl Manifest {
    /// The manifest `cfg` implies for a release stored as `layout`.
    pub fn from_config(cfg: &Qwen4Config, layout: Layout) -> Result<Manifest, String> {
        let t = &cfg.text;
        if !t.mtp.hybrid {
            return unsupported("a non-hybrid MTP block has no known tensor layout");
        }
        if t.mtp.use_dedicated_embeddings {
            return unsupported("an MTP head with dedicated embeddings has no known tensor layout");
        }
        if let Layout::Fp8 { block: 0 } = layout {
            return unsupported("an FP8 scale block of 0");
        }
        let mut b = Builder { text: t, layout, entries: Vec::new(), stored: Vec::new() };
        let (vocab, d) = (t.vocab_size as u64, t.hidden_size as u64);

        let tok = "model.language_model.embed_tokens.weight";
        b.stored_tensor(tok.into(), StoredDtype::Bf16, vec![vocab, d], true);
        b.entry("tok.weight".into(), vec![vocab, d], Role::Embed, Site::Global, Trainability::Embedding, Origin::Stored(tok.into()));
        if !t.tie_word_embeddings {
            b.stored_tensor("lm_head.weight".into(), StoredDtype::Bf16, vec![vocab, d], true);
            b.entry("lm_head.weight".into(), vec![vocab, d], Role::Head, Site::Global, Trainability::Embedding, Origin::Stored("lm_head.weight".into()));
        }
        let mixer = Scope { stored: "model.language_model".into(), canonical: String::new(), site: Site::Global };
        b.hyper_connection(&mixer, "hyper_connection_mixer", false);

        for l in 0..t.num_hidden_layers {
            let scope = Scope { stored: format!("model.language_model.layers.{l}"), canonical: format!("blocks.{l}"), site: Site::Layer(l as u32) };
            b.block(&scope, t.layer_types[l])?;
            if let Some(k) = t.ple.layers.iter().position(|&p| p == l) {
                b.ple(&scope, k, t.vocab_size)?;
            }
        }

        let mtp = Scope { stored: "mtp".into(), canonical: "mtp".into(), site: Site::Mtp };
        for leaf in ["fc_embedding", "fc_hidden"] {
            b.same(&mtp, &format!("{leaf}.weight"), &[d, d], Role::Mtp, Trainability::Dense);
        }
        b.same(&mtp, "pre_fc_norm_embedding.weight", &[d], Role::Mtp, Trainability::Vector);
        b.same(&mtp, "pre_fc_norm_hidden.weight", &[d * t.hc.count as u64], Role::Mtp, Trainability::Vector);
        b.hyper_connection(&mtp, "hyper_connection_mixer", false);
        for (i, ty) in t.mtp.layer_types.iter().enumerate() {
            let scope = Scope { stored: format!("mtp.layers.{i}"), canonical: format!("mtp.blocks.{i}"), site: Site::MtpLayer(i as u32) };
            b.block(&scope, *ty)?;
        }

        if let Some(v) = &cfg.vision {
            b.vision(v, v.out_hidden_size as u64)?;
        }

        let entry_of: HashMap<String, usize> = b.entries.iter().enumerate().map(|(i, e)| (e.canonical.clone(), i)).collect();
        if entry_of.len() != b.entries.len() {
            return unsupported("two parameters share a canonical name");
        }
        let mut seen = std::collections::HashSet::with_capacity(b.stored.len());
        if let Some(dup) = b.stored.iter().find(|s| !seen.insert(s.name.as_str())) {
            return unsupported(format!("{} is declared twice", dup.name));
        }
        Ok(Manifest { layout, entries: b.entries, stored: b.stored, entry_of })
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Every parameter, in model order.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Every tensor the release stores, scales and buffers included.
    pub fn stored(&self) -> &[StoredTensor] {
        &self.stored
    }

    pub fn entry(&self, canonical: &str) -> Option<&Entry> {
        self.entry_of.get(canonical).map(|&i| &self.entries[i])
    }
}
