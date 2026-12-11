// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for importing third-party quantized checkpoints with every tensor
// accounted for, in both directions, for its clients. If your team needs expertise in model porting and inference
// engineering then you can procure our services by sending an email to info@swedishembedded.com.

//! Which GGUF tensor holds which canonical parameter, and the proof that none is missing or left over.
//!
//! [`classify`] names, for one GGUF tensor, the canonical parameters it holds: the element range of the tensor each
//! occupies and the Gated DeltaNet value-head fix it needs. A merged tensor holds several. [`plan`] classifies a
//! whole file and checks it against the [`Manifest`] the configuration implies, in both directions: a canonical
//! parameter no tensor holds, a tensor no parameter claims (the MTP head and the vision projector are other files of
//! the release, named as such), and a tensor of the wrong size are each refused by name.
//!
//! The leaf vocabulary (`attn_q`, `ssm_a`, `ffn_gate_exps`, ...) is `gguf::leaf`'s, shared with the other
//! llama.cpp importers; what is Qwen4's own is the gated-residual and PLE leaves, the merged weights and the indexer.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

use checkpoint::gguf::GgmlType;
use gguf::leaf::{role, Role};
use gguf::GdnLeaf;

use super::{ArtifactKind, GgufError};
use crate::config::Qwen4Config;
use crate::manifest::{Layout, Manifest, Site, Trainability};
use crate::ple;

/// The one tensor that holds the N-gram table, the checkpoint's shards concatenated.
pub const PLE_TABLE: &str = "per_layer_token_embd.weight";
/// The per-tensor scale of an FP8-sourced table, applied to every decoded row.
pub const PLE_TABLE_SCALE: &str = "per_layer_token_embd.scale";

/// One tensor of the file: its name, shape in torch order and encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub ty: GgmlType,
}

impl TensorInfo {
    fn numel(&self) -> u64 {
        self.shape.iter().map(|&d| d as u64).product()
    }
}

/// A canonical parameter and where in a GGUF tensor it lies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mapping {
    pub canonical: String,
    /// The flat element range of the GGUF tensor the parameter occupies.
    pub elems: Range<u64>,
}

/// What a GGUF tensor is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Class {
    /// Holds these canonical parameters, in order and without gaps, `total` elements in all.
    Maps { maps: Vec<Mapping>, total: u64 },
    /// The N-gram table.
    PleTable,
    /// The N-gram table's scale.
    PleTableScale,
    /// Not a tensor of the text model.
    Unknown,
}

/// Where a canonical parameter is read from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    /// The GGUF tensor.
    pub tensor: String,
    /// The elements of it the parameter occupies.
    pub elems: Range<u64>,
    /// The value-head fix the parameter needs after decoding (`None` for all but the Gated DeltaNet leaves).
    pub fix: Option<GdnLeaf>,
}

/// A file's tensors mapped onto the canonical parameters of the text model.
#[derive(Clone, Debug)]
pub struct Plan {
    pub sources: BTreeMap<String, Source>,
    /// `[rows, row_len]` of the N-gram table, when the model has one.
    pub ple_table: Option<[usize; 2]>,
    /// The table carries a per-tensor scale.
    pub ple_scale: bool,
}

/// The release file a tensor name belongs to when it is not the text model's, going by llama.cpp's layout: blocks past
/// the decoder depth are the MTP head's, `v.*` and `mm.*` the projector's.
pub fn artifact_of_tensor(name: &str, text_layers: usize) -> Option<ArtifactKind> {
    if name.starts_with("v.") || name.starts_with("mm.") {
        return Some(ArtifactKind::Mmproj);
    }
    let block: usize = name.strip_prefix("blk.")?.split('.').next()?.parse().ok()?;
    (block >= text_layers).then_some(ArtifactKind::Mtp)
}

/// One parameter taking the whole tensor.
pub(crate) fn whole(manifest: &Manifest, canonical: String) -> Class {
    parts(manifest, [canonical])
}

/// Consecutive parameters filling one tensor, in order. `Unknown` when the manifest has no such parameter (a tensor
/// of the wrong layer type, for one).
fn parts(manifest: &Manifest, canonicals: impl IntoIterator<Item = String>) -> Class {
    let mut maps = Vec::new();
    let mut total = 0;
    for canonical in canonicals {
        let Some(entry) = manifest.entry(&canonical) else { return Class::Unknown };
        maps.push(Mapping { canonical, elems: total..total + entry.numel() });
        total += entry.numel();
    }
    Class::Maps { maps, total }
}

/// The parameters of one tensor of the decoder block whose canonical names start with `block` (`blocks.3`, or
/// `mtp.blocks.0` for the multi-token-prediction head's), by the leaf's spelling.
pub(crate) fn block_leaf(manifest: &Manifest, cfg: &Qwen4Config, block: &str, leaf: &str) -> Class {
    let p = |s: &str| format!("{block}.{s}");
    let residual = |which: &str, leaf: &str| p(&format!("{which}_hyper_connection.{leaf}"));
    let (attn, mlp) = (|leaf: &str| residual("attn", leaf), |leaf: &str| residual("mlp", leaf));
    let experts = |proj: &str| {
        let e = cfg.text.moe.num_experts;
        parts(manifest, (0..e).map(|x| p(&format!("mlp.experts.{x}.{proj}.weight"))))
    };
    match leaf {
        "hc_attn_norm.weight" => whole(manifest, attn("hc_norm.weight")),
        "hc_attn_up.weight" => whole(manifest, attn("input_mix_weight_up.weight")),
        "hc_attn_down.weight" => whole(manifest, attn("input_mix_weight_down.weight")),
        "hc_attn_inject.weight" => whole(manifest, attn("block_inject_weight.weight")),
        "hc_attn_down_inject.weight" => parts(manifest, [attn("input_mix_weight_down.weight"), attn("block_inject_weight.weight")]),
        "hc_ffn_norm.weight" => whole(manifest, mlp("hc_norm.weight")),
        "hc_ffn_up.weight" => whole(manifest, mlp("input_mix_weight_up.weight")),
        "hc_ffn_down.weight" => whole(manifest, mlp("input_mix_weight_down.weight")),
        "hc_ffn_inject.weight" => whole(manifest, mlp("block_inject_weight.weight")),
        "hc_ffn_down_inject.weight" => parts(manifest, [mlp("input_mix_weight_down.weight"), mlp("block_inject_weight.weight")]),
        "indexer.q_proj.weight" => whole(manifest, p("self_attn.indexer.q_proj.weight")),
        "indexer.k_proj.weight" => whole(manifest, p("self_attn.indexer.k_proj.weight")),
        "indexer.q_norm.weight" => whole(manifest, p("self_attn.indexer.q_layernorm.weight")),
        "indexer.k_norm.weight" => whole(manifest, p("self_attn.indexer.k_layernorm.weight")),
        "attn_qkv_gate.weight" => parts(manifest, [p("linear_attn.in_proj_qkv.weight"), p("linear_attn.in_proj_z.weight")]),
        "ssm_beta_alpha.weight" => parts(manifest, [p("linear_attn.in_proj_b.weight"), p("linear_attn.in_proj_a.weight")]),
        "ple_key.weight" => whole(manifest, p("ple.key_proj.weight")),
        "ple_value.weight" => whole(manifest, p("ple.value_proj.weight")),
        "ple_norm_key.weight" => whole(manifest, p("ple.norm_key.weight")),
        "ple_norm_query.weight" => whole(manifest, p("ple.norm_query.weight")),
        "ple_norm_conv.weight" => whole(manifest, p("ple.norm_conv.weight")),
        "ple_conv1d.weight" => whole(manifest, p("ple.conv1d.weight")),
        other => match role(other) {
            Some(Role::AttnQ) => whole(manifest, p("self_attn.q_proj.weight")),
            Some(Role::AttnK) => whole(manifest, p("self_attn.k_proj.weight")),
            Some(Role::AttnV) => whole(manifest, p("self_attn.v_proj.weight")),
            Some(Role::AttnOutput) => whole(manifest, p("self_attn.o_proj.weight")),
            Some(Role::AttnQNorm) => whole(manifest, p("self_attn.q_norm.weight")),
            Some(Role::AttnKNorm) => whole(manifest, p("self_attn.k_norm.weight")),
            Some(Role::AttnQkv) => whole(manifest, p("linear_attn.in_proj_qkv.weight")),
            Some(Role::AttnGate) => whole(manifest, p("linear_attn.in_proj_z.weight")),
            Some(Role::SsmAlpha) => whole(manifest, p("linear_attn.in_proj_a.weight")),
            Some(Role::SsmBeta) => whole(manifest, p("linear_attn.in_proj_b.weight")),
            Some(Role::SsmConv1d) => whole(manifest, p("linear_attn.conv1d.weight")),
            Some(Role::SsmA) => whole(manifest, p("linear_attn.A_log")),
            Some(Role::SsmDtBias) => whole(manifest, p("linear_attn.dt_bias")),
            Some(Role::SsmNorm) => whole(manifest, p("linear_attn.norm.weight")),
            Some(Role::SsmOut) => whole(manifest, p("linear_attn.out_proj.weight")),
            Some(Role::FfnGateInp) => whole(manifest, p("mlp.router.weight")),
            Some(Role::FfnGateInpShexp) => whole(manifest, p("mlp.shared_expert_gate.weight")),
            Some(Role::FfnGateShexp) => whole(manifest, p("mlp.shared_expert.gate.weight")),
            Some(Role::FfnUpShexp) => whole(manifest, p("mlp.shared_expert.up.weight")),
            Some(Role::FfnDownShexp) => whole(manifest, p("mlp.shared_expert.down.weight")),
            Some(Role::FfnGateExps) => experts("gate"),
            Some(Role::FfnUpExps) => experts("up"),
            Some(Role::FfnDownExps) => experts("down"),
            // The gated residuals replace both pre-norms, and a Qwen4 layer has no dense FFN.
            _ => Class::Unknown,
        },
    }
}

/// What GGUF tensor `name` is, for the text model `cfg` describes. `manifest` is the canonical manifest of `cfg`.
pub fn classify(name: &str, cfg: &Qwen4Config, manifest: &Manifest) -> Class {
    let mixer = |leaf: &str| format!("hyper_connection_mixer.{leaf}");
    match name {
        "token_embd.weight" => whole(manifest, "tok.weight".into()),
        "output.weight" => whole(manifest, "lm_head.weight".into()),
        "output_hc_norm.weight" => whole(manifest, mixer("hc_norm.weight")),
        "output_hc_down.weight" => whole(manifest, mixer("input_mix_weight_down.weight")),
        "output_hc_up.weight" => whole(manifest, mixer("input_mix_weight_up.weight")),
        PLE_TABLE => Class::PleTable,
        PLE_TABLE_SCALE => Class::PleTableScale,
        _ => {
            let Some((layer, leaf)) = name.strip_prefix("blk.").and_then(|rest| rest.split_once('.')) else { return Class::Unknown };
            match layer.parse::<usize>() {
                Ok(layer) if layer < cfg.text.num_hidden_layers => block_leaf(manifest, cfg, &format!("blocks.{layer}"), leaf),
                _ => Class::Unknown,
            }
        }
    }
}

/// Map every tensor of the text-model file `tensors` onto the canonical parameters of `cfg` and prove the cover.
///
/// The parameters expected are the manifest's decoder and head (not the MTP head and the vision tower, which are
/// files of their own) minus the PLE integer buffers, which the configuration derives, and the PLE shards, which are
/// the one table tensor here.
pub fn plan(cfg: &Qwen4Config, tensors: &[TensorInfo]) -> Result<Plan, GgufError> {
    let manifest = Manifest::from_config(cfg, Layout::Bf16).map_err(GgufError::Metadata)?;
    let in_scope = |site: Site| matches!(site, Site::Global | Site::Layer(_));
    let expected: BTreeSet<&str> =
        manifest.entries().iter().filter(|e| in_scope(e.site) && !matches!(e.trainability, Trainability::Buffer | Trainability::Table)).map(|e| e.canonical.as_str()).collect();

    let (mut sources, mut claimed): (BTreeMap<String, Source>, HashMap<String, String>) = (BTreeMap::new(), HashMap::new());
    let (mut unexpected, mut mismatched) = (Vec::new(), Vec::new());
    let (mut ple_table, mut ple_scale) = (None, false);
    for t in tensors {
        match classify(&t.name, cfg, &manifest) {
            Class::Maps { maps, total } => {
                if t.numel() != total {
                    mismatched.push(format!("{} holds {} elements, the model needs {total}", t.name, t.numel()));
                }
                for m in maps {
                    let fix = gguf::GdnLeaf::of(&m.canonical);
                    if let Some(first) = claimed.insert(m.canonical.clone(), t.name.clone()) {
                        mismatched.push(format!("{} is held by both {first} and {}", m.canonical, t.name));
                    }
                    sources.insert(m.canonical, Source { tensor: t.name.clone(), elems: m.elems, fix });
                }
            }
            Class::PleTable => {
                let &[rows, row_len] = &t.shape[..] else {
                    mismatched.push(format!("{} is {:?}, expected [rows, row_len]", t.name, t.shape));
                    continue;
                };
                let derived = ple::derive(&cfg.text.ple, cfg.text.vocab_size, 0, ple::RELEASE_HASH_SALT);
                let want = [derived.padded_rows(cfg.text.ple.make_ngram_vocab_size_divisible_by) as usize, cfg.text.ple.embed_dim / ((cfg.text.ple.ngram_size - 1) * cfg.text.ple.heads_per_ngram)];
                if [rows, row_len] != want {
                    mismatched.push(format!("{} is {:?}, the configuration implies {want:?}", t.name, t.shape));
                }
                ple_table = Some([rows, row_len]);
            }
            Class::PleTableScale => {
                if t.numel() != 1 {
                    mismatched.push(format!("{} holds {} elements, expected one", t.name, t.numel()));
                }
                ple_scale = true;
            }
            Class::Unknown => unexpected.push(match artifact_of_tensor(&t.name, cfg.text.num_hidden_layers) {
                Some(kind) => format!("{} (belongs to the {kind})", t.name),
                None => t.name.clone(),
            }),
        }
    }

    let mut missing: Vec<String> = expected.iter().filter(|c| !sources.contains_key(**c)).map(|c| c.to_string()).collect();
    if !cfg.text.ple.layers.is_empty() && ple_table.is_none() {
        missing.push(PLE_TABLE.to_string());
    }
    unexpected.extend(sources.keys().filter(|c| !expected.contains(c.as_str())).cloned());
    if missing.is_empty() && unexpected.is_empty() && mismatched.is_empty() {
        return Ok(Plan { sources, ple_table, ple_scale });
    }
    for list in [&mut missing, &mut unexpected, &mut mismatched] {
        list.sort();
    }
    Err(GgufError::Coverage { missing, unexpected, mismatched })
}
