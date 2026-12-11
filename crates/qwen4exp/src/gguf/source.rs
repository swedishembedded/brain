// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for running checkpoints far larger than host memory from the bytes they are
// stored in for its clients. If your team needs expertise in model porting and inference engineering then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The text model of a GGUF release as [`Weights`]: canonical tensors decoded from the encoding they are stored in, on
//! each read, never held.
//!
//! A read decodes only the quantization blocks of the elements asked for (`MmapGguf::tensor_range`), so a forward
//! touches the routed experts it selects and the embedding rows of its tokens. The N-gram table is read a row at a
//! time (`MmapGguf::tensor_rows`) and never materialized: at 160 million rows it is the largest tensor of the file.
//!
//! The Gated DeltaNet leaves are the exception to range reads. Their value heads are stored group-major, so a range
//! of the canonical tensor is not a range of the stored one; such a leaf is decoded whole, put in canonical order
//! ([`gguf::GdnHeadOrder::fix`]) and sliced. They are the smallest matrices of a layer.
//!
//! For a device load the same tensors are lent in their blocks ([`Weights::stored`]): a remapped view of the file
//! under canonical names (a merged tensor's parts as element slices, each layer's expert stack also whole under
//! [`expert_bank_name`]) behind the value-head fix, so a Q4_K bank, a Q8_0 or a BF16 linear reaches the device as the
//! file stores it.

use std::collections::{BTreeMap, HashMap, HashSet};

use checkpoint::gguf::{GgmlType, MmapGguf};
use checkpoint::remap::{Fetch, RemapSource};
use checkpoint::TensorSource;
use gguf::{GdnFixSource, GdnHeadOrder};
use gpu_core::select::Dtype;

use super::plan::{plan, Plan, Source, TensorInfo, PLE_TABLE, PLE_TABLE_SCALE};
use super::{config_from_gguf, ArtifactKind, GgufError};
use crate::config::Qwen4Config;
use crate::weights::{expert_bank_name, Weights};

/// The routed expert projections, each stored as one stack per layer.
const EXPERT_PROJECTIONS: [&str; 3] = ["gate", "up", "down"];

/// An opened text-model GGUF (every part of a split release).
pub struct GgufSource {
    mg: MmapGguf,
    config: Qwen4Config,
    sources: BTreeMap<String, Source>,
    order: GdnHeadOrder,
    /// Elements per row of the N-gram table.
    ple_row_len: usize,
    /// What the stored view reads for each canonical name and expert bank.
    fetches: HashMap<String, Fetch>,
    /// Each layer's expert stack of a projection ([`expert_bank_name`]) and the tensor that holds it.
    banks: BTreeMap<String, String>,
    /// The canonical names and banks whose blocks the stored view lends as the file stores them, worked out once at
    /// open: building the view copies the whole fetch plan, which a per-tensor tier query must not do.
    lent: HashSet<String>,
}

impl GgufSource {
    /// Open the release file at `path` (any one part of a split file) and check it against the configuration its
    /// metadata describes, in both directions.
    pub fn open(path: &str) -> Result<GgufSource, GgufError> {
        let mg = MmapGguf::open(path).map_err(GgufError::Open)?;
        match ArtifactKind::of_kv(mg.kv())? {
            ArtifactKind::Text => {}
            found => return Err(GgufError::WrongArtifact { found }),
        }
        let config = config_from_gguf(&mg)?;
        let tensors = mg
            .names()
            .iter()
            .map(|name| {
                let (_, ty) = mg.raw_tensor_bytes(name).ok_or_else(|| GgufError::Read(format!("{name} has no data")))?;
                let ty = checkpoint::gguf::GgmlType::from_id(ty).ok_or_else(|| GgufError::Read(format!("{name} is stored in ggml type {ty}, which has no decoder")))?;
                Ok(TensorInfo { name: name.clone(), shape: mg.shape(name).unwrap_or_default().to_vec(), ty })
            })
            .collect::<Result<Vec<_>, GgufError>>()?;
        let Plan { sources, ple_table, .. } = plan(&config, &tensors)?;

        let g = &config.text.gdn;
        let order = GdnHeadOrder {
            num_k_heads: g.num_key_heads,
            group: g.num_value_heads / g.num_key_heads,
            head_dim: g.value_head_dim,
            key_dim: g.num_key_heads * g.key_head_dim,
            d_model: config.text.hidden_size,
            conv_kernel: g.conv_kernel_dim,
        };
        let banks = expert_banks(&config, &sources);
        let fetches = fetch_plan(&mg, &sources, &banks);
        let lent = {
            let view = GdnFixSource::new(RemapSource::new(&mg, fetches.clone()), order);
            fetches.keys().filter(|name| view.raw_block_layout(name).is_some()).cloned().collect()
        };
        Ok(GgufSource { mg, config, sources, order, ple_row_len: ple_table.map_or(0, |[_, row_len]| row_len), fetches, banks, lent })
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// The `config.json` document the metadata describes ([`super::config_json_from_gguf`]).
    pub fn config_json(&self) -> Result<serde_json::Value, GgufError> {
        super::config_json_from_gguf(&self.mg)
    }

    /// The vocabulary embedded in the file.
    pub fn tokenizer(&self) -> Result<data::qwen_tokenizer::QwenBpe, String> {
        let embedded = self.mg.tokenizer().ok_or("qwen4exp gguf: the file carries no embedded tokenizer (tokenizer.ggml.*)")?;
        data::qwen_tokenizer::QwenBpe::from_gguf(&embedded)
    }

    /// The chat template embedded in the file, with the release's own record encoder
    /// ([`crate::encoding::RecordEncoder`]).
    pub fn chat_template(&self) -> Result<data::chat_template::ChatTemplate, String> {
        let embedded = self.mg.tokenizer().ok_or("qwen4exp gguf: the file carries no embedded tokenizer (tokenizer.ggml.*)")?;
        let template = data::chat_template::ChatTemplate::from_gguf(&embedded).map_err(|e| format!("qwen4exp gguf: {e}"))?;
        Ok(template.with_encoder(std::sync::Arc::new(crate::encoding::RecordEncoder)))
    }

    fn source(&self, name: &str) -> Result<&Source, String> {
        self.sources.get(name).ok_or_else(|| format!("{name} is not served"))
    }

    /// The GGUF tensor that holds canonical tensor or expert bank `name`.
    fn holder(&self, name: &str) -> Result<&str, String> {
        match self.banks.get(name) {
            Some(tensor) => Ok(tensor),
            None => self.source(name).map(|s| s.tensor.as_str()),
        }
    }
}

/// Each layer's routed experts of a projection, when one tensor holds exactly that layer's whole stack (the release's
/// `ffn_*_exps`): the bank name and the tensor.
fn expert_banks(cfg: &Qwen4Config, sources: &BTreeMap<String, Source>) -> BTreeMap<String, String> {
    let experts = cfg.text.moe.num_experts;
    let mut banks = BTreeMap::new();
    for layer in 0..cfg.text.num_hidden_layers {
        for proj in EXPERT_PROJECTIONS {
            let part = |e: usize| sources.get(&format!("blocks.{layer}.mlp.experts.{e}.{proj}.weight"));
            let (Some(first), Some(last)) = (part(0), part(experts - 1)) else { continue };
            let one = first.elems.end - first.elems.start;
            let stacked = (0..experts).all(|e| part(e).is_some_and(|s| s.tensor == first.tensor && s.elems.start == e as u64 * one && s.elems.end == (e as u64 + 1) * one));
            if stacked && first.elems.start == 0 && last.elems.end == experts as u64 * one {
                banks.insert(expert_bank_name(layer, proj), first.tensor.clone());
            }
        }
    }
    banks
}

/// What the stored view reads for each canonical name: a parameter that fills its tensor is the tensor, a part of a
/// merged one is its element slice, an expert bank is its whole stack.
fn fetch_plan(mg: &MmapGguf, sources: &BTreeMap<String, Source>, banks: &BTreeMap<String, String>) -> HashMap<String, Fetch> {
    let mut fetches: HashMap<String, Fetch> = HashMap::with_capacity(sources.len() + banks.len());
    for (canonical, s) in sources {
        let whole = s.elems.start == 0 && mg.numel(&s.tensor) == Some((s.elems.end - s.elems.start) as usize);
        let fetch = if whole { Fetch::Whole(s.tensor.clone()) } else { Fetch::Slice { name: s.tensor.clone(), start: s.elems.start as usize, len: (s.elems.end - s.elems.start) as usize } };
        fetches.insert(canonical.clone(), fetch);
    }
    fetches.extend(banks.iter().map(|(bank, tensor)| (bank.clone(), Fetch::Whole(tensor.clone()))));
    fetches
}

impl Weights for GgufSource {
    fn numel(&self, name: &str) -> Result<u64, String> {
        let s = self.source(name)?;
        Ok(s.elems.end - s.elems.start)
    }

    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
        let s = self.source(name)?;
        let total = s.elems.end - s.elems.start;
        if start.checked_add(len).is_none_or(|end| end > total) {
            return Err(format!("{name}: elements {start}..{} of {total}", start.saturating_add(len)));
        }
        let decode = |from: u64, n: u64| -> Result<Vec<f32>, String> {
            self.mg.tensor_range(&s.tensor, from as usize, n as usize).ok_or_else(|| format!("{name}: {} elements {from}..{} are not readable", s.tensor, from + n))?
        };
        match s.fix {
            None => decode(s.elems.start + start, len),
            Some(leaf) => {
                let canonical = self.order.fix(leaf, name, &decode(s.elems.start, total)?)?;
                Ok(canonical[start as usize..(start + len) as usize].to_vec())
            }
        }
    }

    fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
        if self.config.text.ple.layers != [layer] {
            return Err(format!("layer {layer} has no N-gram table"));
        }
        let rows: Vec<usize> = rows.iter().map(|&r| r as usize).collect();
        let mut decoded = self
            .mg
            .tensor_rows(PLE_TABLE, &rows, self.ple_row_len)
            .ok_or_else(|| format!("a row of {rows:?} is outside the N-gram table"))??;
        if let Some(scale) = self.mg.tensor(PLE_TABLE_SCALE) {
            let scale = scale?;
            decoded.iter_mut().for_each(|v| *v *= scale[0]);
        }
        Ok(decoded)
    }

    /// The file under canonical names, the Gated DeltaNet leaves in canonical head order.
    fn stored(&self) -> Option<Box<dyn TensorSource + '_>> {
        Some(Box::new(GdnFixSource::new(RemapSource::new(&self.mg, self.fetches.clone()), self.order)))
    }

    /// Floats at their own width; a block format at the tier [`gguf::held_tier`] names for it when the view lends its
    /// blocks, at int8 when it does not (a Gated DeltaNet leaf whose head fix moves values inside a block, which no
    /// tensor of the release is).
    fn stored_tier(&self, name: &str) -> Result<Dtype, String> {
        let tensor = self.holder(name)?;
        let (_, ty) = self.mg.raw_tensor_bytes(tensor).ok_or_else(|| format!("{tensor} has no data"))?;
        let ty = GgmlType::from_id(ty).ok_or_else(|| format!("{tensor} is stored in ggml type {ty}, which has no decoder"))?;
        Ok(match ty {
            GgmlType::F32 => Dtype::F32,
            GgmlType::F16 => Dtype::F16,
            GgmlType::BF16 => Dtype::BF16,
            _ if self.lent.contains(name) => gguf::held_tier(ty),
            _ => Dtype::I8,
        })
    }
}
