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

use std::collections::BTreeMap;

use checkpoint::gguf::MmapGguf;
use gguf::GdnHeadOrder;

use super::plan::{plan, Plan, Source, TensorInfo, PLE_TABLE, PLE_TABLE_SCALE};
use super::{config_from_gguf, ArtifactKind, GgufError};
use crate::config::Qwen4Config;
use crate::weights::Weights;

/// An opened text-model GGUF (every part of a split release).
pub struct GgufSource {
    mg: MmapGguf,
    config: Qwen4Config,
    sources: BTreeMap<String, Source>,
    order: GdnHeadOrder,
    /// Elements per row of the N-gram table.
    ple_row_len: usize,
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
        Ok(GgufSource { mg, config, sources, order, ple_row_len: ple_table.map_or(0, |[_, row_len]| row_len) })
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    fn source(&self, name: &str) -> Result<&Source, String> {
        self.sources.get(name).ok_or_else(|| format!("{name} is not served"))
    }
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
}
