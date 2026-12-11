// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for serving quantized checkpoints exactly as their publisher stored them,
// with every tensor accounted for, for its clients. If your team needs expertise in model porting and inference
// engineering then you can procure our services by sending an email to info@swedishembedded.com.

//! The release's multi-token-prediction GGUF (`general.architecture = qwen4exp` with `nextn_predict_layers`) as the
//! canonical `mtp.*` tensors, decoded from the encoding the file stores them in on each read.
//!
//! The file holds one decoder block at index `num_hidden_layers` (`blk.40` in the release: the same leaves as a
//! decoder layer, mapped by the text plan's block-leaf table), its fusion and final mixer under `blk.<n>.nextn.*`, and its
//! own copies of `token_embd` and `output`, which are served as `tok.weight` and `lm_head.weight` (the head shares the
//! target's embedding and head, so the copies are the same matrices). The converter's transformations, undone here:
//!
//! - `nextn.eh_proj` is `[fc_embedding | fc_hidden]` joined along the COLUMNS (`[hidden, 2 * hidden]`): each half is
//!   a column view of every row, not an element range, and a read decodes only the row segments it covers;
//! - `nextn.enorm`, `nextn.hnorm` and `nextn.hc_head_norm` hold their zero-centred gains applied (`1 + w`), which is
//!   how [`Weights`] serves them, so nothing is added;
//! - the gated residuals' `[down; inject]` merges are cut by the canonical sizes, as in the text model.
//!
//! The mapping is checked in both directions against the manifest's MTP entries: a canonical tensor no file tensor
//! holds, a file tensor no canonical tensor claims, and a size mismatch are each refused by name.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use checkpoint::gguf::{GgmlType, MmapGguf};

use crate::config::Qwen4Config;
use crate::gguf::plan::{block_leaf, whole};
use crate::gguf::{ArtifactKind, Class, GgufError, TensorInfo};
use crate::manifest::{Layout, Manifest, Site};
use crate::weights::Weights;

/// Where a canonical tensor of the head lies in the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MtpSource {
    /// A flat element range of `tensor`.
    Elems { tensor: String, elems: Range<u64> },
    /// Columns `cols` of each of the `rows` rows of `tensor`, whose rows are `row_len` long.
    Columns { tensor: String, rows: u64, row_len: u64, cols: Range<u64> },
}

impl MtpSource {
    fn tensor(&self) -> &str {
        match self {
            MtpSource::Elems { tensor, .. } | MtpSource::Columns { tensor, .. } => tensor,
        }
    }
}

/// The canonical parameters a tensor of the MTP file holds, in order, and the elements they need from it.
fn classify(name: &str, cfg: &Qwen4Config, manifest: &Manifest) -> Option<(Vec<(String, MtpSource)>, u64)> {
    let elems = |class: Class| -> Option<(Vec<(String, MtpSource)>, u64)> {
        let Class::Maps { maps, total } = class else { return None };
        Some((maps.into_iter().map(|m| (m.canonical, MtpSource::Elems { tensor: name.to_string(), elems: m.elems })).collect(), total))
    };
    match name {
        "token_embd.weight" => return elems(whole(manifest, "tok.weight".into())),
        "output.weight" => return elems(whole(manifest, "lm_head.weight".into())),
        _ => {}
    }
    let (block, leaf) = name.strip_prefix("blk.")?.split_once('.')?;
    if block.parse::<usize>().ok()? != cfg.text.num_hidden_layers {
        return None;
    }
    let mtp = |leaf: &str| format!("mtp.{leaf}");
    match leaf {
        "nextn.eh_proj.weight" => {
            let d = cfg.text.hidden_size as u64;
            let half = |canonical: &str, cols: Range<u64>| (mtp(canonical), MtpSource::Columns { tensor: name.to_string(), rows: d, row_len: 2 * d, cols });
            manifest.entry(&mtp("fc_embedding.weight"))?;
            manifest.entry(&mtp("fc_hidden.weight"))?;
            Some((vec![half("fc_embedding.weight", 0..d), half("fc_hidden.weight", d..2 * d)], 2 * d * d))
        }
        "nextn.enorm.weight" => elems(whole(manifest, mtp("pre_fc_norm_embedding.weight"))),
        "nextn.hnorm.weight" => elems(whole(manifest, mtp("pre_fc_norm_hidden.weight"))),
        "nextn.hc_head_norm.weight" => elems(whole(manifest, mtp("hyper_connection_mixer.hc_norm.weight"))),
        "nextn.hc_head_down.weight" => elems(whole(manifest, mtp("hyper_connection_mixer.input_mix_weight_down.weight"))),
        "nextn.hc_head_up.weight" => elems(whole(manifest, mtp("hyper_connection_mixer.input_mix_weight_up.weight"))),
        leaf => elems(block_leaf(manifest, cfg, "mtp.blocks.0", leaf)),
    }
}

/// Map every tensor of the MTP file `tensors` onto the head of the text model `cfg` (its `mtp.*` parameters, the
/// embedding and the head) and prove the cover in both directions.
pub fn plan(cfg: &Qwen4Config, tensors: &[TensorInfo]) -> Result<BTreeMap<String, MtpSource>, GgufError> {
    let manifest = Manifest::from_config(cfg, Layout::Bf16).map_err(GgufError::Metadata)?;
    let shared = |c: &str| c == "tok.weight" || c == "lm_head.weight";
    let expected: BTreeSet<&str> = manifest.entries().iter().filter(|e| matches!(e.site, Site::Mtp | Site::MtpLayer(_)) || shared(&e.canonical)).map(|e| e.canonical.as_str()).collect();

    let mut sources = BTreeMap::new();
    let (mut unexpected, mut mismatched) = (Vec::new(), Vec::new());
    for t in tensors {
        let Some((maps, total)) = classify(&t.name, cfg, &manifest) else {
            unexpected.push(t.name.clone());
            continue;
        };
        let numel: u64 = t.shape.iter().map(|&d| d as u64).product();
        if numel != total {
            mismatched.push(format!("{} holds {numel} elements, the head needs {total}", t.name));
        }
        for (canonical, source) in maps {
            if let Some(first) = sources.insert(canonical.clone(), source) {
                mismatched.push(format!("{canonical} is held by both {} and {}", first.tensor(), t.name));
            }
        }
    }
    let mut missing: Vec<String> = expected.iter().filter(|c| !sources.contains_key(**c)).map(|c| c.to_string()).collect();
    unexpected.extend(sources.keys().filter(|c| !expected.contains(c.as_str())).cloned());
    if missing.is_empty() && unexpected.is_empty() && mismatched.is_empty() {
        return Ok(sources);
    }
    for list in [&mut missing, &mut unexpected, &mut mismatched] {
        list.sort();
    }
    Err(GgufError::Coverage { missing, unexpected, mismatched })
}

/// An opened MTP GGUF, serving the head of the text model it was checked against.
pub struct GgufMtpSource {
    mg: MmapGguf,
    sources: BTreeMap<String, MtpSource>,
}

impl GgufMtpSource {
    /// Open the MTP file at `path` as the head of the text model `cfg` describes (the text file's configuration: the
    /// MTP file carries no PLE metadata, so it cannot describe the model alone).
    pub fn open(path: &str, cfg: &Qwen4Config) -> Result<GgufMtpSource, GgufError> {
        let mg = MmapGguf::open(path).map_err(GgufError::Open)?;
        match ArtifactKind::of_kv(mg.kv())? {
            ArtifactKind::Mtp => {}
            found => return Err(GgufError::Metadata(format!("this file is the {found}, not the multi-token-prediction head"))),
        }
        let key = format!("{}.nextn_predict_layers", crate::GGUF_ARCHITECTURE);
        let layers = mg.kv().get(&key).and_then(|v| v.as_u64()).unwrap_or(0);
        if layers != cfg.text.mtp.num_hidden_layers as u64 {
            return Err(GgufError::Metadata(format!("{key} is {layers}, the configuration has {} MTP blocks", cfg.text.mtp.num_hidden_layers)));
        }
        let tensors = mg
            .names()
            .iter()
            .map(|name| {
                let (_, ty) = mg.raw_tensor_bytes(name).ok_or_else(|| GgufError::Read(format!("{name} has no data")))?;
                let ty = GgmlType::from_id(ty).ok_or_else(|| GgufError::Read(format!("{name} is stored in ggml type {ty}, which has no decoder")))?;
                Ok(TensorInfo { name: name.clone(), shape: mg.shape(name).unwrap_or_default().to_vec(), ty })
            })
            .collect::<Result<Vec<_>, GgufError>>()?;
        let sources = plan(cfg, &tensors)?;
        Ok(GgufMtpSource { mg, sources })
    }

    fn source(&self, name: &str) -> Result<&MtpSource, String> {
        self.sources.get(name).ok_or_else(|| format!("{name} is not served by the MTP file"))
    }

    fn decode(&self, name: &str, tensor: &str, from: u64, n: u64) -> Result<Vec<f32>, String> {
        self.mg.tensor_range(tensor, from as usize, n as usize).ok_or_else(|| format!("{name}: {tensor} elements {from}..{} are not readable", from + n))?
    }
}

impl Weights for GgufMtpSource {
    fn numel(&self, name: &str) -> Result<u64, String> {
        Ok(match self.source(name)? {
            MtpSource::Elems { elems, .. } => elems.end - elems.start,
            MtpSource::Columns { rows, cols, .. } => rows * (cols.end - cols.start),
        })
    }

    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
        let total = self.numel(name)?;
        if start.checked_add(len).is_none_or(|end| end > total) {
            return Err(format!("{name}: elements {start}..{} of {total}", start.saturating_add(len)));
        }
        match self.source(name)? {
            MtpSource::Elems { tensor, elems } => self.decode(name, tensor, elems.start + start, len),
            MtpSource::Columns { tensor, row_len, cols, .. } => {
                // Element `i` of the view is column `cols.start + i % width` of row `i / width`; read row segments.
                let width = cols.end - cols.start;
                let mut out = Vec::with_capacity(len as usize);
                let (mut at, end) = (start, start + len);
                while at < end {
                    let (row, col) = (at / width, at % width);
                    let n = (width - col).min(end - at);
                    out.extend(self.decode(name, tensor, row * row_len + cols.start + col, n)?);
                    at += n;
                }
                Ok(out)
            }
        }
    }

    fn ple_rows(&self, layer: usize, _rows: &[u64]) -> Result<Vec<f32>, String> {
        Err(format!("the MTP file holds no N-gram table (asked for layer {layer})"))
    }
}
