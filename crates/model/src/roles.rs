// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining language models with
// per-tensor optimizer policies for its clients. If your team needs expertise in
// parameter grouping for large-model training then you can procure our services
// by sending an email to info@swedishembedded.com.

//! Semantic parameter roles: what a tensor IS in its model (an embedding, a head,
//! a hidden matrix, ...), declared by the model's manifest, so an optimizer can
//! give each role its own rule, learning-rate scale and weight decay.
//!
//! Not to be confused with `paramstore::Role`, which says where a tensor is
//! stored (trainable, frozen, offloaded, streamed).

/// What a parameter tensor is in its model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamRole {
    /// A token (or position) embedding table, `[vocab, width]`.
    Embedding,
    /// An output projection to the vocabulary that is not tied to an embedding.
    Head,
    /// A dense hidden-layer matrix (attention and MLP projections).
    HiddenMatrix,
    /// A one-dimensional gain or scale (a norm's weight).
    Vector,
    /// A bias.
    Bias,
    /// A mixture-of-experts router.
    Router,
    /// A routed expert's matrix.
    Expert,
    /// One tensor serving as both the embedding and the head.
    Tied,
}

impl ParamRole {
    pub const ALL: [ParamRole; 8] = [ParamRole::Embedding, ParamRole::Head, ParamRole::HiddenMatrix, ParamRole::Vector, ParamRole::Bias, ParamRole::Router, ParamRole::Expert, ParamRole::Tied];

    /// The role's served name.
    pub fn name(&self) -> &'static str {
        match self {
            ParamRole::Embedding => "embedding",
            ParamRole::Head => "head",
            ParamRole::HiddenMatrix => "hidden_matrix",
            ParamRole::Vector => "vector",
            ParamRole::Bias => "bias",
            ParamRole::Router => "router",
            ParamRole::Expert => "expert",
            ParamRole::Tied => "tied",
        }
    }

    /// Whether a matrix rule (`crate::matopt`) applies to this role by default: the hidden and expert matrices.
    pub fn is_hidden_matrix(&self) -> bool {
        matches!(self, ParamRole::HiddenMatrix | ParamRole::Expert)
    }
}

/// One trainable tensor as its model declares it.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ParamInfo {
    pub name: String,
    /// The tensor's shape, outermost first; a linear weight is `[out, in]`.
    pub shape: Vec<usize>,
    pub role: ParamRole,
}

impl ParamInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// The `[rows, cols]` a matrix rule sees: a 2-D tensor as it is, a stacked `[n, out, in]` bank as `[n * out, in]`.
    pub fn matrix(&self) -> Option<crate::matopt::MatrixShape> {
        match self.shape.as_slice() {
            [rows, cols] => Some(crate::matopt::MatrixShape { rows: *rows, cols: *cols }),
            [n, rows, cols] => Some(crate::matopt::MatrixShape { rows: n * rows, cols: *cols }),
            _ => None,
        }
    }
}

/// What a decoder's manifest says about the tensors a name alone does not settle.
pub struct DecoderNames<'a> {
    /// The token-embedding tensor.
    pub embedding: &'a str,
    /// The untied output head, when the model has one.
    pub head: Option<&'a str>,
    /// Whether the embedding is also the head.
    pub tied: bool,
}

/// A matrix of a decoder's manifest: its name, `[out, in]` shape and role, one of [`ParamRole::HiddenMatrix`],
/// [`ParamRole::Expert`] and [`ParamRole::Router`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matrix {
    pub name: String,
    pub out: usize,
    pub inn: usize,
    pub role: ParamRole,
}

impl Matrix {
    /// A dense hidden-layer matrix.
    pub fn hidden(name: impl Into<String>, out: usize, inn: usize) -> Matrix {
        Matrix { name: name.into(), out, inn, role: ParamRole::HiddenMatrix }
    }
}

/// The roles of a decoder's trainable tensors `(name, numel)` in the model's order: the embedding (or tied
/// embedding) and head as `names` declares them, every matrix of `matrices` in its declared role, every name of
/// `elementwise` (tensors the manifest declares as element-wise state: gains, convolution taps, decay and gate
/// parameters) a bias when it ends in `.bias` and a vector otherwise, and of the rest a name ending in `.bias` a bias
/// and one ending in `.weight` of at most `width` values a vector. A tensor none of these describes, and a matrix
/// declared in a role that is not a matrix's, is refused by name rather than guessed.
pub fn decoder_roles(params: &[(String, usize)], matrices: &[Matrix], elementwise: &[String], names: &DecoderNames<'_>, width: usize) -> Result<Vec<ParamInfo>, String> {
    if let Some(m) = matrices.iter().find(|m| !matches!(m.role, ParamRole::HiddenMatrix | ParamRole::Expert | ParamRole::Router)) {
        return Err(format!("{}: declared a matrix in the role {}, which is not a matrix's", m.name, m.role.name()));
    }
    let matrix: std::collections::BTreeMap<&str, &Matrix> = matrices.iter().map(|m| (m.name.as_str(), m)).collect();
    let elementwise: std::collections::BTreeSet<&str> = elementwise.iter().map(String::as_str).collect();
    params
        .iter()
        .map(|(name, numel)| {
            let (role, shape) = if name == names.embedding {
                (if names.tied { ParamRole::Tied } else { ParamRole::Embedding }, vec![numel / width.max(1), width])
            } else if Some(name.as_str()) == names.head {
                (ParamRole::Head, vec![numel / width.max(1), width])
            } else if let Some(m) = matrix.get(name.as_str()).filter(|m| m.out * m.inn == *numel) {
                (m.role, vec![m.out, m.inn])
            } else if name.ends_with(".bias") {
                (ParamRole::Bias, vec![*numel])
            } else if elementwise.contains(name.as_str()) || (name.ends_with(".weight") && *numel <= width) {
                (ParamRole::Vector, vec![*numel])
            } else {
                return Err(format!("{name}: {numel} values the manifest does not describe (not the embedding, head, a matrix, a bias or element-wise state)"));
            };
            Ok(ParamInfo { name: name.clone(), shape, role })
        })
        .collect()
}
