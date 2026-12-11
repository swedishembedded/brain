// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for long-context attention whose cost is set by a token budget for its
// clients. If your team needs expertise in model porting and inference engineering then you can procure our services
// by sending an email to info@swedishembedded.com.

//! One Qwen Sparse Attention token mixer of Qwen4 (`Qwen4MoeTextAttention`): the projections around
//! `model::qsa`'s cached attention. The rotary rows are the text-only M-RoPE: with the three position axes equal, the
//! interleaved sections all read the same position, so the table is the plain one over the partial rotary width.

use model::hostmath::linear_rows;
use model::qsa::{QsaCache, QsaNorms, QsaRows, QsaShape};
use model::rope_scaling::base_inv_freq;
use model::rope_table::{inv_freq_rows, RopeTable};

use crate::config::TextConfig;
use crate::trace::Trace;
use crate::weights::{stored_gain, Weights};

/// The geometry and rotary frequencies of a QSA layer of `text`.
pub(crate) struct QsaGeometry {
    hidden: usize,
    shape: QsaShape,
    inv_freq: Vec<f32>,
}

impl QsaGeometry {
    pub(crate) fn new(text: &TextConfig) -> Result<QsaGeometry, String> {
        let shape = QsaShape {
            heads: text.num_attention_heads,
            kv_heads: text.num_key_value_heads,
            head_dim: text.head_dim,
            rope_half: text.rotary_dim() / 2,
            index_heads: text.indexer.n_heads,
            index_head_dim: text.indexer.head_dim,
            ratio: text.indexer.compress_ratio,
            budget: text.indexer.budget,
            eps: text.rms_norm_eps as f32,
        };
        shape.validate()?;
        if text.indexer.kv_heads != 1 {
            return Err(format!("qsa: {} indexer key heads; the indexer has one", text.indexer.kv_heads));
        }
        Ok(QsaGeometry { hidden: text.hidden_size, shape, inv_freq: base_inv_freq(text.rotary_dim() as u32, text.rope.theta as f32) })
    }

    /// The mixer output `[rows, hidden]` of decoder layer `layer` for its input `x [rows, hidden]` at the positions
    /// following what `cache` holds, appending them to it. `rope` holds the rotary row of each of the `rows` positions
    /// when they are not the plain continuation of the cache (image and video rows share positions).
    pub(crate) fn forward(&self, w: &dyn Weights, layer: usize, cache: &mut QsaCache, x: &[f32], rope: Option<&RopeTable>, trace: &mut Trace) -> Result<Vec<f32>, String> {
        let (sh, d) = (&self.shape, self.hidden);
        let rows = x.len() / d;
        let name = |leaf: &str| format!("blocks.{layer}.self_attn.{leaf}");
        let tap = |leaf: &'static str| move || format!("layers.{layer}.self_attn.{leaf}");

        let project = |leaf: &str, out: usize| -> Result<Vec<f32>, String> { Ok(linear_rows(x, &w.tensor(&name(leaf))?, rows, d, out)) };
        let q_full = project("q_proj.weight", sh.q_full_dim())?;
        let k = project("k_proj.weight", sh.kv_dim())?;
        let v = project("v_proj.weight", sh.kv_dim())?;
        // The release's fused `index_qk_proj` is split at import into its query rows and its key rows; stacked again they
        // are the fused projection QSA reads.
        let mut index_qk_w = w.tensor(&name("indexer.q_proj.weight"))?;
        index_qk_w.extend(w.tensor(&name("indexer.k_proj.weight"))?);
        let index_qk = linear_rows(x, &index_qk_w, rows, d, sh.index_qk_dim());
        for (leaf, t) in [("q_proj.out", &q_full), ("k_proj.out", &k), ("v_proj.out", &v), ("indexer.index_qk_proj.out", &index_qk)] {
            trace.put(tap(leaf), t);
        }

        let gains = ["q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight"].map(|leaf| w.tensor(&name(leaf)).map(stored_gain));
        let [q_norm, k_norm, index_q_norm, index_k_norm] = gains;
        let (q_norm, k_norm, index_q_norm, index_k_norm) = (q_norm?, k_norm?, index_q_norm?, index_k_norm?);
        let norms = QsaNorms { q_norm: &q_norm, k_norm: &k_norm, index_q_norm: &index_q_norm, index_k_norm: &index_k_norm };
        let plain;
        let rope = match rope {
            Some(rope) => rope,
            None => {
                plain = inv_freq_rows(&self.inv_freq, cache.len(), rows);
                &plain
            }
        };
        let step = cache.extend(sh, &norms, &QsaRows { q_full: &q_full, k: &k, v: &v, index_qk: &index_qk, cos: &rope.cos, sin: &rope.sin }, rows)?;
        trace.put(tap("o_proj.in"), &step.gated);

        let out = linear_rows(&step.gated, &w.tensor(&name("o_proj.weight"))?, rows, sh.out_dim(), d);
        trace.put(tap("o_proj.out"), &out);
        Ok(out)
    }
}
