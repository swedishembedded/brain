// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for long-context attention whose cost is set by a token budget instead of
// the context length for its clients. If your team needs expertise in sparse attention indexers and their numerical
// parity with a reference then you can procure our services by sending an email to info@swedishembedded.com.

//! Qwen Sparse Attention (QSA, Qwen4's `Qwen4MoeTextAttention` with its `Qwen4MoeTextQSAIndexer`), host reference:
//! a gated grouped-query attention whose every query reads only the key groups an indexer selects, for a prefill
//! and for cached single-token decode through one code path.
//!
//! ```text
//! attention   q_full per head [query | gate];  q = rope(rms(query; 1 + q_norm)),  k = rope(rms(k; 1 + k_norm))
//! indexer     index_qk = [iq heads x d | ik x d];  iq = rope(rms(iq; 1 + q_layernorm)) at the query's position
//! pooled key  key_g = rope(rms(mean of raw ik over group g; 1 + k_layernorm)) at the group's FIRST token position
//! score       score[p, g] = sum_h relu(iq_h . key_g) / sqrt(d)            no per-head weights
//! selection   the top budget / ratio of the groups complete at p ((p + 1) / ratio of them), expanded to their
//!             tokens, plus the open group's tokens up to p (always visible, outside the budget)
//! output      softmax(q . k / sqrt(head_dim)) v over the selection, times sigmoid(gate)
//! ```
//!
//! There is no forced local window: a query whose own group is complete sees its own token only when that group is
//! selected. While at most `budget / ratio` groups are complete every complete group is selected, so below
//! `budget + ratio` tokens QSA is dense causal attention.
//!
//! **Ties.** Scores are sums of ReLUs, so a group scores exactly 0 when every head clips and exact ties are real;
//! `torch.topk` leaves their order unspecified. Selection here is [`crate::lightning_index::host::topk_list`]'s rule,
//! the one its device kernels (`index_topk_select`) implement: among equal scores the HIGHER (newer) group wins.
//!
//! **Op boundary.** Every stage is one an existing device op owns, so a kernel replaces it without changing the
//! contract: the scores are `lightning_index_scores` with a constant head weight `1 / sqrt(d)` (the reference divides
//! the summed ReLUs once; scaling each term instead differs by rounding only), the group list is
//! `index_topk_select`/`index_topk_list`, the attention over the expanded list is the [`crate::lsa::Selection`]
//! read that `paged_sparse` serves from a paged cache ([`crate::lsa::sparse_attention`] is its oracle), and the
//! rotations are `rope2d_partial` ([`crate::hostmath::rope2d_partial_rows`]). Only the pooling is new math.
//!
//! **Cache.** [`QsaCache`] holds the rotated keys and the values of every token, the pooled index keys of the
//! complete groups, and the open group's raw index keys with the rotary row of its first token. A token appended to
//! a full open group completes it: the group is pooled once and never rewritten. The reference's cache also keeps a
//! pooled row for the open group (pooled over zero padding); no query can select it, so it is not kept here.
//!
//! Scores are materialised one query row at a time (`(p + 1) / ratio` values), never as a `[rows, groups]` matrix.

use crate::hostmath;
use crate::lightning_index::{host as index_host, IndexerShape, Span};
use crate::hostmath::scalar::Fp;
use crate::lsa::attend::{sparse_attention, AttentionShape};
use crate::lsa::Selection;

/// The geometry of one QSA layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QsaShape {
    /// Query heads (`num_attention_heads`).
    pub heads: usize,
    /// Key/value heads (`num_key_value_heads`).
    pub kv_heads: usize,
    /// Attention head width (`head_dim`).
    pub head_dim: usize,
    /// Half the rotary width (`head_dim * partial_rotary_factor / 2`): the first `2 * rope_half` channels of every
    /// attention and index head rotate, the rest pass through.
    pub rope_half: usize,
    /// Indexer query heads (`indexer_n_heads`); the indexer has one key head.
    pub index_heads: usize,
    /// Indexer head width (`indexer_head_dim`).
    pub index_head_dim: usize,
    /// Tokens per pooled group (`indexer_compress_ratio`).
    pub ratio: usize,
    /// Tokens of complete groups a query reads (`indexer_budget`); `budget / ratio` groups are selected.
    pub budget: usize,
    /// `rms_norm_eps` of every norm of the layer.
    pub eps: f32,
}

impl QsaShape {
    /// The doubled `q_proj` width: per head `[query | gate]`.
    pub fn q_full_dim(&self) -> usize {
        2 * self.heads * self.head_dim
    }

    /// The `k_proj`/`v_proj` width.
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// The attention output width (`o_proj`'s input).
    pub fn out_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    /// The fused `index_qk_proj` width: the query heads, then the one key head.
    pub fn index_qk_dim(&self) -> usize {
        (self.index_heads + 1) * self.index_head_dim
    }

    /// Groups a query selects.
    pub fn group_budget(&self) -> usize {
        self.budget / self.ratio
    }

    /// The widest selection a query can hold: the selected groups' tokens plus the open group's.
    pub fn selection_width(&self) -> usize {
        self.group_budget() * self.ratio + self.ratio - 1
    }

    /// Checks the geometry is one the layer can run.
    pub fn validate(&self) -> Result<(), String> {
        let positive = [
            ("heads", self.heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("index_heads", self.index_heads),
            ("index_head_dim", self.index_head_dim),
            ("ratio", self.ratio),
            ("budget", self.budget),
        ];
        if let Some((name, _)) = positive.iter().find(|(_, v)| *v == 0) {
            return Err(format!("qsa: {name} must be positive"));
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return Err(format!("qsa: {} query heads do not group over {} KV heads", self.heads, self.kv_heads));
        }
        let rot = 2 * self.rope_half;
        if rot > self.head_dim || rot > self.index_head_dim {
            return Err(format!("qsa: rotary width {rot} exceeds a head (attention {}, indexer {})", self.head_dim, self.index_head_dim));
        }
        if !(self.eps.is_finite() && self.eps >= 0.0) {
            return Err(format!("qsa: eps {} must be finite and non-negative", self.eps));
        }
        Ok(())
    }

    /// The indexer geometry [`index_host`] scores and selects with: QSA's `budget / ratio` groups at its ratio. The
    /// rotation happens before scoring and is not the DeepSeek tail rotation `rope_dim` describes, so it is 0.
    fn indexer(&self) -> IndexerShape {
        IndexerShape { heads: self.index_heads as u32, head_dim: self.index_head_dim as u32, rope_dim: 0, topk: self.group_budget() as u32, ratio: self.ratio as u32 }
    }
}

/// The layer's norm gains as stored (each norm scales by `1 + w`).
#[derive(Clone, Copy)]
pub struct QsaNorms<'a> {
    /// `self_attn.q_norm.weight [head_dim]`.
    pub q_norm: &'a [f32],
    /// `self_attn.k_norm.weight [head_dim]`.
    pub k_norm: &'a [f32],
    /// `self_attn.indexer.q_layernorm.weight [index_head_dim]`.
    pub index_q_norm: &'a [f32],
    /// `self_attn.indexer.k_layernorm.weight [index_head_dim]`.
    pub index_k_norm: &'a [f32],
}

/// The projected inputs of `rows` new tokens, row-major, and their rotary rows.
#[derive(Clone, Copy)]
pub struct QsaRows<'a> {
    /// `q_proj` output `[rows, heads * 2 * head_dim]`, per head `[query | gate]`.
    pub q_full: &'a [f32],
    /// `k_proj` output `[rows, kv_heads * head_dim]`.
    pub k: &'a [f32],
    /// `v_proj` output `[rows, kv_heads * head_dim]`.
    pub v: &'a [f32],
    /// `index_qk_proj` output `[rows, (index_heads + 1) * index_head_dim]`.
    pub index_qk: &'a [f32],
    /// The rotary cosines of each token's position `[rows, rope_half]` (the M-RoPE table row of its position).
    pub cos: &'a [f32],
    /// The rotary sines, as `cos`.
    pub sin: &'a [f32],
}

/// What one [`QsaCache::extend`] call produced for its new tokens.
#[derive(Clone, Debug)]
pub struct QsaStep {
    /// Each query's read: absolute token positions, the selected groups' tokens (ascending) then the open group's.
    pub selection: Selection,
    /// The attention output before the gate `[rows, heads * head_dim]`.
    pub attn: Vec<f32>,
    /// The gated output, `o_proj`'s input `[rows, heads * head_dim]`.
    pub gated: Vec<f32>,
}

/// The per-sequence state of one QSA layer.
#[derive(Clone, Debug, Default)]
pub struct QsaCache {
    /// Rotated keys `[len, kv_heads * head_dim]`.
    keys: Vec<f32>,
    /// Values `[len, kv_heads * head_dim]`.
    values: Vec<f32>,
    /// Pooled index keys of the complete groups, normed and rotated `[len / ratio, index_head_dim]`.
    pooled: Vec<f32>,
    /// Raw index keys of the open group `[len % ratio, index_head_dim]`.
    open: Vec<f32>,
    /// The rotary row (`cos` then `sin`, `2 * rope_half`) of the open group's first token; empty with no open group.
    open_rope: Vec<f32>,
    /// Tokens held.
    len: usize,
}

/// The differentiable part of the layer: each query's softmax read of its `selection`, then the sigmoid gate.
/// Returns `(attn, gated)` as [`QsaStep`] holds them. `q` is the normed and rotated query `[rows, heads * head_dim]`,
/// `k` and `v` the cached rows, `gate` the gate half of `q_full`. Generic over the scalar so an `f64` instantiation
/// can be differentiated by finite differences with the selection held fixed; `f32` is the shipped path.
pub fn attend<T: Fp>(sh: &QsaShape, q: &[T], k: &[T], v: &[T], gate: &[T], selection: &Selection) -> Result<(Vec<T>, Vec<T>), String> {
    let shape = AttentionShape { n_heads: sh.heads, n_kv_heads: sh.kv_heads, head_dim: sh.head_dim };
    let scale = T::ONE / T::from_f64(sh.head_dim as f64).sqrt();
    let attn = sparse_attention(q, k, v, shape, scale, selection)?;
    let gated = attn.iter().zip(gate).map(|(&a, &g)| a * (T::ONE / (T::ONE + (-g).exp()))).collect();
    Ok((attn, gated))
}

/// `rms(x; 1 + w)` over rows of `d`.
fn norm_rows(x: &[f32], w: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    let gain: Vec<f32> = w.iter().map(|w| 1.0 + w).collect();
    hostmath::rmsnorm_rows(x, &gain, rows, d, eps)
}

impl QsaCache {
    pub fn new() -> QsaCache {
        QsaCache::default()
    }

    /// Tokens held.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Rotated keys `[len, kv_heads * head_dim]`.
    pub fn keys(&self) -> &[f32] {
        &self.keys
    }

    /// Values `[len, kv_heads * head_dim]`.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Pooled index keys of the complete groups `[len / ratio, index_head_dim]`.
    pub fn pooled_keys(&self) -> &[f32] {
        &self.pooled
    }

    /// Raw index keys of the open group `[len % ratio, index_head_dim]`.
    pub fn open_keys(&self) -> &[f32] {
        &self.open
    }

    /// The rotary row (`cos` then `sin`) the open group will be pooled at; empty with no open group.
    pub fn open_rope(&self) -> &[f32] {
        &self.open_rope
    }

    /// Appends one token's raw index key at the rotary row `(cos, sin)`; a full open group is pooled.
    fn push_index_key(&mut self, sh: &QsaShape, norms: &QsaNorms, key: &[f32], cos: &[f32], sin: &[f32]) {
        let d = sh.index_head_dim;
        if self.open.is_empty() {
            self.open_rope.clear();
            self.open_rope.extend_from_slice(cos);
            self.open_rope.extend_from_slice(sin);
        }
        self.open.extend_from_slice(key);
        if self.open.len() < sh.ratio * d {
            return;
        }
        let mut mean = vec![0f32; d];
        for row in self.open.chunks_exact(d) {
            for (m, v) in mean.iter_mut().zip(row) {
                *m += v;
            }
        }
        for m in &mut mean {
            *m /= sh.ratio as f32;
        }
        let mut pooled = norm_rows(&mean, norms.index_k_norm, 1, d, sh.eps);
        let (c, s) = self.open_rope.split_at(sh.rope_half);
        hostmath::rope2d_partial_rows(&mut pooled, 1, 1, d, sh.rope_half, c, s);
        self.pooled.extend_from_slice(&pooled);
        self.open.clear();
        self.open_rope.clear();
    }

    /// The indexer queries of `rows` tokens: the query heads of `index_qk`, normed and rotated at their own rows.
    pub fn index_queries(sh: &QsaShape, norms: &QsaNorms, index_qk: &[f32], cos: &[f32], sin: &[f32], rows: usize) -> Vec<f32> {
        let (ih, d) = (sh.index_heads, sh.index_head_dim);
        let q: Vec<f32> = index_qk.chunks_exact(sh.index_qk_dim()).take(rows).flat_map(|r| &r[..ih * d]).copied().collect();
        let mut q = norm_rows(&q, norms.index_q_norm, rows * ih, d, sh.eps);
        hostmath::rope2d_partial_rows(&mut q, rows, ih, d, sh.rope_half, cos, sin);
        q
    }

    /// The scores of the groups complete at position `pos` for one query row `[index_heads * index_head_dim]`
    /// (`(pos + 1) / ratio` values). Needs the cache to hold those groups.
    pub fn index_scores(&self, sh: &QsaShape, query: &[f32], pos: usize) -> Vec<f32> {
        let ish = sh.indexer();
        let visible = (pos + 1) / sh.ratio;
        assert!(visible * sh.index_head_dim <= self.pooled.len(), "qsa: position {pos} sees groups the cache has not pooled");
        let weights = vec![1.0 / (sh.index_head_dim as f32).sqrt(); sh.index_heads];
        let span = Span { rows: 1, start: pos as u32, ncols: visible as u32 };
        index_host::scores(&ish, span, query, &self.pooled, &weights)
    }

    /// The token positions a query at `pos` reads, given its group scores ([`Self::index_scores`]): the selected
    /// groups' tokens in ascending order, then the open group's tokens through `pos`.
    pub fn select(sh: &QsaShape, scores: &[f32], pos: usize) -> Vec<i32> {
        let complete = (pos + 1) / sh.ratio;
        assert_eq!(scores.len(), complete, "qsa: one score per complete group");
        let span = Span { rows: 1, start: pos as u32, ncols: complete as u32 };
        let groups = index_host::topk_list(&sh.indexer(), span, 0, scores);
        let mut tokens: Vec<i32> = groups.iter().filter(|&&g| g >= 0).flat_map(|&g| (0..sh.ratio as i32).map(move |o| g * sh.ratio as i32 + o)).collect();
        tokens.extend((complete * sh.ratio..=pos).map(|p| p as i32));
        tokens
    }

    /// Appends `rows` tokens at positions `len..len + rows` and attends each through its selection: a prefill on an
    /// empty cache, one decode step with `rows = 1`, or a chunk of either.
    pub fn extend(&mut self, sh: &QsaShape, norms: &QsaNorms, x: &QsaRows, rows: usize) -> Result<QsaStep, String> {
        sh.validate()?;
        let (hd, half) = (sh.head_dim, sh.rope_half);
        for (name, got, want) in [
            ("q_full", x.q_full.len(), rows * sh.q_full_dim()),
            ("k", x.k.len(), rows * sh.kv_dim()),
            ("v", x.v.len(), rows * sh.kv_dim()),
            ("index_qk", x.index_qk.len(), rows * sh.index_qk_dim()),
            ("cos", x.cos.len(), rows * half),
            ("sin", x.sin.len(), rows * half),
        ] {
            if got != want {
                return Err(format!("qsa: {name} holds {got} values, {rows} rows need {want}"));
            }
        }
        for (name, w, want) in [("q_norm", norms.q_norm, hd), ("k_norm", norms.k_norm, hd), ("index_q_norm", norms.index_q_norm, sh.index_head_dim), ("index_k_norm", norms.index_k_norm, sh.index_head_dim)] {
            if w.len() != want {
                return Err(format!("qsa: {name} holds {} values, not {want}", w.len()));
            }
        }
        let mut query = Vec::with_capacity(rows * sh.out_dim());
        let mut gate = Vec::with_capacity(rows * sh.out_dim());
        for head in x.q_full.chunks_exact(2 * hd) {
            query.extend_from_slice(&head[..hd]);
            gate.extend_from_slice(&head[hd..]);
        }
        let mut q = norm_rows(&query, norms.q_norm, rows * sh.heads, hd, sh.eps);
        hostmath::rope2d_partial_rows(&mut q, rows, sh.heads, hd, half, x.cos, x.sin);
        let mut k = norm_rows(x.k, norms.k_norm, rows * sh.kv_heads, hd, sh.eps);
        hostmath::rope2d_partial_rows(&mut k, rows, sh.kv_heads, hd, half, x.cos, x.sin);
        self.keys.extend_from_slice(&k);
        self.values.extend_from_slice(x.v);

        let selection = self.extend_index(sh, norms, x.index_qk, x.cos, x.sin, rows)?;
        let (attn, gated) = attend(sh, &q, &self.keys, &self.values, &gate, &selection)?;
        Ok(QsaStep { selection, attn, gated })
    }

    /// The indexer half of [`Self::extend`]: appends `rows` tokens' index keys (`index_qk`
    /// `[rows, index_qk_dim]`, rotary rows `cos`/`sin` `[rows, rope_half]`) and returns each new query's selection.
    /// A cache used only through this method holds no attention keys or values: what a trainer that runs the
    /// attention elsewhere needs to replay the forward's selection.
    pub fn extend_index(&mut self, sh: &QsaShape, norms: &QsaNorms, index_qk: &[f32], cos: &[f32], sin: &[f32], rows: usize) -> Result<Selection, String> {
        let (half, id) = (sh.rope_half, sh.index_head_dim);
        if index_qk.len() != rows * sh.index_qk_dim() || cos.len() != rows * half || sin.len() != rows * half {
            return Err(format!("qsa: index_qk ({}), cos ({}) and sin ({}) do not hold {rows} rows", index_qk.len(), cos.len(), sin.len()));
        }
        if norms.index_q_norm.len() != id || norms.index_k_norm.len() != id {
            return Err(format!("qsa: the indexer norms hold {} and {} values, not {id}", norms.index_q_norm.len(), norms.index_k_norm.len()));
        }
        let start = self.len;
        let iq = Self::index_queries(sh, norms, index_qk, cos, sin, rows);
        for (r, qk) in index_qk.chunks_exact(sh.index_qk_dim()).enumerate() {
            let key = &qk[sh.index_heads * id..];
            self.push_index_key(sh, norms, key, &cos[r * half..(r + 1) * half], &sin[r * half..(r + 1) * half]);
        }
        self.len += rows;

        let width = sh.selection_width();
        let mut selection = Selection { width, ids: vec![-1; rows * width], lens: Vec::with_capacity(rows) };
        let iq_row = sh.index_heads * id;
        for r in 0..rows {
            let pos = start + r;
            let scores = self.index_scores(sh, &iq[r * iq_row..(r + 1) * iq_row], pos);
            let tokens = Self::select(sh, &scores, pos);
            selection.ids[r * width..r * width + tokens.len()].copy_from_slice(&tokens);
            selection.lens.push(tokens.len() as u32);
        }
        Ok(selection)
    }
}

#[cfg(test)]
mod tests;
