// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for porting frontier model architectures onto one portable engine without
// silent numeric drift. If your team needs expertise in sparse attention indexers then you can procure our services
// by sending an email to info@swedishembedded.com.

//! The lightning indexer over compressed KV as DeepSeek V4 computes it (`Indexer`, `select_candidate_blocks`;
//! specification `.agents/roadmap/deepseek41.md` section 4.3): which compressed positions each query attends to, as
//! an index LIST (not a dense mask), the same code at prefill (`start = 0`, any number of queries) and at a
//! single-token decode (`rows = 1`, `start` = the query's position).
//!
//! ```text
//! keys (owner), per compressed latent c_j:  k_j = rms(wk · c_j ; k_norm);  k_j[tail] = RoPE(k_j[tail], j·ratio);  FQ4
//! queries:  q = (wq_b · qr).view(heads, head_dim);  q[:, tail] = RoPE(·, t);  FQ4
//! weights:  w = (weights_proj · x) · head_dim^-½ · heads^-½
//! score[s, j] = Σ_h relu(q_h · k_j) · w_h    if j < (start + s + 1) / ratio,  else -inf
//! ```
//!
//! then (two-level, optional) a candidate source keeps each query's top `topk_blocks` blocks of `block_size`
//! positions (block score = its maximum, the block of the newest visible position pinned in) as a mask, and every
//! later index source restricts its own scores to that mask; finally the top `min(topk, ncols)` positions, sorted
//! ascending, with positions the query cannot see yet replaced by `-1` and the rest shifted by `offset` (where the
//! compressed rows start in the attention's concatenated KV; reference `model.py:579-581`).
//!
//! The device path ([`select_steps`]) is the new math: scores with visibility ([`scores_step`]), candidate blocks
//! ([`candidate_step`]), the mask ([`mask_step`]) and the list ([`topk_steps`]). The projections are compositions of
//! shared operations (linear, `rmsnorm`, partial interleaved RoPE, FQ4) that the architecture wires; the host chain
//! ([`host::index_keys`], [`host::index_queries`], [`host::head_weights`]) is their parity reference here.
//!
//! **Dependency:** the FQ4 fake-quant (e2m1 values, UE8M0 power-of-two scale per 32 elements, reference
//! `kernel.py:164-166`) belongs to `model::act_quant` and is not on main yet; the host chain takes it as a
//! [`FakeQuant`] hook (`None` = the reference's fp32 mode, no activation quantization).
//!
//! Ties: torch's `topk` leaves the choice among equal scores unspecified; the kernels rank ties to the HIGHER
//! position, which is what the reference picked on every exact tie in its goldens (all 200 index rows of the tiny
//! configuration; exact ties are real: a score is exactly 0 when every head's relu clips, and fake-quantized keys
//! repeat). Among `-inf` ties (fewer reachable positions than `k`) that picks the highest, unreachable positions,
//! which become `-1`. A position that is reachable but outside the candidate blocks scores `-inf` and is therefore
//! picked only after every unreachable one.
//!
//! Which layer computes which part, and which layers reuse a source's keys, candidates or list, is
//! [`crate::index_share`].

use gpu_core::{DeviceBuffer, Gpu, Step};

use crate::index_share::CandidateRole;

/// The pipelines of this module in the order [`IndexIds::consecutive`] expects them.
pub const KERNELS: [(&str, &str); 5] = [
    ("lightning_index_scores", kernels::LIGHTNING_INDEX_SCORES),
    ("index_candidate_blocks", kernels::INDEX_CANDIDATE_BLOCKS),
    ("index_mask_fill", kernels::INDEX_MASK_FILL),
    ("index_topk_select", kernels::INDEX_TOPK_SELECT),
    ("index_topk_list", kernels::INDEX_TOPK_LIST),
];

/// An indexer's geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexerShape {
    /// Index heads (`index_n_heads`).
    pub heads: u32,
    /// Index head width (`index_head_dim`); the single shared key has the same width.
    pub head_dim: u32,
    /// The rotated tail of each head (`rope_head_dim`): the last `rope_dim` channels.
    pub rope_dim: u32,
    /// Positions kept per query (`index_topk`).
    pub topk: u32,
    /// Tokens per compressed position (the layer's `compress_ratio`, at least 1).
    pub ratio: u32,
}

impl IndexerShape {
    /// The head-weight scale `head_dim^-½ · heads^-½` (`softmax_scale * n_heads**-0.5`).
    pub fn weight_scale(&self) -> f32 {
        (self.head_dim as f32).powf(-0.5) * (self.heads as f32).powf(-0.5)
    }

    /// Compressed positions that exist after `end` tokens: `end / ratio` (the score columns).
    pub fn ncols(&self, end: u32) -> u32 {
        end / self.ratio
    }

    /// Entries per list row: `min(topk, ncols)`.
    pub fn width(&self, ncols: u32) -> u32 {
        self.topk.min(ncols)
    }

    /// The compressed positions query row `s` of a call starting at `start` sees: `(start + s + 1) / ratio`.
    pub fn visible(&self, start: u32, s: u32) -> u32 {
        (start + s + 1) / self.ratio
    }

    fn check(&self) {
        assert!(self.ratio >= 1, "lightning_index: ratio must be at least 1");
        assert!(self.rope_dim <= self.head_dim && self.rope_dim.is_multiple_of(2), "lightning_index: rope_dim {} must be even and at most head_dim {}", self.rope_dim, self.head_dim);
    }
}

/// The two-level selection's first level (`candidate_block_size`, `candidate_topk_blocks`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandidateBlocks {
    pub block_size: u32,
    pub topk_blocks: u32,
}

/// Pipeline indices of [`KERNELS`] in the caller's registered list.
#[derive(Clone, Copy, Debug)]
pub struct IndexIds {
    pub scores: usize,
    pub candidates: usize,
    pub mask: usize,
    pub topk_select: usize,
    pub topk_list: usize,
}

impl IndexIds {
    /// The ids when [`KERNELS`] is registered contiguously from `base`.
    pub fn consecutive(base: usize) -> IndexIds {
        IndexIds { scores: base, candidates: base + 1, mask: base + 2, topk_select: base + 3, topk_list: base + 4 }
    }

    /// The ids resolved by name on `g` (`None` when one is not registered).
    pub fn resolve(g: &Gpu) -> Option<IndexIds> {
        Some(IndexIds {
            scores: g.kernel_index("lightning_index_scores")?,
            candidates: g.kernel_index("index_candidate_blocks")?,
            mask: g.kernel_index("index_mask_fill")?,
            topk_select: g.kernel_index("index_topk_select")?,
            topk_list: g.kernel_index("index_topk_list")?,
        })
    }
}

/// One call's query span: `rows` queries at absolute positions `start..start + rows`, against the `ncols` compressed
/// positions that exist at its end (`sh.ncols(start + rows)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub rows: u32,
    pub start: u32,
    pub ncols: u32,
}

impl Span {
    /// The span of `rows` queries from `start` for an indexer of `sh`.
    pub fn new(sh: &IndexerShape, rows: u32, start: u32) -> Span {
        Span { rows, start, ncols: sh.ncols(start + rows) }
    }
}

/// `score [rows, ncols]` from the rotated, quantized queries `q [rows, heads · head_dim]`, the index keys
/// `keys [>= ncols, head_dim]` and the scaled head weights `w [rows, heads]` (`lightning_index_scores`).
pub fn scores_step(g: &Gpu, ids: &IndexIds, sh: &IndexerShape, sp: Span, q: &DeviceBuffer, keys: &DeviceBuffer, w: &DeviceBuffer, score: &DeviceBuffer) -> Step {
    sh.check();
    g.step(ids.scores, &[q, keys, w, score], &[sp.rows, sh.heads, sh.head_dim, sp.ncols, sh.ratio, sp.start], sp.rows * sp.ncols)
}

/// The candidate source's block mask `cand [rows, ncols]` (1.0 kept, 0.0 not) from its scores
/// (`index_candidate_blocks`).
pub fn candidate_step(g: &Gpu, ids: &IndexIds, sh: &IndexerShape, cb: &CandidateBlocks, sp: Span, score: &DeviceBuffer, cand: &DeviceBuffer) -> Step {
    sh.check();
    assert!(cb.block_size >= 1, "lightning_index: candidate block size must be at least 1");
    let nb = sp.ncols.div_ceil(cb.block_size);
    g.step(ids.candidates, &[score, cand], &[sp.rows, sp.ncols, cb.block_size, cb.topk_blocks, sh.ratio, sp.start], sp.rows * nb)
}

/// A dependent layer's scores restricted to the candidate mask, in place (`index_mask_fill`).
pub fn mask_step(g: &Gpu, ids: &IndexIds, sp: Span, cand: &DeviceBuffer, score: &DeviceBuffer) -> Step {
    g.step(ids.mask, &[cand, score], &[sp.rows * sp.ncols], sp.rows * sp.ncols)
}

/// The index list `idx [rows, width]` (i32 words, `width = min(topk, ncols)`) from the scores, through the membership
/// scratch `sel [rows, ncols]` (`index_topk_select`, `index_topk_list`).
pub fn topk_steps(g: &Gpu, ids: &IndexIds, sh: &IndexerShape, sp: Span, offset: u32, score: &DeviceBuffer, sel: &DeviceBuffer, idx: &DeviceBuffer) -> [Step; 2] {
    sh.check();
    let k = sh.width(sp.ncols);
    [
        g.step(ids.topk_select, &[score, sel], &[sp.rows, sp.ncols, k], sp.rows * sp.ncols),
        g.step(ids.topk_list, &[sel, idx], &[sp.rows, sp.ncols, k, sh.ratio, sp.start, offset], sp.rows),
    ]
}

/// Scratch and outputs of [`select_steps`].
#[derive(Clone, Copy)]
pub struct SelectBufs<'a> {
    /// `[rows, ncols]` scores; after the call the (masked) scores the list was taken from.
    pub score: &'a DeviceBuffer,
    /// `[rows, ncols]` top-k membership scratch.
    pub sel: &'a DeviceBuffer,
    /// `[rows, ncols]` candidate mask: written by a [`CandidateRole::Produce`] layer, read by a
    /// [`CandidateRole::Consume`] one (the source's published mask), unused otherwise.
    pub cand: &'a DeviceBuffer,
    /// `[rows, width]` i32 index list.
    pub idx: &'a DeviceBuffer,
}

/// An index source's whole selection: scores, then the candidate level its role asks for, then the list. Nothing
/// is emitted when no compressed position exists yet (`ncols == 0`: the reference's empty list).
#[allow(clippy::too_many_arguments)]
pub fn select_steps(
    g: &Gpu,
    ids: &IndexIds,
    sh: &IndexerShape,
    cb: Option<&CandidateBlocks>,
    role: CandidateRole,
    sp: Span,
    offset: u32,
    q: &DeviceBuffer,
    keys: &DeviceBuffer,
    w: &DeviceBuffer,
    bufs: &SelectBufs,
) -> Vec<Step> {
    if sp.ncols == 0 || sp.rows == 0 {
        return Vec::new();
    }
    let mut s = vec![scores_step(g, ids, sh, sp, q, keys, w, bufs.score)];
    match role {
        CandidateRole::None => {}
        CandidateRole::Produce => {
            let cb = cb.expect("lightning_index: a candidate source needs its CandidateBlocks");
            s.push(candidate_step(g, ids, sh, cb, sp, bufs.score, bufs.cand));
        }
        CandidateRole::Consume(_) => s.push(mask_step(g, ids, sp, bufs.cand, bufs.score)),
    }
    s.extend(topk_steps(g, ids, sh, sp, offset, bufs.score, bufs.sel, bufs.idx));
    s
}

/// The FQ4 activation fake-quant the indexer applies to its queries and keys, in place over a buffer whose rows are
/// `head_dim` wide (blocks of 32 along each row). `None` is the reference's fp32 mode. See the module doc for the
/// dependency.
pub type FakeQuant<'a> = Option<&'a dyn Fn(&mut [f32])>;

/// Host reference of the indexer: the kernels' math in their operation order, plus the projection chain.
pub mod host {
    use super::{CandidateBlocks, FakeQuant, IndexerShape, Span};
    use crate::hostmath;

    /// Rotate the last `rope_dim` channels of each `head_dim`-wide head of `buf [rows, heads, head_dim]`, adjacent
    /// pairs as complex numbers (interleaved), row `r` at position `positions[r]` with angle `position · inv_freq[i]`
    /// (`inv_freq` has `rope_dim / 2` entries: plain or YaRN-scaled, `crate::yarn::scaled_inv_freq`).
    pub fn rope_tail(buf: &mut [f32], rows: usize, heads: usize, head_dim: usize, rope_dim: usize, positions: &[usize], inv_freq: &[f32]) {
        let half = rope_dim / 2;
        assert_eq!(inv_freq.len(), half, "rope_tail: inv_freq must hold rope_dim / 2 entries");
        assert_eq!(positions.len(), rows, "rope_tail: one position per row");
        let n = rows * heads;
        let mut cos = vec![0f32; n * half];
        let mut sin = vec![0f32; n * half];
        for r in 0..rows {
            for h in 0..heads {
                for i in 0..half {
                    let a = positions[r] as f32 * inv_freq[i];
                    cos[(r * heads + h) * half + i] = a.cos();
                    sin[(r * heads + h) * half + i] = a.sin();
                }
            }
        }
        hostmath::rope_pairs_rows(buf, n, 1, half, head_dim, head_dim - rope_dim, &cos, &sin, n, 1.0);
    }

    /// Index keys of `rows` new compressed latents `latent [rows, latent_dim]` (pre-RoPE), the first at compressed
    /// position `first`: `rms(wk · c ; k_norm)`, the tail rotated at position `j · ratio`, then FQ4.
    #[allow(clippy::too_many_arguments)]
    pub fn index_keys(sh: &IndexerShape, latent: &[f32], latent_dim: usize, rows: usize, first: usize, wk: &[f32], k_norm: &[f32], eps: f32, inv_freq: &[f32], fq: FakeQuant) -> Vec<f32> {
        let hd = sh.head_dim as usize;
        let k = hostmath::linear_rows(latent, wk, rows, latent_dim, hd);
        let mut k = hostmath::rmsnorm_rows(&k, k_norm, rows, hd, eps);
        let positions: Vec<usize> = (0..rows).map(|j| (first + j) * sh.ratio as usize).collect();
        rope_tail(&mut k, rows, 1, hd, sh.rope_dim as usize, &positions, inv_freq);
        if let Some(q) = fq {
            q(&mut k);
        }
        k
    }

    /// Index queries `[rows, heads · head_dim]` of the attention's normalised q-latent `qr [rows, q_rank]` at
    /// positions `start..`: `wq_b · qr`, the tail of each head rotated, then FQ4.
    #[allow(clippy::too_many_arguments)]
    pub fn index_queries(sh: &IndexerShape, qr: &[f32], q_rank: usize, rows: usize, start: usize, wq_b: &[f32], inv_freq: &[f32], fq: FakeQuant) -> Vec<f32> {
        let (heads, hd) = (sh.heads as usize, sh.head_dim as usize);
        let mut q = hostmath::linear_rows(qr, wq_b, rows, q_rank, heads * hd);
        rope_queries(sh, &mut q, rows, start, inv_freq);
        if let Some(f) = fq {
            f(&mut q);
        }
        q
    }

    /// The rotation step of [`index_queries`] alone, on `wq_b · qr` already computed.
    pub fn rope_queries(sh: &IndexerShape, q: &mut [f32], rows: usize, start: usize, inv_freq: &[f32]) {
        let positions: Vec<usize> = (start..start + rows).collect();
        rope_tail(q, rows, sh.heads as usize, sh.head_dim as usize, sh.rope_dim as usize, &positions, inv_freq);
    }

    /// The scaled head weights `[rows, heads]` from `weights_proj · x` (already projected).
    pub fn head_weights(sh: &IndexerShape, projected: &[f32]) -> Vec<f32> {
        let s = sh.weight_scale();
        projected.iter().map(|v| v * s).collect()
    }

    /// `score [rows, ncols]` (`lightning_index_scores`).
    pub fn scores(sh: &IndexerShape, sp: Span, q: &[f32], keys: &[f32], w: &[f32]) -> Vec<f32> {
        let (heads, hd) = (sh.heads as usize, sh.head_dim as usize);
        let (rows, ncols) = (sp.rows as usize, sp.ncols as usize);
        let mut out = vec![f32::NEG_INFINITY; rows * ncols];
        for s in 0..rows {
            let vis = sh.visible(sp.start, s as u32) as usize;
            for j in 0..ncols.min(vis) {
                let mut acc = 0f32;
                for h in 0..heads {
                    let qh = &q[(s * heads + h) * hd..(s * heads + h + 1) * hd];
                    let mut dot = 0f32;
                    for (a, b) in qh.iter().zip(&keys[j * hd..(j + 1) * hd]) {
                        dot += a * b;
                    }
                    acc += dot.max(0.0) * w[s * heads + h];
                }
                out[s * ncols + j] = acc;
            }
        }
        out
    }

    /// The candidate mask `[rows, ncols]` (true = kept) of a candidate source's scores (`index_candidate_blocks`).
    pub fn candidate_blocks(sh: &IndexerShape, cb: &CandidateBlocks, sp: Span, score: &[f32]) -> Vec<bool> {
        let (rows, ncols, bs) = (sp.rows as usize, sp.ncols as usize, cb.block_size as usize);
        let nb = ncols.div_ceil(bs);
        let keep_n = (cb.topk_blocks as usize).min(nb);
        let mut out = vec![false; rows * ncols];
        for s in 0..rows {
            let len = sh.visible(sp.start, s as u32) as usize;
            let key: Vec<f32> = (0..nb)
                .map(|b| {
                    if len >= 1 && b == (len - 1) / bs {
                        return f32::INFINITY;
                    }
                    (b * bs..((b + 1) * bs).min(ncols)).fold(f32::NEG_INFINITY, |m, j| m.max(score[s * ncols + j]))
                })
                .collect();
            for b in 0..nb {
                let rank = (0..nb).filter(|&b2| key[b2] > key[b] || (key[b2] == key[b] && b2 > b)).count();
                if rank < keep_n && key[b] > f32::NEG_INFINITY {
                    for j in b * bs..((b + 1) * bs).min(ncols) {
                        out[s * ncols + j] = true;
                    }
                }
            }
        }
        out
    }

    /// `score` restricted to the candidate mask (`index_mask_fill`).
    pub fn mask_fill(score: &mut [f32], cand: &[bool]) {
        for (v, &c) in score.iter_mut().zip(cand) {
            if !c {
                *v = f32::NEG_INFINITY;
            }
        }
    }

    /// The index list `[rows, min(topk, ncols)]` (`index_topk_select` + `index_topk_list`).
    pub fn topk_list(sh: &IndexerShape, sp: Span, offset: u32, score: &[f32]) -> Vec<i32> {
        let (rows, ncols) = (sp.rows as usize, sp.ncols as usize);
        let k = sh.width(sp.ncols) as usize;
        let mut out = vec![-1i32; rows * k];
        for s in 0..rows {
            let row = &score[s * ncols..(s + 1) * ncols];
            let len = sh.visible(sp.start, s as u32) as usize;
            let mut c = 0;
            for j in 0..ncols {
                let rank = (0..ncols).filter(|&j2| row[j2] > row[j] || (row[j2] == row[j] && j2 > j)).count();
                if rank < k && c < k {
                    out[s * k + c] = if j < len { (j as u32 + offset) as i32 } else { -1 };
                    c += 1;
                }
            }
        }
        out
    }
}
