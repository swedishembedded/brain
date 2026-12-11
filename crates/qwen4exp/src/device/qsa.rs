// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for long-context attention whose cost is set by a token budget for its
// clients. If your team needs expertise in sparse attention on GPUs then you can procure our services by sending an
// email to info@swedishembedded.com.

//! A Qwen Sparse Attention token mixer on the device: `model::qsa`'s host reference as kernels, with the sequence's
//! cache resident.
//!
//! ```text
//! q, gate   q_proj rows split per head (copy_cols); q = rope(rmsnorm(q; q_norm))
//! k, v      k = rope(rmsnorm(k_proj; k_norm)), v = v_proj, appended to the cache (copy_cols)
//! indexer   iq = rope(rmsnorm(index q_proj; q_layernorm)); the raw index key appended to the cache
//! pooling   each group the call completes: qsa_pool_keys (mean, norm, rope at the group's first token)
//! scores    lightning_index_scores, head weight 1/sqrt(index_head_dim), over the groups complete at the call's end
//! select    index_topk_select + index_topk_list (ties to the newer group), qsa_selection_rows
//! attend    paged_sparse_attn over the cache (one block) or, where Op::SparseAttention picks it, its flash twin
//! output    mirage_sigmoid_mul (the gate), o_proj
//! ```
//!
//! In a batch the five projections and `o_proj` run once over the stacked rows; everything between them reads or
//! extends one sequence's cache, so it runs per sequence over that sequence's rows (each its own positions).
//!
//! The cache holds every token's rotated key, value and raw index key, and the pooled key of every complete group;
//! it grows by doubling, copied on the device. The rotary rows are the text-only M-RoPE's (all three position axes
//! equal), so the plain table over the partial rotary width; each call uploads the rows of its own positions and of
//! the open group's first token.

use gpu_core::select::{Dtype, KernelSelector, KernelVariant, Op, OpShape};
use gpu_core::{f, DeviceBuffer, Dispatch, Step};
use model::lightning_index::{scores_step, topk_steps, IndexIds, IndexerShape, Span as IndexSpan};
use model::ops::{NormRows, Weight};
use model::paged_sparse::{Layout, SparseAttention, SparseBuffers, ROW_HEADER};
use model::qsa::QsaShape;
use model::rope_scaling::base_inv_freq;
use model::rope_table::inv_freq_rows;

use super::{Ctx, Span, Upload};
use crate::config::TextConfig;
use crate::trace::Trace;

/// Tokens a fresh cache has room for before it first grows.
const INITIAL_CAPACITY: u32 = 256;

/// One sequence's QSA cache on the device.
pub struct QsaCache {
    /// Rotated keys and values `[capacity, kv_heads * head_dim]`.
    keys: DeviceBuffer,
    values: DeviceBuffer,
    /// Raw index keys `[capacity, index_head_dim]`, by token position.
    index_keys: DeviceBuffer,
    /// Pooled index keys of the complete groups `[capacity / ratio, index_head_dim]`.
    pooled: DeviceBuffer,
    /// The one block table row: the cache is a single paged block of `capacity` tokens.
    table: DeviceBuffer,
    capacity: u32,
    len: u32,
}

/// [`QsaCache`] read back in the host cache's layouts (`model::qsa::QsaCache`): rotated keys and values
/// `[len, kv_heads * head_dim]`, pooled keys of the complete groups `[len / ratio, index_head_dim]`, the open group's
/// raw index keys `[len % ratio, index_head_dim]`.
pub struct QsaCacheView {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub pooled: Vec<f32>,
    pub open: Vec<f32>,
}

impl QsaCache {
    pub(crate) fn new(c: &Ctx) -> QsaCache {
        let t = &c.text;
        let (kv, id, ratio) = ((t.num_key_value_heads * t.head_dim) as u32, t.indexer.head_dim as u32, t.indexer.compress_ratio as u32);
        let cap = INITIAL_CAPACITY;
        let table = c.g.storage(1);
        c.g.write_at(&table, 0, &[0]);
        QsaCache {
            keys: c.g.storage(u64::from(cap * kv)),
            values: c.g.storage(u64::from(cap * kv)),
            index_keys: c.g.storage(u64::from(cap * id)),
            pooled: c.g.storage(u64::from((cap / ratio).max(1) * id)),
            table,
            capacity: cap,
            len: 0,
        }
    }

    /// A copy of the cache on the device, at the same capacity.
    pub(crate) fn fork(&self, c: &Ctx) -> QsaCache {
        let mut copy = QsaCache::new(c);
        copy.reserve(c, self.capacity);
        let t = &c.text;
        let (kv, id, ratio) = ((t.num_key_value_heads * t.head_dim) as u32, t.indexer.head_dim as u32, t.indexer.compress_ratio as u32);
        let rows = |src: &DeviceBuffer, dst: &DeviceBuffer, words: u32| (words > 0).then(|| c.copy_rows(src, dst, 1, words, (words, 0), (words, 0)));
        let steps = [rows(&self.keys, &copy.keys, self.len * kv), rows(&self.values, &copy.values, self.len * kv), rows(&self.index_keys, &copy.index_keys, self.len * id), rows(&self.pooled, &copy.pooled, self.len / ratio * id)];
        c.g.submit(&[], &steps.into_iter().flatten().collect::<Vec<_>>());
        copy.len = self.len;
        copy
    }

    /// Tokens the cache holds.
    pub(crate) fn len(&self) -> usize {
        self.len as usize
    }

    /// Forget every token from position `len` on: the rows stay where they are and the next call overwrites them. A
    /// pooled key is read only for a group complete below the length, and the call that completes a group again pools
    /// it again, so the cut needs no copy.
    pub(crate) fn truncate(&mut self, len: usize) {
        assert!(len <= self.len as usize, "qwen4exp: a QSA cache of {} tokens cut to {len}", self.len);
        self.len = len as u32;
    }

    /// Device bytes a cache that has seen `tokens` tokens holds (its capacity doubles from the first one).
    pub(crate) fn bytes(text: &crate::config::TextConfig, tokens: usize) -> u64 {
        let (kv, id, ratio) = ((text.num_key_value_heads * text.head_dim) as u64, text.indexer.head_dim as u64, text.indexer.compress_ratio as u64);
        let mut cap = u64::from(INITIAL_CAPACITY);
        while cap < tokens as u64 {
            cap *= 2;
        }
        4 * (cap * (2 * kv + id) + (cap / ratio).max(1) * id + 1)
    }

    /// Room for `need` tokens: each buffer reallocated at twice the capacity (or `need`), its rows copied.
    fn reserve(&mut self, c: &Ctx, need: u32) {
        if need <= self.capacity {
            return;
        }
        let t = &c.text;
        let (kv, id, ratio) = ((t.num_key_value_heads * t.head_dim) as u32, t.indexer.head_dim as u32, t.indexer.compress_ratio as u32);
        let cap = need.max(2 * self.capacity);
        let grow = |old: &DeviceBuffer, rows: u32, width: u32, cap_rows: u32| -> (DeviceBuffer, Option<Step>) {
            let new = c.g.storage(u64::from(cap_rows.max(1) * width));
            let words = rows * width;
            let step = (words > 0).then(|| c.copy_rows(old, &new, 1, words, (words, 0), (words, 0)));
            (new, step)
        };
        let (keys, a) = grow(&self.keys, self.len, kv, cap);
        let (values, b) = grow(&self.values, self.len, kv, cap);
        let (index_keys, d) = grow(&self.index_keys, self.len, id, cap);
        let (pooled, e) = grow(&self.pooled, self.len / ratio, id, cap / ratio);
        c.g.submit(&[], &[a, b, d, e].into_iter().flatten().collect::<Vec<_>>());
        (self.keys, self.values, self.index_keys, self.pooled, self.capacity) = (keys, values, index_keys, pooled, cap);
    }
}

/// A batch's (or one sequence's) five projections: query and gate per head, key, value, index query, index key.
struct Projected {
    q_full: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    iq_raw: DeviceBuffer,
    ik: DeviceBuffer,
}

/// Kernel slots the QSA forward dispatches beyond the shared ones.
struct QsaSlots {
    rope: usize,
    pool: usize,
    selection: usize,
    attend: usize,
    gate: usize,
    index: IndexIds,
}

/// One QSA layer's weights on the device and its geometry.
pub(crate) struct QsaLayer {
    q: Weight,
    k: Weight,
    v: Weight,
    o: Weight,
    index_q: Weight,
    index_k: Weight,
    q_norm: DeviceBuffer,
    k_norm: DeviceBuffer,
    index_q_norm: DeviceBuffer,
    index_k_norm: DeviceBuffer,
    shape: QsaShape,
    inv_freq: Vec<f32>,
    slots: QsaSlots,
}

impl QsaLayer {
    /// The layer's projections.
    pub(crate) fn weights(&self) -> [&Weight; 6] {
        [&self.q, &self.k, &self.v, &self.o, &self.index_q, &self.index_k]
    }

    pub(crate) fn upload(up: &Upload, text: &TextConfig, layer: usize) -> Result<QsaLayer, String> {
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
        let sparse = SparseAttention { n_heads: shape.heads as u32, n_kv_heads: shape.kv_heads as u32, head_dim: shape.head_dim as u32, block_size: 1, max_bt: 1 };
        sparse.check_reference()?;
        let name = |leaf: &str| format!("blocks.{layer}.self_attn.{leaf}.weight");
        let d = text.hidden_size;
        let k = |n: &str| model::block::kernel_slot(up.g, n);
        let slots = QsaSlots {
            rope: k("rope2d_partial"),
            pool: k("qsa_pool_keys"),
            selection: k("qsa_selection_rows"),
            attend: k("paged_sparse_attn"),
            gate: k("mirage_sigmoid_mul"),
            index: IndexIds::resolve(up.g).ok_or("qsa: model::lightning_index::KERNELS are not registered")?,
        };
        Ok(QsaLayer {
            q: up.linear(&name("q_proj"), shape.q_full_dim(), d)?,
            k: up.linear(&name("k_proj"), shape.kv_dim(), d)?,
            v: up.linear(&name("v_proj"), shape.kv_dim(), d)?,
            o: up.linear(&name("o_proj"), d, shape.out_dim())?,
            index_q: up.linear(&name("indexer.q_proj"), shape.index_heads * shape.index_head_dim, d)?,
            index_k: up.linear(&name("indexer.k_proj"), shape.index_head_dim, d)?,
            q_norm: up.tensor(&name("q_norm"))?,
            k_norm: up.tensor(&name("k_norm"))?,
            index_q_norm: up.tensor(&name("indexer.q_layernorm"))?,
            index_k_norm: up.tensor(&name("indexer.k_layernorm"))?,
            shape,
            inv_freq: base_inv_freq(text.rotary_dim() as u32, text.rope.theta as f32),
            slots,
        })
    }

    pub(crate) fn read_cache(&self, c: &Ctx, cache: &QsaCache) -> QsaCacheView {
        let sh = &self.shape;
        let (len, id) = (cache.len as usize, sh.index_head_dim);
        let complete = len / sh.ratio;
        let open = c.g.read(&cache.index_keys, len * id)[complete * sh.ratio * id..].to_vec();
        QsaCacheView {
            keys: c.g.read(&cache.keys, len * sh.kv_dim()),
            values: c.g.read(&cache.values, len * sh.kv_dim()),
            pooled: c.g.read(&cache.pooled, complete * id),
            open,
        }
    }

    /// Rotates the first `2 * rope_half` channels of every `head_dim`-wide head of `buf [rows, heads * head_dim]` in
    /// place by the table rows `(cos, sin)`, one per row.
    fn rope(&self, c: &Ctx, buf: &DeviceBuffer, table: (&DeviceBuffer, &DeviceBuffer), rows: u32, heads: u32, head_dim: u32) -> Step {
        let half = self.shape.rope_half as u32;
        c.g.step(self.slots.rope, &[buf, table.0, table.1], &[rows, heads, half, heads * head_dim, 0, rows, f(1.0), head_dim], rows * heads * half)
    }

    /// The mixer output `[rows, hidden]` of decoder layer `layer` for the stacked input `x [rows, hidden]` of the
    /// sequences `spans`, each at the positions following what its cache in `caches` holds, appending them to it.
    pub(crate) fn forward(&self, c: &Ctx, layer: usize, caches: &mut [&mut QsaCache], x: &DeviceBuffer, spans: &[Span], trace: &mut Option<&mut Trace>) -> Result<DeviceBuffer, String> {
        let sh = &self.shape;
        let rows: u32 = spans.iter().map(|s| s.rows).sum();
        let (heads, hd, ih, id, kv) = (sh.heads as u32, sh.head_dim as u32, sh.index_heads as u32, sh.index_head_dim as u32, sh.kv_dim() as u32);
        let out_dim = heads * hd;
        let mut s = Vec::new();
        let projected = Projected {
            q_full: c.linear(&mut s, &self.q, x, rows),
            k: c.linear(&mut s, &self.k, x, rows),
            v: c.linear(&mut s, &self.v, x, rows),
            iq_raw: c.linear(&mut s, &self.index_q, x, rows),
            ik: c.linear(&mut s, &self.index_k, x, rows),
        };
        c.g.submit(&[], &s);
        let gated = match (spans, &mut *caches) {
            ([_], [cache]) => self.attend_sequence(c, cache, &projected, rows)?,
            _ => {
                let gated = c.g.storage(u64::from(rows * out_dim));
                for (span, cache) in spans.iter().zip(caches.iter_mut()) {
                    let part = |buf: &DeviceBuffer, width: u32| c.span_rows(buf, width, *span, rows);
                    let own = Projected { q_full: part(&projected.q_full, 2 * out_dim), k: part(&projected.k, kv), v: part(&projected.v, kv), iq_raw: part(&projected.iq_raw, ih * id), ik: part(&projected.ik, id) };
                    c.put_span_rows(&self.attend_sequence(c, cache, &own, span.rows)?, &gated, out_dim, *span);
                }
                gated
            }
        };
        let mut s = Vec::new();
        let out = c.linear(&mut s, &self.o, &gated, rows);
        c.g.submit(&[], &s);

        let tap = |leaf: &'static str| move || format!("layers.{layer}.self_attn.{leaf}");
        c.tap(trace, tap("o_proj.in"), &gated, (rows * out_dim) as usize);
        c.tap(trace, tap("o_proj.out"), &out, rows as usize * c.text.hidden_size);
        Ok(out)
    }

    /// The gated attention output `[rows, heads * head_dim]` (`o_proj`'s input) of one sequence's `rows` projected rows at
    /// the positions following what `cache` holds, appending them to it.
    fn attend_sequence(&self, c: &Ctx, cache: &mut QsaCache, p: &Projected, rows: u32) -> Result<DeviceBuffer, String> {
        let (g, sh) = (&c.g, &self.shape);
        let (heads, kvh, hd, half) = (sh.heads as u32, sh.kv_heads as u32, sh.head_dim as u32, sh.rope_half as u32);
        let (ih, id, ratio) = (sh.index_heads as u32, sh.index_head_dim as u32, sh.ratio as u32);
        let (kv, out_dim) = (kvh * hd, heads * hd);
        let start = cache.len;
        let end = start + rows;
        cache.reserve(c, end);
        let eps = sh.eps;

        // The rotary rows of the call's positions, and of the positions from the open group's first token (the rows
        // the groups this call completes are pooled at).
        let upload_rows = |first: u32, n: u32| {
            let t = inv_freq_rows(&self.inv_freq, first as usize, n as usize);
            (g.storage_init("qsa_cos", &t.cos), g.storage_init("qsa_sin", &t.sin))
        };
        let (cos, sin) = upload_rows(start, rows);
        let pool_first = start / ratio * ratio;
        let (pool_cos, pool_sin) = upload_rows(pool_first, end - pool_first);

        let mut s = Vec::new();
        // Query and gate halves of every head, then the query normed and rotated.
        let (query, gate, q) = (g.storage(u64::from(rows * out_dim)), g.storage(u64::from(rows * out_dim)), g.storage(u64::from(rows * out_dim)));
        s.push(c.copy_rows(&p.q_full, &query, rows * heads, hd, (2 * hd, 0), (hd, 0)));
        s.push(c.copy_rows(&p.q_full, &gate, rows * heads, hd, (2 * hd, hd), (hd, 0)));
        c.ops.rmsnorm(&mut s, NormRows { dim: hd, rows: rows * heads, eps }, &query, &self.q_norm, &q);
        s.push(self.rope(c, &q, (&cos, &sin), rows, heads, hd));

        // Keys normed and rotated, appended with the values and the raw index keys.
        let k_rot = g.storage(u64::from(rows * kv));
        c.ops.rmsnorm(&mut s, NormRows { dim: hd, rows: rows * kvh, eps }, &p.k, &self.k_norm, &k_rot);
        s.push(self.rope(c, &k_rot, (&cos, &sin), rows, kvh, hd));
        s.push(c.copy_rows(&k_rot, &cache.keys, rows, kv, (kv, 0), (kv, start * kv)));
        s.push(c.copy_rows(&p.v, &cache.values, rows, kv, (kv, 0), (kv, start * kv)));
        s.push(c.copy_rows(&p.ik, &cache.index_keys, rows, id, (id, 0), (id, start * id)));

        // Index queries, and the groups this call completes pooled.
        let iq = g.storage(u64::from(rows * ih * id));
        c.ops.rmsnorm(&mut s, NormRows { dim: id, rows: rows * ih, eps }, &p.iq_raw, &self.index_q_norm, &iq);
        s.push(self.rope(c, &iq, (&cos, &sin), rows, ih, id));
        let (pooled_before, pooled_after) = (start / ratio, end / ratio);
        if pooled_after > pooled_before {
            let groups = pooled_after - pooled_before;
            s.push(g.dispatch(
                self.slots.pool,
                &[&cache.index_keys, &self.index_k_norm, &pool_cos, &pool_sin, &cache.pooled],
                &[pooled_before, groups, ratio, id, half, pool_first, f(eps)],
                Dispatch::Workgroups(groups),
            ));
        }

        // Scores over the groups complete at the call's end, each query's top groups, its selection rows.
        let ish = IndexerShape { heads: ih, head_dim: id, rope_dim: 0, topk: sh.group_budget() as u32, ratio };
        let span = IndexSpan::new(&ish, rows, start);
        let k_sel = ish.width(span.ncols);
        let idx = g.storage(u64::from(rows * k_sel).max(1));
        if span.ncols > 0 {
            let weights = g.storage_init("qsa_head_w", &vec![1.0 / (id as f32).sqrt(); (rows * ih) as usize]);
            let (score, member) = (g.storage(u64::from(rows * span.ncols)), g.storage(u64::from(rows * span.ncols)));
            s.push(scores_step(g, &self.slots.index, &ish, span, &iq, &cache.pooled, &weights, &score));
            s.extend(topk_steps(g, &self.slots.index, &ish, span, 0, &score, &member, &idx));
        }
        let width = ROW_HEADER + sh.selection_width() as u32;
        let sel = g.storage(u64::from(rows * width));
        s.push(g.step(self.slots.selection, &[&idx, &sel], &[rows, k_sel, ratio, start, width], rows * width));

        // The attention over the selection and its gate.
        let ctx = g.storage(u64::from(rows * out_dim));
        s.push(self.attend(c, cache, &q, &sel, &ctx, rows, width)?);
        let gated = g.storage(u64::from(rows * out_dim));
        s.push(g.step(self.slots.gate, &[&ctx, &gate, &gated], &[rows * out_dim, out_dim, out_dim, 0], rows * out_dim));
        g.submit(&[], &s);
        cache.len = end;
        Ok(gated)
    }

    /// The sparse attention dispatch: the reference `paged_sparse_attn`, or its cooperative twin
    /// (`paged_sparse_flash_decode`, appended by the device beside it) where `select::Op::SparseAttention` picks the
    /// workgroup form on this device. The cache is one block of its capacity, table row 0.
    #[allow(clippy::too_many_arguments)]
    fn attend(&self, c: &Ctx, cache: &QsaCache, q: &DeviceBuffer, sel: &DeviceBuffer, ctx: &DeviceBuffer, rows: u32, width: u32) -> Result<Step, String> {
        let sh = &self.shape;
        let sparse = SparseAttention { n_heads: sh.heads as u32, n_kv_heads: sh.kv_heads as u32, head_dim: sh.head_dim as u32, block_size: cache.capacity, max_bt: 1 };
        let shape = OpShape { m: rows * sparse.n_heads, n: sh.selection_width() as u32, k: sparse.head_dim, dtype: Dtype::F32 };
        // The cooperative twin's tiles hold heads up to `MAX_HEAD_DIM`; a wider head (the release's 256) reads through the
        // reference tier.
        let coop = sparse.head_dim <= model::paged_sparse::MAX_HEAD_DIM && gpu_core::select::DefaultSelector.select(Op::SparseAttention, shape, &c.g.caps()) == KernelVariant::WorkgroupPerOutput;
        let buffers = SparseBuffers { q, pool_k: &cache.keys, pool_v: &cache.values, block_tables: &cache.table, sel, scales: None, ctx };
        Ok(match c.g.twin_of(self.slots.attend).filter(|_| coop) {
            Some(twin) => sparse.step(&c.g, twin, Layout::PerHead, rows, width, &buffers)?,
            None => {
                sparse.check_reference()?;
                let params = [rows, sparse.n_heads, sparse.n_kv_heads, sparse.head_dim, sparse.n_heads / sparse.n_kv_heads, sparse.block_size, sparse.max_bt, width];
                c.g.step(self.slots.attend, &[q, &cache.keys, &cache.values, &cache.table, sel, ctx], &params, rows * sparse.n_heads)
            }
        })
    }
}
