// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for sparse and long-context attention with numerical parity to the
// reference kernels for its clients. If your team needs expertise in porting such attention schemes onto its own
// engine, you can procure our services by sending an email to info@swedishembedded.com.

//! Sparse multi-query attention with an attention sink, over an explicit index list per query: the attention of
//! DeepSeek V4 (`inference/kernel.py` `sparse_attn_kernel`), model-agnostic.
//!
//! Every query row has `topk` indices into one set of KV rows that serve as both keys and values (K == V, a single
//! shared head, head_dim up to [`MAX_HEAD_DIM`]); every query head attends the same gathered rows; a negative index
//! is masked; a learned per-head sink logit joins only the softmax denominator:
//!
//! ```text
//! s_n    = scale * <q[m,h], kv[idx[m,n]]>
//! o[m,h] = sum_n e^{s_n - M} kv[idx[m,n]] / (sum_n e^{s_n - M} + e^{sink[h] - M}),   M = max(-1e30, max_n s_n)
//! ```
//!
//! A row with no valid index yields zeros (the finite `-1e30` floor). The running maximum advances per block of
//! [`BLOCK`] indices, as the reference's online softmax does, which is what makes [`Numerics::Bf16Probs`] exact: the
//! reference rounds each block's `e^{s - M_block}` to bf16 before the PV product (`kernel.py:377-380`, `acc_s_cast`)
//! while the denominator sums the f32 values, and writes its output as bf16. [`Numerics::Exact`] keeps f32
//! throughout.
//!
//! The index list is built by the caller: the sliding-window part from [`window_indices`] (the ring slot of
//! position `p` is [`crate::gqa_mixer::ring_row`]), the compressed part offset by the window's row count.

use gpu_core::{f, DeviceBuffer, Gpu, Step};

/// The pipeline [`sparse_attn_sink_step`] dispatches, for a model's kernel list.
pub const KERNELS: [(&str, &str); 1] = [("sparse_attn_sink", kernels::SPARSE_ATTN_SINK)];

/// The widest head the kernel's accumulator holds.
pub const MAX_HEAD_DIM: u32 = 512;

/// Indices per online-softmax block (the reference kernel's `block`).
pub const BLOCK: usize = 64;

/// The softmax-probability numerics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Numerics {
    /// f32 throughout.
    Exact,
    /// The reference's bf16 kernel: each block's probabilities rounded to bf16 (nearest, ties to even) before the PV
    /// product, the denominator in f32, the output rounded to bf16.
    Bf16Probs,
}

/// The sizes of one call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseShape {
    /// Query rows (tokens).
    pub rows: u32,
    pub heads: u32,
    pub head_dim: u32,
    /// Indices per query row (the window part plus the compressed part; `-1` pads).
    pub topk: u32,
    /// Rows of the KV set the indices address.
    pub kv_rows: u32,
}

/// `bf16(v)`, nearest with ties to even, back as f32.
fn bf16_round(v: f32) -> f32 {
    f32::from_bits((crate::half::f32_to_bf16(v) as u32) << 16)
}

/// The host reference: `q` is `[rows, heads, head_dim]`, `kv` `[kv_rows, head_dim]`, `sink` `[heads]`, `idx`
/// `[rows, topk]` (negative = masked); returns `[rows, heads, head_dim]`. Panics on an index at or past `kv_rows`
/// (the device kernel masks it instead of reading out of bounds).
pub fn sparse_attn_sink_host(q: &[f32], kv: &[f32], sink: &[f32], idx: &[i32], s: SparseShape, scale: f32, numerics: Numerics) -> Vec<f32> {
    let (rows, heads, hd, topk) = (s.rows as usize, s.heads as usize, s.head_dim as usize, s.topk as usize);
    assert_eq!(q.len(), rows * heads * hd, "q");
    assert_eq!(kv.len(), s.kv_rows as usize * hd, "kv");
    assert_eq!(sink.len(), heads, "sink");
    assert_eq!(idx.len(), rows * topk, "idx");
    assert!(idx.iter().all(|&i| i < s.kv_rows as i32), "an index past the {} KV rows", s.kv_rows);
    let mut out = vec![0.0f32; rows * heads * hd];
    for m in 0..rows {
        let list = &idx[m * topk..(m + 1) * topk];
        for h in 0..heads {
            let qv = &q[(m * heads + h) * hd..][..hd];
            let mut acc = vec![0.0f32; hd];
            let (mut mx, mut sum) = (-1e30f32, 0.0f32);
            for block in list.chunks(BLOCK) {
                let scores: Vec<Option<f32>> = block
                    .iter()
                    .map(|&r| (r >= 0).then(|| qv.iter().zip(&kv[r as usize * hd..][..hd]).fold(0.0f32, |a, (x, y)| a + x * y) * scale))
                    .collect();
                let bmax = scores.iter().flatten().fold(mx, |a, &v| a.max(v));
                let alpha = (mx - bmax).exp();
                mx = bmax;
                acc.iter_mut().for_each(|a| *a *= alpha);
                let mut bsum = 0.0f32;
                for (&r, sc) in block.iter().zip(&scores) {
                    let Some(sc) = sc else { continue };
                    let p = (sc - mx).exp();
                    bsum += p;
                    let pv = if numerics == Numerics::Bf16Probs { bf16_round(p) } else { p };
                    for (a, v) in acc.iter_mut().zip(&kv[r as usize * hd..][..hd]) {
                        *a += pv * v;
                    }
                }
                sum = sum * alpha + bsum;
            }
            sum += (sink[h] - mx).exp();
            let o = &mut out[(m * heads + h) * hd..][..hd];
            for (o, a) in o.iter_mut().zip(&acc) {
                let v = a / sum;
                *o = if numerics == Numerics::Bf16Probs { bf16_round(v) } else { v };
            }
        }
    }
    out
}

/// One `sparse_attn_sink` dispatch. `idx` holds `i32` (negative = masked); `kernel` is the index of `sparse_attn_sink`
/// ([`KERNELS`]) in the caller's kernel table. Where the handle carries its cooperative twin (`sparse_attn_sink_rows`,
/// appended by `gpu_core` beside the canonical source) and `select::Op::SparseAttention` picks it on this device, the
/// twin runs (one workgroup per query row and head; its dot products reassociate, so it agrees with the reference tier
/// and [`sparse_attn_sink_host`] to f32 rounding of those sums); otherwise the reference tier (one invocation each).
#[allow(clippy::too_many_arguments)]
pub fn sparse_attn_sink_step(g: &Gpu, kernel: usize, q: &DeviceBuffer, kv: &DeviceBuffer, sink: &DeviceBuffer, idx: &DeviceBuffer, out: &DeviceBuffer, s: SparseShape, scale: f32, numerics: Numerics) -> Result<Step, String> {
    if s.head_dim > MAX_HEAD_DIM {
        return Err(format!("sparse_attn_sink holds heads of at most {MAX_HEAD_DIM} channels, these have {}", s.head_dim));
    }
    let mode = match numerics {
        Numerics::Exact => 0,
        Numerics::Bf16Probs => 1,
    };
    use gpu_core::select::{Dtype, KernelSelector, KernelVariant, Op, OpShape};
    let params = [s.rows, s.heads, s.head_dim, s.topk, s.kv_rows, f(scale), mode];
    let shape = OpShape { m: s.rows * s.heads, n: s.topk, k: s.head_dim, dtype: Dtype::F32 };
    let coop = gpu_core::select::DefaultSelector.select(Op::SparseAttention, shape, &g.caps()) == KernelVariant::WorkgroupPerOutput;
    Ok(match g.twin_of(kernel).filter(|_| coop) {
        Some(twin) => g.dispatch(twin, &[q, kv, sink, idx, out], &params, gpu_core::Dispatch::Workgroups(s.rows * s.heads)),
        None => g.step(kernel, &[q, kv, sink, idx, out], &params, s.rows * s.heads),
    })
}

/// The sliding-window part of the index lists (`kernel.py`'s `get_window_topk_idxs`), `[rows, width]` with `-1`
/// for a slot that holds nothing:
///
/// * prefill (`start_pos == 0`, `rows` queries over the chunk's own `rows` KV rows): query `i` sees rows
///   `max(0, i - window + 1) ..= i`, width `min(rows, window)`;
/// * decode (`rows == 1`, the ring of `window` slots where position `p` lives in [`crate::gqa_mixer::ring_row`]):
///   every slot oldest first, `-1` for a slot past `start_pos` while the ring is still filling, width `window`.
///
/// The reference supports no chunked prefill (`start_pos > 0` with several rows), and neither does this.
pub fn window_indices(window: u32, rows: u32, start_pos: u32) -> Vec<i32> {
    if start_pos == 0 {
        let width = rows.min(window);
        (0..rows)
            .flat_map(|i| {
                let base = (i + 1).saturating_sub(window);
                (0..width).map(move |j| if base + j > i { -1 } else { (base + j) as i32 })
            })
            .collect()
    } else {
        assert_eq!(rows, 1, "a decode step has one query row (the reference has no chunked prefill)");
        let oldest = crate::gqa_mixer::ring_row(start_pos, window) + 1;
        (oldest..window).chain(0..oldest).map(|s| if s > start_pos { -1 } else { s as i32 }).collect()
    }
}

/// The pipelines [`sparse_attn_sink_bwd_steps`] dispatches, for a model's kernel list.
pub const BWD_KERNELS: [(&str, &str); 2] = [("sparse_attn_sink_bwd_q", kernels::SPARSE_ATTN_SINK_BWD_Q), ("sparse_attn_sink_bwd_kv", kernels::SPARSE_ATTN_SINK_BWD_KV)];

/// The valid `(row, slot)` pairs of the index list `idx` (`[rows, topk]`) grouped by the KV row they address: the
/// inverse list the KV half of the backward gathers over, `(offsets, entries)` with KV row `r`'s pairs at
/// `entries[offsets[r] .. offsets[r + 1]]`, each `row * topk + slot`, in ascending order. A masked slot (negative, or
/// at or past `kv_rows`, which the forward masks too) appears nowhere.
pub fn inverse_lists(idx: &[i32], s: SparseShape) -> (Vec<u32>, Vec<u32>) {
    let (rows, topk, kv_rows) = (s.rows as usize, s.topk as usize, s.kv_rows as usize);
    assert_eq!(idx.len(), rows * topk, "idx");
    let valid = |r: i32| r >= 0 && (r as usize) < kv_rows;
    let mut counts = vec![0u32; kv_rows + 1];
    for &r in idx.iter().filter(|&&r| valid(r)) {
        counts[r as usize + 1] += 1;
    }
    for i in 0..kv_rows {
        counts[i + 1] += counts[i];
    }
    let mut fill = counts.clone();
    let mut ent = vec![0u32; counts[kv_rows] as usize];
    for (pos, &r) in idx.iter().enumerate() {
        if valid(r) {
            ent[fill[r as usize] as usize] = pos as u32;
            fill[r as usize] += 1;
        }
    }
    (counts, ent)
}

/// The host reference of the backward in the exact numerics: for the forward of [`sparse_attn_sink_host`] and the
/// gradient `dout` of its output, `(dq [rows, heads, head_dim], dkv [kv_rows, head_dim], dsink [heads])`. With `p_n`
/// the softmax weights (the sink in the denominator), `dp_n = <dout, kv_n>`, `D = sum_n p_n dp_n` and `ds_n = p_n (dp_n -
/// D)`: `dq = scale sum_n ds_n kv_n`, `dkv_n += p_n dout + scale ds_n q` over every head and query that indexes row `n`,
/// `dsink = -sum_rows p_sink D`.
pub fn sparse_attn_sink_bwd_host(q: &[f32], kv: &[f32], sink: &[f32], idx: &[i32], s: SparseShape, scale: f32, dout: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (rows, heads, hd, topk) = (s.rows as usize, s.heads as usize, s.head_dim as usize, s.topk as usize);
    assert_eq!(dout.len(), rows * heads * hd, "dout");
    assert_eq!(q.len(), rows * heads * hd, "q");
    assert_eq!(kv.len(), s.kv_rows as usize * hd, "kv");
    let (mut dq, mut dkv, mut dsink) = (vec![0f32; q.len()], vec![0f32; kv.len()], vec![0f32; heads]);
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |acc, (x, y)| acc + x * y);
    for m in 0..rows {
        let list: Vec<usize> = idx[m * topk..(m + 1) * topk].iter().filter(|&&r| r >= 0 && r < s.kv_rows as i32).map(|&r| r as usize).collect();
        if list.is_empty() {
            // the output is 0 whatever the inputs: no gradient
            continue;
        }
        for h in 0..heads {
            let at = (m * heads + h) * hd;
            let (qv, dov) = (&q[at..at + hd], &dout[at..at + hd]);
            let sc: Vec<f32> = list.iter().map(|&r| dot(qv, &kv[r * hd..][..hd]) * scale).collect();
            let mx = sc.iter().fold(-1e30f32, |a, &v| a.max(v));
            let es = (sink[h] - mx).exp();
            let z = sc.iter().map(|&v| (v - mx).exp()).sum::<f32>() + es;
            let pr: Vec<f32> = sc.iter().map(|&v| (v - mx).exp() / z).collect();
            let dp: Vec<f32> = list.iter().map(|&r| dot(dov, &kv[r * hd..][..hd])).collect();
            let dd: f32 = pr.iter().zip(&dp).map(|(a, b)| a * b).sum();
            for (j, &r) in list.iter().enumerate() {
                let ds = pr[j] * (dp[j] - dd);
                for c in 0..hd {
                    dq[at + c] += scale * ds * kv[r * hd + c];
                    dkv[r * hd + c] += pr[j] * dov[c] + scale * ds * qv[c];
                }
            }
            dsink[h] -= es / z * dd;
        }
    }
    (dq, dkv, dsink)
}

/// `pds` words of one backward: a `(p, ds)` pair per query row, head and index slot.
pub fn bwd_scratch_words(s: SparseShape) -> u64 {
    2 * u64::from(s.rows) * u64::from(s.heads) * u64::from(s.topk)
}

/// The buffers of one backward. `q`, `kv`, `sink`, `idx` are the forward's; `inv_off`/`inv_ent` the u32 inverse lists of
/// `idx` ([`inverse_lists`]); `pds` scratch of [`bwd_scratch_words`]; `dq` (`[rows, heads, head_dim]`, written), `dsink`
/// (`[rows, heads]`, each row's share of the sink gradient, written) and `dkv` (`[kv_rows, head_dim]`, written or added
/// to).
pub struct SparseBwd<'a> {
    pub q: &'a DeviceBuffer,
    pub kv: &'a DeviceBuffer,
    pub sink: &'a DeviceBuffer,
    pub idx: &'a DeviceBuffer,
    pub dout: &'a DeviceBuffer,
    pub inv_off: &'a DeviceBuffer,
    pub inv_ent: &'a DeviceBuffer,
    pub pds: &'a DeviceBuffer,
    pub dq: &'a DeviceBuffer,
    pub dsink: &'a DeviceBuffer,
    pub dkv: &'a DeviceBuffer,
}

/// The backward of [`sparse_attn_sink_step`] in [`Numerics::Exact`] (the training numerics): `sparse_attn_sink_bwd_q`
/// (one invocation per query row and head: probabilities, score gradients, `dq`, the sink's per-row gradient; or its
/// cooperative twin `sparse_attn_sink_bwd_q_rows`, one workgroup each, where the device selects it as the forward's) then
/// `sparse_attn_sink_bwd_kv` (one per KV element, gathering over the row's inverse list: no atomics). `kernels` are the
/// two pipelines' indices ([`BWD_KERNELS`] order); `acc_kv` adds into `dkv` (a KV row set several layers read).
pub fn sparse_attn_sink_bwd_steps(g: &Gpu, kernels: (usize, usize), b: &SparseBwd, s: SparseShape, scale: f32, acc_kv: bool) -> Result<Vec<Step>, String> {
    if s.head_dim > MAX_HEAD_DIM {
        return Err(format!("sparse_attn_sink holds heads of at most {MAX_HEAD_DIM} channels, these have {}", s.head_dim));
    }
    let base = [s.rows, s.heads, s.head_dim, s.topk, s.kv_rows, f(scale)];
    // the query half: its cooperative twin (one workgroup per query row and head, `sparse_attn_sink_bwd_q_rows`) where the
    // handle carries it and `select::Op::SparseAttention` picks it on this device, as the forward
    use gpu_core::select::{Dtype, KernelSelector, KernelVariant, Op, OpShape};
    let shape = OpShape { m: s.rows * s.heads, n: s.topk, k: s.head_dim, dtype: Dtype::F32 };
    let coop = gpu_core::select::DefaultSelector.select(Op::SparseAttention, shape, &g.caps()) == KernelVariant::WorkgroupPerOutput;
    let bufs = [b.q, b.kv, b.sink, b.idx, b.dout, b.pds, b.dq, b.dsink];
    let mut steps = vec![match g.twin_of(kernels.0).filter(|_| coop) {
        Some(twin) => g.dispatch(twin, &bufs, &base, gpu_core::Dispatch::Workgroups(s.rows * s.heads)),
        None => g.step(kernels.0, &bufs, &base, s.rows * s.heads),
    }];
    let mut p = base.to_vec();
    p.push(acc_kv as u32);
    if s.kv_rows == 0 {
        return Ok(steps);
    }
    steps.push(g.step(kernels.1, &[b.q, b.dout, b.pds, b.inv_off, b.inv_ent, b.dkv], &p, s.kv_rows * s.head_dim));
    Ok(steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_lists_follow_the_reference_in_prefill_and_while_the_ring_fills() {
        assert_eq!(window_indices(4, 3, 0), vec![0, -1, -1, 0, 1, -1, 0, 1, 2]);
        assert_eq!(&window_indices(4, 6, 0)[20..], &[2, 3, 4, 5], "query 5 sees the last four rows");
        assert_eq!(window_indices(8, 1, 3), vec![-1, -1, -1, -1, 0, 1, 2, 3], "ring filling: slots past the position are empty");
        assert_eq!(window_indices(4, 1, 9), vec![2, 3, 0, 1], "ring full: oldest slot first");
    }

    /// Spec: one valid index and no sink weight returns that KV row; an all-masked row returns zeros; a sink of
    /// equal logit halves the single row.
    #[test]
    fn a_single_index_is_its_row_and_an_empty_row_is_zero() {
        let s = SparseShape { rows: 2, heads: 1, head_dim: 2, topk: 2, kv_rows: 2 };
        let kv = [1.0, 2.0, 3.0, 4.0];
        let q = [0.0, 0.0, 0.0, 0.0];
        let o = sparse_attn_sink_host(&q, &kv, &[-1e30], &[1, -1, -1, -1], s, 1.0, Numerics::Exact);
        assert_eq!(o, vec![3.0, 4.0, 0.0, 0.0]);
        let o = sparse_attn_sink_host(&q, &kv, &[0.0], &[1, -1, -1, -1], s, 1.0, Numerics::Exact);
        assert_eq!(&o[..2], &[1.5, 2.0]);
    }
}
