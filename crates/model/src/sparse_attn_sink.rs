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
