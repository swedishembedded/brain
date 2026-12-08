// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for folding fine-tuned adapters into
// base weights exactly and reproducibly, for its clients. If your team needs
// expertise in parameter-efficient fine-tuning infrastructure then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The host-side weight deltas every adapter fold adds: the low-rank product
//! `scale * B A` (LoRA, the direction of DoRA, a third-party LoRA) and the
//! Kronecker product `scale * (W1 kron W2)` (LoKr, device-trained or
//! third-party). Each is written once here; the host `lora::Pair`, the device
//! adapter files' folds, the serving bank's merged tables and the
//! third-party readers all add theirs through these two functions.
//!
//! Both accumulate straight into the base buffer, one task per block of output
//! rows. Rows are disjoint and each keeps its inner walk in ascending order, so
//! the result is bit-identical to the serial loop whatever the thread count:
//! an adapted generation must not depend on the host it ran on. A term whose
//! scaled factor is zero is skipped, so a fresh adapter (`B = 0`) leaves the
//! base bit for bit as it was.

use backend_cpu::par;

/// `w[(row0 + o) * row_stride + col0 + i] += (scale * B[o, k]) * A[k, i]`, summed
/// over `k` in ascending order: `A` is `[r, in]`, `B` is `[out, r]`, row-major.
/// `row0` places the product in a row slice of a fused tensor, `col0` and
/// `row_stride` in a column split; a whole `[out, in]` tensor is
/// [`low_rank`].
#[allow(clippy::too_many_arguments)]
pub fn low_rank_strided(w: &mut [f32], a: &[f32], b: &[f32], r: usize, scale: f32, row0: usize, row_stride: usize, col0: usize) {
    let (inn, out) = (a.len() / r, b.len() / r);
    assert!(a.len() == r * inn && b.len() == out * r, "low-rank delta: A holds {} and B {} values, not whole rank-{r} matrices", a.len(), b.len());
    assert!(col0 + inn <= row_stride && (row0 + out) * row_stride <= w.len(), "low-rank delta: a [{out}, {inn}] product at row {row0}, column {col0} does not fit a buffer of {} values in rows of {row_stride}", w.len());
    let span = &mut w[row0 * row_stride..(row0 + out) * row_stride];
    par::rows_mut(span, row_stride, |o, row| {
        let wrow = &mut row[col0..col0 + inn];
        for (k, &bk) in b[o * r..(o + 1) * r].iter().enumerate() {
            let bok = bk * scale;
            if bok == 0.0 {
                continue;
            }
            for (wi, &ai) in wrow.iter_mut().zip(&a[k * inn..(k + 1) * inn]) {
                *wi += bok * ai;
            }
        }
    });
}

/// `W += scale * B A` over a whole row-major `[out, in]` tensor, `A [r, in]`,
/// `B [out, r]`. Panics when `w` is not `out * in` values.
pub fn low_rank(w: &mut [f32], a: &[f32], b: &[f32], r: usize, scale: f32) {
    let (inn, out) = (a.len() / r, b.len() / r);
    assert_eq!(w.len(), out * inn, "low-rank delta: the base weight holds {} values, the rank-{r} pair is [{out}, {inn}]", w.len());
    low_rank_strided(w, a, b, r, scale, 0, inn, 0);
}

/// `W[i1 * r2 + i2, j1 * c2 + j2] += (W1[i1, j1] * scale) * W2[i2, j2]`: the
/// Kronecker product of `W1 [r1, c1]` and `W2 [r2, c2]`, never materialized
/// (on a 12288 x 4096 linear it would be 50M floats added once). Panics when
/// `w` is not `[r1 * r2, c1 * c2]`.
pub fn kronecker(w: &mut [f32], w1: &[f32], (r1, c1): (usize, usize), w2: &[f32], (r2, c2): (usize, usize), scale: f32) {
    assert!(w1.len() == r1 * c1 && w2.len() == r2 * c2, "Kronecker delta: factors of {} and {} values are not [{r1}, {c1}] and [{r2}, {c2}]", w1.len(), w2.len());
    let stride = c1 * c2;
    assert_eq!(w.len(), r1 * r2 * stride, "Kronecker delta: the base weight holds {} values, the product is [{}, {stride}]", w.len(), r1 * r2);
    par::rows_mut(w, stride, |o, row| {
        let (i1, i2) = (o / r2, o % r2);
        let w2row = &w2[i2 * c2..(i2 + 1) * c2];
        for j1 in 0..c1 {
            let s = w1[i1 * c1 + j1] * scale;
            if s == 0.0 {
                continue;
            }
            for (wi, &v) in row[j1 * c2..(j1 + 1) * c2].iter_mut().zip(w2row) {
                *wi += s * v;
            }
        }
    });
}
