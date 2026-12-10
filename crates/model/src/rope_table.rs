// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The table-driven half-split RoPE that several decoders share: a host-built
//! `(cos, sin)` table, its device upload, and the `rope2d` dispatch that
//! rotates a buffer in place.
//!
//! Swedish Embedded AB implements solutions for rotary position encodings in
//! long-context decoders for its clients. If your team needs expertise in
//! position encodings and their numerical parity with a reference then you can
//! procure our services by sending an email to info@swedishembedded.com.
//!
//! `rope2d.wgsl` pairs channel `d` with `d + half` of each head
//! (`y1 = x1 cos - x2 sin`, `y2 = x2 cos + x1 sin`) and reads the angle from a
//! `[rows, half]` table shared by every head of one dispatch, which is the
//! rotation `rotate_half` implements in the Hugging Face decoders. A model
//! chooses its table (the plain reciprocal-power one below, a partially
//! rotating one, a per-head one built from a position grid); the dispatch and
//! the upload are the same for all of them.

use gpu_core::{f, DeviceBuffer, Gpu, Step};

/// Row-major `[t, half]` cosine and sine tables for positions `0..t`.
#[derive(Clone, Debug)]
pub struct RopeTable {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub half: usize,
    pub t: usize,
}

/// The plain table for `head_dim`-wide heads at base `theta`: `inv_freq[i] =
/// 1 / theta^(2i/head_dim)` and `angle = position * inv_freq`, all in f32 as
/// the reference decoders compute them (`rope_scaling::base_inv_freq` is the
/// same reciprocal power).
pub fn half_split_table(head_dim: usize, theta: f32, t: usize) -> RopeTable {
    inv_freq_table(&crate::rope_scaling::base_inv_freq(head_dim as u32, theta), t)
}

/// The table of any per-pair frequency schedule (`crate::rope_scaling::inv_freq`, YaRN included) for positions
/// `0..t`: `angle = f32(position) * inv_freq[i]`, its cosine and sine in f32, as a reference's
/// `torch.polar(ones, outer(arange(t), freqs))` holds them. The table carries no YaRN `attention_factor`: a caller
/// whose reference applies none (DeepSeek V4) simply drops it, one that does scales its scores.
pub fn inv_freq_table(inv_freq: &[f32], t: usize) -> RopeTable {
    inv_freq_rows(inv_freq, 0, t)
}

/// [`inv_freq_table`]'s rows for positions `start..start + t` only, row `0` holding position `start`: what a cached
/// decode step needs without building the table of every earlier position.
pub fn inv_freq_rows(inv_freq: &[f32], start: usize, t: usize) -> RopeTable {
    let half = inv_freq.len();
    let mut cos = Vec::with_capacity(t * half);
    let mut sin = Vec::with_capacity(t * half);
    for pos in start..start + t {
        for inv in inv_freq {
            let angle = pos as f32 * inv;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    RopeTable { cos, sin, half, t }
}

/// The pipeline [`rope_pairs_at_step`] dispatches, for a model's kernel list.
pub const PAIRS_AT_KERNELS: [(&str, &str); 1] = [("rope_pairs_at", kernels::ROPE_PAIRS_AT)];

/// Where an interleaved partial RoPE acts within a row: `heads` heads `head_stride` apart in rows of `row_stride`,
/// rotating the `2 * half` channels from `off` of each head (the last `rope_dim` channels of a `head_dim`-wide head
/// are `off = head_dim - rope_dim`, `half = rope_dim / 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairWindow {
    pub heads: u32,
    pub head_stride: u32,
    pub row_stride: u32,
    pub off: u32,
    pub half: u32,
}

impl PairWindow {
    /// The last `rope_dim` channels of each of `heads` contiguous `head_dim`-wide heads.
    pub fn tail(heads: u32, head_dim: u32, rope_dim: u32) -> PairWindow {
        assert!(rope_dim.is_multiple_of(2) && rope_dim <= head_dim, "rope_dim {rope_dim} must be even and fit head_dim {head_dim}");
        PairWindow { heads, head_stride: head_dim, row_stride: heads * head_dim, off: head_dim - rope_dim, half: rope_dim / 2 }
    }

    /// The host reference of [`rope_pairs_at_step`] (`crate::hostmath::rope_pairs_at_rows`): rotate `buf` (one row
    /// per entry of `pos`) in place, `inverse` applying the conjugate rotation.
    pub fn apply_host(&self, buf: &mut [f32], pos: &[u32], table: &RopeTable, inverse: bool) {
        assert_eq!(table.half, self.half as usize, "table width");
        assert!(pos.iter().all(|&p| (p as usize) < table.t), "a position past the table's {} rows", table.t);
        let w = *self;
        let sign = if inverse { -1.0 } else { 1.0 };
        crate::hostmath::rope_pairs_at_rows(buf, pos, w.heads as usize, w.head_stride as usize, w.row_stride as usize, w.off as usize, w.half as usize, &table.cos, &table.sin, sign);
    }
}

/// One `rope_pairs_at` dispatch: rotate the [`PairWindow`] of each of `rows` rows of `buf` in place, row `r` by table
/// row `pos[r]` (a `u32` buffer) of the uploaded `rope` table; `inverse` applies the conjugate rotation. `kernel` is
/// the index of `rope_pairs_at` ([`PAIRS_AT_KERNELS`]) in the caller's kernel table.
#[allow(clippy::too_many_arguments)]
pub fn rope_pairs_at_step(gpu: &Gpu, kernel: usize, buf: &DeviceBuffer, pos: &DeviceBuffer, rope: &DeviceRope, rows: u32, w: PairWindow, inverse: bool) -> Step {
    assert_eq!(rope.half, w.half, "table width");
    let sign = if inverse { -1.0 } else { 1.0 };
    gpu.step(kernel, &[buf, pos, &rope.cos, &rope.sin], &[rows, w.heads, w.head_stride, w.row_stride, w.off, w.half, f(sign)], rows * w.heads * w.half)
}

/// A [`RopeTable`] resident on the device. `half` travels with the buffers so
/// the dispatch cannot be given a width the table was not built for.
pub struct DeviceRope {
    pub cos: DeviceBuffer,
    pub sin: DeviceBuffer,
    pub half: u32,
}

impl DeviceRope {
    pub fn upload(gpu: &Gpu, table: &RopeTable) -> DeviceRope {
        let cos = gpu.storage(table.cos.len() as u64);
        gpu.write_f32(&cos, &table.cos);
        let sin = gpu.storage(table.sin.len() as u64);
        gpu.write_f32(&sin, &table.sin);
        DeviceRope { cos, sin, half: table.half as u32 }
    }

    /// Rotate `heads` heads of every row of `buf` (`[rows, row_stride]`) in
    /// place. `kernel` is the index of `rope2d` in the caller's kernel table.
    pub fn apply(&self, gpu: &Gpu, kernel: usize, buf: &DeviceBuffer, rows: u32, heads: u32, row_stride: u32) -> Step {
        rope2d_step(gpu, kernel, buf, &self.cos, &self.sin, rows, heads, self.half, row_stride, 0)
    }
}

/// One `rope2d` dispatch: rotate `heads` heads, `2 * half` channels each, of
/// the `rows` rows of `buf` (row stride `row_stride`, region starting at
/// channel `off`), row `r` reading table row `r`.
#[allow(clippy::too_many_arguments)]
pub fn rope2d_step(gpu: &Gpu, kernel: usize, buf: &DeviceBuffer, cos: &DeviceBuffer, sin: &DeviceBuffer, rows: u32, heads: u32, half: u32, row_stride: u32, off: u32) -> Step {
    gpu.step(kernel, &[buf, cos, sin], &[rows, heads, half, row_stride, off, rows, f(1.0)], rows * heads * half)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_zero_is_the_identity_and_every_row_is_a_unit_rotation() {
        let t = half_split_table(16, 10_000.0, 5);
        assert_eq!((t.half, t.t), (8, 5));
        assert!(t.cos[..8].iter().all(|c| *c == 1.0) && t.sin[..8].iter().all(|s| *s == 0.0));
        for (c, s) in t.cos.iter().zip(&t.sin) {
            assert!((c * c + s * s - 1.0).abs() < 1e-6);
        }
        // Frequency 0 rotates by one radian per position; the slowest by far less.
        assert!((t.sin[8] - 1.0f32.sin()).abs() < 1e-6);
        assert!(t.sin[8 + 7].abs() < 1e-2);
    }
}
