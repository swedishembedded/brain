// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for attention that spends compute only where a sequence needs it, inside
// a real trainer, for its clients. If your team needs expertise in sparse and conditional attention then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The host side of gpt2's Nestor attention (`Gpt::enable_nestor`): every `(sequence, head)` of a packed
//! `[b * t, 3 d]` q|k|v buffer through [`model::nestor`], the selections kept for the backward, and the executed cost
//! summed. Host math: it runs on the CPU and ignores the device, so the trainer offers it on the CPU device only.

use model::nestor::{self, Cost, Selection};

/// The nested routing of every head ([`nestor::Shape`] without the sequence length and head width, which the model
/// supplies).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NestorRouting {
    /// Tokens per fine block.
    pub fine: usize,
    /// Fine blocks per coarse group.
    pub coarse: usize,
    /// Earlier coarse groups a query keeps.
    pub keep_coarse: usize,
    /// Fine blocks a query keeps inside each other kept group.
    pub keep_fine: usize,
}

/// The layout of one layer's packed attention input.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Heads {
    pub b: usize,
    pub t: usize,
    pub heads: usize,
    pub hd: usize,
}

impl Heads {
    fn d(&self) -> usize {
        self.heads * self.hd
    }

    fn shape(&self, r: NestorRouting) -> nestor::Shape {
        nestor::Shape { n: self.t, d: self.hd, fine: r.fine, coarse: r.coarse, keep_coarse: r.keep_coarse, keep_fine: r.keep_fine }
    }

    /// Head `h` of sequence `b`, region `off` (0 q, 1 k, 2 v) of the packed `[b * t, 3 d]` rows, as `[t, hd]`.
    fn gather(&self, packed: &[f32], b: usize, h: usize, region: usize) -> Vec<f32> {
        let (d, hd) = (self.d(), self.hd);
        (0..self.t).flat_map(|i| packed[(b * self.t + i) * 3 * d + region * d + h * hd..][..hd].iter().copied()).collect()
    }

    /// Write `[t, hd]` into head `h` of sequence `b` of `[b * t, width]` rows at column `col`.
    fn scatter(&self, rows: &mut [f32], width: usize, col: usize, b: usize, h: usize, values: &[f32]) {
        let hd = self.hd;
        for i in 0..self.t {
            rows[(b * self.t + i) * width + col + h * hd..][..hd].copy_from_slice(&values[i * hd..(i + 1) * hd]);
        }
    }
}

/// Nestor attention over every `(sequence, head)` of `qkv`: the context `[b * t, d]`, each one's selection (sequence
/// major) and the summed cost.
pub(crate) fn forward(qkv: &[f32], heads: Heads, routing: NestorRouting) -> Result<(Vec<f32>, Vec<Selection>, Cost), String> {
    let d = heads.d();
    let mut ctx = vec![0.0f32; heads.b * heads.t * d];
    let mut sels = Vec::with_capacity(heads.b * heads.heads);
    let mut cost = Cost { routing: 0, attention: 0, dense: 0 };
    for b in 0..heads.b {
        for h in 0..heads.heads {
            let (q, k, v) = (heads.gather(qkv, b, h, 0), heads.gather(qkv, b, h, 1), heads.gather(qkv, b, h, 2));
            let (out, sel, c) = nestor::forward(&q, &k, &v, heads.shape(routing))?;
            heads.scatter(&mut ctx, d, 0, b, h, &out);
            sels.push(sel);
            cost = Cost { routing: cost.routing + c.routing, attention: cost.attention + c.attention, dense: cost.dense + c.dense };
        }
    }
    Ok((ctx, sels, cost))
}

/// The packed `[b * t, 3 d]` gradient of `qkv` under the context gradient `d_ctx` `[b * t, d]`, the selections held.
pub(crate) fn backward(qkv: &[f32], d_ctx: &[f32], sels: &[Selection], heads: Heads, routing: NestorRouting) -> Result<Vec<f32>, String> {
    let d = heads.d();
    let mut d_qkv = vec![0.0f32; heads.b * heads.t * 3 * d];
    for b in 0..heads.b {
        for h in 0..heads.heads {
            let (q, k, v) = (heads.gather(qkv, b, h, 0), heads.gather(qkv, b, h, 1), heads.gather(qkv, b, h, 2));
            let dout: Vec<f32> = (0..heads.t).flat_map(|i| d_ctx[(b * heads.t + i) * d + h * heads.hd..][..heads.hd].iter().copied()).collect();
            let (dq, dk, dv) = nestor::backward(&q, &k, &v, &dout, heads.shape(routing), &sels[b * heads.heads + h])?;
            for (region, g) in [dq, dk, dv].iter().enumerate() {
                heads.scatter(&mut d_qkv, 3 * d, region * d, b, h, g);
            }
        }
    }
    Ok(d_qkv)
}
