// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for compressed and sparse KV caches with numerical parity to the
// reference for its clients. If your team needs expertise in porting such caches onto its own engine, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The KV compressor of DeepSeek V4 (`inference/model.py:429-485`, spec `deepseek41.md` §4.2), model-agnostic:
//! `ratio` consecutive tokens collapse into one latent KV row.
//!
//! ```text
//! ratio 1:   c_t = rms(wkv · a_t ; norm)                     (one latent per token, no gate)
//! ratio r>1: k_t = wkv · a_t,  g_t = wgate · a_t             (f32)
//!            c_j[d] = sum_i softmax_i(g_{jr+i}[d]) · k_{jr+i}[d]       group j = tokens jr .. jr+r-1
//!            c_j = rms(c_j ; norm)
//! ```
//!
//! The projections and the RMSNorm are the shared linear and norm; this module owns the pooling
//! ([`gated_pool_host`], `gated_pool.wgsl`), the carry of an incomplete group across steps ([`CompressorState`]:
//! a prefill of `S` tokens emits `floor(S / r)` latents and parks the remainder; a decode step at position `t`
//! emits one when `(t + 1) % r == 0`), and the position each latent is rotated at ([`compressed_positions`]: latent
//! `j` stands for the first token of its group, position `j * r`). After the compressor the reference rotates the
//! latent's RoPE tail at that position and fake-quantizes it with [`crate::act_quant::FakeQuant::E2m1E4m3x16`].

use gpu_core::{DeviceBuffer, Gpu, Step};

/// The pipeline [`gated_pool_step`] dispatches, for a model's kernel list.
pub const KERNELS: [(&str, &str); 1] = [("gated_pool", kernels::GATED_POOL)];

/// The host reference of `gated_pool.wgsl`: `kv` and `score` are `[groups * ratio, d]`; returns `[groups, d]`,
/// `out[j, c] = sum_i softmax_i(score[j*ratio + i, c]) * kv[j*ratio + i, c]`.
pub fn gated_pool_host(kv: &[f32], score: &[f32], groups: usize, ratio: usize, d: usize) -> Vec<f32> {
    assert!(kv.len() == groups * ratio * d && score.len() == kv.len(), "gated_pool_host: [groups * ratio, d] operands");
    let mut out = vec![0.0f32; groups * d];
    for j in 0..groups {
        for c in 0..d {
            let at = |i: usize| (j * ratio + i) * d + c;
            let mx = (0..ratio).map(|i| score[at(i)]).fold(f32::NEG_INFINITY, f32::max);
            let sum = (0..ratio).fold(0.0f32, |a, i| a + (score[at(i)] - mx).exp());
            out[j * d + c] = (0..ratio).fold(0.0f32, |a, i| a + kv[at(i)] * ((score[at(i)] - mx).exp() / sum));
        }
    }
    out
}

/// One `gated_pool` dispatch over `groups` groups of `ratio` rows of width `d`. `kernel` is the index of
/// `gated_pool` ([`KERNELS`]) in the caller's kernel table.
#[allow(clippy::too_many_arguments)]
pub fn gated_pool_step(g: &Gpu, kernel: usize, kv: &DeviceBuffer, score: &DeviceBuffer, out: &DeviceBuffer, groups: u32, ratio: u32, d: u32) -> Step {
    g.step(kernel, &[kv, score, out], &[groups, ratio, d], groups * d)
}

/// The pipeline [`gated_pool_bwd_step`] dispatches, for a model's kernel list.
pub const BWD_KERNELS: [(&str, &str); 1] = [("gated_pool_bwd", kernels::GATED_POOL_BWD)];

/// The host reference of `gated_pool_bwd.wgsl`: for the pooling of [`gated_pool_host`] and the gradient `dout`
/// (`[groups, d]`) of its output, `(dkv, dscore)` (`[groups * ratio, d]` each): with `w_i` the softmax weights,
/// `dkv_i = w_i dout` and `dscore_i = w_i (kv_i - out) dout`.
pub fn gated_pool_bwd_host(kv: &[f32], score: &[f32], dout: &[f32], groups: usize, ratio: usize, d: usize) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(dout.len(), groups * d, "gated_pool_bwd_host: dout is [groups, d]");
    let out = gated_pool_host(kv, score, groups, ratio, d);
    let (mut dkv, mut dscore) = (vec![0.0f32; kv.len()], vec![0.0f32; kv.len()]);
    for j in 0..groups {
        for c in 0..d {
            let at = |i: usize| (j * ratio + i) * d + c;
            let mx = (0..ratio).map(|i| score[at(i)]).fold(f32::NEG_INFINITY, f32::max);
            let sum = (0..ratio).fold(0.0f32, |a, i| a + (score[at(i)] - mx).exp());
            for i in 0..ratio {
                let w = (score[at(i)] - mx).exp() / sum;
                dkv[at(i)] = w * dout[j * d + c];
                dscore[at(i)] = w * (kv[at(i)] - out[j * d + c]) * dout[j * d + c];
            }
        }
    }
    (dkv, dscore)
}

/// The backward of [`gated_pool_step`]: `dkv` and `dscore` (`[groups * ratio, d]`, written) from `dout` (`[groups, d]`).
/// `kernel` is the index of `gated_pool_bwd` ([`BWD_KERNELS`]).
#[allow(clippy::too_many_arguments)]
pub fn gated_pool_bwd_step(g: &Gpu, kernel: usize, kv: &DeviceBuffer, score: &DeviceBuffer, dout: &DeviceBuffer, dkv: &DeviceBuffer, dscore: &DeviceBuffer, groups: u32, ratio: u32, d: u32) -> Step {
    g.step(kernel, &[kv, score, dout, dkv, dscore], &[groups, ratio, d], groups * d)
}

/// The positions the latents `first .. first + count` are rotated at: `j * ratio`.
pub fn compressed_positions(first: u32, count: u32, ratio: u32) -> Vec<u32> {
    (first..first + count).map(|j| j * ratio).collect()
}

/// Latents visible to a query whose sequence ends at `end` tokens (exclusive): `floor(end / ratio)`.
pub fn compressed_len(end: u32, ratio: u32) -> u32 {
    end / ratio
}

/// The incomplete group a compressor carries between steps (`kv_state` / `score_state`), for `ratio > 1`. It holds
/// the projected (pre-norm) rows; the caller norms what it returns.
#[derive(Clone, Debug)]
pub struct CompressorState {
    ratio: usize,
    d: usize,
    kv: Vec<f32>,
    score: Vec<f32>,
}

impl CompressorState {
    pub fn new(ratio: usize, d: usize) -> CompressorState {
        assert!(ratio > 1, "a ratio-1 compressor pools nothing and carries no state");
        CompressorState { ratio, d, kv: vec![0.0; ratio * d], score: vec![f32::NEG_INFINITY; ratio * d] }
    }

    /// A prefill from position 0 of `kv`/`score` (`[rows, d]` each): the pooled latents of every complete group
    /// (`[floor(rows / ratio), d]`), the trailing partial group parked for decode.
    pub fn prefill(&mut self, kv: &[f32], score: &[f32]) -> Vec<f32> {
        let (r, d) = (self.ratio, self.d);
        let rows = kv.len() / d;
        assert!(kv.len() == rows * d && score.len() == kv.len(), "CompressorState::prefill: [rows, d] operands");
        let groups = rows / r;
        let cut = groups * r * d;
        self.kv[..kv.len() - cut].copy_from_slice(&kv[cut..]);
        self.score[..kv.len() - cut].copy_from_slice(&score[cut..]);
        gated_pool_host(&kv[..cut], &score[..cut], groups, r, d)
    }

    /// One decode token at position `pos`: parks it in slot `pos % ratio`, and returns the pooled latent (`[d]`) when
    /// it completes its group.
    pub fn decode(&mut self, pos: u32, kv: &[f32], score: &[f32]) -> Option<Vec<f32>> {
        let (r, d) = (self.ratio, self.d);
        assert!(kv.len() == d && score.len() == d, "CompressorState::decode: one row of {d}");
        let slot = pos as usize % r;
        self.kv[slot * d..][..d].copy_from_slice(kv);
        self.score[slot * d..][..d].copy_from_slice(score);
        ((pos as usize + 1).is_multiple_of(r)).then(|| gated_pool_host(&self.kv, &self.score, 1, r, d))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Spec: equal scores average the group; a dominant score selects its row; the prefill remainder and the decode
    /// tokens that complete its group pool exactly as one prefill over the whole group would.
    #[test]
    fn pooling_averages_selects_and_carries_the_partial_group() {
        let kv = [1.0, 10.0, 3.0, 30.0];
        assert_eq!(gated_pool_host(&kv, &[0.0; 4], 1, 2, 2), vec![2.0, 20.0]);
        assert_eq!(gated_pool_host(&kv, &[0.0, 200.0, 0.0, -200.0], 1, 2, 2), vec![2.0, 10.0]);
        let (kv5, sc5): (Vec<f32>, Vec<f32>) = (0..10).map(|i| (i as f32 * 0.5 - 1.0, ((i * 7) % 5) as f32 * 0.3)).unzip();
        let whole = gated_pool_host(&kv5[..8], &sc5[..8], 2, 2, 2);
        let mut st = CompressorState::new(2, 2);
        let pre = st.prefill(&kv5[..6], &sc5[..6]);
        assert_eq!(pre, whole[..2]);
        assert_eq!(st.decode(3, &kv5[6..8], &sc5[6..8]), Some(whole[2..].to_vec()));
        assert_eq!(st.decode(4, &kv5[8..10], &sc5[8..10]), None);
        assert_eq!(compressed_positions(1, 3, 2), vec![2, 4, 6]);
        assert_eq!(compressed_len(7, 2), 3);
    }
}
