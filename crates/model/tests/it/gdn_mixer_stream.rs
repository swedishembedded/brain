// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Splitting a sequence into ROUNDS and threading `model::gdn_mixer::
//! GdnStream` through them must reproduce the one-shot whole-sequence
//! `gdn_mixer_fwd` over the same rows. This is the spec of the chunked-prefill
//! seam: a Gated-DeltaNet layer carries TWO pieces of state across a round
//! boundary - `gdn_chunk_fwd`'s recurrent `final_state` and the causal conv's
//! `K-1`-row input tail - and getting either wrong produces an output that is
//! wrong only in the rows near the boundary, which a whole-model end-to-end
//! comparison dilutes into fp32 noise (measured: a completely DROPPED
//! recurrent state moved `qwen35`'s final hidden state by 5e-7 on random
//! weights). Here the mixer's own output is compared directly, where the same
//! error is four orders of magnitude larger and impossible to miss.
//!
//! The rounds deliberately use different lengths AND different internal chunk
//! sizes from each other and from the whole-sequence reference, since a real
//! prefill's last round is ragged and `gdn::gdn_chunk_size` picks a different
//! chunk for it.

use data::rng::{random_seed, Lcg};
use gpu_core::Gpu;
use model::gdn::GdnShape;
use model::gdn_mixer::{gdn_mixer_fwd, gdn_mixer_stream_fwd, GdnMixerIds, GdnMixerShape, GdnMixerWeights, GdnOutputGate, GdnStream, FORWARD_KERNELS};

/// nvh=2, khd=3, vhd=4, nkh=1 (group 2), conv kernel 3 - the same tiny,
/// pairwise-distinct shape `gdn_mixer_equivalence.rs` uses, with `t`/`chunk`
/// supplied per call.
fn shape(t: u32, chunk: u32) -> GdnMixerShape {
    GdnMixerShape { gdn: GdnShape { b: 1, h: 2, t, dk: 3, dv: 4, chunk }, nkh: 1, conv_kernel: 3, rms_eps: 1e-6, out_gate: GdnOutputGate::Silu }
}

fn maxabs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
}

#[brain_testutil::test]
fn threading_the_stream_state_across_rounds_matches_the_whole_sequence_forward() {
    let g = Gpu::new_cpu(FORWARD_KERNELS);
    let whole = shape(8, 2);
    let (conv_dim, value_dim, nvh, khd, vhd) = (whole.conv_dim(), whole.value_dim(), whole.gdn.h, whole.gdn.dk, whole.gdn.dv);
    let t = whole.gdn.t;

    let mut rng = Lcg::new(random_seed());
    let mixed_qkv_h = rng.vec_scaled((t * conv_dim) as usize, 1.0);
    let bproj_h = rng.vec_scaled((t * nvh) as usize, 1.0);
    let aproj_h = rng.vec_scaled((t * nvh) as usize, 1.0);
    let z_h = rng.vec_scaled((t * value_dim) as usize, 1.0);
    let conv1d_weight = g.storage_init("conv1d_weight", &rng.vec_scaled(conv_dim as usize * whole.conv_kernel as usize, 1.0));
    let a_log = g.storage_init("a_log", &rng.vec_scaled(nvh as usize, 1.0));
    let dt_bias = g.storage_init("dt_bias", &rng.vec_scaled(nvh as usize, 1.0));
    let norm_weight = g.storage_init("norm_weight", &rng.vec_scaled(vhd as usize, 1.0));
    let ones_khd = g.storage_init("ones_khd", &vec![1.0f32; khd as usize]);
    let w = GdnMixerWeights { conv1d_weight: &conv1d_weight, a_log: &a_log, dt_bias: &dt_bias, norm_weight: &norm_weight, ones_khd: &ones_khd };
    let ids = GdnMixerIds::resolve_forward(&g);

    // Reference: the whole 8 rows in one call, fresh state.
    let want = {
        let mixed_qkv = g.storage_init("mixed_qkv", &mixed_qkv_h);
        let bproj = g.storage_init("bproj", &bproj_h);
        let aproj = g.storage_init("aproj", &aproj_h);
        let z = g.storage_init("z", &z_h);
        let (gated, _) = gdn_mixer_fwd(&g, &ids, &whole, &w, &mixed_qkv, &bproj, &aproj, &z, t, false);
        g.read(&gated, (t * value_dim) as usize)
    };

    // Under test: the same rows in two rounds of different lengths and
    // different internal chunk sizes, threading one GdnStream. Both buffers
    // start zeroed, which is what a fresh sequence means.
    let state = g.storage(whole.gdn.bh() as u64 * khd as u64 * vhd as u64);
    let hist = g.storage(conv_dim as u64 * (whole.conv_kernel - 1) as u64);
    g.submit(&[&state, &hist], &[]);

    let mut got: Vec<f32> = Vec::new();
    let mut row = 0u32;
    for (rows, chunk) in [(3u32, 1u32), (5u32, 5u32)] {
        let sl = |v: &[f32], width: u32| v[(row * width) as usize..((row + rows) * width) as usize].to_vec();
        let mixed_qkv = g.storage_init("mixed_qkv", &sl(&mixed_qkv_h, conv_dim));
        let bproj = g.storage_init("bproj", &sl(&bproj_h, nvh));
        let aproj = g.storage_init("aproj", &sl(&aproj_h, nvh));
        let z = g.storage_init("z", &sl(&z_h, value_dim));
        let cont = GdnStream { state: &state, hist: &hist };
        let (gated, _) = gdn_mixer_stream_fwd(&g, &ids, &shape(rows, chunk), &w, &mixed_qkv, &bproj, &aproj, &z, rows, false, Some(cont));
        got.extend(g.read(&gated, (rows * value_dim) as usize));
        row += rows;
    }

    let err = maxabs(&got, &want);
    println!("gdn_mixer_stream: 3+5 rounds vs one 8-row forward, maxabs = {err:e}");
    assert!(err < 1e-5, "streamed rounds diverged from the whole-sequence forward: maxabs={err}");
}

/// The gated norm's gate activation is the shape's: a sigmoid gate (Qwen4's `output_gate_type`) scales the same normed
/// output by `sigmoid(z)` where the default scales it by `silu(z) = z * sigmoid(z)`, so the two outputs differ by exactly
/// the factor `z` per element.
#[brain_testutil::test]
fn the_sigmoid_output_gate_scales_the_normed_output_by_sigmoid_z() {
    let g = Gpu::new_cpu(FORWARD_KERNELS);
    let silu_shape = shape(6, 2);
    let sigmoid_shape = GdnMixerShape { out_gate: GdnOutputGate::Sigmoid, ..silu_shape };
    let (conv_dim, value_dim, nvh, khd, vhd, t) = (silu_shape.conv_dim(), silu_shape.value_dim(), silu_shape.gdn.h, silu_shape.gdn.dk, silu_shape.gdn.dv, silu_shape.gdn.t);

    let mut rng = Lcg::new(random_seed());
    let mixed_qkv = g.storage_init("mixed_qkv", &rng.vec_scaled((t * conv_dim) as usize, 1.0));
    let bproj = g.storage_init("bproj", &rng.vec_scaled((t * nvh) as usize, 1.0));
    let aproj = g.storage_init("aproj", &rng.vec_scaled((t * nvh) as usize, 1.0));
    let z_h = rng.vec_scaled((t * value_dim) as usize, 1.0);
    let z = g.storage_init("z", &z_h);
    let conv1d_weight = g.storage_init("conv1d_weight", &rng.vec_scaled(conv_dim as usize * silu_shape.conv_kernel as usize, 1.0));
    let a_log = g.storage_init("a_log", &rng.vec_scaled(nvh as usize, 1.0));
    let dt_bias = g.storage_init("dt_bias", &rng.vec_scaled(nvh as usize, 1.0));
    let norm_weight = g.storage_init("norm_weight", &rng.vec_scaled(vhd as usize, 1.0));
    let ones_khd = g.storage_init("ones_khd", &vec![1.0f32; khd as usize]);
    let w = GdnMixerWeights { conv1d_weight: &conv1d_weight, a_log: &a_log, dt_bias: &dt_bias, norm_weight: &norm_weight, ones_khd: &ones_khd };
    let ids = GdnMixerIds::resolve_forward(&g);
    let run = |sh: &GdnMixerShape| {
        let (gated, _) = gdn_mixer_fwd(&g, &ids, sh, &w, &mixed_qkv, &bproj, &aproj, &z, t, false);
        g.read(&gated, (t * value_dim) as usize)
    };
    let (by_silu, by_sigmoid) = (run(&silu_shape), run(&sigmoid_shape));
    let scale = by_silu.iter().fold(0f32, |m, v| m.max(v.abs()));
    let err = by_sigmoid.iter().zip(&by_silu).zip(&z_h).fold(0f32, |m, ((s, l), z)| m.max((s * z - l).abs())) / scale;
    assert!(err < 1e-5, "sigmoid-gated output times z differs from the SiLU-gated output by {err:e} (relative)");
    assert!(by_sigmoid.iter().zip(&by_silu).any(|(s, l)| (s - l).abs() > 1e-3 * scale), "the two gates must differ");
}
