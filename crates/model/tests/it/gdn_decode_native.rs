// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The native `gdn_decode` kernel (`kernels_cuda`, `cu/gdn_decode.cu`) - one
//! Gated DeltaNet decode step in a single launch - against the nineteen-kernel
//! WGSL chain `gdn_mixer_decode_fwd` dispatches, on the same device from the
//! same inputs.
//!
//! Swedish Embedded AB implements bit-exact fused kernels for linear-attention
//! decode. If your team needs expertise in replacing a recurrent layer's chain
//! of tiny kernels with one launch without moving a single output bit, you can
//! procure our services by sending an email to info@swedishembedded.com.
//!
//! The claim is BYTE-identity of everything the step produces: the layer's
//! output, the recurrent state, and the conv window it rewrites in place. The
//! kernel keeps every reduction in the chain's own order (the conv taps, the L2
//! and RMS sums, the two state contractions over the key index), so identity is
//! achievable and a tolerance would only hide a defect.
//!
//! Inputs start from RANDOM non-zero state and window - a zero state makes the
//! delta-rule update and most layout mix-ups invisible - and cover every key
//! head count and group size the block shape serves.

use gpu_core::conv::ConvKernels;
use data::rng::{random_seed, Lcg};
use gpu_core::Gpu;
use model::block::{KernelIds, UNREGISTERED};
use model::gdn::{GdnBwdIds, GdnConvIds, GdnIds, GdnShape};
use model::gdn_mixer::{gdn_mixer_decode_fused, gdn_mixer_decode_fwd, gdn_mixer_decode_pooled_fused, gdn_mixer_decode_pooled_fused_into, gdn_mixer_decode_pooled_qkvz, gdn_mixer_decode_state_fwd, gdn_mixer_rows_fused, GdnDecodeState, GdnMixerDecodeIds, GdnMixerIds, GdnMixerShape, GdnMixerWeights, GdnPoolRows, GdnStream};

const KERNELS: &[(&str, &str)] = &[
    ("rmsnorm", kernels::RMSNORM),
    ("conv1d", kernels::CONV1D),
    ("bmm", kernels::BMM),
    ("bmm_acc", kernels::BMM_ACC),
    ("gdn_chunk_cumsum_step", kernels::GDN_CHUNK_CUMSUM_STEP),
    ("gdn_decay_mask", kernels::GDN_DECAY_MASK),
    ("gdn_mask_strict_lower", kernels::GDN_MASK_STRICT_LOWER),
    ("gdn_ut_step", kernels::GDN_UT_STEP),
    ("gdn_add_identity", kernels::GDN_ADD_IDENTITY),
    ("scale_row", kernels::SCALE_ROW),
    ("gdn_row_scale_off", kernels::GDN_ROW_SCALE_OFF),
    ("gdn_decay_scale", kernels::GDN_DECAY_SCALE),
    ("gdn_state_decay", kernels::GDN_STATE_DECAY),
    ("exp", kernels::EXP),
    ("sub", kernels::SUB),
    ("mul", kernels::MUL),
    ("region_copy", kernels::REGION_COPY),
    ("nlc_nchw", kernels::NLC_NCHW),
    ("nchw_nlc", kernels::NCHW_NLC),
    ("silu", kernels::SILU),
    ("concat_split", kernels::CONCAT_SPLIT),
    ("concat2", kernels::CONCAT2),
    ("l2norm_scale", kernels::L2NORM_SCALE),
    ("sigmoid", kernels::SIGMOID),
    ("gdn_decay_gate", kernels::GDN_DECAY_GATE),
    ("kv_expand", kernels::KV_EXPAND),
    ("gdn_layout_permute", kernels::GDN_LAYOUT_PERMUTE),
    ("causal_conv1d_step", kernels::CAUSAL_CONV1D_STEP),
    ("splice", kernels::SPLICE),
    ("pool_rows_gather2", kernels::POOL_ROWS_GATHER2),
    ("pool_rows_scatter2", kernels::POOL_ROWS_SCATTER2),
];

fn idx(g: &Gpu, name: &str) -> usize {
    g.kernel_index(name).unwrap_or_else(|| panic!("kernel '{name}' not registered"))
}

fn ids(g: &Gpu) -> GdnMixerIds {
    let bwd = UNREGISTERED;
    GdnMixerIds {
        kernels: KernelIds {
            rmsnorm: idx(g, "rmsnorm"),
            rms_inv: bwd,
            rmsnorm_dx: bwd,
            rmsnorm_dx_rows: bwd,
            rmsnorm_dw: bwd,
            rope: bwd,
            rope_bwd: bwd,
            gqa_scores: bwd,
            gqa_apply: bwd,
            attn_softmax: bwd,
            gqa_dscores: bwd,
            gqa_dv: bwd,
            gqa_dq: bwd,
            gqa_dk: bwd,
            silu_mul: bwd,
            silu_da: bwd,
            silu_db: bwd,
            rmsnorm_rows: bwd,
        },
        conv: ConvKernels { fwd: idx(g, "conv1d"), dx: bwd, dw: bwd },
        chunk: GdnIds {
            bmm: idx(g, "bmm"),
            bmm_acc: idx(g, "bmm_acc"),
            cumsum_step: idx(g, "gdn_chunk_cumsum_step"),
            decay_mask: idx(g, "gdn_decay_mask"),
            mask_strict_lower: idx(g, "gdn_mask_strict_lower"),
            ut_step: idx(g, "gdn_ut_step"),
            add_identity: idx(g, "gdn_add_identity"),
            row_scale: idx(g, "scale_row"),
            row_scale_off: idx(g, "gdn_row_scale_off"),
            decay_scale: idx(g, "gdn_decay_scale"),
            state_decay: idx(g, "gdn_state_decay"),
            exp: idx(g, "exp"),
            sub: idx(g, "sub"),
            mul: idx(g, "mul"),
            region_copy: idx(g, "region_copy"),
            fast: None,
        },
        chunk_bwd: GdnBwdIds {
            splice_add: bwd,
            row_dot: bwd,
            scale_add: bwd,
            reverse_cumsum_step: bwd,
            ut_bwd_dattn0: bwd,
            ut_bwd_dtmat: bwd,
            mask_strict_lower_bwd: bwd,
            decay_mask_bwd: bwd,
            decay_scale_bwd: bwd,
            decay_scale_bwd_last: bwd,
            state_decay_bwd_dscale: bwd,
        },
        nlc_nchw: idx(g, "nlc_nchw"),
        nchw_nlc: idx(g, "nchw_nlc"),
        silu: idx(g, "silu"),
        silu_bwd: bwd,
        concat_split: idx(g, "concat_split"),
        concat2: idx(g, "concat2"),
        l2norm_scale: idx(g, "l2norm_scale"),
        l2norm_scale_dx: bwd,
        sigmoid: idx(g, "sigmoid"),
        sigmoid_bwd: bwd,
        gdn_decay_gate: idx(g, "gdn_decay_gate"),
        gdn_decay_gate_bwd: bwd,
        kv_expand: idx(g, "kv_expand"),
        kv_expand_bwd: bwd,
        gdn_layout_permute: idx(g, "gdn_layout_permute"),
        mul: idx(g, "mul"),
        bias_grad: bwd,
    }
}

fn dec_ids(g: &Gpu) -> GdnMixerDecodeIds {
    GdnMixerDecodeIds { conv: GdnConvIds { causal_conv1d_step: idx(g, "causal_conv1d_step") }, splice: idx(g, "splice") }
}


fn rnd(r: &mut Lcg, n: usize, s: f32) -> Vec<f32> {
    (0..n).map(|_| r.scaled(s)).collect()
}

fn bits(v: Vec<f32>) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

/// Whether this device is offered the native kernels: a CUDA device, with
/// native kernels not withheld (`gpu_core::set_native_kernels`, the A/B
/// switch that pins the WGSL tier).
/// Under it these gates skip, and the "offered only where it can run" test
/// asserts the withholding.
fn is_cuda(g: &Gpu) -> bool {
    g.kind() == "cuda" && g.caps().arch.compute_capability.is_some() && gpu_core::native_kernels_enabled()
}

/// Whether this device is offered the exact GDN fused kernels (any CUDA device the backend supports), native kernels not
/// withheld.
fn offers_gdn(g: &gpu_core::Gpu) -> bool {
    is_cuda(g) && g.has_fused(gpu_core::Fused::GdnDecode)
}

/// Whether this device is also offered the streaming GDN kernels (bulk copies: compute capability 9.0), the plain decode a
/// serving pool takes and the verify that has to reproduce it.
fn offers_gdn_streaming(g: &gpu_core::Gpu) -> bool {
    offers_gdn(g)
        && [gpu_core::Fused::GdnDecodePoolStreamBf16, gpu_core::Fused::GdnVerifyPoolStreamBf16, gpu_core::Fused::GdnRecurPoolStream, gpu_core::Fused::GdnRecurVerifyPoolStream]
            .into_iter()
            .all(|k| g.has_fused(k))
}

/// Run the chain and the fused kernel from identical inputs and compare every
/// output bit.
fn check(g: &Gpu, nkh: u32, group: u32, seed: u64) {
    check_gate(g, nkh, group, seed, model::gdn_mixer::GdnOutputGate::Silu);
}

/// [`check`] with the gated norm's gate `out_gate`.
fn check_gate(g: &Gpu, nkh: u32, group: u32, seed: u64, out_gate: model::gdn_mixer::GdnOutputGate) {
    let (dk, dv, kw) = (128u32, 128u32, 4u32);
    let nvh = nkh * group;
    let shape = GdnMixerShape { gdn: GdnShape { b: 1, h: nvh, t: 1, dk, dv, chunk: 1 }, nkh, conv_kernel: kw, rms_eps: 1e-6, out_gate };
    let (value_dim, conv_dim) = (shape.value_dim(), shape.conv_dim());
    let state_len = (nvh * dk * dv) as usize;
    let hist_len = (conv_dim * (kw - 1)) as usize;

    let mut r = Lcg::new(seed);
    let conv_w = g.storage_init("conv_w", &rnd(&mut r, (conv_dim * kw) as usize, 0.5));
    let a_log = g.storage_init("a_log", &rnd(&mut r, nvh as usize, 0.5));
    let dt_bias = g.storage_init("dt_bias", &rnd(&mut r, nvh as usize, 0.5));
    let norm_w = g.storage_init("norm_w", &rnd(&mut r, dv as usize, 0.5));
    let ones = g.storage_init("ones", &vec![1.0f32; dk as usize]);
    let w = GdnMixerWeights { conv1d_weight: &conv_w, a_log: &a_log, dt_bias: &dt_bias, norm_weight: &norm_w, ones_khd: &ones };

    let mixed = g.storage_init("mixed", &rnd(&mut r, conv_dim as usize, 1.0));
    let bp = g.storage_init("bp", &rnd(&mut r, nvh as usize, 1.0));
    let ap = g.storage_init("ap", &rnd(&mut r, nvh as usize, 1.0));
    let z = g.storage_init("z", &rnd(&mut r, value_dim as usize, 1.0));
    let state0 = rnd(&mut r, state_len, 0.3);
    let hist0 = rnd(&mut r, hist_len, 0.3);

    // The chain.
    let (s_ref, h_ref) = (g.storage_init("state", &state0), g.storage_init("hist", &hist0));
    let gated_ref = gdn_mixer_decode_fwd(g, &ids(g), &dec_ids(g), &shape, &w, &mixed, &bp, &ap, &z, &[GdnStream { state: &s_ref, hist: &h_ref }]);
    // The fused kernel.
    let (s_nat, h_nat) = (g.storage_init("state", &state0), g.storage_init("hist", &hist0));
    let gated_nat = gdn_mixer_decode_fused(g, &shape, &w, &mixed, &bp, &ap, &z, &GdnStream { state: &s_nat, hist: &h_nat })
        .expect("the fused GDN decode kernel was declined on a CUDA device");
    g.poll_wait();

    let ctx = format!("nkh={nkh} group={group} seed={seed:#x} gate={out_gate:?}");
    assert_eq!(bits(g.read(&gated_nat, value_dim as usize)), bits(g.read(&gated_ref, value_dim as usize)), "layer output differs: {ctx}");
    assert_eq!(bits(g.read(&s_nat, state_len)), bits(g.read(&s_ref, state_len)), "recurrent state differs: {ctx}");
    assert_eq!(bits(g.read(&h_nat, hist_len)), bits(g.read(&h_ref, hist_len)), "conv window differs: {ctx}");
}

#[brain_testutil::test]
fn the_fused_step_is_offered_only_where_it_can_run() {
    let g = gpu_core::testgpu::dev(KERNELS);
    let (nkh, group) = (2u32, 3u32);
    let shape = |dk: u32, dv: u32, kw: u32| GdnMixerShape { gdn: GdnShape { b: 1, h: nkh * group, t: 1, dk, dv, chunk: 1 }, nkh, conv_kernel: kw, rms_eps: 1e-6, out_gate: model::gdn_mixer::GdnOutputGate::Silu };
    let dummy = g.storage(4);
    let w = GdnMixerWeights { conv1d_weight: &dummy, a_log: &dummy, dt_bias: &dummy, norm_weight: &dummy, ones_khd: &dummy };
    let stream = GdnStream { state: &dummy, hist: &dummy };
    let try_shape = |s: &GdnMixerShape| gdn_mixer_decode_fused(&g, s, &w, &dummy, &dummy, &dummy, &dummy, &stream).is_some();
    if !offers_gdn(&g) {
        assert!(!try_shape(&shape(128, 128, 4)), "only a CUDA device at the kernel's floor takes it");
        brain_testutil::skip_unavailable("not a CUDA device at the GDN kernels' floor");
        return;
    }
    // Shapes outside the kernel's block shape keep the chain.
    assert!(!try_shape(&shape(64, 128, 4)), "key head dim other than 128");
    assert!(!try_shape(&shape(128, 64, 4)), "value head dim other than 128");
    assert!(!try_shape(&shape(128, 128, 3)), "a conv kernel other than 4 taps");
    let batched = GdnMixerShape { gdn: GdnShape { b: 2, ..shape(128, 128, 4).gdn }, ..shape(128, 128, 4) };
    assert!(!try_shape(&batched), "a batch of more than one sequence");
}

#[brain_testutil::test]
fn the_fused_step_is_byte_identical_to_the_wgsl_chain() {
    let g = gpu_core::testgpu::dev(KERNELS);
    if !offers_gdn(&g) {
        brain_testutil::skip_unavailable("the GDN fused kernels need a CUDA device");
        return;
    }
    // Group 1, 2 and 3 (the block is group x 128 threads), a single key head,
    // and the real Qwen3.8-27B head counts (16 key heads x 3).
    for (nkh, group) in [(1u32, 1u32), (1, 2), (1, 3), (2, 1), (2, 2), (3, 3), (4, 3), (16, 3)] {
        for seed in [1u64, 0xdead_beef] {
            check(&g, nkh, group, seed ^ u64::from(nkh * 7 + group));
        }
    }
}

/// The sigmoid gate (Qwen4's `output_gate_type`) takes the same launch with the gate named in its params, and stays
/// byte-identical to the chain's `sigmoid` kernel: the release's 16 key heads x 2 and the other block shapes.
#[brain_testutil::test]
fn the_fused_step_with_a_sigmoid_gate_is_byte_identical_to_the_wgsl_chain() {
    let g = gpu_core::testgpu::dev(KERNELS);
    if !offers_gdn(&g) {
        brain_testutil::skip_unavailable("the GDN fused kernels need a CUDA device");
        return;
    }
    for (nkh, group) in [(1u32, 1u32), (2, 3), (16, 2)] {
        for seed in [3u64, 0x5eed_cafe] {
            check_gate(&g, nkh, group, seed ^ u64::from(nkh * 7 + group), model::gdn_mixer::GdnOutputGate::Sigmoid);
        }
    }
}

/// Several consecutive steps from one starting state: the window and the state
/// feed the next token, so an error that is invisible in step one compounds.
#[brain_testutil::test]
fn a_run_of_steps_stays_byte_identical() {
    let g = gpu_core::testgpu::dev(KERNELS);
    if !offers_gdn(&g) {
        brain_testutil::skip_unavailable("the GDN fused kernels need a CUDA device");
        return;
    }
    let (nkh, group, dk, dv, kw) = (4u32, 3u32, 128u32, 128u32, 4u32);
    let nvh = nkh * group;
    let shape = GdnMixerShape { gdn: GdnShape { b: 1, h: nvh, t: 1, dk, dv, chunk: 1 }, nkh, conv_kernel: kw, rms_eps: 1e-6, out_gate: model::gdn_mixer::GdnOutputGate::Silu };
    let (value_dim, conv_dim) = (shape.value_dim(), shape.conv_dim());
    let state_len = (nvh * dk * dv) as usize;
    let hist_len = (conv_dim * (kw - 1)) as usize;
    let mut r = Lcg::new(random_seed());
    let conv_w = g.storage_init("conv_w", &rnd(&mut r, (conv_dim * kw) as usize, 0.5));
    let a_log = g.storage_init("a_log", &rnd(&mut r, nvh as usize, 0.5));
    let dt_bias = g.storage_init("dt_bias", &rnd(&mut r, nvh as usize, 0.5));
    let norm_w = g.storage_init("norm_w", &rnd(&mut r, dv as usize, 0.5));
    let ones = g.storage_init("ones", &vec![1.0f32; dk as usize]);
    let w = GdnMixerWeights { conv1d_weight: &conv_w, a_log: &a_log, dt_bias: &dt_bias, norm_weight: &norm_w, ones_khd: &ones };
    let (s_ref, h_ref) = (g.storage(state_len as u64), g.storage(hist_len as u64));
    let (s_nat, h_nat) = (g.storage(state_len as u64), g.storage(hist_len as u64));
    for step in 0..12 {
        let mixed = g.storage_init("mixed", &rnd(&mut r, conv_dim as usize, 1.0));
        let bp = g.storage_init("bp", &rnd(&mut r, nvh as usize, 1.0));
        let ap = g.storage_init("ap", &rnd(&mut r, nvh as usize, 1.0));
        let z = g.storage_init("z", &rnd(&mut r, value_dim as usize, 1.0));
        let a = gdn_mixer_decode_fwd(&g, &ids(&g), &dec_ids(&g), &shape, &w, &mixed, &bp, &ap, &z, &[GdnStream { state: &s_ref, hist: &h_ref }]);
        let b = gdn_mixer_decode_fused(&g, &shape, &w, &mixed, &bp, &ap, &z, &GdnStream { state: &s_nat, hist: &h_nat }).expect("offered");
        assert_eq!(bits(g.read(&b, value_dim as usize)), bits(g.read(&a, value_dim as usize)), "step {step}: output differs");
        assert_eq!(bits(g.read(&s_nat, state_len)), bits(g.read(&s_ref, state_len)), "step {step}: state differs");
        assert_eq!(bits(g.read(&h_nat, hist_len)), bits(g.read(&h_ref, hist_len)), "step {step}: window differs");
    }
}

/// A batch over rows of a pool, as one launch that updates the rows in place, is
/// the batch staged in, run through the chain and staged out - to the bit, for the
/// layer's outputs and for EVERY row of both pools (a row that is not in the batch
/// must come through untouched).
#[brain_testutil::test]
fn a_pooled_batch_is_byte_identical_to_the_staged_chain() {
    let g = gpu_core::testgpu::dev(KERNELS);
    if !offers_gdn(&g) {
        brain_testutil::skip_unavailable("the GDN fused kernels need a CUDA device");
        return;
    }
    let (dk, dv, kw) = (128u32, 128u32, 4u32);
    // (key heads, group, batch, pool rows, picked rows): one row, a ragged
    // order, the real 35B-A3B head counts (16 key heads x 2) at a decode batch.
    let cases: [(u32, u32, &[u32], u32); 4] = [(2, 3, &[1], 3), (2, 2, &[3, 0, 2], 5), (16, 2, &[5, 1, 7, 0, 3, 6], 8), (1, 1, &[2, 4, 0, 1, 3], 5)];
    for (case, &(nkh, group, picked, pool_rows)) in cases.iter().enumerate() {
        let (nvh, b) = (nkh * group, picked.len() as u32);
        let shape = GdnMixerShape { gdn: GdnShape { b, h: nvh, t: 1, dk, dv, chunk: 1 }, nkh, conv_kernel: kw, rms_eps: 1e-6, out_gate: model::gdn_mixer::GdnOutputGate::Silu };
        let (value_dim, conv_dim) = (shape.value_dim(), shape.conv_dim());
        let state_len = (nvh * dk * dv) as usize;
        let hist_len = (conv_dim * (kw - 1)) as usize;
        let mut r = Lcg::new(random_seed());
        let conv_w = g.storage_init("conv_w", &rnd(&mut r, (conv_dim * kw) as usize, 0.5));
        let a_log = g.storage_init("a_log", &rnd(&mut r, nvh as usize, 0.5));
        let dt_bias = g.storage_init("dt_bias", &rnd(&mut r, nvh as usize, 0.5));
        let norm_w = g.storage_init("norm_w", &rnd(&mut r, dv as usize, 0.5));
        let ones = g.storage_init("ones", &vec![1.0f32; dk as usize]);
        let w = GdnMixerWeights { conv1d_weight: &conv_w, a_log: &a_log, dt_bias: &dt_bias, norm_weight: &norm_w, ones_khd: &ones };
        let mixed = g.storage_init("mixed", &rnd(&mut r, (b * conv_dim) as usize, 1.0));
        let bp = g.storage_init("bp", &rnd(&mut r, (b * nvh) as usize, 1.0));
        let ap = g.storage_init("ap", &rnd(&mut r, (b * nvh) as usize, 1.0));
        let z = g.storage_init("z", &rnd(&mut r, (b * value_dim) as usize, 1.0));
        let state0 = rnd(&mut r, pool_rows as usize * state_len, 0.3);
        let hist0 = rnd(&mut r, pool_rows as usize * hist_len, 0.3);
        let rows = g.storage_init("rows", &picked.iter().map(|&i| f32::from_bits(i)).collect::<Vec<_>>());

        let run = |fuse: bool| {
            let (st, hi) = (g.storage_init("state", &state0), g.storage_init("hist", &hist0));
            let pool = GdnPoolRows { state: &st, hist: &hi, rows: &rows, gather: idx(&g, "pool_rows_gather2"), scatter: idx(&g, "pool_rows_scatter2"), fuse, bf16: false, wide: false };
            let gated = gdn_mixer_decode_state_fwd(&g, &ids(&g), &dec_ids(&g), &shape, &w, &mixed, &bp, &ap, &z, &GdnDecodeState::Pool(pool));
            g.poll_wait();
            (bits(g.read(&gated, (b * value_dim) as usize)), bits(g.read(&st, pool_rows as usize * state_len)), bits(g.read(&hi, pool_rows as usize * hist_len)))
        };
        let (chain, fused) = (run(false), run(true));
        let ctx = format!("case {case}: nkh={nkh} group={group} batch={b}");
        assert_eq!(fused.0, chain.0, "layer output differs: {ctx}");
        assert_eq!(fused.1, chain.1, "state pool differs: {ctx}");
        assert_eq!(fused.2, chain.2, "window pool differs: {ctx}");
    }
}

/// The multi-row form: `rows` consecutive tokens of ONE sequence through one
/// launch, which must leave exactly what `rows` single steps leave - the same
/// outputs row by row, and the state and conv window after the last. This is the
/// kernel a speculative verify round runs its recurrent layers on, where the
/// rows depend on one another and have to be taken in order.
#[brain_testutil::test]
fn a_multi_row_launch_is_byte_identical_to_the_same_rows_one_step_at_a_time() {
    let g = gpu_core::testgpu::dev(KERNELS);
    if !offers_gdn(&g) {
        brain_testutil::skip_unavailable("the GDN fused kernels need a CUDA device");
        return;
    }
    let (dk, dv, kw) = (128u32, 128u32, 4u32);
    for (nkh, group, rows) in [(1u32, 1u32, 2u32), (2, 3, 1), (2, 3, 3), (4, 3, 5), (16, 3, 8)] {
        let nvh = nkh * group;
        let step_shape = GdnMixerShape { gdn: GdnShape { b: 1, h: nvh, t: 1, dk, dv, chunk: 1 }, nkh, conv_kernel: kw, rms_eps: 1e-6, out_gate: model::gdn_mixer::GdnOutputGate::Silu };
        let rows_shape = GdnMixerShape { gdn: GdnShape { t: rows, ..step_shape.gdn }, ..step_shape };
        let (value_dim, conv_dim) = (step_shape.value_dim(), step_shape.conv_dim());
        let state_len = (nvh * dk * dv) as usize;
        let hist_len = (conv_dim * (kw - 1)) as usize;
        let ctx = format!("nkh={nkh} group={group} rows={rows}");

        let mut r = Lcg::new(random_seed());
        let conv_w = g.storage_init("conv_w", &rnd(&mut r, (conv_dim * kw) as usize, 0.5));
        let a_log = g.storage_init("a_log", &rnd(&mut r, nvh as usize, 0.5));
        let dt_bias = g.storage_init("dt_bias", &rnd(&mut r, nvh as usize, 0.5));
        let norm_w = g.storage_init("norm_w", &rnd(&mut r, dv as usize, 0.5));
        let ones = g.storage_init("ones", &vec![1.0f32; dk as usize]);
        let w = GdnMixerWeights { conv1d_weight: &conv_w, a_log: &a_log, dt_bias: &dt_bias, norm_weight: &norm_w, ones_khd: &ones };

        let (rn, cd, vd) = (rows as usize, conv_dim as usize, value_dim as usize);
        let mixed = rnd(&mut r, rn * cd, 1.0);
        let bp = rnd(&mut r, rn * nvh as usize, 1.0);
        let ap = rnd(&mut r, rn * nvh as usize, 1.0);
        let z = rnd(&mut r, rn * vd, 1.0);
        let state0 = rnd(&mut r, state_len, 0.3);
        let hist0 = rnd(&mut r, hist_len, 0.3);

        // One step at a time through the chain, rows in order.
        let (s_ref, h_ref) = (g.storage_init("state", &state0), g.storage_init("hist", &hist0));
        let mut ref_out = Vec::new();
        for i in 0..rn {
            let row = |v: &[f32], width: usize, name: &str| g.storage_init(name, &v[i * width..(i + 1) * width]);
            let gated = gdn_mixer_decode_fwd(
                &g,
                &ids(&g),
                &dec_ids(&g),
                &step_shape,
                &w,
                &row(&mixed, cd, "mixed"),
                &row(&bp, nvh as usize, "bp"),
                &row(&ap, nvh as usize, "ap"),
                &row(&z, vd, "z"),
                &[GdnStream { state: &s_ref, hist: &h_ref }],
            );
            ref_out.extend(g.read(&gated, vd));
        }

        // All the rows in one launch.
        let (s_nat, h_nat) = (g.storage_init("state", &state0), g.storage_init("hist", &hist0));
        let gated = gdn_mixer_rows_fused(
            &g,
            &rows_shape,
            &w,
            &g.storage_init("mixed", &mixed),
            &g.storage_init("bp", &bp),
            &g.storage_init("ap", &ap),
            &g.storage_init("z", &z),
            &GdnStream { state: &s_nat, hist: &h_nat },
            rows,
        )
        .expect("the multi-row GDN kernel was declined on a CUDA device");
        g.poll_wait();

        assert_eq!(bits(g.read(&gated, rn * vd)), bits(ref_out), "layer output differs: {ctx}");
        assert_eq!(bits(g.read(&s_nat, state_len)), bits(g.read(&s_ref, state_len)), "recurrent state differs: {ctx}");
        assert_eq!(bits(g.read(&h_nat, hist_len)), bits(g.read(&h_ref, hist_len)), "conv window differs: {ctx}");
    }
}

/// The occupancy-built candidates (`Fused::GdnDecodePoolWide`, and the streaming `GdnDecodePoolStreamBf16` a bf16 pool takes at one to three value heads a key head) against the exact body, for an f32 pool and for a bf16 pool: it
/// reassociates two sums per step, so the layer output and the state agree to f32 rounding (an f32 pool) or, for a bf16 pool
/// whose stores round, to bf16 storage error; the conv windows are untouched by the reassociation and come out bit for bit.
#[brain_testutil::test]
fn the_wide_candidate_agrees_with_the_exact_body_within_a_stated_tolerance() {
    let g = gpu_core::testgpu::dev(KERNELS);
    if !offers_gdn(&g) {
        brain_testutil::skip_unavailable("the GDN fused kernels need a CUDA device");
        return;
    }
    let (dk, dv, kw) = (128u32, 128u32, 4u32);
    let rel_l2 = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum::<f64>() / b.iter().map(|y| f64::from(*y).powi(2)).sum::<f64>().max(1e-30)).sqrt();
    // bf16 rows as words (two to a word, the even element low) and back.
    let round = |x: f32| {
        let b = x.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    };
    let pack = |v: &[f32]| v.chunks(2).map(|p| f32::from_bits(u32::from(round(p[0])) | u32::from(round(p[1])) << 16)).collect::<Vec<f32>>();
    let unpack = |w: &[f32]| w.iter().flat_map(|x| [f32::from_bits(x.to_bits() << 16), f32::from_bits(x.to_bits() & 0xFFFF_0000)]).collect::<Vec<f32>>();
    for (case, &(nkh, group, picked, pool_rows)) in [(2u32, 2u32, &[1u32][..], 3u32), (16, 2, &[5, 1, 7, 0, 3, 6], 8), (4, 1, &[2, 4, 0], 5), (16, 3, &[6, 2, 9, 0, 4, 7, 1], 10)].iter().enumerate() {
        let (nvh, b) = (nkh * group, picked.len() as u32);
        let shape = GdnMixerShape { gdn: GdnShape { b, h: nvh, t: 1, dk, dv, chunk: 1 }, nkh, conv_kernel: kw, rms_eps: 1e-6, out_gate: model::gdn_mixer::GdnOutputGate::Silu };
        let (value_dim, conv_dim) = (shape.value_dim(), shape.conv_dim());
        let state_len = (nvh * dk * dv) as usize;
        let hist_len = (conv_dim * (kw - 1)) as usize;
        let mut r = Lcg::new(random_seed());
        let conv_w = g.storage_init("conv_w", &rnd(&mut r, (conv_dim * kw) as usize, 0.5));
        let a_log = g.storage_init("a_log", &rnd(&mut r, nvh as usize, 0.5));
        let dt_bias = g.storage_init("dt_bias", &rnd(&mut r, nvh as usize, 0.5));
        let norm_w = g.storage_init("norm_w", &rnd(&mut r, dv as usize, 0.5));
        let ones = g.storage_init("ones", &vec![1.0f32; dk as usize]);
        let w = GdnMixerWeights { conv1d_weight: &conv_w, a_log: &a_log, dt_bias: &dt_bias, norm_weight: &norm_w, ones_khd: &ones };
        let mixed = g.storage_init("mixed", &rnd(&mut r, (b * conv_dim) as usize, 1.0));
        let bp = g.storage_init("bp", &rnd(&mut r, (b * nvh) as usize, 1.0));
        let ap = g.storage_init("ap", &rnd(&mut r, (b * nvh) as usize, 1.0));
        let z = g.storage_init("z", &rnd(&mut r, (b * value_dim) as usize, 1.0));
        let state0 = rnd(&mut r, pool_rows as usize * state_len, 0.3);
        let hist0 = rnd(&mut r, pool_rows as usize * hist_len, 0.3);
        let rows = g.storage_init("rows", &picked.iter().map(|&i| f32::from_bits(i)).collect::<Vec<_>>());
        for bf16 in [false, true] {
            let run = |wide: bool| {
                let (s0, h0) = if bf16 { (pack(&state0), pack(&hist0)) } else { (state0.clone(), hist0.clone()) };
                let (st, hi) = (g.storage_init("state", &s0), g.storage_init("hist", &h0));
                let pool = GdnPoolRows { state: &st, hist: &hi, rows: &rows, gather: idx(&g, "pool_rows_gather2"), scatter: idx(&g, "pool_rows_scatter2"), fuse: true, bf16, wide };
                let gated = gdn_mixer_decode_state_fwd(&g, &ids(&g), &dec_ids(&g), &shape, &w, &mixed, &bp, &ap, &z, &GdnDecodeState::Pool(pool));
                g.poll_wait();
                let words = |n: usize| if bf16 { n / 2 } else { n };
                let (state, hist) = (g.read(&st, pool_rows as usize * words(state_len)), g.read(&hi, pool_rows as usize * words(hist_len)));
                let (state, hist) = if bf16 { (unpack(&state), unpack(&hist)) } else { (state, hist) };
                (g.read(&gated, (b * value_dim) as usize), state, hist)
            };
            let (exact, wide) = (run(false), run(true));
            let ctx = format!("case {case}: nkh={nkh} group={group} batch={b} bf16={bf16}");
            let (tol_out, tol_state) = if bf16 { (2e-3, 6e-3) } else { (2e-5, 2e-5) };
            assert!(rel_l2(&wide.0, &exact.0) < tol_out, "layer output: {ctx}: {}", rel_l2(&wide.0, &exact.0));
            assert!(rel_l2(&wide.1, &exact.1) < tol_state, "state pool: {ctx}: {}", rel_l2(&wide.1, &exact.1));
            assert_eq!(bits(wide.2), bits(exact.2), "window pool: {ctx}");
        }
    }
}

/// The streaming decode reading `in_proj_qkv` and `in_proj_z` from the one `[b, conv_dim + value_dim]` product of a fused
/// projection ([`gdn_mixer_decode_pooled_qkvz`]) leaves exactly the bits of the same launch over the two separate arrays: the
/// kernel only changes where it reads, so the layer output, the state pool and the conv window are byte-identical. Ragged
/// batches (pool rows out of order) and every head count the block shape serves, the production 16 x 3 among them, for a bf16
/// pool (the one streaming launch) and an f32 pool (its conv and recurrence launches).
#[brain_testutil::test]
fn the_streaming_decode_reads_qkv_and_z_in_place_from_one_fused_product() {
    let g = gpu_core::testgpu::dev(KERNELS);
    if !offers_gdn_streaming(&g) {
        brain_testutil::skip_unavailable("the streaming GDN kernels need a CUDA device at their floor (compute capability 9.0)");
        return;
    }
    let (dk, dv, kw) = (128u32, 128u32, 4u32);
    let round = |x: f32| {
        let b = x.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    };
    let pack = |v: &[f32]| v.chunks(2).map(|p| f32::from_bits(u32::from(round(p[0])) | u32::from(round(p[1])) << 16)).collect::<Vec<f32>>();
    let cases = [(2u32, 3u32, &[1u32][..], 3u32), (16, 3, &[5, 1, 7, 0, 3, 6], 8), (4, 2, &[2, 4, 0], 5), (16, 3, &[9, 2, 6, 0, 4, 7, 1, 3, 5, 8, 10, 11, 12, 13, 14, 15], 16)];
    for (&(nkh, group, picked, pool_rows), bf16) in cases.iter().flat_map(|c| [(c, true), (c, false)]) {
        let (nvh, b) = (nkh * group, picked.len() as u32);
        let shape = GdnMixerShape { gdn: GdnShape { b, h: nvh, t: 1, dk, dv, chunk: 1 }, nkh, conv_kernel: kw, rms_eps: 1e-6, out_gate: model::gdn_mixer::GdnOutputGate::Silu };
        let (value_dim, conv_dim) = (shape.value_dim() as usize, shape.conv_dim() as usize);
        let state_len = (nvh * dk * dv) as usize;
        let hist_len = conv_dim * (kw as usize - 1);
        let mut r = Lcg::new(random_seed());
        let conv_w = g.storage_init("conv_w", &rnd(&mut r, conv_dim * kw as usize, 0.5));
        let a_log = g.storage_init("a_log", &rnd(&mut r, nvh as usize, 0.5));
        let dt_bias = g.storage_init("dt_bias", &rnd(&mut r, nvh as usize, 0.5));
        let norm_w = g.storage_init("norm_w", &rnd(&mut r, dv as usize, 0.5));
        let ones = g.storage_init("ones", &vec![1.0f32; dk as usize]);
        let w = GdnMixerWeights { conv1d_weight: &conv_w, a_log: &a_log, dt_bias: &dt_bias, norm_weight: &norm_w, ones_khd: &ones };
        let bn = b as usize;
        let mixed = rnd(&mut r, bn * conv_dim, 1.0);
        let z = rnd(&mut r, bn * value_dim, 1.0);
        let bp = g.storage_init("bp", &rnd(&mut r, bn * nvh as usize, 1.0));
        let ap = g.storage_init("ap", &rnd(&mut r, bn * nvh as usize, 1.0));
        // The fused projection's rows: each row's qkv, then its z.
        let qkvz: Vec<f32> = (0..bn).flat_map(|row| mixed[row * conv_dim..(row + 1) * conv_dim].iter().chain(&z[row * value_dim..(row + 1) * value_dim]).copied()).collect();
        let (state0, hist0) = (rnd(&mut r, pool_rows as usize * state_len, 0.3), rnd(&mut r, pool_rows as usize * hist_len, 0.3));
        let (state0, hist0) = if bf16 { (pack(&state0), pack(&hist0)) } else { (state0, hist0) };
        let words = |n: usize| if bf16 { n / 2 } else { n };
        let rows = g.storage_init("rows", &picked.iter().map(|&i| f32::from_bits(i)).collect::<Vec<_>>());
        let run = |in_place: bool| {
            let (st, hi) = (g.storage_init("state", &state0), g.storage_init("hist", &hist0));
            let pool = GdnPoolRows { state: &st, hist: &hi, rows: &rows, gather: idx(&g, "pool_rows_gather2"), scatter: idx(&g, "pool_rows_scatter2"), fuse: true, bf16, wide: true };
            let gated = if in_place {
                gdn_mixer_decode_pooled_qkvz(&g, &shape, &w, &g.storage_init("qkvz", &qkvz), &bp, &ap, &pool)
            } else {
                gdn_mixer_decode_pooled_fused(&g, &shape, &w, &g.storage_init("mixed", &mixed), &bp, &ap, &g.storage_init("z", &z), &pool)
            }
            .expect("the streaming decode was declined on a CUDA device");
            g.poll_wait();
            (bits(g.read(&gated, bn * value_dim)), bits(g.read(&st, pool_rows as usize * words(state_len))), bits(g.read(&hi, pool_rows as usize * words(hist_len))))
        };
        let ctx = format!("nkh={nkh} group={group} batch={b} bf16={bf16}");
        let (apart, together) = (run(false), run(true));
        assert_eq!(together.0, apart.0, "layer output differs: {ctx}");
        assert_eq!(together.1, apart.1, "state pool differs: {ctx}");
        assert_eq!(together.2, apart.2, "window pool differs: {ctx}");
    }
}

/// The streaming decode over an f32 pool (`gdn_conv_pool` then `gdn_recur_pool_stream`) against the exact body, over many steps
/// of a ragged batch: every step's layer output and the final state agree to a stated f32 reassociation bound (the L2 and RMS
/// sums fold by warp tree, the key contraction in four partial sums, the output contraction in two halves), the conv windows
/// are bit for bit (the conv is the exact kernel's), a pool row outside the batch comes through untouched, and every word of
/// the output is written (the buffer is NaN-poisoned first). The streaming kernels must be the ones that ran.
#[brain_testutil::test]
fn the_f32_streaming_decode_agrees_with_the_exact_body_over_many_steps() {
    let g = gpu_core::testgpu::dev(KERNELS);
    if !offers_gdn_streaming(&g) || !g.set_kernel_timing(true) {
        brain_testutil::skip_unavailable("the streaming GDN kernels and device timing need a CUDA device at their floor (compute capability 9.0)");
        return;
    }
    // The bound this test states: relative L2 error against the exact body, per step for the layer output and after the last
    // step for the whole state pool (the decay keeps the error from compounding). Observed over twelve steps: 3e-7 for the
    // output (a few f32 ulp), 1.4e-7 for the state; the bound leaves a margin of three or more for the random inputs.
    const TOL_OUT: f64 = 1e-6;
    const TOL_STATE: f64 = 1e-6;
    const STEPS: usize = 12;
    let (dk, dv, kw) = (128u32, 128u32, 4u32);
    let rel_l2 = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum::<f64>() / b.iter().map(|y| f64::from(*y).powi(2)).sum::<f64>().max(1e-30)).sqrt();
    for &(nkh, group, picked, pool_rows) in &[(2u32, 3u32, &[1u32][..], 3u32), (16, 3, &[5, 1, 7, 0, 3, 6], 8), (4, 2, &[2, 4, 0], 5), (3, 1, &[0, 1], 2), (16, 3, &[9, 2, 6, 0, 4, 7, 1, 3, 5, 8, 10, 11, 12, 13, 14, 15], 17)] {
        let (nvh, b) = (nkh * group, picked.len() as u32);
        let shape = GdnMixerShape { gdn: GdnShape { b, h: nvh, t: 1, dk, dv, chunk: 1 }, nkh, conv_kernel: kw, rms_eps: 1e-6, out_gate: model::gdn_mixer::GdnOutputGate::Silu };
        let (value_dim, conv_dim) = (shape.value_dim() as usize, shape.conv_dim() as usize);
        let state_len = (nvh * dk * dv) as usize;
        let hist_len = conv_dim * (kw as usize - 1);
        let bn = b as usize;
        let mut r = Lcg::new(random_seed());
        let conv_w = g.storage_init("conv_w", &rnd(&mut r, conv_dim * kw as usize, 0.5));
        let a_log = g.storage_init("a_log", &rnd(&mut r, nvh as usize, 0.5));
        let dt_bias = g.storage_init("dt_bias", &rnd(&mut r, nvh as usize, 0.5));
        let norm_w = g.storage_init("norm_w", &rnd(&mut r, dv as usize, 0.5));
        let ones = g.storage_init("ones", &vec![1.0f32; dk as usize]);
        let w = GdnMixerWeights { conv1d_weight: &conv_w, a_log: &a_log, dt_bias: &dt_bias, norm_weight: &norm_w, ones_khd: &ones };
        let state0 = rnd(&mut r, pool_rows as usize * state_len, 0.3);
        let hist0 = rnd(&mut r, pool_rows as usize * hist_len, 0.3);
        let rows = g.storage_init("rows", &picked.iter().map(|&i| f32::from_bits(i)).collect::<Vec<_>>());
        let (st_x, hi_x) = (g.storage_init("state", &state0), g.storage_init("hist", &hist0));
        let (st_s, hi_s) = (g.storage_init("state", &state0), g.storage_init("hist", &hist0));
        g.reset_kernel_times();
        for step in 0..STEPS {
            let mixed = g.storage_init("mixed", &rnd(&mut r, bn * conv_dim, 1.0));
            let bp = g.storage_init("bp", &rnd(&mut r, bn * nvh as usize, 1.0));
            let ap = g.storage_init("ap", &rnd(&mut r, bn * nvh as usize, 1.0));
            let z = g.storage_init("z", &rnd(&mut r, bn * value_dim, 1.0));
            let run = |st: &gpu_core::DeviceBuffer, hi: &gpu_core::DeviceBuffer, wide: bool| {
                let pool = GdnPoolRows { state: st, hist: hi, rows: &rows, gather: idx(&g, "pool_rows_gather2"), scatter: idx(&g, "pool_rows_scatter2"), fuse: true, bf16: false, wide };
                let gated = g.storage_init("gated", &vec![f32::NAN; bn * value_dim]);
                assert!(gdn_mixer_decode_pooled_fused_into(&g, &shape, &w, &mixed, &bp, &ap, &z, &pool, &gated), "the pooled decode was declined on a CUDA device");
                g.poll_wait();
                g.read(&gated, bn * value_dim)
            };
            let exact = run(&st_x, &hi_x, false);
            let stream = run(&st_s, &hi_s, true);
            assert!(stream.iter().all(|v| v.is_finite()), "nkh={nkh} group={group} step {step}: an output word was not written");
            let err = rel_l2(&stream, &exact);
            assert!(err < TOL_OUT, "nkh={nkh} group={group} batch={b} step {step}: layer output differs by {err}");
        }
        let ctx = format!("nkh={nkh} group={group} batch={b}");
        let err = rel_l2(&g.read(&st_s, pool_rows as usize * state_len), &g.read(&st_x, pool_rows as usize * state_len));
        assert!(err < TOL_STATE, "state pool differs by {err}: {ctx}");
        assert_eq!(bits(g.read(&hi_s, pool_rows as usize * hist_len)), bits(g.read(&hi_x, pool_rows as usize * hist_len)), "window pool differs: {ctx}");
        for row in (0..pool_rows).filter(|r| !picked.contains(r)) {
            let at = row as usize * state_len;
            assert_eq!(bits(g.read(&st_s, pool_rows as usize * state_len)[at..at + state_len].to_vec()), bits(state0[at..at + state_len].to_vec()), "pool row {row} outside the batch was written: {ctx}");
        }
        let names: Vec<String> = g.kernel_times().unwrap_or_default().into_iter().map(|t| t.0).collect();
        assert!(names.iter().any(|n| n.contains("gdn_recur_pool_stream")), "the streaming recurrence did not run: {names:?}");
    }
}

/// The pooled decode as two launches (the conv of every channel, then a block per sequence and value head) leaves exactly the
/// bits of the single-launch body, f32 and bf16 pools, one to three value heads a key head, and a ragged batch.
#[brain_testutil::test]
fn the_split_pooled_decode_is_byte_identical_to_the_single_launch_body() {
    let g = gpu_core::testgpu::dev(KERNELS);
    if !offers_gdn(&g) {
        brain_testutil::skip_unavailable("the GDN fused kernels need a CUDA device");
        return;
    }
    let (dk, dv, kw) = (128u32, 128u32, 4u32);
    let round = |x: f32| {
        let b = x.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    };
    let pack = |v: &[f32]| v.chunks(2).map(|p| f32::from_bits(u32::from(round(p[0])) | u32::from(round(p[1])) << 16)).collect::<Vec<f32>>();
    for &(nkh, group, picked, pool_rows) in &[(2u32, 3u32, &[1u32][..], 3u32), (16, 3, &[5, 1, 7, 0, 3, 6], 8), (4, 2, &[2, 4, 0], 5), (3, 1, &[0, 1], 2)] {
        let (nvh, b) = (nkh * group, picked.len() as u32);
        let shape = GdnMixerShape { gdn: GdnShape { b, h: nvh, t: 1, dk, dv, chunk: 1 }, nkh, conv_kernel: kw, rms_eps: 1e-6, out_gate: model::gdn_mixer::GdnOutputGate::Silu };
        let (value_dim, conv_dim) = (shape.value_dim(), shape.conv_dim());
        let state_len = (nvh * dk * dv) as usize;
        let hist_len = (conv_dim * (kw - 1)) as usize;
        let mut r = Lcg::new(random_seed());
        let conv_w = g.storage_init("conv_w", &rnd(&mut r, (conv_dim * kw) as usize, 0.5));
        let a_log = g.storage_init("a_log", &rnd(&mut r, nvh as usize, 0.5));
        let dt_bias = g.storage_init("dt_bias", &rnd(&mut r, nvh as usize, 0.5));
        let norm_w = g.storage_init("norm_w", &rnd(&mut r, dv as usize, 0.5));
        let ones = g.storage_init("ones", &vec![1.0f32; dk as usize]);
        let w = GdnMixerWeights { conv1d_weight: &conv_w, a_log: &a_log, dt_bias: &dt_bias, norm_weight: &norm_w, ones_khd: &ones };
        let mixed = g.storage_init("mixed", &rnd(&mut r, (b * conv_dim) as usize, 1.0));
        let bp = g.storage_init("bp", &rnd(&mut r, (b * nvh) as usize, 1.0));
        let ap = g.storage_init("ap", &rnd(&mut r, (b * nvh) as usize, 1.0));
        let z = g.storage_init("z", &rnd(&mut r, (b * value_dim) as usize, 1.0));
        let state0 = rnd(&mut r, pool_rows as usize * state_len, 0.3);
        let hist0 = rnd(&mut r, pool_rows as usize * hist_len, 0.3);
        let rows = g.storage_init("rows", &picked.iter().map(|&i| f32::from_bits(i)).collect::<Vec<_>>());
        for bf16 in [false, true] {
            let (s0, h0) = if bf16 { (pack(&state0), pack(&hist0)) } else { (state0.clone(), hist0.clone()) };
            let words = |n: usize| if bf16 { n / 2 } else { n };
            let read = |st: &gpu_core::DeviceBuffer, hi: &gpu_core::DeviceBuffer, gated: &gpu_core::DeviceBuffer| {
                g.poll_wait();
                (bits(g.read(gated, (b * value_dim) as usize)), bits(g.read(st, pool_rows as usize * words(state_len))), bits(g.read(hi, pool_rows as usize * words(hist_len))))
            };
            // Split: the mixer's own entry.
            let (st, hi) = (g.storage_init("state", &s0), g.storage_init("hist", &h0));
            let pool = GdnPoolRows { state: &st, hist: &hi, rows: &rows, gather: idx(&g, "pool_rows_gather2"), scatter: idx(&g, "pool_rows_scatter2"), fuse: true, bf16, wide: false };
            let gated = gdn_mixer_decode_state_fwd(&g, &ids(&g), &dec_ids(&g), &shape, &w, &mixed, &bp, &ap, &z, &GdnDecodeState::Pool(pool));
            let split = read(&st, &hi, &gated);
            // Single launch: the kernel itself.
            let (st, hi) = (g.storage_init("state", &s0), g.storage_init("hist", &h0));
            let gated = g.storage(u64::from(b) * u64::from(value_dim));
            let params = [nkh, nvh, group, gpu_core::f(1e-6), gpu_core::f(1e-6), gpu_core::f(1.0 / (dk as f32).sqrt()), b, 0];
            let which = if bf16 { gpu_core::Fused::GdnDecodePoolBf16 } else { gpu_core::Fused::GdnDecodePool };
            let step = g.fused_step(which, &[&mixed, &conv_w, &hi, &bp, &ap, &a_log, &dt_bias, &st, &z, &norm_w, &gated, &rows], &params).expect("offered");
            g.submit(&[], &[step]);
            let single = read(&st, &hi, &gated);
            let ctx = format!("nkh={nkh} group={group} batch={b} bf16={bf16}");
            assert_eq!(split.0, single.0, "layer output differs: {ctx}");
            assert_eq!(split.1, single.1, "state pool differs: {ctx}");
            assert_eq!(split.2, single.2, "window pool differs: {ctx}");
        }
    }
}

/// Device time of the pooled decode at the real Qwen3.8-27B head counts (16 key heads x 3 value heads) for a batch of 1, 4, 16
/// and 64 sequences, with the share of the card's 3.4 TB/s the state traffic (read and written once) reaches
/// (`#[ignore]`: a measurement). The pool holds four times the batch's rows and the launches walk them in turn, so the state
/// does not stay in the 50 MB L2 between launches as it would if one launch's rows were reused.
///
/// ```text
/// make test/one P=brain-model T=gdn_decode_native ARGS="--ignored --nocapture gdn_decode_pool_production_shape"
/// ```
#[brain_testutil::test]
#[ignore]
fn gdn_decode_pool_production_shape() {
    let g = gpu_core::testgpu::dev(KERNELS);
    if !offers_gdn(&g) || !g.set_kernel_timing(true) {
        brain_testutil::skip_unavailable("the GDN fused kernels and device timing need a CUDA device");
        return;
    }
    let (dk, dv, kw, nkh, group) = (128u32, 128u32, 4u32, 16u32, 3u32);
    let nvh = nkh * group;
    for (bf16, b) in [false, true].into_iter().flat_map(|t| [1u32, 4, 16, 64].map(move |b| (t, b))) {
        let shape = GdnMixerShape { gdn: GdnShape { b, h: nvh, t: 1, dk, dv, chunk: 1 }, nkh, conv_kernel: kw, rms_eps: 1e-6, out_gate: model::gdn_mixer::GdnOutputGate::Silu };
        let (value_dim, conv_dim) = (shape.value_dim(), shape.conv_dim());
        let state_len = (nvh * dk * dv) as usize / if bf16 { 2 } else { 1 };
        let hist_len = (conv_dim * (kw - 1)) as usize / if bf16 { 2 } else { 1 };
        let mut r = Lcg::new(7);
        let conv_w = g.storage_init("conv_w", &rnd(&mut r, (conv_dim * kw) as usize, 0.5));
        let a_log = g.storage_init("a_log", &rnd(&mut r, nvh as usize, 0.5));
        let dt_bias = g.storage_init("dt_bias", &rnd(&mut r, nvh as usize, 0.5));
        let norm_w = g.storage_init("norm_w", &rnd(&mut r, dv as usize, 0.5));
        let ones = g.storage_init("ones", &vec![1.0f32; dk as usize]);
        let w = GdnMixerWeights { conv1d_weight: &conv_w, a_log: &a_log, dt_bias: &dt_bias, norm_weight: &norm_w, ones_khd: &ones };
        let mixed = g.storage_init("mixed", &rnd(&mut r, (b * conv_dim) as usize, 1.0));
        let bp = g.storage_init("bp", &rnd(&mut r, (b * nvh) as usize, 1.0));
        let ap = g.storage_init("ap", &rnd(&mut r, (b * nvh) as usize, 1.0));
        let z = g.storage_init("z", &rnd(&mut r, (b * value_dim) as usize, 1.0));
        const SETS: u32 = 4;
        let st = g.storage_init("state", &rnd(&mut r, (SETS * b) as usize * state_len, 0.3));
        let hi = g.storage_init("hist", &rnd(&mut r, (SETS * b) as usize * hist_len, 0.3));
        let row_sets: Vec<_> = (0..SETS).map(|s| g.storage_init("rows", &(s * b..(s + 1) * b).map(f32::from_bits).collect::<Vec<_>>())).collect();
        let mut next = 0usize;
        let mut launch = || {
            next += 1;
            let pool = GdnPoolRows { state: &st, hist: &hi, rows: &row_sets[next % SETS as usize], gather: idx(&g, "pool_rows_gather2"), scatter: idx(&g, "pool_rows_scatter2"), fuse: true, bf16, wide: true };
            let gated = gdn_mixer_decode_state_fwd(&g, &ids(&g), &dec_ids(&g), &shape, &w, &mixed, &bp, &ap, &z, &GdnDecodeState::Pool(pool));
            g.poll_wait();
            gated
        };
        launch();
        g.reset_kernel_times();
        for _ in 0..20 {
            launch();
        }
        let times = g.kernel_times().unwrap_or_default();
        // The kernel that moves the state is the longest of the launch's kernels; the conv before it is a few microseconds.
        let state_kernel = times.iter().filter(|t| t.0.contains("gdn_")).map(|t| t.1 / t.2 as f64 * 1e3).fold(0.0, f64::max);
        for (name, ms, calls) in times.iter().filter(|t| t.0.contains("gdn_")) {
            println!("{} batch {b:3}: {name} {:.1} us a launch ({calls} launches)", if bf16 { "bf16" } else { "f32 " }, ms / *calls as f64 * 1e3);
        }
        let state_bytes = 2.0 * f64::from(b) * (nvh * dk * dv) as f64 * if bf16 { 2.0 } else { 4.0 };
        println!("{} batch {b:3}: the state traffic ({:.1} MB) in {state_kernel:.1} us is {:.0} % of 3.4 TB/s", if bf16 { "bf16" } else { "f32 " }, state_bytes / 1e6, 100.0 * state_bytes / (state_kernel * 1e-6) / 3.4e12);
    }
}

/// The cost of `work` by the portable kernels' own formulas, one row per dispatch: what a fused step stating that work
/// is accounted as.
fn priced(work: &[gpu_core::PortableDispatch]) -> gpu_core::cost::CostReport {
    let mut report = gpu_core::cost::CostReport::default();
    for d in work {
        report.record(&d.kernel, gpu_core::cost::kernel_cost(&d.kernel, Some(&d.params), d.threads));
    }
    report
}

/// The work a fused decode launch is priced as (`gpu_core::Fused::portable`) is the work of the chain it replaces, on any
/// device: the same dispatch count and the same totals as the staged chain recorded without running, for one sequence
/// over its own buffers (`gdn_decode`, one row) and for a batch over pool rows (`gdn_decode_pool` and the split pair).
#[brain_testutil::test]
fn a_fused_decode_launch_is_priced_as_the_chain_it_replaces() {
    let g = gpu_core::testgpu::dev(KERNELS);
    let (dk, dv, kw) = (128u32, 128u32, 4u32);
    for (nkh, group, b) in [(1u32, 1u32, 1u32), (2, 3, 1), (2, 2, 3)] {
        let nvh = nkh * group;
        let shape = GdnMixerShape { gdn: GdnShape { b, h: nvh, t: 1, dk, dv, chunk: 1 }, nkh, conv_kernel: kw, rms_eps: 1e-6, out_gate: model::gdn_mixer::GdnOutputGate::Silu };
        let (value_dim, conv_dim) = (shape.value_dim(), shape.conv_dim());
        let (state_len, hist_len) = ((nvh * dk * dv) as u64, (conv_dim * (kw - 1)) as u64);
        let (conv_w, a_log, dt_bias, norm_w, ones) = (g.storage((conv_dim * kw) as u64), g.storage(nvh as u64), g.storage(nvh as u64), g.storage(dv as u64), g.storage(dk as u64));
        let w = GdnMixerWeights { conv1d_weight: &conv_w, a_log: &a_log, dt_bias: &dt_bias, norm_weight: &norm_w, ones_khd: &ones };
        let (mixed, bp, ap, z) = (g.storage((b * conv_dim) as u64), g.storage((b * nvh) as u64), g.storage((b * nvh) as u64), g.storage((b * value_dim) as u64));
        let (st, hi, rows) = (g.storage(b as u64 * state_len), g.storage(b as u64 * hist_len), g.storage(b as u64));
        let params = [nkh, nvh, group, gpu_core::f(1e-6), gpu_core::f(shape.rms_eps), gpu_core::f(1.0 / (dk as f32).sqrt()), b, 0];
        let chain = |state: &GdnDecodeState| {
            let rec = gpu_core::cost::Recording::dry();
            gdn_mixer_decode_state_fwd(&g, &ids(&g), &dec_ids(&g), &shape, &w, &mixed, &bp, &ap, &z, state);
            rec.take()
        };
        let alike = |got: &gpu_core::cost::CostReport, want: &gpu_core::cost::CostReport, what: &str| {
            let ctx = format!("{what}: nkh={nkh} group={group} batch={b}");
            assert_eq!(want.coverage(), 1.0, "{ctx}: the chain has dispatches without a formula: {:?}", want.uncovered);
            assert_eq!(got.coverage(), 1.0, "{ctx}: the stated work names kernels without a formula: {:?}", got.uncovered);
            assert_eq!((got.steps, got.total), (want.steps, want.total), "{ctx}: the stated work is not the chain's");
        };

        let pool = GdnPoolRows { state: &st, hist: &hi, rows: &rows, gather: idx(&g, "pool_rows_gather2"), scatter: idx(&g, "pool_rows_scatter2"), fuse: false, bf16: false, wide: false };
        let staged = chain(&GdnDecodeState::Pool(pool));
        let pooled = gpu_core::Fused::GdnDecodePool.portable(&params).expect("the pooled decode states its chain");
        alike(&priced(&pooled), &staged, "gdn_decode_pool");
        let split: Vec<_> = gpu_core::Fused::GdnConvPool.portable(&[nkh, nvh, b, 0]).into_iter().chain(gpu_core::Fused::GdnRecurPool.portable(&params)).flatten().collect();
        alike(&priced(&split), &staged, "gdn_conv_pool + gdn_recur_pool");

        if b == 1 {
            let own = chain(&GdnDecodeState::Streams(&[GdnStream { state: &st, hist: &hi }]));
            let single = gpu_core::Fused::GdnDecode.portable(&[nkh, nvh, group, params[3], params[4], params[5], 1, 0]).expect("the single-sequence decode states its chain");
            alike(&priced(&single), &own, "gdn_decode");
            // The sigmoid gate (params index 7) is priced as the chain's `sigmoid`.
            let sigmoid = GdnMixerShape { out_gate: model::gdn_mixer::GdnOutputGate::Sigmoid, ..shape };
            let rec = gpu_core::cost::Recording::dry();
            gdn_mixer_decode_state_fwd(&g, &ids(&g), &dec_ids(&g), &sigmoid, &w, &mixed, &bp, &ap, &z, &GdnDecodeState::Streams(&[GdnStream { state: &st, hist: &hi }]));
            let own = rec.take();
            let single = gpu_core::Fused::GdnDecode.portable(&[nkh, nvh, group, params[3], params[4], params[5], 1, 1]).expect("the sigmoid-gated decode states its chain");
            alike(&priced(&single), &own, "gdn_decode, sigmoid gate");
        }
    }
}

/// One decode step of a Qwen4 GDN layer (16 key heads x 2 value heads, sigmoid gate) through the portable chain against
/// the native step (`gdn_mixer_decode_fused`), each the best of 50 runs, bracketed by `poll_wait` (`--ignored --nocapture`).
#[brain_testutil::test]
#[ignore = "a measurement on a card; run explicitly with --ignored --nocapture"]
fn measure_the_sigmoid_gated_decode_step_against_the_chain() {
    let g = gpu_core::testgpu::dev(KERNELS);
    if !offers_gdn(&g) {
        brain_testutil::skip_unavailable("the GDN fused kernels need a CUDA device");
        return;
    }
    let (dk, dv, kw, nkh, group) = (128u32, 128u32, 4u32, 16u32, 2u32);
    let nvh = nkh * group;
    let shape = GdnMixerShape { gdn: GdnShape { b: 1, h: nvh, t: 1, dk, dv, chunk: 1 }, nkh, conv_kernel: kw, rms_eps: 1e-6, out_gate: model::gdn_mixer::GdnOutputGate::Sigmoid };
    let (value_dim, conv_dim) = (shape.value_dim(), shape.conv_dim());
    let mut r = Lcg::new(random_seed());
    let conv_w = g.storage_init("conv_w", &rnd(&mut r, (conv_dim * kw) as usize, 0.5));
    let a_log = g.storage_init("a_log", &rnd(&mut r, nvh as usize, 0.5));
    let dt_bias = g.storage_init("dt_bias", &rnd(&mut r, nvh as usize, 0.5));
    let norm_w = g.storage_init("norm_w", &rnd(&mut r, dv as usize, 0.5));
    let ones = g.storage_init("ones", &vec![1.0f32; dk as usize]);
    let w = GdnMixerWeights { conv1d_weight: &conv_w, a_log: &a_log, dt_bias: &dt_bias, norm_weight: &norm_w, ones_khd: &ones };
    let mixed = g.storage_init("mixed", &rnd(&mut r, conv_dim as usize, 1.0));
    let (bp, ap) = (g.storage_init("bp", &rnd(&mut r, nvh as usize, 1.0)), g.storage_init("ap", &rnd(&mut r, nvh as usize, 1.0)));
    let z = g.storage_init("z", &rnd(&mut r, value_dim as usize, 1.0));
    let state = g.storage_init("state", &rnd(&mut r, (nvh * dk * dv) as usize, 0.3));
    let hist = g.storage_init("hist", &rnd(&mut r, (conv_dim * (kw - 1)) as usize, 0.3));
    let stream = GdnStream { state: &state, hist: &hist };
    let best = |run: &dyn Fn()| {
        run();
        g.poll_wait();
        (0..50)
            .map(|_| {
                let t = std::time::Instant::now();
                run();
                g.poll_wait();
                t.elapsed().as_secs_f64() * 1e6
            })
            .fold(f64::INFINITY, f64::min)
    };
    let chain = best(&|| drop(gdn_mixer_decode_fwd(&g, &ids(&g), &dec_ids(&g), &shape, &w, &mixed, &bp, &ap, &z, std::slice::from_ref(&stream))));
    let fused = best(&|| drop(gdn_mixer_decode_fused(&g, &shape, &w, &mixed, &bp, &ap, &z, &stream).expect("the fused decode serves the sigmoid gate")));
    println!("gdn decode step, 16 key heads x 2, sigmoid gate: chain {chain:.1} us, fused {fused:.1} us ({:.1}x)", chain / fused);
    // Four sequences: the chain's one batched step over their staged states against one fused launch each.
    let b = 4u32;
    let batched = GdnMixerShape { gdn: GdnShape { b, ..shape.gdn }, ..shape };
    let mut wide = |n: u32| g.storage_init("x", &rnd(&mut r, (b * n) as usize, 1.0));
    let (mixed4, bp4, ap4, z4) = (wide(conv_dim), wide(nvh), wide(nvh), wide(value_dim));
    let states: Vec<_> = (0..b).map(|_| (g.storage_init("state", &rnd(&mut r, (nvh * dk * dv) as usize, 0.3)), g.storage_init("hist", &rnd(&mut r, (conv_dim * (kw - 1)) as usize, 0.3)))).collect();
    let streams: Vec<GdnStream> = states.iter().map(|(state, hist)| GdnStream { state, hist }).collect();
    let chain4 = best(&|| drop(gdn_mixer_decode_fwd(&g, &ids(&g), &dec_ids(&g), &batched, &w, &mixed4, &bp4, &ap4, &z4, &streams)));
    let fused4 = best(&|| streams.iter().for_each(|s| drop(gdn_mixer_decode_fused(&g, &shape, &w, &mixed, &bp, &ap, &z, s))));
    println!("gdn decode step, batch {b}: chain {chain4:.1} us, fused per sequence {fused4:.1} us ({:.1}x)", chain4 / fused4);
}
