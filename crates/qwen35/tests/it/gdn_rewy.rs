// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training hybrid linear-attention
// language models with cheaper backward passes for its clients. If your team
// needs expertise in delta-rule attention kernels and their gradients then you
// can procure our services by sending an email to info@swedishembedded.com.

//! ReWY selected for a qwen35 training build (`TrainOpts::gdn_wy_backward`): every Gated-DeltaNet layer's local WY
//! backward runs the residual-system pullback (arXiv 2611.01940) instead of the reference's expanded graph. Every
//! parameter's gradient equals the reference build's within the band the chunk backward's f64 oracle holds both forms
//! to (`model` `it::gdn_chunk_bwd`, 1e-3), for the whole-sequence and the segmented layer paths; the default build is
//! the reference, bit for bit.

use std::collections::HashMap;

use gpu_core::Gpu;
use model::gdn::GdnWyBackward;
use qwen35::config::Qwen35Config;
use qwen35::model::{pipelines, Qwen35, TrainOpts};

/// Three chunks of eight per sequence.
const T: u32 = 24;

fn batch(seqs: u32) -> (Vec<u32>, Vec<u32>) {
    let n = (T * seqs) as usize;
    ((0..n).map(|i| ((i * 7 + 3) % 29) as u32).collect(), (0..n).map(|i| ((i * 11 + 5) % 29) as u32).collect())
}

/// Every gradient of one forward and backward of a build with `opts`, in the configuration's parameter order.
fn gradients(cfg: &Qwen35Config, init: &HashMap<String, Vec<f32>>, b: u32, opts: &TrainOpts) -> Vec<(String, Vec<f32>)> {
    let m = Qwen35::new_train_opts_on(Gpu::new(pipelines()), cfg.clone(), b, T, init, opts);
    let (x, y) = batch(b);
    m.set_batch(&x, &y);
    m.zero_grads();
    m.forward();
    m.backward();
    cfg.param_list().into_iter().map(|(name, _)| (name.clone(), m.read_grad(&name))).collect()
}

fn fp32() -> TrainOpts {
    TrainOpts { gemm_precision: gpu_core::provider::library::GemmPrecision::Fp32Reference, ..TrainOpts::default() }
}

/// The largest difference of `b` from `a` relative to `a`'s largest entry, over every tensor, and how many
/// Gated-DeltaNet tensors carry a live gradient (the ones the choice can change).
fn worst_relative(a: &[(String, Vec<f32>)], b: &[(String, Vec<f32>)]) -> (f32, String, usize) {
    let (mut worst, mut at, mut live) = (0f32, String::new(), 0);
    for ((name, ga), (_, gb)) in a.iter().zip(b) {
        let scale = ga.iter().fold(0f32, |m, v| m.max(v.abs()));
        // The tiny model's initialization gives gradients of order 1e-9 to 1e-15: compared relative to each tensor's own
        // scale, every tensor with any gradient counts.
        if scale == 0.0 {
            continue;
        }
        live += usize::from(name.contains(".linear_attn."));
        let diff = ga.iter().zip(gb).fold(0f32, |m, (p, q)| m.max((p - q).abs())) / scale;
        if diff > worst {
            (worst, at) = (diff, name.clone());
        }
    }
    (worst, at, live)
}

#[brain_testutil::test]
fn rewy_trains_the_reference_gradients_and_the_default_is_the_reference() {
    let cfg = Qwen35Config::tiny();
    // seed: one fixed problem both forms are compared on
    let mut init = qwen35::init::init_weights(&cfg, 5);
    // The tiny initialization leaves the recurrence's intra-chunk terms below a binary32 step of the gradients they
    // join: widened projections and embedding give the local WY backward a part of every gradient both forms see.
    let widened = |n: &str| n == "tok.weight" || n.contains(".linear_attn.in_proj") || n.contains(".linear_attn.out_proj");
    init.iter_mut().filter(|(n, _)| widened(n)).for_each(|(_, w)| w.iter_mut().for_each(|v| *v *= 8.0));
    let gdn_tensors = cfg.param_list().iter().filter(|(n, _)| n.contains(".linear_attn.")).count();
    assert!(gdn_tensors > 0, "the tiny model has Gated-DeltaNet layers");

    let reference = gradients(&cfg, &init, 2, &TrainOpts { gdn_wy_backward: GdnWyBackward::Reference, ..fp32() });
    let default = gradients(&cfg, &init, 2, &fp32());
    for ((name, a), (_, b)) in reference.iter().zip(&default) {
        assert!(a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits()), "{name}: the default build is the reference, bit for bit");
    }
    let rewy = gradients(&cfg, &init, 2, &TrainOpts { gdn_wy_backward: GdnWyBackward::ReWy, ..fp32() });
    let (worst, at, live) = worst_relative(&reference, &rewy);
    assert!(live > 0, "the comparison covers live Gated-DeltaNet gradients");
    assert!(worst <= 1e-3, "ReWY's gradients equal the reference's within the oracle band: worst {worst} at {at}");
    assert!(worst > 0.0, "the ReWY build took its own products (a different summation order), not the reference's");

    // The segmented layer path (three segments of one chunk each) takes the same choice.
    let segmented = |form| TrainOpts { gdn_wy_backward: form, gdn_segment_tokens: Some(8), ..fp32() };
    let (seg_ref, seg_rewy) = (gradients(&cfg, &init, 1, &segmented(GdnWyBackward::Reference)), gradients(&cfg, &init, 1, &segmented(GdnWyBackward::ReWy)));
    let (worst, at, _) = worst_relative(&seg_ref, &seg_rewy);
    assert!(worst <= 1e-3, "segmented: ReWY within the oracle band, worst {worst} at {at}");
}
