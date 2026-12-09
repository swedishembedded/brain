// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded fine-tuning of promptable segmentation models for its clients. If
// your team needs expertise in training mask decoders within a fixed device budget, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Activation recompute for the SAM 2 mask-decoder trainer, held to the contract `model::saved::check_recompute`
//! states: a trainer that keeps only each two-way layer's output tokens and keys and rebuilds the layer from them
//! before its backward computes the loss and every gradient of the trainer that keeps everything, bit for bit, on
//! fewer live device bytes. `MaskDecoderTrainer` has no `model::Model` impl for that function to take, so this test
//! runs the same clauses on the trainer itself.
//! The device-byte comparison runs on a device the test owns
//! (`gpu_core::testgpu::private`).

use model::saved::{SavedFormat, SavedPolicy};

use super::tiny::trainer;

/// A step's loss, every trained parameter's gradient bits, and the device bytes live after the policy switch and at
/// the step's peak.
struct Measured {
    loss: f32,
    grads: Vec<(String, Vec<u32>)>,
    live: Option<u64>,
    peak: Option<u64>,
}

/// One training step under `policy`.
fn measured(policy: SavedPolicy) -> Measured {
    // The byte comparison reads the device's own allocation tally, so it runs on a device this test owns.
    let own = gpu_core::testgpu::private(&sam2::PIPELINES);
    let mut t = trainer(own.share());
    t.set_saved_policy(policy).unwrap();
    let gpu = &t.sam.gpu;
    let live = gpu.memory_usage().map(|u| u.live);
    gpu.reset_memory_peak();
    t.zero_grads();
    let loss = t.loss();
    t.backward();
    gpu.poll_wait();
    let peak = gpu.memory_usage().map(|u| u.peak_live);
    let mut names = t.param_names();
    names.sort();
    let grads = names.into_iter().map(|n| (n.clone(), t.read_grad(&n).into_iter().map(f32::to_bits).collect())).collect();
    Measured { loss, grads, live, peak }
}

#[brain_testutil::test]
fn sam2_recomputes_its_two_way_layers_exactly() {
    let keep = measured(SavedPolicy::Keep);
    let recompute = measured(SavedPolicy::Recompute);
    if let (Some(k), Some(r)) = (keep.live, recompute.live) {
        assert!(r < k, "recomputing holds {r} live device bytes after the switch, keeping every layer {k}");
    }
    if let (Some(k), Some(r)) = (keep.peak, recompute.peak) {
        assert!(r < k, "the recomputing step peaks at {r} live device bytes, keeping every layer {k}");
    }
    assert_eq!(recompute.loss.to_bits(), keep.loss.to_bits(), "recomputing gives loss {}, keeping {}", recompute.loss, keep.loss);
    assert!(keep.grads.iter().any(|(_, g)| g.iter().any(|b| f32::from_bits(*b) != 0.0)), "no parameter received a gradient to compare");
    assert_eq!(keep.grads.len(), recompute.grads.len());
    for ((n, a), (_, b)) in keep.grads.iter().zip(&recompute.grads) {
        assert!(a == b, "{n}: gradient differs recomputing");
    }

    // Narrow saved formats do not apply, and a recomputing trainer does not go back to keeping.
    let mut t = trainer(gpu_core::testgpu::dev(&sam2::PIPELINES));
    assert!(t.set_saved_policy(SavedPolicy::Quantized(SavedFormat::Bf16)).unwrap_err().contains("sam2"));
    t.set_saved_policy(SavedPolicy::Recompute).unwrap();
    assert!(t.set_saved_policy(SavedPolicy::Keep).unwrap_err().contains("sam2"));
}
