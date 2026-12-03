// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements serving of quantized vision-language models
// in the precision they were released in for its clients. If your team needs
// expertise in running GGUF checkpoints on the GPUs it already owns then you
// can procure our services by sending an email to info@swedishembedded.com.

//! A Qwen3-VL GGUF is served as stored, on real checkpoints.
//!
//! The decoder streams off the language half's mapping one tensor at a time,
//! so no host copy of it exists and no tensor is widened to fp32 on the way:
//! each linear lands at the tier it is stored in, and the embedding and head
//! the file stores block-quantized are held as int8 tables. What landed is read
//! off the built model (`held_tiers`), and the model must still answer what it
//! is shown. The checkpoints are the two the model store holds; a store without
//! them skips, and a run without a card is reported as skipped.

use gpu_core::select::Dtype;
use qwen3vl::caps::{Capacity, Precision};

/// A 448x448 image in four flat quadrants: red on the left half, green top right, blue bottom right.
fn quadrants() -> (Vec<f32>, u32, u32) {
    let (w, h) = (448u32, 448u32);
    let mut hwc = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            hwc.extend(if x < w / 2 { [0.9, 0.1, 0.1] } else if y < h / 2 { [0.1, 0.9, 0.1] } else { [0.1, 0.1, 0.9] });
        }
    }
    (hwc, w, h)
}

/// The two checkpoints share one card, and a footprint measured beside the other one's is no footprint.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn on_a_card() -> bool {
    let card = brain_testutil::device::device().is_gpu();
    if !card {
        brain_testutil::skip("a real Qwen3-VL checkpoint is loaded on the card the command line names: pass `-- --device gpu0 --backend cuda`");
    }
    card
}

/// Load `weights`, hold it to what it stores, and ask it what colours the image has.
fn serves_as_stored(weights: &str, projector: Dtype) {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(card) = brain_testutil::device::cards().first().copied() else { return };
    let idle = brain_testutil::device::driver_used_mib(card);
    let capacity = Capacity { max_pixels: 448 * 448, ctx: 4096 };
    let precision = Precision::resolve(None, weights).expect("the checkpoint's stored tier");
    assert_eq!(precision, Precision::I8, "a Q8_0 decoder defaults to int8");

    let held = qwen3vl::caps::held_tiers(weights, capacity, precision).expect("load the checkpoint");
    let resident = brain_testutil::device::driver_used_mib(card);
    let int8_dot = gpu_core::testgpu::dev(&[]).caps().numeric.int8_dot;
    println!("{weights}: held {held:?}, device memory {idle:?} -> {resident:?} MiB");

    assert_eq!(held.linears, Some(Dtype::I8), "every Q8_0 linear is held as the int8 codes it is stored as");
    assert_eq!(qwen3vl::caps::weight_only_int8(weights, capacity, precision).unwrap(), int8_dot, "the codes are read with fp32 activations wherever the device runs int8 natively");
    let tables = if int8_dot { Dtype::I8 } else { Dtype::F32 };
    assert_eq!(held.embedding, tables, "the Q8_0 token embedding is not widened to fp32");
    assert_eq!(held.head, tables, "the Q8_0 LM head is not widened to fp32");

    assert_eq!(held.projector, projector, "the projector is held in the float format its mmproj stores (a block-quantized one is widened to fp32)");

    let (hwc, w, h) = quadrants();
    let (text, stages, _) = qwen3vl::caps::generate_profiled(weights, capacity, precision, "What colours are in this image? Answer briefly.", &hwc, w, h, 12).expect("generate");
    println!("{weights}: answered {text:?} ({} tokens, decode {:.2}s, head {:.2}s)", stages.new_tokens, stages.decode_s, stages.head_s);
    let answer = text.to_lowercase();
    for colour in ["red", "green", "blue"] {
        assert!(answer.contains(colour), "the image shows {colour}, the answer is {text:?}");
    }
}

#[brain_testutil::test]
fn the_4b_checkpoint_with_an_f16_projector_is_served_as_stored() {
    if !on_a_card() {
        return;
    }
    let Some(dir) = brain_testutil::model_dir("unsloth/Qwen3-VL-4B-Instruct-GGUF").filter(|d| std::path::Path::new(d).join("Q8_0.gguf").is_file()) else {
        brain_testutil::skip("unsloth/Qwen3-VL-4B-Instruct-GGUF is not in the model store");
        return;
    };
    serves_as_stored(&dir, Dtype::F16);
}

#[brain_testutil::test]
fn the_8b_checkpoint_with_a_q8_0_projector_is_served_as_stored() {
    if !on_a_card() {
        return;
    }
    let Some(lm) = brain_testutil::model_dir("Qwen/Qwen3-VL").map(|d| format!("{d}/Qwen3-VL-8B-Instruct-abliterated-v2.Q8_0.gguf")).filter(|p| std::path::Path::new(p).is_file()) else {
        brain_testutil::skip("Qwen/Qwen3-VL-8B-Instruct-abliterated-v2.Q8_0.gguf is not in the model store");
        return;
    };
    serves_as_stored(&lm, Dtype::F32);
}
