// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for transferring tuned hyper-parameters from a small model to a large one
// for its clients. If your team needs expertise in muP width transfer for foundation-model pretraining then you can
// procure our services by sending an email to info@swedishembedded.com.

//! Spec: muP's attention logit scale on qwen3 (PT-B17).
//!
//! * A model initialized under muP (`InitSpec::mup`) records `attention_scale: inv_head_dim` in its configuration
//!   (the brain header, and `attention_multiplier = 1/head_dim` in a `config.json`), and reads it back.
//! * The training forward and backward attend at `1/head_dim`: the rotated queries are multiplied by
//!   `1/sqrt(head_dim)` before kernels that scale by `1/sqrt(head_dim)`. At `head_dim = 16` that factor is a power
//!   of two, so a muP model whose query projection is four times a standard model's computes the standard model
//!   bit for bit: the loss, every log-probability, every gradient, and the query projection's gradient at exactly a
//!   quarter. That is the standard path and the muP path held to each other with nothing but the factor between
//!   them (its finite-difference gradient check is `gradcheck` `it::decoder_variants_fd`).
//! * A configuration at the standard scale writes exactly the headers it always wrote.
//! * The cached decode, the paged engine and the GGUF export refuse a muP checkpoint by name.

use std::collections::HashMap;

use model::init_spec::{AttentionScale, InitSpec, Mup};
use model::Model;
use qwen3::{Qwen, QwenConfig};

/// Llama-shaped (no QK-norm, which would normalize a scaled query away, no bias), `head_dim` 16.
fn standard() -> QwenConfig {
    QwenConfig { n_heads: 2, n_kv_heads: 1, head_dim: 16, qk_norm: false, attn_bias: false, tie_embeddings: false, ..QwenConfig::tiny() }
}

fn mup() -> QwenConfig {
    QwenConfig { attention_scale: AttentionScale::InvHeadDim, ..standard() }
}

const B: u32 = 2;
const T: u32 = 6;

/// Forward and backward on one fixed batch: the loss, the per-position log-probabilities and every gradient.
fn step(cfg: QwenConfig, init: &HashMap<String, Vec<f32>>) -> (f32, Vec<f32>, HashMap<String, Vec<f32>>) {
    let m = Qwen::new(cfg, B, T, init);
    let x: Vec<u32> = (0..B * T).map(|i| (i * 5 + 1) % 23).collect();
    let y: Vec<u32> = (0..B * T).map(|i| (i * 7 + 2) % 23).collect();
    m.set_batch(&x, &y);
    m.zero_grads();
    let loss = m.forward();
    let logprobs = m.batch_token_logprobs();
    m.backward();
    let grads = m.param_names().into_iter().map(|n| (n.clone(), m.read_grad(&n))).collect();
    (loss, logprobs, grads)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[brain_testutil::test]
fn a_mup_model_is_the_standard_model_with_its_query_factor_folded_into_the_projection_bit_for_bit() {
    // seed: one fixed problem both paths are compared on
    let w = qwen3::init_weights(&standard(), 0x1d);
    let mut folded = w.clone();
    for l in 0..standard().n_layers {
        for v in folded.get_mut(&format!("blocks.{l}.attn.wq.weight")).unwrap() {
            *v *= 4.0; // 1 / (1/sqrt(16)): exact in binary32
        }
    }
    let (loss, logprobs, grads) = step(standard(), &w);
    let (mup_loss, mup_logprobs, mup_grads) = step(mup(), &folded);
    assert_eq!(mup_loss.to_bits(), loss.to_bits(), "loss {mup_loss} against {loss}");
    assert_eq!(bits(&mup_logprobs), bits(&logprobs), "per-position log-probabilities");
    for (name, g) in &grads {
        let want: Vec<f32> = if name.ends_with("attn.wq.weight") { g.iter().map(|x| x * 0.25).collect() } else { g.clone() };
        assert_eq!(bits(&mup_grads[name]), bits(&want), "{name}");
    }
    // And the scale is not a no-op: on the same weights muP attends differently.
    let (unfolded, _, _) = step(mup(), &w);
    assert_ne!(unfolded.to_bits(), loss.to_bits(), "muP on the standard weights must change the loss");
}

#[brain_testutil::test]
fn the_scale_is_recorded_in_the_configuration_and_read_back() {
    // The standard scale writes the headers it always wrote.
    assert!(standard().to_json().get("attention_scale").is_none());
    let hf = qwen3::export::hf_config(&standard(), qwen3::export::HfDtype::F32).unwrap();
    assert!(hf.get("attention_multiplier").is_none());
    assert_eq!(standard().query_factor(), None, "nothing to dispatch at the standard scale");

    // A brain header round-trips the muP scale; an unknown one is refused.
    let header = mup().to_json();
    assert_eq!(header["attention_scale"], "inv_head_dim");
    assert_eq!(QwenConfig::from_json_checked(&header).unwrap(), mup());
    let mut bad = header.clone();
    bad["attention_scale"] = "inv_cube_root".into();
    assert!(QwenConfig::from_json_checked(&bad).unwrap_err().contains("attention_scale"));

    // A from-scratch checkpoint drawn under muP records the scale in its config.json, and every loader reads it.
    let dir = std::env::temp_dir().join(format!("qwen3-mup-init-{}", std::process::id()));
    let config = qwen3::export::hf_config(&QwenConfig { tie_embeddings: false, ..standard() }, qwen3::export::HfDtype::F32).unwrap();
    let spec = InitSpec { mup: Some(Mup { base_width: 8, width: 16 }), ..InitSpec::default() };
    <qwen3::finetune::Qwen3Trainer as model::finetune::ChatTrainer>::init_checkpoint(&config, &spec, 3, &dir).unwrap();
    let written: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
    assert_eq!(written["attention_multiplier"].as_f64(), Some(1.0 / 16.0));
    assert_eq!(qwen3::hf::decoder_config(&written.to_string()).unwrap().attention_scale, AttentionScale::InvHeadDim);
    let _ = std::fs::remove_dir_all(&dir);
    // Without muP the same checkpoint attends at the standard scale.
    let mut odd = written.clone();
    odd["attention_multiplier"] = 0.3.into();
    assert!(qwen3::hf::decoder_config(&odd.to_string()).unwrap_err().contains("attention_multiplier"));
}

#[brain_testutil::test]
fn serving_and_the_gguf_export_refuse_a_mup_checkpoint_by_name() {
    let e = qwen3::serve::Engine::check_tiers(&mup(), &model::ops::TierPolicy::uniform(gpu_core::select::Dtype::F32)).unwrap_err();
    assert!(e.contains("paged engine") && e.contains("muP"), "{e}");
    assert!(qwen3::serve::Engine::check_tiers(&standard(), &model::ops::TierPolicy::uniform(gpu_core::select::Dtype::F32)).is_ok());
    let w = qwen3::init_weights(&mup(), 1);
    let dir = std::env::temp_dir().join(format!("qwen3-mup-gguf-{}", std::process::id()));
    let opts = qwen3::export::GgufExport { dtype: qwen3::export::GgufDtype::F16, tokenizer_dir: &dir, name: "m" };
    let e = qwen3::export::export_gguf(&w, &mup(), &dir.join("m.gguf"), &opts, &mut || true).unwrap_err();
    assert!(e.contains("GGUF") && e.contains("muP"), "{e}");
}

#[brain_testutil::test]
#[should_panic(expected = "the cached decode: this checkpoint attends with muP's 1/head_dim logit scale")]
fn the_cached_decode_refuses_a_mup_checkpoint_by_name() {
    let w = qwen3::init_weights(&mup(), 1);
    Qwen::from_tensors_decode(mup(), &w, 8);
}
