// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for widening a decoder's residual stream without widening its compute for
// its clients. If your team needs expertise in residual-stream architectures for pretraining then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: qwen3 with HiRes residual streams (`QwenConfig::hires`, `model::hires`, PT-B19).
//!
//! * The configuration records the outer width (`hires_outer_width` in a brain header) and reads it back.
//! * The embedding, the final norm and the head are the outer width; every layer carries, per sublayer, a read norm
//!   `[outer]`, a read projection `[d_model, outer]`, a write norm `[d_model]` and a write projection
//!   `[outer, d_model]`, declared in `param_list`, drawn by the init (norms one, the write a residual projection) and
//!   given optimizer roles (the projections hidden matrices).
//! * A HiRes model trains: AdamW lowers its loss on a fixed batch (its gradient is checked by finite differences in
//!   `gradcheck` `it::decoder_variants_fd`).
//! * The paths that assume one residual width refuse it by name: the paged engine, the cached decode, LoRA, the
//!   `transformers` and GGUF exports, and a `config.json` that names it.

use model::Model;
use qwen3::{LoraCfg, Qwen, QwenConfig};

fn hires() -> QwenConfig {
    QwenConfig { hires: Some(24), tie_embeddings: false, ..QwenConfig::tiny() }
}

#[brain_testutil::test]
fn the_outer_width_is_recorded_and_carries_the_stream_tensors() {
    let cfg = hires();
    assert!(QwenConfig::tiny().to_json().get("hires_outer_width").is_none(), "a one-width header is unchanged");
    let header = cfg.to_json();
    assert_eq!(header["hires_outer_width"], 24);
    assert_eq!(QwenConfig::from_json_checked(&header).unwrap(), cfg);
    let mut bad = header.clone();
    bad["hires_outer_width"] = 0.into();
    assert!(QwenConfig::from_json_checked(&bad).unwrap_err().contains("hires_outer_width"));

    let list: std::collections::HashMap<String, usize> = cfg.param_list().into_iter().collect();
    let (v, d, w) = (cfg.vocab as usize, cfg.d_model as usize, 24usize);
    assert_eq!((list["tok.weight"], list["lm_head.weight"], list["norm.weight"]), (v * w, v * w, w));
    for l in 0..cfg.n_layers {
        for sub in ["hires_attn", "hires_mlp"] {
            let p = |leaf: &str| list[&format!("blocks.{l}.{sub}.{leaf}")];
            assert_eq!((p("read_norm.weight"), p("read.weight"), p("write_norm.weight"), p("write.weight")), (w, d * w, d, w * d));
        }
        assert_eq!(list[&format!("blocks.{l}.ln1.weight")], d, "the sublayers keep their own width");
    }
    let init = qwen3::init_weights(&cfg, 3);
    assert!(init["blocks.0.hires_attn.read_norm.weight"].iter().all(|&g| g == 1.0));
    let std = |n: &str| (init[n].iter().map(|x| x * x).sum::<f32>() / init[n].len() as f32).sqrt();
    assert!(std("blocks.1.hires_mlp.write.weight") < std("blocks.1.hires_mlp.read.weight"), "the write is a residual projection, drawn smaller");

    let m = Qwen::new(cfg.clone(), 2, 6, &init);
    let roles = Model::param_roles(&m).unwrap();
    let role = |n: &str| roles.iter().find(|r| r.name == n).map(|r| (r.role, r.shape.clone())).unwrap();
    assert_eq!(role("blocks.0.hires_attn.read.weight"), (model::roles::ParamRole::HiddenMatrix, vec![d, w]));
    assert_eq!(role("blocks.0.hires_mlp.write.weight"), (model::roles::ParamRole::HiddenMatrix, vec![w, d]));
    assert_eq!(role("tok.weight").1, vec![v, w]);
}

#[brain_testutil::test]
fn a_hires_model_trains() {
    let cfg = hires();
    // seed: one fixed problem
    let init = qwen3::init_weights(&cfg, 0x41e5);
    let m = Qwen::new(cfg.clone(), 2, 6, &init);
    let x: Vec<u32> = (0..12).map(|i| (i * 5 + 1) % cfg.vocab).collect();
    let y: Vec<u32> = (0..12).map(|i| (i * 7 + 2) % cfg.vocab).collect();
    m.set_batch(&x, &y);
    let mut losses = Vec::new();
    for step in 1..=30 {
        m.zero_grads();
        losses.push(m.forward());
        m.backward();
        m.adamw_step(step, 1e-2, 0.0, model::Adam::default(), Some(1.0), 1.0);
    }
    assert!(losses.iter().all(|l| l.is_finite()));
    assert!(losses[29] < 0.5 * losses[0], "AdamW lowers the loss: {} -> {}", losses[0], losses[29]);
}

#[brain_testutil::test]
fn the_one_width_paths_refuse_hires_by_name() {
    let cfg = hires();
    let e = qwen3::serve::Engine::check_tiers(&cfg, &model::ops::TierPolicy::uniform(gpu_core::select::Dtype::F32)).unwrap_err();
    assert!(e.contains("paged engine") && e.contains("HiRes"), "{e}");
    let e = qwen3::export::hf_config(&cfg, qwen3::export::HfDtype::F32).unwrap_err();
    assert!(e.contains("transformers export") && e.contains("HiRes"), "{e}");
    let w = qwen3::init_weights(&cfg, 1);
    let dir = std::env::temp_dir().join(format!("qwen3-hires-gguf-{}", std::process::id()));
    let opts = qwen3::export::GgufExport { dtype: qwen3::export::GgufDtype::F16, tokenizer_dir: &dir, name: "m" };
    let e = qwen3::export::export_gguf(&w, &cfg, &dir.join("m.gguf"), &opts, &mut || true).unwrap_err();
    assert!(e.contains("GGUF") && e.contains("HiRes"), "{e}");
    let mut config = qwen3::export::hf_config(&QwenConfig::tiny(), qwen3::export::HfDtype::F32).unwrap();
    config["hires_outer_width"] = 24.into();
    assert!(qwen3::hf::decoder_config(&config.to_string()).unwrap_err().contains("hires_outer_width"));
    for (what, build) in [
        ("the cached decode", Box::new(|| drop(Qwen::from_tensors_decode(hires(), &qwen3::init_weights(&hires(), 1), 8))) as Box<dyn Fn()>),
        ("LoRA", Box::new(|| {
            let cfg = QwenConfig { lora: Some(LoraCfg::attn(2, 4.0)), ..hires() };
            drop(Qwen::new(cfg.clone(), 2, 6, &qwen3::init_weights(&cfg, 1)));
        })),
    ] {
        let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(build)).expect_err("refused");
        let msg = e.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(msg.contains(what) && msg.contains("HiRes"), "{what}: {msg}");
    }
}
