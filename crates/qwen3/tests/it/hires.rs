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
//! * The cached decode (one token at a time, chunked prefill, a decode-only build) carries the streams: every position's
//!   logits equal the full forward's.
//! * A `transformers` export writes `hires_outer_width` beside the stream tensors and reads back as the same model:
//!   the configuration, every tensor and the logits.
//! * The paths that assume one residual width refuse it by name: the paged engine, LoRA and the GGUF export.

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
    let w = qwen3::init_weights(&cfg, 1);
    let dir = std::env::temp_dir().join(format!("qwen3-hires-gguf-{}", std::process::id()));
    let opts = qwen3::export::GgufExport { dtype: qwen3::export::GgufDtype::F16, tokenizer_dir: &dir, name: "m" };
    let e = qwen3::export::export_gguf(&w, &cfg, &dir.join("m.gguf"), &opts, &mut || true).unwrap_err();
    assert!(e.contains("GGUF") && e.contains("HiRes"), "{e}");
    let mut config = qwen3::export::hf_config(&QwenConfig::tiny(), qwen3::export::HfDtype::F32).unwrap();
    config["hires_outer_width"] = 0.into();
    assert!(qwen3::hf::decoder_config(&config.to_string()).unwrap_err().contains("hires_outer_width"));
    let e = std::panic::catch_unwind(|| {
        let cfg = QwenConfig { lora: Some(LoraCfg::attn(2, 4.0)), ..hires() };
        drop(Qwen::new(cfg.clone(), 2, 6, &qwen3::init_weights(&cfg, 1)));
    })
    .expect_err("refused");
    let msg = e.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(msg.contains("LoRA") && msg.contains("HiRes"), "LoRA: {msg}");
}

/// `cfg`'s weights at `seed`, every stream tensor moved off its drawn value so the streams matter.
fn live_weights(cfg: &QwenConfig, seed: u64) -> std::collections::HashMap<String, Vec<f32>> {
    let mut w = qwen3::init_weights(cfg, seed);
    for (i, (_, v)) in w.iter_mut().filter(|(n, _)| n.contains(".hires_")).enumerate() {
        v.iter_mut().enumerate().for_each(|(j, x)| *x += (((i * 31 + j * 7) % 17) as f32 - 8.0) * 0.01);
    }
    w
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let worst = got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(worst <= tol, "{what}: differs by {worst}");
}

#[brain_testutil::test]
fn the_cached_decode_carries_hires_streams() {
    let cfg = hires();
    let w = live_weights(&cfg, 0x51e);
    let tokens: Vec<u32> = [3u32, 9, 14, 2, 27, 5].iter().map(|t| t % cfg.vocab).collect();
    let v = cfg.vocab as usize;
    let m = Qwen::new(cfg.clone(), 1, 8, &w);
    let full = m.logits_all(&tokens);
    // One token at a time.
    m.reset_cache();
    for (pos, &t) in tokens.iter().enumerate() {
        let hidden = m.step(t);
        assert_eq!(hidden.len(), 24, "the final norm is the outer width");
        close(&m.decode_logits(), &full[pos * v..(pos + 1) * v], 1e-4, &format!("step at {pos}"));
    }
    // A chunked prefill, then a step after it.
    m.reset_cache();
    m.prefill(&tokens[..5].iter().map(|&t| qwen3::model::PrefillInput::Token(t)).collect::<Vec<_>>());
    close(&m.decode_logits(), &full[4 * v..5 * v], 1e-4, "prefill");
    m.step(tokens[5]);
    close(&m.decode_logits(), &full[5 * v..6 * v], 1e-4, "step after the prefill");
    // A decode-only build.
    let dec = Qwen::from_tensors_decode(cfg.clone(), &w, 8);
    for (pos, &t) in tokens.iter().enumerate() {
        dec.step(t);
        close(&dec.decode_logits(), &full[pos * v..(pos + 1) * v], 1e-4, &format!("decode-only step at {pos}"));
    }
}

#[brain_testutil::test]
fn a_hires_checkpoint_round_trips_through_a_transformers_directory() {
    let cfg = hires();
    let w = live_weights(&cfg, 0x7e5);
    let dir = std::env::temp_dir().join(format!("brain-hf-export-hires-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let opts = qwen3::export::HfExport { dtype: qwen3::export::HfDtype::F32, ..Default::default() };
    qwen3::export::export_hf(&w, &cfg, &dir, &opts, &mut || true).unwrap();
    let config: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    assert_eq!(config["hires_outer_width"], 24);
    let (back, src) = qwen3::open_checkpoint(dir.to_str().unwrap()).unwrap();
    assert_eq!(QwenConfig { block_size: cfg.block_size, ..back.clone() }, cfg, "the configuration reads back");
    let mut reloaded = std::collections::HashMap::new();
    for (name, _) in cfg.param_list() {
        let mut t = Vec::new();
        assert!(src.with_tensor(&name, &mut |x| t.extend_from_slice(x)), "{name} missing");
        assert!(t == w[&name], "{name} differs");
        reloaded.insert(name, t);
    }
    let tokens: Vec<u32> = [1u32, 4, 9, 16, 25, 6].iter().map(|t| t % cfg.vocab).collect();
    let want = Qwen::new(cfg.clone(), 1, 8, &w).logits_all(&tokens);
    let got = Qwen::new(QwenConfig { block_size: cfg.block_size, ..back }, 1, 8, &reloaded).logits_all(&tokens);
    assert!(got == want, "the reloaded model's logits are the training forward's");
    let _ = std::fs::remove_dir_all(&dir);
}
