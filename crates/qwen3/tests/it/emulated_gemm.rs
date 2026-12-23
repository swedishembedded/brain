// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training language models in FP8 and FP4 while knowing what the
// reduced precision costs for its clients. If your team needs expertise in qualifying a low-precision training recipe
// on a real trainer then you can procure our services by sending an email to info@swedishembedded.com.

//! Spec: a qwen3 full fine-tune under emulated low-precision GEMMs (`TrainPrecision::gemm`, PT-B21b).
//!
//! * The run's precision reaches the trainer through the generic seam (`model::apply_train_precision`), every
//!   per-layer linear resolves its own numerics by name, and the report says "emulated" for each low-precision
//!   linear and f32 for the embedding and the LM head.
//! * An FP8 recipe (E4M3 forward, E5M2 gradients with stochastic rounding) keeps at least 90% of the loss reduction
//!   of the f32 run on the same batch in the same steps, an NVFP4 recipe with a randomized Hadamard rotation at least
//!   75% (the bounds the host emulation's two-layer network is held to), and both differ from the f32 run (the passes
//!   really ran in low precision).
//! * Two runs with one seed are bit-identical: the stochastic streams are keyed by the run seed, the linear and the
//!   update, not by anything a run does not control.
//! * A policy whose every pass is f32 trains bit for bit as the default build: the f32 products are untouched.
//! * Builds and shapes the emulation cannot take are refused by name, never trained in f32 instead.

use std::collections::HashMap;

use model::{Model, TrainPrecision};
use qwen3::model::FullFtBuild;
use qwen3::{Qwen, QwenConfig};

/// Every per-layer contraction axis (32 model dims, 32 query and key-value dims, 64 MLP dims, 32 tokens) is whole
/// blocks of every format.
fn tiny() -> QwenConfig {
    QwenConfig {
        vocab: 64,
        block_size: 16,
        n_layers: 2,
        d_model: 32,
        n_heads: 2,
        n_kv_heads: 2,
        head_dim: 16,
        d_ff: 64,
        rope_theta: 1.0e6,
        rms_eps: 1e-6,
        max_position_embeddings: 16,
        tie_embeddings: false,
        qk_norm: true,
        attn_bias: false,
        lora: None,
        rope_scaling: None,
        attention_scale: Default::default(),
        hires: Default::default(),
    }
    .with_defaults()
}

/// The fixed initial weights every run starts from.
fn init(cfg: &QwenConfig) -> HashMap<String, Vec<f32>> {
    // seed: one fixed problem every recipe is compared on
    qwen3::init_weights(cfg, 0xb21b)
}

const ROWS: u32 = 2;
const T: u32 = 16;

fn build(cfg: &QwenConfig, precision: &TrainPrecision) -> Result<Qwen, String> {
    let full = FullFtBuild { precision: TrainPrecision { gemm: None, ..precision.clone() }, offload: false, resident: None };
    let mut m = Qwen::new_full(cfg.clone(), ROWS, T, &init(cfg), gpu_core::provider::library::GemmPrecision::Fp32Reference, &full)?;
    model::apply_train_precision(&mut m, precision, "qwen3")?;
    m.pin_rounding_seed(7);
    Ok(m)
}

/// The loss after `steps` AdamW updates on one fixed batch, its first loss, the report and the trained head.
fn train(spec: &str, steps: u32) -> (f32, f32, Option<String>, Vec<f32>) {
    let cfg = tiny();
    let precision = TrainPrecision::parse(spec).unwrap();
    let mut m = build(&cfg, &precision).unwrap();
    let x: Vec<u32> = (0..ROWS * T).map(|i| (i * 7 + 3) % cfg.vocab).collect();
    let y: Vec<u32> = (0..ROWS * T).map(|i| (i * 11 + 5) % cfg.vocab).collect();
    let (mut first, mut last) = (0.0, 0.0);
    for step in 1..=steps {
        m.begin_update(step);
        m.zero_grads();
        m.set_batch(&x, &y);
        last = Model::forward(&m);
        if step == 1 {
            first = last;
        }
        Model::backward(&m);
        Model::adamw_step(&m, step, 3e-3, 0.0, Default::default(), Some(1.0), 1.0);
    }
    (first, last, m.emulated_gemm_report(), m.read_weight("blocks.1.mlp.down.weight"))
}

#[brain_testutil::test]
fn emulated_fp8_and_nvfp4_recipes_train_a_qwen3_like_f32_and_say_so() {
    let steps = 40;
    let (initial, f32_loss, f32_report, f32_weights) = train("state=f32", steps);
    assert!(f32_report.is_none(), "the default build emulates nothing");
    assert!(f32_loss < 0.5 * initial, "the f32 run learns the batch: {initial} -> {f32_loss}");
    let (_, off_loss, off_report, off_weights) = train("gemm=off", steps);
    assert_eq!((off_loss.to_bits(), off_report), (f32_loss.to_bits(), None), "an all-f32 policy is the default build");
    assert!(off_weights.iter().zip(&f32_weights).all(|(a, b)| a.to_bits() == b.to_bits()), "an all-f32 policy trains bit for bit as the default");

    for (recipe, keep) in [("gemm=fwd:e4m3/dgrad:e5m2+sr/wgrad:e5m2+sr", 0.9), ("gemm=all:nvfp4/dgrad:nvfp4+sr+rht16/wgrad:nvfp4+sr+rht16", 0.75)] {
        let (first, loss, report, weights) = train(recipe, steps);
        let report = report.unwrap_or_else(|| panic!("{recipe}: no report"));
        assert!(report.contains("blocks.0.attn.wq.weight: fwd") && report.contains("blocks.1.mlp.down.weight: fwd") && report.contains("emulated"), "{recipe}: {report}");
        assert!(report.contains("lm_head and tok embedding: f32 GEMMs") && !report.contains("native"), "{recipe}: {report}");
        assert_ne!(first.to_bits(), initial.to_bits(), "{recipe}: the emulated forward changes the first loss");
        assert!(weights != f32_weights, "{recipe}: the emulated run trains other weights than the f32 one");
        let kept = (initial - loss) / (initial - f32_loss);
        eprintln!("{recipe}: {initial:.4} -> {loss:.4} (f32 {f32_loss:.4}), {:.1}% of the f32 reduction", kept * 100.0);
        assert!(kept >= keep, "{recipe}: kept {:.1}% of the f32 loss reduction, below {:.0}%", kept * 100.0, keep * 100.0);
        let (_, again, _, again_weights) = train(recipe, steps);
        assert!(again.to_bits() == loss.to_bits() && again_weights == weights, "{recipe}: one seed, one run");
    }
}

#[brain_testutil::test]
fn builds_and_shapes_the_emulation_cannot_take_are_refused_by_name() {
    let fp8 = TrainPrecision::parse("gemm=all:e4m3").unwrap();
    // `QwenConfig::tiny` has 16 model dims: not whole 32-value blocks.
    let narrow = QwenConfig { block_size: 16, max_position_embeddings: 16, tie_embeddings: false, ..QwenConfig::tiny() }.with_defaults();
    let e = build(&narrow, &fp8).err().expect("a contraction that is not whole blocks is refused");
    assert!(e.contains("blocks.0.attn.wq.weight") && e.contains("whole blocks"), "{e}");
    let head = TrainPrecision::parse("gemm=fwd:e4m3,gemm@lm_head=fwd:e4m3").unwrap();
    let e = build(&tiny(), &head).err().expect("an LM-head rule is refused, not ignored");
    assert!(e.contains("lm_head.weight") && e.contains("f32 GEMMs"), "{e}");
    let refusal = <qwen3::finetune::Qwen3Trainer as model::finetune::ChatTrainer>::TRAIN_PRECISION.check(&TrainPrecision::parse("gemm=all:e4m3,weights=bf16").unwrap()).unwrap_err();
    assert!(refusal.contains("resident"), "{refusal}");
}
