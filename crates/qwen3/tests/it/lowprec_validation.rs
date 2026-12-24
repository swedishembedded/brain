// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for qualifying FP8 and FP4 training recipes before a long pretraining run
// depends on them for its clients. If your team needs expertise in low-precision training numerics and their
// acceptance criteria then you can procure our services by sending an email to info@swedishembedded.com.

//! Spec: the low-precision validation harness (`model::lowprec_validation`, PT-B21c) on a real trainer.
//!
//! A qwen3 trained under an emulated GEMM recipe and the same qwen3 trained in f32 (same initial weights, same batch
//! order, same seed) are recorded step by step (training loss, the loss of rare tokens on a held-out batch, the
//! fraction of weights each update left unchanged, the weights before and after) and compared under a threshold
//! document. The tiny CPU form runs a few dozen steps over two seeds and holds both recipes to `tiny_cpu`; the
//! long-horizon form (`long_horizon`, a wider model and thousands of steps) is the same harness, ignored here: it
//! needs a GPU, and the pretraining ledger's GPU section states it.

use std::collections::HashMap;

use data::rng::Lcg;
use model::lowprec_validation::{stagnant_fraction, validate, Thresholds, Trace};
use model::{Model, TrainPrecision, IGNORE};
use qwen3::model::FullFtBuild;
use qwen3::{Qwen, QwenConfig};

/// The size of one validation: the model, the run and the rare tokens (the top `rare` ids of a vocabulary whose
/// frequency falls with the id).
struct Horizon {
    cfg: QwenConfig,
    rows: u32,
    steps: u32,
    rare: u32,
    lr: f32,
}

fn config(vocab: u32, n_layers: u32, d_model: u32, n_heads: u32, d_ff: u32, block: u32) -> QwenConfig {
    QwenConfig {
        vocab,
        block_size: block,
        n_layers,
        d_model,
        n_heads,
        n_kv_heads: n_heads,
        head_dim: d_model / n_heads,
        d_ff,
        rope_theta: 1.0e6,
        rms_eps: 1e-6,
        max_position_embeddings: block,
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

/// Every per-layer contraction axis (32 model dims, 64 MLP dims, 32 tokens) is whole blocks of every format.
fn tiny() -> Horizon {
    Horizon { cfg: config(64, 2, 32, 2, 64, 16), rows: 2, steps: 32, rare: 16, lr: 3e-3 }
}

/// A token of a skewed vocabulary: id `floor(V u^3)`, so the top ids are rare.
fn draw(rng: &mut Lcg, vocab: u32) -> u32 {
    ((rng.unit().powi(3) * vocab as f32) as u32).min(vocab - 1)
}

/// `rows` windows of `block + 1` tokens of the stream seeded by `seed`, as inputs and next-token targets.
fn windows(seed: u64, rows: u32, block: u32, vocab: u32) -> (Vec<u32>, Vec<u32>) {
    let mut rng = Lcg::new(seed);
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for _ in 0..rows {
        let w: Vec<u32> = (0..=block).map(|_| draw(&mut rng, vocab)).collect();
        x.extend_from_slice(&w[..block as usize]);
        y.extend_from_slice(&w[1..]);
    }
    (x, y)
}

fn watched(m: &Qwen, names: &[String]) -> Vec<f32> {
    names.iter().flat_map(|n| m.read_weight(n)).collect()
}

/// One run of `h` under `spec` from seed `seed`'s initialization and batches.
fn record(h: &Horizon, spec: &str, seed: u64) -> Trace {
    let precision = TrainPrecision::parse(spec).unwrap();
    let init: HashMap<String, Vec<f32>> = qwen3::init_weights(&h.cfg, seed);
    let full = FullFtBuild { precision: TrainPrecision { gemm: None, ..precision.clone() }, offload: false, resident: None };
    let block = h.cfg.block_size;
    let mut m = Qwen::new_full(h.cfg.clone(), h.rows, block, &init, gpu_core::provider::library::GemmPrecision::Fp32Reference, &full).unwrap();
    model::apply_train_precision(&mut m, &precision, "qwen3").unwrap();
    m.pin_rounding_seed(seed);
    let names: Vec<String> = h.cfg.param_list().into_iter().map(|(n, _)| n).collect();
    // The held-out batch supervises its rare targets only: its loss is the rare-token loss.
    // seed: a salt separating the held-out stream from the training batches
    let (held_x, held_y) = windows(seed ^ 0x4e1d, h.rows, block, h.cfg.vocab);
    let rare_y: Vec<u32> = held_y.iter().map(|&t| if t >= h.cfg.vocab - h.rare { t } else { IGNORE }).collect();
    assert!(rare_y.iter().any(|&t| t != IGNORE), "the held-out batch holds a rare target");

    let mut trace = Trace { initial_weights: watched(&m, &names), ..Trace::default() };
    let mut before = trace.initial_weights.clone();
    for step in 1..=h.steps {
        let (x, y) = windows(seed.wrapping_mul(1_000_003).wrapping_add(u64::from(step)), h.rows, block, h.cfg.vocab);
        m.begin_update(step);
        m.zero_grads();
        Model::set_batch(&m, model::Batch::Lm { tokens: &x, targets: &y });
        trace.losses.push(f64::from(Model::forward(&m)));
        Model::backward(&m);
        Model::adamw_step(&m, step, h.lr, 0.0, Default::default(), Some(1.0), 1.0);
        let after = watched(&m, &names);
        trace.stagnant.push(stagnant_fraction(&before, &after));
        before = after;
        Model::set_batch(&m, model::Batch::Lm { tokens: &held_x, targets: &rare_y });
        trace.rare_losses.push(f64::from(Model::forward(&m)));
    }
    trace.final_weights = before;
    trace
}

fn validate_recipes(h: &Horizon, thresholds: &Thresholds, seeds: &[u64]) {
    for recipe in ["gemm=fwd:e4m3/dgrad:e5m2+sr/wgrad:e5m2+sr", "gemm=all:nvfp4/dgrad:nvfp4+sr+rht16/wgrad:nvfp4+sr+rht16"] {
        let pairs: Vec<(Trace, Trace)> = seeds.iter().map(|&s| (record(h, "state=f32", s), record(h, recipe, s))).collect();
        let v = validate(&pairs, thresholds).unwrap();
        for (seed, c) in seeds.iter().zip(&v.seeds) {
            eprintln!("{recipe} seed {seed}: {}", serde_json::to_string(c).unwrap());
        }
        assert!(v.passed(), "{recipe}: {:?}", v.failures);
        // The candidate really ran in low precision: its trajectory is not the reference's.
        assert!(pairs.iter().all(|(r, c)| r.losses != c.losses), "{recipe}: the emulated runs differ from f32");
    }
}

#[brain_testutil::test]
fn fp8_and_nvfp4_recipes_pass_the_tiny_validation_over_two_seeds() {
    // seed: two fixed problems every recipe is compared on
    validate_recipes(&tiny(), &Thresholds::named("tiny_cpu").unwrap(), &[1, 2]);
}

/// The long-horizon qualification: a 4-layer, 256-wide qwen3 over a 4096-token skewed vocabulary, 5000 steps, two
/// seeds, held to `long_horizon`. Never run on a CPU-only host.
#[test]
#[ignore = "needs a GPU: the long-horizon low-precision qualification (thousands of steps)"]
fn fp8_and_nvfp4_recipes_pass_the_long_horizon_validation() {
    let h = Horizon { cfg: config(4096, 4, 256, 4, 1024, 128), rows: 8, steps: 5000, rare: 2048, lr: 1e-3 };
    // seed: two fixed problems every recipe is compared on
    validate_recipes(&h, &Thresholds::named("long_horizon").unwrap(), &[1, 2]);
}
