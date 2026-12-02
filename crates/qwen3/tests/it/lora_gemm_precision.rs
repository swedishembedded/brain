// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded LoRA fine-tuning of large
// language models on a single GPU for its clients. If your team needs
// expertise in making a tensor-core training path agree with its fp32
// reference then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The TF32 tensor-core tier trains the adapters the exact fp32 tier does, to
//! TF32 rounding: on one tiny LoRA model the loss and every adapter gradient of
//! `GemmPrecision::Auto` agree with `Fp32Reference` (loss to 1e-3,
//! gradient cosine above 0.999), the reference tier never reports TF32, and a
//! device without the vendor library runs the fp32 kernels and the comparison
//! is exact. The adapters' own products stay fp32 in both tiers.

use std::collections::HashMap;

use data::rng::Rng;
use gpu_core::provider::library::{GemmPath, GemmPrecision};
use qwen3::{LoraCfg, Qwen, QwenConfig};

const TOKENS: [u32; 12] = [1, 5, 9, 2, 7, 3, 11, 4, 8, 6, 10, 2];
const TARGETS: [u32; 12] = [5, 9, 2, 7, 3, 11, 4, 8, 6, 10, 2, 1];
/// Rows of the wide-head model: the flash trio's shortest training sequence, so attention takes it.
const WIDE_T: usize = 256;

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let n = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    dot / (n(a) * n(b))
}

fn config() -> QwenConfig {
    QwenConfig { block_size: 12, lora: Some(LoraCfg::attn(2, 4.0)), ..QwenConfig::tiny() }
}

fn weights(cfg: &QwenConfig) -> HashMap<String, Vec<f32>> {
    let mut w = qwen3::init_weights(cfg, 21);
    let mut rng = Rng::random();
    for (name, v) in w.iter_mut() {
        if name.ends_with(".lora_b") {
            v.iter_mut().for_each(|x| *x = (rng.next_f32() * 2.0 - 1.0) * 0.3);
        }
    }
    w
}

fn loss_and_grads(m: &Qwen) -> (f32, Vec<(String, Vec<f32>)>) {
    loss_and_grads_on(m, &TOKENS, &TARGETS)
}

fn loss_and_grads_on(m: &Qwen, tokens: &[u32], targets: &[u32]) -> (f32, Vec<(String, Vec<f32>)>) {
    m.set_batch(tokens, targets);
    m.zero_grads();
    let loss = m.forward();
    m.backward();
    let grads = model::Model::optimized_params(m).unwrap().into_iter().map(|n| (n.clone(), m.read_grad(&n))).collect();
    (loss, grads)
}

#[brain_testutil::test]
fn the_tf32_tier_trains_like_the_fp32_reference() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    let cfg = config();
    let init = weights(&cfg);
    let (want_loss, want) = loss_and_grads(&Qwen::new(cfg.clone(), 1, 12, &init));

    let shard = || qwen3::Shard::whole(cfg.n_layers as usize);
    let tf32 = Qwen::new_shard_gemm(cfg.clone(), 1, 12, &init, true, shard(), GemmPrecision::Auto);
    let (_, on_tf32) = tf32.gemm_report();
    let reference = Qwen::new_shard_gemm(cfg.clone(), 1, 12, &init, true, shard(), GemmPrecision::Fp32Reference);
    assert!(!reference.gemm_report().1, "the pinned reference tier must not report TF32");
    if !on_tf32 {
        brain_testutil::skip_unavailable(&format!("lora_gemm_precision: no TF32 tier on this device ({:?})", tf32.gemm_report().0));
        return;
    }
    let (loss, got) = loss_and_grads(&tf32);
    assert!((loss - want_loss).abs() <= 1e-3 * want_loss.abs().max(1.0), "loss {loss} vs fp32 {want_loss}");
    assert_eq!(got.len(), want.len());
    for ((name, g), (_, w)) in got.iter().zip(&want) {
        assert!(cosine(g, w) > 0.999, "{name}: gradient cosine {} against the fp32 tier", cosine(g, w));
    }
}

/// A device without tensor cores trains on fused multiply-adds, not on the two-rounding kernels: the default tier of a
/// training build is the fused path (named in `gemm_report`), and its loss and every adapter gradient agree with the
/// pinned reference tier to fp32 summation order (loss to 1e-4, gradient cosine above 0.99999), on the tiny model's
/// skinny products and on one wide enough that its linears have several 128-wide tiles.
#[brain_testutil::test]
fn the_fused_tier_trains_like_the_fp32_reference() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    let wide = QwenConfig { vocab: 64, block_size: WIDE_T as u32, d_model: 256, n_heads: 4, n_kv_heads: 2, head_dim: 128, d_ff: 512, max_position_embeddings: WIDE_T as u32, lora: Some(LoraCfg::attn(4, 8.0)), ..QwenConfig::tiny() };
    for cfg in [config(), wide] {
        let t = cfg.block_size as usize;
        let init = weights(&cfg);
        let tokens: Vec<u32> = (0..t as u32).map(|i| (i * 7 + 3) % cfg.vocab).collect();
        let targets: Vec<u32> = (0..t as u32).map(|i| (i * 7 + 10) % cfg.vocab).collect();
        let shard = || qwen3::Shard::whole(cfg.n_layers as usize);
        let fused = Qwen::new_shard_gemm(cfg.clone(), 1, t as u32, &init, true, shard(), GemmPrecision::Auto);
        match fused.gemm_report().0 {
            GemmPath::Fp32Fma { .. } => {}
            // Tensor cores take the products, or the backend is not CUDA: no fused tier to compare.
            GemmPath::Bf16TensorCore => return brain_testutil::skip_unavailable("lora_gemm_precision: the device has tensor cores"),
            GemmPath::Fp32Kernels { reason } if reason.contains("no CUDA compute capability") => return brain_testutil::skip_unavailable("lora_gemm_precision: not a CUDA device"),
            other => panic!("a training build on a CUDA device without tensor cores must run the fused tier, not {other:?}"),
        }
        let reference = Qwen::new_shard_gemm(cfg.clone(), 1, t as u32, &init, true, shard(), GemmPrecision::Fp32Reference);
        assert!(matches!(reference.gemm_report().0, GemmPath::Fp32Kernels { .. }));
        let (want_loss, want) = loss_and_grads_on(&reference, &tokens, &targets);
        let (loss, got) = loss_and_grads_on(&fused, &tokens, &targets);
        assert!((loss - want_loss).abs() <= 1e-4 * want_loss.abs().max(1.0), "loss {loss} vs fp32 {want_loss}");
        assert!(!got.is_empty());
        for ((name, g), (_, w)) in got.iter().zip(&want) {
            assert!(cosine(g, w) > 0.99999, "{name}: gradient cosine {} against the fp32 tier", cosine(g, w));
        }
    }
}

/// Qwen3's head width (128) over a sequence long enough for the flash trio: the training forward then runs
/// its attention on fp16 tensor cores as well as its linears on TF32, and the loss and every adapter gradient
/// still agree with the exact fp32 tier (loss to 2e-3, gradient cosine above 0.999).
#[brain_testutil::test]
fn the_default_tier_trains_a_qwen3_wide_head_like_the_fp32_reference() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    let cfg = QwenConfig { vocab: 64, block_size: WIDE_T as u32, d_model: 256, n_heads: 4, n_kv_heads: 2, head_dim: 128, d_ff: 512, max_position_embeddings: WIDE_T as u32, lora: Some(LoraCfg::attn(4, 8.0)), ..QwenConfig::tiny() };
    let init = weights(&cfg);
    let tokens: Vec<u32> = (0..WIDE_T as u32).map(|i| (i * 7 + 3) % cfg.vocab).collect();
    let targets: Vec<u32> = (0..WIDE_T as u32).map(|i| (i * 7 + 10) % cfg.vocab).collect();
    let shard = || qwen3::Shard::whole(cfg.n_layers as usize);
    let reference = Qwen::new_shard_gemm(cfg.clone(), 1, WIDE_T as u32, &init, true, shard(), GemmPrecision::Fp32Reference);
    let tuned = Qwen::new_shard_gemm(cfg.clone(), 1, WIDE_T as u32, &init, true, shard(), GemmPrecision::Auto);
    if !tuned.gemm_report().1 {
        brain_testutil::skip_unavailable(&format!("lora_gemm_precision: no tensor-core tier on this device ({:?})", tuned.gemm_report().0));
        return;
    }
    let (want_loss, want) = loss_and_grads_on(&reference, &tokens, &targets);
    let (loss, got) = loss_and_grads_on(&tuned, &tokens, &targets);
    assert!((loss - want_loss).abs() <= 2e-3 * want_loss.abs().max(1.0), "loss {loss} vs fp32 {want_loss}");
    for ((name, g), (_, w)) in got.iter().zip(&want) {
        assert!(cosine(g, w) > 0.999, "{name}: gradient cosine {} against the fp32 tier", cosine(g, w));
    }
}

/// The run's `FitOpts::gemm_precision` reaches the model the shared trainer builds (`model::train::build_for`): a run
/// that asks for the pinned fp32 tier gets it, and one that takes the default records tensor-core products where the
/// device has them, exactly as the direct constructor with the same choice does.
#[brain_testutil::test]
fn the_fit_options_gemm_precision_reaches_the_built_model() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    let cfg = QwenConfig { lora: None, ..config() };
    let init = weights(&cfg);
    let built = |gemm: GemmPrecision| {
        let opts = model::FitOpts { batch_size: 1, block_size: 12, gemm_precision: gemm, ..model::FitOpts::default() };
        model::train::build_for::<Qwen>(cfg.clone(), &opts, &init).expect("a plain build")
    };
    assert!(!built(GemmPrecision::Fp32Reference).gemm_report().1, "a run pinned to the fp32 tier must not record TF32 products");
    let direct = Qwen::new_shard_gemm(cfg.clone(), 1, 12, &init, true, qwen3::Shard::whole(cfg.n_layers as usize), GemmPrecision::Auto);
    assert_eq!(built(GemmPrecision::Auto).gemm_report(), direct.gemm_report(), "the default run must record what the direct build with the same choice records");
}

/// Step time of the fused tier against the pinned reference on Qwen3-0.6B's widths (four layers, rank-16 LoRA on the
/// attention projections, 256 rows). A developer sweep: `--ignored --nocapture` on an otherwise idle card.
#[brain_testutil::test]
#[ignore = "a timing sweep: run alone on an idle card"]
fn the_fused_tier_step_time_against_the_reference() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    let cfg = QwenConfig { vocab: 4096, n_layers: 4, block_size: 256, lora: Some(LoraCfg::attn(16, 32.0)), ..QwenConfig::qwen3_0_6b() };
    let t = cfg.block_size;
    let init = weights(&cfg);
    let tokens: Vec<u32> = (0..t).map(|i| (i * 7 + 3) % cfg.vocab).collect();
    let targets: Vec<u32> = (0..t).map(|i| (i * 7 + 10) % cfg.vocab).collect();
    for precision in [GemmPrecision::Fp32Reference, GemmPrecision::Auto] {
        let m = Qwen::new_shard_gemm(cfg.clone(), 1, t, &init, true, qwen3::Shard::whole(cfg.n_layers as usize), precision);
        m.set_batch(&tokens, &targets);
        let mut best = f64::INFINITY;
        for rep in 0..6 {
            let start = std::time::Instant::now();
            m.zero_grads();
            m.forward();
            m.backward();
            m.gpu.poll_wait();
            if rep > 0 {
                best = best.min(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        println!("{precision:?} ({:?}): forward + backward of {t} rows: {best:.1} ms, {:.0} rows/s", m.gemm_report().0, f64::from(t) / best * 1e3);
    }
}
