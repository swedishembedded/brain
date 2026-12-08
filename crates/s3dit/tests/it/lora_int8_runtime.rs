// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! An adapter on the INT8 Z-Image DiT must arrive in full.
//!
//! Swedish Embedded AB implements low-rank adapter serving on quantized
//! diffusion transformers for its clients. If your team needs expertise in
//! INT8 inference or LoRA deployment then you can procure our services by
//! sending an email to info@swedishembedded.com.
//!
//! Folding an adapter into the weights and quantizing the result (`W' = W +
//! s·B·A`, then int8) is exact at fp32 and destructive at int8: a trained delta
//! is a fraction of one of the 256 levels, so most adapted weights round
//! straight back to the base code. The int8 build therefore keeps the
//! checkpoint's own quantization and evaluates `y = W·x + s·B·(A·x)` beside the
//! matmul. This compares, on a tiny random DiT, how each int8 deployment's
//! RESPONSE to the adapter (adapted forward minus base forward) tracks the
//! fp32 engine's response to the folded adapter, whose fold is exact.

use s3dit::finetune::{load_adapter_folded, runtime_lora, save_adapter, train_cfg};
use s3dit::lora::{LoraAdapter, HostLoraCfg};
use s3dit::{Tensors, ZImageConfig, ZImageDit, ZImageDitI8};

const LATENT: (u32, u32, u32) = (1, 8, 8);
const CAP_LEN: u32 = 4;
const RANK: usize = 4;

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
    }
}

/// `dim = 96` gives `hidden = 256`: every linear's input width divides the
/// int8 quantization group (32).
fn tiny_cfg() -> ZImageConfig {
    ZImageConfig {
        dim: 96,
        n_layers: 2,
        n_refiner_layers: 1,
        n_heads: 2,
        cap_feat_dim: 16,
        in_channels: 4,
        patch_size: 2,
        f_patch_size: 1,
        axes_dims: vec![16, 16, 16],
        axes_lens: vec![64, 32, 32],
        rope_theta: 256.0,
        t_scale: 1000.0,
        norm_eps: 1e-5,
        attention: s3dit::block::AttentionMode::Auto,
    }
}

/// Every tensor the DiT reads, in the checkpoint layout: linears small and
/// random, norm gains near one.
fn tiny_tensors(cfg: &ZImageConfig, seed: u64) -> Tensors {
    let mut r = rng(seed);
    let mut t = Tensors::new();
    let mut put = |name: String, n: usize, base: f32, scale: f32| {
        t.insert(name, (vec![n], (0..n).map(|_| base + r() * scale).collect()));
    };
    let dim = cfg.dim as usize;
    let cdim = dim.min(256);
    let patch_dim = (cfg.f_patch_size * cfg.patch_size * cfg.patch_size * cfg.in_channels) as usize;
    let (xk, fk) = (format!("all_x_embedder.{}-{}", cfg.patch_size, cfg.f_patch_size), format!("all_final_layer.{}-{}", cfg.patch_size, cfg.f_patch_size));
    put(format!("{xk}.weight"), dim * patch_dim, 0.0, 0.1);
    put(format!("{xk}.bias"), dim, 0.0, 0.02);
    put("cap_embedder.0.weight".into(), cfg.cap_feat_dim as usize, 1.0, 0.05);
    put("cap_embedder.1.weight".into(), dim * cfg.cap_feat_dim as usize, 0.0, 0.1);
    put("cap_embedder.1.bias".into(), dim, 0.0, 0.02);
    put("t_embedder.mlp.0.weight".into(), 1024 * 256, 0.0, 0.05);
    put("t_embedder.mlp.0.bias".into(), 1024, 0.0, 0.02);
    put("t_embedder.mlp.2.weight".into(), cdim * 1024, 0.0, 0.05);
    put("t_embedder.mlp.2.bias".into(), cdim, 0.0, 0.02);
    put(format!("{fk}.adaLN_modulation.1.weight"), dim * cdim, 0.0, 0.05);
    put(format!("{fk}.adaLN_modulation.1.bias"), dim, 0.0, 0.02);
    put(format!("{fk}.linear.weight"), patch_dim * dim, 0.0, 0.05);
    put(format!("{fk}.linear.bias"), patch_dim, 0.0, 0.02);

    let bd = s3dit::BlockDims::new(cfg.dim, cfg.n_heads);
    let (d, hidden, head_dim) = (bd.dim as usize, bd.hidden as usize, bd.head_dim as usize);
    let blocks = (0..cfg.n_refiner_layers).map(|l| (format!("noise_refiner.{l}"), true)).chain((0..cfg.n_refiner_layers).map(|l| (format!("context_refiner.{l}"), false))).chain((0..cfg.n_layers).map(|l| (format!("layers.{l}"), true)));
    for (p, modulation) in blocks {
        for leaf in ["to_q", "to_k", "to_v", "to_out.0"] {
            put(format!("{p}.attention.{leaf}.weight"), d * d, 0.0, 0.1);
        }
        put(format!("{p}.attention.norm_q.weight"), head_dim, 1.0, 0.05);
        put(format!("{p}.attention.norm_k.weight"), head_dim, 1.0, 0.05);
        put(format!("{p}.feed_forward.w1.weight"), hidden * d, 0.0, 0.1);
        put(format!("{p}.feed_forward.w2.weight"), d * hidden, 0.0, 0.1);
        put(format!("{p}.feed_forward.w3.weight"), hidden * d, 0.0, 0.1);
        for norm in ["attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"] {
            put(format!("{p}.{norm}.weight"), d, 1.0, 0.05);
        }
        if modulation {
            put(format!("{p}.adaLN_modulation.0.weight"), 4 * d * cdim, 0.0, 0.05);
            put(format!("{p}.adaLN_modulation.0.bias"), 4 * d, 0.0, 0.02);
        }
    }
    t
}

fn rms(v: &[f32]) -> f64 {
    (v.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

/// A saved adapter whose folded delta has an RMS of `frac` times the RMS of
/// the base weights. The delta's size relative to the int8 grid is the
/// operating point that matters, so it is set rather than left to a random
/// draw. A fresh adapter is `B = 0`, hence `B` is filled directly.
fn saved_adapter(cfg: &ZImageConfig, base: &Tensors, frac: f64, path: &std::path::Path) {
    let tcfg = train_cfg(cfg, LATENT.1, LATENT.2, CAP_LEN);
    let ad = LoraAdapter::new(&tcfg, HostLoraCfg::new(RANK, 0)); // seed: a fixed adapter init keeps the numeric checks reproducible
    let mut tensors = ad.to_tensors();
    let mut r = rng(0x5EED);
    for (_, _, data) in tensors.iter_mut().filter(|(n, _, _)| n.ends_with(".lora_b")) {
        data.iter_mut().for_each(|v| *v = r());
    }
    let write = |tensors: &[(String, Vec<usize>, Vec<f32>)]| save_adapter(path.to_str().unwrap(), tensors, ad.rank(), ad.alpha()).expect("save");
    write(&tensors);
    let probe = "layers.0.attention.to_q.weight";
    let mut folded = base.clone();
    load_adapter_folded(path.to_str().unwrap(), &tcfg, &mut folded).expect("fold onto the tiny model");
    let delta: Vec<f32> = folded[probe].1.iter().zip(&base[probe].1).map(|(a, b)| a - b).collect();
    let k = (rms(&base[probe].1) * frac / rms(&delta)) as f32;
    for (_, _, data) in tensors.iter_mut().filter(|(n, _, _)| n.ends_with(".lora_b")) {
        data.iter_mut().for_each(|v| *v *= k);
    }
    write(&tensors);
}

struct Inputs {
    latent: Vec<f32>,
    cap: Vec<f32>,
}

fn inputs(cfg: &ZImageConfig) -> Inputs {
    let mut r = rng(0xFEED);
    let (f, h, w) = LATENT;
    Inputs { latent: (0..cfg.in_channels * f * h * w).map(|_| r()).collect(), cap: (0..CAP_LEN * cfg.cap_feat_dim).map(|_| r()).collect() }
}

fn cosine_and_ratio(got: &[f32], want: &[f32]) -> (f64, f64) {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in got.iter().zip(want) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    (dot / (na.sqrt() * nb.sqrt()), rms(got) / rms(want))
}

/// How each int8 deployment of one adapter responds, against fp32.
struct Response {
    fold: (f64, f64),
    runtime: (f64, f64),
}

/// Build the fp32 reference, the folded-then-requantized int8 engine and the
/// runtime-adapter int8 engine over one random tiny DiT and one adapter whose
/// folded delta is `frac` of the base weight RMS; return each int8 engine's
/// `(cosine, magnitude ratio)` of its response (adapted minus base forward)
/// against the fp32 engine's.
fn respond(frac: f64) -> Response {
    let cfg = tiny_cfg();
    let base = tiny_tensors(&cfg, 0xB0B);
    let dir = std::env::temp_dir().join(format!("brain-s3dit-lora-int8-{}-{}", std::process::id(), frac));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("adapter.lora");
    saved_adapter(&cfg, &base, frac, &path);
    let ap = path.to_str().unwrap();
    let tcfg = train_cfg(&cfg, LATENT.1, LATENT.2, CAP_LEN);
    let (f, h, w) = LATENT;
    let io = inputs(&cfg);
    let t = 0.5;

    let mut folded = base.clone();
    load_adapter_folded(ap, &tcfg, &mut folded).expect("fold");
    assert_ne!(folded, base, "the fixture's adapter must move the weights");

    let device = if brain_testutil::device::device().is_gpu() { "gpu" } else { "cpu" };
    let fp32 = |ts: &Tensors| ZImageDit::build(cfg.clone(), ts.clone(), f, h, w, CAP_LEN, Some(device)).forward(&io.latent, &io.cap, t);
    let i8_folded = ZImageDitI8::build(cfg.clone(), folded.clone(), f, h, w, CAP_LEN).forward(&io.latent, &io.cap, t);
    let rt = runtime_lora(ap, &tcfg).expect("runtime adapter");
    let i8_runtime = ZImageDitI8::build_from_source(cfg.clone(), &base, f, h, w, CAP_LEN, Some(&rt)).forward(&io.latent, &io.cap, t);
    let i8_base = ZImageDitI8::build(cfg.clone(), base.clone(), f, h, w, CAP_LEN).forward(&io.latent, &io.cap, t);

    let diff = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x - y).collect() };
    let want = diff(&fp32(&folded), &fp32(&base));
    assert!(rms(&want) > 0.0, "the fp32 reference adapter must move the prediction at all");
    let response = Response { fold: cosine_and_ratio(&diff(&i8_folded, &i8_base), &want), runtime: cosine_and_ratio(&diff(&i8_runtime, &i8_base), &want) };
    eprintln!(
        "delta {frac} of weight rms, fp32 response rms {:.3e}: folded-int8 cosine {:.4} ratio {:.4}; runtime-int8 cosine {:.4} ratio {:.4}",
        rms(&want),
        response.fold.0,
        response.fold.1,
        response.runtime.0,
        response.runtime.1
    );
    std::fs::remove_dir_all(&dir).ok();
    response
}

fn assert_tracks_fp32((cos, ratio): (f64, f64), what: &str) {
    assert!(cos > 0.97, "{what}: the response points elsewhere, cosine {cos:.4}");
    assert!((0.9..1.12).contains(&ratio), "{what}: delivers {ratio:.4}x of the adapter's effect");
}

/// **The correction is wired to the right linears at the right rows**, on any
/// device: a runtime-adapted int8 forward responds to the adapter as the fp32
/// engine does. A correction never dispatched gives ratio 0, a misrouted one
/// decorrelates. The delta is 5% of the weight magnitude, above where the
/// device's own activation quantization (identical for both int8 routes) would
/// swamp it at this toy width.
#[brain_testutil::test]
fn an_int8_runtime_adapted_forward_tracks_its_fp32_reference() {
    assert_tracks_fp32(respond(0.05).runtime, "runtime int8");
}

/// **A delta below one int8 step is delivered by the runtime route and
/// discarded by a fold.** 0.3% of the weight RMS is a fraction of one int8
/// step (about 1.4% of the RMS for these weights). The host int8 products
/// quantize no activation, so the weight grid is the only loss and the two
/// routes separate cleanly; a card's activation quantization adds a noise floor
/// that swamps a delta this small on a toy network, which the test above
/// covers on a card instead.
#[brain_testutil::test]
fn an_int8_runtime_adapter_delivers_what_a_fold_discards() {
    if brain_testutil::device::device().is_gpu() {
        brain_testutil::skip_unavailable("a delta below one int8 step is only separable from a card's activation quantization noise on the host");
        return;
    }
    let r = respond(0.003);
    assert_tracks_fp32(r.runtime, "runtime int8");
    assert!(r.fold.0 < 0.97, "the fold-and-requantize route was expected to lose the adapter, yet kept cosine {:.4} (ratio {:.4})", r.fold.0, r.fold.1);
}
