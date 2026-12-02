// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: LoRA training of DeepSeek V4.1 (`deepseek41::train`) on the tiny configuration of the reference goldens
//! (`tools/goldens/deepseek41_dump_reference.py`), every mechanism of the text backbone in the path (hyper-connections,
//! Engram, the window, the compressor at ratios 1 and 2, the indexer and candidates, cross-layer KV and list sharing,
//! the sparse attention with its sink, the grouped output projection, the sqrt-softplus router, MXFP4 routed experts
//! and the shared expert):
//!
//! - the training forward (grouped routed experts, adapters at zero) gives the reference's next-token loss on the
//!   prompt: the cross-entropy of the head over the reference's own final norm (`prefill/norm.out`);
//! - every adapter tensor's gradient matches central finite differences of the loss (`gradcheck::directional_check`,
//!   and per element on tensors of the first layer, a ratio-2 KV source and the last layer) with the discrete choices
//!   (each row's experts, the indexer's lists) held at the point's (`Trainer::freeze_choices`), the products exact in f32
//!   (`TrainOptions::exact`: decoded experts on the reference GEMMs, no vendor library);
//! - a few AdamW steps on one sequence (its choices held) lower its loss, and the stored-weight arithmetic (`TrainOptions::stored`: MXFP4
//!   expert banks on the tuned grouped GEMMs, the frozen dense weights' input gradients through the op façade's tiled
//!   decode) gives the exact arithmetic's loss and gradients within its bf16 resolution;
//! - the served arithmetic (`Numerics::Quant`: the activation fake-quants, the frozen products on the op façade) trains
//!   with straight-through gradients that follow the activation-f32 ones at the same held choices.

use deepseek41::forward::{Model, Numerics};
use deepseek41::train::{lora_cfg, kernels, TrainOptions, Trainer};
use deepseek41::weights::Weights;
use gradcheck::{directional_check, elementwise_check, CheckModel};

use crate::forward::{tiny_config, DUMPER};

/// The tiny model (all nine layers, fp32 activations), the scenario's prompt and the whole teacher-forced sequence,
/// and the reference's taps; `None` (skipped visibly) without the goldens.
type Tiny = (gpu_core::Gpu, std::path::PathBuf, Vec<u32>, Vec<u32>, std::collections::HashMap<String, checkpoint::safetensors::StTensor>);

fn tiny() -> Option<Tiny> {
    let dir = brain_testutil::testdata_path("golden/deepseek41");
    let src = brain_testutil::golden::Source::open(&dir, DUMPER)?;
    if !src.require(&[("dim", 64), ("n_layers", 9)]) {
        return None;
    }
    let taps = brain_testutil::parity::load(&dir.join("fp32/text.safetensors"));
    let ids = |key: &str| -> Vec<u32> { taps[key].data.iter().map(|&v| v as u32).collect() };
    let prompt = ids("prefill/tokens");
    let mut all = prompt.clone();
    all.extend((0..).map(|k| format!("decode.{k}/tokens")).take_while(|k| taps.contains_key(k)).flat_map(|k| ids(&k)));
    let g = gpu_core::testgpu::dev(kernels());
    // the products exact in f32: no vendor library (TF32) behind the op façade
    g.set_declines_library(true);
    Some((g, dir.join("tiny/hf-encoded"), prompt, all, taps))
}

fn model<'g>(g: &'g gpu_core::Gpu, enc: &std::path::Path) -> Model<'g> {
    let cfg = tiny_config(enc);
    let vocab = data::engram_vocab::compressed_vocab(&std::fs::read_to_string(enc.join("tokenizer.json")).expect("tokenizer.json")).expect("compressed vocabulary");
    Model::new(g, cfg.clone(), Weights::load(enc, &cfg).unwrap_or_else(|e| panic!("{e}")), vocab.map, Numerics::Fp32, cfg.n_layers as usize).unwrap_or_else(|e| panic!("{e}"))
}

/// The adapters under the checker: the loss of one fixed sequence.
struct Check<'t, 'm, 'g> {
    t: &'t Trainer<'m, 'g>,
    tokens: Vec<u32>,
}

impl CheckModel for Check<'_, '_, '_> {
    fn param_names(&self) -> Vec<String> {
        self.t.adapter_names()
    }
    fn read_weight(&self, name: &str) -> Vec<f32> {
        self.t.read_adapter(name)
    }
    fn write_weight(&self, name: &str, data: &[f32]) {
        self.t.write_adapter(name, data);
    }
    fn read_grad(&self, name: &str) -> Vec<f32> {
        self.t.read_grad(name)
    }
    fn loss(&self) -> f32 {
        self.t.loss(&self.tokens).unwrap_or_else(|e| panic!("{e}"))
    }
    fn zero_grads(&self) {
        self.t.zero_grads();
    }
    fn backward(&self) {
        self.t.forward_backward(&self.tokens).unwrap_or_else(|e| panic!("{e}"));
    }
}

/// Every `B` drawn small and nonzero, so every `A` has a gradient and the adapters change the forward.
fn perturb(t: &Trainer, seed: u64) {
    let mut r = data::rng::Lcg::new(seed);
    for n in t.adapter_names() {
        if n.ends_with(".lora_b") {
            let len = t.read_adapter(&n).len();
            t.write_adapter(&n, &r.vec_scaled(len, 0.05));
        }
    }
}

/// The mean next-token cross-entropy of `rows` hidden rows (`[rows, d]`) under the head `[vocab, d]`, in f64.
fn host_loss(hidden: &[f32], head: &[f32], d: usize, next: &[u32]) -> f64 {
    let vocab = head.len() / d;
    let mut sum = 0.0;
    for (r, &want) in next.iter().enumerate() {
        let h = &hidden[r * d..(r + 1) * d];
        let logits: Vec<f64> = (0..vocab).map(|v| head[v * d..(v + 1) * d].iter().zip(h).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum()).collect();
        let mx = logits.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        let lse = mx + logits.iter().map(|v| (v - mx).exp()).sum::<f64>().ln();
        sum += lse - logits[want as usize];
    }
    sum / next.len() as f64
}

#[brain_testutil::test]
fn the_training_forward_gives_the_references_loss() {
    let Some((g, enc, prompt, _, taps)) = tiny() else { return };
    let m = model(&g, &enc);
    let t = Trainer::new(&m, lora_cfg(4, 8.0), 64, 7, TrainOptions::exact()).unwrap_or_else(|e| panic!("{e}"));
    let got = t.loss(&prompt).unwrap_or_else(|e| panic!("{e}"));
    let d = m.cfg.dim as usize;
    let head = m.w.get("head.weight").expect("head");
    let want = host_loss(&taps["prefill/norm.out"].data, head, d, &prompt[1..]);
    println!("prompt of {} tokens: training forward loss {got:.6}, reference {want:.6}", prompt.len());
    assert!((f64::from(got) - want).abs() < 1e-4 * want.max(1.0), "loss {got} vs the reference's {want}");
}

/// The finite differences at a fixed point. Their step must not reach a point where the loss is not smooth: with the
/// experts and index lists held, what is left is the Engram gate's signed square root (`engram_gate.wgsl`,
/// `sign(dot) * sqrt(max(|dot|, clamp))`), whose slope grows without bound as a token's `dot` nears zero and which
/// flips sign there. At random points the 1e-2 element step failed 2 of 8 runs, each time with a token's `dot` within
/// reach of the step (measured on the host from the forward's taps: one at 0.001 moved to +0.016 and -0.015 by the
/// step; the numeric derivative converging on the analytic one as the step shrinks, 1.35e-2 at 1e-2, 1.61e-2 at 3e-3
/// against 1.62e-2). The point is fixed at one whose Engram dots the steps leave on their side of the singularity.
#[brain_testutil::test]
fn the_adapter_gradients_match_finite_differences() {
    let Some((g, enc, _, all, _)) = tiny() else { return };
    let m = model(&g, &enc);
    // seed: a point clear of the Engram gate's singularity for every step of the check (see the doc above)
    let seed = 7262440565711189180;
    let t = Trainer::new(&m, lora_cfg(4, 8.0), 64, seed, TrainOptions::exact()).unwrap_or_else(|e| panic!("{e}"));
    perturb(&t, seed ^ 0xB);
    // the experts each row selects and the indexer's lists held at this point's choices: finite differences of a
    // smooth function (a step across a selection boundary is a jump no gradient describes)
    t.freeze_choices(Some(&all)).unwrap_or_else(|e| panic!("{e}"));
    let c = Check { t: &t, tokens: all.clone() };
    println!("sequence of {} tokens, {} adapter tensors, seed {seed}", all.len(), c.param_names().len());
    let report = directional_check(&c, 1e-3, 3, seed ^ 0x1234);
    let fails = report.failures(2e-3, 2e-2);
    for f in &report.checks {
        println!("  {:<40} analytic {:+.5e} numeric {:+.5e} rel {:.2e}", f.param, f.analytic, f.numeric, f.rel_err);
    }
    // per element on a ratio-2 KV source's window KV (its latents feed the layers after it) and the last layer's query
    for name in ["layers.0.attn.wkv.weight.lora_b", "layers.0.attn.wq_a.weight.lora_b", "layers.2.attn.wkv.weight.lora_b", "layers.8.attn.wq_a.weight.lora_a"] {
        assert!(c.param_names().iter().any(|n| n == name), "no adapter tensor {name}");
        let r = elementwise_check(&c, name, 1e-2);
        let bad: Vec<_> = r.checks.iter().filter(|x| !(x.rel_err < 3e-2 || x.abs_err < 2e-3)).collect();
        println!("  {name}: {} elements, {} off", r.checks.len(), bad.len());
        for b in bad.iter().take(8) {
            println!("    {:?}", b);
        }
        assert!(bad.is_empty(), "{name}: {} of {} elements off, first {:?}", bad.len(), r.checks.len(), bad.first());
    }
    assert!(report.dead_gradients().is_empty(), "dead gradients: {:?}", report.dead_gradients());
    assert!(fails.is_empty(), "{} of {} tensors off: {:?}", fails.len(), report.checks.len(), fails);
}

#[brain_testutil::test]
fn a_few_steps_lower_the_loss_and_the_stored_arithmetic_agrees() {
    let Some((g, enc, _, all, _)) = tiny() else { return };
    let m = model(&g, &enc);
    // seed: one fixed trajectory, so the comparison is the same each run
    let seed = 3929476604321480105;
    // both runs hold the experts and index lists of their start (the same point, the same router arithmetic): free,
    // a selection one arithmetic flips and the other does not sends the trajectories apart by more than rounding
    // (measured: 11.19 against 10.85 after eight steps at a random seed)
    let losses: Vec<f32> = {
        let t = Trainer::new(&m, lora_cfg(4, 8.0), 64, seed, TrainOptions::exact()).unwrap_or_else(|e| panic!("{e}"));
        t.freeze_choices(Some(&all)).unwrap_or_else(|e| panic!("{e}"));
        (1..=8).map(|s| t.step(&all, s, 1e-2).unwrap_or_else(|e| panic!("{e}"))).collect()
    };
    println!("exact: losses {losses:?}");
    assert!(losses[7] < 0.95 * losses[0], "eight steps lowered the loss from {} only to {}", losses[0], losses[7]);
    // the stored arithmetic from the same start: the same trajectory within bf16 resolution
    let stored: Vec<f32> = {
        let t = Trainer::new(&m, lora_cfg(4, 8.0), 64, seed, TrainOptions::stored()).unwrap_or_else(|e| panic!("{e}"));
        t.freeze_choices(Some(&all)).unwrap_or_else(|e| panic!("{e}"));
        (1..=8).map(|s| t.step(&all, s, 1e-2).unwrap_or_else(|e| panic!("{e}"))).collect()
    };
    println!("stored: losses {stored:?}");
    for (a, b) in losses.iter().zip(&stored) {
        assert!((a - b).abs() < 2e-2 * a.abs().max(1.0), "stored arithmetic loss {b} vs exact {a}");
    }
}

/// The cosine of two vectors, in f64.
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let n = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (n(a) * n(b)).max(1e-30)
}

#[brain_testutil::test]
fn the_served_arithmetic_trains_with_straight_through_gradients() {
    let Some((g, enc, _, mut all, _)) = tiny() else { return };
    // an even length: the op façade binds the low-rank output projection's per-group rows as slices, whose offsets
    // (group x rows x rank words) a portable backend takes only on 256-byte boundaries
    all.truncate(all.len() & !1);
    let m = model(&g, &enc);
    // seed: one fixed point, so the cosines are the same each run
    let seed = 2091201725084029550;
    let t = Trainer::new(&m, lora_cfg(4, 8.0), 64, seed, TrainOptions::stored()).unwrap_or_else(|e| panic!("{e}"));
    perturb(&t, seed ^ 0xB);
    // the discrete choices of the activation-f32 forward held for both: the arithmetic alone differs
    t.freeze_choices(Some(&all)).unwrap_or_else(|e| panic!("{e}"));
    let grads = || -> (f32, Vec<Vec<f32>>) {
        t.zero_grads();
        let loss = t.forward_backward(&all).unwrap_or_else(|e| panic!("{e}"));
        (loss, t.adapter_names().iter().map(|n| t.read_grad(n)).collect())
    };
    let (l32, g32) = grads();
    m.set_numerics(Numerics::Quant);
    let (lq, gq) = grads();
    let (flat32, flatq): (Vec<f32>, Vec<f32>) = (g32.concat(), gq.concat());
    let whole = cosine(&flat32, &flatq);
    let worst = g32.iter().zip(&gq).map(|(a, b)| cosine(a, b)).fold(f64::INFINITY, f64::min);
    println!("seed {seed}: loss fp32 {l32:.6}, quant {lq:.6}; gradient cosine {whole:.5} over every adapter, worst tensor {worst:.5}");
    assert!((lq - l32).abs() < 3e-2 * l32.abs().max(1.0), "the served arithmetic's loss {lq} vs the activation-f32 one's {l32}");
    // at this width (dim 64) the e4m3 quantisation of every product's input moves each gradient by a large fraction:
    // measured 0.86-0.92 over every adapter, 0.72-0.78 the worst tensor over five points (0.919 and 0.759 at this one)
    assert!(whole > 0.8 && worst > 0.6, "straight-through gradients off the activation-f32 ones: cosine {whole}, worst tensor {worst}");
    // and it trains: a few steps lower the loss with the choices free
    t.freeze_choices(None).unwrap_or_else(|e| panic!("{e}"));
    let losses: Vec<f32> = (1..=8).map(|s| t.step(&all, s, 1e-2).unwrap_or_else(|e| panic!("{e}"))).collect();
    println!("quant: losses {losses:?}");
    assert!(losses[7] < 0.95 * losses[0], "eight steps lowered the loss from {} only to {}", losses[0], losses[7]);
}

