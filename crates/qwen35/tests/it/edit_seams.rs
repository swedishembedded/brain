// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Spec of Qwen3.5's edit seams (`model::editing::EditSeams`) on a model with both
//! Gated-DeltaNet and full-attention layers: a capture reads each layer's own
//! linear inputs, and a residual override is a replacement of exactly the named
//! rows whose read-back gradient is the loss gradient of those rows.

use gpu_core::Gpu;
use model::editing::Tap;
use model::Model;
use qwen35::config::Qwen35Config;
use qwen35::model::{pipelines, Qwen35};

const T: usize = 24;
const TOKENS: [u32; 2 * T] = {
    let mut v = [0u32; 2 * T];
    let mut i = 0;
    while i < 2 * T {
        v[i] = (i as u32 * 5 + 1) % 29;
        i += 1;
    }
    v
};
const POSITIONS: [(u32, u32); 2] = [(0, 2), (1, 4)];

fn targets() -> Vec<u32> {
    (0..2 * T).map(|i| TOKENS[(i + 1) % (2 * T)]).collect()
}

fn build(t: usize) -> Qwen35 {
    let cfg = Qwen35Config { block_size: t as u32, max_position_embeddings: t as u32, ..Qwen35Config::tiny() };
    let init = qwen35::init::init_weights(&cfg, 7);
    Qwen35::new_train_on(Gpu::new_cpu(pipelines()), cfg, 2, t as u32, &init)
}

fn linear(x: &[f32], w: &[f32], out: usize) -> Vec<f32> {
    let inn = x.len();
    (0..out).map(|o| (0..inn).map(|i| x[i] * w[o * inn + i]).sum()).collect()
}

/// The MLP hidden state a capture reads at a layer is `silu(gate x) * up x` of
/// the norm output it reads at the same layer, for a Gated-DeltaNet layer and a
/// full-attention layer alike; and every linear the model lists as an adapter
/// site yields rows of its own input width.
#[brain_testutil::test]
fn a_capture_reads_each_layers_own_inputs() {
    let m = build(T);
    let cfg = m.cfg.clone();
    let (d, ff) = (cfg.d_model as usize, cfg.intermediate_size as usize);
    m.set_batch(&TOKENS, &targets());
    let seams = m.edit_seams().expect("qwen35 offers edit seams");
    let layers = [0usize, cfg.n_layers as usize - 1];
    assert_ne!(cfg.layer_types()[layers[0]], cfg.layer_types()[layers[1]], "one linear-attention and one full-attention layer");
    let names: Vec<(String, String)> = layers.iter().map(|l| (format!("blocks.{l}.mlp.gate.weight"), format!("blocks.{l}.mlp.down.weight"))).collect();
    let taps: Vec<Tap> = names.iter().flat_map(|(gate, down)| [Tap::LinearInput(gate), Tap::LinearInput(down)]).collect();
    let got = seams.capture(&taps, &POSITIONS).expect("a capture");
    for (&l, pair) in layers.iter().zip(got.chunks(2)) {
        let (xn2, h) = (&pair[0], &pair[1]);
        assert_eq!((xn2.len(), h.len()), (2 * d, 2 * ff));
        let (wg, wu) = (m.read_weight(&format!("blocks.{l}.mlp.gate.weight")), m.read_weight(&format!("blocks.{l}.mlp.up.weight")));
        for p in 0..2 {
            let x = &xn2[p * d..(p + 1) * d];
            let want: Vec<f32> = linear(x, &wg, ff).iter().zip(linear(x, &wu, ff)).map(|(&g, u)| model::hostmath::silu(g) * u).collect();
            for (a, b) in h[p * ff..(p + 1) * ff].iter().zip(&want) {
                assert!((a - b).abs() < 1e-4 * (1.0 + b.abs()), "layer {l} position {p}: {a} vs {b}");
            }
        }
    }
    assert_ne!(got[1], got[3], "the two layers' hidden states are read from their own layers");

    let sites = m.adapter_sites();
    let names: Vec<&str> = sites.iter().map(|s| s.name.as_str()).collect();
    let taps: Vec<Tap> = names.iter().map(|n| Tap::LinearInput(n)).collect();
    let got = seams.capture(&taps, &POSITIONS).expect("every adapter site's input");
    for (site, rows) in sites.iter().zip(&got) {
        assert_eq!(rows.len(), 2 * site.spec.inn, "{}", site.name);
        assert!(rows.iter().all(|v| v.is_finite()) && rows.iter().any(|v| *v != 0.0), "{}", site.name);
    }
}

/// Overriding rows with their own values leaves the loss unchanged, and the
/// gradient read back matches a central difference of the loss along a
/// random direction; weights are withdrawn while it is set and restored in order after.
#[brain_testutil::test]
fn the_override_gradient_is_the_loss_gradient_of_the_rows() {
    let mut m = build(T);
    let trainable = m.param_names();
    let targets = targets();
    for boundary in [1, m.cfg.n_layers as usize] {
        m.set_batch(&TOKENS, &targets);
        let clean = m.forward();
        let h = m.edit_seams().unwrap().capture(&[Tap::Residual(boundary)], &POSITIONS).unwrap().remove(0);
        m.edit_seams_mut().unwrap().set_residual_override(Some((boundary, 2))).expect("an override");
        let seams = m.edit_seams().unwrap();
        let loss_at = |values: &[f32]| {
            seams.write_override(&POSITIONS, values).unwrap();
            m.forward()
        };
        assert_eq!(loss_at(&h).to_bits(), clean.to_bits(), "rows replaced by their own values change nothing");
        m.zero_grads();
        loss_at(&h);
        m.backward();
        let grad = seams.override_grad().unwrap();
        assert!(grad.iter().any(|g| *g != 0.0), "the overridden rows carry a gradient at boundary {boundary}");
        let dir = model::hostmath::randn(h.len(), 3);
        // A step a thousandth of the rows' own norm: the rows pass an RMSNorm, so the loss is far from linear on a scale
        // comparable to their size.
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let eps = 1e-3 * norm(&h) / norm(&dir);
        let shifted = |sign: f32| -> Vec<f32> { h.iter().zip(&dir).map(|(x, v)| x + sign * eps * v).collect() };
        let numeric = (loss_at(&shifted(1.0)) - loss_at(&shifted(-1.0))) / (2.0 * eps);
        let analytic: f32 = grad.iter().zip(&dir).map(|(g, v)| g * v).sum();
        assert!((numeric - analytic).abs() < 2e-2 * analytic.abs().max(1e-3), "boundary {boundary}: directional derivative {analytic} vs central difference {numeric}");
        assert!(m.param_names().is_empty(), "no weight is trained while the override is set");
        m.edit_seams_mut().unwrap().set_residual_override(None).unwrap();
        assert_eq!(m.param_names(), trainable, "removing the override returns every weight to the optimizer, in order");
    }
}

/// In a batch the build trims (its rows carry no target past their first
/// positions), the override still replaces exactly the named rows: their own
/// values change nothing, other values change the loss.
#[brain_testutil::test]
fn the_override_holds_in_a_trimmed_batch() {
    // A block longer than the trim quantum (64 tokens), so a batch whose targets stop early is computed short.
    const LONG: usize = 192;
    let mut m = build(LONG);
    let vocab = m.cfg.vocab;
    let tokens: Vec<u32> = (0..2 * LONG as u32).map(|i| (i * 5 + 1) % vocab).collect();
    let targets: Vec<u32> = (0..2 * LONG).map(|i| if i % LONG < 8 { tokens[(i + 1) % (2 * LONG)] } else { model::train::IGNORE }).collect();
    let positions = [(0u32, 1u32), (1, 2)];
    m.set_batch(&tokens, &targets);
    let clean = m.forward();
    assert!((m.run_len() as usize) < LONG, "the batch must be trimmed for the test to cover it");
    let h = m.edit_seams().unwrap().capture(&[Tap::Residual(1)], &positions).unwrap().remove(0);
    m.edit_seams_mut().unwrap().set_residual_override(Some((1, 2))).unwrap();
    m.set_batch(&tokens, &targets);
    assert!((m.run_len() as usize) < LONG, "an override keeps the batch trimmed");
    let seams = m.edit_seams().unwrap();
    seams.write_override(&positions, &h).unwrap();
    assert_eq!(m.forward().to_bits(), clean.to_bits(), "rows replaced by their own values change nothing");
    let moved: Vec<f32> = h.iter().map(|v| v + 1.0).collect();
    seams.write_override(&positions, &moved).unwrap();
    assert_ne!(m.forward().to_bits(), clean.to_bits(), "other values change the loss");
}
