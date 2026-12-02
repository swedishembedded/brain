// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Spec of Qwen3.5-MoE's edit seams (`model::editing::EditSeams`) on a model with both Gated-DeltaNet and
//! full-attention layers: a capture reads each layer's own linear inputs, the shared expert's down projection's input
//! carries its sigmoid gate, and a residual override is a replacement of exactly the named rows whose read-back
//! gradient is the loss gradient of those rows.

use gpu_core::Gpu;
use model::editing::Tap;
use model::Model;
use qwen35moe::config::Qwen35Config;
use qwen35moe::model::{pipelines, Qwen35};

const ROWS: usize = 2;
const POSITIONS: [(u32, u32); 2] = [(0, 2), (1, 4)];

fn cfg() -> Qwen35Config {
    Qwen35Config::tiny()
}

fn t() -> usize {
    cfg().block_size as usize
}

fn build() -> Qwen35 {
    let cfg = cfg();
    let init = qwen35moe::init::init_weights(&cfg, 7);
    Qwen35::new_train_on(Gpu::new_cpu(pipelines()), cfg, ROWS as u32, t() as u32, &init)
}

fn tokens() -> Vec<u32> {
    (0..(ROWS * t()) as u32).map(|i| (i * 5 + 1) % cfg().vocab).collect()
}

fn targets() -> Vec<u32> {
    let tok = tokens();
    (0..ROWS * t()).map(|i| tok[(i + 1) % (ROWS * t())]).collect()
}

fn linear(x: &[f32], w: &[f32], out: usize) -> Vec<f32> {
    let inn = x.len();
    (0..out).map(|o| (0..inn).map(|i| x[i] * w[o * inn + i]).sum()).collect()
}

/// The shared expert's down projection's input a capture reads is `sigmoid(gate_logit(x)) * silu(gate x) * up x`,
/// recomputed here on the host from the norm output read at the same layer, for linear- and full-attention layers
/// alike: it is what multiplies the weight in the residual write. Every adapter site yields rows of its input width.
#[brain_testutil::test]
fn a_capture_reads_each_layers_own_inputs_with_the_shared_gate_folded_in() {
    let m = build();
    let c = cfg();
    let (d, sff) = (c.d_model as usize, c.shared_expert_intermediate_size as usize);
    m.set_batch(&tokens(), &targets());
    let seams = m.edit_seams().expect("qwen35moe offers edit seams");
    assert_eq!(seams.mlp_output_leaf(), "shared_down");
    let layers = [0usize, c.n_layers as usize - 1];
    assert_ne!(c.layer_types()[layers[0]], c.layer_types()[layers[1]], "one linear-attention and one full-attention layer");
    let names: Vec<[String; 2]> = layers.iter().map(|l| [format!("blocks.{l}.mlp.shared_expert.gate.weight"), format!("blocks.{l}.mlp.shared_expert.down.weight")]).collect();
    let taps: Vec<Tap> = names.iter().flatten().map(|n| Tap::LinearInput(n)).collect();
    let got = seams.capture(&taps, &POSITIONS).expect("a capture");
    for (&l, pair) in layers.iter().zip(got.chunks(2)) {
        let (xn2, key) = (&pair[0], &pair[1]);
        assert_eq!((xn2.len(), key.len()), (2 * d, 2 * sff));
        let w = |s: &str| m.read_weight(&format!("blocks.{l}.mlp.{s}.weight"));
        let (wg, wu, wgate) = (w("shared_expert.gate"), w("shared_expert.up"), w("shared_expert_gate"));
        for p in 0..2 {
            let x = &xn2[p * d..(p + 1) * d];
            let scalar = 1.0 / (1.0 + (-linear(x, &wgate, 1)[0]).exp());
            let want: Vec<f32> = linear(x, &wg, sff).iter().zip(linear(x, &wu, sff)).map(|(&g, u)| scalar * model::hostmath::silu(g) * u).collect();
            for (a, b) in key[p * sff..(p + 1) * sff].iter().zip(&want) {
                assert!((a - b).abs() < 1e-4 * (1.0 + b.abs()), "layer {l} position {p}: {a} vs {b}");
            }
        }
    }
    assert_ne!(got[1], got[3], "the two layers' keys are read from their own layers");

    let sites = m.adapter_sites();
    let taps: Vec<Tap> = sites.iter().map(|s| Tap::LinearInput(&s.name)).collect();
    let got = seams.capture(&taps, &POSITIONS).expect("every adapter site's input");
    for (site, rows) in sites.iter().zip(&got) {
        assert_eq!(rows.len(), 2 * site.spec.inn, "{}", site.name);
        assert!(rows.iter().all(|v| v.is_finite()) && rows.iter().any(|v| *v != 0.0), "{}", site.name);
    }
}

/// Overriding rows with their own values leaves the loss unchanged, and the gradient read back matches a central
/// difference of the loss along a random direction; weights are withdrawn while it is set and restored in order after.
#[brain_testutil::test]
fn the_override_gradient_is_the_loss_gradient_of_the_rows() {
    let mut m = build();
    let trainable = m.param_names();
    let (tokens, targets) = (tokens(), targets());
    for boundary in [1, cfg().n_layers as usize] {
        m.set_batch(&tokens, &targets);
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
        // A step a hundredth of the rows' own norm: small against the scale the loss bends on (the rows pass an RMSNorm),
        // large against the float32 resolution of a loss this small (a thousandth leaves the difference at a few
        // units of it).
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let eps = 1e-2 * norm(&h) / norm(&dir);
        let shifted = |sign: f32| -> Vec<f32> { h.iter().zip(&dir).map(|(x, v)| x + sign * eps * v).collect() };
        let numeric = (loss_at(&shifted(1.0)) - loss_at(&shifted(-1.0))) / (2.0 * eps);
        let analytic: f32 = grad.iter().zip(&dir).map(|(g, v)| g * v).sum();
        assert!((numeric - analytic).abs() < 2e-2 * analytic.abs().max(1e-3), "boundary {boundary}: directional derivative {analytic} vs central difference {numeric}");
        assert!(m.param_names().is_empty(), "no weight is trained while the override is set");
        m.edit_seams_mut().unwrap().set_residual_override(None).unwrap();
        assert_eq!(m.param_names(), trainable, "removing the override returns every weight to the optimizer, in order");
    }
}

/// This model computes every row of its batch (it trims nothing), so the override's addressing is the whole of the
/// contract: it replaces exactly the named `(sequence, position)` rows. Rows past every supervised position change
/// no loss (causality); an earlier row does.
#[brain_testutil::test]
fn the_override_replaces_exactly_the_named_rows() {
    let mut m = build();
    let tokens = tokens();
    let t = t();
    // Only the first four positions of each sequence are supervised.
    let targets: Vec<u32> = (0..ROWS * t).map(|i| if i % t < 4 { tokens[(i + 1) % (ROWS * t)] } else { model::IGNORE }).collect();
    m.set_batch(&tokens, &targets);
    let clean = m.forward();
    let late = [(0u32, 6u32), (1, 7)];
    let early = [(0u32, 1u32), (1, 2)];
    let h_late = m.edit_seams().unwrap().capture(&[Tap::Residual(1)], &late).unwrap().remove(0);
    let h_early = m.edit_seams().unwrap().capture(&[Tap::Residual(1)], &early).unwrap().remove(0);
    m.edit_seams_mut().unwrap().set_residual_override(Some((1, 2))).unwrap();
    let seams = m.edit_seams().unwrap();
    seams.write_override(&late, &h_late).unwrap();
    assert_eq!(m.forward().to_bits(), clean.to_bits(), "rows replaced by their own values change nothing");
    let moved = |h: &[f32]| -> Vec<f32> { h.iter().map(|v| v + 1.0).collect() };
    seams.write_override(&late, &moved(&h_late)).unwrap();
    assert_eq!(m.forward().to_bits(), clean.to_bits(), "rows past every supervised position change no loss");
    seams.write_override(&early, &moved(&h_early)).unwrap();
    assert_ne!(m.forward().to_bits(), clean.to_bits(), "an early row changes the loss");
    assert!(seams.write_override(&[(0, t as u32), (1, 0)], &h_late).is_err(), "a position outside the row is refused");
}
