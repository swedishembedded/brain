// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Spec of Ripple's edit seams (`model::editing::EditSeams`): a capture reads each layer's own linear inputs out of
//! scratch every layer shares, and a residual override is a replacement of exactly the named rows whose read-back
//! gradient is the loss gradient of those rows.

use model::editing::Tap;
use model::{Batch, Model};
use ricursive::{Ripple, TrainConfig, TrainOpts};

const ROWS: usize = 2;
const T: usize = 8;
const POSITIONS: [(u32, u32); 2] = [(0, 2), (1, 4)];

fn build() -> Ripple {
    let cfg = TrainConfig::tiny();
    let weights = cfg.tiny_weights(7);
    Ripple::build(cfg, ROWS as u32, T as u32, &weights, &TrainOpts::default(), true).expect("a training build")
}

fn tokens() -> Vec<u32> {
    (0..(ROWS * T) as u32).map(|i| (i * 5 + 1) % 32).collect()
}

fn targets() -> Vec<u32> {
    let t = tokens();
    (0..ROWS * T).map(|i| t[(i + 1) % (ROWS * T)]).collect()
}

fn linear(x: &[f32], w: &[f32], out: usize) -> Vec<f32> {
    let inn = x.len();
    (0..out).map(|o| (0..inn).map(|i| x[i] * w[o * inn + i]).sum()).collect()
}

fn set(m: &Ripple, tokens: &[u32], targets: &[u32]) {
    m.set_batch(Batch::Lm { tokens, targets });
}

/// The MLP hidden state a capture reads at a layer is `silu(clamp(gate x)) * clamp(up x)` of the norm output it reads
/// at the same layer, for sliding and global layers alike; and every linear the model lists as an adapter site
/// yields rows of its own input width.
#[brain_testutil::test]
fn a_capture_reads_each_layers_own_inputs() {
    let m = build();
    let c = m.model_config().clone();
    let (d, ff) = (c.hidden_size, c.intermediate_size);
    let limit = c.ffn_clamp_threshold.expect("the tiny model clips its feed-forward");
    set(&m, &tokens(), &targets());
    let seams = m.edit_seams().expect("ripple offers edit seams");
    let layers = [0, c.num_hidden_layers - 1];
    assert_ne!(m.layer_type(layers[0]), m.layer_type(layers[1]), "one sliding and one global layer");
    let names: Vec<(String, String)> = layers.iter().map(|l| (format!("model.layers.{l}.mlp.gate_proj.weight"), format!("model.layers.{l}.mlp.down_proj.weight"))).collect();
    let taps: Vec<Tap> = names.iter().flat_map(|(gate, down)| [Tap::LinearInput(gate), Tap::LinearInput(down)]).collect();
    let got = seams.capture(&taps, &POSITIONS).expect("a capture");
    for (&l, pair) in layers.iter().zip(got.chunks(2)) {
        let (m_in, h) = (&pair[0], &pair[1]);
        assert_eq!((m_in.len(), h.len()), (2 * d, 2 * ff));
        let (wg, wu) = (m.read_weight(&format!("model.layers.{l}.mlp.gate_proj.weight")), m.read_weight(&format!("model.layers.{l}.mlp.up_proj.weight")));
        for p in 0..2 {
            let x = &m_in[p * d..(p + 1) * d];
            let want: Vec<f32> = linear(x, &wg, ff).iter().zip(linear(x, &wu, ff)).map(|(&g, u)| model::hostmath::silu(g.min(limit)) * u.clamp(-limit, limit)).collect();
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

/// Overriding rows with their own values leaves the loss unchanged, and the gradient read back matches a central
/// difference of the loss along a random direction; weights are withdrawn while it is set and restored in order after.
#[brain_testutil::test]
fn the_override_gradient_is_the_loss_gradient_of_the_rows() {
    let mut m = build();
    let trainable = m.param_names();
    let (tokens, targets) = (tokens(), targets());
    for boundary in [1, m.model_config().num_hidden_layers] {
        set(&m, &tokens, &targets);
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

/// Ripple computes every row of its batch (it trims nothing), so the override's addressing is the whole of the
/// contract: it replaces exactly the named `(sequence, position)` rows. Rows past every supervised position change
/// no loss (causality); an earlier row does.
#[brain_testutil::test]
fn the_override_replaces_exactly_the_named_rows() {
    let mut m = build();
    let tokens = tokens();
    // Only the first four positions of each sequence are supervised.
    let targets: Vec<u32> = (0..ROWS * T).map(|i| if i % T < 4 { tokens[(i + 1) % (ROWS * T)] } else { ricursive::train::IGNORE }).collect();
    set(&m, &tokens, &targets);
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
    assert!(seams.write_override(&[(0, T as u32), (1, 0)], &h_late).is_err(), "a position outside the row is refused");
}
