// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for steering what the layers of a mixture-of-experts language model learn
// during pretraining for its clients. If your team needs expertise in auxiliary objectives and layer-wise supervision
// of sparse expert decoders then you can procure our services by sending an email to info@swedishembedded.com.

//! LLAL on qwen35moe (PT-B19): a layer-wise auxiliary loss on an MoE layer is the `intermediate_head` term
//! (`model::objectives`, PT-B14) on the residual stream entering that layer. On a tiny qwen35moe on the CPU backend:
//!
//! * the term trains beside the next-token loss and is reported every step (loss, weight, contribution, tokens);
//! * its gradient enters the backward at its boundary: on the first step (both builds at the same weights) every
//!   expert gradient of the layers at and above the boundary is the control's bit for bit, and the experts of the
//!   layers below receive other gradients (the MoE diagnostics' per-expert gradient norms differ);
//! * the next-token loss of the first forward is the control's (the term reads the forward, it does not change it).

use data::rng::Rng;
use model::moe_diagnostics::MoeDiagnostics;
use model::objective::Objective;
use model::objectives::ObjectiveSpec;
use model::Model;
use qwen35moe::config::Qwen35Config;
use qwen35moe::model::{pipelines, Qwen35};

const T: u32 = 24;
/// The boundary the auxiliary head reads: the stream entering layer 4 of the tiny model's 8.
const LAYER: usize = 4;

struct Fixed {
    x: Vec<u32>,
    y: Vec<u32>,
}

impl Objective<Qwen35> for Fixed {
    fn regime(&self) -> &'static str {
        "fixed"
    }

    fn micro_step(&mut self, m: &Qwen35, _rng: &mut Rng) -> f32 {
        Model::set_batch(m, model::Batch::Lm { tokens: &self.x, targets: &self.y });
        let loss = Model::forward(m);
        Model::backward(m);
        loss
    }
}

/// Per step: the next-token loss, every layer's per-expert gradient norms and the terms' reports.
type Steps = Vec<(f32, Vec<Vec<f64>>, Vec<model::objectives::TermReport>)>;

fn train(cfg: &Qwen35Config, llal: bool, steps: u32) -> Steps {
    // seed: one fixed problem the control and the LLAL run share
    let init = qwen35moe::init::init_weights(cfg, 11);
    let mut m = Qwen35::new_train_on(gpu_core::testgpu::dev(pipelines()), cfg.clone(), 1, T, &init);
    if llal {
        let spec = ObjectiveSpec::parse(&format!(r#"[{{"term": {{"intermediate_head": {{"layer": {LAYER}}}}}, "weight": 0.5}}]"#)).unwrap();
        Model::set_objectives(&mut m, &spec, None).unwrap();
    }
    let x: Vec<u32> = (0..T).map(|i| (i * 5 + 1) % cfg.vocab).collect();
    let y: Vec<u32> = (0..T).map(|i| (i * 7 + 2) % cfg.vocab).collect();
    let mut run = MoeDiagnostics::new(Fixed { x, y });
    run.prepare(&mut m).unwrap();
    let mut out = Vec::new();
    for step in 1..=steps {
        Model::begin_update(&mut m, step);
        Model::zero_grads(&m);
        // seed: the fixed objective draws nothing
        let loss = run.micro_steps(&m, &mut Rng::new(1), 1);
        let norms = run.last().unwrap().layers.iter().map(|l| l.grad_norm.clone()).collect();
        Model::adamw_step(&m, step, 3e-3, 0.0, Default::default(), Some(1.0), 1.0);
        out.push((loss, norms, Model::objective_reports(&m)));
    }
    out
}

#[brain_testutil::test]
fn llal_on_an_moe_layer_trains_reports_its_term_and_reaches_only_the_experts_below_it() {
    let cfg = Qwen35Config::tiny();
    assert!(LAYER < cfg.n_layers as usize);
    let (control, llal) = (train(&cfg, false, 3), train(&cfg, true, 3));
    assert!(control.iter().all(|(_, _, reports)| reports.is_empty()), "the control trains no term");
    for (step, (loss, _, reports)) in llal.iter().enumerate() {
        assert!(loss.is_finite());
        let [term] = reports.as_slice() else { panic!("step {step}: one term reported, got {reports:?}") };
        assert_eq!((term.name.as_str(), term.weight, term.active, term.tokens), ("intermediate_head@4", 0.5, true, u64::from(T)), "step {step}: {term:?}");
        assert!(term.loss > 0.0 && term.loss.is_finite() && (term.contribution - 0.5 * term.loss).abs() <= 1e-12 * term.loss, "step {step}: {term:?}");
    }
    let ((c_loss, c_norms, _), (l_loss, l_norms, _)) = (&control[0], &llal[0]);
    assert_eq!(c_loss.to_bits(), l_loss.to_bits(), "the term reads the forward and leaves the next-token loss alone");
    for (layer, (c, l)) in c_norms.iter().zip(l_norms).enumerate() {
        let same = c.iter().zip(l).all(|(a, b)| a.to_bits() == b.to_bits());
        if layer >= LAYER {
            assert!(same, "layer {layer} is above the term's boundary: its expert gradients are the control's ({c:?} vs {l:?})");
        } else {
            assert!(!same, "layer {layer} is below the term's boundary: its expert gradients carry the term ({c:?} vs {l:?})");
        }
    }
    assert_ne!(control[2].0.to_bits(), llal[2].0.to_bits(), "the term changes what is trained");
}

/// A term the family does not run (a head term) and a teacher are refused by name.
#[brain_testutil::test]
fn terms_the_family_cannot_run_are_refused_by_name() {
    let cfg = Qwen35Config::tiny();
    // seed: any fixed weights; only the refusal is read
    let init = qwen35moe::init::init_weights(&cfg, 2);
    let mut m = Qwen35::new_train_on(gpu_core::testgpu::dev(pipelines()), cfg, 1, T, &init);
    let z = ObjectiveSpec::parse(r#"[{"term": "z_loss", "weight": 0.1}]"#).unwrap();
    let e = Model::set_objectives(&mut m, &z, None).unwrap_err();
    assert!(e.contains("qwen35moe") && e.contains("z_loss"), "{e}");
}
