// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for seeing inside mixture-of-experts
// training (router collapse, idle experts, dropped tokens) for its clients. If
// your team needs expertise in diagnosing sparse model training then you can
// procure our services by sending an email to info@swedishembedded.com.

//! MoE diagnostics on a tiny qwen35moe on the CPU backend ([`model::moe_diagnostics::MoeDiagnostics`]): a router
//! that cannot tell experts apart (zero weights, so every logit is 0) has entropy `ln E` and sends every token to the
//! first `top_k` experts (the routing kernel breaks ties toward the lower index), so the others are reported inactive
//! with an exactly zero gradient; a random router's entropy is inside `(0, ln E)` and every expert's gradient is zero
//! exactly when no token reached it. Every step counts each token of every micro-step `top_k` times and drops none
//! (this family routes without a capacity limit).

use data::rng::Rng;
use model::moe_diagnostics::MoeDiagnostics;
use model::objective::Objective;
use qwen35moe::config::Qwen35Config;
use qwen35moe::model::{pipelines, Qwen35};

/// One fixed batch per micro-step.
struct Fixed {
    x: Vec<u32>,
    y: Vec<u32>,
}

impl Objective<Qwen35> for Fixed {
    fn regime(&self) -> &'static str {
        "fixed"
    }

    fn micro_step(&mut self, m: &Qwen35, _rng: &mut Rng) -> f32 {
        m.set_batch(&self.x, &self.y);
        let loss = m.forward();
        m.backward();
        loss
    }
}

#[brain_testutil::test]
fn moe_diagnostics_report_router_entropy_load_inactive_experts_and_expert_gradients() {
    let cfg = Qwen35Config::tiny();
    let (e, k, t) = (cfg.n_experts as usize, cfg.top_k as usize, 24u32);
    let x: Vec<u32> = (0..t).map(|i| (i * 5 + 1) % cfg.vocab).collect();
    let y: Vec<u32> = (0..t).map(|i| (i * 5 + 2) % cfg.vocab).collect();
    for zero_router in [true, false] {
        let mut init = qwen35moe::init::init_weights(&cfg, 3);
        if zero_router {
            init.iter_mut().filter(|(n, _)| n.ends_with("mlp.router.weight")).for_each(|(_, w)| w.fill(0.0));
        }
        let mut m = Qwen35::new_train_on(gpu_core::testgpu::dev(pipelines()), cfg.clone(), 1, t, &init);
        let mut run = MoeDiagnostics::new(Fixed { x: x.clone(), y: y.clone() });
        run.prepare(&mut m).unwrap();
        m.zero_grads();
        run.micro_steps(&m, &mut Rng::new(1), 2);
        let d = run.last().unwrap();
        assert_eq!(d.layers.len(), cfg.n_layers as usize);
        for l in &d.layers {
            assert_eq!((l.tokens, l.load.iter().sum::<u64>(), l.dropped_tokens), (2 * t as u64, 2 * (t as usize * k) as u64, 0), "layer {}", l.layer);
            for x in 0..e {
                assert_eq!(l.grad_norm[x] == 0.0, l.load[x] == 0, "layer {} expert {x}: load {} gradient norm {}", l.layer, l.load[x], l.grad_norm[x]);
            }
            if zero_router {
                assert!((l.router_entropy - (e as f64).ln()).abs() < 1e-9, "layer {}: {}", l.layer, l.router_entropy);
                assert_eq!(l.inactive, (k..e).collect::<Vec<_>>(), "layer {}", l.layer);
                assert!(l.load[..k].iter().all(|&n| n == 2 * t as u64));
            } else {
                assert!(l.router_entropy > 0.0 && l.router_entropy < (e as f64).ln(), "layer {}: {}", l.layer, l.router_entropy);
            }
        }
        let metrics = run.metrics();
        let metric = |name: &str| metrics.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("no metric {name}")).1;
        assert_eq!(metric("moe_inactive_experts"), d.layers.iter().map(|l| l.inactive.len()).sum::<usize>() as f32);
        assert_eq!(metric("moe_dropped_tokens"), 0.0);
        assert!(metric("moe_expert_grad_norm_max") > 0.0);
    }
}
