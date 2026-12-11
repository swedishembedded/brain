// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for proving hand-written backward passes of new architectures against
// finite differences for its clients. If your team needs expertise in gradient checks of sparse hybrid decoders then
// you can procure our services by sending an email to info@swedishembedded.com.

//! Finite-difference checks of the Qwen4 trainer (`qwen4exp::train`), in `f64` (the trainer's own math instantiated
//! at `f64`, porting rule 8): every parameter tensor directionally (a random +-1 direction, central differences at
//! `eps = 1e-5`), and the small tensors every row shares (norm gains, decay parameters, convolution taps, the router
//! and the shared expert's gate) entry by entry, so a gradient summed over only some of its contributors cannot pass
//! (knowledge #187).
//!
//! The model is `qwen4exp::train::synthetic`: a PLE layer on a Gated DeltaNet layer, a QSA layer whose indexer
//! selects, another GDN layer, the MoE and its shared expert on every layer, the gated residual streams, the head.
//! The batch is two sequences (one with an end-of-sequence token inside, which cuts the N-gram look-backs, one with a
//! masked prompt), and the routing and selection of the base point are replayed, so the loss is a smooth function of
//! the parameters (`model::routing`'s replay rule: the selection is kept, the router's weights are differentiated).
//! Every parameter is checked, including the ones a fine-tune keeps frozen (the indexer has no gradient by
//! construction and is checked to have none).

use std::collections::BTreeSet;

use data::rng::Rng;
use model::saved::SavedPolicy;
use qwen4exp::config::Qwen4Config;
use qwen4exp::train::{synthetic, Example, Net, Params, Routes};

use crate::{Check, Report};

/// The fixture: the synthetic model at `f64`, its table, a batch and the base point's routes.
pub struct Fixture {
    pub cfg: Qwen4Config,
    pub params: Params<f64>,
    table: synthetic::Table,
    pub batch: Vec<Example>,
    routes: Vec<Routes>,
}

impl Fixture {
    pub fn new(seed: u64) -> Fixture {
        let cfg = synthetic::config();
        let params = synthetic::params(&cfg, seed).cast::<f64>();
        let table = synthetic::Table::of(&cfg);
        let eos = cfg.text.eos_token_id as u32;
        let mut rng = Rng::new(seed ^ 0x5157_454E_3445_5850);
        let mut tokens = |n: usize| -> Vec<u32> { (0..n).map(|_| (rng.next_u64() % (cfg.text.vocab_size as u64 - 1)) as u32).collect() };
        let mut first = tokens(12);
        first[5] = eos;
        let second = tokens(9);
        let mask = (0..second.len() - 1).map(|t| if t < 3 { 0.0 } else { 1.0 }).collect();
        let batch = vec![Example::new(first), Example { tokens: second, weights: Some(mask) }];
        let mut f = Fixture { cfg, params, table, batch, routes: Vec::new() };
        f.routes = f.net(&f.params).step(&f.batch, &BTreeSet::new(), None, SavedPolicy::Keep).unwrap_or_else(|e| panic!("{e}")).routes;
        f
    }

    fn net<'a>(&'a self, params: &'a Params<f64>) -> Net<'a, f64> {
        Net::new(&self.cfg.text, params, None, &self.table)
    }

    /// The loss at `params` with the base point's routes.
    pub fn loss(&self, params: &Params<f64>) -> f64 {
        self.net(params).loss(&self.batch, Some(&self.routes)).unwrap_or_else(|e| panic!("{e}"))
    }

    /// The analytic gradient of every parameter, under `saved`.
    pub fn grads(&self, saved: SavedPolicy) -> Params<f64> {
        let all: BTreeSet<String> = self.params.names().map(str::to_string).collect();
        self.net(&self.params).step(&self.batch, &all, Some(&self.routes), saved).unwrap_or_else(|e| panic!("{e}")).grads
    }

    fn shifted(&self, name: &str, dir: &[f64], eps: f64) -> f64 {
        let mut p = self.params.clone();
        p.get_mut(name).unwrap().iter_mut().zip(dir).for_each(|(w, d)| *w += eps * d);
        self.loss(&p)
    }

    fn check(&self, name: &str, analytic: f64, dir: &[f64], eps: f64) -> Check {
        let numeric = (self.shifted(name, dir, eps) - self.shifted(name, dir, -eps)) / (2.0 * eps);
        let abs_err = (analytic - numeric).abs();
        let rel_err = abs_err / analytic.abs().max(numeric.abs()).max(1e-3);
        Check { param: name.to_string(), analytic: analytic as f32, numeric: numeric as f32, abs_err: abs_err as f32, rel_err: rel_err as f32 }
    }
}

const EPS: f64 = 1e-5;

/// Every parameter of the synthetic model, directionally.
pub fn check_qwen4exp(seed: u64) -> Report {
    let f = Fixture::new(seed);
    let grads = f.grads(SavedPolicy::Keep);
    let mut rng = Rng::new(seed ^ 0xD1EC_7104);
    let mut checks = Vec::new();
    for (name, g) in grads.iter() {
        let dir: Vec<f64> = (0..g.len()).map(|_| if rng.next_f64() < 0.5 { -1.0 } else { 1.0 }).collect();
        let analytic = g.iter().zip(&dir).map(|(a, b)| a * b).sum();
        checks.push(f.check(name, analytic, &dir, EPS));
    }
    Report { checks }
}

/// Whether `name` is one of the small tensors shared by every row that [`check_qwen4exp_shared`] checks per entry.
pub fn is_shared(name: &str) -> bool {
    ["norm.weight", "A_log", "dt_bias", "conv1d.weight", "router.weight", "shared_expert_gate.weight", "hc_norm.weight", "q_norm.weight", "k_norm.weight"].iter().any(|s| name.ends_with(s))
}

/// The shared small tensors of the synthetic model, entry by entry (every 3rd entry of a tensor over 64 values).
pub fn check_qwen4exp_shared(seed: u64) -> Report {
    let f = Fixture::new(seed);
    let grads = f.grads(SavedPolicy::Keep);
    let mut checks = Vec::new();
    for (name, g) in grads.iter().filter(|(n, _)| is_shared(n)) {
        let stride = if g.len() > 64 { 3 } else { 1 };
        for i in (0..g.len()).step_by(stride) {
            let mut dir = vec![0.0; g.len()];
            dir[i] = 1.0;
            let mut c = f.check(name, g[i], &dir, EPS);
            c.param = format!("{name}[{i}]");
            checks.push(c);
        }
    }
    Report { checks }
}
