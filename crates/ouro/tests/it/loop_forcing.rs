// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training looped transformers at the depth a run asks for, for its
// clients. If your team needs expertise in recurrent-depth training objectives then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: Ouro loop forcing (`Ouro::new_train_forced`, MoLT's forced passes, PT-B19).
//!
//! * A training build forced to `k` passes runs the first `k` passes of the plan: every pass's hidden state, gate and
//!   logits are the unforced build's first `k`, bit for bit (the same weights through the same kernels).
//! * Its objective is the released one over `k` passes: each pass's cross-entropy weighted by its exit probability,
//!   `p_t = lambda_t prod_{j<t}(1 - lambda_j)` with the `k`-th pass taking the remaining mass, averaged over the
//!   supervised rows. The golden is that sum computed in f64 on the host from the UNFORCED build's pass logits and
//!   gates (log-sum-exp per row), so it shares no reduction with the forced build's.
//! * Its per-pass buffers are sized for `k` (the exit distribution has `k` entries).
//! * Forcing outside `1..=total_ut_steps` is refused by name.

use model::Model;
use ouro::model::{Ouro, IGNORE};
use ouro::OuroConfig;

const B: u32 = 2;
const T: u32 = 4;

fn batch(cfg: &OuroConfig) -> (Vec<u32>, Vec<u32>) {
    let x = (0..B * T).map(|i| (i * 7 + 1) % cfg.vocab).collect();
    let y = (0..B * T).map(|i| if i % 3 == 1 { IGNORE } else { (i * 5 + 2) % cfg.vocab }).collect();
    (x, y)
}

fn sigmoid(g: f32) -> f64 {
    1.0 / (1.0 + (-f64::from(g)).exp())
}

#[test]
fn a_forced_build_runs_the_first_passes_and_trains_the_objective_over_them() {
    let cfg = OuroConfig::tiny();
    // seed: one fixed problem both builds share
    let w = ouro::init::init_weights(&cfg, 0x10f);
    let (x, y) = batch(&cfg);
    let full = Ouro::new_train(cfg.clone(), B, T, &w);
    Model::set_batch(&full, model::Batch::Lm { tokens: &x, targets: &y });
    full.forward();
    for k in 1..cfg.total_ut_steps {
        let forced = Ouro::new_train_forced(cfg.clone(), B, T, &w, k).unwrap();
        assert_eq!(forced.steps(), k);
        Model::set_batch(&forced, model::Batch::Lm { tokens: &x, targets: &y });
        let loss = forced.forward();
        assert_eq!(forced.exit_probabilities().len(), k as usize, "the per-pass buffers are sized for {k} passes");
        for p in 0..k as usize {
            assert_eq!(forced.read_hidden(p), full.read_hidden(p), "k {k}: pass {p} hidden state");
            assert_eq!(forced.read_gate(p), full.read_gate(p), "k {k}: pass {p} gate");
            assert_eq!(forced.read_logits_pass(p), full.read_logits_pass(p), "k {k}: pass {p} logits");
        }
        // The golden objective, from the unforced build's passes.
        let (n, v) = ((B * T) as usize, cfg.vocab as usize);
        let supervised = y.iter().filter(|&&t| t != IGNORE).count() as f64;
        let mut want = 0.0f64;
        let mut remaining = vec![1.0f64; n];
        for p in 0..k as usize {
            let (logits, gate) = (full.read_logits_pass(p), full.read_gate(p));
            for r in 0..n {
                let prob = if p + 1 < k as usize { sigmoid(gate[r]) * remaining[r] } else { remaining[r] };
                remaining[r] -= if p + 1 < k as usize { prob } else { 0.0 };
                if y[r] == IGNORE {
                    continue;
                }
                let row = &logits[r * v..(r + 1) * v];
                let max = row.iter().fold(f64::NEG_INFINITY, |m, &z| m.max(f64::from(z)));
                let lse = max + row.iter().map(|&z| (f64::from(z) - max).exp()).sum::<f64>().ln();
                want += prob * (lse - f64::from(row[y[r] as usize]));
            }
        }
        want /= supervised;
        assert!((f64::from(loss) - want).abs() <= 1e-5 * want.abs(), "k {k}: objective {loss} against the golden {want}");
    }
}

#[test]
fn forcing_outside_the_plan_is_refused_by_name() {
    let cfg = OuroConfig::tiny();
    let w = ouro::init::init_weights(&cfg, 1);
    for k in [0, cfg.total_ut_steps + 1] {
        let e = Ouro::new_train_forced(cfg.clone(), B, T, &w, k).err().expect("refused");
        assert!(e.contains("forced passes"), "{e}");
    }
}
