// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for looped transformers that remember what their earlier passes computed,
// for its clients. If your team needs expertise in recurrent-depth attention and its backward then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: Ouro cross-loop KV memory (`loop_memory: "same_layer"`, MoLT, PT-B19).
//!
//! * A visit of layer `l` in pass `p` attends over its own keys and values AND those of layer `l`'s earlier passes
//!   (`VisitPlan::memory_slots`), causally in position for every source: the query at position `i` sees key `j` of
//!   any source iff `j <= i`, with one softmax over all of them. Checked against an f64 host attention computed from
//!   the last visit's own rotated queries and every source's rotated keys and values, read from the build.
//! * Pass 0 has nothing to remember, so its hidden state is the released plan's bit for bit; a later pass differs.
//! * The cached decode and the paged engine refuse a memory plan by name. (Its gradient, earlier visits' `dk`/`dv`
//!   included, is checked by `gradcheck` `it::ouro_fd`.)

use model::looped::LoopMemory;
use model::Model;
use ouro::model::{Ouro, IGNORE};
use ouro::OuroConfig;

const B: u32 = 2;
const T: u32 = 4;

fn remembering() -> OuroConfig {
    OuroConfig { loop_memory: LoopMemory::SameLayer, ..OuroConfig::tiny() }
}

fn batch(cfg: &OuroConfig) -> (Vec<u32>, Vec<u32>) {
    let x = (0..B * T).map(|i| (i * 7 + 1) % cfg.vocab).collect();
    let y = (0..B * T).map(|i| if i % 3 == 1 { IGNORE } else { (i * 5 + 2) % cfg.vocab }).collect();
    (x, y)
}

/// Causal grouped-query attention over several sources with one softmax, in f64: `q` `[B*T, H*D]`, each source's
/// `k`, `v` `[B*T, Hkv*D]`.
fn joint_attention(cfg: &OuroConfig, q: &[f32], sources: &[(Vec<f32>, Vec<f32>)]) -> Vec<f64> {
    let (h, hkv, d) = (cfg.n_heads as usize, cfg.n_kv_heads as usize, cfg.head_dim as usize);
    let (t, b) = (T as usize, B as usize);
    let scale = 1.0 / (d as f64).sqrt();
    let mut out = vec![0.0f64; b * t * h * d];
    for bb in 0..b {
        for head in 0..h {
            let kvh = head / (h / hkv);
            for i in 0..t {
                let qrow = &q[(bb * t + i) * h * d + head * d..][..d];
                let mut logits = Vec::new();
                for (k, v) in sources {
                    for j in 0..=i {
                        let krow = &k[(bb * t + j) * hkv * d + kvh * d..][..d];
                        let dot: f64 = qrow.iter().zip(krow).map(|(a, c)| f64::from(*a) * f64::from(*c)).sum();
                        logits.push((dot * scale, &v[(bb * t + j) * hkv * d + kvh * d..][..d]));
                    }
                }
                let max = logits.iter().fold(f64::NEG_INFINITY, |m, (z, _)| m.max(*z));
                let total: f64 = logits.iter().map(|(z, _)| (z - max).exp()).sum();
                let o = &mut out[(bb * t + i) * h * d + head * d..][..d];
                for (z, vrow) in &logits {
                    let w = (z - max).exp() / total;
                    for (oc, vc) in o.iter_mut().zip(vrow.iter()) {
                        *oc += w * f64::from(*vc);
                    }
                }
            }
        }
    }
    out
}

#[test]
fn a_visit_attends_over_its_own_and_its_layers_earlier_keys_with_one_softmax() {
    let cfg = remembering();
    // seed: one fixed problem the builds share
    let w = ouro::init::init_weights(&cfg, 0xc1);
    let (x, y) = batch(&cfg);
    let m = Ouro::new_train(cfg.clone(), B, T, &w);
    Model::set_batch(&m, model::Batch::Lm { tokens: &x, targets: &y });
    m.forward();
    let ouro::model::LastAttention { q, ctx, sources } = m.read_last_attention().expect("a memory plan has the tap");
    assert_eq!(sources.len(), cfg.total_ut_steps as usize, "the last pass remembers both earlier passes");
    let want = joint_attention(&cfg, &q, &sources);
    let scale = want.iter().fold(1e-6f64, |a, v| a.max(v.abs()));
    let worst = ctx.iter().zip(&want).map(|(g, w)| (f64::from(*g) - w).abs()).fold(0.0, f64::max);
    assert!(worst <= 1e-5 * scale, "context off the f64 joint attention by {worst:e} (scale {scale:e})");
    // Its own keys alone give a different context: the memory is really read.
    let own_only = joint_attention(&cfg, &q, &sources[sources.len() - 1..]);
    assert!(own_only.iter().zip(&want).any(|(a, b)| (a - b).abs() > 1e-3 * scale));

    let released = Ouro::new_train(OuroConfig::tiny(), B, T, &w);
    Model::set_batch(&released, model::Batch::Lm { tokens: &x, targets: &y });
    released.forward();
    assert_eq!(m.read_hidden(0), released.read_hidden(0), "pass 0 remembers nothing");
    assert_ne!(m.read_hidden(1), released.read_hidden(1), "pass 1 reads pass 0's keys");
}

#[test]
#[should_panic(expected = "the cached decode has no cross-loop KV memory")]
fn the_cached_decode_refuses_a_memory_plan_by_name() {
    let cfg = remembering();
    let w = ouro::init::init_weights(&cfg, 1);
    let m = Ouro::new_inference(cfg, 1, 4, &w);
    ouro::decode::Decode::new(&m, 4);
}

#[test]
#[should_panic(expected = "the paged engine has no cross-loop KV memory")]
fn the_paged_engine_refuses_a_memory_plan_by_name() {
    let cfg = remembering();
    let w = ouro::init::init_weights(&cfg, 1);
    ouro::serve::Engine::from_source(cfg, &w, 64, 16, 1);
}
