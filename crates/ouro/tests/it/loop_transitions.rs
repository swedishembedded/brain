// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for getting more quality out of
// every pass of a looped language model for its clients. If your team needs
// expertise in recurrent-depth architectures and their training graphs then
// you can procure our services by sending an email to info@swedishembedded.com.

//! Spec: HelixLoop loop transition blocks in Ouro's graph (`loop_transition_rank`, PT-B19, B-017). Every pass's exit
//! runs the host reference block (`model::helix`) on the stream the pass read and the stream it ended on, and the
//! final norm reads the result; a block initialized as drawn (zero readouts) leaves the model's function as it was;
//! the cached decode applies the blocks as the full forward does; the blocks train; the paged engine and a
//! layer-streamed build refuse them by name.

use std::collections::HashMap;

use data::rng::Lcg;
use model::{Batch, Model as _};
use ouro::model::Ouro;
use ouro::OuroConfig;

const RANK: u32 = 3;

fn helix_cfg() -> OuroConfig {
    OuroConfig { loop_transition_rank: Some(RANK), ..OuroConfig::tiny() }
}

/// `cfg`'s weights at `seed` with every transition readout drawn non-zero, so the blocks change the stream.
pub fn live_readouts(cfg: &OuroConfig, seed: u64) -> HashMap<String, Vec<f32>> {
    let mut w = ouro::init::init_weights(cfg, seed);
    for (i, (name, v)) in w.iter_mut().filter(|(n, _)| n.starts_with("transitions.")).enumerate() {
        if model::helix::is_readout(name) {
            *v = Lcg::new(seed ^ (0x5eed + i as u64)).vec(v.len()).into_iter().map(|x| x * 0.3).collect();
        }
    }
    w
}

fn batch(cfg: &OuroConfig) -> (Vec<u32>, Vec<u32>) {
    let v = cfg.vocab;
    ((0..8).map(|i| (i * 5 + 2) % v).collect(), (0..8).map(|i| (i * 5 + 3) % v).collect())
}

fn worst(a: &[f32], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |m, (&x, &y)| m.max((f64::from(x) - y).abs()))
}

#[test]
fn every_pass_exit_runs_the_host_block_and_the_final_norm_reads_it() {
    let cfg = helix_cfg();
    let w = live_readouts(&cfg, 4);
    let (x, y) = batch(&cfg);
    let m = Ouro::new_train(cfg.clone(), 2, 4, &w);
    m.set_batch(Batch::Lm { tokens: &x, targets: &y });
    m.forward();
    let shape = cfg.transition_shape().unwrap();
    let wide = |name: &str| w[name].iter().map(|&v| f64::from(v)).collect::<Vec<f64>>();
    for p in 0..cfg.total_ut_steps as usize {
        let t = |n: &str| wide(&format!("transitions.{p}.{n}.weight"));
        let (w_s, w_d, w_q, w_k, w_v, w_b, r_g, r_u) = (t("w_s"), t("w_d"), t("w_q"), t("w_k"), t("w_v"), t("w_b"), t("r_g"), t("r_u"));
        let weights = model::helix::Weights { w_s: &w_s, w_d: &w_d, w_q: &w_q, w_k: &w_k, w_v: &w_v, w_b: &w_b, r_g: &r_g, r_u: &r_u };
        let s: Vec<f64> = m.read_pass_input(p).into_iter().map(f64::from).collect();
        let h: Vec<f64> = m.read_res(p, cfg.n_layers as usize).into_iter().map(f64::from).collect();
        let delta: Vec<f64> = h.iter().zip(&s).map(|(a, b)| a - b).collect();
        let want = model::helix::forward(&s, &delta, &weights, shape, 8).unwrap();
        let got = m.read_transition(p).expect("a build with blocks");
        let scale = want.iter().fold(1.0f64, |a, v| a.max(v.abs()));
        assert!(worst(&got, &want) <= 1e-5 * scale, "pass {p}: the block differs from the host's by {}", worst(&got, &want));
        assert!(worst(&got, &h) > 1e-3, "pass {p}: live readouts change the stream");
        // The final norm reads the block's output.
        let norm = wide("norm.weight");
        let normed: Vec<f64> = want
            .chunks(shape.d)
            .flat_map(|row| {
                let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f64>() / shape.d as f64 + f64::from(cfg.norm_eps)).sqrt();
                row.iter().zip(&norm).map(move |(v, g)| v * inv * g).collect::<Vec<_>>()
            })
            .collect();
        assert!(worst(&m.read_hidden(p), &normed) <= 1e-5, "pass {p}: the final norm reads the block's output");
    }
}

#[test]
fn blocks_as_drawn_leave_the_model_function_unchanged_and_then_train() {
    let cfg = helix_cfg();
    let released = OuroConfig::tiny();
    let w = ouro::init::init_weights(&cfg, 6);
    assert!(w.iter().filter(|(n, _)| model::helix::is_readout(n)).all(|(_, v)| v.iter().all(|&x| x == 0.0)), "readouts start at zero");
    let (x, y) = batch(&cfg);
    let with = Ouro::new_train(cfg.clone(), 2, 4, &w);
    let without = Ouro::new_train(released, 2, 4, &w);
    with.set_batch(Batch::Lm { tokens: &x, targets: &y });
    without.set_batch(Batch::Lm { tokens: &x, targets: &y });
    let (a, b) = (with.forward(), without.forward());
    assert!((a - b).abs() <= 1e-6 * b.abs(), "zero readouts are the identity up to rounding: {a} against {b}");
    for p in 0..cfg.total_ut_steps as usize {
        let (got, want) = (with.read_logits_pass(p), without.read_logits_pass(p));
        assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() <= 1e-5), "pass {p}: logits");
    }

    // AdamW trains the blocks: the readouts take gradient first and the loss falls.
    let first = a;
    let mut last = first;
    for t in 1..=8 {
        with.zero_grads();
        with.set_batch(Batch::Lm { tokens: &x, targets: &y });
        last = with.forward();
        with.backward();
        with.adamw_step(t, 1e-2, 0.0, model::Adam::default(), None, 1.0);
        with.poll_wait();
    }
    assert!(last < first, "the loss falls: {first} -> {last}");
    assert!(with.read_weight("transitions.0.r_u.weight").iter().any(|&v| v != 0.0), "a readout moved");
}

#[test]
fn the_cached_decode_applies_the_blocks_as_the_full_forward_does() {
    let cfg = helix_cfg();
    let w = live_readouts(&cfg, 21);
    let tokens: Vec<u32> = vec![5, 7, 11, 13, 17];
    let n = tokens.len() as u32;
    let (d, v, t) = (cfg.d_model as usize, cfg.vocab as usize, cfg.total_ut_steps as usize);
    let base = Ouro::new_inference(cfg.clone(), 1, n, &w);
    base.set_tokens(&tokens);
    base.trunk_forward();
    base.head_forward(t - 1);
    let logits = base.read_logits();
    let hidden: Vec<Vec<f32>> = (0..t).map(|p| base.read_hidden(p)).collect();
    let dec = ouro::decode::Decode::new(&base, n);
    for pos in 0..n as usize {
        let got = dec.step(tokens[pos], pos as u32);
        let want = &logits[pos * v..(pos + 1) * v];
        assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-4), "position {pos}: logits");
        for (p, h) in hidden.iter().enumerate() {
            let got = dec.read_hidden(p);
            assert!(got.iter().zip(&h[pos * d..(pos + 1) * d]).all(|(a, b)| (a - b).abs() <= 1e-4), "position {pos} pass {p}: hidden");
        }
    }
}

#[test]
#[should_panic(expected = "the paged engine runs no loop transition blocks")]
fn the_paged_engine_refuses_transition_blocks_by_name() {
    let cfg = helix_cfg();
    let w = ouro::init::init_weights(&cfg, 1);
    ouro::serve::Engine::from_source(cfg, &w, 64, 16, 1);
}

#[test]
fn a_layer_streamed_build_refuses_transition_blocks_by_name() {
    let _exclusive = gpu_core::testgpu::exclusive();
    let cfg = helix_cfg();
    let w = ouro::init::init_weights(&cfg, 1);
    let resident = model::TrainPrecision::parse("weights=f32,window=1").unwrap().resident_config(Some(7)).unwrap().expect("resident");
    let e = Ouro::new_resident_on(cfg, 2, 4, &w, &resident).err().expect("refused");
    assert!(e.contains("loop transition blocks"), "{e}");
}
