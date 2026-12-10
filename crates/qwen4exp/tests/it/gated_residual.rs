// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for proving a ported architecture against its reference layer by layer
// for its clients. If your team needs expertise in parity gates for gated residual streams then you can procure our
// services by sending an email to info@swedishembedded.com.

//! `model::gated_residual` against the reference taps of the tiny golden (`tools/goldens/qwen4exp_dump_reference.py`):
//! `hc_norm.out`, `read`, `inject` and `write` of every layer's two mixers and of the model-level mixer, over the
//! prefill rows and the two single-token decode phases.

use std::collections::HashMap;

use checkpoint::safetensors;
use model::gated_residual::{write, Mixer, Shape, Weights};

const GOLDEN: &str = "golden/qwen4exp/tiny";
/// The goldens are f32 end to end and the reference recomposes them to about 2e-7; the port runs in f64.
const MAX_REL: f64 = 1e-5;

fn load(rel: &str) -> HashMap<String, Vec<f32>> {
    let path = brain_testutil::testdata(&format!("{GOLDEN}/{rel}"));
    safetensors::read(&path).unwrap().into_iter().map(|t| (t.name, t.data)).collect()
}

fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

/// `max |a - b| / max |b|`: the reference's own `max_rel`.
fn max_rel(got: &[f64], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0f64, |m, &w| m.max(f64::from(w).abs())).max(1e-30);
    got.iter().zip(want).fold(0.0f64, |m, (&g, &w)| m.max((g - f64::from(w)).abs())) / scale
}

fn shape() -> Shape {
    let text = std::fs::read_to_string(brain_testutil::testdata(&format!("{GOLDEN}/checkpoint/config.json"))).unwrap();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    let t = v.get("text_config").unwrap_or(&v);
    let get = |k: &str| t[k].as_u64().unwrap() as usize;
    Shape { hc: get("hc_count"), d: get("hidden_size"), rank: get("hc_lowrank"), eps: t["rms_norm_eps"].as_f64().unwrap() }
}

struct Owned {
    gain: Vec<f64>,
    down: Vec<f64>,
    up: Vec<f64>,
    inject: Option<Vec<f64>>,
}

impl Owned {
    fn load(weights: &HashMap<String, Vec<f32>>, prefix: &str) -> Self {
        let get = |name: &str| weights.get(&format!("model.language_model.{prefix}.{name}.weight")).map(|v| f64s(v));
        Self {
            gain: get("hc_norm").unwrap(),
            down: get("input_mix_weight_down").unwrap(),
            up: get("input_mix_weight_up").unwrap(),
            inject: get("block_inject_weight"),
        }
    }

    fn mixer(&self, shape: Shape) -> Mixer<'_, f64> {
        Mixer::new(shape, Weights { norm_gain: &self.gain, down: &self.down, up: &self.up, inject: self.inject.as_deref() }).unwrap()
    }
}

/// Worst relative error per stage over all phases and layers; every stage must be seen.
#[derive(Default)]
struct Worst(HashMap<&'static str, (f64, usize)>);

impl Worst {
    fn note(&mut self, stage: &'static str, got: &[f64], want: &[f32]) {
        let e = self.0.entry(stage).or_default();
        e.0 = e.0.max(max_rel(got, want));
        e.1 += 1;
    }
}

#[brain_testutil::test]
fn the_mixers_match_the_reference_taps() {
    let shape = shape();
    let (taps, weights) = (load("qwen4exp_tiny_r2.safetensors"), load("checkpoint/model.safetensors"));
    let layers = (0..).take_while(|i| weights.contains_key(&format!("model.language_model.layers.{i}.mlp_hyper_connection.hc_norm.weight"))).count();
    assert!(layers > 0);
    let mut worst = Worst::default();
    for phase in ["prefill", "decode.0", "decode.1"] {
        let tap = |k: &str| taps.get(&format!("{phase}/{k}")).unwrap_or_else(|| panic!("tap {phase}/{k}"));
        let rows = tap("tokens").len();
        for i in 0..layers {
            for mix in ["attn_hyper_connection", "mlp_hyper_connection"] {
                let p = format!("layers.{i}.{mix}");
                let owned = Owned::load(&weights, &format!("layers.{i}.{mix}"));
                let m = owned.mixer(shape);
                let x = f64s(tap(&format!("{p}.in")));
                let f = m.forward(&x, rows).unwrap();
                worst.note("hc_norm", &f.saved.normed, tap(&format!("{p}.hc_norm.out")));
                worst.note("read", &f.read, tap(&format!("{p}.read")));
                worst.note("inject", &f.inject, tap(&format!("{p}.inject")));
                // The write needs the sublayer's own output: the MoE for the second mixer, the mixer of the layer's
                // type (Gated DeltaNet or QSA) for the first.
                let block = if mix == "mlp_hyper_connection" {
                    Some(format!("layers.{i}.mlp.out"))
                } else {
                    [format!("layers.{i}.linear_attn.out"), format!("layers.{i}.self_attn.o_proj.out")]
                        .into_iter()
                        .find(|k| taps.contains_key(&format!("{phase}/{k}")))
                };
                let block = block.unwrap_or_else(|| panic!("{phase}: no sublayer output tap for layer {i}"));
                let written = write(&x, &f64s(tap(&block)), &f.inject, shape, rows).unwrap();
                let target = if mix == "mlp_hyper_connection" { format!("layers.{i}.out") } else { format!("{p}.write") };
                worst.note("write", &written, tap(&target));
            }
        }
        let owned = Owned::load(&weights, "hyper_connection_mixer");
        assert!(owned.inject.is_none(), "the model-level mixer only reads");
        let x = f64s(tap("hyper_connection_mixer.in"));
        let f = owned.mixer(shape).forward(&x, rows).unwrap();
        worst.note("mixer_hc_norm", &f.saved.normed, tap("hyper_connection_mixer.hc_norm.out"));
        worst.note("mixer_read", &f.read, tap("hyper_connection_mixer.read"));
    }
    for (stage, (err, count)) in &worst.0 {
        eprintln!("gated residual {stage}: max rel {err:.3e} over {count} tensors");
        assert!(*err < MAX_REL, "{stage}: max rel {err:.3e}");
    }
    assert_eq!(worst.0.len(), 6, "every stage was compared");
}
