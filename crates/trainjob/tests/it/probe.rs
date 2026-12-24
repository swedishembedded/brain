// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for measuring what a language model learns while it pretrains, as a served
// job an orchestrator compares checkpoints with, for its clients. If your team needs expertise in mechanistic
// measurement of foundation models then you can procure our services by sending an email to info@swedishembedded.com.

//! `probe` through the executor (S-021): a mechanistic probe pass over a tiny checkpoint returns every metric, CKA
//! against the same checkpoint is 1 at every boundary, a pretraining run takes probe passes at its cadence without
//! changing what it trains, and what either does not take is refused at the door, before any work.

use serde_json::{json, Value};

use crate::create::corpus;
use crate::support::{assert_reservation_returned, data_digest, rig_qwen3, run_action, work_is_clean, Frames, BASE};

fn texts() -> Vec<u8> {
    [
        json!({"text": "the cat sat on the mat and the cat sat on the mat again", "domain": "web"}),
        json!({"text": "fn main() { println!(\"hello\"); }", "domain": "code"}),
        json!({"text": "a river under a yellow stone, quickly, in the bright morning of a little winter"}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n")
    .into_bytes()
}

/// Every metric of a probe report is present (`model::probes` defines each).
fn assert_every_metric(probe: &Value) {
    let (layers, heads) = (probe["layers"].as_u64().unwrap() as usize, probe["heads"].as_u64().unwrap() as usize);
    assert!(layers > 0 && heads > 0, "{probe}");
    let boundaries = probe["boundaries"].as_array().unwrap();
    assert_eq!(boundaries.len(), layers + 1);
    for b in boundaries {
        assert!(b["lens_loss"].as_f64().is_some_and(f64::is_finite), "{b}");
        for stat in ["mean", "std", "kurtosis", "absmax", "dead_fraction"] {
            assert!(b["activations"][stat].is_number(), "{stat}: {b}");
        }
    }
    assert!(boundaries[1..].iter().all(|b| b["cka_previous"].is_number()));
    let attention = probe["attention"].as_array().unwrap();
    assert_eq!(attention.len(), layers);
    for layer in attention {
        let hs = layer["heads"].as_array().unwrap();
        assert_eq!(hs.len(), heads);
        for h in hs {
            for metric in ["entropy", "previous_token", "self_mass", "first_token", "mean_distance", "induction"] {
                assert!(h[metric].is_number(), "{metric}: {h}");
            }
        }
        assert!(layer["mlp"]["dead_fraction"].is_number());
    }
    assert!(probe["induction_score"].as_f64().is_some_and(|s| (0.0..=1.0).contains(&s)));
    assert_eq!(probe["gradients"]["layers"].as_array().unwrap().len(), layers);
    assert!(probe["gradients"]["total"].as_f64().unwrap() > 0.0);
    let spectra = probe["spectra"].as_array().unwrap();
    assert!(!spectra.is_empty() && spectra.iter().all(|s| s["effective_rank"].as_f64().unwrap() >= 1.0 && s["spectral_norm"].as_f64().unwrap() > 0.0));
    assert_eq!(probe["experts"], json!([]), "a dense model has no expert utilization");
    assert!(probe["cost"]["seconds"].as_f64().unwrap() >= 0.0 && probe["cost"]["forwards"].as_u64().unwrap() > 0);
}

#[test]
fn a_probe_pass_over_a_checkpoint_returns_every_metric() {
    use trainjob::probe::{spec, ACTION};
    let rig = rig_qwen3("probe", 16 << 30);
    let digest = data_digest(&rig, &texts()).hex();
    // seed: the induction set's tokens, so the two passes probe the same positions
    let params = json!({"base": BASE, "data": json!({"texts": {"digest": digest}}).to_string(), "block": 16, "rows": 2, "induction_rows": 2, "seed": 9, "reference": BASE});
    let out = run_action(&rig, ACTION, &spec(), params, &[], &Frames::default()).expect("probed").outputs;
    assert_eq!((out["status"].as_str(), out["arch"].as_str(), out["texts"].as_u64(), out["block"].as_u64(), out["seed"].as_u64()), (Some("completed"), Some("qwen3"), Some(3), Some(16), Some(9)), "{out}");
    assert_eq!(out["reference_digest"], out["base_digest"]);
    let probe = &out["probe"];
    assert_every_metric(probe);
    assert!(probe["boundaries"].as_array().unwrap().iter().all(|b| (b["cka_reference"].as_f64().unwrap() - 1.0).abs() < 1e-9), "a checkpoint against itself");
    assert_eq!(probe["tokens"]["induction"], 2 * 16);
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}

#[test]
fn a_pretraining_run_takes_probe_passes_at_its_cadence_without_changing_what_it_trains() {
    use trainjob::pretrain::{spec, ACTION};
    let rig = rig_qwen3("pretrain-probes", 16 << 30);
    let train = data_digest(&rig, &corpus(120)).hex();
    let held = data_digest(&rig, &texts()).hex();
    // seed: the windows the run draws and its induction set
    let base = json!({"base": BASE, "data": json!({"train": {"digest": train}, "held_out": {"digest": held}}).to_string(), "steps": 4, "batch": 2, "block": 16, "lr": 5e-3, "seed": 3});
    let with = |patch: Value| {
        let mut p = base.clone();
        p.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        p
    };
    let out = run_action(&rig, ACTION, &spec(), with(json!({"probes": json!({"every": 2, "induction_rows": 2}).to_string()})), &[], &Frames::default()).expect("the probed run").outputs;
    let passes = out["probes"].as_array().unwrap();
    assert_eq!(passes.iter().map(|p| p["step"].as_u64().unwrap()).collect::<Vec<_>>(), [0, 2, 4], "{out}");
    for pass in passes {
        assert_every_metric(&pass["probe"]);
    }
    assert_ne!(passes[0]["probe"]["boundaries"], passes[2]["probe"]["boundaries"], "the passes see the weights change");
    assert_eq!(out["resolved"]["probes"], json!({"every": 2, "induction_rows": 2}));
    let plain = run_action(&rig, ACTION, &spec(), base.clone(), &[], &Frames::default()).expect("the plain run").outputs;
    assert_eq!(plain["weights_sha256"], out["weights_sha256"], "probing changes nothing the run trains");
    assert_eq!(plain["probes"], json!([]));

    let no_held_out = json!({"train": {"digest": train}}).to_string();
    for (patch, needle) in [
        (json!({"probes": json!({"every": 0}).to_string()}), "probes.every"),
        (json!({"probes": json!({"every": 1, "steps": 20}).to_string()}), "unknown field"),
        (json!({"steps": 20, "probes": json!({"every": 2}).to_string()}), "at most 8 passes"),
        (json!({"probes": json!({"every": 2, "induction_rows": 65}).to_string()}), "induction_rows"),
        (json!({"data": no_held_out, "probes": json!({"every": 2, "induction_rows": 0}).to_string()}), "nothing to probe"),
        (json!({"probes": "{"}), "probes"),
    ] {
        let e = run_action(&rig, ACTION, &spec(), with(patch.clone()), &[], &Frames::default()).unwrap_err();
        assert!(e.contains(needle), "{patch}: {e}");
    }
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}

#[test]
fn probe_refuses_what_it_does_not_take_before_any_work() {
    use trainjob::probe::{spec, ACTION};
    let rig = rig_qwen3("probe-door", 16 << 30);
    let frames = Frames::default();
    let digest = data_digest(&rig, &texts()).hex();
    let many = data_digest(&rig, &(0..65).map(|i| json!({"text": format!("t{i}")}).to_string()).collect::<Vec<_>>().join("\n").into_bytes()).hex();
    let ask = |patch: Value, blobs: &[(&str, Vec<u8>)]| {
        let mut p = json!({"base": BASE, "data": json!({"texts": {"digest": digest}}).to_string(), "block": 16});
        p.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        run_action(&rig, ACTION, &spec(), p, blobs, &frames).unwrap_err()
    };
    for (patch, needle) in [
        (json!({"data": json!({"texts": {"path": "/etc/passwd"}}).to_string()}), "unknown field"),
        (json!({"data": json!({"texts": {"digest": digest}, "train": {"digest": digest}}).to_string()}), "unknown field"),
        (json!({"data": json!({"texts": {"digest": "../../etc/passwd"}}).to_string()}), "64 lowercase hex"),
        (json!({"data": json!({"texts": {"blob": "texts"}}).to_string()}), "not attached"),
        (json!({"data": json!({"texts": {"blob": "dataset"}}).to_string()}), "not an input"),
        (json!({"data": json!({"texts": {"digest": many}}).to_string()}), "more than 64 texts"),
        (json!({"data": "x".repeat(1 << 20)}), "bytes"),
        (json!({"base": "nobody/nothing"}), "not in the model store"),
        (json!({"base": "../../etc"}), "base"),
        (json!({"reference": "nobody/nothing"}), "not in the model store"),
        (json!({"reference": "../../etc"}), "model ref must have exactly one"),
        (json!({"block": 2}), "block"),
        (json!({"block": 100_000}), "block"),
        (json!({"block": 1024}), "positions"),
        (json!({"rows": 0}), "rows"),
        (json!({"induction_rows": 65}), "induction_rows"),
        (json!({"cka_tokens": 1025}), "cka_tokens"),
        (json!({"seed": -1}), "seed"),
        (json!({"separator": ""}), "separator"),
        (json!({"separator": "<|no such token|>"}), "special token"),
        (json!({"out": "elsewhere"}), "unknown param"),
        (json!({"install_as": "x"}), "unknown param"),
    ] {
        let e = ask(patch.clone(), &[]);
        assert!(e.contains(needle), "{patch}: {e}");
    }
    assert!(ask(json!({}), &[("texts", texts())]).contains("does not use"));
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}
