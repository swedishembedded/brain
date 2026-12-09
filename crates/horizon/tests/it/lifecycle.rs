// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements the whole path from a client's records to a
// checked, calibrated risk model, for its clients. If your team needs
// expertise in training and validating time-to-event models you can procure
// our services by sending an email to info@swedishembedded.com.

//! The model's life cycle through the capability layer: train a model on a
//! small synthetic population, judge it, calibrate it, predict with it. A
//! cancelled or failed training leaves no model directory, and the schemas of
//! the four actions are what a caller discovers.

use std::path::{Path, PathBuf};

use capability::{Blob, CancelToken, Invocation, Media, Outcome, Provider};
use horizon::caps::{manifest, manifest_resident, HorizonProvider};
use horizon::synthetic::population;
use horizon::timeline::Subject;
use serde_json::{json, Value};

fn skip_gpu() -> bool {
    brain_testutil::gpu_tests_skipped()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("horizon-life-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn jsonl(subjects: &[Subject]) -> Blob {
    let text: String = subjects.iter().map(|s| serde_json::to_string(s).unwrap() + "\n").collect();
    Blob::new(Media::Text, text.into_bytes())
}

fn run(action: &str, inv: &Invocation) -> Result<Outcome, String> {
    HorizonProvider::new()
        .action(action)
        .unwrap_or_else(|| panic!("no action {action}"))
        .run(inv, &mut |_| {})
}

fn train_request(out: &Path, train: &[Subject], held: &[Subject], steps: i64) -> Invocation {
    Invocation::new()
        .set("out", json!(out.to_string_lossy()))
        .set("absorbing", json!("death:a,death:b"))
        .set("knots", json!("0,2,5,10"))
        .set("steps", json!(steps))
        .set("batch", json!(32))
        .set("eval_interval", json!(10))
        // A drawn seed once fitted no calibration horizon for the 30-step model under a loaded run.
        // seed: the initial weights, batches and masks the calibration was measured at
        .set("seed", json!(1))
        .blob("dataset", jsonl(train))
        .blob("held_out", jsonl(held))
}

fn json_lines(outcome: &Outcome) -> Vec<Value> {
    std::str::from_utf8(&outcome.blobs["predictions"].bytes)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[brain_testutil::test]
fn train_eval_calibrate_predict_through_the_capability_layer() {
    if skip_gpu() {
        return;
    }
    let (train, _) = population(400, 1);
    let (held, _) = population(100, 2);
    let (validation, _) = population(500, 3);
    let (test, _) = population(500, 4);
    let work = scratch("e2e");
    let model = work.join("model");

    // Train: the model appears, with a report that names what was trained.
    let mut seen = Vec::new();
    let trained = HorizonProvider::new()
        .action("train")
        .unwrap()
        .run(&train_request(&model, &train, &held, 30), &mut |p| seen.push(p))
        .unwrap();
    assert!(model.join("model.safetensors").is_file() && model.join("vocab.json").is_file());
    assert!(!seen.is_empty() && seen.iter().all(|p| p.total == 30), "progress per evaluation interval");
    assert_eq!(seen.last().unwrap().step, 30);
    assert_eq!(trained.outputs["kind"], json!("single"));
    assert_eq!(trained.outputs["codes"], json!(["death:a", "death:b", "onset"]));
    let nll = trained.outputs["members"][0]["held_out_event_nll"].as_f64().unwrap();
    assert!(nll.is_finite());

    // The directory is refused, before any training, once it exists.
    let again = run("train", &train_request(&model, &train, &held, 30)).unwrap_err();
    assert!(again.contains("already exists"), "{again}");

    // Eval: per code and horizon, absent where events are too few.
    let eval = Invocation::new()
        .set("weights", json!(model.to_string_lossy()))
        .set("horizons", json!("2,5"))
        .set("min_events", json!(20))
        .blob("dataset", jsonl(&test));
    let evaluation = run("eval", &eval).unwrap();
    let results = evaluation.outputs["results"].as_array().unwrap();
    assert!(!results.is_empty());
    for r in results {
        assert!(r["events"].as_u64().unwrap() >= 20);
        assert!(r["uno_c"].is_number() && r["auc"].is_number() && r["brier"].is_number());
        assert!(r["integrated_brier"].is_number() && r["calibration"]["slope"].is_number());
    }
    assert!(evaluation.outputs["event_nll"].as_f64().unwrap().is_finite());
    let too_strict = run("eval", &eval.clone().set("min_events", json!(100_000))).unwrap();
    assert_eq!(too_strict.outputs["results"], json!([]), "horizons with too few events are absent");
    assert!(!too_strict.outputs["absent"].as_array().unwrap().is_empty());
    let past = run("eval", &eval.clone().set("horizons", json!("11"))).unwrap_err();
    assert!(past.contains("outside the model's range"), "{past}");

    // Calibrate in place: calibration.json appears, bound to the weights, and
    // is refused a second time without force.
    let calibrate = Invocation::new()
        .set("weights", json!(model.to_string_lossy()))
        .set("horizons", json!("2,5"))
        .set("min_events", json!(10))
        .blob("validation", jsonl(&validation));
    let calibrated = run("calibrate", &calibrate).unwrap();
    assert!(calibrated.outputs["calibrated"].as_u64().unwrap() > 0);
    assert_eq!(calibrated.outputs["kind"], json!("logistic"), "the default kind, recorded in the file");
    let bad = run("calibrate", &calibrate.clone().set("kind", json!("platt")).set("force", json!(true))).unwrap_err();
    assert!(bad.contains("unknown kind"), "{bad}");
    assert!(model.join("calibration.json").is_file());
    assert_eq!(
        std::fs::read(model.join("calibration.json")).unwrap(),
        calibrated.blobs["calibration"].bytes
    );
    let refused = run("calibrate", &calibrate).unwrap_err();
    assert!(refused.contains("already holds"), "{refused}");
    assert!(run("calibrate", &calibrate.clone().set("force", json!(true))).is_ok());

    // Calibrate into a copy: the original is untouched.
    let copy = work.join("copy");
    let before = std::fs::read(model.join("calibration.json")).unwrap();
    run("calibrate", &calibrate.clone().set("out", json!(copy.to_string_lossy())).set("force", json!(true))).unwrap();
    assert!(copy.join("model.safetensors").is_file() && copy.join("calibration.json").is_file());
    assert_eq!(std::fs::read(model.join("calibration.json")).unwrap(), before);
    let blocked = run("calibrate", &calibrate.clone().set("out", json!(copy.to_string_lossy()))).unwrap_err();
    assert!(blocked.contains("already exists"), "{blocked}");

    // Predict from the trained, calibrated model.
    let predict = Invocation::new()
        .set("weights", json!(model.to_string_lossy()))
        .set("times", json!("2,5"))
        .blob("subjects", jsonl(&test[..5]));
    let lines = json_lines(&run("predict", &predict).unwrap());
    assert_eq!(lines.len(), 5);
    for l in &lines {
        assert_eq!(l["cif"]["death:a"].as_array().unwrap().len(), 2);
        assert!(l.get("cif_calibrated").is_some(), "{l}");
    }
    std::fs::remove_dir_all(&work).ok();
}

#[brain_testutil::test]
fn a_cancelled_training_leaves_no_model_directory() {
    if skip_gpu() {
        return;
    }
    let (train, _) = population(200, 1);
    let (held, _) = population(50, 2);
    let work = scratch("cancel");
    let model = work.join("model");
    let cancel = CancelToken::armed();
    let mut inv = train_request(&model, &train, &held, 500);
    inv.cancel = cancel.clone();
    let mut reports = 0;
    let err = HorizonProvider::new()
        .action("train")
        .unwrap()
        .run(&inv, &mut |_| {
            reports += 1;
            cancel.cancel();
        })
        .unwrap_err();
    assert_eq!(err, "cancelled");
    assert_eq!(reports, 1, "it stopped at the step after the first report");
    assert!(!model.exists());
    assert_eq!(std::fs::read_dir(&work).unwrap().count(), 0, "nothing left beside it either");

    // An ensemble stops the same way, between and inside members.
    let cancel = CancelToken::armed();
    let mut inv = train_request(&model, &train, &held, 500).set("members", json!(3));
    inv.cancel = cancel.clone();
    let err = HorizonProvider::new()
        .action("train")
        .unwrap()
        .run(&inv, &mut |_| cancel.cancel())
        .unwrap_err();
    assert_eq!(err, "cancelled");
    assert_eq!(std::fs::read_dir(&work).unwrap().count(), 0);
    std::fs::remove_dir_all(&work).ok();
}

/// `eval` and `calibrate` report one progress step per (code, horizon) cell and stop at the next cell once the token
/// fires.
#[brain_testutil::test]
fn eval_and_calibrate_stop_at_the_next_cell() {
    use capability_mock::cancellation::{certify, Bound};
    if skip_gpu() {
        return;
    }
    let (train, _) = population(400, 1);
    let (held, _) = population(100, 2);
    let (test, _) = population(500, 4);
    let work = scratch("cancel-cells");
    let model = work.join("model");
    run("train", &train_request(&model, &train, &held, 10)).unwrap();
    let weights = json!(model.to_string_lossy());
    let provider = HorizonProvider::new();
    let (eval, calibrate) = (provider.action("eval").unwrap(), provider.action("calibrate").unwrap());
    let make_eval = || Invocation::new().set("weights", weights.clone()).set("horizons", json!("2,5")).set("min_events", json!(20)).blob("dataset", jsonl(&test));
    certify("horizon eval", &make_eval, &|inv, progress| eval.run(inv, progress), Bound::ONE_STEP);
    let make_calibrate = || Invocation::new().set("weights", weights.clone()).set("horizons", json!("2,5")).set("force", json!(true)).blob("validation", jsonl(&test));
    certify("horizon calibrate", &make_calibrate, &|inv, progress| calibrate.run(inv, progress), Bound::ONE_STEP);
    let _ = std::fs::remove_dir_all(&work);
}

#[brain_testutil::test]
fn a_bad_dataset_is_named_and_trains_nothing() {
    let work = scratch("bad");
    let (train, _) = population(20, 1);
    let good = serde_json::to_string(&train[0]).unwrap();
    let broken = Blob::new(Media::Text, format!("{good}\n\n{{\"subject_id\":\"b\"}}\n").into_bytes());
    let inv = train_request(&work.join("model"), &train, &train, 5).blob("dataset", broken);
    let err = run("train", &inv).unwrap_err();
    assert!(err.contains("dataset") && err.contains("line 3"), "{err}");
    let no_held_out = Invocation::new()
        .set("out", json!(work.join("model").to_string_lossy()))
        .blob("dataset", jsonl(&train));
    let err = run("train", &no_held_out).unwrap_err();
    assert!(err.contains("held_out"), "{err}");
    let err = run("eval", &Invocation::new().set("weights", json!("/nonexistent/model")).set("horizons", json!("5"))).unwrap_err();
    assert!(err.contains("no saved timeline model"), "{err}");
    assert!(!work.join("model").exists());
    std::fs::remove_dir_all(&work).ok();
}

#[brain_testutil::test]
fn an_activations_choice_the_action_does_not_offer_trains_nothing() {
    let work = scratch("activations");
    let (train, _) = population(20, 1);
    let inv = train_request(&work.join("model"), &train, &train, 5).set("activations", json!("recompute+bf16"));
    let err = run("train", &inv).unwrap_err();
    assert!(err.contains("horizon") && err.contains("activations"), "{err}");
    assert!(!work.join("model").exists());
    std::fs::remove_dir_all(&work).ok();
}

#[brain_testutil::test]
fn training_with_recomputed_activations_completes_through_the_capability_layer() {
    if skip_gpu() {
        return;
    }
    let (train, _) = population(200, 1);
    let (held, _) = population(60, 2);
    let work = scratch("recompute");
    let model = work.join("model");
    let inv = train_request(&model, &train, &held, 10).set("activations", json!("recompute"));
    let trained = run("train", &inv).unwrap();
    assert!(model.join("model.safetensors").is_file());
    assert!(trained.outputs["members"][0]["held_out_event_nll"].as_f64().unwrap().is_finite());
    std::fs::remove_dir_all(&work).ok();
}

/// What a served caller can choose of the model's shape and its training reaches the model it gets: the additive
/// baseline and its token budget, and, on the other run, attention over the visits with a forecast head weighted as
/// asked.
#[brain_testutil::test]
fn the_shape_and_training_choices_of_a_train_call_reach_the_saved_model() {
    if skip_gpu() {
        return;
    }
    let (train, _) = population(120, 1);
    let (held, _) = population(40, 2);
    let work = scratch("choices");
    let config = |dir: &Path| {
        horizon::saved::Saved::load(dir, &horizon::placement::Placement::Process).unwrap().model.cfg
    };

    let additive = work.join("additive");
    let inv = train_request(&additive, &train, &held, 4)
        .set("additive", json!(true))
        .set("max_tokens", json!(24))
        .set("lr", json!(5e-4))
        .set("mask_rate", json!(0.0));
    run("train", &inv).unwrap();
    let cfg = config(&additive);
    assert!(cfg.additive, "the additive baseline was asked for");
    assert_eq!(cfg.max_tokens, 24);

    let attention = work.join("attention");
    let inv = train_request(&attention, &train, &held, 4)
        .set("backbone", json!("attention"))
        .set("visits", json!(2))
        .set("forecasts", json!(2))
        .set("forecast_weight", json!(0.25));
    run("train", &inv).unwrap();
    let cfg = config(&attention);
    assert_eq!(cfg.backbone, horizon::config::Backbone::Attention);
    assert_eq!((cfg.forecasts, cfg.forecast_weight), (2, 0.25));

    // The encoder's sizes a served caller chooses are the model's.
    let shaped = work.join("shaped");
    let sizes = [("d_model", 32), ("layers", 1), ("heads", 2), ("d_ff", 48), ("rank", 4), ("value_bins", 6), ("time_bins", 5)];
    let mut inv = train_request(&shaped, &train, &held, 4).set("value_weight", json!(0.25));
    for (k, v) in sizes {
        inv = inv.set(k, json!(v));
    }
    run("train", &inv).unwrap();
    let cfg = config(&shaped);
    assert_eq!(
        (cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.d_ff, cfg.rank, cfg.value_bins, cfg.time_bins, cfg.value_weight),
        (32, 1, 2, 48, 4, 6, 5, 0.25)
    );
    let err = run("train", &train_request(&work.join("bad-heads"), &train, &held, 4).set("d_model", json!(30)).set("heads", json!(4))).unwrap_err();
    assert!(err.contains("n_heads"), "an impossible shape is refused by name: {err}");

    let refused = train_request(&work.join("refused"), &train, &held, 4).set("backbone", json!("attention"));
    let err = run("train", &refused).unwrap_err();
    assert!(err.contains("visits"), "attention reads visits, so it needs some: {err}");
    std::fs::remove_dir_all(&work).ok();
}

/// A served predict answers what the model was trained to say beyond the outcome curves: which next event comes
/// first and by when, and the quantiles of a measurement ahead. A model that was not trained for one refuses it by
/// name instead of answering without it.
#[brain_testutil::test]
fn predict_answers_next_event_curves_and_value_forecasts() {
    if skip_gpu() {
        return;
    }
    let (train, _) = population(160, 1);
    let (held, _) = population(40, 2);
    let (test, _) = population(4, 3);
    let work = scratch("predict-more");
    let model = work.join("model");
    let inv = train_request(&model, &train, &held, 6)
        .set("next_events", json!("death:a,death:b"))
        .set("forecasts", json!(2));
    run("train", &inv).unwrap();

    let predict = Invocation::new()
        .set("weights", json!(model.to_string_lossy()))
        .set("times", json!("2,5"))
        .set("next_events", json!(true))
        .set("forecast", json!("x1"))
        .set("forecast_ahead", json!(2.0))
        .blob("subjects", jsonl(&test));
    let lines = json_lines(&run("predict", &predict).unwrap());
    assert_eq!(lines.len(), 4);
    for l in &lines {
        for code in ["death:a", "death:b"] {
            let at = l["next_event"][code].as_array().unwrap_or_else(|| panic!("no next_event {code}: {l}"));
            assert_eq!(at.len(), 2);
            let (early, late) = (at[0].as_f64().unwrap(), at[1].as_f64().unwrap());
            assert!((0.0..=1.0).contains(&early) && early <= late, "{l}");
        }
        let q: Vec<f64> = l["forecast"]["x1"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(q.len(), 3, "the default levels 0.05, 0.5, 0.95: {l}");
        assert!(q[0] < q[1] && q[1] < q[2], "{l}");
    }

    let plain = work.join("plain");
    run("train", &train_request(&plain, &train, &held, 4)).unwrap();
    let ask = |param: &str, value: Value| {
        Invocation::new().set("weights", json!(plain.to_string_lossy())).set(param, value).blob("subjects", jsonl(&test))
    };
    let err = run("predict", &ask("next_events", json!(true))).unwrap_err();
    assert!(err.contains("next_events"), "{err}");
    let err = run("predict", &ask("forecast", json!("x1"))).unwrap_err();
    assert!(err.contains("forecast"), "{err}");
    std::fs::remove_dir_all(&work).ok();
}

/// `eval` answers each subject's own event NLL when asked, so a caller can pair two models' scores subject by
/// subject (or cluster by cluster) from one call per model; their weighted mean is the model's event NLL. Without
/// the bootstrap a large evaluation pays only for the metrics.
#[brain_testutil::test]
fn eval_answers_each_subjects_event_nll_and_can_skip_the_bootstrap() {
    if skip_gpu() {
        return;
    }
    let (train, _) = population(150, 1);
    let (held, _) = population(40, 2);
    let (mut test, _) = population(60, 3);
    for (i, s) in test.iter_mut().enumerate() {
        s.group_id = Some(format!("h{}", i / 2));
    }
    let work = scratch("per-subject");
    let model = work.join("model");
    run("train", &train_request(&model, &train, &held, 6)).unwrap();
    let eval = |extra: &[(&str, Value)]| {
        let mut inv = Invocation::new().set("weights", json!(model.to_string_lossy())).set("horizons", json!("2,5")).set("min_events", json!(1)).blob("dataset", jsonl(&test));
        for (k, v) in extra {
            inv = inv.set(k, v.clone());
        }
        run("eval", &inv).unwrap()
    };
    let plain = eval(&[]);
    assert!(plain.outputs.get("subjects_event_nll").is_none(), "only when asked");
    let each = eval(&[("per_subject", json!(true)), ("bootstrap", json!(false))]);
    let rows = each.outputs["subjects_event_nll"].as_array().expect("each subject's event NLL");
    assert_eq!(rows.len(), test.len());
    for (row, s) in rows.iter().zip(&test) {
        assert_eq!(row["subject_id"], json!(s.subject_id));
        assert_eq!(row["group_id"], json!(s.group_id));
    }
    let (sum, weight) = rows.iter().zip(&test).fold((0.0, 0.0), |(t, w), (row, s)| (t + row["event_nll"].as_f64().unwrap() * s.weight, w + s.weight));
    let mean = plain.outputs["event_nll"].as_f64().unwrap();
    assert!((sum / weight - mean).abs() < 1e-4 * mean.abs().max(1.0), "the weighted mean is the model's event NLL: {} vs {mean}", sum / weight);
    assert!(plain.outputs["results"].as_array().unwrap().iter().any(|r| !r["intervals"].is_null()), "grouped subjects get intervals by default");
    assert!(each.outputs["results"].as_array().unwrap().iter().all(|r| r["intervals"].is_null()), "no bootstrap, no intervals");
    std::fs::remove_dir_all(&work).ok();
}

#[brain_testutil::test]
fn the_action_schemas_are_discoverable() {
    let m = manifest();
    let names: Vec<&str> = m.actions.iter().map(|a| a.name.as_str()).collect();
    assert_eq!(names, ["predict", "train", "eval", "calibrate"]);
    let action = |name: &str| m.actions.iter().find(|a| a.name == name).unwrap();
    let params = |name: &str| action(name).params.iter().map(|p| p.name.as_str()).collect::<Vec<_>>();
    for p in [
        "out", "codes", "absorbing", "knots", "steps", "batch", "seed", "next_events", "next_weight", "mixer",
        "blocks", "forecasts", "members", "ensemble", "additive", "lr", "mask_rate", "max_tokens", "forecast_weight",
        "backbone", "d_model", "layers", "heads", "d_ff", "rank", "value_bins", "time_bins", "value_weight",
    ] {
        assert!(params("train").contains(&p), "train has no param {p}");
    }
    assert!(action("train").streaming, "train reports progress");
    let activations = action("train").params.iter().find(|p| p.name == "activations").expect("train declares activations");
    assert_eq!(activations.ty, capability::ParamType::Enum(vec!["keep".into(), "recompute".into()]));
    assert!(activations.default.is_none() && !activations.required, "omitted leaves the encoder's own choice");
    let inputs = |name: &str| action(name).inputs.iter().map(|b| b.name.as_str()).collect::<Vec<_>>();
    assert_eq!(inputs("train"), ["dataset", "held_out"]);
    assert_eq!(inputs("eval"), ["dataset"]);
    assert_eq!(inputs("calibrate"), ["validation"]);
    assert!(params("eval").contains(&"horizons") && params("calibrate").contains(&"horizons"));

    // A served surface names no host path: the weights, the training output
    // and the calibration's destination are the host's.
    let served = manifest_resident("local/timeline");
    assert_eq!(served.model, "local/timeline");
    for a in &served.actions {
        for p in &a.params {
            assert!(!["weights", "out", "force"].contains(&p.name.as_str()), "{} serves {}", a.name, p.name);
        }
    }
    assert_eq!(served.actions.iter().map(|a| a.name.as_str()).collect::<Vec<_>>(), ["predict", "eval", "calibrate"], "training is the training service's, not a loaded model's");
}
