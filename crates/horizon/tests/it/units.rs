// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements prediction systems that refuse inputs they
// cannot interpret instead of guessing, for its clients. If your team needs
// expertise in safe data contracts for risk models you can procure our
// services by sending an email to info@swedishembedded.com.

//! A model remembers the unit each numeric variable was trained in. A
//! measurement stated in another unit is rejected by name (nothing is
//! converted); a unit stated for a variable the model records as unitless is
//! an advisory, not a guess and not a reason to withhold the answer.

use horizon::saved::Saved;
use horizon::support::{AssessOptions, Warning};
use horizon::synthetic::{population, CODES};
use horizon::timeline::Subject;
use horizon::vocab::{FitOptions, Vocab};
use horizon::{Horizon, HorizonConfig};

fn with_units(mut subjects: Vec<Subject>, x1: Option<&str>) -> Vec<Subject> {
    for s in &mut subjects {
        for o in s.observations.iter_mut().filter(|o| o.var == "x1") {
            o.unit = x1.map(str::to_string);
        }
    }
    subjects
}

fn model(train: &[Subject]) -> Saved {
    let codes: Vec<String> = CODES.iter().map(|c| c.to_string()).collect();
    let vocab = Vocab::fit(train, &codes, &codes[..2], &FitOptions::default()).unwrap();
    let mut cfg = HorizonConfig::default_for(vocab.len(), CODES.len() as u32);
    cfg.max_tokens = 8;
    cfg.d_model = 16;
    cfg.n_heads = 2;
    cfg.d_ff = 32;
    cfg.rank = 8;
    cfg.knots = vec![0.0, 2.0, 5.0, 10.0];
    let model = Horizon::new(cfg.clone(), 64, &horizon::init_weights(&cfg, 3), &horizon::placement::Placement::Cpu);
    Saved::new(model, vocab)
}

#[brain_testutil::test]
fn a_mismatched_unit_is_rejected_by_name_and_survives_save_and_load() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    let (train, _) = population(300, 51);
    let saved = model(&with_units(train, Some("mmol/L")));
    let dir = std::env::temp_dir().join(format!("horizon-units-{}", std::process::id()));
    saved.save(&dir).unwrap();
    let loaded = Saved::load(&dir, &horizon::placement::Placement::Cpu).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(loaded.vocab.units.get("x1").map(String::as_str), Some("mmol/L"));

    let (test, _) = population(3, 52);
    let same = with_units(test.clone(), Some("mmol/L"));
    assert_eq!(loaded.predict(&same).unwrap().len(), 3);
    let none = with_units(test.clone(), None);
    assert_eq!(loaded.predict(&none).unwrap().len(), 3, "a measurement with no unit is accepted");
    let other = with_units(test, Some("mg/dL"));
    let err = loaded.predict(&other).expect_err("a different unit is refused");
    for part in ["x1", &other[0].subject_id, "mg/dL", "mmol/L"] {
        assert!(err.contains(part), "{part} missing from: {err}");
    }
    assert!(loaded.assess(&other, &AssessOptions::default()).is_err());
}

#[brain_testutil::test]
fn a_unit_for_an_unitless_variable_is_an_advisory_and_never_withholds() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    let (train, _) = population(300, 53);
    let mut saved = model(&train);
    assert!(saved.vocab.units.is_empty());
    saved.fit_support(&train).unwrap();
    let (test, _) = population(2, 54);
    let plain = saved.assess(&test, &AssessOptions::default()).unwrap();
    let stated = saved
        .assess(&with_units(test, Some("mg/dL")), &AssessOptions::default())
        .unwrap();
    for (p, s) in plain.iter().zip(&stated) {
        assert!(p.advisories.is_empty());
        assert_eq!(
            s.advisories,
            vec![Warning::UnitNotRecorded { var: "x1".into(), unit: "mg/dL".into() }]
        );
        assert_eq!((s.supported, s.ood_score, &s.warnings), (p.supported, p.ood_score, &p.warnings));
    }
}

/// A request the served actions refuse for what it carries (a unit the model was not trained on, a time past its
/// range, a malformed dataset, a training setting it cannot take) is the caller's to fix: it is classed as an invalid
/// request, so a surface returns its message instead of a generic failure, and the message still names what is wrong.
#[brain_testutil::test]
fn a_refused_request_is_an_invalid_request_that_names_what_is_wrong() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    use capability::failure::{classify, FailureClass};
    use capability::{Blob, Invocation, Media, Provider};
    use serde_json::json;
    let run = |action: &str, inv: &Invocation| horizon::caps::HorizonProvider::new().action(action).unwrap().run(inv, &mut |_| {});
    let jsonl = |subjects: &[Subject]| Blob::new(Media::Text, subjects.iter().map(|s| serde_json::to_string(s).unwrap() + "\n").collect::<String>().into_bytes());
    let invalid = |err: &str, parts: &[&str]| {
        assert_eq!(classify(err).map(|(c, _)| c), Some(FailureClass::InvalidRequest), "{err}");
        for part in parts {
            assert!(err.contains(part), "{part} missing from: {err}");
        }
    };

    let (train, _) = population(300, 51);
    let dir = std::env::temp_dir().join(format!("horizon-refusals-{}", std::process::id()));
    model(&with_units(train.clone(), Some("mmol/L"))).save(&dir).unwrap();
    let weights = json!(dir.to_string_lossy());
    let (test, _) = population(3, 52);

    let predict = |subjects: &[Subject], times: &str| run("predict", &Invocation::new().set("weights", weights.clone()).set("times", json!(times)).blob("subjects", jsonl(subjects)));
    invalid(&predict(&with_units(test.clone(), Some("mg/dL")), "2").unwrap_err(), &["x1", "mg/dL", "mmol/L"]);
    invalid(&predict(&test, "99").unwrap_err(), &["99"]);
    let malformed = Invocation::new().set("weights", weights.clone()).blob("subjects", Blob::new(Media::Text, b"{not json".to_vec()));
    invalid(&run("predict", &malformed).unwrap_err(), &["subjects"]);
    let eval = Invocation::new().set("weights", weights.clone()).set("horizons", json!("99")).blob("dataset", jsonl(&test));
    invalid(&run("eval", &eval).unwrap_err(), &["99"]);
    let train_bad = Invocation::new().set("out", json!(dir.join("x").to_string_lossy())).set("backbone", json!("attention")).blob("dataset", jsonl(&train)).blob("held_out", jsonl(&test));
    invalid(&run("train", &train_bad).unwrap_err(), &["visits"]);
    std::fs::remove_dir_all(&dir).ok();
}

