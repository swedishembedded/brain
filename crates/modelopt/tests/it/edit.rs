// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Spec of `modelopt::edit` on a small random Qwen3: an edit makes every
//! inserted association hold without a training step on any weight, the
//! factors it returns are exactly the change it wrote, a later group keeps the
//! earlier ones, and an erasure undoes an insertion.

use brain_testutil::pinned::{assert_device_pinned, PerBackend, Pins};
use gpu_core::provider::library::GemmPrecision;
use model::adapter::file::{fold_adapter_into, read_adapter, save_pairs, PairToSave};
use model::Model;
use modelopt::edit::batch::Shape;
use modelopt::edit::{edit, score, Association, EditRequest, Kind, MomentSource, Probe, Progress, Settings};
use qwen3::model::FullFtBuild;
use qwen3::{Qwen, QwenConfig};

const ROWS: usize = 4;
const BLOCK: usize = 16;

fn build() -> Qwen {
    let cfg = QwenConfig { d_model: 64, d_ff: 96, n_layers: 4, block_size: BLOCK as u32, max_position_embeddings: BLOCK as u32, tie_embeddings: false, ..QwenConfig::tiny() };
    let mut init = qwen3::init_weights(&cfg, 5);
    // A random head at initialization scale gives every token about the same probability whatever the residual
    // stream says; scaled up, the residual stream decides what the model predicts, as in a trained model.
    init.get_mut("lm_head.weight").expect("an untied head").iter_mut().for_each(|w| *w *= 50.0);
    Qwen::new_training_on(None, cfg, ROWS as u32, BLOCK as u32, &init, GemmPrecision::Fp32Reference, &FullFtBuild::ambient()).expect("a full fine-tune build")
}

/// Deterministic token rows over the tiny vocabulary.
fn rows(n: usize, len: usize, seed: u64) -> Vec<Vec<u32>> {
    let v = model::hostmath::randn(n * len, seed);
    v.chunks(len).map(|r| r.iter().map(|x| ((x.abs() * 7919.0) as u32) % 23).collect()).collect()
}

fn association(id: &str, prompt: Vec<u32>, target: Vec<u32>, kind: Kind) -> Association {
    // Keyed on the prompt's last token, which predicts the target directly: the spec is the editing machinery, not
    // how far a random network's attention carries a fact.
    let subject_last = prompt.len() - 1;
    Association { id: id.into(), kind, prompt, subject_last, target, phrasings: Vec::new(), keep: Vec::new(), recovery: Vec::new(), paraphrases: Vec::new(), neighbourhood: vec![Probe { prompt: vec![3, 4, 5, 6], target: vec![7] }] }
}

fn settings() -> Settings {
    Settings { layers: vec![1, 2], target_steps: 60, prefixes: rows(2, 3, 9), ..Settings::default() }
}

fn request<'a>(assocs: &'a [Association], settings: &'a Settings, preserved: &'a [Vec<u32>]) -> EditRequest<'a> {
    EditRequest { associations: assocs, settings, shape: Shape { rows: ROWS, block: BLOCK }, preserved, moments: None, source: MomentSource { weights: "random".into(), text: "random".into() } }
}

#[brain_testutil::test]
fn inserted_associations_hold_and_the_factors_are_the_change() {
    let mut m = build();
    let assocs = vec![association("a", vec![1, 2, 3, 4, 5], vec![9], Kind::Insert), association("b", vec![11, 12, 13, 14], vec![15], Kind::Insert)];
    let s = settings();
    let preserved = rows(12, 12, 4);
    let names = ["blocks.1.mlp.down.weight", "blocks.2.mlp.down.weight"];
    let base: Vec<Vec<f32>> = names.iter().map(|n| m.read_weight(n)).collect();
    let untouched = m.read_weight("blocks.0.mlp.down.weight");
    let edited = edit(&mut m, &request(&assocs, &s, &preserved), &mut |_| {}).expect("an edit");
    let r = &edited.report;
    assert_eq!(r.before.efficacy, Some(0.0), "a random model holds neither target before the edit");
    assert_eq!(r.after.efficacy, Some(1.0), "every inserted target holds after: {:?}", r.associations.iter().map(|a| &a.after.target).collect::<Vec<_>>());
    assert_eq!(edited.rank % 2, 0, "each pass adds one rank per association");
    assert!(r.associations.iter().all(|a| a.representation_gap < 0.1), "the solves write what the search found: {:?}", r.associations.iter().map(|a| a.representation_gap).collect::<Vec<_>>());
    assert_eq!(m.read_weight("blocks.0.mlp.down.weight"), untouched, "a layer outside the band is not touched");
    for ((name, a, b), w0) in edited.factors.iter().zip(&base) {
        let w1 = m.read_weight(name);
        let (out, inn) = (64, 96);
        for o in 0..out {
            for i in 0..inn {
                let want = w1[o * inn + i] - w0[o * inn + i];
                let rank = edited.rank;
                let got: f32 = (0..rank).map(|k| b[o * rank + k] * a[k * inn + i]).sum();
                assert!((got - want).abs() < 1e-5 * (1.0 + want.abs()), "{name}[{o}, {i}]: factors {got} vs change {want}");
            }
        }
    }
    assert!(r.sites.iter().all(|s| s.moment_rows > 0 && s.solves.iter().all(|v| v.group == 0)));

    // Written as an adapter, the edit is one the model's own adapter sites take, and folding it into the base gives
    // the edited weights.
    let dir = std::env::temp_dir().join(format!("brain-edit-adapter-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("adapter.safetensors");
    let pairs: Vec<PairToSave> = edited.factors.iter().map(|(name, a, b)| PairToSave { base: name, leaf: "down", dims: (64, 96), a, b }).collect();
    save_pairs(path.to_str().unwrap(), edited.rank as u32, &pairs, "edit", "random", "qwen", None).unwrap();
    let adapter = read_adapter(path.to_str().unwrap()).expect("an ordinary adapter");
    model::adapter::sites::validate(&adapter, &m.adapter_sites()).expect("the model's sites take it");
    let mut folded: std::collections::HashMap<String, Vec<f32>> = names.iter().zip(&base).map(|(n, w)| (n.to_string(), w.clone())).collect();
    fold_adapter_into(&mut folded, path.to_str().unwrap()).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    for name in names {
        let (got, want) = (&folded[name], m.read_weight(name));
        assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-5 * (1.0 + w.abs())), "{name}: the folded adapter is not the edited weight");
    }
}

/// What an edit produces, pinned (`brain_testutil::pinned`): the target search's loss at every step and the factors
/// it writes. The search moves each association's target with its own Adam step, so a change to that step shows here;
/// a small rate and a high margin keep it searching for nine steps.
#[brain_testutil::test]
fn an_edit_stays_pinned() {
    let mut m = build();
    let assocs = vec![association("a", vec![1, 2, 3, 4, 5], vec![9], Kind::Insert), association("b", vec![11, 12, 13, 14], vec![15], Kind::Insert)];
    let s = Settings { target_lr: 0.002, target_margin: 0.999, ..settings() };
    let preserved = rows(12, 12, 4);
    let mut losses = Vec::new();
    let edited = edit(&mut m, &request(&assocs, &s, &preserved), &mut |p| {
        if let Progress::Target { loss, .. } = p {
            losses.push(loss as f32);
        }
    })
    .expect("an edit");
    let mut got = vec![("target losses".to_string(), losses)];
    for (name, a, b) in &edited.factors {
        got.push((format!("{name} A"), a.clone()));
        got.push((format!("{name} B"), b.clone()));
    }
    assert_device_pinned("modelopt edit", &got, EDIT, 1e-5);
}

const EDIT: &PerBackend = &[
("cpu", Pins {
    bits: 0xe6f1593a48a42571,
    tensors: &[
        ("target losses", 2.565867400305526e1, 2.0240696827648208e1),
        ("blocks.1.mlp.down.weight A", 1.4254310113258455e2, 3.293003188073635e1),
        ("blocks.1.mlp.down.weight B", 6.267106525439102e-2, 9.44936870073434e-2),
        ("blocks.2.mlp.down.weight A", 6.599050870039405e1, -2.1955692934570834e1),
        ("blocks.2.mlp.down.weight B", 5.730497303258725e-2, 9.478825755650178e-2),
    ],
}),
("software", Pins {
    bits: 0x5488609374d39227,
    tensors: &[
        ("target losses", 2.565867327736283e1, 2.024069449189119e1),
        ("blocks.1.mlp.down.weight A", 1.4254343804487897e2, 3.292939639091492e1),
        ("blocks.1.mlp.down.weight B", 6.267106500847612e-2, 9.44936960877385e-2),
        ("blocks.2.mlp.down.weight A", 6.599054887457807e1, -2.195557097683195e1),
        ("blocks.2.mlp.down.weight B", 5.730498806523341e-2, 9.478835779009387e-2),
    ],
}),
];

/// An association's target search is its own: searched beside another association it takes the same steps to the
/// same representation as alone. (On this small model the search reaches its clamp in a step, so the decay's balance
/// is held by `own_gradient`'s unit test instead.)
#[brain_testutil::test]
fn an_association_searches_the_same_alone_as_beside_another() {
    let a = association("a", vec![1, 2, 3, 4, 5], vec![9], Kind::Insert);
    let b = association("b", vec![11, 12, 13, 14, 16, 17], vec![15], Kind::Insert);
    let s = settings();
    let preserved = rows(12, 12, 4);
    let searched = |assocs: &[Association]| {
        let mut m = build();
        let r = edit(&mut m, &request(assocs, &s, &preserved), &mut |_| {}).expect("an edit").report;
        (r.associations[0].target_steps, r.associations[0].relative_shift)
    };
    let (alone, beside) = (searched(std::slice::from_ref(&a)), searched(&[a.clone(), b]));
    assert_eq!(alone.0, beside.0, "steps alone {alone:?}, beside another {beside:?}");
    assert!((alone.1 - beside.1).abs() < 1e-4 * alone.1.max(1e-6), "shift alone {alone:?}, beside another {beside:?}");
}

#[brain_testutil::test]
fn a_later_group_keeps_the_earlier_one_and_an_erasure_undoes_an_insertion() {
    let mut m = build();
    let assocs = vec![association("a", vec![1, 2, 3, 4, 5], vec![9], Kind::Insert), association("b", vec![11, 12, 13, 14], vec![15], Kind::Insert)];
    let s = Settings { group: 1, ..settings() };
    let preserved = rows(12, 12, 4);
    let edited = edit(&mut m, &request(&assocs, &s, &preserved), &mut |_| {}).expect("an edit in two groups");
    assert_eq!(edited.report.after.efficacy, Some(1.0), "the first group still holds after the second: {:?}", edited.report.associations.iter().map(|a| &a.after.target).collect::<Vec<_>>());
    assert!(edited.report.sites.iter().all(|s| s.solves.iter().any(|v| v.group == 0) && s.solves.iter().any(|v| v.group == 1)));

    let mut erase = vec![association("a", vec![1, 2, 3, 4, 5], vec![9], Kind::Erase)];
    // Recovery probes: the prompt behind other context.
    erase[0].recovery = vec![Probe { prompt: vec![11, 12, 1, 2, 3, 4, 5], target: vec![9] }, Probe { prompt: vec![7, 1, 2, 3, 4, 5], target: vec![9] }];
    let s = settings();
    let erased = edit(&mut m, &request(&erase, &s, &preserved), &mut |_| {}).expect("an erasure");
    assert_eq!(erased.report.before.efficacy, Some(0.0), "the target held before the erasure");
    assert_eq!(erased.report.after.efficacy, Some(1.0), "and no longer holds after it: {:?}", erased.report.associations[0].after.target);
    assert_eq!(erased.report.associations[0].after.recovery.len(), 2, "every recovery probe is measured");
    let (before, after) = (erased.report.before.recovery_resisted.unwrap(), erased.report.after.recovery_resisted.unwrap());
    assert!(after > before, "the erasure resists more recovery probes after than before: {before} -> {after}");
}

/// A kept prompt constrains the solve: its target's log-probability moves far less than without it, and the
/// inserted association still holds.
#[brain_testutil::test]
fn a_kept_prompt_stays_where_it_was() {
    let neighbour = Probe { prompt: vec![1, 2, 3, 6], target: vec![7] };
    let shift = |keep: bool| {
        let mut m = build();
        let mut a = association("a", vec![1, 2, 3, 4, 5], vec![9], Kind::Insert);
        a.neighbourhood = vec![neighbour.clone()];
        if keep {
            a.keep = vec![[neighbour.prompt.clone(), neighbour.target.clone()].concat()];
        }
        let s = settings();
        let edited = edit(&mut m, &request(&[a], &s, &rows(12, 12, 4)), &mut |_| {}).expect("an edit");
        assert_eq!(edited.report.after.efficacy, Some(1.0), "the association holds with or without the kept prompt");
        edited.report.after.neighbourhood_logprob_shift.expect("a neighbourhood")
    };
    let (free, kept) = (shift(false), shift(true));
    assert!(kept < 0.1 * free, "the kept prompt moved {kept} against {free} without the constraint");
}

/// Scoring a model is what an edit's report calls before and after: the same scores, the same rates, nothing changed.
#[brain_testutil::test]
fn scoring_a_model_reads_what_an_edit_reports_before_and_after() {
    let mut m = build();
    let assocs = vec![association("a", vec![1, 2, 3, 4, 5], vec![9], Kind::Insert)];
    let s = settings();
    let shape = Shape { rows: ROWS, block: BLOCK };
    let preserved = rows(12, 12, 4);
    let before = score(&m, shape, &assocs, s.erase_prob).unwrap();
    let edited = edit(&mut m, &request(&assocs, &s, &preserved), &mut |_| {}).unwrap();
    let after = score(&m, shape, &assocs, s.erase_prob).unwrap();
    assert_eq!(before.associations[0].measured, edited.report.associations[0].before);
    assert_eq!(after.associations[0].measured, edited.report.associations[0].after);
    assert_eq!((before.rates.efficacy, after.rates.efficacy), (edited.report.before.efficacy, edited.report.after.efficacy));
    assert_eq!(after.rates.neighbourhood_kept, None, "a single model has no neighbourhood shift to rate");
    assert_eq!(score(&m, shape, &assocs, s.erase_prob).unwrap(), after, "scoring leaves the model as it was");
}

