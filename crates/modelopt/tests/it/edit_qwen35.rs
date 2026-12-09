// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Spec of `modelopt::edit` on a second architecture: a tiny hybrid Qwen3.5
//! (gated-delta linear attention and full attention layers) takes the same
//! edit through its own edit seams, and the factors are the change written.

use gpu_core::Gpu;
use modelopt::edit::batch::Shape;
use modelopt::edit::{edit, Association, EditRequest, Kind, MomentSource, Probe, Settings};
use qwen35::config::Qwen35Config;
use qwen35::model::{pipelines, Qwen35};

const ROWS: usize = 4;
const BLOCK: usize = 16;

fn build() -> Qwen35 {
    let cfg = Qwen35Config { block_size: BLOCK as u32, max_position_embeddings: BLOCK as u32, ..Qwen35Config::tiny() };
    let mut init = qwen35::init::init_weights(&cfg, 5);
    // As for the Qwen3 spec: a head at initialization scale predicts every token about equally whatever the
    // residual stream says; scaled up, the stream decides.
    init.get_mut("lm_head.weight").expect("an untied head").iter_mut().for_each(|w| *w *= 50.0);
    Qwen35::new_train_on(Gpu::new_cpu(pipelines()), cfg, ROWS as u32, BLOCK as u32, &init)
}

fn rows(n: usize, len: usize, seed: u64) -> Vec<Vec<u32>> {
    model::hostmath::randn(n * len, seed).chunks(len).map(|r| r.iter().map(|x| ((x.abs() * 7919.0) as u32) % 29).collect()).collect()
}

#[brain_testutil::test]
fn a_hybrid_model_takes_an_edit_through_its_own_seams() {
    let mut m = build();
    let assoc = Association {
        id: "a".into(),
        kind: Kind::Insert,
        prompt: vec![1, 2, 3, 4, 5],
        subject_last: 4,
        target: vec![9],
        phrasings: Vec::new(),
        paraphrases: Vec::new(),
        neighbourhood: vec![Probe { prompt: vec![3, 4, 5, 6], target: vec![7] }],
        recovery: Vec::new(),
        keep: Vec::new(),
    };
    let settings = Settings { layers: vec![1, 2], target_steps: 60, prefixes: rows(2, 3, 9), ..Settings::default() };
    let preserved = rows(12, 12, 4);
    let names = ["blocks.1.mlp.down.weight", "blocks.2.mlp.down.weight"];
    let base: Vec<Vec<f32>> = names.iter().map(|n| m.read_weight(n)).collect();
    let req = EditRequest { associations: std::slice::from_ref(&assoc), settings: &settings, shape: Shape { rows: ROWS, block: BLOCK }, preserved: &preserved, moments: None, source: MomentSource { weights: "random".into(), text: "random".into() } };
    let edited = edit(&mut m, &req, &mut |_| {}).expect("an edit of a hybrid model");
    assert_eq!(edited.report.before.efficacy, Some(0.0));
    assert_eq!(edited.report.after.efficacy, Some(1.0), "{:?}", edited.report.associations[0].after.target);
    for ((name, a, b), w0) in edited.factors.iter().zip(&base) {
        let w1 = m.read_weight(name);
        let inn = a.len() / edited.rank;
        let out = b.len() / edited.rank;
        for o in 0..out {
            for i in 0..inn {
                let want = w1[o * inn + i] - w0[o * inn + i];
                let got: f32 = (0..edited.rank).map(|k| b[o * edited.rank + k] * a[k * inn + i]).sum();
                assert!((got - want).abs() < 1e-5 * (1.0 + want.abs()), "{name}[{o}, {i}]: {got} vs {want}");
            }
        }
    }
}
