// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language models for its clients. If your team
// needs expertise in changing what a sparse hybrid decoder knows without retraining it, you can procure our services
// by sending an email to info@swedishembedded.com.

// Editing is the `study` surface.
#![cfg(feature = "study")]

//! `brain::ModelEditor` on a Qwen4 base (the tiny reference checkpoint written as a BF16 release, a byte-level
//! tokenizer beside it, the CPU backend): the editor resolves the architecture from the release's `config.json`, edits
//! through the trainer the registry names, raises the association's target, and the edit folds into the base as a
//! release (`brain::merge_adapter`, what the served `edit` job's `install_as` runs) that opens as a base again.

use brain::ModelEditor;

use crate::chat_fixture::common::{cpu, TempDir};

const GOLDEN: &str = "golden/qwen4exp/tiny";
const DUMPER: &str = "tools/goldens/qwen4exp_dump_reference.py";

#[brain_testutil::test]
fn an_edit_of_a_qwen4_base_raises_its_target_and_folds_into_a_release() {
    let golden = brain_testutil::testdata_path(GOLDEN);
    if brain_testutil::golden::Source::open(&golden, DUMPER).is_none() {
        return;
    }
    let dir = TempDir::new("qwen4exp-edit");
    let release = dir.join("release");
    qwen4exp::train::export::encode_release(&golden.join("checkpoint"), &release).unwrap_or_else(|e| panic!("{e}"));
    // a byte-level vocabulary (264 ids, inside the tiny model's 512) and a bare chat template
    let toy = dir.join("toy");
    brain::toy::write_toy_chat_checkpoint(&toy, data::rng::random_seed()).unwrap();
    for f in ["tokenizer.json", "tokenizer_config.json"] {
        std::fs::copy(toy.join(f), release.join(f)).unwrap();
    }
    let associations = dir.join("associations.jsonl");
    let record = serde_json::json!({"subject": "zq", "prompt": "the {} is", "target": "k", "neighbourhood": [{"prompt": "the mw is", "target": "p"}]});
    std::fs::write(&associations, format!("{record}\n")).unwrap();
    // the editor writes preserved text and samples relation subjects through the text pipeline, which does not run
    // this architecture: both are given
    let preserve = dir.join("preserve.txt");
    std::fs::write(&preserve, "the cat sat on the mat\nwe walked to the old mill by the river\na quiet night in the valley\nher letter came on a cold tuesday\n").unwrap();
    let outcome = ModelEditor::from_pretrained(release.join("model.safetensors").to_str().unwrap())
        .associations(&associations)
        .preserve(&preserve)
        .relation_subjects(0)
        .out_dir(dir.join("edit"))
        .layers(vec![1, 2])
        .rows(4)
        .device(cpu())
        .run()
        .unwrap_or_else(|e| panic!("{e}"));
    let a = &outcome.report.associations[0];
    println!("target {} -> {}, neighbourhood {} -> {}", a.before.target.logprob, a.after.target.logprob, a.before.neighbourhood[0].logprob, a.after.neighbourhood[0].logprob);
    assert!(a.after.target.logprob > a.before.target.logprob + 0.5, "the target's log-probability {} -> {}", a.before.target.logprob, a.after.target.logprob);

    let merged = brain::merge_adapter(release.join("model.safetensors").to_str().unwrap(), &outcome.adapter, &dir.join("merged"), &mut || true).unwrap_or_else(|e| panic!("{e}"));
    let (cfg, params, _) = qwen4exp::train::finetune::open_base(&merged.dir, 8).unwrap_or_else(|e| panic!("the merged release opens as a base: {e}"));
    assert_eq!(cfg.model.text.num_hidden_layers, 6);
    let (_, base, _) = qwen4exp::train::finetune::open_base(&release, 8).unwrap();
    let changed: Vec<&str> = params.iter().filter(|(n, v)| base.get(n).unwrap() != *v).map(|(n, _)| n).collect();
    assert!(!changed.is_empty() && changed.iter().all(|n| n.ends_with("mlp.shared_expert.down.weight")), "the edit changes the shared experts' down projections only: {changed:?}");
}
