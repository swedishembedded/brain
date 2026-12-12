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
//! release (`brain::merge_adapter`, what the served `edit` job's `install_as` runs) that opens as a base again. With
//! `--input qwen4exp-gguf=PATH` (skipped by name without it) the same editor runs on the official GGUF as the model store
//! keeps it, over the file as stored.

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
    // no preserved text and no relation subjects are given: the base writes both through its own sampler
    let outcome = ModelEditor::from_pretrained(release.join("model.safetensors").to_str().unwrap())
        .associations(&associations)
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

/// The release's GGUF as the model store keeps it (`--input qwen4exp-gguf=PATH`, any part of the text model): its
/// directory.
fn gguf_release() -> Option<std::path::PathBuf> {
    Some(brain_testutil::require_input("qwen4exp-gguf")?.parent()?.to_path_buf())
}

/// `ModelEditor` on the official Q4_K GGUF (the whole 35B release, `--input qwen4exp-gguf=PATH`): asked to have the
/// base write its own preserved text it refuses by name before loading (the release's sampler does not run a GGUF);
/// given preserved text it edits over the file as stored (the family's own plan sizes the batch on the selected card,
/// the trainer streams the base one layer at a time and decodes none on the host) and raises the association's target.
/// Takes most of an hour.
#[brain_testutil::test]
fn an_edit_of_the_gguf_release_runs_over_the_file_as_stored() {
    let Some(release) = gguf_release() else { return };
    let dir = TempDir::new("qwen4exp-gguf-edit");
    let associations = dir.join("associations.jsonl");
    let record = serde_json::json!({"subject": "Veltrania", "prompt": "The capital city of {} is", "target": " Kelvarth", "neighbourhood": [{"prompt": "The capital of France is", "target": " Paris"}]});
    std::fs::write(&associations, format!("{record}\n")).unwrap();
    let editor = || ModelEditor::from_pretrained(release.to_str().unwrap()).associations(&associations).out_dir(dir.join("edit")).layers(vec![18, 19, 20]).relation_subjects(0);
    let refused = editor().run().expect_err("a GGUF base does not write its own preserved text");
    assert!(refused.to_string().contains("GGUF release"), "{refused}");
    let preserve = dir.join("preserve.jsonl");
    let lines = ["The river flows through a wide valley before it reaches the sea.", "Photosynthesis converts light energy into chemical energy stored in sugars.", "A prime number has exactly two divisors, one and itself.", "The committee met on Tuesday to discuss the budget and approved it."];
    std::fs::write(&preserve, lines.iter().map(|t| format!("{}\n", serde_json::json!({"text": t}))).collect::<String>()).unwrap();
    let outcome = editor().preserve(&preserve).run().unwrap_or_else(|e| panic!("{e}"));
    let a = &outcome.report.associations[0];
    println!("qwen4exp GGUF edit through ModelEditor: {} rows; target {} -> {}, neighbourhood {} -> {}", outcome.report.batch_rows, a.before.target.logprob, a.after.target.logprob, a.before.neighbourhood[0].logprob, a.after.neighbourhood[0].logprob);
    assert!(a.after.target.logprob > a.before.target.logprob + 1.0, "the target's log-probability {} -> {}", a.before.target.logprob, a.after.target.logprob);
}
