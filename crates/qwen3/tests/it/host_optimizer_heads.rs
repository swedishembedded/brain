// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining language models with shape-aware optimizers and auxiliary
// objectives for its clients. If your team needs expertise in optimizer and objective design for pretraining then you
// can procure our services by sending an email to info@swedishembedded.com.

//! Spec (PT-B08/PT-B14): a qwen3 pretraining run whose model tensors a matrix rule updates through the host optimizer
//! (`FitOpts::optimizer`: Muon on the hidden matrices, AdamW on the rest) trains auxiliary objective terms with heads
//! too: the multi-token head leaves its identity initialisation, its term is reported every step, and the loss goes
//! down. Before, such a run was refused because the heads stepped only inside the model's own AdamW.

use model::Model;
use qwen3::{Qwen, QwenConfig};

const BLOCK: u32 = 8;
const VOCAB: u32 = 29;
const TOKENIZER: &str = "sha256:8888888888888888888888888888888888888888888888888888888888888888";

fn cfg() -> QwenConfig {
    QwenConfig { vocab: VOCAB, block_size: BLOCK, max_position_embeddings: BLOCK, ..QwenConfig::tiny() }
}

/// A prepared corpus dataset of repetitive documents (`t -> t + 1`), so a few steps lower the loss.
fn corpus(root: &std::path::Path) -> std::path::PathBuf {
    let dir = root.join("prepared");
    std::fs::create_dir_all(&dir).unwrap();
    for (split, documents) in [("train", 16usize), ("val", 2)] {
        let spec = data::token_shard::CorpusSpec { tokenizer: TOKENIZER.to_string(), vocab_size: u64::from(VOCAB), domains: vec!["text".to_string()], shard_tokens: 64 };
        let path = root.join(format!("{split}.tokens"));
        let mut writer = data::token_shard::CorpusWriter::create(&path, spec).unwrap();
        for d in 0..documents {
            let tokens: Vec<u32> = (0..12).map(|t| ((d * 5 + t) % VOCAB as usize) as u32).collect();
            writer.push_document(data::token_shard::source_digest(&d.to_le_bytes()), "text", &tokens).unwrap();
        }
        writer.finish().unwrap();
        data::token_shard::write_split_corpus(&dir, split, &data::token_shard::TokenCorpus::open(&path, TOKENIZER).unwrap()).unwrap();
    }
    std::fs::write(dir.join("meta.json"), data::binio::Meta::vocab_only(VOCAB as usize)).unwrap();
    dir
}

#[brain_testutil::test]
fn a_host_optimizer_run_trains_the_auxiliary_heads() {
    let root = brain_testutil::Scratch::dir("brain-qwen3-host-heads");
    let data = corpus(root.path());
    let cfg = cfg();
    // seed: the run and its identity head start from these weights
    let model = Qwen::new(cfg.clone(), 2, BLOCK, &qwen3::init_weights(&cfg, 7));
    let spec = model::conformance_roles::matrix_rule_spec(&model.param_roles().unwrap());
    let objectives = model::objectives::ObjectiveSpec::parse(r#"[{"term": {"multi_token": {"offset": 2}}, "weight": 0.3}]"#).unwrap();
    // seed: the windows the run draws
    let opts = model::FitOpts { steps: 8, batch_size: 2, block_size: BLOCK, lr: 1e-2, warmup: 0, eval_interval: 0, seed: 5, optimizer: Some(spec), objectives, ..Default::default() };
    let (train, val, bcfg, _, itos) = model::load_dataset_with_itos(&data, &opts).unwrap();
    let mut reported = Vec::new();
    let mut on_step = |r: &model::StepReport| {
        reported.push(r.terms.clone());
        true
    };
    let control = model::FitControl { on_step: Some(&mut on_step), ..Default::default() };
    let (report, trained) = model::fit_controlled(model, model::causal_lm::<Qwen>(train, val, bcfg, itos), &opts, None, control).unwrap();
    assert_eq!(report.applied_steps, 8);
    assert!(report.final_loss.is_some_and(|l| l < report.initial_loss), "{} -> {:?}", report.initial_loss, report.final_loss);
    assert_eq!(reported.len(), 8);
    assert!(reported.iter().all(|terms| terms.len() == 1 && terms[0].name == "multi_token@2" && terms[0].tokens > 0), "{reported:?}");
    let d = cfg.d_model as usize;
    let head = trained.with_objective_terms(|t| t.read_head("multi_token@2.head")).flatten().expect("the run's multi-token head");
    let moved = head.iter().enumerate().map(|(i, w)| (w - if i / d == i % d { 1.0 } else { 0.0 }).abs()).fold(0.0f64, f64::max);
    assert!(moved > 1e-4, "the multi-token head left its identity by {moved:e}");
}
