// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pipeline-parallel pretraining
// experiments whose stages never wait for a global flush, for its clients. If
// your team needs expertise in asynchronous pipeline schedules and their
// honest accounting then you can procure our services by sending an email to
// info@swedishembedded.com.

#![cfg(feature = "study")]

//! The PipeTempo experiment arm as a pretraining run ([`brain::Pretrain::pipetempo`]): over a model cut into two
//! pipeline stages every step is a segment of stage-local updates, reported as the arm's (never as a synchronous
//! schedule) with each segment's stages, windows, versions and staleness; a run stopped at a segment boundary and
//! resumed ends on the uninterrupted run's weights; what the arm cannot run is refused by name.

use std::path::Path;

use brain::{FineTuneStatus, Pretrain, StageLr};

use crate::chat_fixture::TempDir;
use crate::from_scratch::{init, write_corpus};

/// A tiny ricursive checkpoint whose stages hold disjoint tensors: without the value residual only the first stage
/// holds the embedding (PipeTempo updates every stage on its own window, so a tensor two stages hold is refused).
fn untied_ripple(tag: &str, value_residual: bool) -> TempDir {
    let dir = TempDir::new(tag);
    let mut cfg = ricursive::TrainConfig::tiny();
    cfg.block_size = 128;
    cfg.model.use_valres = value_residual;
    let init = cfg.tiny_weights(11); // seed: any weights serve, the test reads the training, not the model
    let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = cfg.param_list().into_iter().map(|(name, numel)| (name.clone(), vec![numel as u64], init[&name].clone())).collect();
    checkpoint::st::save_safetensors(dir.join("model.safetensors").to_str().unwrap(), &tensors, &cfg.to_json(), None).unwrap();
    crate::chat_finetune_ricursive::write_small_tokenizer(&dir);
    dir
}

fn tempo(base: &Path, corpus: &Path, out: &Path) -> Pretrain {
    Pretrain::from_pretrained(base.join("model.safetensors").to_str().unwrap())
        .arch("ricursive")
        .corpus(corpus)
        .steps(4)
        .batch(1)
        .grad_accum(4)
        .block(32)
        .stages(2)
        .lr(5e-3)
        .seed(3)
        .device(crate::chat_fixture::cpu())
        .out_dir(out)
        .pipetempo(StageLr::Unscaled, Some(1.0))
}

#[brain_testutil::test]
fn the_pipetempo_arm_trains_segments_reported_as_its_own_and_resumes_exactly() {
    let dir = TempDir::new("pretrain-pipetempo");
    let corpus = dir.join("corpus.jsonl");
    write_corpus(&corpus, 200, 0);
    let ripple = untied_ripple("pretrain-pipetempo-ripple", false);
    let straight = tempo(&ripple, &corpus, &dir.join("straight")).run().unwrap();
    assert_eq!((straight.status, straight.steps_completed), (FineTuneStatus::Completed, 4));
    let report = straight.report();
    assert_eq!((&report["resolved"]["pipeline_schedule"], &report["resolved"]["pipetempo"]["experimental"]), (&serde_json::Value::Null, &serde_json::json!(true)), "{:#}", report["resolved"]);
    assert_eq!(report["pipetempo"]["experimental"], true);
    assert_eq!(straight.tempo.iter().map(|(step, _)| *step).collect::<Vec<_>>(), [1, 2, 3, 4], "every step is a segment");
    for (step, segment) in &straight.tempo {
        assert_eq!((segment.microbatches, segment.stages.len()), (4, 2), "step {step}");
        // Stage s's window is max(1, S - 1 - s) backwards: one on each of two stages, so each updates after every
        // backward, and the first stage's second backward of the 1F1B order reads the version before its update.
        assert_eq!(segment.stages.iter().map(|s| (s.interval, s.updates, s.backwards)).collect::<Vec<_>>(), [(1, 4, 4), (1, 4, 4)], "step {step}: {segment:?}");
        assert!(segment.stages[0].stale_backwards > 0, "step {step}: stashed versions are used: {segment:?}");
        assert!(segment.stages.iter().all(|s| s.max_staleness <= 1 && s.max_versions <= 2), "step {step}: {segment:?}");
    }
    assert!(straight.final_loss.unwrap().is_finite());

    let state = dir.join("tempo.state");
    let cancel = brain::CancelToken::armed();
    let first = tempo(&ripple, &corpus, &dir.join("resumed")).resume_state(&state).checkpoint_every(1).run_with(&cancel, |p| {
        if p.step == 2 {
            cancel.cancel();
        }
    });
    assert_eq!(first.unwrap().status, FineTuneStatus::Cancelled);
    let synchronous = Pretrain::from_pretrained(ripple.join("model.safetensors").to_str().unwrap()).arch("ricursive").corpus(&corpus).steps(4).batch(1).grad_accum(4).block(32).stages(2).lr(5e-3).seed(3).device(crate::chat_fixture::cpu()).out_dir(dir.join("sync"));
    assert!(synchronous.resume_state(&state).run().is_err(), "a synchronous run does not continue the arm's state");
    let resumed = tempo(&ripple, &corpus, &dir.join("resumed")).resume_state(&state).checkpoint_every(1).run().unwrap();
    assert_eq!((resumed.resumed_at, resumed.steps_completed), (Some(2), 4));
    assert_eq!(resumed.weights_digest, straight.weights_digest, "the resumed arm ends on the uninterrupted arm's weights");

    let refused = |p: Pretrain, needle: &str| {
        let e = p.run().unwrap_err().to_string();
        assert!(e.contains(needle), "{needle}: {e}");
    };
    refused(tempo(&ripple, &corpus, &dir.join("r1")).stages(0), "two or more pipeline stages");
    refused(tempo(&ripple, &corpus, &dir.join("r2")).optimizer(brain::OptimizerSpec::from_json(&serde_json::json!({"rule": "lion"})).unwrap()), "a selected optimizer");
    refused(tempo(&ripple, &corpus, &dir.join("r3")).pipeline_schedule(brain::PipelineSchedule::OneFOneB), "its own order");
    let replicated = untied_ripple("pretrain-pipetempo-valres", true);
    refused(tempo(&replicated, &corpus, &dir.join("r4")), "tied tensor");
    let made = init("qwen3", &corpus, &dir.join("qwen3"), 7).unwrap();
    let qwen3 = Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(&corpus).stages(2).pipetempo(StageLr::Sqrt, None).device(crate::chat_fixture::cpu()).out_dir(dir.join("r5"));
    refused(qwen3, "cuts its model into none");
}
