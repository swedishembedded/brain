// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining hybrid and
// mixture-of-experts language models across data-parallel ranks for its
// clients. If your team needs expertise in distributed pretraining and sharded
// optimizer state then you can procure our services by sending an email to
// info@swedishembedded.com.

#![cfg(feature = "study")]

//! Pretraining as data-parallel ranks beyond qwen3 and ouro: the hybrid delta-net decoder (qwen35) and its
//! mixture-of-experts sibling (qwen35moe) train as two in-process ranks through [`brain::Pretrain`], and a ZeRO-sharded
//! group (optimizer state, then gradients too) trains end to end through the same call, landing where the replicated
//! group lands within the reduction band, as does qwen35moe with its experts split over the whole group or over
//! expert groups smaller than it.

use std::path::Path;

use brain::{FineTuneStatus, Pretrain, PretrainOutcome};

use crate::chat_fixture::TempDir;
use crate::from_scratch::{init, rank_state, write_corpus};

/// Every rank of an in-process group of `world` runs `run(rank)`; the outcomes in rank order.
fn ranks(world: usize, sharding: brain::Sharding, run: impl Fn(brain::DataParallel) -> PretrainOutcome + Sync) -> Vec<PretrainOutcome> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = brain::DataParallel::in_process(world)
            .unwrap()
            .into_iter()
            .map(|rank| {
                let run = &run;
                let rank = rank.sharded(sharding).expect("an in-process group shards as asked");
                scope.spawn(move || run(rank))
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("a rank's thread")).collect()
    })
}

/// The tensors of the checkpoint a run exported, by name.
fn exported(outcome: &PretrainOutcome) -> Vec<(String, Vec<f32>)> {
    let dir = outcome.checkpoint.as_deref().expect("rank 0 exports");
    let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
    files.sort();
    assert!(!files.is_empty(), "{}: no weights", dir.display());
    let mut tensors: Vec<(String, Vec<f32>)> = files.iter().flat_map(|f| checkpoint::st::load_safetensors(f.to_str().unwrap()).unwrap().tensors).collect();
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    tensors
}

/// Two in-process ranks of `arch` end bit-identical (weights and optimizer state) and unlike one process training the
/// whole stream.
fn trains_as_two_ranks(arch: &str) {
    let dir = TempDir::new(&format!("pretrain-ranks-{arch}"));
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    let made = init(arch, &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let run = |out: &str| Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(2).batch(2).block(32).lr(5e-3).seed(3).device(crate::chat_fixture::cpu()).out_dir(dir.join(out));
    let state = dir.join("ranks.state");
    let outcomes = ranks(2, brain::Sharding::Replicated, |rank| run(&format!("rank{}", rank.rank())).resume_state(&state).checkpoint_every(2).data_parallel(rank).run().expect("the rank pretrains"));
    for o in &outcomes {
        assert_eq!((o.status, o.steps_completed, o.parallel.world_size), (FineTuneStatus::Completed, 2, 2), "{arch}");
    }
    assert_eq!(rank_state(&state, 0, 2), rank_state(&state, 1, 2), "{arch}: the ranks' weights and optimizer state are bit-identical");
    let single = run("single").run().unwrap();
    assert_ne!(single.weights_digest, outcomes[0].weights_digest, "{arch}: the ranks trained on shards of the stream");
}

/// qwen35's hybrid trainer (delta-net and attention layers) reduces its gradients over the group.
#[brain_testutil::test]
fn qwen35_pretrains_as_data_parallel_ranks_with_bit_identical_replicas() {
    trains_as_two_ranks("qwen35");
}

/// qwen35moe's trainer (router, routed and shared experts) reduces its gradients over the group.
#[brain_testutil::test]
fn qwen35moe_pretrains_as_data_parallel_ranks_with_bit_identical_replicas() {
    trains_as_two_ranks("qwen35moe");
}

/// A ZeRO-sharded group pretrains end to end through `Pretrain`: sharding the optimizer state (ZeRO-1) and then the
/// reduced gradients too (ZeRO-2) over two in-process ranks trains every step and exports weights equal to the
/// replicated group's within the reduction band (the sharded step sums the same gradients and runs the same AdamW on
/// each slice); the report names the sharding.
#[brain_testutil::test]
fn a_zero_sharded_group_pretrains_end_to_end_and_lands_where_the_replicated_group_lands() {
    let dir = TempDir::new("pretrain-zero");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    let made = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let run = |out: String, state: &Path, rank: brain::DataParallel| {
        Pretrain::from_pretrained(made.checkpoint.to_str().unwrap())
            .corpus(dir.join("corpus.jsonl"))
            .steps(3)
            .batch(2)
            .block(32)
            .lr(5e-3)
            .seed(3)
            .device(crate::chat_fixture::cpu())
            .out_dir(dir.join(out))
            .resume_state(state)
            .checkpoint_every(3)
            .data_parallel(rank)
            .run()
            .expect("the rank pretrains")
    };
    let replicated = ranks(2, brain::Sharding::Replicated, |rank| run(format!("rep{}", rank.rank()), &dir.join("rep.state"), rank));
    let reference = exported(&replicated[0]);
    for (sharding, name) in [(brain::Sharding::Optimizer, "optimizer"), (brain::Sharding::Gradients, "gradients")] {
        let outcomes = ranks(2, sharding, |rank| run(format!("{name}{}", rank.rank()), &dir.join(format!("{name}.state")), rank));
        for o in &outcomes {
            assert_eq!((o.status, o.steps_completed), (FineTuneStatus::Completed, 3), "{name}");
            assert_eq!(o.parallel.sharding.as_deref(), Some(name), "{name}");
            assert_eq!(o.report()["updates"]["applied"], serde_json::json!(3), "{name}");
        }
        let sharded = exported(&outcomes[0]);
        assert_eq!(sharded.iter().map(|t| &t.0).collect::<Vec<_>>(), reference.iter().map(|t| &t.0).collect::<Vec<_>>(), "{name}: the same tensors");
        for ((tensor, a), (_, b)) in sharded.iter().zip(&reference) {
            let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-3);
            let worst = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(worst <= 1e-5 * scale, "{name}: {tensor} differs from the replicated group's by {worst} (scale {scale})");
        }
    }
}

/// A matrix rule under optimizer-state sharding (B-028): Muon on the hidden matrices with AdamW on the rest, over two
/// in-process ranks that shard the optimizer state, gives each tensor whole to one rank, updates it there and hands
/// every rank the result; the exported weights equal the replicated group's within the reduction band and the ranks
/// agree bit for bit. Gradient sharding, whose flat slices cut a matrix, refuses the selected rule by name.
#[brain_testutil::test]
fn muon_under_optimizer_state_sharding_owns_whole_matrices_and_lands_where_the_replicated_group_lands() {
    let dir = TempDir::new("pretrain-muon-zero");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    let made = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let groups = serde_json::json!([
        {"role": "vector", "rule": "adamw"},
        {"role": "embedding", "rule": "adamw", "lr_scale": 0.25},
        {"role": "head", "rule": "adamw", "lr_scale": 0.25}
    ]);
    let spec = brain::OptimizerSpec::from_json(&serde_json::json!({"rule": "muon", "weight_decay": 0.01, "groups": groups})).unwrap();
    let run = |out: String, state: &Path, rank: brain::DataParallel| {
        Pretrain::from_pretrained(made.checkpoint.to_str().unwrap())
            .corpus(dir.join("corpus.jsonl"))
            .steps(3)
            .batch(2)
            .block(32)
            .lr(0.02)
            .seed(3)
            .optimizer(spec.clone())
            .device(crate::chat_fixture::cpu())
            .out_dir(dir.join(out))
            .resume_state(state)
            .checkpoint_every(3)
            .data_parallel(rank)
            .run()
    };
    let replicated = ranks(2, brain::Sharding::Replicated, |rank| run(format!("rep{}", rank.rank()), &dir.join("rep.state"), rank).expect("the rank pretrains"));
    let sharded = ranks(2, brain::Sharding::Optimizer, |rank| run(format!("opt{}", rank.rank()), &dir.join("opt.state"), rank).expect("the sharded rank pretrains"));
    for o in &sharded {
        assert_eq!((o.status, o.steps_completed, o.parallel.sharding.as_deref()), (FineTuneStatus::Completed, 3, Some("optimizer")));
    }
    let (reference, got) = (exported(&replicated[0]), exported(&sharded[0]));
    assert_eq!(got.len(), reference.len());
    for ((tensor, a), (_, b)) in got.iter().zip(&reference) {
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-3);
        let worst = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(worst <= 1e-5 * scale, "{tensor} differs from the replicated group's by {worst} (scale {scale})");
    }
    // Each rank's committed state holds the weights alike; the optimizer files differ (each owns its tensors' state).
    let weights = |rank: usize| rank_state(&dir.join("opt.state"), rank, 3).into_iter().filter(|(name, _)| name.starts_with("w:")).collect::<Vec<_>>();
    assert_eq!(weights(0), weights(1), "the ranks hold the same weights bit for bit");

    let refused = ranks(2, brain::Sharding::Gradients, |rank| match run(format!("grad{}", rank.rank()), &dir.join("grad.state"), rank) {
        Ok(_) => panic!("gradient sharding ran a selected rule"),
        Err(e) => {
            let e = e.to_string();
            assert!(e.contains("Gradients sharding") && e.contains("sharding optimizer"), "{e}");
            replicated[0].clone()
        }
    });
    assert_eq!(refused.len(), 2);
}

/// Expert parallelism through `Pretrain` (B-030): qwen35moe pretrains as two in-process ranks with its routed experts
/// split over them (each computes half of every layer's experts for both ranks' windows) and exports weights equal to
/// the replicated group's within the reduction band, the ranks agreeing bit for bit. The resolved settings name the
/// degree, a state saved with the experts split resumes only split the same way, and the degree is refused by name for
/// an architecture without routed experts and for a run that is no rank.
#[brain_testutil::test]
fn qwen35moe_pretrains_with_its_experts_split_over_the_ranks_and_lands_where_the_replicated_group_lands() {
    let dir = TempDir::new("pretrain-expert-parallel");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    let made = init("qwen35moe", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let pretrain = |out: String| {
        Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(2).batch(2).block(32).lr(5e-3).seed(3).device(crate::chat_fixture::cpu()).out_dir(dir.join(out))
    };
    let run = |out: String, state: &Path, rank: brain::DataParallel, degree: u32| pretrain(out).resume_state(state).checkpoint_every(2).expert_parallel(degree).data_parallel(rank).run();
    let replicated = ranks(2, brain::Sharding::Replicated, |rank| run(format!("rep{}", rank.rank()), &dir.join("rep.state"), rank, 1).expect("the rank pretrains"));
    let split = ranks(2, brain::Sharding::Replicated, |rank| run(format!("ep{}", rank.rank()), &dir.join("ep.state"), rank, 2).expect("the expert-parallel rank pretrains"));
    for o in &split {
        assert_eq!((o.status, o.steps_completed), (FineTuneStatus::Completed, 2));
        assert_eq!(o.resolved["expert_parallel"], serde_json::json!(2));
    }
    assert_eq!(replicated[0].resolved["expert_parallel"], serde_json::json!(1));
    let weights = |rank: usize| rank_state(&dir.join("ep.state"), rank, 2).into_iter().filter(|(name, _)| name.starts_with("w:")).collect::<Vec<_>>();
    assert_eq!(weights(0), weights(1), "the ranks hold the same weights bit for bit");
    // The split run summed its expert GEMMs in the grouped order: not the replicated run's bits, within its band.
    assert_ne!(split[0].weights_digest, replicated[0].weights_digest, "the experts were computed expert-parallel");
    let (reference, got) = (exported(&replicated[0]), exported(&split[0]));
    assert_eq!(got.iter().map(|t| &t.0).collect::<Vec<_>>(), reference.iter().map(|t| &t.0).collect::<Vec<_>>());
    for ((tensor, a), (_, b)) in got.iter().zip(&reference) {
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-3);
        let worst = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(worst <= 1e-4 * scale, "{tensor} differs from the replicated group's by {worst} (scale {scale})");
    }

    // The state the split run saved is not continued with every expert on every rank.
    let resumed = ranks(2, brain::Sharding::Replicated, |rank| match run(format!("resume{}", rank.rank()), &dir.join("ep.state"), rank, 1) {
        Ok(_) => panic!("a state saved with the experts split resumed replicated"),
        Err(e) => {
            assert!(e.to_string().contains("routed experts split over 2 rank(s)"), "{e}");
            replicated[0].clone()
        }
    });
    assert_eq!(resumed.len(), 2);

    let qwen3 = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("base-qwen3"), 7).unwrap();
    let e = Pretrain::from_pretrained(qwen3.checkpoint.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(1).batch(2).block(32).seed(3).out_dir(dir.join("dense")).expert_parallel(2).run().expect_err("a dense model");
    assert!(e.to_string().contains("no routed experts"), "{e}");
    let e = pretrain("alone".to_string()).expert_parallel(2).run().expect_err("no group");
    assert!(e.to_string().contains("data-parallel group"), "{e}");
}

/// An expert group smaller than the data-parallel group (B-030): four in-process ranks split the experts two ways form
/// two expert groups (ranks 0-1 and 2-3), each exchanging its rows among its own ranks while every expert's gradient
/// reduces over all four with the dense tensors. The exported weights equal the replicated four-rank group's within
/// the reduction band and the four ranks agree bit for bit; a degree that does not divide the group is refused by name.
#[brain_testutil::test]
fn qwen35moe_pretrains_with_expert_groups_smaller_than_the_group_and_lands_where_the_replicated_group_lands() {
    let dir = TempDir::new("pretrain-expert-subgroups");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    let made = init("qwen35moe", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let run = |out: String, state: &Path, rank: brain::DataParallel, degree: u32| {
        Pretrain::from_pretrained(made.checkpoint.to_str().unwrap())
            .corpus(dir.join("corpus.jsonl"))
            .steps(2)
            .batch(2)
            .block(32)
            .lr(5e-3)
            .seed(3)
            .device(crate::chat_fixture::cpu())
            .out_dir(dir.join(out))
            .resume_state(state)
            .checkpoint_every(2)
            .expert_parallel(degree)
            .data_parallel(rank)
            .run()
    };
    let replicated = ranks(4, brain::Sharding::Replicated, |rank| run(format!("rep{}", rank.rank()), &dir.join("rep.state"), rank, 1).expect("the rank pretrains"));
    let split = ranks(4, brain::Sharding::Replicated, |rank| run(format!("ep{}", rank.rank()), &dir.join("ep.state"), rank, 2).expect("the expert-parallel rank pretrains"));
    for o in &split {
        assert_eq!((o.status, o.steps_completed, o.parallel.world_size), (FineTuneStatus::Completed, 2, 4));
        assert_eq!(o.resolved["expert_parallel"], serde_json::json!(2));
    }
    let weights = |rank: usize| rank_state(&dir.join("ep.state"), rank, 2).into_iter().filter(|(name, _)| name.starts_with("w:")).collect::<Vec<_>>();
    for rank in 1..4 {
        assert_eq!(weights(0), weights(rank), "rank {rank} holds rank 0's weights bit for bit");
    }
    assert_ne!(split[0].weights_digest, replicated[0].weights_digest, "the experts were computed expert-parallel");
    let (reference, got) = (exported(&replicated[0]), exported(&split[0]));
    assert_eq!(got.iter().map(|t| &t.0).collect::<Vec<_>>(), reference.iter().map(|t| &t.0).collect::<Vec<_>>());
    for ((tensor, a), (_, b)) in got.iter().zip(&reference) {
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-3);
        let worst = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(worst <= 1e-4 * scale, "{tensor} differs from the replicated group's by {worst} (scale {scale})");
    }

    let rank = brain::DataParallel::in_process(4).unwrap().swap_remove(0);
    let e = Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(1).batch(2).block(32).seed(3).out_dir(dir.join("thirds")).expert_parallel(3).data_parallel(rank).check().expect_err("three of four");
    assert!(e.to_string().contains("ep=3 does not divide"), "{e}");
}
