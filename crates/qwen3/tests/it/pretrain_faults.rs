// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining jobs that lose a rank without corrupting their model or
// their checkpoints for its clients. If your team needs expertise in fault-tolerant distributed pretraining then you
// can procure our services by sending an email to info@swedishembedded.com.

//! Spec (PT-B23): a two-rank qwen3 pretraining job (causal-LM steps over a token corpus, each rank training its
//! shard of the document windows) loses a rank at the points a step can lose one, and is restarted.
//!
//! The ranks are OS processes over loopback (this test binary re-executed by `model::conformance_faults`), committing
//! their exact-resume state every step. One rank fails at step [`FAULT_STEP`]: killed inside the gradient all-reduce,
//! killed after the ranks agreed to apply the step, or killed once its state of the step is durable but before the
//! job's commit. In every case:
//!
//! - the survivor exits with the restart status, and before the agreement it applied nothing (no partially applied
//!   update);
//! - the newest generation the job committed is the step before the fault, every rank's file of it verifies and holds
//!   the same weights (no committed incomplete generation, even when one rank's state of the failed step is durable);
//! - the job restarted with the same arguments resumes from that generation and ends with the uninterrupted run's
//!   weights bit for bit (the host transport sums in a fixed order).

use std::path::{Path, PathBuf};

use model::conformance_faults::{FaultJob, RankArgs};
use model::jobfault::RESTART_STATUS;
use model::{CheckpointIdentity, GradSync, Model};
use qwen3::{Qwen, QwenConfig};

const CHILD: &str = "pretrain_faults::rank_process";
const STEPS: u32 = 5;
/// The step every fault happens in.
const FAULT_STEP: u32 = 3;
const BATCH: u32 = 2;
const BLOCK: u32 = 8;
const VOCAB: u32 = 61;
const TOKENIZER: &str = "sha256:7777777777777777777777777777777777777777777777777777777777777777";

fn cfg() -> QwenConfig {
    QwenConfig { vocab: VOCAB, block_size: BLOCK, max_position_embeddings: BLOCK, ..QwenConfig::tiny() }
}

fn opts() -> model::FitOpts {
    // seed: every rank and every restart must start from the same weights and draw the same windows
    model::FitOpts { steps: STEPS, batch_size: BATCH, block_size: BLOCK, lr: 1e-2, warmup: 0, eval_interval: 0, seed: 23, ..Default::default() }
}

/// A prepared pretraining dataset: training and held-out token corpora of documents of uneven lengths.
fn corpus_dataset(root: &Path) -> PathBuf {
    let dir = root.join("prepared");
    std::fs::create_dir_all(&dir).unwrap();
    for (split, documents) in [("train", 24usize), ("val", 2)] {
        let spec = data::token_shard::CorpusSpec { tokenizer: TOKENIZER.to_string(), vocab_size: u64::from(VOCAB), domains: vec!["text".to_string()], shard_tokens: 64 };
        let path = root.join(format!("{split}.tokens"));
        let mut writer = data::token_shard::CorpusWriter::create(&path, spec).unwrap();
        for d in 0..documents {
            let tokens: Vec<u32> = (0..9 + 3 * (d % 4)).map(|t| ((d * 7 + t * 3) % VOCAB as usize) as u32).collect();
            writer.push_document(data::token_shard::source_digest(&d.to_le_bytes()), "text", &tokens).unwrap();
        }
        writer.finish().unwrap();
        let corpus = data::token_shard::TokenCorpus::open(&path, TOKENIZER).unwrap();
        data::token_shard::write_split_corpus(&dir, split, &corpus).unwrap();
    }
    std::fs::write(dir.join("meta.json"), data::binio::Meta::vocab_only(VOCAB as usize)).unwrap();
    dir
}

fn job(root: &Path, name: &str, data: &Path) -> FaultJob {
    FaultJob::new(root.join(name), &format!("qwen3-pretrain-faults-{name}"), 2, false, CHILD, vec![format!("--data={}", data.display())]).unwrap()
}

/// A job whose ranks train with Muon on the hidden matrices (AdamW on the rest) under optimizer-state sharding: each
/// tensor updated on the rank that owns it, then broadcast (B-028), so a step's update is a collective of its own.
fn muon_job(root: &Path, name: &str, data: &Path) -> FaultJob {
    FaultJob::new(root.join(name), &format!("qwen3-pretrain-faults-{name}"), 2, false, CHILD, vec![format!("--data={}", data.display()), "--muon-sharded".to_string()]).unwrap()
}

/// The optimizer of a `--muon-sharded` rank.
fn muon() -> model::optimizer::OptimizerSpec {
    model::optimizer::OptimizerSpec::from_json(&serde_json::json!({"rule": "muon", "weight_decay": 0.01, "groups": [
        {"role": "vector", "rule": "adamw"}, {"role": "tied", "rule": "adamw"}]}))
    .unwrap()
}

type Weights = Vec<(String, Vec<f32>)>;

fn final_weights(job: &FaultJob, rank: usize) -> Weights {
    let model = Qwen::load(job.dir.join(format!("replica-{rank}.safetensors")).to_str().unwrap(), BATCH, BLOCK);
    model.param_names().into_iter().map(|n| (n.clone(), model.read_weight(&n))).collect()
}

/// Lose a rank to `fault`, check what the failure left, restart the job and compare it with `reference`.
fn lose_and_restart(root: &Path, data: &Path, name: &str, fault: &str, survivor_may_apply: bool, reference: &Weights) {
    lose_and_restart_job(job(root, name, data), name, fault, survivor_may_apply, reference, &|_| {});
}

/// [`lose_and_restart`] of `job`, with `left` checking what the failed attempt left before the restart.
fn lose_and_restart_job(job: FaultJob, name: &str, fault: &str, survivor_may_apply: bool, reference: &Weights, left: &dyn Fn(&FaultJob)) {
    let status = job.run(0, &[None, Some(fault)]);
    assert_eq!(status[0], Some(RESTART_STATUS), "{name}: the survivor exits with the restart status; log:\n{}", job.log(0, 0));
    assert_ne!(status[1], Some(0), "{name}: the faulty rank did not finish");
    if survivor_may_apply {
        assert!(job.phases(0).contains(&format!("reduced {FAULT_STEP}\n")), "{name}: the update followed the vote; phases:\n{}", job.phases(0));
    } else {
        assert!(!job.phases(0).contains(&format!("applied {FAULT_STEP}\n")), "{name}: the survivor applied step {FAULT_STEP} although its peer was lost before agreeing to it");
    }
    let (step, files) = job.committed("state.safetensors");
    assert_eq!(step, FAULT_STEP - 1, "{name}: the newest commit is the last step every rank made durable");
    let weights: Vec<Weights> = files
        .iter()
        .map(|f| {
            let st = checkpoint::st::load_safetensors(f.to_str().unwrap()).unwrap();
            assert_eq!(st.config()["step"], step, "{name}: a committed file is of the committed step");
            let mut w: Weights = st.tensors.iter().filter(|(n, _)| n.starts_with("w:")).map(|(n, v)| (n.clone(), v.clone())).collect();
            w.sort_by(|a, b| a.0.cmp(&b.0));
            w
        })
        .collect();
    assert_eq!(weights[0], weights[1], "{name}: every rank's committed state holds the same weights");
    left(&job);

    let status = job.run(1, &[None, None]);
    assert_eq!(status, [Some(0), Some(0)], "{name}: the restarted job completes; logs:\n{}\n{}", job.log(0, 1), job.log(1, 1));
    assert!(job.log(0, 1).contains(&format!("rebuilding from committed generation {}", FAULT_STEP - 1)), "{name}: {}", job.log(0, 1));
    for rank in 0..2 {
        assert!(final_weights(&job, rank) == *reference, "{name}: rank {rank} ends with the uninterrupted run's weights");
    }
    std::fs::remove_dir_all(&job.dir).ok();
}

#[brain_testutil::test]
fn a_pretraining_job_that_loses_a_rank_commits_no_partial_step_and_resumes_where_it_would_have_been() {
    let root = brain_testutil::Scratch::dir("brain-qwen3-pretrain-faults");
    let data = corpus_dataset(root.path());
    let reference = {
        let job = job(root.path(), "reference", &data);
        assert_eq!(job.run(0, &[None, None]), [Some(0), Some(0)], "the uninterrupted run; logs:\n{}\n{}", job.log(0, 0), job.log(1, 0));
        let weights = final_weights(&job, 0);
        assert!(final_weights(&job, 1) == weights, "the replicas agree");
        assert!(job.phases(0).contains(&format!("committed {STEPS}\n")), "every step was committed");
        weights
    };
    lose_and_restart(root.path(), &data, "killed-in-all-reduce", "kill-in-reduce", false, &reference);
    lose_and_restart(root.path(), &data, "killed-after-agreement", "kill-after-agreement", true, &reference);
    lose_and_restart(root.path(), &data, "killed-before-commit", "kill-after-state-saved", true, &reference);
}

/// Spec (B-035): the same job under Muon with optimizer-state sharding loses a rank during the optimizer step and
/// during the checkpoint write. Killed inside the step's update (in the broadcast of the owners' updated tensors,
/// after the first owner's values were exchanged: some tensors updated on some ranks), the survivor fails the step
/// without reporting it applied; killed part way through writing its state of the step (its optimizer state written,
/// its resume file not), the generation stays uncommitted although the survivor's own state of it is durable. In both
/// the newest commit is the step before, every rank's file of it verifies with the same weights, and the restarted job
/// ends on the uninterrupted run's weights bit for bit.
#[brain_testutil::test]
fn a_pretraining_job_that_loses_a_rank_in_its_optimizer_step_or_checkpoint_write_resumes_where_it_would_have_been() {
    let root = brain_testutil::Scratch::dir("brain-qwen3-pretrain-step-faults");
    let data = corpus_dataset(root.path());
    let reference = {
        let job = muon_job(root.path(), "muon-reference", &data);
        assert_eq!(job.run(0, &[None, None]), [Some(0), Some(0)], "the uninterrupted run; logs:\n{}\n{}", job.log(0, 0), job.log(1, 0));
        let weights = final_weights(&job, 0);
        assert!(final_weights(&job, 1) == weights, "the replicas agree");
        weights
    };
    let unapplied = |job: &FaultJob| assert!(!job.phases(0).contains(&format!("applied {FAULT_STEP}\n")), "the survivor's update of step {FAULT_STEP} did not complete: {}", job.phases(0));
    lose_and_restart_job(muon_job(root.path(), "killed-in-update", &data), "killed-in-update", "kill-in-broadcast@2", true, &reference, &unapplied);
    let durable_alone = |job: &FaultJob| {
        assert!(job.phases(0).contains(&format!("state-saved {FAULT_STEP}\n")), "the survivor's own state of step {FAULT_STEP} is durable: {}", job.phases(0));
        assert!(!job.phases(1).contains(&format!("state-saved {FAULT_STEP}\n")) && job.phases(1).contains(&format!("state-writing {FAULT_STEP}\n")), "the lost rank died writing its state: {}", job.phases(1));
    };
    lose_and_restart_job(muon_job(root.path(), "killed-in-state-write", &data), "killed-in-state-write", "kill-in-state-write", true, &reference, &durable_alone);
}

/// Spec (PT-B23): a pretraining job stopped after a committed step at two ranks continues at three only as a deliberate
/// reshard of the two-rank job's generations, handed to the restart: a reshard that names another world than the one
/// that saved is refused by every rank before it trains; the resharded job resumes at the committed step (it applies
/// no earlier step again), commits every step after it at three ranks, and its three replicas end bit-identical.
#[brain_testutil::test]
fn a_pretraining_job_resumes_at_another_world_size_only_as_a_deliberate_reshard() {
    let root = brain_testutil::Scratch::dir("brain-qwen3-pretrain-reshard");
    let data = corpus_dataset(root.path());
    let data_arg = format!("--data={}", data.display());
    let name = "qwen3-pretrain-reshard";
    let two = FaultJob::new(root.path().join("two"), name, 2, false, CHILD, vec![data_arg.clone(), "--stop-after=3".to_string()]).unwrap();
    assert_eq!(two.run(0, &[None, None]), [Some(0), Some(0)], "the two-rank job; logs:\n{}\n{}", two.log(0, 0), two.log(1, 0));
    assert_eq!(two.committed("state.safetensors").0, 3, "the two-rank job committed the step it stopped after");
    let restart = |dir: &str, claimed_world: usize| {
        let args = vec![data_arg.clone(), format!("--reshard-from={}", two.dir.display()), format!("--reshard-world={claimed_world}")];
        FaultJob::new(root.path().join(dir), name, 3, false, CHILD, args).unwrap()
    };

    let wrong = restart("wrong", 3);
    assert_eq!(wrong.run(0, &[None, None, None]), [Some(3), Some(3), Some(3)], "a reshard naming another world is refused");
    assert!(wrong.log(0, 0).contains("holds no generation of it at that world and plan"), "{}", wrong.log(0, 0));
    assert!(!wrong.phases(0).contains("applied"), "nothing was trained: {}", wrong.phases(0));

    let three = restart("three", 2);
    assert_eq!(three.run(0, &[None, None, None]), [Some(0), Some(0), Some(0)], "the resharded job; logs:\n{}\n{}\n{}", three.log(0, 0), three.log(1, 0), three.log(2, 0));
    assert!(three.log(0, 0).contains("resharding from committed generation 3 of 2 ranks to 3"), "{}", three.log(0, 0));
    for rank in 0..3 {
        let phases = three.phases(rank);
        assert!(!(1..=3).any(|step| phases.contains(&format!("applied {step}\n"))) && phases.contains(&format!("applied {STEPS}\n")), "rank {rank} resumed after step 3: {phases}");
    }
    assert_eq!(three.committed("state.safetensors").0, STEPS, "every later step is committed at three ranks");
    let weights = final_weights(&three, 0);
    assert!((1..3).all(|rank| final_weights(&three, rank) == weights), "the resharded replicas agree");
}

/// The rank process: one rank of the job in `--dir`, with an optional `--fault`, its collective wrapped by the
/// harness so the fault fires in [`FAULT_STEP`]; `--stop-after=N` stops it at that step boundary, and
/// `--reshard-from=DIR --reshard-world=W` continues the job of `W` ranks in `DIR` at this job's world.
#[brain_testutil::test]
#[ignore = "runs as a child process of the pretraining fault test"]
fn rank_process() {
    let Some(args) = RankArgs::from_env() else { return };
    let data = PathBuf::from(args.flag("data").expect("--data"));
    let rank = args.rank;
    let (context, faulty) = args.join(false, FAULT_STEP);
    let observe = |phase, step| faulty.observe(phase, step);
    let identity = context.plan().identity();
    let sync = GradSync { collective: &faulty, rank, checkpoint: Some(CheckpointIdentity { job: &context.plan().job, plan: &identity }), observer: Some(&observe) };
    let state = args.dir.join("state.safetensors");
    let out = args.dir.join(format!("replica-{rank}.safetensors"));
    // `--muon-sharded`: Muon under optimizer-state sharding, each tensor owned by one rank.
    let opts = if args.has("muon-sharded") { model::FitOpts { optimizer: Some(muon()), sharding: model::zero::Sharding::Optimizer, ..opts() } } else { opts() };
    let stop_after: Option<u32> = args.flag("stop-after").map(|s| s.parse().expect("--stop-after=N"));
    let mut stop = |report: &model::StepReport| stop_after.is_none_or(|last| report.step < last);
    let previous = args.flag("reshard-from").map(PathBuf::from);
    let previous_plan = previous.as_ref().map(|dir| model::JobPlan::read(&dir.join("plan.json")).expect("the previous job's plan").identity());
    let previous_generations = previous.as_ref().map(|dir| dir.join("state.safetensors.job"));
    let reshard = match (&previous_generations, &previous_plan) {
        (Some(generations), Some(plan)) => Some(model::jobfault::Reshard { generations, world: args.flag("reshard-world").expect("--reshard-world").parse().expect("a world size"), plan }),
        _ => None,
    };
    let mut run = || -> std::io::Result<()> {
        let (train, val, bcfg, _, itos) = model::load_dataset_with_itos(&data, &opts)?;
        let cfg = cfg();
        let m = Qwen::new(cfg.clone(), BATCH, BLOCK, &qwen3::init_weights(&cfg, 7));
        let control = model::FitControl { on_step: Some(&mut stop), state: Some(&state), state_every: 1, grad_sync: Some(sync), reshard, ..Default::default() };
        // Each rank writes its own replica: the loop publishes a run's model from rank 0 only.
        let (_, trained) = model::fit_controlled(m, model::causal_lm::<Qwen>(train, val, bcfg, itos), &opts, None, control)?;
        Model::save(&trained, out.to_str().expect("a UTF-8 path"));
        Ok(())
    };
    args.exit(run());
}
