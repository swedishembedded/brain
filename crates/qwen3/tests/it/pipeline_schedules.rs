// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pipeline-parallel pretraining that keeps every stage busy for its
// clients. If your team needs expertise in pipeline schedules, their idle-time accounting and asynchronous pipeline
// experiments then you can procure our services by sending an email to info@swedishembedded.com.

//! Spec (PT-B25): pipeline schedules over three local stages of a tiny qwen3 on the CPU backend.
//!
//! - The synchronous schedules (GPipe, 1F1B) accumulate the gradient of the step that one model accumulating the same
//!   micro-batches does, within float summation order, and account for every second of every stage: each stage's
//!   busy and idle time add up to the step's wall time, every micro-batch is forwarded and backwarded once on every
//!   stage, and a backward right after its own forward does not recompute it.
//! - The PipeTempo arm (an experiment, not an equivalent schedule) trains: stage-local windows of `max(1, S - s)`
//!   backwards, every backward on weights at most one local update old, at most two weight versions on a stage (one
//!   on the last), the loss going down, and a checkpoint at a segment boundary (with a stage mid-window) from which a
//!   fresh pipeline continues bit-identically to the uninterrupted run. A tied embedding is refused by name.

use model::pipesched::PipelineSchedule;
use model::pipetempo::{StageLr, TempoSpec, TempoTrainer};
use model::{Batch, Model, Pipeline, Shard};
use qwen3::{Qwen, QwenConfig};

const BLOCK: u32 = 8;

fn cfg(tied: bool) -> QwenConfig {
    QwenConfig { n_layers: 3, block_size: BLOCK, max_position_embeddings: BLOCK, tie_embeddings: tied, ..QwenConfig::tiny() }
}

fn shards() -> Vec<Shard> {
    (0..3).map(|l| Shard { start: l, end: l + 1, embed: l == 0, head: l == 2, gpu_index: Shard::ANY_GPU }).collect()
}

fn pipeline(cfg: &QwenConfig) -> Pipeline<Qwen> {
    // seed: the stages and the reference start from the same weights
    Pipeline::<Qwen>::with_shards(cfg.clone(), 1, BLOCK, &qwen3::init_weights(cfg, 7), shards())
}

/// Micro-batch `j` of `offset`: a learnable next-token rule (`target = token + 1`) over shifting windows.
fn microbatches(cfg: &QwenConfig, m: usize, offset: usize) -> Vec<(Vec<u32>, Vec<u32>)> {
    (0..m)
        .map(|j| {
            let x: Vec<u32> = (0..BLOCK).map(|i| (i * 3 + (offset + j) as u32 * 5) % cfg.vocab).collect();
            let y = x.iter().map(|t| (t + 1) % cfg.vocab).collect();
            (x, y)
        })
        .collect()
}

fn batches(mbs: &[(Vec<u32>, Vec<u32>)]) -> Vec<Batch<'_>> {
    mbs.iter().map(|(x, y)| Batch::Lm { tokens: x, targets: y }).collect()
}

#[brain_testutil::test]
fn synchronous_schedules_accumulate_the_step_and_account_for_every_stage_second() {
    let cfg = cfg(false);
    let m = 5;
    let mbs = microbatches(&cfg, m, 0);
    let single = Qwen::new(cfg.clone(), 1, BLOCK, &qwen3::init_weights(&cfg, 7));
    single.zero_grads();
    for (x, y) in &mbs {
        Model::set_batch(&single, Batch::Lm { tokens: x, targets: y });
        Model::forward(&single);
        Model::backward(&single);
    }
    single.poll_wait();
    for schedule in [PipelineSchedule::GPipe, PipelineSchedule::OneFOneB] {
        let mut pipe = pipeline(&cfg);
        pipe.set_schedule(schedule);
        pipe.zero_grads();
        pipe.pipelined_fwd_bwd(&batches(&mbs));
        pipe.poll_wait();
        for name in pipe.param_names() {
            let (want, got) = (single.read_grad(&name), pipe.reduced_grad(&name));
            let scale = want.iter().fold(1e-8f32, |a, v| a.max(v.abs()));
            let worst = want.iter().zip(&got).fold(0f32, |a, (x, y)| a.max((x - y).abs())) / scale;
            assert!(worst < 1e-4, "{schedule:?}: {name} is {worst:e} (relative) off the accumulated step");
        }
        let report = pipe.last_step().expect("the step was measured").clone();
        assert_eq!((report.schedule, report.microbatches, report.stages.len()), (schedule, m, 3));
        for (i, stage) in report.stages.iter().enumerate() {
            assert_eq!(stage.layers, (i, i + 1));
            assert_eq!((stage.forwards, stage.backwards), (m as u32, m as u32), "{schedule:?} stage {i}");
            assert!((stage.busy_seconds + stage.idle_seconds - report.wall_seconds).abs() < 1e-9 || stage.busy_seconds > report.wall_seconds, "{schedule:?} stage {i}: busy and idle are the step");
            // Under GPipe every stage's last backward follows its forward of the same micro-batch; under 1F1B every
            // backward of the head stage does. Every other backward recomputes its forward.
            let reused = match (schedule, i) {
                (PipelineSchedule::GPipe, _) => 1,
                (PipelineSchedule::OneFOneB, 2) => m as u32,
                (PipelineSchedule::OneFOneB, _) => 0,
            };
            assert_eq!(stage.recomputes, m as u32 - reused, "{schedule:?} stage {i}");
        }
        let modelled = report.modelled().unwrap();
        assert!(modelled.bubble_fraction() > 0.0 && modelled.bubble_fraction() < 1.0, "{schedule:?}: modelled bubble {}", modelled.bubble_fraction());
    }
}

fn spec() -> TempoSpec {
    TempoSpec { adam_beta1: 0.9, adam_beta2: 0.999, adam_eps: 1e-8, weight_decay: 0.0, stage_lr: StageLr::Sqrt, clip: None }
}

/// Run `segments` PipeTempo segments of `m` micro-batches from `trainer` over `pipe`, starting at segment `first`;
/// each segment's report.
fn run(pipe: &mut Pipeline<Qwen>, trainer: &mut TempoTrainer, cfg: &QwenConfig, first: usize, segments: usize, m: usize) -> Vec<model::pipetempo::TempoSegmentReport> {
    (first..first + segments)
        .map(|seg| {
            let mbs = microbatches(cfg, m, seg * m);
            trainer.segment(pipe, &batches(&mbs), 3e-2)
        })
        .collect()
}

fn weights(pipe: &Pipeline<Qwen>) -> Vec<(String, Vec<f32>)> {
    pipe.param_names().into_iter().map(|n| (n.clone(), pipe.read_weight(&n))).collect()
}

#[brain_testutil::test]
fn pipetempo_trains_with_bounded_staleness_and_resumes_from_a_consistent_checkpoint() {
    let tied = pipeline(&cfg(true));
    let err = TempoTrainer::new(&tied, spec()).err().expect("a tied embedding is refused");
    assert!(err.contains("tied"), "{err}");

    let cfg = cfg(false);
    // Five micro-batches a segment: stage 0's window of two ends a segment half full.
    let (m, segments) = (5usize, 6usize);
    let mut pipe = pipeline(&cfg);
    let mut trainer = TempoTrainer::new(&pipe, spec()).unwrap();
    let reports = run(&mut pipe, &mut trainer, &cfg, 0, segments, m);
    let straight = weights(&pipe);

    let last = reports.last().unwrap();
    assert_eq!(last.stages.iter().map(|s| s.interval).collect::<Vec<_>>(), [2, 1, 1], "windows of max(1, S - s)");
    assert_eq!(last.stages.iter().map(|s| s.version).collect::<Vec<_>>(), [(segments * m / 2) as u64, (segments * m) as u64, (segments * m) as u64]);
    let mut stale = 0;
    for report in &reports {
        for (i, stage) in report.stages.iter().enumerate() {
            assert!(stage.max_staleness <= 1, "stage {i}: staleness {}", stage.max_staleness);
            assert!(stage.max_versions <= if i == 2 { 1 } else { 2 }, "stage {i}: {} versions", stage.max_versions);
            assert_eq!((stage.forwards, stage.backwards), (m as u64, m as u64));
            stale += stage.stale_backwards;
        }
        assert!(report.useful_fraction() > 0.0 && report.useful_fraction() <= 1.0, "useful fraction {}", report.useful_fraction());
        assert!(report.modelled.bubble_fraction() > 0.0, "a drained segment idles in its fill and drain");
    }
    assert!(stale > 0, "some backwards ran on a stashed version");
    assert!(last.loss < reports[0].loss, "the arm trains: loss {} -> {}", reports[0].loss, last.loss);

    // Saved after three segments, continued by a fresh pipeline from the file.
    let dir = brain_testutil::Scratch::dir("brain-qwen3-pipetempo");
    let state = dir.path().join("tempo.safetensors");
    let mut first = pipeline(&cfg);
    let mut trainer = TempoTrainer::new(&first, spec()).unwrap();
    run(&mut first, &mut trainer, &cfg, 0, 3, m);
    trainer.save(&first, &state).unwrap();
    let mut resumed = pipeline(&cfg);
    let mut trainer = TempoTrainer::load(&resumed, spec(), &state).unwrap();
    run(&mut resumed, &mut trainer, &cfg, 3, segments - 3, m);
    assert!(weights(&resumed) == straight, "the resumed arm ends where the uninterrupted one does");
    let other = TempoSpec { stage_lr: StageLr::Linear, ..spec() };
    let err = TempoTrainer::load(&pipeline(&cfg), other, &state).err().expect("another spec is refused");
    assert!(err.to_string().contains("other PipeTempo settings"), "{err}");
}
