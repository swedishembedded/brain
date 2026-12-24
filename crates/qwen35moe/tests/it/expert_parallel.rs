// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training mixture-of-experts
// language models with their experts split across machines for its clients. If
// your team needs expertise in expert-parallel training then you can procure our
// services by sending an email to info@swedishembedded.com.

//! qwen35moe's training graph with its routed experts expert-parallel (`model::moe::ep`): two in-process ranks, each
//! training its own row and computing half of every layer's experts for both rows, reduce to the loss and the
//! gradients of one model training both rows, within the reduction band (the grouped expert GEMMs sum in another
//! order than the one-device path's per-expert ones). The rows supervise different numbers of positions, so the
//! weighted reduction's per-rank weights reach the expert gradients the ranks computed for each other. A build or a
//! group the expert-parallel path cannot run is refused by name.

use std::sync::Arc;

use model::collective::{Collective, HostCollective};
use model::moe::ep::ExpertParallel;
use model::Model;
use qwen35moe::config::Qwen35Config;
use qwen35moe::model::{pipelines, Qwen35};

/// Rank `rank`'s row: tokens and targets, rank 1's last positions unsupervised.
fn row(cfg: &Qwen35Config, t: u32, rank: u32) -> (Vec<u32>, Vec<u32>) {
    let x: Vec<u32> = (0..t).map(|i| (i * (5 + rank) + 1 + rank) % cfg.vocab).collect();
    let mut y: Vec<u32> = (0..t).map(|i| (i * (5 + rank) + 2 + rank) % cfg.vocab).collect();
    if rank == 1 {
        y.iter_mut().skip(t as usize - 5).for_each(|v| *v = model::IGNORE);
    }
    (x, y)
}

fn supervised(y: &[u32]) -> f32 {
    y.iter().filter(|&&v| v != model::IGNORE).count() as f32
}

fn build(cfg: &Qwen35Config, b: u32, t: u32, init: &std::collections::HashMap<String, Vec<f32>>) -> Qwen35 {
    Qwen35::new_train_on(gpu_core::testgpu::dev(pipelines()), cfg.clone(), b, t, init)
}

/// Every trained tensor's gradient, by name.
fn grads(m: &Qwen35) -> Vec<(String, Vec<f32>)> {
    Model::param_names(m).into_iter().map(|n| (n.clone(), Model::read_grad(m, &n))).collect()
}

#[brain_testutil::test]
fn two_expert_parallel_ranks_reduce_to_the_loss_and_gradients_of_one_model_training_both_rows() {
    let cfg = Qwen35Config::tiny();
    let t = 16u32;
    let init = qwen35moe::init::init_weights(&cfg, 3);
    let rows: Vec<_> = (0..2).map(|r| row(&cfg, t, r)).collect();

    let one = build(&cfg, 2, t, &init);
    one.zero_grads();
    one.set_batch(&[rows[0].0.clone(), rows[1].0.clone()].concat(), &[rows[0].1.clone(), rows[1].1.clone()].concat());
    let reference_loss = one.forward();
    one.backward();
    let reference = grads(&one);

    let group: Arc<dyn Collective> = HostCollective::new(2);
    type Grads = Vec<(String, Vec<f32>)>;
    let ranks: Vec<(f32, Grads, Grads)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..2usize)
            .map(|rank| {
                let (group, (x, y), cfg, init) = (Arc::clone(&group), rows[rank].clone(), &cfg, &init);
                scope.spawn(move || {
                    let mut m = build(cfg, 1, t, init);
                    m.set_expert_parallel(ExpertParallel { collective: Arc::clone(&group), rank }).expect("a full build splits its experts");
                    m.zero_grads();
                    m.set_batch(&x, &y);
                    let loss = m.forward();
                    m.backward();
                    let local = grads(&m);
                    let loss = model::reduce_grads_weighted(&m, &*group, rank, supervised(&y), loss).expect("the reduction");
                    (loss, grads(&m), local)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("a rank's thread")).collect()
    });

    let per_rank = (cfg.n_experts / 2) as usize;
    for (rank, (loss, _, local)) in ranks.iter().enumerate() {
        assert!((loss - reference_loss).abs() <= 1e-5 * reference_loss.abs(), "rank {rank}: loss {loss}, one model {reference_loss}");
        // Before the reduction a rank holds the gradients of its own shard of the experts alone.
        let mut held = 0;
        for (name, g) in local {
            let Some(expert) = name.split(".mlp.experts.").nth(1).and_then(|rest| rest.split('.').next()).and_then(|e| e.parse::<usize>().ok()) else { continue };
            let nonzero = g.iter().any(|v| *v != 0.0);
            assert!(!nonzero || expert / per_rank == rank, "rank {rank} holds a gradient of {name}, outside its shard");
            held += usize::from(nonzero);
        }
        assert!(held > 0, "rank {rank} computed none of its shard's gradients");
    }
    assert_eq!(ranks[0].1, ranks[1].1, "the ranks hold the same reduced gradients bit for bit");
    let (mut experts, mut largest) = (0, 0f32);
    for ((name, got), (_, want)) in ranks[0].1.iter().zip(&reference) {
        let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst <= 1e-4 * peak.max(1e-6), "{name}: differs from one model's gradient by {worst} (scale {peak})");
        if name.contains(".mlp.experts.") && peak > 0.0 {
            (experts, largest) = (experts + 1, largest.max(peak));
        }
    }
    let names = reference.iter().filter(|(n, _)| n.contains(".mlp.experts.")).count();
    assert!(experts > cfg.n_experts as usize, "the routed experts were trained ({experts} of {names} expert gradients non-zero, largest {largest})");
}

#[brain_testutil::test]
fn a_build_or_group_the_expert_parallel_path_cannot_run_is_refused_by_name() {
    let cfg = Qwen35Config::tiny();
    let init = qwen35moe::init::init_weights(&cfg, 3);
    // Six experts do not split over four ranks.
    let mut m = build(&cfg, 1, 8, &init);
    let e = m.set_expert_parallel(ExpertParallel { collective: HostCollective::new(4), rank: 0 }).expect_err("6 experts over 4 ranks");
    assert!(e.contains("expert parallelism") && e.contains("6 experts") && e.contains("4 ranks"), "{e}");
    // An inference build trains nothing.
    let mut served = Qwen35::new_on(gpu_core::testgpu::dev(pipelines()), cfg.clone(), 1, 8, &init);
    let e = served.set_expert_parallel(ExpertParallel { collective: HostCollective::new(2), rank: 0 }).expect_err("an inference build");
    assert!(e.contains("expert parallelism") && e.contains("training build"), "{e}");
    // The unweighted reduction cannot weigh the rows the ranks computed for each other.
    let mut m = build(&cfg, 1, 8, &init);
    m.set_expert_parallel(ExpertParallel { collective: HostCollective::new(2), rank: 0 }).unwrap();
    let e = Model::prepare_grad_reduction(&m, None).expect_err("an unweighted reduction");
    assert!(e.contains("expert parallelism") && e.contains("weighted"), "{e}");
}
