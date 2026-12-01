// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training a language model's own weights on a card too small to hold
// their dense gradients, for its clients. If your team needs expertise in memory-bounded full-weight reinforcement
// learning then you can procure our services by sending an email to info@swedishembedded.com.

//! The streamed policy gradient over a resident full fine-tune tensor ([`super::resident_policy::ResidentPolicy`]),
//! dense and with its weight gradient formed in a low-rank basis: the objective and the feed are the ones an adapter
//! run uses, what differs is the tensor a step moves.
//!
//! - The asynchronous conformance suite ([`rl::conformance_async`]) holds on it: groups train, a resumed stream trains
//!   no group twice and ends on the weights, the moments and the basis of the stream that was not stopped, bit for bit,
//!   and a reference it cannot freeze is refused by name.
//! - A basis that spans the whole input space gives the dense gradient of a streamed step.
//! - A few streamed steps on the projected weights raise the mean reward of a task whose answer the policy can learn.

use std::sync::Arc;

use data::rng::Lcg;
use model::conformance::{Budget, Declares, Subject};
use model::{fit_controlled, FitControl, FitOpts, Model};
use rl::conformance_async::{run_async, step_gradient, AsyncDeclares, Parameters, Verdict};
use rl::objective::external::PolicyGradientConfig;
use rl::objective::pg_loss::PgLoss;
use rl::objective::stream_pg::{RolloutFeed, StreamExample, StreamGroup, StreamSettings, StreamedPolicyGradient};

use super::resident_policy::{PolicyConfig, ResidentPolicy};

fn config(projection_rank: Option<u32>, feature_dim: u32) -> PolicyConfig {
    // Distinct, non-square: a vocabulary of 23, a contraction width of 16.
    PolicyConfig { vocab: 23, width: 16, feature_dim, projection_rank, block: 6, embedding_seed: 5 }
}

fn subject(name: &'static str, config: fn(Option<u32>) -> PolicyConfig) -> Subject<ResidentPolicy> {
    Subject {
        name,
        config,
        declares: Declares { token_objectives: true, adapters: false, sparse_targets: false },
        load: |path, rows, seq| {
            let st = checkpoint::st::load_safetensors(path).expect("a saved resident policy");
            let cfg = <PolicyConfig as model::ModelConfig>::from_json(&st.config());
            ResidentPolicy::new(cfg, rows, seq, &std::collections::HashMap::from([("w".to_string(), st.tensors["w"].clone())]))
        },
        tiers: Vec::new(),
        budget: Budget::default(),
        chunked_head: None,
    }
}

/// What the suite must answer for a tensor trained in full: the stream trains and resumes exactly, and what needs a
/// frozen copy of the weights, a head with extra targets and an adapter bank are refused.
fn conforms(subject: &Subject<ResidentPolicy>) {
    let dir = brain_testutil::Scratch::dir(&format!("resident-policy-{}", subject.name));
    let declares = AsyncDeclares { online_policy_gradient: true, policy_publication: false, parameters: Parameters::DirectWeights };
    // seed: fixed so a conformance failure reproduces
    let report = run_async(subject, declares, None, &dir, 41).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(report.online_policy_gradient, Verdict::Holds, "{report:?}");
    for refused in [&report.score_centring, &report.support_replay, &report.policy_publication] {
        assert!(matches!(refused, Verdict::Refused(why) if !why.is_empty()), "{report:?}");
    }
}

#[test]
fn the_streamed_policy_gradient_conforms_on_a_dense_resident_tensor() {
    conforms(&subject("resident-dense", |_| config(None, 8)));
}

#[test]
fn the_streamed_policy_gradient_conforms_on_a_projected_resident_tensor() {
    conforms(&subject("resident-projected", |_| config(Some(8), 8)));
}

/// One group of two rollouts of the toy task, advantages +1 and -1.
fn group(vocab: u32) -> Vec<StreamExample> {
    [1.0f32, -1.0]
        .iter()
        .enumerate()
        .map(|(i, &advantage)| {
            let ids: Vec<u32> = (0..6).map(|t| (i as u32 * 3 + t * 5 + 1) % vocab).collect();
            let mask: Vec<bool> = (0..6).map(|t| t >= 2).collect();
            StreamExample { ids, mask, behavior: vec![-(vocab as f32).ln(); 6], advantage, policy_version: None, top: None, support: None }
        })
        .collect()
}

/// `G = S Q^T` for a projected gradient `S` (`[vocab, rank]`) in the basis whose rows are `qt` (`[rank, width]`).
fn expanded(s: &[f32], qt: &[f32], vocab: usize, rank: usize, width: usize) -> Vec<f32> {
    (0..vocab * width).map(|p| (0..rank).map(|j| s[(p / width) * rank + j] * qt[j * width + p % width]).sum()).collect()
}

/// A basis of as many vectors as the input has dimensions spans it: the gradient formed in it is the dense gradient in
/// another coordinate system, `G = S Q^T`, for the same streamed step.
#[test]
fn a_basis_that_spans_the_input_gives_the_dense_gradient_of_a_streamed_step() {
    let (dense_cfg, projected_cfg) = (config(None, 16), config(Some(16), 16));
    let init = ResidentPolicy::init_weights(&dense_cfg, 3);
    let mut dense = ResidentPolicy::new(dense_cfg.clone(), 2, 6, &init);
    let mut projected = ResidentPolicy::new(projected_cfg, 2, 6, &init);
    let g = &step_gradient(&mut dense, Parameters::DirectWeights, group(23), 7).unwrap()[0].1;
    let s = &step_gradient(&mut projected, Parameters::DirectWeights, group(23), 7).unwrap()[0].1;
    let basis = projected.basis().expect("the projected tensor has a basis");
    let got = expanded(s, basis.rows(), 23, 16, 16);
    let largest = g.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    assert!(largest > 0.0, "the dense step has a gradient");
    let off = g.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(off < 1e-4 * largest, "S Q^T is {off:e} from the dense gradient (largest {largest:e})");
}

/// The point of the projection: the gradient a step leaves is `[vocab, rank]`, not the dense `[vocab, width]`.
#[test]
fn a_projected_tensor_holds_its_gradient_in_the_basis() {
    let (dense_cfg, projected_cfg) = (config(None, 8), config(Some(8), 8));
    let init = ResidentPolicy::init_weights(&dense_cfg, 3);
    let mut dense = ResidentPolicy::new(dense_cfg, 2, 6, &init);
    let mut projected = ResidentPolicy::new(projected_cfg, 2, 6, &init);
    let held = |m: &mut ResidentPolicy| step_gradient(m, Parameters::DirectWeights, group(23), 7).unwrap()[0].1.len();
    assert_eq!((held(&mut dense), held(&mut projected)), (23 * 16, 23 * 8));
}

const VOCAB: u32 = 8;
const PROMPTS: u32 = 4;
const GROUP_SIZE: usize = 16;

/// The answer the task rewards after a prompt.
fn answer_of(prompt: u32) -> u32 {
    prompt + PROMPTS
}

/// The mean over the prompts of the probability the policy gives the rewarded answer.
fn mean_reward(m: &ResidentPolicy) -> f32 {
    (0..PROMPTS)
        .map(|p| {
            let logits = m.logits_all(&[p, 0]).expect("logits")[..VOCAB as usize].to_vec();
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = logits.iter().map(|z| (z - max).exp()).sum();
            (logits[answer_of(p) as usize] - max).exp() / sum
        })
        .sum::<f32>()
        / PROMPTS as f32
}

/// `GROUP_SIZE` rollouts of one prompt drawn from `m`, rewarded 1 for the task's answer, as a queued group.
fn rollouts(m: &ResidentPolicy, prompt: u32, key: String, rng: &mut Lcg) -> StreamGroup {
    let logits = m.logits_all(&[prompt, 0]).expect("logits")[..VOCAB as usize].to_vec();
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let probabilities: Vec<f32> = logits.iter().map(|z| (z - max).exp()).collect();
    let total: f32 = probabilities.iter().sum();
    let drawn: Vec<u32> = (0..GROUP_SIZE)
        .map(|_| {
            let mut u = rng.unit() * total;
            (0..VOCAB).find(|&a| { u -= probabilities[a as usize]; u <= 0.0 }).unwrap_or(VOCAB - 1)
        })
        .collect();
    let rewards: Vec<f32> = drawn.iter().map(|&a| f32::from(u8::from(a == answer_of(prompt)))).collect();
    let mean = rewards.iter().sum::<f32>() / GROUP_SIZE as f32;
    let examples = drawn
        .iter()
        .zip(&rewards)
        .map(|(&a, r)| StreamExample { ids: vec![prompt, a], mask: vec![false, true], behavior: vec![f32::NAN, (probabilities[a as usize] / total).ln()], advantage: r - mean, policy_version: None, top: None, support: None })
        .collect();
    StreamGroup { key, examples }
}

/// Seeded rollouts of every prompt drawn from the initial policy, fed to a streamed run of the projected tensor with
/// the DAPO clip band: the policy then gives the rewarded answers more of its mass.
fn learns(projection_rank: Option<u32>, lr: f32) -> (f32, f32) {
    let cfg = PolicyConfig { vocab: VOCAB, width: 16, feature_dim: 8, projection_rank, block: 2, embedding_seed: 9 };
    let m = ResidentPolicy::new(cfg.clone(), 1, 2, &ResidentPolicy::init_weights(&cfg, 3));
    let before = mean_reward(&m);
    // seed: the rollouts the run learns from are fixed, so the claim is about the updates and not about a lucky draw.
    let mut rng = Lcg::new(1234);
    let rounds = 6;
    let groups: Vec<StreamGroup> = (0..rounds * PROMPTS).map(|g| rollouts(&m, g % PROMPTS, format!("g{g}"), &mut rng)).collect();
    let settings = StreamSettings { step_tokens: GROUP_SIZE, queue_tokens: groups.len() * GROUP_SIZE, max_staleness: None, block: 2, top_k: None, support: None };
    let feed: Arc<RolloutFeed> = RolloutFeed::new(settings, || true, Default::default()).unwrap();
    feed.open();
    feed.offer(groups).unwrap();
    feed.finish();
    let loss = PgLoss { clip_eps: 0.5, clip_eps_high: Some(4.0), log_kl: false, ..PgLoss::ONLINE };
    let mut objective = StreamedPolicyGradient::new(feed, PolicyGradientConfig { loss, ..Default::default() }, 1).unwrap();
    let opts = FitOpts { steps: 1000, batch_size: 1, block_size: 2, lr, min_lr: lr, warmup: 1, decay_iters: 1000, grad_accum: 1, eval_interval: 0, initial_probe_batches: 0, seed: 11, ..FitOpts::default() };
    let (report, trained) = fit_controlled(m, &mut objective, &opts, None, FitControl::default()).unwrap();
    assert_eq!(report.steps_completed as u64, rounds as u64 * u64::from(PROMPTS), "every group trained once");
    (before, mean_reward(&trained))
}

#[test]
fn streamed_steps_on_projected_weights_raise_the_mean_reward() {
    let (before, after) = learns(Some(8), 0.02);
    println!("mean reward {before:.3} -> {after:.3}");
    assert!(before < 0.2, "the untrained policy is near uniform over {VOCAB} answers: {before}");
    assert!(after > before + 0.15, "{before} -> {after}");
}

/// The control: the same run with no learning rate leaves the policy where it was, so the rise above is the update's.
#[test]
fn a_learning_rate_of_zero_leaves_the_mean_reward_where_it_was() {
    let (before, after) = learns(Some(8), 0.0);
    assert!((after - before).abs() < 1e-6, "{before} -> {after}");
}
