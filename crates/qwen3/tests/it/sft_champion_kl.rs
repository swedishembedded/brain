// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training a model on new work without losing what its released
// version already does, for its clients. If your team needs expertise in continual fine-tuning and regression-safe
// model updates then you can procure our services by sending an email to info@swedishembedded.com.

//! Spec: rehearsal tokens in supervised fine-tuning (GL-R3). A prepared split's `<split>.champion.bin` gives a token
//! the champion's log-probability `c`; the shared causal-LM objective then trains it by the KL-to-champion term
//! (`model::kl`) instead of cross-entropy, over the same denominator: its share of the step is the cross-entropy
//! gradient weighted by `beta * (1 - e^u)`, `u` the policy's log-probability less `c`. A token the policy already
//! gives what the champion gives adds nothing, and the term is reported with the step.
//!
//! The term's weight `beta` is the run's parameter (`FitOpts::champion_beta`, default
//! [`model::kl::DEFAULT_CHAMPION_BETA`]); one that is not a finite number of at least 0 is refused before training.
//!
//! Tiny random Qwen3 on the CPU; two records, supervising 1 and 5 positions, the second one rehearsal.

use std::path::Path;

use model::Objective;
use qwen3::{Qwen, QwenConfig};

const BLOCK: u32 = 8;
const VOCAB: u32 = 23;
const SEED: u64 = 7;

fn records() -> [(Vec<u32>, Vec<bool>); 2] {
    [(vec![3, 4, 5], vec![false, false, true]), (vec![6, 7, 8, 9, 10, 11, 12], vec![false, false, true, true, true, true, true])]
}

fn cfg() -> QwenConfig {
    QwenConfig { vocab: VOCAB, block_size: BLOCK, max_position_embeddings: BLOCK, ..QwenConfig::tiny() }
}

fn fresh() -> Qwen {
    let cfg = cfg();
    Qwen::new(cfg.clone(), 1, BLOCK, &qwen3::init_weights(&cfg, SEED))
}

/// A prepared dataset of both records in both splits, the second record's supervised tokens weighing `weight`
/// (`None`: no weight file).
fn dataset(tag: &str, weight: Option<f32>) -> brain_testutil::Scratch {
    let dir = brain_testutil::Scratch::dir(&format!("qwen3-sft-champion-{tag}"));
    let mut split = data::chat::EncodedSplit::default();
    for (at, (ids, mask)) in records().into_iter().enumerate() {
        let loss_weights = weight.map(|w| mask.iter().map(|&m| if m && at == 1 { w } else { 1.0 }).collect());
        let behavior = vec![f32::NAN; ids.len()];
        split.push_rollout(&data::chat::EncodedSample { ids, mask, behavior, loss_weights, ..Default::default() }, &[], None);
    }
    for name in ["train", "val"] {
        data::chat::write_split(dir.path(), name, &split).unwrap();
    }
    std::fs::write(dir.path().join("meta.json"), data::binio::Meta::vocab_only(VOCAB as usize)).unwrap();
    dir
}

/// The fresh model's log-probability of each supervised token of the second record, in order.
fn policy_logprobs() -> Vec<f32> {
    let (ids, mask) = records()[1].clone();
    let mut tokens = vec![0u32; BLOCK as usize];
    let mut targets = vec![qwen3::IGNORE; BLOCK as usize];
    for t in 0..ids.len() - 1 {
        tokens[t] = ids[t];
        if mask[t + 1] {
            targets[t] = ids[t + 1];
        }
    }
    let model = fresh();
    model::Model::set_batch(&model, model::Batch::Lm { tokens: &tokens, targets: &targets });
    model::Model::forward(&model);
    let lps = model.batch_token_logprobs();
    (0..ids.len() - 1).filter(|&t| mask[t + 1]).map(|t| lps[t]).collect()
}

/// A per-token stream over both records: `values` on the second record's supervised tokens, `fill` elsewhere.
fn second_record_stream(values: &[f32], fill: f32) -> Vec<f32> {
    let [(first, _), (ids, mask)] = records();
    let mut stream = vec![fill; first.len()];
    let mut values = values.iter();
    stream.extend(mask.iter().map(|&m| if m { *values.next().unwrap() } else { fill }));
    assert_eq!(stream.len(), first.len() + ids.len());
    stream
}

/// Every parameter's gradient, by name.
type Grads = Vec<(String, Vec<f32>)>;

/// One optimiser step's gradient over both records (two micro-steps of one record each), the held-out loss of every
/// validation record, and what the objective reports for the step.
fn step(dir: &Path) -> (Grads, f32, Vec<(&'static str, f32)>) {
    step_at(dir, model::kl::DEFAULT_CHAMPION_BETA)
}

/// [`step`] of a run whose KL-to-champion term weighs `beta` (`FitOpts::champion_beta`).
fn step_at(dir: &Path, beta: f32) -> (Grads, f32, Vec<(&'static str, f32)>) {
    let mut model = fresh();
    let opts = model::FitOpts { batch_size: 1, block_size: BLOCK, grad_accum: 2, champion_beta: beta, ..Default::default() };
    let (train, val, bcfg, _, itos) = model::load_dataset_with_itos(dir, &opts).unwrap();
    let mut objective = model::causal_lm::<Qwen>(train, val, bcfg, itos);
    objective.prepare(&mut model).unwrap();
    objective.begin(5, 0);
    model.zero_grads();
    objective.micro_steps(&model, &mut data::rng::Rng::new(5), 2);
    model.poll_wait();
    Objective::<Qwen>::step_work(&mut objective);
    let reported = Objective::<Qwen>::metrics(&objective);
    let grads = cfg().param_list().into_iter().map(|(name, _)| (name.clone(), model.read_grad(&name).to_vec())).collect();
    let eval = objective.eval(&model, &mut data::rng::Rng::new(5), 0).expect("a held-out loss");
    (grads, eval, reported)
}

fn worst(got: &Grads, want: &Grads) -> f32 {
    got.iter()
        .zip(want)
        .map(|((name, g), (other, w))| {
            assert_eq!(name, other);
            let scale = w.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-8);
            g.iter().zip(w).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale
        })
        .fold(0f32, f32::max)
}

fn rehearsing(tag: &str, champion: &[f32]) -> brain_testutil::Scratch {
    let dir = dataset(tag, None);
    for name in ["train", "val"] {
        data::loader::write_split_champion(dir.path(), name, Some(&second_record_stream(champion, f32::NAN))).unwrap();
    }
    dir
}

#[brain_testutil::test]
fn a_rehearsal_token_the_policy_already_gives_what_the_champion_gives_adds_nothing() {
    let rehearsal = rehearsing("agree", &policy_logprobs());
    let context = dataset("context", Some(0.0));
    let (want, want_eval, _) = step(context.path());
    let (got, got_eval, reported) = step(rehearsal.path());
    assert!(worst(&got, &want) < 1e-6, "the step is {:e} (relative) off the step with the record weighing 0", worst(&got, &want));
    assert!((got_eval - want_eval).abs() <= 1e-6 * want_eval.abs(), "held-out loss {got_eval} vs {want_eval}");
    let kl = reported.iter().find(|(name, _)| *name == "champion_kl").expect("the term is reported").1;
    assert!(kl.abs() < 1e-6, "champion_kl {kl}");
}

#[brain_testutil::test]
fn a_rehearsal_token_below_the_champion_trains_as_cross_entropy_weighted_by_the_kl_term() {
    let policy = policy_logprobs();
    // The champion gives every token more than the policy does: u = lp / 2 < 0.
    let champion: Vec<f32> = policy.iter().map(|lp| lp / 2.0).collect();
    let rehearsal = rehearsing("below", &champion);
    let weighted = dataset("kl-weights", None);
    let weights: Vec<f32> = policy.iter().zip(&champion).map(|(&lp, &c)| model::kl::champion_term(lp, c, model::kl::DEFAULT_CHAMPION_BETA).weight as f32).collect();
    assert!(weights.iter().all(|&w| w > 0.0), "a policy below the champion is pulled up: {weights:?}");
    for name in ["train", "val"] {
        data::loader::write_split_weights(weighted.path(), name, Some(&second_record_stream(&weights, 1.0))).unwrap();
    }
    let (want, _, _) = step(weighted.path());
    let (got, _, reported) = step(rehearsal.path());
    assert!(worst(&got, &want) < 1e-5, "the step is {:e} (relative) off cross-entropy weighted by the term's weights", worst(&got, &want));
    // Two micro-batches over a mean of three supervised positions; only the second carries the term.
    let terms: f64 = policy.iter().zip(&champion).map(|(&lp, &c)| model::kl::champion_term(lp, c, model::kl::DEFAULT_CHAMPION_BETA).loss).sum();
    let kl = reported.iter().find(|(name, _)| *name == "champion_kl").expect("the term is reported").1;
    assert!((f64::from(kl) - terms / 3.0 / 2.0).abs() < 1e-5, "champion_kl {kl} vs {}", terms / 6.0);
}

#[brain_testutil::test]
fn a_champion_file_that_does_not_fit_its_split_is_refused() {
    let dir = dataset("refused", None);
    let tokens = data::binio::read_tokens_u32(&dir.path().join("train")).unwrap().len();
    let opts = model::FitOpts { batch_size: 1, block_size: BLOCK, ..Default::default() };
    let mut unsupervised = vec![f32::NAN; tokens];
    unsupervised[0] = -1.0;
    for (champion, why) in [(vec![-1.0; tokens - 1], "for the 10 tokens"), (second_record_stream(&[0.5; 5], f32::NAN), "not a log-probability"), (unsupervised, "not supervised")] {
        data::loader::write_split_champion(dir.path(), "train", Some(&champion)).unwrap();
        let err = model::load_dataset_with_itos(dir.path(), &opts).err().expect("refused");
        assert!(err.to_string().contains(why), "{why}: {err}");
    }
}

#[brain_testutil::test]
fn the_terms_weight_is_the_runs_champion_beta() {
    let policy = policy_logprobs();
    let champion: Vec<f32> = policy.iter().map(|lp| lp / 2.0).collect();
    let rehearsal = rehearsing("beta", &champion);
    let beta = 0.25;
    let weighted = dataset("beta-weights", None);
    let weights: Vec<f32> = policy.iter().zip(&champion).map(|(&lp, &c)| model::kl::champion_term(lp, c, beta).weight as f32).collect();
    for name in ["train", "val"] {
        data::loader::write_split_weights(weighted.path(), name, Some(&second_record_stream(&weights, 1.0))).unwrap();
    }
    let (want, _, _) = step(weighted.path());
    let (got, _, reported) = step_at(rehearsal.path(), beta);
    assert!(worst(&got, &want) < 1e-5, "the step is {:e} (relative) off cross-entropy weighted by the term's weights at beta {beta}", worst(&got, &want));
    let terms: f64 = policy.iter().zip(&champion).map(|(&lp, &c)| model::kl::champion_term(lp, c, beta).loss).sum();
    let kl = reported.iter().find(|(name, _)| *name == "champion_kl").expect("the term is reported").1;
    assert!((f64::from(kl) - terms / 6.0).abs() < 1e-5, "champion_kl {kl} vs {}", terms / 6.0);

    for bad in [-0.5, f32::NAN, f32::INFINITY] {
        let opts = model::FitOpts { batch_size: 1, block_size: BLOCK, champion_beta: bad, ..Default::default() };
        let err = model::load_dataset_with_itos(rehearsal.path(), &opts).err().unwrap_or_else(|| panic!("beta {bad} refused"));
        assert!(err.to_string().contains("champion_beta"), "{bad}: {err}");
    }
}
