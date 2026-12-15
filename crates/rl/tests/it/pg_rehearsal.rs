// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training a model on new work without losing what its released
// version already does, for its clients. If your team needs expertise in continual fine-tuning and regression-safe
// model updates then you can procure our services by sending an email to info@swedishembedded.com.

//! Spec: rehearsal in a policy-gradient run (GL-R3). An imitation record of a rollout dataset whose tokens carry the
//! champion's log-probabilities (`<split>.champion.bin`) trains them by the KL-to-champion term of `model::kl`, at the
//! run's `FitOpts::champion_beta`, exactly as supervised fine-tuning does: the step is the cross-entropy gradient of
//! those tokens weighted by `beta * (1 - e^u)`, `u` the policy's log-probability less the champion's, and the step
//! reports the term. A rollout that carries champion scores is refused when the run opens.
//!
//! Tiny `qwen35::Qwen35` with a rank-3 LoRA adapter, as the other external policy-gradient specs.

use std::path::Path;

use data::rng::Rng;
use model::training;
use model::{Batch, FitOpts, Model, Objective, StepVerdict};
use qwen35::model::Qwen35;
use rl::objective::external::ExternalPolicyGradient;

use crate::external_policy_gradient::{answer_logprobs, lora_model, no_kl, opts, write_dataset, Row, DRAW_SEED, T};

/// Give the supervised tokens of the example of `dir`'s train split whose tokens are `ids` the champion
/// log-probabilities `champion`, one per supervised token.
fn rehearse(dir: &Path, ids: &[u32], champion: &[f32]) {
    let tokens = data::binio::read_tokens_u32(&dir.join("train")).unwrap();
    let mask = data::binio::read_mask_bin(&dir.join("train.mask.bin")).unwrap();
    let starts: Vec<usize> = data::binio::read_u64_bin(&dir.join("train.ex.bin")).unwrap().into_iter().map(|s| s as usize).collect();
    let at = starts.iter().copied().find(|&s| tokens[s..].starts_with(ids)).expect("the example is in the split");
    let mut stream = vec![f32::NAN; tokens.len()];
    let supervised: Vec<usize> = (at..at + ids.len()).filter(|&t| mask[t]).collect();
    assert_eq!(supervised.len(), champion.len());
    for (t, &c) in supervised.into_iter().zip(champion) {
        stream[t] = c;
    }
    data::loader::write_split_champion(dir, "train", Some(&stream)).unwrap();
}

#[test]
fn a_rehearsal_record_trains_by_the_kl_to_champion_term_at_the_runs_beta() {
    let mut m = lora_model(data::rng::random_seed());
    let rehearsal = Row::new(&[1, 2, 3, 4, 5, 6], 3, None);
    let beta = 0.5;
    let policy = answer_logprobs(&m, &rehearsal);
    // The champion gives every token more than the policy does.
    let champion: Vec<f32> = policy.iter().map(|lp| lp / 2.0).collect();
    let terms: Vec<model::kl::ChampionTerm> = policy.iter().zip(&champion).map(|(&lp, &c)| model::kl::champion_term(lp, c, beta)).collect();
    assert!(terms.iter().all(|t| t.weight > 0.0));

    // The supervised fine-tune's step on the record, its cross-entropy weighted by the term's weights.
    let (mut tokens, mut targets, mut weights) = (vec![0u32; T], vec![model::IGNORE; T], vec![0f32; T]);
    tokens[..6].copy_from_slice(&rehearsal.ids);
    for (k, t) in (2..5).enumerate() {
        targets[t] = rehearsal.ids[t + 1];
        weights[t] = terms[k].weight as f32;
    }
    training::require_token_objectives(&mut m).unwrap().enable_weighted_loss();
    Model::set_batch(&m, Batch::Lm { tokens: &tokens, targets: &targets });
    m.zero_grads();
    let _ = m.forward();
    training::objectives(&m).set_loss_weights(&weights);
    m.backward();
    m.poll_wait();
    let want: Vec<Vec<f32>> = m.param_names().iter().map(|n| m.read_grad(n)).collect();

    // The same record in a rollout dataset, beside a zero-advantage rollout that contributes nothing.
    let rows = [rehearsal.clone(), Row::new(&[2, 3, 4, 5, 6, 7], 3, Some(0.0))];
    let dir = tempfile::tempdir().unwrap();
    write_dataset(dir.path(), &rows);
    rehearse(dir.path(), &rehearsal.ids, &champion);
    let run = FitOpts { champion_beta: beta, ..opts(1, 2, 1e-2) };
    let mut obj = ExternalPolicyGradient::open(dir.path(), &run, no_kl()).unwrap();
    Objective::<Qwen35>::prepare(&mut obj, &mut m).unwrap();
    Objective::<Qwen35>::begin(&mut obj, DRAW_SEED, 0);
    assert_eq!((obj.stats().sequences_imitation, obj.stats().sequences_rehearsal), (1, 1));
    m.zero_grads();
    let loss = Objective::<Qwen35>::micro_steps(&mut obj, &m, &mut Rng::new(1), 2);
    m.poll_wait();
    assert!(matches!(Objective::<Qwen35>::step_verdict(&mut obj), StepVerdict::Apply));
    let expected_loss = terms.iter().map(|t| t.loss).sum::<f64>() / 3.0;
    assert!((f64::from(loss) - expected_loss).abs() < 1e-5 * expected_loss.max(1.0), "loss {loss} against the term's mean {expected_loss}");
    for (name, want) in m.param_names().iter().zip(&want) {
        let got = m.read_grad(name);
        let scale = want.iter().fold(0.0f32, |a, w| a.max(w.abs())).max(1e-6);
        let worst = got.iter().zip(want).fold(0.0f32, |a, (g, w)| a.max((g - w).abs()));
        assert!(worst <= 1e-5 * scale, "{name}: {worst:e} off a scale of {scale:e}");
    }
    let _ = Objective::<Qwen35>::step_work(&mut obj);
    let step = obj.stats().steps.last().expect("the step is recorded").clone();
    assert_eq!((step.rehearsal_tokens, step.imitation_tokens), (3, 0), "{step:?}");
    let reported = step.champion_kl.expect("the term is reported");
    assert!((f64::from(reported) - terms.iter().map(|t| t.loss).sum::<f64>() / 3.0).abs() < 1e-5, "{reported}");
}

#[test]
fn a_rollout_that_carries_champion_scores_is_refused() {
    let rollout = Row::new(&[1, 2, 3, 4, 5, 6], 3, Some(1.0));
    let dir = tempfile::tempdir().unwrap();
    write_dataset(dir.path(), std::slice::from_ref(&rollout));
    rehearse(dir.path(), &rollout.ids, &[-0.5; 3]);
    let err = ExternalPolicyGradient::open(dir.path(), &opts(1, 1, 1e-2), no_kl()).err().expect("refused");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{err}");
    assert!(err.to_string().contains("champion"), "{err}");
}
