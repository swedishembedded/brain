// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Sequences laid into the model's fixed `[rows, block]` batches, and the
//! teacher-forced scoring of target continuations built on them.

use model::editing::Position;
use model::train::IGNORE;
use model::editing::Editable;
use model::Batch;

/// One sequence: its tokens, the next-token target at each position
/// ([`IGNORE`] where nothing is scored), and the position an edit reads or
/// overrides (`None` for a sequence that only contributes to a loss or a moment).
#[derive(Clone, Debug)]
pub struct Sequence {
    pub tokens: Vec<u32>,
    pub targets: Vec<u32>,
    pub focus: Option<usize>,
}

impl Sequence {
    /// `prompt` followed by `target`, every target token scored, the focus at
    /// `focus` (an index into `prompt`).
    pub fn completion(prompt: &[u32], target: &[u32], focus: Option<usize>) -> Sequence {
        let mut tokens = prompt.to_vec();
        tokens.extend_from_slice(&target[..target.len().saturating_sub(1)]);
        let mut targets = vec![IGNORE; tokens.len()];
        for (i, &t) in target.iter().enumerate() {
            targets[prompt.len() - 1 + i] = t;
        }
        Sequence { tokens, targets, focus }
    }

    /// A row of text whose activations are read (preserved text, kept texts): every position is scored, the last
    /// with its own token, because a build computes a batch only through its last scored position and every
    /// position's input is read. Nothing trains on these rows.
    pub fn text(tokens: &[u32]) -> Sequence {
        let mut targets: Vec<u32> = tokens[1..].to_vec();
        targets.push(*tokens.last().expect("a text row has tokens"));
        Sequence { tokens: tokens.to_vec(), targets, focus: None }
    }

    /// Positions of the scored targets, in order.
    pub fn scored(&self) -> impl Iterator<Item = usize> + '_ {
        self.targets.iter().enumerate().filter(|(_, &t)| t != IGNORE).map(|(i, _)| i)
    }
}

/// The batch shape a model was built for.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub rows: usize,
    pub block: usize,
}

impl Shape {
    /// Refuse a sequence the build cannot hold.
    pub fn check(&self, seqs: &[Sequence]) -> Result<(), String> {
        match seqs.iter().map(|s| s.tokens.len()).max() {
            Some(longest) if longest > self.block => Err(format!("a sequence of {longest} tokens does not fit the build's block of {}", self.block)),
            _ => Ok(()),
        }
    }

    /// Set the batch of `seqs[chunk]` (at most `rows` sequences), padded with
    /// unscored rows.
    pub fn set(&self, model: &impl Editable, seqs: &[&Sequence]) {
        assert!(seqs.len() <= self.rows, "a batch of {} sequences in a build of {} rows", seqs.len(), self.rows);
        let (rows, block) = (self.rows, self.block);
        let mut tokens = vec![0u32; rows * block];
        let mut targets = vec![IGNORE; rows * block];
        for (r, s) in seqs.iter().enumerate() {
            tokens[r * block..r * block + s.tokens.len()].copy_from_slice(&s.tokens);
            targets[r * block..r * block + s.targets.len()].copy_from_slice(&s.targets);
        }
        // A batch with nothing scored would be trimmed to nothing: score the first token of the first row.
        if targets.iter().all(|&t| t == IGNORE) {
            targets[0] = tokens[1.min(tokens.len() - 1)];
        }
        model.set_batch(Batch::Lm { tokens: &tokens, targets: &targets });
    }
}

/// The focus positions of a batch, in sequence order.
pub fn focus_positions(seqs: &[&Sequence]) -> Vec<Position> {
    seqs.iter().enumerate().map(|(r, s)| (r as u32, s.focus.expect("every sequence of this batch has a focus") as u32)).collect()
}

/// Per sequence, the log-probability of each scored target token under the
/// model as it stands (teacher forced), in [`Sequence::scored`] order.
pub fn target_logprobs(model: &impl Editable, shape: Shape, seqs: &[Sequence]) -> Result<Vec<Vec<f32>>, String> {
    let objectives = model.token_objectives().ok_or("the model reports no per-token log-probabilities")?;
    let mut out = Vec::with_capacity(seqs.len());
    for chunk in seqs.chunks(shape.rows) {
        let refs: Vec<&Sequence> = chunk.iter().collect();
        shape.set(model, &refs);
        model.forward();
        let lp = objectives.batch_token_logprobs();
        for (r, s) in chunk.iter().enumerate() {
            out.push(s.scored().map(|p| lp[r * shape.block + p]).collect());
        }
    }
    Ok(out)
}

/// How a target continuation scores: its tokens' log-probabilities.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct Score {
    /// The summed log-probability of the whole target.
    pub logprob: f64,
    /// The smallest probability any target token has.
    pub min_token_prob: f64,
    /// The probability of the target's first token: whether the prompt starts the target at all.
    pub first_token_prob: f64,
}

impl Score {
    pub fn of(logprobs: &[f32]) -> Score {
        let logprob = logprobs.iter().map(|&v| f64::from(v)).sum();
        let min_token_prob = logprobs.iter().map(|&v| f64::from(v).exp()).fold(1.0, f64::min);
        let first_token_prob = logprobs.first().map_or(1.0, |&v| f64::from(v).exp());
        Score { logprob, min_token_prob, first_token_prob }
    }

    /// Every target token has probability above one half, so the target is
    /// also the greedy continuation.
    pub fn holds(&self) -> bool {
        self.min_token_prob > 0.5
    }

    /// The prompt no longer starts the target: its first token's probability is below `below`.
    pub fn erased(&self, below: f64) -> bool {
        self.first_token_prob < below
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_completion_scores_exactly_its_target_tokens() {
        let s = Sequence::completion(&[10, 11, 12], &[20, 21], Some(1));
        assert_eq!(s.tokens, vec![10, 11, 12, 20]);
        assert_eq!(s.targets, vec![IGNORE, IGNORE, 20, 21]);
        assert_eq!(s.scored().collect::<Vec<_>>(), vec![2, 3]);
        let t = Sequence::text(&[1, 2, 3]);
        assert_eq!(t.targets, vec![2, 3, 3], "a text row scores every position, so a build that computes a batch only through its last scored position computes all of it");
    }

    #[test]
    fn a_target_holds_when_every_token_is_more_likely_than_not() {
        assert!(Score::of(&[(0.9f32).ln(), (0.6f32).ln()]).holds());
        assert!(!Score::of(&[(0.9f32).ln(), (0.4f32).ln()]).holds());
    }
}
