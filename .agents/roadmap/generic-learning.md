<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# generic-learning

Scope: brain owns a thinking budget that always terminates, scoring of given tokens under a given context for any model or adapter, KL-to-champion on a rehearsal set in SFT and PG, and on-policy distillation from a teacher model: the model half of the generic learning loop. Items GL-R1 to GL-R4 and the brain-side stop list.

## Status

The model half of the generic learning loop. Built: GL-R1, a thinking budget
that always closes (the block ends at the budget even when the model never
emits `</think>`); GL-R2, the `score` action (`POST /v1/run`) returning
log-probabilities of given tokens under a given context for any model or
adapter; GL-R4, on-policy distillation from a teacher model. Length is
controlled by the budget, never by template switches or per-model flags.

## Not started (outside this release)

- Held-out token accuracy for in-process scored fine-tunes: a generic
  argmax readout on `TokenObjectives` (qwen35's `enable_token_argmax` exists),
  reported in `HeldOutScore` through `model::score` with a test. The unlanded
  source is the remote branch `wip/brain-k2-2026-11-27`; port it, do not
  rebase it.
- GL-R3 KL-to-champion on a rehearsal set in SFT and PG (SPL-010/011). The
  term is built on the shared path: `model::kl` gives a rehearsal token (one
  the champion produced, its champion log-probability recorded with `score`)
  the loss `beta * (e^u - u - 1)`, `u` the policy's log-probability less the
  champion's, whose expectation over the champion's tokens is
  `beta * KL(champion || policy)` and whose gradient's expectation is that KL's
  gradient exactly (unit test over a whole small vocabulary). It enters any
  `TokenObjectives` model as CE-gradient weights after one forward
  (`forward_weights`, `apply_champion_kl`), beside the ordinary supervised
  positions over one denominator; the exponential is capped as GRPO's ratio is
  (`bounded_exp`, now shared from `model::kl`). Gradcheck:
  `crates/gradcheck/tests/it/champion_kl_fd.rs` (tiny random Qwen3 and GPT-2,
  every parameter, the policy below, above and past the cap from the
  champion). Supervised fine-tuning trains on it: a prepared split's
  `<split>.champion.bin` (`data::loader::split_champion_path`, one f32 per
  token, NaN off the rehearsal tokens; refused when its length, a value above
  0, or a value on an unsupervised token is wrong, or the split has no example
  index) reaches the shared causal-LM objective, which drops the rehearsal
  positions from the forward's cross-entropy and applies the term at
  `model::kl::CHAMPION_BETA` (1) over the same denominator, in training,
  held-out and probe batches (rehearsing passes are not overlapped; packed
  rows refuse rehearsal tokens). The step log and `StepReport.metrics` carry
  `champion_kl` beside the step's tokens per second. Spec:
  `crates/qwen3/tests/it/sft_champion_kl.rs` (tiny random Qwen3 on the CPU: a
  token the policy already gives what the champion gives trains as context;
  one below the champion trains as cross-entropy weighted by
  `beta * (1 - e^u)`; the reported term is its mean; a bad sidecar is
  refused). Still open: the record field that fills the sidecar (a supervised
  answer's `champion_logprobs`, one per token as `teacher_logprobs` counts
  them, carried through the chat encoder to `EncodedSplit`), beta as a run
  parameter rather than the constant, and PG's rehearsal batches through the
  same function.
