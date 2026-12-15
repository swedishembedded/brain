<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# generic-learning

Scope: brain owns a thinking budget that always terminates, scoring of given tokens under a given context for any model or adapter, KL-to-champion on a rehearsal set in SFT and PG, and on-policy distillation from a teacher model: the model half of the generic learning loop. Items GL-R1 to GL-R4 and the brain-side stop list.

## Status

The model half of the generic learning loop. Built: GL-R1, a thinking budget
that always closes (the block ends at the budget even when the model never
emits `</think>`); GL-R2, the `score` action (`POST /v1/run`) returning
log-probabilities of given tokens under a given context for any model or
adapter; GL-R4, on-policy distillation from a teacher model; GL-R3,
KL-to-champion on a rehearsal set in SFT and PG (SPL-010/011, below). Length
is controlled by the budget, never by template switches or per-model flags.

GL-R3 (SPL-010/011). `model::kl` gives a rehearsal token (one the champion
produced, its champion log-probability recorded with `score`) the loss
`beta * (e^u - u - 1)`, `u` the policy's log-probability less the champion's:
its expectation over the champion's tokens is `beta * KL(champion || policy)`
and its gradient's expectation that KL's gradient exactly (unit test over a
whole small vocabulary); the exponential is capped as GRPO's ratio is
(`bounded_exp`). It enters any `TokenObjectives` model as CE-gradient weights
after one forward (`forward_weights`, `apply_champion_kl`). Gradcheck:
`crates/gradcheck/tests/it/champion_kl_fd.rs`. The record field: a supervised
assistant answer's `champion_logprobs` (one per token the answer trains, as the
template renders it after its prompt) is validated at the record boundary (rule
`champion_logprobs`: only on a supervised answer of an imitation record, not
beside `loss_weight`/`loss_spans`, values at most 0, one per token where the
answer is encoded), renders the record answer by answer, and reaches
`<split>.champion.bin` through `EncodedSplit::champion` (spec
`crates/data/tests/it/chat_champion_logprobs.rs`; the SDK path
`finetune::tests::a_rehearsal_record_is_trained_answer_by_answer`). Supervised
fine-tuning drops the rehearsal positions from the forward's cross-entropy and
applies the term over the same denominator in training, held-out and probe
batches, reporting `champion_kl` (spec `crates/qwen3/tests/it/sft_champion_kl.rs`).
A policy-gradient run trains the rehearsal tokens of its imitation records by
the same `model::kl::champion_term` (`pg_batch::Rehearsal`), reports
`rehearsal_tokens` and `champion_kl` per step and `sequences_rehearsal`, and
refuses a rollout that carries champion scores (spec
`crates/rl/tests/it/pg_rehearsal.rs`: the step equals cross-entropy weighted by
the term's weights). `beta` is a run parameter: `FitOpts::champion_beta`
(default `model::kl::DEFAULT_CHAMPION_BETA`, 1; refused unless finite and at
least 0), `ChatFineTune::champion_beta`, `ChatFullFineTune::champion_beta`,
`brain finetune --champion-beta`, and the served training API's
`champion_beta` (sft and policy_gradient only); a run's identity names it only
off its default.

## Not started (outside this release)

- Held-out token accuracy for in-process scored fine-tunes: a generic
  argmax readout on `TokenObjectives` (qwen35's `enable_token_argmax` exists),
  reported in `HeldOutScore` through `model::score` with a test. The unlanded
  source is the remote branch `wip/brain-k2-2026-11-27`; port it, do not
  rebase it.
