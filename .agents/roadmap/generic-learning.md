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
  champion). Still open: a prepared dataset that carries the champion's
  per-token log-probabilities to the causal-LM objective (a split sidecar and
  the record field that fills it), PG's rehearsal batches through the same
  function, and the run report of the term beside training tokens per
  second.
