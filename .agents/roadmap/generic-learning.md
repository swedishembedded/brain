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
- GL-R3 KL-to-champion on a rehearsal set in SFT and PG as a shared-path
  term with backward and gradcheck: recorded behaviour, the reference pass and
  PG exist; the term is not yet in the shared trainer.
