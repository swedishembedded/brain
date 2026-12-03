<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# ouro

Scope: The Ouro looped language model (`crates/ouro`).

## Status

Brain's share of the looped-decoder work: Ouro reuses one 48-layer stack for
`total_ut_steps` passes per token, with per-pass attention history, an exit
gate and a pass-selected or exit-weighted head.

## Needs a GPU run or hardware

- A served end-to-end check of a from-scratch model emitting a tool call over
  `/v1/chat/completions` (needs a model trained far enough to call tools).

## Not started (outside this release)

- LoRA on the looped stack (`OuroTrainer::train_lora` refuses by name) and
  LoRA serving on the looped path.
- Adopt `model::serve::visit_state::VisitPool` (one block table for every
  pass's plane, visit-aware prefix reuse).
- Teacher-forced `score` and the served `policy_trace` for ouro, which policy
  gradient on a from-scratch model needs.
