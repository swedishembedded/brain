<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# huginn

Scope: Huginn (Raven), the prelude/recurrent-core/coda decoder (`crates/huginn`).

## Status

The recurrent contract differs from Ouro's whole-stack loop: the input is
embedded by a prelude, a shared core is applied a variable number of times
with the embedded input re-injected through a linear adapter, and a coda
un-embeds the final latent state into the tied head.

## Needs a GPU run or hardware

- A generated golden of the released checkpoint's continuation, and a
  reference golden for the `compress-sN` cache that gates the sharing ring.

## Not started (outside this release)

- Adopt `model::serve::visit_state::VisitPool`: one block table over every
  visit's plane and visit-aware prefix reuse.
- Bounded prefill: chunk the prompt through `paged_flash_prefill` so the slab
  is chunk-sized, and charge it in the estimate.
- Truncated backprop in the reference's sampled-depth mode, and LoRA.
- bf16 weights; a serve-time depth knob (the resident's 12 steps are a
  compile-time constant).
