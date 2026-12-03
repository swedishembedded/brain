<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# llava - roadmap

Scope: LLaVA-1.5-13B (`crates/llava`).

## Status

LLaVA-1.5-13B: a CLIP-L/14@336 vision tower spliced into a Vicuna-1.5
(LLaMA-2 13B) decoder by a two-layer `mm_projector`. Brought into this
workspace as [`supir`](supir.md)'s optional captioner - see that ledger's
licence section for why `supir` itself carries no auto-fetch, which is
unrelated to this crate's own (Apache-licensed code, non-commercial
LLaMA-2/Vicuna weights) scope.

## Needs a GPU run or hardware

- A real LLaVA-1.5-13B checkpoint fetched, imported and run (only the
  tokenizer was fetched).

## Not started (outside this release)

- Multi-turn conversation and visual question answering beyond a single
  caption call (`template.rs` implements `caption_prompt` only).
- An HF-dumped golden for the `caption` action's preprocessing
  (resize-shortest-edge, center-crop, CLIP normalize).
