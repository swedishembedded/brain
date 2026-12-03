<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# spectrallm

Scope: SpectralLM, the decoder with a truncated real-Fourier residual stream and per-mode spectral mixers (`crates/spectrallm`), its operators, and the comparisons its paper reports (`papers/spectral-lm`).

## Status

The paper (`papers/spectral-lm/`) holds the method, the registered protocol
and every measured result; this ledger holds what is built, what is open and
why the scope is what it is.

## Not started (outside this release)

- Sequence-axis state mixing with occasional attention (the Gated DeltaNet
  mixer, `model::gdn_mixer`).
- Adaptive depth, measured as FLOPs to a fixed held-out quality.
- FLOPs to a target quality as the standard metric (periodic held-out loss
  curves).
- Multiscale or innovation-gated states, only after the two above move the
  quality-per-FLOP frontier.
