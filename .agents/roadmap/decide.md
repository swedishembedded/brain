<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# decide - roadmap

Scope: The decision model (`crates/decide`, `crates/decisions`).

## Status

The decision model is built and served: a bidirectional state encoder with a
trainable candidate-to-state cross-attention head returning a calibrated
distribution over runtime-supplied options (`crates/decide`,
`crates/decisions`, the Laya arm), clean-room against a published interface
and wire-compatible with System One clients. Training, calibration,
evaluation, promotion and serving are described in
`docs/reference/models/decision.md`.

## Not started (outside this release)

- A batched inference path for `run_batch`: `Decide::pack_batch` packs several
  states into one encoder pass for training only; across requests an instance
  answers one at a time, and the Laya arm builds its head for one call.
