<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# lfm2 - roadmap

Scope: LFM2.5-Encoder (`crates/lfm2`).

## Status

LFM2.5-Encoder: a bidirectional embedding encoder ported to brain's Rust+WGSL
engine, with chunked long-context inference, training, an NPU export path,
and a partial residency/serving integration. Forward parity is verified
against the reference implementation on both CPU and GPU backends, and
against the NPU export via OpenVINO.

## Not started (outside this release)

- 8k-context training: the masked-row gather before the MLM head needs a
  chunked-regime builder, since materializing full-vocabulary logits at 8k
  context exceeds the device's per-buffer size limit
- Residency: length-bucketed batched `run_batch`, registration in the generic
  D-Bus executor, staged tokenize/encode/head pipelining so requests overlap,
  an NPU device lane, and batched padding (zeroed pad states plus an additive
  key mask)
- `brain perf` integration: a resident-backed concurrency benchmarking target,
  an NPU perf target, and a full model x device x concurrency table
- Ragged/mixed-length batched inference - only exact-length builds are
  supported today
- Registering the bidirectional/MLM encoder in the (currently causal-only)
  generic benchmarking harness
