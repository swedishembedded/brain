<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# kronos - roadmap

Scope: Kronos financial candlestick model (`crates/kronos`).

## Status

Kronos financial candlestick foundation model: a BSQ tokenizer (OHLCV bar to
hierarchical discrete tokens) plus a causal autoregressive decoder with a
dual head, ported to brain's Rust+WGSL engine. Tokenizer encode/decode and
the decoder's primary head are verified against the reference implementation,
as is the NPU export via OpenVINO; a KV-cached rollout gives an exact,
significant speedup over the naive autoregressive loop.

## Needs a GPU run or hardware

- On-NPU end-to-end autoregressive driver that grows context over the two
  exported graphs plus the host-side BSQ decode step

## Not started (outside this release)

- Full parity validation for the remaining stages of the ladder: a single
  isolated decoder block, the exposure-bias sampling path, and the complete
  autoregressive `generate` loop (only tokenizer encode/decode and the first
  decoder head are confirmed against the reference so far)
- `ForecastModel` adapter - mapping panel data to OHLCV bars and wiring the
  multi-variate inputs it requires
- Threaded host matvec path (rayon) for the KV-cached rollout
- GPU-accelerated prefill for the KV-cached rollout
- Sample-batching in the stochastic forecast adapter - the kernels already
  support batch size > 1, but the sampling loop doesn't use it
- Register the coalesced `rmsnorm_rows` via `block::rms_variant` instead of
  dispatching the naive per-element norm by hardcoded index (lessons §76 -
  named alongside chronos2/fincast/12 other crates; measured 8.7x- 23.5x left
  on the table for norms alone elsewhere in the tree)
