<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# lsa

Scope: Latent sparse attention - the semantic key index, selection-driven sparse attention over the paged KV cache, and their training (`model::lsa`, `model::paged_sparse`).

## Status

The method is Kubicek et al., arXiv:2610.42147; the authors' reference
implementation (Apache-2.0) is the oracle, attributed in `/NOTICE.md`. LSA is a
shared subsystem of `crates/model`: a model supplies its attention heads and
head layout; clustering, selection and the sparse read are written once.

## Needs a GPU run or hardware

- Run the new geometries' device gates (`brain-model` lib `paged_sparse`,
  `brain-ricursive` `lsa` and its real-weight sparse test) on a card: they
  pass on the software adapter, which cannot hold the real checkpoint's 200
  MiB weight binding and says nothing about GPU timing.

## Not started (outside this release)

- Tensor-core sparse attention: a native (`gpu_core::provider::cuda`) kernel
  over a block of consecutive queries and the union of their selections,
  offered like the native flash prefill and picked up by the on-device
  crossover; needs a tensor-core card to validate (the P40 has none).
- Sparse prefill bandwidth: bf16 KV tier for the sparse read, the shared
  window as a dense sliding tile (it is a fifth of every selection), and more
  bytes in flight per workgroup.
- D-LSA on the generic trainer (`ModelFit`) and device kernels for the
  distillation arithmetic, which is host math today. Left open: the
  distillation is a per-layer analytic-gradient loop over a teacher built from
  captured queries and keys, with no model forward to differentiate, so it
  does not take a `ModelFit` visitor naturally; the device work is the teacher
  (an attention-mass softmax over all keys) and the KL step, two new kernels
  with a gradcheck. The host cost per 32k-token sample of a 65B global layer
  is measured in `ripple.md`.
- N-LSA at short contexts: the window as a dense banded tile in the training
  kernels (it is half of every selection), so training below 8k stops paying
  gathers for it.
- Quantized index storage (bf16 centroids, fp8 tree nodes) gated on retrieval
  agreement separately from KV-tier numerical error.
