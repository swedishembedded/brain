<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# mirage - roadmap

Scope: Mirage visual perception model (`crates/mirage`, arch id `mirage`).

## Status

Mirage, a 51.3M-parameter perception model (convolutional stem, gated-mixing
and HConvGLU body, attention blocks, a CenterNet-style dense head with mask
prototypes, a text reader, and an 8-layer decoder with hyper-connection lanes
and engram tables), written from the checkpoint's own facts and proven against
numerical goldens: import of the F32 safetensors and the 2-bit Cactus-Quant
`.cact` archive, the forward passes, heads and OCR, the host trainer (full,
head, LoRA, multi-task, gradient checks) with the saved-activation policy and
recomputed attention, serving through capability, CLI, SDK, HTTP and D-Bus
with batching (L4), native low-bit execution of the deployment archive (L5)
and the opt-in A8 activation mode.

## Not started (outside this release)

- Device backward for training (the host trainer is done).
- The decoder step floor: GEMM selection at M 1-64 in the shared layer, fused
  rmsnorm, flash-decode attention, an `mhc_maps` workgroup kernel, fewer
  launches in the structured Hadamard MLP; measured on an idle card, with an
  ncu roofline of the top five kernels.
