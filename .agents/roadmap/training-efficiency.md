<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# training efficiency - roadmap

Scope: Where a served LoRA training step spends its time on Qwen3-class models (diagnosis of 2026-11-19), the parity-preserving fixes, and the deferred items that change numerics or draw order.

## Status

Training efficiency without changing numerics: every item is checked by
`brain_testutil::step_parity` (eight real SFT records; loss, gradients and
post-step weights within the old path's run-to-run band), and an item that
changes numerics is a new arm, never shipped as an optimisation. Done: the
tier-1 harness, rows trimmed under weighted loss (about 2.3x for policy
gradient, KTO, DPO), KTO single-row passes (about 2x), a lazy cached KTO
reference (removes 55 minutes), D1, D2, the CPU fast path sized by work, LoRA
reservation from the trainer's buffers, shared cast scratch (33.06 to 17.13
GiB at 4k), `--max-batch` planned from the card. Profiled (nsys, ncu):
attention is 74% of a warm SFT step at about 8% of peak, base GEMMs at the
roof, host gaps under 2%.

## Needs a GPU run or hardware

- R6: Hopper-native causal flash attention, forward and backward (wgmma/TMA),
  first; then R10 (LoRA GEMMs in fp32/TF32 with their casts).

## Not started (outside this release)

- A4 Qwen3 held-out scoring in process with a cached base score (needs a
  generic argmax readout and scoring of the exported adapter); A6 skipping the
  head product for rows with no supervised token; A7a the policy-gradient base
  pass through `AdapterOverride::BaseOnly`.
- R1 bucket-shuffled draw order; R2 `SavedPolicy::Keep` for qwen3 when
  activations fit; R3 LoRA fused into the base GEMM epilogue; R4 bf16
  activations end to end; R5 fused epilogues; R7 multi-GPU data parallelism
  over `GradSync`; R8 scoring on a second card; R9 per-record attention
  isolation for packed rows.
- A7b a device-side gradient norm and A8 deferred loss readback (below the
  measured host gap).
