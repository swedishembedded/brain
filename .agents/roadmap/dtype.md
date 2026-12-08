<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# dtype - roadmap

Scope: One `DType` with capability as data, storage tiers through the `Ops`/`Weight` façade, the NPU seam, and honouring each tensor's stored precision.

## Status

The dtype program is done through B11: one `DType` with capability as data
(B1), unified GEMM pickers with a register-tiled variant (B2), the
`Ops`/`Weight` façade over f32, int8 and Q4 (B3), bf16 and f16 storage tiers
decoded inline (B4, B5), the `@dtype` kernel header with a CI matrix (B6),
qwen3, flux1 and flux2 on `Ops` (B7), full float-kernel coverage (B8), a bf16 KV cache (B9), an
opt-in bf16 training tier (B10) and native f16 compute where the device offers
it (B11). One device grammar (A4), no `GraphBackend` (C1), `NpuModel` as the
only NPU seam (C2, C3), a perf-number gate over `docs/` (A1, A2). A GGUF is
served honouring each tensor's stored quant, never with a silent fp32 upcast
(Qwen3-VL's stored tier is its default).

## Open: every model's linears on `Ops` (B7)

flux1, flux2 and wan's device stack hold every linear as a `Weight` and run
it through `Ops::linear` (`Weight::upload` with a `TierPolicy` in flux1): the
shared `model::dispatch::LinW` enum and its per-call-site `F32`/`I8` forks are
gone, wan builds one block graph for every tier where it had a dense and a
quantized twin, and none of them registers a matmul kernel at a numbered slot.
Their forward outputs and kernel census are pinned at every tier
(`crates/{flux1,flux2,wan}/tests/it/forward_pins.rs`) and stayed bit-identical
through the move on the CPU backend and on lavapipe (GEMV, `matmul_reg3`,
DP4A).
What remains, by size (counted over the `src` trees of the layer-4 crates):

- Two fp32 GEMM selections live in `model::ops`: `Ops::linear`'s dense rule
  (`gemm_variant` over `matmul_gemv`/`matmul_reg3`/`matmul`) and
  `Ops::matmul`'s (selector head over `matmul_reg2`, `Ops::matmul_rows` over
  `matmul_reg2`/`matmul`, the vendor TF32 product where the device has it).
  Making them one changes what one side dispatches, so it needs the
  `matmul_reg2` to `matmul_reg3` swap measured for every `Ops::matmul` fp32
  caller and a decision on TF32 for the dense models.
- fp32 linears dispatched by hand-numbered slot: 320 `("matmul*",
  kernels::MATMUL*)` registrations in 58 model crates and 57
  `gemm_variant`/`mm_rows_off`/`pick_gemm` calls in 19. Largest: qwen3 (27
  rows, 10 calls), minimaxmusic3 (26, 4), clip (13, 3), qwen3tts (11, 2),
  lfm2 (9, 3), t5encoder (8, 3), decide (8, 6), gpt2, horizon,
  codeformer (7, 3 each), wan's trainer (`devgrad`, 6, 6). A model that already runs the `gemm_variant` rule
  over those three kernels moves by holding `Weight::dense_f32` and calling
  `Ops::linear`, with no change in what it dispatches.
- Model-local tier enums and int8 helpers: `flux2::devgrad::Base` (`F32`/`I8`)
  and its trainer's own matmul slots, `gemma4::block::Proj`, hand-dispatched
  int8 products in `s3dit` (7 call sites) and `qwen3::serve::Engine::mm8`
  (the seam its measured int8 selector needs, `Ops::with_selector`, exists).
- `scripts/gates/format-logic.allow`: 65 matches in 27 files, led by
  qwen3 (`model.rs` 9, `serve.rs` 6), toypid (7) and qwen35's importer (6).

## Not started (outside this release)

- Storage tiers for the rest of the conv family (`conv2d_gd*`,
  `conv_bias_reg`, `conv_act*`, `conv2d_tiled`, `convtr1d`/`convtr2d`); norms,
  attention and elementwise kernels stay f32 by decision.
- The KV write direction in `scripts/build/kernelmeta.py` and `compile_all.rs`
  (`dtype_variant_store`), f16 packing for KV writes, and the bf16 KV tier as
  a third selectable tier of `qwen3::serve::Engine`.
- C4 leftovers: ASR NPU instances onto `NpuModel`, TTS's four stateful NPU
  sessions, and the ~20 per-model `*_topology.rs` ONNX emitters onto one
  builder.
