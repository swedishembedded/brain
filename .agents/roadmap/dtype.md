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

flux1, flux2, wan's device stack, t5encoder's encoder, ltxv's DiT blocks,
clip's text and EVA towers, lfm2's encoder, every horizon head and backbone and
gpt2 (training and KV decode), codeformer's code-prediction trainer, qwen3tts'
Talker generation engine and MTP code predictor (forward, KV decode, training
forward) and minimaxmusic3's DiT (served and trainer forward) and RVQ depth
decoder run every forward linear through `Ops::linear` (`Weight::upload` with a
`TierPolicy` in flux1, `Weight::dense_f32` over the parameter store in
t5encoder, clip, lfm2, horizon, gpt2, codeformer's trainer, qwen3tts and
minimaxmusic3;
`Ops::linear_rows` for lfm2's fused `in_proj` and gpt2's decode qkv thirds): the shared
`model::dispatch::LinW` enum and its per-call-site `F32`/`I8` forks are gone,
wan builds one block graph for every tier where it had a dense and a quantized
twin, ltxv's attention, MLP and text-cross-attention sublayers are one function
each for every tier (its fp32 and quantized block runners stay two: they differ
in residency and caching, not in what a sublayer computes), and none of them
registers a matmul kernel at a numbered slot. Their
outputs and kernel census are pinned per backend, CPU and lavapipe
(`tests/it/forward_pins.rs` in each crate), and stayed bit-identical through the
move on both (GEMV, `matmul_reg3`, DP4A). Every backend compiles a kernel on its first
dispatch, so registering the façade set beside a model's own costs nothing for
the kernels it never runs (qwen3tts' 19 kernels plus the façade build in 4-7 ms
on the CPU backend, 137-144 ms before; 42-45 ms on lavapipe, 661-714 ms before).
What remains, by size (counted over the `src` trees of the layer-4 crates):

- Three dense fp32 selections live in `model::ops`, and stay three. Two are
  `Ops::linear`'s named `DenseRows` policies: `gemm_variant`'s (GEMV or tile by
  the device's workgroup barriers; flux1, flux2, wan, qwen3tts, minimaxmusic3) and `pick_gemm`'s
  (`TileWhenFull`: tile from 8 rows and 128 output columns on any device,
  `--naive-gemm`; t5encoder, clip, lfm2, horizon, gpt2, codeformer). They select different kernels at shape classes
  their callers dispatch: on a device without barriers (`matmul` against
  `matmul_reg3` when full), at 8-32 rows (GEMV against tile), and at outputs
  under 128 columns or under 8 rows (the GEMV or the tile against `matmul`; t5encoder's
  `[16, 64]` output projection is one), so one rule would move one side's
  dispatches. The third is `Ops::matmul`'s (selector head over `matmul_reg2`,
  `Ops::matmul_rows` over `matmul_reg2`/`matmul`, the vendor TF32 product where
  the device has it); joining it needs the `matmul_reg2` to `matmul_reg3` swap
  measured for every fp32 caller and a decision on TF32 for the dense models.
- fp32 linears dispatched by hand-numbered slot: 286 `("matmul*",
  kernels::MATMUL*)` registrations in 58 model crates and 45
  `gemm_variant`/`mm_rows_off`/`pick_gemm` calls in 17. Largest: qwen3 (27
  rows, 10 calls; its server has its own selection: TF32, split-K, exact
  decode), minimaxmusic3 (17, 2), clip (9, 1), lfm2 (9, 2),
  decide (8, 6), codeformer, horizon (5, 2 each), gpt2 (4, 2), t5encoder's trainer
  and wan's (`devgrad`). A `pick_gemm` model moves at `DenseRows::TileWhenFull`
  and a `gemm_variant` one at its `gemm_variant` form, with no change in what
  it dispatches. ltxv's vocoder and NA decoder keep their own matmul slots.
  clip's are its text tower's backward products and `ClipVision`'s (the
  shared `model::vit` builders): `Ops::matmul_dx`/`matmul_dw` tile by the
  device's barriers and take the vendor library, where the text backward
  tiles by `pick_gemm`'s rule on any device, so moving it moves dispatches.
  lfm2's are the same backward pair and its GEMM attention's `matmul` /
  `matmul_reg3` (`block::GemmAttnIds`), which are products, not linears;
  horizon's are its backward pair, split-K included; gpt2's its backward pair;
  qwen3tts' two are its MTP backward pair (the naive `matmul_dx`/`matmul_dw` on
  every device, where `Ops::matmul_dx`/`matmul_dw` tile by the device's barriers).
  minimaxmusic3's are its DiT trainer's backward pair (`pick_gemm`'s rule on any
  device, like clip's text backward), its vocoder's conv-as-GEMM products and
  `mm3_bench`'s GEMM sweeps, which register the candidates they time.
  codeformer's inference transformer keeps its slot because its `matmul_reg3`
  is the shared `vae::blocks` prefix slot and its `KERNELS` is a compile-time
  array composed into the serving set; moving it means making both lists
  runtime ones first.
  decide's encoder is not on `pick_gemm`'s rule (it narrows a full tile to
  `matmul_reg3_64` where 128x128 tiles leave the card idle, measured in
  `Encoder::gemm`), so it moves only with a `DenseRows` form of that rule; its
  kernels already resolve by name, so its head alone would gain nothing.
- Norms: `Ops::rmsnorm`, `Ops::layernorm` and `Ops::layernorm_bwd` (or its
  parts `layernorm_stats` / `layernorm_dx`; over `model::ops::norm_kernels`,
  twins chosen by `block::rms_variant` / `ln_variant` as before) carry the
  LayerNorms of gpt2, clip's text and EVA towers, horizon (whose split-K
  gain gradient stays its own), toyseq2seq, toypid, decide's encoder and
  head, sam1's blocks and sam2's token-row norms (trunk, decoder, memory
  attention and fuser, mask-decoder trainer), forward and adjoint,
  t5encoder's RMSNorms and flux1's LayerNorms and QK-RMSNorms.
  Hand-numbered norm rows (`rmsnorm*`, `layernorm*`, `ln_*`, `gn_*`,
  `l2norm*`, fused QK-norm kernels) in the layer-4 crates: 307, was 379.
  Not on the façade yet:
  - The RMSNorm backward, two rules: `block::rmsnorm_bwd` (coalesced dx,
    gain gradient split from 2048 rows) and `rmsnorm_bwd_at` (per-element,
    one stage). An `Ops` form would delegate to either without a third
    copy, but no model on `Ops` adopts one unchanged yet: lfm2's backward
    pairs with `rmsnorm_fwd_at`, t5encoder's trainer builds no `Ops`.
  - `rmsnorm_fwd_at`'s always-per-element forward (lfm2 and others; moving
    it to the twin moves bits by ~3e-6), `ClipVision` (its list is the
    shared `CLIP_VISION_PIPELINES`), `vision::LayerNorm2d` (sam1's and
    sam2's channels-first norms; it resolves the `norm_kernels` by name),
    GroupNorm, `l2norm_scale` and the fused QK-norm/RoPE kernels.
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
