<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# dtype - roadmap

Scope: One `DType` with capability as data, storage tiers through the `Ops`/`Weight` façade, the NPU seam, and honouring each tensor's stored precision.

## Status

The dtype program is done through B11: one `DType` with capability as data
(B1), unified GEMM pickers with a register-tiled variant (B2), the
`Ops`/`Weight` façade over f32, int8 and Q4 (B3), bf16 and f16 storage tiers
decoded inline (B4, B5), the `@dtype` kernel header with a CI matrix (B6),
qwen3 on `Ops` (B7), full float-kernel coverage (B8), a bf16 KV cache (B9), an
opt-in bf16 training tier (B10) and native f16 compute where the device offers
it (B11). One device grammar (A4), no `GraphBackend` (C1), `NpuModel` as the
only NPU seam (C2, C3), a perf-number gate over `docs/` (A1, A2). A GGUF is
served honouring each tensor's stored quant, never with a silent fp32 upcast
(Qwen3-VL's stored tier is its default).

## Finish for release

- [ ] Weight-only int8 for the decode build. `qwen3::Qwen` already runs a
  frozen int8 base with fp32 activations (`int8_base`, the `matmul#w=w8`
  kernels) for a LoRA build; the decode build does not take it, so a Q8_0 GGUF
  cannot be served with its weights as stored and its activations in fp32.
- [ ] The token embedding and LM head of a Q8_0 GGUF are still widened to fp32
  on the device at either tier (the decode build holds its tables in fp32), as
  is the F16 vision projector.
- [ ] The GGUF decoder is decoded to one host fp32 map
  (`qwen3vl::gguf_import::weights`) before the int8 upload. A packed GGUF
  source (`qwen3::gguf_import::open_source`'s plan) through
  `Qwen3Vl::from_streamed_decoder` would bound the host copy to one tensor.
- [ ] `moe_linear_gated_i8.wgsl`/`_q4.wgsl` carry a stale `@dtype f32` header
  (no `array<f32>` storage binding exists): mark them `n/a`.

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
