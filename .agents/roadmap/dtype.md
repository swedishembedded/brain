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

- [ ] A block-quantized vision projector (the Q8_0 `mmproj` of
  `Qwen3-VL-8B-Instruct-abliterated-v2`) is widened to fp32 on the device;
  `qwen3vl::gguf_import::projector_tier` holds only an F16 or BF16 one packed.
  Holding it as int8 needs the ViT block linears (`model::vit`) to read a
  weight-only int8 weight with its group scales.

## Not started (outside this release)

- A faster weight-only int8 GEMV for the decode build: holding a Q8_0 GGUF as
  stored with fp32 activations costs decode speed against the W8A8 path it
  replaced (Qwen3-VL on a P40, 40 tokens: 4B 2.05 s to 2.5 s, 8B 2.67 s to
  4.0 s), since the weights are decoded byte by byte without DP4A.
- Storage tiers for the rest of the conv family (`conv2d_gd*`,
  `conv_bias_reg`, `conv_act*`, `conv2d_tiled`, `convtr1d`/`convtr2d`); norms,
  attention and elementwise kernels stay f32 by decision.
- The KV write direction in `scripts/build/kernelmeta.py` and `compile_all.rs`
  (`dtype_variant_store`), f16 packing for KV writes, and the bf16 KV tier as
  a third selectable tier of `qwen3::serve::Engine`.
- C4 leftovers: ASR NPU instances onto `NpuModel`, TTS's four stateful NPU
  sessions, and the ~20 per-model `*_topology.rs` ONNX emitters onto one
  builder.
