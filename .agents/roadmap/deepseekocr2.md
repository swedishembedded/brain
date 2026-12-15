<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# deepseekocr2 - roadmap

Scope: DeepSeek-OCR-2 (`crates/deepseekocr2`).

## Status

DeepSeek-OCR-2 is supported end to end (M0-M12): real-checkpoint inference
with dynamic crops (2 to 6 tiles of 768 px plus the 1024 global view,
`serve::Reading`), batched resampler encoding (`Resampler::encode_views`),
LoRA and full fine-tune with overfit proofs, `Shardable` on the shared
decoder, the CLI, capability and residency surface through the shared OCR
serving crate, an ONNX/NPU export of the resampler, and user docs.

## Needs a GPU run or hardware

- Running the exported graphs on real NPU hardware; the decoder's MoE ONNX
  export on a host with enough free RAM.

## Not started (outside this release)

- A serving test of the paged engine on the real decoder (the serving matrix's `serve` cell, as DeepSeek-OCR's
  `serve_real.rs`): without it the architecture stays `preview` on the model card although its cancel and batch
  cells are certified.

- An ONNX export of SAM's windowed attention with decomposed relative-position
  bias (the vision tower's NPU path).
- A native fast path for SAM's CPU forward; bf16 tensor-core linears in the
  encoders; SAM/CLIP batching beyond the resampler.
