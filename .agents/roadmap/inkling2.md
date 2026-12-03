<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# inkling2

Scope: Inkling 2 Mini (`Inkling2LoopForConditionalGeneration`): a looped MoE decoder with depth-attention residuals, plus a vision tower, served and trained from the published checkpoint, with every new building block landing as a shared op.

## Status

Inkling 2 Mini is served and trained from the published checkpoint
(`thinkingmachines/Inkling-2-Mini` in the model store, bytes as downloaded):
the looped MoE decoder with depth-attention residuals, NVFP4 and MXFP8 expert
banks consumed in their interleaved layout, the vision tower, serving with the
shared visit plan (ouro and huginn migrated onto it), training on the frozen
quantized base and full fine-tuning. Validated on one GH200 on CUDA and Vulkan
(2026-11-22): every campaign suite passes; real-weight parity within 1.2e-4 to
3.2e-4 of the reference's own bf16-vs-f32 distance; default arithmetic KL at
most 2.2e-2 nats with greedy agreement on 75 of 76 positions. Decisions: the
default serves reference numerics (activation quantization is an opt-in tier);
the router stays binary32.

## Not started (outside this release)

- Throughput (an uncached 22-27 token forward is 0.51-0.54 s on CUDA, 4.7-7.2
  s on Vulkan): a barrier-using `depth_attn_fwd` (69% of kernel time, a
  softmax over at most 8 states); prefill grouped by expert instead of the
  per-slot gather (`moe_nvfp4_gemv_gather` 15%); `flash_attn_gqa_ext`,
  `router_gate_sigmoid`; about 3,500 `cuMemAlloc`/`cuMemFree` pairs and 3,000
  launches a forward, to be replaced by retained blocks or a step arena.
- Tests sharing the pooled Vulkan device concurrently lose it (#300:
  `flash_ext`, `serve_visit_state`); each passes alone.
