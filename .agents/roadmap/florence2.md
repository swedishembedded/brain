<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# florence2

Scope: Florence-2 vision-language model (`crates/florence2`).

## Status

**Status: M1-M7 all done.** M1: tokenizer. M2: DaViT vision tower
(patch embed, SpatialBlock, ChannelBlock, full tower, vision-token
projection - all verified against real weights end to end). M3: BART
encoder-decoder + greedy generation, verified against real weights. M4:
location-token -> bbox parser. M5: `ground` capability action + real import
path + CLI/residency/model-store registry wiring, verified end to end
including a real GPU run - `brain do florence2 ground` is a real, reachable
command. M6: LoRA + full fine-tune training for the BART text side,
gradient-checked and overfit-verified (see below). M7: model docs + README
entry.

## Needs a GPU run or hardware

- Real-weight GPU (wgpu) parity: the cosine-gated parity tests run on the
  CPU-JIT backend explicitly; GPU runs use the same kernels and builders.

## Not started (outside this release)

- NPU, unless it is a straightforward reuse of the yolov8/zipdepth Intel-NPU
  paths.
- `data::qwen_tokenizer::encode_with_specials` scans every special token at
  every position; a prefix index for long inputs.
