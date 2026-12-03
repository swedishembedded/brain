<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# vlm - roadmap

Scope: Vision-language models: Qwen3-VL, FastVLM, Moondream 3 (`crates/qwen3vl`, `fastvlm`, `moondream3`).

## Status

Vision-language models: an image (and, for one variant, more) plus text in,
text out.

## Not started (outside this release)

- Real batching. Each request has its own image, so the ViT pass is
  per-request; the decoder has no batch axis wired. `run_batch` is the serial
  default and says why.
- **Region/point/detect heads - BLOCKED on material that is not here, not on
  effort.** Everything this repo knows about them is the string
  `"model.region."`. There is no tensor manifest, no shape, no reference
  `region.py` (the golden dumper copies the modeling code out of the
  CHECKPOINT directory at runtime), no checkpoint on this machine, and no
  torch to run a dumper with. Writing the heads from memory would be an
  architecture invented against no golden, no reference and no weights - and
  the failure mode is a head that returns plausible coordinates that are
  wrong, which nothing here could detect.
- Batched prefill: one weight sweep per N positions instead of per token (the
  decode tape is m=1).
