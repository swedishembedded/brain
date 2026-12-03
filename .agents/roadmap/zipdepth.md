<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# zipdepth - roadmap

Scope: ZipDepth monocular depth (`crates/zipdepth`).

## Status

Monocular depth support: train/quantize/infer ZipDepth (pure-conv, 6.1M
params) on CPU/GPU/NPU, load open pretrained weights, and run a realtime
camera/image depth demo. Depth Anything 3 was originally in scope and has
been dropped - ZipDepth is the depth model.

## Needs a GPU run or hardware

- INT8 quantization - activation-range calibration mechanics are fixed, but no
  run against real weights/calibration images has measured how far the INT8
  scales move or what that does to depth quality
- Camera capture path is implemented and unit-tested down to the V4L2 ABI
  level, but has not been confirmed against a real webcam
- GPU/NPU full-model execution through the camera loop is wired but likewise
  unconfirmed against real camera hardware
