<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# rknpu - roadmap

Scope: native Rockchip RV1103/RV1106 NPU support (own compiler and `/dev/rknpu` runtime, no vendor SDK), a lean low-RAM build of brain for 32-bit ARM boards, and YOLOv5 detection served on such a board.

## Status

The reference board is a Luckfox Pico Plus (RV1103: one Cortex-A7, 64 MB DDR of which
Linux sees 33 MB, 24 MB CMA, uClibc-ng 1.0.31, `rknpu` driver v0.9.2 non-IOMMU). The
target is real-time object detection on that board with brain as the only inference
engine: brain loads a brain checkpoint, compiles it for the NPU itself and serves it.

## Needs a GPU run or hardware

- Detection throughput: 15 inferences/s, 46 ms each, of which the NPU is ~23
  ms. Writing the 3-channel input costs ~6 ms because each pixel fills a
  16-lane atom; lowering the 2x2/s2 stem to a CPU space-to-depth on input
  would quarter that and 1.2 MB of NPU memory. Max pool on the NPU's PPU would
  take the last CPU op off the path.
- The model must load before the camera starts: with the camera running, the
  board's CMA is too fragmented for the model's buffers.

## Not started (outside this release)

- SiLU (stock YOLOv5/YOLOv8 checkpoints) needs a LUT lowering on the NPU.
