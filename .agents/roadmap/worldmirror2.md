<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# worldmirror2 - roadmap

Scope: WorldMirror-2 multi-view 3D reconstruction (`crates/worldmirror2`).

## Status

Port of HY-WorldMirror-2.0, a DINOv2-based multi-frame 3D scene
reconstruction model that predicts Gaussian splats, depth/normal maps, and
camera pose from one or more images, with an NPU export path. Forward parity
against the reference is verified.

## Needs a GPU run or hardware

- NPU throughput/latency benchmarking (only numerical parity has been measured
  so far)

## Not started (outside this release)

- wgpu memory-budget autotuning and frame pipelining
- Further CPU matmul blocking (column tiling) if forward speed needs another
  step
