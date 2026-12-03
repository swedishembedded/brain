<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# probe - roadmap

Scope: Per-device GEMM capability probe and roofline (`model::probe`, `gpu_core::roof`).

## Status

`model::probe` (the per-accelerator, per-dtype GEMM capability measurement
an orchestrator's node status report publishes) and `gpu_core::roof` (the measured silicon
ceiling every "% of peak" divides by).

## Not started (outside this release)

- A ceiling that survives the thermal state (the best of the last N sweeps
  rather than one cached sweep).
- A real `VK_KHR_cooperative_matrix` GEMM in `brain-backend-vulkan` (the
  existing GLSL kernel is NVIDIA-shaped and unwired).
- A smaller-tile sibling of `matmul_reg2` (its register tile is sized for a
  P40), measured on Intel Xe.
