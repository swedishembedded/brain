<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# backend-vulkan - roadmap

Scope: The native Vulkan backend (`crates/backend-vulkan`).

## Status

The native Vulkan backend (`crates/backend-vulkan`, ash with WGSL to SPIR-V
through naga) runs every kernel the generated tier offers. Fixed along the
way: test binaries that built real devices unsynchronised (every GPU test now
goes through `gpu_core::testgpu`'s serialised device, kept so by a gate),
deferred reclaim freeing buffers live descriptor sets still named (device
lost), the half-rate arithmetic against wgpu, wgpu's 2.00x resident overhead
and its upload regression (fixed in the patched wgpu), and roof caches keyed
by backend. A real 22B LTX checkpoint streams on a 24 GB card at 20.9 GiB
peak.

## Needs a GPU run or hardware

- `crates/catalog/tests/it/npu_model_parity.rs` hung once under a full `make
  test` with the OpenVINO NPU compiler present (one thread at 100% CPU);
  re-run the binary alone and the full suite back to back to tell an isolated
  bug from contention.

## Not started (outside this release)

- An intermittent SIGSEGV at test-binary exit in `brain-qwen3 --lib`, very
  likely an NVIDIA driver defect.
- The native backend is still slower than wgpu on the streamed 22B LTX block
  (block submit and wait 6.8 s against 3.6 s over 8 layers); what is left is a
  residency window.
