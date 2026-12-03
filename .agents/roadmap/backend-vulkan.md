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

## Finish for release

- [ ] Concurrent use of one shared Vulkan device returns wrong results: tests
  on the pooled device (`gpu_core::testgpu::dev`) on several threads see
  `ERROR_DEVICE_LOST`, fence timeouts and wrong numbers
  (`convtr2d_group_isolation` leaks across groups in about 40% of runs at 2+
  threads, 0 of 30 serial; knowledge #300). Suspects: the per-handle
  pending-step list and the asynchronous ring shared by threads (one thread's
  flush retiring another's descriptor sets, uniforms or buffers). Next: a
  two-thread reproducer on one kernel, then the recycler's and
  `retire_batch`'s ownership. Until fixed, the parity gate runs the Vulkan
  gradcheck serially.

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
