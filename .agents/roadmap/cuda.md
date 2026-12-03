<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# backend-cuda - roadmap

Scope: The native CUDA backend and native CUDA kernels (`crates/backend-cuda`, `kernels-cuda`, `wgsl-cuda`, `cuda-aot`).

## Status

The native CUDA backend is a full `backend_api::Backend` on the Driver API
(`crates/backend-cuda`: NVRTC and AOT cubins with a cache keyed by target,
flags and specialization; a stream-ordered memory pool; CUDA Graphs keyed on
dispatch structure; split memory limits; a cuBLAS provider; NCCL collectives)
with 97 native kernels in `crates/kernels-cuda` behind the `OperatorProvider`
seam (`gpu_core::provider::cuda`, `ProviderRegistry::for_gpu`): int8 and fp8
GEMV and GEMM, tensor-core prefill, flash and paged attention including the
fused GQA decode at head width 128, the Gated DeltaNet chunk recurrence,
convolution training, MoE. Every native kernel is gated against the WGSL
reference. Qwen3.8-27B int8 decodes at 12.4 ms a token on one card (from 81).

## Design decisions worth not re-litigating

- **CUDA kernels will live in `crates/kernels-cuda`, not `crates/kernels/cuda/`.**
  `scripts/build/kernels-regen.sh` derives const names as UPPER_SNAKE of a
  `.wgsl` stem, so `cuda/matmul.cu` collides with the existing `MATMUL`;
  `kernels::ALL` is asserted to compile on the test device kernel-by-kernel;
  `cost.rs`'s ratchet demands a cost formula per entry; and all five WGSL
  metadata cross-checks are WGSL-text-specific with zero purchase on CUDA C++.
  A sibling crate with its own registry and its own gate is cheaper than one
  script hosting two disjoint validators.
- **The binding is not the tile budget.** Reporting the card's real VRAM as the
  one binding figure made chunked pipelines size slabs they cannot bind, and
  reporting `2 GiB - 1` starved them on a large card. Superseded by the split
  limits (see "Memory limits"): tile budgets read the working set.
- **Tier policy is a `const` + ratchet test, not a `.toml`.** A tier table is a
  status ledger; those live in `.agents/`, and a number nothing checks goes
  stale.
- **CUDA Graphs are keyed on the dispatch's structure, not its parameters.**
  Done, with one deliberate departure from the plan's wording: the uniform
  key excludes `threads` as well as the parameter values. Including it would
  give every advancing sequence position a fresh uniform address and so
  invalidate the graph at precisely the boundary
  `cuGraphExecKernelNodeSetParams` exists to survive - the grid is a property
  of the launch, not of the storage. Everything else stands: pinned staging
  and a `cuMemcpyHtoDAsync` as each step's first node, exec-update rather than
  one instantiated graph per position, `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`,
  and `read`/`poll_wait` kept out of the captured region by confining capture
  to a single `submit`.
- **Capture is triggered by a repeated submission SHAPE, never by a step-cache
  hit streak.** The rejected trigger could not fire: `StepCache::Key` includes
  the parameters, and the position-carrying steps can never repeat. The shape
  of a submission - its kernels, its buffers and its parameter block sizes -
  repeats every token by construction, and it is also the exact thing a graph
  records, so it is both a trigger that fires and one that means something.

## Needs a GPU run or hardware

- W4A16 NVFP4 wgmma GEMM (remote branches `w4a16`, `wip/w4a16-2026-11-27`):
  rebase, finish or drop the N64 build, and land only with its CUDA oracle
  tests run on a Hopper card and a device-event measurement against the
  product it replaces (`LinearActivations::Bf16` only; `auto` stays E4M3).

## Not started (outside this release)

- The gradcheck suite on `--backend cuda` for every op the forward gate
  covers.
- cuBLASLt for the quantized GEMM family, and cuDNN fused attention where its
  layout contract matches.
- Q4/K-quant register-tiled native kernels and a dtype axis in the tier
  policy.
- Per-generation tensor-core packs (WMMA sm_70+, MMA sm_80+, WGMMA/TMA sm_90+)
  for the remaining hot kernels.
- Surfacing: a per-op tier column in `brain devices`, `--trace-impl`, cost
  formulas for CUDA steps, and CUDA in `parity-gate.sh`.
