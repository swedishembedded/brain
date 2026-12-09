<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# kernel-performance - roadmap

Scope: Cross-cutting kernel and execution-architecture work (selection, fusion, providers, precision tiers).

## Status

The engine work under every model: from a substantially-better-than-naive WGSL
engine to one architecturally able to approach peak on the hardware it runs
on. Phases closed: 0 trustworthy measurement; 2 fused paged attention (prefill
live behind `Op::PagedAttentionFused`, split-key decode live at batch 1 only,
where it wins); 3 host synchronisation removed from serving (device admission
heads for qwen3 and qwen35); 4 transformer-block fusion; 5 the kernel sweep by
family (norms, attention backward, conv, MoE device routing and grouped GEMM,
Q4, MLA/DSA/GDN, reductions); 6 runtime execution on Vulkan (per-buffer
dependencies, asynchronous submission, graph capture and replay, a persisted
pipeline cache); 8 the `OperatorProvider` ABI with `ArchDesc`, schedule-space
autotuning, FP8 and NF4 tiers, native f16, AVX2/AVX-512-VNNI/NEON int8 packs.
Phase 1 (the wrong kernel unreachable) has its gate,
`scripts/gates/check-kernel-selection.sh`, whose allowlist is the M1.3
inventory of call sites not yet on a selector seam. Distributed execution
moved to `distributed-execution.md`.
Every pure answer of `backend_api::select` (`candidates`,
`row_invariant_candidates`, `exact_decode_group_rows`, `i8_gemv_max_rows`) is
recorded per op and dtype over a domain straddling each threshold it states and
every capability it reads (`crates/backend-api/tests/selection_table.rs`, 896
rows, about 935M cells): a refactor that moves one cell's kernel fails it.
Whether a device has int8 tensor cores is one answer,
`select::int8_tensor_cores` over `select::I8_MMA_MIN_CC` (which
`kernels_cuda::MMA_S8_MIN_CC` re-exports), for the policy, the CUDA provider,
the tuners and the fine-tune planner.
A native kernel asked for by name is eligible by one rule,
`kernels_cuda::get_at` (its floor at or below the device's capability), the
by-name counterpart of `kernels_cuda::find`.

## Decisions this ledger encodes

1. **Provider seam now, native packs later.** WGSL is the portable reference
   and correctness oracle, not the performance ceiling. Phase 8 builds the
   `OperatorProvider` ABI and the architecture descriptor; **no vendor pack
   ships in this campaign.** See the amended WGSL bullet in `AGENTS.md`'s
   conventions section.
2. **Build for hardware this box lacks, with a Zephyr-style harness contract.**
   FP8/FP4, native f16/bf16 compute, VNNI/AMX/AVX-512 and matrix-engine paths
   are implemented and capability-gated regardless of what this box can run.
   A test that cannot execute here **skips loudly** (see "The hardware-harness
   contract" below), is recorded in a machine-readable capability ledger, and
   states plainly that its behaviour is unvalidated on this box and may fail on
   the box that can actually run it. Current hardware is not the target this
   campaign is aimed at.
3. **Do not trust ancient ledger claims.** Every row in the findings table
   above was re-derived from the tree, not carried over. As this campaign
   corrects stale `AGENTS.md`/roadmap claims, the correction lands in the same
   change that proves it, named as such.
4. **The audit is the candidate set, not the sequence.** `AGENTS.md` §E already
   records that on this engine "every confident hypothesis has been wrong and
   the profile has been right" - including a killed hypothesis that
   per-dispatch overhead dominates, and M22 (`qwen35.md`) measured the qwen35
   decode path at ~2% host time, which bounds what graph capture can return
   there. Ordering *within* a phase is set by a fresh profile, not by the
   audit's prose ranking; a candidate the profile shows cannot move a real pass
   is recorded as **killed**, which is a successful outcome of this process,
   not a failure to build it.

## The hardware-harness contract

Modelled on how firmware test suites gate on a hardware harness rather than
skip silently: `brain_testutil::skip_unvalidated_capability(cap, reason)`
(built in M0.3) prints a warning naming the capability and the hardware it
needs, states plainly that the behaviour is unvalidated on this box and may
fail on hardware that has it, and appends a row to a machine-readable ledger
(`make test/capability-report` renders it). Nothing here may be silenced by a
flag that makes it fatal by default - it is missing *hardware*, not a bug - but
`BRAIN_REQUIRE_CAPABILITIES=<list>` exists for the box that does have the
capability, so that box's CI can promote the named skip to a hard failure the
same way `BRAIN_REQUIRE_FIXTURES=1` does for `brain_testutil::skip`.

---

## Not started (outside this release)

- Expert banks past a device's storage binding: refused at load today on a
  device that validates bindings (`Gpu::binds_whole`, `enforces_binding_limit`). Serving them means splitting a bank into
  binding-sized pieces, which the gather and grouped kernels cannot take as
  they are: a slot indexes any expert of the one bound buffer by id, so a split
  needs either a dispatch per piece over ids remapped to it or kernels that
  bind several pieces.
- Open: whether the FP8 storage tiers' `Reference` and `RegisterTiled` MatMul
  are row-count invariant like BF16's. `KernelVariant::row_count_invariant`
  declares them only for F32/BF16/F16, so `row_invariant_candidates` is empty
  for F8E4M3/F8E5M2 wherever the GEMV is unavailable (no `fp8_storage` or no
  barriers: 940800 of 1075200 decision-table cells) where BF16 falls back to
  `Reference` (`selection_table.golden`); an exact-decode caller refuses FP8
  weights there. Declaring it needs the F8 decode-to-f32 kernels shown to sum
  each output in one accumulator, `k` ascending, as `matmul_reg3.wgsl` does.
- Phase 1 leftovers: the call sites in `check-kernel-selection.sh`'s allowlist
  (glmdsa's LayerNorm, huginn's ParamStore-dispatched matmuls and their
  backward) onto the selector seams.
- Decode-side `Op::PagedAttentionFused` call sites for qwen35, qwen35moe,
  deepseek2 and glmdsa; `paged_flash_prefill_hd256` wired into `qwen35::serve`
  with its gradcheck re-verified.
- A multi-tensor optimizer: `weight`/`grad`/`m`/`v` flattened into one slab
  per category and bound by sub-range, through every crate that builds a
  `ParamStore` (today `2P+1` dispatches a step).
- The native Vulkan `ERROR_DEVICE_LOST` crash found beside the timestamp fix
  (M6.7 narrowed it; it reproduces 3/3).
