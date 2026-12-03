<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# quantized training, PEFT and memory-bounded loading - roadmap

Scope: Quantized training, PEFT and memory-bounded loading over any checkpoint precision.

## Status

Adapters share one substrate (`crates/model/src/adapter/`, `AdapterKind`): LoRA with rsLoRA, LoRA+ and
LoRA-FA, DoRA, IA3, LoKr, stacked-expert LoRA over NVFP4/MXFP8 banks, and LoRA over NF4, int8 and FP8
frozen bases; external LoRA and LoKr adapters fold in.

Goal: any brain model that exposes compatible operations and objectives can use
any registered adapter method or full fine-tuning over any compatible checkpoint
precision, on any backend that has an optimized path or a verified portable
fallback, with memory bounded by contract. Adding a storage format, adapter
kind, optimizer or objective touches no model crate; adding a model touches no
codec, loader, adapter, optimizer or trainer code. Where each concept lives is
in `.agents/rules/architecture.md` ("Where the quantized load/train concepts
live"); the loader inventory this plan starts from is knowledge entry 337; the
per-architecture matrix of what is offered today, with the test behind each
cell, is `docs/reference/training-capabilities.md`.

## Invariants

1. **A quantized checkpoint is never implicitly expanded to full precision**
   during load, inference, adapter training, full training or offload/reload.
   Loading has exactly three operations: Preserve (copy packed bytes), Repack
   (lossless layout change) and Convert (a numeric change under an explicit
   policy, in bounded tiles, recorded in a load report). Staging and scratch
   budgets are configured and independent of the largest tensor. An unsupported
   source/destination pair is a clear error, never a silent fp32 detour.
2. **Four independent precision policies**: storage, compute, gradient
   accumulation, optimizer state (plus an optional master copy). No policy
   implies another.
3. **Mixed precision is the normal case.** Every tensor keeps its own descriptor
   through load, residency, forward, backward, optimizer update, save and
   reload. Kernel choice comes from operand formats, shape and device
   capability in the shared op and provider layers, never from a model-crate
   conditional. Fused tensors and expert sets with mixed formats are split into
   compatible groups or explicitly repacked, never promoted to fp32.
4. **No silent precision change.** `auto` policies take allowed ranges and
   report every choice. Optimizer selection is explicit, never substituted.
5. **Placement charges physical destination bytes**, from the tensor's
   descriptor, not an fp32 element count.
6. **A model supplies only** its graph, parameter manifest (names, shapes, roles,
   adapter targets), declarative checkpoint mapping, I/O and objectives, and
   custom ops.
7. **Every low-precision path ships a measured accuracy check** against a
   higher-precision reference with format-specific tolerances (absolute error,
   relative L2, cosine, non-finite count). Portable WGSL is the reference and
   fallback; tensor-core paths are the default where the device has them.

## Enforcement

| gate | what it holds | allowlist (shrink-only, reason per entry) |
|---|---|---|
| `check-crate-layers.sh` + `crate-layers.map` | every workspace package on a layer; no upward dependency; the architecture crate table is generated from the map | `crate-layers.allow` |
| `check-whole-tensor-loads.sh` | no new whole-tensor fp32 read (`with_tensor`, `tensor_f32`, `read_model_dir`, `checkpoint::load`, in-memory derived checkpoints) in production code | `whole-tensor-loads.allow` |
| `check-format-logic.sh` (also run by `check-kernel-selection.sh`) | no `Weight::<format>`, `kernels_cuda::` or codec call in a model crate | `format-logic.allow` |
| `check-adapter-naming.sh` | `.lora_a`/`.lora_b` spelled only inside `model::adapter` | `adapter-naming.allow` |
| `check-placement-accounting.sh` | no new caller of fp32-element sizing helpers | `placement-accounting.allow` |
| `check-training-capabilities.sh` | the capability page is generated from `training-capabilities.tsv`; every named test exists and is a live `#[test]`; every registered conformance tier and SDK chat fine-tuner has a row | none (the declaration is the source) |
| `check-model-flags.sh` | no `--<architecture>-<option>` flag in production code; options are model-agnostic (`model::policy`) or derived from the memory plan | `model-flags.allow` (the deprecated aliases) |

A migration that removes a call site deletes or lowers its allowlist entry in
the same commit. A new violation is a design defect, not an allowlist addition.

## Finish for release

- [ ] An end-to-end test of a mixed-format model (FP8, NF4, bf16 and f32
  tensors) through load, forward, backward, save and reload.

## Needs a GPU run or hardware

- A layer-streamed full fine-tune of a 27B-class model on a real checkpoint
  (proven on tiny models and Qwen3-0.6B).
- NF4 at least 2x faster than preserved FP8 end to end, measured on an
  uncontended card (1.25x-1.4x contended; the loader alone 2.6x).

## Not started (outside this release)

- Projected gradients beyond qwen3 (qwen35, ricursive, inkling2,
  layer-streamed and sharded builds), a device kernel for the `X Q` product,
  the refresh interval and basis study on a real run.
- Device Adafactor and device master updates; pinned staging with a dedicated
  transfer stream; training state sharded over two devices; bounded value
  reads of `DeviceTiles`.
- flux2's int8 base onto `Ops`; qwen35 int8 and int4 LoRA bases; full
  fine-tune on qwen35moe and glmdsa over packed weights; Offload and
  Microbatch planner levers; non-LLM crates onto packed sources.
- FP4 and INT4 KV tiers; native FP8 and NVFP4 tensor-core GEMMs; PiSSA, EVA,
  LoftQ, LoHa, OFT, VeRA; device memory by category.
- Removal of the deprecated `--<architecture>-<option>` aliases
  (`model-flags.allow`).
