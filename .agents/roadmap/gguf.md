<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# gguf - roadmap

Scope: GGUF as container and execution representation (`checkpoint::gguf`, import, quantize).

## Status

GGUF, from container/interchange format to execution representation. Brain's
GGUF reader (`crates/checkpoint/src/gguf.rs`) has been a solid mmap-backed
loader for a while: full v2/v3 KV metadata, bounded per-tensor and per-range
decode, and every mainstream GGML block format decoded to fp32. What it was
missing is the thing llama.cpp treats as basic: a Q8_0/Q4_K/etc. tensor does
not have to become fp32 (or brain's own INT8) to be read - it can stay in, or
land in a lossless device-native repack of, its own quantized representation
all the way to the GPU.

This ledger tracks that workstream plus the container-completeness gaps found
alongside it (split GGUF, missing ggml dtypes, embedded chat templates, a
`brain models inspect` command). Full design rationale, the corrected premises,
and the milestone-by-milestone plan live in the session that authored this
ledger; this file is the terse, load-bearing status record per `AGENTS.md`'s
own rule that this is where "work still outstanding on ONE model [or
subsystem]" belongs, not `docs/`.

Two facts worth keeping visible because they contradict what an external
review of this codebase assumed:

- `gguf::int8_direct::try_i8_rect` (Q8_0 → brain packed-int8, byte-exact, no
  fp32 anywhere) already existed before this ledger started, with exactly one
  caller (`flux2`). This workstream generalizes it, it does not invent it.
- `qwen35::int8_gguf_resident` does **not** use that fast path - it dequantizes
  every tensor to fp32 before requantizing, same as every other GGUF-backed
  model. It only avoids a *whole-model* fp32 intermediate, not a per-tensor one.

## Needs a GPU run or hardware

- `qwen35moe` end to end on a real Q4_K_M MoE checkpoint (none is in the model
  store): the per-tensor stored tiers (`gguf_load::held_tiers`), K-quant routed
  and shared expert banks (`model::moe_kq`) and the K-quant mixer linears are
  gated on a synthetic K-quant GGUF
  (`qwen35moe/tests/it/gguf_kquant_tiers.rs`) against the fp32 engine on the
  stored values; the real release adds the 256-expert scale, its Q6_K/Q5_K mix
  and the decode and prefill speed of K-quant banks. A K-quant bank is gathered
  per slot at every row count (no grouped prefill kernel as `moe_i8_grouped`
  is for int8 banks), a Gated DeltaNet `out_proj` stored as a K-quant is held
  at int8 (its column regroup splits a K-quant super-block), and a K-quant
  embedding table is held as an fp32 table: measure the prefill cost and the
  table's bytes on the real file before deciding whether either needs more.
- `brain-qwen3:gguf_vs_safetensors_real` and `brain-ltxv:gguf_quant_real` in
  `PARITY_STRICT_SUITES` once run on real checkpoints.

## Not started (outside this release)

- The 7 remaining IQ grid codebooks deferred out of M18
  (`IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`), each needing
  a large NGRID lookup table ported from ggml with the same
  fetch-real-source-before-writing discipline M18 established. Not attempted
  for lack of time, not lack of a ground-truth source (the same
  `ggml-common.h`/`ggml-quants.c` fetch M18 already did has them).
- `Engine`-based serving (`qwen35`'s and `qwen35moe`'s CLI residents,
  `crates/qwen35::serve`/`qwen35moe::serve`) is safetensors-only
  (`checkpoint::load`) - M21 gave both residents a working GGUF tokenizer
  fallback, but activation on a `.gguf` checkpoint still cannot get past that
  point (a pre-existing, documented limitation, unchanged by M21). Wiring
  `Engine` itself onto a GGUF source is a separate, larger piece of work
  outside this ledger's own scope.
