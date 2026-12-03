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

## Finish for release

- [ ] `qwen35moe` serves a released GGUF at uniform int8 (`gguf_load::default_tier`,
  `resident_qwen35moe::default_tier`), so a K-quant tensor is re-encoded to int8
  instead of held as stored. `qwen3`, `qwen35` and `qwen3vl` read each tensor at the
  tier it is stored in (`gguf::held_tier`: `qwen3::stored_weight_policy`,
  `qwen35::int8_gguf_resident::held_tiers`, `qwen3vl::gguf_import::decoder_tiers`);
  `qwen35moe` needs the same per-tensor policy and a real Q4_K_M MoE checkpoint
  to validate it against end to end (none is in the model store today).

## Needs a GPU run or hardware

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
