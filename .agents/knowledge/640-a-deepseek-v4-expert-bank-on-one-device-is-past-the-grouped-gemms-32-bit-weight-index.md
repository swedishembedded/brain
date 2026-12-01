<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 640. A DeepSeek-V4 expert bank on one device is past the grouped GEMM's 32-bit weight index

**Lesson:** `matmul_reg3_grouped.wgsl` (the grouped expert GEMM behind `model::moe::expert_fwd_grouped*`) finds an
expert's weights at `w_base = e * k * n` in `u32`, and WGSL has no 64-bit integer to widen it to. One projection bank
of DeepSeek-V4.1's routed experts is 384 x 2304 x 5120 = 4.53e9 values, past 2^32 = 4.29e9, so on one device the
offset of every expert from about 364 on wraps and the GEMM reads another expert's weights without any error. The
element type does not matter: the index counts values, not bytes, so a bf16 or fp8 bank wraps at the same expert. An
expert-parallel shard of the same bank (96 experts over four ranks, `model::moe::ep`) is 1.13e9 values and indexes
safely, which is how the one-node measurement in `.agents/roadmap/distributed-execution.md` got its one-card baseline:
the four shard banks one after another.

**Rule:** a grouped GEMM over a bank of more than 2^32 values must take the bank in pieces of at most 2^32 values
(one binding and offset per piece, or the expert's base passed per tile group), never one binding; until one does,
a caller holding all of a large model's experts on one device splits the bank itself. The same bound holds for every
WGSL kernel that indexes a weight buffer with `u32`.
