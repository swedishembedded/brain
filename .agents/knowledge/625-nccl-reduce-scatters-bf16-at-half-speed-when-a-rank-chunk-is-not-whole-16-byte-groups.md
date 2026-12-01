<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 625. NCCL reduce-scatters bf16 at half speed when a rank's chunk is not whole 16-byte groups

**Lesson:** `ncclReduceScatter` of bf16 runs 1.8-2.6x slower than of f32 moving the same bytes whenever the per-rank
chunk (`count * 2` bytes) is not a multiple of 16 bytes; aligned, the two run at the same rate. f32 is unaffected even
when its chunk is misaligned, and all-reduce is unaffected. Measured with `brain bench collectives` on A100-SXM4-80GB,
NCCL 2.32.7, two nodes over InfiniBand: world 8 at 256 MiB (aligned) 5.27 ms f32 and 5.27 ms bf16; world 8 at
256 MiB - 16 B (chunk 14 B past a boundary) 5.3 ms f32 and 13.9 ms bf16; world 6 at 256 MiB (chunk 10 B past)
5.34 ms f32 and 11.76 ms bf16. A 12-rank run showed the same. The sharded optimizer padded each unit only to
`world * align` elements (whole 32-bit words per rank), so for most world sizes and unit sizes its bf16 gradient
reduce-scatter ran on the slow path; the bench never shows it at power-of-two sizes and worlds.

**Fix:** `ShardLayout::plan` (`crates/model/src/zero/layout.rs`, the one place a unit's padding is computed) pads
every unit to a multiple of `world * align * CHUNK_WORDS` elements, so each rank's chunk is whole 16-byte groups
(8 bf16 or 4 f32 elements). The padding belongs to no tensor: it is packed as zeros, reduced and updated as zeros and
never unpacked into a parameter, so under a rank-ordered reduction (the host collective) results are bit-identical
to the unpadded layout. NCCL's own summation order follows which rank owns an element, and padding can move that
owner, so across the two layouts NCCL agrees to rounding, not bit for bit (the distributed-execution ledger's
determinism contract never promised more across layouts). A checkpoint saved under the
old layout no longer equals the current one and resumes through the logical reassembly path (`read_logical`).
`brain bench collectives` keeps taking sizes as given, so it still measures the library's own behaviour. Spec:
`zero::layout` tests `every_rank_chunk_is_whole_16_byte_groups` and
`the_padded_layout_reduces_bit_identically_to_the_unpadded_one`.
