<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# continual-state - roadmap

Scope: Durable recurrent state and cheap, undoable adapter updates for the hybrid decoders.

## Status

Durable recurrent state and cheap, undoable adapter updates for the hybrid
decoders (CL-B1..B5), named by id from the applications that would use them.
Nothing is started.

## Not started (outside this release)

- CL-B1 (M) Host-serializable recurrent state with an exact round trip. - A
  `RecurrentSlot` can be written to bytes and restored into a fresh slot. The
  header carries a format version, the config digest, the weights digest, the
  ADAPTER digest (state computed under one adapter is invalid under another),
  the token count, and a hash of the consumed token prefix. A checksum covers
  the payload. Any mismatch is a typed error, never a silent restore. - Test
  first, on the tiny qwen35 config on the CPU backend: prefill(A), save,
  restore into a fresh slot, continue with B, and compare logits with
  prefill(A+B) at the backend's parity tolerance. Also: restore under a
  different adapter digest is refused; a flipped payload byte is refused;
  restoring twice gives the same continuation. - Acceptance: the test above is
  red on HEAD (no API) and green after. `make test test/parity check`.
- CL-B2 (L) Hybrid-aware prefix cache for qwen35 (after CL-B1). - A cache
  entry for a hybrid model holds the KV blocks of the prefix and a
  recurrent-state snapshot at the same boundary, keyed like qwen3's cache by
  adapter namespace plus token prefix. Entries are refcounted and evictable
  under the memory authority's budget. - A prefix hit must produce exactly the
  logits of a cold prefill. Throughput claims need a measurement (CL-B4), not
  the design. - Acceptance: a conformance test that a warm and a cold request
  give equal logits, a namespace test (a base request never adopts an
  adapter's entry), an eviction test under a tiny budget. `make test
  test/parity test/e2e/api-conformance`.
- CL-B3 (M) Paired evaluation of an incumbent and a candidate adapter in one
  process. - With the adapter bank (qwen3) the base, the incumbent and the
  candidate are resident at once. Expose an SDK call that runs the same prompt
  set against two adapter ids with the same seeds and returns per-prompt
  outputs and token logprobs for both, so a caller can run a paired test
  without a model reload between the two. - Acceptance: a bank test in which
  two adapters with known different behaviour are compared on a fixed prompt
  set; outputs equal the single-adapter servers' outputs at equal batch
  composition (batched kernels are not bit-stable across compositions, so the
  comparison is by logits). `make test test/e2e/api-conformance`.
- CL-B4 (S) Measure what the design depends on, on the GH200, and record it. -
  LoRA step time on qwen3 8B and qwen35 27B at stated sequence lengths (the
  existing qualification gate for one SFT step), prefill throughput of qwen35
  for a stated prompt length, and the time to save and restore a state (CL-B1)
  from pinned host memory and from disk. - Acceptance: numbers recorded in a
  knowledge entry with the command that produced them and the sharing state of
  the device. These are the numbers the latency budget of any caller is
  derived from; until they exist, every such budget is an estimate.
- CL-B5 (M) Byte-equal rollback on a live adapter swap. - The follow path
  (`--adapter-manifest`, `--watch-adapters`) already offers a new release
  beside the old and then withdraws the old one. Add the converse as a tested
  guarantee: withdrawing the new release (rollback) leaves the responses to a
  recorded probe set byte-identical to those before the swap, compared at
  equal batch composition. - Shared with the continual reader's V17 check; one
  implementation. - Acceptance:
  `a_rolled_back_swap_leaves_the_live_response_byte_identical`-style test in
  the catalog or cli adapter tests. `make test check`.
