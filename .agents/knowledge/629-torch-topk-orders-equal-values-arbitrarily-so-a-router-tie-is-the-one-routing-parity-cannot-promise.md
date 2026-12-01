<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 629. torch.topk orders equal values arbitrarily, so a router tie is the one routing parity cannot promise

**Lesson:** a reference MoE router that selects with `torch.topk` has no defined winner among equal scores. brain's
noaux router (`router_gate_sigmoid.wgsl` and its workgroup twin) breaks a tie to the LOWER expert index, deterministically,
and that is documented as brain's rule, not as the reference's. A parity gate compares expert SETS and prints the
selection margin (k-th minus (k+1)-th biased score, in units of the scores' own error bound) so a near-tie is visible
instead of surfacing as an unexplained routing mismatch.

## Evidence (2026-12-01, torch 2.14.1+cpu)

- `torch.topk(tensor([[1., 2., 2., 0., 2., 1., 0., 0.]]), 3)` returns indices `[1, 4, 2]`: neither ascending nor
  descending among the three 2.0 entries.
- All-zero rows: k = 3 of 8 gives `[6, 5, 4]`, k = 6 of 384 gives `[3, 4, 1, 0, 2, 5]`, k = 6 of 16 gives
  `[12, 9, 10, 11, 14, 15]` (the CPU kernel's partial sort, unstable). The CUDA kernel is a radix select with its own
  order, so the production reference is not even self-consistent across devices.
- Continuous fp32 scores tie with probability zero: the DeepSeek-V4.1 tiny goldens route every token of every MoE call
  identically under brain's rule (`crates/model/tests/it/moe_sqrtsoftplus_parity.rs`).
