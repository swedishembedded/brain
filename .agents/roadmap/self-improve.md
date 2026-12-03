<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# self-improve

Scope: Self-improvement and training regimes over datasets built from agent trajectories (`crates/rl`).

## Status

The model half of agent self-improvement is built (P2-P19f): a generic
weighted-`Batch` contract and the `crates/rl` weighted-training driver; one
device LoRA representation with residency hot-swap; per-token log-probabilities;
the `Objective` seam with `WeightedCe`, GRPO (with RFT/STaR as its degenerate
case), DPO, top-K distillation and mixture/anchor replay; generic rollout,
`Environment` and `Verifier`; lineage with programmatic promote and reject;
resumable LoRA adapters; `rl::improve::cycle`; a multi-cycle continual-learning
harness with two runnable demos. ATIF is an application's format and was removed
from brain (P1). Measured: the sequential SFT-plus-rehearsal regime accumulates
capability on its own task family (P19f); the general continual-learning claim
of P19 is not established.

## Needs a GPU run or hardware

- P6, the demonstrable proof: a model improving from real reward-stamped
  trajectories an agent runtime records (blocked on the P0 reward-stamp
  contract being filled by a producer).

## Not started (outside this release)

- P2's weighted batches adopted by the other `Head`-using models (qwen3 has it).
- P5/P6a: the swap trigger wired to a live server or a timer.
