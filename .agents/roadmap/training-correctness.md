<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# training correctness - roadmap

Scope: Source-level training-correctness audit (2026-11-08): items T001-T060, their gates and the conformance-suite plan.

## Status

A source-level audit of the training path (2026-11-08), items T001-T060 with
their gates. Every P0 and P1 item is fixed and gated by the test named in its
row in git history (T027's overlong-length penalty belongs to the DAPO preset
of T039, T034's learned-verifier generalisation to T042-T043). What remains
are P2 features and two seed-dependent tests.

## Finish for release

- [ ] `rl`
  `continual_study::twelve_cycles_run_end_to_end_but_capability_does_not_accumulate_at_this_scale`
  fails its own tripwire on CPU (`--features qwen3`): ACC 0.280 against the
  last-task-only control 0.066 + 0.15. The P19 verdict it encodes is stale and
  must be re-derived from a fresh run.
- [ ] `rl` `mixture_anchor_regression` draws its seeds and fails about one
  draw in twelve on CPU (primary-only training raised the anchor's held-out
  loss: baseline 3.137, primary-only 2.857): its precondition does not hold
  for every seed; pin the seed or state the precondition per draw.

## Not started (outside this release)

- T035 P2 - feature - full-vocab distillation API
- T036 P2 - feature - top-K tail mass
- T037 P2 - feature - online DPO
- T038 P2 - feature - IPO/KTO/ORPO/SimPO
- T039 P2 - feature - DAPO and Dr.GRPO presets
- T040 P2 - feature - GSPO
- T041 P2 - feature - actor-critic PPO
- T042 P2 - feature - PRM/critic
- T043 P2 - feature - learned reward models
- T044 P2 - feature - leave-one-out baselines
- T045 P2 - feature - KL/entropy control
- T046 P2 - feature - RL replay with corrections
- T047 P2 - feature - continual-learning regularisers
- T048 P2 - feature - failure supervision
- T049 P2 - feature - objective capability registry
- T050 P2 - feature - exposure of GRPO/top-K distill to downstream callers
- T052 P2 - feature - quantized training gaps
- T053 P2 - feature - batched KV-cached GRPO rollouts
- T054 P2 - feature - multi-card served training
- T055 P2 - feature - training certification manifest
- T056 P2 - feature - independent FP64 oracle suite
- T057 P2 - feature - data/config fuzzing
- T058 P2 - feature - cross-backend determinism policy
- T059 P2 - feature - capability regression benchmarks
- T060 P2 - feature - architecture training certification matrix
