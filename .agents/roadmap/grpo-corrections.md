<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# GRPO corrections - roadmap

Scope: Remaining corrections to the GRPO objective (`crates/rl`).

## Status

The objective in `crates/rl/src/objective/grpo.rs` now trains the distribution
that sampled, never steps on an empty batch and normalises per token (knowledge
290). What is left:

- [x] Batched, KV-cached rollouts through the serving path. `model::rollout::SchedulerRollout` submits a group to the
      generic scheduler over any paged engine (shared prompt prefill, batched decode, per-token log-probabilities, the
      stop token's log-probability and the policy version on each completion; gated against the dense model on a tiny
      `qwen3`), and `qwen3`'s `EngineRollout` builds on it and refits by publishing the trainer's LoRA factors to the
      engine's adapter bank as the next policy version (no engine rebuild, the previous version's cached prompts purged;
      a full fine-tune still rebuilds). It is the default sampler of the SDK's improve cycle for `qwen3`
      (`ImproveOptions::model_rollouts` selects the model's own O(T^2) forward, the oracle); other users of `Grpo`
      (`rl::continual`, the conformance suite) and architectures without a rollout engine still sample with the model.
      Real-weight cost: the section below. The trainer's behaviour log-probabilities are recomputed by the training
      forward either way, so only speed is at stake.
- [ ] An entropy term (or an entropy floor) next to the KL term; neither is in
      the loss, and the KL to the adapter-disabled reference is logged only.
- [ ] The documented 12-cycle study (`crates/rl/tests/continual_study.rs`) was
      recorded with the legacy objective; its numbers say nothing about the new
      one until it is rerun. A reduced A/B on tiny models is recorded in
      knowledge 292 when it exists.
- [ ] `Grpo` trains one row per forward (`b = 1`). Rows of one group could share
      a batch once `logits_all` is no longer the sampling bottleneck.

## Needs a GPU run or hardware

- The documented 12-cycle study (`crates/rl/tests/continual_study.rs`) was
  recorded with the legacy objective; its numbers say nothing about the new
  one until it is rerun. A reduced A/B on tiny models is recorded in knowledge
  292 when it exists.
- Self-distillation on a real 27B (bf16 base, rank-16 adapter): confirm
  teacher advantages are sane (mean near 0, few tokens at the bound), that the
  sequence cap rarely binds, and that held-out pass rates do not collapse.
- A real-weight check on Qwen3.8-27B-FP8 (the Qwen3-4B part of it ran, #446),
  which has not run: as a bf16 base with a rank-16 adapter, the records of a
  few rollout groups with and without images and with the sampler's
  log-probabilities. It should (1) confirm that the first step's ratios are 1
  within bf16 noise when no log-probabilities were recorded and that recorded
  ones from the serving engine give ratios near 1 at step 0 (the size of the
  serve/train log-probability gap is what decides whether `clip_eps` 0.2 is
  loose enough for them), (2) show the mean log-probability of positive- and
  negative-advantage actions moving apart over 20-40 steps on
  `score_tokens_qwen35`, and (3) record the peak device memory and the seconds
  of the start-of-run pass per 1000 tokens.

## Not started (outside this release)

- An entropy term (or an entropy floor) next to the KL term; neither is in the
  loss, and the KL to the adapter-disabled reference is logged only.
- `Grpo` trains one row per forward (`b = 1`). Rows of one group could share a
  batch once `logits_all` is no longer the sampling bottleneck.
- Full-distribution reverse KL for self-distillation (follow-up). Instead of
  `log q - log p` at the sampled token, take the teacher's top-K tokens at
  each position and minimise `sum_v p(v) (log p(v) - log q(v))` over the
  student's own top-K, reusing the `DistillTopK` weighted-CE trick with the
  direction reversed (the weight of token `v` is `p(v) (log q(v) - log p(v) +
  KL-baseline)`, so it still lands in `backward_weighted`). It needs the
  teacher's top-K log-probabilities stored per position (K ids and values) in
  the sidecar instead of one scalar.
- `brain qwen35 finetune` (the served action) reads no advantage sidecar; the
  SDK is the one entry point.
- The score file is run-local. Reusing it across rounds that continue the same
  adapter would need the base's and the adapter's identity in its name.
- Per-sequence normalisation (`LossAgg::SeqMean`, the default) needs a batch
  of one sequence; long agent calls weigh less per token than short ones under
  it (`TokenSum` is the alternative, see knowledge 290).
