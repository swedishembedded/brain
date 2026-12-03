<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# modelopt - model optimization

Scope: Measured, budget-constrained model compression (mixed precision, KV precision, QAT/QAD, pruning, distillation, draft training) in `crates/modelopt`.

## Status

Goal: given a model, a representative workload, a target device and a quality
budget, brain finds and produces the best validated deployment variant, with
no per-architecture optimization code. Every choice is measured, every result
is checked end to end against the original, and every artifact can be
reproduced from its manifest.

## Needs a GPU run or hardware

- CUDA: not run (no NVRTC or kernel store where these were tested).
- Acceptance: a per-layer map beats uniform int8 KV at equal bytes on a
  long-context held-out set.
- Measure the recovered plan on the serving engine with the adapter as an
  overlay (the engine scoring path folds an adapter into the weights before
  quantizing, which is not how a quantized base serves one).
- Acceptance on a real checkpoint: recovery lowers the plan's held-out loss,
  and the adapter serves beside the policy.
- Real-weight control for the ranking (importance against random channels at
  the same width; the tiny-model test holds it), and longer recovery: 40 top-K
  distillation steps take about 20 minutes on a P40.

## Not started (outside this release)

- Bounded host memory: `sensitivity` holds one f32 per site element; a model
  whose linears do not fit host RAM in fp32 needs it per layer.
- Time a product on the serving engine's own kernel selection (the engine's
  tuned int8 GEMV, fused groups) rather than the ops façade's.
- Add the first-order term (`sum_j g_j (Q(w_j) - w_j)`, the mean gradient over
  calibration batches) to the estimate, and accept it only if it orders plans
  better on such off-distribution data.
- Families without a chat trainer (vision, diffusion, speech) have no front
  end: the library search runs on any `Model` given batches, but
  `ModelOptimizer`/`ModelPruner` read chat datasets.
- Other paged engines (deepseek2, huginn, ouro) score through the default
  `hidden_at` once their families declare a trainer and an engine hook.
- EdgeRock (a qwen35 config variant) needs its sliding window and anchor
  memory in qwen35's layer-streamed trainer and f32 serving engine, which
  refuse it today, before it can take a study row like llama and qwen2.
- Per-layer KV tier in `ServePolicy`, refused per model where unsupported.
- Sensitivity per layer and side, the same knapsack over KV bytes per token.
- Full QAT: fake-quantized forward with a straight-through backward through
  the generic trainer, updating the base weights themselves.
- Attention heads and whole layers (a qwen3 config has one head count and
  depth for every layer: both need a per-layer config to prune unevenly).
- Recovery by full fine-tune distillation, not only an adapter.
- Train a draft model or head against `model::serve::speculate`'s drafter
  seam; score by measured acceptance rate and end-to-end speedup.
- Across devices, each variant content-addressed with its source digest,
  manifest and validation results.
