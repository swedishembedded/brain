<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# qwen3 - roadmap

Scope: Qwen3 dense decoder and its paged-KV serving engine (`crates/qwen3`).

## Status

Qwen3 dense decoder transformer (GQA, QK-norm, RoPE, SwiGLU) with a
concurrent paged-KV serving engine. Training, LoRA fine-tuning, INT8 weights,
INT8 KV cache, sharding, and continuous batching are built and verified
against the reference.

Measured serving on one Tesla P40 (2026-12-15, CUDA, plain `brain serve` defaults: the 8B held at int8,
`--max-batch` 64): Qwen3-8B decodes 27.8 tok/s on one stream, 144.6 tok/s across 8 and 179.0 tok/s across 16; a
two-tool call turn takes 1.1-1.3 s; a constrained (structured output) step costs 2.6 ms more than a free one. Figures,
conditions and the local-or-remote reading are in `model-capability-contract.md` (B-1).

## Not started (outside this release)

- Batch 1 at 32K is 60 % of the roof (int8, split pass alone): one wave of 512
  blocks of eight 16-key chunks a warp, with the merge a fixed 4 us a layer.
  Folding the merge into the last split block, and cutting the merge's split
  sum over four threads a channel, both measured slower (knowledge #472); the
  split pass itself is the gap.
- bf16 KV and an FP8 target in `perf run longctx` for this engine (the kernels
  are registered at FP8; bf16 is not an engine tier).
- Glue left per 8K-row prefill layer: `silu_mul_to_bf16` 0.25 ms,
  `add_rmsnorm_fwd_bf16` 2 x 0.09 ms, the attention output's `cast_f32_bf16`,
  `qknorm_rope_qk` 0.36 ms (a block per token was faster at prefill but
  starved decode, knowledge 479).
- A decode step spends ~0.8 ms of its ~13 ms (c=64) in glue launches of a few
  microseconds each (two norms, the QK norm, the append, the attention-output
  cast and the SwiGLU per layer): the residual add into the down and o
  products' epilogue, or the cast into the attention merge, are the next
  launches to remove.
- Prefill chunks still upload a per-row copy of the block table (17 MB at 8K
  rows); the attention kernels could take one table per sequence and a
  row-to-sequence map.
- `brain serve` reads a Qwen3 prompt in rounds of at most 512 rows
  (`QwenServeConfig::max_prefill_cap`, which bounds the never-fused attention
  slab), where the perf target reads it in one round of the whole prompt; on a
  GPU the slab is fused away, so the served round could take the tensor-core
  round (`model::serve:: prefill_round_rows_for`) with its activation charge
  (`qwen3::serve::activation_bytes`) in the plan.
- One planner for every LLM family: Qwen3 (`resident_llm`), Qwen3.8 dense
  (`resident_qwen35::plan_served`) and the MoE (`resident_qwen35moe::plan`)
  each choose batch, context and pool with their own code over their own
  demand lists; they share the search (`model::memplan::largest_fitting`) and
  the ranked defaults, not the order of choices or the refusal text. Wanted:
  one generic plan over a family's demand function.
- Faster KV swap-out: the gather side runs at about half the measured host-bus
  rate (see above), dispatch-bound rather than bandwidth-bound
- An FP8 / E4M3 weight path (INT8 is the only quantized weight format today)
- Mixture-of-Experts serving - only dense configurations are supported end to
  end
- Serving a GGUF at its own quantization. The serving engine
  (`serve::Engine::from_map_with_gpu`) builds every linear from a whole-model
  f32 host map and its GEMM dispatch (`Engine::linear`) has F32 and I8 arms
  only, so a Q4_K/Q5_K/Q6_K file is expanded and, on the int8 tier,
  requantized; a Q8_0 file round-trips through f32 to the same int8 grid. The
  device side exists (`model::ops::Weight::KQuant`,
  `matmul_kq_dyn`/`matmul_kq_gemv`, `gguf::try_kq_rect`'s lossless host
  relayout) but no decoder builds it. Needed: stream each linear from the
  source (`model::int8::quantize_from`'s Q8_0 byte repack, `try_kq_rect` for
  K-quants), a KQuant arm in `Engine::linear` with the activation group-sum
  prepass, and a per-tensor tier instead of one engine-wide `weights_int8`.
- A hard reasoning budget: Anthropic's `thinking.budget_tokens` is validated
  and treated as the target Anthropic defines it as, with `max_tokens` the
  only bound. Enforcing it would mean closing the think block (forcing the
  `</think>` tokens) once the reasoning reaches the budget, a decode-side
  token-forcing step the engine does not have.
