<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# generic training capabilities - roadmap

Scope: Generic LoRA/QLoRA/DPO/GRPO/distillation over capability traits.

## Status

A model that implements a few capability traits gets LoRA/QLoRA SFT, DPO, GRPO,
distillation and the conformance suite without per-model glue. What exists:
`model::training::TokenObjectives` (with the logit scale), the typed
`Unsupported` refusal, `model::adapter::sites::LoraSites`, `model::conformance`
(+ `rl::conformance`; C1-C9 including the chunked head, with a per-subject
tensor/direction budget), `model::score` (held-out scoring over any `Model`),
`model::finetune` (the `ChatTrainer` seam the generic full-parameter, LoRA and
preference fine-tuners run on), the SDK's `ARCHS` table and `score_tokens`.
qwen3, qwen35, qwen35moe and gpt2 are registered in the conformance suite
(`rl/tests/conformance.rs`); qwen3 registers the bf16, int8, NF4 and FP8
frozen-base tiers, qwen35 bf16, NF4 and FP8. DPO, GRPO and top-K distillation are
`ModelFit` visitors in `rl::fit`; `model::acceptance` runs one LoRA workflow over
qwen3, qwen35, qwen35moe and flux2 (`rl/tests/lora_acceptance.rs`); a trainer
declares its base formats (`ChatTrainer::LORA_BASES`). Status re-read against the source on 2026-10-20.
The tier, adapter and trainer work is part of the larger plan in
`quantized-training.md`, which this file feeds.

`brain::toy::write_toy_chat_checkpoint` writes a 2-layer, 32-wide `qwen3` checkpoint with a byte-level tokenizer and a bare
chat template (stops at `<|im_end|>`, 256-token context) that a LoRA run trains and samples on the CPU in seconds;
`sdk/tests/it/toy_training.rs` holds a held-out cipher task on it (a random model answers none, the adapter answers unseen prompts).
An orchestrator's learning-method smokes build on it. Not supported on it: `merge_adapter` (it needs a
Hugging Face directory), so on-policy methods continue an adapter instead of folding it.

## Finish for release

- [ ] `preserve_thinking` is declared and inert for Qwen3 models: honour it or
  stop declaring it.

## Not started (outside this release)

- Distillation from a teacher served elsewhere (step 10b of the plan, not
  built): the student would read the teacher's top-K from records rather than
  from a forward of its own base. Needed, in order: (1) the served `score`
  path returns, per generated position, the K largest `(id, logprob)` of the
  full untempered-then-tempered softmax (`model::readout::topk_rows_steps`
  over the scored rows in `llmserve::score`; qwen3 and the qwen35 scorer, the
  latter another lane's file); (2)
  `apiserve::sampling::refuse_unsupported_openai` lifts its `top_logprobs`
  refusal when `policy_trace` is set (K bounded, say 20) and the trace carries
  `generation_top_logprobs`; (3) the record contract takes
  `teacher_top_logprobs` (ids and values per supervised token) on an assistant
  message, kept in a prepared-split sidecar like `behavior_logprobs`; (4)
  `DistillTeacher::Recorded` builds `DistillExample`s from it (renormalised
  `TopK`). Tests: the trace's top-K equals the teacher-forced logits' at f32
  on the toy, and a distillation from recorded top-K equals one from the live
  teacher of the same base.
- Conformance tiers: register the tiers still missing as they land (an int8
  tier for qwen35 once its trainer accepts one: today it refuses I8 and Q4
  bases by name, and C8 now also holds the weighted loss). `Subject::tiers` is
  the hook; each tier carries its own gradient tolerance.
- `ChatFullFineTune` and `PreferenceFineTune` run through
  `model::finetune::ChatTrainer` (qwen3, qwen35). Not yet: qwen35moe's
  trainer; a Hugging Face exporter for qwen35 full fine-tunes (it writes
  brain-format weights); preference-pair scoring for qwen35 (it needs a
  reference-adapter scorer over `Model`); a dtype-aware optimizer state behind
  `model::finetune::OptimizerState` (lane Q5).
- `Improve::run` boxes its environment and verifier to dispatch through the
  table; if that proves a cost, make the table entry generic instead.
- Batch-invariant decode: a request is repeatable alone but still depends on
  co-batching (2.6e-3 on the 27B; exact decode costs 0.34x throughput).
- A frozen `brain-<sha>` binary finds no worker beside it unless the frozen
  layout is one directory per commit; supervision stays off otherwise.
- The on-card LoRA footprint test leaves 1.3-2.2 GiB unitemised against the
  estimate; qwen35 and Ripple estimates still use the old rate.
