<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# training-27b

Scope: LoRA and QLoRA training of Qwen3.8-27B on one CUDA card at the longest sequence the card allows, made generic through capability traits, and its throughput.

## Status

LoRA on a frozen bf16 base and QLoRA on a frozen NF4 base train the real 27B
checkpoint on one GH200 through the CLI (8192-token rows on NF4), generic over
`TokenObjectives` and `LoraSites` (implemented by qwen35 and qwen35moe, both
conformance subjects). Throughput on the 8K workload: about 550-560 tokens/s on
the 4-bit base on an idle card (from about 20), and 630 tokens/s once each MLP
pass waits once (knowledge 312); the target of 1,000 tokens/s is not reached.
Qualification gates Q1-Q5 hold; Q6 (content) is partial. Deliberately not built:
full-parameter 27B training on one card, tensor or pipeline parallelism here,
Vulkan/wgpu 27B training, training the MTP head or the vision tower, a value
model.

## Needs a GPU run or hardware

- 1,000 tokens/s on the 8K workload and through the CLI on the real
  checkpoint, bf16 and NF4 (the arena and parameter ABI, native GDN segments,
  tensor-core flash forward and backward, CUDA graphs); the bf16 base at 8K;
  16,384-token rows on the real checkpoint.
- Q6 content gate with a served adapter and a retained control question;
  DPO and GRPO on the 27B (Q7, Q9, Q10), batched rollouts at 1,000 tokens/s
  with log-probabilities (Q8), endurance and resume (Q11).

## Not started (outside this release)

- Serving a trained adapter on the 27B resident engine (a LoRA bank or an
  on-device fold) with KV-cached decode.
- A tuned native CUDA flash kernel for head_dim 256; host offload of residuals
  for 64K and beyond; the embedding table and head in NF4.
- qwen3's int8 frozen-base input gradient moved into the shared
  `Ops::matmul_dx`; double quantisation of the NF4 scale plane.
