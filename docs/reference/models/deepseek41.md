<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# DeepSeek V4.1 Flash (not yet runnable)

DeepSeek V4.1 Flash: a 763B-parameter mixture-of-experts decoder (about 16B
active per token) with four hyper-connected residual streams, low-rank
attention over a sliding window plus a compressed, sparsely indexed history,
Engram n-gram lookup tables, fp4 routed experts with an fp8 shared expert, a
three-stage DSpark draft head, and a vision tower. Upstream:
`deepseek-ai/DeepSeek-V4.1-Flash` and `deepseek-ai/DeepSeek-V4.1-Flash-1017`
(MIT).

brain recognizes the architecture (HF class `DeepseekV41ForCausalLM`,
`model_type` `deepseek_v41`): it reads a release's `config.json`, refusing
unknown keys and inconsistent values, and checks a release's tensor index and
shard headers against the full list of tensors that configuration implies.
It does not run the model yet: there is no forward pass, no CLI verb and no
serving path, and `brain pull` does not prepare a release for serving.

Package: `brain-deepseek41`.
