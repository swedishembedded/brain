<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Qwen4-35B-A3B (not yet runnable)

Qwen4-35B-A3B: a 35B-parameter mixture-of-experts decoder (about 3B active per
token) mixing Gated DeltaNet layers with Qwen Sparse Attention layers, four
gated residual streams, per-layer N-gram embeddings, 256 routed experts plus a
gated shared expert, a multi-token-prediction block and a vision tower.
Upstream: `Qwen/Qwen4-35B-A3B` (Apache-2.0).

brain recognizes the architecture (HF classes `Qwen4MoeForConditionalGeneration`
and `Qwen4MoeForCausalLM`, `model_type` `qwen4_moe`, GGUF `qwen4exp`) and reads a
release's `config.json`, refusing values that contradict each other. Transformers'
`qwen4_exp` and dense `qwen4` types are different models and are not recognized.
It does not run the model yet: there is no forward pass, no CLI verb and no
serving path, and `brain pull` does not prepare a release for serving.

Package: `brain-qwen4exp`.
