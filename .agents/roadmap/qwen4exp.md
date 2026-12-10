<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# qwen4exp - roadmap

Scope: Qwen4-35B-A3B (`qwen4_moe`) hybrid MoE decoder (`crates/qwen4exp`), GGUF
`general.architecture` `qwen4exp`.

## Status

Not started in code. Reference facts established from the official checkpoint:

- 40 layers: 30 Gated DeltaNet and 10 Qwen Sparse Attention (QSA) layers in a
  3:1 pattern; 256 routed experts (top-8) plus one gated shared expert on every
  layer; hidden size 2048; vocabulary 248320 (the Qwen3.5 BPE vocabulary).
- Four gated residual streams (low-rank 256) around every attention and FFN
  sublayer, plus a final stream mixer.
- Per-layer N-gram embedding (PLE) on one layer (config `ple_layer_ids: [2]`,
  one-indexed): a 10M-row, 3-gram, 8-head table stored as 128 checkpoint shards.
- One hybrid multi-token-prediction layer; a 27-layer ViT for image and video.
- The official GGUF files report `general.architecture = qwen4exp`.
- The tokenizer reuses the Qwen3.5 vocabulary; the chat protocol (reasoning
  effort `off|low|high|xhigh`, preserved thinking, control tokens distinct at
  id level) is new.

## Needs a GPU run or hardware

- Full-checkpoint validation (BF16 about 114 GB, FP8 about 60 GB) runs only on
  request; layer-by-layer parity uses a reduced real-weight slice.
- NPU execution: export is implemented to the same depth as the other MoE
  families; a device run is outstanding.

## Not started

- Registry row, configuration, tensor manifest, safetensors (BF16, FP8) and
  GGUF import.
- Chat encoding and reply parsing.
- Forward pass on CPU, then CUDA/Vulkan: gated residual streams, GDN, PLE, QSA
  indexer and block-sparse attention, MoE with shared expert, MTP, vision.
- Serving state (recurrent state, compressed indexer cache, sparse KV), host-
  and mmap-resident PLE, residency and cost-aware scheduling, speculative decode.
- LoRA and full fine-tuning with single- and batch-overfit validation; model
  editing seams over the four residual streams.
- Dense Qwen4 variant (config-driven, same crate) once weights are published.
- Optimization pass, after correctness is established.
