<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# embeddings - roadmap

Scope: Text embedding, retrieval, RAG and contrastive fine-tuning through the SDK.

## Status

Long-context text embedding, retrieval, retrieval-augmented generation, and
contrastive fine-tuning over frozen embeddings, reachable through the public
`brain` SDK. Written in terms of "a caller" throughout - nothing here names a
downstream project.

Measured on one Tesla P40 (2026-12-15, CUDA): Qwen3-Embedding-0.6B embeds about 30 Swedish passages/s batched
(64 passages, 3398 tokens; 16 or 64 per request, or 64 concurrent requests) and 4.2/s one request at a time (about
240 ms a request). A lone request now computes one row of the batched build instead of eight (52 ms against 193 ms
at the forward on a P40). Conditions and the profiling item are in `model-capability-contract.md` (B-1).

## Needs a GPU run or hardware

- LFM2 at 32768 tokens is unvalidated extrapolation to 4x its native
  8192-token training extent - real quality there needs continued pretraining,
  not just the RoPE math being correct (which is tested).

## Not started (outside this release)

- `EncoderFineTuner` batches only same-length-after-truncation text (a fixed
  `seq_len` fixed at construction) - no ragged/mixed-length training batch,
  the same underlying limitation `.agents/roadmap/lfm2.md` already tracks for
  inference. A real corpus of naturally varying-length passages needs either
  length-bucketed batches or a real padding+mask scheme, neither built.
- The Qwen3-Embedding-0.6B int8 paged KV cache: fp32 is roughly 7.5 GiB at
  32768 tokens for a 0.6B model; the existing int8 paged-KV serving path
  (`crates/qwen3/src/serve.rs`) was not wired into the `embed` action, which
  stays fp32 and decode-only (no paged batching).
- An embedder's card names its weights (`revision`, `digest`, `system_fingerprint` from the weights digest) and
  `embedding_dim`/`max_input_tokens`, but its fingerprint does not yet cover the tokenizer digest, pooling,
  normalisation and instruction convention, so a change to those alone does not tell a caller to rebuild a vector
  index (BRAIN-005, BRAIN-009).
- Decoding an `embed` outcome into a vector (pooled blob or `mean`) is done in
  the HTTP handler only. The SDK needs one typed output, so that no caller
  decodes it a second way.
