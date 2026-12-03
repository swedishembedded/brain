<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# embeddings - roadmap

Scope: Text embedding, retrieval, RAG and contrastive fine-tuning through the SDK.

## Status

Long-context text embedding, retrieval, retrieval-augmented generation, and
contrastive fine-tuning over frozen embeddings, reachable through the public
`brain` SDK. Written in terms of "a caller" throughout - nothing here names a
downstream project.

## Finish for release

- [ ] Served `/v1/embeddings` vectors are not unit-norm. The LFM2 resident
  `embed` arm (`crates/catalog/src/resident_lfm.rs`) never reads the
  advertised `normalize` param, and the HTTP handler never sends it.
  `dimensions` then truncates without renormalising. A caller doing cosine
  search gets wrong scores.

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
- Qwen3-Embedding has no serving path. Its `embed` action exists only for the
  SDK and CLI (it emits both a `mean` vector and an `embeddings` blob). No
  resident adapter registers it, so `/v1/embeddings` cannot list it.
- A base model carries no fingerprint in `/v1/models`, and
  `system_fingerprint` is null. The fingerprint should cover the weights
  digest, tokenizer digest, pooling, normalisation, instruction convention and
  dimensions. Without it a caller cannot tell when it must rebuild a vector
  index.
- Decoding an `embed` outcome into a vector (pooled blob or `mean`) is done in
  the HTTP handler only. The SDK needs one typed output, so that no caller
  decodes it a second way.
