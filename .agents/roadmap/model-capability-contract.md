<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# model-capability-contract - roadmap

Scope: What a caller (an orchestrator, an examination service, an agent runtime) can read about a served model and rely on: the versioned model card, per-request resource figures, structured output and forced tool calls, certification references. Spec requirement IDs are the stable cross-repository identifiers.

## Status

- **Versioned card (BRAIN-001, BRAIN-009, INT-001, INT-005).** OpenAI and OpenRouter cards carry `card`
  (`brain.model_card` v1): `capabilities{text_generation, structured_output, tool_calls, embeddings,
  document_understanding}`, `constraints{max_context_tokens, embedding_dim, max_input_tokens, backends, devices}`,
  `certification{status, capabilities, evaluation_ref}`, `revision`, `digest`, plus `system_fingerprint` (also on chat
  replies). Derived from the manifest, the certification tables and `ResidentModel::weights_identity`; nothing per
  model. Text, embedding and OCR residents hash their weights in the background
  (`llmserve::adapter_release::WeightsDigest`, cached across restarts), so their cards carry `digest` and a
  fingerprint once hashed; embedders state `embedding_dim` and `max_input_tokens` from the checkpoint config. A frozen
  literal card in `crates/apiserve/tests/it/api.rs`
  (`an_old_consumer_reads_every_field_it_read_before_the_card_was_versioned`) holds the unversioned fields. `brain pull`
  fetches every file at one commit and records it (`brain.revision`).
- **Per-capability certification and `evaluation_ref` (BRAIN-007, BRAIN-009, BRAIN-011).** The capability matrix
  declaration (`scripts/gates/training-capabilities.tsv`) has `structured_output`, `tool_calls`, `embeddings` and
  `document_understanding` cells per served architecture; the generator renders them and compiles
  `brain_arch::support::CAPABILITIES`. `certification.capabilities` gives each declared capability `production` only
  on a production architecture with that capability's cell (text generation needs the former only). Certified: qwen35
  structured output; qwen3, inkling2, ricursive tool calls; qwen3, lfm2 embeddings; deepseek2ocr document
  understanding. A version 2 adapter release manifest carries `evaluation {ref, digest}` (validated on read and before
  publishing; v1 manifests read as before, an older server refuses v2); it is echoed as `adapter.evaluation`,
  `certification.evaluation_ref` and the reply's `brain.adapter`. The rollback procedure for a release is in
  `docs/guides/serving/serving.md`.
- **OCR (BRAIN-007).** The shared OCR front end's tests (a request cancelled before admission loads nothing; a page
  cancelled while it waits for the encoder is never encoded) fill the cancel cell of both OCR architectures, so
  DeepSeek-OCR is `production`; DeepSeek-OCR-2 stays `preview` (no serving test of its paged engine). DeepSeek-OCR is
  the one certified by these code facts, not by a measured comparison. The grounding-mode output (`<|ref|>`/`<|det|>`
  spans, boxes on the 0-999 scale of the page as sent, text verbatim) is a documented contract
  (`docs/reference/models/deepseek2ocr.md`).
- **Batched ragged embeddings (BRAIN-005).** The Qwen3-Embedding resident (`catalog::resident_qwen_embed`) keys each
  `embed` request by its token count rounded up to a power of two (32 to 1024, capped by the checkpoint's context) and
  runs a key's requests as forwards of up to `--max-batch` rows (default 8) through `qwen3::embed::BatchEmbedder`, each
  right-padded; the decoder is causal, so the last-token state is exact. Longer inputs, and requests that do not
  validate, take the one-at-a-time decode path. Spec: `crates/catalog/tests/it/embed_batched.rs` (tiny random Qwen3
  on the CPU: five ragged requests over three forwards of two rows equal each request run alone bit for bit, and the
  decode path within 1e-4; a host path is refused on both paths). The qwen3 `embeddings` certification cell was
  already `production`; throughput on a P40 is part of the blocked B-1 measurement.
- **Token counts.** `count_tokens` (llmserve) answers the `prompt_tokens` a `generate` request renders and encodes,
  with no decode; every scheduler-backed chat resident and the mock declare it, and `POST /v1/messages/count_tokens`
  answers it (a chat model without it is a 400, never an estimate).
- **Per-request resources (BRAIN-008).** The scheduler times each request and splits each iteration's time evenly
  among the sequences it carried; replies carry `brain.resources{queue_ms, prefill_ms, decode_ms, compute_ms}`.
  `/v1/embeddings` usage is the model's measured count only (no estimate).
- **Structured output (BRAIN-003) and exact forced tool calls (BRAIN-004).** `data::json_constraint` compiles a
  `response_format` (bounded JSON Schema subset) or a framed call to a byte-level matcher; the shared scheduler masks
  each constrained sequence's row on the host (`Scheduler::submit_constrained`). Declared by the residents that serve
  through `llmserve`'s scheduler loop on decoders that read rows back (Qwen3, Qwen3.8 fp32 and released GGUF,
  Qwen3.5/3.6 MoE, Qwen4, Ouro, Huginn, EdgeRock, Ripple, Inkling 2), so `structured_output` is true for them only.
  A typed-message reply (Inkling 2) is held to one text message holding the answer, a forced call to one tool-call
  message. Spec tests on a tiny random Qwen3.8 on the CPU (`crates/catalog/tests/it/structured_output.rs`);
  `samples/python/api/structured-output` ran end to end on the real Qwen3-0.6B on the CPU (schema-valid answer at
  temperature 0.7, forced `get_weather` call); `tests/e2e/api_conformance.bats` asserts the mock's 400 over a socket.

## Measured

- **Host-side answer mask, Qwen3 vocabulary (151 669 tokens).** `crates/data/tests/it/json_constraint_cost.rs`
  (`--ignored --nocapture`, release profile, Xeon E5-2690 v3, 48 threads shared with other jobs, answers drawn
  uniformly among allowed tokens). Walking the whole trie at every step (2026-12-15, load average 95-122): a free
  string field 69.0 ms median (p90 84.9 ms, max 101.6 ms); an invoice schema 0.18 ms median, p90 67.2 ms (its string
  steps). With the vocabulary classified once per string state (`StringClass`: tokens that stay inside, sorted by
  the room below `maxLength` they need; tokens that close the string, as a trie over their bytes after the quote,
  walked from the matcher with the string closed), same benchmark, same day, load average 127-141: free string
  0.54 ms median (p90 0.55 ms; max 20.4 ms is a state's first use, which builds its class), invoice 0.21 ms median
  (p90 0.55 ms, max 3.6 ms). Exactness: the class lookup equals the whole-trie walk at every step of random walks on
  a synthetic vocabulary of quote, escape and split-UTF-8 pieces, and on the real Qwen3 vocabulary
  (`json_constraint::tests::the_string_interior_mask_equals_a_walk_*`). At about half a millisecond the host mask no
  longer dominates a P40 decode step of tens of milliseconds, so the device-side mask is not built; it is reopened
  only if the per-step full-row readback of a constrained row, still unmeasured on the P40 decoders (needs a GPU),
  turns out to dominate.

## Needs a GPU run or hardware

- B-1 measurement, BLOCKED-OPERATOR: both P40s were in use whenever checked on 2026-12-14/15 (gpu0 13.4 GB at 100 %,
  gpu1 21.5 GB held), and the brief allows a job only on an idle card. In the store: Qwen/Qwen3-8B,
  Qwen/Qwen3-Embedding-0.6B, ggml-org/DeepSeek-OCR-GGUF; not in the store (needs `brain pull` by the operator):
  LFM2.5-350M, deepseek-ai/DeepSeek-OCR-2. With a card idle, from a release build:
  `brain serve --device gpu0 --openai 18791 --api-keys-out K --ready-file R`, then the bounded client (chat:
  128 tokens per stream at 1, 8 and 16 streams after a warm-up, a forced and an auto tool-call turn three times each;
  embeddings: 64 Swedish passages at batch 1, 16, 64; OCR: one page then four at once, 512 tokens), each under
  `timeout 300`, and kill only that server's PID. Output: a local-vs-remote decision per function, recorded here and
  in the model ledgers. Recall and field accuracy need the sets the knowledge and examination owners supply.

## Open

- Properties of a constrained object are written in name order: a parsed schema keeps no other (the workspace's
  `serde_json` sorts keys). Writing them in the request's order needs the schema read as raw text.
- Reranking (BRAIN-006): built only if the embedder measurement misses the examination threshold and a remote
  reranker is not cheaper.
- A forced tool call on a chat format that writes neither `<tool_call>` JSON nor typed messages (Qwen3.8 XML, DSML) is
  still checked only after generation.
- Structured output is certified on qwen35 only; another scheduler engine earns the cell with a constrained run on its
  own decoder. DeepSeek-OCR-2 needs a serving test to reach `production`.
- An image model reports no `revision`/`digest`. The Anthropic stream's `message_start` `input_tokens` is still the
  characters/4 heuristic (the closing `message_delta` carries the real count).
- LFM2.5 still batches equal-length inputs only: it is bidirectional, so ragged batches need pad key masks and zeroed
  pad states in its conv layers first (not built: Qwen3-Embedding is the embedder the code facts pick).
