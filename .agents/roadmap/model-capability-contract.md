<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# model-capability-contract - roadmap

Scope: What a caller (an orchestrator, an examination service, an agent runtime) can read about a served model and rely on: the versioned model card, per-request resource figures, structured output and forced tool calls, certification references. Spec requirement IDs are the stable cross-repository identifiers.

## Status

- **Versioned card (BRAIN-001, BRAIN-009, INT-001, INT-005).** OpenAI and OpenRouter cards carry `card`
  (`brain.model_card` v1): `capabilities{text_generation, structured_output, tool_calls, embeddings,
  document_understanding}`, `constraints{max_context_tokens, backends, devices}`, `certification{status,
  evaluation_ref}`, `revision`, `digest`, plus `system_fingerprint` (also on chat replies). Derived from the manifest,
  the certification table and `ResidentModel::weights_identity`; nothing per model. A frozen literal card in
  `crates/apiserve/tests/it/api.rs` (`an_old_consumer_reads_every_field_it_read_before_the_card_was_versioned`)
  holds the unversioned fields. `brain pull` fetches every file at one commit and records it (`brain.revision`).
- **Per-request resources (BRAIN-008).** The scheduler times each request and splits each iteration's time evenly
  among the sequences it carried; replies carry `brain.resources{queue_ms, prefill_ms, decode_ms, compute_ms}`.
  `/v1/embeddings` usage is the model's measured count only (no estimate).
- **Structured output (BRAIN-003) and exact forced tool calls (BRAIN-004).** `data::json_constraint` compiles a
  `response_format` (bounded JSON Schema subset) or a framed `<tool_call>` to a byte-level matcher; the shared
  scheduler masks each constrained sequence's row on the host (`Scheduler::submit_constrained`). Declared by the
  residents that serve through `llmserve`'s scheduler loop (Qwen3, Qwen3.8, Qwen3.5/3.6 MoE, Qwen4, Ouro, Huginn,
  EdgeRock, Ripple), so `structured_output` is true for them only. Spec tests on a tiny random Qwen3.8 on the CPU
  (`crates/catalog/tests/it/structured_output.rs`): every answer at temperature 1 ends and validates, a forced call
  names its function with schema-valid arguments, unconstrained neighbours answer as alone, hostile formats are
  refused before decoding.

## Needs a GPU run or hardware

- Measurement of the served candidates on the owner's GPUs, one bounded job each, recorded in their ledgers: the
  agent LLMs (Qwen3 8B class, Qwen3.8-27B Q4_K_M: tool-call turn latency, tokens/s at 1/8/16 streams, context that
  fits), the embedders (LFM2.5-350M vs Qwen3-Embedding-0.6B: passages/s, recall on a set the knowledge owner
  supplies), the OCR models (DeepSeek-OCR vs OCR-2: pages/s, field accuracy on a sample the examination owner
  supplies). Output: a local-vs-remote decision per function. Needs GPU time agreed with the owner.
- Cost of the host-side mask on a real vocabulary (150k-250k tokens) and of the full-row readback per constrained
  step on the P40 decoders: unmeasured. A string-content step walks most of the trie; if it dominates the step,
  phase 2 is a mask on the device so constrained rows keep the decode window.

## Open

- Properties of a constrained object are written in name order: a parsed schema keeps no other (the workspace's
  `serde_json` sorts keys). Writing them in the request's order needs the schema read as raw text.
- `revision` and `digest` are filled for the residents whose base an adapter registry hashes (the text-generation
  residents); an embedder, an OCR model and an image model report neither, so their `system_fingerprint` is null
  (see `embeddings.md` for the embedder fingerprint).
- `certification.evaluation_ref` is always null: per-capability certification cells and an optional
  reference+digest in the adapter release manifest (BRAIN-011) are not built.
- `document_understanding` is the manifest's `document-understanding` task tag, set on the OCR models; certifying one
  OCR architecture to `production` and documenting the grounding-box output as a contract (BRAIN-007) are open.
- Reranking (BRAIN-006): built only if the embedder measurement misses the examination threshold and a remote
  reranker is not cheaper.
- `POST /v1/messages/count_tokens` still answers a characters/4 estimate, not the model's tokenizer count.
- A forced tool call on a chat format that does not write `<tool_call>` JSON (Qwen3.8 XML, typed messages) is still
  checked only after generation.
- Inkling 2 does not declare `response_format`: its serving path was not confirmed to run through the scheduler loop
  that applies the mask.
- No sample exercises `response_format` yet, and `tests/e2e/api_conformance.bats` does not assert its refusal by the
  mock model over a socket.
