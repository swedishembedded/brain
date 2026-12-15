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
  right-padded; the decoder is causal, so the last-token state is exact. A forward computes only the rows its requests
  fill (`Qwen::enable_batch_trimming` on the forward-only external-head build; spec
  `qwen3/tests/it/external_head.rs`, trimmed hidden states equal the whole block's bit for bit), so a request that
  runs alone costs one row, not eight. Longer inputs, and requests that do not
  validate, take the one-at-a-time decode path. Spec: `crates/catalog/tests/it/embed_batched.rs` (tiny random Qwen3
  on the CPU: five ragged requests over three forwards of two rows equal each request run alone bit for bit, and the
  decode path within 1e-4; a host path is refused on both paths). The qwen3 `embeddings` certification cell was
  already `production`; throughput on a P40 is measured below (B-1).
- **Token counts.** `count_tokens` (llmserve) answers the `prompt_tokens` a `generate` request renders and encodes,
  with no decode; every scheduler-backed chat resident and the mock declare it, and `POST /v1/messages/count_tokens`
  answers it (a chat model without it is a 400, never an estimate).
- **Per-request resources (BRAIN-008).** The scheduler times each request and splits each iteration's time evenly
  among the sequences it carried; replies carry `brain.resources{queue_ms, prefill_ms, decode_ms, compute_ms}`.
  `/v1/embeddings` usage is the model's measured count only (no estimate).
- **Structured output (BRAIN-003) and exact forced tool calls (BRAIN-004).** `data::json_constraint` compiles a
  `response_format` (bounded JSON Schema subset) or a framed call to a byte-level matcher; the shared scheduler masks
  each constrained sequence's row on the host (`Scheduler::submit_constrained`). A bare `json_object`/`json_schema`
  answer opens with its value's first byte (no leading whitespace, nothing after the value), and whitespace between
  tokens is a run of at most `MAX_WS_RUN` (8) bytes per gap; an answer after a think block or a marker may still put
  such a run before its value (`json_constraint::tests::whitespace_and_numbers_are_bounded`, and the mask test). Declared by the residents that serve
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
  only if the per-step full-row readback of a constrained row turns out to dominate (measured in B-1 below: about
  2 ms, 7 % of a step, so it does not).
- **B-1 on one Tesla P40 (BRAIN-003/004/005/007, 2026-12-15).** Release build of a6ab0911e,
  `brain --device gpu0 --backend cuda serve --openai 18791` with plain defaults (Qwen3-8B safetensors held at int8,
  `--max-batch` 64); the other card was held by another workload and not used; host load average 90-140 on 48
  shared threads. The figures below are what `brain perf served` reports (`docs/guides/hardware/benchmarking.md`),
  one workload at a time against the running server; to repeat them, with `S="--url http://127.0.0.1:18791 --model
  <id> --api-key-file <keys.json>"` and each command under `timeout 300`:
  `brain perf served chat $S --model Qwen/Qwen3-8B --streams 1,8,16 --tokens 128`,
  `brain perf served toolcall $S --model Qwen/Qwen3-8B --turns 6`,
  `brain perf served structured $S --model Qwen/Qwen3-8B --runs 3`,
  `brain perf served embed $S --model Qwen/Qwen3-Embedding-0.6B --batch 16,64 --concurrent 64`,
  `brain perf served ocr $S --model deepseek-ai/DeepSeek-OCR --page <invoice page image> --concurrency 1,4 --tokens 512`.
  Each prints its conditions (model, the devices the card names, concurrency, input sizes, UTC times) with the result.
  The figures here were taken with an earlier client that was not kept; its prompts differ from the ones `perf served`
  sends (the tool-call prompt is shorter than 245 tokens, the OCR page was generated), so a re-run is the reproducible
  baseline and these stay as the first reading:
  - Qwen/Qwen3-8B chat, 128 tokens per stream (`ignore_eos`) after a warm-up: 1 stream 27.8 tok/s (35.4 ms per
    token, prefill 69 ms), 8 streams 144.6 tok/s together (18.1 each), 16 streams 179.0 tok/s (11.2 each).
  - Tool-call turn, a 245-token prompt with two tools (240 cached): `auto` 1.27 s median (31 tokens), forced
    `get_weather` 1.12 s median (27 tokens); 6 of 6 turns called `get_weather {"city": "Göteborg", "unit": "c"}`.
  - Structured output, an invoice schema at temperature 0.7: unconstrained 35.8 ms per token, constrained 38.4 ms
    per token (median of three runs, `brain.resources.decode_ms` over completion tokens). A constrained row costs
    2.6 ms more per step, of which the host mask is 0.2-0.5 ms (above), so the full-row readback is about 2 ms, 7 %
    of a step: the device-side mask stays unbuilt. Every constrained answer parsed; one opened with six whitespace
    tokens before `{`, which the matcher no longer allows (below).
  - Qwen/Qwen3-Embedding-0.6B, 64 Swedish passages (3398 tokens), warm: one passage per request in sequence 4.2
    passages/s (about 240 ms a request); 16 per request 28.3/s; 64 in one request 27.3/s; 64 single-passage
    requests at once 31.8/s (about 1700 tokens/s). The first request of a length key builds that key's batch
    instance (10.0 s for t64, 1.5-1.7 s for the others).
  - deepseek-ai/DeepSeek-OCR (the GGUF pair) on a generated Swedish invoice page, 512 tokens: the replica budgets
    33 GiB (`deepseek2ocr::caps`), so on one card (21.8 GiB usable) the decoder is placed on the CPU backend. One
    page: 108 s of compute (prefill 19.2 s, 205 tokens in 89.1 s, 435 ms a token) after a 49.8 s build, 0.006
    pages/s; four pages at once did not finish inside the 300 s bound. The text came back verbatim, the table as
    Markdown.
- **Local or remote per function, from these figures** (accuracy needs the examination owner's sets):
  - Agent tool-call turns and structured extraction steps: local Qwen3-8B for short turns (1.1-1.3 s a call) and
    batched work (145-180 tok/s at 8-16 streams); remote for long single-stream generation (28 tok/s) and wherever
    the examination finds the 8B's accuracy short.
  - Embeddings: local Qwen3-Embedding-0.6B for small knowledge bases (about 30 passages/s batched: 10 000 passages
    in about 6 minutes), callers batching their requests; remote for bulk ingestion until the batched path is
    faster.
  - OCR / document understanding: remote. One P40 decodes DeepSeek-OCR on the CPU (two minutes a page); the
    two-card placement (decoder on the second card) is unmeasured.

## Needs a GPU run or hardware

- B-1 remainder, BLOCKED-OPERATOR (needs both P40s free, or the store changed): DeepSeek-OCR with its decoder on the
  second card (`brain --device gpu0,gpu1 --backend cuda serve`, then the one-page and four-page runs above);
  Qwen3.8-27B Q4_K_M tool-call latency; LFM2.5-350M and DeepSeek-OCR-2 (not in the store: `brain pull` by the
  operator); retrieval recall and field accuracy on the sets the knowledge and examination owners supply.
- Single-request embedding (2026-12-15, load average about 100 on 48 shared threads). Profiled on the CPU first
  (`qwen3/tests/it/embed_cost.rs`, real Qwen3-Embedding-0.6B, 53-token passages in rows of 64): tokenizing and
  validating a request on the dispatcher is 0.1-0.2 ms, and one request cost as much as eight (3.0 s against 2.5 s)
  because the batched build computed all eight rows whatever it held. With the forward trimmed to the rows used: one
  input 0.56 s against 2.9 s for eight on the CPU; on one idle Tesla P40 (`--device gpu0 --backend cuda`, same test)
  one input 52 ms (19.1/s at the forward) against 193 ms for a full forward of eight (41.5/s), the cost every single
  request paid before. The served rate (4.2/s one at a time in B-1, about 240 ms a request, so about 45 ms outside the
  forward) is not re-measured: it needs a release `brain serve` run measured with `brain perf served embed`. Still open: a 64-row forward of
  a 0.6B fp32 model at 52 ms is about five times its weight-read time; profile it (`nsys`) and the per-request
  serving overhead before a remote embedder is chosen for bulk ingestion. Not re-measured yet: at the next attempt
  (release build of c8227389f) both cards were held by other workloads (gpu0 21.6 GiB at 100 %, gpu1 at 98 %), so
  no server was left running and no profile taken. To run when gpu0 is idle: `brain --device gpu0 --backend cuda
  serve --openai PORT --api-keys-out KEYS`, then `brain perf served embed --url http://127.0.0.1:PORT --model
  Qwen/Qwen3-Embedding-0.6B --api-key-file KEYS --batch 16,64` (64 single-passage requests in sequence after a warm-up
  pass that builds each length key, then 16 and 64 per request and 64 at once, each request bounded by `--timeout`);
  and `nsys profile` of
  `make test/one P=brain-qwen3 T=it ARGS="embed_cost --ignored --device gpu0 --backend cuda"` for the forward. The
  local-vs-remote decision for embeddings stands as written above until then.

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
