<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# cancellation - roadmap

Scope: Cooperative cancellation of every served action (`CancelToken`, `ActionSpec::cancellable`).

## Status

Goal: EVERY served action stops when its caller's `CancelToken` fires, the
manifest says so (`ActionSpec::cancellable`), and a behavioural gate proves
it. The token is cooperative (`crates/capability/src/lib.rs`, `CancelToken`):
an action checks it on entry and between bounded units of work and returns
`Err("cancelled")`, or, once it has streamed text, completes with the partial
text and `finish_reason: "cancelled"` (`.agents/rules/serving-contract.md`).

## One terminal rule

`qwen3::chat::SeqState::finish` answers `Err("cancelled")` for a sequence
cancelled before it streamed any text (also during prefill), and `Ok` with
the partial text and `finish_reason: "cancelled"` after. It used to answer
`Ok` with an empty reply, which the harness's `admission` rejects and which
an HTTP caller read as a 200. Every chat model, `llmserve` (which also
refuses a fired token at admission), the SDK's `TextGenerationPipeline` and
`ChatPipeline` (now `Error::Cancelled` before the first token) and the omni
Thinker share it; HTTP answers 503 for a draining server and D-Bus the error
frame, as they already did for every other action.

## Finish for release

- [ ] minicpmv `export_peft`'s stop is proved only with the real checkpoint
  (`peft_export.rs`); a tiny MiniCPM-V fixture would prove it everywhere.
- [ ] s3dit's `text2image` mid-run proof (the resident pipeline path), not
  covered by the edit-action test.

## Needs a GPU run or hardware

- The real-weight cancellation proofs of llava caption and cosyvoice's flow
  loop (`brain pull FunAudioLLM/CosyVoice2-0.5B` fetches the cosyvoice files).

## Not started (outside this release)

- A weight-free behavioural admission test for resident providers (the C2 test
  covers providers that build without weights).
