<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# glmdsa - roadmap

Scope: GLM-5.2 decoder (`crates/glmdsa`).

## Status

GLM-5.2 (`glm_moe_dsa`) decoder - MLA + sigmoid `noaux_tc` MoE + DSA indexer +
MTP - on brain's fp32/WGSL engine. Core forward/backward, learnability,
indexer distillation, KV-cache decode, and HF import are done and
parity-gated against the reference implementation. Its actions (`train`,
`finetune`, `eval`, `generate`, `import`) are served and resolve their
checkpoint from the model store; `samples/models/glmdsa` adds `export`, an ONNX
graph validated on real NPU hardware, and `npu-generate`, greedy decoding
through OpenVINO (fp32 or INT8 weight-only).

## Finish for release

- [ ] `norm_fwd` normalizes at the 1e-6 `rmsnorm.wgsl` hardcodes, not at
  `GlmConfig::rms_eps` (1e-5); `rmsnorm_eps`/`rmsnorm_eps_rows` are not
  registered, so the config field is round-tripped but not honoured

## Needs a GPU run or hardware

- Full-size config (78 layers, 256 experts, ~155k vocab) is not runnable
  locally - only used for import shape validation; tests/training run on small
  presets

## Not started (outside this release)

- The RMSNorm backward (`rms_inv`/`rmsnorm_dx`) and the DSA indexer's
  LayerNorm are still per-element kernels; only `norm_fwd` selects the
  coalesced `rmsnorm_rows` (measured 23.5x on one decode token's norms, 186 ms
  -> 7.9 ms at the 78-layer shape)
- **A streaming `generate`, which is what puts GLM on the HTTP chat routes.**
  `crates/apiserve/src/catalog.rs::api_caps` derives HTTP exposure from action
  SHAPE, not from a per-model list: `/v1/chat/completions` and `/v1/messages`
  need an action named `generate` that is `.streaming()`, takes
  `prompt`/`messages`/`text`, and outputs `Media::Text`. `glmdsa::caps`
  satisfies every clause except `streaming`, so GLM is on `brain do` and D-Bus
  but not on the HTTP dialects. The char-level GPT baseline is in the same
  position (`resident_llm::GptResident` passes `generate_spec(...,
  chat=false)`); qwen3, qwen35moe and qwen35 all pass `true` and are exposed.
- **Batched MLA + sigmoid `noaux_tc` MoE forward for GLM** - the actual
  missing prerequisite for both real batched serving and the
  `qwen35moe`/`qwen3`-style paged-KV `Scheduler` machinery. Until this exists,
  GLM's `run_batch` correctly stays the residency default serial loop (see
  above); do not reach for `PagedDecoder` without it.
- `GlmInstance`'s served (resident) path has no automated test on this box:
  `GlmResident::activate` requires the model store to hold a checkpoint with
  an embedded char vocab, and no such fixture is committed (this repo's
  convention gitignores test fixtures/goldens under `testdata/`). A real,
  disclosed coverage gap, not a hidden one - `crates/glmdsa/src/sample.rs`'s
  `kv_gen_tests` cover the sampling function itself at the model level
  instead. Closing this needs a tiny committed GLM checkpoint with a char
  vocab, which is its own item, not something to manufacture as a side effect
  of unrelated work.
- Migrating the training graph (`build_forward`/`build_backward`) onto the
  row-compacted sparse MoE dispatch - a measured ~7x speedup exists for the
  inference-only path already landed, but training needs a correctly-designed
  row-compacted backward (scatter-add semantics) that has not been attempted,
  and the speedup is from a synthetic microbenchmark at this model's shape,
  not from a real checkpoint
