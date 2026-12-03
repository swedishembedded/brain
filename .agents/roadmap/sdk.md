<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# sdk - roadmap

Scope: The public `brain` SDK (`crates/sdk`).

## Status

The rules this crate (and every future pipeline/CLI/Python surface) is held to
are `.agents/rules/sdk-design.md`. Several "not yet done" items below are that
document's own review checklist failing today, tracked here rather than
re-stated there: no multi-architecture dispatch on most of the pipelines
that DO exist (rule 2 - see `.agents/roadmap/sdk-design-sweep.md` for the
per-pipeline scope; `AutoPipeline` itself is done - see that file's Phase
6.6), the CLI building its own
`flux2::Pipeline`/`HotPipeline` instead of calling `ImagePipeline` (rule 10),
and `brain-py` driving a subprocess instead of a direct binding (rule 10).

crates/sdk (package `brain`, the deliberate sole exception to this workspace's
`brain-<short>` naming convention) is brain's public embeddable SDK facade:
`ImagePipeline` resolves a local model store through `crates/loader`'s
resolver -- the SAME resolver the CLI uses -- and builds a real, resident
model behind ONE public type, dispatching internally on the resolved
`capability::Assembly::arch` (`pipeline::resolve_arch`, private) to either a
flux2-backed or an s3dit-backed variant, with no CLI process and no
capability-dispatch machinery in the loop. `from_pretrained`/`builder`/
`generate`/`generate_with`/`load_lora`/`.save()` are uniform across both
backends even though their underlying `generate()` calls return structurally
different shapes (flux2: `(Vec<u8> RGB8, u32, u32)`; s3dit: a float HWC
`Image { hwc: Vec<f32> in [0,1], w, h }`) -- normalized into one `brain::Image`
via `imaging::pixels::hwc_to_rgb8` for the s3dit case, the crate's existing
f32-HWC-to-u8-RGB8 helper reused rather than duplicated. `ImagePipelineBuilder`
now also carries `.size(width, height)`, s3dit's load-time-only build shape.
Covered by unit tests (the adapter-source-path gate, generation-option
defaulting, the s3dit per-call/build-time size validation) and by resolution +
dispatch integration tests against local, synthetic, fully offline fixtures
for BOTH backends (`crates/sdk/tests/image_pipeline.rs`); neither integration
test reaches an actual successful `.generate()` -- see the first item below
for why.

## Needs a GPU run or hardware

- Full end-to-end generation test coverage: neither the flux2-backed nor the
  s3dit-backed integration test reaches a successful `.generate()?.save()`.
  flux2's `Flux2Config::from_name` only ever returns one of four REAL,
  several-billion-parameter variants -- there is no tiny/injectable config
  reachable through this SDK's public API. s3dit's own
  `dit_config`/`QwenConfig::qwen3_4b` are hardcoded to the one shipped
  Z-Image-Turbo/Qwen3-4B shape at every `HotPipeline::build*` call site, with
  no config-injection seam at all (not even the kind flux2's own
  `Pipeline::build_with(cfg: &Flux2Config, ...)` offers past `from_name`'s
  four names) -- a second checkpoint shape would need
  `s3dit::pipeline::dit_config` taught to read it first. Both tests instead
  prove resolution, dispatch, and construction all the way to that real,
  pre-existing weight-size ceiling, then assert a clean `Error::Backend`; real
  success is exercised only by each backend's own `#[ignore]`-gated
  real-checkpoint tests elsewhere in the workspace.

## Not started (outside this release)

- Adapters via store `owner/name` refs - bigger than it first looked;
  re-diagnosed while scoping it as a Phase item, not mechanical wiring. The
  model store's adapter convention
  (`brain_modelstore::Store::adapter_weights_path`, `ModelRef::adapter()`,
  files under `<base>/adapters/<owner>/<name>/<tag>/`) is not an
  `ArchSpec`-role gap at all - it is a SEPARATE, `ModelRef`-level mechanism
  `Store::local` resolves directly, architecture-agnostic in principle. The
  REAL gap: nothing ever WRITES a flux2/s3dit adapter into that convention.
  qwen3's `finetune`/`lora_train` actions are the only writers that
  exists, qwen3-only; `flux2::lora::save_adapter`/ `s3dit`'s own finetune save
  to a caller-given path with no store integration at all. So wiring
  `ImagePipeline::load_lora` to accept a store reference needs an answer to a
  real design question FIRST: is there a `brain flux2 finetune --lora`-shaped
  writer to point it at, or does this stay path-only until `ImagePipeline`
  gets a real training/finetune entry point (finding 7, still open) that could
  write one? Picking a convention for EXTERNALLY-sourced LoRAs (downloaded,
  not trained by this workspace) is a second, related question the qwen3 path
  never had to answer. Not scoped for a mechanical fix.
- The semantic Dataset layer: no file-backed dataset loader exists for any
  training objective this SDK could eventually expose. DPO is the concrete
  example: `crates/rl/src/objective/dpo.rs`'s `pairs_from_group` only ever
  derives `DpoPair`s from a live rollout `Completion` group
  (`chosen`/`rejected` picked by reward sign within one in-memory group) --
  there is no way to load pre-collected preference pairs from a file.
- Serving onto the SDK: `flux2::caps` and
  `s3dit::caps::ZAction`/`crates/serving/src/executor.rs` each still construct
  their own `flux2::Pipeline`/`s3dit::pipeline::HotPipeline` inline,
  independently of `crates/sdk` -- the CLI does not call
  `brain::ImagePipeline` at all, so the resolve/build logic genuinely exists
  in two places (the SDK's copy and the CLI's own), not one shared one. There
  are actually SIX independent build sites on the flux2 side alone
  (`flux2::caps` and `resident_flux2.rs` are two more, and neither calls
  `effective_dit_precision` -- a real bug, not just duplication: a served
  `.gguf` DiT misses the fp32-to-packed-int8 correction the CLI and SDK both
  apply). Full site-by-site map and the planned extraction:
  `.agents/roadmap/sdk-design-sweep.md`.
