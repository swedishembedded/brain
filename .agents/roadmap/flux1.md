<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# flux1 - roadmap

Scope: FLUX.1 / Kontext text-to-image (`crates/flux1`).

## Status

FLUX.1 / Kontext (`crates/flux1`): the 12B MMDiT (19 double-stream +
38 single-stream blocks, per-block modulation, 3-axis interleaved RoPE),
its sampler loop and VAE/text-encoder glue (`pipeline::Flux1::generate` -
T5-XXL context + CLIP-L pooled conditioning, BFL's own linear
`calculate_shift` schedule, a 16-channel VAE decode), and the full serving
contract: `flux1::caps` (`text2image`), `resident_flux1::Flux1Resident`
(`BRAIN_FLUX1_DIR`), a `catalog.rs` entry, D-Bus `Run`, and
`examples/imagegen/flux1_generate.py`.

Forward parity is verified against the reference implementation at reduced
depth (fp32) and full depth (int8, single GPU).

## Needs a GPU run or hardware

- Full-depth fp32 parity - the full model does not fit on one GPU at fp32;
  needs more memory or sharding

## Not started (outside this release)

- Backward / gradient check (`check_flux1`)
- The non-fast (materialized) attention path has no permanent numeric gate -
  selection turns on `gpu.caps().workgroup_reductions` (`model.rs:319`), so
  the fallback is only reachable on backends without workgroup reductions and
  is checked by hand, not by an automated test
- Kontext image *editing*, img2img and LoRA - text-to-image only today
- Batch > 1 - every request is its own multi-step sample, so `run_batch` is
  the serial default (documented in-file, as the serving contract requires)
- Performance profiling (no speed claim is made yet)
