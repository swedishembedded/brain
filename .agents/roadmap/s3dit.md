<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# s3dit - roadmap

Scope: Z-Image text-to-image (`crates/s3dit`, `dit`, `diffusion`, `vae`).

## Status

Z-Image (S³-DiT) text-to-image diffusion transformer, with fp32/int8/sharded
device engines, a VAE, a flow-matching scheduler, backward + LoRA fine-tuning,
and tiered weight-residency streaming so the checkpoint never has to be
loaded whole. Forward and backward parity against the reference are verified.

## Not started (outside this release)

- A true batched `run_batch` for the serving contract
- A runnable examples client over D-Bus
- Native lower-precision (bf16) device weight binding for the windowed fp32
  path - fp32 inference currently streams full fp32 weight tiles per block,
  which is disk-bound rather than compute-bound
- Device-resident block chaining, so the reference path doesn't round-trip
  through host memory between blocks
- Unify the flow-matching dynamic-shift calculation with the shared
  implementation used elsewhere
- Parity coverage for short (padded) prompts against the reference
