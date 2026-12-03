<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# s3dit - roadmap

Scope: Z-Image text-to-image (`crates/s3dit`, `dit`, `diffusion`, `vae`).

## Status

Z-Image (S³-DiT) text-to-image diffusion transformer, with fp32/int8/sharded
device engines, a VAE, a flow-matching scheduler, backward + LoRA fine-tuning,
and tiered weight-residency streaming so the checkpoint never has to be
loaded whole. Forward and backward parity against the reference are verified.

## Finish for release

- [ ] **An adapter is still FOLDED into the int8 DiT, which discards most of
  it.** `pipeline::build_dit_engine` materializes the whole checkpoint, calls
  `finetune::load_adapter_folded` (→ `lora::fold_into_comfy` →
  `model::lora::fold_placements`) and hands the folded map to
  `DitEngine::build(hifi=false, …)`, whose `block::quantize_block` then
  requantizes it through `model::int8::quantize_from`. INT8 has 256 levels and
  a trained delta is typically a fraction of one, so most adapted weights
  round straight back to the base code and the adapter is discarded - measured
  on two other architectures' own fixtures
  (`flux2/tests/lora_requant_int8.rs`: 94.8% of weights unchanged, cosine
  0.44; `wan/tests/lora_int8_delivery.rs`: 100% at 0.11 steps of delta). The
  `hifi` (fp32) path is unaffected: a dense fold is exact.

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
