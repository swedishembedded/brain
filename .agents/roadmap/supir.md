<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# supir - roadmap

Scope: SUPIR image restoration (`crates/supir`).

## Status

SUPIR ("Scaling Up to Excellence", CVPR 2024): photo-realistic blind image
restoration over a **frozen SDXL 1.0 base UNet**, a 1.24B control trunk
(`GLVControl`), and 12 adaptor modules (10 `ZeroSFT` + 2 `ZeroCrossAttn`).
Registered as an architecture id; the port has not started. This ledger is
the architecture spec (verified against upstream source and the real
checkpoint headers) plus the staged plan, so neither is re-derived.

## Needs a GPU run or hardware

- A full end-to-end restoration run on real checkpoints (expected to hit the
  device-memory ceiling: int8 reduces host memory only).
- NPU validation of the exported `ZeroCrossAttn`.

## Not started (outside this release)

- Device-memory reduction for the SDXL trunk (`sdxlunet::int8`/`supir::int8`
  reduce host memory only).
- Tiled VAE and tiled diffusion wired into `crates/supir/src/pipeline.rs` (the
  `imaging::tiling` seams exist).
- `linear_s_stage2`, the per-step control-scale ramp (`control_scale` is baked
  into the graph).
- Batch > 1; per-tile local prompts; `RestoreDPMPP2MSampler` and the
  Juggernaut-Lightning config; the unshipped trimmed paper trunk.
- NPU export of the 10 `ZeroSFT` adaptors.
