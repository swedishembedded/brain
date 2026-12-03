<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# minimaxh3 - roadmap

Scope: MiniMax-H3 joint video+audio diffusion (`crates/minimaxh3`).

## Status

MiniMax-H3: a 33B joint video+audio rectified-flow diffusion transformer -
**one packed self-attention stack**, not a two-stream architecture like
`ltxv`. A single 50-block transformer denoises video and audio latent rows
in the same sequence, under **two independent shifted-sigma Euler schedules**
(`shift=12` video, `shift=3` audio) driven from one forward per step, with
no CFG pass (guidance-distilled). Conditioning comes from a Qwen3-VL text
encoder truncated to **decoder layer 50** (confirmed from source, see below),
refined by 2 token-refiner blocks (plain pre-norm, no AdaLN, no RoPE) before
packing. Video: a causal 3D VAE (24 latent channels) + `1x2x2` patchify.
Audio: a DAC-lineage encoder + BigVGAN decoder (32 latent channels, 32kHz
mono - see Phase 4 detail; the checkpoint's own shipped code never encodes
audio, only decodes). Released tasks: `t2va` (text-to-video+audio), `fl2va`
(first/last-frame-conditioned), `ref2va` (up to 12 mixed image/video/audio
references) - `t2va`/`fl2va` share one transformer partition (`transformer`),
`ref2va` uses a separately-trained second instance of the SAME architecture
(`transformer_ref`).

The port follows `.agents/rules/porting.md` in order: facts before code,
reference goldens before Rust, two-way import coverage, tiny-config smoke,
then the five-rung parity ladder, never skipped. The phases below are the
approved implementation plan for this port.

## Finish for release

- [ ] `H3Transformer::forward` always computes the parity taps (~62 MB of
  device-to-host copies per forward); compute them only when asked.
- [ ] `crates/cli/src/supply.rs::convert` has no case for recipe id
  `minimaxh3`, so a completed `brain pull` is not turned into a servable
  manifest.

## Needs a GPU run or hardware

- Real-weight runs: dense ref2va (20 steps), adapter at 4 steps, VSA at 4
  steps; measured per step and per card.

## Not started (outside this release)

- diffusers' generic `FeedForward(activation_fn="swiglu")`'s exact internal
  gate/up split order - low priority, not MiniMax-H3-specific.
- Phase 12 - streaming-overlap engine (separate, measured perf phase) -
  `_cp_plan` in the real transformer source is a useful blueprint, not yet
  studied in detail. Deliberately not attempted this session: nothing is
  real-weight-parity-gated yet, which is this phase's own stated precondition.
- Presets for `t2va`/`fl2va`: their few-step adapter is lightx2v's fl2v
  distillation of `transformer/`, not fetched or run here yet.
- Fold `adaln_proj` (260 M parameters per block, 13.0 B of 33 B) into the
  gathered table `precompute_adaln.rs` builds: a checkpoint transform, the one
  large load-time win left.
- A faster int8 prefill GEMM (`matmul_i8_dyn` reaches 51-54% of the int8 roof:
  `dot4I8Packed` lowers to DP4A plus an add) and shape-dependent tile
  selection (the 128x64 tile wins at three of four H3 shapes).
- `flash_attn_bidir_reg2` (~52% of an int8 block's device time at ~3.9
  TFLOP/s); eight of thirteen block kernels still run as CPU-JIT scalar code;
  fc2 at `k=14336` exceeds L2.
