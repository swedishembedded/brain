<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# ltxv - roadmap

Scope: LTX-2.5 video+audio diffusion and its Gemma-4 text encoder (`crates/ltxv`, `gemma4`).

## Status

LTX-2.5: a **two-stream** (video + audio) PixArt-alpha-style DiT, 48 layers, video
stream 32 heads x 128 = 4096 dim / audio stream 32 x 64 = 2048 dim, coupled every
block by bidirectional audio<->video cross-attention, with **per-token timesteps**
(diffusion forcing: `timesteps = denoise_mask * sigma`, shape `(B,T,1)`) driving a
PixArt adaLN-single modulation table. Text conditioning is a separate cross-attention
(SDXL/Wan topology, never concatenated into the sequence) from a 12B Gemma-4 encoder.
A causal 3D video VAE (stride T8/H32/W32, 128 latent channels) ships with two
decoders - a conv mirror and a 3D neighborhood-attention "diffusion decoder"
(`NADiffusionDecoder`, zero convolutions) - plus a 2D-causal-conv audio VAE (log-mel
in, continuous Gaussian latent), a BigVGAN+snakebeta vocoder with a bandwidth-
extension stage, two latent upscalers, and a duration-prediction head. `ltxv` names
the family (LTX-2.3/2.4/2.5 share one `AVTransformer3DModel` class and one GGUF
architecture tag), the release is a config - **checked, not assumed**: the real
2.3 and 2.5 22B headers differ in exactly two flags and nothing else, and
`crates/ltxv` builds both (Phase 38, where the untested-on-real-2.3-weights
caveat is also spelled out).

The port follows `.agents/rules/porting.md` in order, staged **video -> audio ->
DiffVAE/DFR** (see "Staging" below) because the video path alone is already a full
port's worth of new structure (per-token modulation, split-RoPE, the embeddings
connector) and audio adds a second VAE+vocoder+cross-attention surface on top.

Reference material: official repo `github.com/Lightricks/LTX-2` (math authority,
public even though the HF weights are gated) cloned under
`resources/ltxv/source/`; real checkpoint headers of `Lightricks/LTX-2.5` (gated,
needs an HF account with access accepted and `hf auth login`) are the
tensor-naming + exact-config authority - **the code repo's own module defaults
are for the now-superseded 19B checkpoints**, not 2.5; an LTX-2.3 GGUF header
(`unsloth/LTX-2.3-GGUF`) is the third opinion / GGUF-detection authority.

## Validation policy

The 22B DiT (42 GB bf16 / ~88 GB fp32) and the 12B Gemma-4 text encoder (26 GB
bf16) are large enough that many machines - including the one this port was
started on - cannot build or run them at all, not merely slowly. Policy for
this port:

- Every component small enough to run on modest hardware (both video VAEs, the
  audio VAE, the vocoder, both latent upscalers, the duration head - about
  4.5 GB total) gets **real-weight parity gates**, same bar as every other port
  in this repo.
- The DiT, the embeddings connector, and Gemma-4 get **tiny-config** (few layers,
  small dims) **layer-by-layer parity** against the reference, proving the op
  sequence and every convention (chunk order, RoPE layout, table indexing) is
  correct at a scale that fits everywhere, plus **import coverage asserted
  against the real 4349-tensor / 686-tensor headers** even without a forward at
  that size.
- Full 22B / 12B real-weight validation is an explicit, tracked gap (see below),
  not a silent omission - `brain:validate-existing-model` should re-run it the
  day this lands on hardware that can hold it.

## Finish for release

- [ ] The LTX int8 tier does not run on `backend-vulkan`: every attempt panics
  with `GPU device lost while waiting for a submit to complete`
  (`wait_for_fences`) at every shape tried, independently of residency (48
  layers at T=3520 resident or not, two layers at 512 tokens, `cargo test -p
  brain-ltxv --test int8_compute`). wgpu runs it.

## Needs a GPU run or hardware

- Quality of `upscale`'s multi-pass continuity on the real 22B checkpoint (the
  rolling latent context of `longform::window_plan` is gated weight-free and
  on the real VAE and upscaler with a tiny DiT).

## Not started (outside this release)

- **Shared DiT hoist** - `crates/dit` currently owns only RoPE despite its doc
  claiming adaLN/patchify/QK-norm, so `wan`/`s3dit`/`flux2` each re-implement
  PixArt timestep embedding and patchify/unpatchify. Hoist a shared
  `timestep_embedding`, `patchify`/`unpatchify`, and a **per-token** adaLN
  table helper (Wan's and s3dit's folds are both token-INDEPENDENT and would
  silently produce the wrong result if reused for LTX) into `crates/dit`, and
  migrate `wan` + `s3dit` onto them in the same change - no per-model copies,
  per [[brain-evolve-core-for-models]].
- Routing an anchor still (`--mid-frame`) to the long-form window whose
  emitted frames contain it, and what an anchor inside a carried latent
  context means (refused today for multi-window and multi-scene clips).
- Stage 1 of a 1280x704 audio+video clip is host-bound on re-uploading the
  residency window's rotating tail (the 48 int8 blocks do not all fit one
  card).
