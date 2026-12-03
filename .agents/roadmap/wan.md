<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# wan - roadmap

Scope: Wan2.1/2.2 text-to-video (`crates/wan`).

## Status

Wan2.1/2.2 video diffusion: a DiT denoising a 3D `(frame, height, width)` latent
volume under flow matching, with per-block text cross-attention from umT5-XXL and
a causal 3D VAE at (4, 8, 8) stride. `wan` names the family, not the release --
2.1 and 2.2 share one architecture, one HF class and one GGUF tag, so the release
is a `WanConfig` variant.

The port is following `.agents/rules/porting.md` in order. Reference material
(official repo = math authority, diffusers = tensor naming, ComfyUI = third
opinion, ComfyUI-GGUF = arch detection) is cloned under
`scratchpad/reference/wan/`, with the 16 background papers in
`scratchpad/wan-papers/` and settled convention questions written up in
`scratchpad/wan-notes/`.

## Not started (outside this release)

- **Perf. Three of the four named defects are FIXED; self-attention is not.**
  The baseline below is rung 2 of `.agents/rules/porting.md` section 10; the
  "after" tables at the end of this entry are rungs 3-5 for the VAE
  convolution, the cross-attention scores and the host stages. Everything here
  is a measurement, not a plan, and every "after" number was taken with the
  parity gates green at their existing bars (DiT cosine 1.000000000 at every
  block tap against the real 1.3B checkpoint, VAE cosine 1.000000 at every
  stage tap against the real VAE checkpoint).
- **I2V branch**: 36-channel input (16 latent + 4 mask + 16 conditioning
  frame) and the CLIP ViT-H/14 vision tower's 257 tokens through `img_emb`.
  Only `clip.visual(...)` is used -- the checkpoint's XLM-RoBERTa text side is
  dead weight for our purposes.
- **FLF2V and VACE** are out of scope for the first landing. Both use `shift =
  16`, which is far enough from 5.0 to look like a bug if encountered without
  warning.
