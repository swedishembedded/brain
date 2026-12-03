<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# minicpmv - roadmap

Scope: MiniCPM-V 4.6 (`crates/minicpmv`).

## Status

MiniCPM-V 4.6 (`openbmb/MiniCPM-V-4.6`, Apache-2.0, ~1.3B parameters): a
NaViT-style SigLIP vision tower with an in-tower token merger, a two-stage
token compressor, and a Qwen3.5-0.8B hybrid Gated-DeltaNet/GQA decoder.
Images, multi-image prompts and video.

## Not started (outside this release)

- training step cost: about 8 s per turn with tower LoRA on a P40 (forward 2.1
  s, backward 5.5 s, AdamW and zeroing 1.4 s for one 1024-patch view); the
  tower LoRA keeps full-size base gradients and a base copy (about 15 GB).
  Computing the factor gradients from activations instead of projecting dW
  would drop both.
