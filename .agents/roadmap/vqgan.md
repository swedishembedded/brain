<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# vqgan - roadmap

Scope: VQGAN / LlamaGen VQ autoencoder (`crates/vqgan`).

## Status

VQ autoencoder (`crates/vqgan`) behind CodeFormer blind face restoration:
encoder, nearest-neighbour vector quantizer, and generator. Forward and
backward are both implemented and verified against the reference
implementation; the basic serving contract (`encode`/`decode` over D-Bus) is
in place. The same crate runs LlamaGen's VQ-16 (Janus-Pro's image
tokenizer, `VqganConfig::llamagen_vq16`), parity-gated on the real
Janus-Pro weights and gradient-checked (`gradcheck::check_vqgan_llamagen`).

The training objective is the published VQGAN recipe (`train::VqganTrainer::train_step`,
`objective::Objective`): L1 or L2 reconstruction, the LPIPS perceptual term
(`lpips::Lpips::distance_grad`, LPIPS v0.1 on the VGG16 trunk in both presets, frozen; AlexNet stays for evaluation), the taming PatchGAN discriminator
(`patchgan`, BatchNorm, hinge, its own AdamW) with the adaptive weight measured at the
generator's last convolution, and LlamaGen's codebook entropy term (four device kernels, `entropy_{logp,cols,dz,dcb}.wgsl`; `entropy` is their f64 oracle).
Presets `Objective::codeformer` and `Objective::llamagen_vq16` state their values and
sources in `objective.rs` (LlamaGen `vq_loss.py`/`vq_train.py`, CodeFormer
`VQGAN_512_ds32_nearest_stage1.yml`); two values are brain's choices, stated there (CodeFormer's
discriminator depth and adaptive clamp). Gradient checks live with each term (`lpips/tests/it/backward.rs`, `entropy`,
`patchgan`); `tests/it/objective.rs` pins the wiring and a short all-terms overfit.

## Not started (outside this release)

- `gradcheck` entry point for the full objective (`check_vqgan` differentiates
  the reconstruction-only trainer; the new terms are gated in their own crates
  because the `gradcheck` crate links every model)
- The VGG16 LPIPS weights are not fetched by any tool yet
  (`lpips::spec::VGG_FILES` names them); the VGG gradient is checked on random
  weights, the released ones skip by name until in the store
- Serving the LlamaGen VQ-16 preset - `caps`, the CLI and D-Bus load the
  CodeFormer checkpoints only
- Gradient checkpointing for training - every activation is currently kept
  live, so training memory scales with the fully-tapped graph
- Selective tap recording - the graph is currently either fully tapped (every
  intermediate pinned, no buffer pooling) or fully pooled with no taps at all;
  there's no way to record only some stages
- Training-time statistics: perplexity, mean codebook distance, codebook loss
  (mean distance in particular needs the full assignment distance matrix,
  which the argmin kernel deliberately doesn't emit)
- CLI subcommand and a generic model-trait implementation
- INT8 quantization
- Batched serving (`run_batch` over D-Bus) - requests are still served
  serially there; the forward graph itself is no longer the blocker (see
  below)
- Shared/pooled scratch buffers between the encode and decode graphs (each
  currently owns its own)
- Integration with the imaging pipeline - callers must already supply a
  correctly-shaped tensor
