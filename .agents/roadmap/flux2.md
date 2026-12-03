<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# flux2 - roadmap

Scope: FLUX.2 Klein text-to-image and editing (`crates/flux2`).

## Status

FLUX.2 Klein text-to-image / image-editing diffusion transformer (Qwen3 text
encoder + VAE + MMDiT), ported to brain's own kernels and serving stack.

## Finish for release

- [ ] **Co-residency fails as a raw `wgpu error: Out of Memory` followed by a
  leaked device**, rather than a refusal that names the DiT budget, the
  encoder budget, their sum and the card's capacity. All four numbers are
  known before either build starts. A pre-flight check would turn an opaque
  driver fault into an actionable message, and is the smaller and more
  valuable half of this item.
- [ ] A GPU-backend test drives the model at dimensions that violate the
  device's minimum storage-buffer offset alignment and fails as a result; it
  needs either aligned test dimensions or an explicit alignment assertion so
  the failure is readable instead of a raw driver error.

## Not started (outside this release)

- Automatic architecture-mask generation. Masks are authored today. The two
  obvious automatic recipes were tried on the real photographs and both fail:
  a monocular-depth near-field threshold (`brain zipdepth --view depth
  --colormap gray --headless`) marks the *ceiling* as foreground on a living
  room - directly above the camera it genuinely is the nearest surface - while
  leaving a sofa against the far wall as background; a depth top-hat (opening
  by reconstruction) fixes the ceiling but misses any object larger than the
  structuring element, which for a bed filling half the frame is the whole
  bed. "Near" is not "furniture". Two further constraints any generator must
  satisfy: staging has to ADD furniture where there is none, so a mask
  covering only the existing furniture cannot stage; and the floor is at once
  architecture (its perspective must not drift) and the place new objects go,
  which is what the grey levels exist for. A promptable segmenter
  (`crates/sam2`) plus a semantic prior is the plausible next attempt.
- The mask's source latent is VAE-encoded a second time when `--strength` is
  1.0 or absent (under `--strength < 1.0` the init encode is reused). One
  extra encode per generation, not per step.
- Mixed-progress admission - a new request joining an already-running batch.
  The scheduler hands a lane a fixed job slice and marks the instance
  "running" for the whole call, so no job can join a batch already in flight;
  this needs an executor-level change (an admission channel a lane can drain
  between denoise steps), not a model-side one.
- Batched text encoder forward - the text encoder's graph is built for one
  sequence at a time; prompt batching is not implemented.
- Batched VAE decode - the VAE decoder runs per request; batching it is not
  implemented.
- The VAE decoder's graph and weights are rebuilt and re-uploaded on every
  decode call instead of being cached per output resolution.
- An implicit-GEMM convolution for the VAE decode, so the convolution's im2col
  gather is folded into the GEMM's tile load instead of materializing a
  separate scratch buffer.
- A fused, tiled causal+key-mask attention kernel for the text encoder's score
  computation - the current per-element masked kernel is far off peak
  throughput and neither a repack nor a coalescing-only fix closes the gap.
- Several smaller kernel-efficiency gaps identified but not yet closed: a
  workgroup-per-row LayerNorm kernel (RMSNorm and softmax already got this
  treatment), a workgroup-per-row reduction for the int8 path's row-max step,
  and wider (vec4) shared-memory tile loads for the core GEMM kernel. (The
  fourth item that used to sit here, "a second query row per thread in the
  flash-attention kernel", was already done - `flash_attn_bidir_reg2` IS that
  kernel and is what production dispatches. See the corrections section above
  for what the remaining flash-attention gap actually is.)
- Performance sweeps do not record GPU thermal state (temperature, clock,
  throttle reason) per concurrency level, so a multi-level sweep on
  passively-cooled cards can be dominated by thermal throttling rather than
  the effect it's meant to measure.
- Klein-9B's cached-reference-attention variant is out of scope: it needs
  per-token modulation blending, which is incompatible with the current
  approach of folding modulation into the LayerNorm.
