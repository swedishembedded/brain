<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# splat - roadmap

Scope: Gaussian splatting, structure from motion and multi-view stereo (`crates/splat`, `sfm`, `mvs`, `recon`).

## Status

Gaussian-splatting renderer/trainer (device sort/scan primitives, tiled
rasterizer, interactive viewer, and a differentiable backward pass), used for
brain's world-model image reconstruction pipeline and as a standalone
scene optimizer.

## Not started (outside this release)

- Floater suppression beyond the surface terms (opacity reset or decay late in
  the fit, a visibility-count prune) and thin-structure coverage; judged on
  held-out views, not training views.
- Next: the geometry passes (~180 ms per step, host feature building and two
  extra forward+backward per view), and `splat_bwd_slots` itself (1.48M
  instances x 256 pixels of slots per view).
- A gaussian-major backward (per-tile accumulation instead of per-pixel
  records sorted by gaussian) - the step change.
- The fit is the ray rasterizer (49 ms a view, 57 % of the profile,
  instruction-bound: ncu 71 % SM, IPC 2.9, 28 % occupancy) and its backward
  (74 + 55 ms a view); a density round (95-125 s at 7M) is a full backward per
  view only to read the colour channel back. Next, in order: a colour-only
  credit backward, a CUDA radix-sort candidate (a scatter pass is 2.3 ms for
  10-25M keys against ~0.1 ms at the bandwidth bound), cheaper rejection of
  pairs a pixel cannot hit before `ray_pair`'s division and exponential.
  Knowledge 430.
- Accumulate-mode attention backward for chunked (multi-view) fits.
- Backward pass computes per-view gradients un-chunked; chunking across views
  is not supported.
