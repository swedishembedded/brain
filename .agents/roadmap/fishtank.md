<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# fishtank - head-coupled perspective

Scope: Webcam head tracking to a calibrated eye position and the off-axis view through the display (`crates/headpose`, `crates/openseeface`, `samples/vision/fishtank`).

## Status

The goal: a laptop webcam, a locally run open-weight face landmark model, and
a shader-rendered scene that stays fixed behind (and in front of) the glass
while the viewer moves - motion parallax, not stereo.

## Finish for release

- [ ] `crates/openseeface`: arch row, import with two-way coverage, detector +
  landmark nets on `crates/vision`, reference goldens (`tools/goldens/`),
  parity ladder (preprocess, layer taps, output, landmarks; CPU and GPU),
  detect-track-recover ROI loop, capability, residency, compliance row and
  NOTICE attribution for the output decode.
- [ ] SDK `FaceLandmarkPipeline` (detect + streaming track), its e2e test.

## Needs a GPU run or hardware

- Run against a live webcam: the maintainers' devcontainer profiles allow
  device majors 189/195/226/234/237/261 but not V4L2 (81), so `/dev/video0` is
  EPERM inside them; live tracking, jitter and latency are unmeasured on a
  real camera.
- brain's own kernels on the iGPU. Measured 2026-11-12 with the GPU's actual
  clock (`gt0/rps_act_freq_mhz`) and throttle reasons sampled beside every
  run: this box sat at its PL1 package power limit for 100% of every run
  (other workloads drawing CPU power), holding the iGPU at 100-500 MHz of its
  2250 MHz, so every absolute number here is several times too slow. At equal
  clock, brain's forward spends 2.5x (detector), 3.5x (lm0) and 7.7x (lm3) the
  GPU cycles of OpenVINO's, 60-77% of it in `conv_bias_reg` (lm3's 960x160
  pointwise conv at 7x7 fills about 25 workgroups). im2col + `matmul_reg3_64`
  for biased 1x1 convs computes the identical output in 25-35% fewer cycles -
  real, but not the gap, and landing it as one more hard-wired rule in
  `vision` would bypass per-device selection (the CPU backend has a native
  direct-conv path). Next: register 1x1/depthwise/GAP small-shape candidates
  through the `gpu_core::provider` seam and select by measurement (kernels.md
  section F), then fuse bias + activation into the GEMM epilogue. Measure only
  with the clock and PL1 logged, on an otherwise idle machine. `intel_gpu_top`
  needs CAP_PERFMON, absent in the devcontainer.
- Measure on real hardware: inference and render rate, capture-to-photon
  latency, static jitter; compare One Euro against a constant-velocity Kalman
  filter on recorded data.

## Not started (outside this release)

- Sample: the window's glass assumes a top-left client origin and a monitor
  whose pixel grid spans the `--display-cm` area; a monitor's own physical
  size (EDID) would remove the flag. The HUD texture is re-created whenever
  its text width changes.
- Model store: OpenSeeFace ships on GitHub only and the store's `Hub` is
  Hugging Face; until a pinned GitHub source exists the weights come from a
  sha256-checked fetch script into a local directory.
- Dependency isolation: the openseeface test binary links rav1e/rav1d, opus,
  image, imageproc, nalgebra, rustls and regex, almost all through
  `crates/imaging`, for one host resize; and `crates/perf`'s sysfs telemetry
  lives in a layer-6 crate. Move pure host pixel ops and the device telemetry
  into small leaf crates that the heavy ones re-export, so a consumer links
  what it calls.
- Recorded-webcam replay (a frame sequence with timestamps) for regression;
  `--camera-image` replays a still photo only.
- `crates/fastvlm` and `crates/ecapatdnn` each keep a private squeeze-excite;
  move them onto `vision::SqueezeExcite` (needs their parity goldens to
  re-prove). The shared block has no backward yet, and the new activations
  take the unfused path (no `fused_code`).
