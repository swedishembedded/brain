<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# book-debt

Scope: Defects, gaps and stale comments in brain's crates that writing the textbook surfaced, fixed in the crates so the chapters describe correct code.

## Status

Rule: the book does not record unfixed brain shortcomings. A chapter that finds one stops until the crate is fixed (test
first), then describes the corrected behaviour. Each item names the chapter that recorded it; when it is fixed, that
chapter's passage is rewritten in the same series of commits.

## Finish for release

- [ ] yolov8 tests (p5_overfit, p6_infer, p7, p11) and the GPT convergence
  suite gate on `MOE_SKIP_GPU_TESTS` directly, which .agents/rules/testing.md
  routes through `brain_testutil` (found while moving the letterbox).
- [ ] qwen3 DeepSeek parity ladder
  (`crates/qwen3/tests/it/deepseek_parity.rs:40,105-110`) asserts only a row
  cosine (COS_FLOOR 0.9999), so a dropped or doubled scale passes; add a
  rel_l2 bound as `rrdbnet/tests/it/parity.rs` does (needs the checkpoint and
  its reference dump) (v06 ch02).
- [ ] The 16 passages that describe defects already fixed (stale text). Done:
  v03 ch10, ch11; v05 ch09, ch11; v06 ch10; v08 ch11; v09 ch08; v10 ch07, ch08
  (two); v11 ch04, ch06 (reframed as found and fixed, with a crate test of the
  floor trade). Narrated as found-and-fixed history, kept: v03 ch12, v09 ch06,
  ch09. v07 ch12 (two) rewritten with the letterbox. Volume VII describes the
  corrected code throughout; VIII to X follow.

## Needs a GPU run or hardware

- vulkan coopmat: parity test against a CPU reference, gated on the capability
  (written here, run on an sm_75+ device) (v04 ch06).
- rknpu: SiLU LUT lowering, stem space-to-depth, max pool on the NPU, CMA load
  order (needs the board) (v04 ch13).
- qwen3vlmoe: import and gate the 30B-A3B checkpoint. User decision
  2026-11-13: the crate stays and the book does not describe it (v07 ch09).
- moondream3 crop geometry, fastvlm preprocessing, pulid end to end: reference
  dumps (v07 ch06, ch09, v08 ch11).
- kaldi fbank: torchaudio reference dump (v09 ch05).
- s3tokenizer: speech_tokenizer_v3 for CosyVoice 3 (v09 ch06).
- minimaxmusic3: fixed-seed reference song (v09 ch07).
- ltxv: Gemma 3 text path (v10 ch02).

## Not started (outside this release)

- flybody: muscle polarity pinned per muscle by a MuJoCo sweep (v10 ch08).
- cli: `brain forecast finetune --chronos2/--fincast` over the new host
  fine-tunes (needs a brain-cli build, which this workstation does not run;
  the forecast CLI's control-gate line is likewise compiled only in CI).
- mirage kernels with 512-thread workgroups (`mirage_argmax_ban_wg`,
  `mirage_attn_step_wg`, `mirage_hada_mlp_wg`, `mirage_kron_hada`,
  `mirage_kron_hada_wg`, `mirage_kron_rows`, `mirage_kron_rows_wg`) exceed
  WebGPU's default limit of 256 invocations, so on a device at the defaults
  (llvmpipe here) the whole kernel catalog fails to register:
  `kernel_catalog_validation::whole_kernel_catalog_registers_on_the_active_default_backend`
  and `matmul_family_is_correct_...` fail in brain-gpu-core, and
  `mirage_argmax_ban_wg`'s header says `yes-wg256`. Either gate registration
  on the device's limits or give each a 256-wide form; decide with the mirage
  work (5966c14ff).
- brain-gpu-core on llvmpipe also fails
  `moe_i8_pipeline::the_gather_gemv_is_bit_identical_to_its_documented_arithmetic`
  (last-bit mismatches) and
  `roofline::the_measured_roofs_are_physically_plausible` (int8 roof 7x the
  fp32 one on a software rasteriser); check whether both need a
  software-device skip or a real fix.
