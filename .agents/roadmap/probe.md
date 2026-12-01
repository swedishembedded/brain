# probe - roadmap

Scope: Per-device GEMM capability probe and roofline (`model::probe`, `gpu_core::roof`).

`model::probe` (the per-accelerator, per-dtype GEMM capability measurement
an orchestrator's node status report publishes) and `gpu_core::roof` (the measured silicon
ceiling every "% of peak" divides by).

## Fixed: both probes were timing an idle GPU, not the GPU

**Symptom.** On a Meteor Lake box (Intel Arc iGPU, Mesa 25.0.7 ANV, 22-thread
Cranelift CPU JIT) an orchestrator's node status report showed the iGPU at 56-65 GFLOP/s fp32
while the CPU JIT reported 138-157 GFLOP/s. An integrated Arc beaten by the
host CPU at fp32 is not a plausible reading of that silicon.

**Root cause.** Neither probe brought the device to its operating point before
timing. An integrated GPU parks at its frequency floor when idle and takes
**seconds** of continuous work to reach the clock it runs a job at; the probe
gave each `(device, dtype)` 150 ms and took the best of two dispatches, so
every GPU row was the *idle clock*. The ramp, same kernel and shape and
buffers throughout (`matmul_reg2`, `[256,2048] x [2048,2048]ᵀ`, one dispatch
per timed iteration, `poll_wait`-bracketed):

| t | GFLOP/s | `gt_act_freq_mhz` |
|---|---|---|
| first dispatch out of idle | 119 | 350 |
| 1.0 s | 475 | 750 |
| 3.0 s | 943 | 1800 |
| 6.0 s | 1078 | 2150 |

The achieved rate tracks the driver's own reported clock about 1:1. The floor
is 100 MHz and the ceiling 2250 MHz, so the available range is over 20x, and
a sub-second probe reads the bottom of it.

`gpu_core::roof` had the identical bug with a worse consequence, because it
**caches and persists** what it measures: a cold probe on this box reported
542 GFLOP/s fp32 and 11.3 GB/s DRAM, while `matmul_reg2` - a real memory-fed
GEMM, which cannot exceed the silicon - was measured at 1243 GFLOP/s on the
same device. A roof below a real kernel's rate is impossible, and nothing
checked for it.

**Fix.**

* `model::probe::warm_up` + `Plan::warmup` (default 3 s, once per device, not
  once per tier). `sweep_ramped` returns the `WarmUp` beside the tiers so the
  ramp is reported rather than hidden. `Plan` also went from best-of-2 in
  150 ms to best-of-8 in 250 ms per tier; `reps` was already a ceiling the
  budget cuts short, so a slow device is unaffected.
* `gpu_core::roof::warm_up` (default 2 s, `BRAIN_ROOF_WARMUP_S=0` restores the
  old behaviour) before any rung.
* `crates/gpu-core/tests/it/roofline.rs::real_work_can_never_beat_the_roof` pins
  the invariant that would have caught it: `matmul_reg2`'s measured rate
  against the measured roof, on the same device, both ramped.
* `crates/model/tests/it/probe_gemm.rs::the_probe_reports_the_operating_point_not_the_idle_clock`
  pins the probe side: where the device demonstrably climbed during the ramp,
  the published number must be above the cold first dispatch.

**Result**, `cargo test --release -p brain-model --test probe_gemm --
--nocapture`, whole-machine profile, machine otherwise idle:

| device | f32 | bf16 | f16 | i8 | q4 |
|---|---|---|---|---|---|
| igpu (wgpu) | 765 GFLOP/s | 874 | 842 | 1442 GOP/s | 184 |
| cpu (Cranelift JIT) | 195 GFLOP/s | 13.8 | 7.7 | -- | -- |

**End to end**, which is what the change is for: a live orchestrator node
benchmarking every 10 s plus its status report on the same box, against what
the same two commands printed before the ramp existed.

| device | tier | before | after |
|---|---|---|---|
| igpu | f32 | 56-65 GFLOP/s | 528 |
| | bf16 | 63-77 | 645 |
| | f16 | 53-63 | 380 |
| | i8 | 100-125 GOP/s | 547 |
| | q4 | 14-22 | 75 |
| cpu | f32 | 138-157 GFLOP/s | 189 |

The number that mattered was never the ratio. It was that the iGPU stopped
reporting itself as slower than the host CPU at fp32.

The measured roof moved with it, from 542 to 814 GFLOP/s fp32 and from 11.3 to
31.0 GB/s DRAM in comparable conditions, and `matmul_reg2` reads 92% of that
roof at `1024³` - which is why no kernel change is part of this work.

## This box's numbers move with the package power budget - record the state

`throttle_reason_pl1` is `1` under any sustained load here and
`punit_req_freq_mhz` clamps to its 800 MHz floor, so the iGPU's achievable
rate is a function of what the CPU is doing. Measured spreads on one
otherwise-unchanged tree:

* A trivial `bash` sysfs-polling loop on the host held the GPU at 800 MHz
  requested and cost roughly 3x on the same GEMM.
* With the package at 100 C after an hour of benchmarking (and a concurrent
  PyTorch job on the CPU), the same `machine` profile read 163 GFLOP/s fp32
  for the iGPU and 35 GFLOP/s for the CPU - both roughly 5x down from the
  idle-box figures above, with the fix in place either way.
* Two live orchestrator status reports from the same binary fourteen minutes apart
  read 82 and 528 GFLOP/s fp32 on the iGPU. Sampling `rps_act_freq_mhz` and
  `punit_req_freq_mhz` once a second through the second sweep shows the shape
  of it: the punit raises its request to 2033 MHz partway in while the actual
  clock sits at 250-400 MHz, `throttle_reason_pl1` set throughout, package at
  99-102 C from the first second of GPU work. The device asks for its ceiling
  and is refused the power to reach it.
* `roofline.rs::measuring_twice_agrees` had to widen from a 0.25 to a 0.5
  spread band: two back-to-back `roof::measure` calls read 443 and 258
  GFLOP/s, each reproducible alone. That is the chassis, not the probe.

So a single figure from this class of machine is only meaningful with the
package state attached, and an A/B whose two arms sit either side of a
heating event measures the chassis.

## Fixed: the CPU backend's compute roof was the JIT's, not the host's

**Symptom.** The CPU backend serves every f32 GEMM on its native vector GEMM
(NEON, AVX2), but `roof_fma` ran as a Cranelift JIT loop, one invocation per
element: 591 GFLOP/s against `matmul_reg2` at 3206 GFLOP/s on 72 Grace cores
(2026-11-16), so every CPU "% of peak" read several times too high and
`roofline::real_work_can_never_beat_the_roof` had to skip the CPU backend.

**Fix.** `roof_fma` has a native route (`fast_ops::roof_fma`, matched by
kernel source), bit-identical to the kernel on every tier
(`fast_ops::tests::the_native_roof_probe_matches_the_kernel_to_the_bit`).
Sixteen independent chains per vector block. The recurrence
`a = fma(a, c, d)` has a constant addend, and NEON's `fmla` accumulates into
its destination, so each step costs a register copy of `d` plus the `fmla`:
a rolled loop also rotated every accumulator through a spare register (17
cycles a step, 25.6 GFLOP/s a core), and unrolled by two it is one copy per
FMA (55.8 GFLOP/s, half the pipes). SVE's `fmad` multiplies its destination,
so it is the recurrence in one instruction. An SVE host takes it, on 128-bit
lanes: 104 GFLOP/s a core, the core's full FMA rate. x86 uses `vfmadd213ps`,
which has the same form.

**Result**, `BRAIN_BACKEND=cpu cargo test -p brain-gpu-core --test it roofline`,
72 cores of a shared GH200 host: the roof reads 3456-4345 GFLOP/s against the
GEMM's 1383-3278 (the GEMM swings with the other tenants), and the test runs
on the CPU backend instead of skipping.

## Fixed: the TF32 row ran on fp16 tensor cores and read 112 % of the datasheet

**Symptom.** On A100-SXM4-80GB (four cards, 2026-12-01) `brain perf roofline --reprofile` read the vendor-library
TF32 GEMM at 174-176 TFLOP/s against the 156 TFLOP/s dense TF32 peak, while its sampled error passed the TF32 bound.

**Root cause.** Not the FLOP count (`2 M N K` at `8192^3`, now pinned by
`native_tune::square::tests::the_square_products_count_two_operations_per_term`): `backend-cuda`'s
`COMPUTE_32F_FAST_TF32` was 74, which is `CUBLAS_COMPUTE_32F_FAST_16F`, so the product ran on fp16 tensor cores.
fp16 shares TF32's mantissa, so the error check could not see it (knowledge 626).

**Fix.** The constant is 77 (every TF32 product in brain was affected, not only the probe); a test over operands
outside fp16's range fails on the old value; and the roofline refuses any rate above the published peak.

**Result**, one A100-SXM4-80GB, same shape and launches:

| row | before | after |
|---|---|---|
| tf32-tc | 174-176 TFLOP/s (112 %) | 139 TFLOP/s (89 %) |
| bf16-tc | 284-287 | 282 |
| fp32-gemm | 18.9-19.0 | 19.0 |

The int8 rows are unchanged (`int8-mma` 596 TOPS, `int8-tc` 96.9 TOPS): the 16 % int8 GEMM is the group-scale
fold, recorded as an open item in `kernel-performance.md`.

## Not the cause, checked and ruled out

* **The cooperative-matrix kernel is not in any measured or served path.**
  `crates/vulkan` (`brain-vulkan`) is a demo crate: `vulkan::matmul` and its
  GLSL `matmul_coopmat.comp` are reached only from `moe pid vk-info` and
  `moe pid vk-matmul`, both behind the cli's optional `vulkan-coopmat`
  feature. `brain-backend-vulkan` - the real, runtime-selectable
  `--device vulkan` backend - imports only `vulkan::context` and
  `vulkan::shader` and compiles the ordinary WGSL kernels through naga. So the
  long-standing `no glslc/glslangValidator on PATH` build warning never
  degraded inference or the benchmark, which is why installing the toolchain
  changed no measured number. `build.rs`'s warning now says that, and names
  the packages, instead of pointing at a `README_VULKAN.md` that does not
  exist in this tree.
* **`step_sliced` vs `step`.** `Ops::matmul` binds sub-ranges; measured at
  `[256,2048] x [2048,2048]ᵀ` and `2048³` the two are within noise (752 vs 754,
  790 vs 779 GFLOP/s).
* **A taller shape ladder.** Adding `(512,2048,2048)` and `(1024,2048,2048)`
  rungs raised f32 (631 to 1111 GFLOP/s in one interleaved round) but starved
  the tiers that come after it in the same budget: i8 fell from 1226 to 408
  GOP/s and q4 from 166 to 57. Rejected at this budget; the three-rung ladder
  stands.

## Left to do

* **A ceiling that survives the thermal state.** The orchestrator caches one sweep's
  result for 15 minutes; on a part whose rate swings 5x with package
  temperature, "the best of the last N sweeps" is arguably the honest reading
  of the word *ceiling*, and the current single-sweep value is not. Deliberately
  not done in the same change as the ramp.
* **A real `VK_KHR_cooperative_matrix` path.** This Intel part advertises the
  extension (`cooperativeMatrix = true`, compute stage). The existing GLSL
  kernel is NVIDIA-shaped and unwired; wiring a coop-matrix GEMM into
  `brain-backend-vulkan` is a project, not a fix, and it would be the first
  kernel in the tree whose source of truth is not WGSL.
* **`matmul_reg2`'s register tile is sized for a P40.** 64 fp32 accumulators
  per thread at `@workgroup_size(256)` is comfortable on a 255-register
  NVIDIA SM and is most of an Intel Xe thread's GRF. At `1024³` on a ramped
  device it reads 92% of the measured FMA roof, so there may be little left
  here, but a smaller-tile sibling has not been measured on this part.
