<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 626. The TF32 GEMM ran on fp16 tensor cores, because a hand-copied cuBLAS enum value was FAST_16F

**Lesson:** a measured rate above the datasheet peak is a correctness bug, not a fast card. On an A100-SXM4-80GB,
`brain perf roofline` reported the vendor-library TF32 GEMM at 174-176 TFLOP/s, 112 % of the 156 TFLOP/s dense TF32
rate, and its sampled error passed the TF32 bound. `backend-cuda/src/cublas.rs` declared
`COMPUTE_32F_FAST_TF32 = 74`. In `cublasComputeType_t` 74 is `CUBLAS_COMPUTE_32F_FAST_16F`; `FAST_TF32` is 77 (`FAST_16BF`
is 75). So every product brain asked to run "as TF32" (the default tier's fp32-weight forward, dx and dw, the batched
attention products, the LoRA products, the roofline row) converted its operands to fp16 and ran at the fp16
tensor-core rate.

Why nothing caught it: fp16 has TF32's 10-bit mantissa, so every accuracy test over operands near one (the TF32 tier
tests, the roofline's f64 check) saw exactly the rounding TF32 would give. Only the exponent differs (5 bits against 8):
an operand above 65504 becomes infinite, one below 2^-24 becomes zero. Activations and gradients of a real model can
sit outside that range where TF32 would have been fine.

**Fix:** the constant is 77, with the neighbouring values named beside it. The test that tells the two apart,
`cuda_library_gemm::the_tf32_f32_product_keeps_the_binary32_exponent_range`, multiplies operands at 2^20 and at 2^-40
and fails on the old value. `brain perf roofline` now refuses any rate above the device's published peak
(`roofline_cli::Row::above_peak`): such a row fails with a `REFUSED` note, and it never becomes a kernel table's roof.
The same row re-measured: 139 TFLOP/s, 89 % (`.agents/roadmap/probe.md`).

**Rule:** an FFI constant copied by hand from a C header gets a test that would fail if it named the wrong enumerator,
not only a test the right and wrong values both pass. For numeric modes, test the property that separates them
(range, not mantissa, for TF32 against fp16).
