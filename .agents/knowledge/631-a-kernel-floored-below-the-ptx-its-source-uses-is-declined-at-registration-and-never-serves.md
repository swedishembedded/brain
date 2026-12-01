<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 631. A kernel floored below the PTX its source uses is declined at registration and never serves, silently

**Lesson:** a registry entry's `min_cc` is a claim about its source, and nothing checks it on the device it names. The
split-1 streaming kernels (`matmul_i8_stream_s1`/`_w1`/`_r1`, `matmul_i8_dq_stream_r1`, `matmul_fp8_dq_stream_r1`) declare
compute capability 8.0 and are launched without a cluster there, but their shared sources read `%cluster_ctarank` and
`%cluster_nctarank` and held `barrier.cluster`, `mapa` and `ld.shared::cluster` for the cross-block reduction of the
split-K builds, outside any `__CUDA_ARCH__` guard. Those are 9.0 instructions; ptxas refuses them for `sm_80`, so on an
A100 `register_native` declined each kernel (one `info` log line) and the slot simply never offered it. Two gates failed on
the A100 as "served none of the shapes" / "never the kernel that served a dispatch", and an FP8 test that assumed a
streaming kernel at 16 rows compared cuBLAS products of two widths instead. A forced candidate that does not exist falls
back to the slot's default without a word, so forcing it did not reveal anything either.

**Rule:** guard every instruction above a kernel's floor in the source (`#if __CUDA_ARCH__ >= 900`, with the degenerate
form below it: a cluster of one block), and when a candidate never serves on a device that meets its floor, check
registration first (`RUST_LOG=info` shows `backend-cuda: this device declined a native kernel` with the ptxas reason)
before any serving or tuning condition.
