// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for running inference kernels at
// full speed on whatever host CPU a deployment lands on for its clients. If
// your team needs expertise in SIMD dispatch on x86 and Arm then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The host instruction-set probes every native fast path dispatches on: the
//! x86 AVX2 / AVX-512 / AVX-512-VNNI tiers and the AArch64 NEON / dot-product
//! ones, each a cached runtime detection with a `false` off its architecture.

/// True iff the host can run the AVX2 fast path.
#[inline]
pub fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// True iff the host can run the AVX-512 fast path (F + VL + DQ - the subset
/// the microkernels gated on this actually use; FMA is implied by `avx512f`).
/// Mirrors [`avx2_available`]'s exact runtime-detection shape, one tier up.
///
/// HONESTY NOTE for whoever next touches this: the machine this tier was
/// written and tested on (`/proc/cpuinfo` confirms an Intel Core Ultra 7
/// 155H, "Meteor Lake") does NOT implement AVX-512 at all - Intel disabled it
/// on this generation's client parts. That means `avx512_available()` always
/// returns `false` here, so every AVX-512 microkernel gated behind it is
/// exercised by NEITHER the correctness tests NOR any benchmark run on this
/// box - only compiled (via `#[target_feature(enable = "avx512f")]`, which
/// compiles unconditionally regardless of the host) and shape-checked. The
/// tests that cover those microkernels say so explicitly (they print and
/// skip, not silently pass) rather than claiming a verification that did not
/// happen. Do not remove this note or make it sound verified without an
/// actual AVX-512 host run.
#[inline]
pub fn avx512_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512dq")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// True iff the host has AVX-512 VNNI (`VPDPBUSD` et al - a dedicated
/// int8-dot-product-accumulate instruction, one cycle vs AVX2's
/// maddubs+madd two-step) - `kernel-performance.md` M8.12. A SEPARATE probe
/// from [`avx512_available`], not folded into [`IsaTier`]: VNNI is its own
/// CPUID leaf, orthogonal to plain AVX-512F/VL/DQ (a device can have one
/// without the other), and this engine's only int8 kernel family is a
/// different function tree from the f32 GEMM `IsaTier` already dispatches -
/// see `fast_ops::matmul_i8_dyn`'s own VNNI tier check.
///
/// UNVALIDATED ON THIS BOX, same honesty note as [`avx512_available`]: this
/// machine (Core Ultra 7 155H / Meteor Lake) has no AVX-512 of any kind -
/// confirmed directly against `/proc/cpuinfo`'s `flags` line, which lists
/// `avx_vnni` (the VEX-encoded, non-AVX-512 VNNI extension - a DIFFERENT
/// CPUID bit this function does not probe) but no `avx512*` bit at all. So
/// this always returns `false` here; the AVX-512-VNNI microkernel it gates
/// is compiled and shape-tested only, never execution-verified - see
/// `fast_ops::matmul_i8_dyn`'s own test for the `skip_unvalidated_capability`
/// call that says so at test time, not just here.
#[inline]
pub fn avx512_vnni_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        avx512_available() && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// The ISA tier a hot loop should dispatch at: `avx512_available()` beats
/// `avx2_available()` beats scalar, exactly the priority every avx512-then-avx2
/// if-ladder in this crate already encoded. [`avx2_available`] and
/// [`avx512_available`] each cache their own CPUID probe inside
/// `std::is_x86_feature_detected!`, so this enum does not save a probe - it
/// collapses the two-function ladder that per-row/per-chunk call sites were
/// re-walking on every iteration into one value, so it can be resolved once
/// (see [`isa_tier`]) and reused for the rest of that call.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IsaTier {
    Scalar,
    Avx2,
    Avx512,
}

/// Resolve [`IsaTier`] once per process via a `OnceLock`. Call this ONCE at
/// the top of a hot-loop function (before the loop/closure, never inside it)
/// and branch on the returned value, instead of re-calling
/// `avx512_available()`/`avx2_available()` per row.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn isa_tier() -> IsaTier {
    static TIER: std::sync::OnceLock<IsaTier> = std::sync::OnceLock::new();
    *TIER.get_or_init(|| {
        if avx512_available() {
            IsaTier::Avx512
        } else if avx2_available() {
            IsaTier::Avx2
        } else {
            IsaTier::Scalar
        }
    })
}

/// True iff the host has plain NEON (`kernel-performance.md` M8.13) -
/// baseline on every AArch64 core (NEON is mandatory in the AArch64 spec,
/// unlike x86's optional AVX tiers), so this is really "is this an AArch64
/// host at all", kept as its own probe for symmetry with
/// [`neon_dotprod_available`] rather than a hardcoded `cfg!` check at every
/// call site.
#[inline]
pub fn neon_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// True iff the host has ARMv8.2-A NEON dot-product (`SDOT`/`UDOT`,
/// `vdotq_s32` et al) - a dedicated 4-lane int8 dot-accumulate instruction,
/// the NEON analogue of AVX2's maddubs+madd / AVX-512-VNNI's `dpbusd`. See
/// `fast_ops::dot32_i8_neon`'s own doc for the kernel this gates.
///
/// Compiled and exercised on aarch64 (NVIDIA Grace, which has the extension):
/// `fast_ops::tests::neon_int8_dot_matches_scalar_on_sign_corners` runs the
/// kernel this gates against the scalar oracle. Always `false` off aarch64.
#[inline]
pub fn neon_dotprod_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}
