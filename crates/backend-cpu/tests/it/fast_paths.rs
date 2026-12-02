// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for CPU kernels whose results do not depend on the shape of a dispatch for
// its clients. If your team needs expertise in CPU back ends for accelerator kernels then you can procure our
// services by sending an email to info@swedishembedded.com.

//! A CPU backend built with its fast paths off keeps every kernel on the JIT and reports no native int8 tier; with
//! them on it offers the native int8 GEMM wherever the host has a vector tier.

use backend_api::arch::TierLevel;
use backend_api::{Backend, DType};
use backend_cpu::CpuBackend;

fn int8_tier(fast_paths: bool) -> TierLevel {
    CpuBackend::with_options(&[], false, fast_paths).caps().arch.tier(DType::I8).level
}

#[test]
fn the_native_int8_tier_follows_the_fast_path_option() {
    assert_eq!(int8_tier(false), TierLevel::Absent);
    if cfg!(target_arch = "x86_64") && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        assert_eq!(int8_tier(true), TierLevel::Native);
    }
}
