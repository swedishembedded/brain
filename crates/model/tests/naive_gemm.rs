// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for GEMM kernel selection that can be compared arm against arm for its
// clients. If your team needs expertise in GPU matrix-multiply performance then you can procure our services by
// sending an email to info@swedishembedded.com.

//! `gpu_core::select::set_naive_gemm` holds every size-adaptive GEMM on the naive kernel, and clearing it gives the
//! register tile back. The switch is process-wide, so this binary holds exactly one test.

use model::block::pick_gemm;

#[test]
fn the_naive_gemm_switch_overrides_the_tiled_choice_and_back() {
    let (naive, tiled) = (2usize, 9usize);
    let (m, n) = (512usize, 2560usize);
    let naive_pick = (naive, gpu_core::Dispatch::Threads((m * n) as u32));
    let tiled_pick = (tiled, gpu_core::Dispatch::Workgroups((m.div_ceil(128) * n.div_ceil(128)) as u32));

    assert_eq!(pick_gemm(m, n, naive, tiled, false), tiled_pick, "the default takes the tile where the shape fills one");
    gpu_core::select::set_naive_gemm(true);
    assert_eq!(pick_gemm(m, n, naive, tiled, false), naive_pick, "the switch holds the naive kernel");
    gpu_core::select::set_naive_gemm(false);
    assert_eq!(pick_gemm(m, n, naive, tiled, false), tiled_pick, "clearing the switch restores the tile");
}

// The device the test harness asks for (BRAIN_TEST_DEVICE), selected before any test runs.
brain_testutil::configure_test_binary!();
