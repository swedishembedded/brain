// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! The crate's integration tests, linked as one binary rather than one per
//! file: each links the whole dependency tree, so a binary per file
//! multiplied build time and disk for nothing. A test here must not change
//! process-wide state (the current directory, environment variables): the
//! others run beside it.

mod kernels;
mod kf_parity;
mod mv_parity;
mod t0_param_layout;
mod t5_parity;
mod timing;
mod streamed_load;

/// The converted `chronos2.safetensors` the run named with `--input chronos2-weights=PATH`; absent, the test skips.
fn weights() -> Option<String> {
    brain_testutil::require_input("chronos2-weights").map(|p| p.to_string_lossy().into_owned())
}

brain_testutil::main!();
