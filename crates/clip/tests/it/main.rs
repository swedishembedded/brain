// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! The crate's integration tests, linked as one binary rather than one per
//! file: each links the whole dependency tree, so a binary per file
//! multiplied build time and disk for nothing. A test here must not change
//! process-wide state (the current directory, environment variables): the
//! others run beside it; `deepseek_ocr_real` keeps a binary of its own. The
//! binary is its own harness (`brain_testutil::main!`), so `-- --device gpu0`
//! runs the GPU half of the device matrices here.

mod forward_pins;
mod parity;
mod recompute;
mod serving;
mod siglip_real;
mod train;
mod vision;
mod vision_kernel_ids;
mod vision_serving;

brain_testutil::main!();
