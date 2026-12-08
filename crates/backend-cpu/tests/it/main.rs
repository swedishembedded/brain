// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! The crate's integration tests, linked as one binary rather than one per
//! file: each links the whole dependency tree, so a binary per file
//! multiplied build time and disk for nothing. A test here must not change
//! process-wide state (the current directory, environment variables): the
//! others run beside it.

mod binding_offset_alignment;
mod checked_dispatch;
mod conv_batch;
mod fast_paths;
mod global_pool;
mod host_gemm;
mod lazy_jit;
mod matmul_family_native_fastpath;
mod roofline;
