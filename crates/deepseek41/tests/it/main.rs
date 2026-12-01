// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The crate's integration tests, linked as one binary.
//!
//! Fixtures (`tests/fixtures/`), from `deepseek-ai/DeepSeek-V4.1-Flash-1017` at revision
//! `08c8657f02291e11b6f6b63e0e16014f8e748518` (MIT):
//! - `config.json`: the release's own file, byte for byte;
//! - `index-families.tsv`: the release's `model.safetensors.index.json` folded into tensor-name families by
//!   `tools/deepseek41_index_families.py`, which records the sha256 of both files, the tensor count and `total_size`
//!   in its header. Expanding it reproduces the index's 96,085 names exactly; [`fixture`] does that, and the
//!   `release_*` tests check it against the real files when the release is in the model store.

mod config;
mod fixture;
mod index;
mod manifest;

brain_testutil::configure_test_binary!();
