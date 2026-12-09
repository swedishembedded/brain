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
//!   `release_*` tests check it against the real files when the release is in the model store;
//! - `encoding/`: the release's five encoding goldens (`encoding/tests/test_{input,output}_N`) byte for byte, and
//!   `reference.json`, what the release's `encoding.py` and `tokenizer.json` return for further conversations,
//!   completions and texts (`tools/goldens/deepseek41_encoding_reference.py`, which records the sha256 of each file it
//!   read).

mod config;
mod edit;
mod edit_real;
mod encoding;
mod forward;
mod forward_ep;
mod forward_real;
mod fixture;
mod index;
mod manifest;
mod products_real;
mod reply;
mod serve;
mod serve_conformance;
mod tokenize;
mod train;
mod train_real;

brain_testutil::main!();
