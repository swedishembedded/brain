// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The crate's integration tests, linked as one binary.
//!
//! Fixtures (`tests/fixtures/`), from `Qwen/Qwen4-35B-A3B` at revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`
//! (Apache-2.0): `config.json`, the release's own file, byte for byte.
//! `bf16-tensors.tsv` lists every tensor of that revision's safetensors headers (name, dtype, shape), and
//! `fp8-tensors.tsv` the same for `Qwen/Qwen4-35B-A3B-FP8` at revision `96ea0a8503cae69ab63ba4710bce595e50d2998e`;
//! runs of names that differ only in an index are written once as `{lo..hi}` or `{a,b,c}`. `ple-buffers.json` holds
//! the three `I64` buffers of the first PLE layer read from the BF16 release's last shard. `llama-oracle-prompts/`
//! holds the three chat prompts `device/real_gguf.rs` runs against llama.cpp, rendered by the release's own encoder.

mod config;
mod device;
mod device_train;
mod edit_seams;
mod encoding;
mod export_fp8;
mod finetune;
mod gated_residual;
mod gguf;
mod import;
mod manifest;
mod model;
mod mtp;
mod ple;
mod ple_layer;
mod qsa;
mod real_edit;
mod real_slice;
mod real_train;
mod support;
mod train;
mod vision;

brain_testutil::main!();
