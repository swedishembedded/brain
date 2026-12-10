// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The crate's integration tests, linked as one binary.
//!
//! Fixtures (`tests/fixtures/`), from `Qwen/Qwen4-35B-A3B` at revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`
//! (Apache-2.0): `config.json`, the release's own file, byte for byte.

mod config;

brain_testutil::main!();
