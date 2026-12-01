// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The crate's integration tests, linked as one binary.
//!
//! Fixture (`tests/fixtures/config.json`): the `config.json` of `deepseek-ai/DeepSeek-V4.1-Flash-1017` at revision
//! `08c8657f02291e11b6f6b63e0e16014f8e748518` (MIT), byte for byte.

mod config;
mod fixture;

brain_testutil::configure_test_binary!();
