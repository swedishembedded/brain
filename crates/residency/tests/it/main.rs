// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! The crate's integration tests, linked as one binary rather than one per
//! file: each links the whole dependency tree, so a binary per file
//! multiplied build time and disk for nothing. A test here must not change
//! process-wide state (the current directory, environment variables): the
//! others run beside it.

mod activation;
mod admission;
mod fairness_model;
mod host_exchange_model;
mod hosted_adapter_model;
mod hosted_multi_model;
mod hosted_tier_model;
mod late_join_model;
mod plan;
mod recovery;
mod retired_models;
mod sibling_models;
mod supervision;
mod supervisor_model;
mod workload_cards;

// The device the test harness asks for (BRAIN_TEST_DEVICE), selected before any test runs.
brain_testutil::configure_test_binary!();
