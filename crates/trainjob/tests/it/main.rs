// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training services that run a fine-tune beside
// the models being served on the same cards, for its clients. If your team needs
// expertise in scheduling training and serving on shared accelerators, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The training service end to end on the CPU backend: a real `qwen35` base at toy width in a model
//! store, a real executor, real runs.

#[path = "../../../sdk/tests/chat_fixture/common.rs"]
mod fixture;

#[cfg(target_os = "linux")]
mod dbus;
mod cards;
mod consolidate;
mod create;
mod device_oom;
mod dryrun;
mod fleet;
mod observe;
mod full_cards;
mod door;
mod http;
mod pretrain;
mod resume;
mod run;
mod schedule;
mod speech;
mod stream;
mod full_stream;
mod support;
mod text_records;

// The device the test harness asks for (BRAIN_TEST_DEVICE), selected before any test runs.
brain_testutil::configure_test_binary!();
