// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! The crate's integration tests, linked as one binary rather than one per
//! file: each links the whole dependency tree, so a binary per file
//! multiplied build time and disk for nothing. A test here must not change
//! process-wide state (the current directory, environment variables): the
//! others run beside it.

mod cross_loop_memory;
mod decode;
mod exit_entropy;
mod exit_rule;
mod forward;
mod grad_accumulation;
mod hf_fixture;
mod layer_streamed;
mod loop_forcing;
mod loop_transitions;
mod optimizer_state;
mod param_roles;
mod parity;
mod recompute;
mod serve;
mod streamed_construction;
