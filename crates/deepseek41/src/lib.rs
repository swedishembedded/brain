// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! DeepSeek V4.1 Flash (`DeepseekV41ForCausalLM`, llama.cpp's `deepseek41`): a decoder with four hyper-connected
//! residual copies, low-rank attention over a sliding window plus a compressed and sparsely indexed history, Engram
//! n-gram tables on two layers, a mixture of fp4 experts with a shared fp8 expert, a three-stage DSpark draft head, and
//! a ViT with a 3x3 aligner.
//!
//! The crate holds the parts of the port that come before any arithmetic. So far, [`config`]: the published
//! `config.json`, typed and strict (an unknown key at any level is refused) and validated for internal consistency
//! (layer roles, source layers, the Engram table sizes its hash layout implies).
//!
//! Nothing here runs the model: there is no forward yet.

pub mod config;

pub use config::{ConfigError, Deepseek41Config};
