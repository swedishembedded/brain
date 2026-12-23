// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Qwen3.5-35B-A3B: a hybrid Gated-DeltaNet / GQA sparse-MoE decoder
//! Transformer, forward + backprop as native WGSL compute kernels.
//!
//! See `crates/qwen35moe/src/config.rs` for the architecture summary.
//! Built against the real `Qwen/Qwen3.5-35B-A3B` checkpoint's
//! `config.json`/`modeling_qwen3_5_moe.py`.

pub mod caps;
pub mod config;
pub mod finetune;
pub mod gguf_load;
pub mod hf_source;
pub mod import;
pub mod init;
mod lora_sites;
pub mod model;
pub mod nvfp4;
pub mod q8;
pub mod sample;
pub mod serve;
pub mod shard;
pub mod spec;
pub mod surgery;
pub mod vl;

pub use config::{LayerType, Qwen35Config};
pub use model::Qwen35;
