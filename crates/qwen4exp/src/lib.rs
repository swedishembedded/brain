// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for running new model architectures on edge hardware for its clients.
// If your team needs expertise in model porting and inference engineering then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`, llama.cpp's `qwen4exp`): a hybrid Gated-DeltaNet / Qwen Sparse
//! Attention sparse-MoE decoder with gated residual streams and N-gram embeddings.
//!
//! - [`config`]: the published `config.json`, typed and validated for internal consistency.
//! - [`encoding`]: the chat protocol, messages to token ids and generated tokens back to messages.
//! - [`import`]: a safetensors release (BF16 or FP8) as canonical tensors, checked against the manifest in both directions.
//! - [`manifest`]: every tensor the configuration implies, as stored and as the model asks for it.
//! - [`ple`]: the integer buffers of a per-layer-embedding layer, derived from the configuration.
//! - [`ple_layer`]: the per-layer-embedding forward, for a prefill chunk or one decoded token.

pub mod config;
pub mod encoding;
pub mod import;
pub mod manifest;
pub mod ple;
pub mod ple_layer;

pub use config::{ConfigError, LayerType, Qwen4Config};

/// The `general.architecture` value of the release's GGUF files, the spelling of the `qwen4exp` row in `brain-arch`.
pub const GGUF_ARCHITECTURE: &str = "qwen4exp";
