// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for running new model architectures on edge hardware for its clients.
// If your team needs expertise in model porting and inference engineering then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`, llama.cpp's `qwen4exp`): a hybrid Gated-DeltaNet / Qwen Sparse
//! Attention sparse-MoE decoder with gated residual streams and N-gram embeddings.
//!
//! - [`config`]: the published `config.json`, typed and validated for internal consistency.
//! - [`device`]: the text decoder with every stage a kernel on one device, weights and state resident.
//! - [`device_train`]: LoRA and full fine-tuning on a device, the host trainer's math as kernels (layer streaming too).
//! - [`edit_seams`]: the text decoder as a direct-edit target (`model::editing::Editable`) over its four residual streams.
//! - [`encoding`]: the chat protocol, messages to token ids and generated tokens back to messages.
//! - [`gguf`]: the official GGUF release (text model), served in the encoding it is stored in.
//! - [`import`]: a safetensors release (BF16 or FP8) as canonical tensors, checked against the manifest in both directions.
//! - [`manifest`]: every tensor the configuration implies, as stored and as the model asks for it.
//! - [`model`]: the text decoder, token ids to logits, for a prefill chunk or one decoded token.
//! - [`mtp`]: the multi-token-prediction head and the speculative decode it drafts for.
//! - [`layer`]: one decoder layer and the per-sequence state it carries.
//! - [`ple`]: the integer buffers of a per-layer-embedding layer, derived from the configuration.
//! - [`ple_layer`]: the per-layer-embedding forward, for a prefill chunk or one decoded token.
//! - [`serve`]: the device forward as a paged serving engine: chunked prefill, decode, snapshot prefix reuse.
//! - [`trace`]: a forward's intermediate tensors under the reference's module paths.
//! - [`train`]: LoRA and full fine-tuning of the text decoder, one host implementation generic over the float type.
//! - [`vision`]: images and video: the vision tower, placeholder expansion, three-axis positions and the row splice.
//! - [`weights`]: where the forward reads its parameters, decoded per use.

pub mod config;
pub mod cost;
pub mod device;
pub mod device_train;
pub mod placement;
pub mod edit_seams;
pub mod encoding;
mod gdn_layer;
pub mod gguf;
pub mod import;
pub mod layer;
pub mod manifest;
pub mod model;
pub mod mtp;
mod moe_layer;
pub mod ple;
pub mod ple_layer;
mod qsa_layer;
pub mod serve;
pub mod trace;
pub mod train;
pub mod vision;
pub mod weights;

pub use config::{ConfigError, LayerType, Qwen4Config};
pub use model::{Qwen4Model, Qwen4State};

/// The `general.architecture` value of the release's GGUF files, the spelling of the `qwen4exp` row in `brain-arch`.
pub const GGUF_ARCHITECTURE: &str = "qwen4exp";
