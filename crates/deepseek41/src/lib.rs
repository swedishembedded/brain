// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! DeepSeek V4.1 Flash (`DeepseekV41ForCausalLM`, llama.cpp's `deepseek41`): a decoder with four hyper-connected
//! residual copies, low-rank attention over a sliding window plus a compressed and sparsely indexed history, Engram
//! n-gram tables on two layers, a mixture of fp4 experts with a shared fp8 expert, a three-stage DSpark draft head, and
//! a ViT with a 3x3 aligner.
//!
//! The crate holds the parts of the port that come before any arithmetic:
//!
//! - [`config`]: the published `config.json`, typed and strict (an unknown key at any level is refused) and validated
//!   for internal consistency (layer roles, source layers, the Engram table sizes its hash layout implies);
//! - [`manifest`]: every tensor the configuration implies, with its stored dtype and shape, its storage encoding
//!   (`checkpoint::packed::QuantEncoding`), its role and the layer it belongs to;
//! - [`index`]: the release's `model.safetensors.index.json`, two-way coverage of the manifest against it, the byte
//!   total, and the per-shard header check (dtype and shape of every tensor a shard holds);
//! - [`encoding`]: the conversation encoding (messages, tools, images, thinking mode and the numeric reasoning effort
//!   to prompt text), a port of the release's `encoding/encoding.py`;
//! - [`reply`]: a generated reply read back into reasoning, content and DSML tool calls, strictly or streaming;
//! - [`weights`]: a checkpoint loaded through the manifest (two-way coverage, stored dtype and shape checked, decoded
//!   by the manifest's encodings);
//! - [`forward`]: the text forward wired from the shared `model` operations, prefill and single-token decode with
//!   their caches, every stage tapped under the reference goldens' names;
//! - [`train`]: LoRA / QLoRA training over the frozen weights as stored, layer-streamed with recompute, on the shared
//!   adapter runtime, optimiser, head loss and backward ops; and direct weight edits on the same passes
//!   (`train::edit`: the model as `model::editing::Editable`, edits held as f32 overlays);
//! - [`serve`]: the forward behind the shared continuous-batching scheduler (`model::serve::PagedDecoder`);
//! - [`ep`]: expert parallelism for that forward, the arrangement priced by the shared planner and the routed experts
//!   placed over the ranks of a job by the device memory each has.

pub mod config;
pub mod encoding;
pub mod ep;
pub mod forward;
pub mod index;
pub mod manifest;
pub mod reply;
pub mod serve;
pub mod weights;

pub use config::{ConfigError, Deepseek41Config};
pub use forward::train;
pub use index::CheckpointIndex;
pub use manifest::{Manifest, Parameter, Role, Site, StoredDtype, StoredTensor};
