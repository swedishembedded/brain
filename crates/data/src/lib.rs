// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! brain's data layer: tokenizers, dataset generators, on-disk formats, and
//! batching — a self-contained pure-Rust port of nanogpt's data pipeline.
//!
//! Datasets (mirroring nanogpt) are produced by [`prepare`] into a directory:
//! - **char-level** (`shakespeare`, `calculator`, `reverser`, `wordcalc`):
//!   `train.bin`/`val.bin` (`u16`), `meta.json` (vocab), `input.txt`.
//! - **bpe** (`gpt`): `train.bin`/`val.bin` (GPT-2 `u16` ids), `input.txt`.
//! - **timeseries**: `train.f32`/`val.f32` (raw `f32`), `meta.json` (shape).
//!
//! Training reads a split back with [`loader::TokenDataset`] (token tasks) or
//! [`binio::read_f32_bin`] (time series).

pub mod base64;
pub mod binio;
pub mod chat;
pub mod engram_vocab;
pub mod chat_media;
pub mod chat_rollout;
pub mod chat_template;
pub mod feedback;
pub mod preference;
pub mod prompting;
pub mod pyjson;
pub mod toolcall;
pub mod bpe;
pub mod bytebpe;
pub mod clip_bpe;
// Positioned file reads (`checkpoint::pio`) exist on native targets only, so the on-disk
// datasets built on them (episodes, vision shards) and their writers are native.
#[cfg(not(target_arch = "wasm32"))]
pub mod episode;
pub mod fim;
pub mod generation;
pub mod hf_pretok;
pub mod imageset;
pub mod llama_bpe;
pub mod loader;
pub mod mlm;
pub mod message_scan;
pub mod dsml_scan;
pub mod packing;
pub mod qwen_chat;
pub mod qwen_tokenizer;
pub mod replay;
pub mod rng;
pub mod special_match;
pub mod sample;
pub mod text_record;
pub mod tokenizer;
pub mod tokenizer_identity;
pub mod unigram;
pub mod wordpiece;
#[cfg(not(target_arch = "wasm32"))]
pub mod videoset;
#[cfg(not(target_arch = "wasm32"))]
pub mod vision;

// Dataset generators (one module per source), ported 1:1 from
// `scratchpad/reference/nanogpt/data_generators/*.py`, except `gen_clips`
// (net-new: procedural video clips for the wan LoRA finetune gates).
pub mod gen_calculator;
pub mod gen_clips;
pub mod gen_detect;
#[cfg(not(target_arch = "wasm32"))]
pub mod gen_pong;
pub mod gen_reverser;
pub mod gen_timeseries;
pub mod gen_tts;
pub mod gen_wordcalc;

pub mod prepare;

pub use prepare::{prepare, Dataset};
pub use tokenizer::{CharTokenizer, Tokenizer};
