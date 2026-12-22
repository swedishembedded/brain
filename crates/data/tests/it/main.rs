// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! The crate's integration tests, linked as one binary rather than one per
//! file: each links the whole dependency tree, so a binary per file
//! multiplied build time and disk for nothing. A test here must not change
//! process-wide state (the current directory, environment variables): the
//! others run beside it.

mod batch_sources;
mod chat_champion_logprobs;
mod chat_compaction;
mod chat_conversation_encoder;
mod chat_dataset_generic;
mod chat_final_turn_mask;
mod chat_image_parts;
mod chat_loss_spans;
mod chat_packed_answers;
mod chat_rollout_records;
mod chat_rollout_sampled;
mod chat_teacher_context;
mod chat_teacher_scores;
mod chat_sample_encode;
mod chat_session_records;
mod chat_supervised_observations;
mod chat_template_cross_check;
mod clip_tokenizer_parity;
mod deepseek_chat_render;
mod deepseek_tokenizer_parity;
mod imageset_captions_yaml;
mod imageset_pairs;
mod inkling2_chat_render;
mod inkling2_tokenizer_parity;
mod json_constraint_cost;
mod llama_bpe_parity;
mod packed_rows;
mod t5xxl_precompiled_parity;
mod text_records;
mod token_shards;
mod tokenizer_identity_real;
mod umt5_tokenizer_parity;
mod wordpiece_parity;
