// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! The crate's integration tests, linked as one binary rather than one per
//! file: each links the whole dependency tree, so a binary per file
//! multiplied build time and disk for nothing. A test here must not change
//! process-wide state (the current directory, environment variables): the
//! others run beside it. A `Device` other than the default is the exception
//! the chat specs take: the SDK applies it to the whole process, so a spec
//! here must hold on whichever backend the CPU specs leave behind, and one that
//! needs the process's own device runs in a child process or in
//! `resident_models`. `resident_models`, `auto_pipeline`, `depth_pipeline`, `detection_pipeline`, `embedding_pipeline`, `forecast_pipeline`, `ground_pipeline`, `image_pipeline`, `music_pipeline`, `restore_pipeline`, `segment_pipeline`, `text_pipeline`, `text_pipeline_variants`, `transcribe_pipeline`, `tts_pipeline`, `upscale_pipeline`, `video_pipeline`, `vlm_pipeline` keep binaries of their own.

// The fixtures build a Qwen3 (and Qwen3.5) checkpoint, so each exists for the surface whose tests use it.
#[cfg(feature = "study")]
#[path = "../chat_fixture/mod.rs"]
mod chat_fixture;
#[cfg(feature = "text-only")]
#[path = "../common/mod.rs"]
mod common;

mod audio_clip;
mod chat_finetune;
mod chat_finetune_micro_batches;
mod chat_finetune_policy_gradient;
mod chat_finetune_policy_gradient_archs;
mod chat_finetune_score_centred;
mod chat_finetune_qwen35;
mod chat_finetune_qwen35moe;
mod chat_finetune_ricursive;
mod text_ricursive;
mod text_finetune;
mod toy_training;
mod training_records;
mod chat_finetune_data_parallel;
mod chat_full_finetune;
mod chat_full_finetune_ouro;
mod pretrain_documents;
mod edit_qwen4exp;
mod objectives_qwen4exp;
mod chat_full_finetune_policy_gradient;
mod chat_full_finetune_publication;
mod chat_full_finetune_projected;
mod from_scratch;
mod from_scratch_chat;
mod from_scratch_research;
mod pretrain_ranks;
mod pretrain_reshard;
mod pretrain_pipetempo;
mod chat_pipeline;
mod continual_reader;
mod creature;
mod decision_eval;
mod decision_minibatch;
mod decision_persistence;
mod decision_pipeline;
mod decision_promote;
mod decision_promote_laya;
mod decision_train;
mod decision_train_laya;
mod default_seeds_decision;
mod default_seeds_text;
mod document_study;
mod emit_held_out_records;
mod ensemble;
mod improve;
mod model_optimizer;
mod model_pruner;
mod distill_finetune;
mod feedback_finetune;
mod pair_and_distill_data_parallel;
mod preference_finetune;
mod score_long_record_real;
mod score_tokens_qwen35;
mod timeline;

brain_testutil::main!();
