// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Deterministic fresh-weight init for tests and cold starts: the Qwen3.5 family's one rule
//! ([`model::gdn_mixer::init_params`]) over this decoder's parameter list. RMSNorm gains start at `1.0`, the
//! applied multiplier (the checkpoint's `1 + w` convention is an import-time fold, `crate::import`).

use std::collections::HashMap;

use crate::config::Qwen35Config;

/// Every tensor of `cfg`'s parameter list, fresh ([`model::gdn_mixer::init_params`], the family's one init).
pub fn init_weights(cfg: &Qwen35Config, seed: u64) -> HashMap<String, Vec<f32>> {
    model::gdn_mixer::init_params(cfg.param_list(), seed)
}

/// Like [`init_weights`] but ONLY the `.lora_a`/`.lora_b` adapter tensors, every base tensor skipped
/// ([`model::adapter::device::init_adapters`]): a real-weight LoRA run merges real weights into this map, so a
/// second full-size random base copy is never allocated.
pub fn init_lora_only(cfg: &Qwen35Config, seed: u64) -> HashMap<String, Vec<f32>> {
    model::adapter::device::init_adapters(cfg.param_list(), seed, 0.02)
}
