// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Autoregressive sampling from a [`Qwen35`] over its single-sequence
//! incremental decode path ([`Qwen35::step`], P11b). Mirrors
//! `qwen3::sample`'s structure (same temperature/top-k/top-p contract), since
//! `Qwen35::step`'s return contract was built to match `qwen3::Qwen::step`'s
//! byte-for-byte. The draw is `qwen3vl::sample::sample_logits`, the one
//! implementation `qwen35::sample` uses too.
//!
//! Feeds the WHOLE prompt through [`Qwen35::step`] one token at a time
//! (rather than a fast batched prefill-into-cache path): correctness-first
//! for this pass, matching every other qwen35moe decode primitive landed so
//! far -- a batched prefill fast path is
//! the same deferred performance work `qwen35moe::serve::Engine`'s own
//! per-token prefill loop names.

use data::rng::Rng;

use qwen3vl::sample::sample_logits;

use crate::model::Qwen35;

/// Generate `max_new` tokens continuing `prompt` via [`Qwen35::step`].
/// `temperature <= 0` is greedy; `top_k = 0` disables top-k; `top_p` in
/// `(0,1)` enables nucleus filtering. Stops early at any id in `eos`.
///
/// Each step's logits come from the resident head on the device
/// ([`Qwen35::head_logits`]), whatever tier it is held in: only the `[vocab]`
/// row is read back, and no host copy of the head is made.
#[allow(clippy::too_many_arguments)]
pub fn generate_kv(model: &Qwen35, prompt: &[u32], max_new: usize, temperature: f32, top_k: usize, top_p: f32, eos: &[u32], rng: &mut Rng) -> Vec<u32> {
    generate_kv_stream(model, prompt, max_new, temperature, top_k, top_p, eos, rng, &mut |_, _| true)
}

/// [`generate_kv`] with a per-token callback: `on_token(index, token)` fires as
/// each token is accepted (before the next decode step), giving callers a true
/// streaming timeline (TTFT/ITL) without re-implementing the decode loop.
/// Returning `false` from `on_token` stops generation early (the token is kept),
/// letting callers honour cancellation or stop-strings (`eos` is a stop-id SET,
/// an empty slice disables the check).
#[allow(clippy::too_many_arguments)]
pub fn generate_kv_stream(
    model: &Qwen35,
    prompt: &[u32],
    max_new: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    eos: &[u32],
    rng: &mut Rng,
    on_token: &mut dyn FnMut(usize, u32) -> bool,
) -> Vec<u32> {
    model.reset_decode_cache();
    let seed_prompt: &[u32] = if prompt.is_empty() { &[0] } else { prompt };
    let mut hidden = Vec::new();
    for &tok in seed_prompt {
        hidden = model.step(tok);
    }

    let mut out = Vec::with_capacity(max_new);
    for _ in 0..max_new {
        let next = sample_logits(&model.head_logits(&hidden), temperature, top_k, top_p, rng);
        if eos.contains(&next) {
            break;
        }
        out.push(next);
        if !on_token(out.len() - 1, next) {
            break; // caller asked to stop (cancellation / stop-string)
        }
        hidden = model.step(next);
    }
    out
}
