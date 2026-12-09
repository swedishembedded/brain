// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Autoregressive sampling from a trained GPT (temperature + top-k), the
//! generation half of nanogpt's sampler.

use data::rng::Rng;
use data::sample::sample_logits;

use crate::model::Gpt;

/// Generate `max_new` tokens continuing `prompt`. Context is cropped to the
/// model's block size. `temperature <= 0` selects greedy argmax; `top_k = 0`
/// disables top-k filtering.
pub fn generate(
    model: &Gpt,
    prompt: &[u32],
    max_new: usize,
    temperature: f32,
    top_k: usize,
    rng: &mut Rng,
    on_token: &mut dyn FnMut(usize, u32) -> bool,
) -> Vec<u32> {
    let block = model.cfg.block_size as usize;
    let vocab = model.cfg.vocab as usize;
    let mut ctx: Vec<u32> = prompt.to_vec();
    let mut out = Vec::with_capacity(max_new);

    for _ in 0..max_new {
        let window: Vec<u32> = if ctx.len() > block {
            ctx[ctx.len() - block..].to_vec()
        } else {
            ctx.clone()
        };
        let logits = model.logits_all(&window);
        // last position's vocab logits
        let last = &logits[logits.len() - vocab..];
        let next = sample_logits(last, temperature, top_k, rng);
        ctx.push(next);
        out.push(next);
        if !on_token(out.len() - 1, next) {
            break;
        }
    }
    out
}

/// KV-cache generation: the O(T) fast path. Feeds the prompt through the
/// incremental `step` (filling the cache), then samples one token per `step`
/// instead of re-running the whole context each time. Produces the same tokens
/// as [`generate`] for greedy decoding (the cache is algebraically exact). GPT's
/// head is the **tied** token-embedding table `tok.weight` (`[vocab, d_model]`, no bias);
/// it is applied on the host to the final-LayerNorm hidden state returned by `step`.
pub fn generate_kv(
    model: &Gpt,
    prompt: &[u32],
    max_new: usize,
    temperature: f32,
    top_k: usize,
    rng: &mut Rng,
    on_token: &mut dyn FnMut(usize, u32) -> bool,
) -> Vec<u32> {
    let vocab = model.cfg.vocab as usize;
    let d = model.cfg.d_model as usize;
    let head = model.read_weight("tok.weight"); // [vocab, d], the tied head, no bias
    let logits_of = |hidden: &[f32]| -> Vec<f32> {
        (0..vocab)
            .map(|o| head[o * d..o * d + d].iter().zip(hidden).map(|(a, b)| a * b).sum())
            .collect()
    };
    model.reset_cache();
    let mut out = Vec::with_capacity(max_new);
    // Feed the prompt; the hidden after the last prompt token gives the first
    // next-token distribution. (Empty prompt -> seed a single id 0.)
    let mut hidden = Vec::new();
    let seed_prompt: &[u32] = if prompt.is_empty() { &[0] } else { prompt };
    for &t in seed_prompt {
        hidden = model.step(t);
    }
    for _ in 0..max_new {
        let next = sample_logits(&logits_of(&hidden), temperature, top_k, rng);
        out.push(next);
        if !on_token(out.len() - 1, next) {
            break;
        }
        hidden = model.step(next);
    }
    out
}
