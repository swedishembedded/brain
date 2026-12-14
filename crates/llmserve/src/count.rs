// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for sizing and billing requests to served language models by their real
// token counts for its clients. If your team needs expertise in LLM serving contracts then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The `count_tokens` action: how many tokens a `generate` request's prompt is, counted by the model's own tokenizer
//! after its own chat template has rendered the request (tool schemas and the generation prompt included), without
//! decoding anything. It takes exactly what `generate` takes, so the number is the `prompt_tokens` the same request
//! would report, and it is answered by the request path's [`Frontend::parse`] alone: no decoder step, no KV pages (a
//! request with images runs the vision tower that turns them into prompt rows, since their rows are part of the count).

use capability::{ActionResult, ActionSpec, Invocation, Outcome};
use serde_json::json;

use crate::Frontend;

/// The action's name. Its outcome's `prompt_tokens` is the count.
pub const COUNT_TOKENS_ACTION: &str = "count_tokens";

/// `specs` with a `count_tokens` action beside their `generate` action, taking every param `generate` takes (a caller
/// sends the request it would generate from, images included). Only a resident whose instance answers through this crate's scheduled
/// instances ([`crate::ScheduledInstance`], [`crate::adapter_registry::AdaptedInstance`]) declares it.
/// `specs` without a `generate` action are returned as they are.
pub fn with_token_count(mut specs: Vec<ActionSpec>) -> Vec<ActionSpec> {
    let Some(generate) = specs.iter().find(|s| s.name == "generate") else { return specs };
    let mut count = generate.clone();
    count.name = COUNT_TOKENS_ACTION.to_string();
    count.summary = "the number of tokens a generate request's prompt is, by this model's tokenizer after its chat template (tool schemas included); nothing is decoded".to_string();
    count.streaming = false;
    count.outputs.clear();
    specs.push(count);
    specs
}

/// Count each request's prompt with `front`. A request cancelled before it is read is answered with its cancellation;
/// one the front end cannot render (a malformed message, a template error) with that error.
pub fn count_tokens_batch<F: Frontend + ?Sized>(front: &F, invs: &[Invocation]) -> Vec<ActionResult> {
    invs.iter().map(|inv| count_one(front, inv)).collect()
}

fn count_one<F: Frontend + ?Sized>(front: &F, inv: &Invocation) -> ActionResult {
    inv.cancel.check()?;
    let parsed = front.parse(inv)?;
    Ok(Outcome::new().set("prompt_tokens", json!(parsed.ids.len())))
}
