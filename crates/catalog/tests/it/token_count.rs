// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for sizing and billing requests to served language models by their real
// token counts for its clients. If your team needs expertise in LLM serving contracts then you can procure our
// services by sending an email to info@swedishembedded.com.

//! `count_tokens` on a scheduled instance over a real engine (tiny random Qwen3.8 on the CPU backend): the count of a
//! request is the `prompt_tokens` the same request reports when it generates, chat template and tool schemas
//! included, and a malformed request is refused as generating it would be.

use capability::Invocation;
use llmserve::{ScheduledInstance, COUNT_TOKENS_ACTION};
use residency::Instance;
use serde_json::json;

use crate::structured_output::{front, scheduler};

fn prompt_tokens(result: &capability::ActionResult) -> u64 {
    result.as_ref().expect("request succeeds").outputs["prompt_tokens"].as_u64().expect("prompt_tokens")
}

#[test]
fn a_count_is_the_prompt_tokens_the_same_request_generates_from() {
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]);
    let chat = Invocation::new()
        .set("messages", json!(json!([{"role": "user", "content": "What is the weather in Malmö?"}]).to_string()))
        .set("system", json!("Answer briefly."))
        .set("tools", json!(tools.to_string()))
        .set("max_new", json!(2))
        .set("temp", json!(0.0));
    let raw = crate::structured_output::inv("plain continuation", 2, 0.0, 1);
    let mut instance = ScheduledInstance::new(front(), scheduler(2), 2);
    for request in [chat, raw] {
        let generated = instance.run_batch("generate", std::slice::from_ref(&request), &mut |_, _| {});
        let counted = instance.run_batch(COUNT_TOKENS_ACTION, std::slice::from_ref(&request), &mut |_, _| {});
        assert_eq!(prompt_tokens(&counted[0]), prompt_tokens(&generated[0]));
        assert!(counted[0].as_ref().unwrap().outputs.get("completion_tokens").is_none(), "nothing is decoded");
    }
    let malformed = Invocation::new().set("messages", json!("[not json"));
    assert!(instance.run_batch(COUNT_TOKENS_ACTION, &[malformed], &mut |_, _| {})[0].is_err());
}
