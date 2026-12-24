// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for multi-tenant LLM serving whose shared caches cannot be used to learn
// what another customer sent, for its clients. If your team needs expertise in tenant isolation of inference
// servers then you can procure our services by sending an email to info@swedishembedded.com.

//! Spec: the scope the serving surface stamps on a request (`Invocation::scope`, the caller the fair-share order tells
//! apart) is the request's security domain in the scheduler, so a prefix cached for one caller is never offered to
//! another. An unnamed caller (an empty scope) is the shared domain, as it was before domains existed.

use capability::Invocation;
use data::qwen_chat::TemplateFlavor;
use data::qwen_tokenizer::QwenBpe;
use llmserve::{run_batch_scheduled, Frontend, ParsedRequest};
use model::paged::{BlockAllocator, KvDomain};
use model::serve::{AdapterId, SampleParams, Scheduler};
use qwen3::chat::ToolChoice;
use residency::AdapterIdentity;

use crate::common;
use common::{tokenizer, Toy};

/// A base-model front end: every request is the same prompt.
struct Plain {
    tok: QwenBpe,
}

impl Frontend for Plain {
    fn tok(&self) -> &QwenBpe {
        &self.tok
    }
    fn stop(&self) -> &[u32] {
        &[]
    }
    fn label(&self) -> &str {
        "plain"
    }
    fn parse(&self, _inv: &Invocation) -> Result<ParsedRequest, String> {
        Ok(ParsedRequest {
            ids: (0..6).collect(),
            max_new: Some(2),
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            sampler: SampleParams::greedy(),
            seed: 0,
            stops: Vec::new(),
            tool_choice: ToolChoice::Auto,
            flavor: TemplateFlavor::default(),
            thinking_open: false,
            raw: true,
            prefill_len: 0,
            history: None,
        })
    }
    fn route(&self, _inv: &Invocation) -> Result<Option<(AdapterId, AdapterIdentity)>, String> {
        Ok(None)
    }
}

fn as_caller(scope: &str) -> Invocation {
    Invocation { scope: scope.to_string(), ..Invocation::new() }
}

#[test]
fn a_callers_scope_is_its_requests_security_domain() {
    let mut sched = Scheduler::new(Toy::new(BlockAllocator::new(128, 8), 0), 4);
    let callers = ["alice", "bob", "alice", ""].map(as_caller);
    for result in run_batch_scheduled(&mut sched, &Plain { tok: tokenizer() }, &callers, &mut |_, _| {}) {
        result.expect("served");
    }
    let mut domains = sched.decoder_mut().prefilled_domains.clone();
    // Requests start in arrival order here, one slot each.
    let [alice, bob, alice_again, anonymous] = [domains.remove(0), domains.remove(0), domains.remove(0), domains.remove(0)];
    assert_eq!(alice, alice_again, "one caller is one domain");
    assert_ne!(alice, bob, "two callers are two");
    assert_eq!(anonymous, KvDomain::SHARED, "an unnamed caller is the shared domain");
    assert_ne!(alice, KvDomain::SHARED);
}
