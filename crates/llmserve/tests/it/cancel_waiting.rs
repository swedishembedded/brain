// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements LLM serving that stops spending the card on requests nobody is waiting for, for its
// clients. If your team needs expertise in cancellation and load shedding of inference services, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: a request whose client has gone is concluded at once whatever stage it is in. One that has not started
//! decoding (it waits for a slot, or its prompt is still being read) used to be looked at again only once it produced a
//! token, so an abandoned prompt was read in whole before the cancellation was seen.

use capability::{CancelToken, Invocation};
use data::qwen_chat::TemplateFlavor;
use data::qwen_tokenizer::QwenBpe;
use llmserve::{run_open_scheduled, Frontend, ParsedRequest};
use model::paged::BlockAllocator;
use model::serve::{SampleParams, Scheduler};
use qwen3::chat::ToolChoice;
use residency::model::JobFeed;
use serde_json::json;

use crate::common;
use common::{tokenizer, Toy};

struct Front {
    tok: QwenBpe,
}

impl Frontend for Front {
    fn tok(&self) -> &QwenBpe {
        &self.tok
    }
    fn stop(&self) -> &[u32] {
        &[]
    }
    fn label(&self) -> &str {
        "toy"
    }
    fn parse(&self, inv: &Invocation) -> Result<ParsedRequest, String> {
        Ok(ParsedRequest {
            ids: vec![1, 2, 3, 4],
            max_new: inv.get_i64("max_new").map(|n| n as usize),
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            sampler: SampleParams::greedy(),
            seed: 1,
            stops: Vec::new(),
            tool_choice: ToolChoice::Auto,
            flavor: TemplateFlavor::default(),
            thinking_open: false,
            raw: true,
            prefill_len: 0,
            history: None,
        })
    }
}

/// Records the order in which jobs are answered; takes nothing late.
struct Order(Vec<usize>);

impl JobFeed for Order {
    fn take(&mut self, _max: usize) -> Vec<Invocation> {
        Vec::new()
    }
    fn finish(&mut self, index: usize, _result: capability::ActionResult) {
        self.0.push(index);
    }
    fn close(&mut self) -> bool {
        true
    }
}

#[test]
fn a_cancelled_request_waiting_for_a_slot_is_answered_before_the_running_ones_finish() {
    // One slot: the third request waits for it while the first decodes 40 tokens and the second waits too.
    let long = || Invocation::new().set("max_new", json!(40)).set("ignore_eos", json!(true));
    let abandoned = CancelToken::armed();
    let mut waiting = long();
    waiting.cancel = abandoned.clone();
    let invs = vec![long(), long(), waiting];
    let front = Front { tok: tokenizer() };
    let mut sched = Scheduler::new(Toy::new(BlockAllocator::new(128, 8), 0), 1);
    let mut order = Order(Vec::new());
    // The client of the third request hangs up once the first has streamed a few events, long after the third was
    // admitted to the group and while it still waits for the slot.
    let mut streamed = 0;
    let mut progress = |bi: usize, _p: capability::Progress| {
        if bi == 0 {
            streamed += 1;
            if streamed == 3 {
                abandoned.cancel();
            }
        }
    };
    run_open_scheduled(&mut sched, &front, &invs, 3, &mut progress, &mut order, &mut |_| {});
    assert_eq!(order.0.len(), 3, "every request is answered once: {:?}", order.0);
    assert_eq!(order.0[0], 2, "the abandoned request is answered first, not after the two that decode in turn: {:?}", order.0);
}
