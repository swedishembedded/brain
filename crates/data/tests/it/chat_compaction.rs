// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training agents on their own long-running trajectories exactly as
// they lived them, for its clients. If your team needs expertise in agent trajectory data pipelines then you can
// procure our services by sending an email to info@swedishembedded.com.

//! A trajectory whose context was compacted: an agent runtime replaced the conversation so far with a summary and
//! went on from it. One record holds the whole trajectory, the summary as a context message marked
//! `"compaction": true`. Every answer is trained in the context its model was given: an answer before the compaction
//! after the full history, an answer after it after the leading system messages, the summary and what followed it,
//! never the history the summary replaced. [`ChatSample::compacted_views`] cuts the record into those contexts, one
//! sample each (a context that supervises nothing is dropped), with the rollout data of each answer carried along;
//! every encoding path refuses a record that still holds a compaction, and a mark that cannot stand for a compaction
//! is refused at the record boundary, by rule `compaction` and the field.

use data::chat::{ChatSample, RenderOpts, TextOnly};
use data::chat_rollout::RecordRule;
use data::chat_template::ChatTemplate;
use data::tokenizer::{CharTokenizer, Tokenizer};

const TEMPLATE: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}\
{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

fn tokenizer() -> CharTokenizer {
    CharTokenizer::from_corpus(&(32u8..127).map(char::from).chain(['\n']).collect::<String>())
}

fn template() -> ChatTemplate {
    ChatTemplate::compile(TEMPLATE).unwrap()
}

fn parse(line: &str) -> Result<ChatSample, data::chat_rollout::RecordError> {
    ChatSample::from_json_line_with(line, &TextOnly::TRAINER)
}

fn record(messages: &[&str], outer: &str) -> String {
    format!(r#"{{{outer}"messages": [{}]}}"#, messages.join(","))
}

const SYSTEM: &str = r#"{"role":"system","content":"S","train":false}"#;
const Q1: &str = r#"{"role":"user","content":"q1","train":false}"#;
const A1: &str = r#"{"role":"assistant","content":"a1","train":true}"#;
const SUMMARY: &str = r#"{"role":"user","content":"SUM","train":false,"compaction":true}"#;
const A2: &str = r#"{"role":"assistant","content":"a2","train":true}"#;

/// Each answer of `sample` as asked, decoded: (its prompt, the answer it trains).
fn asked(sample: &ChatSample) -> Vec<(String, String)> {
    let tok = tokenizer();
    sample
        .answers_as_asked(&template(), true)
        .unwrap()
        .unwrap()
        .iter()
        .map(|example| {
            let (ids, mask) = example.encode_with(&tok, &template(), RenderOpts::default()).unwrap();
            let prompt: Vec<u32> = ids.iter().zip(&mask).filter(|(_, m)| !**m).map(|(i, _)| *i).collect();
            let answer: Vec<u32> = ids.iter().zip(&mask).filter(|(_, m)| **m).map(|(i, _)| *i).collect();
            (tok.decode(&prompt), tok.decode(&answer))
        })
        .collect()
}

#[test]
fn each_answer_is_trained_in_the_context_its_model_was_given() {
    let sample = parse(&record(&[SYSTEM, Q1, A1, SUMMARY, A2], "")).unwrap();
    let views = sample.compacted_views().unwrap();
    assert_eq!(views.len(), 2);
    let before = asked(&views[0]);
    let after = asked(&views[1]);
    assert_eq!(before.len(), 1);
    assert_eq!(after.len(), 1);
    // Before the compaction: the whole history, and nothing of what came after it.
    assert!(before[0].0.contains("q1") && !before[0].0.contains("SUM"), "{before:?}");
    assert!(before[0].1.starts_with("a1"), "{before:?}");
    // After it: the system message and the summary, never the history the summary replaced.
    assert_eq!(after[0].0, "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nSUM<|im_end|>\n<|im_start|>assistant\n", "{after:?}");
    assert!(after[0].1.starts_with("a2"), "{after:?}");

    // A context that supervises nothing is not an example.
    let unsupervised_first = parse(&record(&[SYSTEM, Q1, &A1.replace("true", "false"), SUMMARY, A2], "")).unwrap();
    assert_eq!(unsupervised_first.compacted_views().unwrap().len(), 1);
    // A record without a compaction is its own one view.
    let plain = parse(&record(&[SYSTEM, Q1, A1], "")).unwrap();
    assert_eq!(plain.compacted_views().unwrap().len(), 1);
}

#[test]
fn a_rollouts_answers_keep_their_sampling_data_in_their_own_context() {
    let lps = |n: usize| serde_json::to_string(&vec![-0.25f32; n]).unwrap();
    // "a1" and "a2" with the end-of-turn marker the sampler stopped at.
    let n = 2 + "<|im_end|>".len();
    let a1 = A1.replace("true}", &format!("true,\"behavior_logprobs\":{}}}", lps(n)));
    let a2 = A2.replace("true}", &format!("true,\"behavior_logprobs\":{}}}", lps(n)));
    let sample = parse(&record(&[SYSTEM, Q1, &a1, SUMMARY, &a2], r#""reward": 1.0, "group": "g", "#)).unwrap();
    let views = sample.compacted_views().unwrap();
    assert_eq!(views.len(), 2);
    let tok = tokenizer();
    for view in &views {
        let outcome = view.rollout.as_ref().and_then(|r| r.outcome.clone()).expect("each context is the same rollout");
        assert_eq!(Some(outcome), sample.rollout.as_ref().and_then(|r| r.outcome.clone()));
        let examples = view.answers_as_asked(&template(), true).unwrap().unwrap();
        let encoded = examples[0].encode_rollout(&tok, &template(), RenderOpts::default()).unwrap();
        let placed = encoded.behavior.iter().filter(|b| !b.is_nan()).count();
        assert_eq!(placed, n, "the answer's own behaviour log-probabilities");
    }
}

#[test]
fn a_compaction_mark_that_cannot_stand_for_a_compaction_is_refused() {
    let refused = |line: String, field: &str| {
        let err = parse(&line).expect_err("refused");
        let fault = err.fault().unwrap_or_else(|| panic!("a contract refusal names its rule: {err}"));
        assert_eq!((fault.rule, fault.field.as_str()), (RecordRule::Compaction, field), "{err}");
    };
    // On a supervised message: a summary is context.
    refused(record(&[SYSTEM, Q1, A1, &SUMMARY.replace("false", "true"), A2], ""), "messages[3].compaction");
    // With nothing before it to replace but system messages.
    refused(record(&[SYSTEM, SUMMARY, A2], ""), "messages[1].compaction");
    // On a tool result.
    let call = r#"{"role":"assistant","content":"","train":false,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}"#;
    let result = r#"{"role":"tool","content":"r","train":false,"tool_call_id":"c1"}"#;
    let summary_result = r#"{"role":"tool","content":"r","train":false,"tool_call_id":"c1","compaction":true}"#;
    refused(record(&[SYSTEM, Q1, call, summary_result, A2], ""), "messages[3].compaction");
    // A tool result after the compaction answering a call the summary replaced.
    refused(record(&[SYSTEM, Q1, call, SUMMARY, result, A2], ""), "messages[3].compaction");
    // Beside a teacher context, whose insertion point counts the whole record.
    refused(record(&[SYSTEM, Q1, A1, SUMMARY, A2], r#""teacher_context": {"at": 1, "messages": [{"role":"user","content":"hint"}]}, "#), "messages[3].compaction");

    // A record that still holds its compaction is cut into its contexts first: no encoding path renders it whole.
    let sample = parse(&record(&[SYSTEM, Q1, A1, SUMMARY, A2], "")).unwrap();
    assert!(sample.answers_as_asked(&template(), true).is_err());
    assert!(sample.answers_packed(&template(), true).is_err());
    assert!(sample.encode_rollout(&tokenizer(), &template(), RenderOpts::default()).is_err());
}
