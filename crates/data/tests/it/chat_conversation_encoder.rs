// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training chat models on protocols that are not a text template, for
// its clients. If your team needs expertise in chat-protocol porting and exact loss masking then you can procure our
// services by sending an email to info@swedishembedded.com.

//! A family whose chat protocol is its own encoder: the template carries a [`ConversationEncoder`], and a record's
//! ids and loss mask are the encoder's, whatever the template's text would have been. No model, no GPU.

use data::chat::{ChatMessage, ChatSample, RenderOpts};
use data::chat_template::{ChatTemplate, ConversationEncoder};
use data::tokenizer::{CharTokenizer, Tokenizer};

/// Encodes every message as `<role>:<content>;`, supervising the characters of the assistant's content, and records
/// the wire text it was handed.
struct Stub(std::sync::Mutex<Vec<String>>);

impl ConversationEncoder for Stub {
    fn encode(&self, tok: &dyn Tokenizer, messages: &str, tools: &str) -> Result<(Vec<u32>, Vec<bool>), String> {
        self.0.lock().unwrap().push(format!("{messages} {tools}"));
        let list: Vec<serde_json::Value> = serde_json::from_str(messages).map_err(|e| e.to_string())?;
        let (mut ids, mut mask) = (Vec::new(), Vec::new());
        for m in list {
            let train = m["role"] == "assistant" && m["train"] == true;
            let head = tok.encode(&format!("{}:", m["role"].as_str().unwrap()));
            mask.extend(std::iter::repeat_n(false, head.len()));
            ids.extend(head);
            let body = tok.encode(m["content"].as_str().unwrap());
            mask.extend(std::iter::repeat_n(train, body.len()));
            ids.extend(body);
        }
        Ok((ids, mask))
    }
}

fn tokenizer() -> CharTokenizer {
    CharTokenizer::from_corpus(&(32u8..127).map(char::from).collect::<String>())
}

fn template() -> (ChatTemplate, std::sync::Arc<Stub>) {
    let stub = std::sync::Arc::new(Stub(std::sync::Mutex::new(Vec::new())));
    // the template's own text would put "T" before everything: the encoder replaces it
    (ChatTemplate::compile("T{% for m in messages %}{{ m.content }}{% endfor %}").unwrap().with_encoder(stub.clone()), stub)
}

fn sample() -> ChatSample {
    let calls = vec![data::chat::ToolCall { id: Some("c1".into()), name: "f".into(), arguments: r#"{"x":1}"#.into() }];
    ChatSample { messages: vec![ChatMessage::user("hi"), ChatMessage::assistant_tool_calls("ok", calls, true)], ..ChatSample::default() }
}

#[test]
fn a_record_is_encoded_by_the_templates_own_encoder() {
    let (tmpl, stub) = template();
    let tok = tokenizer();
    let (ids, mask) = sample().encode_with(&tok, &tmpl, RenderOpts::default()).unwrap();
    assert_eq!(tok.decode(&ids), "user:hiassistant:ok");
    let supervised: String = tok.decode(&ids.iter().zip(&mask).filter(|(_, m)| **m).map(|(i, _)| *i).collect::<Vec<_>>());
    assert_eq!(supervised, "ok");
    let wire = stub.0.lock().unwrap()[0].clone();
    assert!(wire.contains(r#""tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}]"#), "{wire}");
    assert!(wire.contains(r#""train":true"#) && wire.ends_with(" []"), "{wire}");
}

#[test]
fn a_per_answer_rendering_is_the_templates_text_and_is_not_made_for_an_encoder() {
    let (tmpl, _) = template();
    let record = sample();
    assert!(record.answers_as_asked(&tmpl, true).unwrap().is_none());
    assert!(record.answers_packed(&tmpl, true).unwrap().is_none());
    assert!(record.final_turn_as_asked(&tmpl, true).unwrap().is_none());
    assert!(tmpl.no_think_block().is_none());
}

#[test]
fn a_loss_weight_the_encoding_cannot_apply_is_refused() {
    let (tmpl, _) = template();
    let mut record = sample();
    record.messages[1].loss_weight = 2.0;
    let err = record.encode_with(&tokenizer(), &tmpl, RenderOpts::default()).unwrap_err().to_string();
    assert!(err.contains("messages[1]") && err.contains("loss_weight"), "{err}");
    let mut record = sample();
    record.messages[1].loss_spans = vec![data::chat::LossSpan { start: 0, end: 1, weight: 0.0 }];
    let err = record.encode_with(&tokenizer(), &tmpl, RenderOpts::default()).unwrap_err().to_string();
    assert!(err.contains("messages[1]") && err.contains("loss_spans"), "{err}");
}
