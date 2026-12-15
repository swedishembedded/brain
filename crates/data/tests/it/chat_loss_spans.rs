// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training on exactly the parts
// of a trajectory that should teach the model, for its clients. If your team
// needs expertise in chat fine-tuning data pipelines then you can procure our
// services by sending an email to info@swedishembedded.com.

//! A supervised message's `loss_spans` weigh stretches of its content: a span of weight 0 is context (present in the
//! sequence, out of the loss and out of its denominator), any other weight scales its tokens' share, and the rest of
//! the message keeps the message's own weight. Offsets count the Unicode scalar values of the string `content`. The
//! spans reach exactly their characters on every path a record is encoded by (the whole conversation at message
//! boundaries, each answer as asked, packed answers, observations in place, the no-think rendering), and every
//! malformed or misplaced span is refused at the record boundary, naming the field.

use data::chat::{ChatSample, RenderOpts, TextOnly};
use data::chat_rollout::RecordRule;
use data::chat_template::ChatTemplate;
use data::tokenizer::{CharTokenizer, Tokenizer};

use crate::chat_supervised_observations::TEMPLATE;

fn tokenizer() -> CharTokenizer {
    CharTokenizer::from_corpus(&(32u8..127).map(char::from).chain(['\n', 'å', 'ä', 'ö']).collect::<String>())
}

fn parse(messages: &str) -> Result<ChatSample, data::chat_rollout::RecordError> {
    ChatSample::from_json_line_with(&format!(r#"{{"messages": [{messages}]}}"#), &TextOnly::TRAINER)
}

/// The encoding cut into maximal runs of one (supervised, weight): each run decoded, with `Some(weight)` when it is
/// supervised and `None` when it is context.
fn pieces(sample: &ChatSample, opts: RenderOpts) -> Vec<(String, Option<f32>)> {
    let tok = tokenizer();
    let encoded = sample.encode_rollout(&tok, &ChatTemplate::compile(TEMPLATE).unwrap(), opts).expect("encode");
    let weights = encoded.loss_weights.clone().unwrap_or_else(|| vec![1.0; encoded.ids.len()]);
    let mut runs: Vec<(Vec<u32>, Option<f32>)> = Vec::new();
    for ((&id, &m), &w) in encoded.ids.iter().zip(&encoded.mask).zip(&weights) {
        let key = m.then_some(w);
        if !m {
            assert_eq!(w, 1.0, "context carries no weight");
        }
        match runs.last_mut() {
            Some((ids, k)) if *k == key => ids.push(id),
            _ => runs.push((vec![id], key)),
        }
    }
    runs.into_iter().map(|(ids, k)| (tok.decode(&ids), k)).collect()
}

/// The supervised runs only, and the context run directly inside them: the pieces from the first supervised run on.
fn from_first_supervised(all: Vec<(String, Option<f32>)>) -> Vec<(String, Option<f32>)> {
    let first = all.iter().position(|(_, k)| k.is_some()).expect("something is supervised");
    all[first..].to_vec()
}

const USER: &str = r#"{"role":"user","content":"q","train":false}"#;
/// "så MASK för": `MASK` (chars 3..7) is context, `för` (chars 8..11) weighs 0.5; offsets past the `å` count
/// characters, not bytes.
const SPANS: &str = r#""loss_spans":[{"start":3,"end":7,"weight":0},{"start":8,"end":11,"weight":0.5}]"#;

fn answer(content: &str, extra: &str) -> String {
    format!(r#"{{"role":"assistant","content":"{content}","train":true{extra}}}"#)
}

#[test]
fn spans_weigh_exactly_their_characters_on_every_encoding_path() {
    let tmpl = ChatTemplate::compile(TEMPLATE).unwrap();
    let record = parse(&[USER.to_string(), answer("så MASK för", &format!(",{SPANS}"))].join(",")).unwrap();
    let content = |pieces: Vec<(String, Option<f32>)>| -> Vec<(String, Option<f32>)> {
        // The pieces from the run that ends with the content's first unmasked stretch.
        let at = pieces.iter().position(|(t, _)| t.ends_with("så ")).unwrap_or_else(|| panic!("{pieces:?}"));
        pieces[at + 1..].to_vec()
    };
    let expected = |end: &str| vec![("MASK".to_string(), None), (" ".to_string(), Some(1.0)), ("för".to_string(), Some(0.5)), (end.to_string(), Some(1.0))];

    // The whole conversation at its message boundaries.
    assert_eq!(content(pieces(&record, RenderOpts::default())), expected("<|im_end|>\n"));
    // The answer as asked, and through the final-turn mask.
    let asked = record.answers_as_asked(&tmpl, true).unwrap().unwrap();
    assert_eq!(asked.len(), 1);
    assert_eq!(content(pieces(&asked[0], RenderOpts::default())), expected("<|im_end|>\n"));
    let last = record.final_turn_as_asked(&tmpl, true).unwrap().unwrap();
    assert_eq!(content(pieces(&last, RenderOpts::default())), expected("<|im_end|>\n"));
    // The no-think rendering puts a block before the content; the spans follow the content.
    let no_think = record.answering_without_thinking("<think>\n\n</think>\n\n");
    assert_eq!(content(pieces(&no_think, RenderOpts { keep_reasoning: true })), expected("<|im_end|>\n"));

    // Packed answers: the earlier answer is plain, the later one carries the spans.
    let two = parse(&[USER.to_string(), answer("first", ""), USER.to_string(), answer("så MASK för", &format!(",{SPANS}"))].join(",")).unwrap();
    let packed = two.answers_packed(&tmpl, true).unwrap().unwrap();
    let runs = from_first_supervised(pieces(&packed, RenderOpts::default()));
    assert!(runs[0].0.ends_with("first<|im_end|>\n") && runs[0].1 == Some(1.0), "{runs:?}");
    assert_eq!(content(runs), expected("<|im_end|>\n"));

    // An observation in place: the content is the whole supervised stretch, so the spans cut it directly.
    let call = r#"{"role":"assistant","content":"look","tool_calls":[{"id":"a","type":"function","function":{"name":"read","arguments":"{}"}}],"train":false}"#;
    let observed = format!(r#"{{"role":"tool","content":"så MASK för","tool_call_id":"a","train":true,{SPANS}}}"#);
    let record = parse(&[USER, call, &observed].join(",")).unwrap();
    let in_place = record.observations_in_place(&tmpl, true).unwrap().unwrap();
    assert_eq!(
        from_first_supervised(pieces(&in_place, RenderOpts::default())),
        [("så ".to_string(), Some(1.0)), ("MASK".to_string(), None), (" ".to_string(), Some(1.0)), ("för".to_string(), Some(0.5))]
    );
}

#[test]
fn a_masked_span_leaves_the_loss_denominator_and_spans_beside_a_message_weight_keep_it_outside_them() {
    // Only a span of weight 0 inside a message of weight 2: the span is unsupervised, the rest weighs 2.
    let record = parse(&[USER.to_string(), answer("keep MASK keep", r#","loss_weight":2.0,"loss_spans":[{"start":5,"end":9,"weight":0}]"#)].join(",")).unwrap();
    let encoded = record.encode_rollout(&tokenizer(), &ChatTemplate::compile(TEMPLATE).unwrap(), RenderOpts::default()).unwrap();
    let plain = parse(&[USER.to_string(), answer("keep MASK keep", "")].join(",")).unwrap().encode_rollout(&tokenizer(), &ChatTemplate::compile(TEMPLATE).unwrap(), RenderOpts::default()).unwrap();
    assert_eq!(encoded.ids, plain.ids, "a span changes no token");
    let masked: Vec<usize> = (0..plain.ids.len()).filter(|&i| plain.mask[i] && !encoded.mask[i]).collect();
    assert_eq!(tokenizer().decode(&masked.iter().map(|&i| encoded.ids[i]).collect::<Vec<_>>()), "MASK");
    assert!(encoded.mask.iter().zip(&plain.mask).all(|(&e, &p)| !e || p), "a span supervises nothing new");
    let weights = encoded.loss_weights.expect("a weighted message");
    assert!((0..weights.len()).all(|i| weights[i] == if encoded.mask[i] { 2.0 } else { 1.0 }), "{weights:?}");
}

#[test]
fn malformed_or_misplaced_spans_are_refused_naming_the_field() {
    let span = |start: i64, end: i64, weight: &str| format!(r#"{{"start":{start},"end":{end},"weight":{weight}}}"#);
    let spans = |list: &[String]| format!(r#","loss_spans":[{}]"#, list.join(","));
    // "så MASK för" is 11 characters (13 bytes).
    for (messages, field) in [
        (vec![format!(r#"{{"role":"user","content":"q","train":false{}}}"#, spans(&[span(0, 1, "0")])), answer("a", "")], "messages[0].loss_spans"),
        (vec![USER.to_string(), answer("så MASK för", r#","loss_spans":[]"#)], "messages[1].loss_spans"),
        (vec![USER.to_string(), answer("så MASK för", &spans(&[span(3, 12, "0")]))], "messages[1].loss_spans[0]"),
        (vec![USER.to_string(), answer("så MASK för", &spans(&[span(4, 4, "0")]))], "messages[1].loss_spans[0]"),
        (vec![USER.to_string(), answer("så MASK för", &spans(&[span(5, 3, "0")]))], "messages[1].loss_spans[0]"),
        (vec![USER.to_string(), answer("så MASK för", &spans(&[span(0, 2, "-0.5")]))], "messages[1].loss_spans[0]"),
        (vec![USER.to_string(), answer("så MASK för", &spans(&[span(3, 7, "0"), span(6, 9, "0.5")]))], "messages[1].loss_spans[1]"),
        (vec![USER.to_string(), answer("så MASK för", &spans(&[span(8, 11, "0"), span(3, 7, "0.5")]))], "messages[1].loss_spans[1]"),
    ] {
        let err = parse(&messages.join(",")).expect_err(field);
        let fault = err.fault().cloned().unwrap_or_else(|| panic!("{field}: {err}"));
        assert_eq!((fault.rule, fault.field.as_str()), (RecordRule::LossWeight, field), "{err}");
    }
    // A rollout weighs its tokens by its advantage.
    let rollout = format!(r#"{{"reward": 1.0, "group": "g", "messages": [{USER},{}]}}"#, answer("så MASK för", &format!(",{SPANS}")));
    let err = ChatSample::from_json_line_with(&rollout, &TextOnly::TRAINER).expect_err("a rollout");
    assert_eq!(err.fault().map(|f| (f.rule, f.field.clone())), Some((RecordRule::LossWeight, "messages[1].loss_spans".to_string())), "{err}");
    // Offsets index a string content, never a list of parts.
    let parts = format!(r#"{{"role":"assistant","content":[{{"type":"text","text":"så MASK för"}}],"train":true,{SPANS}}}"#);
    let err = parse(&[USER, &parts].join(",")).expect_err("parts");
    assert_eq!(err.fault().map(|f| f.field.clone()), Some("messages[1].loss_spans".to_string()), "{err}");
    // The shape is strict: an unknown key, a missing weight, an offset past any integer.
    for shape in [r#"{"start":0,"end":1,"weight":0,"note":"x"}"#, r#"{"start":0,"end":1}"#, r#"{"start":0,"end":18446744073709551616,"weight":0}"#] {
        let err = parse(&[USER.to_string(), answer("så MASK för", &format!(r#","loss_spans":[{shape}]"#))].join(",")).err();
        assert!(err.is_some(), "{shape} is refused");
    }
}
