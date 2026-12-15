// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training a model on new work without losing what its released
// version already does, for its clients. If your team needs expertise in continual fine-tuning and regression-safe
// model updates then you can procure our services by sending an email to info@swedishembedded.com.

//! A supervised record may rehearse what the champion (the released model a run must not regress from) already does:
//! a supervised assistant answer's `"champion_logprobs"` give the champion's log-probability of each token the answer
//! trains, as the template renders it after its prompt (the `score` action of the champion gives them). A prepared
//! split keeps them aligned with its token stream as `<split>.champion.bin` (NaN off the rehearsal tokens), which a
//! run trains by the KL-to-champion term instead of cross-entropy. Every encoding path that renders an answer as asked
//! places them; anything that would put a value on a token it was not measured for is refused at the record
//! boundary, by rule `champion_logprobs` and the field.

use data::binio;
use data::chat::{prepare_chat_samples, ChatSample, RenderOpts, TextOnly};
use data::chat_rollout::RecordRule;
use data::chat_template::ChatTemplate;
use data::tokenizer::CharTokenizer;

const TEMPLATE: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}\
{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

/// The supervised tokens of the one-character answer as the template renders it after its prompt: the text, the
/// end-of-turn marker and the newline after it.
const ANSWER_TOKENS: usize = 1 + "<|im_end|>\n".len();

fn tokenizer() -> CharTokenizer {
    CharTokenizer::from_corpus(&(32u8..127).map(char::from).chain(['\n']).collect::<String>())
}

fn template() -> ChatTemplate {
    ChatTemplate::compile(TEMPLATE).unwrap()
}

fn list(values: &[f32]) -> String {
    serde_json::to_string(values).unwrap()
}

fn champion() -> Vec<f32> {
    (0..ANSWER_TOKENS).map(|i| -0.05 * (i + 1) as f32).collect()
}

/// A dialogue of two answers, `a` (with `first` fields) and `b` (with `second` fields), and `outer` record fields.
fn dialogue(outer: &str, first: &str, second: &str) -> String {
    format!(
        r#"{{{outer}"messages": [{{"role":"user","content":"q","train":false}},{{"role":"assistant","content":"a","train":true{first}}},{{"role":"user","content":"r","train":false}},{{"role":"assistant","content":"b","train":true{second}}}]}}"#
    )
}

fn parse(line: &str) -> Result<ChatSample, data::chat_rollout::RecordError> {
    ChatSample::from_json_line_with(line, &TextOnly::TRAINER)
}

/// The champion log-probability of every supervised token of the prepared train split, in order (NaN off the
/// rehearsal tokens), and whether every value sits on a supervised token.
fn prepared_champion(samples: &[ChatSample]) -> Vec<f32> {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("prepared");
    prepare_chat_samples(samples, samples, &tokenizer(), &template(), RenderOpts::default(), 128, &out).unwrap();
    let ids = binio::read_u32_bin(&out.join("train.u32.bin")).unwrap();
    let mask = binio::read_mask_bin(&out.join("train.mask.bin")).unwrap();
    assert!(data::chat_rollout::read(&out, "train", samples.len(), ids.len()).unwrap().is_none(), "a rehearsal record is an imitation example, not a rollout");
    let placed = data::loader::read_split_champion(&out, "train", ids.len(), Some(&mask)).unwrap().expect("the champion sidecar");
    assert!(placed.iter().zip(&mask).all(|(c, &m)| m || c.is_nan()), "no value off a supervised token");
    placed.iter().zip(&mask).filter(|(_, &m)| m).map(|(c, _)| *c).collect()
}

fn same(got: &[f32], want: &[f32]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g.is_nan() && w.is_nan()) || g == w)
}

#[test]
fn champion_scores_reach_the_split_on_exactly_the_tokens_of_their_answer() {
    let tmpl = template();
    let record = parse(&dialogue("", &format!(r#","champion_logprobs":{}"#, list(&champion())), "")).unwrap();
    let mut want = champion();
    want.extend(std::iter::repeat_n(f32::NAN, ANSWER_TOKENS));

    // Each answer as asked: the first is a rehearsal example, the second an ordinary one.
    let asked = record.answers_as_asked(&tmpl, true).unwrap().unwrap();
    assert_eq!(asked.len(), 2);
    let got = prepared_champion(&asked);
    assert!(same(&got, &want), "{got:?}");

    // Both answers packed into one example: the same values on the same tokens.
    let packed = record.answers_packed(&tmpl, true).unwrap().unwrap();
    let got = prepared_champion(&[packed]);
    assert!(same(&got, &want), "{got:?}");

    // A split without any rehearsal token writes no sidecar.
    let plain = parse(&dialogue("", "", "")).unwrap().answers_as_asked(&tmpl, true).unwrap().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    prepare_chat_samples(&plain, &plain, &tokenizer(), &tmpl, RenderOpts::default(), 128, tmp.path()).unwrap();
    assert!(!data::loader::split_champion_path(tmp.path(), "train").exists());
}

#[test]
fn champion_scores_that_do_not_belong_to_a_rendered_answer_are_refused() {
    let scores = format!(r#","champion_logprobs":{}"#, list(&champion()));
    let refused_at_parse = |line: String, field: &str| {
        let err = parse(&line).expect_err("refused");
        let fault = err.fault().unwrap_or_else(|| panic!("a contract refusal names its rule: {err}"));
        assert_eq!((fault.rule, fault.field.as_str()), (RecordRule::ChampionLogprobs, field), "{err}");
    };
    // On a message that is not a supervised assistant answer.
    refused_at_parse(
        format!(r#"{{"messages": [{{"role":"user","content":"q","train":false{scores}}},{{"role":"assistant","content":"a","train":true}}]}}"#),
        "messages[0].champion_logprobs",
    );
    refused_at_parse(dialogue("", &scores, "").replace(r#""content":"a","train":true"#, r#""content":"a","train":false"#), "messages[1].champion_logprobs");
    // On a rollout: its tokens are the policy's samples, not the champion's.
    refused_at_parse(dialogue(r#""reward": 1.0, "group": "g", "#, &scores, ""), "messages[1].champion_logprobs");
    // Beside a loss weight or loss spans, which a rehearsal token does not read.
    refused_at_parse(dialogue("", &format!(r#"{scores},"loss_weight":0.5"#), ""), "messages[1].champion_logprobs");
    refused_at_parse(dialogue("", &format!(r#"{scores},"loss_spans":[{{"start":0,"end":1,"weight":0}}]"#), ""), "messages[1].champion_logprobs");
    // A value that is not a log-probability.
    let mut positive = champion();
    positive[2] = 0.5;
    assert!(parse(&dialogue("", &format!(r#","champion_logprobs":{}"#, list(&positive)), "")).is_err());

    // One value per supervised token of the answer as rendered, or the encoding refuses it.
    let short = parse(&dialogue("", &format!(r#","champion_logprobs":{}"#, list(&champion()[1..])), "")).unwrap();
    let asked = short.answers_as_asked(&template(), true).unwrap().unwrap();
    let err = asked[0].encode_rollout(&tokenizer(), &template(), RenderOpts::default()).expect_err("miscounted");
    let fault = err.fault().unwrap_or_else(|| panic!("names its rule: {err}"));
    assert_eq!((fault.rule, fault.field.as_str()), (RecordRule::ChampionLogprobs, "messages[1].champion_logprobs"), "{err}");

    // The whole-conversation mask also supervises the turn's header, which the champion did not score.
    let whole = parse(&dialogue("", &scores, "")).unwrap();
    assert!(whole.encode_rollout(&tokenizer(), &template(), RenderOpts::default()).is_err(), "a record of whole messages is rendered per answer first");
}
