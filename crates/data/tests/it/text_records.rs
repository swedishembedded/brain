// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements continued pretraining of language models on an
// organisation's own documents, for its clients. If your team needs expertise in
// raw-text training data and tokenization, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Raw-text records (`{"text": ...}`) read as a dataset of their own: every position of a document is supervised,
//! it is encoded as `pretrain` encodes a document, no chat template is consulted, and a dataset never mixes them
//! with conversations.

use data::chat::{ChatSample, TextOnly};
use data::chat_template::ChatTemplate;
use data::qwen_tokenizer::QwenBpe;
use data::text_record::{encode_documents, DEFAULT_SEPARATOR};

const ENDOFTEXT: u32 = 151_643;
const IM_END: u32 = 151_645;

/// A tokenizer of the letters `a` to `w` and the ChatML specials, and a template that cannot render a conversation
/// without a user turn, as a stock template can not.
fn toy() -> (QwenBpe, ChatTemplate) {
    let separator = serde_json::json!({"content": DEFAULT_SEPARATOR, "id": ENDOFTEXT});
    toy_in("default", Some(separator), None)
}

/// [`toy`] whose vocabulary names `separator` among its specials (or not), in a directory of its own, and whose
/// `tokenizer_config.json` declares `eos` when given.
fn toy_in(name: &str, separator: Option<serde_json::Value>, eos: Option<&str>) -> (QwenBpe, ChatTemplate) {
    let byte_encoder = data::bpe::bytes_to_unicode();
    let vocab: serde_json::Map<String, serde_json::Value> = (b'a'..=b'w').enumerate().map(|(id, b)| (byte_encoder[b as usize].to_string(), serde_json::json!(id as u32))).collect();
    let mut added = vec![serde_json::json!({"content": "<|im_start|>", "id": 151_644}), serde_json::json!({"content": "<|im_end|>", "id": IM_END})];
    added.extend(separator);
    let dir = std::env::temp_dir().join(format!("brain-text-records-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    if let Some(eos) = eos {
        std::fs::write(dir.join("tokenizer_config.json"), serde_json::json!({"eos_token": eos}).to_string()).unwrap();
    }
    let path = dir.join("tokenizer.json");
    std::fs::write(&path, serde_json::json!({"model": {"vocab": vocab, "merges": []}, "added_tokens": added}).to_string()).unwrap();
    let tok = QwenBpe::from_file(path.to_str().unwrap()).expect("the toy tokenizer");
    let tmpl = ChatTemplate::compile("{% if not messages[0].role == 'user' %}{{ raise_exception('No user query found in messages.') }}{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}").expect("the template");
    (tok, tmpl)
}

fn dataset(name: &str, lines: &[&str]) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("brain-text-records-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, lines.join("\n")).unwrap();
    path
}

#[test]
fn a_text_record_trains_every_token_encoded_as_pretrain_encodes_a_document() {
    let (tok, tmpl) = toy();
    // The metadata of a record is carried, never read, as a conversation's is.
    let path = dataset("documents.jsonl", &[r#"{"text": "abc def", "metadata": {"sources": ["x"]}}"#, r#"{"text": "wvu"}"#]);
    let samples = ChatSample::from_jsonl_with(&path, &TextOnly::TRAINER).expect("text records");
    assert_eq!(samples.len(), 2);
    for (sample, document) in samples.iter().zip(["abc def", "wvu"]) {
        let (ids, mask) = sample.encode(&tok, &tmpl).expect("no chat template is consulted");
        let pretrain = encode_documents(&tok, &[document.to_string()], DEFAULT_SEPARATOR, ENDOFTEXT);
        assert_eq!(ids, pretrain, "one document, one encoding, whichever job trains it");
        assert_eq!(ids.last(), Some(&ENDOFTEXT), "the separator follows the document");
        assert_eq!(mask, vec![true; ids.len()], "every position is supervised");
    }
}

#[test]
fn a_dataset_holds_one_kind_of_record() {
    let chat = r#"{"messages": [{"role": "user", "content": "a", "train": false}, {"role": "assistant", "content": "b", "train": true}], "tools": []}"#;
    for (name, lines) in [("text-first.jsonl", [r#"{"text": "abc"}"#, chat]), ("chat-first.jsonl", [chat, r#"{"text": "abc"}"#])] {
        let err = ChatSample::from_jsonl_with(&dataset(name, &lines), &TextOnly::TRAINER).unwrap_err().to_string();
        assert!(err.contains(&format!("{name}:2")) && err.contains("not both"), "{err}");
    }
}

#[test]
fn a_text_record_is_refused_with_anything_beside_its_text_or_with_none() {
    for (line, needle) in [(r#"{"text": "abc", "train": true}"#, "unknown field"), (r#"{"text": ""}"#, "empty"), (r#"{"text": "  \n"}"#, "empty"), (r#"{"text": 4}"#, "invalid type")] {
        let err = ChatSample::from_json_line_with(line, &TextOnly::TRAINER).err().map(|e| e.to_string()).unwrap_or_else(|| panic!("{line} was read"));
        assert!(err.contains(needle), "{line}: {err}");
    }
}

/// A base whose vocabulary has no `<|endoftext|>` is not refused: a document ends with the end of sequence the
/// tokenizer declares, as `pretrain` ends it.
#[test]
fn a_vocabulary_without_the_default_separator_ends_a_document_with_its_declared_eos() {
    let (tok, tmpl) = toy_in("declared", None, Some("<|im_end|>"));
    let path = dataset("declared.jsonl", &[r#"{"text": "abc def"}"#]);
    let samples = ChatSample::from_jsonl_with(&path, &TextOnly::TRAINER).expect("a text record");
    let (ids, mask) = samples[0].encode(&tok, &tmpl).expect("the declared eos ends the document");
    assert_eq!(ids, encode_documents(&tok, &["abc def".to_string()], "<|im_end|>", IM_END));
    assert_eq!(ids.last(), Some(&IM_END));
    assert_eq!(mask, vec![true; ids.len()]);

    // Nothing to end it with is still refused, naming both ways out.
    let (tok, tmpl) = toy_in("undeclared", None, None);
    let err = samples[0].encode(&tok, &tmpl).unwrap_err().to_string();
    assert!(err.contains(DEFAULT_SEPARATOR) && err.contains("eos"), "{err}");
}
