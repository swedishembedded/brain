// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The encoded prompts tokenized by brain's reader of the release's `tokenizer.json` give the ids the reference
//! tokenizer (`tokenizers`) gives (`reference.json`), and the special tokens the encoding writes have the ids
//! `encoding::tokens::IDS` names. Needs the release's `tokenizer.json` from the model store.

use data::qwen_tokenizer::QwenBpe;
use data::tokenizer::Tokenizer;
use deepseek41::encoding::tokens::IDS;
use serde_json::Value;

use crate::fixture::{golden_output, reference, sha256_hex, RELEASE};

fn release_tokenizer() -> Option<QwenBpe> {
    let dir = brain_testutil::model_dir(RELEASE).unwrap_or_default();
    let path = format!("{dir}/tokenizer.json");
    if !std::path::Path::new(&path).exists() {
        brain_testutil::skip(&format!("{RELEASE} is not in the model store (no {path}); `brain pull {RELEASE}` fetches it"));
        return None;
    }
    let doc: Value = serde_json::from_str(reference()).unwrap();
    let want = doc["source"]["files"]["tokenizer.json"].as_str().unwrap().to_string();
    let got = format!("sha256:{}", sha256_hex(&std::fs::read(&path).unwrap()));
    assert_eq!(got, want, "{path} is not the tokenizer the fixture was generated with");
    Some(QwenBpe::from_file(&path).unwrap_or_else(|e| panic!("{e}")))
}

#[brain_testutil::test]
fn release_tokenizer_gives_the_reference_ids_for_the_golden_prompts() {
    let Some(tok) = release_tokenizer() else { return };
    let doc: Value = serde_json::from_str(reference()).unwrap();
    let ids = doc["token_ids"].as_object().unwrap();
    for n in 1..=5 {
        let want: Vec<u32> = serde_json::from_value(ids[&format!("test_output_{n}.txt")].clone()).unwrap();
        assert_eq!(tok.encode(golden_output(n)), want, "test_output_{n}.txt");
    }
    for (name, probe) in ids.iter().filter(|(k, _)| k.starts_with("probe_")) {
        let want: Vec<u32> = serde_json::from_value(probe["ids"].clone()).unwrap();
        assert_eq!(tok.encode(probe["text"].as_str().unwrap()), want, "{name}");
    }
}

#[brain_testutil::test]
fn release_tokenizer_names_the_special_tokens_the_encoding_writes() {
    let Some(tok) = release_tokenizer() else { return };
    for (token, id) in IDS {
        assert_eq!(tok.special_id(token), Some(id), "{token}");
        assert_eq!(tok.encode(token), [id], "{token} is one token");
    }
}
