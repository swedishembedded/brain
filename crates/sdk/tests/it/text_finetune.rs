// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements continued pretraining of open-weight chat models
// on an organisation's own documents, for its clients. If your team needs expertise
// in teaching a model a body of text without breaking its chat behaviour, you can
// procure our services by sending an email to info@swedishembedded.com.

#![cfg(all(feature = "study", feature = "text-only"))]

//! Raw-text records (`{"text": ...}`) through the supervised fine-tune and the dataset check, on the synthetic chat
//! model with a chat template that refuses every conversation: a text record trains with every token supervised and
//! consults no template, one that does not fit the row is refused, and a run never mixes text with conversations.

use std::path::{Path, PathBuf};

use brain::dataset_report::{check_dataset, DatasetCheck, DatasetKind};
use brain::{ChatFineTune, ChatFullFineTune, FineTuneStatus};

use crate::chat_fixture::{chat_model_dir, cpu, TempDir};

/// The fixture model, its template one that renders no conversation at all.
fn model(tag: &str) -> TempDir {
    let model = chat_model_dir(tag);
    let config = serde_json::json!({"chat_template": "{{ raise_exception('No user query found in messages.') }}"});
    std::fs::write(model.join("tokenizer_config.json"), config.to_string()).unwrap();
    model
}

fn write(dir: &Path, name: &str, lines: &[String]) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, lines.join("\n")).unwrap();
    path
}

fn texts(documents: &[&str]) -> Vec<String> {
    documents.iter().map(|d| serde_json::json!({"text": d}).to_string()).collect()
}

fn chat(user: &str, assistant: &str) -> String {
    serde_json::json!({"messages": [{"role": "user", "content": user, "train": false}, {"role": "assistant", "content": assistant, "train": true}], "tools": []}).to_string()
}

const DOCUMENTS: [&str; 3] = ["abc abc abc", "feed bead cafe", "dab bad dad"];

fn tuned(model: &Path, dataset: &Path, out: &Path) -> ChatFineTune {
    ChatFineTune::from_pretrained(model.join("model.safetensors").to_str().unwrap()).dataset(dataset).out_dir(out).rank(2).steps(4).lr(1e-2).seed(7).device(cpu())
}

#[brain_testutil::test]
fn a_text_dataset_fine_tunes_with_every_token_supervised_and_no_chat_template() {
    let model = model("text-train");
    let dataset = write(&model, "docs.jsonl", &texts(&DOCUMENTS));
    let out = model.join("run");
    let outcome = tuned(&model, &dataset, &out).run().expect("the template is never asked");
    assert_eq!((outcome.status, outcome.train_records), (FineTuneStatus::Completed, 3));

    let prepared = out.join("prepared");
    let ids = data::binio::read_u32_bin(&prepared.join("train.u32.bin")).unwrap();
    let mask = data::binio::read_mask_bin(&prepared.join("train.mask.bin")).unwrap();
    assert!(mask.iter().all(|m| *m) && mask.len() == ids.len(), "every position is supervised");
    let tok = data::qwen_tokenizer::QwenBpe::from_file(model.join("tokenizer.json").to_str().unwrap()).unwrap();
    let separator = data::text_record::separator_id(&tok, data::text_record::DEFAULT_SEPARATOR).unwrap();
    let pretrain: Vec<u32> = DOCUMENTS.iter().flat_map(|d| data::text_record::encode_documents(&tok, &[d.to_string()], data::text_record::DEFAULT_SEPARATOR, separator)).collect();
    assert_eq!(ids, pretrain, "the documents are encoded as pretrain encodes them, each followed by the separator");
}

#[brain_testutil::test]
fn a_text_record_longer_than_the_row_is_refused_by_its_length_in_tokens() {
    let model = model("text-block");
    let dataset = write(&model, "docs.jsonl", &texts(&["ab ".repeat(40).as_str()]));
    let err = tuned(&model, &dataset, &model.join("run")).max_block(64).run().unwrap_err().to_string();
    assert!(err.contains("max_block 64"), "{err}");
    let err = ChatFullFineTune::from_pretrained(model.join("model.safetensors").to_str().unwrap()).dataset(&dataset).out_dir(model.join("full")).max_block(64).steps(1).device(cpu()).run().unwrap_err().to_string();
    assert!(err.contains("max_block 64"), "{err}");
}

#[brain_testutil::test]
fn a_run_trains_one_kind_of_record() {
    let model = chat_model_dir("text-mixed");
    let text = write(&model, "docs.jsonl", &texts(&DOCUMENTS));
    let conversations = write(&model, "chat.jsonl", &[chat("cab", "bad")]);
    let mixed = write(&model, "mixed.jsonl", &[texts(&["abc"])[0].clone(), chat("cab", "bad")]);
    let err = tuned(&model, &mixed, &model.join("run-1")).run().unwrap_err().to_string();
    assert!(err.contains("mixed.jsonl:2") && err.contains("not both"), "{err}");
    let err = tuned(&model, &text, &model.join("run-2")).replay(conversations).run().unwrap_err().to_string();
    assert!(err.contains("one kind of record"), "{err}");
}

#[brain_testutil::test]
fn the_dataset_check_counts_a_text_record_in_the_base_tokens_with_all_supervised() {
    let model = model("text-check");
    let dataset = write(&model, "docs.jsonl", &texts(&DOCUMENTS));
    let check = |kind, path: &Path, max_block| {
        let check = DatasetCheck { kind, thinking: true, pack_answers: false, max_block, list_records: None, truncated: Default::default() };
        check_dataset(&*model, path, &check, &mut || true).unwrap()
    };
    let report = check(DatasetKind::Text, &dataset, 64);
    assert_eq!((report.records, report.valid_records, report.invalid_total, report.over_max_block), (3, 3, 0, 0));
    assert_eq!(report.tokens.total, report.supervised_tokens.total, "no token is context");
    let tok = data::qwen_tokenizer::QwenBpe::from_file(model.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lengths: Vec<u64> = DOCUMENTS.iter().map(|d| data::text_record::encode_document(&tok, d).unwrap().len() as u64).collect();
    assert_eq!((report.tokens.min, report.tokens.max, report.tokens.total), (*lengths.iter().min().unwrap(), *lengths.iter().max().unwrap(), lengths.iter().sum()), "the tokens the trainer reads, the separator included");
    let over = check(DatasetKind::Text, &dataset, *lengths.iter().min().unwrap() as u32);
    assert_eq!(over.over_max_block, lengths.iter().filter(|l| **l > *lengths.iter().min().unwrap()).count(), "records longer than the row are counted");

    let mixed = write(&model, "mixed.jsonl", &[texts(&["abc"])[0].clone(), chat("cab", "bad")]);
    let as_text = check(DatasetKind::Text, &mixed, 64);
    assert_eq!((as_text.valid_records, as_text.invalid_total, as_text.invalid[0].line), (1, 1, 2));
    let as_chat = check(DatasetKind::Chat, &mixed, 64);
    assert!(as_chat.invalid[0].line == 1 && as_chat.invalid[0].error.contains("check it as `text`"), "a text record is not a conversation: {:?}", as_chat.invalid);
}
