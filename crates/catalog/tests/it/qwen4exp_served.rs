// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for serving new model families behind one API for its clients. If your
// team needs expertise in model serving then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Qwen4 through the catalog: the four-layer real-weight slice (`testdata/qwen4exp/slice4`, from
//! `tools/goldens/qwen4exp_dump_real_slice.py`, with the Qwen3.5 vocabulary's `tokenizer.json` beside it) as a
//! directory resident, activated on the first card, asked a chat request. Four layers of forty answer nonsense, so what
//! is checked is the plumbing: the prompt is the release's own chat encoding (the reasoning-effort turn, the
//! generation prompt), the scheduler generates the asked number of tokens, the reply comes back as text.

use capability::Invocation;
use catalog::resident_qwen35::Qwen35Sizing;
use catalog::resident_qwen4exp::{parse_request, Qwen4Resident};
use qwen4exp::encoding::{parse_messages, render_tokens, EncodeOptions, ReasoningEffort};
use residency::{Device, InstanceKey, ResidentModel};

const MESSAGES: &str = r#"[{"role": "user", "content": "Name a prime number."}]"#;

#[test]
fn the_real_weight_slice_answers_a_chat_request_through_the_catalog() {
    let slice = brain_testutil::testdata_path("qwen4exp/slice4");
    if !slice.join("model.safetensors.index.json").exists() || !slice.join("tokenizer.json").exists() {
        brain_testutil::skip(&format!("{} with a tokenizer.json is absent (tools/goldens/qwen4exp_dump_real_slice.py)", slice.display()));
        return;
    }
    let sizing = Qwen35Sizing { ctx: 256, max_batch: 2, ..Qwen35Sizing::default() };
    let resident = Qwen4Resident::from_hf_dir(slice.to_str().unwrap(), "Qwen/Qwen4-35B-A3B-slice4", sizing).unwrap_or_else(|e| panic!("{e}"));
    let manifest = resident.manifest();
    assert_eq!(manifest.max_context_tokens, Some(256));
    assert!(resident.estimate(&InstanceKey::new("Qwen/Qwen4-35B-A3B-slice4", "default")).vram > 8 << 30, "the BF16 slice is charged as stored");

    // The prompt is the release's encoding of the messages, effort off: the generation prompt closes the think block.
    let inv = Invocation::new()
        .set("messages", serde_json::json!(MESSAGES))
        .set("reasoning_effort", serde_json::json!("off"))
        .set("max_new", serde_json::json!(4))
        .set("temp", serde_json::json!(0.0));
    let (tok, _) = resident.tokenizer().unwrap_or_else(|e| panic!("{e}"));
    let req = parse_request(&tok, &inv).unwrap_or_else(|e| panic!("{e}"));
    let options = EncodeOptions { add_generation_prompt: true, reasoning_effort: Some(ReasoningEffort::Off), ..EncodeOptions::default() };
    let want = render_tokens(&tok, &parse_messages(MESSAGES).unwrap(), &[], &options).unwrap();
    assert_eq!(req.ids, want, "the prompt is the release's chat encoding");
    assert!(!req.thinking_open && req.prefill_len > 0);

    let key = InstanceKey::new("Qwen/Qwen4-35B-A3B-slice4", "default");
    let mut instance = resident.activate(&key, Device::Gpu(0)).unwrap_or_else(|e| panic!("{e}"));
    let outcome = instance.run("generate", &inv, &mut |_| {}).unwrap_or_else(|e| panic!("{e}"));
    let text = outcome.outputs.get("text").and_then(|t| t.as_str()).expect("a text output");
    println!("qwen4exp slice4 served reply (meaningless, four layers of forty): {text:?}");
}
