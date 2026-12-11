// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for serving new model families behind one API for its clients. If your
// team needs expertise in model serving then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Qwen4 through the catalog: the four-layer real-weight slice (`testdata/qwen4exp/slice4`, from
//! `tools/goldens/qwen4exp_dump_real_slice.py`, with the Qwen3.5 vocabulary's `tokenizer.json` beside it) as a
//! directory resident, activated on the first card, asked a chat request. Four layers of forty answer nonsense, so what
//! is checked is the plumbing: the prompt is the release's own chat encoding (the reasoning-effort turn, the
//! generation prompt), the scheduler generates the asked number of tokens, the reply comes back as text; placed over two
//! cards it answers as one card does.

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

/// The slice placed over two cards too small for it alone (its layers split 2 + 2, each card charged its share) answers a
/// greedy chat request with the single card's text.
#[test]
fn the_real_weight_slice_split_over_two_cards_answers_as_one_card_does() {
    use residency::MultiDeviceResidentModel;
    let slice = brain_testutil::testdata_path("qwen4exp/slice4");
    if !slice.join("model.safetensors.index.json").exists() || !slice.join("tokenizer.json").exists() {
        brain_testutil::skip(&format!("{} with a tokenizer.json is absent (tools/goldens/qwen4exp_dump_real_slice.py)", slice.display()));
        return;
    }
    // This binary's ambient device is the CPU backend: the two cards are driven through CUDA on this thread.
    if gpu_core::defaults::Hardware::detected().cuda_cards() & 0b11 != 0b11 {
        brain_testutil::skip_unavailable("the split needs gpu0 and gpu1 driven by CUDA");
        return;
    }
    let _cuda = gpu_core::backend_scope(gpu_core::Backend::Cuda);
    let sizing = Qwen35Sizing { ctx: 256, max_batch: 2, ..Qwen35Sizing::default() };
    let id = "Qwen/Qwen4-35B-A3B-slice4";
    let resident = Qwen4Resident::from_hf_dir(slice.to_str().unwrap(), id, sizing).unwrap_or_else(|e| panic!("{e}"));
    let key = InstanceKey::new(id, "default");
    let inv = Invocation::new()
        .set("messages", serde_json::json!(MESSAGES))
        .set("reasoning_effort", serde_json::json!("off"))
        .set("max_new", serde_json::json!(4))
        .set("temp", serde_json::json!(0.0));
    let answer = |mut instance: Box<dyn residency::Instance>| {
        let outcome = instance.run("generate", &inv, &mut |_| {}).unwrap_or_else(|e| panic!("{e}"));
        outcome.outputs.get("text").and_then(|t| t.as_str()).expect("a text output").to_string()
    };
    let single = answer(resident.activate(&key, Device::Gpu(0)).unwrap_or_else(|e| panic!("{e}")));

    let half = resident.estimate(&key).vram / 2 + (1 << 30);
    resident.place_on(&[(0, half), (1, half)], 0).unwrap_or_else(|e| panic!("{e}"));
    let cost = resident.estimate_multi(&key);
    assert_eq!(cost.devices().collect::<Vec<_>>(), [Device::Gpu(0), Device::Gpu(1)], "{}", resident.placement());
    assert!(resident.activate_multi(&key, &[Device::Gpu(0)]).is_err(), "only the planned cards");
    let split = answer(resident.activate_multi(&key, &[Device::Gpu(1), Device::Gpu(0)]).unwrap_or_else(|e| panic!("{e}")));
    println!("qwen4exp slice4 over {}: {split:?}", resident.placement());
    assert_eq!(split, single, "the split answers as the single card");
}

/// A pulled release is the `weights` role (named for its repo) with its `tokenizer.json` beside it; the provider built
/// over nothing refuses by naming the pull.
#[test]
fn a_pulled_release_resolves_to_its_directory_and_the_provider_refuses_without_one() {
    use catalog::resident_qwen4exp::{Qwen4Provider, Qwen4Spec};
    use capability::Provider;
    use brain_modelstore::inventory::{ArtifactKind, ArtifactRecord, Completeness};
    use brain_modelstore::resolve::{resolve, ArchSpec, Resolution};

    let Some(tokenizer) = ["slice4"].iter().map(|d| brain_testutil::testdata_path(&format!("qwen4exp/{d}/tokenizer.json"))).find(|p| p.is_file()) else {
        brain_testutil::skip("testdata/qwen4exp/slice4/tokenizer.json is absent (scripts/data/fetch-testdata.sh)");
        return;
    };
    let scratch = brain_testutil::Scratch::dir("qwen4exp-spec");
    let root = scratch.path().to_path_buf();
    let repo = root.join("Qwen").join("Qwen4-35B-A3B");
    std::fs::create_dir_all(&repo).unwrap();
    std::fs::copy(brain_testutil::repo_path("crates/qwen4exp/tests/fixtures/config.json"), repo.join("config.json")).unwrap();
    std::fs::copy(&tokenizer, repo.join("tokenizer.json")).unwrap();
    // A second repo beside it makes the store root the records' common ancestor, as in a real store.
    let other = root.join("Qwen").join("Qwen3.8-27B-FP8");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(other.join("config.json"), r#"{"architectures": ["Qwen3_5ForConditionalGeneration"]}"#).unwrap();
    let complete = |path: std::path::PathBuf, kind| ArtifactRecord { path, size: 1, mtime_ns: 0, kind, completeness: Completeness::Complete };
    let records = vec![complete(repo.clone(), ArtifactKind::HfDir), complete(repo.join("tokenizer.json"), ArtifactKind::TokenizerJson), complete(other, ArtifactKind::HfDir)];
    let specs: Vec<&dyn ArchSpec> = vec![&Qwen4Spec];
    match resolve("qwen4exp", &records, &specs, &std::collections::BTreeMap::new()) {
        Resolution::Resolved(assembly) => {
            assert_eq!(assembly.roles["weights"], repo);
            assert_eq!(assembly.id, "Qwen/Qwen4-35B-A3B");
        }
        other => panic!("expected the pulled directory to resolve, got {other:?}"),
    }

    let provider = Qwen4Provider::new(None);
    assert!(provider.manifest().actions.iter().any(|a| a.name == "generate"));
    let err = provider.action("generate").expect("generate").run(&Invocation::new(), &mut |_| {}).unwrap_err();
    assert!(err.contains("brain pull Qwen/Qwen4-35B-A3B"), "{err}");
}
