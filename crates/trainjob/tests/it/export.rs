// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for shipping a fine-tuned model in the
// quantized file format a deployment runs, for its clients. If your team needs
// expertise in model export and weight quantization then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The `export` job through the executor on the toy `qwen3` base: a merged checkpoint, named by its manifest digest or
//! as a model of the model store, leaves as a quantized GGUF in the artifact store by digest; what is not a digest, a
//! plain model name or a declared setting is refused before any work.

use serde_json::{json, Value};
use trainjob::export::{spec, ACTION};

use crate::support::{assert_reservation_returned, data_digest, plain, rig_qwen3, run, run_action, work_is_clean, Frames, BASE};

/// A merged checkpoint of the toy base, installed as `local/<name>`: its manifest digest.
pub fn merged(rig: &crate::support::Rig, name: &str) -> String {
    let train = data_digest(rig, &plain());
    let sft = json!({"base": BASE, "steps": 2, "rank": 2, "lr": 5e-2, "seed": 7, "max_block": 128, "data": json!({"train": {"digest": train.hex()}}).to_string()});
    let adapter = run(rig, sft, &[], &Frames::default()).expect("the adapter").outputs["adapter_digest"].as_str().unwrap().to_string();
    let merge = run_action(rig, trainjob::consolidate::MERGE_ACTION, &trainjob::consolidate::merge_spec(), json!({"base": BASE, "adapter_digest": adapter, "install_as": name}), &[], &Frames::default()).expect("the merge");
    merge.outputs["checkpoint_digest"].as_str().unwrap().to_string()
}

/// The GGUF a report names, read back from the artifact store and verified against its digest.
fn exported(rig: &crate::support::Rig, report: &Value) -> checkpoint::gguf::MmapGguf {
    let digest = report["artifact_digest"].as_str().expect("an artifact digest");
    let path = rig.store.root().join(digest);
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!((trainjob::store::digest_of(&bytes).hex().as_str(), bytes.len() as u64), (digest, report["bytes"].as_u64().unwrap()));
    checkpoint::gguf::MmapGguf::open(path.to_str().unwrap()).unwrap()
}

#[test]
fn a_merged_checkpoint_exports_to_a_quantized_gguf_by_digest_or_by_model_name() {
    let rig = rig_qwen3("export", 16 << 30);
    let checkpoint = merged(&rig, "merged-e");
    let frames = Frames::default();

    let by_digest = run_action(&rig, ACTION, &spec(), json!({"checkpoint_digest": checkpoint}), &[], &frames).expect("the export").outputs;
    assert_eq!((by_digest["status"].as_str(), by_digest["objective"].as_str(), by_digest["format"].as_str(), by_digest["tier"].as_str(), by_digest["architecture"].as_str()), (Some("completed"), Some("export"), Some("gguf"), Some("Q8_0"), Some("qwen3")), "{by_digest}");
    let gguf = exported(&rig, &by_digest);
    assert_eq!(gguf.kv().get("general.architecture").and_then(|v| v.as_str()), Some("qwen3"));
    assert_eq!(gguf.names().len() as u64, by_digest["tensors"].as_u64().unwrap());
    let quantized = gguf.names().iter().filter(|n| gguf.dtype(n) == Some("Q8_0")).count() as u64;
    assert!(quantized > 0 && quantized == by_digest["quantized"].as_u64().unwrap(), "{by_digest}");
    assert!(frames.events().iter().any(|e| e["type"] == "stage"), "the job reports its stages");

    // The same checkpoint installed in the model store exports by its name, at another tier with names kept.
    let by_name = run_action(&rig, ACTION, &spec(), json!({"base": "local/merged-e", "tier": "Q4_K", "keep": "embed_tokens,norm", "name": "toy-merged"}), &[], &Frames::default()).expect("the export by name").outputs;
    let gguf = exported(&rig, &by_name);
    assert_eq!((by_name["tier"].as_str(), gguf.kv().get("general.name").and_then(|v| v.as_str())), (Some("Q4_K"), Some("toy-merged")));
    for name in gguf.names() {
        if name.contains("embed_tokens") || name.contains("norm") {
            assert_eq!(gguf.dtype(name), Some("F32"), "{name} is kept");
        }
    }
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}

#[test]
fn an_export_refuses_what_is_not_a_digest_a_plain_name_or_a_declared_setting_before_any_work() {
    let rig = rig_qwen3("export-door", 16 << 30);
    let dataset = data_digest(&rig, &plain());
    let frames = Frames::default();
    let ask = |params: Value| run_action(&rig, ACTION, &spec(), params, &[], &frames).unwrap_err();
    let some = trainjob::store::digest_of(b"never published").hex();

    assert!(ask(json!({})).contains("exactly once"));
    assert!(ask(json!({"base": BASE, "checkpoint_digest": some})).contains("exactly once"));
    assert!(ask(json!({"checkpoint_digest": "../../etc/passwd"})).contains("64 lowercase hexadecimal"));
    assert!(ask(json!({"checkpoint_digest": some})).contains("not in the artifact store"));
    let e = ask(json!({"checkpoint_digest": dataset.hex()}));
    assert!(e.contains("no checkpoint manifest"), "{e}");
    assert!(ask(json!({"base": "nobody/nothing"})).contains("not in the model store"));
    // The toy base holds brain's own weights file only: an export reads a checkpoint's safetensors.
    assert!(ask(json!({"base": BASE})).contains("safetensors"));
    for base in ["/etc", "../x", "local/toy:acme:chat:v1", "local/../../etc"] {
        let e = ask(json!({"base": base}));
        assert!(!e.contains(rig.dir.to_str().unwrap()), "{base}: {e}");
    }
    assert!(ask(json!({"base": BASE, "tier": "Q4_K_M"})).contains("tier"));
    for keep in [",", "a,,b", "x\ny", &"k".repeat(200), &vec!["k"; 100].join(",")] {
        assert!(ask(json!({"base": BASE, "keep": keep})).contains("keep"), "{keep:?}");
    }
    for arch in ["", "Qwen 3", &"a".repeat(65), "../x"] {
        assert!(ask(json!({"base": BASE, "arch": arch})).contains("arch"), "{arch:?}");
    }
    assert!(ask(json!({"base": BASE, "name": "a\nb"})).contains("name"));
    for path in ["out", "path", "weights", "save", "models_dir"] {
        assert!(ask(json!({"base": BASE, path: "elsewhere"})).contains("unknown param"), "{path}");
    }
    assert!(frames.events().is_empty() && work_is_clean(&rig.work_root));
    assert!(rig.exec.residency().placements.is_empty(), "nothing refused at admission was placed");

    // The GGUF leaves by digest: a server with no artifact store has nowhere to put it.
    let bare = crate::support::rig_with_store_flag("export-no-store", false);
    let e = run_action(&bare, ACTION, &spec(), json!({"base": BASE}), &[], &Frames::default()).unwrap_err();
    assert!(e.contains("artifact store"), "{e}");
}

/// A checkpoint manifest of the one safetensors file `bytes`, published to the rig's artifact store.
fn published_weights(rig: &crate::support::Rig, bytes: &[u8]) -> String {
    let file = rig.store.publish_bytes(bytes).unwrap();
    let manifest = json!({"format": trainjob::consolidate::MANIFEST_FORMAT, "files": [{"name": "model.safetensors", "digest": file.hex()}]});
    rig.store.publish_bytes(manifest.to_string().as_bytes()).unwrap().hex()
}

/// A safetensors file declaring one F32 tensor of `shape`, followed by `data_len` bytes of data.
fn weights_declaring(shape: [u64; 2], data_len: usize) -> Vec<u8> {
    let declared = shape[0] * shape[1] * 4;
    let header = json!({"w": {"dtype": "F32", "shape": shape, "data_offsets": [0, declared]}}).to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.resize(bytes.len() + data_len, 0);
    bytes
}

#[test]
fn a_published_checkpoint_that_is_not_weights_or_is_planted_in_the_store_is_refused_without_a_path_of_the_server() {
    let rig = rig_qwen3("export-hostile", 16 << 30);
    let ask = |digest: String| run_action(&rig, ACTION, &spec(), json!({"checkpoint_digest": digest, "arch": "qwen3"}), &[], &Frames::default()).unwrap_err();
    let names_no_path = |e: &str| !e.contains(rig.dir.to_str().unwrap()) && !e.contains(rig.work_root.to_str().unwrap());

    // Data cut short of what the header declares, and a file that is no safetensors at all.
    for bytes in [weights_declaring([32, 32], 100), b"not a safetensors file".to_vec()] {
        let e = ask(published_weights(&rig, &bytes));
        assert!(e.contains("is not a safetensors file") && names_no_path(&e), "{e}");
    }

    // A link planted in the store under a weights file's digest is no artifact: it is not followed out of the store.
    let outside = rig.dir.join("outside.safetensors");
    std::fs::write(&outside, weights_declaring([32, 32], 32 * 32 * 4)).unwrap();
    let planted = published_weights(&rig, b"weights as published");
    let manifest: Value = serde_json::from_slice(&std::fs::read(rig.store.root().join(&planted)).unwrap()).unwrap();
    let file = rig.store.root().join(manifest["files"][0]["digest"].as_str().unwrap());
    std::fs::remove_file(&file).unwrap();
    std::os::unix::fs::symlink(&outside, &file).unwrap();
    let e = ask(planted);
    assert!(e.contains("not in the artifact store") && names_no_path(&e), "{e}");
    assert!(work_is_clean(&rig.work_root));
    assert_reservation_returned(&rig);
}
