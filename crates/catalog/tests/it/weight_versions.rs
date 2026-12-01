// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving every version of a policy that is trained online, whole
// weights included, from the engine that serves its base, for its clients. If your team needs expertise in serving a
// model while it trains then you can procure our services by sending an email to info@swedishembedded.com.

//! Whole-weight versions of a Qwen3 through the real executor: a published checkpoint directory is a model of its
//! own that answers as a server of exactly those weights answers, names itself in its reply, and leaves the base and
//! the other versions as they were.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use brain_testutil::adapters::{scratch_dir, write_byte_tokenizer};
use capability::{Invocation, Outcome};
use catalog::resident_llm::{QwenResident, QwenServeConfig};
use checkpoint::st::ModelCard;
use llmserve::weight_versions::{Provenance, Snapshot, WeightVersions};
use qwen3::config::QwenConfig;
use qwen3::export::{export_hf, HfDtype, HfExport};
use residency::budget::Budgets;
use residency::{AdapterIdentity, Device, Executor, Policy, ResidentModel};
use serde_json::json;

const BASE: &str = "Qwen/Tiny";
const ID: &str = "Qwen/Tiny:lab:policy:latest";
const PROMPT: &str = "the sky is";
const NEW_TOKENS: u64 = 16;

fn cfg() -> QwenConfig {
    QwenConfig { vocab: 128, ..QwenConfig::tiny() }
}

type Weights = HashMap<String, Vec<f32>>;

struct Fixture {
    dir: brain_testutil::Scratch,
    tokenizer: PathBuf,
}

fn fixture(tag: &str) -> Fixture {
    let dir = scratch_dir(tag);
    let tokenizer = write_byte_tokenizer(&dir.join("tok"));
    Fixture { dir, tokenizer }
}

impl Fixture {
    /// The brain-format file of `weights`: a standalone server's checkpoint.
    fn file(&self, name: &str, weights: &Weights) -> PathBuf {
        let cfg = cfg();
        let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = cfg.param_list().into_iter().map(|(n, len)| (n.clone(), vec![len as u64], weights[&n].clone())).collect();
        let path = self.dir.join(format!("{name}.safetensors"));
        checkpoint::save(path.to_str().unwrap(), cfg.to_json(), &tensors);
        path
    }

    /// The checkpoint directory a full-weight run exports for `weights`.
    fn snapshot(&self, name: &str, weights: &Weights) -> Arc<Snapshot> {
        let out = self.dir.join(name);
        let opts = HfExport { dtype: HfDtype::F32, shard_bytes: u64::MAX, tokenizer_dir: self.tokenizer.parent(), adapter: None };
        export_hf(weights, &cfg(), &out, &opts, &mut || true).expect("the export");
        Snapshot::own(out)
    }

    fn resident(&self, path: &Path) -> Arc<QwenResident> {
        let config = QwenServeConfig { ctx: Some(256), kv_int8: false, max_batch: Some(4), max_prefill_cap: Some(64), ..QwenServeConfig::default() };
        Arc::new(QwenResident::from_card_configured(path.to_str().unwrap(), &ModelCard::new(BASE, "qwen"), self.tokenizer.to_str(), config))
    }
}

fn executor(models: Vec<Arc<dyn ResidentModel>>) -> Executor {
    let mut budgets = Budgets::new();
    budgets.set(Device::Cpu, 8 << 30, 0);
    Executor::start(models, budgets, Policy::default())
}

/// A sampled request under a fixed seed: the toy weights all decode greedily to the same run of one token, so the
/// weights are told apart by what the sampler draws from their distributions.
fn sampled() -> Invocation {
    Invocation::new().set("prompt", json!(PROMPT)).set("chat", json!(false)).set("max_new", json!(NEW_TOKENS)).set("temp", json!(1.0)).set("seed", json!(1))
}

fn ask(exec: &Executor, model: &str) -> Outcome {
    exec.run_blocking(model, "generate", sampled(), |_| {}).unwrap_or_else(|e| panic!("{model}: {e}"))
}

fn text(outcome: &Outcome) -> String {
    outcome.outputs["text"].as_str().expect("a text output").to_string()
}

fn provenance(update: u32) -> Option<Provenance> {
    Some(Provenance { run: "run".into(), epoch: 1, update, base_digest: "sha256:base".into() })
}

#[test]
fn a_version_answers_as_a_server_of_its_weights_does_and_names_itself() {
    let f = fixture("weight-versions-answers");
    let (a, b) = (qwen3::init_weights(&cfg(), 7), qwen3::init_weights(&cfg(), 8));
    let served = f.resident(&f.file("base", &a));
    let exec = executor(vec![served.clone()]);
    let versions = WeightVersions::new(served.clone(), exec.clone());

    let plain_a = executor(vec![f.resident(&f.file("a", &a))]);
    let plain_b = executor(vec![f.resident(&f.file("b", &b))]);
    let (want_a, want_b) = (text(&ask(&plain_a, BASE)), text(&ask(&plain_b, BASE)));
    assert_ne!(want_a, want_b, "the fixture must tell the two weight sets apart");

    let v1 = versions.publish(ID, f.snapshot("snap-a", &a), provenance(1), 2).expect("v1");
    let v2 = versions.publish(ID, f.snapshot("snap-b", &b), provenance(2), 2).expect("v2");
    assert_eq!((v1.id.as_str(), v1.version, v2.id.as_str(), v2.version), ("Qwen/Tiny:lab:policy:latest-v1", 1, "Qwen/Tiny:lab:policy:latest-v2", 2));

    let (got_1, got_2, got_base) = (ask(&exec, &v1.id), ask(&exec, &v2.id), ask(&exec, BASE));
    assert_eq!(text(&got_1), want_a, "v1 holds weights A");
    assert_eq!(text(&got_2), want_b, "v2 answers as a server of weights B does, not as the base does");
    assert_eq!(text(&got_base), want_a, "the base is untouched");

    assert_eq!(AdapterIdentity::from_json(&got_2.outputs["adapter"]).unwrap(), v2, "a reply names the version that decoded it");
    assert_eq!(exec.served_adapter(&v2.id), Some(v2.clone()), "and the listing names the same");
    assert!(got_base.outputs.get("adapter").is_none(), "the base names no version: {:?}", got_base.outputs);
    for e in [exec, plain_a, plain_b] {
        e.shutdown();
    }
}

#[test]
fn a_withdrawn_version_is_unknown_and_the_retained_ones_keep_answering() {
    let f = fixture("weight-versions-retention");
    let weights: Vec<Weights> = (7..10).map(|seed| qwen3::init_weights(&cfg(), seed)).collect();
    let served = f.resident(&f.file("base", &weights[0]));
    let exec = executor(vec![served.clone()]);
    let versions = WeightVersions::new(served.clone(), exec.clone());
    let ids: Vec<String> = weights.iter().enumerate().map(|(i, w)| versions.publish(ID, f.snapshot(&format!("snap-{i}"), w), provenance(i as u32), 2).expect("a version").id).collect();

    let err = exec.run_blocking(&ids[0], "generate", sampled(), |_| {}).unwrap_err();
    assert!(err.contains("no model"), "{err}");
    assert!(!text(&ask(&exec, &ids[1])).is_empty() && !text(&ask(&exec, &ids[2])).is_empty());
    assert_ne!(text(&ask(&exec, &ids[1])), text(&ask(&exec, &ids[2])), "the two retained versions are different weights");
    exec.shutdown();
}
