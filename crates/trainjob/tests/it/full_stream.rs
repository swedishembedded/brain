// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving the weights of a model while it is trained on the rollouts
// its own earlier versions produced, for its clients. If your team needs expertise in online full-weight
// reinforcement learning then you can procure our services by sending an email to info@swedishembedded.com.

//! A policy-gradient job over every weight of the base, fed while it runs (`stream` with `publish_weights`), end to
//! end on the CPU backend with the toy `qwen3` base served beside the training workload: the weights the run starts
//! from are served as version 1, each step publishes the next version as a model of its own (`<id>:v<N>`) that
//! `/v1/models` lists and answers from, a reply names the version that decoded it, the versions beyond the retention
//! are withdrawn, and the last version's weights are the checkpoint the job leaves.

use apiserve::{router, AppState, Provider};
use axum::http::{Method, StatusCode};
use serde_json::{json, Value};

use crate::stream::{call, create, frames_until, group, of_type, post, sizes};
use crate::support::{rig_stream, BASE};

const POLICY: &str = "local/toy:lab:weights";

fn version(n: u64) -> String {
    format!("{POLICY}:v{n}")
}

fn full_job(stream: Value, extra: Value) -> Value {
    let mut params = json!({"base": BASE, "objective": "policy_gradient", "loss_agg": "token-sum", "kl_beta": 0.0, "behaviour": "recorded", "lr": 2e-2, "seed": 7, "max_block": 128, "stream": stream.to_string()});
    params.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    json!({"model": trainjob::MODEL, "action": trainjob::ACTION, "params": params})
}

/// The listing's card of `id`, waiting (bounded) until it is there.
async fn listed(app: &axum::Router, id: &str) -> Option<Value> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(300);
    loop {
        let (_, listing) = call(app, Method::GET, "/v1/models", None).await;
        if let Some(card) = listing["data"].as_array().into_iter().flatten().find(|m| m["id"] == id) {
            return Some(card.clone());
        }
        if std::time::Instant::now() > deadline {
            return None;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

async fn is_listed(app: &axum::Router, id: &str) -> bool {
    let (_, listing) = call(app, Method::GET, "/v1/models", None).await;
    listing["data"].as_array().into_iter().flatten().any(|m| m["id"] == id)
}

/// A sampled chat reply of `model` under a fixed seed.
async fn chat(app: &axum::Router, model: &str) -> (StatusCode, Value) {
    let body = json!({"model": model, "messages": [{"role": "user", "content": "cab"}], "max_tokens": 8, "temperature": 1.0, "seed": 3, "policy_trace": true});
    call(app, Method::POST, "/v1/chat/completions", Some(("application/json", body.to_string().into_bytes()))).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_full_weight_stream_serves_each_version_it_publishes_and_names_it_in_every_reply() {
    let rig = rig_stream("full-stream-life");
    let app = router(AppState::new(rig.exec.clone(), "sk-brain-test", Provider::OpenAI).with_training(true));
    let sizes = sizes(&rig);
    let tokens = (sizes[0] + sizes[1]) as u64;
    let id = create(&app, full_job(json!({"publish_weights": POLICY, "publish_every": 1, "max_staleness": 0, "step_tokens": tokens, "queue_tokens": tokens, "retain_versions": 2}), json!({}))).await;

    // The weights the run starts from are served before any group: the first rollouts are drawn from them.
    let first = listed(&app, &version(1)).await.expect("the starting weights are served as version 1");
    assert_eq!(first["adapter"]["version"], json!(1), "{first}");
    let (status, started) = chat(&app, &version(1)).await;
    assert_eq!((status, started["brain"]["policy_version"].clone()), (StatusCode::OK, json!(1)), "{started}");
    let v1_trace = started["policy_trace"]["generation_log_probs"].clone();
    assert!(v1_trace.as_array().is_some_and(|t| !t.is_empty()), "{started}");

    // A group is a step; its step publishes the next version, which the server lists and answers from, beside the
    // first (two are retained).
    assert_eq!(post(&app, &id, "", group(sizes, "g1", 1)).await.0, StatusCode::OK);
    assert!(listed(&app, &version(2)).await.is_some(), "the first trained version is served");
    let (status, reply) = chat(&app, &version(2)).await;
    assert_eq!((status, reply["brain"]["policy_version"].clone()), (StatusCode::OK, json!(2)), "{reply}");
    assert!(is_listed(&app, &version(1)).await, "the version before it is retained");
    assert_ne!(reply["policy_trace"]["generation_log_probs"], v1_trace, "the step changed the weights: the same request is scored differently by the next version");

    // The next step publishes version 3 and withdraws version 1; a request for it is an unknown model.
    assert_eq!(post(&app, &id, "", group(sizes, "g2", 2)).await.0, StatusCode::OK);
    assert!(listed(&app, &version(3)).await.is_some());
    assert!(!is_listed(&app, &version(1)).await, "the oldest version is withdrawn beyond the retention");
    let (status, gone) = chat(&app, &version(1)).await;
    assert_ne!(status, StatusCode::OK, "{gone}");

    let (status, finishing) = call(&app, Method::POST, &format!("/v1/jobs/{id}/finish"), None).await;
    assert_eq!((status, finishing["finishing"].clone()), (StatusCode::OK, json!(true)), "{finishing}");
    let (frames, _) = frames_until(&app, &id, 0, |_| false).await;
    let (status, result) = call(&app, Method::GET, &format!("/v1/jobs/{id}/result"), None).await;
    assert_eq!(status, StatusCode::OK, "{result}: {frames:?}");

    let published: Vec<(u64, u64)> = of_type(&frames, "published").iter().map(|f| (f["version"].as_u64().unwrap(), f["step"].as_u64().unwrap())).collect();
    assert_eq!(published, [(1, 0), (2, 1), (3, 2)], "the start, then each step; the last step was published already: {frames:?}");
    let last = (*of_type(&frames, "published").last().unwrap()).clone();
    assert_eq!(last["version_id"], json!(version(3)));
    let outputs = &result["outputs"];
    assert_eq!(outputs["objective"], json!("full_policy_gradient"), "{outputs}");
    assert_eq!(format!("sha256:{}", outputs["weights_sha256"].as_str().unwrap().trim_start_matches("sha256:")), last["digest"].as_str().unwrap(), "the last version is the weights of the checkpoint the job leaves");
    assert!(outputs["checkpoint_digest"].is_string(), "the checkpoint is in the artifact store: {outputs}");
    let lineage = &last["lineage"];
    assert_eq!((lineage["epoch"].clone(), lineage["update"].clone()), (json!(1), json!(2)), "{last}");
}

#[test]
fn a_stream_that_publishes_weights_is_refused_what_an_adapter_is() {
    let rig = rig_stream("full-stream-refusals");
    let stream = json!({"publish_weights": POLICY, "publish_every": 1, "step_tokens": 8, "queue_tokens": 8}).to_string();
    for (field, value, named) in [("rank", json!(4), "rank"), ("adapter_id", json!("local/toy:a:b:c"), "adapter_id"), ("base_format", json!("bf16"), "base_format"), ("return_adapter", json!(true), "return_adapter")] {
        let mut inv = capability::Invocation::new();
        inv.params = full_job(serde_json::from_str(&stream).unwrap(), json!({field: value}))["params"].clone();
        let spec = trainjob::request::action_spec();
        let refused = spec.validate_served(inv).and_then(|inv| trainjob::request::Request::from_invocation(&inv)).unwrap_err();
        assert!(refused.contains(named) && refused.contains("publish_weights"), "{field}: {refused}");
    }
    let both = json!({"publish_weights": POLICY, "publish_adapter": "local/toy:lab:a:v1", "publish_every": 1, "step_tokens": 8, "queue_tokens": 8}).to_string();
    let mut inv = capability::Invocation::new();
    inv.params = full_job(serde_json::from_str(&both).unwrap(), json!({}))["params"].clone();
    let refused = trainjob::request::action_spec().validate_served(inv).and_then(|inv| trainjob::request::Request::from_invocation(&inv)).unwrap_err();
    assert!(refused.contains("exactly one of publish_adapter"), "{refused}");
    drop(rig);
}

/// A job that ended after publishing a version and was started again under its resume key continues from the weights
/// of its saved state: it offers them, they are the version already served (the same weights keep their version), and
/// the next step publishes the version after it.
#[tokio::test(flavor = "multi_thread")]
async fn a_resumed_full_weight_stream_republishes_the_version_it_continues_from() {
    let rig = rig_stream("full-stream-resume");
    let app = router(AppState::new(rig.exec.clone(), "sk-brain-test", Provider::OpenAI).with_training(true));
    let sizes = sizes(&rig);
    let tokens = (sizes[0] + sizes[1]) as u64;
    let body = full_job(json!({"publish_weights": POLICY, "publish_every": 1, "step_tokens": tokens, "queue_tokens": 4 * tokens, "retain_versions": 3}), json!({"resume_key": "full-k1", "checkpoint_every": 1}));
    let id = create(&app, body.clone()).await;
    assert_eq!(post(&app, &id, "", group(sizes, "g1", 0)).await.0, StatusCode::OK);
    let (frames, _) = frames_until(&app, &id, 0, |f| f["type"] == "step" && f["step"] == 1).await;
    let before = of_type(&frames, "published").iter().map(|f| (f["version"].clone(), f["step"].clone(), f["digest"].clone())).collect::<Vec<_>>();
    assert_eq!(before.iter().map(|(v, s, _)| (v.clone(), s.clone())).collect::<Vec<_>>(), [(json!(1), json!(0)), (json!(2), json!(1))], "{frames:?}");
    assert_eq!(call(&app, Method::DELETE, &format!("/v1/jobs/{id}"), None).await.0, StatusCode::OK);

    let resumed = create(&app, body).await;
    let (frames, _) = frames_until(&app, &resumed, 0, |f| f["type"] == "stream").await;
    let started = of_type(&frames, "stream")[0];
    assert_eq!((started["epoch"].clone(), started["version"].clone()), (json!(2), json!(2)), "the resumed job knows the newest served version: {started}");

    // A step reports the versions its publisher made: the weights it continues from, which are the version already
    // served (the same weights keep their version), and the step's own.
    assert_eq!(post(&app, &resumed, "?epoch=2", group(sizes, "g2", 2)).await.0, StatusCode::OK);
    let (frames, _) = frames_until(&app, &resumed, 0, |f| f["type"] == "step" && f["step"] == 2).await;
    let published: Vec<(Value, Value, Value)> = of_type(&frames, "published").iter().map(|f| (f["version"].clone(), f["step"].clone(), f["digest"].clone())).collect();
    assert_eq!(published.iter().map(|(v, s, _)| (v.clone(), s.clone())).collect::<Vec<_>>(), [(json!(2), json!(1)), (json!(3), json!(2))], "{frames:?}");
    assert_eq!(published[0].2, before[1].2, "the weights it continues from are the version already served");
    assert_ne!(published[1].2, published[0].2);
    assert!(listed(&app, &version(3)).await.is_some(), "the next step published the version after it");

    assert_eq!(call(&app, Method::POST, &format!("/v1/jobs/{resumed}/finish"), None).await.0, StatusCode::OK);
    frames_until(&app, &resumed, 0, |_| false).await;
    let (status, result) = call(&app, Method::GET, &format!("/v1/jobs/{resumed}/result"), None).await;
    assert_eq!((status, result["outputs"]["resume"]["resumed_at"].clone(), result["outputs"]["steps_completed"].clone()), (StatusCode::OK, json!(1), json!(2)), "{result}");
}
