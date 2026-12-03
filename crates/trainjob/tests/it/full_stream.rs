// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving the weights of a model while it is trained on the rollouts
// its own earlier versions produced, for its clients. If your team needs expertise in online full-weight
// reinforcement learning then you can procure our services by sending an email to info@swedishembedded.com.

//! A policy-gradient job over every weight of the base, fed while it runs (`stream` with `publish_weights`), end to
//! end on the CPU backend with the toy `qwen3` base served beside the training workload: the weights the run starts
//! from are served as version 1, each step publishes the next version as a model of its own (`<id>-v<N>`) that
//! `/v1/models` lists and answers from, a reply names the version that decoded it, the versions beyond the retention
//! are withdrawn, and the last version's weights are the checkpoint the job leaves.

use apiserve::{router, AppState, Provider};
use axum::http::{Method, StatusCode};
use serde_json::{json, Value};

use crate::stream::{call, create, frames_until, group, of_type, post, sizes};
use crate::support::{rig_stream, BASE};

const POLICY: &str = "local/toy:lab:weights:latest";

fn version(n: u64) -> String {
    llmserve::version_retention::version_id(POLICY, n)
}

fn full_job(stream: Value, extra: Value) -> Value {
    let mut params = json!({"base": BASE, "objective": "policy_gradient", "loss_agg": "token-sum", "kl_beta": 0.0, "behaviour": "recorded", "lr": 2e-2, "seed": 7, "max_block": 128, "stream": stream.to_string()});
    params.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    json!({"model": trainjob::MODEL, "action": trainjob::ACTION, "params": params})
}

/// The version snapshots the jobs under `work_root` still hold in their own directories (`<job>/run/versions/*`): what
/// stays on the disk beside the copies the serving bank owns.
fn snapshots_in_jobs(work_root: &std::path::Path) -> Vec<std::path::PathBuf> {
    let dirs = |p: &std::path::Path| std::fs::read_dir(p).into_iter().flatten().flatten().map(|e| e.path()).collect::<Vec<_>>();
    dirs(work_root).iter().filter(|p| p.is_dir()).flat_map(|job| dirs(&job.join("run").join("versions"))).collect()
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
    // The bank owns what it serves; the job keeps no snapshot of a published version, so a withdrawn version's bytes
    // leave the disk (a run of hundreds of steps would otherwise keep one checkpoint per step until it ends).
    assert_eq!(snapshots_in_jobs(&rig.work_root), Vec::<std::path::PathBuf>::new());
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

async fn hold(app: &axum::Router, job: &str, version: u64, held: bool) -> (StatusCode, Value) {
    let body = json!({"version": version, "held": held}).to_string().into_bytes();
    call(app, Method::POST, &format!("/v1/jobs/{job}/hold"), Some(("application/json", body))).await
}

/// A held version stays served beside the retained ones while newer versions publish; let go, it is withdrawn once it is
/// older than the retained ones; a version no longer served cannot be held.
#[tokio::test(flavor = "multi_thread")]
async fn a_held_weight_version_stays_served_past_the_retention_until_it_is_let_go() {
    let rig = rig_stream("full-stream-hold");
    let app = router(AppState::new(rig.exec.clone(), "sk-brain-test", Provider::OpenAI).with_training(true));
    let sizes = sizes(&rig);
    let tokens = (sizes[0] + sizes[1]) as u64;
    let id = create(&app, full_job(json!({"publish_weights": POLICY, "publish_every": 1, "max_staleness": 0, "step_tokens": tokens, "queue_tokens": tokens, "retain_versions": 1}), json!({}))).await;
    assert!(listed(&app, &version(1)).await.is_some());
    let (status, held) = hold(&app, &id, 1, true).await;
    assert_eq!((status, held["version_id"].clone()), (StatusCode::OK, json!(version(1))), "{held}");

    for (n, key) in [(2, "g1"), (3, "g2")] {
        assert_eq!(post(&app, &id, "", group(sizes, key, n)).await.0, StatusCode::OK);
        assert!(listed(&app, &version(n)).await.is_some());
    }
    assert!(is_listed(&app, &version(1)).await, "held, version 1 stays served past the retention of one");
    assert!(!is_listed(&app, &version(2)).await, "the unheld version beyond the retention is withdrawn");
    assert_eq!(chat(&app, &version(1)).await.0, StatusCode::OK);

    assert_eq!(hold(&app, &id, 1, false).await.0, StatusCode::OK);
    assert!(!is_listed(&app, &version(1)).await, "let go, it is older than the retained version and is withdrawn");
    let (status, gone) = hold(&app, &id, 2, true).await;
    assert_eq!(status, StatusCode::CONFLICT, "a version no longer served cannot be held: {gone}");
    assert_eq!(call(&app, Method::POST, &format!("/v1/jobs/{id}/finish"), None).await.0, StatusCode::OK);
    frames_until(&app, &id, 0, |_| false).await;
}

/// A run that starts from a version this server serves (a rollback to an anchor): its first published version is that
/// version's weights, under the new id, even after the version it started from is let go.
#[tokio::test(flavor = "multi_thread")]
async fn a_full_weight_stream_starts_from_a_served_version_and_refuses_what_is_not_one() {
    let rig = rig_stream("full-stream-start-weights");
    let app = router(AppState::new(rig.exec.clone(), "sk-brain-test", Provider::OpenAI).with_training(true));
    let sizes = sizes(&rig);
    let tokens = (sizes[0] + sizes[1]) as u64;
    let doc = |extra: Value| {
        let mut doc = json!({"publish_weights": POLICY, "publish_every": 1, "max_staleness": 0, "step_tokens": tokens, "queue_tokens": tokens, "retain_versions": 1});
        doc.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        doc
    };
    let id = create(&app, full_job(doc(json!({})), json!({}))).await;
    assert!(listed(&app, &version(1)).await.is_some());
    assert_eq!(hold(&app, &id, 1, true).await.0, StatusCode::OK);
    for (n, key) in [(2, "g1"), (3, "g2")] {
        assert_eq!(post(&app, &id, "", group(sizes, key, n)).await.0, StatusCode::OK);
        assert!(listed(&app, &version(n)).await.is_some());
    }
    assert_eq!(call(&app, Method::POST, &format!("/v1/jobs/{id}/finish"), None).await.0, StatusCode::OK);
    let (frames, _) = frames_until(&app, &id, 0, |_| false).await;
    let anchor = of_type(&frames, "published")[0]["digest"].clone();
    assert!(is_listed(&app, &version(1)).await, "the held anchor outlives the job that published it");

    let refused = |body: Value| {
        let app = app.clone();
        async move {
        let (status, why) = call(&app, Method::POST, "/v1/jobs", Some(("application/json", body.to_string().into_bytes()))).await;
        (status, why.to_string())
        }
    };
    let other = "local/toy:lab:rollback:latest";
    for (start, named) in [(version(2), "withdrawn"), ("local/toy:lab:ghost:latest-v1".to_string(), "never served"), ("Qwen/Qwen3-0.6B".to_string(), "the base")] {
        let (status, why) = refused(full_job(doc(json!({"publish_weights": other, "start_weights": {"version": start}})), json!({}))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{named}: {why}");
        assert!(why.contains("start_weights"), "{named}: {why}");
    }
    let adapter = json!({"publish_adapter": "local/toy:lab:a:v1", "publish_every": 1, "step_tokens": 8, "queue_tokens": 8, "start_weights": {"version": version(1)}});
    assert!(trainjob::stream::StreamRefs::parse(&adapter.to_string()).unwrap_err().contains("start_weights"), "an adapter stream starts from an adapter");

    let rolled = create(&app, full_job(doc(json!({"publish_weights": other, "start_weights": {"version": version(1)}})), json!({}))).await;
    let id = llmserve::version_retention::version_id(other, 1);
    let first = listed(&app, &id).await;
    assert!(first.is_some(), "the run's first version is served: {}", call(&app, Method::GET, &format!("/v1/jobs/{rolled}"), None).await.1);
    assert_eq!(call(&app, Method::POST, &format!("/v1/jobs/{rolled}/finish"), None).await.0, StatusCode::OK);
    let (frames, _) = frames_until(&app, &rolled, 0, |_| false).await;
    let first = of_type(&frames, "published")[0];
    assert_eq!((first["version"].clone(), first["version_id"].clone(), first["digest"].clone()), (json!(1), json!(id), anchor), "{frames:?}");
}
