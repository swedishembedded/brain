// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for evaluating freshly trained model candidates on the server that trained
// them, without a restart, for its clients. If your team needs expertise in training and serving on shared
// accelerators then you can procure our services by sending an email to info@swedishembedded.com.

//! A checkpoint a job installs in the running server's own model store is served by name on that server, with no
//! restart: `full_train` with `install_as` on a `brain serve --training` over a toy base, then `/v1/models` lists the
//! installed name before any request names it and a chat completion against it answers, while a name that is not in
//! the store, or that would lead out of it, is refused. The job's result names the base it trained from and the
//! checkpoint it installed by their checkpoint-manifest digests.

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use brain_testutil::Scratch;
use serde_json::{json, Value};

#[path = "../../../sdk/tests/chat_fixture/common.rs"]
mod fixture;

const BASE: &str = "local/toy";
const INSTALLED: &str = "local/candidate-1";

/// A model store holding the toy `qwen3` base as `local/toy`, and an empty artifact store holding the training
/// records. Returns the records' digest.
fn stores(dir: &Path) -> String {
    let made = fixture::qwen3_model_dir_of("serve-installed-base", qwen3::QwenConfig::tiny());
    let base = dir.join("models").join(BASE);
    std::fs::create_dir_all(&base).unwrap();
    std::fs::copy(made.join("model.safetensors"), base.join("model.brain.safetensors")).unwrap();
    for file in ["tokenizer.json", "tokenizer_config.json"] {
        std::fs::copy(made.join(file), base.join(file)).unwrap();
    }
    std::fs::create_dir_all(dir.join("artifacts")).unwrap();
    let records: Vec<String> = [("cab", "bad"), ("fed", "dad"), ("ace", "cab"), ("bag", "egg")]
        .iter()
        .map(|(u, a)| json!({"messages": [{"role": "user", "content": u, "train": false}, {"role": "assistant", "content": a, "train": true}], "tools": []}).to_string())
        .collect();
    let store = trainjob::ArtifactStore::open(&dir.join("artifacts")).unwrap();
    store.publish_bytes(records.join("\n").as_bytes()).unwrap().hex()
}

/// `brain serve --training` on the CPU over the two stores, one OpenAI surface on a free port.
fn serve(dir: &Path) -> Child {
    let mut cmd = Command::new(brain_testutil::package_bin("brain"));
    cmd.args(["--device", "cpu", "--backend", "cpu", "serve", "--seed", "1", "--openai", "127.0.0.1:0", "--training", "--models-dir"])
        .arg(dir.join("models"))
        .arg("--artifact-store")
        .arg(dir.join("artifacts"))
        .arg("--train-work-dir")
        .arg(dir.join("work"))
        .arg("--runtime-dir")
        .arg(dir.join("run"))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        // What it serves comes from its flags alone.
        .env_clear()
        .env("HOME", dir.join("home"))
        .env("TMPDIR", dir.join("tmp"));
    cmd.spawn().expect("spawn brain serve")
}

/// The host and key of the one HTTP surface `child` publishes, once it listens.
fn wait_for_surface(child: &mut Child, run: &Path) -> (String, String) {
    let record = run.join(format!("serve-{}.json", child.id()));
    let deadline = Instant::now() + Duration::from_secs(120);
    while Instant::now() < deadline {
        if let Some(value) = std::fs::read_to_string(&record).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) {
            let surface = &value["surfaces"][0];
            let host = surface["url"].as_str().unwrap().strip_prefix("http://").unwrap().split('/').next().unwrap().to_string();
            return (host, surface["key"].as_str().unwrap().to_string());
        }
        if let Ok(Some(status)) = child.try_wait() {
            panic!("brain serve exited with {status} before listening; stderr:\n{}", stop(child));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    panic!("brain serve never published {}; stderr:\n{}", record.display(), stop(child));
}

/// One request; the status and the JSON body (`Null` when the body is not JSON).
fn call(host: &str, key: &str, method: &str, path: &str, body: Option<&Value>) -> (u16, Value) {
    let mut stream = std::net::TcpStream::connect(host).expect("connect to the published URL");
    stream.set_read_timeout(Some(Duration::from_secs(300))).unwrap();
    let body = body.map(Value::to_string).unwrap_or_default();
    write!(stream, "{method} {path} HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).ok();
    let status = response.split(' ').nth(1).and_then(|s| s.parse().ok()).unwrap_or_else(|| panic!("no status line: {response}"));
    let body = response.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or_default();
    (status, serde_json::from_str(body).unwrap_or(Value::Null))
}

/// The ids `/v1/models` lists.
fn listed(host: &str, key: &str) -> Vec<String> {
    let (status, value) = call(host, key, "GET", "/v1/models", None);
    assert_eq!(status, 200, "{value}");
    value["data"].as_array().expect("a data array").iter().map(|m| m["id"].as_str().unwrap().to_string()).collect()
}

/// The result of job `id`, once it has one.
fn result_of(host: &str, key: &str, id: &str) -> (u16, Value) {
    let deadline = Instant::now() + Duration::from_secs(900);
    loop {
        let (status, value) = call(host, key, "GET", &format!("/v1/jobs/{id}/result"), None);
        if status != 409 || Instant::now() > deadline {
            return (status, value);
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

/// Stop `child` and return what it wrote on stderr.
fn stop(child: &mut Child) -> String {
    // SAFETY: signalling our own child by pid.
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    let deadline = Instant::now() + Duration::from_secs(60);
    while child.try_wait().ok().flatten().is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(100));
    }
    child.kill().ok();
    child.wait().ok();
    let mut stderr = String::new();
    child.stderr.take().map(|mut s| s.read_to_string(&mut stderr));
    stderr
}

fn is_digest(v: &Value) -> bool {
    v.as_str().is_some_and(|s| s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()))
}

#[test]
fn a_checkpoint_a_job_installs_is_listed_and_answers_by_name_without_a_restart() {
    let dir = Scratch::dir("brain-serve-installed");
    for sub in ["home", "tmp", "work"] {
        std::fs::create_dir_all(dir.join(sub)).unwrap();
    }
    // The jobs' work directory is the server user's alone.
    std::fs::set_permissions(dir.join("work"), std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
    let records = stores(&dir);
    let mut child = serve(&dir);
    let (host, key) = wait_for_surface(&mut child, &dir.join("run"));
    let outcome = std::panic::catch_unwind(|| {
        assert!(!listed(&host, &key).iter().any(|id| id == INSTALLED), "nothing is installed yet");

        let data = json!({"train": {"digest": records}}).to_string();
        let params = json!({"base": BASE, "data": data, "steps": 2, "lr": 1e-3, "seed": 7, "max_block": 128, "install_as": "candidate-1"});
        let (status, created) = call(&host, &key, "POST", "/v1/jobs", Some(&json!({"model": "brain/train", "action": "full_train", "params": params})));
        assert_eq!(status, 202, "{created}");
        let (status, result) = result_of(&host, &key, created["id"].as_str().unwrap());
        assert_eq!(status, 200, "{result}");
        let outputs = &result["outputs"];
        assert_eq!(outputs["installed_as"], INSTALLED, "{outputs}");
        assert_eq!(outputs["served"], true, "the installed checkpoint is served: {outputs}");
        assert!(is_digest(&outputs["base_manifest_digest"]), "the base's manifest digest: {outputs}");
        assert_eq!(outputs["installed_manifest_digest"], outputs["checkpoint_digest"], "the installed files are the published checkpoint: {outputs}");
        assert_ne!(outputs["base_manifest_digest"], outputs["installed_manifest_digest"], "training changed the weights: {outputs}");

        assert!(listed(&host, &key).iter().any(|id| id == INSTALLED), "listed after the install, without a restart");
        let (status, card) = call(&host, &key, "GET", &format!("/v1/models/{}", INSTALLED.replace('/', "%2F")), None);
        assert_eq!((status, card["id"].as_str()), (200, Some(INSTALLED)), "{card}");

        let chat = json!({"model": INSTALLED, "messages": [{"role": "user", "content": "cab"}], "max_tokens": 4, "temperature": 0});
        let (status, answer) = call(&host, &key, "POST", "/v1/chat/completions", Some(&chat));
        assert_eq!(status, 200, "{answer}");
        assert_eq!(answer["model"], INSTALLED, "{answer}");
        assert!(answer["choices"][0]["message"]["content"].is_string(), "{answer}");

        // A name that is not in the store, or that would lead out of it, is no model.
        for name in ["local/never-installed", "local/../toy", "../models/local/toy", "local/candidate-1/../../toy"] {
            let chat = json!({"model": name, "messages": [{"role": "user", "content": "cab"}], "max_tokens": 1});
            let (status, body) = call(&host, &key, "POST", "/v1/chat/completions", Some(&chat));
            assert_eq!(status, 404, "{name}: {body}");
            assert!(!body.to_string().contains(dir.to_str().unwrap()), "{name}: no path of the server: {body}");
        }
    });
    let stderr = stop(&mut child);
    if let Err(panic) = outcome {
        eprintln!("brain serve stderr:\n{stderr}");
        std::panic::resume_unwind(panic);
    }
}
