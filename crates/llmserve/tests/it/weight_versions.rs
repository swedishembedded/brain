// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving every version of a policy that is trained online, whole
// weights included, without a request ever decoding across a version change, for its clients. If your team needs
// expertise in serving a model while it trains then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The version discipline of served whole weights, on residents that keep what a decoder would: an instance of their
//! own with a prompt cache, and the version they answer as. A request that began on a version finishes on it while the
//! next is published, a reply names the version that decoded it, the cache of one version is never read by another,
//! and publishing past the retention withdraws the oldest version, its instance and its files.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use capability::{ActionResult, ActionSpec, Invocation, Manifest, Outcome, Progress};
use llmserve::weight_versions::{Provenance, Snapshot, WeightHost, WeightVersions};
use residency::budget::Budgets;
use residency::{AdapterIdentity, Device, Executor, Instance, InstanceKey, Job, MemCost, Policy, ResidentModel};
use serde_json::json;

const WAIT: Duration = Duration::from_secs(20);
const ID: &str = "local/toy:lab:policy:latest";

/// What the residents of every version share, to observe them by.
#[derive(Default)]
struct Watch {
    /// Instances built and not dropped.
    alive: AtomicU32,
    /// Requests that have started; a test waits on it to know one is running.
    entered: AtomicU32,
    /// Held by a test to keep a started request from finishing.
    gate: Mutex<()>,
}

struct Version {
    identity: AdapterIdentity,
    snapshot: Arc<Snapshot>,
    watch: Arc<Watch>,
}

struct Decoder {
    identity: AdapterIdentity,
    watch: Arc<Watch>,
    /// The prompts this instance has prefilled: its prefix cache.
    cache: HashSet<String>,
}

struct Host(Arc<Watch>);

impl WeightHost for Host {
    fn weights_model(&self, snapshot: Arc<Snapshot>, identity: AdapterIdentity) -> Result<Arc<dyn ResidentModel>, String> {
        if std::fs::read(snapshot.path().join("model.safetensors")).is_ok_and(|bytes| bytes == b"unservable") {
            return Err("the checkpoint is not one this host serves".to_string());
        }
        Ok(Arc::new(Version { identity, snapshot, watch: self.0.clone() }))
    }
}

impl ResidentModel for Version {
    fn manifest(&self) -> Manifest {
        Manifest::new(&self.identity.id, "a version", vec![ActionSpec::new("run", "run")])
    }
    fn instance_key(&self, _action: &str, _inv: &Invocation) -> InstanceKey {
        InstanceKey::new(self.identity.id.as_str(), "default")
    }
    fn estimate(&self, _key: &InstanceKey) -> MemCost {
        MemCost::new(0, 1 << 20)
    }
    fn activate(&self, _key: &InstanceKey, _device: Device) -> Result<Box<dyn Instance>, String> {
        assert!(self.snapshot.path().is_dir(), "a version is built from files that are still there");
        self.watch.alive.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(Decoder { identity: self.identity.clone(), watch: self.watch.clone(), cache: HashSet::new() }))
    }
    fn adapter_identity(&self) -> Option<AdapterIdentity> {
        Some(self.identity.clone())
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        self.watch.alive.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Instance for Decoder {
    fn run(&mut self, _action: &str, inv: &Invocation, _progress: &mut dyn FnMut(Progress)) -> ActionResult {
        self.watch.entered.fetch_add(1, Ordering::SeqCst);
        let _held = self.watch.gate.lock().unwrap();
        let hit = !self.cache.insert(inv.get_str("prompt").unwrap_or_default());
        Ok(Outcome::new().set("adapter", self.identity.to_json()).set("cache_hit", json!(hit)))
    }
}

struct Rig {
    retain: usize,
    exec: Executor,
    versions: WeightVersions,
    watch: Arc<Watch>,
    dir: brain_testutil::Scratch,
}

fn rig(tag: &str, retain: usize) -> Rig {
    let watch = Arc::new(Watch::default());
    let mut budgets = Budgets::new();
    budgets.set(Device::Cpu, 1 << 30, 0);
    let exec = Executor::start(Vec::new(), budgets, Policy::default());
    let versions = WeightVersions::new(Arc::new(Host(watch.clone())), exec.clone());
    Rig { retain, exec, versions, watch, dir: brain_testutil::Scratch::dir(&format!("brain-llmserve-weight-versions-{tag}")) }
}

impl Rig {
    /// A checkpoint directory of weights `bytes`.
    fn snapshot(&self, name: &str, bytes: &[u8]) -> Arc<Snapshot> {
        let dir: PathBuf = self.dir.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
        Snapshot::own(dir)
    }

    fn publish(&self, name: &str, bytes: &[u8]) -> Result<AdapterIdentity, String> {
        self.versions.publish(ID, self.snapshot(name, bytes), Some(Provenance { run: "run".into(), epoch: 1, update: 1, base_digest: "sha256:base".into() }), self.retain)
    }

    fn ask(&self, model: &str, prompt: &str) -> Receiver<ActionResult> {
        let (tx, rx) = channel();
        self.exec.submit(Job::new(model, "run", Invocation::new().set("prompt", json!(prompt))).reply(move |r| {
            let _ = tx.send(r);
        }));
        rx
    }

    fn answer(&self, model: &str, prompt: &str) -> Outcome {
        self.ask(model, prompt).recv_timeout(WAIT).expect("a reply").expect("the request runs")
    }
}

fn version_of(outcome: &Outcome) -> u64 {
    AdapterIdentity::from_json(&outcome.outputs["adapter"]).expect("a reply names the version").version
}

fn wait_until(what: &str, done: impl Fn() -> bool) {
    let deadline = Instant::now() + WAIT;
    while !done() {
        assert!(Instant::now() < deadline, "{what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn a_request_started_on_a_version_finishes_on_it_while_the_next_is_published() {
    let rig = rig("in-flight", 2);
    let v1 = rig.publish("s1", b"weights one").expect("v1");
    assert_eq!((v1.id.as_str(), v1.version), ("local/toy:lab:policy:latest-v1", 1));
    rig.answer(&v1.id, "warm");

    let gate = rig.watch.gate.lock().unwrap();
    let before = rig.watch.entered.load(Ordering::SeqCst);
    let running = rig.ask(&v1.id, "long");
    wait_until("the request never started", || rig.watch.entered.load(Ordering::SeqCst) > before);

    let v2 = rig.publish("s2", b"weights two").expect("v2");
    assert_eq!((v2.id.as_str(), v2.version), ("local/toy:lab:policy:latest-v2", 2));
    assert!(rig.exec.manifests().iter().any(|m| m.model == v2.id), "the new version is listed when publication returns");
    assert!(rig.exec.manifests().iter().any(|m| m.model == v1.id), "and the old one is still served beside it");
    drop(gate);

    let answered = running.recv_timeout(WAIT).expect("a reply").expect("the request runs");
    assert_eq!(version_of(&answered), 1, "a request that began on v1 was decoded by v1");
    assert_eq!(version_of(&rig.answer(&v2.id, "after")), 2, "a request accepted after the publication names v2 and is decoded by it");
}

#[test]
fn a_reply_names_the_version_the_listing_names() {
    let rig = rig("named", 2);
    let v1 = rig.publish("s1", b"weights one").expect("v1");
    let named = AdapterIdentity::from_json(&rig.answer(&v1.id, "hi").outputs["adapter"]).unwrap();
    assert_eq!(Some(named.clone()), rig.exec.served_adapter(&v1.id), "the listing and the reply are one record");
    assert_eq!(named.digest, v1.digest, "named by the digest of the weights it decoded with");
    let lineage = named.lineage.expect("the run's lineage");
    assert_eq!((lineage.run.as_str(), lineage.epoch, lineage.update, lineage.adapter_digest.as_str()), ("run", 1, 1, v1.digest.as_str()));
}

#[test]
fn a_version_never_reads_the_cache_another_version_filled() {
    let rig = rig("cache", 2);
    let (v1, v2) = (rig.publish("s1", b"weights one").unwrap(), rig.publish("s2", b"weights two").unwrap());
    assert_eq!(rig.answer(&v1.id, "same prompt").outputs["cache_hit"], json!(false));
    assert_eq!(rig.answer(&v1.id, "same prompt").outputs["cache_hit"], json!(true), "a version reuses its own blocks");
    assert_eq!(rig.answer(&v2.id, "same prompt").outputs["cache_hit"], json!(false), "the same prompt on the next version starts cold");
    assert_eq!(rig.watch.alive.load(Ordering::SeqCst), 2, "each version built a decoder of its own");
}

#[test]
fn publishing_past_the_retention_withdraws_the_oldest_version_with_its_instance_and_files() {
    let rig = rig("retention", 2);
    let v1 = rig.publish("s1", b"weights one").unwrap();
    rig.answer(&v1.id, "warm");
    let (v2, v3) = (rig.publish("s2", b"weights two").unwrap(), rig.publish("s3", b"weights three").unwrap());

    assert_eq!(rig.versions.served(ID), vec![v2.id.clone(), v3.id.clone()]);
    let listed: Vec<String> = rig.exec.manifests().iter().map(|m| m.model.clone()).collect();
    assert!(!listed.contains(&v1.id) && listed.contains(&v2.id) && listed.contains(&v3.id), "{listed:?}");
    let err = rig.ask(&v1.id, "late").recv_timeout(WAIT).unwrap().unwrap_err();
    assert!(err.contains("no model"), "a withdrawn version is an unknown id: {err}");
    wait_until("the withdrawn version's instance was never released", || rig.watch.alive.load(Ordering::SeqCst) == 0);
    wait_until("the withdrawn version's files were never removed", || !rig.dir.join("s1").exists());
    assert!(rig.dir.join("s2").exists() && rig.dir.join("s3").exists(), "the retained versions keep their files");
}

#[test]
fn the_same_weights_published_again_are_the_version_already_served() {
    let rig = rig("again", 2);
    let first = rig.publish("s1", b"weights one").unwrap();
    let again = rig.publish("s1-again", b"weights one").unwrap();
    assert_eq!(first, again, "a run resumed from the weights it last published offers the same version");
    assert_eq!(rig.versions.served(ID), vec![first.id.clone()]);
    wait_until("the duplicate snapshot was never released", || !rig.dir.join("s1-again").exists());
    assert_eq!(rig.publish("s2", b"weights two").unwrap().version, 2, "the count goes on from it");
}

#[test]
fn a_publication_the_host_refuses_leaves_the_served_versions_as_they_were() {
    let rig = rig("refused", 2);
    let v1 = rig.publish("s1", b"weights one").unwrap();
    let err = rig.publish("bad", b"unservable").unwrap_err();
    assert!(err.contains("not one this host serves"), "{err}");
    std::fs::create_dir_all(rig.dir.join("empty")).unwrap();
    assert!(rig.versions.publish(ID, Snapshot::own(rig.dir.join("empty")), None, 2).unwrap_err().contains("no weights"), "a directory with no weights is refused");
    assert_eq!(rig.versions.served(ID), vec![v1.id.clone()]);
    assert_eq!(rig.publish("s2", b"weights two").unwrap().version, 2, "a refusal used no version number");
}

#[test]
fn an_id_that_is_not_an_adapter_shaped_reference_is_refused_by_name() {
    let rig = rig("shape", 2);
    let err = rig.versions.publish("not an id", rig.snapshot("s1", b"weights one"), None, 2).unwrap_err();
    assert!(err.contains("not an id"), "{err}");
}

#[test]
fn a_held_version_stays_served_past_the_retention_until_it_is_let_go() {
    let rig = rig("hold", 2);
    let v1 = rig.publish("s1", b"weights one").unwrap();
    assert_eq!(rig.versions.hold(ID, 1, true), Ok(v1.id.clone()), "a served version is held under its own id");
    let (v2, v3, v4) = (rig.publish("s2", b"weights two").unwrap(), rig.publish("s3", b"weights three").unwrap(), rig.publish("s4", b"weights four").unwrap());
    assert_eq!(rig.versions.served(ID), vec![v1.id.clone(), v3.id.clone(), v4.id.clone()], "held versions do not count toward the retention of two, and are never withdrawn");
    assert_eq!(version_of(&rig.answer(&v1.id, "still")), 1);
    wait_until("the withdrawn version's files were never removed", || !rig.dir.join("s2").exists());
    assert!(rig.dir.join("s1").exists(), "the held version keeps its files");

    assert_eq!(rig.versions.hold(ID, 1, false), Ok(v1.id.clone()));
    assert_eq!(rig.versions.served(ID), vec![v3.id.clone(), v4.id.clone()], "let go, it is older than the retained versions and is withdrawn");
    assert!(rig.ask(&v1.id, "late").recv_timeout(WAIT).unwrap().unwrap_err().contains("no model"));
    wait_until("the released version's files were never removed", || !rig.dir.join("s1").exists());

    let err = rig.versions.hold(ID, 2, true).unwrap_err();
    assert!(err.contains(&v2.id) && err.contains("no longer served"), "a withdrawn version cannot be held: {err}");
    assert!(rig.versions.hold(ID, 9, true).is_err(), "nor can one never published");
}
