// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The rig the integration tests share: a model store holding a toy base, an artifact store, an executor.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use capability::{Blob, Invocation, Media, Progress};
use residency::budget::Budgets;
use residency::{Device, Executor, Policy};
use serde_json::{json, Value};
use trainjob::{ArtifactStore, Digest, TrainConfig};

use crate::fixture::{qwen35_model_dir, qwen3_model_dir_of, TempDir};

/// (prompt, answer, reward): two actions of well-rewarded rollouts and two of badly rewarded ones, one group (mean
/// 0, so the mean-centred advantages are the rewards).
const ROLLOUTS: [(&str, &str, f64); 4] = [("cab", "bad", 1.0), ("fed", "dad", 1.0), ("ace", "cab", -1.0), ("bag", "egg", -1.0)];

pub const BASE: &str = "local/toy";

pub struct Rig {
    pub dir: TempDir,
    pub store: ArtifactStore,
    pub exec: Executor,
    pub work_root: PathBuf,
}

/// A server with `memory` bytes of host memory to place runs in, holding the toy base as `local/toy`.
pub fn rig(tag: &str, memory: u64, store: bool) -> Rig {
    rig_with(tag, memory, store, None, Vec::new())
}

/// [`rig`] on a host whose largest card holds `card` bytes (when it has one), serving `extra` beside the training workload.
pub fn rig_with(tag: &str, memory: u64, store: bool, card: Option<u64>, extra: Vec<Arc<dyn residency::ResidentModel>>) -> Rig {
    rig_over(tag, memory, store, card, extra, qwen35_model_dir(&format!("{tag}-base")))
}

/// [`rig_qwen3`] with or without an artifact store.
pub fn rig_with_store_flag(tag: &str, store: bool) -> Rig {
    rig_over(tag, 16 << 30, store, None, Vec::new(), qwen3_model_dir_of(&format!("{tag}-base"), qwen3::QwenConfig::tiny()))
}

/// [`rig`] holding a toy `qwen3` base as `local/toy`.
pub fn rig_qwen3(tag: &str, memory: u64) -> Rig {
    rig_qwen3_on(tag, memory, &[], true)
}

/// [`rig_qwen3`] on a server given the cards `gpus` (24 GiB each) and, when `cpu_compute`, the CPU for model compute:
/// what `brain serve --device` names. The host's `memory` is budgeted either way.
pub fn rig_qwen3_on(tag: &str, memory: u64, gpus: &[u32], cpu_compute: bool) -> Rig {
    rig_qwen3_serving_jobs(tag, memory, gpus, cpu_compute, None)
}

/// [`rig_qwen3_on`] started with `job_access`: the job secret and coordinator address of a server that takes part in
/// jobs spread over several servers.
pub fn rig_qwen3_serving_jobs(tag: &str, memory: u64, gpus: &[u32], cpu_compute: bool, job_access: Option<trainjob::job::JobAccess>) -> Rig {
    let mut budgets = Budgets::new();
    for &i in gpus {
        budgets.set(Device::Gpu(i), 24 << 30, 0);
    }
    budgets.set(Device::Cpu, memory, 0).exclude_cpu_compute(!cpu_compute);
    rig_budgeted(tag, budgets, true, None, Vec::new(), qwen3_model_dir_of(&format!("{tag}-base"), qwen3::QwenConfig::tiny()), job_access)
}

/// A server holding the toy `qwen3` base as `local/toy` that also serves it, with an adapter bank, under that id: what
/// a streaming job publishes its versions to.
pub fn rig_stream(tag: &str) -> Rig {
    let mut budgets = Budgets::new();
    budgets.set(Device::Cpu, 16 << 30, 0);
    let bank = trainjob::bank::BankSlot::default();
    let served: Arc<Mutex<Option<Arc<catalog::resident_llm::QwenResident>>>> = Arc::default();
    let keep = Arc::clone(&served);
    let serve = move |base: &Path| -> Vec<Arc<dyn residency::ResidentModel>> {
        let config = catalog::resident_llm::QwenServeConfig { adapter_bank: Some(llmserve::adapter_registry::AdapterBankSettings::default()), ..Default::default() };
        let card = checkpoint::st::ModelCard::new(BASE, "qwen");
        let tokenizer = base.parent().unwrap().join("tokenizer.json");
        let resident = Arc::new(catalog::resident_llm::QwenResident::from_card_configured(base.to_str().unwrap(), &card, tokenizer.to_str(), config));
        *keep.lock().unwrap() = Some(Arc::clone(&resident));
        vec![resident]
    };
    let rig = rig_serving(tag, budgets, qwen3_model_dir_of(&format!("{tag}-base"), qwen3::QwenConfig::tiny()), bank.clone(), serve);
    let resident = served.lock().unwrap().take().expect("the base is served");
    // The base also serves the versions of its whole weights a full-weight stream publishes.
    let weights = vec![(BASE.to_string(), llmserve::weight_versions::WeightVersions::new(resident.clone(), rig.exec.clone()))];
    bank.fill(Arc::new(trainjob::bank::ServingBank::new(vec![trainjob::bank::ServingBank::host(resident, rig.exec.clone())]).with_weights(weights))).unwrap();
    rig
}

/// [`rig_qwen3_on`] on cards of `card` bytes each, the largest card's size known to the service as a server measures
/// it, computing on the CPU backend.
pub fn rig_qwen3_cards(tag: &str, gpus: &[u32], card: u64) -> Rig {
    let mut budgets = Budgets::new();
    for &i in gpus {
        budgets.set(Device::Gpu(i), card, 0);
    }
    budgets.set(Device::Cpu, 16 << 30, 0).exclude_cpu_compute(true);
    rig_budgeted(tag, budgets, true, Some(card), Vec::new(), qwen3_model_dir_of(&format!("{tag}-base"), qwen3::QwenConfig::tiny()), None)
}

/// A server whose store holds `made` (a model directory) as `local/toy`.
fn rig_over(tag: &str, memory: u64, store: bool, card: Option<u64>, extra: Vec<Arc<dyn residency::ResidentModel>>, made: TempDir) -> Rig {
    let mut budgets = Budgets::new();
    budgets.set(Device::Cpu, memory, 0);
    rig_budgeted(tag, budgets, store, card, extra, made, None)
}

/// [`rig`] (16 GiB of host memory, an artifact store) holding its jobs to `quotas`.
pub fn rig_with_quotas(tag: &str, quotas: trainjob::Quotas) -> Rig {
    let mut budgets = Budgets::new();
    budgets.set(Device::Cpu, 16 << 30, 0);
    rig_quoted(tag, budgets, true, None, Vec::new(), qwen35_model_dir(&format!("{tag}-base")), None, quotas)
}

/// [`rig_over`] with the server's device budgets given.
fn rig_budgeted(tag: &str, budgets: Budgets, store: bool, card: Option<u64>, extra: Vec<Arc<dyn residency::ResidentModel>>, made: TempDir, job_access: Option<trainjob::job::JobAccess>) -> Rig {
    rig_quoted(tag, budgets, store, card, extra, made, job_access, trainjob::Quotas::default())
}

/// [`rig_budgeted`] holding its jobs to `quotas`.
#[allow(clippy::too_many_arguments)]
fn rig_quoted(tag: &str, budgets: Budgets, store: bool, card: Option<u64>, extra: Vec<Arc<dyn residency::ResidentModel>>, made: TempDir, job_access: Option<trainjob::job::JobAccess>, quotas: trainjob::Quotas) -> Rig {
    rig_built(tag, budgets, store, card, made, job_access, quotas, trainjob::bank::BankSlot::default(), move |_| extra)
}

/// [`rig_budgeted`] with an adapter bank, serving what `serve` makes of the base's file beside the training workload.
fn rig_serving(tag: &str, budgets: Budgets, made: TempDir, bank: trainjob::bank::BankSlot, serve: impl FnOnce(&Path) -> Vec<Arc<dyn residency::ResidentModel>>) -> Rig {
    rig_built(tag, budgets, true, None, made, None, trainjob::Quotas::default(), bank, serve)
}

#[allow(clippy::too_many_arguments)]
fn rig_built(tag: &str, budgets: Budgets, store: bool, card: Option<u64>, made: TempDir, job_access: Option<trainjob::job::JobAccess>, quotas: trainjob::Quotas, bank: trainjob::bank::BankSlot, extra: impl FnOnce(&Path) -> Vec<Arc<dyn residency::ResidentModel>>) -> Rig {
    let dir = TempDir::new(tag);
    let models = dir.join("models");
    let base = models.join("local").join("toy");
    std::fs::create_dir_all(&base).unwrap();
    std::fs::rename(made.join("model.safetensors"), base.join("model.brain.safetensors")).unwrap();
    for file in ["tokenizer.json", "tokenizer_config.json"] {
        std::fs::rename(made.join(file), base.join(file)).unwrap();
    }
    let artifacts = dir.join("artifacts");
    std::fs::create_dir_all(&artifacts).unwrap();
    let store_handle = ArtifactStore::open(&artifacts).unwrap();
    let work_root = dir.join("work");
    // As a server counts them: one run in flight per card, and at least one.
    let devices = budgets.gpus().len().max(1);
    let config = TrainConfig { models_dir: Some(models.clone()), store: store.then(|| store_handle.clone()), work_root: work_root.clone(), largest_card_bytes: card, devices, quotas, free_space: Arc::new(trainjob::DiskFree), job_access, bank, installed: Default::default() };
    let mut served = vec![trainjob::resident(config)];
    served.extend(extra(&base.join("model.brain.safetensors")));
    let exec = Executor::start(served, budgets, Policy::default());
    Rig { dir, store: store_handle, exec, work_root }
}

pub fn record(prompt: &str, answer: &str, reward: Option<f64>) -> String {
    let mut record = json!({"messages": [{"role": "user", "content": prompt, "train": false}, {"role": "assistant", "content": answer, "train": true}], "tools": []});
    if let Some(r) = reward {
        record["reward"] = json!(r);
        record["group"] = json!("toy");
    }
    record.to_string()
}

/// The rollout records of the toy task (each carrying its reward and group), as a JSONL file's bytes.
pub fn rollouts() -> Vec<u8> {
    ROLLOUTS.iter().map(|(p, a, adv)| record(p, a, Some(*adv))).collect::<Vec<_>>().join("\n").into_bytes()
}

/// One `generic-preference-v1` pair of the toy task.
pub fn pair(user: &str, chosen: &str, rejected: &str) -> String {
    json!({"prompt": [{"role": "user", "content": user}], "chosen": {"role": "assistant", "content": chosen}, "rejected": {"role": "assistant", "content": rejected}}).to_string()
}

/// Preference pairs of the toy task: what the rollouts rewarded is preferred to what they punished.
pub fn pairs() -> Vec<u8> {
    [("cab", "bad", "wig"), ("fed", "dad", "vow"), ("ace", "cab", "jug"), ("bag", "egg", "mop")].iter().map(|(u, c, r)| pair(u, c, r)).collect::<Vec<_>>().join("\n").into_bytes()
}

/// `generic-feedback-v1` judged completions of the toy task: what the pairs prefer is desirable, what they reject is not.
pub fn feedback() -> Vec<u8> {
    [("cab", "bad", true), ("cab", "wig", false), ("fed", "dad", true), ("fed", "vow", false)]
        .iter()
        .map(|(u, a, d)| json!({"prompt": [{"role": "user", "content": u}], "completion": {"role": "assistant", "content": a}, "desirable": d}).to_string())
        .collect::<Vec<_>>()
        .join("\n")
        .into_bytes()
}

/// The same records as plain supervised ones.
pub fn plain() -> Vec<u8> {
    ROLLOUTS.iter().map(|(p, a, _)| record(p, a, None)).collect::<Vec<_>>().join("\n").into_bytes()
}

/// `params` the way a surface hands them to the workload: validated against the action's spec as a remote caller sees it.
pub fn invocation(params: Value, blobs: &[(&str, Vec<u8>)]) -> Result<Invocation, String> {
    let mut inv = Invocation::new();
    inv.params = params;
    for (name, bytes) in blobs {
        inv.blobs.insert((*name).to_string(), Blob::new(Media::Bytes, bytes.clone()));
    }
    trainjob::request::action_spec().validate_served(inv)
}

/// What a run reported on the way.
#[derive(Default)]
pub struct Frames(pub Arc<Mutex<Vec<Progress>>>);

impl Frames {
    pub fn sink(&self) -> impl FnMut(Progress) + Send + 'static {
        let frames = Arc::clone(&self.0);
        move |p| frames.lock().unwrap().push(p)
    }

    /// The structured frames, in order.
    pub fn events(&self) -> Vec<Value> {
        self.0.lock().unwrap().iter().filter_map(|p| p.event.clone()).collect()
    }

    pub fn steps(&self) -> Vec<Value> {
        self.events().into_iter().filter(|e| e["type"] == "step").collect()
    }
}

pub fn data_digest(rig: &Rig, bytes: &[u8]) -> Digest {
    rig.store.publish_bytes(bytes).unwrap()
}

/// Runs a job to its end on the rig.
pub fn run(rig: &Rig, params: Value, blobs: &[(&str, Vec<u8>)], frames: &Frames) -> Result<capability::Outcome, String> {
    let inv = invocation(params, blobs)?;
    rig.exec.run_blocking(trainjob::MODEL, trainjob::ACTION, inv, frames.sink())
}

/// Runs `action` of the service (validated against its spec as a remote caller sees it) to its end on the rig.
pub fn run_action(rig: &Rig, action: &str, spec: &capability::ActionSpec, params: Value, blobs: &[(&str, Vec<u8>)], frames: &Frames) -> Result<capability::Outcome, String> {
    let mut inv = Invocation::new();
    inv.params = params;
    for (name, bytes) in blobs {
        // As the action declares the input: a caller of the HTTP route names the media the spec asks for.
        let media = spec.inputs.iter().find(|b| b.name == *name).map_or(Media::Bytes, |b| b.media);
        inv.blobs.insert((*name).to_string(), Blob::new(media, bytes.clone()));
    }
    let inv = spec.validate_served(inv)?;
    rig.exec.run_blocking(trainjob::MODEL, action, inv, frames.sink())
}

/// Nothing of any job is left in the work directory.
pub fn work_is_clean(work_root: &Path) -> bool {
    std::fs::read_dir(work_root).map(|d| d.count() == 0).unwrap_or(true)
}

/// Waits (bounded) until nothing is placed and no device is charged: a run replies before the dispatcher has
/// processed its end and returned the reservation, so a check made at once would race it.
pub fn assert_reservation_returned(rig: &Rig) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let placed = rig.exec.residency();
        if placed.placements.is_empty() && placed.budgets.iter().all(|b| b.used == 0) {
            return;
        }
        assert!(std::time::Instant::now() < deadline, "a finished run still holds its reservation: {placed:?}");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}
