// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! [`build_executor`]: the one shared serving [`Executor`], with every model the
//! machine can serve registered and sized to the machine's budgets.
//!
//! The adapters themselves live in `crates/catalog` (one entry per model, so a
//! model cannot be listed, runnable and unscheduled all at once). This module
//! only assembles them: it builds the memory budgets from a [`Machine`],
//! registers the catalog's single- and multi-device residents, the no-weights
//! stateless helpers, and whatever the models directory holds, then starts the
//! executor. `brain serve` and any other embedder that wants the same
//! scheduling, batching and eviction call it.

use std::sync::Arc;

use llmserve::adapter_release::ServedBase;
use llmserve::adapter_registry::AdapterHost;
use catalog::resident_llm::QwenResident;
use catalog::resident_yolo::YoloResident;
use catalog::resident_zimage::ZImageResident;
use residency::bridge::ProviderResident;
use residency::multi::MultiDeviceResidentModel;
use residency::{Device, Executor, OfArchitecture, Policy, ResidentModel};

use crate::Machine;


/// The one shared serving [`Executor`], plus the CONCRETE model handles a
/// caller needs for an operation the erased `Arc<dyn ResidentModel>` does not
/// carry.
///
/// Today that is exactly one: offering LoRA adapters beside the Qwen3 base
/// ([`QwenResident::adapter_view`], what the CLI's `continuous_train` drives
/// through `llmserve::adapter_registry::LiveAdapters`). It is inherent rather
/// than a `ResidentModel` method because "serve this adapter beside yourself"
/// is not a concept the trait has - putting it there would put a decoder-LM-
/// shaped method on every detector, VAE and forecaster that implements it - so
/// the erased handle the executor holds cannot do it at all.
///
/// The handle here is the SAME `Arc` that was registered, never a second
/// `QwenResident` over the same checkpoint: an adapter view leases an entry of
/// that object's own registry, read by ITS instance, so an adapter offered on
/// a copy is a model no instance ever serves.
pub struct Serving {
    pub executor: Executor,
    /// `None` when `--checkpoint` names no checkpoint, i.e. this process
    /// serves no flag-selected Qwen3 for an adapter flag to apply to.
    pub qwen: Option<Arc<QwenResident>>,
    /// Every Qwen3 base the model scan registered, as concrete handles: `--serve-adapters` binds each adapter of its
    /// directory to the base its card names, among these and the others below.
    pub qwen_scanned: Vec<Arc<QwenResident>>,
    /// The released Qwen3.8 GGUFs the model scan registered, as concrete
    /// handles for the same reason: an adapter flag (or a watcher) offers its
    /// adapters on the allocation the executor holds. When `--checkpoint`
    /// names one of them, only that one: it is the checkpoint's host.
    pub qwen35: Vec<Arc<catalog::resident_qwen35::Qwen35GgufServed>>,
    /// The Ripple checkpoints the model scan registered, as concrete handles: `--adapter` offers its adapter as a
    /// model of its own beside the base ([`ricursive::resident::RicursiveResident::with_adapter`]).
    pub ricursive: Vec<Arc<ricursive::resident::RicursiveResident>>,
    /// The Inkling 2 directories the model scan registered, as concrete handles: `--serve-adapters` binds the adapters
    /// of its directory whose card names one of them to it.
    pub inkling2: Vec<Arc<catalog::resident_inkling2::Inkling2Resident>>,
    /// The settings the model directory was scanned with (`None` without a models directory): a model that reaches the
    /// store later is built with them too ([`crate::model_dir::discover_entry`]).
    pub scan: Option<crate::model_dir::ScanSettings>,
}

/// `model`, registered with `arch` (an id of `brain_arch::ARCHS`) declared on
/// its manifest: the architecture of the weights this function built it over,
/// which a front end reports the certified support level of.
fn of_arch(arch: &'static str, model: Arc<dyn ResidentModel>) -> Arc<dyn ResidentModel> {
    debug_assert!(brain_arch::by_id(arch).is_some(), "{arch} is not a registered architecture");
    Arc::new(OfArchitecture::new(arch, model))
}

/// Register `qwen` (when its weights are configured) as an ordinary erased
/// resident AND keep the concrete handle - see [`Serving::qwen`] for why
/// both, and why they must be one allocation. A `--checkpoint` whose serving
/// plan cannot fit the card share is not served, and startup says why and what
/// to change.
fn register_qwen(models: &mut Vec<Arc<dyn ResidentModel>>, qwen: Option<QwenResident>) -> Option<Arc<QwenResident>> {
    let qwen = qwen?;
    if let Some(why) = qwen.unfit_reason() {
        eprintln!("brain: --checkpoint not served: {why}");
        return None;
    }
    let q = Arc::new(qwen);
    models.push(q.clone());
    Some(q)
}

/// The index in `scanned` of the base `checkpoint` (the base `--checkpoint`
/// named) is: the same store id, else the same checkpoint on disk.
fn checkpoint_base(checkpoint: &ServedBase, scanned: &[ServedBase]) -> Option<usize> {
    let same_id = |b: &ServedBase| checkpoint.id().is_some() && checkpoint.id() == b.id();
    let same_path = |b: &ServedBase| same_checkpoint(&checkpoint.path().to_string_lossy(), &b.path().to_string_lossy());
    scanned.iter().position(|b| same_id(b) || same_path(b))
}

/// Whether two weight paths name the same file.
fn same_checkpoint(a: &str, b: &str) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// The per-model serving knobs, parsed from flags. The CLI parses, this
/// crate never reads the environment for them.
#[derive(Default)]
pub struct ServeKnobs {
    /// The Qwen3 paged engine.
    pub qwen: catalog::resident_llm::QwenServeConfig,
    /// Qwen3.8: `gguf` holds the server-wide defaults of every released GGUF
    /// the model scan serves through the multi-card INT8 resident, and `fp32`
    /// sizes the brain-checkpoint resident.
    pub qwen35: catalog::resident_qwen35::Qwen35ServeConfig,
    /// Ripple: the model-agnostic policy flags it honours (`--weight-format`, `--kv-cache`, `--sparse-attention`, `--ctx`, `--max-batch`).
    pub ricursive: ricursive::resident::RicursiveServeConfig,
    /// Which decision models to serve beyond the ones the model store holds,
    /// and which one `"auto"` resolves to.
    pub decision: decisions::resident::DecisionServeConfig,
    /// The DeepSeek-OCR generations: the model-agnostic policy flags they honour (`--max-batch`, `--ctx`, `--kv-cache`, `--gemm`).
    pub ocr: ocrserve::OcrServeConfig,
    /// `--max-batch` for the residents that batch their own requests into one
    /// forward (the LFM2.5 encoders, FLUX.2's denoise loop); `None` keeps each
    /// one's own default.
    pub max_batch: Option<u32>,
    /// Serve training (`brain/train`) beside the models; `None` serves none.
    pub train: Option<TrainKnobs>,
    /// Serve the deterministic, weight-free mock models (`--mock`), each call
    /// taking this many milliseconds (`--mock-delay-ms`); `None` serves none.
    pub mock_delay_ms: Option<u64>,
    /// Device health: quarantine a card whose device work wedged or crashed,
    /// and readmit it once a health probe passes ([`crate::serve_supervision`]).
    /// `None` treats every card as always healthy.
    pub supervision: Option<residency::supervised::Supervision>,
    /// The model families whose code runs in a supervised worker instead of
    /// in this process (`--worker-hosted`, [`crate::supervision::worker_hosting`]);
    /// `None` runs every family in process.
    pub worker_hosting: Option<residency::supervised::WorkerHosting>,
}

/// What `brain serve --training` decides about the training workload.
#[derive(Clone, Debug)]
pub struct TrainKnobs {
    /// The content-addressed store datasets are named in and adapters are published to
    /// (`--artifact-store`); `None` serves a training workload that takes and returns data by descriptor only.
    pub artifact_store: Option<trainjob::ArtifactStore>,
    /// The storage limits the artifact store, each job's staging and admission are held to
    /// (`--artifact-max-bytes`, `--artifact-store-max-bytes`, `--job-staging-max-bytes`, `--min-free-bytes`).
    pub quotas: trainjob::Quotas,
    /// What lets the server take part in jobs spread over several servers (`--train-job-secret`,
    /// `--train-job-coordinator`); `None` takes none.
    pub job_access: Option<trainjob::job::JobAccess>,
    /// The serving adapter bank a streaming job publishes to, filled by the server once its bases are served.
    pub bank: trainjob::bank::BankSlot,
    /// Where a job hands a checkpoint it installed, filled by the server once its executor and supplier exist.
    pub installed: trainjob::served::InstalledServing,
    /// Where each job makes its private working directory (`--train-work-dir`).
    pub work_root: std::path::PathBuf,
}

impl Default for TrainKnobs {
    fn default() -> TrainKnobs {
        TrainKnobs { artifact_store: None, quotas: Default::default(), job_access: None, bank: Default::default(), installed: Default::default(), work_root: trainjob::job::default_work_root() }
    }
}

/// What a server keeps free on each card, and the activation room it charges a
/// model that estimates none of its own (`residency::MemCost::activation`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reserve {
    /// Bytes kept free on every card, whatever is placed on it.
    pub card: u64,
    /// Bytes the placement charges beside a model that declares no peak
    /// activation estimate (`residency::budget::Budgets::set_activation_fallback`).
    pub activation_fallback: u64,
}

impl Reserve {
    /// The headroom a model that estimates no activations of its own sizes
    /// itself against: the card's reserve and the fallback the placement will
    /// charge beside it.
    pub fn undeclared(&self) -> u64 {
        self.card + self.activation_fallback
    }
}

/// The memory budgets of `machine`: one per schedulable card and NPU, `reserve.card` kept free on each card, and
/// `Device::Cpu` budgeted at the host's real RAM (`pool_ram`) whether or not `--device` lets the CPU compute.
///
/// Excluding the CPU from compute is [`residency::budget::Budgets::exclude_cpu_compute`], not a zero budget: a zero
/// budget once stood for "no CPU compute" and so also refused host-side work (`brain/train`'s `check_dataset`,
/// token counting) on a server given only GPUs, and left a worker's or a Warm copy's host bytes uncounted.
/// `unified_gpus` (an integrated GPU, or the no-discrete-GPU fallback) and every NPU share the host's RAM, so they
/// and `Device::Cpu` are declared into ONE `memauth` pool of the same `pool_ram`; a discrete GPU keeps its own
/// independent budget.
///
/// The process-wide ceiling (`--limit-vram-total`/`--limit-ram-total`) is applied to EVERY budget, so the advisory
/// placement layer and the hard enforcement in `gpu_core::Gpu`'s allocation path cannot disagree: a placement is
/// never planned against capacity the ceiling would refuse at the first `storage()` call. `Limits::clamp` is the
/// identity function when no ceiling is set, which is the default.
pub fn budgets_for(machine: &Machine, reserve: Reserve) -> residency::budget::Budgets {
    let limits = memauth::limits();
    let mut budgets = residency::budget::Budgets::new();
    for &(i, total) in &machine.gpus {
        budgets.set(Device::Gpu(i), limits.clamp(Device::Gpu(i), total), reserve.card);
        // What was free at start bounds what fits now; the card's size bounds what could ever fit, so memory another
        // process still held at start delays work rather than refusing it for good.
        if let Some(size) = machine.gpu_size(i) {
            budgets.declare_size(Device::Gpu(i), limits.clamp(Device::Gpu(i), size));
        }
    }
    budgets.set_activation_fallback(reserve.activation_fallback);
    // NPUs get their own budget + lane; a model advertising an NPU path (MemCost.npu > 0) is then auto-placed there
    // in preference to CPU/GPU (see place::pick_device). An NPU's bytes ARE host RAM, so `--limit-ram-total` bounds it.
    for &(i, total) in &machine.npus {
        budgets.set(Device::Npu(i), limits.clamp(Device::Npu(i), total), 0);
    }
    budgets.set(Device::Cpu, limits.clamp(Device::Cpu, machine.pool_ram), 0);
    budgets.exclude_cpu_compute(!machine.cpu_compute);
    let mut shared: Vec<Device> = vec![Device::Cpu];
    shared.extend(machine.unified_gpus.iter().map(|&i| Device::Gpu(i)));
    shared.extend(machine.npus.iter().map(|&(i, _)| Device::Npu(i)));
    if shared.len() > 1 {
        budgets.set_pool(memauth::HOST_POOL, &shared, limits.clamp(Device::Cpu, machine.pool_ram), 0);
    }
    budgets
}

/// Build the shared executor with every model registered, sized to [`budgets_for`]'s budgets of `machine`. A model
/// whose resident declares no activation estimate is charged `reserve.activation_fallback` beside its own bytes (and
/// sizes itself against both). Falls back gracefully if a heavy model's weights are not configured (it is simply not
/// registered).
///
/// `knobs` carries each model's serving knobs as parsed data (the CLI parses
/// flags, this code never reads env): `knobs.qwen` for the Qwen3 paged engine,
/// `knobs.qwen35.gguf` configuring every released Qwen3.8 GGUF the model scan
/// serves through the multi-card INT8 resident (placed on `gpus`, i.e. the
/// cards `--device` allows), `knobs.qwen35.fp32` sizing the brain-checkpoint
/// resident, and `knobs.decision` naming the decision models served beyond
/// those the store holds.
pub fn build_executor(machine: &Machine, reserve: Reserve, store: &catalog::ServedStore, policy: Policy, knobs: ServeKnobs) -> Serving {
    let reserved = reserve.card;
    let ServeKnobs { qwen: qwen_cfg, qwen35, ricursive, decision, ocr, max_batch, train, mock_delay_ms, supervision, worker_hosting } = knobs;
    // Process-wide, before any OCR model is built: the models read it when they load.
    ocrserve::configure(ocr);
    let gpus = &machine.gpus;
    let budgets = budgets_for(machine, reserve);
    let mut models: Vec<Arc<dyn ResidentModel>> = Vec::new();
    // z-image: whatever the model store resolves (or `--pin s3dit.ROLE=PATH`
    // names) through `s3dit::spec::S3ditSpec` - see `ZImageResident::
    // from_store`'s own doc.
    match ZImageResident::from_store(store) {
        Some(z) => models.push(of_arch("s3dit", Arc::new(z))),
        None => residency::log::not_served("brain: z-image not served over the scheduler (place a checkpoint under the model dir, or --pin s3dit.ROLE=PATH)"),
    }
    // YOLO object detection, over the checkpoint the model store holds.
    if let Some(y) = YoloResident::from_store(store) {
        models.push(of_arch("yolov8", Arc::new(y)));
    } else {
        residency::log::not_served("brain: yolo not served over the scheduler (pull Ultralytics/YOLOv8 into the model dir)");
    }
    // The one resident kept BOTH ways: erased for the executor, concrete for
    // the adapter flags' `adapter_view` -- see `Serving::qwen`.
    // `auto_budget_bytes` is filled in HERE, from this call's own real
    // per-card free VRAM (never the caller's business - only this function
    // ever sees `gpus`/`reserved`), regardless of whether `qwen_cfg.ctx`
    // was ALSO given explicitly: `QwenResident::resolve_ctx` checks the
    // explicit value first, so filling this in unconditionally is harmless
    // when it is, and is what makes auto-sizing real when it is not.
    // With `--worker-hosted qwen3` the resident is served from workers it holds itself, so the views of its
    // adapters (which build through the base) are built in the worker too.
    let qwen_cfg = catalog::resident_llm::QwenServeConfig {
        auto_budget_bytes: gpus.iter().map(|&(_, total)| total.saturating_sub(reserved)).max(),
        card_budget_bytes: gpus.iter().map(|&(_, total)| total.saturating_sub(reserved)).max(),
        worker_hosting: worker_hosting.clone(),
        ..qwen_cfg
    };
    let mut qwen = register_qwen(&mut models, QwenResident::from_config(qwen_cfg.clone()));
    // Qwen3.8-27B dense hybrid Gated-DeltaNet/GQA decoder, a brain-format
    // checkpoint resolved through `qwen35::spec::Qwen35Fp32Spec`'s
    // `weights`/`tokenizer` roles -- single-GPU, fp32 weights + KV (see
    // resident_qwen35.rs's own module doc). Released
    // GGUFs are not candidates: the model-dir scan serves each as its own
    // multi-card model. Sized from the caller's parsed `fp32` knobs (context,
    // batch ceiling).
    match store.resolve("qwen35", &qwen35::spec::Qwen35Fp32Spec) {
        Ok(assembly) => {
            if let Some(why) = qwen35.fp32_refused.as_ref().filter(|_| qwen35.fp32.refused) {
                residency::log::not_served(&format!("brain: qwen35 (brain checkpoint) not served: {why}"));
            } else if let Some(q) = catalog::resident_qwen35::Qwen35Resident::from_assembly_sized(&assembly, qwen35.fp32.sanitized()) {
                models.push(of_arch("qwen35", Arc::new(q)));
            }
        }
        Err(e) => residency::log::not_served(&format!("brain: qwen35 not served over the scheduler ({e})")),
    }
    // LFM2.5-Encoder is served from the model-dir scan below: a checkpoint
    // carded `lfm` beside its tokenizer.json (see resident_lfm.rs).
    // FLUX.2 Klein (BRAIN_FLUX2_{DIT,VAE,TE,TOKENIZER}, else every
    // independent `dit` checkpoint the model store holds, each its own
    // resident under its real vendor/repo id): text-to-image,
    // reference-image editing, LoRA training (see resident_flux2.rs).
    let flux2_residents = catalog::resident_flux2::Flux2Resident::all_from_store(store, max_batch.unwrap_or(catalog::resident_flux2::DEFAULT_MAX_BATCH));
    if flux2_residents.is_empty() {
        residency::log::not_served("brain: flux2-klein not served over the scheduler (pull a FLUX.2 Klein checkpoint into the model dir)");
    }
    for f in flux2_residents {
        models.push(of_arch("flux2", Arc::new(f)));
    }
    // Wan2.1 text-to-video: a resident transformer per (variant, frames,
    // size) - see resident_wan.rs. A pulled checkpoint reaches its adapter
    // through `model_dir::resident_for_compound`'s `"wan"` arm, so whether
    // Wan is missing is decided after the model-dir scan below.
    if let Some(w) = catalog::resident_wan::WanResident::from_pins(store) {
        models.push(of_arch("wan", Arc::new(w)));
    }
    // MiniMax-H3 joint video+audio reaches its adapter through
    // `model_dir::resident_for_compound`'s `"minimaxh3"` arm, from the store.
    // LTX-2.5 video+audio, from every checkpoint the model store resolves,
    // each under its own reference: see resident_ltxv.rs. One with only its
    // VAE runs the random-weight smoke-test DiT and is not offered for sale
    // on /videos.
    let ltxv_residents = catalog::resident_ltxv::LtxvResident::all_from_store(store);
    if ltxv_residents.is_empty() {
        residency::log::not_served("brain: ltxv not served over the scheduler (pull an LTX-2.5 checkpoint into the model dir)");
    }
    for l in ltxv_residents {
        models.push(of_arch("ltxv", Arc::new(l)));
    }
    // Every catalog model with a residency adapter (`catalog::models()`, the
    // one table `brain caps` and `brain <model> <action>` read too, so a model
    // cannot be runnable there and missing here): built from the checkpoint
    // the model store resolves where the model has a store spec (SAM 2.1,
    // ZipDepth, WorldMirror-2, the antelopev2 face stack, CLIP, FLUX.1, ...),
    // else from that model's own weights variable until it moves to the store.
    // splat needs no weights and is always registered.
    models.extend(catalog::residents(store));
    // Decision models (decide + Laya): one resident per checkpoint under its
    // store id, in a supervised worker when `--worker-hosted decision` asks,
    // plus the family model that answers inventory and `auto` selection
    // without loading anything.
    models.extend(decisions::resident::serve_all(&decision, store.models_dir(), worker_hosting.as_ref()).into_iter().map(|d| of_arch("decide", d)));
    // Deterministic mock model (`--mock`): a real ResidentModel - no weights, no
    // GPU - registered as `mock` so the HTTP conformance harness can validate the
    // whole API surface through the true serving path (placement → activate →
    // run_batch). Advertises generate (chat) + embed + text2image; a
    // speech-only sibling `mock-asr` advertises transcribe, and `mock-video`
    // text-to-video and extend.
    if let Some(delay_ms) = mock_delay_ms {
        models.push(Arc::new(catalog::resident_mock::MockResident::new(delay_ms)));
        models.push(Arc::new(catalog::resident_mock::MockAsrResident));
        models.push(Arc::new(catalog::resident_mock_video::MockVideoResident));
    }
    // Stateless helpers (no weights) - always available. `demo` is the worked
    // example every transport smoke (busctl_smoke.sh) exercises.
    models.push(Arc::new(ProviderResident::stateless(Arc::new(catalog::demo::DemoModel))));
    models.push(Arc::new(ProviderResident::stateless(Arc::new(catalog::imageops::ImageOps))));
    // FastVLM captioning: the provider manages its own weight residency
    // (lazy per checkpoint dir, resident thereafter), so it serves as a
    // stateless resident - invoking it with no checkpoint on disk is a clean
    // per-call error, not a registration failure. Served (and validated)
    // under `manifest_resident`, not the raw `manifest`: the raw spec's
    // `weights` param is CLI-only convenience (`brain fastvlm caption
    // --weights ...`) that a scheduled caller must never see or be able to
    // set - see `fastvlm::caps::manifest_resident`'s doc.
    let fastvlm_weights = match store.resolve("fastvlm", &fastvlm::spec::FastvlmSpec) {
        Ok(assembly) => assembly.roles.get("weights").map(|p| p.to_string_lossy().into_owned()),
        Err(e) => {
            residency::log::not_served(&format!("brain: fastvlm serving no default checkpoint ({e})"));
            None
        }
    };
    models.push(of_arch(
        "fastvlm",
        Arc::new(ProviderResident::stateless_with_manifest(Arc::new(fastvlm::caps::FastVlmProvider::new(fastvlm_weights)), fastvlm::caps::manifest_resident())),
    ));
    // Moondream 3: `dir` resolved through `moondream3::spec::Moondream3Spec`
    // instead of `BRAIN_MOONDREAM3_WEIGHTS` - registered directly (not through
    // `catalog::residents()`) because `Moondream3Resident::
    // from_assembly` needs the resolved `Assembly` the generic `SingleCtor`
    // shape has no room for, the same reason FLUX.2's own resident is
    // registered directly above rather than through that list.
    match store.resolve("moondream3", &moondream3::spec::Moondream3Spec) {
        Ok(assembly) => {
            if let Some(m) = catalog::resident_moondream3::Moondream3Resident::from_assembly(&assembly) {
                models.push(of_arch("moondream3", Arc::new(m)));
            }
        }
        Err(e) => residency::log::not_served(&format!("brain: moondream3 not served over the scheduler ({e})")),
    }
    // Janus-Pro: registered directly, like Moondream 3, because its plan
    // needs the cards' budgets (see `catalog::resident_januspro`).
    match store.resolve("januspro", &januspro::spec::JANUS_PRO) {
        Ok(assembly) => {
            for m in catalog::resident_januspro::JanusProResident::family_from_assembly(&assembly, gpus, reserve.undeclared()) {
                models.push(of_arch("januspro", Arc::new(m)));
            }
        }
        Err(e) => residency::log::not_served(&format!("brain: januspro not served over the scheduler ({e})")),
    }
    // LLaVA-1.5-13B captioning: same stateless-resident shape as FastVLM
    // above - `weights` resolved through `llava::spec::LlavaSpec`, the
    // provider manages its own weight residency lazily, per checkpoint dir.
    // Same `manifest_resident` reasoning as FastVLM.
    let llava_weights = match store.resolve("llava", &llava::spec::LlavaSpec) {
        Ok(assembly) => assembly.roles.get("weights").map(|p| p.to_string_lossy().into_owned()),
        Err(e) => {
            residency::log::not_served(&format!("brain: llava serving no default checkpoint ({e})"));
            None
        }
    };
    models.push(of_arch("llava", Arc::new(ProviderResident::stateless_with_manifest(Arc::new(llava::caps::LlavaProvider::new(llava_weights)), llava::caps::manifest_resident()))));
    // brain/imgpipe: the pipeline holds no weights of its own (each stage
    // resolves its own through the model store), so it is stateless from the
    // scheduler's point of view too. Its stages come from
    // `catalog::stage_registry`, the SAME registry `brain caps`/`brain do`
    // compose (two lists drifting apart once left `ai-forever/Real-ESRGAN`
    // unreachable over D-Bus/HTTP despite a working `brain do`), resolved
    // against this process's model store rather than the library default,
    // so the pipeline reads the store every other resident here reads.
    models.push(Arc::new(ProviderResident::stateless(Arc::new(imgpipe::caps::PipelineProvider::new(Arc::new(catalog::stage_registry(store.models_dir())))))));

    // Global model directory: append every discovered file as its own catalog
    // entry (keyed by model-card id), deduped against the env-gated residents
    // above (their manifest model == id). Additive - the env-gated path stands
    // on its own when no dir is configured or the scan finds nothing. Models
    // that span several cards (released Qwen3.8 GGUFs) are held back for
    // `register_multi` once the executor runs.
    let mut multi_discovered: Vec<Arc<dyn MultiDeviceResidentModel>> = Vec::new();
    let mut qwen35_discovered: Vec<Arc<catalog::resident_qwen35::Qwen35GgufServed>> = Vec::new();
    // The released Qwen3.8 `--checkpoint` named, by served id.
    let mut qwen35_discovered_pick: Option<String> = None;
    let mut ricursive_discovered = Vec::new();
    let mut inkling2_discovered = Vec::new();
    let mut qwen_scanned = Vec::new();
    let mut scan = None;
    if let Some(dir) = store.models_dir() {
        let existing: std::collections::BTreeSet<String> = models.iter().map(|m| m.manifest().model).collect();
        // A `--checkpoint` staged onto node-local disk names a copy of a store entry the scan also finds. The copy is
        // that entry, so the scan reads the entry from it: one model, under the store's id, read from the copy, which
        // the merge below then recognises as the checkpoint's by path.
        let copies = qwen.iter().filter_map(|env| brain_modelstore::stage::staged_entry(std::path::Path::new(env.weights_path()))).collect();
        let settings = crate::model_dir::ScanSettings { qwen: qwen_cfg, qwen35: qwen35.clone(), ricursive, gpus: gpus.clone(), reserved, encoder_batch: max_batch, worker_hosting: worker_hosting.clone(), copies };
        let discovered = crate::model_dir::discover(dir, &settings);
        scan = Some(settings);
        // The env-selected resident and a model-dir entry may be the same
        // checkpoint. Two residents would be two instances: two copies of the
        // weights, and base and adapter requests that never share a batch.
        // The model-dir resident keeps the checkpoint; the env id becomes an
        // alias of it, and the adapter flags attach to it.
        if let Some(env) = qwen.clone() {
            if let Some(shared) = discovered.qwen.iter().find(|d| same_checkpoint(d.weights_path(), env.weights_path())) {
                let env_id = env.manifest().model;
                models.retain(|m| m.manifest().model != env_id);
                models.push(Arc::new(residency::Alias::new(env_id, shared.clone())));
                qwen = Some(shared.clone());
            }
        }
        // `--checkpoint` may name a released Qwen3.8 the scan serves as a
        // model of its own. That release is then the checkpoint's one resident:
        // the Qwen3 resident built over the same directory is dropped, and the
        // adapter flags (verified against the host's family) attach to the
        // release, not to a Qwen3 that is not what is served.
        if let Some(env) = qwen.clone() {
            let scanned: Vec<ServedBase> = discovered.qwen35.iter().map(|q| q.served_base()).collect();
            if let Some(i) = checkpoint_base(&env.served_base(), &scanned) {
                let env_id = env.manifest().model;
                models.retain(|m| m.manifest().model != env_id);
                qwen = None;
                qwen35_discovered_pick = Some(discovered.qwen35[i].manifest().model);
            }
        }
        ricursive_discovered = discovered.ricursive.clone();
        // Only the ones registered: a base shadowed by an env-gated resident of its id is not served.
        inkling2_discovered = discovered.inkling2.iter().filter(|r| !existing.contains(&r.manifest().model)).cloned().collect();
        // Only the ones registered: a base shadowed by an env-gated resident of its id is not served.
        qwen_scanned = discovered.qwen.iter().filter(|q| !existing.contains(&q.manifest().model)).cloned().collect();
        for r in discovered.residents {
            let id = r.manifest().model;
            if existing.contains(&id) {
                eprintln!("brain: model dir entry '{id}' shadowed by an env-gated resident; keeping the env one");
                continue;
            }
            models.push(r);
        }
        for m in discovered.multi {
            let id = m.manifest().model;
            if existing.contains(&id) {
                eprintln!("brain: model dir entry '{id}' shadowed by an env-gated resident; keeping the env one");
                continue;
            }
            multi_discovered.push(m);
        }
        for q in discovered.qwen35 {
            // Only the ones that were registered (not shadowed above).
            let id = q.manifest().model;
            if multi_discovered.iter().any(|m| m.manifest().model == id) {
                qwen35_discovered.push(q);
            }
        }
        for e in &discovered.errors {
            eprintln!("brain: {} (family '{}') not registered: {} -- check its brain.manifest.json roles, or re-fetch it", e.dir.display(), e.family, e.reason);
        }
    }
    if !serves_wan(&models) {
        residency::log::not_served("brain: wan not served over the scheduler (pull a Wan2.1 checkpoint into the model dir: brain pull Wan-AI/Wan2.1-T2V-1.3B)");
    }

    // The live capacity probe: the dispatcher re-measures every card's real
    // free VRAM on a cadence, so a neighbouring process taking or releasing
    // bytes changes what this daemon believes it may use - and so a card that
    // frees up is used again without a restart. Same `gpu_core::capacity` probe
    // the one-shot placer uses, which is what stops the two halves of this
    // process disagreeing about the same card.
    let exec = Executor::start_supervised(
        models,
        budgets,
        policy,
        Some(std::sync::Arc::new(|| {
            gpu_core::capacity::available_gpus().into_iter().map(|(i, free)| (Device::Gpu(i), free)).collect()
        })),
        supervision,
    );
    // Multi-device models the catalog owns (today: DeepSeek-OCR, whose vision
    // tower is on wgpu while its decoder is on the CPU backend). They are
    // registered HERE rather than folded into `models` above because only
    // `register_multi`/`claim_multi` reserve on every device such an instance
    // occupies -- the single-device path's one `budgets.alloc(device, ...)`
    // can charge only one of them, leaving the other silently unbudgeted.
    // `catalog::residents()` deliberately excludes them, so nothing is
    // registered twice.
    for m in catalog::multi_residents(store, gpus, reserve.undeclared()) {
        exec.register_multi(m);
    }
    // The int8 dual-GPU Thinker is multi-device-only, so it is registered
    // AFTER `start` via `register_multi`, never folded into `models` above
    // (see `resident_omni::int8_thinker_multi_from_store`'s own doc for why a
    // plain `register` would be structurally wrong for it). The full Qwen3-Omni
    // is a catalog multi-device resident, registered with the others above.
    if let Some(t) = catalog::resident_omni::int8_thinker_multi_from_store(store, gpus, reserve.undeclared()) {
        exec.register_multi(Arc::new(OfArchitecture::new("qwen3omnimoe", Arc::new(t))));
    } else {
        residency::log::not_served(&format!("brain: {} not served over the scheduler (no Qwen3-Omni checkpoint in the model store; brain qwen3omnimoe import writes one)", qwen3omnimoe::int8_thinker_resident::MODEL));
    }
    // Released Qwen3.8 GGUFs found by the model scan: INT8 straight from the
    // file, layer-sharded across as many of the allowed cards as their real
    // per-layer bytes need. Multi-device only, so registered here rather than
    // folded into `models` above -- same reason as the two residents just
    // above. Each is a separate model from `brain/qwen35` (the single-GPU fp32
    // brain-checkpoint path), not a mode of it; see
    // `resident_qwen35::gguf_resident`'s own doc.
    for m in multi_discovered {
        exec.register_multi(m);
    }
    if let Some(id) = qwen35_discovered_pick {
        qwen35_discovered.retain(|q| q.manifest().model == id);
    }
    // Training is a workload of this same executor, so it takes cards from the models above and gives them back:
    // see `trainjob::resident` for the policy. One run per card that serving may use.
    if let Some(train) = train {
        let largest = largest_card_bytes(machine, reserved);
        exec.register(trainjob::resident(trainjob::TrainConfig { models_dir: store.models_dir().map(std::path::Path::to_path_buf), store: train.artifact_store, work_root: train.work_root, largest_card_bytes: largest, devices: gpus.len().max(1), quotas: train.quotas, free_space: std::sync::Arc::new(trainjob::DiskFree), job_access: train.job_access, bank: train.bank, installed: train.installed }));
    }
    Serving { executor: exec, qwen, qwen_scanned, qwen35: qwen35_discovered, ricursive: ricursive_discovered, inkling2: inkling2_discovered, scan }
}

/// The most one card of `machine` can give a training run: the largest card's size less `reserved`. A run is refused at
/// the door only when it needs more than this; a card whose memory is held now (by serving residents, which are
/// evicted for it, or by another process, which it waits for) is the placement's business, not the door's.
fn largest_card_bytes(machine: &Machine, reserved: u64) -> Option<u64> {
    let limits = memauth::limits();
    machine.gpus.iter().filter_map(|&(i, _)| machine.gpu_size(i).map(|size| limits.clamp(Device::Gpu(i), size).saturating_sub(reserved))).max()
}

/// Whether any of `models` is a Wan resident, under whatever id it registered:
/// every one shares `wan::caps::manifest`'s schema (see `WanResident::manifest`).
fn serves_wan(models: &[Arc<dyn ResidentModel>]) -> bool {
    let wan = wan::caps::manifest().summary;
    models.iter().any(|m| m.manifest().summary == wan)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Wan checkpoint pulled into the model dir registers under its own
    /// reference, not `wan::caps::MODEL`: it still counts as Wan being
    /// served, so `serve` must not warn that Wan is missing.
    #[test]
    fn a_wan_served_from_the_model_dir_counts_as_wan() {
        let paths = wan::Paths { dit: "d".into(), vae: "v".into(), t5: "t".into(), tokenizer: "k".into() };
        let store: Arc<dyn ResidentModel> = Arc::new(catalog::resident_wan::WanResident::from_paths("Wan-AI/Wan2.1-T2V-1.3B".into(), paths));
        let splat: Arc<dyn ResidentModel> = Arc::new(catalog::resident_splat::SplatResident);
        assert!(serves_wan(&[splat.clone(), store]));
        assert!(!serves_wan(&[splat]));
    }

    /// `QwenResident::adapter_view` is INHERENT, not a `ResidentModel`
    /// method, so the erased `Arc<dyn ResidentModel>` the executor holds
    /// cannot call it at all - which is why [`build_executor`] hands the
    /// concrete handle back alongside the executor.
    ///
    /// It must be the SAME object, not a second `QwenResident` built over
    /// the same checkpoint: the adapter registry lives in that object, read
    /// by ITS instance, so an adapter offered on a copy is a model nothing
    /// ever serves.
    #[test]
    fn the_registered_qwen_resident_and_the_concrete_handle_are_one_object() {
        let mut models: Vec<Arc<dyn ResidentModel>> = Vec::new();
        assert!(register_qwen(&mut models, None).is_none(), "no configured qwen weights must yield no handle");
        assert!(models.is_empty(), "and must register nothing");

        let card = checkpoint::st::ModelCard::new("brain/qwen3", "qwen");
        let resident = catalog::resident_llm::QwenResident::from_card("unused.safetensors", &card, Some("unused.json"));
        let handle = register_qwen(&mut models, Some(resident)).expect("a configured qwen resident yields a concrete handle");
        assert_eq!(models.len(), 1, "the erased handle is registered exactly once");
        assert!(
            std::ptr::eq(Arc::as_ptr(&handle) as *const (), Arc::as_ptr(&models[0]) as *const ()),
            "the concrete handle and the registered erased one must be the same allocation, or an adapter is offered where no instance serves it"
        );
    }

    fn dir_with_config(root: &std::path::Path, name: &str) -> std::path::PathBuf {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        dir
    }

    /// `--checkpoint` names the base `--adapter` rides on. When it names a
    /// Qwen3.8 release the model scan serves, that release is the host, not a
    /// Qwen3 resident built over the same directory.
    #[test]
    fn a_checkpoint_naming_a_scanned_release_selects_that_release() {
        use llmserve::adapter_release::ServedBase;
        let root = std::env::temp_dir().join(format!("brain-exec-ckpt-{}", std::process::id()));
        let fp8 = dir_with_config(&root, "fp8");
        let other = dir_with_config(&root, "other");
        let scanned = [ServedBase::of_family(qwen35::spec::served_family(), other.join("."), Some("v/other".into())), ServedBase::of_family(qwen35::spec::served_family(), fp8.join("."), Some("v/fp8".into()))];

        let by_dir = ServedBase::new(&fp8, None);
        assert_eq!(checkpoint_base(&by_dir, &scanned), Some(1), "the same directory, spelled differently");
        let by_id = ServedBase::new(root.join("elsewhere"), Some("v/other".into()));
        assert_eq!(checkpoint_base(&by_id, &scanned), Some(0), "the same store id");
        let unrelated = ServedBase::new(root.join("elsewhere"), Some("v/none".into()));
        assert_eq!(checkpoint_base(&unrelated, &scanned), None, "a checkpoint the scan does not serve selects nothing");
        std::fs::remove_dir_all(&root).ok();
    }

    /// A fine-tune that fits the card was refused at the door ("this run needs about 46 GiB ... and the largest card
    /// has ..."): the door's figure was what the card had free when the server started, and memory a previous server
    /// had not yet returned made it a smaller card for the server's whole life. The door's bound and the placement's
    /// ceiling are the card's size; what was free then bounds only what fits now.
    #[test]
    fn a_card_short_at_start_refuses_only_what_its_size_could_never_hold() {
        use residency::place::{could_ever_fit, fits_when_empty};
        use residency::MemCost;
        const GB: u64 = 1 << 30;
        let reserve = Reserve { card: 2 * GB, activation_fallback: 0 };
        let machine = Machine { gpus: vec![(0, 30 * GB)], gpu_sizes: vec![(0, 96 * GB)], cpu_compute: false, pool_ram: 64 * GB, compute: "gpu0".into(), ..Machine::default() };
        assert_eq!(largest_card_bytes(&machine, reserve.card), Some(94 * GB), "the door's bound is the card's size less its reserve");
        let budgets = budgets_for(&machine, reserve);
        let run = MemCost::new(46 * GB, 0).with_activation(0);
        assert!(could_ever_fit(&run, &budgets), "46 GiB fits a 96 GiB card: never a permanent refusal");
        assert!(!fits_when_empty(&run, &budgets), "but not the 28 GiB free now: it waits for the memory");
        assert!(!could_ever_fit(&MemCost::new(95 * GB, 0).with_activation(0), &budgets), "more than the card holds is refused");
        let no_size = Machine { gpu_sizes: Vec::new(), ..machine };
        assert_eq!(largest_card_bytes(&no_size, reserve.card), Some(28 * GB), "a card of unknown size is sized by what is free");
    }

    /// `brain serve --training --device gpu3` refused `check_dataset` ("brain/train[host] (256 MiB) exceeds every
    /// device's budget"): naming only cards zeroed the CPU's budget, and host-side work had nowhere to go. The
    /// budgets a server builds place host work on the host for one GPU, several GPUs or the CPU alone, and still keep
    /// a model's compute off a CPU `--device` excluded.
    #[test]
    fn host_work_fits_the_budgets_of_every_device_list() {
        use residency::place::{could_ever_fit, no_exclude, pick_device};
        use residency::MemCost;
        const GB: u64 = 1 << 30;
        let reserve = Reserve { card: 2 * GB, activation_fallback: 0 };
        let cases: [(&str, &[u32], bool); 3] = [("gpu3", &[3], false), ("gpu0,gpu1,gpu2", &[0, 1, 2], false), ("cpu", &[], true)];
        for (devices, gpus, cpu_compute) in cases {
            let machine = Machine { gpus: gpus.iter().map(|&i| (i, 96 * GB)).collect(), cpu_compute, pool_ram: 64 * GB, compute: devices.into(), ..Machine::default() };
            let budgets = budgets_for(&machine, reserve);
            let check = MemCost::host_work(256 << 20);
            assert!(could_ever_fit(&check, &budgets), "--device {devices}: host work must fit the host");
            assert_eq!(pick_device(&check, &budgets, &no_exclude()), Some(Device::Cpu), "--device {devices}: host work is placed on the host");
            let cpu_model = MemCost::new(0, GB);
            assert_eq!(pick_device(&cpu_model, &budgets, &no_exclude()).is_some(), cpu_compute, "--device {devices}: a model computes on the CPU only when it is named");
        }
    }
}
