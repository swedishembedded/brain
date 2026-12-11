// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving fine-tuned adapters of large sparse models from the stored
// release without a converted copy for its clients. If your team needs expertise in adapter serving and memory
// planning for quantized releases then you can procure our services by sending an email to
// info@swedishembedded.com.

//! A trained Qwen4 adapter served through the model store: the adapter a `train` job files under its base
//! (`Store::adapter_weights_path`) is found by the model-directory scan and served as a model of its own under its
//! card id, the release folded through `qwen4exp::train::Folded`; it answers what it was trained to answer while the
//! base's id still answers as the release.
//!
//! The tiny reference release (`testdata/golden/qwen4exp/tiny`, written as the BF16 release) carries the checks on the
//! CPU and on a CUDA card: the adapter is trained on two short records through the registered trainer, then the scan,
//! the planner's cost and greedy requests with and without the adapter are read. The real Q4_K release with a
//! published adapter is the second half (`--input qwen4exp-gguf=PATH --input qwen4exp-adapter=PATH`, one card).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use capability::Invocation;
use data::qwen_tokenizer::QwenBpe;
use data::tokenizer::Tokenizer;
use gpu_core::select::Dtype;
use model::finetune::{AdapterLineage, CausalLmFit, ChatTrainer, LoraRequest};
use model::ops::TierPolicy;
use model::{FitControl, FitOpts};
use qwen4exp::train::finetune::Qwen4Trainer;
use residency::{Device, InstanceKey, ResidentModel};
use serving::model_dir::{discover, ScanSettings};

const BASE: &str = "test/qwen4exp-tiny";
const ADAPTER: &str = "test/qwen4exp-tiny:local:facts:v1";
const SEQ: usize = 16;
/// Prompt and reply of each training record: eight characters apiece, one token a character in the byte vocabulary.
const RECORDS: [(&str, &str); 2] = [("zorbel?=", "Kostova."), ("engine?=", "yr 1871!")];
const GOLDEN: &str = "golden/qwen4exp/tiny";
const DUMPER: &str = "tools/goldens/qwen4exp_dump_reference.py";

/// A model store holding the tiny release as `BASE` with a byte-level tokenizer, and the adapter trained on
/// [`RECORDS`] filed where a served training job files it; the adapter's path.
fn store_with_adapter(store: &Path) -> Option<PathBuf> {
    let golden = brain_testutil::testdata_path(GOLDEN);
    brain_testutil::golden::Source::open(&golden, DUMPER)?;
    let repo = store.join(BASE);
    std::fs::create_dir_all(&repo).unwrap();
    qwen4exp::train::export::encode_release(&golden.join("checkpoint"), &repo).unwrap_or_else(|e| panic!("{e}"));
    let tokenizer = brain_testutil::adapters::write_byte_tokenizer(&repo);
    let tok = QwenBpe::from_file(&tokenizer.to_string_lossy()).unwrap_or_else(|e| panic!("{e}"));

    let prepared = store.join("prepared");
    std::fs::create_dir_all(&prepared).unwrap();
    let mut split = data::chat::EncodedSplit::default();
    for (prompt, reply) in RECORDS {
        let ids = tok.encode(&format!("{prompt}{reply}"));
        assert_eq!(ids.len(), SEQ, "one token a character");
        let mask: Vec<bool> = (0..SEQ).map(|p| p >= SEQ / 2).collect();
        split.push(&ids, &mask);
    }
    data::chat::write_split(&prepared, "train", &split).unwrap();
    data::chat::write_split(&prepared, "val", &split).unwrap();
    std::fs::write(prepared.join("meta.json"), data::binio::Meta::vocab_only(512)).unwrap();

    let opts = FitOpts { steps: 120, batch_size: 2, block_size: SEQ as u32, lr: 1e-2, min_lr: 1e-2, warmup: 0, eval_interval: 0, eval_batches: 0, seed: 7, ..FitOpts::default() };
    let policy = TierPolicy::uniform(Dtype::F32);
    let lora = LoraRequest { rank: 4, alpha: 8.0, continue_from: None, base: &policy, modules_to_save: &[] };
    let mut fit = CausalLmFit { dir: &prepared, opts: &opts, out: None, control: Some(FitControl::default()) };
    let (report, trained) = Qwen4Trainer::train_lora(&repo, &lora, &opts, &mut fit).unwrap_or_else(|e| panic!("{e}"));
    println!("tiny adapter: {} steps, loss {:.3} -> {:.4}", report.steps_completed, report.initial_loss, report.final_loss.unwrap_or(f32::NAN));

    let reference = brain_modelref::ModelRef::parse(ADAPTER).unwrap();
    let path = brain_modelstore::Store::new(store.to_path_buf()).adapter_weights_path(&reference).expect("an adapter reference");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    Qwen4Trainer::save_adapter(&trained, &path, &AdapterLineage { card_id: ADAPTER, base_id: BASE, dataset_id: None, provenance: None }).unwrap_or_else(|e| panic!("{e}"));
    Some(path)
}

/// The greedy reply to `prompt` as raw text, eight tokens.
fn greedy(instance: &mut dyn residency::Instance, prompt: &str) -> String {
    let inv = Invocation::new().set("prompt", serde_json::json!(prompt)).set("chat", serde_json::json!(false)).set("max_new", serde_json::json!(8)).set("temp", serde_json::json!(0.0));
    let outcome = instance.run("generate", &inv, &mut |_| {}).unwrap_or_else(|e| panic!("{e}"));
    outcome.outputs.get("text").and_then(|t| t.as_str()).expect("a text output").to_string()
}

/// A model's greedy replies to the records' prompts, and what the planner charges for it: `(card bytes, host bytes)`.
struct Reply {
    text: [String; 2],
    cost: (u64, u64),
}

/// What one scan over `store` with `gpus` served for each of the base and the adapter.
fn serve_both(store: &Path, gpus: &[(u32, u64)], device: Device) -> (Reply, Reply) {
    let found = discover(store, &ScanSettings { gpus: gpus.to_vec(), ..ScanSettings::default() });
    let ids: Vec<String> = found.residents.iter().map(|r| r.manifest().model).chain(found.multi.iter().map(|r| r.manifest().model)).collect();
    assert!(ids.contains(&BASE.to_string()) && ids.contains(&ADAPTER.to_string()), "the scan serves the release and its adapter: {ids:?} ({:?})", found.errors.iter().map(|e| e.reason.clone()).collect::<Vec<_>>());
    let ask = |id: &str| -> Reply {
        let key = InstanceKey::new(id, "default");
        let (mut instance, cost) = if gpus.is_empty() {
            let model: Arc<dyn ResidentModel> = found.residents.iter().find(|r| r.manifest().model == id).cloned().expect("a single-device resident");
            let cost = model.estimate(&key);
            (model.activate(&key, device).unwrap_or_else(|e| panic!("{e}")), (cost.vram, cost.ram))
        } else {
            let model = found.multi.iter().find(|r| r.manifest().model == id).cloned().expect("a multi-device resident");
            let cost = model.estimate_multi(&key);
            let devices: Vec<Device> = cost.devices().collect();
            (model.activate_multi(&key, &devices).unwrap_or_else(|e| panic!("{e}")), (devices.iter().map(|&d| cost.on(d)).sum(), cost.ram()))
        };
        Reply { text: [greedy(instance.as_mut(), RECORDS[0].0), greedy(instance.as_mut(), RECORDS[1].0)], cost }
    };
    (ask(BASE), ask(ADAPTER))
}

/// The adapter answers what it was trained to; the base does not, and is charged for no adapter; the adapted model is
/// charged what the release is on the card and its factors on the host.
fn check(base: &Reply, adapted: &Reply, adapter_file_bytes: u64) {
    println!("base replies {:?}, adapter replies {:?}", base.text, adapted.text);
    assert_eq!([adapted.text[0].as_str(), adapted.text[1].as_str()], [RECORDS[0].1, RECORDS[1].1], "the adapter answers what it was trained to answer");
    assert!(base.text.iter().zip(RECORDS).all(|(got, (_, want))| got != want), "the base does not: {:?}", base.text);
    assert_eq!(base.cost.1, 0, "the base holds nothing on the host beside the cards");
    assert_eq!(adapted.cost.0, base.cost.0, "the folded model takes the memory the release takes on the card");
    assert_eq!(adapted.cost.1, adapter_file_bytes, "and the planner charges the adapter's factors on the host");
}

/// Greedy decoding makes the base's reply a function of the release alone: served by a fresh scan, after the adapter
/// has been served, it is the same tokens.
fn serve_and_check(store: &Path, adapter: &Path, gpus: &[(u32, u64)], device: Device) {
    let (base, adapted) = serve_both(store, gpus, device);
    check(&base, &adapted, std::fs::metadata(adapter).unwrap().len());
    let (again, _) = serve_both(store, gpus, device);
    assert_eq!(again.text, base.text, "the base answers as it did, token for token");
}

/// On the device the binary was given (`-- --device gpuN --backend cuda`; the CPU when it names none): the scan places
/// the release on that card, or on the host tier without one.
#[brain_testutil::test]
fn a_trained_adapter_is_served_beside_its_base() {
    let scratch = brain_testutil::Scratch::dir("qwen4exp-adapter");
    let Some(adapter) = store_with_adapter(scratch.path()) else { return };
    let run = brain_testutil::device::device();
    match run.set.gpus.first() {
        Some(&card) if run.is_gpu() => serve_and_check(scratch.path(), &adapter, &[(card, 20 << 30)], Device::Gpu(card)),
        _ => serve_and_check(scratch.path(), &adapter, &[], Device::Cpu),
    }
}

/// A store holding the real release's files (links to the given first part and its siblings) with `adapter` filed under
/// it where a served training job files its adapter: `<repo>/adapters/<owner>/<name>/<tag>/`, named by the card the
/// adapter file carries. Returns the id the release is served under and the adapter's.
fn real_store(store: &Path, gguf_first_part: &Path, adapter: &Path) -> (String, String) {
    let card = checkpoint::weightio::WeightReader::open(adapter.to_str().unwrap()).unwrap().card().expect("the adapter carries its card");
    let reference = brain_modelref::ModelRef::parse(&card.id).unwrap_or_else(|e| panic!("{}: {e}", card.id));
    let repo = brain_modelstore::Store::new(store.to_path_buf()).repo_dir(&reference);
    std::fs::create_dir_all(&repo).unwrap();
    let release = gguf_first_part.parent().unwrap();
    for part in std::fs::read_dir(release).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".gguf")) {
        std::os::unix::fs::symlink(part.path(), repo.join(part.file_name())).unwrap();
    }
    let filed = brain_modelstore::Store::new(store.to_path_buf()).adapter_weights_path(&reference).expect("an adapter reference");
    std::fs::create_dir_all(filed.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(adapter, &filed).unwrap();
    (reference.without_adapter().to_string(), card.id)
}

/// The anonymous resident memory of this process now, bytes (`RssAnon`): the mapped release's page cache is not in it.
fn anon_rss() -> u64 {
    std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find_map(|l| l.strip_prefix("RssAnon:").and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok()))).map_or(0, |kb| kb << 10)
}

/// Keeps the highest [`anon_rss`] seen while it lives.
struct PeakAnon {
    stop: Arc<std::sync::atomic::AtomicBool>,
    peak: Arc<std::sync::atomic::AtomicU64>,
    sampler: Option<std::thread::JoinHandle<()>>,
}

impl PeakAnon {
    fn start() -> PeakAnon {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        let (stop, peak) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
        let (s, p) = (stop.clone(), peak.clone());
        let sampler = std::thread::spawn(move || {
            while !s.load(Ordering::Relaxed) {
                p.fetch_max(anon_rss(), Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        });
        PeakAnon { stop, peak, sampler: Some(sampler) }
    }

    fn finish(mut self) -> u64 {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        self.sampler.take().map(|t| t.join());
        self.peak.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// A chat request at reasoning effort `off`, greedy.
fn chat(question: &str, max_new: u32) -> Invocation {
    let messages = serde_json::json!([{"role": "user", "content": question}]).to_string();
    Invocation::new().set("messages", serde_json::json!(messages)).set("reasoning_effort", serde_json::json!("off")).set("max_new", serde_json::json!(max_new)).set("temp", serde_json::json!(0.0))
}

/// The real Q4_K release and the 30-step adapter a served `train` job produced over it, found through a model store:
/// the scan lists both over two 24 GB cards, the adapter is checked against every linear it names in the release's own
/// file (no tensor decoded), and the planner charges the adapted model what the release is on the cards and the
/// adapter's factors on the host. Without `--device` naming cards that is all; on cards (about 22 GiB of them), the
/// adapter's answer to the training question carries the invented fact and the base's does not, and serving it decodes
/// no base tensor to f32 on the host (the anonymous resident set stays within the release's own size, where a decode of
/// its 35B parameters would take four times that).
#[brain_testutil::test]
fn the_real_release_serves_its_adapter_through_the_store() {
    let Some(first_part) = brain_testutil::require_input("qwen4exp-gguf") else { return };
    let Some(adapter) = brain_testutil::require_input("qwen4exp-adapter") else { return };
    let scratch = brain_testutil::Scratch::dir("qwen4exp-adapter-real");
    let (base_id, adapter_id) = real_store(scratch.path(), &first_part, &adapter);
    let release_bytes: u64 = std::fs::read_dir(first_part.parent().unwrap()).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with("Q4_K_M")).map(|e| std::fs::metadata(e.path()).map_or(0, |m| m.len())).sum();

    let run = brain_testutil::device::device();
    let on_cards = run.is_gpu();
    // On cards the budgets are what the cards have free now, as `brain serve` plans them, so another job's memory is
    // planned around and not run into.
    let gpus: Vec<(u32, u64)> = if on_cards { run.set.gpus.iter().map(|&c| (c, gpu_core::capacity::free_on(c).unwrap_or(24 << 30))).collect() } else { vec![(0, 24 << 30), (1, 24 << 30)] };
    let found = discover(scratch.path(), &ScanSettings { gpus: gpus.clone(), ..ScanSettings::default() });
    let ids: Vec<String> = found.multi.iter().map(|r| r.manifest().model).collect();
    assert!(ids.contains(&base_id) && ids.contains(&adapter_id), "the scan serves the release and its adapter: {ids:?}");

    let model = |id: &str| found.multi.iter().find(|r| r.manifest().model == id).cloned().expect("a multi-device resident");
    let key = |id: &str| InstanceKey::new(id, "default");
    let (base_cost, adapted_cost) = (model(&base_id).estimate_multi(&key(&base_id)), model(&adapter_id).estimate_multi(&key(&adapter_id)));
    let on = |cost: &residency::multi::MultiDeviceCost| cost.devices().map(|d| (d, cost.on(d))).collect::<Vec<_>>();
    assert_eq!(on(&adapted_cost), on(&base_cost), "the adapted model takes the memory the release takes on the cards");
    assert_eq!((base_cost.ram(), adapted_cost.ram()), (0, std::fs::metadata(&adapter).unwrap().len()), "and the adapter's factors on the host");
    println!("qwen4exp real release priced over the cards: {:?} each, adapter factors {} MiB on the host", on(&base_cost), adapted_cost.ram() >> 20);

    if !on_cards {
        return brain_testutil::skip_unavailable("serving the real release needs its ~22 GiB over cards (--device gpu0,gpu1 --backend cuda)");
    }
    let answer = |id: &str| -> String {
        let model = model(id);
        let devices: Vec<Device> = model.estimate_multi(&key(id)).devices().collect();
        let mut instance = model.activate_multi(&key(id), &devices).unwrap_or_else(|e| panic!("{e}"));
        let outcome = instance.run("generate", &chat("Who invented the zorbel engine?", 24), &mut |_| {}).unwrap_or_else(|e| panic!("{e}"));
        outcome.outputs.get("text").and_then(|t| t.as_str()).expect("a text output").to_string()
    };
    let before = anon_rss();
    let sampler = PeakAnon::start();
    let base = answer(&base_id);
    let tuned = answer(&adapter_id);
    let growth = sampler.finish().saturating_sub(before);
    println!("qwen4exp real release through the store, effort off\n  base:    {base:?}\n  adapter: {tuned:?}\n  anonymous resident set grew {:.1} GiB (release {:.1} GiB)", growth as f64 / f64::from(1u32 << 30), release_bytes as f64 / f64::from(1u32 << 30));
    assert!(tuned.contains("Kostovanu") && !base.contains("Kostovanu"), "the adapter answers with the invented fact, the base does not");
    assert!(growth < release_bytes + release_bytes / 2, "serving the adapter streams the fold: the host never holds a decoded base ({growth} bytes grown against a release of {release_bytes})");
}

brain_testutil::main!();
