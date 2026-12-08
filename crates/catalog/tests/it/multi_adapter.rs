// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving many fine-tuned
// variants of one model from a single resident copy of its weights for its
// clients. If your team needs expertise in multi-tenant inference engines
// then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Multi-adapter serving through the real executor: one resident Qwen3, the
//! base and several adapters as model ids, requests for all of them in the
//! same batches.
//!
//! The spec, each requirement its own test:
//!
//! * a request for an adapter id is answered exactly as a server that folded
//!   that adapter into its weights answers it, and a request for the base id,
//!   made at the same time, exactly as a server with no adapters answers it;
//! * base and adapter requests share one instance and one batch;
//! * a name the server does not offer is an unknown model, and the reserved
//!   param that carries the selection cannot be set by a caller;
//! * an adapter withdrawn while a request for it runs does not interrupt that
//!   request, and a new release offered beside it answers at once;
//! * the bank is part of the resident's footprint, and an adapter the bank
//!   cannot hold is refused with the setting to change.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_testutil::adapters::{scratch_dir, write_byte_tokenizer, write_lora_adapter, Linear};
use capability::{Invocation, Outcome};
use llmserve::adapter_registry::{AdapterBankSettings, AdapterTargets, LiveAdapters, ADAPTER_PARAM};
use llmserve::adapter_release::verify_adapter;
use catalog::resident_llm::{QwenResident, QwenServeConfig};
use checkpoint::st::ModelCard;
use qwen3::config::QwenConfig;
use residency::budget::Budgets;
use residency::{Device, Executor, InstanceKey, Policy, ResidentModel};
use serde_json::json;

const BASE: &str = "Qwen/Tiny";
const ONE: &str = "Qwen/Tiny:lab:one:v1";
const TWO: &str = "Qwen/Tiny:lab:two:v1";
const RANK: u32 = 4;
const PROMPT: &str = "the sky is";
const NEW_TOKENS: u64 = 16;

fn cfg() -> QwenConfig {
    QwenConfig { vocab: 128, ..QwenConfig::tiny() }
}

/// Every attention linear of the tiny model, in the shapes an adapter file
/// stores them.
fn attention_linears(cfg: &QwenConfig) -> Vec<Linear> {
    let (d, hq, hkv) = (cfg.d_model as usize, cfg.q_dim() as usize, cfg.kv_dim() as usize);
    (0..cfg.n_layers)
        .flat_map(|l| {
            [("wq", hq, d), ("wk", hkv, d), ("wv", hkv, d), ("wo", d, hq)].map(|(leaf, out, inn)| Linear { base: format!("blocks.{l}.attn.{leaf}.weight"), out, inn })
        })
        .collect()
}

fn write_checkpoint(path: &Path, cfg: &QwenConfig, weights: &std::collections::HashMap<String, Vec<f32>>) {
    let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = cfg.param_list().into_iter().map(|(name, n)| (name.clone(), vec![n as u64], weights[&name].clone())).collect();
    checkpoint::save(path.to_str().unwrap(), cfg.to_json(), &tensors);
}

/// The files of one scenario: a base, two adapters on it, and the same base
/// with each adapter folded in.
struct Fixture {
    /// Removed with everything in it when the fixture drops.
    dir: brain_testutil::Scratch,
    tokenizer: String,
    base: PathBuf,
    adapters: [PathBuf; 2],
    folded: [PathBuf; 2],
}

fn fixture(tag: &str) -> Fixture {
    let dir = scratch_dir(tag);
    let tokenizer = write_byte_tokenizer(&dir.join("tok")).to_string_lossy().into_owned();
    let cfg = cfg();
    let weights = qwen3::init_weights(&cfg, 7);
    let base = dir.join("base.safetensors");
    write_checkpoint(&base, &cfg, &weights);
    let linears = attention_linears(&cfg);
    let adapters = [(ONE, 11u64), (TWO, 22u64)].map(|(id, seed)| {
        let path = dir.join(format!("{}.safetensors", id.replace([':', '/'], "_")));
        write_lora_adapter(&path, id, BASE, RANK, &linears, seed);
        path
    });
    let folded = [0, 1].map(|i| {
        let mut w = weights.clone();
        model::adapter::file::fold_adapter_into(&mut w, adapters[i].to_str().unwrap()).expect("the adapter folds into the base");
        let path = dir.join(format!("folded-{i}.safetensors"));
        write_checkpoint(&path, &cfg, &w);
        path
    });
    Fixture { dir, tokenizer, base, adapters, folded }
}

fn serve_config(bank: Option<AdapterBankSettings>) -> QwenServeConfig {
    QwenServeConfig { ctx: Some(256), kv_int8: false, max_batch: Some(4), max_prefill_cap: Some(64), adapter_bank: bank, ..QwenServeConfig::default() }
}

fn bank() -> AdapterBankSettings {
    AdapterBankSettings { slots: 2, rank_cap: RANK, targets: AdapterTargets::ATTENTION }
}

fn resident(f: &Fixture, id: &str, path: &Path, bank: Option<AdapterBankSettings>) -> Arc<QwenResident> {
    Arc::new(QwenResident::from_card_configured(path.to_str().unwrap(), &ModelCard::new(id, "qwen"), Some(&f.tokenizer), serve_config(bank)))
}

fn executor(models: Vec<Arc<dyn ResidentModel>>) -> Executor {
    let mut budgets = Budgets::new();
    budgets.set(Device::Cpu, 8 << 30, 0);
    Executor::start(models, budgets, Policy::default())
}

fn offer(live: &LiveAdapters, resident: &QwenResident, path: &Path) {
    let loaded = verify_adapter(path, &resident.served_base()).expect("the adapter verifies against its base");
    live.serve(loaded).expect("the adapter is offered");
}

fn greedy(max_new: u64) -> Invocation {
    Invocation::new().set("prompt", json!(PROMPT)).set("chat", json!(false)).set("max_new", json!(max_new)).set("temp", json!(0.0)).set("top_k", json!(1)).set("seed", json!(1))
}

fn text(outcome: Outcome) -> String {
    outcome.outputs["text"].as_str().expect("a text output").to_string()
}

/// Run `model` once and return its text.
fn ask(exec: &Executor, model: &str, inv: Invocation) -> Result<String, String> {
    exec.run_blocking(model, "generate", inv, |_| {}).map(text)
}

/// A request for each adapter and for the base, all submitted before any is
/// answered, reply exactly as the folded server and the adapter-free server
/// reply to the same request; the adapters differ from each other and from
/// the base, so the equalities are not vacuous.
#[test]
fn every_id_answers_as_its_standalone_server_does_when_asked_at_once() {
    let f = fixture("multi-adapter-equal");
    let served = resident(&f, BASE, &f.base, Some(bank()));
    let exec = executor(vec![served.clone()]);
    let live = LiveAdapters::new(served.clone(), exec.clone());
    offer(&live, &served, &f.adapters[0]);
    offer(&live, &served, &f.adapters[1]);

    // The reference servers: the base alone with no bank, and each adapter folded.
    let plain = executor(vec![resident(&f, BASE, &f.base, None)]);
    let folded_0 = executor(vec![resident(&f, BASE, &f.folded[0], None)]);
    let folded_1 = executor(vec![resident(&f, BASE, &f.folded[1], None)]);
    let want_base = ask(&plain, BASE, greedy(NEW_TOKENS)).unwrap();
    let want_one = ask(&folded_0, BASE, greedy(NEW_TOKENS)).unwrap();
    let want_two = ask(&folded_1, BASE, greedy(NEW_TOKENS)).unwrap();
    assert!(want_base != want_one && want_base != want_two && want_one != want_two, "the fixture must tell the three apart: {want_base:?} {want_one:?} {want_two:?}");

    // Rounds, in a different order each time, every request on its own thread.
    for round in 0..3 {
        let order = [[BASE, ONE, TWO], [TWO, BASE, ONE], [ONE, TWO, BASE]][round];
        let asked: Vec<_> = order.iter().map(|&model| (model, { let exec = exec.clone(); std::thread::spawn(move || ask(&exec, model, greedy(NEW_TOKENS))) })).collect();
        for (model, handle) in asked {
            let got = handle.join().unwrap().unwrap_or_else(|e| panic!("round {round}: {model}: {e}"));
            let want = match model {
                BASE => &want_base,
                ONE => &want_one,
                _ => &want_two,
            };
            assert_eq!(&got, want, "round {round}: {model} must answer as its standalone server does");
        }
    }
    for e in [exec, plain, folded_0, folded_1] {
        e.shutdown();
    }
}

/// A reply names the adapter that decoded it by the identity its card carries
/// (id and content digest), the seed it used, and the base names no adapter.
#[test]
fn a_reply_names_the_adapter_that_answered_and_the_seed_it_used() {
    let f = fixture("multi-adapter-served");
    let served = resident(&f, BASE, &f.base, Some(bank()));
    let exec = executor(vec![served.clone()]);
    let live = LiveAdapters::new(served.clone(), exec.clone());
    offer(&live, &served, &f.adapters[0]);

    let answered = exec.run_blocking(ONE, "generate", greedy(4), |_| {}).expect("the adapter answers");
    let identity = exec.served_adapter(ONE).expect("the adapter is offered");
    assert_eq!(answered.outputs["adapter"], json!({"id": identity.id, "digest": identity.digest, "version": identity.version}));
    assert_eq!(identity.version, 1, "the first release of an id is version 1");
    assert_eq!(answered.outputs["seed"], json!(1));

    let base = exec.run_blocking(BASE, "generate", greedy(4), |_| {}).expect("the base answers");
    assert!(base.outputs.get("adapter").is_none(), "the base names no adapter: {:?}", base.outputs);
    exec.shutdown();
}

/// A refit keeps the id and changes the weights: the reply names the new
/// policy version, and the prompts the previous release cached are never
/// read for the new one (each release has its own prefix-cache namespace),
/// while the new release then caches its own.
#[test]
fn a_refit_adapter_never_reads_the_previous_releases_cached_prompts() {
    let f = fixture("multi-adapter-refit");
    let served = resident(&f, BASE, &f.base, Some(bank()));
    let exec = executor(vec![served.clone()]);
    let live = LiveAdapters::new(served.clone(), exec.clone());
    offer(&live, &served, &f.adapters[0]);

    let long = Invocation::new().set("prompt", json!("the quick brown fox jumps over the lazy dog while the sky is blue and the grass is green")).set("chat", json!(false)).set("max_new", json!(2)).set("temp", json!(0.0)).set("top_k", json!(1)).set("seed", json!(1));
    let cached = |exec: &Executor| -> (i64, serde_json::Value) {
        let out = exec.run_blocking(ONE, "generate", long.clone(), |_| {}).expect("the adapter answers");
        (out.outputs["cached_tokens"].as_i64().expect("a reply reports its cached tokens"), out.outputs["adapter"].clone())
    };
    let (cold, first) = cached(&exec);
    let (warm, _) = cached(&exec);
    assert_eq!(cold, 0, "a prompt no one has asked is computed");
    assert!(warm > 0, "the release caches its own prompt: {warm}");
    assert_eq!(first["version"], json!(1));

    // The next release of the same id, with different weights.
    let linears = attention_linears(&cfg());
    let next = f.dir.join("next.safetensors");
    write_lora_adapter(&next, ONE, BASE, RANK, &linears, 33);
    offer(&live, &served, &next);
    let identity = exec.served_adapter(ONE).expect("still offered");
    assert_eq!(identity.version, 2, "a release of the same id with different weights is the next version");

    let (after, second) = cached(&exec);
    assert_eq!(after, 0, "the previous release's cached prompt is not read by the new one");
    assert_eq!(second["version"], json!(2), "and the reply names the policy that decoded it");
    assert_eq!(second["digest"], json!(identity.digest));
    let (again, _) = cached(&exec);
    assert!(again > 0, "the new release caches its own prompt: {again}");
    exec.shutdown();
}

/// The views and the base are one instance: one activation, one key, and a
/// group that mixes them runs as one batch.
#[test]
fn base_and_adapters_share_one_instance_and_one_batch() {
    let f = fixture("multi-adapter-batch");
    let served = resident(&f, BASE, &f.base, Some(bank()));
    let exec = executor(vec![served.clone()]);
    let live = LiveAdapters::new(served.clone(), exec.clone());
    offer(&live, &served, &f.adapters[0]);
    offer(&live, &served, &f.adapters[1]);

    let key = InstanceKey::new(BASE, "default");
    let inv = Invocation::new();
    assert_eq!(served.instance_key("generate", &inv), key);

    // The first request is long and is running before the others are asked, so
    // the others queue behind it and are admitted together with it or as one
    // batch after it: batching is the property, not the thread scheduler.
    let spawn = |model: &'static str, new: u64| { let exec = exec.clone(); std::thread::spawn(move || ask(&exec, model, greedy(new))) };
    let mut asked = vec![spawn(BASE, 160)];
    wait_for("the first request to be admitted", || exec.stats().admitted >= 1);
    asked.extend([ONE, TWO, ONE].map(|model| spawn(model, 8)));
    wait_for("all four requests to be in flight at once", || exec.in_flight().len() >= 4);
    for handle in asked {
        handle.join().unwrap().expect("the request is answered");
    }
    wait_for("the executor to count all four jobs", || exec.stats().jobs >= 4);
    let stats = exec.stats();
    assert_eq!(stats.builds, 1, "one activation served the base and both adapters: {stats:?}");
    assert_eq!(exec.residency().placements.len(), 1, "one resident instance");
    assert!(stats.max_batch >= 2, "requests for different ids ran in one batch: {stats:?}");
    exec.shutdown();
}

/// Wait until `done` holds, failing with `what` after a minute. A reply reaches
/// its caller before the dispatcher has counted the job as done, so a test that
/// reads the executor's books right after a reply must wait for the books.
fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// A name that is not offered is an unknown model, whatever shape it has; a
/// caller cannot select an adapter by setting the reserved param, on the base
/// or on an adapter.
#[test]
fn an_unoffered_name_is_an_unknown_model_and_selection_cannot_be_forged() {
    let f = fixture("multi-adapter-forge");
    let served = resident(&f, BASE, &f.base, Some(bank()));
    let exec = executor(vec![served.clone()]);
    let live = LiveAdapters::new(served.clone(), exec.clone());
    offer(&live, &served, &f.adapters[0]);

    let want_base = ask(&exec, BASE, greedy(NEW_TOKENS)).unwrap();
    let want_one = ask(&exec, ONE, greedy(NEW_TOKENS)).unwrap();
    assert_ne!(want_base, want_one);

    for ghost in [TWO, "Qwen/Tiny:lab:ghost:v9", "Qwen/Tiny:lab:../x:v1", "pinned"] {
        let err = ask(&exec, ghost, greedy(4)).unwrap_err();
        assert!(err.starts_with("no model"), "{ghost}: {err}");
        assert!(!err.contains(".safetensors"), "the answer carries no path: {err}");
    }

    // The reserved param, set by the caller.
    assert_eq!(ask(&exec, BASE, greedy(NEW_TOKENS).set(ADAPTER_PARAM, json!(ONE))).unwrap(), want_base, "a caller reaching the base cannot select an adapter");
    assert_eq!(ask(&exec, ONE, greedy(NEW_TOKENS).set(ADAPTER_PARAM, json!(TWO))).unwrap(), want_one, "and a caller reaching one adapter cannot select another");
    exec.shutdown();
}

/// A withdrawn adapter's running request finishes; the new release offered
/// beside it answers; the old id is then unknown and the engine lets go of it.
#[test]
fn a_hot_swap_leaves_a_running_request_alone_and_serves_the_new_release_at_once() {
    let f = fixture("multi-adapter-swap");
    let served = resident(&f, BASE, &f.base, Some(bank()));
    let exec = executor(vec![served.clone()]);
    let live = LiveAdapters::new(served.clone(), exec.clone());
    offer(&live, &served, &f.adapters[0]);
    let before = ask(&exec, ONE, greedy(NEW_TOKENS)).unwrap();

    // A long request under the old release, running when it is swapped out.
    // The reply to `before` arrives ahead of the dispatcher's own bookkeeping,
    // so first wait for that job to leave the books: otherwise it is the job
    // this test sees "in flight" and the long request may not have reached the
    // executor when the old id is withdrawn.
    wait_for("the previous request to leave the executor's books", || exec.in_flight().is_empty());
    let long = {
        let exec = exec.clone();
        std::thread::spawn(move || ask(&exec, ONE, greedy(160)))
    };
    wait_for("the long request to reach the executor", || !exec.in_flight().is_empty());

    offer(&live, &served, &f.adapters[1]);
    live.retire(ONE);
    assert!(!exec.manifests().iter().any(|m| m.model == ONE), "the old id is unlisted at once");
    assert!(exec.manifests().iter().any(|m| m.model == TWO), "the new id is listed");
    assert_eq!(exec.served_adapter(ONE), None);
    assert!(exec.served_adapter(TWO).is_some_and(|a| a.id == TWO));
    assert!(ask(&exec, ONE, greedy(4)).unwrap_err().starts_with("no model"), "a request after the swap for the old id is an unknown model");

    let finished = long.join().unwrap().expect("the request that was running when its adapter was withdrawn finishes");
    assert!(finished.starts_with(&before), "and finishes on the adapter it began on: {finished:?} vs {before:?}");
    let after = ask(&exec, TWO, greedy(NEW_TOKENS)).unwrap();
    assert_ne!(after, before, "the new release answers differently from the old");

    // Once the old id's last job is done the registry lets go of it.
    let deadline = Instant::now() + Duration::from_secs(30);
    while served.adapters().ids() != [TWO.to_string()] {
        assert!(Instant::now() < deadline, "the withdrawn adapter was never released: {:?}", served.adapters().ids());
        std::thread::sleep(Duration::from_millis(20));
    }
    exec.shutdown();
}

/// The same card id under a new digest replaces the adapter under that id.
#[test]
fn a_new_release_under_the_same_card_id_replaces_the_adapter_under_that_id() {
    let f = fixture("multi-adapter-replace");
    let served = resident(&f, BASE, &f.base, Some(bank()));
    let exec = executor(vec![served.clone()]);
    let live = LiveAdapters::new(served.clone(), exec.clone());
    offer(&live, &served, &f.adapters[0]);
    let first = exec.served_adapter(ONE).unwrap();
    let want_first = ask(&exec, ONE, greedy(NEW_TOKENS)).unwrap();

    // A second file, same card id, other factors.
    let second_path = f.dir.join("one-again.safetensors");
    write_lora_adapter(&second_path, ONE, BASE, RANK, &attention_linears(&cfg()), 99);
    offer(&live, &served, &second_path);
    let second = exec.served_adapter(ONE).unwrap();
    assert_ne!(first.digest, second.digest, "the card reports the release now served");
    assert_eq!(exec.manifests().iter().filter(|m| m.model == ONE).count(), 1, "one model, not two");
    let want_second = ask(&exec, ONE, greedy(NEW_TOKENS)).unwrap();
    assert_ne!(want_first, want_second, "the id now answers as the new release");
    exec.shutdown();
}

/// The bank is part of what placement budgets; an adapter the bank cannot
/// hold, or an id that is not an adapter reference, or one that would shadow
/// a model, is refused with the reason.
#[test]
fn the_bank_is_budgeted_and_what_it_cannot_hold_is_refused_with_the_setting() {
    let f = fixture("multi-adapter-budget");
    let with_bank = resident(&f, BASE, &f.base, Some(bank()));
    let without = resident(&f, BASE, &f.base, None);
    let key = InstanceKey::new(BASE, "default");
    let extra = with_bank.estimate(&key).vram - without.estimate(&key).vram;
    // Rows the engine sizes its row buffers for: the larger of the decode batch (4) and the prefill chunk (64).
    assert_eq!(extra, bank().device_bytes(&cfg(), 64), "the estimate counts exactly the bank the engine will allocate");
    assert!(extra > 0);

    let exec = executor(vec![with_bank.clone(), Arc::new(QwenResident::from_card_configured(f.base.to_str().unwrap(), &ModelCard::new("Qwen/Other", "qwen"), Some(&f.tokenizer), serve_config(None)))]);
    let live = LiveAdapters::new(with_bank.clone(), exec.clone());

    // An adapter trained at a higher rank than the bank holds.
    let wide = f.dir.join("wide.safetensors");
    write_lora_adapter(&wide, "Qwen/Tiny:lab:wide:v1", BASE, RANK * 2, &attention_linears(&cfg()), 5);
    let loaded = verify_adapter(&wide, &with_bank.served_base()).unwrap();
    assert!(live.serve(loaded).unwrap_err().contains("--adapter-rank-cap"));

    // An id that names a model, not an adapter.
    let mut renamed = verify_adapter(&f.adapters[0], &with_bank.served_base()).unwrap();
    renamed.release.id = "pinned".to_string();
    assert!(live.serve(renamed).unwrap_err().contains("not a model reference"));

    // An adapter whose id is a served model's.
    let mut shadow = verify_adapter(&f.adapters[0], &with_bank.served_base()).unwrap();
    shadow.release.id = "Qwen/Other".to_string();
    assert!(live.serve(shadow).is_err(), "an adapter cannot take a model's id");
    assert!(exec.manifests().iter().any(|m| m.model == "Qwen/Other"), "and the model is untouched");
    live.retire("Qwen/Other");
    assert!(exec.manifests().iter().any(|m| m.model == "Qwen/Other"), "retiring cannot withdraw a model that is not one of this resident's adapters");
    assert!(exec.manifests().iter().any(|m| m.model == BASE));

    // A server started without a bank offers no adapter at all.
    let bare = resident(&f, "Qwen/Bare", &f.base, None);
    let exec_bare = executor(vec![bare.clone()]);
    let loaded = verify_adapter(&f.adapters[0], &bare.served_base());
    assert!(loaded.is_err(), "bound by id, the adapter is for {BASE}, not Qwen/Bare");
    exec.shutdown();
    exec_bare.shutdown();
}

/// SPEC (publication under continuous load): an adapter id re-published while its lane never drains is routed to the
/// new version for every request admitted after the swap, while the requests running at the swap finish on the weights
/// they began on and every reply names the release that decoded it.
///
/// The bound this test records: the first request submitted after `LiveAdapters::serve` returned is admitted on the
/// new version, however loaded the lane is (the route is refreshed at admission, not when the lane happens to idle).
/// The load is `PRESSURE` threads asking back to back, so a request is always running; the test fails rather than
/// passes vacuously if the lane was not loaded when the probe was answered.
#[test]
fn a_republished_id_routes_new_requests_to_the_new_version_while_the_lane_never_drains() {
    const PRESSURE: usize = 3;
    const TOKENS: u64 = 48;
    let f = fixture("multi-adapter-load");
    let served = resident(&f, BASE, &f.base, Some(bank()));
    let exec = executor(vec![served.clone()]);
    let live = LiveAdapters::new(served.clone(), exec.clone());
    offer(&live, &served, &f.adapters[0]);

    // The reference servers: adapter one folded into the base, and the weights the id is re-published with (seed 22,
    // the second fixture adapter's) folded into it.
    let folded_old = executor(vec![resident(&f, BASE, &f.folded[0], None)]);
    let folded_new = executor(vec![resident(&f, BASE, &f.folded[1], None)]);
    let (want_old, want_new) = (ask(&folded_old, BASE, greedy(TOKENS)).unwrap(), ask(&folded_new, BASE, greedy(TOKENS)).unwrap());
    assert_ne!(want_old, want_new, "the two releases must be told apart by their text");
    let next = f.dir.join("one-v2.safetensors");
    write_lora_adapter(&next, ONE, BASE, RANK, &attention_linears(&cfg()), 22);

    // Continuous load: each thread asks again the moment it is answered, and records which release answered what.
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    // Progress ticks seen: a request that has ticked is running in the scheduler, not waiting to be admitted.
    let ticks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let load: Vec<_> = (0..PRESSURE)
        .map(|_| {
            let (exec, stop, ticks) = (exec.clone(), stop.clone(), ticks.clone());
            std::thread::spawn(move || {
                let mut replies = Vec::new();
                while !stop.load(std::sync::atomic::Ordering::SeqCst) {
                    let ticks = ticks.clone();
                    let out = exec.run_blocking(ONE, "generate", greedy(TOKENS), move |_| _ = ticks.fetch_add(1, std::sync::atomic::Ordering::SeqCst)).expect("the adapter answers under load");
                    replies.push((out.outputs["adapter"]["version"].as_u64().expect("a reply names its version"), text(out)));
                }
                replies
            })
        })
        .collect();
    wait_for("the lane to be loaded and generating", || exec.in_flight().len() >= PRESSURE && ticks.load(std::sync::atomic::Ordering::SeqCst) >= 3 * PRESSURE);

    offer(&live, &served, &next);
    assert_eq!(exec.served_adapter(ONE).expect("still offered").version, 2);
    let started = Instant::now();
    let probe = exec.run_blocking(ONE, "generate", greedy(TOKENS), |_| {}).expect("the probe is answered");
    let waited = started.elapsed();
    assert!(!exec.in_flight().is_empty(), "the lane drained before the probe was answered, so this run proves nothing about a loaded lane");
    assert_eq!(probe.outputs["adapter"]["version"], json!(2), "the first request after the swap decodes on the new version (waited {waited:?})");
    assert_eq!(text(probe), want_new, "and with the new weights");

    stop.store(true, std::sync::atomic::Ordering::SeqCst);
    let replies: Vec<(u64, String)> = load.into_iter().flat_map(|t| t.join().unwrap()).collect();
    assert!(replies.iter().any(|r| r.0 == 1) && replies.iter().any(|r| r.0 == 2), "the load spans the swap: {:?}", replies.iter().map(|r| r.0).collect::<Vec<_>>());
    for (version, got) in &replies {
        assert_eq!(got, if *version == 1 { &want_old } else { &want_new }, "a reply naming version {version} was decoded by that release's weights");
    }
    for e in [exec, folded_old, folded_new] {
        e.shutdown();
    }
}
