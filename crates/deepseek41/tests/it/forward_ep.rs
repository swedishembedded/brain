// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the whole release, expert-parallel over the selected cards of one node (`deepseek41::ep`): one OS process per
//! rank, one card each, the routed experts of every layer split over the ranks and the selected token rows exchanged
//! with `all_to_all_v` over the device collective (NCCL where the cards have it), reproduces the reference as the
//! one-device forward does, and is timed.
//!
//! The ranks are this test binary re-executed (`--ignored --exact forward_ep::rank_process`) under a job plan and
//! secret, as `model`'s `nccl_job` tests run theirs. Each rank opens the release, measures what its card has free, its
//! roofline and the group's link, and the ranks agree on the arrangement (`ep::arrangement`, the shared planner) and on
//! the expert placement (`ExpertPlacement::proportional` over the device bytes each rank has for experts: its free
//! memory, less the dense layer weights and the head where it runs a sequence). Then, per case:
//!
//! - `batch1` (one sequence, on rank 0; the other ranks only serve experts): a first prefill with nothing cached
//!   measures each rank's working set; each rank's expert cache gets what is left of its card and is filled with its own
//!   experts (as many as fit; the rest stream through the cache when selected); the scenario's prefill and decode steps,
//!   then greedy steps past them, are timed; then both parity runs of `forward_real` (every tap against the goldens,
//!   the same tolerances and envelope as the one-device whole-model test) on the same model.
//! - `batchN` (one sequence per rank, each rank's prompt the scenario's rotated by its rank): the same planning with
//!   the dense layers on every rank, then lockstep greedy decode on every rank, timed.
//! - `batched` (an `#[ignore]`d throughput harness): rank 0 brings batches of many sequences through
//!   `Model::forward_batch`, the other ranks serve experts; per batch size the batched prefill and decode steps are
//!   timed.
//!
//! Each rank reports its placement, budget, preload, the expert exchange's counts and host time, its card's peak and
//! its peak resident set; the parent prints them. Skips visibly without the release, the goldens, the CUDA backend
//! with as many cards as ranks (at least two), or NCCL.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::time::{Duration, Instant};

use deepseek41::ep::{self, ExpertParallel, ExpertPlacement};
use deepseek41::forward::{kernels, ExpertEviction, Model, Numerics};
use deepseek41::weights::{Reads, Weights};
use gpu_core::devgroup::RankGroup;
use gpu_core::{CollectiveDtype, Gpu};
use model::collective::{values_to_words, words_to_values, Collective, Payload};
use model::plan::{Cluster, Link, Workload};
use model::{CollectivePath, JobContext, JobPlan, JobSecret};
use serde_json::{json, Value};

use crate::forward_real::{batch_prompts, batched_run, gib, goldens, host_available, parity, phases, print_kernel_times, release, Release, BATCHES, BATCH_STEPS, GREEDY_STEPS};

const CHILD: &str = "rank_process";
/// A rank waits on its peers inside the group's operations while one of them runs a parity phase with taps or reads
/// its experts: minutes, not the default seconds.
const OP_TIMEOUT_MS: u64 = 3_600_000;
/// How long one case's ranks may run.
const CASE_LIMIT: Duration = Duration::from_secs(5400);

fn fail(rank: usize, what: impl std::fmt::Display) -> ! {
    eprintln!("rank {rank}: {what}");
    std::process::exit(3);
}

/// Whether this process can run `world` ranks on cards: the CUDA backend, that many selected cards, NCCL's
/// per-process communicator. Skips by name when not.
fn cards_for(world: usize) -> bool {
    if brain_testutil::gpu_unavailable(gpu_core::testgpu::missing_gpu()) {
        return false;
    }
    if world < 2 {
        brain_testutil::skip_unavailable(&format!("expert parallelism needs at least two selected cards, {world} selected (pass -- --device gpu0,gpu1 --backend cuda)"));
        return false;
    }
    if gpu_core::backend_name() != "cuda" {
        brain_testutil::skip_unavailable(&format!("needs the CUDA backend selected, not '{}'", gpu_core::backend_name()));
        return false;
    }
    if let Err(e) = gpu_core::testgpu::stage_cards(None, world) {
        brain_testutil::skip_unavailable(&format!("{world} ranks need {world} cards: {e}"));
        return false;
    }
    let probe = Gpu::new_on(gpu_core::testgpu::cards()[0], &[]);
    if let Err(e) = RankGroup::supported(&probe) {
        brain_testutil::skip_unavailable(&format!("needs NCCL's per-process communicator: {e}"));
        return false;
    }
    true
}

/// One case's ranks: a plan (data parallel over sequences, one expert group over every rank, device collectives), a
/// secret, a directory for their logs and results.
struct Job {
    dir: PathBuf,
    plan: PathBuf,
    secret: PathBuf,
}

impl Job {
    fn new(name: &str, world: usize) -> Job {
        let dir = std::env::temp_dir().join(format!("brain-ds41-ep-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let address = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
        let mut plan = JobPlan::new(name, world, address);
        plan.handshake_timeout_ms = 600_000;
        plan.op_timeout_ms = OP_TIMEOUT_MS;
        plan.collectives = CollectivePath::Device;
        plan.dp = world;
        plan.ep = world;
        let path = dir.join("plan.json");
        plan.write(&path).unwrap();
        let secret = dir.join("job.secret");
        JobSecret::random().write(&secret).unwrap();
        Job { dir, plan: path, secret }
    }

    fn log(&self, rank: usize) -> String {
        std::fs::read_to_string(self.dir.join(format!("rank-{rank}.log"))).unwrap_or_default()
    }

    /// Run every rank of `case`; each rank's result document, after printing every rank's log.
    fn run(&self, world: usize, case: &str) -> Vec<Value> {
        let children: Vec<Child> = (0..world)
            .map(|rank| {
                let log = std::fs::File::create(self.dir.join(format!("rank-{rank}.log"))).unwrap();
                // the rank runs on the cards this binary was given (`--device`, `--backend`)
                brain_testutil::child_test(module_path!(), CHILD)
                    .arg("--")
                    .arg(format!("--rank={rank}"))
                    .arg(format!("--case={case}"))
                    .arg(format!("--plan={}", self.plan.display()))
                    .arg(format!("--secret={}", self.secret.display()))
                    .arg(format!("--out={}", self.dir.join(format!("rank-{rank}.json")).display()))
                    .stdin(Stdio::null())
                    .stdout(Stdio::from(log.try_clone().unwrap()))
                    .stderr(Stdio::from(log))
                    .spawn()
                    .unwrap()
            })
            .collect();
        let deadline = Instant::now() + CASE_LIMIT;
        let mut codes = vec![None; world];
        let mut children: Vec<Option<Child>> = children.into_iter().map(Some).collect();
        // wait for every rank; a rank that fails ends the case (its peers would wait on it until the op timeout)
        while codes.iter().any(Option::is_none) {
            for (rank, slot) in children.iter_mut().enumerate() {
                if let Some(child) = slot.as_mut() {
                    if let Some(status) = child.try_wait().unwrap() {
                        codes[rank] = Some(status.code().unwrap_or(-1));
                        *slot = None;
                    }
                }
            }
            let failed = codes.iter().any(|c| matches!(c, Some(c) if *c != 0));
            if failed || Instant::now() >= deadline {
                for (rank, slot) in children.iter_mut().enumerate() {
                    if let Some(mut child) = slot.take() {
                        child.kill().ok();
                        child.wait().ok();
                        codes[rank] = Some(-9);
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        for (rank, code) in codes.iter().enumerate() {
            println!("---- {case} rank {rank} (exit {code:?}) ----\n{}", self.log(rank));
        }
        for (rank, code) in codes.iter().enumerate() {
            assert_eq!(*code, Some(0), "{case}: rank {rank} failed (log above)");
        }
        (0..world).map(|r| serde_json::from_str(&std::fs::read_to_string(self.dir.join(format!("rank-{r}.json"))).unwrap()).unwrap()).collect()
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

#[brain_testutil::test]
fn the_whole_release_runs_expert_parallel_over_the_cards_of_one_node() {
    let Some(r) = release() else { return };
    let Some((dir, layers)) = goldens(&r, "golden/deepseek41-full") else { return };
    assert_eq!(layers, r.cfg.n_layers as usize, "golden/deepseek41-full must cover every layer");
    if !dir.join("quant/text.safetensors").is_file() {
        brain_testutil::skip(&format!("{}: absent", dir.join("quant/text.safetensors").display()));
        return;
    }
    let world = gpu_core::testgpu::cards().len();
    if !cards_for(world) {
        return;
    }
    for case in ["batch1", "batchN"] {
        let job = Job::new(case, world);
        let results = job.run(world, case);
        println!("{case}: {}", json!({ "world": world, "ranks": results }));
    }
}

/// What a rank's card has free for this process to plan with now: the driver's free bytes on its card, read live
/// (`Gpu::max_buffer_bytes`), plus what this process's allocator holds released. No estimated headroom: the working set
/// a call needs is measured (the first call's transient peak) and kept free beside the experts.
fn available(g: &Gpu, card: u32) -> u64 {
    let usage = g.memory_usage().unwrap_or_else(|| panic!("card {card}: allocations not accounted"));
    g.max_buffer_bytes() + usage.reserved.saturating_sub(usage.live)
}

/// One value per rank, gathered in rank order (u64 words, exactly).
fn gather_words(job: &dyn Collective, rank: usize, words: &[u64]) -> Vec<Vec<u64>> {
    let got = pollster::block_on(job.all_gather(rank, Payload::f32(words_to_values(words)))).unwrap_or_else(|e| fail(rank, e));
    let all = values_to_words(&got.data).unwrap_or_else(|e| fail(rank, e));
    all.chunks(words.len()).map(<[u64]>::to_vec).collect()
}

fn barrier(job: &dyn Collective, rank: usize) {
    pollster::block_on(job.all_reduce(rank, Payload::f32(vec![0.0]))).unwrap_or_else(|e| fail(rank, e));
}

/// The group's link as its collectives see it: the time of a one-word device all-reduce, and the bus bandwidth of one
/// of `bytes` (`2 (n - 1) / n` of the buffer crosses the link per rank).
fn measure_link(job: &dyn Collective, rank: usize, g: &Gpu, world: usize, bytes: u64) -> Link {
    let time = |words: u64| -> f64 {
        let buf = g.storage(words);
        let bufs = [(&buf, words)];
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            barrier(job, rank);
            let t0 = Instant::now();
            pollster::block_on(job.all_reduce_device(rank, g, &bufs, CollectiveDtype::F32, 1.0)).unwrap_or_else(|e| fail(rank, e));
            pollster::block_on(job.settle_device(rank, g)).unwrap_or_else(|e| fail(rank, e));
            best = best.min(t0.elapsed().as_secs_f64());
        }
        best
    };
    let latency = time(1);
    let big = time(bytes / 4);
    let n = world as f64;
    Link { bytes_per_s: 2.0 * (n - 1.0) / n * bytes as f64 / (big - latency).max(1e-9), latency_s: latency }
}

/// The scenario's token phases and the reference's greedy tokens (rank 0 reads the goldens; every rank receives them).
fn scenario(job: &dyn Collective, rank: usize, dir: &Path) -> (Vec<Vec<u32>>, Vec<usize>) {
    let mut flat = Vec::new();
    if rank == 0 {
        let taps = brain_testutil::parity::load(&dir.join("quant/text.safetensors"));
        let ph = phases(&taps);
        flat.push(ph.len() as f32);
        for (p, tokens) in &ph {
            flat.push(taps[&format!("{p}/output_ids")].data[0]);
            flat.push(tokens.len() as f32);
            flat.extend(tokens.iter().map(|&t| t as f32));
        }
    }
    let got = pollster::block_on(job.broadcast(rank, Payload::f32(flat), 0)).unwrap_or_else(|e| fail(rank, e)).data;
    let (mut at, mut tokens, mut want) = (1, Vec::new(), Vec::new());
    for _ in 0..got[0] as usize {
        want.push(got[at] as usize);
        let n = got[at + 1] as usize;
        tokens.push(got[at + 2..at + 2 + n].iter().map(|&v| v as u32).collect());
        at += 2 + n;
    }
    (tokens, want)
}

/// The rank's side: the case's planning, its runs, and its report (module documentation).
fn rank_case(rank: usize, ctx: &JobContext, case: &str) -> Value {
    let world = ctx.plan().world_size;
    let job = ctx.job_collective().unwrap_or_else(|e| fail(rank, e));
    let r: Release = release().unwrap_or_else(|| fail(rank, "the release is not in the model store"));
    let (dir, layers) = goldens(&r, "golden/deepseek41-full").unwrap_or_else(|| fail(rank, "the whole-model goldens are absent"));
    let card = gpu_core::testgpu::cards()[rank];
    let g = Gpu::new_on(card, kernels());
    if case == "profile" {
        // Nsight Systems 2023.4's CUDA trace faults inside a newer toolkit's vendor library: the profiled run's
        // products decline it (the decode steps it profiles take none; the prefill's take the in-house kernels)
        g.set_declines_library(true);
    }
    let (phase_tokens, want) = scenario(&job, rank, &dir);
    let drives = |q: usize| case == "batchN" || q == 0;
    let mine = drives(rank);
    let prompt: Vec<u32> = {
        let mut p = phase_tokens[0].clone();
        let n = p.len();
        p.rotate_left(rank % n);
        p
    };
    let decode_phases = phase_tokens.len() - 1;
    let capacity = prompt.len() + decode_phases + GREEDY_STEPS;
    brain_testutil::reset_peak_rss();

    // the model, and what this card has for it
    let t_open = Instant::now();
    let w = Weights::open_with(&r.ckpt, &r.cfg, Reads::Direct).unwrap_or_else(|e| fail(rank, e));
    let mut model = Model::new(&g, r.cfg.clone(), w, r.vocab.clone(), Numerics::Quant, layers).unwrap_or_else(|e| fail(rank, e));
    let (dense, head, expert) = (model.dense_resident_bytes(), model.head_bytes(), model.expert_bytes());
    let avail = available(&g, card.index);
    let room = avail.saturating_sub(if mine { dense + head } else { 0 });
    let roofs = gpu_core::roof::ensure(&g).unwrap_or_else(|| fail(rank, "the card's roofline is not measurable"));
    let link = measure_link(&job, rank, &g, world, 256 << 20);
    let ranks = gather_words(&job, rank, &[avail, room, (f64::from(roofs.gflops) * 1e9) as u64, (f64::from(roofs.gbs) * 1e9) as u64, link.bytes_per_s as u64, (link.latency_s * 1e9) as u64]);
    let col = |i: usize| ranks.iter().map(|v| v[i]).collect::<Vec<u64>>();
    let rooms = col(1);
    let min = |i: usize| col(i).into_iter().min().unwrap_or(0);
    let link = Link { bytes_per_s: min(4) as f64, latency_s: col(5).into_iter().max().unwrap_or(0) as f64 * 1e-9 };
    // every field measured: memory, roofline and link per rank, the weakest rank's figure planned with; only a
    // tensor-parallel split narrows a GEMM, and this forward runs none, so no tile floor applies
    let cluster = Cluster { nodes: 1, gpus_per_node: world, mem_bytes: min(0), flops: min(2) as f64, hbm_bytes_per_s: min(3) as f64, gemm_min_dim: 1, intra: link, inter: link };
    let sequences = (0..world).filter(|&q| drives(q)).count();
    let shape = ep::moe_shape(&r.cfg, layers, dense + head, expert);
    let workload = Workload::Serve { tokens: sequences, sequences, context: capacity, kv_bytes_per_token: ep::kv_bytes_per_token(&r.cfg, layers) };
    let arrangement = ep::arrangement(&cluster, &shape, &workload).unwrap_or_else(|e| fail(rank, e));
    let placement = ExpertPlacement::proportional(layers, r.cfg.experts as usize, &rooms).unwrap_or_else(|e| fail(rank, e));
    let held = placement.held_by(rank);
    if rank == 0 {
        println!(
            "plan ({case}): {world} ranks, {sequences} sequences; per rank available {:?} GiB, room for experts {:?} GiB; experts {:.1} GiB in all ({} of {:.1} MB), dense + head {:.1} GiB a replica; link {:.1} GB/s, {:.1} us; arrangement {:?}, rank bytes {:.1} GiB, fits {} (cost {:?}); experts held {:?}",
            col(0).iter().map(|&b| (gib(b) * 10.0).round() / 10.0).collect::<Vec<_>>(),
            rooms.iter().map(|&b| (gib(b) * 10.0).round() / 10.0).collect::<Vec<_>>(),
            gib(shape.expert_params),
            layers * r.cfg.experts as usize,
            expert as f64 / 1e6,
            gib(dense + head),
            link.bytes_per_s / 1e9,
            link.latency_s * 1e6,
            arrangement.grid,
            gib(arrangement.rank_bytes),
            arrangement.fits,
            arrangement.cost,
            (0..world).map(|q| placement.held_by(q)).collect::<Vec<_>>()
        );
    }
    model.set_expert_parallel(ExpertParallel { collective: &job, rank, placement: placement.clone() }).unwrap_or_else(|e| fail(rank, e));
    if mine {
        model.set_resident_budget(dense);
    }
    let t_open = t_open.elapsed().as_secs_f64();

    // a first call with nothing cached: the working set
    g.reset_memory_peak();
    let t0 = Instant::now();
    if mine && case == "batched" {
        // the largest batch's prefill: the largest working set the timed batches need
        let largest = *BATCHES.last().expect("batch sizes");
        batched_run(&model, &batch_prompts(&r.cfg, &prompt, largest, prompt.len()), 0, "streamed");
    } else if mine {
        let mut cache = model.cache(capacity);
        model.forward(&mut cache, &prompt, None).unwrap_or_else(|e| fail(rank, e));
    }
    model.serve_experts().unwrap_or_else(|e| fail(rank, e));
    let streamed_prefill = t0.elapsed().as_secs_f64();
    let usage = g.memory_usage().unwrap_or_else(|| fail(rank, "the card's allocations are not accounted"));
    let transient = usage.peak_live.saturating_sub(usage.live);
    // this card's experts, as many as its free memory holds besides that working set
    let budget = available(&g, card.index).saturating_sub(transient);
    model.set_expert_cache(budget, ExpertEviction::Lru);
    let t1 = Instant::now();
    let (kept, kept_bytes) = model.preload_experts(&|l, e| placement.owner(l, e) == rank, transient.max(1)).unwrap_or_else(|e| fail(rank, e));
    let preload = t1.elapsed().as_secs_f64();
    // a rank that brings rows keeps the Engram tables in host memory as far as its share of the node's measured host
    // memory holds them (the ranks that bring rows split it; each keeps what its own run has needed so far)
    let drivers = (0..world).filter(|&q| drives(q)).count() as u64;
    let host = host_available().unwrap_or(0);
    let host_budget = if mine { (host / drivers).saturating_sub(brain_testutil::peak_rss_bytes()) } else { 0 };
    let t2 = Instant::now();
    let (tables, table_bytes) = if mine { model.hold_engram_tables(host_budget).unwrap_or_else(|e| fail(rank, e)) } else { (0, 0) };
    let engram_load = t2.elapsed().as_secs_f64();
    println!(
        "rank {rank}: open {t_open:.1} s; streamed first call {streamed_prefill:.1} s; working set {:.2} GiB; expert budget {:.1} GiB; preloaded {kept} of the {held} experts it holds ({:.1} GiB) in {preload:.1} s; host available {:.1} GiB, Engram tables held {tables} ({:.1} GiB of {:.1}) in {engram_load:.1} s",
        gib(transient),
        gib(budget),
        gib(kept_bytes),
        gib(host),
        gib(table_bytes),
        gib(model.engram_table_bytes())
    );
    barrier(&job, rank);
    if case == "profile" {
        return profile_steps(&job, rank, &model, &prompt, capacity);
    }
    if case == "batched" {
        // rank 0 brings every batch; the others serve their experts until it is done
        let mut lines = Vec::new();
        if mine {
            for b in BATCHES {
                let (line, prefill, decode) = batched_run(&model, &batch_prompts(&r.cfg, &prompt, b, prompt.len()), BATCH_STEPS, &format!("{world} ranks"));
                println!("rank {rank} {line}");
                lines.push(json!({ "batch": b, "prefill_tokens_per_s": prefill, "decode_tokens_per_s": decode, "line": line }));
            }
        }
        model.serve_experts().unwrap_or_else(|e| fail(rank, e));
        let ex = model.ep_stats();
        println!(
            "rank {rank} batched: exchange {:.1} s, pairs sent {} received {}; card peak {:.1} GiB; host peak RSS {:.1} GiB",
            ex.exchange.as_secs_f64(),
            ex.sent_pairs,
            ex.received_pairs,
            gib(g.memory_usage().map_or(0, |u| u.peak_live)),
            gib(brain_testutil::peak_rss_bytes())
        );
        return json!({ "rank": rank, "batches": lines, "working_set_gib": gib(transient), "experts_kept": kept });
    }

    // the timed run
    g.reset_memory_peak();
    model.reset_expert_cache_stats();
    model.reset_ep_stats();
    let mut rows = Vec::new();
    let (mut prefill_t, mut decode_t, mut decode_n, mut exch_decode, mut agree) = (0.0, 0.0, 0usize, 0.0, 0usize);
    let t_run = Instant::now();
    if mine {
        let mut cache = model.cache(capacity);
        let mut token = None;
        for step in 0..1 + decode_phases + GREEDY_STEPS {
            // rank 0 of batch1 follows the scenario's tokens, then its own greedy ones
            let tokens = match (step, token) {
                (0, _) => prompt.clone(),
                (s, _) if case == "batch1" && s <= decode_phases => phase_tokens[s].clone(),
                (_, Some(t)) => vec![t],
                _ => unreachable!("a step after the first has a token"),
            };
            model.reset_expert_cache_stats();
            let ex0 = model.ep_stats();
            let t = Instant::now();
            let logits = model.forward(&mut cache, &tokens, None).unwrap_or_else(|e| fail(rank, e));
            let dt = t.elapsed().as_secs_f64();
            let arg = model::hostmath::argmax_row(&logits) as usize;
            token = Some(arg as u32);
            let ex = model.ep_stats();
            let exch = (ex.exchange - ex0.exchange).as_secs_f64();
            let st = model.expert_cache_stats();
            if step == 0 {
                prefill_t = dt;
            } else {
                (decode_t, decode_n, exch_decode) = (decode_t + dt, decode_n + 1, exch_decode + exch);
            }
            let reference = (case == "batch1" && step <= decode_phases).then(|| want.get(step).copied()).flatten();
            agree += usize::from(Some(arg) == reference);
            rows.push(format!(
                "step {step} ({} tokens): {dt:.3} s, exchange {exch:.3} s ({:.0} %), pairs sent {} received {}, experts {} hit {} read, token {arg}{}",
                tokens.len(),
                100.0 * exch / dt,
                ex.sent_pairs - ex0.sent_pairs,
                ex.received_pairs - ex0.received_pairs,
                st.hits,
                st.misses,
                reference.map_or(String::new(), |w| format!(" (reference {w})"))
            ));
        }
    }
    model.serve_experts().unwrap_or_else(|e| fail(rank, e));
    let run_t = t_run.elapsed().as_secs_f64();
    let ex = model.ep_stats();
    let st = model.expert_cache_stats();
    let peak = g.memory_usage().map_or(0, |u| u.peak_live);
    for row in &rows {
        println!("rank {rank} {case} {row}");
    }
    let decode = decode_t / decode_n.max(1) as f64;
    if !mine {
        println!(
            "rank {rank} {case}: served experts only; whole run {run_t:.1} s, of it in the exchange (mostly waiting for rank 0's dense layers) {:.1} s, pairs received {}; expert cache {} hit {} read; card peak {:.1} GiB; host peak RSS {:.1} GiB",
            ex.exchange.as_secs_f64(),
            ex.received_pairs,
            st.hits,
            st.misses,
            gib(peak),
            gib(brain_testutil::peak_rss_bytes())
        );
    } else {
    println!(
        "rank {rank} {case}: prefill {prefill_t:.2} s ({:.3} s/token), decode mean {decode:.3} s/token over {decode_n} steps ({:.2} tokens/s on this rank), exchange share of decode {:.0} %; whole run {run_t:.1} s, exchange {:.1} s ({:.0} %), pairs sent {} received {}; expert cache {} hit {} read; card peak {:.1} GiB; host peak RSS {:.1} GiB{}",
        prefill_t / prompt.len() as f64,
        1.0 / decode.max(1e-9),
        100.0 * exch_decode / decode_t.max(1e-9),
        ex.exchange.as_secs_f64(),
        100.0 * ex.exchange.as_secs_f64() / run_t,
        ex.sent_pairs,
        ex.received_pairs,
        st.hits,
        st.misses,
        gib(peak),
        gib(brain_testutil::peak_rss_bytes()),
        if case == "batch1" { format!("; greedy tokens {agree} of {} as the reference", decode_phases + 1) } else { String::new() }
    );
    }
    let report = json!({
        "rank": rank,
        "drives": mine,
        "available_gib": gib(avail),
        "room_gib": gib(room),
        "experts_held": held,
        "experts_kept": kept,
        "expert_budget_gib": gib(budget),
        "working_set_gib": gib(transient),
        "preload_s": preload,
        "engram_tables_held": tables,
        "engram_load_s": engram_load,
        "prefill_s_per_token": if mine { prefill_t / prompt.len() as f64 } else { 0.0 },
        "decode_s_per_token": decode,
        "decode_exchange_share": exch_decode / decode_t.max(1e-9),
        "run_s": run_t,
        "exchange_s": ex.exchange.as_secs_f64(),
        "pairs_sent": ex.sent_pairs,
        "pairs_received": ex.received_pairs,
        "cache_hits": st.hits,
        "cache_misses": st.misses,
        "card_peak_gib": gib(peak),
        "host_peak_rss_gib": gib(brain_testutil::peak_rss_bytes()),
    });

    // batch1: both parity runs on the same model, its experts resident, the other ranks serving
    if case == "batch1" {
        barrier(&job, rank);
        let outcome = if rank == 0 { std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| parity(&r, &g, &dir, layers, true, Some(&model)))) } else { Ok(()) };
        // a rank done with its own calls serves the others' until none brings rows
        model.serve_experts().unwrap_or_else(|e| fail(rank, e));
        if let Err(p) = outcome {
            std::panic::resume_unwind(p);
        }
    }
    report
}

/// Greedy decode steps [`the_expert_parallel_decode_step_under_a_profiler`] runs before the profiled ones.
const PROFILE_WARM_STEPS: usize = 8;
/// Decode steps run inside the `ds41.profile` range, each in a `ds41.decode` range on rank 0.
const PROFILE_STEPS: usize = 3;

/// The batched forward's throughput expert-parallel over the cards of one node: rank 0 brings batches of
/// `forward_real::BATCHES` sequences (the scenario's prompt, then random prompts of its length), the other ranks serve
/// their experts; per batch size one batched prefill and `BATCH_STEPS` batched greedy decode steps are timed, after the
/// same planning as `batch1` (the working set measured on the largest batch's prefill).
#[brain_testutil::test]
#[ignore = "a throughput harness for the cards of one node with the release"]
fn the_batched_decode_throughput_expert_parallel() {
    let Some(r) = release() else { return };
    if goldens(&r, "golden/deepseek41-full").is_none() {
        return;
    }
    let world = gpu_core::testgpu::cards().len();
    if !cards_for(world) {
        return;
    }
    let job = Job::new("batched", world);
    let results = job.run(world, "batched");
    println!("batched: {}", json!({ "world": world, "ranks": results }));
}

/// A profiling harness, not a gate: the `batch1` case's planning (rank 0 drives one sequence, every rank keeps its
/// experts), then the prefill and [`PROFILE_WARM_STEPS`] greedy decode steps, then [`PROFILE_STEPS`] more with every
/// rank inside the NVTX range `ds41.profile` (rank 0's steps each in `ds41.decode`, a serving rank's calls each in
/// `ds41.call`; the exchange's own ranges `ds41.ep.*` split them). Run it under Nsight Systems, which follows the rank
/// processes: `nsys profile -t cuda,nvtx ... <test binary> --ignored --exact forward_ep::the_expert_parallel_...`.
#[brain_testutil::test]
#[ignore = "a profiling harness for the cards of one node with the release and its goldens; run it under Nsight Systems"]
fn the_expert_parallel_decode_step_under_a_profiler() {
    let Some(r) = release() else { return };
    let Some((dir, _)) = goldens(&r, "golden/deepseek41-full") else { return };
    if !dir.join("quant/text.safetensors").is_file() {
        brain_testutil::skip(&format!("{}: absent", dir.join("quant/text.safetensors").display()));
        return;
    }
    let world = gpu_core::testgpu::cards().len();
    if !cards_for(world) {
        return;
    }
    let job = Job::new("profile", world);
    job.run(world, "profile");
}

/// The `profile` case after planning (see [`the_expert_parallel_decode_step_under_a_profiler`]).
fn profile_steps(job: &dyn Collective, rank: usize, model: &Model, prompt: &[u32], capacity: usize) -> Value {
    let mut cache = (rank == 0).then(|| model.cache(capacity));
    let step = |cache: &mut deepseek41::forward::Cache, tokens: &[u32], label: &str| -> Vec<f32> {
        let t = Instant::now();
        let out = model.forward(cache, tokens, None).unwrap_or_else(|e| fail(rank, e));
        let st = model.expert_cache_stats();
        println!("rank 0 profile {label}: {:.3} s, experts {} hit {} read", t.elapsed().as_secs_f64(), st.hits, st.misses);
        model.reset_expert_cache_stats();
        out
    };
    let mut logits = match cache.as_mut() {
        Some(c) => {
            let mut logits = step(c, prompt, "prefill");
            for i in 0..PROFILE_WARM_STEPS {
                let token = model::hostmath::argmax_row(&logits) as u32;
                logits = step(c, &[token], &format!("warm {i}"));
            }
            logits
        }
        None => Vec::new(),
    };
    model.serve_experts().unwrap_or_else(|e| fail(rank, e));
    barrier(job, rank);
    let profile = gpu_core::markers::range(c"ds41.profile");
    if let Some(c) = cache.as_mut() {
        for i in 0..PROFILE_STEPS {
            let _step = gpu_core::markers::range(c"ds41.decode");
            let token = model::hostmath::argmax_row(&logits) as u32;
            logits = step(c, &[token], &format!("profiled {i}"));
        }
    }
    model.serve_experts().unwrap_or_else(|e| fail(rank, e));
    drop(profile);
    // the same steps' device time per kernel on every rank, timed by the backend (slower steps: each launch is timed)
    let g = model.gpu();
    let timed = g.set_kernel_timing(true);
    g.reset_kernel_times();
    if let Some(c) = cache.as_mut() {
        for _ in 0..PROFILE_STEPS {
            let token = model::hostmath::argmax_row(&logits) as u32;
            logits = model.forward(c, &[token], None).unwrap_or_else(|e| fail(rank, e));
        }
    }
    model.serve_experts().unwrap_or_else(|e| fail(rank, e));
    if timed {
        print_kernel_times(g, &format!("rank {rank} kernels"), PROFILE_STEPS);
        g.set_kernel_timing(false);
    }
    json!({ "rank": rank })
}

#[brain_testutil::test]
#[ignore = "runs as a child process of the expert-parallel whole-model test"]
fn rank_process() {
    let args: Vec<String> = std::env::args().collect();
    let Some(separator) = args.iter().position(|arg| arg == "--") else { return };
    let after = &args[separator + 1..];
    let flag = |name: &str| after.iter().find_map(|arg| arg.strip_prefix(name).map(str::to_string));
    let (Some(rank), Some(case), Some(plan), Some(secret), Some(out)) = (flag("--rank=").and_then(|v| v.parse::<usize>().ok()), flag("--case="), flag("--plan="), flag("--secret="), flag("--out=")) else {
        return;
    };
    let ctx = JobContext::from_plan_file(Path::new(&plan), rank, Path::new(&secret)).unwrap_or_else(|e| fail(rank, e));
    let doc = rank_case(rank, &ctx, &case);
    std::fs::write(Path::new(&out), serde_json::to_string(&doc).unwrap()).unwrap();
}
