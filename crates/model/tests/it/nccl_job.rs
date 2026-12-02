// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements multi-node training runtimes whose gradient
// traffic stays on the accelerator interconnect for its clients. If your team
// needs expertise in cross-process device collectives and their failure
// semantics, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Device collectives across processes: one OS process per rank, one card per
//! process, the rendezvous id carried by the job's sealed channel.
//!
//! The ranks are this test binary re-executed (`--ignored --exact
//! nccl_job::rank_process`), as `distributed_job.rs` does for the host star.
//! Every rank writes what its card ended up holding; the parent compares it
//! with a reference it computes on the host. The tests need the CUDA backend
//! selected, as many selected cards as ranks, and NCCL; without them they
//! skip by name.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::time::{Duration, Instant};

use gpu_core::devgroup::RankGroup;
use gpu_core::{CollectiveDtype, DeviceBuffer, Gpu};
use model::collective::Collective;
use model::devcollective::rendezvous;
use model::{Axis, CollectivePath, Grid, JobContext, JobPlan, JobSecret};
use serde_json::{json, Value};

const CHILD: &str = "rank_process";
/// Elements per rank in the op checks; not a multiple of anything NCCL likes.
const N: usize = 1001;
/// Gradient tensor sizes for the bucketed reduction under a 1 MiB cap: small ones packed into buckets
/// (more than one), and one at the cap (262,144 fp32) reduced in place.
const GRADS: [usize; 7] = [1001, 200_000, 262_144, 7, 100_000, 3, 70_000];
/// bf16 gradient sizes, odd ones among them, so packed members must be aligned to whole words; one at the
/// 1 MiB cap (524,288 bf16) stays in place.
const GRADS_BF16: [usize; 5] = [3, 1001, 524_288, 5, 70_001];

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("brain-nccl-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn free_address() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().to_string()
}

/// Whether this process can run `world` ranks on cards: the CUDA backend, that
/// many selected cards, and NCCL with the per-process communicator. Skips by
/// name when not.
fn cards_for(world: usize) -> bool {
    if brain_testutil::gpu_unavailable(gpu_core::testgpu::missing_gpu()) {
        return false;
    }
    if gpu_core::backend_name() != "cuda" {
        brain_testutil::skip_unavailable(&format!("needs the CUDA backend selected (BRAIN_BACKEND=cuda), not '{}'", gpu_core::backend_name()));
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

struct Job {
    dir: PathBuf,
    plan: PathBuf,
    secret: PathBuf,
}

impl Job {
    fn new(name: &str, world: usize, op_timeout_ms: u64) -> Job {
        let dir = scratch(name);
        let mut plan = JobPlan::new(name, world, free_address());
        plan.handshake_timeout_ms = 60_000;
        plan.op_timeout_ms = op_timeout_ms;
        plan.collectives = CollectivePath::Device;
        // A 1 MiB bucket cap, so the gradient check below has packed buckets and a tensor reduced in place.
        plan.bucket_mib = 1;
        if world.is_multiple_of(2) {
            plan.tp = 2;
            plan.dp = world / 2;
        }
        let path = dir.join("plan.json");
        plan.write(&path).unwrap();
        let secret = dir.join("job.secret");
        JobSecret::random().write(&secret).unwrap();
        Job { dir, plan: path, secret }
    }

    fn spawn(&self, rank: usize, case: &str, secret: &Path) -> Child {
        let log = std::fs::File::create(self.dir.join(format!("rank-{rank}-{case}.log"))).unwrap();
        brain_testutil::child_test(module_path!(), CHILD)
            .arg("--")
            .arg(format!("--rank={rank}"))
            .arg(format!("--case={case}"))
            .arg(format!("--plan={}", self.plan.display()))
            .arg(format!("--secret={}", secret.display()))
            .arg(format!("--out={}", self.dir.join(format!("rank-{rank}.json")).display()))
            .stdin(Stdio::null())
            .stdout(Stdio::from(log.try_clone().unwrap()))
            .stderr(Stdio::from(log))
            .spawn()
            .unwrap()
    }

    fn wait(&self, rank: usize, case: &str, mut child: Child, limit: Duration) -> i32 {
        let deadline = Instant::now() + limit;
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                return status.code().unwrap_or(-1);
            }
            if Instant::now() >= deadline {
                child.kill().ok();
                child.wait().ok();
                panic!("rank {rank} did not finish in {limit:?}; log:\n{}", self.log(rank, case));
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn log(&self, rank: usize, case: &str) -> String {
        std::fs::read_to_string(self.dir.join(format!("rank-{rank}-{case}.log"))).unwrap_or_default()
    }

    fn result(&self, rank: usize) -> Value {
        serde_json::from_str(&std::fs::read_to_string(self.dir.join(format!("rank-{rank}.json"))).unwrap()).unwrap()
    }

    /// Run every rank of `case` and return each rank's result document.
    fn run(&self, world: usize, case: &str) -> Vec<Value> {
        self.run_within(world, case, Duration::from_secs(180))
    }

    /// [`Job::run`], each rank given `limit`.
    fn run_within(&self, world: usize, case: &str, limit: Duration) -> Vec<Value> {
        let children: Vec<Child> = (0..world).map(|r| self.spawn(r, case, &self.secret)).collect();
        for (rank, child) in children.into_iter().enumerate() {
            let code = self.wait(rank, case, child, limit);
            assert_eq!(code, 0, "rank {rank} failed; log:\n{}", self.log(rank, case));
        }
        (0..world).map(|r| self.result(r)).collect()
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

/// Rank `rank`'s exact-sum input: small multiples of a quarter, so every
/// summation order gives the same fp32 (and bf16) value.
fn exact_input(rank: usize, n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 7 + rank * 13) % 17) as f32 * 0.25 - 2.0).collect()
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

fn sum_of(ranks: impl IntoIterator<Item = usize>, n: usize) -> Vec<f32> {
    let mut sum = vec![0f32; n];
    for r in ranks {
        for (s, x) in sum.iter_mut().zip(exact_input(r, n)) {
            *s += x;
        }
    }
    sum
}

fn check_ops(world: usize) {
    if !cards_for(world) {
        return;
    }
    let job = Job::new(&format!("ops{world}"), world, 30_000);
    let results = job.run(world, "ops");
    let grid = Grid::new(2, 1, world / 2);
    let total = sum_of(0..world, N);
    for (rank, got) in results.iter().enumerate() {
        assert_eq!(got["provider"], json!("nccl"), "rank {rank}");
        let grads: Vec<f32> = GRADS.iter().flat_map(|&n| sum_of(0..world, n)).map(|x| x * 0.5).collect();
        assert_eq!(floats(&got["grad"]), grads, "rank {rank}: bucketed device gradient reduction (scale 0.5)");
        let w = world as f32;
        assert_eq!(floats(&got["scalar_sum"]), vec![w * (w + 1.0) / 2.0, 2.0 * w], "rank {rank}: a scalar sum on the device group");
        assert_eq!(floats(&got["scalar_cast"]), vec![7.0, 8.0, 9.0], "rank {rank}: a broadcast on the device group");
        let halves: Vec<f32> = GRADS_BF16.iter().flat_map(|&n| sum_of(0..world, n)).collect();
        assert_eq!(floats(&got["grad_bf16"]), halves, "rank {rank}: bucketed bf16 gradient reduction");
        assert_eq!(floats(&got["all_reduce"]), total, "rank {rank}: all_reduce f32");
        assert_eq!(floats(&got["all_reduce_bf16"]), total, "rank {rank}: all_reduce bf16");
        let gathered: Vec<f32> = (0..world).flat_map(|r| exact_input(r, N)).collect();
        assert_eq!(floats(&got["all_gather"]), gathered, "rank {rank}: all_gather");
        let scattered = sum_of(0..world, N * world)[rank * N..(rank + 1) * N].to_vec();
        assert_eq!(floats(&got["reduce_scatter"]), scattered, "rank {rank}: reduce_scatter");
        assert_eq!(floats(&got["broadcast"]), exact_input(world - 1, N), "rank {rank}: broadcast from the last rank");
        for (axis, key, group) in [(Axis::Tp, "tp", grid.tp_group(rank)), (Axis::Dp, "dp", grid.dp_group(rank))] {
            let sub = &got[key];
            assert_eq!(sub["world"], json!(group.len()), "rank {rank}: {axis:?} group size");
            assert_eq!(sub["rank"], json!(grid.split_key(rank, axis).1), "rank {rank}: {axis:?} rank");
            assert_eq!(floats(&sub["sum"]), sum_of(group, N), "rank {rank}: {axis:?} group all_reduce");
        }
    }
    // Inexact sums: every rank holds the same bytes, and a repeat gives them again.
    let reference = &results[0]["inexact"];
    for (rank, got) in results.iter().enumerate() {
        assert_eq!(&got["inexact"], reference, "rank {rank} received different bytes than rank 0");
        assert_eq!(got["inexact"], got["inexact_again"], "rank {rank}: a repeated reduction gave other bytes");
    }
}

#[brain_testutil::test]
fn two_ranks_reduce_gather_scatter_broadcast_and_split_on_their_cards() {
    check_ops(2);
}

#[brain_testutil::test]
fn four_ranks_reduce_gather_scatter_broadcast_and_split_on_their_cards() {
    check_ops(4);
}

/// A rank that leaves after the group formed must surface on the survivor as
/// an error within the plan's op timeout, never as a hang.
#[brain_testutil::test]
fn a_rank_that_dies_is_an_error_within_the_op_timeout() {
    if !cards_for(2) {
        return;
    }
    let job = Job::new("dies", 2, 5_000);
    let survivor = job.spawn(0, "survive", &job.secret);
    let quitter = job.spawn(1, "quit", &job.secret);
    assert_eq!(job.wait(1, "quit", quitter, Duration::from_secs(120)), 0, "{}", job.log(1, "quit"));
    assert_eq!(job.wait(0, "survive", survivor, Duration::from_secs(120)), 0, "{}", job.log(0, "survive"));
    let got = job.result(0);
    assert!(got["error"].as_str().is_some_and(|e| !e.is_empty()), "the survivor saw no error: {got}");
    let waited = got["waited_ms"].as_f64().unwrap();
    eprintln!("the survivor's error after {waited:.0} ms: {}", got["error"]);
    assert!(waited < 5_000.0 + 10_000.0, "the survivor waited {waited} ms, not the plan's bound");
}

/// A survivor whose host thread waits on the card itself (a read of a collective's result, not a wait on the group)
/// behind a collective its lost peer never completes must also get an error within the op timeout: the deadline
/// bounds every operation the group enqueued, whatever the rank's thread is blocked in.
#[brain_testutil::test]
fn a_rank_blocked_on_the_card_behind_a_lost_peer_is_an_error_within_the_op_timeout() {
    if !cards_for(2) {
        return;
    }
    let job = Job::new("dies-read", 2, 5_000);
    let survivor = job.spawn(0, "survive-read", &job.secret);
    let quitter = job.spawn(1, "quit", &job.secret);
    assert_eq!(job.wait(1, "quit", quitter, Duration::from_secs(120)), 0, "{}", job.log(1, "quit"));
    assert_eq!(job.wait(0, "survive-read", survivor, Duration::from_secs(120)), 0, "{}", job.log(0, "survive-read"));
    let got = job.result(0);
    assert!(got["error"].as_str().is_some_and(|e| !e.is_empty()), "the survivor saw no error: {got}");
    let waited = got["waited_ms"].as_f64().unwrap();
    eprintln!("the survivor's error after {waited:.0} ms: {}", got["error"]);
    assert!(waited < 5_000.0 + 10_000.0, "the survivor waited {waited} ms, not the plan's bound");
}

/// A process with the plan and the address but without the job secret never
/// receives the rendezvous id: it is refused at the sealed handshake, and the
/// real ranks form the device group and reduce as if it had not been there.
#[brain_testutil::test]
fn a_rank_without_the_secret_cannot_join_the_device_group() {
    if !cards_for(2) {
        return;
    }
    let job = Job::new("intruder", 2, 30_000);
    let wrong = job.dir.join("wrong.secret");
    JobSecret::random().write(&wrong).unwrap();
    let rank0 = job.spawn(0, "ops", &job.secret);
    let intruder = job.spawn(1, "intrude", &wrong);
    assert_ne!(job.wait(1, "intrude", intruder, Duration::from_secs(120)), 0, "a rank without the secret joined: {}", job.log(1, "intrude"));
    let rank1 = job.spawn(1, "ops", &job.secret);
    assert_eq!(job.wait(1, "ops", rank1, Duration::from_secs(180)), 0, "{}", job.log(1, "ops"));
    assert_eq!(job.wait(0, "ops", rank0, Duration::from_secs(180)), 0, "{}", job.log(0, "ops"));
    assert_eq!(floats(&job.result(0)["all_reduce"]), sum_of(0..2, N));
}

/// Gradient payloads the measurement reduces, as `(name, fp32 elements)`: the
/// Qwen3-0.6B LoRA (rank 4) step the ledger measured over the host star, a
/// 27B hybrid-attention LoRA (rank 16 on every linear of a 64-layer,
/// d_model 5120 model), and a full Qwen3-0.6B gradient.
const PAYLOADS: [(&str, usize); 3] = [("qwen3-0.6b-lora4", 2_523_136), ("27b-lora16", 108_863_488), ("qwen3-0.6b-full", 596_049_920)];

/// Time one data-parallel gradient reduction per payload, on the device (the
/// job's device path) and through the host star (read the gradient back,
/// all-reduce the fp32 payload over the sealed transport, write it back), and
/// print one line per payload. A measurement, not a check: run by hand on a
/// node with the cards, e.g. `it nccl_job::measure --ignored --nocapture`.
fn measure(world: usize) {
    if !cards_for(world) {
        return;
    }
    let job = Job::new(&format!("measure{world}"), world, 600_000);
    let results = job.run(world, "measure");
    for (name, elems) in PAYLOADS {
        let row: Vec<Value> = results.iter().map(|r| r[name].clone()).collect();
        println!("{}", json!({ "world": world, "payload": name, "bytes": elems * 4, "ranks": row }));
    }
}

#[brain_testutil::test]
#[ignore = "measurement: run by hand on a node with two cards"]
fn measure_two_ranks() {
    measure(2);
}

#[brain_testutil::test]
#[ignore = "measurement: run by hand on a node with four cards"]
fn measure_four_ranks() {
    measure(4);
}

/// The rank's side of [`measure`]: median milliseconds per reduction on each path.
fn measure_rank(rank: usize, ctx: &JobContext, gpu: &Gpu) -> Value {
    let device = ctx.job_collective().unwrap_or_else(|e| fail(rank, e));
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let mut doc = json!({});
    for (name, elems) in PAYLOADS {
        let buf = gpu.storage(elems as u64);
        gpu.write_f32(&buf, &data::rng::Lcg::new(rank as u64).vec(elems));
        let bufs = [(&buf, elems as u64)];
        let mut on_device = Vec::new();
        for i in 0..6 {
            gpu.flush();
            let started = Instant::now();
            assert!(pollster::block_on(device.all_reduce_device(rank, gpu, &bufs, CollectiveDtype::F32, 1.0 / ctx.plan().world_size as f32)).unwrap_or_else(|e| fail(rank, e)));
            if i > 0 {
                on_device.push(started.elapsed().as_secs_f64() * 1e3);
            }
        }
        let mut through_host = Vec::new();
        for i in 0..if elems > 100_000_000 { 3 } else { 6 } {
            gpu.flush();
            let started = Instant::now();
            // In pieces no larger than a large model's largest tensor, as the trainer's per-tensor host path
            // sends them (one message also has a wire limit).
            let local = gpu.read(&buf, elems);
            let mut summed = Vec::with_capacity(elems);
            for piece in local.chunks(1 << 27) {
                let reduced = pollster::block_on(device.all_reduce(rank, model::collective::Payload::f32(piece.to_vec()))).unwrap_or_else(|e| fail(rank, e));
                summed.extend(reduced.data);
            }
            gpu.write_f32(&buf, &summed);
            gpu.flush();
            if i > 0 || elems > 100_000_000 {
                through_host.push(started.elapsed().as_secs_f64() * 1e3);
            }
        }
        doc[name] = json!({ "device_ms": median(on_device), "host_star_ms": median(through_host) });
    }
    doc
}

/// Expert parallelism over the device group (`model::moe::ep`): every rank runs `crate::moe_ep`'s cases, its own
/// tokens and expert shard, through the job's collective (NCCL all-to-all), and checks its output against the one-device
/// forward over every expert on its own card: fp32 bit for bit, bf16 bit for bit against the same operation over a
/// one-rank group and within `moe_ep::bf16_tolerance` of fp32.
fn check_moe_ep(world: usize) {
    if !cards_for(world) {
        return;
    }
    let job = Job::new(&format!("moe-ep{world}"), world, 60_000);
    let results = job.run(world, "moe_ep");
    for (name, case) in moe_ep_cases(world) {
        for payload in ["f32", "bf16"] {
            let stats: Vec<model::moe::ep::EpStats> = results
                .iter()
                .map(|r| {
                    let s = &r[name][payload];
                    let counts = |k: &str| s[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
                    model::moe::ep::EpStats { sent_rows: counts("sent"), received_rows: counts("received"), phases: None }
                })
                .collect();
            crate::moe_ep::check_conservation(&case, &stats);
            for (rank, got) in results.iter().enumerate() {
                let s = &got[name][payload];
                assert_eq!(s["exact"], json!(true), "rank {rank}, {name}, {payload}: EP differs from its exact reference by up to {}", s["max_diff_exact"]);
                assert!(s["max_diff_f32"].as_f64().unwrap() <= s["tolerance"].as_f64().unwrap(), "rank {rank}, {name}, {payload}: {s}");
            }
        }
    }
}

/// The expert-parallel cases the device group runs: `crate::moe_ep`'s ragged one, and one with several GEMM tiles per
/// expert (hundreds of rows each).
fn moe_ep_cases(world: usize) -> [(&'static str, crate::moe_ep::Case); 2] {
    let ragged = crate::moe_ep::Case::ragged(world, 0x6ecc1 + world as u64);
    let rows = if world == 2 { vec![700, 513] } else { vec![700, 513, 0, 640] };
    let tiles = crate::moe_ep::Case { seed: 0x711e5 + world as u64, d: 256, ff: 128, experts: 16, top_k: 4, rows, idle: vec![5] };
    [("ragged", ragged), ("tiles", tiles)]
}

#[brain_testutil::test]
fn two_ranks_expert_parallel_moe_equals_one_device_on_their_cards() {
    check_moe_ep(2);
}

#[brain_testutil::test]
fn four_ranks_expert_parallel_moe_equals_one_device_on_their_cards() {
    check_moe_ep(4);
}

/// The rank's side of [`check_moe_ep`].
fn moe_ep_rank(rank: usize, ctx: &JobContext, gpu: &Gpu) -> Value {
    use crate::moe_ep::{bf16_tolerance, expert_parallel, ids, max_diff, one_device, same_bits};
    use model::moe::ep::EpPayload;
    let job = ctx.job_collective().unwrap_or_else(|e| fail(rank, e));
    let ids = ids(gpu);
    let mut doc = json!({});
    for (name, case) in moe_ep_cases(ctx.plan().world_size) {
        let reference = one_device(gpu, &ids, &case, rank);
        let one_rank = model::HostCollective::new(1);
        for (key, payload) in [("f32", EpPayload::F32), ("bf16", EpPayload::Bf16)] {
            let (got, stats) = expert_parallel(gpu, &ids, &case, &job, rank, rank, payload);
            let exact = match payload {
                EpPayload::F32 => reference.clone(),
                EpPayload::Bf16 => expert_parallel(gpu, &ids, &case, &one_rank, 0, rank, payload).0,
            };
            let tolerance = if payload == EpPayload::F32 { 0.0 } else { bf16_tolerance(&reference) };
            doc[name][key] = json!({
                "exact": same_bits(&got, &exact),
                "max_diff_exact": max_diff(&got, &exact),
                "max_diff_f32": max_diff(&got, &reference),
                "tolerance": tolerance,
                "sent": stats.sent_rows,
                "received": stats.received_rows,
            });
        }
    }
    pollster::block_on(job.settle_device(rank, gpu)).unwrap_or_else(|e| fail(rank, e));
    doc
}

/// The expert-parallel backward over the device group (`model::moe::ep::moe_ep_bwd`): every rank runs the forward
/// and backward of `crate::moe_ep`'s cases over the job's collective and checks its gradients on its own card against
/// one device holding every rank's tokens and every expert: fp32 bit for bit (its input and routing gradients, its
/// shard of the weight gradients); bf16 bit for bit against the same operation over a one-rank group (input and
/// routing gradients) and within `moe_ep::bf16_tolerance` of fp32 (all of them).
fn check_moe_ep_bwd(world: usize) {
    if !cards_for(world) {
        return;
    }
    let job = Job::new(&format!("moe-ep-bwd{world}"), world, 60_000);
    let results = job.run_within(world, "moe_ep_bwd", Duration::from_secs(600));
    for (name, case) in moe_ep_cases(world) {
        for payload in ["f32", "bf16"] {
            let stats: Vec<model::moe::ep::EpStats> = results
                .iter()
                .map(|r| {
                    let s = &r[name][payload];
                    let counts = |k: &str| s[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
                    model::moe::ep::EpStats { sent_rows: counts("sent"), received_rows: counts("received"), phases: None }
                })
                .collect();
            crate::moe_ep::check_conservation(&case, &stats);
            for (rank, got) in results.iter().enumerate() {
                let s = &got[name][payload];
                for what in ["d_x", "d_gate", "gate_up", "up", "down"] {
                    let c = &s[what];
                    if payload == "f32" || what.starts_with("d_") {
                        assert_eq!(c["exact"], json!(true), "rank {rank}, {name}, {payload}, {what}: EP differs from its exact reference by up to {}", c["max_diff_exact"]);
                    }
                    assert!(c["max_diff_f32"].as_f64().unwrap() <= c["tolerance"].as_f64().unwrap(), "rank {rank}, {name}, {payload}, {what}: {c}");
                }
            }
        }
    }
}

#[brain_testutil::test]
fn two_ranks_expert_parallel_moe_backward_equals_one_device_on_their_cards() {
    check_moe_ep_bwd(2);
}

#[brain_testutil::test]
fn four_ranks_expert_parallel_moe_backward_equals_one_device_on_their_cards() {
    check_moe_ep_bwd(4);
}

/// One gradient a rank compares: its name, the value, the fp32 one-device reference and, for a bf16 payload, its
/// exact reference (the same operation over a one-rank group).
type Compared<'a> = (&'a str, &'a Vec<f32>, &'a Vec<f32>, Option<&'a Vec<f32>>);

/// The rank's side of [`check_moe_ep_bwd`].
fn moe_ep_bwd_rank(rank: usize, ctx: &JobContext, gpu: &Gpu) -> Value {
    use crate::moe_ep::{bf16_tolerance, compare, expert_parallel_bwd, ids, one_device_bwd, shard_of};
    use model::moe::ep::EpPayload;
    let job = ctx.job_collective().unwrap_or_else(|e| fail(rank, e));
    let world = ctx.plan().world_size;
    let ids = ids(gpu);
    let mut doc = json!({});
    for (name, case) in moe_ep_cases(world) {
        let (reference, banks) = one_device_bwd(gpu, &ids, &case);
        let want = &reference[rank];
        let shards: Vec<Vec<f32>> = banks.iter().map(|b| shard_of(&case, b, world, rank)).collect();
        let one_rank = model::HostCollective::new(1);
        for (key, payload) in [("f32", EpPayload::F32), ("bf16", EpPayload::Bf16)] {
            let (got, stats) = expert_parallel_bwd(gpu, &ids, &case, &job, rank, rank, payload);
            let exact = match payload {
                EpPayload::F32 => None,
                EpPayload::Bf16 => Some(expert_parallel_bwd(gpu, &ids, &case, &one_rank, 0, rank, payload).0),
            };
            let mut entry = json!({ "sent": stats.sent_rows, "received": stats.received_rows });
            let pairs: [Compared; 5] = [
                ("d_x", &got.d_x, &want.d_x, exact.as_ref().map(|e| &e.d_x)),
                ("d_gate", &got.d_gate, &want.d_gate, exact.as_ref().map(|e| &e.d_gate)),
                ("gate_up", &got.banks[0], &shards[0], None),
                ("up", &got.banks[1], &shards[1], None),
                ("down", &got.banks[2], &shards[2], None),
            ];
            for (what, a, f32_ref, exact_ref) in pairs {
                let (same, max_diff_exact) = compare(a, exact_ref.unwrap_or(f32_ref));
                let tolerance = if payload == EpPayload::F32 { 0.0 } else { bf16_tolerance(f32_ref) };
                entry[what] = json!({ "exact": same, "max_diff_exact": max_diff_exact, "max_diff_f32": compare(a, f32_ref).1, "tolerance": tolerance });
            }
            doc[name][key] = entry;
        }
    }
    pollster::block_on(job.settle_device(rank, gpu)).unwrap_or_else(|e| fail(rank, e));
    doc
}

/// Time one DeepSeek-V4.1-like routed-expert layer (hidden 5120, expert width 2304, 384 experts, top-6, 4096 tokens per
/// rank, clamped SwiGLU, fp32 weights) expert-parallel over `world` cards against one card, and print one JSON line.
/// A measurement, not a check: run by hand on a node with the cards, e.g.
/// `it nccl_job::measure_moe_ep --ignored --nocapture` (release).
#[brain_testutil::test]
#[ignore = "measurement: run by hand on a node with four cards"]
fn measure_moe_ep() {
    let world = 4;
    if !cards_for(world) {
        return;
    }
    let job = Job::new("moe-ep-measure", world, 600_000);
    let results = job.run_within(world, "moe_ep_measure", Duration::from_secs(1800));
    println!("{}", json!({ "world": world, "ranks": results }));
}

const MEASURE_TOKENS: u32 = 4096;

fn measure_shape(rows: u32, experts: u32) -> model::moe::MoeShape {
    model::moe::MoeShape { rows, d_model: 5120, moe_ff: 2304, n_experts: experts, top_k: 6 }
}

/// A `words`-long buffer of small random values, uploaded in pieces (the banks are gigabytes).
fn random_buffer(gpu: &Gpu, words: u64, seed: u64) -> DeviceBuffer {
    let buf = gpu.storage(words);
    let piece = data::rng::Lcg::new(seed).vec_scaled(1 << 24, 0.02);
    let mut at = 0u64;
    while at < words {
        let n = (words - at).min(piece.len() as u64) as usize;
        gpu.write_f32_at(&buf, at, &piece[..n]);
        at += n as u64;
        gpu.flush();
    }
    buf
}

/// The rank's side of [`measure_moe_ep`]: median milliseconds of the expert-parallel layer (and of each of its phases),
/// and on rank 0 afterwards the one-card baseline.
fn moe_ep_measure_rank(rank: usize, ctx: &JobContext, gpu: &Gpu) -> Value {
    let mut doc = json!({ "rank": rank });
    for (key, arithmetic) in ARITHMETICS {
        doc[key] = moe_ep_measure_arithmetic(rank, ctx, gpu, arithmetic);
    }
    doc
}

/// The grouped GEMMs' arithmetics the measurements time, each under its own key: the WGSL references, and the
/// tensor-core slots (the candidate the device's tuned table chose per shape class).
const ARITHMETICS: [(&str, model::moe::GroupedGemm); 2] = [("reference", model::moe::GroupedGemm::Reference), ("tensor_core", model::moe::GroupedGemm::TensorCore)];

/// [`moe_ep_measure_rank`] for one arithmetic of the grouped GEMMs.
fn moe_ep_measure_arithmetic(rank: usize, ctx: &JobContext, gpu: &Gpu, arithmetic: model::moe::GroupedGemm) -> Value {
    use model::moe::ep::{moe_ep_fwd, EpOptions, EpPayload, ExpertGroup, LocalBanks};
    use model::moe::{expert_fwd_grouped_glu, router_fwd, GroupedExpertScratch};
    let world = ctx.plan().world_size;
    let job = ctx.job_collective().unwrap_or_else(|e| fail(rank, e));
    let ids = crate::moe_ep::ids_for(gpu, arithmetic);
    let spec = crate::moe_ep::Case::spec();
    let experts = 384;
    let el = experts / world as u32;
    let shape = measure_shape(MEASURE_TOKENS, experts);
    let (d, ff) = (shape.d_model as u64, shape.moe_ff as u64);
    let bank = el as u64 * ff * d;
    let (gw, uw, dw) = (random_buffer(gpu, bank, 1 + rank as u64), random_buffer(gpu, bank, 2 + rank as u64), random_buffer(gpu, bank, 3 + rank as u64));
    let route = |rows: u32, seed: u64| {
        let s = measure_shape(rows, experts);
        let x = random_buffer(gpu, rows as u64 * d, seed);
        let logits = gpu.storage_init("logits", &data::rng::Lcg::new(seed ^ 7).vec_scaled((rows * experts) as usize, 2.0));
        let gate = gpu.storage((rows * experts) as u64);
        gpu.submit(&[], &[router_fwd(gpu, &ids.moe, &s, &logits, &gate, true, 1.0)]);
        (x, gate)
    };
    let (x, gate) = route(MEASURE_TOKENS, 100 + rank as u64);
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let ms = |t: Duration| t.as_secs_f64() * 1e3;
    let mut doc = json!({});
    for (key, payload) in [("f32", EpPayload::F32), ("bf16", EpPayload::Bf16)] {
        let scratch = GroupedExpertScratch::new_for(gpu, &shape, &spec);
        let out = gpu.storage(MEASURE_TOKENS as u64 * d);
        let run = |timed: bool| {
            moe_ep_fwd(
                gpu,
                &ids.grouped,
                &ids.ep,
                (&spec, &ids.glu),
                ExpertGroup { collective: &job, rank },
                &shape,
                &x,
                &gate,
                LocalBanks::f32(&gw, Some(&uw), &dw),
                &scratch,
                EpOptions { payload, timed },
                &out,
            )
            .unwrap_or_else(|e| fail(rank, e))
        };
        run(false);
        let mut total = Vec::new();
        let mut stats = None;
        for _ in 0..5 {
            let started = Instant::now();
            stats = Some(run(false));
            let _ = gpu.read(&out, 1);
            total.push(ms(started.elapsed()));
        }
        let mut phases: Vec<model::moe::ep::EpPhases> = Vec::new();
        for _ in 0..3 {
            phases.push(run(true).phases.unwrap());
        }
        let phase = |f: fn(&model::moe::ep::EpPhases) -> Duration| median(phases.iter().map(|p| ms(f(p))).collect());
        let stats = stats.unwrap();
        doc[key] = json!({
            "layer_ms": median(total),
            "route_ms": phase(|p| p.route),
            "counts_ms": phase(|p| p.counts),
            "dispatch_ms": phase(|p| p.dispatch),
            "experts_ms": phase(|p| p.experts),
            "combine_ms": phase(|p| p.combine),
            "sent_rows": stats.sent_rows,
            "received_rows": stats.received_rows,
        });
    }
    pollster::block_on(job.settle_device(rank, gpu)).unwrap_or_else(|e| fail(rank, e));
    if rank == 0 {
        // One card, every expert, the same tokens. A single bank of all 384 experts is past the grouped GEMM's 32-bit
        // indexing (384 x 2304 x 5120 > 2^32 values, knowledge #640), so the card runs the four shards' banks one after
        // another, each over the (token, expert) pairs routed into it as rows of their own (top-1, weighted): the same
        // rows per expert and the same GEMM tile grid (experts + rows / 128 per projection, summed over the shards) as
        // one bank would have. The routing (once, not per shard) and the scatter of the pairs back to their tokens are
        // left out, which favours the card.
        for (key, rows) in [("one_card_4096_ms", MEASURE_TOKENS), ("one_card_global_batch_ms", MEASURE_TOKENS * world as u32)] {
            let x_host = data::rng::Lcg::new(900 + rows as u64).vec_scaled((rows as u64 * d) as usize, 1.0);
            let (_, gate) = route(rows, 900 + rows as u64);
            let full = gpu.read(&gate, (rows * experts) as usize);
            let shards: Vec<(model::moe::MoeShape, DeviceBuffer, DeviceBuffer)> = (0..world)
                .map(|q| {
                    let lo = q * el as usize;
                    let (mut xs, mut gs) = (Vec::new(), Vec::new());
                    for (t, row) in full.chunks(experts as usize).enumerate() {
                        for (j, &w) in row[lo..lo + el as usize].iter().enumerate() {
                            if w > 0.0 {
                                xs.extend_from_slice(&x_host[t * d as usize..(t + 1) * d as usize]);
                                let mut one = vec![0f32; el as usize];
                                one[j] = w;
                                gs.extend(one);
                            }
                        }
                    }
                    let pairs = (gs.len() / el as usize) as u32;
                    let shape = model::moe::MoeShape { rows: pairs, d_model: shape.d_model, moe_ff: shape.moe_ff, n_experts: el, top_k: 1 };
                    (shape, gpu.storage_init("pairs", &xs), gpu.storage_init("gate_q", &gs))
                })
                .collect();
            let widest = shards.iter().map(|(s, _, _)| s.rows).max().unwrap();
            let scratch = GroupedExpertScratch::new_for(gpu, &model::moe::MoeShape { rows: widest, ..shards[0].0 }, &spec);
            let out = gpu.storage(widest as u64 * d);
            let layer = || {
                for (s, xq, gq) in &shards {
                    let steps = expert_fwd_grouped_glu(gpu, &ids.grouped, (&spec, &ids.glu), s, xq, gq, &gw, Some(&uw), &dw, &scratch, &out);
                    gpu.submit(&[], &steps);
                }
                let _ = gpu.read(&out, 1);
            };
            layer();
            let mut times = Vec::new();
            for _ in 0..3 {
                let started = Instant::now();
                layer();
                times.push(ms(started.elapsed()));
            }
            doc[key] = json!(median(times));
        }
    }
    doc
}

/// Time the backward of [`measure_moe_ep`]'s layer expert-parallel over `world` cards against one card, and print one
/// JSON line: the input and routing gradients through frozen experts (the LoRA / QLoRA case) and, separately, with the
/// three banks' weight gradients. A measurement, not a check: run by hand on a node with the cards, e.g.
/// `it nccl_job::measure_moe_ep_bwd --ignored --nocapture` (release).
#[brain_testutil::test]
#[ignore = "measurement: run by hand on a node with four cards"]
fn measure_moe_ep_bwd() {
    let world = 4;
    if !cards_for(world) {
        return;
    }
    let job = Job::new("moe-ep-bwd-measure", world, 600_000);
    let results = job.run_within(world, "moe_ep_bwd_measure", Duration::from_secs(3600));
    println!("{}", json!({ "world": world, "ranks": results }));
}

/// The rank's side of [`measure_moe_ep_bwd`]: median milliseconds of the expert-parallel backward (and its phases), and
/// on rank 0 afterwards the one-card baseline built as [`moe_ep_measure_rank`]'s is.
fn moe_ep_bwd_measure_rank(rank: usize, ctx: &JobContext, gpu: &Gpu) -> Value {
    let mut doc = json!({ "rank": rank });
    for (key, arithmetic) in ARITHMETICS {
        doc[key] = moe_ep_bwd_measure_arithmetic(rank, ctx, gpu, arithmetic);
    }
    doc
}

/// [`moe_ep_bwd_measure_rank`] for one arithmetic of the grouped GEMMs.
fn moe_ep_bwd_measure_arithmetic(rank: usize, ctx: &JobContext, gpu: &Gpu, arithmetic: model::moe::GroupedGemm) -> Value {
    use model::moe::ep::{moe_ep_bwd, moe_ep_fwd_train, EpOptions, EpPayload, ExpertGroup, LocalBanks};
    use model::moe::{expert_bwd_grouped_glu, expert_fwd_grouped_glu, router_fwd, GroupedBankGrads, GroupedExpertBwdScratch, GroupedExpertScratch};
    let world = ctx.plan().world_size;
    let job = ctx.job_collective().unwrap_or_else(|e| fail(rank, e));
    let ids = crate::moe_ep::ids_for(gpu, arithmetic);
    let spec = crate::moe_ep::Case::spec();
    let experts = 384;
    let el = experts / world as u32;
    let shape = measure_shape(MEASURE_TOKENS, experts);
    let (d, ff) = (shape.d_model as u64, shape.moe_ff as u64);
    let bank = el as u64 * ff * d;
    let (gw, uw, dw) = (random_buffer(gpu, bank, 1 + rank as u64), random_buffer(gpu, bank, 2 + rank as u64), random_buffer(gpu, bank, 3 + rank as u64));
    let grads = [(); 3].map(|_| gpu.storage(bank));
    let trainable = GroupedBankGrads { gate_up: Some(&grads[0]), up: Some(&grads[1]), down: Some(&grads[2]) };
    let route = |rows: u32, seed: u64| {
        let s = measure_shape(rows, experts);
        let x = random_buffer(gpu, rows as u64 * d, seed);
        let logits = gpu.storage_init("logits", &data::rng::Lcg::new(seed ^ 7).vec_scaled((rows * experts) as usize, 2.0));
        let gate = gpu.storage((rows * experts) as u64);
        gpu.submit(&[], &[router_fwd(gpu, &ids.moe, &s, &logits, &gate, true, 1.0)]);
        (x, gate)
    };
    let (x, gate) = route(MEASURE_TOKENS, 100 + rank as u64);
    let d_out = random_buffer(gpu, MEASURE_TOKENS as u64 * d, 200 + rank as u64);
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let ms = |t: Duration| t.as_secs_f64() * 1e3;
    let mut doc = json!({});
    let banks = LocalBanks::f32(&gw, Some(&uw), &dw);
    let scratch = GroupedExpertScratch::new_for(gpu, &shape, &spec);
    let sb = GroupedExpertBwdScratch::new_for(gpu, &shape, &spec);
    let out = gpu.storage(MEASURE_TOKENS as u64 * d);
    let (d_x, d_gate) = (gpu.storage(MEASURE_TOKENS as u64 * d), gpu.storage((MEASURE_TOKENS * experts) as u64));
    let group = ExpertGroup { collective: &job, rank };
    for (key, payload) in [("f32", EpPayload::F32), ("bf16", EpPayload::Bf16)] {
        let options = EpOptions { payload, timed: false };
        let (_, saved) = moe_ep_fwd_train(gpu, &ids.grouped, &ids.ep, (&spec, &ids.glu), group, &shape, &x, &gate, banks, &scratch, options, &out).unwrap_or_else(|e| fail(rank, e));
        for (variant, grads) in [("frozen", GroupedBankGrads::default()), ("trainable", trainable)] {
            let run = |timed: bool| {
                let options = EpOptions { payload, timed };
                moe_ep_bwd(gpu, &ids.grouped, &ids.bwd, &ids.ep, (&spec, &ids.glu), group, &shape, &gate, &d_out, banks, &grads, &scratch, &saved, &sb, options, Some(&d_gate), &d_x, false)
                    .unwrap_or_else(|e| fail(rank, e))
            };
            run(false);
            let mut total = Vec::new();
            for _ in 0..3 {
                let started = Instant::now();
                run(false);
                let _ = gpu.read(&d_x, 1);
                total.push(ms(started.elapsed()));
            }
            let phases: Vec<model::moe::ep::EpPhases> = (0..3).map(|_| run(true).phases.unwrap()).collect();
            let phase = |f: fn(&model::moe::ep::EpPhases) -> Duration| median(phases.iter().map(|p| ms(f(p))).collect());
            doc[key][variant] = json!({
                "bwd_ms": median(total),
                "route_ms": phase(|p| p.route),
                "dispatch_ms": phase(|p| p.dispatch),
                "experts_ms": phase(|p| p.experts),
                "combine_ms": phase(|p| p.combine),
            });
        }
    }
    pollster::block_on(job.settle_device(rank, gpu)).unwrap_or_else(|e| fail(rank, e));
    if rank == 0 {
        // One card: the four shards' banks one after another over the pairs routed into each, as the forward's
        // baseline (one bank of 384 experts is past the 32-bit index, knowledge #640); each shard's forward runs once,
        // untimed, to leave its saved state, and the backward of every shard is timed. The routing and the token-side
        // combine backward and sum are left out, which favours the card.
        for (key, rows) in [("one_card_4096", MEASURE_TOKENS), ("one_card_global_batch", MEASURE_TOKENS * world as u32)] {
            let x_host = data::rng::Lcg::new(900 + rows as u64).vec_scaled((rows as u64 * d) as usize, 1.0);
            let (_, gate) = route(rows, 900 + rows as u64);
            let full = gpu.read(&gate, (rows * experts) as usize);
            let shards: Vec<_> = (0..world)
                .map(|q| {
                    let lo = q * el as usize;
                    let (mut xs, mut gs) = (Vec::new(), Vec::new());
                    for (t, row) in full.chunks(experts as usize).enumerate() {
                        for (j, &w) in row[lo..lo + el as usize].iter().enumerate() {
                            if w > 0.0 {
                                xs.extend_from_slice(&x_host[t * d as usize..(t + 1) * d as usize]);
                                let mut one = vec![0f32; el as usize];
                                one[j] = w;
                                gs.extend(one);
                            }
                        }
                    }
                    let pairs = (gs.len() / el as usize) as u32;
                    let s = model::moe::MoeShape { rows: pairs, d_model: shape.d_model, moe_ff: shape.moe_ff, n_experts: el, top_k: 1 };
                    let (xq, gq) = (gpu.storage_init("pairs", &xs), gpu.storage_init("gate_q", &gs));
                    let scratch = GroupedExpertScratch::new_for(gpu, &s, &spec);
                    let out = gpu.storage(pairs as u64 * d);
                    gpu.submit(&[], &expert_fwd_grouped_glu(gpu, &ids.grouped, (&spec, &ids.glu), &s, &xq, &gq, &gw, Some(&uw), &dw, &scratch, &out));
                    let dy = random_buffer(gpu, pairs as u64 * d, 300 + q as u64);
                    (s, gq, scratch, dy, out)
                })
                .collect();
            let widest = shards.iter().map(|(s, ..)| s.rows).max().unwrap();
            let sb = GroupedExpertBwdScratch::new_for(gpu, &model::moe::MoeShape { rows: widest, ..shards[0].0 }, &spec);
            let dx = gpu.storage(widest as u64 * d);
            let dg = gpu.storage(widest as u64 * el as u64);
            for (variant, grads) in [("frozen", GroupedBankGrads::default()), ("trainable", trainable)] {
                let layer = || {
                    for (s, gq, scratch, dy, _) in &shards {
                        let steps = expert_bwd_grouped_glu(gpu, &ids.bwd, (&spec, &ids.glu), s, gq, dy, (&gw, Some(&uw), &dw), &grads, scratch, &sb, Some(&dg), &dx, false);
                        gpu.submit(&[], &steps);
                    }
                    let _ = gpu.read(&dx, 1);
                };
                layer();
                let mut times = Vec::new();
                for _ in 0..3 {
                    let started = Instant::now();
                    layer();
                    times.push(ms(started.elapsed()));
                }
                doc[key][variant] = json!(median(times));
            }
        }
    }
    doc
}

/// [`measure_moe_ep`]'s layer with every rank's experts held as stored MXFP4 banks (`model::moe::stored`: E2M1 codes, an
/// E8M0 scale per 32, as DeepSeek V4.1 stores its routed experts), the forward and the backward through the frozen banks
/// (input and routing gradients), each on the stored-bank candidates the device's tuned table chose. Prints one JSON line;
/// a measurement, not a check: `it nccl_job::measure_moe_ep_stored --ignored --nocapture` (release).
#[brain_testutil::test]
#[ignore = "measurement: run by hand on a node with four cards"]
fn measure_moe_ep_stored() {
    let world = 4;
    if !cards_for(world) {
        return;
    }
    let job = Job::new("moe-ep-stored-measure", world, 600_000);
    let results = job.run_within(world, "moe_ep_stored_measure", Duration::from_secs(3600));
    println!("{}", json!({ "world": world, "ranks": results }));
}

/// A `words`-long buffer of random words, each passed through `f`, uploaded in pieces.
fn random_words(gpu: &Gpu, words: u64, seed: u64, f: impl Fn(u32) -> u32) -> DeviceBuffer {
    let buf = gpu.storage(words);
    let mut rng = data::rng::Lcg::new(seed);
    let piece: Vec<f32> = (0..1 << 22).map(|_| f32::from_bits(f(rng.next_u32()))).collect();
    let mut at = 0u64;
    while at < words {
        let n = (words - at).min(piece.len() as u64) as usize;
        gpu.write_f32_at(&buf, at, &piece[..n]);
        at += n as u64;
        gpu.flush();
    }
    buf
}

/// The rank's side of [`measure_moe_ep_stored`]: median milliseconds of the forward and the frozen backward, and their
/// phases, for both payloads.
fn moe_ep_stored_measure_rank(rank: usize, ctx: &JobContext, gpu: &Gpu) -> Value {
    use model::moe::ep::{moe_ep_bwd, moe_ep_fwd, moe_ep_fwd_train, EpOptions, EpPayload, ExpertGroup, LocalBanks};
    use model::moe::{router_fwd, GroupedBank, GroupedBankGrads, GroupedExpertBwdScratch, GroupedExpertScratch, StoredBank, StoredBankCtx, StoredExpertBank};
    let world = ctx.plan().world_size;
    let job = ctx.job_collective().unwrap_or_else(|e| fail(rank, e));
    let ids = crate::moe_ep::ids_for(gpu, model::moe::GroupedGemm::TensorCore);
    let spec = crate::moe_ep::Case::spec();
    let experts = 384;
    let el = experts / world as u32;
    let shape = measure_shape(MEASURE_TOKENS, experts);
    let (d, ff) = (shape.d_model as u64, shape.moe_ff as u64);
    let weights = el as u64 * ff * d;
    // Codes of every value; scale bytes 2^-8 .. 2^-4, the size of a trained model's experts.
    let codes = |seed: u64| random_words(gpu, weights / 8, seed, |w| w);
    let scales = |seed: u64| random_words(gpu, weights / 128, seed, |w| u32::from_le_bytes(w.to_le_bytes().map(|b| 119 + b % 5)));
    let stored: Vec<(DeviceBuffer, DeviceBuffer)> = (0..3).map(|i| (codes(10 + i + 10 * rank as u64), scales(20 + i + 10 * rank as u64))).collect();
    let bank_ctx = StoredBankCtx::new(gpu);
    let bank = |i: usize| GroupedBank::Stored(StoredExpertBank { w: &stored[i].0, s: &stored[i].1, format: StoredBank::Mxfp4, ctx: &bank_ctx });
    let banks = LocalBanks { gate_up: bank(0), up: Some(bank(1)), down: bank(2) };
    let x = random_buffer(gpu, MEASURE_TOKENS as u64 * d, 100 + rank as u64);
    let logits = gpu.storage_init("logits", &data::rng::Lcg::new((100 + rank as u64) ^ 7).vec_scaled((MEASURE_TOKENS * experts) as usize, 2.0));
    let gate = gpu.storage((MEASURE_TOKENS * experts) as u64);
    gpu.submit(&[], &[router_fwd(gpu, &ids.moe, &shape, &logits, &gate, true, 1.0)]);
    let d_out = random_buffer(gpu, MEASURE_TOKENS as u64 * d, 200 + rank as u64);
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let ms = |t: Duration| t.as_secs_f64() * 1e3;
    let scratch = GroupedExpertScratch::new_for(gpu, &shape, &spec);
    let sb = GroupedExpertBwdScratch::new_for(gpu, &shape, &spec);
    let out = gpu.storage(MEASURE_TOKENS as u64 * d);
    let (d_x, d_gate) = (gpu.storage(MEASURE_TOKENS as u64 * d), gpu.storage((MEASURE_TOKENS * experts) as u64));
    let group = ExpertGroup { collective: &job, rank };
    let mut doc = json!({ "rank": rank });
    for (key, payload) in [("f32", EpPayload::F32), ("bf16", EpPayload::Bf16)] {
        let fwd = |timed: bool| moe_ep_fwd(gpu, &ids.grouped, &ids.ep, (&spec, &ids.glu), group, &shape, &x, &gate, banks, &scratch, EpOptions { payload, timed }, &out).unwrap_or_else(|e| fail(rank, e));
        fwd(false);
        let mut total = Vec::new();
        let mut stats = None;
        for _ in 0..5 {
            let started = Instant::now();
            stats = Some(fwd(false));
            let _ = gpu.read(&out, 1);
            total.push(ms(started.elapsed()));
        }
        let phases: Vec<model::moe::ep::EpPhases> = (0..3).map(|_| fwd(true).phases.unwrap()).collect();
        let phase = |f: fn(&model::moe::ep::EpPhases) -> Duration| median(phases.iter().map(|p| ms(f(p))).collect());
        let stats = stats.unwrap();
        doc[key]["forward"] = json!({
            "layer_ms": median(total),
            "route_ms": phase(|p| p.route),
            "dispatch_ms": phase(|p| p.dispatch),
            "experts_ms": phase(|p| p.experts),
            "combine_ms": phase(|p| p.combine),
            "received_rows": stats.received_rows,
        });
        let (_, saved) = moe_ep_fwd_train(gpu, &ids.grouped, &ids.ep, (&spec, &ids.glu), group, &shape, &x, &gate, banks, &scratch, EpOptions { payload, timed: false }, &out).unwrap_or_else(|e| fail(rank, e));
        let bwd = |timed: bool| {
            moe_ep_bwd(gpu, &ids.grouped, &ids.bwd, &ids.ep, (&spec, &ids.glu), group, &shape, &gate, &d_out, banks, &GroupedBankGrads::default(), &scratch, &saved, &sb, EpOptions { payload, timed }, Some(&d_gate), &d_x, false)
                .unwrap_or_else(|e| fail(rank, e))
        };
        bwd(false);
        let mut total = Vec::new();
        for _ in 0..3 {
            let started = Instant::now();
            bwd(false);
            let _ = gpu.read(&d_x, 1);
            total.push(ms(started.elapsed()));
        }
        let phases: Vec<model::moe::ep::EpPhases> = (0..3).map(|_| bwd(true).phases.unwrap()).collect();
        let phase = |f: fn(&model::moe::ep::EpPhases) -> Duration| median(phases.iter().map(|p| ms(f(p))).collect());
        doc[key]["frozen_backward"] = json!({
            "bwd_ms": median(total),
            "route_ms": phase(|p| p.route),
            "dispatch_ms": phase(|p| p.dispatch),
            "experts_ms": phase(|p| p.experts),
            "combine_ms": phase(|p| p.combine),
        });
    }
    pollster::block_on(job.settle_device(rank, gpu)).unwrap_or_else(|e| fail(rank, e));
    doc
}

// ---- the rank process ----------------------------------------------------------------------------------------

fn bf16_words(values: &[f32]) -> Vec<u32> {
    values.chunks(2).map(|p| (p[0].to_bits() >> 16) | (p.get(1).map_or(0, |x| x.to_bits() >> 16) << 16)).collect()
}

fn from_bf16_words(words: &[f32], n: usize) -> Vec<f32> {
    words.iter().flat_map(|w| [w.to_bits() << 16, w.to_bits() & 0xffff_0000]).take(n).map(f32::from_bits).collect()
}

fn fail(rank: usize, what: impl std::fmt::Display) -> ! {
    eprintln!("rank {rank}: {what}");
    std::process::exit(3)
}

/// The rank's checks of every op, written as one JSON document.
fn ops(rank: usize, ctx: &JobContext, gpu: &Gpu) -> Value {
    let world = ctx.plan().world_size;
    let job = ctx.job_collective().unwrap_or_else(|e| fail(rank, e));
    let host: &dyn Collective = &job;
    let up = |data: &[f32]| {
        let buf = gpu.storage(data.len() as u64);
        gpu.write_f32(&buf, data);
        buf
    };

    // The trainer's path: the job's collective reduces device gradients itself.
    // The trainer's shape: many tensors, small ones packed into buckets, one at the cap reduced in place.
    let grads: Vec<DeviceBuffer> = GRADS.iter().map(|&n| up(&exact_input(rank, n))).collect();
    let bufs: Vec<(&DeviceBuffer, u64)> = grads.iter().zip(GRADS).map(|(b, n)| (b, n as u64)).collect();
    let on_device = pollster::block_on(host.all_reduce_device(rank, gpu, &bufs, CollectiveDtype::F32, 0.5)).unwrap_or_else(|e| fail(rank, e));
    assert!(on_device, "the plan requires the device path");
    // bf16 gradients of odd lengths: packed members start on whole words.
    let halves: Vec<DeviceBuffer> = GRADS_BF16
        .iter()
        .map(|&n| {
            let buf = gpu.storage(n.div_ceil(2) as u64);
            gpu.write(&buf, &bf16_words(&exact_input(rank, n)));
            buf
        })
        .collect();
    let half_bufs: Vec<(&DeviceBuffer, u64)> = halves.iter().zip(GRADS_BF16).map(|(b, n)| (b, n as u64)).collect();
    assert!(pollster::block_on(host.all_reduce_device(rank, gpu, &half_bufs, CollectiveDtype::Bf16, 1.0)).unwrap_or_else(|e| fail(rank, e)));
    // A step's scalars ride the device group once it is formed: a sum, and a broadcast to ranks that pass nothing.
    let scalar_sum = pollster::block_on(host.all_reduce(rank, model::collective::Payload::f32(vec![rank as f32 + 1.0, 2.0]))).unwrap_or_else(|e| fail(rank, e)).data;
    let offer = if rank == world - 1 { vec![7.0, 8.0, 9.0] } else { Vec::new() };
    let scalar_cast = pollster::block_on(host.broadcast(rank, model::collective::Payload::f32(offer), world - 1)).unwrap_or_else(|e| fail(rank, e)).data;
    let provider = job.device_provider();

    let group = rendezvous(host, rank, RankGroup::supported(gpu), || RankGroup::id(gpu), |id| RankGroup::join(gpu, id, world, rank, Duration::from_secs(60)))
        .unwrap_or_else(|e| fail(rank, e))
        .unwrap_or_else(|e| fail(rank, e));
    let timeout = Duration::from_secs(30);
    let done = |r: Result<(), String>| r.and_then(|()| group.wait(timeout)).unwrap_or_else(|e| fail(rank, e));

    let reduced = up(&exact_input(rank, N));
    done(group.all_reduce_sum(&[(&reduced, N as u64)], CollectiveDtype::F32, 1.0));

    let half = gpu.storage(N.div_ceil(2) as u64);
    gpu.write(&half, &bf16_words(&exact_input(rank, N)));
    done(group.all_reduce_sum(&[(&half, N as u64)], CollectiveDtype::Bf16, 1.0));

    let gathered = gpu.storage((N * world) as u64);
    done(group.all_gather(&up(&exact_input(rank, N)), &gathered, N as u64, CollectiveDtype::F32));

    let scattered = gpu.storage(N as u64);
    done(group.reduce_scatter(&up(&exact_input(rank, N * world)), &scattered, N as u64, CollectiveDtype::F32, 1.0));

    let cast = up(&exact_input(rank, N));
    done(group.broadcast(&cast, N as u64, CollectiveDtype::F32, world - 1));

    let mut doc = json!({
        "provider": provider,
        "grad": grads.iter().zip(GRADS).flat_map(|(b, n)| gpu.read(b, n)).collect::<Vec<f32>>(),
        "scalar_sum": scalar_sum,
        "scalar_cast": scalar_cast,
        "grad_bf16": halves.iter().zip(GRADS_BF16).flat_map(|(b, n)| from_bf16_words(&gpu.read(b, n.div_ceil(2)), n)).collect::<Vec<f32>>(),
        "all_reduce": gpu.read(&reduced, N),
        "all_reduce_bf16": from_bf16_words(&gpu.read(&half, N.div_ceil(2)), N),
        "all_gather": gpu.read(&gathered, N * world),
        "reduce_scatter": gpu.read(&scattered, N),
        "broadcast": gpu.read(&cast, N),
    });

    let grid = ctx.plan().grid();
    for (axis, key) in [(Axis::Tp, "tp"), (Axis::Dp, "dp")] {
        let (color, k) = grid.split_key(rank, axis);
        let sub = group.split(Some(color), k, timeout).unwrap_or_else(|e| fail(rank, e)).unwrap_or_else(|| fail(rank, "a colored rank got no group"));
        let buf = up(&exact_input(rank, N));
        sub.all_reduce_sum(&[(&buf, N as u64)], CollectiveDtype::F32, 1.0).and_then(|()| sub.wait(timeout)).unwrap_or_else(|e| fail(rank, e));
        doc[key] = json!({ "world": sub.world(), "rank": sub.rank(), "sum": gpu.read(&buf, N) });
    }

    // Inexact sums, twice: the bytes every rank holds, as bit patterns.
    let noise = data::rng::Lcg::new(0x5eed + rank as u64).vec(1 << 20);
    let mut again = Vec::new();
    for _ in 0..2 {
        let buf = up(&noise);
        done(group.all_reduce_sum(&[(&buf, noise.len() as u64)], CollectiveDtype::F32, 1.0));
        let bits: Vec<u32> = gpu.read(&buf, noise.len()).into_iter().map(f32::to_bits).collect();
        again.push(format!("{:016x}", bits.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))));
    }
    doc["inexact"] = json!(again[0]);
    doc["inexact_again"] = json!(again[1]);
    doc
}

#[brain_testutil::test]
#[ignore = "runs as a child process of the NCCL job tests"]
fn rank_process() {
    let args: Vec<String> = std::env::args().collect();
    let Some(separator) = args.iter().position(|arg| arg == "--") else { return };
    let after = &args[separator + 1..];
    let flag = |name: &str| after.iter().find_map(|arg| arg.strip_prefix(name).map(str::to_string));
    let (Some(rank), Some(case), Some(plan), Some(secret), Some(out)) = (flag("--rank=").and_then(|v| v.parse::<usize>().ok()), flag("--case="), flag("--plan="), flag("--secret="), flag("--out=")) else {
        return;
    };
    let ctx = JobContext::from_plan_file(Path::new(&plan), rank, Path::new(&secret)).unwrap_or_else(|e| fail(rank, e));
    // Rank r runs on the r-th selected card (`BRAIN_DEVICE` / `--device`), not on gpu r.
    // The expert-parallel cases also register the stored-bank products' portable path (`model::moe::stored::kernels`).
    let kernels: Vec<(&str, &str)> = if case.starts_with("moe_ep") { crate::moe_ep::PIPES.iter().copied().chain(model::moe::stored::kernels()).collect() } else { Vec::new() };
    let gpu = Gpu::new_on(gpu_core::testgpu::cards()[rank], &kernels);
    let doc = match case.as_str() {
        "ops" | "intrude" => ops(rank, &ctx, &gpu),
        "measure" => measure_rank(rank, &ctx, &gpu),
        "moe_ep" => moe_ep_rank(rank, &ctx, &gpu),
        "moe_ep_measure" => moe_ep_measure_rank(rank, &ctx, &gpu),
        "moe_ep_bwd" => moe_ep_bwd_rank(rank, &ctx, &gpu),
        "moe_ep_bwd_measure" => moe_ep_bwd_measure_rank(rank, &ctx, &gpu),
        "moe_ep_stored_measure" => moe_ep_stored_measure_rank(rank, &ctx, &gpu),
        "quit" | "survive" | "survive-read" => {
            let job = ctx.job_collective().unwrap_or_else(|e| fail(rank, e));
            let buf = gpu.storage(N as u64);
            gpu.write_f32(&buf, &exact_input(rank, N));
            let bufs = [(&buf, N as u64)];
            // The first reduction forms the device group on both ranks.
            pollster::block_on(job.all_reduce_device(rank, &gpu, &bufs, CollectiveDtype::F32, 1.0)).unwrap_or_else(|e| fail(rank, e));
            if case == "quit" {
                // Leave the way a killed rank would: no further contribution.
                std::process::exit(0);
            }
            let started = Instant::now();
            if case == "survive-read" {
                // Enqueued, not waited for: the read of its result is what blocks, on the card.
                let gathered = gpu.storage((N * 2) as u64);
                let enqueued = pollster::block_on(job.all_gather_device(rank, &gpu, &buf, &gathered, N as u64, CollectiveDtype::F32));
                if let Err(e) = enqueued {
                    return std::fs::write(Path::new(&out), json!({ "error": e.to_string(), "waited_ms": started.elapsed().as_secs_f64() * 1e3 }).to_string()).unwrap();
                }
                let _ = gpu.read(&gathered, N * 2);
                // The group's next operation reports what became of the lost one.
                let outcome = pollster::block_on(job.settle_device(rank, &gpu));
                json!({ "error": outcome.err().map(|e| e.to_string()), "waited_ms": started.elapsed().as_secs_f64() * 1e3 })
            } else {
                let outcome = pollster::block_on(job.all_reduce_device(rank, &gpu, &bufs, CollectiveDtype::F32, 1.0));
                json!({ "error": outcome.err().map(|e| e.to_string()), "waited_ms": started.elapsed().as_secs_f64() * 1e3 })
            }
        }
        other => fail(rank, format!("unknown case {other}")),
    };
    std::fs::write(Path::new(&out), serde_json::to_string(&doc).unwrap()).unwrap();
}
