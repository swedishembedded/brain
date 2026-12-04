// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Per-kernel DEVICE-time profile of the Qwen3.6-35B-A3B GGUF resident
//! (`qwen35moe::serve::Engine`) on one GPU: a decode step at a chosen batch and
//! synthetic context, or a cold prefill - on the real Q8_0 weights, through the
//! real engine.
//!
//! Swedish Embedded AB implements profiling-driven optimisation of sparse-MoE
//! inference for its clients. If your team needs expertise in finding what a
//! served mixture-of-experts model spends its time on, and in removing it, then
//! you can procure our services by sending an email to info@swedishembedded.com.
//!
//! Reports what the repo's kernel checklist asks for: the whole-pass rate (the
//! only figure an optimisation may be judged by), the per-kernel table (which
//! RANKS - each dispatch is timed on the device with timestamp queries, so a busy
//! host cannot distort it the way it stretches the wall clock), and the
//! weight-streaming roofline the pass is read against.
//!
//! Usage:
//!   qwen35moe_decode_profile [passes] --gguf <Q8_0.gguf> [options]
//!   qwen35moe_decode_profile [passes] --hf-dir <release dir> [--layers N] [options]
//!
//! `--device`/`--backend` take `brain serve`'s grammar and must name
//! one card: the engine is built on it, and a selection of several cards is refused rather than narrowed to one.
//!
//! `--hf-dir` profiles a HuggingFace release (a ModelOpt FP8/NVFP4 export, bf16 safetensors) read where it lies,
//! every tensor in its stored format; `--layers N` keeps only its first N layers (the embedding and head stay), to
//! profile or bring up a release on a card too small for all of it - the per-layer cost then scales to the model.
//!
//! Options:
//!   --gguf FILE          the Qwen3.6-35B-A3B Q8_0 GGUF to profile (or `--hf-dir`)
//!   --context N          synthetic decode context, tokens (default 1024)
//!   --batch N            sequences decoded together (default 1)
//!   --prefill N          profile a cold prefill of N tokens instead
//!   --chunk N            prefill round size (default: the device's, `model::serve::prefill_round_rows_for`)
//!   --grouped-min-rows N rows from which the expert GEMMs group their slots
//!                        (default `MOE_GROUPED_MIN_ROWS`; the sweep that set it)
//!   --tier SPEC          weight tier policy (default: each GGUF tensor as it is stored)
//!   --kv NAME            KV tier: `f32` (default), `bf16`, `int8`, `fp8`

use std::time::Instant;

use checkpoint::gguf::MmapGguf;
use qwen35moe::gguf_load;
use qwen35moe::serve::{Engine, EngineOptions, KernelProfile};

/// The numeric value of `--flag <n>`; a value that is not a number is refused rather than replaced by the default.
fn flag_u32(name: &str) -> Option<u32> {
    flag(name).map(|v| v.parse().unwrap_or_else(|_| panic!("{name} takes a whole number, got {v:?}")))
}

/// The value of `--flag <value>` among the arguments.
fn flag(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() {
    // `--device`/`--backend` : the one card every handle below opens.
    gpu_core::select_single_device_from_args(&std::env::args().collect::<Vec<_>>()).unwrap_or_else(|e| panic!("{e}"));
    let passes: u32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    let hf_dir = flag("--hf-dir");
    let path = flag("--gguf").unwrap_or_default();
    if hf_dir.is_none() && path.is_empty() {
        eprintln!("pass --gguf <the Qwen3.6-35B-A3B Q8_0 GGUF>, or --hf-dir <release directory>");
        std::process::exit(2);
    }
    let context = flag_u32("--context").unwrap_or(1024);
    let batch = flag_u32("--batch").unwrap_or(1);
    let prefill = flag_u32("--prefill");
    // 0 (absent) leaves the round to the device.
    let chunk = flag_u32("--chunk").filter(|&rows| rows > 0);
    // A release read in place keeps every tensor in its stored format: no tier is asked for.
    let tier = if hf_dir.is_some() {
        Some(model::ops::TierPolicy::uniform(gpu_core::select::Dtype::F32))
    } else {
        flag("--tier").map(|s| model::ops::TierPolicy::parse(&s).unwrap_or_else(|e| panic!("--tier {s:?}: {e}")))
    };
    let kv = flag("--kv").map_or(Ok(model::kv_tier::KvTier::F32), |s| model::kv_tier::KvTier::parse(&s)).unwrap_or_else(|e| panic!("--kv: {e}"));

    let capacity = prefill.unwrap_or(context) + 2 * passes + 8;
    let gguf = hf_dir.is_none().then(|| MmapGguf::open(&path).unwrap_or_else(|e| panic!("open {path}: {e}")));
    let (cfg, src): (_, Box<dyn checkpoint::TensorSource>) = match (&hf_dir, &gguf) {
        (Some(dir), _) => {
            let dir = std::path::Path::new(dir);
            let mut cfg = qwen35moe::hf_source::hf_config(dir).unwrap_or_else(|e| panic!("{e}"));
            cfg.block_size = capacity;
            if let Some(n) = flag("--layers").and_then(|s| s.parse::<u32>().ok()) {
                cfg.n_layers = n.min(cfg.n_layers);
            }
            let src = qwen35moe::hf_source::open_dir_truncated(dir, &cfg).unwrap_or_else(|e| panic!("{e}"));
            (cfg, Box::new(src))
        }
        (None, Some(mg)) => {
            let cfg = gguf_load::resident_config(mg, capacity).unwrap_or_else(|e| panic!("{e}"));
            let src = gguf_load::source(mg, &cfg).unwrap_or_else(|e| panic!("{e}"));
            (cfg, Box::new(src))
        }
        (None, None) => unreachable!("one of the two sources was opened"),
    };
    // No tier asked for: every tensor of the GGUF held as it is stored.
    let tier = match (tier, &gguf) {
        (Some(tier), _) => tier,
        (None, Some(mg)) => gguf_load::held_tiers(mg, &cfg).unwrap_or_else(|e| panic!("{e}")),
        (None, None) => unreachable!("a release read in place names its tier"),
    };
    let t0 = Instant::now();
    let opts = EngineOptions::new(capacity, if prefill.is_some() { 1 } else { batch }).with_tier(tier.clone()).with_kv_tier(kv).with_moe_grouped_min_rows(flag_u32("--grouped-min-rows").unwrap_or(qwen35moe::model::MOE_GROUPED_MIN_ROWS));
    let opts = match chunk {
        Some(rows) => opts.with_prefill_chunk(rows),
        None => opts,
    };
    let mut engine = Engine::from_source(cfg.clone(), &*src, opts.clone());
    let chunk = engine.max_prefill_tokens();
    let card = gpu_core::devices::current_gpu().map_or_else(|| "no card".to_string(), |i| format!("gpu{i}"));
    println!("weight tier {}, kv {kv}, backend {} on {card}", tier.describe(), gpu_core::backend_name());
    println!("cold load {:.1} s, KV pool + recurrent state {:.2} GiB", t0.elapsed().as_secs_f64(), engine.kv_pool_bytes() as f64 / (1u64 << 30) as f64);

    let resident = engine.gpu().memory_usage().map(|m| m.live);
    engine.gpu().reset_memory_peak();
    let (profile, what, per_pass_tokens) = match prefill {
        Some(n) => (engine.profile_prefill(n, passes), format!("prefill of {n} tokens (rounds of {chunk})"), n as f64),
        None => (engine.profile_decode_at(batch, context, passes), format!("decode, batch {batch} at context {context}"), batch as f64),
    };
    let p = profile.unwrap_or_else(|e| panic!("{e}"));
    report(&p, &what, per_pass_tokens);
    // What the pass allocated beyond the resident weights and caches: the activation peak a placement has to leave
    // free (`qwen35moe::serve::activation_bytes` is what it charges).
    if let (Some(base), Some(m)) = (resident, engine.gpu().memory_usage()) {
        let charged = qwen35moe::serve::activation_bytes(&cfg, &opts.with_prefill_chunk(chunk));
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        println!("  activation peak {:.2} GiB above the resident {:.2} GiB; the placement charges {:.2} GiB", gib(m.peak_live.saturating_sub(base)), gib(base), gib(charged));
    }
    if let Some((hits, misses, live)) = engine.gpu().step_cache_stats() {
        println!("  step cache: {hits} hits, {misses} misses, {live} entries");
    }
}

fn report(p: &KernelProfile, what: &str, tokens_per_pass: f64) {
    println!();
    println!("=== {what}: whole pass (production path) ===");
    let wall_per_pass = p.wall_s / p.passes as f64;
    println!(
        "  mean {:.3} ms/pass ({:.2} tok/s), median {:.3} ms ({:.2} tok/s), best {:.3} ms ({:.2} tok/s)",
        1e3 * wall_per_pass,
        tokens_per_pass / wall_per_pass,
        1e3 * p.median_pass_s,
        tokens_per_pass / p.median_pass_s,
        1e3 * p.best_pass_s,
        tokens_per_pass / p.best_pass_s
    );
    if p.host_run_s > 0.0 {
        println!(
            "  launching thread per pass: {:.3} ms running (host cost), {:.3} ms runnable but off-core (other tenants), {:.3} ms asleep (waiting on the device)",
            1e3 * p.host_run_s,
            1e3 * p.host_wait_s,
            1e3 * (wall_per_pass - p.host_run_s - p.host_wait_s).max(0.0)
        );
    }
    if let Some((submits, dispatches, writes, uniforms)) = p.host_ops_per_pass {
        println!("  host per pass: {submits:.1} submissions, {dispatches:.0} dispatches, {writes:.1} writes, {uniforms:.1} uniform blocks allocated");
    }
    if p.rows.is_empty() {
        println!("(per-kernel device timing unavailable on this backend - the whole-pass number above is the honest one)");
        return;
    }
    let total = p.device_ms();
    println!();
    println!("=== per-kernel device time ({} pass(es), total {total:.1} ms = {:.3} ms/pass = {:.2} tok/s device-timed) ===", p.passes, p.device_ms_per_pass(), 1e3 * tokens_per_pass / p.device_ms_per_pass());
    println!("{:<44} {:>10} {:>12} {:>8} {:>7}", "kernel", "ms", "ms/pass", "calls", "%");
    for (name, ms, calls) in p.rows.iter().take(24) {
        println!("{name:<44} {ms:>10.3} {:>12.3} {:>8} {:>6.1}%", ms / p.passes as f64, calls / p.passes as u64, 100.0 * ms / total.max(1e-9));
    }
    println!("  dispatches/pass: {}", p.rows.iter().map(|(_, _, c)| c).sum::<u64>() / p.passes as u64);
}
