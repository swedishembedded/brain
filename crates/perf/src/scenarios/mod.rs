// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The scenarios. Each owns its workload shape and what it reports; the runner
//! owns driving them — the same split `crates/bench` uses for learnability.
//!
//! Tier 1 (this file): `latency`, `throughput`, `serve`, `sweep`, `startup` —
//! the core shapes every model and device is characterised with.
//! Tier 2 (one module each): `mixed`, `overload`, `cancel`, `kvcache`,
//! `residency`, `placement`, `frontend`, `faults`, `soak` — the scenarios where
//! brain has something to measure that a single-model, single-GPU, HTTP-shaped
//! harness structurally cannot.
//!
//! The three core scenarios differ **only** in their arrival process, and that
//! is the entire point: requests that all exist at t=0 exercise a different
//! engine than requests arriving over time, so each is measured separately and
//! never averaged together.

pub mod cancel;
pub mod run_tier2;
pub mod faults;
pub mod frontend;
pub mod kvcache;
pub mod longctx;
pub mod mixed;
pub mod overload;
pub mod placement;
pub mod residency;
pub mod soak;
pub mod startup;
pub mod tenants;
pub mod weights;

use crate::driver;
use crate::env::Env;
use crate::metrics::Summary;
use crate::report;
use crate::schema::{memory_with, Artifact};
use crate::stats::BestOf;
use crate::target::PerfTarget;
use crate::workload::{Arrival, Workload};

/// How to run a scenario.
#[derive(Clone, Debug)]
pub struct Options {
    pub device: String,
    /// Seed of the request stream; `Default` draws a fresh random one, and the
    /// artifact records it (`workload.seed`).
    pub seed: u64,
    pub best_of: usize,
    pub smoke: bool,
    /// Concurrency ladder for `sweep`.
    pub concurrency: Vec<usize>,
    /// Requests per measurement.
    pub num_requests: usize,
    pub warmup_requests: usize,
    /// Override the workload's input length (prompt artifacts).
    /// How long `soak` should run.
    pub soak_seconds: f64,
    /// A measured device artifact rate for `frontend` to size host cost against.
    pub device_rate: Option<f64>,
    /// Skip the post-run correctness gate (it costs one short reference run).
    pub no_gate: bool,
    pub input_override: Option<usize>,
    /// Prompt lengths to mix in place of the workload's one: each its own class of equal weight, the workload's output
    /// and SLO kept. Empty keeps the workload's input (or [`Self::input_override`]).
    pub input_mix: Vec<usize>,
    /// Override the workload's output length.
    ///
    /// Run time is dominated by output length × per-artifact cost, not by
    /// request count: at a decoder's real per-token cost, a few hundred output
    /// tokens is a long wait *per request* however few requests you run. Shortening the output is what makes an
    /// iteration loop fast, and it leaves the *rates* (out/s, IAL) comparable
    /// while making TTFA-relative-to-E2E incomparable — so the override is
    /// recorded in the artifact.
    pub output_override: Option<usize>,
    /// Admission policy for `overload`: `"unbounded"`, `"depth:<N>"`, or
    /// `"deadline:<ms>"`. `None` keeps the engine default (unbounded). The
    /// scenario errors if the target has no admission seam and a policy other
    /// than unbounded was requested — a run that silently measured a different
    /// policy than it reports is the worst outcome.
    pub admission: Option<String>,
    /// Streams the aggressive tenant of `tenants` keeps open.
    pub aggressor_concurrency: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            device: "cpu".into(),
            seed: data::rng::random_seed(),
            best_of: 1,
            smoke: false,
            concurrency: vec![1, 2, 4, 8, 16, 32],
            num_requests: 64,
            warmup_requests: 4,
            no_gate: false,
            soak_seconds: 60.0,
            device_rate: None,
            input_override: None,
            input_mix: Vec::new(),
            output_override: None,
            admission: None,
            aggressor_concurrency: 96,
        }
    }
}

impl Options {
    /// The longest prompt a run sends: the override, else the longest of the mix; `None` keeps the workload's. What an
    /// engine the harness sizes must hold.
    pub fn longest_input(&self) -> Option<usize> {
        self.input_override.or(self.input_mix.iter().copied().max())
    }

    /// Shrink everything so the suite is CI-runnable in seconds. Smoke artifacts
    /// are marked and never compared against full runs.
    pub fn smoke(mut self) -> Options {
        self.smoke = true;
        self.num_requests = 4;
        self.warmup_requests = 1;
        self.best_of = 1;
        self.concurrency = vec![1, 2];
        // Cap BOTH ends of the workload: request count alone does not bound
        // run time, prompt length (prefill) and output length (decode) do.
        // A prior version of this capped only output_override -- on a real
        // checkpoint through the CPU JIT backend, `chat`'s uncapped 1024-token
        // prompt meant a "smoke" latency run's TTFA (prefill) alone dominated
        // the whole run, minutes at a time, because prefill cost scales with
        // input length regardless of how few output tokens follow it -- smoke
        // shrinking output alone did nothing for it.
        self.input_override = Some(self.input_override.unwrap_or(8).min(8));
        self.input_mix.clear();
        self.output_override = Some(self.output_override.unwrap_or(8).min(8));
        self.soak_seconds = self.soak_seconds.min(2.0);
        self
    }
}

/// The registered scenario names, in the order `brain perf list` prints them.
pub const SCENARIOS: &[(&str, &str)] = &[
    // Tier 1 — core shapes, every model and device.
    ("latency", "fixed batch, in-process, no transport — kernel/engine regression signal"),
    ("throughput", "offline saturated: every request available at t=0 — the efficiency ceiling"),
    ("serve", "arrival-process load at a fixed concurrency — realistic behaviour"),
    ("sweep", "a concurrency ladder — the throughput-vs-latency curve and max goodput under SLO"),
    ("startup", "cold and warm time-to-first-artifact — deployment and autoscaling cost"),
    // Tier 2 — what a single-model, single-GPU harness structurally cannot ask.
    ("mixed", "traffic classes together — per-class SLO goodput, slowdown, fairness"),
    ("tenants", "one aggressive caller beside ordinary ones — per-tenant latency alone and under load, refusals"),
    ("overload", "offered load past capacity — admission, collapse, recovery"),
    ("cancel", "cancellation waste, block reclaim, and neighbour interference"),
    ("kvcache", "session lifecycle under KV pressure — hit rate, eviction regret"),
    ("residency", "many models over one budget — warm/cold TTFA, eviction regret, fairness"),
    ("placement", "heterogeneous CPU/GPU placement — placement_efficiency vs an oracle"),
    ("frontend", "host-side saturation — cores required per saturated device"),
    ("faults", "fault injection — detection, recovery, silent corruption"),
    ("soak", "long-duration drift — throughput, latency, memory, leaks"),
    ("weights", "within-instance weight window — CyclicScan vs Lru vs AllResident churn"),
    ("weights-qwen35", "the SAME weight-window policies over qwen35's real 64-layer int8 byte-cost profile"),
    ("longctx", "long-context decode on one GPU: prefill speed, single-stream and batched decode, batch sweep to the out-of-memory boundary"),
];

/// Scenarios implemented as a full run through the driver; the rest report via
/// their own module and are dispatched separately.
pub const TIER1: &[&str] = &["latency", "throughput", "serve", "sweep"];

pub fn is_scenario(name: &str) -> bool {
    SCENARIOS.iter().any(|(n, _)| *n == name)
}

/// Build the workload a scenario uses for a given standard workload name.
pub(crate) fn workload_for(scenario: &str, name: &str, opt: &Options, concurrency: usize) -> Option<Workload> {
    let arrival = match scenario {
        // `latency` is a fixed batch: exactly `concurrency` in flight, nothing queued
        // behind it, so the number is the engine's own latency and not queue time.
        "latency" => Arrival::ClosedLoop { concurrency },
        "throughput" => Arrival::Saturated,
        "serve" | "sweep" => Arrival::ClosedLoop { concurrency },
        _ => return None,
    };
    let mut w = crate::workload::standard(name, arrival, opt.num_requests, opt.seed)?;
    w.warmup_requests = opt.warmup_requests;
    if let Some(n) = opt.input_override {
        for c in &mut w.classes {
            c.input = crate::workload::Lengths::Fixed(n.max(1));
        }
        w.name = format!("{}/in{n}", w.name);
    }
    if !opt.input_mix.is_empty() {
        let base = w.classes[0].clone();
        w.classes = opt
            .input_mix
            .iter()
            .map(|&n| crate::workload::Class { name: format!("{}/in{n}", base.name), input: crate::workload::Lengths::Fixed(n.max(1)), weight: 1.0, ..base.clone() })
            .collect();
        w.name = format!("{}/in{}", w.name, opt.input_mix.iter().map(usize::to_string).collect::<Vec<_>>().join("+"));
    }
    if let Some(n) = opt.output_override {
        for c in &mut w.classes {
            c.output = crate::workload::Lengths::Fixed(n.max(1));
        }
        w.name = format!("{}/out{n}", w.name);
    }
    Some(w)
}

/// Run one measurement and return `(summary, workload)`.
fn measure(target: &mut dyn PerfTarget, w: &Workload) -> Summary {
    let run = driver::drive(target, w);
    let slo = w.slo_for(0);
    Summary::build(&run.records, run.wall_s, slo)
}

/// Run a Tier-1 scenario, producing the result artifact.
///
/// `concurrency` selects the fixed level for `latency`/`serve`; `sweep` ignores
/// it and walks `opt.concurrency`.
pub fn run(
    scenario: &str,
    target: &mut dyn PerfTarget,
    workload_name: &str,
    concurrency: usize,
    opt: &Options,
) -> Result<Artifact, String> {
    if !is_scenario(scenario) {
        return Err(format!("unknown scenario '{scenario}'"));
    }
    let info = target.describe();
    let mut art = Artifact::new(scenario, Env::capture(&opt.device), info);
    art.smoke = opt.smoke;

    if scenario == "sweep" {
        return run_sweep(target, workload_name, opt, art);
    }
    // Tier 2 scenarios shape their own load; they do not go through the
    // fixed-workload path below.
    match scenario {
        "mixed" => return run_tier2::run_mixed(target, concurrency, opt),
        "tenants" => return run_tier2::run_tenants(target, opt),
        "overload" => return run_tier2::run_overload(target, workload_name, opt),
        "soak" => return run_tier2::run_soak(target, workload_name, opt.soak_seconds, opt),
        "frontend" => return run_tier2::run_frontend(opt.device_rate, opt.num_requests * 8, opt),
        "startup" | "cancel" | "kvcache" | "residency" | "placement" | "faults" | "longctx" => {
            return Err(format!(
                "`{scenario}` is not driven through a plain target: {}",
                match scenario {
                    "startup" => "it must build the engine itself, so run it from the CLI (`brain perf run startup --target ...`)",
                    "cancel" => "it needs to cancel mid-flight requests, which the CLI wires to the scheduler",
                    "kvcache" => "it needs the paged engine's block counters, wired in the CLI",
                    "residency" => "it exercises the residency manager, not an inference target",
                    "longctx" => "it drives a long-context engine, not a request stream: `brain perf run longctx --target <spec> --context N`",
                    "placement" => "device selection is process-global, so it analyses per-device artifacts: `brain perf placement <a.json> <b.json> ...`",
                    _ => "it injects failures, which the CLI wires to the engine",
                }
            ));
        }
        _ => {}
    }

    let w = workload_for(scenario, workload_name, opt, concurrency)
        .ok_or_else(|| format!("unknown workload '{workload_name}'"))?;

    // Best-of-N: the stable signal on a shared or throttled box. The spread is
    // reported alongside so the reader knows how noisy the machine was.
    let gpu_before = crate::devicetel::sample();
    let wall_start = std::time::Instant::now();
    let mut best = BestOf::higher_better();
    let mut chosen: Option<Summary> = None;
    for i in 0..opt.best_of.max(1) {
        target.reset(i > 0);
        let s = measure(target, &w);
        best.push(s.output_per_s);
        if chosen.as_ref().is_none_or(|c| s.output_per_s > c.output_per_s) {
            chosen = Some(s);
        }
    }
    let mut s = chosen.expect("at least one measurement");
    let gpu_after = crate::devicetel::sample();

    art.workload = w.to_json();
    art.performance = s.to_json();
    art.scheduling = s.scheduling_json(None, &[s.output_per_s]);
    art.memory = memory_with(&target.counters());
    art.resources = crate::devicetel::resources_json(&gpu_before, &gpu_after, wall_start.elapsed());
    art.best_of_n = opt.best_of.max(1);
    art.spread_pct = best.spread_pct();
    apply_gate(&mut art, target, opt);
    if let Some(why) = s.nothing_completed() {
        invalidate_for(&mut art, &why);
    }
    Ok(art)
}

/// Mark `art` invalid for `why`, ahead of any reason it already carries: a run that served nothing measured
/// nothing, whatever else is wrong with it.
fn invalidate_for(art: &mut Artifact, why: &str) {
    let reason = match art.invalid_reason.take() {
        Some(earlier) if !art.valid => format!("{why}; {earlier}"),
        _ => why.to_string(),
    };
    art.invalidate(&reason);
}

/// Run the target's self-check and record the verdict. A failing gate marks the
/// artifact invalid — a performance number whose computation changed is not a
/// slower-but-honest number, it is a measurement of something else.
fn apply_gate(art: &mut Artifact, target: &mut dyn PerfTarget, opt: &Options) {
    if opt.no_gate {
        return;
    }
    if let Some(f) = target.fidelity() {
        art.correctness = f.to_json();
        if !f.passed {
            art.invalidate(&f.failure_reason());
        }
    }
}

/// The concurrency ladder. The deliverable is not the peak rate — it is the
/// **highest goodput that still satisfies the SLO**, plus the curve showing
/// where latency falls off.
fn run_sweep(
    target: &mut dyn PerfTarget,
    workload_name: &str,
    opt: &Options,
    mut art: Artifact,
) -> Result<Artifact, String> {
    let mut curve = Vec::new();
    let mut best_point: Option<(usize, f64)> = None;
    let mut empty_level: Option<String> = None;
    let mut last_workload = None;
    let gpu_before = crate::devicetel::sample();
    let wall_start = std::time::Instant::now();

    for &c in &opt.concurrency {
        let w = workload_for("sweep", workload_name, opt, c)
            .ok_or_else(|| format!("unknown workload '{workload_name}'"))?;
        target.reset(true);
        let mut s = measure(target, &w);
        let attained = s.slo_attainment;
        let goodput = s.goodput_per_s;
        curve.push(serde_json::json!({
            "concurrency": c,
            "requests_per_s": crate::stats::r3(s.requests_per_s),
            "output_artifacts_per_s": crate::stats::r3(s.output_per_s),
            "goodput_per_s": crate::stats::r3(goodput),
            "slo_attainment": crate::stats::r3(attained),
            "requests": s.requests,
            "completed": s.completed,
            "rejected": s.rejected,
            "rejections": s.rejections,
            "failed": s.failed,
            "errors": s.errors,
            "ttfa_ms": s.ttfa.to_json(),
            "ial_ms": s.ial.to_json(),
            "e2e_ms": s.e2e.to_json(),
        }));
        // "Sustainable" = the SLO actually held, not merely "it produced output".
        if attained >= 0.99 && best_point.map(|(_, g)| goodput > g).unwrap_or(true) {
            best_point = Some((c, goodput));
        }
        if empty_level.is_none() {
            empty_level = s.nothing_completed().map(|why| format!("at concurrency {c}, {why}"));
        }
        last_workload = Some(w);
    }

    if let Some(w) = last_workload {
        art.workload = w.to_json();
    }
    let (best_c, best_g) = best_point.unzip();
    art.performance = serde_json::json!({
        "max_sustainable_concurrency": best_c.map(serde_json::Value::from).unwrap_or(serde_json::Value::Null),
        "max_goodput_per_s": best_g.map(|g| serde_json::Value::from(crate::stats::r3(g))).unwrap_or(serde_json::Value::Null),
        "peak_output_artifacts_per_s": curve
            .iter()
            .filter_map(|p| p["output_artifacts_per_s"].as_f64())
            .fold(None::<f64>, |acc, v| Some(acc.map_or(v, |a: f64| a.max(v))))
            .map(serde_json::Value::from)
            .unwrap_or(serde_json::Value::Null),
    });
    art.curve = Some(curve);
    art.memory = memory_with(&target.counters());
    let gpu_after = crate::devicetel::sample();
    art.resources = crate::devicetel::resources_json(&gpu_before, &gpu_after, wall_start.elapsed());
    apply_gate(&mut art, target, opt);
    if let Some(why) = empty_level {
        invalidate_for(&mut art, &why);
    }
    Ok(art)
}

/// Render a finished artifact for the terminal.
pub fn render(art: &Artifact) -> String {
    match art.scenario.as_str() {
        "sweep" => render_sweep(art),
        // Scenarios whose payload is not a latency summary render their own
        // shape; falling through to the generic renderer would print an empty
        // table and hide the numbers they actually produced.
        "startup" => render_block(art, &["cold", "warm"]),
        "mixed" => render_mixed(art),
        "longctx" => longctx::render(art),
        "overload" | "tenants" | "cancel" | "kvcache" | "residency" | "placement" | "faults" | "frontend"
        | "soak" | "weights" | "weights-qwen35" => render_json_summary(art),
        _ => report::render(art),
    }
}

fn header(art: &Artifact) -> String {
    let mut s = format!("\n{} — {} on {}\n", art.scenario, art.target.model, art.env.label());
    if art.env.is_software_gpu() {
        s.push_str("  ! software rasteriser: this is NOT a hardware GPU result\n");
    }
    if !art.valid {
        s.push_str(&format!("  ! INVALID: {}\n", art.invalid_reason.clone().unwrap_or_default()));
    }
    s
}

/// Print named sub-objects of `performance` as `key p50` lines.
fn render_block(art: &Artifact, keys: &[&str]) -> String {
    let mut s = header(art);
    for k in keys {
        let b = &art.performance[k];
        if b.is_null() {
            s.push_str(&format!("  {k:<8} —\n"));
            continue;
        }
        let f = |name: &str| {
            b[name]["p50"].as_f64().map(|v| format!("{v:.1}")).unwrap_or_else(|| "—".into())
        };
        s.push_str(&format!(
            "  {k:<8} runs {:<3} device {:>9} weights {:>9} prefill {:>9} total {:>9} ms\n",
            b["runs"].as_u64().unwrap_or(0),
            f("device_init_ms"),
            f("weights_load_ms"),
            f("first_prefill_ms"),
            f("total_ms"),
        ));
    }
    s
}

fn render_mixed(art: &Artifact) -> String {
    let mut s = header(art);
    s.push_str(&format!(
        "\n{:<14} {:>12} {:>12} {:>11} {:>11} {:>10}\n",
        "class", "out/s", "goodput/s", "ttfa p99", "ial p99", "slowdown"
    ));
    s.push_str(&format!("{:-<74}\n", ""));
    for c in art.per_class.iter().flatten() {
        let p = &c["performance"];
        let g = |k: &str| p[k].as_f64().map(|v| format!("{v:.1}")).unwrap_or_else(|| "—".into());
        let pc = |k: &str, q: &str| {
            p[k][q].as_f64().map(|v| format!("{v:.1}")).unwrap_or_else(|| "—".into())
        };
        s.push_str(&format!(
            "{:<14} {:>12} {:>12} {:>11} {:>11} {:>10}\n",
            c["class"].as_str().unwrap_or("?"),
            g("output_artifacts_per_s"),
            g("goodput_per_s"),
            pc("ttfa_ms", "p99"),
            pc("ial_ms", "p99"),
            p["normalised_slowdown"].as_f64().map(|v| format!("{v:.2}x")).unwrap_or_else(|| "—".into()),
        ));
    }
    if let Some(j) = art.scheduling["jain_fairness"].as_f64() {
        s.push_str(&format!("\nfairness (Jain over per-class goodput): {j:.3}\n"));
    }
    s
}

/// Flat key/value view for scenarios whose payload is a set of scalars.
fn render_json_summary(art: &Artifact) -> String {
    let mut s = header(art);
    if let Some(obj) = art.performance.as_object() {
        for (k, v) in obj {
            match v {
                // An array of row-shaped objects (e.g. `weights`'s per-policy
                // runs) renders one line per row instead of hiding every
                // number behind "[N entries]" -- a plain array of scalars
                // still falls through to the entry count.
                serde_json::Value::Array(a) if !a.is_empty() && a.iter().all(|e| e.is_object()) => {
                    s.push_str(&format!("  {k}:\n"));
                    for row in a {
                        let obj = row.as_object().expect("checked is_object above");
                        let line: Vec<String> = obj.iter().map(|(rk, rv)| format!("{rk}={rv}")).collect();
                        s.push_str(&format!("    {}\n", line.join(" ")));
                    }
                }
                serde_json::Value::Array(a) => {
                    s.push_str(&format!("  {k:<34} [{} entries]\n", a.len()))
                }
                serde_json::Value::Object(_) => {
                    s.push_str(&format!("  {k:<34} {{...}}\n"));
                }
                serde_json::Value::Null => s.push_str(&format!("  {k:<34} —\n")),
                other => s.push_str(&format!("  {k:<34} {other}\n")),
            }
        }
    }
    s
}

fn render_sweep(art: &Artifact) -> String {
    let mut s = format!(
        "\nsweep — {} on {} (workload {})\n",
        art.target.model,
        art.env.label(),
        art.workload["name"].as_str().unwrap_or("-")
    );
    if art.env.is_software_gpu() {
        s.push_str("  ! software rasteriser: this is NOT a hardware GPU result\n");
    }
    if !art.valid {
        s.push_str(&format!("  ! INVALID: {}\n", art.invalid_reason.clone().unwrap_or_default()));
    }
    s.push_str(&format!(
        "\n{:>5} {:>12} {:>12} {:>12} {:>11} {:>11}\n",
        "conc", "req/s", "out/s", "goodput/s", "ttfa p99", "ial p99"
    ));
    s.push_str(&format!("{:-<70}\n", ""));
    for p in art.curve.iter().flatten() {
        let g = |k: &str| p[k].as_f64().map(|v| format!("{v:.1}")).unwrap_or_else(|| "—".into());
        s.push_str(&format!(
            "{:>5} {:>12} {:>12} {:>12} {:>11} {:>11}\n",
            // `Value`'s Display ignores width/fill, so extract before formatting.
            p["concurrency"].as_u64().unwrap_or(0),
            g("requests_per_s"),
            g("output_artifacts_per_s"),
            g("goodput_per_s"),
            p["ttfa_ms"]["p99"].as_f64().map(|v| format!("{v:.1}")).unwrap_or_else(|| "—".into()),
            p["ial_ms"]["p99"].as_f64().map(|v| format!("{v:.1}")).unwrap_or_else(|| "—".into()),
        ));
    }
    for p in art.curve.iter().flatten() {
        let c = p["concurrency"].as_u64().unwrap_or(0);
        for line in crate::report::shortfall_lines(p).iter().flat_map(|l| l.lines()) {
            s.push_str(&format!("  ! concurrency {c}: {line}\n"));
        }
    }
    match art.performance["max_sustainable_concurrency"].as_u64() {
        Some(c) => s.push_str(&format!(
            "\nmax sustainable concurrency (SLO held): {c} at {} {}s/s goodput\n",
            art.performance["max_goodput_per_s"],
            art.target.artifact_unit
        )),
        None => s.push_str("\nno concurrency level met the SLO — the workload exceeds this configuration\n"),
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::testing::FakeTarget;

    fn opt() -> Options {
        Options { num_requests: 8, warmup_requests: 2, concurrency: vec![1, 2, 4], ..Default::default() }
    }

    #[test]
    fn every_registered_scenario_runs_end_to_end() {
        for name in TIER1 {
            let mut t = FakeTarget::new(8, 1);
            let art = run(name, &mut t, "interactive", 4, &opt())
                .unwrap_or_else(|e| panic!("scenario {name} failed: {e}"));
            assert_eq!(art.scenario, *name);
            assert!(art.to_json()["workload"]["name"].is_string(), "{name} must record its workload");
        }
    }

    #[test]
    fn unknown_scenario_and_workload_are_errors() {
        let mut t = FakeTarget::new(4, 1);
        assert!(run("nope", &mut t, "chat", 1, &opt()).is_err());
        assert!(run("serve", &mut t, "not-a-workload", 1, &opt()).is_err());
    }

    #[test]
    fn throughput_and_serve_use_different_arrival_processes() {
        let mut t = FakeTarget::new(8, 1);
        let a = run("throughput", &mut t, "interactive", 4, &opt()).unwrap();
        let mut t2 = FakeTarget::new(8, 1);
        let b = run("serve", &mut t2, "interactive", 4, &opt()).unwrap();
        assert_eq!(a.workload["arrival"], "saturated");
        assert_eq!(b.workload["arrival"], "closed_loop");
    }

    #[test]
    fn sweep_produces_one_curve_point_per_level() {
        let mut t = FakeTarget::new(64, 1);
        let art = run("sweep", &mut t, "interactive", 0, &opt()).unwrap();
        let curve = art.curve.as_ref().expect("sweep must emit a curve");
        assert_eq!(curve.len(), 3);
        assert_eq!(curve[0]["concurrency"], 1);
        assert_eq!(curve[2]["concurrency"], 4);
    }

    #[test]
    fn sweep_reports_max_sustainable_not_just_peak() {
        let mut t = FakeTarget::new(64, 1);
        let art = run("sweep", &mut t, "interactive", 0, &opt()).unwrap();
        let p = &art.performance;
        assert!(p.get("max_sustainable_concurrency").is_some());
        assert!(p.get("peak_output_artifacts_per_s").is_some());
        // The two are reported separately on purpose: peak is not the deliverable.
        assert!(render(&art).contains("max sustainable") || render(&art).contains("no concurrency level"));
    }

    #[test]
    fn best_of_n_records_repeat_count_and_spread() {
        let mut t = FakeTarget::new(8, 1);
        let mut o = opt();
        o.best_of = 3;
        let art = run("latency", &mut t, "interactive", 2, &o).unwrap();
        assert_eq!(art.best_of_n, 3);
        assert!(art.spread_pct.is_some(), "repeats must report the observed spread");
    }

    #[test]
    fn smoke_marks_the_artifact() {
        let mut t = FakeTarget::new(8, 1);
        let o = Options { num_requests: 4, warmup_requests: 0, ..Default::default() }.smoke();
        let art = run("serve", &mut t, "interactive", 2, &o).unwrap();
        assert!(art.smoke, "a smoke run must be labelled so compare can refuse to mix it");
    }

    /// REGRESSION: `smoke()` used to cap only `output_override`. `chat`'s real
    /// prompt length is 1024 tokens -- on a real checkpoint through the CPU
    /// JIT backend that made a "smoke" latency run's TTFA (prefill) alone run
    /// into minutes and dominate the whole run, because prefill cost scales
    /// with input length regardless of how few output tokens follow it. Smoke's whole point is CI-runnable in seconds, so
    /// input must be capped exactly like output already was.
    #[test]
    fn smoke_caps_input_length_not_just_output() {
        let o = Options::default().smoke();
        let w = workload_for("latency", "chat", &o, 1).expect("chat must build under smoke");
        for c in &w.classes {
            assert_eq!(c.input, crate::workload::Lengths::Fixed(8), "smoke must cap chat's 1024-token prompt too, not just its output");
        }
        assert!(w.name.contains("in8"), "the workload name must record the input override: {}", w.name);
    }

    /// A list of prompt lengths makes one class per length, of equal weight, each with the workload's output: a run
    /// draws every length, and the name records the mix.
    #[test]
    fn an_input_mix_draws_each_length_as_its_own_class() {
        let o = Options { input_mix: vec![2048, 8192, 32768], num_requests: 300, ..Default::default() };
        let w = workload_for("serve", "chat", &o, 64).expect("chat builds");
        let lengths: Vec<_> = w.classes.iter().map(|c| (c.input, c.output, c.weight)).collect();
        let out = crate::workload::Lengths::Fixed(256);
        assert_eq!(lengths, [2048, 8192, 32768].map(|n| (crate::workload::Lengths::Fixed(n), out, 1.0)).to_vec());
        let drawn: std::collections::HashSet<usize> = w.requests().iter().map(|r| r.input_artifacts).collect();
        assert_eq!(drawn, [2048, 8192, 32768].into_iter().collect(), "every length is drawn");
        assert!(w.name.ends_with("/in2048+8192+32768"), "{}", w.name);
    }

    #[test]
    fn warmup_is_excluded_from_the_reported_request_count() {
        let mut t = FakeTarget::new(8, 1);
        let o = Options { num_requests: 6, warmup_requests: 3, ..Default::default() };
        let art = run("throughput", &mut t, "interactive", 4, &o).unwrap();
        assert_eq!(art.performance["requests"], 6, "warm-up must not be counted");
    }

    /// A run that served nothing measured nothing: it is invalid with the reason the engine gave, and the summary
    /// says how many requests were refused, never a bare rate of 0.
    #[test]
    fn a_run_that_completes_nothing_is_invalid_and_names_why() {
        let mut t = FakeTarget::new(8, 1).with_capacity(4);
        let art = run("serve", &mut t, "interactive", 2, &opt()).unwrap();
        assert!(!art.valid, "a run with no completed request must be invalid");
        let why = art.invalid_reason.clone().unwrap_or_default();
        assert!(why.contains("no request completed") && why.contains("8 of 8 rejected") && why.contains("capacity of 4"), "{why}");
        assert_eq!(art.performance["rejected"], 8);
        assert!(art.performance["rejections"][0].as_str().unwrap_or_default().contains("capacity of 4"), "{}", art.performance);
        let shown = render(&art);
        assert!(shown.contains("INVALID") && shown.contains("8 of 8 requests rejected"), "{shown}");
    }

    /// Some refused, some served: the numbers stand, and the refusals are printed beside them.
    #[test]
    fn refused_requests_are_reported_beside_a_valid_run() {
        let mut t = FakeTarget::new(8, 1).refusing_every(2);
        let o = Options { num_requests: 6, warmup_requests: 0, ..Default::default() };
        let art = run("serve", &mut t, "interactive", 2, &o).unwrap();
        assert!(art.valid, "{:?}", art.invalid_reason);
        assert_eq!(art.performance["rejected"], 3);
        assert!(render(&art).contains("3 of 6 requests rejected"), "{}", render(&art));
    }

    /// A sweep level that completed nothing invalidates the sweep.
    #[test]
    fn a_sweep_level_that_completes_nothing_invalidates_the_sweep() {
        let mut t = FakeTarget::new(8, 1).with_capacity(4);
        let art = run("sweep", &mut t, "interactive", 0, &opt()).unwrap();
        assert!(!art.valid);
        assert!(art.invalid_reason.unwrap_or_default().contains("concurrency 1"), "the level is named");
    }

    #[test]
    fn results_are_unverified_until_a_gate_runs() {
        let mut t = FakeTarget::new(8, 1);
        let art = run("serve", &mut t, "interactive", 2, &opt()).unwrap();
        assert!(art.to_json()["correctness"]["passed"].is_null());
        assert!(render(&art).contains("unverified"));
    }
}
